// SM90a (Hopper) Warp-Specialized TMA + WGMMA FlashAttention-3 with On-the-Fly Tensor-Core Toeplitz Shear
// for Inkling-2-Mini rank-factorized relative position bias (HEAD_DIM=128, D_REL=16, query-conditioned sinks,
// GQA, packed-document first_key/doc_end, optional padding valid_kv).
//
// Eliminates _rb_skew_build (2x), _drs_from_dbskew, rb_view, db_view, and q_chunk loops completely
// (~101 GB/step HBM traffic + up to 768 MiB transient VRAM saved at 6k tokens):
//   - rp_pad_core: [N_PAD/8, 2, 8, 8] bf16 (zero-padded 128 left + 128 right, row-major 8x8 core matrices
//     for zero-swizzle wgmma.m64n64k16 -> U[64, 128] = rs[64, 16] @ rp_slice[128, 16]^T).
//   - For any near tile (q0, kv0) (multiples of 64): d_load = q0 - kv0 + 64 (always mult of 64 -> 2KB aligned),
//     dist(i, j) = (d_load + s) - 128 where s = i + 64 - j in [1..127].
//   - sU stride = 135 bf16 (270B) with +2B base offset:
//       * WGMMA store uses st.shared.u16 (safe on odd i where 270*i % 4 == 2).
//       * FWD/BWD_DQ skewed read byte_off = 2 + 270*i + 2*(i + 63 - 2*t) = 128 + 272*i - 4*t
//         -> 100% 4B-aligned ld.shared.u32 + prmt(0x1032), 32/32 unique SMEM banks (0.00 conflicts!).
//   - BWD_DKV computes S^T = K @ Q^T and dP^T = V @ dO^T so P^T and dS^T are already in exact RS-WGMMA A
//     fragment layout for dV += P^T @ dO and dK += dS^T @ Q (zero sP/sdS SMEM round-trip!).
//   - BWD_DQ_DRS reuses sU as sU_ds[64, 128] (zeroing triangular corners) and accumulates drs[64, 16] +=
//     sU_ds @ rp_slice directly into 8 FP32 registers via wgmma.m64n16k16 (zero db_view HBM!).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <cmath>
#include <mutex>

namespace halo_sm90_fa3 {

constexpr float kLog2e = 1.4426950408889634f;
constexpr int kUStride = 135; // bf16 elements (270B): gives 0-conflict 4B-aligned skewed ld.shared.u32

// --- Explicit 32-bit shared-memory PTX helpers ---
__device__ __forceinline__ uint32_t to_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint16_t ld_s16(uint32_t a) {
  uint16_t v; asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(a)); return v;
}
__device__ __forceinline__ uint32_t ld_s32(uint32_t a) {
  uint32_t v; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a)); return v;
}
__device__ __forceinline__ float ld_sf32(uint32_t a) {
  float v; asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(a)); return v;
}
__device__ __forceinline__ uint4 ld_s128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ void st_s16(uint32_t a, uint16_t v) {
  asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(a), "h"(v));
}
__device__ __forceinline__ void st_s32(uint32_t a, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(a), "r"(v));
}
__device__ __forceinline__ void st_sf32(uint32_t a, float v) {
  asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(a), "f"(v));
}
__device__ __forceinline__ void st_s128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n"
               :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

// --- Mbarrier & Async Copy PTX ---
__device__ __forceinline__ void mbar_init(uint32_t a, int cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(cnt));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(bytes));
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a));
}
__device__ __forceinline__ void mbar_wait(uint32_t a, int phase) {
  asm volatile(
      "{\n.reg .pred P1;\nL_W:\nmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, 0x989680;\n@!P1 bra.uni L_W;\n}\n"
      :: "r"(a), "r"(phase) : "memory");
}
__device__ __forceinline__ void tma_2d(uint32_t sa, const CUtensorMap* d, uint32_t ba, int32_t c0, int32_t c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(sa), "l"(d), "r"(ba), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void cp_bulk_1d(uint32_t sa, const void* gp, uint32_t ba, uint32_t bytes) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1], %2, [%3];\n"
      :: "r"(sa), "l"(gp), "r"(bytes), "r"(ba) : "memory");
}
__device__ __forceinline__ void cp_async_16_z(uint32_t sa, const void* gp, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(gp), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_4_z(uint32_t sa, const void* gp, int src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sa), "l"(gp), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_mbar(uint32_t ba) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(ba));
}
__device__ __forceinline__ void cp_async_commit_wait0() {
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
}

template <int N> __device__ __forceinline__ void setmaxnreg_dec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
}
template <int N> __device__ __forceinline__ void setmaxnreg_inc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
}
template <int ID, int TH> __device__ __forceinline__ void bar_sync() {
  asm volatile("bar.sync %0, %1;\n" :: "n"(ID), "n"(TH) : "memory");
}
template <int ID, int TH> __device__ __forceinline__ void bar_arrive() {
  asm volatile("bar.arrive %0, %1;\n" :: "n"(ID), "n"(TH) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void fence_f32(float* d, int n) {
  #pragma unroll
  for (int i = 0; i < n; ++i) asm volatile("" : "+f"(d[i]));
}

// Fast exp2 / bf16 pack-unpack
__device__ __forceinline__ float fast_exp2(float x) {
  float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ void unpack_bf16x2_rev(uint32_t p, float& hi_f, float& lo_f) {
  // Returns hi_f = bf16_to_f32(p >> 16), lo_f = bf16_to_f32(p & 0xFFFF)
  uint32_t u_lo = p << 16;
  uint32_t u_hi = p & 0xFFFF0000u;
  lo_f = __uint_as_float(u_lo);
  hi_f = __uint_as_float(u_hi);
}
__device__ __forceinline__ float bf16u16_to_f32(uint16_t h) {
  return __uint_as_float(uint32_t(h) << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16u16(float x) {
  return __bfloat16_as_ushort(__float2bfloat16(x));
}

// SMEM WGMMA Descriptors
// SW128 64-bf16 (128B) wide slab: SBO = 1024B >> 4 = 64, LBO = 1, swz = 1 (128B)
__device__ __forceinline__ uint64_t desc_sw128(uint32_t sa) {
  return uint64_t((sa & 0x3FFFFu) >> 4) | (uint64_t(1) << 16) | (uint64_t(64) << 32) | (uint64_t(1) << 62);
}
// NO_SWIZZLE core-matrix K-major [N/8, 2_k8, 8_n, 8_k] bf16: LBO = 128B >> 4 = 8, SBO = 256B >> 4 = 16, swz = 0
__device__ __forceinline__ uint64_t desc_core_k16(uint32_t sa) {
  return uint64_t((sa & 0x3FFFFu) >> 4) | (uint64_t(8) << 16) | (uint64_t(16) << 32);
}
// NO_SWIZZLE core-matrix MN-major over the SAME [K/8, 2_n8, 8_k, 8_n] bytes: LBO = 256B >> 4 = 16, SBO = 128B >> 4 = 8
__device__ __forceinline__ uint64_t desc_core_mn16(uint32_t sa) {
  return uint64_t((sa & 0x3FFFFu) >> 4) | (uint64_t(16) << 16) | (uint64_t(8) << 32);
}

// --- WGMMA Instructions (all m64n64k16 + m64n16k16 for drs) ---
#define F16_OUT(b) \
  "+f"(d[(b)+0]),"+f"(d[(b)+1]),"+f"(d[(b)+2]),"+f"(d[(b)+3]), \
  "+f"(d[(b)+4]),"+f"(d[(b)+5]),"+f"(d[(b)+6]),"+f"(d[(b)+7]), \
  "+f"(d[(b)+8]),"+f"(d[(b)+9]),"+f"(d[(b)+10]),"+f"(d[(b)+11]), \
  "+f"(d[(b)+12]),"+f"(d[(b)+13]),"+f"(d[(b)+14]),"+f"(d[(b)+15])
#define F32_STR "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"

__device__ __forceinline__ void wgmma_ss_kk_64(float* d, uint64_t da, uint64_t db, int scale_d) {
  if (scale_d) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" F32_STR "}, %32, %33, 1, 1, 1, 0, 0;\n"
                 : F16_OUT(0), F16_OUT(16) : "l"(da), "l"(db));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" F32_STR "}, %32, %33, 0, 1, 1, 0, 0;\n"
                 : F16_OUT(0), F16_OUT(16) : "l"(da), "l"(db));
  }
}
__device__ __forceinline__ void wgmma_rs_kk_64(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db, int scale_d) {
  if (scale_d) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" F32_STR "}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
                 : F16_OUT(0), F16_OUT(16) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" F32_STR "}, {%32,%33,%34,%35}, %36, 0, 1, 1, 0;\n"
                 : F16_OUT(0), F16_OUT(16) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
  }
}
__device__ __forceinline__ void wgmma_rs_mn_64(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" F32_STR "}, {%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n"
               : F16_OUT(0), F16_OUT(16) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}
// m64n16k16 RS-MN for drs[64, 16] += U_ds[64, 16] @ rp_slice[16, 16] (or SS-MN)
__device__ __forceinline__ void wgmma_rs_mn_16(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 1;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}
#undef F16_OUT
#undef F32_STR

// Store [64, 64] half of U into sU[64, kUStride] (+2B base offset) at column block col_off in {0, 64}.
// Uses st.shared.u16 so odd rows (270*i % 4 == 2) are always 2B-aligned and never fault.
__device__ __forceinline__ void store_u_half(
    uint32_t sU_base, const float u[32], int r0, int r8, int t, int col_off) {
  #pragma unroll
  for (int sg = 0; sg < 8; ++sg) {
    int c0 = col_off + sg * 8 + 2 * t;
    st_s16(sU_base + 2u + uint32_t(r0 * kUStride + c0)     * 2u, f32_to_bf16u16(u[4 * sg + 0]));
    st_s16(sU_base + 2u + uint32_t(r0 * kUStride + c0 + 1) * 2u, f32_to_bf16u16(u[4 * sg + 1]));
    st_s16(sU_base + 2u + uint32_t(r8 * kUStride + c0)     * 2u, f32_to_bf16u16(u[4 * sg + 2]));
    st_s16(sU_base + 2u + uint32_t(r8 * kUStride + c0 + 1) * 2u, f32_to_bf16u16(u[4 * sg + 3]));
  }
}

// Compute U = rs[64, 16] @ rp_slice[128, 16]^T into sU[64, 135] (2x m64n64k16 using u_tmp[32] only!).
__device__ __forceinline__ void compute_u_rs_to_smem(
    uint32_t sU_base, uint32_t sRP_u32,
    uint32_t rs0, uint32_t rs1, uint32_t rs2, uint32_t rs3,
    int r0, int r8, int t, int wg_bar_id) {
  float u[32];
  uint64_t drp0 = desc_core_k16(sRP_u32);          // rows 0..63  (64*32 = 2048B)
  uint64_t drp1 = desc_core_k16(sRP_u32 + 2048u);  // rows 64..127
  wgmma_fence();
  wgmma_rs_kk_64(u, rs0, rs1, rs2, rs3, drp0, 0);
  wgmma_commit();
  wgmma_wait<0>();
  fence_f32(u, 32);
  store_u_half(sU_base, u, r0, r8, t, 0);

  wgmma_fence();
  wgmma_rs_kk_64(u, rs0, rs1, rs2, rs3, drp1, 0);
  wgmma_commit();
  wgmma_wait<0>();
  fence_f32(u, 32);
  store_u_half(sU_base, u, r0, r8, t, 64);

  if (wg_bar_id == 2) bar_sync<2, 128>();
  else                bar_sync<3, 128>();
}

// Add skewed rb * log2e from sU[64, 135] (+2B base) to qk[32] (rows r0, r8; cols j = sg*8 + 2*t, +1).
// s(i, j) = i + 64 - j -> pair (j=2t, j=2t+1) maps to (s_hi = i+64-2t, s_lo = i+63-2t).
// byte_off = 2 + 270*i + 2*(i+63-2t) = 128 + 272*i - 4*t -> ALWAYS 4B-aligned, 32/32 banks = 0 conflicts!
__device__ __forceinline__ void add_skew_rb_to_qk(
    float qk[32], uint32_t sU_base, int r0, int r8, int t, float scale_log2) {
  const uint32_t row0_b = sU_base + 2u + uint32_t(r0 * kUStride + r0 + 63 - 2 * t) * 2u;
  const uint32_t row8_b = sU_base + 2u + uint32_t(r8 * kUStride + r8 + 63 - 2 * t) * 2u;
  #pragma unroll
  for (int sg = 0; sg < 8; ++sg) {
    uint32_t p0 = ld_s32(row0_b - uint32_t(sg * 16));
    uint32_t p8 = ld_s32(row8_b - uint32_t(sg * 16));
    float hi0, lo0, hi8, lo8;
    unpack_bf16x2_rev(p0, hi0, lo0); // hi0 = s(r0, 2t), lo0 = s(r0, 2t+1)
    unpack_bf16x2_rev(p8, hi8, lo8);
    qk[4 * sg + 0] = fmaf(hi0, scale_log2, qk[4 * sg + 0]);
    qk[4 * sg + 1] = fmaf(lo0, scale_log2, qk[4 * sg + 1]);
    qk[4 * sg + 2] = fmaf(hi8, scale_log2, qk[4 * sg + 2]);
    qk[4 * sg + 3] = fmaf(lo8, scale_log2, qk[4 * sg + 3]);
  }
}

// Compute Q[64, 128] @ K[64, 128]^T -> s_acc[32] using two 64x64 SW128 slabs per matrix.
__device__ __forceinline__ void mma_64x128_64x128_t(float s[32], uint32_t sA_u32, uint32_t sB_u32) {
  uint64_t da0 = desc_sw128(sA_u32);
  uint64_t da1 = desc_sw128(sA_u32 + 8192u);
  uint64_t db0 = desc_sw128(sB_u32);
  uint64_t db1 = desc_sw128(sB_u32 + 8192u);
  wgmma_fence();
  wgmma_ss_kk_64(s, da0,      db0,      0);
  wgmma_ss_kk_64(s, da0 + 2u, db0 + 2u, 1);
  wgmma_ss_kk_64(s, da0 + 4u, db0 + 4u, 1);
  wgmma_ss_kk_64(s, da0 + 6u, db0 + 6u, 1);
  wgmma_ss_kk_64(s, da1,      db1,      1);
  wgmma_ss_kk_64(s, da1 + 2u, db1 + 2u, 1);
  wgmma_ss_kk_64(s, da1 + 4u, db1 + 4u, 1);
  wgmma_ss_kk_64(s, da1 + 6u, db1 + 6u, 1);
  wgmma_commit();
}

// Accumulate O[64, 128] += P_bf16[64, 64] @ V[64, 128] (V as two 64x64 SW128 slabs, MN-major).
__device__ __forceinline__ void mma_pv_64x64x128(
    float o[64], const uint32_t p[4][4], uint32_t sV_u32) {
  uint64_t dv0 = desc_sw128(sV_u32);
  uint64_t dv1 = desc_sw128(sV_u32 + 8192u);
  wgmma_fence();
  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    wgmma_rs_mn_64(o,      p[ks][0], p[ks][1], p[ks][2], p[ks][3], dv0 + uint64_t(ks) * 128u);
  }
  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    wgmma_rs_mn_64(o + 32, p[ks][0], p[ks][1], p[ks][2], p[ks][3], dv1 + uint64_t(ks) * 128u);
  }
  wgmma_commit();
}

__device__ __forceinline__ void pin_p4x4(uint32_t p[4][4]) {
  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    asm volatile("" : "+r"(p[ks][0]), "+r"(p[ks][1]), "+r"(p[ks][2]), "+r"(p[ks][3]));
  }
}

__device__ __forceinline__ void pack_s32_to_p4x4(const float s[32], uint32_t p[4][4]) {
  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    int g0 = ks * 2;
    int g1 = g0 + 1;
    p[ks][0] = pack_bf16x2(s[4 * g0 + 0], s[4 * g0 + 1]);
    p[ks][1] = pack_bf16x2(s[4 * g0 + 2], s[4 * g0 + 3]);
    p[ks][2] = pack_bf16x2(s[4 * g1 + 0], s[4 * g1 + 1]);
    p[ks][3] = pack_bf16x2(s[4 * g1 + 2], s[4 * g1 + 3]);
  }
}

// Cooperative 128-thread load of [64, 128] bf16 matrix into two 64x64 SW128 SMEM slabs (row-bounds checked).
__device__ __forceinline__ void load_64x128_sw128(
    uint32_t dst_u32, const __nv_bfloat16* base, int64_t row_stride, int row0, int seq_len, int ltid) {
  // 64 rows x 16 uint4 (8 per slab) = 1024 uint4 / 128 threads = 8 iters
  int r_base = ltid >> 3; // 0..15
  int c8 = ltid & 7;      // 0..7
  #pragma unroll
  for (int s = 0; s < 2; ++s) {
    uint32_t slab = dst_u32 + uint32_t(s) * 8192u;
    int col = s * 64 + (c8 << 3);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int r = r_base + i * 16;
      int gr = row0 + r;
      bool ok = (gr < seq_len);
      uint32_t dst = slab + uint32_t(r) * 128u + uint32_t((c8 ^ (r & 7)) << 4);
      const void* src = base + int64_t(ok ? gr : 0) * row_stride + col;
      cp_async_16_z(dst, src, ok ? 16 : 0);
    }
  }
}

// ============================================================================
// 1. SM90a Warp-Specialized FA3 FORWARD (BM=128 = 2 consumer WGs x 64, BN=64)
//    Shares K/V/RP across both consumer WGs -> 2x lower K/V HBM traffic!
//    On-the-fly Toeplitz shear via wgmma.m64n64k16 -> ZERO rb_view HBM traffic!
// ============================================================================
template <int STAGES, bool IS_SLIDING, bool HAS_FIRST_KEY, bool HAS_PADDING>
__global__ __launch_bounds__(384, 1)
void sm90_fa3_fwd_kernel(
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __nv_bfloat16* __restrict__ Q,       // [B, H, S, 128]
    const __nv_bfloat16* __restrict__ RS,      // [B, S, H, 16]
    const __nv_bfloat16* __restrict__ RP_core, // [(EXTENT+256)/8, 2, 8, 8] bf16
    const __nv_bfloat16* __restrict__ Sinks,   // [B, H, S] or [B, S, H] via strides
    const int32_t* __restrict__ first_key,     // [B, S]
    const int8_t* __restrict__ valid_kv,       // [B, S]
    __nv_bfloat16* __restrict__ Out,           // [B, S, H, 128]
    float* __restrict__ LSE,                   // [B, H, S]
    int S, int H, int H_kv, int group_size, int extent, int window,
    int64_t sq_b, int64_t sq_h, int64_t sq_s,
    int64_t srs_b, int64_t srs_s, int64_t srs_h,
    int64_t ss_b, int64_t ss_h, int64_t ss_s,
    int64_t so_b, int64_t so_s, int64_t so_h,
    float qk_scale_log2)
{
  // Grid: (cdiv(S, 128) * group_size, B * H_kv)  [GQA-swizzled for L2 K/V sharing]
  const int n_qblks = (S + 127) >> 7;
  const int pid0 = blockIdx.x;
  const int bh_kv = blockIdx.y;
  const int q_blk_raw = pid0 / group_size;
  const int g_idx = pid0 - q_blk_raw * group_size;
  // LPT causal order: longest query tiles (largest q_blk) run first!
  const int q_blk = n_qblks - 1 - q_blk_raw;
  const int b = bh_kv / H_kv;
  const int h_kv = bh_kv - b * H_kv;
  const int h_q = h_kv * group_size + g_idx;
  const int q0_cta = q_blk * 128;

  // SMEM layout (1024B aligned):
  //   sQ[2][16KB]  = 32 KB (two WGs x 64x128 SW128)
  //   sK[ST][16KB] = ST * 16 KB
  //   sV[ST][16KB] = ST * 16 KB
  //   sU[2][17.5KB]= 35 KB (per-WG 64x135 bf16 + 2B base, padded to 17,408B = 17KB, ZERO cross-WG conflict!)
  //   sRP[ST][6KB] = ST * 6144 B (192 rows x 32B: covers BOTH wg0 [d_load..+128] and wg1 [d_load+64..+192]!)
  //   bars + meta  = 1 KB
  //   STAGES=4 -> 32 + 128 + 34.8 + 24 + 1 = 219.8 KB <= 227 KB!
  //   STAGES=3 -> 32 + 96  + 34.8 + 18 + 1 = 181.8 KB (plenty of room!)
  constexpr uint32_t kKVBytes = 16384u;
  constexpr uint32_t kRPBytes = 6144u; // 192 x 16 bf16 (three 64-row core-matrix chunks of 2048B each)
  constexpr uint32_t kUBytes  = 17408u; // >= 2 + 64 * 135 * 2 = 17282B, 128B aligned

  extern __shared__ char smem_raw[];
  const uint32_t base = (to_smem_u32(smem_raw) + 1023u) & ~1023u;
  const uint32_t sQ_base  = base;
  const uint32_t sK_base  = sQ_base + 2u * kKVBytes;
  const uint32_t sV_base  = sK_base + STAGES * kKVBytes;
  const uint32_t sRP_base = sV_base + STAGES * kKVBytes;
  const uint32_t sU_base  = (sRP_base + STAGES * kRPBytes + 127u) & ~127u;
  const uint32_t fbar_k   = sU_base + 2u * kUBytes;
  const uint32_t fbar_v   = fbar_k + STAGES * 8u;
  const uint32_t ebar_k   = fbar_v + STAGES * 8u;
  const uint32_t ebar_v   = ebar_k + STAGES * 8u;
  const uint32_t meta_s   = ebar_v + STAGES * 8u; // [0]=lo_cta, [1..128]=first_q[128]

  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int ltid = tid & 127;

  if (tid < STAGES) {
    mbar_init(fbar_k + tid * 8u, 1);
    mbar_init(fbar_v + tid * 8u, 1);
    mbar_init(ebar_k + tid * 8u, 8); // 2 WGs x 4 warps
    mbar_init(ebar_v + tid * 8u, 8);
  }
  if constexpr (HAS_FIRST_KEY) {
    if (tid < 128) {
      int qm = q0_cta + tid;
      int32_t fk = (qm < S) ? first_key[int64_t(b) * S + qm] : S;
      st_s32(meta_s + 4u + uint32_t(tid) * 4u, uint32_t(fk));
    }
  }
  __syncthreads();

  int lo_cta = IS_SLIDING ? max(0, q0_cta - (window - 1)) : 0;
  if constexpr (HAS_FIRST_KEY) {
    if (tid == 0) {
      int mn = S;
      int lim = min(128, S - q0_cta);
      for (int i = 0; i < lim; ++i) {
        int v = int(ld_s32(meta_s + 4u + uint32_t(i) * 4u));
        if (v < mn) mn = v;
      }
      st_s32(meta_s, uint32_t((max(lo_cta, mn) >> 6) << 6));
    }
    __syncthreads();
    lo_cta = int(ld_s32(meta_s));
  } else {
    lo_cta = (lo_cta >> 6) << 6;
  }
  const int hi_cta = min(S, q0_cta + 128);
  const int n_kv_tiles = (lo_cta < hi_cta) ? ((hi_cta - lo_cta + 63) >> 6) : 0;

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (ltid != 0) return;
    const int kv_row_base = bh_kv * S;
    int stage = 0;
    int ep = 1;
    for (int it = 0; it < n_kv_tiles; ++it) {
      int kv0 = lo_cta + it * 64;
      if (it >= STAGES) mbar_wait(ebar_k + stage * 8u, ep);
      uint32_t sk = sK_base + stage * kKVBytes;
      uint32_t bk = fbar_k + stage * 8u;
      // Near if EITHER wg0 or wg1 overlaps [0, extent): (q0_cta - kv0 <= extent) -> d_load in [0..extent+64]
      bool need_rp = (q0_cta - kv0 <= extent);
      uint32_t tx_k = kKVBytes;
      if (need_rp) {
        // wg0 uses [q0_cta - kv0 + 64 .. +128), wg1 uses [q0_cta - kv0 + 128 .. +128)
        // Union: [q0_cta - kv0 + 64 .. +192) clamped to [0, extent + 256)
        int d0 = q0_cta - kv0 + 64; // could be 0 if kv0 == q0_cta + 64 (wg1 diagonal!)
        // Wait: if kv0 == q0_cta + 64, d0 = 0 (wg0 doesn't attend, wg1 uses [64..192) -> exact 192 rows!)
        int d_max = extent + 256;
        uint32_t srp = sRP_base + stage * kRPBytes;
        for (int c = 0; c < 3; ++c) {
          int dc = d0 + c * 64;
          if (dc >= 0 && dc + 64 <= d_max) {
            tx_k += 2048u;
          }
        }
        mbar_expect_tx(bk, tx_k);
        for (int c = 0; c < 3; ++c) {
          int dc = d0 + c * 64;
          if (dc >= 0 && dc + 64 <= d_max) {
            cp_bulk_1d(srp + c * 2048u, RP_core + int64_t(dc) * 16, bk, 2048u);
          }
        }
      } else {
        mbar_expect_tx(bk, kKVBytes);
      }
      tma_2d(sk,         &tma_k, bk, 0,  kv_row_base + kv0);
      tma_2d(sk + 8192u, &tma_k, bk, 64, kv_row_base + kv0);
      mbar_arrive(bk);

      if (it >= STAGES) mbar_wait(ebar_v + stage * 8u, ep);
      uint32_t sv = sV_base + stage * kKVBytes;
      uint32_t bv = fbar_v + stage * 8u;
      mbar_expect_tx(bv, kKVBytes);
      tma_2d(sv,         &tma_v, bv, 0,  kv_row_base + kv0);
      tma_2d(sv + 8192u, &tma_v, bv, 64, kv_row_base + kv0);
      mbar_arrive(bv);

      if (++stage == STAGES) { stage = 0; ep = (it + 1 >= STAGES) ? (ep ^ 1) : 0; }
    }
  } else {
    setmaxnreg_inc<240>();
    const int c_wg = wg - 1;
    const int q0 = q0_cta + c_wg * 64;
    const int warp = ltid >> 5;
    const int lane = ltid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = warp * 16 + g;
    const int r8 = r0 + 8;
    const int qm0 = q0 + r0;
    const int qm8 = q0 + r8;
    const bool q0_ok = (qm0 < S);
    const bool q8_ok = (qm8 < S);
    const uint32_t my_sQ = sQ_base + uint32_t(c_wg) * kKVBytes;
    const uint32_t my_sU = sU_base + uint32_t(c_wg) * kUBytes;
    const int wg_bar = (c_wg == 0) ? 2 : 3;

    // Load Q[64, 128] into my_sQ (two 64x64 SW128 slabs)
    const __nv_bfloat16* q_head = Q + int64_t(b) * sq_b + int64_t(h_q) * sq_h;
    load_64x128_sw128(my_sQ, q_head, sq_s, q0, S, ltid);
    cp_async_commit_wait0();
    fence_proxy_async();
    if (c_wg == 0) bar_sync<2, 128>(); else bar_sync<3, 128>();

    // Load RS[64, 16] directly into 4 RS-WGMMA registers (rs0, rs1, rs2, rs3) — ZERO SMEM!
    const __nv_bfloat16* rs_head = RS + int64_t(b) * srs_b + int64_t(h_q) * srs_h;
    uint32_t rs0 = 0u, rs1 = 0u, rs2 = 0u, rs3 = 0u;
    if (q0_ok) {
      const __nv_bfloat16* p = rs_head + int64_t(qm0) * srs_s;
      rs0 = *reinterpret_cast<const uint32_t*>(p + 2 * t);
      rs2 = *reinterpret_cast<const uint32_t*>(p + 8 + 2 * t);
    }
    if (q8_ok) {
      const __nv_bfloat16* p = rs_head + int64_t(qm8) * srs_s;
      rs1 = *reinterpret_cast<const uint32_t*>(p + 2 * t);
      rs3 = *reinterpret_cast<const uint32_t*>(p + 8 + 2 * t);
    }

    int fk0 = 0, fk8 = 0, max_fk_wg = 0, min_fk_wg = 0;
    if constexpr (HAS_FIRST_KEY) {
      fk0 = int(ld_s32(meta_s + 4u + uint32_t(c_wg * 64 + r0) * 4u));
      fk8 = int(ld_s32(meta_s + 4u + uint32_t(c_wg * 64 + r8) * 4u));
      // Compute min/max across this WG's 64 valid rows via simple warp loop on SMEM
      int mx = 0, mn = S;
      int lim = min(64, max(0, S - q0));
      for (int i = 0; i < lim; ++i) {
        int v = int(ld_s32(meta_s + 4u + uint32_t(c_wg * 64 + i) * 4u));
        if (v > mx) mx = v;
        if (v < mn) mn = v;
      }
      max_fk_wg = mx;
      min_fk_wg = mn;
    }

    float m0 = -INFINITY, m8 = -INFINITY;
    float l0 = 0.0f, l8 = 0.0f;
    float o[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) o[i] = 0.0f;

    const int eff_ext = IS_SLIDING ? min(extent, window) : extent;
    const int wg_lo = IS_SLIDING ? max(0, q0 - (window - 1)) : 0;
    const int wg_hi = min(S, q0 + 64);

    int stage = 0, fp = 0;
    for (int it = 0; it < n_kv_tiles; ++it) {
      const int kv0 = lo_cta + it * 64;
      const uint32_t sk = sK_base + stage * kKVBytes;
      const uint32_t sv = sV_base + stage * kKVBytes;
      const uint32_t srp = sRP_base + stage * kRPBytes + uint32_t(c_wg) * 2048u;

      mbar_wait(fbar_k + stage * 8u, fp);
      const bool skip_tile = (q0 >= S) || (kv0 >= wg_hi) || (kv0 + 63 < wg_lo) ||
                             (HAS_FIRST_KEY && (kv0 + 63 < min_fk_wg));
      if (skip_tile) {
        if (lane == 0) mbar_arrive(ebar_k + stage * 8u);
        mbar_wait(fbar_v + stage * 8u, fp);
        if (lane == 0) mbar_arrive(ebar_v + stage * 8u);
        if (++stage == STAGES) { stage = 0; fp ^= 1; }
        continue;
      }

      const bool is_near = (q0 - (kv0 + 63) < extent);
      if (is_near) {
        compute_u_rs_to_smem(my_sU, srp, rs0, rs1, rs2, rs3, r0, r8, t, wg_bar);
      }

      float qk[32];
      mma_64x128_64x128_t(qk, my_sQ, sk);
      wgmma_wait<0>();
      if (lane == 0) mbar_arrive(ebar_k + stage * 8u);
      fence_f32(qk, 32);

      #pragma unroll
      for (int i = 0; i < 32; ++i) qk[i] *= qk_scale_log2;

      if (is_near) {
        add_skew_rb_to_qk(qk, my_sU, r0, r8, t, kLog2e);
      }

      const bool kv_full = (kv0 + 64 <= S);
      const bool q_full = (q0 + 64 <= S);
      const bool interior =
          ((!HAS_FIRST_KEY) || (kv0 >= max_fk_wg)) &&
          (!HAS_PADDING) && kv_full && q_full &&
          (kv0 + 63 <= q0) &&
          ((!IS_SLIDING) || ((q0 + 63) - kv0 < eff_ext));

      if (!interior) {
        #pragma unroll
        for (int sg = 0; sg < 8; ++sg) {
          int k0 = kv0 + sg * 8 + 2 * t;
          int k1 = k0 + 1;
          bool v0_ok = (k0 < S) && (!HAS_PADDING || valid_kv[int64_t(b) * S + k0] != 0);
          bool v1_ok = (k1 < S) && (!HAS_PADDING || valid_kv[int64_t(b) * S + k1] != 0);
          int d00 = qm0 - k0, d01 = qm0 - k1;
          int d80 = qm8 - k0, d81 = qm8 - k1;
          bool ok00 = q0_ok && v0_ok && (d00 >= 0) && (!IS_SLIDING || d00 < window) && (!HAS_FIRST_KEY || k0 >= fk0);
          bool ok01 = q0_ok && v1_ok && (d01 >= 0) && (!IS_SLIDING || d01 < window) && (!HAS_FIRST_KEY || k1 >= fk0);
          bool ok80 = q8_ok && v0_ok && (d80 >= 0) && (!IS_SLIDING || d80 < window) && (!HAS_FIRST_KEY || k0 >= fk8);
          bool ok81 = q8_ok && v1_ok && (d81 >= 0) && (!IS_SLIDING || d81 < window) && (!HAS_FIRST_KEY || k1 >= fk8);
          if (!ok00) qk[4 * sg + 0] = -INFINITY;
          if (!ok01) qk[4 * sg + 1] = -INFINITY;
          if (!ok80) qk[4 * sg + 2] = -INFINITY;
          if (!ok81) qk[4 * sg + 3] = -INFINITY;
        }
      }

      // Row max over 4 threads per groupID (xor 1, xor 2)
      float rm0 = m0, rm8 = m8;
      #pragma unroll
      for (int sg = 0; sg < 8; ++sg) {
        rm0 = fmaxf(rm0, fmaxf(qk[4 * sg + 0], qk[4 * sg + 1]));
        rm8 = fmaxf(rm8, fmaxf(qk[4 * sg + 2], qk[4 * sg + 3]));
      }
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
      rm8 = fmaxf(rm8, __shfl_xor_sync(0xFFFFFFFFu, rm8, 1));
      rm8 = fmaxf(rm8, __shfl_xor_sync(0xFFFFFFFFu, rm8, 2));

      float a0 = (m0 == -INFINITY) ? 0.0f : fast_exp2(m0 - rm0);
      float a8 = (m8 == -INFINITY) ? 0.0f : fast_exp2(m8 - rm8);
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        o[4 * i + 0] *= a0; o[4 * i + 1] *= a0;
        o[4 * i + 2] *= a8; o[4 * i + 3] *= a8;
      }

      float ps0 = 0.0f, ps8 = 0.0f;
      #pragma unroll
      for (int sg = 0; sg < 8; ++sg) {
        float x0 = (qk[4 * sg + 0] == -INFINITY) ? 0.0f : fast_exp2(qk[4 * sg + 0] - rm0);
        float x1 = (qk[4 * sg + 1] == -INFINITY) ? 0.0f : fast_exp2(qk[4 * sg + 1] - rm0);
        float x2 = (qk[4 * sg + 2] == -INFINITY) ? 0.0f : fast_exp2(qk[4 * sg + 2] - rm8);
        float x3 = (qk[4 * sg + 3] == -INFINITY) ? 0.0f : fast_exp2(qk[4 * sg + 3] - rm8);
        qk[4 * sg + 0] = x0; qk[4 * sg + 1] = x1; qk[4 * sg + 2] = x2; qk[4 * sg + 3] = x3;
        ps0 += x0 + x1;
        ps8 += x2 + x3;
      }
      ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1);
      ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
      ps8 += __shfl_xor_sync(0xFFFFFFFFu, ps8, 1);
      ps8 += __shfl_xor_sync(0xFFFFFFFFu, ps8, 2);
      l0 = l0 * a0 + ps0;
      l8 = l8 * a8 + ps8;
      m0 = rm0; m8 = rm8;

      uint32_t p[4][4];
      pack_s32_to_p4x4(qk, p);

      mbar_wait(fbar_v + stage * 8u, fp);
      fence_f32(o, 64);
      mma_pv_64x64x128(o, p, sv);
      wgmma_wait<0>();
      if (lane == 0) mbar_arrive(ebar_v + stage * 8u);

      if (++stage == STAGES) { stage = 0; fp ^= 1; }
    }

    if (q0 >= S) return;
    // Fused query-conditioned sink normalization (exact logaddexp in base-2)
    auto norm_row = [&](int qm, bool ok, float mi, float li, float& lse_out, float& os_out) {
      if (!ok) { lse_out = 0.0f; os_out = 0.0f; return; }
      float sk = __bfloat162float(Sinks[int64_t(b) * ss_b + int64_t(h_q) * ss_h + int64_t(qm) * ss_s]) * kLog2e;
      bool has_r = (li > 0.0f);
      float lr = has_r ? (mi + log2f(li)) : -INFINITY;
      float mx = fmaxf(lr, sk);
      float lt = mx + log2f((has_r ? exp2f(lr - mx) : 0.0f) + exp2f(sk - mx));
      lse_out = lt;
      os_out = has_r ? exp2f(mi - lt) : 0.0f;
    };
    float lt0, lt8, os0, os8;
    norm_row(qm0, q0_ok, m0, l0, lt0, os0);
    norm_row(qm8, q8_ok, m8, l8, lt8, os8);
    if (t == 0) {
      float* lb = LSE + (int64_t(b) * H + h_q) * S;
      if (q0_ok) lb[qm0] = lt0;
      if (q8_ok) lb[qm8] = lt8;
    }

    // Store Out[64, 128] bf16 directly via bf16x2 (coalesced 4B stores -> 128B per row)
    __nv_bfloat16* ob = Out + int64_t(b) * so_b + int64_t(h_q) * so_h;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      int col = i * 8 + 2 * t;
      if (q0_ok) *reinterpret_cast<uint32_t*>(ob + int64_t(qm0) * so_s + col) =
          pack_bf16x2(o[4 * i + 0] * os0, o[4 * i + 1] * os0);
      if (q8_ok) *reinterpret_cast<uint32_t*>(ob + int64_t(qm8) * so_s + col) =
          pack_bf16x2(o[4 * i + 2] * os8, o[4 * i + 3] * os8);
    }
  }
}

// ============================================================================
// 2. SM90a Warp-Specialized FA3 BWD_DKV (BN=64 per WG = 128 K/V rows per CTA, BM=64)
//    Computes S^T = K @ Q^T and dP^T = V @ dO^T -> P^T, dS^T directly in RS-WGMMA A regs!
// ============================================================================
template <int STAGES, bool IS_SLIDING, bool HAS_FIRST_KEY, bool HAS_DOC_END, bool HAS_PADDING>
__global__ __launch_bounds__(384, 1)
void sm90_fa3_bwd_dkv_kernel(
    const __nv_bfloat16* __restrict__ Q,        // [B, H, S, 128]
    const __nv_bfloat16* __restrict__ K,        // [B, H_kv, S, 128]
    const __nv_bfloat16* __restrict__ V,        // [B, H_kv, S, 128]
    const __nv_bfloat16* __restrict__ dO,       // [B, S, H, 128] or [B, H, S, 128] via strides
    const __nv_bfloat16* __restrict__ RS,       // [B, S, H, 16]
    const __nv_bfloat16* __restrict__ RP_core,  // [(EXTENT+256)/8, 2, 8, 8] bf16
    const float* __restrict__ LSE,              // [B, H, S]
    const float* __restrict__ Delta,            // [B, H, S]
    const int32_t* __restrict__ first_key,      // [B, S]
    const int32_t* __restrict__ doc_end,        // [B, S]
    const int8_t* __restrict__ valid_kv,        // [B, S]
    __nv_bfloat16* __restrict__ dK,             // [B, H_kv, S, 128]
    __nv_bfloat16* __restrict__ dV,             // [B, H_kv, S, 128]
    int S, int H, int H_kv, int group_size, int extent, int window,
    int64_t sq_b, int64_t sq_h, int64_t sq_s,
    int64_t sk_b, int64_t sk_h, int64_t sk_s,
    int64_t sv_b, int64_t sv_h, int64_t sv_s,
    int64_t sdo_b, int64_t sdo_h, int64_t sdo_s,
    int64_t srs_b, int64_t srs_s, int64_t srs_h,
    float scaling, float qk_scale_log2)
{
  // Grid: (cdiv(S, 64), B * H_kv)  [2 consumer WGs split Q-tiles even/odd -> 100% SM utilization even at 1024x1!]
  const int kv0 = blockIdx.x * 64;
  const int bh_kv = blockIdx.y;
  const int b = bh_kv / H_kv;
  const int h_kv = bh_kv - b * H_kv;
  if (kv0 >= S) return;

  // SMEM (1024B aligned):
  //   sK[16KB], sV[16KB]                    = 32 KB (resident!)
  //   sQ[ST][16KB], sdO[ST][16KB]           = ST * 32 KB
  //   sRS[ST][2KB], sRP[ST][4KB]            = ST * 6 KB
  //   sLSE[ST][256B], sDel[ST][256B]        = ST * 512 B
  //   sU[2][17408B]                         = 34.8 KB (1 per consumer WG)
  //   STAGES = 3 -> 32 + 115.5 + 34.8 + 1   = 183.3 KB <= 227 KB!
  //   STAGES = 4 -> 32 + 154 + 34.8 + 1     = 221.8 KB <= 227 KB!
  constexpr uint32_t kKVBytes = 16384u;
  constexpr uint32_t kRSBytes = 2048u;
  constexpr uint32_t kRPBytes = 4096u;
  constexpr uint32_t kVecBytes = 256u;
  constexpr uint32_t kUBytes = 17408u;

  extern __shared__ char smem_raw[];
  const uint32_t base = (to_smem_u32(smem_raw) + 1023u) & ~1023u;
  const uint32_t sK_u32   = base;
  const uint32_t sV_u32   = sK_u32 + kKVBytes;
  const uint32_t sQ_base  = sV_u32 + kKVBytes;
  const uint32_t sdO_base = sQ_base + STAGES * kKVBytes;
  const uint32_t sRS_base = sdO_base + STAGES * kKVBytes;
  const uint32_t sRP_base = sRS_base + STAGES * kRSBytes;
  const uint32_t sL_base  = sRP_base + STAGES * kRPBytes;
  const uint32_t sD_base  = sL_base + STAGES * kVecBytes;
  const uint32_t sU_base  = (sD_base + STAGES * kVecBytes + 127u) & ~127u;
  const uint32_t fbar     = sU_base + 2u * kUBytes;
  const uint32_t ebar     = fbar + STAGES * 8u;
  const uint32_t meta_s   = ebar + STAGES * 8u; // [0]=hi_q, [1]=min_de

  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int ltid = tid & 127;

  if (tid < STAGES) {
    mbar_init(fbar + tid * 8u, 128); // all 128 producer threads arrive
    mbar_init(ebar + tid * 8u, 4);   // 1 consumer WG (even/odd split!) consumes each stage
  }
  if (tid < 128) {
    load_64x128_sw128(sK_u32, K + int64_t(b) * sk_b + int64_t(h_kv) * sk_h, sk_s, kv0, S, tid);
  } else if (tid < 256) {
    load_64x128_sw128(sV_u32, V + int64_t(b) * sv_b + int64_t(h_kv) * sv_h, sv_s, kv0, S, tid - 128);
  }
  if (tid == 0) {
    int hi_q = IS_SLIDING ? min(S, kv0 + 64 + window - 1) : S;
    int min_de = S;
    if constexpr (HAS_DOC_END) {
      int mx = 0;
      int lim = min(64, S - kv0);
      for (int i = 0; i < lim; ++i) {
        int de = doc_end[int64_t(b) * S + kv0 + i];
        if (de > mx) mx = de;
        if (de < min_de) min_de = de;
      }
      if (mx < hi_q) hi_q = mx;
    }
    st_s32(meta_s, uint32_t(hi_q));
    st_s32(meta_s + 4u, uint32_t(min_de));
  }
  cp_async_commit_wait0();
  fence_proxy_async();
  __syncthreads();

  const int lo_q = kv0;
  const int hi_q = int(ld_s32(meta_s));
  const int min_de = int(ld_s32(meta_s + 4u));
  const int n_q_per_h = (lo_q < hi_q) ? ((hi_q - lo_q + 63) >> 6) : 0;
  const int total_q = n_q_per_h * group_size;

  if (total_q == 0) {
    __nv_bfloat16* dkb = dK + int64_t(b) * sk_b + int64_t(h_kv) * sk_h;
    __nv_bfloat16* dvb = dV + int64_t(b) * sv_b + int64_t(h_kv) * sv_h;
    for (int idx = tid; idx < 64 * 16; idx += 384) {
      int r = idx >> 4, c = (idx & 15) << 3;
      if (kv0 + r < S) {
        uint4 z = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(dkb + int64_t(kv0 + r) * sk_s + c) = z;
        *reinterpret_cast<uint4*>(dvb + int64_t(kv0 + r) * sv_s + c) = z;
      }
    }
    return;
  }

  if (wg == 0) {
    setmaxnreg_dec<24>();
    int stage = 0, ep = 1;
    for (int qi = 0; qi < total_q; ++qi) {
      if (qi >= STAGES) mbar_wait(ebar + stage * 8u, ep);
      int g_idx = qi / n_q_per_h;
      int qt = qi - g_idx * n_q_per_h;
      int q0 = lo_q + qt * 64;
      int h_q = h_kv * group_size + g_idx;

      uint32_t sq = sQ_base + stage * kKVBytes;
      uint32_t sdo = sdO_base + stage * kKVBytes;
      uint32_t srs = sRS_base + stage * kRSBytes;
      uint32_t srp = sRP_base + stage * kRPBytes;
      uint32_t sl = sL_base + stage * kVecBytes;
      uint32_t sd = sD_base + stage * kVecBytes;
      uint32_t fb = fbar + stage * 8u;

      load_64x128_sw128(sq,  Q  + int64_t(b) * sq_b  + int64_t(h_q) * sq_h,  sq_s,  q0, S, ltid);
      load_64x128_sw128(sdo, dO + int64_t(b) * sdo_b + int64_t(h_q) * sdo_h, sdo_s, q0, S, ltid);
      // RS [64, 16] = 128 x 16B (1 per thread!)
      int rs_r = ltid >> 1, rs_c = (ltid & 1) << 3;
      bool rs_ok = (q0 + rs_r < S);
      cp_async_16_z(srs + uint32_t(ltid) * 16u,
                    RS + int64_t(b) * srs_b + int64_t(h_q) * srs_h + int64_t(rs_ok ? (q0 + rs_r) : 0) * srs_s + rs_c,
                    rs_ok ? 16 : 0);
      // RP_core slice [128, 16] = 4096B = 256 x 16B (2 per thread!)
      if (q0 - (kv0 + 63) < extent) {
        int d_load = q0 - kv0 + 64;
        const uint8_t* rp_src = reinterpret_cast<const uint8_t*>(RP_core + int64_t(d_load) * 16);
        cp_async_16_z(srp + uint32_t(ltid) * 16u,        rp_src + uint32_t(ltid) * 16u,        16);
        cp_async_16_z(srp + uint32_t(ltid + 128) * 16u,  rp_src + uint32_t(ltid + 128) * 16u,  16);
      }
      if (ltid < 64) {
        int qm = q0 + ltid;
        bool q_ok = (qm < S);
        int64_t off = (int64_t(b) * H + h_q) * S + (q_ok ? qm : 0);
        cp_async_4_z(sl + uint32_t(ltid) * 4u, LSE + off, q_ok ? 4 : 0);
        cp_async_4_z(sd + uint32_t(ltid) * 4u, Delta + off, q_ok ? 4 : 0);
      }
      cp_async_mbar(fb);
      if (++stage == STAGES) { stage = 0; ep = (qi + 1 >= STAGES) ? (ep ^ 1) : 0; }
    }
  } else {
    setmaxnreg_inc<240>();
    const int c_wg = wg - 1;
    const int warp = ltid >> 5;
    const int lane = ltid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = warp * 16 + g;
    const int r8 = r0 + 8;
    const int km0 = kv0 + r0;
    const int km8 = kv0 + r8;
    const bool k0_ok = (km0 < S) && (!HAS_PADDING || valid_kv[int64_t(b) * S + km0] != 0);
    const bool k8_ok = (km8 < S) && (!HAS_PADDING || valid_kv[int64_t(b) * S + km8] != 0);
    const bool kv_full = (kv0 + 64 <= S);
    const uint32_t my_sU = sU_base + uint32_t(c_wg) * kUBytes;
    const int wg_bar = (c_wg == 0) ? 2 : 3;
    const int eff_ext = IS_SLIDING ? min(extent, window) : extent;

    float dk[64], dv[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) { dk[i] = 0.0f; dv[i] = 0.0f; }

    // Even qi -> c_wg=0, odd qi -> c_wg=1 (zero cross-WG sync inside loop!).
    for (int qi = c_wg; qi < total_q; qi += 2) {
      const int stage = qi % STAGES;
      const int fp = (qi / STAGES) & 1;
      const int g_idx = qi / n_q_per_h;
      const int qt = qi - g_idx * n_q_per_h;
      const int q0 = lo_q + qt * 64;

      mbar_wait(fbar + stage * 8u, fp);
      fence_proxy_async();
      const uint32_t sq  = sQ_base  + stage * kKVBytes;
      const uint32_t sdo = sdO_base + stage * kKVBytes;
      const uint32_t srs = sRS_base + stage * kRSBytes;
      const uint32_t srp = sRP_base + stage * kRPBytes;
      const uint32_t sl  = sL_base  + stage * kVecBytes;
      const uint32_t sd  = sD_base  + stage * kVecBytes;

      // S^T = K @ Q^T overlapped with u0, u1 relative-bias projection (no extra prev_stage regs).
      const bool is_near = (q0 - (kv0 + 63) < extent);
      float st_acc[32];
      if (is_near) {
        uint32_t rs0 = ld_s32(srs + uint32_t(r0 * 16 + 2 * t) * 2u);
        uint32_t rs2 = ld_s32(srs + uint32_t(r0 * 16 + 8 + 2 * t) * 2u);
        uint32_t rs1 = ld_s32(srs + uint32_t(r8 * 16 + 2 * t) * 2u);
        uint32_t rs3 = ld_s32(srs + uint32_t(r8 * 16 + 8 + 2 * t) * 2u);
        float u[32];
        uint64_t drp0 = desc_core_k16(srp);
        uint64_t drp1 = desc_core_k16(srp + 2048u);
        wgmma_fence();
        wgmma_rs_kk_64(u, rs0, rs1, rs2, rs3, drp0, 0);
        wgmma_commit();
        mma_64x128_64x128_t(st_acc, sK_u32, sq);
        wgmma_wait<1>();
        fence_f32(u, 32);
        store_u_half(my_sU, u, r0, r8, t, 0);
        wgmma_fence();
        wgmma_rs_kk_64(u, rs0, rs1, rs2, rs3, drp1, 0);
        wgmma_commit();
        wgmma_wait<1>();
        fence_f32(st_acc, 32);
        #pragma unroll
        for (int i = 0; i < 32; ++i) st_acc[i] *= qk_scale_log2;
        wgmma_wait<0>();
        fence_f32(u, 32);
        store_u_half(my_sU, u, r0, r8, t, 64);
        if (wg_bar == 2) bar_sync<2, 128>();
        else             bar_sync<3, 128>();
      } else {
        mma_64x128_64x128_t(st_acc, sK_u32, sq);
        wgmma_wait<0>();
        fence_f32(st_acc, 32);
        #pragma unroll
        for (int i = 0; i < 32; ++i) st_acc[i] *= qk_scale_log2;
      }

      // Hoist dP^T = V @ dO^T BEFORE bias-gather + exp2 so Tensor Cores run in parallel with SFU/LDS!
      float dpt[32];
      mma_64x128_64x128_t(dpt, sV_u32, sdo);

      const bool q_full = (q0 + 64 <= S);
      const bool interior =
          ((!HAS_FIRST_KEY) || (HAS_DOC_END && (q0 + 64 <= min_de))) &&
          (!HAS_PADDING) && q_full && kv_full &&
          (kv0 + 63 <= q0) &&
          ((!IS_SLIDING) || ((q0 + 63) - kv0 < eff_ext));

      if (interior) {
        if (is_near) {
          #pragma unroll
          for (int sg = 0; sg < 8; ++sg) {
            int qi0 = sg * 8 + 2 * t;
            int qi1 = qi0 + 1;
            float lse0 = ld_sf32(sl + qi0 * 4u);
            float lse1 = ld_sf32(sl + qi1 * 4u);
            float s00 = fmaf(bf16u16_to_f32(ld_s16(my_sU + 2u + uint32_t(qi0 * kUStride + qi0 + 64 - r0) * 2u)), kLog2e, st_acc[4 * sg + 0]);
            float s01 = fmaf(bf16u16_to_f32(ld_s16(my_sU + 2u + uint32_t(qi1 * kUStride + qi1 + 64 - r0) * 2u)), kLog2e, st_acc[4 * sg + 1]);
            float s80 = fmaf(bf16u16_to_f32(ld_s16(my_sU + 2u + uint32_t(qi0 * kUStride + qi0 + 64 - r8) * 2u)), kLog2e, st_acc[4 * sg + 2]);
            float s81 = fmaf(bf16u16_to_f32(ld_s16(my_sU + 2u + uint32_t(qi1 * kUStride + qi1 + 64 - r8) * 2u)), kLog2e, st_acc[4 * sg + 3]);
            st_acc[4 * sg + 0] = fast_exp2(s00 - lse0);
            st_acc[4 * sg + 1] = fast_exp2(s01 - lse1);
            st_acc[4 * sg + 2] = fast_exp2(s80 - lse0);
            st_acc[4 * sg + 3] = fast_exp2(s81 - lse1);
          }
        } else {
          #pragma unroll
          for (int sg = 0; sg < 8; ++sg) {
            int qi0 = sg * 8 + 2 * t;
            float lse0 = ld_sf32(sl + qi0 * 4u);
            float lse1 = ld_sf32(sl + (qi0 + 1) * 4u);
            st_acc[4 * sg + 0] = fast_exp2(st_acc[4 * sg + 0] - lse0);
            st_acc[4 * sg + 1] = fast_exp2(st_acc[4 * sg + 1] - lse1);
            st_acc[4 * sg + 2] = fast_exp2(st_acc[4 * sg + 2] - lse0);
            st_acc[4 * sg + 3] = fast_exp2(st_acc[4 * sg + 3] - lse1);
          }
        }
      } else {
        #pragma unroll
        for (int sg = 0; sg < 8; ++sg) {
          int qi0 = sg * 8 + 2 * t;
          int qi1 = qi0 + 1;
          float lse0 = ld_sf32(sl + qi0 * 4u);
          float lse1 = ld_sf32(sl + qi1 * 4u);
          float s00 = st_acc[4 * sg + 0];
          float s01 = st_acc[4 * sg + 1];
          float s80 = st_acc[4 * sg + 2];
          float s81 = st_acc[4 * sg + 3];
          if (is_near) {
            s00 = fmaf(bf16u16_to_f32(ld_s16(my_sU + 2u + uint32_t(qi0 * kUStride + qi0 + 64 - r0) * 2u)), kLog2e, s00);
            s01 = fmaf(bf16u16_to_f32(ld_s16(my_sU + 2u + uint32_t(qi1 * kUStride + qi1 + 64 - r0) * 2u)), kLog2e, s01);
            s80 = fmaf(bf16u16_to_f32(ld_s16(my_sU + 2u + uint32_t(qi0 * kUStride + qi0 + 64 - r8) * 2u)), kLog2e, s80);
            s81 = fmaf(bf16u16_to_f32(ld_s16(my_sU + 2u + uint32_t(qi1 * kUStride + qi1 + 64 - r8) * 2u)), kLog2e, s81);
          }
          int qm0 = q0 + qi0, qm1 = q0 + qi1;
          bool q0ok = (qm0 < S), q1ok = (qm1 < S);
          int fk0 = (HAS_FIRST_KEY && q0ok) ? first_key[int64_t(b) * S + qm0] : 0;
          int fk1 = (HAS_FIRST_KEY && q1ok) ? first_key[int64_t(b) * S + qm1] : 0;
          int d00 = qm0 - km0, d01 = qm1 - km0, d80 = qm0 - km8, d81 = qm1 - km8;
          bool ok00 = k0_ok && q0ok && (d00 >= 0) && (!IS_SLIDING || d00 < window) && (!HAS_FIRST_KEY || km0 >= fk0);
          bool ok01 = k0_ok && q1ok && (d01 >= 0) && (!IS_SLIDING || d01 < window) && (!HAS_FIRST_KEY || km0 >= fk1);
          bool ok80 = k8_ok && q0ok && (d80 >= 0) && (!IS_SLIDING || d80 < window) && (!HAS_FIRST_KEY || km8 >= fk0);
          bool ok81 = k8_ok && q1ok && (d81 >= 0) && (!IS_SLIDING || d81 < window) && (!HAS_FIRST_KEY || km8 >= fk1);
          st_acc[4 * sg + 0] = ok00 ? fast_exp2(s00 - lse0) : 0.0f;
          st_acc[4 * sg + 1] = ok01 ? fast_exp2(s01 - lse1) : 0.0f;
          st_acc[4 * sg + 2] = ok80 ? fast_exp2(s80 - lse0) : 0.0f;
          st_acc[4 * sg + 3] = ok81 ? fast_exp2(s81 - lse1) : 0.0f;
        }
      }

      // Issue dV += P^T @ dO; drain hoisted dP^T via wait<1>() so dS^T math overlaps dV WGMMA!
      uint32_t pt[4][4];
      pack_s32_to_p4x4(st_acc, pt);
      pin_p4x4(pt);
      fence_f32(dv, 64);
      mma_pv_64x64x128(dv, pt, sdo);
      wgmma_wait<1>();
      fence_f32(dpt, 32);

      // dS^T = P^T * (dP^T - delta[q])
      #pragma unroll
      for (int sg = 0; sg < 8; ++sg) {
        int qi0 = sg * 8 + 2 * t;
        float del0 = ld_sf32(sd + qi0 * 4u);
        float del1 = ld_sf32(sd + (qi0 + 1) * 4u);
        dpt[4 * sg + 0] = st_acc[4 * sg + 0] * (dpt[4 * sg + 0] - del0);
        dpt[4 * sg + 1] = st_acc[4 * sg + 1] * (dpt[4 * sg + 1] - del1);
        dpt[4 * sg + 2] = st_acc[4 * sg + 2] * (dpt[4 * sg + 2] - del0);
        dpt[4 * sg + 3] = st_acc[4 * sg + 3] * (dpt[4 * sg + 3] - del1);
      }
      wgmma_wait<0>();
      pin_p4x4(pt);
      pack_s32_to_p4x4(dpt, pt);
      pin_p4x4(pt);
      fence_f32(dk, 64);
      mma_pv_64x64x128(dk, pt, sq);
      wgmma_wait<0>();
      pin_p4x4(pt);
      if (lane == 0) mbar_arrive(ebar + stage * 8u);
    }

    // Wait for BOTH consumer WGs to finish reading sK/sV/sQ before reusing sK_u32 as reduction scratch!
    bar_sync<1, 256>();
    const uint32_t red_dk = sK_u32; // reuse sK+sV+sQ (64KB fp32 = 64*128*4 * 2!)
    const uint32_t red_dv = red_dk + 32768u;
    if (c_wg == 1) {
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        int col = i * 8 + 2 * t;
        st_sf32(red_dk + uint32_t(r0 * 128 + col)     * 4u, dk[4 * i + 0]);
        st_sf32(red_dk + uint32_t(r0 * 128 + col + 1) * 4u, dk[4 * i + 1]);
        st_sf32(red_dk + uint32_t(r8 * 128 + col)     * 4u, dk[4 * i + 2]);
        st_sf32(red_dk + uint32_t(r8 * 128 + col + 1) * 4u, dk[4 * i + 3]);
        st_sf32(red_dv + uint32_t(r0 * 128 + col)     * 4u, dv[4 * i + 0]);
        st_sf32(red_dv + uint32_t(r0 * 128 + col + 1) * 4u, dv[4 * i + 1]);
        st_sf32(red_dv + uint32_t(r8 * 128 + col)     * 4u, dv[4 * i + 2]);
        st_sf32(red_dv + uint32_t(r8 * 128 + col + 1) * 4u, dv[4 * i + 3]);
      }
    }
    bar_sync<1, 256>();
    if (c_wg == 0) {
      __nv_bfloat16* dkb = dK + int64_t(b) * sk_b + int64_t(h_kv) * sk_h;
      __nv_bfloat16* dvb = dV + int64_t(b) * sv_b + int64_t(h_kv) * sv_h;
      const bool r0_in = (km0 < S), r8_in = (km8 < S);
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        int col = i * 8 + 2 * t;
        float k00 = (dk[4 * i + 0] + ld_sf32(red_dk + uint32_t(r0 * 128 + col)     * 4u)) * scaling;
        float k01 = (dk[4 * i + 1] + ld_sf32(red_dk + uint32_t(r0 * 128 + col + 1) * 4u)) * scaling;
        float k80 = (dk[4 * i + 2] + ld_sf32(red_dk + uint32_t(r8 * 128 + col)     * 4u)) * scaling;
        float k81 = (dk[4 * i + 3] + ld_sf32(red_dk + uint32_t(r8 * 128 + col + 1) * 4u)) * scaling;
        float v00 = dv[4 * i + 0] + ld_sf32(red_dv + uint32_t(r0 * 128 + col)     * 4u);
        float v01 = dv[4 * i + 1] + ld_sf32(red_dv + uint32_t(r0 * 128 + col + 1) * 4u);
        float v80 = dv[4 * i + 2] + ld_sf32(red_dv + uint32_t(r8 * 128 + col)     * 4u);
        float v81 = dv[4 * i + 3] + ld_sf32(red_dv + uint32_t(r8 * 128 + col + 1) * 4u);
        if (r0_in) {
          *reinterpret_cast<uint32_t*>(dkb + int64_t(km0) * sk_s + col) = pack_bf16x2(k00, k01);
          *reinterpret_cast<uint32_t*>(dvb + int64_t(km0) * sv_s + col) = pack_bf16x2(v00, v01);
        }
        if (r8_in) {
          *reinterpret_cast<uint32_t*>(dkb + int64_t(km8) * sk_s + col) = pack_bf16x2(k80, k81);
          *reinterpret_cast<uint32_t*>(dvb + int64_t(km8) * sv_s + col) = pack_bf16x2(v80, v81);
        }
      }
    }
  }
}

// ============================================================================
// 3. SM90a Warp-Specialized FA3 BWD_DQ_DRS (BM=64 per CTA or 128=2 WGs, BN=64)
//    Fuses drs[64, 16] += U_ds[64, 128] @ rp_slice[128, 16] directly in 8 FP32 regs!
//    Deletes db_view + _drs_from_dbskew completely!
// ============================================================================

template <int STAGES, bool IS_SLIDING, bool HAS_FIRST_KEY, bool HAS_PADDING, bool WRITE_DRS>
__global__ __launch_bounds__(384, 1)
void sm90_fa3_bwd_dq_drs_kernel(
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __nv_bfloat16* __restrict__ Q,        // [B, H, S, 128]
    const __nv_bfloat16* __restrict__ dO,       // [B, S, H, 128] or [B, H, S, 128]
    const __nv_bfloat16* __restrict__ RS,       // [B, S, H, 16]
    const __nv_bfloat16* __restrict__ RP_core,  // [(EXTENT+256)/8, 2, 8, 8] bf16 (K-major for U)
    const __nv_bfloat16* __restrict__ RP_mn,    // [(EXTENT+256)/8, 2, 8, 8] bf16 (MN-major for drs: same bytes!)
    const float* __restrict__ LSE,              // [B, H, S]
    const float* __restrict__ Delta,            // [B, H, S]
    const int32_t* __restrict__ first_key,      // [B, S]
    const int8_t* __restrict__ valid_kv,        // [B, S]
    __nv_bfloat16* __restrict__ dQ,             // [B, H, S, 128]
    __nv_bfloat16* __restrict__ dRS,            // [B, S, H, 16]
    int S, int H, int H_kv, int group_size, int extent, int window,
    int64_t sq_b, int64_t sq_h, int64_t sq_s,
    int64_t sdo_b, int64_t sdo_h, int64_t sdo_s,
    int64_t srs_b, int64_t srs_s, int64_t srs_h,
    float scaling, float qk_scale_log2)
{
  // Grid: (cdiv(S, 128) * group_size, B * H_kv)  [2 consumer WGs share K/V/RP!]
  const int n_qblks = (S + 127) >> 7;
  const int pid0 = blockIdx.x;
  const int bh_kv = blockIdx.y;
  const int q_blk_raw = pid0 / group_size;
  const int g_idx = pid0 - q_blk_raw * group_size;
  const int q_blk = n_qblks - 1 - q_blk_raw; // LPT causal order
  const int b = bh_kv / H_kv;
  const int h_kv = bh_kv - b * H_kv;
  const int h_q = h_kv * group_size + g_idx;
  const int q0_cta = q_blk * 128;

  // SMEM:
  //   sQ[2][16KB] + sdO[2][16KB] = 64 KB
  //   sK[ST][16KB] + sV[ST][16KB] + sRP[ST][6KB] = ST * 38 KB (ST=3 -> 114 KB)
  //   sU[2][17408B] = 34.8 KB (reused as sU_ds[64, 128] = 16KB!)
  //   bars + meta = 1 KB -> Total = 213.8 KB <= 227 KB!
  constexpr uint32_t kKVBytes = 16384u;
  constexpr uint32_t kRPBytes = 6144u;
  constexpr uint32_t kUBytes  = 17408u;

  extern __shared__ char smem_raw[];
  const uint32_t base = (to_smem_u32(smem_raw) + 1023u) & ~1023u;
  const uint32_t sQ_base  = base;
  const uint32_t sdO_base = sQ_base + 2u * kKVBytes;
  const uint32_t sK_base  = sdO_base + 2u * kKVBytes;
  const uint32_t sV_base  = sK_base + STAGES * kKVBytes;
  const uint32_t sRP_base = sV_base + STAGES * kKVBytes;
  const uint32_t sU_base  = (sRP_base + STAGES * kRPBytes + 127u) & ~127u;
  const uint32_t fbar     = sU_base + 2u * kUBytes;
  const uint32_t ebar     = fbar + STAGES * 8u;
  const uint32_t meta_s   = ebar + STAGES * 8u;

  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int ltid = tid & 127;

  if (tid < STAGES) {
    mbar_init(fbar + tid * 8u, 1);
    mbar_init(ebar + tid * 8u, 8);
  }
  if constexpr (HAS_FIRST_KEY) {
    if (tid < 128) {
      int qm = q0_cta + tid;
      st_s32(meta_s + 4u + uint32_t(tid) * 4u, uint32_t((qm < S) ? first_key[int64_t(b) * S + qm] : S));
    }
  }
  __syncthreads();

  int lo_cta = IS_SLIDING ? max(0, q0_cta - (window - 1)) : 0;
  if constexpr (HAS_FIRST_KEY) {
    if (tid == 0) {
      int mn = S, lim = min(128, S - q0_cta);
      for (int i = 0; i < lim; ++i) {
        int v = int(ld_s32(meta_s + 4u + uint32_t(i) * 4u));
        if (v < mn) mn = v;
      }
      st_s32(meta_s, uint32_t((max(lo_cta, mn) >> 6) << 6));
    }
    __syncthreads();
    lo_cta = int(ld_s32(meta_s));
  } else {
    lo_cta = (lo_cta >> 6) << 6;
  }
  const int hi_cta = min(S, q0_cta + 128);
  const int n_kv_tiles = (lo_cta < hi_cta) ? ((hi_cta - lo_cta + 63) >> 6) : 0;

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (ltid != 0) return;
    const int kv_row_base = bh_kv * S;
    int stage = 0, ep = 1;
    for (int it = 0; it < n_kv_tiles; ++it) {
      int kv0 = lo_cta + it * 64;
      if (it >= STAGES) mbar_wait(ebar + stage * 8u, ep);
      uint32_t sk = sK_base + stage * kKVBytes;
      uint32_t sv = sV_base + stage * kKVBytes;
      uint32_t fb = fbar + stage * 8u;
      bool need_rp = (q0_cta - kv0 <= extent);
      uint32_t tx = 2u * kKVBytes;
      if (need_rp) {
        int d0 = q0_cta - kv0 + 64, d_max = extent + 256;
        uint32_t srp = sRP_base + stage * kRPBytes;
        for (int c = 0; c < 3; ++c) {
          int dc = d0 + c * 64;
          if (dc >= 0 && dc + 64 <= d_max) tx += 2048u;
        }
        mbar_expect_tx(fb, tx);
        for (int c = 0; c < 3; ++c) {
          int dc = d0 + c * 64;
          if (dc >= 0 && dc + 64 <= d_max) {
            cp_bulk_1d(srp + c * 2048u, RP_core + int64_t(dc) * 16, fb, 2048u);
          }
        }
      } else {
        mbar_expect_tx(fb, tx);
      }
      tma_2d(sk,         &tma_k, fb, 0,  kv_row_base + kv0);
      tma_2d(sk + 8192u, &tma_k, fb, 64, kv_row_base + kv0);
      tma_2d(sv,         &tma_v, fb, 0,  kv_row_base + kv0);
      tma_2d(sv + 8192u, &tma_v, fb, 64, kv_row_base + kv0);
      mbar_arrive(fb);
      if (++stage == STAGES) { stage = 0; ep = (it + 1 >= STAGES) ? (ep ^ 1) : 0; }
    }
  } else {
    setmaxnreg_inc<240>();
    const int c_wg = wg - 1;
    const int q0 = q0_cta + c_wg * 64;
    const int warp = ltid >> 5;
    const int lane = ltid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = warp * 16 + g;
    const int r8 = r0 + 8;
    const int qm0 = q0 + r0;
    const int qm8 = q0 + r8;
    const bool q0_ok = (qm0 < S), q8_ok = (qm8 < S);
    const uint32_t my_sQ  = sQ_base  + uint32_t(c_wg) * kKVBytes;
    const uint32_t my_sdO = sdO_base + uint32_t(c_wg) * kKVBytes;
    const uint32_t my_sU  = sU_base  + uint32_t(c_wg) * kUBytes;

    load_64x128_sw128(my_sQ,  Q  + int64_t(b) * sq_b  + int64_t(h_q) * sq_h,  sq_s,  q0, S, ltid);
    load_64x128_sw128(my_sdO, dO + int64_t(b) * sdo_b + int64_t(h_q) * sdo_h, sdo_s, q0, S, ltid);
    cp_async_commit_wait0();
    fence_proxy_async();
    if (c_wg == 0) bar_sync<2, 128>(); else bar_sync<3, 128>();

    const __nv_bfloat16* rs_head = RS + int64_t(b) * srs_b + int64_t(h_q) * srs_h;
    uint32_t rs0 = 0u, rs1 = 0u, rs2 = 0u, rs3 = 0u;
    if (q0_ok) {
      const __nv_bfloat16* p = rs_head + int64_t(qm0) * srs_s;
      rs0 = *reinterpret_cast<const uint32_t*>(p + 2 * t);
      rs2 = *reinterpret_cast<const uint32_t*>(p + 8 + 2 * t);
    }
    if (q8_ok) {
      const __nv_bfloat16* p = rs_head + int64_t(qm8) * srs_s;
      rs1 = *reinterpret_cast<const uint32_t*>(p + 2 * t);
      rs3 = *reinterpret_cast<const uint32_t*>(p + 8 + 2 * t);
    }
    const int64_t l_off = (int64_t(b) * H + h_q) * S;
    const float lse0 = q0_ok ? LSE[l_off + qm0] : 0.0f;
    const float lse8 = q8_ok ? LSE[l_off + qm8] : 0.0f;
    const float del0 = q0_ok ? Delta[l_off + qm0] : 0.0f;
    const float del8 = q8_ok ? Delta[l_off + qm8] : 0.0f;

    int fk0 = 0, fk8 = 0, max_fk_wg = 0, min_fk_wg = 0;
    if constexpr (HAS_FIRST_KEY) {
      fk0 = int(ld_s32(meta_s + 4u + uint32_t(c_wg * 64 + r0) * 4u));
      fk8 = int(ld_s32(meta_s + 4u + uint32_t(c_wg * 64 + r8) * 4u));
      int mx = 0, mn = S, lim = min(64, max(0, S - q0));
      for (int i = 0; i < lim; ++i) {
        int v = int(ld_s32(meta_s + 4u + uint32_t(c_wg * 64 + i) * 4u));
        if (v > mx) mx = v;
        if (v < mn) mn = v;
      }
      max_fk_wg = mx; min_fk_wg = mn;
    }

    float dq[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) dq[i] = 0.0f;
    float drs[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) drs[i] = 0.0f;

    const int eff_ext = IS_SLIDING ? min(extent, window) : extent;
    const int wg_lo = IS_SLIDING ? max(0, q0 - (window - 1)) : 0;
    const int wg_hi = min(S, q0 + 64);

    int stage = 0, fp = 0;
    for (int it = 0; it < n_kv_tiles; ++it) {
      const int kv0 = lo_cta + it * 64;
      mbar_wait(fbar + stage * 8u, fp);
      const bool skip_tile = (q0 >= S) || (kv0 >= wg_hi) || (kv0 + 63 < wg_lo) ||
                             (HAS_FIRST_KEY && (kv0 + 63 < min_fk_wg));
      if (skip_tile) {
        if (lane == 0) mbar_arrive(ebar + stage * 8u);
        if (++stage == STAGES) { stage = 0; fp ^= 1; }
        continue;
      }

      const uint32_t sk  = sK_base  + stage * kKVBytes;
      const uint32_t sv  = sV_base  + stage * kKVBytes;
      const uint32_t srp = sRP_base + stage * kRPBytes + uint32_t(c_wg) * 2048u;
      const bool is_near = (q0 - (kv0 + 63) < extent);

      float qk[32], dp[32];
      if (is_near) {
        // Overlap U_0 store behind Q@K^T, and U_1 store + bias add + exp2 behind dO@V^T!
        float u[32];
        wgmma_fence();
        wgmma_rs_kk_64(u, rs0, rs1, rs2, rs3, desc_core_k16(srp), 0);
        wgmma_commit();
        mma_64x128_64x128_t(qk, my_sQ, sk);
        wgmma_wait<1>();
        fence_f32(u, 32);
        store_u_half(my_sU, u, r0, r8, t, 0);
        wgmma_fence();
        wgmma_rs_kk_64(u, rs0, rs1, rs2, rs3, desc_core_k16(srp + 2048u), 0);
        wgmma_commit();
        mma_64x128_64x128_t(dp, my_sdO, sv);
        wgmma_wait<1>(); // qk and u1 complete; dp = dO@V^T continues asynchronously!
        fence_f32(u, 32);
        store_u_half(my_sU, u, r0, r8, t, 64);
        __syncwarp(0xFFFFFFFFu);
      } else {
        mma_64x128_64x128_t(qk, my_sQ, sk);
        mma_64x128_64x128_t(dp, my_sdO, sv);
        wgmma_wait<1>();
      }
      fence_f32(qk, 32);

      #pragma unroll
      for (int i = 0; i < 32; ++i) qk[i] *= qk_scale_log2;
      if (is_near) {
        add_skew_rb_to_qk(qk, my_sU, r0, r8, t, kLog2e);
      }

      const bool kv_full = (kv0 + 64 <= S);
      const bool q_full = (q0 + 64 <= S);
      const bool interior =
          ((!HAS_FIRST_KEY) || (kv0 >= max_fk_wg)) &&
          (!HAS_PADDING) && kv_full && q_full &&
          (kv0 + 63 <= q0) &&
          ((!IS_SLIDING) || ((q0 + 63) - kv0 < eff_ext));

      if (interior) {
        #pragma unroll
        for (int sg = 0; sg < 8; ++sg) {
          qk[4 * sg + 0] = fast_exp2(qk[4 * sg + 0] - lse0);
          qk[4 * sg + 1] = fast_exp2(qk[4 * sg + 1] - lse0);
          qk[4 * sg + 2] = fast_exp2(qk[4 * sg + 2] - lse8);
          qk[4 * sg + 3] = fast_exp2(qk[4 * sg + 3] - lse8);
        }
      } else {
        #pragma unroll
        for (int sg = 0; sg < 8; ++sg) {
          int k0 = kv0 + sg * 8 + 2 * t, k1 = k0 + 1;
          bool v0ok = (k0 < S) && (!HAS_PADDING || valid_kv[int64_t(b) * S + k0] != 0);
          bool v1ok = (k1 < S) && (!HAS_PADDING || valid_kv[int64_t(b) * S + k1] != 0);
          int d00 = qm0 - k0, d01 = qm0 - k1, d80 = qm8 - k0, d81 = qm8 - k1;
          bool ok00 = q0_ok && v0ok && (d00 >= 0) && (!IS_SLIDING || d00 < window) && (!HAS_FIRST_KEY || k0 >= fk0);
          bool ok01 = q0_ok && v1ok && (d01 >= 0) && (!IS_SLIDING || d01 < window) && (!HAS_FIRST_KEY || k1 >= fk0);
          bool ok80 = q8_ok && v0ok && (d80 >= 0) && (!IS_SLIDING || d80 < window) && (!HAS_FIRST_KEY || k0 >= fk8);
          bool ok81 = q8_ok && v1ok && (d81 >= 0) && (!IS_SLIDING || d81 < window) && (!HAS_FIRST_KEY || k1 >= fk8);
          qk[4 * sg + 0] = ok00 ? fast_exp2(qk[4 * sg + 0] - lse0) : 0.0f;
          qk[4 * sg + 1] = ok01 ? fast_exp2(qk[4 * sg + 1] - lse0) : 0.0f;
          qk[4 * sg + 2] = ok80 ? fast_exp2(qk[4 * sg + 2] - lse8) : 0.0f;
          qk[4 * sg + 3] = ok81 ? fast_exp2(qk[4 * sg + 3] - lse8) : 0.0f;
        }
      }
      wgmma_wait<0>(); // dO@V^T ready
      fence_f32(dp, 32);
      #pragma unroll
      for (int sg = 0; sg < 8; ++sg) {
        dp[4 * sg + 0] = qk[4 * sg + 0] * (dp[4 * sg + 0] - del0);
        dp[4 * sg + 1] = qk[4 * sg + 1] * (dp[4 * sg + 1] - del0);
        dp[4 * sg + 2] = qk[4 * sg + 2] * (dp[4 * sg + 2] - del8);
        dp[4 * sg + 3] = qk[4 * sg + 3] * (dp[4 * sg + 3] - del8);
      }

      uint32_t ds_p[4][4];
      pack_s32_to_p4x4(dp, ds_p);
      pin_p4x4(ds_p);
      fence_f32(dq, 64);
      mma_pv_64x64x128(dq, ds_p, sk);

      // Accumulate drs[64, 16] += U_ds[64, 128] @ rp_slice[128, 16] with warp-local rows (0 bar.sync!)
      // and a single 8-WGMMA commit group overlapped with dq += dS @ K!
      if constexpr (WRITE_DRS) {
        if (is_near) {
          constexpr int kDStride = 136; // 272B = 17*16B per row -> 16B-aligned zeroing, 0 bank conflicts
          __syncwarp(0xFFFFFFFFu);
          uint4 z = make_uint4(0, 0, 0, 0);
          uint32_t row0_z = my_sU + uint32_t(r0 * kDStride) * 2u + uint32_t(t) * 16u;
          uint32_t row8_z = my_sU + uint32_t(r8 * kDStride) * 2u + uint32_t(t) * 16u;
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            st_s128(row0_z + uint32_t(i) * 64u, z);
            st_s128(row8_z + uint32_t(i) * 64u, z);
          }
          __syncwarp(0xFFFFFFFFu);
          #pragma unroll
          for (int sg = 0; sg < 8; ++sg) {
            int j0 = sg * 8 + 2 * t;
            uint32_t p0 = ds_p[sg >> 1][(sg & 1) << 1];
            uint32_t p8 = ds_p[sg >> 1][((sg & 1) << 1) | 1];
            st_s16(my_sU + uint32_t(r0 * kDStride + r0 + 64 - j0) * 2u, uint16_t(p0 & 0xFFFFu));
            st_s16(my_sU + uint32_t(r0 * kDStride + r0 + 63 - j0) * 2u, uint16_t(p0 >> 16));
            st_s16(my_sU + uint32_t(r8 * kDStride + r8 + 64 - j0) * 2u, uint16_t(p8 & 0xFFFFu));
            st_s16(my_sU + uint32_t(r8 * kDStride + r8 + 63 - j0) * 2u, uint16_t(p8 >> 16));
          }
          __syncwarp(0xFFFFFFFFu);
          fence_f32(drs, 8);
          uint32_t ua[8][4];
          #pragma unroll
          for (int ks = 0; ks < 8; ++ks) {
            int c0 = ks * 16;
            ua[ks][0] = ld_s32(my_sU + uint32_t(r0 * kDStride + c0 + 2 * t) * 2u);
            ua[ks][1] = ld_s32(my_sU + uint32_t(r8 * kDStride + c0 + 2 * t) * 2u);
            ua[ks][2] = ld_s32(my_sU + uint32_t(r0 * kDStride + c0 + 8 + 2 * t) * 2u);
            ua[ks][3] = ld_s32(my_sU + uint32_t(r8 * kDStride + c0 + 8 + 2 * t) * 2u);
          }
          #pragma unroll
          for (int ks = 0; ks < 8; ++ks) {
            asm volatile("" : "+r"(ua[ks][0]), "+r"(ua[ks][1]), "+r"(ua[ks][2]), "+r"(ua[ks][3]));
          }
          wgmma_fence();
          #pragma unroll
          for (int ks = 0; ks < 8; ++ks) {
            wgmma_rs_mn_16(drs, ua[ks][0], ua[ks][1], ua[ks][2], ua[ks][3], desc_core_mn16(srp + uint32_t(ks) * 512u));
          }
          wgmma_commit();
          wgmma_wait<0>();
          #pragma unroll
          for (int ks = 0; ks < 8; ++ks) {
            asm volatile("" : "+r"(ua[ks][0]), "+r"(ua[ks][1]), "+r"(ua[ks][2]), "+r"(ua[ks][3]));
          }
          pin_p4x4(ds_p);
        } else {
          wgmma_wait<0>();
          pin_p4x4(ds_p);
        }
      } else {
        wgmma_wait<0>();
        pin_p4x4(ds_p);
      }
      if (lane == 0) mbar_arrive(ebar + stage * 8u);
      if (++stage == STAGES) { stage = 0; fp ^= 1; }
    }

    if (q0 >= S) return;
    __nv_bfloat16* dqb = dQ + int64_t(b) * sq_b + int64_t(h_q) * sq_h;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      int col = i * 8 + 2 * t;
      if (q0_ok) *reinterpret_cast<uint32_t*>(dqb + int64_t(qm0) * sq_s + col) =
          pack_bf16x2(dq[4 * i + 0] * scaling, dq[4 * i + 1] * scaling);
      if (q8_ok) *reinterpret_cast<uint32_t*>(dqb + int64_t(qm8) * sq_s + col) =
          pack_bf16x2(dq[4 * i + 2] * scaling, dq[4 * i + 3] * scaling);
    }
    if constexpr (WRITE_DRS) {
      __nv_bfloat16* drsb = dRS + int64_t(b) * srs_b + int64_t(h_q) * srs_h;
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        int col = i * 8 + 2 * t;
        if (q0_ok) *reinterpret_cast<uint32_t*>(drsb + int64_t(qm0) * srs_s + col) =
            pack_bf16x2(drs[4 * i + 0], drs[4 * i + 1]);
        if (q8_ok) *reinterpret_cast<uint32_t*>(drsb + int64_t(qm8) * srs_s + col) =
            pack_bf16x2(drs[4 * i + 2], drs[4 * i + 3]);
      }
    }
  }
}

// 4. Fast vectorized uint4 bwd_prep kernel (HEAD_DIM=128: 16 threads x 8 bf16 = 1 row, 16 rows/CTA)
template <bool WRITE_DSINK>
__global__ __launch_bounds__(256)
void sm90_fa3_bwd_prep_kernel(
    const __nv_bfloat16* __restrict__ Out,
    const __nv_bfloat16* __restrict__ dO,
    const float* __restrict__ LSE,
    const __nv_bfloat16* __restrict__ Sinks,
    float* __restrict__ Delta,
    __nv_bfloat16* __restrict__ dSinks,
    int B, int S, int H,
    int64_t ss_b, int64_t ss_h, int64_t ss_s,
    int64_t sds_b, int64_t sds_h, int64_t sds_s)
{
  const int row_id = blockIdx.x * 16 + (threadIdx.x >> 4);
  const int lane16 = threadIdx.x & 15;
  const int total_rows = B * S * H;
  if (row_id >= total_rows) return;
  const int h = row_id % H;
  const int bs = row_id / H;
  const int s = bs % S;
  const int b = bs / S;
  const int64_t base128 = int64_t(row_id) * 128 + lane16 * 8;
  uint4 vo = *reinterpret_cast<const uint4*>(Out + base128);
  uint4 vd = *reinterpret_cast<const uint4*>(dO + base128);
  float acc = 0.0f;
  auto accum2 = [&](uint32_t a, uint32_t b2) {
    float a0 = __uint_as_float(a << 16), a1 = __uint_as_float(a & 0xFFFF0000u);
    float b0 = __uint_as_float(b2 << 16), b1 = __uint_as_float(b2 & 0xFFFF0000u);
    acc = fmaf(a0, b0, fmaf(a1, b1, acc));
  };
  accum2(vo.x, vd.x); accum2(vo.y, vd.y); accum2(vo.z, vd.z); accum2(vo.w, vd.w);
  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
  if (lane16 == 0) {
    const int64_t l_idx = (int64_t(b) * H + h) * S + s;
    Delta[l_idx] = acc;
    if constexpr (WRITE_DSINK) {
      float sk = __bfloat162float(Sinks[int64_t(b) * ss_b + int64_t(h) * ss_h + int64_t(s) * ss_s]);
      float ps = fast_exp2(sk * kLog2e - LSE[l_idx]);
      dSinks[int64_t(b) * sds_b + int64_t(h) * sds_h + int64_t(s) * sds_s] = __float2bfloat16(-ps * acc);
    }
  }
}

// === HOST ===
static inline void encode_tma_kv(CUtensorMap* out, const void* ptr, int total_rows) {
  cuuint64_t gdim[2] = {128u, cuuint64_t(total_rows)};
  cuuint64_t gstr[1] = {256u}; // 128 bf16 = 256B
  cuuint32_t bdim[2] = {64u, 64u};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = cuTensorMapEncodeTiled(
      out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr),
      gdim, gstr, bdim, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled(KV) failed: ", int(r));
}

static inline void encode_tma_bf16_3d(
    CUtensorMap* out, const void* ptr,
    uint64_t d0, uint64_t d1, uint64_t d2,
    uint64_t s1_bytes, uint64_t s2_bytes,
    uint32_t b0, uint32_t b1, CUtensorMapSwizzle swz) {
  cuuint64_t gdim[3] = {cuuint64_t(d0), cuuint64_t(d1), cuuint64_t(d2)};
  cuuint64_t gstr[2] = {cuuint64_t(s1_bytes), cuuint64_t(s2_bytes)};
  cuuint32_t bdim[3] = {b0, b1, 1u};
  cuuint32_t estr[3] = {1u, 1u, 1u};
  CUresult r = cuTensorMapEncodeTiled(
      out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr),
      gdim, gstr, bdim, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled(3D) failed: ", int(r));
}

template <typename K>
static inline void ensure_smem(K kernel, int dev, size_t bytes, uint64_t& mask, std::mutex& mu) {
  uint64_t bit = (dev < 64) ? (1ull << dev) : 0ull;
  if (bit == 0ull || (mask & bit) == 0ull) {
    std::lock_guard<std::mutex> lk(mu);
    if (bit == 0ull || (mask & bit) == 0ull) {
      cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes));
      TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute(fa3) failed: ", cudaGetErrorString(e), " bytes=", bytes);
      mask |= bit;
    }
  }
}

void fa3_fwd(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    torch::Tensor RS, torch::Tensor RP_core, torch::Tensor Sinks,
    c10::optional<torch::Tensor> first_key, c10::optional<torch::Tensor> valid_kv,
    torch::Tensor Out, torch::Tensor LSE,
    double scaling, int extent, int window, bool is_sliding) {
  const int B = Q.size(0), H = Q.size(1), S = Q.size(2), H_kv = K.size(1);
  const int gs = H / H_kv;
  const int dev = Q.device().index();
  CUtensorMap tk, tv;
  encode_tma_kv(&tk, K.data_ptr(), B * H_kv * S);
  encode_tma_kv(&tv, V.data_ptr(), B * H_kv * S);
  constexpr int ST = 4;
  constexpr size_t smem = 1024 + 2 * 16384 + ST * (2 * 16384 + 6144) + 128 + 2 * 17408 + ST * 32 + 1024;
  dim3 grid(((S + 127) >> 7) * gs, B * H_kv);
  auto st = c10::cuda::getCurrentCUDAStream(dev).stream();
  const bool hf = first_key.has_value();
  const bool hp = valid_kv.has_value();
  auto* qp = reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr());
  auto* rsp = reinterpret_cast<const __nv_bfloat16*>(RS.data_ptr());
  auto* rpp = reinterpret_cast<const __nv_bfloat16*>(RP_core.data_ptr());
  auto* sp = reinterpret_cast<const __nv_bfloat16*>(Sinks.data_ptr());
  auto* fkp = hf ? first_key->data_ptr<int32_t>() : nullptr;
  auto* vkp = hp ? valid_kv->data_ptr<int8_t>() : nullptr;
  auto* op = reinterpret_cast<__nv_bfloat16*>(Out.data_ptr());
  auto* lp = LSE.data_ptr<float>();
  const float qks = float(scaling) * kLog2e;
  const bool sink_bsh = (Sinks.size(1) == S && Sinks.size(2) == H && H != S);
  int64_t ssb = Sinks.stride(0), ssh = sink_bsh ? Sinks.stride(2) : Sinks.stride(1), sss = sink_bsh ? Sinks.stride(1) : Sinks.stride(2);

  #define DISPATCH_FWD(SL, HF, HP) do { \
    static uint64_t m = 0; static std::mutex mu; \
    auto k = sm90_fa3_fwd_kernel<ST, SL, HF, HP>; \
    ensure_smem(k, dev, smem, m, mu); \
    k<<<grid, 384, smem, st>>>(tk, tv, qp, rsp, rpp, sp, fkp, vkp, op, lp, \
      S, H, H_kv, gs, extent, window, \
      Q.stride(0), Q.stride(1), Q.stride(2), \
      RS.stride(0), RS.stride(1), RS.stride(2), \
      ssb, ssh, sss, Out.stride(0), Out.stride(1), Out.stride(2), qks); \
  } while (0)
  int key = (int(is_sliding) << 2) | (int(hf) << 1) | int(hp);
  switch (key) {
    case 0: DISPATCH_FWD(false, false, false); break;
    case 1: DISPATCH_FWD(false, false, true);  break;
    case 2: DISPATCH_FWD(false, true,  false); break;
    case 3: DISPATCH_FWD(false, true,  true);  break;
    case 4: DISPATCH_FWD(true,  false, false); break;
    case 5: DISPATCH_FWD(true,  false, true);  break;
    case 6: DISPATCH_FWD(true,  true,  false); break;
    default: DISPATCH_FWD(true, true,  true);  break;
  }
  #undef DISPATCH_FWD
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fa3_fwd failed: ", cudaGetErrorString(cudaGetLastError()));
}

void fa3_bwd_dkv(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor dO,
    torch::Tensor RS, torch::Tensor RP_core, torch::Tensor LSE, torch::Tensor Delta,
    c10::optional<torch::Tensor> first_key, c10::optional<torch::Tensor> doc_end,
    c10::optional<torch::Tensor> valid_kv,
    torch::Tensor dK, torch::Tensor dV,
    double scaling, int extent, int window, bool is_sliding) {
  const int B = Q.size(0), H = Q.size(1), S = Q.size(2), H_kv = K.size(1);
  const int gs = H / H_kv;
  const int dev = Q.device().index();
  constexpr int ST = 4;
  constexpr size_t smem = 1024 + 2 * 16384 + ST * (2 * 16384 + 2048 + 4096 + 512) + 128 + 2 * 17408 + ST * 16 + 256;
  dim3 grid((S + 63) >> 6, B * H_kv);
  auto st = c10::cuda::getCurrentCUDAStream(dev).stream();
  const bool hf = first_key.has_value();
  const bool hd = doc_end.has_value();
  const bool hp = valid_kv.has_value();
  // dO is [B, S, H, 128]
  int64_t sdob = dO.stride(0), sdoh = dO.stride(2), sdos = dO.stride(1);
  const float qks = float(scaling) * kLog2e;
  #define DISPATCH_DKV(SL, HF, HD, HP) do { \
    static uint64_t m = 0; static std::mutex mu; \
    auto k = sm90_fa3_bwd_dkv_kernel<ST, SL, HF, HD, HP>; \
    ensure_smem(k, dev, smem, m, mu); \
    k<<<grid, 384, smem, st>>>( \
      reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(K.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(V.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(dO.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(RS.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(RP_core.data_ptr()), \
      LSE.data_ptr<float>(), Delta.data_ptr<float>(), \
      hf ? first_key->data_ptr<int32_t>() : nullptr, \
      hd ? doc_end->data_ptr<int32_t>() : nullptr, \
      hp ? valid_kv->data_ptr<int8_t>() : nullptr, \
      reinterpret_cast<__nv_bfloat16*>(dK.data_ptr()), \
      reinterpret_cast<__nv_bfloat16*>(dV.data_ptr()), \
      S, H, H_kv, gs, extent, window, \
      Q.stride(0), Q.stride(1), Q.stride(2), \
      K.stride(0), K.stride(1), K.stride(2), \
      V.stride(0), V.stride(1), V.stride(2), \
      sdob, sdoh, sdos, RS.stride(0), RS.stride(1), RS.stride(2), float(scaling), qks); \
  } while (0)
  int dkv_key = (int(is_sliding) << 3) | (int(hf) << 2) | (int(hd) << 1) | int(hp);
  switch (dkv_key) {
    case 0:  DISPATCH_DKV(false, false, false, false); break;
    case 1:  DISPATCH_DKV(false, false, false, true);  break;
    case 2:  DISPATCH_DKV(false, false, true,  false); break;
    case 3:  DISPATCH_DKV(false, false, true,  true);  break;
    case 4:  DISPATCH_DKV(false, true,  false, false); break;
    case 5:  DISPATCH_DKV(false, true,  false, true);  break;
    case 6:  DISPATCH_DKV(false, true,  true,  false); break;
    case 7:  DISPATCH_DKV(false, true,  true,  true);  break;
    case 8:  DISPATCH_DKV(true,  false, false, false); break;
    case 9:  DISPATCH_DKV(true,  false, false, true);  break;
    case 10: DISPATCH_DKV(true,  false, true,  false); break;
    case 11: DISPATCH_DKV(true,  false, true,  true);  break;
    case 12: DISPATCH_DKV(true,  true,  false, false); break;
    case 13: DISPATCH_DKV(true,  true,  false, true);  break;
    case 14: DISPATCH_DKV(true,  true,  true,  false); break;
    default: DISPATCH_DKV(true,  true,  true,  true);  break;
  }
  #undef DISPATCH_DKV
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fa3_bwd_dkv failed: ", cudaGetErrorString(cudaGetLastError()));
}

void fa3_bwd_dq_drs(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor dO,
    torch::Tensor RS, torch::Tensor RP_core, torch::Tensor LSE, torch::Tensor Delta,
    c10::optional<torch::Tensor> first_key, c10::optional<torch::Tensor> valid_kv,
    torch::Tensor dQ, c10::optional<torch::Tensor> dRS,
    double scaling, int extent, int window, bool is_sliding) {
  const int B = Q.size(0), H = Q.size(1), S = Q.size(2), H_kv = K.size(1);
  const int gs = H / H_kv;
  const int dev = Q.device().index();
  CUtensorMap tk, tv;
  encode_tma_kv(&tk, K.data_ptr(), B * H_kv * S);
  encode_tma_kv(&tv, V.data_ptr(), B * H_kv * S);
  constexpr int ST = 3;
  constexpr size_t smem = 1024 + 4 * 16384 + ST * (2 * 16384 + 6144) + 128 + 2 * 17408 + ST * 16 + 1024;
  dim3 grid(((S + 127) >> 7) * gs, B * H_kv);
  auto st = c10::cuda::getCurrentCUDAStream(dev).stream();
  const bool hf = first_key.has_value();
  const bool hp = valid_kv.has_value();
  const bool wr = dRS.has_value();
  int64_t sdob = dO.stride(0), sdoh = dO.stride(2), sdos = dO.stride(1);
  const float qks = float(scaling) * kLog2e;
  #define DISPATCH_DQ(SL, HF, HP, WR) do { \
    static uint64_t m = 0; static std::mutex mu; \
    auto k = sm90_fa3_bwd_dq_drs_kernel<ST, SL, HF, HP, WR>; \
    ensure_smem(k, dev, smem, m, mu); \
    k<<<grid, 384, smem, st>>>(tk, tv, \
      reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(dO.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(RS.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(RP_core.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(RP_core.data_ptr()), \
      LSE.data_ptr<float>(), Delta.data_ptr<float>(), \
      hf ? first_key->data_ptr<int32_t>() : nullptr, \
      hp ? valid_kv->data_ptr<int8_t>() : nullptr, \
      reinterpret_cast<__nv_bfloat16*>(dQ.data_ptr()), \
      wr ? reinterpret_cast<__nv_bfloat16*>(dRS->data_ptr()) : nullptr, \
      S, H, H_kv, gs, extent, window, \
      Q.stride(0), Q.stride(1), Q.stride(2), \
      sdob, sdoh, sdos, RS.stride(0), RS.stride(1), RS.stride(2), float(scaling), qks); \
  } while (0)
  if (wr && !hp) {
    if (is_sliding && hf)      DISPATCH_DQ(true,  true,  false, true);
    else if (is_sliding)       DISPATCH_DQ(true,  false, false, true);
    else if (hf)               DISPATCH_DQ(false, true,  false, true);
    else                       DISPATCH_DQ(false, false, false, true);
  } else if (wr) {
    if (is_sliding && hf)      DISPATCH_DQ(true,  true,  true,  true);
    else if (is_sliding)       DISPATCH_DQ(true,  false, true,  true);
    else if (hf)               DISPATCH_DQ(false, true,  true,  true);
    else                       DISPATCH_DQ(false, false, true,  true);
  } else if (!hp) {
    if (is_sliding && hf)      DISPATCH_DQ(true,  true,  false, false);
    else if (is_sliding)       DISPATCH_DQ(true,  false, false, false);
    else if (hf)               DISPATCH_DQ(false, true,  false, false);
    else                       DISPATCH_DQ(false, false, false, false);
  } else {
    if (is_sliding && hf)      DISPATCH_DQ(true,  true,  true,  false);
    else if (is_sliding)       DISPATCH_DQ(true,  false, true,  false);
    else if (hf)               DISPATCH_DQ(false, true,  true,  false);
    else                       DISPATCH_DQ(false, false, true,  false);
  }
  #undef DISPATCH_DQ
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fa3_bwd_dq_drs failed: ", cudaGetErrorString(cudaGetLastError()));
}

void fa3_bwd_prep(
    torch::Tensor Out, torch::Tensor dO, torch::Tensor LSE, torch::Tensor Sinks,
    torch::Tensor Delta, c10::optional<torch::Tensor> dSinks, bool sinks_is_bsh) {
  const int B = Out.size(0), S = Out.size(1), H = Out.size(2);
  const int total = B * S * H;
  if (total == 0) return;
  auto st = c10::cuda::getCurrentCUDAStream(Out.device().index()).stream();
  int64_t ssb = Sinks.stride(0);
  int64_t ssh = sinks_is_bsh ? Sinks.stride(2) : Sinks.stride(1);
  int64_t sss = sinks_is_bsh ? Sinks.stride(1) : Sinks.stride(2);
  int grid = (total + 15) >> 4;
  auto* op = reinterpret_cast<const __nv_bfloat16*>(Out.data_ptr());
  auto* dop = reinterpret_cast<const __nv_bfloat16*>(dO.data_ptr());
  auto* lp = LSE.data_ptr<float>();
  auto* sp = reinterpret_cast<const __nv_bfloat16*>(Sinks.data_ptr());
  auto* dp = Delta.data_ptr<float>();
  if (dSinks.has_value()) {
    int64_t sdsb = dSinks->stride(0);
    int64_t sdsh = sinks_is_bsh ? dSinks->stride(2) : dSinks->stride(1);
    int64_t sdss = sinks_is_bsh ? dSinks->stride(1) : dSinks->stride(2);
    sm90_fa3_bwd_prep_kernel<true><<<grid, 256, 0, st>>>(
        op, dop, lp, sp, dp, reinterpret_cast<__nv_bfloat16*>(dSinks->data_ptr()),
        B, S, H, ssb, ssh, sss, sdsb, sdsh, sdss);
  } else {
    sm90_fa3_bwd_prep_kernel<false><<<grid, 256, 0, st>>>(
        op, dop, lp, sp, dp, nullptr, B, S, H, ssb, ssh, sss, 0, 0, 0);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fa3_bwd_prep failed: ", cudaGetErrorString(cudaGetLastError()));
}

} // namespace halo_sm90_fa3

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fa3_fwd", &halo_sm90_fa3::fa3_fwd, "SM90a FA3 relative-bias forward");
  m.def("fa3_bwd_prep", &halo_sm90_fa3::fa3_bwd_prep, "SM90a FA3 vectorized bwd delta/dsinks prep");
  m.def("fa3_bwd_dkv", &halo_sm90_fa3::fa3_bwd_dkv, "SM90a FA3 relative-bias bwd dK/dV");
  m.def("fa3_bwd_dq_drs", &halo_sm90_fa3::fa3_bwd_dq_drs, "SM90a FA3 relative-bias bwd dQ/dRS");
}
