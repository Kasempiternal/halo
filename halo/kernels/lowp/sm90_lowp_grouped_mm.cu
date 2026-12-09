// SM90a (Hopper) v9 Unified RS-WGMMA Persistent Grouped GEMM for Native NVFP4 (W4A16) and MXFP8 (W8A16).
// Upgrades over v8 (directly fixing the 24-reg spilled FWD producer found in v8 NCU/SASS):
//   - Zero-spill 40-reg producer WG (TM=128: 40+2*232=504, TM=192: 40+3*152=496, TM=256: 32+4*112=480) with
//     pre-hoisted TMA byte pointers incremented sequentially inside an unroll(1) kt loop.
//   - Optional 4-consumer-warpgroup TM=256 tiles (640 threads, 2x intra-CTA X reuse in SMEM, exact divisor of 2304).
//   - Optional TM-contiguous FWD weight+scale layout (IS_CONTIG_W=true: single 4KB/6KB/8KB 1D TMA bulk copy per k64,
//     matching DGRAD's sequential streaming throughput!).
//   - Optional L2 evict-first cache hint on 1D TMA weight loads (keeps X pinned in L2 at small mu=64) and
//     selectable mbarrier.try_wait.parity suspend hint for empirical Hopper tuning.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <mutex>

namespace halo_sm90_lowp {

// --- Explicit shared-memory PTX helpers ---
__device__ __forceinline__ uint32_t to_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint16_t ld_s16(uint32_t addr) {
  uint16_t v;
  asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(addr));
  return v;
}
__device__ __forceinline__ uint32_t ld_s32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}
__device__ __forceinline__ uint2 ld_s64(uint32_t addr) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(addr));
  return v;
}
__device__ __forceinline__ uint4 ld_s128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}
__device__ __forceinline__ void st_s32(uint32_t addr, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(addr), "r"(v));
}

// --- Mbarrier & TMA Async Copy PTX ---
__device__ __forceinline__ void mbar_init_u32(uint32_t addr, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx_u32(uint32_t addr, uint32_t tx_bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(tx_bytes));
}
__device__ __forceinline__ void mbar_arrive_u32(uint32_t addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr));
}
template <bool USE_SUSPEND>
__device__ __forceinline__ void mbar_wait_parity_u32(uint32_t addr, int phase) {
  if constexpr (USE_SUSPEND) {
    asm volatile(
        "{\n.reg .pred P1;\nLAB_WAIT:\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, 0x989680;\n"
        "@!P1 bra.uni LAB_WAIT;\n}\n"
        :: "r"(addr), "r"(phase) : "memory");
  } else {
    asm volatile(
        "{\n.reg .pred P1;\nLAB_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra.uni LAB_WAIT;\n}\n"
        :: "r"(addr), "r"(phase) : "memory");
  }
}
__device__ __forceinline__ uint64_t make_l2_evict_first_policy() {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
}
template <bool EVICT_FIRST>
__device__ __forceinline__ void cp_async_bulk_1d(
    uint32_t saddr, const void* gptr, uint32_t bar_addr, uint32_t bytes, uint64_t policy) {
  if constexpr (EVICT_FIRST) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1], %2, [%3], %4;\n"
        :: "r"(saddr), "l"(gptr), "r"(bytes), "r"(bar_addr), "l"(policy) : "memory");
  } else {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%0], [%1], %2, [%3];\n"
        :: "r"(saddr), "l"(gptr), "r"(bytes), "r"(bar_addr) : "memory");
  }
}
__device__ __forceinline__ void tma_load_2d_u32(
    uint32_t saddr, const CUtensorMap* desc, uint32_t bar_addr, int32_t c0, int32_t c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(saddr), "l"(desc), "r"(bar_addr), "r"(c0), "r"(c1) : "memory");
}

// --- Register-budget, WGMMA, Barrier & Bit Helpers ---
template <int N_REGS>
__device__ __forceinline__ void setmaxnreg_dec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N_REGS));
}
template <int N_REGS>
__device__ __forceinline__ void setmaxnreg_inc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N_REGS));
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int BAR_ID, int THREADS>
__device__ __forceinline__ void named_bar_sync() {
  asm volatile("bar.sync %0, %1;\n" :: "n"(BAR_ID), "n"(THREADS) : "memory");
}
__device__ __forceinline__ uint32_t movmatrix_trans_b16(uint32_t a) {
  uint32_t d;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(d) : "r"(a));
  return d;
}
__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %1, %2;\n" : "=r"(d) : "r"(a), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t imad_shl_u32(uint32_t w, uint32_t mul) {
  uint32_t d;
  asm("mul.lo.u32 %0, %1, %2;\n" : "=r"(d) : "r"(w), "r"(mul));
  return d;
}
__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ uint64_t make_desc_sw128_u32(uint32_t saddr) {
  return uint64_t((saddr & 0x3FFFFu) >> 4) | (uint64_t(1) << 16) | (uint64_t(64) << 32) | (uint64_t(1) << 62);
}
__device__ __forceinline__ void fence_ra_regs(uint32_t ra[4][4]) {
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    asm volatile("" : "+r"(ra[i][0]), "+r"(ra[i][1]), "+r"(ra[i][2]), "+r"(ra[i][3]));
}
__device__ __forceinline__ void fence_acc_regs(float* d, int n) {
  #pragma unroll
  for (int i = 0; i < n; ++i) asm volatile("" : "+f"(d[i]));
}

// --- Zero-ALU exact E4M3FN -> BF16x2 conversions ---
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2_exact(uint16_t p16) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(p16));
  float f0, f1;
  asm("cvt.f32.f16 %0, %1;\n" : "=f"(f0) : "h"(uint16_t(h2 & 0xFFFFu)));
  asm("cvt.f32.f16 %0, %1;\n" : "=f"(f1) : "h"(uint16_t(h2 >> 16)));
  return pack_bf2(f0, f1);
}
__device__ __forceinline__ void e4m3x2_to_bf16_bcast_pow118(uint16_t p16, uint32_t& sr0, uint32_t& sr8) {
  const float kPow118 = __uint_as_float(0x7A800000u);
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(p16));
  float f0, f1;
  asm("cvt.f32.f16 %0, %1;\n" : "=f"(f0) : "h"(uint16_t(h2 & 0xFFFFu)));
  asm("cvt.f32.f16 %0, %1;\n" : "=f"(f1) : "h"(uint16_t(h2 >> 16)));
  f0 *= kPow118;
  f1 *= kPow118;
  sr0 = pack_bf2(f0, f0);
  sr8 = pack_bf2(f1, f1);
}
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2_pow118(uint16_t p16) {
  const float kPow118 = __uint_as_float(0x7A800000u);
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(p16));
  float f0, f1;
  asm("cvt.f32.f16 %0, %1;\n" : "=f"(f0) : "h"(uint16_t(h2 & 0xFFFFu)));
  asm("cvt.f32.f16 %0, %1;\n" : "=f"(f1) : "h"(uint16_t(h2 >> 16)));
  return pack_bf2(f0 * kPow118, f1 * kPow118);
}
__device__ __forceinline__ uint32_t e8m0_broadcast(uint8_t e) {
  uint32_t b = uint32_t(e) << 7;
  return b | (b << 16);
}
__device__ __forceinline__ uint32_t decode_e4m3_x2_scaled(uint16_t p16, uint32_t s2) {
  uint32_t bf2 = e4m3x2_to_bf16x2_exact(p16);
  uint32_t out;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(out) : "r"(bf2), "r"(s2));
  return out;
}

__device__ __forceinline__ uint32_t pack4_half_v2(uint32_t n0, uint32_t n2, uint32_t n1, uint32_t n3) {
  return (n0 & 7u) | ((n2 & 7u) << 3) | ((n1 & 7u) << 6) | ((n3 & 7u) << 9) |
         ((n2 >> 3) << 12) | ((n0 >> 3) << 13) | ((n3 >> 3) << 14) | ((n1 >> 3) << 15);
}
__device__ __forceinline__ void decode_e2m1_x8_v2_raw(
    uint32_t w, uint32_t& bf0, uint32_t& bf1, uint32_t& bf2, uint32_t& bf3) {
  constexpr uint32_t FULL = 0x81C081C0u;
  constexpr uint32_t MAG  = 0x01C001C0u;
  constexpr uint32_t SGN  = 0x80008000u;
  bf1 = w & FULL;
  bf2 = imad_shl_u32(w, 8u) & FULL;
  bf0 = lop3_and_or(imad_shl_u32(w, 64u), MAG, imad_shl_u32(w, 4u) & SGN);
  bf3 = lop3_and_or(w >> 3u,              MAG, imad_shl_u32(w, 2u) & SGN);
}
__device__ __forceinline__ uint32_t mul_bf2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

// --- Native SM90 RS-WGMMA Macros (N in {64, 96, 128, 192, 256}) ---
#define HALO_OUT16(b) \
  "+f"(d[(b)+0]),"+f"(d[(b)+1]),"+f"(d[(b)+2]),"+f"(d[(b)+3]), \
  "+f"(d[(b)+4]),"+f"(d[(b)+5]),"+f"(d[(b)+6]),"+f"(d[(b)+7]), \
  "+f"(d[(b)+8]),"+f"(d[(b)+9]),"+f"(d[(b)+10]),"+f"(d[(b)+11]), \
  "+f"(d[(b)+12]),"+f"(d[(b)+13]),"+f"(d[(b)+14]),"+f"(d[(b)+15])
#define HALO_OUT32(b) HALO_OUT16(b), HALO_OUT16((b)+16)
#define HALO_OUT64(b) HALO_OUT32(b), HALO_OUT32((b)+32)

#define HALO_STR_0_15    "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15"
#define HALO_STR_16_31   "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"
#define HALO_STR_32_47   "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47"
#define HALO_STR_48_63   "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
#define HALO_STR_64_79   "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79"
#define HALO_STR_80_95   "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95"
#define HALO_STR_96_111  "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111"
#define HALO_STR_112_127 "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127"

template <int TN>
__device__ __forceinline__ void wgmma_rs_k16(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b);

template <> __device__ __forceinline__ void wgmma_rs_k16<64>(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" HALO_STR_0_15 "," HALO_STR_16_31 "}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
               : HALO_OUT32(0) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
}
template <> __device__ __forceinline__ void wgmma_rs_k16<96>(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {" HALO_STR_0_15 "," HALO_STR_16_31 "," HALO_STR_32_47 "}, {%48,%49,%50,%51}, %52, 1, 1, 1, 0;\n"
               : HALO_OUT32(0), HALO_OUT16(32) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
}
template <> __device__ __forceinline__ void wgmma_rs_k16<128>(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {" HALO_STR_0_15 "," HALO_STR_16_31 "," HALO_STR_32_47 "," HALO_STR_48_63 "}, {%64,%65,%66,%67}, %68, 1, 1, 1, 0;\n"
               : HALO_OUT64(0) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
}
template <> __device__ __forceinline__ void wgmma_rs_k16<192>(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {" HALO_STR_0_15 "," HALO_STR_16_31 "," HALO_STR_32_47 "," HALO_STR_48_63 "," HALO_STR_64_79 "," HALO_STR_80_95 "}, {%96,%97,%98,%99}, %100, 1, 1, 1, 0;\n"
               : HALO_OUT64(0), HALO_OUT32(64) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
}
template <> __device__ __forceinline__ void wgmma_rs_k16<256>(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {" HALO_STR_0_15 "," HALO_STR_16_31 "," HALO_STR_32_47 "," HALO_STR_48_63 "," HALO_STR_64_79 "," HALO_STR_80_95 "," HALO_STR_96_111 "," HALO_STR_112_127 "}, {%128,%129,%130,%131}, %132, 1, 1, 1, 0;\n"
               : HALO_OUT64(0), HALO_OUT64(64) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
}

#undef HALO_OUT16
#undef HALO_OUT32
#undef HALO_OUT64
#undef HALO_STR_0_15
#undef HALO_STR_16_31
#undef HALO_STR_32_47
#undef HALO_STR_48_63
#undef HALO_STR_64_79
#undef HALO_STR_80_95
#undef HALO_STR_96_111
#undef HALO_STR_112_127

// --- Bijective Prepack / Unpack + Contiguous FWD Repack ---
template <bool IS_UNPACK>
__global__ void repack_nvfp4_kernel(
    const uint8_t* __restrict__ w_in, const uint8_t* __restrict__ s_in,
    uint8_t* __restrict__ w_out, uint8_t* __restrict__ s_out,
    int N, int K) {
  const int kb = blockIdx.x, nb = blockIdx.y, e = blockIdx.z;
  const int Kb = K >> 6, Nb = N >> 6;
  const int tid = threadIdx.x, sub = tid >> 5, wn = sub >> 2, wk = sub & 3;
  const int lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int r0 = (nb << 6) + (wn << 4) + g, r8 = r0 + 8;
  const int k_base = (kb << 6) + (wk << 4);
  const int k0_b = (k_base + (t << 1)) >> 1, k8_b = (k_base + 8 + (t << 1)) >> 1;
  const int64_t w_row_str = K >> 1, w_e_off = int64_t(e) * int64_t(N) * w_row_str;
  const int64_t blk_id = (int64_t(e) * Nb + nb) * Kb + kb;
  const int64_t p_w_idx = blk_id * 512 + sub * 32 + lane;
  const int64_t s_row_str = K >> 4, s_e_off = int64_t(e) * int64_t(N) * s_row_str;
  const int s_col = (kb << 2) + wk;
  const int64_t p_s_idx = blk_id * 128 + (wn * 8 + g) * 4 + wk;

  if constexpr (!IS_UNPACK) {
    uint32_t b0 = w_in[w_e_off + int64_t(r0) * w_row_str + k0_b];
    uint32_t b2 = w_in[w_e_off + int64_t(r0) * w_row_str + k8_b];
    uint32_t b1 = w_in[w_e_off + int64_t(r8) * w_row_str + k0_b];
    uint32_t b3 = w_in[w_e_off + int64_t(r8) * w_row_str + k8_b];
    reinterpret_cast<uint32_t*>(w_out)[p_w_idx] =
        pack4_half_v2(b0 & 0xFu, b2 & 0xFu, b1 & 0xFu, b3 & 0xFu) |
        (pack4_half_v2(b0 >> 4, b2 >> 4, b1 >> 4, b3 >> 4) << 16);
    if (t == 0) {
      reinterpret_cast<uint16_t*>(s_out)[p_s_idx] =
          uint16_t(s_in[s_e_off + int64_t(r0) * s_row_str + s_col]) |
          (uint16_t(s_in[s_e_off + int64_t(r8) * s_row_str + s_col]) << 8);
    }
  } else {
    uint32_t p = reinterpret_cast<const uint32_t*>(w_in)[p_w_idx];
    uint32_t lo = p & 0xFFFFu, hi = p >> 16;
    uint32_t l0 = (lo & 7u) | (((lo >> 13) & 1u) << 3);
    uint32_t l2 = ((lo >> 3) & 7u) | (((lo >> 12) & 1u) << 3);
    uint32_t l1 = ((lo >> 6) & 7u) | (((lo >> 15) & 1u) << 3);
    uint32_t l3 = ((lo >> 9) & 7u) | (((lo >> 14) & 1u) << 3);
    uint32_t h0 = (hi & 7u) | (((hi >> 13) & 1u) << 3);
    uint32_t h2 = ((hi >> 3) & 7u) | (((hi >> 12) & 1u) << 3);
    uint32_t h1 = ((hi >> 6) & 7u) | (((hi >> 15) & 1u) << 3);
    uint32_t h3 = ((hi >> 9) & 7u) | (((hi >> 14) & 1u) << 3);
    w_out[w_e_off + int64_t(r0) * w_row_str + k0_b] = uint8_t(l0 | (h0 << 4));
    w_out[w_e_off + int64_t(r0) * w_row_str + k8_b] = uint8_t(l2 | (h2 << 4));
    w_out[w_e_off + int64_t(r8) * w_row_str + k0_b] = uint8_t(l1 | (h1 << 4));
    w_out[w_e_off + int64_t(r8) * w_row_str + k8_b] = uint8_t(l3 | (h3 << 4));
    if (t == 0) {
      uint16_t sp = reinterpret_cast<const uint16_t*>(s_in)[p_s_idx];
      s_out[s_e_off + int64_t(r0) * s_row_str + s_col] = uint8_t(sp & 0xFFu);
      s_out[s_e_off + int64_t(r8) * s_row_str + s_col] = uint8_t(sp >> 8);
    }
  }
}

__global__ __launch_bounds__(256)
void expand_nvfp4_scales_bf16_kernel(const uint16_t* __restrict__ s_in, uint32_t* __restrict__ s_out, int64_t n_pairs) {
  const int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
  if (idx < n_pairs) s_out[idx] = e4m3x2_to_bf16x2_pow118(s_in[idx]);
}

// Reorder [E, Nb, Kb, 2048B] & [E, Nb, Kb, 512B] -> [E, Nb/n_cwg, Kb, n_cwg, 2048B/512B] for 1-call FWD 1D TMA!
template <int S_VEC>
__global__ __launch_bounds__(128)
void pack_nvfp4_fwd_contig_kernel(
    const uint4* __restrict__ w_src, const uint4* __restrict__ s_src,
    uint4* __restrict__ w_dst, uint4* __restrict__ s_dst,
    int Nb, int Kb, int n_cwg) {
  const int kb = blockIdx.x, nb = blockIdx.y, e = blockIdx.z;
  const int mt = nb / n_cwg, c = nb - mt * n_cwg;
  const int n_mt = Nb / n_cwg;
  const int64_t src_blk = (int64_t(e) * Nb + nb) * Kb + kb;
  const int64_t dst_blk = ((int64_t(e) * n_mt + mt) * Kb + kb) * n_cwg + c;
  const int tid = threadIdx.x;
  w_dst[dst_blk * 128 + tid] = w_src[src_blk * 128 + tid]; // 128 * 16B = 2048B
  if (tid < S_VEC) {
    s_dst[dst_blk * S_VEC + tid] = s_src[src_blk * S_VEC + tid]; // 32*16B=512B (bf16) or 16*16B=256B (e4m3)
  }
}

template <bool IS_UNPACK>
__global__ void repack_mxfp8_kernel(
    const uint8_t* __restrict__ w_in, const uint8_t* __restrict__ s_in,
    uint8_t* __restrict__ w_out, uint8_t* __restrict__ s_out,
    int N, int K) {
  const int kb = blockIdx.x, nb = blockIdx.y, e = blockIdx.z;
  const int Kb = K >> 6, Nb = N >> 6;
  const int tid = threadIdx.x, sub = tid >> 5, wn = sub >> 2, wk = sub & 3;
  const int lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int r0 = (nb << 6) + (wn << 4) + g, r8 = r0 + 8;
  const int k_base = (kb << 6) + (wk << 4);
  const int k0 = k_base + (t << 1), k8 = k0 + 8;
  const int64_t w_e_off = int64_t(e) * int64_t(N) * int64_t(K);
  const int64_t blk_id = (int64_t(e) * Nb + nb) * Kb + kb;
  const int64_t p_w_idx = blk_id * 512 + sub * 32 + lane;
  const int64_t s_row_str = K >> 5, s_e_off = int64_t(e) * int64_t(N) * s_row_str;
  const int wkp = wk >> 1, s_col = (kb << 1) + wkp;
  const int64_t p_s_idx = blk_id * 64 + (wn * 8 + g) * 2 + wkp;

  if constexpr (!IS_UNPACK) {
    uint16_t p0 = *reinterpret_cast<const uint16_t*>(w_in + w_e_off + int64_t(r0) * K + k0);
    uint16_t p1 = *reinterpret_cast<const uint16_t*>(w_in + w_e_off + int64_t(r8) * K + k0);
    uint16_t p2 = *reinterpret_cast<const uint16_t*>(w_in + w_e_off + int64_t(r0) * K + k8);
    uint16_t p3 = *reinterpret_cast<const uint16_t*>(w_in + w_e_off + int64_t(r8) * K + k8);
    reinterpret_cast<uint2*>(w_out)[p_w_idx] =
        make_uint2(uint32_t(p0) | (uint32_t(p1) << 16), uint32_t(p2) | (uint32_t(p3) << 16));
    if (t == 0 && (wk & 1) == 0) {
      reinterpret_cast<uint16_t*>(s_out)[p_s_idx] =
          uint16_t(s_in[s_e_off + int64_t(r0) * s_row_str + s_col]) |
          (uint16_t(s_in[s_e_off + int64_t(r8) * s_row_str + s_col]) << 8);
    }
  } else {
    uint2 v = reinterpret_cast<const uint2*>(w_in)[p_w_idx];
    *reinterpret_cast<uint16_t*>(w_out + w_e_off + int64_t(r0) * K + k0) = uint16_t(v.x & 0xFFFFu);
    *reinterpret_cast<uint16_t*>(w_out + w_e_off + int64_t(r8) * K + k0) = uint16_t(v.x >> 16);
    *reinterpret_cast<uint16_t*>(w_out + w_e_off + int64_t(r0) * K + k8) = uint16_t(v.y & 0xFFFFu);
    *reinterpret_cast<uint16_t*>(w_out + w_e_off + int64_t(r8) * K + k8) = uint16_t(v.y >> 16);
    if (t == 0 && (wk & 1) == 0) {
      uint16_t sp = reinterpret_cast<const uint16_t*>(s_in)[p_s_idx];
      s_out[s_e_off + int64_t(r0) * s_row_str + s_col] = uint8_t(sp & 0xFFu);
      s_out[s_e_off + int64_t(r8) * s_row_str + s_col] = uint8_t(sp >> 8);
    }
  }
}

// Reorder [E, Nb, Kb, 2048B/512B] -> [E, (Nb/2)/(n_cwg/2), Kb, n_cwg] pairing gate & up for FUSE_MODE=1.
__global__ __launch_bounds__(128)
void pack_nvfp4_fwd_contig_glu_kernel(
    const uint4* __restrict__ w_src, const uint4* __restrict__ s_src,
    uint4* __restrict__ w_dst, uint4* __restrict__ s_dst,
    int Nb, int Kb, int n_cwg) {
  const int kb = blockIdx.x, nb = blockIdx.y, e = blockIdx.z;
  const int nb_half = Nb >> 1;
  const int half_wg = n_cwg >> 1;
  const int n_mt = nb_half / half_wg;
  const int is_up = (nb >= nb_half) ? 1 : 0;
  const int loc = is_up ? (nb - nb_half) : nb;
  const int mt = loc / half_wg;
  const int c = is_up * half_wg + (loc - mt * half_wg);
  const int64_t src_blk = (int64_t(e) * Nb + nb) * Kb + kb;
  const int64_t dst_blk = ((int64_t(e) * n_mt + mt) * Kb + kb) * n_cwg + c;
  const int tid = threadIdx.x;
  w_dst[dst_blk * 128 + tid] = w_src[src_blk * 128 + tid];
  if (tid < 32) {
    s_dst[dst_blk * 32 + tid] = s_src[src_blk * 32 + tid];
  }
}

__device__ __forceinline__ float fast_ex2_g(float x) {
  float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ float fast_rcp_g(float x) {
  float y; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ float fast_tanh_g(float x) {
  float ax = fabsf(x);
  float e = fast_ex2_g(ax * -2.8853900817779268147f);
  return copysignf((1.0f - e) * fast_rcp_g(1.0f + e), x);
}
__device__ __forceinline__ float fast_sigmoid_g(float x) {
  if (x >= 0.0f) return fast_rcp_g(1.0f + fast_ex2_g(x * -1.4426950408889634074f));
  float e = fast_ex2_g(x * 1.4426950408889634074f);
  return e * fast_rcp_g(1.0f + e);
}
__device__ __forceinline__ void unpack_bf2_g(uint32_t p, float& a, float& b) {
  a = __uint_as_float(p << 16);
  b = __uint_as_float(p & 0xFFFF0000u);
}
__device__ __forceinline__ uint4 ld_g128_cs(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void st_g128_cs(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__global__ __launch_bounds__(256)
void reduce_dw_parts_kernel(const float* __restrict__ parts, float* __restrict__ out, int64_t n_rows, int n_blk) {
  int64_t row = int64_t(blockIdx.x) * 256 + threadIdx.x;
  if (row >= n_rows) return;
  const float* p = parts + row * n_blk;
  float s = 0.0f;
  for (int b = 0; b < n_blk; ++b) s += p[b];
  out[row] = s;
}

// --- Unified RS-WGMMA Persistent Grouped GEMM Kernel (v9) ---
constexpr int MAX_LPT_PAIRS = 1024;

// FUSE_MODE: 0 = plain GEMM, 1 = paired gate_up FWD + softcapped_silu_fwd, 2 = down DGRAD + softcapped_silu_bwd_adjoint
template <
    int TM, int TN_HI, int TN_LO, int STAGES, bool DBL_SC,
    bool IS_NVFP4, bool HAS_SBF16, bool IS_DGRAD,
    bool IS_CONTIG_W, bool USE_SUSPEND, bool EVICT_W,
    int FUSE_MODE = 0, bool L2_GROUP = false>
__global__ __launch_bounds__((1 + TM / 64) * 128, 1)
void sm90_lowp_grouped_v9_kernel(
    const __grid_constant__ CUtensorMap tma_x,
    const uint8_t* __restrict__ W_pack,
    const uint8_t* __restrict__ S_pack,
    const float* __restrict__ GS,
    const int32_t* __restrict__ offs,
    __nv_bfloat16* __restrict__ Y,
    int E,
    int N_w,
    int K_w,
    __nv_bfloat16* __restrict__ aux_out = nullptr,
    const __nv_bfloat16* __restrict__ aux_in = nullptr,
    const __nv_bfloat16* __restrict__ wt_in = nullptr,
    float* __restrict__ dw_part = nullptr,
    float gc = 0.0f, float uc = 0.0f, float inv_gc = 0.0f, float inv_uc = 0.0f)
{
  static_assert(TM == 128 || TM == 192 || TM == 256);
  static_assert(!HAS_SBF16 || IS_NVFP4);
  static_assert(!(IS_CONTIG_W && IS_DGRAD));
  constexpr int N_CWG = TM / 64;
  // SM90 CTAPOOL budgets (multiples of 8 regs * 128 threads):
  //   N_CWG=2 (384 thr, max 168 -> 504 WG-regs): 24 + 2*240 = 504 exact (128x256 needs full 240 consumer regs!)
  //   N_CWG=3 (512 thr, max 128 -> 512 WG-regs): 40 + 3*152 = 496 <= 512 (zero-spill 3-WG FWD producer!)
  //   N_CWG=4 (640 thr, max  96 -> 480 WG-regs): 32 + 4*112 = 480 exact (zero-spill 4-WG TM=256!)
  constexpr int P_REGS = (N_CWG == 2) ? 24 : ((N_CWG == 3) ? 40 : 32);
  constexpr int C_REGS = (N_CWG == 2) ? 240 : ((N_CWG == 3) ? 152 : 112);
  constexpr int TK = 64;
  constexpr int W_BLK_B = IS_NVFP4 ? 2048 : 4096;
  constexpr int S_BLK_B = IS_NVFP4 ? (HAS_SBF16 ? 512 : 256) : 128;
  constexpr int B_STAGE_BYTES = TN_HI * TK * 2;
  constexpr int W_STAGE_BYTES = N_CWG * W_BLK_B;
  constexpr int S_STAGE_BYTES = N_CWG * S_BLK_B;
  constexpr uint32_t WS_TX_BYTES = uint32_t(W_STAGE_BYTES + S_STAGE_BYTES);
  constexpr int BOX_ROWS = (TN_HI == 96 && TN_LO == 64) ? 32 : TN_LO;
  constexpr int SC_ROWS = 32;
  constexpr int SC_BUF_BYTES = SC_ROWS * 64 * 2;
  constexpr int SC_WG_BYTES = DBL_SC ? (2 * SC_BUF_BYTES) : SC_BUF_BYTES;

  extern __shared__ char smem_raw[];
  const uint32_t base_s = __shfl_sync(0xFFFFFFFFu, (to_smem_u32(smem_raw) + 1023u) & ~1023u, 0);
  const uint32_t sB_base_u32   = base_s;
  const uint32_t sW_base_u32   = sB_base_u32 + STAGES * B_STAGE_BYTES;
  const uint32_t sS_base_u32   = sW_base_u32 + STAGES * W_STAGE_BYTES;
  const uint32_t sC_base_u32   = (sS_base_u32 + STAGES * S_STAGE_BYTES + 127u) & ~127u;
  const uint32_t full_bar_u32  = sC_base_u32 + N_CWG * SC_WG_BYTES;
  const uint32_t empty_bar_u32 = full_bar_u32 + STAGES * 8u;
  const uint32_t offs_s_u32    = empty_bar_u32 + STAGES * 8u;
  const uint32_t prefix_s_u32  = offs_s_u32 + 256u * 4u;
  const uint32_t pairs_s_u32   = prefix_s_u32 + 260u * 4u;

  const int tid  = threadIdx.x;
  const int wg   = tid >> 7;
  const int ltid = tid & 127;

  if (tid < E) st_s32(offs_s_u32 + uint32_t(tid) * 4u, uint32_t(offs[tid]));
  if (tid < STAGES) {
    mbar_init_u32(full_bar_u32 + uint32_t(tid) * 8u, 1);
    mbar_init_u32(empty_bar_u32 + uint32_t(tid) * 8u, N_CWG * 4);
  }
  __syncthreads();

  const int Nb = N_w >> 6;
  const int Kb = K_w >> 6;
  const int M_out = IS_DGRAD ? K_w : N_w;
  const int K_red = IS_DGRAD ? N_w : K_w;
  const int n_m_tiles = (TM == 128) ? (M_out >> 7) : ((TM == 256) ? (M_out >> 8) : (M_out / 192));
  const int n_k_tiles = K_red >> 6;

  if (tid == 0) {
    int n_multi = 0, n_full = 0, acc_p = 0;
    st_s32(prefix_s_u32, 0u);
    for (int e = 0; e < E; ++e) {
      int m0 = (e == 0) ? 0 : int(ld_s32(offs_s_u32 + uint32_t(e - 1) * 4u));
      int m1 = int(ld_s32(offs_s_u32 + uint32_t(e) * 4u));
      int cnt = m1 - m0;
      int np = (cnt > 0) ? ((cnt + TN_HI - 1) / TN_HI) : 0;
      acc_p += np;
      st_s32(prefix_s_u32 + uint32_t(e + 1) * 4u, uint32_t(acc_p));
      if (np > 0) {
        if constexpr (L2_GROUP) {
          if (np >= 2) n_multi += np;
          else if (cnt > TN_LO) ++n_full;
        } else {
          n_full += (np - 1);
          if (cnt - (np - 1) * TN_HI > TN_LO) ++n_full;
        }
      }
    }
    if (acc_p <= MAX_LPT_PAIRS) {
      int pm = 0, pf = L2_GROUP ? n_multi : 0, ph = L2_GROUP ? (n_multi + n_full) : n_full;
      for (int e = 0; e < E; ++e) {
        int m0 = (e == 0) ? 0 : int(ld_s32(offs_s_u32 + uint32_t(e - 1) * 4u));
        int m1 = int(ld_s32(offs_s_u32 + uint32_t(e) * 4u));
        int cnt = m1 - m0;
        if (cnt <= 0) continue;
        int np = (cnt + TN_HI - 1) / TN_HI;
        if constexpr (L2_GROUP) {
          if (np >= 2) {
            for (int nt = 0; nt < np; ++nt) {
              uint32_t is_full = ((cnt - nt * TN_HI) > TN_LO) ? 1u : 0u;
              st_s32(pairs_s_u32 + uint32_t(pm++) * 4u, uint32_t(e) | (uint32_t(nt) << 10) | (is_full << 26));
            }
          } else {
            uint32_t is_full = (cnt > TN_LO) ? 1u : 0u;
            int dst_p = is_full ? pf++ : ph++;
            st_s32(pairs_s_u32 + uint32_t(dst_p) * 4u, uint32_t(e) | (is_full << 26));
          }
        } else {
          for (int nt = 0; nt < np - 1; ++nt) {
            st_s32(pairs_s_u32 + uint32_t(pf++) * 4u, uint32_t(e) | (uint32_t(nt) << 10) | (1u << 26));
          }
          uint32_t is_full = ((cnt - (np - 1) * TN_HI) > TN_LO) ? 1u : 0u;
          int dst_p = is_full ? pf++ : ph++;
          st_s32(pairs_s_u32 + uint32_t(dst_p) * 4u, uint32_t(e) | (uint32_t(np - 1) << 10) | (is_full << 26));
        }
      }
    }
  }
  __syncthreads();

  const int total_pairs = __shfl_sync(0xFFFFFFFFu, int(ld_s32(prefix_s_u32 + uint32_t(E) * 4u)), 0);
  if (total_pairs == 0) return;
  const int total_tiles = total_pairs * n_m_tiles;
  const bool use_lpt = (total_pairs <= MAX_LPT_PAIRS);

  auto decode_tile = [&](int tile_id, int& e_out, int& m_tile_out, int& n_tile_out,
                         int& tok_start, int& tok_len, int& tn_code) {
    int pair_id = tile_id / n_m_tiles;
    m_tile_out = tile_id - pair_id * n_m_tiles;
    if (use_lpt) {
      uint32_t d = ld_s32(pairs_s_u32 + uint32_t(pair_id) * 4u);
      e_out = int(d & 0x3FFu);
      n_tile_out = int((d >> 10) & 0xFFFFu);
      tn_code = int(d >> 26);
      tok_start = (e_out == 0) ? 0 : int(ld_s32(offs_s_u32 + uint32_t(e_out - 1) * 4u));
      tok_len = int(ld_s32(offs_s_u32 + uint32_t(e_out) * 4u)) - tok_start;
    } else {
      int lo = 0, hi = E;
      while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (int(ld_s32(prefix_s_u32 + uint32_t(mid) * 4u)) <= pair_id) lo = mid;
        else hi = mid;
      }
      e_out = lo;
      n_tile_out = pair_id - int(ld_s32(prefix_s_u32 + uint32_t(lo) * 4u));
      tok_start = (lo == 0) ? 0 : int(ld_s32(offs_s_u32 + uint32_t(lo - 1) * 4u));
      tok_len = int(ld_s32(offs_s_u32 + uint32_t(lo) * 4u)) - tok_start;
      tn_code = (tok_len - n_tile_out * TN_HI > TN_LO) ? 1 : 0;
    }
  };

  if (wg == 0) {
    setmaxnreg_dec<P_REGS>();
    if (ltid != 0) return;

    const uint64_t l2_pol = EVICT_W ? make_l2_evict_first_policy() : 0ull;
    const int64_t w_row_bytes = int64_t(Kb) * W_BLK_B;
    const int64_t s_row_bytes = int64_t(Kb) * S_BLK_B;
    int stage = 0;
    int empty_phase = 1;
    int total_issued = 0;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
      int e, m_tile, n_tile, tok_start, tok_len, tn_code;
      decode_tile(tile_id, e, m_tile, n_tile, tok_start, tok_len, tn_code);
      const int g_tok0 = tok_start + n_tile * TN_HI;
      const bool is_full_tn = (tn_code != 0);
      const uint32_t tx_bytes = WS_TX_BYTES + uint32_t((is_full_tn ? TN_HI : TN_LO) * TK * 2);

      const uint8_t* wp;
      const uint8_t* sp;
      int64_t w_step, s_step;
      if constexpr (IS_CONTIG_W) {
        int64_t t_blk = (int64_t(e) * n_m_tiles + m_tile) * n_k_tiles;
        wp = W_pack + t_blk * W_STAGE_BYTES;
        sp = S_pack + t_blk * S_STAGE_BYTES;
        w_step = W_STAGE_BYTES;
        s_step = S_STAGE_BYTES;
      } else if constexpr (IS_DGRAD) {
        int64_t b0 = int64_t(e) * int64_t(Nb) * int64_t(Kb) + int64_t(m_tile * N_CWG);
        wp = W_pack + b0 * W_BLK_B;
        sp = S_pack + b0 * S_BLK_B;
        w_step = w_row_bytes;
        s_step = s_row_bytes;
      } else if constexpr (FUSE_MODE == 1) {
        constexpr int HALF_WG = (N_CWG > 1) ? (N_CWG / 2) : 1;
        int64_t b0 = (int64_t(e) * Nb + int64_t(m_tile * HALF_WG)) * Kb;
        wp = W_pack + b0 * W_BLK_B;
        sp = S_pack + b0 * S_BLK_B;
        w_step = W_BLK_B;
        s_step = S_BLK_B;
      } else {
        int64_t b0 = (int64_t(e) * Nb + int64_t(m_tile * N_CWG)) * Kb;
        wp = W_pack + b0 * W_BLK_B;
        sp = S_pack + b0 * S_BLK_B;
        w_step = W_BLK_B;
        s_step = S_BLK_B;
      }

      #pragma unroll 1
      for (int kt = 0; kt < n_k_tiles; ++kt) {
        if (total_issued >= STAGES) {
          mbar_wait_parity_u32<USE_SUSPEND>(empty_bar_u32 + uint32_t(stage) * 8u, empty_phase);
        }
        const uint32_t sb_dst = sB_base_u32 + uint32_t(stage) * B_STAGE_BYTES;
        const uint32_t sw_dst = sW_base_u32 + uint32_t(stage) * W_STAGE_BYTES;
        const uint32_t ss_dst = sS_base_u32 + uint32_t(stage) * S_STAGE_BYTES;
        const uint32_t fbar   = full_bar_u32 + uint32_t(stage) * 8u;

        mbar_expect_tx_u32(fbar, tx_bytes);
        if constexpr (IS_CONTIG_W || IS_DGRAD) {
          cp_async_bulk_1d<EVICT_W>(sw_dst, wp, fbar, W_STAGE_BYTES, l2_pol);
          cp_async_bulk_1d<EVICT_W>(ss_dst, sp, fbar, S_STAGE_BYTES, l2_pol);
        } else if constexpr (FUSE_MODE == 1) {
          constexpr int HALF_WG = (N_CWG > 1) ? (N_CWG / 2) : 1;
          const int nb_half = Nb >> 1;
          #pragma unroll
          for (int c = 0; c < HALF_WG; ++c) {
            cp_async_bulk_1d<EVICT_W>(sw_dst + uint32_t(c) * W_BLK_B, wp + int64_t(c) * w_row_bytes, fbar, W_BLK_B, l2_pol);
            cp_async_bulk_1d<EVICT_W>(ss_dst + uint32_t(c) * S_BLK_B, sp + int64_t(c) * s_row_bytes, fbar, S_BLK_B, l2_pol);
            cp_async_bulk_1d<EVICT_W>(sw_dst + uint32_t(HALF_WG + c) * W_BLK_B, wp + int64_t(nb_half + c) * w_row_bytes, fbar, W_BLK_B, l2_pol);
            cp_async_bulk_1d<EVICT_W>(ss_dst + uint32_t(HALF_WG + c) * S_BLK_B, sp + int64_t(nb_half + c) * s_row_bytes, fbar, S_BLK_B, l2_pol);
          }
        } else {
          #pragma unroll
          for (int c = 0; c < N_CWG; ++c) {
            cp_async_bulk_1d<EVICT_W>(sw_dst + uint32_t(c) * W_BLK_B, wp + int64_t(c) * w_row_bytes, fbar, W_BLK_B, l2_pol);
            cp_async_bulk_1d<EVICT_W>(ss_dst + uint32_t(c) * S_BLK_B, sp + int64_t(c) * s_row_bytes, fbar, S_BLK_B, l2_pol);
          }
        }
        const int k0 = kt << 6;
        if constexpr (BOX_ROWS == TN_LO) {
          tma_load_2d_u32(sb_dst, &tma_x, fbar, k0, g_tok0);
          if (is_full_tn) tma_load_2d_u32(sb_dst + uint32_t(TN_LO * 128), &tma_x, fbar, k0, g_tok0 + TN_LO);
        } else {
          tma_load_2d_u32(sb_dst,         &tma_x, fbar, k0, g_tok0);
          tma_load_2d_u32(sb_dst + 4096u, &tma_x, fbar, k0, g_tok0 + 32);
          if (is_full_tn) tma_load_2d_u32(sb_dst + 8192u, &tma_x, fbar, k0, g_tok0 + 64);
        }
        mbar_arrive_u32(fbar);

        wp += w_step;
        sp += s_step;
        ++total_issued;
        if (++stage == STAGES) {
          stage = 0;
          empty_phase = (total_issued > STAGES) ? (empty_phase ^ 1) : 0;
        }
      }
    }
  } else {
    setmaxnreg_inc<C_REGS>();

    const int c_wg = wg - 1;
    const int warp = ltid >> 5;
    const int lane = ltid & 31;
    const int groupID = lane >> 2;
    const int t = lane & 3;
    const int is_odd = groupID & 1;
    const int g_even = groupID & ~1;
    const int c_pair0 = (warp * 16 + g_even) >> 1;
    const int c_pair8 = c_pair0 + 4;
    const uint32_t my_sC_u32 = sC_base_u32 + uint32_t(c_wg) * SC_WG_BYTES;
    const uint64_t desc_b0 = make_desc_sw128_u32(sB_base_u32);
    constexpr uint64_t DESC_B_STEP = uint64_t(B_STAGE_BYTES >> 4);

    constexpr int ACC_MAX = TN_HI / 2;
    float acc[ACC_MAX];

    int stage = 0;
    int full_phase = 0;
    int sc_buf = 0;
    auto advance_stage = [&]() {
      if (++stage == STAGES) { stage = 0; full_phase ^= 1; }
    };
    auto release_stage = [&](int stg) {
      if (lane == 0) mbar_arrive_u32(empty_bar_u32 + uint32_t(stg) * 8u);
    };
    auto wg_bar = [&]() {
      if constexpr (N_CWG == 2) {
        if (c_wg == 0) named_bar_sync<2, 128>(); else named_bar_sync<3, 128>();
      } else if constexpr (N_CWG == 3) {
        if (c_wg == 0) named_bar_sync<2, 128>();
        else if (c_wg == 1) named_bar_sync<3, 128>();
        else named_bar_sync<4, 128>();
      } else {
        if (c_wg == 0) named_bar_sync<2, 128>();
        else if (c_wg == 1) named_bar_sync<3, 128>();
        else if (c_wg == 2) named_bar_sync<4, 128>();
        else named_bar_sync<5, 128>();
      }
    };

    auto decode_packed_rs = [&](uint32_t sw_u32, uint32_t ss_u32, uint32_t out[4][4]) {
      if constexpr (IS_NVFP4) {
        uint32_t w[4], sr0[4], sr8[4];
        if constexpr (!IS_DGRAD) {
          uint32_t wb = sw_u32 + uint32_t(c_wg) * 2048u + uint32_t(warp) * 512u + uint32_t(lane) * 4u;
          w[0] = ld_s32(wb); w[1] = ld_s32(wb + 128u); w[2] = ld_s32(wb + 256u); w[3] = ld_s32(wb + 384u);
          if constexpr (HAS_SBF16) {
            uint4 s_all = ld_s128(ss_u32 + uint32_t(c_wg) * 512u + uint32_t(warp * 8 + groupID) * 16u);
            uint32_t sb[4] = {s_all.x, s_all.y, s_all.z, s_all.w};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
              sr0[ks] = prmt_b32(sb[ks], 0x1010u);
              sr8[ks] = prmt_b32(sb[ks], 0x3232u);
            }
          } else {
            uint2 s_all = ld_s64(ss_u32 + uint32_t(c_wg) * 256u + uint32_t(warp * 8 + groupID) * 8u);
            uint16_t sp[4] = {
                uint16_t(s_all.x & 0xFFFFu), uint16_t(s_all.x >> 16),
                uint16_t(s_all.y & 0xFFFFu), uint16_t(s_all.y >> 16)};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) e4m3x2_to_bf16_bcast_pow118(sp[ks], sr0[ks], sr8[ks]);
          }
          if constexpr (N_CWG == 4) {
            // Keep peak temporary registers low so 4-WG TM=256 fits 112 regs/thread with 0 spills.
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
              uint32_t b0, b1, b2, b3;
              decode_e2m1_x8_v2_raw(w[ks], b0, b1, b2, b3);
              out[ks][0] = mul_bf2(b0, sr0[ks]);
              out[ks][2] = mul_bf2(b2, sr0[ks]);
              out[ks][1] = mul_bf2(b1, sr8[ks]);
              out[ks][3] = mul_bf2(b3, sr8[ks]);
            }
          } else {
            uint32_t b0[4], b1[4], b2[4], b3[4];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) decode_e2m1_x8_v2_raw(w[ks], b0[ks], b1[ks], b2[ks], b3[ks]);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
              out[ks][0] = mul_bf2(b0[ks], sr0[ks]);
              out[ks][2] = mul_bf2(b2[ks], sr0[ks]);
              out[ks][1] = mul_bf2(b1[ks], sr8[ks]);
              out[ks][3] = mul_bf2(b3[ks], sr8[ks]);
            }
          }
        } else {
          uint32_t wb = sw_u32 + uint32_t(c_wg) * 2048u + uint32_t(warp) * 128u + uint32_t(lane) * 4u;
          w[0] = ld_s32(wb); w[1] = ld_s32(wb + 512u); w[2] = ld_s32(wb + 1024u); w[3] = ld_s32(wb + 1536u);
          if constexpr (HAS_SBF16) {
            uint32_t sptr = ss_u32 + uint32_t(c_wg) * 512u + uint32_t(groupID) * 16u + uint32_t(warp) * 4u;
            uint32_t sb[4] = {ld_s32(sptr), ld_s32(sptr + 128u), ld_s32(sptr + 256u), ld_s32(sptr + 384u)};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
              sr0[ks] = prmt_b32(sb[ks], 0x1010u);
              sr8[ks] = prmt_b32(sb[ks], 0x3232u);
            }
          } else {
            uint32_t sptr = ss_u32 + uint32_t(c_wg) * 256u + uint32_t(groupID) * 8u + uint32_t(warp) * 2u;
            uint16_t sp[4] = {ld_s16(sptr), ld_s16(sptr + 64u), ld_s16(sptr + 128u), ld_s16(sptr + 192u)};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) e4m3x2_to_bf16_bcast_pow118(sp[ks], sr0[ks], sr8[ks]);
          }
          if constexpr (N_CWG == 4) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
              uint32_t b0, b1, b2, b3;
              decode_e2m1_x8_v2_raw(w[ks], b0, b1, b2, b3);
              out[ks][0] = movmatrix_trans_b16(mul_bf2(b0, sr0[ks]));
              out[ks][1] = movmatrix_trans_b16(mul_bf2(b2, sr0[ks]));
              out[ks][2] = movmatrix_trans_b16(mul_bf2(b1, sr8[ks]));
              out[ks][3] = movmatrix_trans_b16(mul_bf2(b3, sr8[ks]));
            }
          } else {
            uint32_t b0[4], b1[4], b2[4], b3[4];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) decode_e2m1_x8_v2_raw(w[ks], b0[ks], b1[ks], b2[ks], b3[ks]);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
              out[ks][0] = movmatrix_trans_b16(mul_bf2(b0[ks], sr0[ks]));
              out[ks][1] = movmatrix_trans_b16(mul_bf2(b2[ks], sr0[ks]));
              out[ks][2] = movmatrix_trans_b16(mul_bf2(b1[ks], sr8[ks]));
              out[ks][3] = movmatrix_trans_b16(mul_bf2(b3[ks], sr8[ks]));
            }
          }
        }
      } else {
        if constexpr (!IS_DGRAD) {
          uint32_t s_all = ld_s32(ss_u32 + uint32_t(c_wg) * 128u + uint32_t(warp * 8 + groupID) * 4u);
          uint32_t sr0_0 = e8m0_broadcast(uint8_t(s_all & 0xFFu));
          uint32_t sr8_0 = e8m0_broadcast(uint8_t((s_all >> 8) & 0xFFu));
          uint32_t sr0_1 = e8m0_broadcast(uint8_t((s_all >> 16) & 0xFFu));
          uint32_t sr8_1 = e8m0_broadcast(uint8_t(s_all >> 24));
          uint32_t wb = sw_u32 + uint32_t(c_wg) * 4096u + uint32_t(warp) * 1024u + uint32_t(lane) * 8u;
          uint2 wv[4] = {ld_s64(wb), ld_s64(wb + 256u), ld_s64(wb + 512u), ld_s64(wb + 768u)};
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            uint32_t sr0 = (ks < 2) ? sr0_0 : sr0_1;
            uint32_t sr8 = (ks < 2) ? sr8_0 : sr8_1;
            out[ks][0] = decode_e4m3_x2_scaled(uint16_t(wv[ks].x & 0xFFFFu), sr0);
            out[ks][1] = decode_e4m3_x2_scaled(uint16_t(wv[ks].x >> 16),     sr8);
            out[ks][2] = decode_e4m3_x2_scaled(uint16_t(wv[ks].y & 0xFFFFu), sr0);
            out[ks][3] = decode_e4m3_x2_scaled(uint16_t(wv[ks].y >> 16),     sr8);
          }
        } else {
          uint32_t sb = ss_u32 + uint32_t(c_wg) * 128u + uint32_t(groupID) * 4u + uint32_t(warp >> 1) * 2u;
          uint32_t wb = sw_u32 + uint32_t(c_wg) * 4096u + uint32_t(warp) * 256u + uint32_t(lane) * 8u;
          uint16_t sp[4] = {ld_s16(sb), ld_s16(sb + 32u), ld_s16(sb + 64u), ld_s16(sb + 96u)};
          uint2 wv[4] = {ld_s64(wb), ld_s64(wb + 1024u), ld_s64(wb + 2048u), ld_s64(wb + 3072u)};
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            uint32_t sr0 = e8m0_broadcast(uint8_t(sp[ks] & 0xFFu));
            uint32_t sr8 = e8m0_broadcast(uint8_t(sp[ks] >> 8));
            out[ks][0] = movmatrix_trans_b16(decode_e4m3_x2_scaled(uint16_t(wv[ks].x & 0xFFFFu), sr0));
            out[ks][1] = movmatrix_trans_b16(decode_e4m3_x2_scaled(uint16_t(wv[ks].y & 0xFFFFu), sr0));
            out[ks][2] = movmatrix_trans_b16(decode_e4m3_x2_scaled(uint16_t(wv[ks].x >> 16),     sr8));
            out[ks][3] = movmatrix_trans_b16(decode_e4m3_x2_scaled(uint16_t(wv[ks].y >> 16),     sr8));
          }
        }
      }
    };

    auto run_k_and_store = [&](auto tn_tag, int e, int m0_out, int n0_tok, int tok_start, int tok_len) {
      constexpr int EFF_TN = decltype(tn_tag)::value;
      constexpr int ACC_N = EFF_TN / 2;
      #pragma unroll
      for (int i = 0; i < ACC_N; ++i) acc[i] = 0.0f;

      uint32_t ra0[4][4], ra1[4][4];
      int prev_stage = -1;
      auto issue_wgmma_burst = [&](uint32_t ra[4][4], int stg) {
        uint32_t u_stg = __shfl_sync(0xFFFFFFFFu, uint32_t(stg), 0);
        uint64_t db = desc_b0 + uint64_t(u_stg) * DESC_B_STEP;
        fence_ra_regs(ra);
        fence_acc_regs(acc, ACC_N);
        wgmma_fence();
        wgmma_rs_k16<EFF_TN>(acc, ra[0][0], ra[0][1], ra[0][2], ra[0][3], db);
        wgmma_rs_k16<EFF_TN>(acc, ra[1][0], ra[1][1], ra[1][2], ra[1][3], db + 2u);
        wgmma_rs_k16<EFF_TN>(acc, ra[2][0], ra[2][1], ra[2][2], ra[2][3], db + 4u);
        wgmma_rs_k16<EFF_TN>(acc, ra[3][0], ra[3][1], ra[3][2], ra[3][3], db + 6u);
        wgmma_commit();
      };
      int kt = 0;
      for (; kt + 1 < n_k_tiles; kt += 2) {
        mbar_wait_parity_u32<USE_SUSPEND>(full_bar_u32 + uint32_t(stage) * 8u, full_phase);
        decode_packed_rs(sW_base_u32 + uint32_t(stage) * W_STAGE_BYTES,
                         sS_base_u32 + uint32_t(stage) * S_STAGE_BYTES, ra0);
        issue_wgmma_burst(ra0, stage);
        if (prev_stage >= 0) {
          wgmma_wait<1>();
          fence_ra_regs(ra1);
          release_stage(prev_stage);
        }
        prev_stage = stage;
        advance_stage();

        mbar_wait_parity_u32<USE_SUSPEND>(full_bar_u32 + uint32_t(stage) * 8u, full_phase);
        decode_packed_rs(sW_base_u32 + uint32_t(stage) * W_STAGE_BYTES,
                         sS_base_u32 + uint32_t(stage) * S_STAGE_BYTES, ra1);
        issue_wgmma_burst(ra1, stage);
        wgmma_wait<1>();
        fence_ra_regs(ra0);
        release_stage(prev_stage);
        prev_stage = stage;
        advance_stage();
      }
      if (kt < n_k_tiles) {
        mbar_wait_parity_u32<USE_SUSPEND>(full_bar_u32 + uint32_t(stage) * 8u, full_phase);
        decode_packed_rs(sW_base_u32 + uint32_t(stage) * W_STAGE_BYTES,
                         sS_base_u32 + uint32_t(stage) * S_STAGE_BYTES, ra0);
        issue_wgmma_burst(ra0, stage);
        if (prev_stage >= 0) {
          wgmma_wait<1>();
          fence_ra_regs(ra1);
          release_stage(prev_stage);
        }
        prev_stage = stage;
        advance_stage();
      }

      wgmma_wait<0>();
      fence_ra_regs(ra0);
      fence_ra_regs(ra1);
      fence_acc_regs(acc, ACC_N);
      if (prev_stage >= 0) release_stage(prev_stage);

      const float gs = IS_NVFP4 ? (GS[e] * 256.0f) : 1.0f;
      const int wg_col0 = m0_out + c_wg * 64;
      constexpr int N_SUBS = EFF_TN / SC_ROWS;
      #pragma unroll
      for (int ns = 0; ns < N_SUBS; ++ns) {
        int n_sub0 = ns * SC_ROWS;
        if (n0_tok + n_sub0 < tok_len) {
          uint32_t cur_sC = DBL_SC ? (my_sC_u32 + uint32_t(sc_buf) * SC_BUF_BYTES) : my_sC_u32;
          #pragma unroll
          for (int sg = 0; sg < 4; ++sg) {
            int g = ns * 4 + sg;
            int r_dst = sg * 8 + 2 * t + is_odd;
            float v0 = IS_NVFP4 ? (acc[4 * g + 0] * gs) : acc[4 * g + 0];
            float v1 = IS_NVFP4 ? (acc[4 * g + 1] * gs) : acc[4 * g + 1];
            float v2 = IS_NVFP4 ? (acc[4 * g + 2] * gs) : acc[4 * g + 2];
            float v3 = IS_NVFP4 ? (acc[4 * g + 3] * gs) : acc[4 * g + 3];
            uint32_t b01 = pack_bf2(v0, v1);
            uint32_t b23 = pack_bf2(v2, v3);
            uint16_t bf0 = uint16_t(b01 & 0xFFFFu), bf1 = uint16_t(b01 >> 16);
            uint16_t bf2 = uint16_t(b23 & 0xFFFFu), bf3 = uint16_t(b23 >> 16);
            uint32_t p0 = __shfl_xor_sync(0xFFFFFFFFu, uint32_t(is_odd ? bf0 : bf1), 4);
            uint32_t p8 = __shfl_xor_sync(0xFFFFFFFFu, uint32_t(is_odd ? bf2 : bf3), 4);
            uint32_t pair0 = is_odd ? (p0 | (uint32_t(bf1) << 16)) : (uint32_t(bf0) | (p0 << 16));
            uint32_t pair8 = is_odd ? (p8 | (uint32_t(bf3) << 16)) : (uint32_t(bf2) | (p8 << 16));
            uint32_t swz = uint32_t((r_dst & 7) << 2);
            st_s32(cur_sC + (uint32_t(r_dst) * 32u + (uint32_t(c_pair0) ^ swz)) * 4u, pair0);
            st_s32(cur_sC + (uint32_t(r_dst) * 32u + (uint32_t(c_pair8) ^ swz)) * 4u, pair8);
          }
          if constexpr (FUSE_MODE == 1) {
            constexpr int HALF_WG = (N_CWG > 1) ? (N_CWG / 2) : 1;
            const int half_m = M_out >> 1;
            const bool is_gate = (c_wg < HALF_WG);
            const int pair_slot = is_gate ? c_wg : (c_wg - HALF_WG);
            const int act_col0 = (m0_out >> 1) + pair_slot * 64;
            const int gu_col0 = is_gate ? act_col0 : (half_m + act_col0);
            if constexpr (HALF_WG == 1) {
              named_bar_sync<2, 256>();
            } else {
              if (pair_slot == 0) named_bar_sync<2, 256>();
              else                named_bar_sync<3, 256>();
            }
            const uint32_t up_sC = sC_base_u32 + uint32_t(pair_slot + HALF_WG) * SC_WG_BYTES +
                                   (DBL_SC ? uint32_t(sc_buf) * SC_BUF_BYTES : 0u);
            #pragma unroll 1
            for (int it = 0; it < 2; ++it) {
              int lin = ltid + it * 128;
              int r_loc = lin >> 3;
              int c_vec = lin & 7;
              int r_exp = n0_tok + n_sub0 + r_loc;
              if (r_exp < tok_len) {
                int64_t g_row = int64_t(tok_start + r_exp);
                uint32_t off_s = (uint32_t(r_loc) * 8u + uint32_t(c_vec ^ (r_loc & 7))) * 16u;
                uint4 val = ld_s128(cur_sC + off_s);
                *reinterpret_cast<uint4*>(Y + g_row * M_out + gu_col0 + c_vec * 8) = val;
                if (is_gate) {
                  uint4 uval = ld_s128(up_sC + off_s);
                  uint32_t gp[4] = {val.x, val.y, val.z, val.w};
                  uint32_t up[4] = {uval.x, uval.y, uval.z, uval.w};
                  uint32_t op[4];
                  #pragma unroll
                  for (int p = 0; p < 4; ++p) {
                    float g0, g1, u0, u1;
                    unpack_bf2_g(gp[p], g0, g1);
                    unpack_bf2_g(up[p], u0, u1);
                    float o0 = (fast_tanh_g(g0 * inv_gc) * gc) * fast_sigmoid_g(g0) * (fast_tanh_g(u0 * inv_uc) * uc);
                    float o1 = (fast_tanh_g(g1 * inv_gc) * gc) * fast_sigmoid_g(g1) * (fast_tanh_g(u1 * inv_uc) * uc);
                    op[p] = pack_bf2(o0, o1);
                  }
                  *reinterpret_cast<uint4*>(aux_out + g_row * half_m + act_col0 + c_vec * 8) =
                      make_uint4(op[0], op[1], op[2], op[3]);
                }
              }
            }
            if constexpr (DBL_SC) {
              sc_buf ^= 1;
            } else {
              if constexpr (HALF_WG == 1) named_bar_sync<2, 256>();
              else { if (pair_slot == 0) named_bar_sync<2, 256>(); else named_bar_sync<3, 256>(); }
            }
          } else if constexpr (FUSE_MODE == 2) {
            wg_bar();
            const int gu_str = M_out << 1;
            const int n_blk = M_out >> 6;
            const int blk_idx = wg_col0 >> 6;
            #pragma unroll 1
            for (int it = 0; it < 2; ++it) {
              int lin = ltid + it * 128;
              int r_loc = lin >> 3;
              int c_vec = lin & 7;
              int r_exp = n0_tok + n_sub0 + r_loc;
              float dw_sum = 0.0f;
              if (r_exp < tok_len) {
                int64_t g_row = int64_t(tok_start + r_exp);
                int col = wg_col0 + c_vec * 8;
                uint32_t swz_vec = uint32_t(c_vec ^ (r_loc & 7));
                uint4 uval = ld_s128(cur_sC + (uint32_t(r_loc) * 8u + swz_vec) * 16u);
                uint4 gval = ld_g128_cs(aux_in + g_row * gu_str + col);
                uint4 vval = ld_g128_cs(aux_in + g_row * gu_str + M_out + col);
                float w_row = (aux_out != nullptr) ? __bfloat162float(wt_in[g_row]) : 0.0f;
                uint32_t dp[4] = {uval.x, uval.y, uval.z, uval.w};
                uint32_t gp[4] = {gval.x, gval.y, gval.z, gval.w};
                uint32_t up[4] = {vval.x, vval.y, vval.z, vval.w};
                uint32_t dgp[4], dup[4];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                  float gv[2], uv[2], dv[2], dg[2], du[2];
                  unpack_bf2_g(gp[p], gv[0], gv[1]);
                  unpack_bf2_g(up[p], uv[0], uv[1]);
                  unpack_bf2_g(dp[p], dv[0], dv[1]);
                  #pragma unroll
                  for (int j = 0; j < 2; ++j) {
                    float g = gv[j], u = uv[j], ug = dv[j];
                    float tg = fast_tanh_g(g * inv_gc);
                    float tu = fast_tanh_g(u * inv_uc);
                    float uc_u = tu * uc;
                    float s = fast_sigmoid_g(g);
                    float act_g = (tg * gc) * s;
                    float act_out = act_g * uc_u;
                    float ao = __bfloat162float(__float2bfloat16(act_out));
                    dw_sum = fmaf(ug, ao, dw_sum);
                    float dout = w_row * ug;
                    dg[j] = dout * uc_u * fmaf(1.0f - tg * tg, s, act_g * (1.0f - s));
                    du[j] = dout * act_g * (1.0f - tu * tu);
                  }
                  dgp[p] = pack_bf2(dg[0], dg[1]);
                  dup[p] = pack_bf2(du[0], du[1]);
                }
                if (aux_out != nullptr) {
                  st_g128_cs(aux_out + g_row * gu_str + col, make_uint4(dgp[0], dgp[1], dgp[2], dgp[3]));
                  st_g128_cs(aux_out + g_row * gu_str + M_out + col, make_uint4(dup[0], dup[1], dup[2], dup[3]));
                }
              }
              if (dw_part != nullptr) {
                dw_sum += __shfl_xor_sync(0xFFFFFFFFu, dw_sum, 4);
                dw_sum += __shfl_xor_sync(0xFFFFFFFFu, dw_sum, 2);
                dw_sum += __shfl_xor_sync(0xFFFFFFFFu, dw_sum, 1);
                if (c_vec == 0 && r_exp < tok_len) {
                  dw_part[int64_t(tok_start + r_exp) * n_blk + blk_idx] = dw_sum;
                }
              }
            }
            if constexpr (DBL_SC) sc_buf ^= 1;
            else                  wg_bar();
          } else {
            wg_bar();
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
              int lin = ltid + it * 128;
              int r_loc = lin >> 3;
              int c_vec = lin & 7;
              int r_exp = n0_tok + n_sub0 + r_loc;
              if (r_exp < tok_len) {
                uint32_t swz_vec = uint32_t(c_vec ^ (r_loc & 7));
                uint4 val = ld_s128(cur_sC + (uint32_t(r_loc) * 8u + swz_vec) * 16u);
                *reinterpret_cast<uint4*>(Y + int64_t(tok_start + r_exp) * M_out + wg_col0 + c_vec * 8) = val;
              }
            }
            if constexpr (DBL_SC) sc_buf ^= 1;
            else                  wg_bar();
          }
        }
      }
    };

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
      int e, m_tile, n_tile, tok_start, tok_len, tn_code;
      decode_tile(tile_id, e, m_tile, n_tile, tok_start, tok_len, tn_code);
      int m0_out = m_tile * TM;
      int n0_tok = n_tile * TN_HI;
      tn_code = __shfl_sync(0xFFFFFFFFu, tn_code, 0);
      if (tn_code != 0) run_k_and_store(std::integral_constant<int, TN_HI>{}, e, m0_out, n0_tok, tok_start, tok_len);
      else              run_k_and_store(std::integral_constant<int, TN_LO>{}, e, m0_out, n0_tok, tok_start, tok_len);
    }
  }
}

// === HOST ===
static inline void encode_tma_x_2d(CUtensorMap* out, const void* ptr, int M_tot, int K_red, int box_rows) {
  cuuint64_t gdim[2] = {cuuint64_t(K_red), cuuint64_t(M_tot)};
  cuuint64_t gstr[1] = {cuuint64_t(K_red) * 2u};
  cuuint32_t bdim[2] = {64u, cuuint32_t(box_rows)};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = cuTensorMapEncodeTiled(
      out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr),
      gdim, gstr, bdim, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled(X) failed: ", int(r));
}

template <
    int TM, int TN_HI, int TN_LO, int STAGES, bool DBL_SC,
    bool IS_NVFP4, bool HAS_SBF16, bool IS_DGRAD,
    bool IS_CONTIG_W, bool USE_SUSPEND, bool EVICT_W,
    int FUSE_MODE = 0, bool L2_GROUP = false>
void launch_v9(
    torch::Tensor X, torch::Tensor W, torch::Tensor S, c10::optional<torch::Tensor> GS,
    torch::Tensor offs, __nv_bfloat16* y_ptr,
    __nv_bfloat16* aux_out = nullptr, const __nv_bfloat16* aux_in = nullptr,
    const __nv_bfloat16* wt_in = nullptr, float* dw_part = nullptr,
    float gc = 0.0f, float uc = 0.0f) {
  constexpr int N_CWG = TM / 64;
  constexpr int THREADS = (1 + N_CWG) * 128;
  constexpr int W_BLK_B = IS_NVFP4 ? 2048 : 4096;
  constexpr int S_BLK_B = IS_NVFP4 ? (HAS_SBF16 ? 512 : 256) : 128;
  constexpr int B_STAGE_BYTES = TN_HI * 64 * 2;
  constexpr int W_STAGE_BYTES = N_CWG * W_BLK_B;
  constexpr int S_STAGE_BYTES = N_CWG * S_BLK_B;
  constexpr int SC_WG_BYTES = DBL_SC ? 8192 : 4096;
  constexpr int BOX_ROWS = (TN_HI == 96 && TN_LO == 64) ? 32 : TN_LO;
  constexpr size_t smem_bytes =
      1024 + size_t(STAGES) * (B_STAGE_BYTES + W_STAGE_BYTES + S_STAGE_BYTES) +
      128 + size_t(N_CWG) * SC_WG_BYTES + size_t(STAGES) * 16 +
      (256 + 260 + MAX_LPT_PAIRS) * 4 + 256;
  static_assert(smem_bytes <= 232448, "sm90_lowp_grouped_v9_kernel exceeds Hopper 227KB dynamic SMEM");

  const int dev = X.device().index();
  const int sms = at::cuda::getDeviceProperties(dev)->multiProcessorCount;
  const int E = W.size(0);
  const int N_w = W.size(1);
  const int K_w = IS_NVFP4 ? (W.size(2) * 2) : W.size(2);
  const int K_red = IS_DGRAD ? N_w : K_w;

  CUtensorMap tma_x{};
  encode_tma_x_2d(&tma_x, X.data_ptr(), X.size(0), K_red, BOX_ROWS);

  auto kernel = sm90_lowp_grouped_v9_kernel<
      TM, TN_HI, TN_LO, STAGES, DBL_SC, IS_NVFP4, HAS_SBF16, IS_DGRAD, IS_CONTIG_W, USE_SUSPEND, EVICT_W, FUSE_MODE, L2_GROUP>;
  static uint64_t configured_mask = 0;
  static std::mutex cfg_mu;
  uint64_t bit = (dev < 64) ? (uint64_t(1) << dev) : 0ull;
  if (bit == 0ull || (configured_mask & bit) == 0ull) {
    std::lock_guard<std::mutex> lock(cfg_mu);
    if (bit == 0ull || (configured_mask & bit) == 0ull) {
      cudaError_t aerr = cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes));
      TORCH_CHECK(aerr == cudaSuccess, "cudaFuncSetAttribute failed: ", cudaGetErrorString(aerr));
      configured_mask |= bit;
    }
  }
  auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  float inv_gc = (FUSE_MODE > 0) ? float(1.0 / double(gc)) : 0.0f;
  float inv_uc = (FUSE_MODE > 0) ? float(1.0 / double(uc)) : 0.0f;
  kernel<<<sms, THREADS, smem_bytes, stream>>>(
      tma_x,
      reinterpret_cast<const uint8_t*>(W.data_ptr()),
      reinterpret_cast<const uint8_t*>(S.data_ptr()),
      GS.has_value() ? GS->data_ptr<float>() : nullptr,
      offs.data_ptr<int32_t>(),
      y_ptr,
      E, N_w, K_w, aux_out, aux_in, wt_in, dw_part, gc, uc, inv_gc, inv_uc);
  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "sm90_lowp_grouped_v9_kernel launch failed: ", cudaGetErrorString(err));
}

template <
    int TM, int TN_HI, int TN_LO, int STAGES, bool DBL_SC,
    bool IS_NVFP4, bool HAS_SBF16, bool IS_DGRAD,
    bool IS_CONTIG_W, bool USE_SUSPEND, bool EVICT_W, bool L2_GROUP = false>
void launch_v9(
    torch::Tensor X, torch::Tensor W, torch::Tensor S, c10::optional<torch::Tensor> GS,
    torch::Tensor offs, torch::Tensor Y) {
  launch_v9<TM, TN_HI, TN_LO, STAGES, DBL_SC, IS_NVFP4, HAS_SBF16, IS_DGRAD, IS_CONTIG_W, USE_SUSPEND, EVICT_W, 0, L2_GROUP>(
      X, W, S, GS, offs, reinterpret_cast<__nv_bfloat16*>(Y.data_ptr()));
}

std::tuple<torch::Tensor, torch::Tensor> repack_bank(
    torch::Tensor W, torch::Tensor S, bool is_nvfp4, bool is_unpack) {
  const int E = W.size(0), N = W.size(1), K = is_nvfp4 ? (W.size(2) * 2) : W.size(2);
  auto w_out = torch::empty_like(W);
  auto s_out = torch::empty_like(S);
  if (E == 0) return {w_out, s_out};
  dim3 grid(K >> 6, N >> 6, E);
  auto stream = c10::cuda::getCurrentCUDAStream(W.device().index()).stream();
  const auto* wi = reinterpret_cast<const uint8_t*>(W.data_ptr());
  const auto* si = reinterpret_cast<const uint8_t*>(S.data_ptr());
  auto* wo = reinterpret_cast<uint8_t*>(w_out.data_ptr());
  auto* so = reinterpret_cast<uint8_t*>(s_out.data_ptr());
  if (is_nvfp4) {
    if (!is_unpack) repack_nvfp4_kernel<false><<<grid, 512, 0, stream>>>(wi, si, wo, so, N, K);
    else            repack_nvfp4_kernel<true> <<<grid, 512, 0, stream>>>(wi, si, wo, so, N, K);
  } else {
    if (!is_unpack) repack_mxfp8_kernel<false><<<grid, 512, 0, stream>>>(wi, si, wo, so, N, K);
    else            repack_mxfp8_kernel<true> <<<grid, 512, 0, stream>>>(wi, si, wo, so, N, K);
  }
  return {w_out, s_out};
}

torch::Tensor expand_nvfp4_scales_bf16(torch::Tensor S_u8) {
  const int64_t n_pairs = S_u8.numel() >> 1;
  auto out = torch::empty({n_pairs * 2}, S_u8.options().dtype(torch::kInt16));
  if (n_pairs == 0) return out;
  auto stream = c10::cuda::getCurrentCUDAStream(S_u8.device().index()).stream();
  expand_nvfp4_scales_bf16_kernel<<<int((n_pairs + 255) >> 8), 256, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(S_u8.data_ptr()),
      reinterpret_cast<uint32_t*>(out.data_ptr()),
      n_pairs);
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> pack_nvfp4_fwd_contig(
    torch::Tensor W_pack, torch::Tensor S_bf16, int tm) {
  const int E = W_pack.size(0), N = W_pack.size(1), K = W_pack.size(2) * 2;
  TORCH_CHECK(tm == 128 || tm == 192 || tm == 256, "tm must be 128, 192, or 256");
  TORCH_CHECK(N % tm == 0, "N must be divisible by tm");
  auto w_out = torch::empty_like(W_pack);
  auto s_out = torch::empty_like(S_bf16);
  if (E == 0) return {w_out, s_out};
  dim3 grid(K >> 6, N >> 6, E);
  auto stream = c10::cuda::getCurrentCUDAStream(W_pack.device().index()).stream();
  if (S_bf16.element_size() == 1) {
    pack_nvfp4_fwd_contig_kernel<16><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint4*>(W_pack.data_ptr()),
        reinterpret_cast<const uint4*>(S_bf16.data_ptr()),
        reinterpret_cast<uint4*>(w_out.data_ptr()),
        reinterpret_cast<uint4*>(s_out.data_ptr()),
        N >> 6, K >> 6, tm >> 6);
  } else {
    pack_nvfp4_fwd_contig_kernel<32><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint4*>(W_pack.data_ptr()),
        reinterpret_cast<const uint4*>(S_bf16.data_ptr()),
        reinterpret_cast<uint4*>(w_out.data_ptr()),
        reinterpret_cast<uint4*>(s_out.data_ptr()),
        N >> 6, K >> 6, tm >> 6);
  }
  return {w_out, s_out};
}

// cfg:
//   0: (128, 128,  64)  ST=8
//   2: (128, 256, 128)  ST=5
//   3: (192,  96,  64)  ST=9
//   4: (192, 128,  64)  ST=8
//   5: (192, 192,  96)  ST=6
//   6: (256,  96,  64)  ST=8  (NVFP4 + S_bf16 only)
//   7: (256, 128,  64)  ST=7  (NVFP4 + S_bf16 only)
// flags bitmask: bit0 = is_contig_w (FWD only), bit1 = use_suspend, bit2 = evict_w
torch::Tensor nvfp4_grouped_mm_v9(
    torch::Tensor X, torch::Tensor W, torch::Tensor S, torch::Tensor GS,
    torch::Tensor offs, bool is_dgrad, int cfg, bool has_sbf16, int flags) {
  const int M_tot = X.size(0), N_w = W.size(1), K_w = W.size(2) * 2;
  const int M_out = is_dgrad ? K_w : N_w;
  auto Y = torch::empty({M_tot, M_out}, X.options());
  if (M_tot == 0) return Y;
  if (cfg >= 6 && (M_out % 256) != 0) cfg = ((M_out % 192) == 0) ? 4 : 0;
  else if (cfg >= 3 && cfg <= 5 && (M_out % 192) != 0) cfg = 0;
  const bool cw = !is_dgrad && ((flags & 1) != 0);
  const bool l2g = (flags & 8) != 0;
  if (has_sbf16) {
    if (!is_dgrad) {
      if (l2g && !cw) {
        if (cfg == 2) launch_v9<128, 256, 128, 5, true, true, true, false, false, false, false, true>(X, W, S, GS, offs, Y);
        else          launch_v9<192, 192,  96, 6, true, true, true, false, false, false, false, true>(X, W, S, GS, offs, Y);
      } else if (cw) {
        switch (cfg) {
          case 2:  launch_v9<128, 256, 128, 5, true, true, true, false, true, false, false>(X, W, S, GS, offs, Y); break;
          case 4:  launch_v9<192, 128,  64, 8, true, true, true, false, true, false, false>(X, W, S, GS, offs, Y); break;
          case 5:  launch_v9<192, 192,  96, 6, true, true, true, false, true, false, false>(X, W, S, GS, offs, Y); break;
          case 6:  launch_v9<256,  96,  64, 8, true, true, true, false, true, false, false>(X, W, S, GS, offs, Y); break;
          default: launch_v9<256, 128,  64, 7, true, true, true, false, true, false, false>(X, W, S, GS, offs, Y); break;
        }
      } else {
        switch (cfg) {
          case 0:  launch_v9<128, 128,  64, 8, true, true, true, false, false, false, false>(X, W, S, GS, offs, Y); break;
          case 2:  launch_v9<128, 256, 128, 5, true, true, true, false, false, false, false>(X, W, S, GS, offs, Y); break;
          case 3:  launch_v9<192,  96,  64, 9, true, true, true, false, false, false, false>(X, W, S, GS, offs, Y); break;
          case 4:  launch_v9<192, 128,  64, 8, true, true, true, false, false, false, false>(X, W, S, GS, offs, Y); break;
          case 5:  launch_v9<192, 192,  96, 6, true, true, true, false, false, false, false>(X, W, S, GS, offs, Y); break;
          case 6:  launch_v9<256,  96,  64, 8, true, true, true, false, false, false, false>(X, W, S, GS, offs, Y); break;
          default: launch_v9<256, 128,  64, 7, true, true, true, false, false, false, false>(X, W, S, GS, offs, Y); break;
        }
      }
    } else {
      if (l2g) {
        if (cfg == 5) launch_v9<192, 192,  96, 6, true, true, true, true, false, false, false, true>(X, W, S, GS, offs, Y);
        else          launch_v9<128, 256, 128, 5, true, true, true, true, false, false, false, true>(X, W, S, GS, offs, Y);
      } else switch (cfg) {
        case 0:  launch_v9<128, 128,  64, 8, true, true, true, true, false, false, false>(X, W, S, GS, offs, Y); break;
        case 2:  launch_v9<128, 256, 128, 5, true, true, true, true, false, false, false>(X, W, S, GS, offs, Y); break;
        case 3:  launch_v9<192,  96,  64, 9, true, true, true, true, false, false, false>(X, W, S, GS, offs, Y); break;
        case 4:  launch_v9<192, 128,  64, 8, true, true, true, true, false, false, false>(X, W, S, GS, offs, Y); break;
        case 5:  launch_v9<192, 192,  96, 6, true, true, true, true, false, false, false>(X, W, S, GS, offs, Y); break;
        case 6:  launch_v9<256,  96,  64, 8, true, true, true, true, false, false, false>(X, W, S, GS, offs, Y); break;
        default: launch_v9<256, 128,  64, 7, true, true, true, true, false, false, false>(X, W, S, GS, offs, Y); break;
      }
    }
  } else {
    if (!is_dgrad) {
      if (cw) {
        if (cfg == 7)      launch_v9<256, 128,  64, 7, true, true, false, false, true, false, false>(X, W, S, GS, offs, Y);
        else if (cfg == 5) launch_v9<192, 192,  96, 6, true, true, false, false, true, false, false>(X, W, S, GS, offs, Y);
        else if (cfg == 4) launch_v9<192, 128,  64, 8, true, true, false, false, true, false, false>(X, W, S, GS, offs, Y);
        else               launch_v9<128, 256, 128, 5, true, true, false, false, true, false, false>(X, W, S, GS, offs, Y);
      } else {
        if (cfg == 7)      launch_v9<256, 128,  64, 7, true, true, false, false, false, false, false>(X, W, S, GS, offs, Y);
        else if (cfg == 4) launch_v9<192, 128,  64, 8, true, true, false, false, false, false, false>(X, W, S, GS, offs, Y);
        else if (cfg == 5) launch_v9<192, 192,  96, 6, true, true, false, false, false, false, false>(X, W, S, GS, offs, Y);
        else if (cfg == 0) launch_v9<128, 128,  64, 8, true, true, false, false, false, false, false>(X, W, S, GS, offs, Y);
        else               launch_v9<128, 256, 128, 5, true, true, false, false, false, false, false>(X, W, S, GS, offs, Y);
      }
    } else {
      if (cfg == 7)      launch_v9<256, 128,  64, 7, true, true, false, true, false, false, false>(X, W, S, GS, offs, Y);
      else if (cfg == 4) launch_v9<192, 128,  64, 8, true, true, false, true, false, false, false>(X, W, S, GS, offs, Y);
      else if (cfg == 5) launch_v9<192, 192,  96, 6, true, true, false, true, false, false, false>(X, W, S, GS, offs, Y);
      else if (cfg == 0) launch_v9<128, 128,  64, 8, true, true, false, true, false, false, false>(X, W, S, GS, offs, Y);
      else               launch_v9<128, 256, 128, 5, true, true, false, true, false, false, false>(X, W, S, GS, offs, Y);
    }
  }
  return Y;
}

torch::Tensor mxfp8_grouped_mm_v9(
    torch::Tensor X, torch::Tensor W, torch::Tensor S,
    torch::Tensor offs, bool is_dgrad, int cfg) {
  const int M_tot = X.size(0), N_w = W.size(1), K_w = W.size(2);
  const int M_out = is_dgrad ? K_w : N_w;
  auto Y = torch::empty({M_tot, M_out}, X.options());
  if (M_tot == 0) return Y;
  if (cfg == 4 && (M_out % 192) != 0) cfg = 0;
  if (!is_dgrad) {
    if (cfg == 4)      launch_v9<192, 128,  64, 6, true,  false, false, false, false, false, false>(X, W, S, c10::nullopt, offs, Y);
    else if (cfg == 0) launch_v9<128, 128,  64, 7, true,  false, false, false, false, false, false>(X, W, S, c10::nullopt, offs, Y);
    else               launch_v9<128, 256, 128, 5, false, false, false, false, false, false, false>(X, W, S, c10::nullopt, offs, Y);
  } else {
    if (cfg == 4)      launch_v9<192, 128,  64, 6, true,  false, false, true, false, false, false>(X, W, S, c10::nullopt, offs, Y);
    else if (cfg == 0) launch_v9<128, 128,  64, 7, true,  false, false, true, false, false, false>(X, W, S, c10::nullopt, offs, Y);
    else               launch_v9<128, 256, 128, 5, false, false, false, true, false, false, false>(X, W, S, c10::nullopt, offs, Y);
  }
  return Y;
}

std::tuple<torch::Tensor, torch::Tensor> pack_nvfp4_fwd_contig_glu(
    torch::Tensor W_pack, torch::Tensor S_bf16, int tm) {
  const int E = W_pack.size(0), N = W_pack.size(1), K = W_pack.size(2) * 2;
  TORCH_CHECK(tm == 128 || tm == 256, "glu tm must be 128 or 256");
  TORCH_CHECK(N % tm == 0, "N must be divisible by tm");
  auto w_out = torch::empty_like(W_pack);
  auto s_out = torch::empty_like(S_bf16);
  if (E == 0) return {w_out, s_out};
  dim3 grid(K >> 6, N >> 6, E);
  auto stream = c10::cuda::getCurrentCUDAStream(W_pack.device().index()).stream();
  pack_nvfp4_fwd_contig_glu_kernel<<<grid, 128, 0, stream>>>(
      reinterpret_cast<const uint4*>(W_pack.data_ptr()),
      reinterpret_cast<const uint4*>(S_bf16.data_ptr()),
      reinterpret_cast<uint4*>(w_out.data_ptr()),
      reinterpret_cast<uint4*>(s_out.data_ptr()),
      N >> 6, K >> 6, tm >> 6);
  return {w_out, s_out};
}

std::tuple<torch::Tensor, torch::Tensor> nvfp4_grouped_mm_glu_fwd(
    torch::Tensor X, torch::Tensor W, torch::Tensor S, torch::Tensor GS,
    torch::Tensor offs, int cfg, bool is_contig_w, double gc, double uc) {
  const int M_tot = X.size(0), N_w = W.size(1);
  auto Y = torch::empty({M_tot, N_w}, X.options());
  auto act = torch::empty({M_tot, N_w >> 1}, X.options());
  if (M_tot == 0) return {Y, act};
  auto* yp = reinterpret_cast<__nv_bfloat16*>(Y.data_ptr());
  auto* ap = reinterpret_cast<__nv_bfloat16*>(act.data_ptr());
  if (cfg == 7 && is_contig_w) {
    launch_v9<256, 128, 64, 7, true, true, true, false, true, false, false, 1, false>(X, W, S, GS, offs, yp, ap, nullptr, nullptr, nullptr, float(gc), float(uc));
  } else if (cfg == 7) {
    launch_v9<256, 128, 64, 7, true, true, true, false, false, false, false, 1, false>(X, W, S, GS, offs, yp, ap, nullptr, nullptr, nullptr, float(gc), float(uc));
  } else if (cfg == 0) {
    launch_v9<128, 128, 64, 8, true, true, true, false, false, false, false, 1, false>(X, W, S, GS, offs, yp, ap, nullptr, nullptr, nullptr, float(gc), float(uc));
  } else {
    launch_v9<128, 256, 128, 5, true, true, true, false, false, false, false, 1, false>(X, W, S, GS, offs, yp, ap, nullptr, nullptr, nullptr, float(gc), float(uc));
  }
  return {Y, act};
}

std::tuple<c10::optional<torch::Tensor>, c10::optional<torch::Tensor>> nvfp4_grouped_mm_glu_bwd(
    torch::Tensor X, torch::Tensor W, torch::Tensor S, torch::Tensor GS,
    torch::Tensor offs, torch::Tensor gu_in, torch::Tensor wt_in,
    int cfg, bool write_dgu, bool write_dw, double gc, double uc) {
  const int64_t M_tot = X.size(0);
  const int M_out = W.size(2) * 2;
  const int n_blk = M_out >> 6;
  c10::optional<torch::Tensor> d_gu, dw;
  if (write_dgu) d_gu = torch::empty_like(gu_in);
  if (write_dw) dw = torch::empty({M_tot}, X.options().dtype(torch::kFloat32));
  if (M_tot == 0) return {d_gu, dw};
  auto dw_part = write_dw ? torch::empty({M_tot, n_blk}, X.options().dtype(torch::kFloat32)) : torch::Tensor();
  auto* dgp = write_dgu ? reinterpret_cast<__nv_bfloat16*>(d_gu->data_ptr()) : nullptr;
  auto* gip = reinterpret_cast<const __nv_bfloat16*>(gu_in.data_ptr());
  auto* wtp = reinterpret_cast<const __nv_bfloat16*>(wt_in.data_ptr());
  float* dpp = write_dw ? dw_part.data_ptr<float>() : nullptr;
  if (cfg == 7 && (M_out % 256) == 0) {
    launch_v9<256, 128, 64, 7, true, true, true, true, false, false, false, 2, false>(X, W, S, GS, offs, nullptr, dgp, gip, wtp, dpp, float(gc), float(uc));
  } else if (cfg == 4 && (M_out % 192) == 0) {
    launch_v9<192, 128, 64, 8, true, true, true, true, false, false, false, 2, false>(X, W, S, GS, offs, nullptr, dgp, gip, wtp, dpp, float(gc), float(uc));
  } else if (cfg == 0) {
    launch_v9<128, 128, 64, 8, true, true, true, true, false, false, false, 2, false>(X, W, S, GS, offs, nullptr, dgp, gip, wtp, dpp, float(gc), float(uc));
  } else {
    launch_v9<128, 256, 128, 5, true, true, true, true, false, false, false, 2, false>(X, W, S, GS, offs, nullptr, dgp, gip, wtp, dpp, float(gc), float(uc));
  }
  if (write_dw) {
    auto st = c10::cuda::getCurrentCUDAStream(X.device().index()).stream();
    reduce_dw_parts_kernel<<<int((M_tot + 255) >> 8), 256, 0, st>>>(dpp, dw->data_ptr<float>(), M_tot, n_blk);
  }
  return {d_gu, dw};
}

std::tuple<torch::Tensor, torch::Tensor> mxfp8_grouped_mm_glu_fwd(
    torch::Tensor X, torch::Tensor W, torch::Tensor S,
    torch::Tensor offs, int cfg, double gc, double uc) {
  const int M_tot = X.size(0), N_w = W.size(1);
  auto Y = torch::empty({M_tot, N_w}, X.options());
  auto act = torch::empty({M_tot, N_w >> 1}, X.options());
  if (M_tot == 0) return {Y, act};
  auto* yp = reinterpret_cast<__nv_bfloat16*>(Y.data_ptr());
  auto* ap = reinterpret_cast<__nv_bfloat16*>(act.data_ptr());
  if (cfg == 0) {
    launch_v9<128, 128, 64, 7, true, false, false, false, false, false, false, 1, false>(X, W, S, c10::nullopt, offs, yp, ap, nullptr, nullptr, nullptr, float(gc), float(uc));
  } else {
    launch_v9<128, 256, 128, 5, false, false, false, false, false, false, false, 1, false>(X, W, S, c10::nullopt, offs, yp, ap, nullptr, nullptr, nullptr, float(gc), float(uc));
  }
  return {Y, act};
}

std::tuple<c10::optional<torch::Tensor>, c10::optional<torch::Tensor>> mxfp8_grouped_mm_glu_bwd(
    torch::Tensor X, torch::Tensor W, torch::Tensor S,
    torch::Tensor offs, torch::Tensor gu_in, torch::Tensor wt_in,
    int cfg, bool write_dgu, bool write_dw, double gc, double uc) {
  const int64_t M_tot = X.size(0);
  const int M_out = W.size(2);
  const int n_blk = M_out >> 6;
  c10::optional<torch::Tensor> d_gu, dw;
  if (write_dgu) d_gu = torch::empty_like(gu_in);
  if (write_dw) dw = torch::empty({M_tot}, X.options().dtype(torch::kFloat32));
  if (M_tot == 0) return {d_gu, dw};
  auto dw_part = write_dw ? torch::empty({M_tot, n_blk}, X.options().dtype(torch::kFloat32)) : torch::Tensor();
  auto* dgp = write_dgu ? reinterpret_cast<__nv_bfloat16*>(d_gu->data_ptr()) : nullptr;
  auto* gip = reinterpret_cast<const __nv_bfloat16*>(gu_in.data_ptr());
  auto* wtp = reinterpret_cast<const __nv_bfloat16*>(wt_in.data_ptr());
  float* dpp = write_dw ? dw_part.data_ptr<float>() : nullptr;
  if (cfg == 4 && (M_out % 192) == 0) {
    launch_v9<192, 128, 64, 6, true, false, false, true, false, false, false, 2, false>(X, W, S, c10::nullopt, offs, nullptr, dgp, gip, wtp, dpp, float(gc), float(uc));
  } else {
    launch_v9<128, 256, 128, 5, false, false, false, true, false, false, false, 2, false>(X, W, S, c10::nullopt, offs, nullptr, dgp, gip, wtp, dpp, float(gc), float(uc));
  }
  if (write_dw) {
    auto st = c10::cuda::getCurrentCUDAStream(X.device().index()).stream();
    reduce_dw_parts_kernel<<<int((M_tot + 255) >> 8), 256, 0, st>>>(dpp, dw->data_ptr<float>(), M_tot, n_blk);
  }
  return {d_gu, dw};
}

} // namespace halo_sm90_lowp

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("repack_bank", &halo_sm90_lowp::repack_bank, "Bijective SM90 RS-WGMMA v2 prepack/unpack");
  m.def("expand_nvfp4_scales_bf16", &halo_sm90_lowp::expand_nvfp4_scales_bf16, "Exact *2^118 E4M3->BF16 scale expansion");
  m.def("pack_nvfp4_fwd_contig", &halo_sm90_lowp::pack_nvfp4_fwd_contig, "TM-contiguous FWD NVFP4 weight+scale cache");
  m.def("pack_nvfp4_fwd_contig_glu", &halo_sm90_lowp::pack_nvfp4_fwd_contig_glu, "Paired gate/up TM-contiguous FWD NVFP4 cache");
  m.def("nvfp4_grouped_mm_v9", &halo_sm90_lowp::nvfp4_grouped_mm_v9, "SM90 v9 NVFP4 grouped GEMM");
  m.def("mxfp8_grouped_mm_v9", &halo_sm90_lowp::mxfp8_grouped_mm_v9, "SM90 v9 MXFP8 grouped GEMM");
  m.def("nvfp4_grouped_mm_glu_fwd", &halo_sm90_lowp::nvfp4_grouped_mm_glu_fwd, "Fused SM90 v9 NVFP4 gate_up + softcapped SiLU GLU fwd");
  m.def("nvfp4_grouped_mm_glu_bwd", &halo_sm90_lowp::nvfp4_grouped_mm_glu_bwd, "Fused SM90 v9 NVFP4 down dgrad + softcapped SiLU GLU bwd adjoint");
  m.def("mxfp8_grouped_mm_glu_fwd", &halo_sm90_lowp::mxfp8_grouped_mm_glu_fwd, "Fused SM90 v9 MXFP8 gate_up + softcapped SiLU GLU fwd");
  m.def("mxfp8_grouped_mm_glu_bwd", &halo_sm90_lowp::mxfp8_grouped_mm_glu_bwd, "Fused SM90 v9 MXFP8 down dgrad + softcapped SiLU GLU bwd adjoint");
}
