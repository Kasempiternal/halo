// SM90a (Hopper) Unified RS-WGMMA Persistent Grouped GEMM for Native NVFP4 (W4A16) and MXFP8 (W8A16).
// Zero-extra-VRAM in-place prepack kept as exact 3D [E, N, K/2|K] & [E, N, K/16|K/32] views:
//   - Pure 32-bit shared-memory byte addressing + explicit ld.shared/st.shared PTX (zero generic LD.E/ST.E).
//   - Pre-interleaved [E][N/64][K/64][wn=4][wk=4][lane=32][4B|8B] weights + [wn=4][g=8][wk=4|2][2B] scales
//     loaded via 1D TMA cp.async.bulk (zero 8x L2 sector amplification, zero PRMT on weight nibbles).
//   - Unified RS-WGMMA for both FWD and DGRAD using 16x movmatrix.m8n8.trans.b16 + (a1<->a2) swap in DGRAD
//     (zero sA SMEM buffer, zero intra-K barriers, zero SMEM bank conflicts, higher stage count).
//   - Per-tile variable-TN ({32,64,96,128} or {64,128,192,256}) greedy tail + 4-bucket SMEM LPT scheduling
//     (zero global atomics, CUDAGraph-safe, bitwise deterministic).
//   - Optional 3-warp idle-producer cp.async.cg.16 swizzled gather from unpermuted L2-resident [T, K] inputs.
//   - Per-warpgroup SW128 sC epilogue via __shfl_xor_sync(4) -> st.shared.u32 (32/32 banks, no cross-WG bar).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <mutex>

namespace halo_sm90_lowp {

// --- Explicit shared-memory PTX helpers (avoid nvcc losing .shared state space via uintptr_t) ---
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

// --- Mbarrier & Async Copy PTX ---
__device__ __forceinline__ void mbar_init_u32(uint32_t addr, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx_u32(uint32_t addr, uint32_t tx_bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(tx_bytes));
}
__device__ __forceinline__ void mbar_arrive_u32(uint32_t addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr));
}
__device__ __forceinline__ void cp_async_mbar_arrive_u32(uint32_t addr) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(addr));
}
__device__ __forceinline__ void mbar_wait_parity_u32(uint32_t addr, int phase) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra.uni LAB_WAIT;\n"
      "}\n"
      :: "r"(addr), "r"(phase) : "memory");
}
__device__ __forceinline__ void cp_async_bulk_1d(
    uint32_t saddr, const void* gptr, uint32_t bar_addr, uint32_t bytes) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1], %2, [%3];\n"
      :: "r"(saddr), "l"(gptr), "r"(bytes), "r"(bar_addr) : "memory");
}
__device__ __forceinline__ void tma_load_2d_u32(
    uint32_t saddr, const CUtensorMap* desc, uint32_t bar_addr, int32_t c0, int32_t c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(saddr), "l"(desc), "r"(bar_addr), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void cp_async_cg_16_zfill(uint32_t saddr, const void* gptr, int src_bytes) {
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(saddr), "l"(gptr), "r"(src_bytes) : "memory");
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

// --- Exact E4M3FN -> biased BF16x2, E8M0 broadcast, and zero-PRMT prepacked E2M1x8 decode ---
template <uint32_t BIAS_ADD>
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2_biased(uint16_t p16) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(p16));
  uint32_t abs_h = h2 & 0x7FFF7FFFu;
  uint32_t nz_flag = ((abs_h + 0x7FFF7FFFu) & 0x80008000u) >> 15;
  uint32_t bias = nz_flag * BIAS_ADD;
  return (h2 & 0x80008000u) | (((abs_h >> 3) & 0x0FFF0FFFu) + bias);
}
__device__ __forceinline__ uint32_t e8m0_broadcast(uint8_t e) {
  uint32_t b = uint32_t(e) << 7;
  return b | (b << 16);
}
__device__ __forceinline__ uint32_t decode_e4m3_x2_scaled(uint16_t p16, uint32_t s2) {
  uint32_t bf2 = e4m3x2_to_bf16x2_biased<0x3800u>(p16);
  uint32_t out;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(out) : "r"(bf2), "r"(s2));
  return out;
}

// Prepacked lane uint32_t layout for 16_N x 16_K NVFP4 subtile:
//   [3:0]=(r0,2t)   [19:16]=(r0,2t+1)   -> a0 (mag << 6, sgn << 12)
//   [7:4]=(r0,8+2t) [23:20]=(r0,8+2t+1) -> a2 (mag << 2, sgn << 8)
//   [11:8]=(r8,2t)  [27:24]=(r8,2t+1)   -> a1 (mag >> 2, sgn << 4)
//   [15:12]=(r8,8+2t)[31:28]=(r8,8+2t+1)-> a3 (mag >> 6, sgn << 0)
// Left shifts use mul.lo.u32 -> IMAD.SHL on FMA pipe to avoid ALU pipe saturation.
__device__ __forceinline__ void decode_e2m1_x8_packed(
    uint32_t w, uint32_t s_r0, uint32_t s_r8,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  constexpr uint32_t MAG = 0x01C001C0u;
  constexpr uint32_t SGN = 0x80008000u;
  uint32_t bf0 = lop3_and_or(imad_shl_u32(w, 64u),   MAG, imad_shl_u32(w, 4096u) & SGN);
  uint32_t bf2 = lop3_and_or(imad_shl_u32(w, 4u),    MAG, imad_shl_u32(w, 256u)  & SGN);
  uint32_t bf1 = lop3_and_or(w >> 2u,                MAG, imad_shl_u32(w, 16u)   & SGN);
  uint32_t bf3 = lop3_and_or(w >> 6u,                MAG, w                      & SGN);
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(a0) : "r"(bf0), "r"(s_r0));
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(a2) : "r"(bf2), "r"(s_r0));
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(a1) : "r"(bf1), "r"(s_r8));
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(a3) : "r"(bf3), "r"(s_r8));
}

// --- Native SM90 RS-WGMMA Macros (N in {32, 64, 96, 128, 192, 256}) ---
#define HALO_OUT16(b) \
  "+f"(d[(b)+0]),"+f"(d[(b)+1]),"+f"(d[(b)+2]),"+f"(d[(b)+3]), \
  "+f"(d[(b)+4]),"+f"(d[(b)+5]),"+f"(d[(b)+6]),"+f"(d[(b)+7]), \
  "+f"(d[(b)+8]),"+f"(d[(b)+9]),"+f"(d[(b)+10]),"+f"(d[(b)+11]), \
  "+f"(d[(b)+12]),"+f"(d[(b)+13]),"+f"(d[(b)+14]),"+f"(d[(b)+15])
#define HALO_OUT32(b) HALO_OUT16(b), HALO_OUT16((b)+16)
#define HALO_OUT64(b) HALO_OUT32(b), HALO_OUT32((b)+32)

#define HALO_STR_0_15   "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15"
#define HALO_STR_16_31  "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"
#define HALO_STR_32_47  "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47"
#define HALO_STR_48_63  "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
#define HALO_STR_64_79  "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79"
#define HALO_STR_80_95  "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95"
#define HALO_STR_96_111 "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111"
#define HALO_STR_112_127 "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127"

template <int TN>
__device__ __forceinline__ void wgmma_rs_k16(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b);

template <> __device__ __forceinline__ void wgmma_rs_k16<32>(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {" HALO_STR_0_15 "}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : HALO_OUT16(0) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
}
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

// --- Bijective Prepack / Unpack Kernels (1 CTA of 512 threads = 16 warps = one 64_N x 64_K super-tile) ---
template <bool IS_UNPACK>
__global__ void repack_nvfp4_kernel(
    const uint8_t* __restrict__ w_in, const uint8_t* __restrict__ s_in,
    uint8_t* __restrict__ w_out, uint8_t* __restrict__ s_out,
    int N, int K) {
  const int kb = blockIdx.x;
  const int nb = blockIdx.y;
  const int e  = blockIdx.z;
  const int Kb = K >> 6;
  const int Nb = N >> 6;
  const int tid = threadIdx.x;
  const int sub = tid >> 5;
  const int wn = sub >> 2;
  const int wk = sub & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int r0 = (nb << 6) + (wn << 4) + g;
  const int r8 = r0 + 8;
  const int k_base = (kb << 6) + (wk << 4);
  const int k0_b = (k_base + (t << 1)) >> 1;
  const int k8_b = (k_base + 8 + (t << 1)) >> 1;
  const int64_t w_row_str = K >> 1;
  const int64_t w_e_off = int64_t(e) * int64_t(N) * w_row_str;
  const int64_t blk_id = (int64_t(e) * Nb + nb) * Kb + kb;
  const int64_t p_w_idx = blk_id * 512 + sub * 32 + lane;

  const int64_t s_row_str = K >> 4;
  const int64_t s_e_off = int64_t(e) * int64_t(N) * s_row_str;
  const int s_col = (kb << 2) + wk;
  const int64_t p_s_idx = blk_id * 128 + (wn * 8 + g) * 4 + wk;

  if constexpr (!IS_UNPACK) {
    uint32_t b0 = w_in[w_e_off + int64_t(r0) * w_row_str + k0_b];
    uint32_t b2 = w_in[w_e_off + int64_t(r0) * w_row_str + k8_b];
    uint32_t b1 = w_in[w_e_off + int64_t(r8) * w_row_str + k0_b];
    uint32_t b3 = w_in[w_e_off + int64_t(r8) * w_row_str + k8_b];
    uint32_t p = (b0 & 0xFu) | ((b2 & 0xFu) << 4) | ((b1 & 0xFu) << 8) | ((b3 & 0xFu) << 12) |
                 ((b0 >> 4) << 16) | ((b2 >> 4) << 20) | ((b1 >> 4) << 24) | ((b3 >> 4) << 28);
    reinterpret_cast<uint32_t*>(w_out)[p_w_idx] = p;
    if (t == 0) {
      uint16_t sp = uint16_t(s_in[s_e_off + int64_t(r0) * s_row_str + s_col]) |
                    (uint16_t(s_in[s_e_off + int64_t(r8) * s_row_str + s_col]) << 8);
      reinterpret_cast<uint16_t*>(s_out)[p_s_idx] = sp;
    }
  } else {
    uint32_t p = reinterpret_cast<const uint32_t*>(w_in)[p_w_idx];
    w_out[w_e_off + int64_t(r0) * w_row_str + k0_b] = uint8_t((p & 0xFu) | (((p >> 16) & 0xFu) << 4));
    w_out[w_e_off + int64_t(r0) * w_row_str + k8_b] = uint8_t(((p >> 4) & 0xFu) | (((p >> 20) & 0xFu) << 4));
    w_out[w_e_off + int64_t(r8) * w_row_str + k0_b] = uint8_t(((p >> 8) & 0xFu) | (((p >> 24) & 0xFu) << 4));
    w_out[w_e_off + int64_t(r8) * w_row_str + k8_b] = uint8_t(((p >> 12) & 0xFu) | (((p >> 28) & 0xFu) << 4));
    if (t == 0) {
      uint16_t sp = reinterpret_cast<const uint16_t*>(s_in)[p_s_idx];
      s_out[s_e_off + int64_t(r0) * s_row_str + s_col] = uint8_t(sp & 0xFFu);
      s_out[s_e_off + int64_t(r8) * s_row_str + s_col] = uint8_t(sp >> 8);
    }
  }
}

template <bool IS_UNPACK>
__global__ void repack_mxfp8_kernel(
    const uint8_t* __restrict__ w_in, const uint8_t* __restrict__ s_in,
    uint8_t* __restrict__ w_out, uint8_t* __restrict__ s_out,
    int N, int K) {
  const int kb = blockIdx.x;
  const int nb = blockIdx.y;
  const int e  = blockIdx.z;
  const int Kb = K >> 6;
  const int Nb = N >> 6;
  const int tid = threadIdx.x;
  const int sub = tid >> 5;
  const int wn = sub >> 2;
  const int wk = sub & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int r0 = (nb << 6) + (wn << 4) + g;
  const int r8 = r0 + 8;
  const int k_base = (kb << 6) + (wk << 4);
  const int k0 = k_base + (t << 1);
  const int k8 = k0 + 8;
  const int64_t w_e_off = int64_t(e) * int64_t(N) * int64_t(K);
  const int64_t blk_id = (int64_t(e) * Nb + nb) * Kb + kb;
  const int64_t p_w_idx = blk_id * 512 + sub * 32 + lane;

  const int64_t s_row_str = K >> 5;
  const int64_t s_e_off = int64_t(e) * int64_t(N) * s_row_str;
  const int wkp = wk >> 1;
  const int s_col = (kb << 1) + wkp;
  const int64_t p_s_idx = blk_id * 64 + (wn * 8 + g) * 2 + wkp;

  if constexpr (!IS_UNPACK) {
    uint16_t p0 = *reinterpret_cast<const uint16_t*>(w_in + w_e_off + int64_t(r0) * K + k0);
    uint16_t p1 = *reinterpret_cast<const uint16_t*>(w_in + w_e_off + int64_t(r8) * K + k0);
    uint16_t p2 = *reinterpret_cast<const uint16_t*>(w_in + w_e_off + int64_t(r0) * K + k8);
    uint16_t p3 = *reinterpret_cast<const uint16_t*>(w_in + w_e_off + int64_t(r8) * K + k8);
    reinterpret_cast<uint2*>(w_out)[p_w_idx] =
        make_uint2(uint32_t(p0) | (uint32_t(p1) << 16), uint32_t(p2) | (uint32_t(p3) << 16));
    if (t == 0 && (wk & 1) == 0) {
      uint16_t sp = uint16_t(s_in[s_e_off + int64_t(r0) * s_row_str + s_col]) |
                    (uint16_t(s_in[s_e_off + int64_t(r8) * s_row_str + s_col]) << 8);
      reinterpret_cast<uint16_t*>(s_out)[p_s_idx] = sp;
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

// --- Unified RS-WGMMA Persistent Grouped GEMM Kernel (v7) ---
constexpr int MAX_LPT_PAIRS = 1024;

template <int TM, int TN_MAX, int STAGES, bool IS_NVFP4, bool IS_DGRAD, bool HAS_GATHER>
__global__ __launch_bounds__(384, 1)
void sm90_lowp_grouped_v7_kernel(
    const __grid_constant__ CUtensorMap tma_x,
    const __nv_bfloat16* __restrict__ X_unperm,
    const int32_t* __restrict__ gather_idx,
    const uint8_t* __restrict__ W_pack,
    const uint8_t* __restrict__ S_pack,
    const float* __restrict__ GS,
    const int32_t* __restrict__ offs,
    __nv_bfloat16* __restrict__ Y,
    int E,
    int N_w,
    int K_w)
{
  static_assert(TM == 128 && (TN_MAX == 128 || TN_MAX == 192 || TN_MAX == 256));
  constexpr int TK = 64;
  constexpr int HALF = TN_MAX / 2; // 64 (for 128), 96 (for 192), 128 (for 256)
  constexpr int B_STAGE_BYTES = TN_MAX * TK * 2;
  constexpr int W_BLK_B = IS_NVFP4 ? 2048 : 4096; // one 64x64 super-tile
  constexpr int S_BLK_B = IS_NVFP4 ? 256  : 128;
  constexpr int W_STAGE_BYTES = 2 * W_BLK_B;
  constexpr int S_STAGE_BYTES = 2 * S_BLK_B;
  constexpr uint32_t WS_TX_BYTES = uint32_t(W_STAGE_BYTES + S_STAGE_BYTES);
  constexpr int SC_ROWS = 32;
  constexpr int SC_WG_BYTES = SC_ROWS * 64 * 2; // 4096B per WG (SW128 64-BF16 rows, 0 padding)

  extern __shared__ char smem_raw[];
  const uint32_t base_s = __shfl_sync(0xFFFFFFFFu, (to_smem_u32(smem_raw) + 1023u) & ~1023u, 0);
  const uint32_t sB_base_u32 = base_s;
  const uint32_t sW_base_u32 = sB_base_u32 + STAGES * B_STAGE_BYTES;
  const uint32_t sS_base_u32 = sW_base_u32 + STAGES * W_STAGE_BYTES;
  const uint32_t sC_base_u32 = (sS_base_u32 + STAGES * S_STAGE_BYTES + 127u) & ~127u;
  const uint32_t full_bar_u32  = sC_base_u32 + 2 * SC_WG_BYTES;
  const uint32_t empty_bar_u32 = full_bar_u32 + STAGES * 8u;
  const uint32_t offs_s_u32    = empty_bar_u32 + STAGES * 8u;
  const uint32_t prefix_s_u32  = offs_s_u32 + 256u * 4u;
  const uint32_t pairs_s_u32   = prefix_s_u32 + 260u * 4u;
  const uint32_t row_idx_u32   = pairs_s_u32 + MAX_LPT_PAIRS * 4u; // 256 * 4B when HAS_GATHER

  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int ltid = tid & 127;

  if (tid < E) st_s32(offs_s_u32 + uint32_t(tid) * 4u, uint32_t(offs[tid]));
  if (tid < STAGES) {
    mbar_init_u32(full_bar_u32 + uint32_t(tid) * 8u, HAS_GATHER ? 97 : 1);
    mbar_init_u32(empty_bar_u32 + uint32_t(tid) * 8u, 8); // 2 consumer WGs x 4 warps
  }
  __syncthreads();

  const int Nb = N_w >> 6;
  const int Kb = K_w >> 6;
  const int M_out = IS_DGRAD ? K_w : N_w;
  const int K_red = IS_DGRAD ? N_w : K_w;
  const int n_m_tiles = M_out >> 7;
  const int n_k_tiles = K_red >> 6;

  // Build prefix + 2-bucket LPT pair_desc[] (full TN_MAX tiles first, HALF tail tiles last; 0 stack bytes).
  if (tid == 0) {
    int n_full = 0;
    int acc_p = 0;
    st_s32(prefix_s_u32, 0u);
    for (int e = 0; e < E; ++e) {
      int m0 = (e == 0) ? 0 : int(ld_s32(offs_s_u32 + uint32_t(e - 1) * 4u));
      int m1 = int(ld_s32(offs_s_u32 + uint32_t(e) * 4u));
      int cnt = m1 - m0;
      int np = (cnt > 0) ? ((cnt + TN_MAX - 1) / TN_MAX) : 0;
      acc_p += np;
      st_s32(prefix_s_u32 + uint32_t(e + 1) * 4u, uint32_t(acc_p));
      if (np > 0) {
        n_full += (np - 1);
        int tail = cnt - (np - 1) * TN_MAX;
        if (tail > HALF) ++n_full;
      }
    }
    if (acc_p <= MAX_LPT_PAIRS) {
      int pf = 0;
      int ph = n_full;
      for (int e = 0; e < E; ++e) {
        int m0 = (e == 0) ? 0 : int(ld_s32(offs_s_u32 + uint32_t(e - 1) * 4u));
        int m1 = int(ld_s32(offs_s_u32 + uint32_t(e) * 4u));
        int cnt = m1 - m0;
        if (cnt <= 0) continue;
        int np = (cnt + TN_MAX - 1) / TN_MAX;
        for (int nt = 0; nt < np - 1; ++nt) {
          st_s32(pairs_s_u32 + uint32_t(pf++) * 4u, uint32_t(e) | (uint32_t(nt) << 10) | (1u << 26));
        }
        int tail = cnt - (np - 1) * TN_MAX;
        uint32_t is_full = (tail > HALF) ? 1u : 0u;
        uint32_t desc = uint32_t(e) | (uint32_t(np - 1) << 10) | (is_full << 26);
        int dst_p = is_full ? pf++ : ph++;
        st_s32(pairs_s_u32 + uint32_t(dst_p) * 4u, desc);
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
      int rem = tok_len - n_tile_out * TN_MAX;
      tn_code = (rem > HALF) ? 1 : 0;
    }
  };

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if constexpr (!HAS_GATHER) {
      if (ltid != 0) return;
    } else {
      if (ltid >= 1 && ltid < 32) return;
    }

    int stage = 0;
    int empty_phase = 1;
    int total_issued = 0;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
      int e, m_tile, n_tile, tok_start, tok_len, tn_code;
      decode_tile(tile_id, e, m_tile, n_tile, tok_start, tok_len, tn_code);
      const int n0_tok = n_tile * TN_MAX;
      const int g_tok0 = tok_start + n0_tok;
      const bool is_full_tn = (tn_code != 0);
      const int eff_tn = is_full_tn ? TN_MAX : HALF;
      const int valid_rows = min(eff_tn, tok_len - n0_tok);
      const int64_t e_blk_base = int64_t(e) * int64_t(Nb) * int64_t(Kb);

      if constexpr (HAS_GATHER) {
        // Warps 1..3 (96 threads) cooperatively load gather_idx once per tile into SMEM.
        if (ltid >= 32) {
          int gtid = ltid - 32;
          for (int r = gtid; r < valid_rows; r += 96) {
            st_s32(row_idx_u32 + uint32_t(r) * 4u, uint32_t(gather_idx[g_tok0 + r]));
          }
          named_bar_sync<1, 96>();
        }
      }

      for (int kt = 0; kt < n_k_tiles; ++kt) {
        if (total_issued >= STAGES) {
          mbar_wait_parity_u32(empty_bar_u32 + uint32_t(stage) * 8u, empty_phase);
        }
        const int k0 = kt << 6;
        const uint32_t sb_dst = sB_base_u32 + uint32_t(stage) * B_STAGE_BYTES;
        const uint32_t sw_dst = sW_base_u32 + uint32_t(stage) * W_STAGE_BYTES;
        const uint32_t ss_dst = sS_base_u32 + uint32_t(stage) * S_STAGE_BYTES;
        const uint32_t fbar   = full_bar_u32 + uint32_t(stage) * 8u;

        if (ltid == 0) {
          uint32_t tx_b = HAS_GATHER ? WS_TX_BYTES : (WS_TX_BYTES + uint32_t(eff_tn * TK * 2));
          mbar_expect_tx_u32(fbar, tx_b);
          if constexpr (!IS_DGRAD) {
            int64_t b0 = e_blk_base + int64_t(m_tile * 2) * Kb + kt;
            int64_t b1 = b0 + Kb;
            cp_async_bulk_1d(sw_dst,           W_pack + b0 * W_BLK_B, fbar, W_BLK_B);
            cp_async_bulk_1d(sw_dst + W_BLK_B, W_pack + b1 * W_BLK_B, fbar, W_BLK_B);
            cp_async_bulk_1d(ss_dst,           S_pack + b0 * S_BLK_B, fbar, S_BLK_B);
            cp_async_bulk_1d(ss_dst + S_BLK_B, S_pack + b1 * S_BLK_B, fbar, S_BLK_B);
          } else {
            int64_t b0 = e_blk_base + int64_t(kt) * Kb + int64_t(m_tile * 2);
            cp_async_bulk_1d(sw_dst, W_pack + b0 * W_BLK_B, fbar, W_STAGE_BYTES);
            cp_async_bulk_1d(ss_dst, S_pack + b0 * S_BLK_B, fbar, S_STAGE_BYTES);
          }
          if constexpr (!HAS_GATHER) {
            tma_load_2d_u32(sb_dst, &tma_x, fbar, k0, g_tok0);
            if (is_full_tn) tma_load_2d_u32(sb_dst + uint32_t(HALF * 128), &tma_x, fbar, k0, g_tok0 + HALF);
          }
          mbar_arrive_u32(fbar);
        } else if constexpr (HAS_GATHER) {
          const int gtid = ltid - 32;
          const int r_grp = gtid >> 3; // 0..11 (12 rows per iteration)
          const int c8 = gtid & 7;     // 0..7  (8 x 16B = 128B cache line)
          for (int r = r_grp; r < eff_tn; r += 12) {
            bool ok = (r < valid_rows);
            int32_t src_tok = ok ? int32_t(ld_s32(row_idx_u32 + uint32_t(r) * 4u)) : 0;
            uint32_t dst_s = sb_dst + uint32_t(r) * 128u + uint32_t((c8 ^ (r & 7)) << 4);
            const void* gptr = X_unperm + int64_t(src_tok) * int64_t(K_red) + k0 + (c8 << 3);
            cp_async_cg_16_zfill(dst_s, gptr, ok ? 16 : 0);
          }
          cp_async_mbar_arrive_u32(fbar);
        }

        ++total_issued;
        ++stage;
        if (stage == STAGES) {
          stage = 0;
          empty_phase = (total_issued > STAGES) ? (empty_phase ^ 1) : 0;
        }
      }
      if constexpr (HAS_GATHER) {
        if (ltid >= 32) named_bar_sync<1, 96>();
      }
    }
  } else {
    setmaxnreg_inc<240>();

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

    constexpr int ACC_MAX = TN_MAX / 2;
    float acc[ACC_MAX];

    int stage = 0;
    int full_phase = 0;
    auto advance_stage = [&]() {
      ++stage;
      if (stage == STAGES) { stage = 0; full_phase ^= 1; }
    };

    auto decode_packed_rs = [&](uint32_t sw_u32, uint32_t ss_u32, uint32_t out[4][4]) {
      if constexpr (IS_NVFP4) {
        if constexpr (!IS_DGRAD) {
          uint2 s_all = ld_s64(ss_u32 + uint32_t(c_wg) * 256u + uint32_t(warp * 8 + groupID) * 8u);
          uint32_t wb = sw_u32 + uint32_t(c_wg) * 2048u + uint32_t(warp) * 512u + uint32_t(lane) * 4u;
          uint16_t sp[4] = {
              uint16_t(s_all.x & 0xFFFFu), uint16_t(s_all.x >> 16),
              uint16_t(s_all.y & 0xFFFFu), uint16_t(s_all.y >> 16)};
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            uint32_t sbf = e4m3x2_to_bf16x2_biased<0x7300u>(sp[ks]);
            uint32_t sr0 = prmt_b32(sbf, 0x1010u);
            uint32_t sr8 = prmt_b32(sbf, 0x3232u);
            uint32_t w = ld_s32(wb + uint32_t(ks) * 128u);
            decode_e2m1_x8_packed(w, sr0, sr8, out[ks][0], out[ks][1], out[ks][2], out[ks][3]);
          }
        } else {
          uint32_t sb = ss_u32 + uint32_t(c_wg) * 256u + uint32_t(groupID) * 8u + uint32_t(warp) * 2u;
          uint32_t wb = sw_u32 + uint32_t(c_wg) * 2048u + uint32_t(warp) * 128u + uint32_t(lane) * 4u;
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            uint16_t sp = ld_s16(sb + uint32_t(ks) * 64u);
            uint32_t sbf = e4m3x2_to_bf16x2_biased<0x7300u>(sp);
            uint32_t sr0 = prmt_b32(sbf, 0x1010u);
            uint32_t sr8 = prmt_b32(sbf, 0x3232u);
            uint32_t w = ld_s32(wb + uint32_t(ks) * 512u);
            uint32_t t0, t1, t2, t3;
            decode_e2m1_x8_packed(w, sr0, sr8, t0, t1, t2, t3);
            out[ks][0] = movmatrix_trans_b16(t0);
            out[ks][1] = movmatrix_trans_b16(t2);
            out[ks][2] = movmatrix_trans_b16(t1);
            out[ks][3] = movmatrix_trans_b16(t3);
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
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            uint2 w = ld_s64(wb + uint32_t(ks) * 256u);
            uint32_t sr0 = (ks < 2) ? sr0_0 : sr0_1;
            uint32_t sr8 = (ks < 2) ? sr8_0 : sr8_1;
            out[ks][0] = decode_e4m3_x2_scaled(uint16_t(w.x & 0xFFFFu), sr0);
            out[ks][1] = decode_e4m3_x2_scaled(uint16_t(w.x >> 16),     sr8);
            out[ks][2] = decode_e4m3_x2_scaled(uint16_t(w.y & 0xFFFFu), sr0);
            out[ks][3] = decode_e4m3_x2_scaled(uint16_t(w.y >> 16),     sr8);
          }
        } else {
          uint32_t sb = ss_u32 + uint32_t(c_wg) * 128u + uint32_t(groupID) * 4u + uint32_t(warp >> 1) * 2u;
          uint32_t wb = sw_u32 + uint32_t(c_wg) * 4096u + uint32_t(warp) * 256u + uint32_t(lane) * 8u;
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            uint16_t sp = ld_s16(sb + uint32_t(ks) * 32u);
            uint32_t sr0 = e8m0_broadcast(uint8_t(sp & 0xFFu));
            uint32_t sr8 = e8m0_broadcast(uint8_t(sp >> 8));
            uint2 w = ld_s64(wb + uint32_t(ks) * 1024u);
            uint32_t t0 = decode_e4m3_x2_scaled(uint16_t(w.x & 0xFFFFu), sr0);
            uint32_t t1 = decode_e4m3_x2_scaled(uint16_t(w.x >> 16),     sr8);
            uint32_t t2 = decode_e4m3_x2_scaled(uint16_t(w.y & 0xFFFFu), sr0);
            uint32_t t3 = decode_e4m3_x2_scaled(uint16_t(w.y >> 16),     sr8);
            out[ks][0] = movmatrix_trans_b16(t0);
            out[ks][1] = movmatrix_trans_b16(t2);
            out[ks][2] = movmatrix_trans_b16(t1);
            out[ks][3] = movmatrix_trans_b16(t3);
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
        mbar_wait_parity_u32(full_bar_u32 + uint32_t(stage) * 8u, full_phase);
        decode_packed_rs(sW_base_u32 + uint32_t(stage) * W_STAGE_BYTES,
                         sS_base_u32 + uint32_t(stage) * S_STAGE_BYTES, ra0);
        issue_wgmma_burst(ra0, stage);
        if (prev_stage >= 0) {
          wgmma_wait<1>();
          fence_ra_regs(ra1);
          if (lane == 0) mbar_arrive_u32(empty_bar_u32 + uint32_t(prev_stage) * 8u);
        }
        prev_stage = stage;
        advance_stage();

        mbar_wait_parity_u32(full_bar_u32 + uint32_t(stage) * 8u, full_phase);
        decode_packed_rs(sW_base_u32 + uint32_t(stage) * W_STAGE_BYTES,
                         sS_base_u32 + uint32_t(stage) * S_STAGE_BYTES, ra1);
        issue_wgmma_burst(ra1, stage);
        wgmma_wait<1>();
        fence_ra_regs(ra0);
        if (lane == 0) mbar_arrive_u32(empty_bar_u32 + uint32_t(prev_stage) * 8u);
        prev_stage = stage;
        advance_stage();
      }
      if (kt < n_k_tiles) {
        mbar_wait_parity_u32(full_bar_u32 + uint32_t(stage) * 8u, full_phase);
        decode_packed_rs(sW_base_u32 + uint32_t(stage) * W_STAGE_BYTES,
                         sS_base_u32 + uint32_t(stage) * S_STAGE_BYTES, ra0);
        issue_wgmma_burst(ra0, stage);
        if (prev_stage >= 0) {
          wgmma_wait<1>();
          fence_ra_regs(ra1);
          if (lane == 0) mbar_arrive_u32(empty_bar_u32 + uint32_t(prev_stage) * 8u);
        }
        prev_stage = stage;
        advance_stage();
      }

      wgmma_wait<0>();
      fence_ra_regs(ra0);
      fence_ra_regs(ra1);
      fence_acc_regs(acc, ACC_N);
      if (prev_stage >= 0 && lane == 0) mbar_arrive_u32(empty_bar_u32 + uint32_t(prev_stage) * 8u);

      // Per-WG conflict-free SW128 epilogue: __shfl_xor_sync(4) -> st.shared.u32, ld.shared.v4 -> STG.128.
      const float gs = IS_NVFP4 ? (GS[e] * 256.0f) : 1.0f;
      const int wg_col0 = m0_out + c_wg * 64;
      constexpr int N_SUBS = EFF_TN / SC_ROWS;
      #pragma unroll
      for (int ns = 0; ns < N_SUBS; ++ns) {
        int n_sub0 = ns * SC_ROWS;
        if (n0_tok + n_sub0 < tok_len) {
          #pragma unroll
          for (int sg = 0; sg < 4; ++sg) {
            int g = ns * 4 + sg;
            int r_dst = sg * 8 + 2 * t + is_odd;
            float v0 = IS_NVFP4 ? (acc[4 * g + 0] * gs) : acc[4 * g + 0];
            float v1 = IS_NVFP4 ? (acc[4 * g + 1] * gs) : acc[4 * g + 1];
            float v2 = IS_NVFP4 ? (acc[4 * g + 2] * gs) : acc[4 * g + 2];
            float v3 = IS_NVFP4 ? (acc[4 * g + 3] * gs) : acc[4 * g + 3];
            uint16_t bf0 = __bfloat16_as_ushort(__float2bfloat16(v0));
            uint16_t bf1 = __bfloat16_as_ushort(__float2bfloat16(v1));
            uint16_t bf2 = __bfloat16_as_ushort(__float2bfloat16(v2));
            uint16_t bf3 = __bfloat16_as_ushort(__float2bfloat16(v3));
            uint32_t p0 = __shfl_xor_sync(0xFFFFFFFFu, uint32_t(is_odd ? bf0 : bf1), 4);
            uint32_t p8 = __shfl_xor_sync(0xFFFFFFFFu, uint32_t(is_odd ? bf2 : bf3), 4);
            uint32_t pair0 = is_odd ? (p0 | (uint32_t(bf1) << 16)) : (uint32_t(bf0) | (p0 << 16));
            uint32_t pair8 = is_odd ? (p8 | (uint32_t(bf3) << 16)) : (uint32_t(bf2) | (p8 << 16));
            uint32_t swz = uint32_t((r_dst & 7) << 2);
            st_s32(my_sC_u32 + (uint32_t(r_dst) * 32u + (uint32_t(c_pair0) ^ swz)) * 4u, pair0);
            st_s32(my_sC_u32 + (uint32_t(r_dst) * 32u + (uint32_t(c_pair8) ^ swz)) * 4u, pair8);
          }
          if (c_wg == 0) named_bar_sync<2, 128>();
          else           named_bar_sync<3, 128>();
          #pragma unroll
          for (int fi = 0; fi < 2; ++fi) {
            int v = fi * 128 + ltid;
            int r_sub = v >> 3; // 0..31
            int c8 = v & 7;     // 0..7 (8 x 8 BF16 = 64 cols)
            int tok_rel = n0_tok + n_sub0 + r_sub;
            if (tok_rel < tok_len) {
              uint4 val = ld_s128(my_sC_u32 + (uint32_t(r_sub) * 8u + uint32_t(c8 ^ (r_sub & 7))) * 16u);
              *reinterpret_cast<uint4*>(
                  Y + int64_t(tok_start + tok_rel) * int64_t(M_out) + (wg_col0 + (c8 << 3))) = val;
            }
          }
          if (ns + 1 < N_SUBS) {
            if (c_wg == 0) named_bar_sync<2, 128>();
            else           named_bar_sync<3, 128>();
          }
        }
      }
      // Guard sC reuse across consecutive tiles (only needed within the same WG).
      if (c_wg == 0) named_bar_sync<2, 128>();
      else           named_bar_sync<3, 128>();
    };

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
      int e, m_tile, n_tile, tok_start, tok_len, tn_code;
      decode_tile(tile_id, e, m_tile, n_tile, tok_start, tok_len, tn_code);
      int m0_out = m_tile * TM;
      int n0_tok = n_tile * TN_MAX;
      tn_code = __shfl_sync(0xFFFFFFFFu, tn_code, 0);
      if (tn_code != 0) run_k_and_store(std::integral_constant<int, TN_MAX>{}, e, m0_out, n0_tok, tok_start, tok_len);
      else              run_k_and_store(std::integral_constant<int, HALF>{},   e, m0_out, n0_tok, tok_start, tok_len);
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
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled(X) failed: ", int(r));
}

template <int TN_MAX, int STAGES, bool IS_NVFP4, bool IS_DGRAD, bool HAS_GATHER>
void launch_v7(
    torch::Tensor X, c10::optional<torch::Tensor> gather_idx,
    torch::Tensor W, torch::Tensor S, c10::optional<torch::Tensor> GS,
    torch::Tensor offs, torch::Tensor Y) {
  const int dev = X.device().index();
  const int sms = at::cuda::getDeviceProperties(dev)->multiProcessorCount;
  const int E = W.size(0);
  const int N_w = W.size(1);
  const int K_w = IS_NVFP4 ? (W.size(2) * 2) : W.size(2);
  const int K_red = IS_DGRAD ? N_w : K_w;

  CUtensorMap tma_x{};
  if constexpr (!HAS_GATHER) {
    encode_tma_x_2d(&tma_x, X.data_ptr(), X.size(0), K_red, TN_MAX / 2);
  }

  constexpr int B_STAGE_BYTES = TN_MAX * 64 * 2;
  constexpr int W_STAGE_BYTES = IS_NVFP4 ? 4096 : 8192;
  constexpr int S_STAGE_BYTES = IS_NVFP4 ? 512  : 256;
  constexpr size_t smem_bytes =
      1024 + size_t(STAGES) * (B_STAGE_BYTES + W_STAGE_BYTES + S_STAGE_BYTES) +
      128 + 2 * 4096 + size_t(STAGES) * 16 +
      (256 + 260 + MAX_LPT_PAIRS + (HAS_GATHER ? 256 : 0)) * 4 + 256;

  auto kernel = sm90_lowp_grouped_v7_kernel<128, TN_MAX, STAGES, IS_NVFP4, IS_DGRAD, HAS_GATHER>;
  static uint64_t configured_mask = 0;
  static std::mutex cfg_mu;
  uint64_t bit = (dev < 64) ? (uint64_t(1) << dev) : 0ull;
  if (bit == 0ull || (configured_mask & bit) == 0ull) {
    std::lock_guard<std::mutex> lock(cfg_mu);
    if (bit == 0ull || (configured_mask & bit) == 0ull) {
      cudaError_t aerr = cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes));
      TORCH_CHECK(aerr == cudaSuccess, "cudaFuncSetAttribute failed: ", cudaGetErrorString(aerr),
                  " smem=", smem_bytes);
      configured_mask |= bit;
    }
  }

  auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  kernel<<<sms, 384, smem_bytes, stream>>>(
      tma_x,
      HAS_GATHER ? reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()) : nullptr,
      HAS_GATHER ? gather_idx->data_ptr<int32_t>() : nullptr,
      reinterpret_cast<const uint8_t*>(W.data_ptr()),
      reinterpret_cast<const uint8_t*>(S.data_ptr()),
      GS.has_value() ? GS->data_ptr<float>() : nullptr,
      offs.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16*>(Y.data_ptr()),
      E, N_w, K_w);
  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "sm90_lowp_grouped_v7_kernel launch failed: ", cudaGetErrorString(err));
}

std::tuple<torch::Tensor, torch::Tensor> repack_bank(
    torch::Tensor W, torch::Tensor S, bool is_nvfp4, bool is_unpack) {
  const int E = W.size(0);
  const int N = W.size(1);
  const int K = is_nvfp4 ? (W.size(2) * 2) : W.size(2);
  TORCH_CHECK(N % 64 == 0 && K % 64 == 0, "repack_bank requires N,K multiples of 64");
  auto w_out = torch::empty_like(W);
  auto s_out = torch::empty_like(S);
  if (E == 0) return {w_out, s_out};
  dim3 grid(K >> 6, N >> 6, E);
  auto stream = c10::cuda::getCurrentCUDAStream(W.device().index()).stream();
  const uint8_t* wi = reinterpret_cast<const uint8_t*>(W.data_ptr());
  const uint8_t* si = reinterpret_cast<const uint8_t*>(S.data_ptr());
  uint8_t* wo = reinterpret_cast<uint8_t*>(w_out.data_ptr());
  uint8_t* so = reinterpret_cast<uint8_t*>(s_out.data_ptr());
  if (is_nvfp4) {
    if (!is_unpack) repack_nvfp4_kernel<false><<<grid, 512, 0, stream>>>(wi, si, wo, so, N, K);
    else            repack_nvfp4_kernel<true> <<<grid, 512, 0, stream>>>(wi, si, wo, so, N, K);
  } else {
    if (!is_unpack) repack_mxfp8_kernel<false><<<grid, 512, 0, stream>>>(wi, si, wo, so, N, K);
    else            repack_mxfp8_kernel<true> <<<grid, 512, 0, stream>>>(wi, si, wo, so, N, K);
  }
  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "repack_bank launch failed: ", cudaGetErrorString(err));
  return {w_out, s_out};
}

torch::Tensor nvfp4_grouped_mm_v7(
    torch::Tensor X, c10::optional<torch::Tensor> gather_idx,
    torch::Tensor W, torch::Tensor S, torch::Tensor GS,
    torch::Tensor offs, bool is_dgrad, int tn_max) {
  const int M_tot = gather_idx.has_value() ? gather_idx->size(0) : X.size(0);
  const int N_w = W.size(1);
  const int K_w = W.size(2) * 2;
  auto Y = torch::empty({M_tot, is_dgrad ? K_w : N_w}, X.options());
  if (M_tot == 0) return Y;
  if (!gather_idx.has_value()) {
    if (!is_dgrad) {
      if (tn_max <= 128)      launch_v7<128, 8, true, false, false>(X, c10::nullopt, W, S, GS, offs, Y);
      else if (tn_max <= 192) launch_v7<192, 6, true, false, false>(X, c10::nullopt, W, S, GS, offs, Y);
      else                    launch_v7<256, 5, true, false, false>(X, c10::nullopt, W, S, GS, offs, Y);
    } else {
      if (tn_max <= 128)      launch_v7<128, 8, true, true, false>(X, c10::nullopt, W, S, GS, offs, Y);
      else if (tn_max <= 192) launch_v7<192, 6, true, true, false>(X, c10::nullopt, W, S, GS, offs, Y);
      else                    launch_v7<256, 5, true, true, false>(X, c10::nullopt, W, S, GS, offs, Y);
    }
  } else {
    if (!is_dgrad) {
      if (tn_max <= 128)      launch_v7<128, 8, true, false, true>(X, gather_idx, W, S, GS, offs, Y);
      else if (tn_max <= 192) launch_v7<192, 6, true, false, true>(X, gather_idx, W, S, GS, offs, Y);
      else                    launch_v7<256, 5, true, false, true>(X, gather_idx, W, S, GS, offs, Y);
    } else {
      if (tn_max <= 128)      launch_v7<128, 8, true, true, true>(X, gather_idx, W, S, GS, offs, Y);
      else if (tn_max <= 192) launch_v7<192, 6, true, true, true>(X, gather_idx, W, S, GS, offs, Y);
      else                    launch_v7<256, 5, true, true, true>(X, gather_idx, W, S, GS, offs, Y);
    }
  }
  return Y;
}

torch::Tensor mxfp8_grouped_mm_v7(
    torch::Tensor X, c10::optional<torch::Tensor> gather_idx,
    torch::Tensor W, torch::Tensor S,
    torch::Tensor offs, bool is_dgrad, int tn_max) {
  const int M_tot = gather_idx.has_value() ? gather_idx->size(0) : X.size(0);
  const int N_w = W.size(1);
  const int K_w = W.size(2);
  auto Y = torch::empty({M_tot, is_dgrad ? K_w : N_w}, X.options());
  if (M_tot == 0) return Y;
  if (!gather_idx.has_value()) {
    if (!is_dgrad) {
      if (tn_max <= 128)      launch_v7<128, 7, false, false, false>(X, c10::nullopt, W, S, c10::nullopt, offs, Y);
      else if (tn_max <= 192) launch_v7<192, 6, false, false, false>(X, c10::nullopt, W, S, c10::nullopt, offs, Y);
      else                    launch_v7<256, 5, false, false, false>(X, c10::nullopt, W, S, c10::nullopt, offs, Y);
    } else {
      if (tn_max <= 128)      launch_v7<128, 7, false, true, false>(X, c10::nullopt, W, S, c10::nullopt, offs, Y);
      else if (tn_max <= 192) launch_v7<192, 6, false, true, false>(X, c10::nullopt, W, S, c10::nullopt, offs, Y);
      else                    launch_v7<256, 5, false, true, false>(X, c10::nullopt, W, S, c10::nullopt, offs, Y);
    }
  } else {
    if (!is_dgrad) {
      if (tn_max <= 128)      launch_v7<128, 7, false, false, true>(X, gather_idx, W, S, c10::nullopt, offs, Y);
      else if (tn_max <= 192) launch_v7<192, 6, false, false, true>(X, gather_idx, W, S, c10::nullopt, offs, Y);
      else                    launch_v7<256, 5, false, false, true>(X, gather_idx, W, S, c10::nullopt, offs, Y);
    } else {
      if (tn_max <= 128)      launch_v7<128, 7, false, true, true>(X, gather_idx, W, S, c10::nullopt, offs, Y);
      else if (tn_max <= 192) launch_v7<192, 6, false, true, true>(X, gather_idx, W, S, c10::nullopt, offs, Y);
      else                    launch_v7<256, 5, false, true, true>(X, gather_idx, W, S, c10::nullopt, offs, Y);
    }
  }
  return Y;
}

} // namespace halo_sm90_lowp

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("repack_bank", &halo_sm90_lowp::repack_bank, "Bijective SM90 RS-WGMMA prepack/unpack");
  m.def("nvfp4_grouped_mm_v7", &halo_sm90_lowp::nvfp4_grouped_mm_v7, "SM90 v7 NVFP4 grouped GEMM");
  m.def("mxfp8_grouped_mm_v7", &halo_sm90_lowp::mxfp8_grouped_mm_v7, "SM90 v7 MXFP8 grouped GEMM");
}
