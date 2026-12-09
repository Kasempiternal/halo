// SM90a (Hopper) Hybrid TMA + RS-WGMMA (FWD) / SS-WGMMA Major::MN (DGRAD) Persistent Grouped GEMM.
// Executes native NVFP4 (W4A16, E2M1 + E4M3 group=16 + FP32 global_scale) and MXFP8 (W8A16, E4M3 + E8M0 group=32)
// directly from unmodified [E, N, K] packed release buffers with zero weight transpose, zero extra HBM copies,
// and lossless BF16 WGMMA + FP32 accumulation. Single static host-side TMA descriptors keep replay CUDAGraph-safe.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <mutex>

namespace halo_sm90_lowp {

// Exact bit-level conversion of 2 packed E4M3FN bytes -> 2 packed BF16 scaled by 2^(extra_exp).
// BIAS_ADD = 0x3800 (112 << 7) for MXFP8 (extra_exp=0), 0x7300 (230 << 7) for NVFP4 (extra_exp=+118).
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

// Zero-PRMT full-rate BF16 subnormal-shift E2M1x4 decode:
// Maps E2M1 nibble n in [0..7] to exact val * 2^-126 in BF16 (n=1 -> subnormal 0x0040 = 0.5*2^-126).
// Multiply by s2_biased = scale * 2^+118 (always normal exp in [236..253]) -> exact val * scale * 2^-8.
// Epilogue cancels the factor with GS[e] * 256.0f in FP32.
__device__ __forceinline__ void decode_e2m1_x4_fast(
    uint32_t q16, uint32_t s2_biased, uint32_t& out01, uint32_t& out23) {
  uint32_t t01 = (q16 & 0x000Fu) | ((q16 & 0x00F0u) << 12);
  uint32_t bf01 = ((t01 << 6) & 0x01C001C0u) | ((t01 << 12) & 0x80008000u);
  uint32_t t23 = ((q16 >> 8) & 0x000Fu) | ((q16 & 0xF000u) << 4);
  uint32_t bf23 = ((t23 << 6) & 0x01C001C0u) | ((t23 << 12) & 0x80008000u);
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(out01) : "r"(bf01), "r"(s2_biased));
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(out23) : "r"(bf23), "r"(s2_biased));
}

__device__ __forceinline__ uint32_t decode_e4m3_x2_scaled(uint16_t p16, uint32_t s2) {
  uint32_t bf2 = e4m3x2_to_bf16x2_biased<0x3800u>(p16);
  uint32_t out;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(out) : "r"(bf2), "r"(s2));
  return out;
}

__device__ __forceinline__ uint32_t to_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  uint32_t addr = to_smem_u32(bar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count));
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t tx_bytes) {
  uint32_t addr = to_smem_u32(bar);
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(tx_bytes));
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  uint32_t addr = to_smem_u32(bar);
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr));
}

__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  uint32_t addr = to_smem_u32(bar);
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(addr));
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* bar, int phase) {
  uint32_t addr = to_smem_u32(bar);
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra.uni LAB_WAIT;\n"
      "}\n"
      :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void cp_async_ca_4(void* sptr, const void* gptr) {
  uint32_t saddr = to_smem_u32(sptr);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(saddr), "l"(gptr));
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_ptr, const CUtensorMap* desc, uint64_t* bar, int32_t c0, int32_t c1) {
  uint32_t saddr = to_smem_u32(smem_ptr);
  uint32_t baddr = to_smem_u32(bar);
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(saddr), "l"(desc), "r"(baddr), "r"(c0), "r"(c1) : "memory");
}

__device__ __forceinline__ void tma_load_3d(
    void* smem_ptr, const CUtensorMap* desc, uint64_t* bar, int32_t c0, int32_t c1, int32_t c2) {
  uint32_t saddr = to_smem_u32(smem_ptr);
  uint32_t baddr = to_smem_u32(bar);
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%3, %4, %5}], [%2];\n"
      :: "r"(saddr), "l"(desc), "r"(baddr), "r"(c0), "r"(c1), "r"(c2) : "memory");
}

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
__device__ __forceinline__ void fence_proxy_async_shared() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
template <int BAR_ID, int THREADS>
__device__ __forceinline__ void named_bar_sync() { asm volatile("bar.sync %0, %1;\n" :: "n"(BAR_ID), "n"(THREADS) : "memory"); }

__device__ __forceinline__ void fence_ra_regs(uint32_t ra[4][4]) {
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    asm volatile("" : "+r"(ra[i][0]), "+r"(ra[i][1]), "+r"(ra[i][2]), "+r"(ra[i][3]));
}
__device__ __forceinline__ void fence_acc_regs(float* d, int n) {
  #pragma unroll
  for (int i = 0; i < n; ++i) asm volatile("" : "+f"(d[i]));
}

__device__ __forceinline__ uint64_t make_desc_sw128(const void* smem_ptr) {
  uint32_t addr = to_smem_u32(smem_ptr);
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t(1) << 16) | (uint64_t(64) << 32) | (uint64_t(1) << 62);
}

// --- Native SM90 RS-WGMMA (A in registers K-major, B in SMEM K-major) ---
template <int TN>
__device__ __forceinline__ void wgmma_rs_k16(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b);

template <>
__device__ __forceinline__ void wgmma_rs_k16<64>(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
}

template <>
__device__ __forceinline__ void wgmma_rs_k16<128>(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "{%64,%65,%66,%67}, %68, 1, 1, 1, 0;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
}

template <>
__device__ __forceinline__ void wgmma_rs_k16<192>(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, "
      "{%96,%97,%98,%99}, %100, 1, 1, 1, 0;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
        "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
        "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
        "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
        "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
}

template <>
__device__ __forceinline__ void wgmma_rs_k16<256>(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, "
      "{%128,%129,%130,%131}, %132, 1, 1, 1, 0;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
        "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
        "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
        "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
        "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
        "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
        "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
        "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
        "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
}

// --- Native SM90 SS-WGMMA (A in SMEM MN-major tnspA=1, B in SMEM K-major tnspB=0) ---
template <int TN>
__device__ __forceinline__ void wgmma_ss_mn_k16(float* d, uint64_t desc_a, uint64_t desc_b);

template <>
__device__ __forceinline__ void wgmma_ss_mn_k16<64>(float* d, uint64_t desc_a, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "%32, %33, 1, 1, 1, 1, 0;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
      : "l"(desc_a), "l"(desc_b));
}

template <>
__device__ __forceinline__ void wgmma_ss_mn_k16<128>(float* d, uint64_t desc_a, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "%64, %65, 1, 1, 1, 1, 0;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
      : "l"(desc_a), "l"(desc_b));
}

template <>
__device__ __forceinline__ void wgmma_ss_mn_k16<192>(float* d, uint64_t desc_a, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, "
      "%96, %97, 1, 1, 1, 1, 0;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
        "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
        "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
        "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
        "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95])
      : "l"(desc_a), "l"(desc_b));
}

template <>
__device__ __forceinline__ void wgmma_ss_mn_k16<256>(float* d, uint64_t desc_a, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, "
      "%128, %129, 1, 1, 1, 1, 0;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
        "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
        "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
        "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
        "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
        "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
        "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
        "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
        "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
      : "l"(desc_a), "l"(desc_b));
}

template <int TM, int TN, int STAGES, int CONS_WG, int MIN_BLKS, bool IS_NVFP4, bool IS_DGRAD>
__global__ __launch_bounds__((1 + CONS_WG) * 128, MIN_BLKS)
void sm90_lowp_grouped_kernel(
    const __grid_constant__ CUtensorMap tma_x,
    const __grid_constant__ CUtensorMap tma_w,
    const uint8_t* __restrict__ S,
    const float* __restrict__ GS,
    const int32_t* __restrict__ offs,
    __nv_bfloat16* __restrict__ Y,
    int E,
    int N_w,
    int K_w)
{
  constexpr int TK = 64;
  constexpr int B_STAGE_BYTES = TN * TK * 2;
  constexpr int W_STAGE_BYTES = IS_NVFP4 ? (TM * TK / 2) : (TM * TK);
  constexpr int S_STAGE_BYTES = IS_NVFP4 ? (TM * (TK / 16)) : ((IS_DGRAD ? TK : TM) * 4);
  constexpr int SA_WG_BYTES = IS_DGRAD ? (2 * 64 * 64 * 2) : 0;
  constexpr uint32_t TX_BYTES = uint32_t(B_STAGE_BYTES + W_STAGE_BYTES);
  constexpr int SC_ROWS = 32;
  constexpr int SC_STRIDE = TM + 8;

  extern __shared__ char smem_raw[];
  uintptr_t base_ptr = (reinterpret_cast<uintptr_t>(smem_raw) + 1023u) & ~uintptr_t(1023u);
  uint8_t* sB_base = reinterpret_cast<uint8_t*>(base_ptr);
  uint8_t* sA_base = sB_base + STAGES * B_STAGE_BYTES;
  uint8_t* sW_base = sA_base + CONS_WG * SA_WG_BYTES;
  uint8_t* sS_base = sW_base + STAGES * W_STAGE_BYTES;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(
      (reinterpret_cast<uintptr_t>(sS_base + STAGES * S_STAGE_BYTES) + 127u) & ~uintptr_t(127u));
  uint64_t* full_bar = reinterpret_cast<uint64_t*>(sC + SC_ROWS * SC_STRIDE);
  uint64_t* empty_bar = full_bar + STAGES;
  int32_t* offs_s = reinterpret_cast<int32_t*>(empty_bar + STAGES);
  int32_t* tile_prefix = offs_s + 256;

  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int ltid = tid & 127;

  if (tid < E) offs_s[tid] = offs[tid];
  if (tid < STAGES) {
    mbar_init(&full_bar[tid], 32);
    mbar_init(&empty_bar[tid], CONS_WG * 4);
  }
  __syncthreads();

  const int M_out = IS_DGRAD ? K_w : N_w;
  const int K_red = IS_DGRAD ? N_w : K_w;
  const int n_m_tiles = M_out / TM;
  const int n_k_tiles = K_red / TK;

  if (tid == 0) {
    int acc_t = 0;
    tile_prefix[0] = 0;
    for (int e = 0; e < E; ++e) {
      int m0 = (e == 0) ? 0 : offs_s[e - 1];
      int m1 = offs_s[e];
      int cnt = m1 - m0;
      int nt = (cnt > 0) ? ((cnt + TN - 1) / TN) * n_m_tiles : 0;
      acc_t += nt;
      tile_prefix[e + 1] = acc_t;
    }
  }
  __syncthreads();

  const int total_tiles = tile_prefix[E];
  if (total_tiles == 0) return;

  auto decode_tile = [&](int tile_id, int& e_out, int& m_tile_out, int& n_tile_out, int& tok_start, int& tok_len) {
    int lo = 0, hi = E;
    while (lo + 1 < hi) {
      int mid = (lo + hi) >> 1;
      if (tile_prefix[mid] <= tile_id) lo = mid;
      else hi = mid;
    }
    e_out = lo;
    int rem = tile_id - tile_prefix[lo];
    tok_start = (lo == 0) ? 0 : offs_s[lo - 1];
    tok_len = offs_s[lo] - tok_start;
    // Order (n_tok_tile outer, m_tile inner) so adjacent CTAs share X in L2.
    m_tile_out = rem % n_m_tiles;
    n_tile_out = rem / n_m_tiles;
  };

  if (wg == 0) {
    if constexpr (MIN_BLKS == 1 && CONS_WG == 1) setmaxnreg_dec<48>();
    else                                         setmaxnreg_dec<40>();
    if (ltid >= 32) return;

    const int64_t s_stride_n = IS_NVFP4 ? (K_w / 16) : (K_w / 32);
    const int64_t s_stride_e = int64_t(N_w) * s_stride_n;

    int stage = 0;
    int empty_phase = 1;
    int total_issued = 0;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
      int e, m_tile, n_tile, tok_start, tok_len;
      decode_tile(tile_id, e, m_tile, n_tile, tok_start, tok_len);
      int m0_out = m_tile * TM;
      int n0_tok = n_tile * TN;
      int g_tok0 = tok_start + n0_tok;
      const uint8_t* S_e = S + int64_t(e) * s_stride_e;

      for (int kt = 0; kt < n_k_tiles; ++kt) {
        if (total_issued >= STAGES) {
          mbar_wait_parity(&empty_bar[stage], empty_phase);
        }
        int k0 = kt * TK;
        uint8_t* sb_dst = sB_base + stage * B_STAGE_BYTES;
        uint8_t* sw_dst = sW_base + stage * W_STAGE_BYTES;
        uint8_t* ss_dst = sS_base + stage * S_STAGE_BYTES;
        uint64_t* fbar = &full_bar[stage];

        if (ltid == 0) {
          mbar_expect_tx(fbar, TX_BYTES);
          if constexpr (TN <= 128) {
            tma_load_2d(sb_dst, &tma_x, fbar, k0, g_tok0);
          } else if constexpr (TN == 192) {
            tma_load_2d(sb_dst,                &tma_x, fbar, k0, g_tok0);
            tma_load_2d(sb_dst +  64 * TK * 2, &tma_x, fbar, k0, g_tok0 + 64);
            tma_load_2d(sb_dst + 128 * TK * 2, &tma_x, fbar, k0, g_tok0 + 128);
          } else {
            tma_load_2d(sb_dst,                &tma_x, fbar, k0, g_tok0);
            tma_load_2d(sb_dst + 128 * TK * 2, &tma_x, fbar, k0, g_tok0 + 128);
          }
          if constexpr (!IS_DGRAD) {
            int w_c0 = IS_NVFP4 ? (k0 >> 1) : k0;
            tma_load_3d(sw_dst, &tma_w, fbar, w_c0, m0_out, e);
          } else {
            int w_c0 = IS_NVFP4 ? (m0_out >> 1) : m0_out;
            tma_load_3d(sw_dst, &tma_w, fbar, w_c0, k0, e);
          }
        }
        __syncwarp();

        if constexpr (IS_NVFP4) {
          if constexpr (!IS_DGRAD) {
            constexpr int ITERS = TM / 32;
            #pragma unroll
            for (int i = 0; i < ITERS; ++i) {
              int r = i * 32 + ltid;
              cp_async_ca_4(ss_dst + r * 4, S_e + int64_t(m0_out + r) * s_stride_n + (k0 >> 4));
            }
          } else {
            constexpr int ROW_W = (TM / 16) / 4;
            constexpr int ITERS = (TK * ROW_W) / 32;
            #pragma unroll
            for (int i = 0; i < ITERS; ++i) {
              int idx = i * 32 + ltid;
              int rn = idx / ROW_W;
              int cw = idx % ROW_W;
              cp_async_ca_4(ss_dst + idx * 4, S_e + int64_t(k0 + rn) * s_stride_n + (m0_out >> 4) + cw * 4);
            }
          }
        } else {
          if constexpr (!IS_DGRAD) {
            int col4 = (k0 >> 5) & ~3;
            constexpr int ITERS = TM / 32;
            #pragma unroll
            for (int i = 0; i < ITERS; ++i) {
              int r = i * 32 + ltid;
              cp_async_ca_4(ss_dst + r * 4, S_e + int64_t(m0_out + r) * s_stride_n + col4);
            }
          } else {
            int col4 = (m0_out >> 5) & ~3;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
              int r = i * 32 + ltid;
              cp_async_ca_4(ss_dst + r * 4, S_e + int64_t(k0 + r) * s_stride_n + col4);
            }
          }
        }
        cp_async_mbar_arrive(fbar);

        ++total_issued;
        ++stage;
        if (stage == STAGES) {
          stage = 0;
          if (total_issued > STAGES) empty_phase ^= 1;
          else empty_phase = 0;
        }
      }
    }
  } else {
    if constexpr (MIN_BLKS == 1) setmaxnreg_inc<232>();
    else                         setmaxnreg_inc<208>();

    const int c_wg = wg - 1;
    const int c_tid = tid - 128;
    const int warp = ltid >> 5;
    const int lane = ltid & 31;
    const int groupID = lane >> 2;
    const int t = lane & 3;
    const int wg_m0 = c_wg * 64;
    const int m_r0 = wg_m0 + warp * 16 + groupID;
    const int m_r8 = m_r0 + 8;
    const uint32_t prmt_t_pair = uint32_t(t) | (uint32_t(t + 4) << 4);
    const uint32_t prmt_2t = uint32_t(2 * t) | (uint32_t(2 * t + 1) << 4);

    constexpr int ACC_N = TN / 2;
    float acc[ACC_N];

    const uint64_t desc_b0 = make_desc_sw128(sB_base);
    constexpr uint64_t DESC_B_STEP = uint64_t(B_STAGE_BYTES >> 4);

    uint8_t* my_sA0 = sA_base + c_wg * SA_WG_BYTES;
    uint8_t* my_sA1 = my_sA0 + 64 * 64 * 2;
    const uint64_t desc_a0 = IS_DGRAD ? make_desc_sw128(my_sA0) : 0ull;
    const uint64_t desc_a1 = IS_DGRAD ? make_desc_sw128(my_sA1) : 0ull;

    int stage = 0;
    int full_phase = 0;
    auto advance_stage = [&]() {
      ++stage;
      if (stage == STAGES) { stage = 0; full_phase ^= 1; }
    };

    auto decode_fwd_rs = [&](const uint8_t* sw, const uint8_t* ss, int kt_odd, uint32_t out[4][4]) {
      if constexpr (IS_NVFP4) {
        uint32_t ss0_4 = *reinterpret_cast<const uint32_t*>(ss + m_r0 * 4);
        uint32_t ss8_4 = *reinterpret_cast<const uint32_t*>(ss + m_r8 * 4);
        uint32_t s0_01 = e4m3x2_to_bf16x2_biased<0x7300u>(ss0_4 & 0xFFFFu);
        uint32_t s0_23 = e4m3x2_to_bf16x2_biased<0x7300u>(ss0_4 >> 16);
        uint32_t s8_01 = e4m3x2_to_bf16x2_biased<0x7300u>(ss8_4 & 0xFFFFu);
        uint32_t s8_23 = e4m3x2_to_bf16x2_biased<0x7300u>(ss8_4 >> 16);
        uint32_t s0[4], s8[4];
        asm("prmt.b32 %0, %1, %1, 0x1010;\n" : "=r"(s0[0]) : "r"(s0_01));
        asm("prmt.b32 %0, %1, %1, 0x3232;\n" : "=r"(s0[1]) : "r"(s0_01));
        asm("prmt.b32 %0, %1, %1, 0x1010;\n" : "=r"(s0[2]) : "r"(s0_23));
        asm("prmt.b32 %0, %1, %1, 0x3232;\n" : "=r"(s0[3]) : "r"(s0_23));
        asm("prmt.b32 %0, %1, %1, 0x1010;\n" : "=r"(s8[0]) : "r"(s8_01));
        asm("prmt.b32 %0, %1, %1, 0x3232;\n" : "=r"(s8[1]) : "r"(s8_01));
        asm("prmt.b32 %0, %1, %1, 0x1010;\n" : "=r"(s8[2]) : "r"(s8_23));
        asm("prmt.b32 %0, %1, %1, 0x3232;\n" : "=r"(s8[3]) : "r"(s8_23));

        uint4 w0_lo = *reinterpret_cast<const uint4*>(sw + m_r0 * 32);
        uint4 w0_hi = *reinterpret_cast<const uint4*>(sw + m_r0 * 32 + 16);
        uint4 w8_lo = *reinterpret_cast<const uint4*>(sw + m_r8 * 32);
        uint4 w8_hi = *reinterpret_cast<const uint4*>(sw + m_r8 * 32 + 16);

        uint32_t q0_0, q0_1, q0_2, q0_3, q8_0, q8_1, q8_2, q8_3;
        asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(q0_0) : "r"(w0_lo.x), "r"(w0_lo.y), "r"(prmt_t_pair));
        asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(q0_1) : "r"(w0_lo.z), "r"(w0_lo.w), "r"(prmt_t_pair));
        asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(q0_2) : "r"(w0_hi.x), "r"(w0_hi.y), "r"(prmt_t_pair));
        asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(q0_3) : "r"(w0_hi.z), "r"(w0_hi.w), "r"(prmt_t_pair));
        asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(q8_0) : "r"(w8_lo.x), "r"(w8_lo.y), "r"(prmt_t_pair));
        asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(q8_1) : "r"(w8_lo.z), "r"(w8_lo.w), "r"(prmt_t_pair));
        asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(q8_2) : "r"(w8_hi.x), "r"(w8_hi.y), "r"(prmt_t_pair));
        asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(q8_3) : "r"(w8_hi.z), "r"(w8_hi.w), "r"(prmt_t_pair));

        decode_e2m1_x4_fast(q0_0, s0[0], out[0][0], out[0][2]);
        decode_e2m1_x4_fast(q8_0, s8[0], out[0][1], out[0][3]);
        decode_e2m1_x4_fast(q0_1, s0[1], out[1][0], out[1][2]);
        decode_e2m1_x4_fast(q8_1, s8[1], out[1][1], out[1][3]);
        decode_e2m1_x4_fast(q0_2, s0[2], out[2][0], out[2][2]);
        decode_e2m1_x4_fast(q8_2, s8[2], out[2][1], out[2][3]);
        decode_e2m1_x4_fast(q0_3, s0[3], out[3][0], out[3][2]);
        decode_e2m1_x4_fast(q8_3, s8[3], out[3][1], out[3][3]);
      } else {
        uint32_t ss0_4 = *reinterpret_cast<const uint32_t*>(ss + m_r0 * 4);
        uint32_t ss8_4 = *reinterpret_cast<const uint32_t*>(ss + m_r8 * 4);
        uint16_t e0_p = kt_odd ? (ss0_4 >> 16) : (ss0_4 & 0xFFFFu);
        uint16_t e8_p = kt_odd ? (ss8_4 >> 16) : (ss8_4 & 0xFFFFu);
        uint32_t s0[2] = {e8m0_broadcast(e0_p & 0xFFu), e8m0_broadcast(e0_p >> 8)};
        uint32_t s8[2] = {e8m0_broadcast(e8_p & 0xFFu), e8m0_broadcast(e8_p >> 8)};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          uint4 w0 = *reinterpret_cast<const uint4*>(sw + m_r0 * 64 + ks * 16);
          uint4 w8 = *reinterpret_cast<const uint4*>(sw + m_r8 * 64 + ks * 16);
          uint32_t p0_lo, p0_hi, p8_lo, p8_hi;
          asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(p0_lo) : "r"(w0.x), "r"(w0.y), "r"(prmt_2t));
          asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(p0_hi) : "r"(w0.z), "r"(w0.w), "r"(prmt_2t));
          asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(p8_lo) : "r"(w8.x), "r"(w8.y), "r"(prmt_2t));
          asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(p8_hi) : "r"(w8.z), "r"(w8.w), "r"(prmt_2t));
          out[ks][0] = decode_e4m3_x2_scaled(p0_lo & 0xFFFFu, s0[ks >> 1]);
          out[ks][2] = decode_e4m3_x2_scaled(p0_hi & 0xFFFFu, s0[ks >> 1]);
          out[ks][1] = decode_e4m3_x2_scaled(p8_lo & 0xFFFFu, s8[ks >> 1]);
          out[ks][3] = decode_e4m3_x2_scaled(p8_hi & 0xFFFFu, s8[ks >> 1]);
        }
      }
    };

    auto decode_dgrad_smem = [&](const uint8_t* sw, const uint8_t* ss, int m_tile, uint8_t* dst_sA) {
      uint4* dst4 = reinterpret_cast<uint4*>(dst_sA);
      if constexpr (IS_NVFP4) {
        constexpr int W_ROW_B = TM / 2;
        constexpr int S_ROW_B = TM / 16;
        int rn0 = ltid >> 2;
        int rn1 = rn0 + 32;
        int grp = ltid & 3;
        int wg_s_off = c_wg * 4 + grp;
        uint16_t sp = uint16_t(ss[rn0 * S_ROW_B + wg_s_off]) | (uint16_t(ss[rn1 * S_ROW_B + wg_s_off]) << 8);
        uint32_t sbf = e4m3x2_to_bf16x2_biased<0x7300u>(sp);
        uint32_t s0, s1;
        asm("prmt.b32 %0, %1, %1, 0x1010;\n" : "=r"(s0) : "r"(sbf));
        asm("prmt.b32 %0, %1, %1, 0x3232;\n" : "=r"(s1) : "r"(sbf));
        // CU_TENSOR_MAP_SWIZZLE_64B is Swizzle<2,4,3>: bit[5:4] ^= bit[8:7] = (rn >> 1) & 3.
        int w_c8 = c_wg * 4 + grp;
        int swz_w = (TM == 128) ? (((rn0 >> 1) & 3) << 1) : 0;
        int w_off = (w_c8 ^ swz_w) * 8;
        uint2 raw0 = *reinterpret_cast<const uint2*>(sw + rn0 * W_ROW_B + w_off);
        uint2 raw1 = *reinterpret_cast<const uint2*>(sw + rn1 * W_ROW_B + w_off);
        int c8_0 = grp * 2;
        int swz_r0 = rn0 & 7;
        uint4 v;
        decode_e2m1_x4_fast(raw0.x,       s0, v.x, v.y);
        decode_e2m1_x4_fast(raw0.x >> 16, s0, v.z, v.w);
        dst4[rn0 * 8 + (c8_0 ^ swz_r0)] = v;
        decode_e2m1_x4_fast(raw0.y,       s0, v.x, v.y);
        decode_e2m1_x4_fast(raw0.y >> 16, s0, v.z, v.w);
        dst4[rn0 * 8 + ((c8_0 + 1) ^ swz_r0)] = v;
        decode_e2m1_x4_fast(raw1.x,       s1, v.x, v.y);
        decode_e2m1_x4_fast(raw1.x >> 16, s1, v.z, v.w);
        dst4[rn1 * 8 + (c8_0 ^ swz_r0)] = v;
        decode_e2m1_x4_fast(raw1.y,       s1, v.x, v.y);
        decode_e2m1_x4_fast(raw1.y >> 16, s1, v.z, v.w);
        dst4[rn1 * 8 + ((c8_0 + 1) ^ swz_r0)] = v;
      } else {
        int rn_base = ltid >> 3;
        int c8 = ltid & 7;
        int w_c8 = c_wg * 8 + c8;
        int sc_col = ((TM == 64) ? ((m_tile & 1) << 1) : (c_wg * 2)) + (c8 >> 2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          int rn = rn_base + i * 16;
          // SWIZZLE_128B (TM=128): bit[6:4] ^= rn&7; SWIZZLE_64B (TM=64): bit[5:4] ^= (rn>>1)&3.
          int swz_w = (TM == 128) ? ((rn & 7) << 1) : (((rn >> 1) & 3) << 1);
          uint2 raw = *reinterpret_cast<const uint2*>(sw + rn * TM + (w_c8 ^ swz_w) * 8);
          uint32_t s2 = e8m0_broadcast(ss[rn * 4 + sc_col]);
          uint4 v;
          v.x = decode_e4m3_x2_scaled(raw.x & 0xFFFFu, s2);
          v.y = decode_e4m3_x2_scaled(raw.x >> 16,     s2);
          v.z = decode_e4m3_x2_scaled(raw.y & 0xFFFFu, s2);
          v.w = decode_e4m3_x2_scaled(raw.y >> 16,     s2);
          dst4[rn * 8 + (c8 ^ (rn & 7))] = v;
        }
      }
      fence_proxy_async_shared();
      if (c_wg == 0) named_bar_sync<2, 128>();
      else           named_bar_sync<3, 128>();
    };

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
      int e, m_tile, n_tile, tok_start, tok_len;
      decode_tile(tile_id, e, m_tile, n_tile, tok_start, tok_len);
      int m0_out = m_tile * TM;
      int n0_tok = n_tile * TN;

      #pragma unroll
      for (int i = 0; i < ACC_N; ++i) acc[i] = 0.0f;

      int prev_stage = -1;
      if constexpr (!IS_DGRAD) {
        uint32_t ra0[4][4], ra1[4][4];
        int kt = 0;
        for (; kt + 1 < n_k_tiles; kt += 2) {
          mbar_wait_parity(&full_bar[stage], full_phase);
          decode_fwd_rs(sW_base + stage * W_STAGE_BYTES, sS_base + stage * S_STAGE_BYTES, 0, ra0);
          uint64_t db0 = desc_b0 + uint64_t(stage) * DESC_B_STEP;
          fence_ra_regs(ra0);
          fence_acc_regs(acc, ACC_N);
          wgmma_fence();
          wgmma_rs_k16<TN>(acc, ra0[0][0], ra0[0][1], ra0[0][2], ra0[0][3], db0);
          wgmma_rs_k16<TN>(acc, ra0[1][0], ra0[1][1], ra0[1][2], ra0[1][3], db0 + 2u);
          wgmma_rs_k16<TN>(acc, ra0[2][0], ra0[2][1], ra0[2][2], ra0[2][3], db0 + 4u);
          wgmma_rs_k16<TN>(acc, ra0[3][0], ra0[3][1], ra0[3][2], ra0[3][3], db0 + 6u);
          wgmma_commit();
          if (prev_stage >= 0) {
            wgmma_wait<1>();
            fence_ra_regs(ra1);
            if (lane == 0) mbar_arrive(&empty_bar[prev_stage]);
          }
          prev_stage = stage;
          advance_stage();

          mbar_wait_parity(&full_bar[stage], full_phase);
          decode_fwd_rs(sW_base + stage * W_STAGE_BYTES, sS_base + stage * S_STAGE_BYTES, 1, ra1);
          uint64_t db1 = desc_b0 + uint64_t(stage) * DESC_B_STEP;
          fence_ra_regs(ra1);
          fence_acc_regs(acc, ACC_N);
          wgmma_fence();
          wgmma_rs_k16<TN>(acc, ra1[0][0], ra1[0][1], ra1[0][2], ra1[0][3], db1);
          wgmma_rs_k16<TN>(acc, ra1[1][0], ra1[1][1], ra1[1][2], ra1[1][3], db1 + 2u);
          wgmma_rs_k16<TN>(acc, ra1[2][0], ra1[2][1], ra1[2][2], ra1[2][3], db1 + 4u);
          wgmma_rs_k16<TN>(acc, ra1[3][0], ra1[3][1], ra1[3][2], ra1[3][3], db1 + 6u);
          wgmma_commit();
          wgmma_wait<1>();
          fence_ra_regs(ra0);
          if (lane == 0) mbar_arrive(&empty_bar[prev_stage]);
          prev_stage = stage;
          advance_stage();
        }
        if (kt < n_k_tiles) {
          mbar_wait_parity(&full_bar[stage], full_phase);
          decode_fwd_rs(sW_base + stage * W_STAGE_BYTES, sS_base + stage * S_STAGE_BYTES, 0, ra0);
          uint64_t db0 = desc_b0 + uint64_t(stage) * DESC_B_STEP;
          fence_ra_regs(ra0);
          fence_acc_regs(acc, ACC_N);
          wgmma_fence();
          wgmma_rs_k16<TN>(acc, ra0[0][0], ra0[0][1], ra0[0][2], ra0[0][3], db0);
          wgmma_rs_k16<TN>(acc, ra0[1][0], ra0[1][1], ra0[1][2], ra0[1][3], db0 + 2u);
          wgmma_rs_k16<TN>(acc, ra0[2][0], ra0[2][1], ra0[2][2], ra0[2][3], db0 + 4u);
          wgmma_rs_k16<TN>(acc, ra0[3][0], ra0[3][1], ra0[3][2], ra0[3][3], db0 + 6u);
          wgmma_commit();
          if (prev_stage >= 0) {
            wgmma_wait<1>();
            if (lane == 0) mbar_arrive(&empty_bar[prev_stage]);
          }
          prev_stage = stage;
          advance_stage();
        }
      } else {
        for (int kt = 0; kt < n_k_tiles; ++kt) {
          mbar_wait_parity(&full_bar[stage], full_phase);
          uint8_t* dst_a = (kt & 1) ? my_sA1 : my_sA0;
          uint64_t da = (kt & 1) ? desc_a1 : desc_a0;
          decode_dgrad_smem(sW_base + stage * W_STAGE_BYTES, sS_base + stage * S_STAGE_BYTES, m_tile, dst_a);
          uint64_t db = desc_b0 + uint64_t(stage) * DESC_B_STEP;
          fence_acc_regs(acc, ACC_N);
          wgmma_fence();
          wgmma_ss_mn_k16<TN>(acc, da,        db);
          wgmma_ss_mn_k16<TN>(acc, da + 128u, db + 2u);
          wgmma_ss_mn_k16<TN>(acc, da + 256u, db + 4u);
          wgmma_ss_mn_k16<TN>(acc, da + 384u, db + 6u);
          wgmma_commit();
          if (prev_stage >= 0) {
            wgmma_wait<1>();
            if (lane == 0) mbar_arrive(&empty_bar[prev_stage]);
          }
          prev_stage = stage;
          advance_stage();
        }
      }

      wgmma_wait<0>();
      fence_acc_regs(acc, ACC_N);
      if (prev_stage >= 0 && lane == 0) mbar_arrive(&empty_bar[prev_stage]);

      const float gs = IS_NVFP4 ? (GS[e] * 256.0f) : 1.0f;
      constexpr int CONS_THREADS = CONS_WG * 128;
      constexpr int N_SUBS = TN / SC_ROWS;
      constexpr int VEC_PER_ROW = TM / 8;
      constexpr int FLUSH_ITERS = (SC_ROWS * VEC_PER_ROW) / CONS_THREADS;
      #pragma unroll
      for (int ns = 0; ns < N_SUBS; ++ns) {
        int n_sub0 = ns * SC_ROWS;
        if (n0_tok + n_sub0 < tok_len) {
          #pragma unroll
          for (int sg = 0; sg < 4; ++sg) {
            int g = ns * 4 + sg;
            int nr = sg * 8 + 2 * t;
            float v0 = IS_NVFP4 ? (acc[4 * g + 0] * gs) : acc[4 * g + 0];
            float v1 = IS_NVFP4 ? (acc[4 * g + 1] * gs) : acc[4 * g + 1];
            float v2 = IS_NVFP4 ? (acc[4 * g + 2] * gs) : acc[4 * g + 2];
            float v3 = IS_NVFP4 ? (acc[4 * g + 3] * gs) : acc[4 * g + 3];
            sC[(nr + 0) * SC_STRIDE + m_r0] = __float2bfloat16(v0);
            sC[(nr + 1) * SC_STRIDE + m_r0] = __float2bfloat16(v1);
            sC[(nr + 0) * SC_STRIDE + m_r8] = __float2bfloat16(v2);
            sC[(nr + 1) * SC_STRIDE + m_r8] = __float2bfloat16(v3);
          }
          named_bar_sync<1, CONS_THREADS>();
          #pragma unroll
          for (int fi = 0; fi < FLUSH_ITERS; ++fi) {
            int v = fi * CONS_THREADS + c_tid;
            int r_sub = v / VEC_PER_ROW;
            int c_vec = (v % VEC_PER_ROW) * 8;
            int tok_rel = n0_tok + n_sub0 + r_sub;
            if (tok_rel < tok_len) {
              uint4 val = *reinterpret_cast<const uint4*>(&sC[r_sub * SC_STRIDE + c_vec]);
              *reinterpret_cast<uint4*>(
                  Y + int64_t(tok_start + tok_rel) * int64_t(M_out) + (m0_out + c_vec)) = val;
            }
          }
          named_bar_sync<1, CONS_THREADS>();
        }
      }
    }
  }
}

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

static inline void encode_tma_w_3d(
    CUtensorMap* out, const void* ptr, int E, int N_w, int W_bytes, int box_c0, int box_c1,
    CUtensorMapSwizzle swz) {
  cuuint64_t gdim[3] = {cuuint64_t(W_bytes), cuuint64_t(N_w), cuuint64_t(E)};
  cuuint64_t gstr[2] = {cuuint64_t(W_bytes), cuuint64_t(N_w) * cuuint64_t(W_bytes)};
  cuuint32_t bdim[3] = {cuuint32_t(box_c0), cuuint32_t(box_c1), 1u};
  cuuint32_t estr[3] = {1u, 1u, 1u};
  CUresult r = cuTensorMapEncodeTiled(
      out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(ptr),
      gdim, gstr, bdim, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled(W) failed: ", int(r));
}

template <int TM, int TN, int STAGES, int CONS_WG, int MIN_BLKS, bool IS_NVFP4, bool IS_DGRAD>
void launch_grouped(
    torch::Tensor X, torch::Tensor W, torch::Tensor S, c10::optional<torch::Tensor> GS,
    torch::Tensor offs, torch::Tensor Y) {
  const int dev = X.device().index();
  const int sms = at::cuda::getDeviceProperties(dev)->multiProcessorCount;
  const int grid_ctas = sms * MIN_BLKS;
  const int M_tot = X.size(0);
  const int E = W.size(0);
  const int N_w = W.size(1);
  const int W_bytes = W.size(2);
  const int K_w = IS_NVFP4 ? (W_bytes * 2) : W_bytes;
  const int K_red = IS_DGRAD ? N_w : K_w;

  CUtensorMap tma_x, tma_w;
  int x_box_rows = (TN == 256) ? 128 : ((TN == 192) ? 64 : TN);
  encode_tma_x_2d(&tma_x, X.data_ptr(), M_tot, K_red, x_box_rows);
  int box_c0 = IS_DGRAD ? (IS_NVFP4 ? TM / 2 : TM) : (IS_NVFP4 ? 32 : 64);
  int box_c1 = IS_DGRAD ? 64 : TM;
  CUtensorMapSwizzle w_swz = CU_TENSOR_MAP_SWIZZLE_NONE;
  if constexpr (IS_DGRAD) {
    if constexpr (IS_NVFP4) w_swz = (TM == 128) ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_NONE;
    else                    w_swz = (TM == 128) ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
  }
  encode_tma_w_3d(&tma_w, W.data_ptr(), E, N_w, W_bytes, box_c0, box_c1, w_swz);

  constexpr int B_STAGE_BYTES = TN * 64 * 2;
  constexpr int W_STAGE_BYTES = IS_NVFP4 ? (TM * 32) : (TM * 64);
  constexpr int S_STAGE_BYTES = IS_NVFP4 ? (TM * 4) : ((IS_DGRAD ? 64 : TM) * 4);
  constexpr int SA_BYTES = IS_DGRAD ? (CONS_WG * 2 * 64 * 64 * 2) : 0;
  constexpr size_t smem_bytes =
      1024 + size_t(STAGES) * (B_STAGE_BYTES + W_STAGE_BYTES + S_STAGE_BYTES) +
      size_t(SA_BYTES) + 128 + 2 * size_t(32) * (TM + 8) + 4096;

  auto kernel = sm90_lowp_grouped_kernel<TM, TN, STAGES, CONS_WG, MIN_BLKS, IS_NVFP4, IS_DGRAD>;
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
  kernel<<<grid_ctas, (1 + CONS_WG) * 128, smem_bytes, stream>>>(
      tma_x, tma_w,
      reinterpret_cast<const uint8_t*>(S.data_ptr()),
      GS.has_value() ? GS->data_ptr<float>() : nullptr,
      offs.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16*>(Y.data_ptr()),
      E, N_w, K_w);
  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "sm90_lowp_grouped_kernel launch failed: ", cudaGetErrorString(err));
}

torch::Tensor nvfp4_grouped_mm(
    torch::Tensor X, torch::Tensor W, torch::Tensor S, torch::Tensor GS,
    torch::Tensor offs, bool is_dgrad, int cfg_id) {
  int M_tot = X.size(0);
  int N_w = W.size(1);
  int K_w = W.size(2) * 2;
  auto Y = torch::empty({M_tot, is_dgrad ? K_w : N_w}, X.options());
  if (M_tot == 0) return Y;
  if (!is_dgrad) {
    if (cfg_id == 0)      launch_grouped<64,  64,  7, 1, 2, true, false>(X, W, S, GS, offs, Y);
    else if (cfg_id == 1) launch_grouped<128, 64,  8, 2, 1, true, false>(X, W, S, GS, offs, Y);
    else if (cfg_id == 2) launch_grouped<128, 128, 8, 2, 1, true, false>(X, W, S, GS, offs, Y);
    else if (cfg_id == 3) launch_grouped<128, 192, 6, 2, 1, true, false>(X, W, S, GS, offs, Y);
    else                  launch_grouped<128, 256, 5, 2, 1, true, false>(X, W, S, GS, offs, Y);
  } else {
    if (cfg_id == 0)      launch_grouped<64,  64,  6, 1, 2, true, true>(X, W, S, GS, offs, Y);
    else if (cfg_id == 1) launch_grouped<128, 64,  8, 2, 1, true, true>(X, W, S, GS, offs, Y);
    else if (cfg_id == 2) launch_grouped<128, 128, 7, 2, 1, true, true>(X, W, S, GS, offs, Y);
    else if (cfg_id == 3) launch_grouped<128, 192, 5, 2, 1, true, true>(X, W, S, GS, offs, Y);
    else                  launch_grouped<128, 256, 4, 2, 1, true, true>(X, W, S, GS, offs, Y);
  }
  return Y;
}

torch::Tensor mxfp8_grouped_mm(
    torch::Tensor X, torch::Tensor W, torch::Tensor S,
    torch::Tensor offs, bool is_dgrad, int cfg_id) {
  int M_tot = X.size(0);
  int N_w = W.size(1);
  int K_w = W.size(2);
  auto Y = torch::empty({M_tot, is_dgrad ? K_w : N_w}, X.options());
  if (M_tot == 0) return Y;
  if (!is_dgrad) {
    if (cfg_id == 0)      launch_grouped<64,  64,  6, 1, 2, false, false>(X, W, S, c10::nullopt, offs, Y);
    else if (cfg_id == 1) launch_grouped<128, 64,  8, 2, 1, false, false>(X, W, S, c10::nullopt, offs, Y);
    else if (cfg_id == 2) launch_grouped<128, 128, 7, 2, 1, false, false>(X, W, S, c10::nullopt, offs, Y);
    else if (cfg_id == 3) launch_grouped<128, 192, 6, 2, 1, false, false>(X, W, S, c10::nullopt, offs, Y);
    else                  launch_grouped<128, 256, 5, 2, 1, false, false>(X, W, S, c10::nullopt, offs, Y);
  } else {
    if (cfg_id == 0)      launch_grouped<64,  64,  5, 1, 2, false, true>(X, W, S, c10::nullopt, offs, Y);
    else if (cfg_id == 1) launch_grouped<128, 64,  7, 2, 1, false, true>(X, W, S, c10::nullopt, offs, Y);
    else if (cfg_id == 2) launch_grouped<128, 128, 6, 2, 1, false, true>(X, W, S, c10::nullopt, offs, Y);
    else if (cfg_id == 3) launch_grouped<128, 192, 5, 2, 1, false, true>(X, W, S, c10::nullopt, offs, Y);
    else                  launch_grouped<128, 256, 4, 2, 1, false, true>(X, W, S, c10::nullopt, offs, Y);
  }
  return Y;
}

} // namespace halo_sm90_lowp

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("nvfp4_grouped_mm", &halo_sm90_lowp::nvfp4_grouped_mm, "SM90 TMA+WGMMA NVFP4 W4A16 grouped GEMM");
  m.def("mxfp8_grouped_mm", &halo_sm90_lowp::mxfp8_grouped_mm, "SM90 TMA+WGMMA MXFP8 W8A16 grouped GEMM");
}
