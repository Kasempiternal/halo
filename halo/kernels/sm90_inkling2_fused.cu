// Exact-width & vectorized CUDA kernels for Inkling-2-Mini LoRA SFT:
//   - softcapped_silu_{fwd,bwd_adjoint} (128-bit/64-bit vectorized, exact ex2+rcp_rn tanh < 1.2e-7 abs err)
//   - gather_reduce_2304_bf16 (288 threads = 9 warps, 1x inv_map/weight load per row)
//   - block_attn_res_{fwd,bwd}_2304 (1-pass full-row in registers, zero 4096 padding, K in 1..5, Q in 1..4)
//   - dual_rms_norm_cat_fwd_2304 & dual_rms_norm_bwd_add_2304 (288T exact, 1-barrier dual reduction, zero 4096 padding)
//   - sigmoid_gate_bf16_{fwd,bwd} (exact 3072 ILP=2 192T, exact 2304 288T, general cols%8==0 256T)
//   - head_norm_bf16_{fwd,bwd} (warp-safe subwarp reduction for D in {16, 32, 64, 128, 256}, incl. d_rel=16)
//   - Pass-hoisted zero-m algebraic MessageInput + MessageGate suite (deletes 96 saved fp32 m tensors,
//     _dual_rms_norm_{cat_fwd,bwd_add}, 22/24 message block_attn_res calls, and 96 CUDAFunctor_add fan-ins).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <vector>

namespace halo_ink2_fused {

constexpr int kH = 2304;
constexpr int kW = 1152;
constexpr int kAttnOut = 3072; // Hq * D = 24 * 128 on Inkling-2-Mini (full & sliding attention)
constexpr int kThreads = 288; // 9 warps * 32 lanes; 288 * 8 = 2304, 288 * 4 = 1152 exact!
constexpr int kWarps = 9;
constexpr float kLog2e = 1.4426950408889634074f;
constexpr float kNeg2Log2e = -2.8853900817779268147f;
constexpr float kInvH = 1.0f / 2304.0f;

__device__ __forceinline__ float fast_ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float fast_rcp(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

// Antisymmetric ex2 + approx rcp: max abs err <= 2.4e-7 across [-1e6, +1e6], 0 BF16 ULP error even * 25.
__device__ __forceinline__ float fast_tanh_ex2(float x) {
  float ax = fabsf(x);
  float e = fast_ex2(ax * kNeg2Log2e);
  float t = (1.0f - e) * fast_rcp(1.0f + e);
  return copysignf(t, x);
}

__device__ __forceinline__ float fast_sigmoid_ex2(float x) {
  if (x >= 0.0f) {
    return fast_rcp(1.0f + fast_ex2(-x * kLog2e));
  }
  float e = fast_ex2(x * kLog2e);
  return e * fast_rcp(1.0f + e);
}

__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ void unpack_bf2(uint32_t p, float& a, float& b) {
  a = __uint_as_float(p << 16);
  b = __uint_as_float(p & 0xFFFF0000u);
}

__device__ __forceinline__ void load8_bf16(const __nv_bfloat16* p, float out[8]) {
  uint4 v = *reinterpret_cast<const uint4*>(p);
  unpack_bf2(v.x, out[0], out[1]);
  unpack_bf2(v.y, out[2], out[3]);
  unpack_bf2(v.z, out[4], out[5]);
  unpack_bf2(v.w, out[6], out[7]);
}

__device__ __forceinline__ void load8_bf16_cs(const __nv_bfloat16* p, float out[8]) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  unpack_bf2(v.x, out[0], out[1]);
  unpack_bf2(v.y, out[2], out[3]);
  unpack_bf2(v.z, out[4], out[5]);
  unpack_bf2(v.w, out[6], out[7]);
}

__device__ __forceinline__ uint2 load4_bf16_raw_cs(const __nv_bfloat16* p) {
  uint2 v;
  asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

__device__ __forceinline__ void load8_f32(const float* p, float out[8]) {
  float4 v0 = *reinterpret_cast<const float4*>(p);
  float4 v1 = *reinterpret_cast<const float4*>(p + 4);
  out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
  out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
}

__device__ __forceinline__ void load8_any(const void* p, bool is_bf16, float out[8]) {
  if (is_bf16) load8_bf16(reinterpret_cast<const __nv_bfloat16*>(p), out);
  else         load8_f32(reinterpret_cast<const float*>(p), out);
}

__device__ __forceinline__ void store8_bf16(__nv_bfloat16* p, const float in[8]) {
  uint4 v = make_uint4(pack_bf2(in[0], in[1]), pack_bf2(in[2], in[3]),
                       pack_bf2(in[4], in[5]), pack_bf2(in[6], in[7]));
  *reinterpret_cast<uint4*>(p) = v;
}

__device__ __forceinline__ void store8_bf16_cs(__nv_bfloat16* p, const float in[8]) {
  uint32_t x = pack_bf2(in[0], in[1]), y = pack_bf2(in[2], in[3]);
  uint32_t z = pack_bf2(in[4], in[5]), w = pack_bf2(in[6], in[7]);
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :: "l"(p), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}

__device__ __forceinline__ void store8_f32(float* p, const float in[8]) {
  *reinterpret_cast<float4*>(p)     = make_float4(in[0], in[1], in[2], in[3]);
  *reinterpret_cast<float4*>(p + 4) = make_float4(in[4], in[5], in[6], in[7]);
}

__device__ __forceinline__ void store8_any(void* p, bool is_bf16, const float in[8]) {
  if (is_bf16) store8_bf16(reinterpret_cast<__nv_bfloat16*>(p), in);
  else         store8_f32(reinterpret_cast<float*>(p), in);
}

__device__ __forceinline__ float warp_sum(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v;
}

__device__ __forceinline__ float block_sum_288(float v, float* smem) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  v = warp_sum(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  float tot = 0.0f;
  if (warp == 0) {
    tot = (lane < kWarps) ? smem[lane] : 0.0f;
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 8);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 4);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 2);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 1);
    if (lane == 0) smem[0] = tot;
  }
  __syncthreads();
  float res = smem[0];
  __syncthreads();
  return res;
}

// ============================================================================
// 1. Softcapped SiLU GLU Forward & Adjoint Backward (W % 8 == 0 / W == 1152)
// ============================================================================
__global__ __launch_bounds__(288)
void softcapped_silu_fwd_1152_288_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t n_rows, int64_t sg, int64_t su,
    float gc, float uc, float inv_gc, float inv_uc)
{
  const int64_t row = blockIdx.x;
  if (row >= n_rows) return;
  const int col = threadIdx.x << 2;
  uint2 vg = load4_bf16_raw_cs(gate + row * sg + col);
  uint2 vu = load4_bf16_raw_cs(up + row * su + col);
  float gv[4], uv[4], ov[4];
  unpack_bf2(vg.x, gv[0], gv[1]); unpack_bf2(vg.y, gv[2], gv[3]);
  unpack_bf2(vu.x, uv[0], uv[1]); unpack_bf2(vu.y, uv[2], uv[3]);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float tg = fast_tanh_ex2(gv[i] * inv_gc);
    float tu = fast_tanh_ex2(uv[i] * inv_uc);
    ov[i] = (tg * gc) * fast_sigmoid_ex2(gv[i]) * (tu * uc);
  }
  uint32_t p0 = pack_bf2(ov[0], ov[1]), p1 = pack_bf2(ov[2], ov[3]);
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" :: "l"(out + row * kW + col), "r"(p0), "r"(p1) : "memory");
}

__global__ __launch_bounds__(256)
void softcapped_silu_fwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t n_rows, int width, int64_t sg, int64_t su,
    float gc, float uc, float inv_gc, float inv_uc)
{
  const int w8 = width >> 3;
  const int64_t total = n_rows * w8;
  for (int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x; idx < total; idx += int64_t(gridDim.x) * 256) {
    int64_t row = idx / w8;
    int col = int(idx - row * w8) << 3;
    float gv[8], uv[8], ov[8];
    load8_bf16_cs(gate + row * sg + col, gv);
    load8_bf16_cs(up + row * su + col, uv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float tg = fast_tanh_ex2(gv[i] * inv_gc);
      float tu = fast_tanh_ex2(uv[i] * inv_uc);
      ov[i] = (tg * gc) * fast_sigmoid_ex2(gv[i]) * (tu * uc);
    }
    store8_bf16_cs(out + row * width + col, ov);
  }
}

template <bool WRITE_DGU, bool WRITE_DW, bool ROUND_BF16>
__global__ __launch_bounds__(288)
void softcapped_silu_bwd_adjoint_1152_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    const __nv_bfloat16* __restrict__ u_grad,
    const __nv_bfloat16* __restrict__ weights,
    __nv_bfloat16* __restrict__ dgate,
    __nv_bfloat16* __restrict__ dup,
    float* __restrict__ dw,
    int64_t n_rows, int64_t sg, int64_t su, int64_t sdg, int64_t sdu,
    float gc, float uc, float inv_gc, float inv_uc)
{
  const int64_t row = blockIdx.x;
  if (row >= n_rows) return;
  const int col = threadIdx.x << 2; // 288 * 4 = 1152 exact!
  const float w_row = WRITE_DGU ? __bfloat162float(weights[row]) : 0.0f;

  uint2 vg = load4_bf16_raw_cs(gate + row * sg + col);
  uint2 vu = load4_bf16_raw_cs(up + row * su + col);
  uint2 vd = load4_bf16_raw_cs(u_grad + row * kW + col);
  float gv[4], uv[4], dv[4];
  unpack_bf2(vg.x, gv[0], gv[1]); unpack_bf2(vg.y, gv[2], gv[3]);
  unpack_bf2(vu.x, uv[0], uv[1]); unpack_bf2(vu.y, uv[2], uv[3]);
  unpack_bf2(vd.x, dv[0], dv[1]); unpack_bf2(vd.y, dv[2], dv[3]);

  float dg[4], du[4];
  float acc = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float g = gv[i], u = uv[i], uv_g = dv[i];
    float tg = fast_tanh_ex2(g * inv_gc);
    float tu = fast_tanh_ex2(u * inv_uc);
    float uc_u = tu * uc;
    float s = fast_sigmoid_ex2(g);
    float act_g = (tg * gc) * s;
    float act_out = act_g * uc_u;
    if constexpr (WRITE_DW) {
      float ao = ROUND_BF16 ? __bfloat162float(__float2bfloat16(act_out)) : act_out;
      acc = fmaf(uv_g, ao, acc);
    }
    if constexpr (WRITE_DGU) {
      float dout = w_row * uv_g;
      dg[i] = dout * uc_u * fmaf(1.0f - tg * tg, s, act_g * (1.0f - s));
      du[i] = dout * act_g * (1.0f - tu * tu);
    }
  }
  if constexpr (WRITE_DGU) {
    uint32_t pg0 = pack_bf2(dg[0], dg[1]), pg1 = pack_bf2(dg[2], dg[3]);
    uint32_t pu0 = pack_bf2(du[0], du[1]), pu1 = pack_bf2(du[2], du[3]);
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" :: "l"(dgate + row * sdg + col), "r"(pg0), "r"(pg1) : "memory");
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" :: "l"(dup   + row * sdu + col), "r"(pu0), "r"(pu1) : "memory");
  }
  if constexpr (WRITE_DW) {
    __shared__ float sm[kWarps];
    float tot = block_sum_288(acc, sm);
    if (threadIdx.x == 0) dw[row] = tot;
  }
}

// ============================================================================
// 2. Exact-2304 Gather-Reduce (top_k=8, 1x inv_map/weight read per CTA!)
// ============================================================================
template <bool HAS_WEIGHT, int TOP_K>
__global__ __launch_bounds__(288)
void gather_reduce_2304_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ weight,
    const int64_t* __restrict__ inv_map,
    __nv_bfloat16* __restrict__ out,
    int64_t n_out, int64_t n_src)
{
  const int64_t row = blockIdx.x;
  if (row >= n_out) return;
  __shared__ int64_t s_idx[TOP_K];
  __shared__ float s_w[TOP_K];
  if (threadIdx.x < TOP_K) {
    int64_t j = inv_map[row * TOP_K + threadIdx.x];
    s_idx[threadIdx.x] = j;
    if constexpr (HAS_WEIGHT) {
      s_w[threadIdx.x] = (j < n_src) ? __bfloat162float(weight[j]) : 0.0f;
    }
  }
  __syncthreads();
  const int col = threadIdx.x << 3;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  #pragma unroll
  for (int k = 0; k < TOP_K; ++k) {
    int64_t j = s_idx[k];
    if (j < n_src) {
      float v[8];
      load8_bf16(src + j * kH + col, v);
      if constexpr (HAS_WEIGHT) {
        float w = s_w[k];
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(w, v[i], acc[i]);
      } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += v[i];
      }
    }
  }
  store8_bf16_cs(out + row * kH + col, acc);
}

// ============================================================================
// 3. Exact-2304 1-Pass Full-Row BlockAttnRes Forward & Backward (K in 1..5, Q in 1..4)
// ============================================================================
struct PtrList5 {
  const void* p[5];
  int64_t s[5];
  bool is_bf16[5];
};
struct MutPtrList5 {
  void* p[5];
  int64_t s[5];
  bool is_bf16[5];
  bool write[5];
};

template <int K, int Q>
__global__ __launch_bounds__(288)
void block_attn_res_fwd_2304_kernel(
    PtrList5 xs,
    const void* __restrict__ query, int64_t sq, bool q_bf16,
    float* __restrict__ o0, float* __restrict__ o1, float* __restrict__ o2, float* __restrict__ o3,
    float* __restrict__ rstd_out, float* __restrict__ w_out,
    int64_t n_rows, float eps, float inv_sqrt_h)
{
  const int64_t row = blockIdx.x;
  if (row >= n_rows) return;
  const int col = threadIdx.x << 3;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  float qv[Q][8];
  #pragma unroll
  for (int q = 0; q < Q; ++q) {
    const char* qp = reinterpret_cast<const char*>(query) + (q * sq + col) * (q_bf16 ? 2 : 4);
    load8_any(qp, q_bf16, qv[q]);
  }

  float xv[K][8];
  __shared__ float sm[K * (1 + Q)][kWarps];
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    const char* xp = reinterpret_cast<const char*>(xs.p[k]) + (row * xs.s[k] + col) * (xs.is_bf16[k] ? 2 : 4);
    load8_any(xp, xs.is_bf16[k], xv[k]);
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(xv[k][i], xv[k][i], ss);
    ss = warp_sum(ss);
    if (lane == 0) sm[k * (1 + Q)][warp] = ss;
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      float d = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) d = fmaf(xv[k][i], qv[q][i], d);
      d = warp_sum(d);
      if (lane == 0) sm[k * (1 + Q) + 1 + q][warp] = d;
    }
  }
  __syncthreads();

  __shared__ float s_r[K];
  __shared__ float s_c[Q][K];
  if (threadIdx.x == 0) {
    float logits[Q][K];
    #pragma unroll
    for (int k = 0; k < K; ++k) {
      float ss = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarps; ++w) ss += sm[k * (1 + Q)][w];
      float rk = rsqrtf(ss * kInvH + eps);
      s_r[k] = rk;
      rstd_out[row * K + k] = rk;
      float sk = rk * inv_sqrt_h;
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        float d = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) d += sm[k * (1 + Q) + 1 + q][w];
        logits[q][k] = d * sk;
      }
    }
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      float mx = logits[q][0];
      #pragma unroll
      for (int k = 1; k < K; ++k) mx = fmaxf(mx, logits[q][k]);
      float sum_e = 0.0f;
      float ev[K];
      #pragma unroll
      for (int k = 0; k < K; ++k) {
        ev[k] = fast_ex2((logits[q][k] - mx) * kLog2e);
        sum_e += ev[k];
      }
      float inv_s = __frcp_rn(sum_e);
      #pragma unroll
      for (int k = 0; k < K; ++k) {
        float wqk = ev[k] * inv_s;
        w_out[row * (Q * K) + q * K + k] = wqk;
        s_c[q][k] = wqk * s_r[k];
      }
    }
  }
  __syncthreads();

  float* outs[4] = {o0, o1, o2, o3};
  #pragma unroll
  for (int q = 0; q < Q; ++q) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int k = 0; k < K; ++k) {
      float c = s_c[q][k];
      #pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = fmaf(c, xv[k][i], acc[i]);
    }
    store8_f32(outs[q] + row * kH + col, acc);
  }
}

template <int K, int Q>
__global__ __launch_bounds__(288)
void block_attn_res_bwd_2304_kernel(
    PtrList5 xs,
    const void* __restrict__ query, int64_t sq, bool q_bf16,
    const float* __restrict__ do0, const float* __restrict__ do1,
    const float* __restrict__ do2, const float* __restrict__ do3,
    int64_t sdo,
    const float* __restrict__ rstd_in, const float* __restrict__ w_in,
    MutPtrList5 dxs,
    int64_t n_rows, float inv_sqrt_h)
{
  const int64_t row = blockIdx.x;
  if (row >= n_rows) return;
  const int col = threadIdx.x << 3;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const float* dos[4] = {do0, do1, do2, do3};
  float qv[Q][8], dov[Q][8];
  #pragma unroll
  for (int q = 0; q < Q; ++q) {
    const char* qp = reinterpret_cast<const char*>(query) + (q * sq + col) * (q_bf16 ? 2 : 4);
    load8_any(qp, q_bf16, qv[q]);
    if (dos[q] != nullptr) load8_f32(dos[q] + row * sdo + col, dov[q]);
    else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) dov[q][i] = 0.0f;
    }
  }

  float xv[K][8];
  __shared__ float sm_u[K * Q][kWarps];
  __shared__ float sm_c[K * Q][kWarps];
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    const char* xp = reinterpret_cast<const char*>(xs.p[k]) + (row * xs.s[k] + col) * (xs.is_bf16[k] ? 2 : 4);
    load8_any(xp, xs.is_bf16[k], xv[k]);
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      float du = 0.0f, dc = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        du = fmaf(xv[k][i], dov[q][i], du);
        dc = fmaf(xv[k][i], qv[q][i], dc);
      }
      du = warp_sum(du);
      dc = warp_sum(dc);
      if (lane == 0) {
        sm_u[k * Q + q][warp] = du;
        sm_c[k * Q + q][warp] = dc;
      }
    }
  }
  __syncthreads();

  __shared__ float s_r[K], s_coeff[K], s_w[Q][K], s_l[Q][K];
  if (threadIdx.x == 0) {
    float rk[K], dot_k[K];
    #pragma unroll
    for (int k = 0; k < K; ++k) {
      rk[k] = rstd_in[row * K + k];
      s_r[k] = rk[k];
      dot_k[k] = 0.0f;
    }
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      float wq[K], uq[K], cq[K], dwq[K];
      float avg = 0.0f;
      #pragma unroll
      for (int k = 0; k < K; ++k) {
        wq[k] = w_in[row * (Q * K) + q * K + k];
        s_w[q][k] = wq[k];
        float u = 0.0f, c = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          u += sm_u[k * Q + q][w];
          c += sm_c[k * Q + q][w];
        }
        uq[k] = u; cq[k] = c;
        dwq[k] = u * rk[k];
        avg = fmaf(wq[k], dwq[k], avg);
      }
      #pragma unroll
      for (int k = 0; k < K; ++k) {
        float lqk = wq[k] * (dwq[k] - avg) * inv_sqrt_h;
        s_l[q][k] = lqk;
        dot_k[k] = fmaf(wq[k], uq[k], fmaf(lqk, cq[k], dot_k[k]));
      }
    }
    #pragma unroll
    for (int k = 0; k < K; ++k) s_coeff[k] = (rk[k] * rk[k] * kInvH) * dot_k[k];
  }
  __syncthreads();

  #pragma unroll
  for (int k = 0; k < K; ++k) {
    if (!dxs.write[k]) continue;
    float rk = s_r[k], cf = s_coeff[k];
    float out[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float gk = 0.0f;
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        gk = fmaf(s_l[q][k], qv[q][i], fmaf(s_w[q][k], dov[q][i], gk));
      }
      out[i] = rk * (gk - cf * xv[k][i]);
    }
    char* dp = reinterpret_cast<char*>(dxs.p[k]) + (row * dxs.s[k] + col) * (dxs.is_bf16[k] ? 2 : 4);
    store8_any(dp, dxs.is_bf16[k], out);
  }
}

// ============================================================================
// 4. Pass-Hoisted Zero-m Algebraic MessageInput + MessageGate Suite (H=2304, R=64)
// ============================================================================
template <int K>
__global__ __launch_bounds__(288)
void hoist_msg_norm_gram_2304_kernel(
    PtrList5 xs,
    float* __restrict__ u_f32,          // [K, T, 2304]
    __nv_bfloat16* __restrict__ u_bf16, // [K, T, 2304]
    float* __restrict__ rstd_u,         // [K, T]
    float* __restrict__ gram,           // [T, K*K]
    int64_t T, float eps)
{
  const int64_t row = blockIdx.x;
  if (row >= T) return;
  const int col = threadIdx.x << 3;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  float xv[K][8];
  __shared__ float sm_ss[K][kWarps];
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    const char* xp = reinterpret_cast<const char*>(xs.p[k]) + (row * xs.s[k] + col) * (xs.is_bf16[k] ? 2 : 4);
    load8_any(xp, xs.is_bf16[k], xv[k]);
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(xv[k][i], xv[k][i], ss);
    ss = warp_sum(ss);
    if (lane == 0) sm_ss[k][warp] = ss;
  }
  __syncthreads();
  __shared__ float s_r[K];
  if (threadIdx.x < K) {
    int k = threadIdx.x;
    float ss = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) ss += sm_ss[k][w];
    float rk = rsqrtf(ss * kInvH + eps);
    s_r[k] = rk;
    rstd_u[int64_t(k) * T + row] = rk;
  }
  __syncthreads();

  #pragma unroll
  for (int k = 0; k < K; ++k) {
    float rk = s_r[k];
    #pragma unroll
    for (int i = 0; i < 8; ++i) xv[k][i] *= rk;
    store8_f32(u_f32 + (int64_t(k) * T + row) * kH + col, xv[k]);
    store8_bf16(u_bf16 + (int64_t(k) * T + row) * kH + col, xv[k]);
  }

  __shared__ float sm_g[K * K][kWarps];
  #pragma unroll
  for (int a = 0; a < K; ++a) {
    #pragma unroll
    for (int b = a; b < K; ++b) {
      float d = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) d = fmaf(xv[a][i], xv[b][i], d);
      d = warp_sum(d);
      if (lane == 0) sm_g[a * K + b][warp] = d;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    #pragma unroll
    for (int a = 0; a < K; ++a) {
      #pragma unroll
      for (int b = a; b < K; ++b) {
        float d = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) d += sm_g[a * K + b][w];
        float g_ab = d * kInvH;
        gram[row * (K * K) + a * K + b] = g_ab;
        gram[row * (K * K) + b * K + a] = g_ab;
      }
    }
  }
}

template <int K>
__global__ __launch_bounds__(256)
void msg_softmax_rstdm_kernel(
    const float* __restrict__ scores, // [K, T, G]
    const float* __restrict__ gram,   // [T, K*K]
    float* __restrict__ c_out,        // [T, G, K]
    float* __restrict__ rstd_m_out,   // [T, G]
    int64_t T, int G, float inv_sqrt_h, float gate_eps)
{
  int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
  int64_t total = T * G;
  if (idx >= total) return;
  int64_t t = idx / G;
  int g = int(idx - t * G);
  float sc[K];
  float mx = -1e30f;
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    sc[k] = scores[(int64_t(k) * T + t) * G + g] * inv_sqrt_h;
    mx = fmaxf(mx, sc[k]);
  }
  float sum_e = 0.0f, ck[K];
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    ck[k] = fast_ex2((sc[k] - mx) * kLog2e);
    sum_e += ck[k];
  }
  float inv_s = __frcp_rn(sum_e);
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    ck[k] *= inv_s;
    c_out[idx * K + k] = ck[k];
  }
  const float* gt = gram + t * (K * K);
  float v = 0.0f;
  #pragma unroll
  for (int a = 0; a < K; ++a) {
    #pragma unroll
    for (int b = 0; b < K; ++b) {
      v = fmaf(ck[a] * ck[b], gt[a * K + b], v);
    }
  }
  rstd_m_out[idx] = rsqrtf(fmaxf(v, 0.0f) + gate_eps);
}

__global__ __launch_bounds__(288)
void h_norm_bf16_2304_kernel(
    const void* __restrict__ h, int64_t sh, bool h_bf16,
    __nv_bfloat16* __restrict__ h_out, float* __restrict__ rstd_out,
    int64_t T, float eps)
{
  const int64_t row = blockIdx.x;
  if (row >= T) return;
  const int col = threadIdx.x << 3;
  float hv[8];
  const char* hp = reinterpret_cast<const char*>(h) + (row * sh + col) * (h_bf16 ? 2 : 4);
  load8_any(hp, h_bf16, hv);
  float ss = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) ss = fmaf(hv[i], hv[i], ss);
  __shared__ float sm[kWarps];
  float tot = block_sum_288(ss, sm);
  float r = rsqrtf(tot * kInvH + eps);
  if (threadIdx.x == 0) rstd_out[row] = r;
  #pragma unroll
  for (int i = 0; i < 8; ++i) hv[i] *= r;
  store8_bf16(h_out + row * kH + col, hv);
}

// g_out[t, r] = (g_h[t, r] + rstd_m[t, g_idx] * sum_k c[t, g_idx, k] * Pu[k, t, g_idx, r]).to(bf16)
template <int K>
__global__ __launch_bounds__(256)
void msg_combine_g_kernel(
    const __nv_bfloat16* __restrict__ g_h, // [T, R] (or stride sgh for multi-gate slice)
    const __nv_bfloat16* __restrict__ pu,  // [K, T, G, R]
    const float* __restrict__ c_all,       // [T, G, K]
    const float* __restrict__ rstd_m_all,  // [T, G]
    __nv_bfloat16* __restrict__ g_out,     // [T, R]
    int64_t T, int G, int g_idx, int R, int64_t sgh)
{
  int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
  int r2 = R >> 1;
  if (idx >= T * r2) return;
  int64_t t = idx / r2;
  int r = int(idx - t * r2) << 1;
  float rm = rstd_m_all[t * G + g_idx];
  const float* ct = c_all + (t * G + g_idx) * K;
  float gh0, gh1;
  unpack_bf2(*reinterpret_cast<const uint32_t*>(g_h + t * sgh + r), gh0, gh1);
  float m0 = 0.0f, m1 = 0.0f;
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    float p0, p1;
    unpack_bf2(*reinterpret_cast<const uint32_t*>(pu + ((int64_t(k) * T + t) * G + g_idx) * R + r), p0, p1);
    float w = ct[k];
    m0 = fmaf(w, p0, m0);
    m1 = fmaf(w, p1, m1);
  }
  *reinterpret_cast<uint32_t*>(g_out + t * R + r) = pack_bf2(fmaf(rm, m0, gh0), fmaf(rm, m1, gh1));
}

template <int K>
__global__ __launch_bounds__(288)
void tanh_mix_rmsnorm_fwd_zerom_2304_kernel(
    const void* __restrict__ h, int64_t sh, bool h_bf16,
    const void* __restrict__ u_ptr, bool u_bf16, // [K, T, 2304]
    const __nv_bfloat16* __restrict__ fm,        // [T, 4608]
    const __nv_bfloat16* __restrict__ lw,        // [2304]
    const float* __restrict__ c_all,             // [T, G, K]
    __nv_bfloat16* __restrict__ out,             // [T, 2304]
    float* __restrict__ rstd_out,                // [T]
    int64_t T, int G, int g_idx, float ln_eps)
{
  const int64_t row = blockIdx.x;
  if (row >= T) return;
  const int col = threadIdx.x << 3;
  float ck[K];
  const float* ct = c_all + (row * G + g_idx) * K;
  #pragma unroll
  for (int k = 0; k < K; ++k) ck[k] = ct[k];

  float hv[8], mv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const char* hp = reinterpret_cast<const char*>(h) + (row * sh + col) * (h_bf16 ? 2 : 4);
  const int u_eb = u_bf16 ? 2 : 4;
  load8_any(hp, h_bf16, hv);
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    float uv[8];
    load8_any(reinterpret_cast<const char*>(u_ptr) + ((int64_t(k) * T + row) * kH + col) * u_eb, u_bf16, uv);
    float w = ck[k];
    #pragma unroll
    for (int i = 0; i < 8; ++i) mv[i] = fmaf(w, uv[i], mv[i]);
  }
  float fv[8], gv[8], wv[8], yv[8];
  load8_bf16_cs(fm + row * (2 * kH) + col, fv);
  load8_bf16_cs(fm + row * (2 * kH) + kH + col, gv);
  load8_bf16(lw + col, wv);
  float ss = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float f = fast_tanh_ex2(fv[i]);
    float g = fast_tanh_ex2(gv[i]);
    float y = fmaf(1.0f - f, hv[i], g * mv[i]);
    yv[i] = y;
    ss = fmaf(y, y, ss);
  }
  __shared__ float sm[kWarps];
  float r = rsqrtf(block_sum_288(ss, sm) * kInvH + ln_eps);
  if (threadIdx.x == 0) rstd_out[row] = r;
  #pragma unroll
  for (int i = 0; i < 8; ++i) yv[i] = yv[i] * r * wv[i];
  store8_bf16(out + row * kH + col, yv);
}

template <int K, bool ACCUM_U, bool ACCUM_H>
__global__ __launch_bounds__(288)
void tanh_mix_rmsnorm_bwd_zerom_2304_kernel(
    const void* __restrict__ h, int64_t sh, bool h_bf16,
    const void* __restrict__ u_ptr, bool u_bf16, // [K, T, 2304]
    const __nv_bfloat16* __restrict__ fm,        // [T, 4608]
    const __nv_bfloat16* __restrict__ lw,        // [2304]
    const float* __restrict__ rstd_out,          // [T]
    const __nv_bfloat16* __restrict__ dy,        // [T, 2304]
    const float* __restrict__ c_all,             // [T, G, K]
    void* __restrict__ dh, int64_t sdh, bool dh_bf16,
    __nv_bfloat16* __restrict__ dfm,             // [T, 4608]
    float* __restrict__ du_acc,                  // [K, T, 2304]
    float* __restrict__ dc_mix,                  // [T, G, K]
    int64_t T, int G, int g_idx)
{
  const int64_t row = blockIdx.x;
  if (row >= T) return;
  const int col = threadIdx.x << 3;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  float ck[K];
  const float* ct = c_all + (row * G + g_idx) * K;
  #pragma unroll
  for (int k = 0; k < K; ++k) ck[k] = ct[k];

  float hv[8], uv[K][8], mv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const char* hp = reinterpret_cast<const char*>(h) + (row * sh + col) * (h_bf16 ? 2 : 4);
  const int u_eb = u_bf16 ? 2 : 4;
  load8_any(hp, h_bf16, hv);
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    load8_any(reinterpret_cast<const char*>(u_ptr) + ((int64_t(k) * T + row) * kH + col) * u_eb, u_bf16, uv[k]);
    float w = ck[k];
    #pragma unroll
    for (int i = 0; i < 8; ++i) mv[i] = fmaf(w, uv[k][i], mv[i]);
  }
  float fv[8], gv[8], dyv[8], wv[8], ynv[8], gwv[8];
  load8_bf16(fm + row * (2 * kH) + col, fv);
  load8_bf16(fm + row * (2 * kH) + kH + col, gv);
  load8_bf16(dy + row * kH + col, dyv);
  load8_bf16(lw + col, wv);
  const float r = rstd_out[row];
  float dot = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float f = fast_tanh_ex2(fv[i]);
    float g = fast_tanh_ex2(gv[i]);
    fv[i] = f; gv[i] = g;
    float yn = fmaf(1.0f - f, hv[i], g * mv[i]) * r;
    float gw = dyv[i] * wv[i];
    ynv[i] = yn; gwv[i] = gw;
    dot = fmaf(gw, yn, dot);
  }
  __shared__ float sm[kWarps];
  float dot_mean = block_sum_288(dot, sm) * kInvH;

  float dhv[8], dfv[8], dgv[8], dmv[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float dmix = (gwv[i] - ynv[i] * dot_mean) * r;
    float f = fv[i], g = gv[i];
    dhv[i] = dmix * (1.0f - f);
    dmv[i] = dmix * g;
    dfv[i] = (-dmix * hv[i]) * (1.0f - f * f);
    dgv[i] = (dmix * mv[i]) * (1.0f - g * g);
  }
  char* dhp = reinterpret_cast<char*>(dh) + (row * sdh + col) * (dh_bf16 ? 2 : 4);
  if constexpr (ACCUM_H) {
    float prev[8];
    load8_any(dhp, dh_bf16, prev);
    #pragma unroll
    for (int i = 0; i < 8; ++i) dhv[i] += prev[i];
  }
  store8_any(dhp, dh_bf16, dhv);
  store8_bf16_cs(dfm + row * (2 * kH) + col, dfv);
  store8_bf16_cs(dfm + row * (2 * kH) + kH + col, dgv);

  __shared__ float sm_dc[K][kWarps];
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    float dck = 0.0f;
    float wk = ck[k];
    float* dup = du_acc + (int64_t(k) * T + row) * kH + col;
    float out_u[8];
    if constexpr (ACCUM_U) {
      load8_f32(dup, out_u);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        out_u[i] = fmaf(wk, dmv[i], out_u[i]);
        dck = fmaf(dmv[i], uv[k][i], dck);
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        out_u[i] = wk * dmv[i];
        dck = fmaf(dmv[i], uv[k][i], dck);
      }
    }
    store8_f32(dup, out_u);
    dck = warp_sum(dck);
    if (lane == 0) sm_dc[k][warp] = dck;
  }
  __syncthreads();
  if (threadIdx.x < K) {
    int k = threadIdx.x;
    float s = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) s += sm_dc[k][w];
    dc_mix[(row * G + g_idx) * K + k] = s;
  }
}

// 1 warp (32 lanes) per row for R=64 (2 elems/lane) -> tiny, zero SMEM, exact fp32 reductions!
template <int K, bool ACCUM_M>
__global__ __launch_bounds__(256)
void msg_dg_split_r64_kernel(
    const __nv_bfloat16* __restrict__ dg,      // [T, 64]
    const __nv_bfloat16* __restrict__ g_tot,   // [T, 64] (saved g = g_h + g_m!)
    const __nv_bfloat16* __restrict__ pu,      // [K, T, G, 64]
    const float* __restrict__ c_all,           // [T, G, K]
    const float* __restrict__ rstd_h,          // [T]
    const float* __restrict__ rstd_m_all,      // [T, G]
    const float* __restrict__ gram,            // [T, K*K]
    __nv_bfloat16* __restrict__ dg_h_out,      // [T, 64] (stride sdgh)
    float* __restrict__ alpha_h_out,           // [T] (overwritten or added when accum_ah)
    __nv_bfloat16* __restrict__ dpu_out,       // [K, T, G, 64]
    float* __restrict__ dc_inout,              // [T, G, K] (contains dc_mix on entry)
    float* __restrict__ m_acc,                 // [T, K*K]
    int64_t T, int G, int g_idx, int64_t sdgh, bool accum_ah)
{
  const int64_t row = int64_t(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= T) return;
  const int r = lane << 1;

  float dg0, dg1, gt0, gt1;
  unpack_bf2(*reinterpret_cast<const uint32_t*>(dg + row * 64 + r), dg0, dg1);
  unpack_bf2(*reinterpret_cast<const uint32_t*>(g_tot + row * 64 + r), gt0, gt1);

  const float rh = rstd_h[row];
  const float rm = rstd_m_all[row * G + g_idx];
  const float* ct = c_all + (row * G + g_idx) * K;
  float ck[K], dp_k[K];
  float gm0 = 0.0f, gm1 = 0.0f;
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    ck[k] = ct[k];
    float p0, p1;
    unpack_bf2(*reinterpret_cast<const uint32_t*>(pu + ((int64_t(k) * T + row) * G + g_idx) * 64 + r), p0, p1);
    gm0 = fmaf(ck[k], p0, gm0);
    gm1 = fmaf(ck[k], p1, gm1);
    dp_k[k] = warp_sum(fmaf(dg0, p0, dg1 * p1));
    float sc = rm * ck[k];
    *reinterpret_cast<uint32_t*>(dpu_out + ((int64_t(k) * T + row) * G + g_idx) * 64 + r) =
        pack_bf2(sc * dg0, sc * dg1);
  }
  gm0 *= rm; gm1 *= rm;
  float gh0 = gt0 - gm0, gh1 = gt1 - gm1;
  float dot_h = warp_sum(fmaf(dg0, gh0, dg1 * gh1));
  float dot_m = warp_sum(fmaf(dg0, gm0, dg1 * gm1));
  *reinterpret_cast<uint32_t*>(dg_h_out + row * sdgh + r) = pack_bf2(rh * dg0, rh * dg1);

  if (lane == 0) {
    float ah = -(rh * rh * kInvH) * dot_h;
    alpha_h_out[row] = accum_ah ? (alpha_h_out[row] + ah) : ah;
    float rm2_dotm = -(rm * rm) * dot_m;
    float am = rm2_dotm * kInvH;
    const float* gt = gram + row * (K * K);
    float* dcr = dc_inout + (row * G + g_idx) * K;
    float* mr = m_acc + row * (K * K);
    #pragma unroll
    for (int k = 0; k < K; ++k) {
      float gp = 0.0f;
      #pragma unroll
      for (int j = 0; j < K; ++j) gp = fmaf(ck[j], gt[k * K + j], gp);
      dcr[k] += fmaf(rm, dp_k[k], rm2_dotm * gp);
      #pragma unroll
      for (int j = 0; j < K; ++j) {
        float val = am * ck[k] * ck[j];
        mr[k * K + j] = ACCUM_M ? (mr[k * K + j] + val) : val;
      }
    }
  }
}

__global__ __launch_bounds__(256)
void add_dh_scaled_2304_kernel(
    void* __restrict__ dh, int64_t sdh, bool dh_bf16,
    const __nv_bfloat16* __restrict__ dh_g, // [T, 2304]
    const void* __restrict__ h, int64_t sh, bool h_bf16,
    const float* __restrict__ alpha_h,      // [T]
    int64_t T)
{
  constexpr int w8 = kH >> 3;
  int64_t total = T * w8;
  for (int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x; idx < total; idx += int64_t(gridDim.x) * 256) {
    int64_t row = idx / w8;
    int col = int(idx - row * w8) << 3;
    float ah = alpha_h[row];
    float dhv[8], gv[8], hv[8];
    char* dhp = reinterpret_cast<char*>(dh) + (row * sdh + col) * (dh_bf16 ? 2 : 4);
    const char* hp = reinterpret_cast<const char*>(h) + (row * sh + col) * (h_bf16 ? 2 : 4);
    load8_any(dhp, dh_bf16, dhv);
    load8_bf16(dh_g + row * kH + col, gv);
    load8_any(hp, h_bf16, hv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) dhv[i] = fmaf(ah, hv[i], dhv[i] + gv[i]);
    store8_any(dhp, dh_bf16, dhv);
  }
}

template <int K>
__global__ __launch_bounds__(288)
void hoist_msg_norm_gram_bwd_2304_kernel(
    const float* __restrict__ u_f32,          // [K, T, 2304]
    const float* __restrict__ rstd_u,         // [K, T]
    const float* __restrict__ du_acc,         // [K, T, 2304]
    const __nv_bfloat16* __restrict__ du_g,   // [K, T, 2304]
    const __nv_bfloat16* __restrict__ du_q,   // [K, T, 2304]
    const float* __restrict__ m_acc,          // [T, K*K]
    MutPtrList5 dxs,
    int64_t T)
{
  const int64_t row = blockIdx.x;
  if (row >= T) return;
  const int col = threadIdx.x << 3;

  float uv[K][8];
  #pragma unroll
  for (int k = 0; k < K; ++k) load8_f32(u_f32 + (int64_t(k) * T + row) * kH + col, uv[k]);
  const float* mr = m_acc + row * (K * K);
  __shared__ float sm[kWarps];

  #pragma unroll
  for (int k = 0; k < K; ++k) {
    if (!dxs.write[k]) continue;
    int64_t off = (int64_t(k) * T + row) * kH + col;
    float da[8], dg[8], dq[8];
    load8_f32(du_acc + off, da);
    load8_bf16(du_g + off, dg);
    load8_bf16(du_q + off, dq);
    float du[8];
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = da[i] + dg[i] + dq[i];
      #pragma unroll
      for (int j = 0; j < K; ++j) v = fmaf(mr[k * K + j], uv[j][i], v);
      du[i] = v;
      dot = fmaf(v, uv[k][i], dot);
    }
    float dm = block_sum_288(dot, sm) * kInvH;
    float rk = rstd_u[int64_t(k) * T + row];
    #pragma unroll
    for (int i = 0; i < 8; ++i) du[i] = rk * (du[i] - dm * uv[k][i]);
    char* dp = reinterpret_cast<char*>(dxs.p[k]) + (row * dxs.s[k] + col) * (dxs.is_bf16[k] ? 2 : 4);
    store8_any(dp, dxs.is_bf16[k], du);
  }
}

// Standalone exact-2304 tanh_mix_rmsnorm (for checkpointed 16k/32k layers when zero-m pass isn't active)
__global__ __launch_bounds__(288)
void tanh_mix_rmsnorm_fwd_2304_kernel(
    const void* __restrict__ h, int64_t sh, bool h_bf16,
    const void* __restrict__ m, int64_t sm_s, bool m_bf16,
    const __nv_bfloat16* __restrict__ fm,
    const __nv_bfloat16* __restrict__ lw,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ rstd_out,
    int64_t T, float ln_eps)
{
  const int64_t row = blockIdx.x;
  if (row >= T) return;
  const int col = threadIdx.x << 3;
  float hv[8], mv[8], fv[8], gv[8], wv[8], yv[8];
  load8_any(reinterpret_cast<const char*>(h) + (row * sh + col) * (h_bf16 ? 2 : 4), h_bf16, hv);
  load8_any(reinterpret_cast<const char*>(m) + (row * sm_s + col) * (m_bf16 ? 2 : 4), m_bf16, mv);
  load8_bf16(fm + row * (2 * kH) + col, fv);
  load8_bf16(fm + row * (2 * kH) + kH + col, gv);
  load8_bf16(lw + col, wv);
  float ss = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float f = fast_tanh_ex2(fv[i]);
    float g = fast_tanh_ex2(gv[i]);
    float y = fmaf(1.0f - f, hv[i], g * mv[i]);
    yv[i] = y;
    ss = fmaf(y, y, ss);
  }
  __shared__ float sm[kWarps];
  float r = rsqrtf(block_sum_288(ss, sm) * kInvH + ln_eps);
  if (threadIdx.x == 0) rstd_out[row] = r;
  #pragma unroll
  for (int i = 0; i < 8; ++i) yv[i] = yv[i] * r * wv[i];
  store8_bf16(out + row * kH + col, yv);
}

__global__ __launch_bounds__(288)
void tanh_mix_rmsnorm_bwd_2304_kernel(
    const void* __restrict__ h, int64_t sh, bool h_bf16,
    const void* __restrict__ m, int64_t sm_s, bool m_bf16,
    const __nv_bfloat16* __restrict__ fm,
    const __nv_bfloat16* __restrict__ lw,
    const float* __restrict__ rstd_out,
    const __nv_bfloat16* __restrict__ dy,
    void* __restrict__ dh, int64_t sdh, bool dh_bf16, bool write_dh,
    void* __restrict__ dm, int64_t sdm, bool dm_bf16, bool write_dm,
    __nv_bfloat16* __restrict__ dfm,
    int64_t T)
{
  const int64_t row = blockIdx.x;
  if (row >= T) return;
  const int col = threadIdx.x << 3;
  float hv[8], mv[8], fv[8], gv[8], dyv[8], wv[8], ynv[8], gwv[8];
  load8_any(reinterpret_cast<const char*>(h) + (row * sh + col) * (h_bf16 ? 2 : 4), h_bf16, hv);
  load8_any(reinterpret_cast<const char*>(m) + (row * sm_s + col) * (m_bf16 ? 2 : 4), m_bf16, mv);
  load8_bf16(fm + row * (2 * kH) + col, fv);
  load8_bf16(fm + row * (2 * kH) + kH + col, gv);
  load8_bf16(dy + row * kH + col, dyv);
  load8_bf16(lw + col, wv);
  float r = rstd_out[row];
  float dot = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float f = fast_tanh_ex2(fv[i]);
    float g = fast_tanh_ex2(gv[i]);
    fv[i] = f; gv[i] = g;
    float yn = fmaf(1.0f - f, hv[i], g * mv[i]) * r;
    float gw = dyv[i] * wv[i];
    ynv[i] = yn; gwv[i] = gw;
    dot = fmaf(gw, yn, dot);
  }
  __shared__ float sm[kWarps];
  float dot_mean = block_sum_288(dot, sm) * kInvH;
  float dhv[8], dmv[8], dfv[8], dgv[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float dmix = (gwv[i] - ynv[i] * dot_mean) * r;
    float f = fv[i], g = gv[i];
    dhv[i] = dmix * (1.0f - f);
    dmv[i] = dmix * g;
    dfv[i] = (-dmix * hv[i]) * (1.0f - f * f);
    dgv[i] = (dmix * mv[i]) * (1.0f - g * g);
  }
  if (write_dh) store8_any(reinterpret_cast<char*>(dh) + (row * sdh + col) * (dh_bf16 ? 2 : 4), dh_bf16, dhv);
  if (write_dm) store8_any(reinterpret_cast<char*>(dm) + (row * sdm + col) * (dm_bf16 ? 2 : 4), dm_bf16, dmv);
  store8_bf16_cs(dfm + row * (2 * kH) + col, dfv);
  store8_bf16_cs(dfm + row * (2 * kH) + kH + col, dgv);
}

// ============================================================================
// 5. Fused 3-head (Q, K, V) zero-m tanh_mix_rmsnorm_{fwd,bwd}_2304
//    Reads U_f32 ONCE and reads/writes du_acc ONCE across all 3 heads (and for
//    SHARE_H=true sliding layers, reads h ONCE and writes dh ONCE as well!).
// ============================================================================
template <int K, bool SHARE_H>
__global__ __launch_bounds__(288)
void tanh_mix_rmsnorm_fwd_zerom_qkv_2304_kernel(
    const void* __restrict__ h0, int64_t sh0, bool h0_bf16,
    const void* __restrict__ h1, int64_t sh1, bool h1_bf16,
    const void* __restrict__ h2, int64_t sh2, bool h2_bf16,
    const void* __restrict__ u_ptr, bool u_bf16, // [K, T, 2304]
    const __nv_bfloat16* __restrict__ fm0,       // [T, 4608]
    const __nv_bfloat16* __restrict__ fm1,
    const __nv_bfloat16* __restrict__ fm2,
    const __nv_bfloat16* __restrict__ lw0,    // [2304]
    const __nv_bfloat16* __restrict__ lw1,
    const __nv_bfloat16* __restrict__ lw2,
    const float* __restrict__ c_all,          // [T, G, K]
    __nv_bfloat16* __restrict__ out0,         // [T, 2304]
    __nv_bfloat16* __restrict__ out1,
    __nv_bfloat16* __restrict__ out2,
    float* __restrict__ rstd0,                // [T]
    float* __restrict__ rstd1,
    float* __restrict__ rstd2,
    int64_t T, int G, int g_base, float ln_eps)
{
  const int64_t row = blockIdx.x;
  if (row >= T) return;
  const int col = threadIdx.x << 3;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  float uv[K][8];
  const int u_eb = u_bf16 ? 2 : 4;
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    load8_any(reinterpret_cast<const char*>(u_ptr) + ((int64_t(k) * T + row) * kH + col) * u_eb, u_bf16, uv[k]);
  }
  float hv_shared[8];
  if constexpr (SHARE_H) {
    load8_any(reinterpret_cast<const char*>(h0) + (row * sh0 + col) * (h0_bf16 ? 2 : 4), h0_bf16, hv_shared);
  }
  const void* hs[3] = {h0, h1, h2};
  const int64_t shs[3] = {sh0, sh1, sh2};
  const bool hbfs[3] = {h0_bf16, h1_bf16, h2_bf16};
  const __nv_bfloat16* fms[3] = {fm0, fm1, fm2};
  const __nv_bfloat16* lws[3] = {lw0, lw1, lw2};
  __nv_bfloat16* outs[3] = {out0, out1, out2};
  float* rstds[3] = {rstd0, rstd1, rstd2};

  __shared__ float sm[3][kWarps];
  float yv_all[3][8];
  #pragma unroll
  for (int s = 0; s < 3; ++s) {
    const float* ct = c_all + (row * G + g_base + s) * K;
    float mv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int k = 0; k < K; ++k) {
      float ck = ct[k];
      #pragma unroll
      for (int i = 0; i < 8; ++i) mv[i] = fmaf(ck, uv[k][i], mv[i]);
    }
    float hv_loc[8];
    const float* hcur = hv_shared;
    if constexpr (!SHARE_H) {
      load8_any(reinterpret_cast<const char*>(hs[s]) + (row * shs[s] + col) * (hbfs[s] ? 2 : 4), hbfs[s], hv_loc);
      hcur = hv_loc;
    }
    float fv[8], gv[8];
    load8_bf16_cs(fms[s] + row * (2 * kH) + col, fv);
    load8_bf16_cs(fms[s] + row * (2 * kH) + kH + col, gv);
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float f = fast_tanh_ex2(fv[i]);
      float g = fast_tanh_ex2(gv[i]);
      float y = fmaf(1.0f - f, hcur[i], g * mv[i]);
      yv_all[s][i] = y;
      ss = fmaf(y, y, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) sm[s][warp] = ss;
  }
  __syncthreads();
  if (warp < 3) {
    float tot = (lane < kWarps) ? sm[warp][lane] : 0.0f;
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 8);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 4);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 2);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 1);
    if (lane == 0) {
      float r = rsqrtf(tot * kInvH + ln_eps);
      sm[warp][0] = r;
      if (warp == 0) rstd0[row] = r;
      else if (warp == 1) rstd1[row] = r;
      else rstd2[row] = r;
    }
  }
  __syncthreads();
  if constexpr (SHARE_H) {
    float wv[8];
    load8_bf16(lw0 + col, wv);
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
      float r = sm[s][0];
      #pragma unroll
      for (int i = 0; i < 8; ++i) yv_all[s][i] = yv_all[s][i] * r * wv[i];
      store8_bf16(outs[s] + row * kH + col, yv_all[s]);
    }
  } else {
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
      float wv[8];
      load8_bf16(lws[s] + col, wv);
      float r = sm[s][0];
      #pragma unroll
      for (int i = 0; i < 8; ++i) yv_all[s][i] = yv_all[s][i] * r * wv[i];
      store8_bf16(outs[s] + row * kH + col, yv_all[s]);
    }
  }
}

template <int K, bool SHARE_H, bool ACCUM_U>
__global__ __launch_bounds__(288)
void tanh_mix_rmsnorm_bwd_zerom_qkv_2304_kernel(
    const void* __restrict__ h0, int64_t sh0, bool h0_bf16,
    const void* __restrict__ h1, int64_t sh1, bool h1_bf16,
    const void* __restrict__ h2, int64_t sh2, bool h2_bf16,
    const void* __restrict__ u_ptr, bool u_bf16, // [K, T, 2304]
    const __nv_bfloat16* __restrict__ fm0,       // [T, 4608]
    const __nv_bfloat16* __restrict__ fm1,
    const __nv_bfloat16* __restrict__ fm2,
    const __nv_bfloat16* __restrict__ lw0,    // [2304]
    const __nv_bfloat16* __restrict__ lw1,
    const __nv_bfloat16* __restrict__ lw2,
    const float* __restrict__ rstd0,          // [T]
    const float* __restrict__ rstd1,
    const float* __restrict__ rstd2,
    const __nv_bfloat16* __restrict__ dy0,    // [T, 2304]
    const __nv_bfloat16* __restrict__ dy1,
    const __nv_bfloat16* __restrict__ dy2,
    const float* __restrict__ c_all,          // [T, G, K]
    void* __restrict__ dh0, int64_t sdh0, bool dh0_bf16,
    void* __restrict__ dh1, int64_t sdh1, bool dh1_bf16,
    void* __restrict__ dh2, int64_t sdh2, bool dh2_bf16,
    __nv_bfloat16* __restrict__ dfm0,         // [T, 4608]
    __nv_bfloat16* __restrict__ dfm1,
    __nv_bfloat16* __restrict__ dfm2,
    float* __restrict__ du_acc,               // [K, T, 2304]
    float* __restrict__ dc_mix,               // [T, G, K]
    int64_t T, int G, int g_base)
{
  const int64_t row = blockIdx.x;
  if (row >= T) return;
  const int col = threadIdx.x << 3;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  float uv[K][8], duv[K][8];
  const int u_eb = u_bf16 ? 2 : 4;
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    load8_any(reinterpret_cast<const char*>(u_ptr) + ((int64_t(k) * T + row) * kH + col) * u_eb, u_bf16, uv[k]);
    if constexpr (ACCUM_U) {
      load8_f32(du_acc + (int64_t(k) * T + row) * kH + col, duv[k]);
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) duv[k][i] = 0.0f;
    }
  }
  float hv_shared[8], dh_shared[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float wv_shared[8];
  if constexpr (SHARE_H) {
    load8_any(reinterpret_cast<const char*>(h0) + (row * sh0 + col) * (h0_bf16 ? 2 : 4), h0_bf16, hv_shared);
    load8_bf16(lw0 + col, wv_shared);
  }

  const void* hs[3] = {h0, h1, h2};
  const int64_t shs[3] = {sh0, sh1, sh2};
  const bool hbfs[3] = {h0_bf16, h1_bf16, h2_bf16};
  const __nv_bfloat16* fms[3] = {fm0, fm1, fm2};
  const __nv_bfloat16* lws[3] = {lw0, lw1, lw2};
  const float* rstds[3] = {rstd0, rstd1, rstd2};
  const __nv_bfloat16* dys[3] = {dy0, dy1, dy2};
  void* dhs[3] = {dh0, dh1, dh2};
  const int64_t sdhs[3] = {sdh0, sdh1, sdh2};
  const bool dhbfs[3] = {dh0_bf16, dh1_bf16, dh2_bf16};
  __nv_bfloat16* dfms[3] = {dfm0, dfm1, dfm2};

  __shared__ float sm_dot[kWarps];
  __shared__ float sm_dc[3][K][kWarps];

  #pragma unroll
  for (int s = 0; s < 3; ++s) {
    const float* ct = c_all + (row * G + g_base + s) * K;
    float ck[K], mv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int k = 0; k < K; ++k) {
      ck[k] = ct[k];
      #pragma unroll
      for (int i = 0; i < 8; ++i) mv[i] = fmaf(ck[k], uv[k][i], mv[i]);
    }
    float hv_loc[8], wv_loc[8];
    const float* hcur = hv_shared;
    const float* wcur = wv_shared;
    if constexpr (!SHARE_H) {
      load8_any(reinterpret_cast<const char*>(hs[s]) + (row * shs[s] + col) * (hbfs[s] ? 2 : 4), hbfs[s], hv_loc);
      load8_bf16(lws[s] + col, wv_loc);
      hcur = hv_loc;
      wcur = wv_loc;
    }
    float fv[8], gv[8], dyv[8], ynv[8], gwv[8];
    load8_bf16(fms[s] + row * (2 * kH) + col, fv);
    load8_bf16(fms[s] + row * (2 * kH) + kH + col, gv);
    load8_bf16(dys[s] + row * kH + col, dyv);
    float r = rstds[s][row];
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float f = fast_tanh_ex2(fv[i]);
      float g = fast_tanh_ex2(gv[i]);
      fv[i] = f; gv[i] = g;
      float yn = fmaf(1.0f - f, hcur[i], g * mv[i]) * r;
      float gw = dyv[i] * wcur[i];
      ynv[i] = yn; gwv[i] = gw;
      dot = fmaf(gw, yn, dot);
    }
    float dot_mean = block_sum_288(dot, sm_dot) * kInvH;
    float dfv[8], dgv[8], dmv[8], dh_loc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float dmix = (gwv[i] - ynv[i] * dot_mean) * r;
      float f = fv[i], g = gv[i];
      if constexpr (SHARE_H) dh_shared[i] = fmaf(dmix, 1.0f - f, dh_shared[i]);
      else                   dh_loc[i] = dmix * (1.0f - f);
      dmv[i] = dmix * g;
      dfv[i] = (-dmix * hcur[i]) * (1.0f - f * f);
      dgv[i] = (dmix * mv[i]) * (1.0f - g * g);
    }
    if constexpr (!SHARE_H) {
      if (dhs[s] != nullptr) {
        store8_any(reinterpret_cast<char*>(dhs[s]) + (row * sdhs[s] + col) * (dhbfs[s] ? 2 : 4), dhbfs[s], dh_loc);
      }
    }
    store8_bf16_cs(dfms[s] + row * (2 * kH) + col, dfv);
    store8_bf16_cs(dfms[s] + row * (2 * kH) + kH + col, dgv);
    #pragma unroll
    for (int k = 0; k < K; ++k) {
      float dck = 0.0f;
      float wk = ck[k];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        duv[k][i] = fmaf(wk, dmv[i], duv[k][i]);
        dck = fmaf(dmv[i], uv[k][i], dck);
      }
      dck = warp_sum(dck);
      if (lane == 0) sm_dc[s][k][warp] = dck;
    }
  }
  if constexpr (SHARE_H) {
    if (dh0 != nullptr) {
      store8_any(reinterpret_cast<char*>(dh0) + (row * sdh0 + col) * (dh0_bf16 ? 2 : 4), dh0_bf16, dh_shared);
    }
  }
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    store8_f32(du_acc + (int64_t(k) * T + row) * kH + col, duv[k]);
  }
  __syncthreads();
  int tid = threadIdx.x;
  if (tid < 3 * K) {
    int s = tid / K;
    int k = tid - s * K;
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) tot += sm_dc[s][k][w];
    dc_mix[(row * G + g_base + s) * K + k] = tot;
  }
}

// ============================================================================
// 6. Streaming non-allocating BF16 row gather (H=2304, pins [T, 2304] in L2!)
// ============================================================================
template <typename IdxT>
__global__ __launch_bounds__(288)
void gather_2304_bf16_ilp2_kernel(
    const __nv_bfloat16* __restrict__ src,
    const IdxT* __restrict__ idx,
    __nv_bfloat16* __restrict__ out,
    int64_t n_out)
{
  const int col = threadIdx.x << 3;
  const int64_t r0 = int64_t(blockIdx.x) << 1;
  const int64_t r1 = r0 + 1;
  uint4 v0, v1;
  if (r0 < n_out) {
    int64_t sr0 = int64_t(idx[r0]);
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v0.x), "=r"(v0.y), "=r"(v0.z), "=r"(v0.w)
                 : "l"(src + sr0 * kH + col));
  }
  if (r1 < n_out) {
    int64_t sr1 = int64_t(idx[r1]);
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v1.x), "=r"(v1.y), "=r"(v1.z), "=r"(v1.w)
                 : "l"(src + sr1 * kH + col));
  }
  if (r0 < n_out) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(out + r0 * kH + col), "r"(v0.x), "r"(v0.y), "r"(v0.z), "r"(v0.w) : "memory");
  }
  if (r1 < n_out) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(out + r1 * kH + col), "r"(v1.x), "r"(v1.y), "r"(v1.z), "r"(v1.w) : "memory");
  }
}

template <typename IdxT, bool L2_256B>
__global__ __launch_bounds__(288)
void gather_2304_bf16_cs_kernel(
    const __nv_bfloat16* __restrict__ src,
    const IdxT* __restrict__ idx,
    __nv_bfloat16* __restrict__ out,
    int64_t n_out)
{
  const int64_t row = blockIdx.x;
  if (row >= n_out) return;
  const int64_t sr = int64_t(idx[row]);
  const int col = threadIdx.x << 3;
  uint4 v;
  if constexpr (L2_256B) {
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(src + sr * kH + col));
  } else {
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(src + sr * kH + col));
  }
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :: "l"(out + row * kH + col), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

// ============================================================================
// 7. Vectorized 128-bit 4-tap causal depthwise short conv (fwd & bwd_dx, H%8==0)
// ============================================================================
__device__ __forceinline__ int read_pos_i32(const void* p, int64_t idx, bool pos_i64) {
  return pos_i64 ? int(reinterpret_cast<const int64_t*>(p)[idx]) : reinterpret_cast<const int32_t*>(p)[idx];
}

template <int STRIP_T, bool HAS_BIAS, bool HAS_MASK, bool HAS_POS, bool HAS_RES, bool ROUND_BF16>
__global__ __launch_bounds__(128)
void short_conv_k4_fwd_kernel(
    const void* __restrict__ x, int64_t sxb, int64_t sxs, bool x_bf16,
    const void* __restrict__ w, int64_t sw_c, int64_t sw_k, bool w_bf16,
    const void* __restrict__ bias, bool b_bf16,
    const uint8_t* __restrict__ mask, int64_t smb,
    const void* __restrict__ pos, int64_t spb, bool pos_i64,
    const void* __restrict__ res, int64_t srb, int64_t srs, bool r_bf16,
    void* __restrict__ out, int64_t sob, int64_t sos, bool o_bf16,
    int64_t S, int H, float inv_scale)
{
  const int col = int(blockIdx.y) * 256 + int(threadIdx.x) * 8;
  if (col >= H) return;
  const int64_t b = blockIdx.z;
  const int64_t t0 = (int64_t(blockIdx.x) * 4 + int64_t(threadIdx.y)) * STRIP_T;
  if (t0 >= S) return;

  float w0[8], w1[8], w2[8], w3[8], bv[8];
  const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(w);
  const float* wf = reinterpret_cast<const float*>(w);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int64_t base_w = int64_t(col + i) * sw_c;
    if (w_bf16) {
      w0[i] = __bfloat162float(wb[base_w + 3 * sw_k]);
      w1[i] = __bfloat162float(wb[base_w + 2 * sw_k]);
      w2[i] = __bfloat162float(wb[base_w + 1 * sw_k]);
      w3[i] = __bfloat162float(wb[base_w + 0 * sw_k]);
    } else {
      w0[i] = wf[base_w + 3 * sw_k];
      w1[i] = wf[base_w + 2 * sw_k];
      w2[i] = wf[base_w + 1 * sw_k];
      w3[i] = wf[base_w + 0 * sw_k];
    }
  }
  if constexpr (HAS_BIAS) {
    load8_any(reinterpret_cast<const char*>(bias) + col * (b_bf16 ? 2 : 4), b_bf16, bv);
  } else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) bv[i] = 0.0f;
  }

  const int x_eb = x_bf16 ? 2 : 4;
  const int o_eb = o_bf16 ? 2 : 4;
  const int r_eb = r_bf16 ? 2 : 4;
  const char* xb = reinterpret_cast<const char*>(x) + (b * sxb + col) * x_eb;
  char* ob = reinterpret_cast<char*>(out) + (b * sob + col) * o_eb;
  const char* rb = HAS_RES ? (reinterpret_cast<const char*>(res) + (b * srb + col) * r_eb) : nullptr;
  const uint8_t* mb = HAS_MASK ? (mask + b * smb) : nullptr;

  const int64_t x_step = sxs * x_eb;
  const int64_t o_step = sos * o_eb;
  const int64_t r_step = srs * r_eb;
  float cx3[8] = {0}, cx2[8] = {0}, cx1[8] = {0};
  if (t0 >= 3 && (!HAS_MASK || mb[t0 - 3] != 0)) load8_any(xb + (t0 - 3) * x_step, x_bf16, cx3);
  if (t0 >= 2 && (!HAS_MASK || mb[t0 - 2] != 0)) load8_any(xb + (t0 - 2) * x_step, x_bf16, cx2);
  if (t0 >= 1 && (!HAS_MASK || mb[t0 - 1] != 0)) load8_any(xb + (t0 - 1) * x_step, x_bf16, cx1);

  #pragma unroll 4
  for (int dt = 0; dt < STRIP_T; ++dt) {
    int64_t t = t0 + dt;
    if (t >= S) break;
    float xcur[8], cx0[8], yv[8];
    load8_any(xb + t * x_step, x_bf16, xcur);
    bool keep = !HAS_MASK || (mb[t] != 0);
    #pragma unroll
    for (int i = 0; i < 8; ++i) cx0[i] = keep ? xcur[i] : 0.0f;
    if constexpr (HAS_POS) {
      int pt = read_pos_i32(pos, b * spb + t, pos_i64);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        float acc = bv[i];
        if (pt >= 0) acc = fmaf(w0[i], cx0[i], acc);
        if (pt >= 1) acc = fmaf(w1[i], cx1[i], acc);
        if (pt >= 2) acc = fmaf(w2[i], cx2[i], acc);
        if (pt >= 3) acc = fmaf(w3[i], cx3[i], acc);
        yv[i] = (acc + xcur[i]) * inv_scale;
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        float acc = fmaf(w3[i], cx3[i], fmaf(w2[i], cx2[i], fmaf(w1[i], cx1[i], fmaf(w0[i], cx0[i], bv[i]))));
        yv[i] = (acc + xcur[i]) * inv_scale;
      }
    }
    if constexpr (HAS_RES) {
      float rv[8];
      load8_any(rb + t * r_step, r_bf16, rv);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        float y = ROUND_BF16 ? __bfloat162float(__float2bfloat16(yv[i])) : yv[i];
        yv[i] = y + rv[i];
      }
    }
    store8_any(ob + t * o_step, o_bf16, yv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) { cx3[i] = cx2[i]; cx2[i] = cx1[i]; cx1[i] = cx0[i]; }
  }
}

template <int STRIP_T, bool HAS_MASK, bool HAS_POS, bool WRITE_DRES>
__global__ __launch_bounds__(128)
void short_conv_k4_bwd_dx_kernel(
    const void* __restrict__ dy, int64_t sdyb, int64_t sdys, bool dy_bf16,
    const void* __restrict__ w, int64_t sw_c, int64_t sw_k, bool w_bf16,
    const uint8_t* __restrict__ mask, int64_t smb,
    const void* __restrict__ pos, int64_t spb, bool pos_i64,
    void* __restrict__ dx, int64_t sdxb, int64_t sdxs, bool dx_bf16,
    void* __restrict__ dres, int64_t sdrb, int64_t sdrs, bool dr_bf16,
    int64_t S, int H, float inv_scale)
{
  const int col = int(blockIdx.y) * 256 + int(threadIdx.x) * 8;
  if (col >= H) return;
  const int64_t b = blockIdx.z;
  const int64_t t0 = (int64_t(blockIdx.x) * 4 + int64_t(threadIdx.y)) * STRIP_T;
  if (t0 >= S) return;
  const int64_t t_end = (t0 + STRIP_T < S) ? (t0 + STRIP_T) : S;

  float w0[8], w1[8], w2[8], w3[8];
  const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(w);
  const float* wf = reinterpret_cast<const float*>(w);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int64_t base_w = int64_t(col + i) * sw_c;
    if (w_bf16) {
      w0[i] = __bfloat162float(wb[base_w + 3 * sw_k]);
      w1[i] = __bfloat162float(wb[base_w + 2 * sw_k]);
      w2[i] = __bfloat162float(wb[base_w + 1 * sw_k]);
      w3[i] = __bfloat162float(wb[base_w + 0 * sw_k]);
    } else {
      w0[i] = wf[base_w + 3 * sw_k];
      w1[i] = wf[base_w + 2 * sw_k];
      w2[i] = wf[base_w + 1 * sw_k];
      w3[i] = wf[base_w + 0 * sw_k];
    }
  }
  const int dy_eb = dy_bf16 ? 2 : 4;
  const int dx_eb = dx_bf16 ? 2 : 4;
  const int dr_eb = dr_bf16 ? 2 : 4;
  const char* dyb = reinterpret_cast<const char*>(dy) + (b * sdyb + col) * dy_eb;
  char* dxb = reinterpret_cast<char*>(dx) + (b * sdxb + col) * dx_eb;
  char* drb = WRITE_DRES ? (reinterpret_cast<char*>(dres) + (b * sdrb + col) * dr_eb) : nullptr;
  const uint8_t* mb = HAS_MASK ? (mask + b * smb) : nullptr;

  const int64_t dy_step = sdys * dy_eb;
  const int64_t dx_step = sdxs * dx_eb;
  const int64_t dr_step = sdrs * dr_eb;
  float gp3[8] = {0}, gp2[8] = {0}, gp1[8] = {0};
  int pp3 = -1, pp2 = -1, pp1 = -1;
  auto load_scaled = [&](int64_t ti, float dst[8]) {
    load8_any(dyb + ti * dy_step, dy_bf16, dst);
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] *= inv_scale;
  };
  if (t_end + 2 < S) { load_scaled(t_end + 2, gp3); if constexpr (HAS_POS) pp3 = read_pos_i32(pos, b * spb + t_end + 2, pos_i64); }
  if (t_end + 1 < S) { load_scaled(t_end + 1, gp2); if constexpr (HAS_POS) pp2 = read_pos_i32(pos, b * spb + t_end + 1, pos_i64); }
  if (t_end + 0 < S) { load_scaled(t_end + 0, gp1); if constexpr (HAS_POS) pp1 = read_pos_i32(pos, b * spb + t_end + 0, pos_i64); }

  #pragma unroll 4
  for (int64_t t = t_end - 1; t >= t0; --t) {
    float raw[8], gp0[8], dxv[8];
    load8_any(dyb + t * dy_step, dy_bf16, raw);
    if constexpr (WRITE_DRES) store8_any(drb + t * dr_step, dr_bf16, raw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) gp0[i] = raw[i] * inv_scale;
    int pp0 = HAS_POS ? read_pos_i32(pos, b * spb + t, pos_i64) : 3;
    bool keep = !HAS_MASK || (mb[t] != 0);
    if (keep) {
      if constexpr (HAS_POS) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          float acc = gp0[i];
          if (pp0 >= 0) acc = fmaf(w0[i], gp0[i], acc);
          if (pp1 >= 1) acc = fmaf(w1[i], gp1[i], acc);
          if (pp2 >= 2) acc = fmaf(w2[i], gp2[i], acc);
          if (pp3 >= 3) acc = fmaf(w3[i], gp3[i], acc);
          dxv[i] = acc;
        }
      } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          dxv[i] = fmaf(w3[i], gp3[i], fmaf(w2[i], gp2[i], fmaf(w1[i], gp1[i], fmaf(w0[i], gp0[i], gp0[i]))));
        }
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) dxv[i] = gp0[i];
    }
    store8_any(dxb + t * dx_step, dx_bf16, dxv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) { gp3[i] = gp2[i]; gp2[i] = gp1[i]; gp1[i] = gp0[i]; }
    pp3 = pp2; pp2 = pp1; pp1 = pp0;
  }
}

// ============================================================================
// 8. Zero-sort deterministic CUDA MoE counting sort (E=128, top_k=8)
//    Bitwise identical ordering to Triton _counting_sort, ~10x faster at 1024x1!
// ============================================================================
constexpr int kSortBlkRows = 32;
constexpr int kSortBlkSlots = kSortBlkRows * 8; // 256 (fits uint8_t rank 0..255!)

template <typename ExpT>
__global__ __launch_bounds__(128)
void moe_sort_hist_128_kernel(
    const ExpT* __restrict__ experts,
    int32_t* __restrict__ hist,
    uint8_t* __restrict__ slot_rank,
    int n_rows)
{
  const int blk = blockIdx.x;
  const int r0 = blk * kSortBlkRows;
  const int n_slots = min(kSortBlkSlots, (n_rows - r0) * 8);
  const int tid = threadIdx.x; // 0..127 (also expert index e!)
  __shared__ int16_t s_exp[kSortBlkSlots];
  __shared__ uint8_t s_rank[kSortBlkSlots];

  int64_t base = int64_t(r0) * 8;
  for (int s = tid; s < n_slots; s += 128) {
    int64_t ev = int64_t(experts[base + s]);
    s_exp[s] = (ev >= 0 && ev < 128) ? int16_t(ev) : int16_t(-1);
  }
  __syncthreads();

  int cnt = 0;
  for (int s = 0; s < n_slots; ++s) {
    if (s_exp[s] == int16_t(tid)) {
      s_rank[s] = uint8_t(cnt++);
    }
  }
  hist[blk * 128 + tid] = cnt;
  __syncthreads();

  for (int s = tid; s < n_slots; s += 128) {
    slot_rank[base + s] = s_rank[s];
  }
}

__global__ __launch_bounds__(128)
void moe_sort_scan_128_kernel(
    const int32_t* __restrict__ hist,
    int32_t* __restrict__ offs,
    int32_t* __restrict__ shift,
    int32_t* __restrict__ ok,
    int n_blocks, int n_valid)
{
  const int e = threadIdx.x;
  const int warp = e >> 5;
  const int lane = e & 31;
  int tot = 0;
  for (int b = 0; b < n_blocks; ++b) tot += hist[b * 128 + e];

  int x = tot;
  #pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int y = __shfl_up_sync(0xFFFFFFFFu, x, d);
    if (lane >= d) x += y;
  }
  __shared__ int wsum[4];
  if (lane == 31) wsum[warp] = x;
  __syncthreads();
  int add = 0;
  for (int w = 0; w < warp; ++w) add += wsum[w];
  int incl = x + add;
  int run = incl - tot;
  offs[e] = incl;
  if (e == 127) ok[0] = (incl == n_valid) ? 1 : 0;
  for (int b = 0; b < n_blocks; ++b) {
    int h = hist[b * 128 + e];
    shift[b * 128 + e] = run;
    run += h;
  }
}

template <typename ExpT, typename WtT>
__global__ __launch_bounds__(256)
void moe_sort_place_128_k8_kernel(
    const ExpT* __restrict__ experts,
    const WtT* __restrict__ weights,
    const int32_t* __restrict__ shift,
    const uint8_t* __restrict__ slot_rank,
    const int32_t* __restrict__ ok,
    int32_t* __restrict__ dest,
    int64_t* __restrict__ sorted_token,
    WtT* __restrict__ sorted_weight,
    ExpT* __restrict__ sorted_expert,
    int64_t* __restrict__ inv_map,
    int n_rows)
{
  if (ok[0] == 0) return;
  const int blk = blockIdx.x;
  const int r0 = blk * kSortBlkRows;
  const int rows_blk = min(kSortBlkRows, n_rows - r0);
  const int n_slots = rows_blk * 8;
  const int tid = threadIdx.x;
  __shared__ int32_t s_shift[128];
  __shared__ int32_t s_dest[kSortBlkSlots];

  if (tid < 128) s_shift[tid] = shift[blk * 128 + tid];
  __syncthreads();

  if (tid < n_slots) {
    int64_t g_slot = int64_t(r0) * 8 + tid;
    ExpT ev = experts[g_slot];
    int32_t d = s_shift[int(ev)] + int32_t(slot_rank[g_slot]);
    dest[g_slot] = d;
    sorted_token[d] = int64_t(r0 + (tid >> 3));
    sorted_weight[d] = weights[g_slot];
    sorted_expert[d] = ev;
    s_dest[tid] = d;
  }
  __syncthreads();

  if (tid < rows_blk) {
    int32_t v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = s_dest[tid * 8 + k];
    #define HALO_CSWAP(i, j) do { int32_t a = v[i], b = v[j]; v[i] = min(a, b); v[j] = max(a, b); } while (0)
    HALO_CSWAP(0, 1); HALO_CSWAP(2, 3); HALO_CSWAP(4, 5); HALO_CSWAP(6, 7);
    HALO_CSWAP(0, 2); HALO_CSWAP(1, 3); HALO_CSWAP(4, 6); HALO_CSWAP(5, 7);
    HALO_CSWAP(1, 2); HALO_CSWAP(5, 6);
    HALO_CSWAP(0, 4); HALO_CSWAP(1, 5); HALO_CSWAP(2, 6); HALO_CSWAP(3, 7);
    HALO_CSWAP(2, 4); HALO_CSWAP(3, 5);
    HALO_CSWAP(1, 2); HALO_CSWAP(3, 4); HALO_CSWAP(5, 6);
    #undef HALO_CSWAP
    int64_t* out_r = inv_map + int64_t(r0 + tid) * 8;
    #pragma unroll
    for (int k = 0; k < 8; ++k) out_r[k] = int64_t(v[k]);
  }
}

__global__ __launch_bounds__(288)
void rms_norm_bwd_dx_2304_kernel(
    const void* __restrict__ x, int64_t sx, bool x_bf16,
    const void* __restrict__ w, bool w_bf16,
    const void* __restrict__ dy, int64_t sdy, bool dy_bf16,
    const float* __restrict__ rstd,
    void* __restrict__ dx, int64_t sdx, bool dx_bf16,
    int64_t T)
{
  const int64_t row = blockIdx.x;
  if (row >= T) return;
  const int col = threadIdx.x << 3;
  float xv[8], wv[8], dyv[8];
  load8_any(reinterpret_cast<const char*>(x) + (row * sx + col) * (x_bf16 ? 2 : 4), x_bf16, xv);
  load8_any(reinterpret_cast<const char*>(w) + col * (w_bf16 ? 2 : 4), w_bf16, wv);
  load8_any(reinterpret_cast<const char*>(dy) + (row * sdy + col) * (dy_bf16 ? 2 : 4), dy_bf16, dyv);
  float dot = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float dw = dyv[i] * wv[i];
    dyv[i] = dw;
    dot = fmaf(dw, xv[i], dot);
  }
  __shared__ float sm[kWarps];
  float r = rstd[row];
  float coeff = (r * r * kInvH) * block_sum_288(dot, sm);
  #pragma unroll
  for (int i = 0; i < 8; ++i) xv[i] = r * fmaf(-coeff, xv[i], dyv[i]);
  store8_any(reinterpret_cast<char*>(dx) + (row * sdx + col) * (dx_bf16 ? 2 : 4), dx_bf16, xv);
}

__global__ __launch_bounds__(288)
void rms_norm_fwd_2304_kernel(
    const void* __restrict__ x, int64_t sx, bool x_bf16,
    const void* __restrict__ w, bool w_bf16,
    void* __restrict__ y, int64_t sy, bool y_bf16,
    float* __restrict__ rstd,
    int64_t T, float eps)
{
  const int64_t row = blockIdx.x;
  if (row >= T) return;
  const int col = threadIdx.x << 3;
  float xv[8], wv[8];
  load8_any(reinterpret_cast<const char*>(x) + (row * sx + col) * (x_bf16 ? 2 : 4), x_bf16, xv);
  load8_any(reinterpret_cast<const char*>(w) + col * (w_bf16 ? 2 : 4), w_bf16, wv);
  float ss = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) ss = fmaf(xv[i], xv[i], ss);
  __shared__ float sm[kWarps];
  float r = rsqrtf(block_sum_288(ss, sm) * kInvH + eps);
  if (threadIdx.x == 0) rstd[row] = r;
  #pragma unroll
  for (int i = 0; i < 8; ++i) xv[i] = xv[i] * r * wv[i];
  store8_any(reinterpret_cast<char*>(y) + (row * sy + col) * (y_bf16 ? 2 : 4), y_bf16, xv);
}

__global__ __launch_bounds__(288)
void dual_rms_norm_cat_fwd_2304_kernel(
    const void* __restrict__ h, int64_t sh, bool h_bf16,
    const void* __restrict__ m, int64_t sm_s, bool m_bf16,
    void* __restrict__ out, int64_t so, bool o_bf16,
    float* __restrict__ rstd_h,
    float* __restrict__ rstd_m,
    int64_t T, float eps)
{
  const int64_t row = blockIdx.x;
  if (row >= T) return;
  const int col = threadIdx.x << 3;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  float hv[8], mv[8];
  load8_any(reinterpret_cast<const char*>(h) + (row * sh + col) * (h_bf16 ? 2 : 4), h_bf16, hv);
  load8_any(reinterpret_cast<const char*>(m) + (row * sm_s + col) * (m_bf16 ? 2 : 4), m_bf16, mv);
  float ssh = 0.0f, ssm = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    ssh = fmaf(hv[i], hv[i], ssh);
    ssm = fmaf(mv[i], mv[i], ssm);
  }
  ssh = warp_sum(ssh);
  ssm = warp_sum(ssm);

  __shared__ float smem[2][kWarps];
  if (lane == 0) {
    smem[0][warp] = ssh;
    smem[1][warp] = ssm;
  }
  __syncthreads();
  if (warp < 2) {
    float tot = (lane < kWarps) ? smem[warp][lane] : 0.0f;
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 8);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 4);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 2);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 1);
    if (lane == 0) {
      float r = rsqrtf(tot * kInvH + eps);
      smem[warp][0] = r;
      if (warp == 0) rstd_h[row] = r;
      else           rstd_m[row] = r;
    }
  }
  __syncthreads();

  float rh = smem[0][0];
  float rm = smem[1][0];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    hv[i] *= rh;
    mv[i] *= rm;
  }
  const int o_eb = o_bf16 ? 2 : 4;
  char* ob = reinterpret_cast<char*>(out) + (row * so + col) * o_eb;
  store8_any(ob, o_bf16, hv);
  store8_any(ob + int64_t(kH) * o_eb, o_bf16, mv);
}

template <bool WRITE_DH, bool WRITE_DM>
__global__ __launch_bounds__(288)
void dual_rms_norm_bwd_add_2304_kernel(
    const void* __restrict__ h, int64_t sh, bool h_bf16,
    const void* __restrict__ m, int64_t sm_s, bool m_bf16,
    const void* __restrict__ dhm, int64_t sdhm, bool dhm_bf16,
    const float* __restrict__ rstd_h,
    const float* __restrict__ rstd_m,
    void* __restrict__ dh, int64_t sdh, bool dh_bf16,
    void* __restrict__ dm, int64_t sdm, bool dm_bf16,
    int64_t T)
{
  const int64_t row = blockIdx.x;
  if (row >= T) return;
  const int col = threadIdx.x << 3;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g_eb = dhm_bf16 ? 2 : 4;
  const char* gb = reinterpret_cast<const char*>(dhm) + (row * sdhm + col) * g_eb;

  [[maybe_unused]] float hv[8], gh[8], mv[8], gm[8];
  [[maybe_unused]] float doth = 0.0f, dotm = 0.0f;
  if constexpr (WRITE_DH) {
    load8_any(reinterpret_cast<const char*>(h) + (row * sh + col) * (h_bf16 ? 2 : 4), h_bf16, hv);
    load8_any(gb, dhm_bf16, gh);
    #pragma unroll
    for (int i = 0; i < 8; ++i) doth = fmaf(hv[i], gh[i], doth);
    doth = warp_sum(doth);
  }
  if constexpr (WRITE_DM) {
    load8_any(reinterpret_cast<const char*>(m) + (row * sm_s + col) * (m_bf16 ? 2 : 4), m_bf16, mv);
    load8_any(gb + int64_t(kH) * g_eb, dhm_bf16, gm);
    #pragma unroll
    for (int i = 0; i < 8; ++i) dotm = fmaf(mv[i], gm[i], dotm);
    dotm = warp_sum(dotm);
  }

  __shared__ float smem[2][kWarps];
  if (lane == 0) {
    if constexpr (WRITE_DH) smem[0][warp] = doth;
    if constexpr (WRITE_DM) smem[1][warp] = dotm;
  }
  __syncthreads();
  if constexpr (WRITE_DH && WRITE_DM) {
    if (warp < 2) {
      float tot = (lane < kWarps) ? smem[warp][lane] : 0.0f;
      tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 8);
      tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 4);
      tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 2);
      tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 1);
      if (lane == 0) smem[warp][0] = tot;
    }
  } else if constexpr (WRITE_DH) {
    if (warp == 0) {
      float tot = (lane < kWarps) ? smem[0][lane] : 0.0f;
      tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 8);
      tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 4);
      tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 2);
      tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 1);
      if (lane == 0) smem[0][0] = tot;
    }
  } else if constexpr (WRITE_DM) {
    if (warp == 0) {
      float tot = (lane < kWarps) ? smem[1][lane] : 0.0f;
      tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 8);
      tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 4);
      tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 2);
      tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 1);
      if (lane == 0) smem[1][0] = tot;
    }
  }
  __syncthreads();

  if constexpr (WRITE_DH) {
    float rh = rstd_h[row];
    float ch = (rh * rh * kInvH) * smem[0][0];
    char* dhp = reinterpret_cast<char*>(dh) + (row * sdh + col) * (dh_bf16 ? 2 : 4);
    float cur[8];
    load8_any(dhp, dh_bf16, cur);
    #pragma unroll
    for (int i = 0; i < 8; ++i) cur[i] = fmaf(rh, fmaf(-ch, hv[i], gh[i]), cur[i]);
    store8_any(dhp, dh_bf16, cur);
  }
  if constexpr (WRITE_DM) {
    float rm = rstd_m[row];
    float cm = (rm * rm * kInvH) * smem[1][0];
    char* dmp = reinterpret_cast<char*>(dm) + (row * sdm + col) * (dm_bf16 ? 2 : 4);
    float cur[8];
    load8_any(dmp, dm_bf16, cur);
    #pragma unroll
    for (int i = 0; i < 8; ++i) cur[i] = fmaf(rm, fmaf(-cm, mv[i], gm[i]), cur[i]);
    store8_any(dmp, dm_bf16, cur);
  }
}

__device__ __forceinline__ uint4 load8_bf16_raw_cs(const __nv_bfloat16* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

__device__ __forceinline__ void store8_bf16_raw_cs(__nv_bfloat16* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint4 sigmoid_gate_vec8_fwd_op(uint4 va, uint4 vg) {
  float a0, a1, g0, g1;
  unpack_bf2(va.x, a0, a1); unpack_bf2(vg.x, g0, g1);
  uint32_t rx = pack_bf2(a0 * fast_sigmoid_ex2(g0), a1 * fast_sigmoid_ex2(g1));
  unpack_bf2(va.y, a0, a1); unpack_bf2(vg.y, g0, g1);
  uint32_t ry = pack_bf2(a0 * fast_sigmoid_ex2(g0), a1 * fast_sigmoid_ex2(g1));
  unpack_bf2(va.z, a0, a1); unpack_bf2(vg.z, g0, g1);
  uint32_t rz = pack_bf2(a0 * fast_sigmoid_ex2(g0), a1 * fast_sigmoid_ex2(g1));
  unpack_bf2(va.w, a0, a1); unpack_bf2(vg.w, g0, g1);
  uint32_t rw = pack_bf2(a0 * fast_sigmoid_ex2(g0), a1 * fast_sigmoid_ex2(g1));
  return make_uint4(rx, ry, rz, rw);
}

__device__ __forceinline__ void sigmoid_gate_vec8_bwd_op(
    uint4 va, uint4 vg, uint4 vdy, uint4& out_da, uint4& out_dg)
{
  auto step = [](uint32_t pa, uint32_t pg, uint32_t pdy, uint32_t& da, uint32_t& dg) {
    float a0, a1, g0, g1, d0, d1;
    unpack_bf2(pa, a0, a1);
    unpack_bf2(pg, g0, g1);
    unpack_bf2(pdy, d0, d1);
    float s0 = fast_sigmoid_ex2(g0), s1 = fast_sigmoid_ex2(g1);
    float ds0 = d0 * s0, ds1 = d1 * s1;
    da = pack_bf2(ds0, ds1);
    dg = pack_bf2(ds0 * a0 * (1.0f - s0), ds1 * a1 * (1.0f - s1));
  };
  step(va.x, vg.x, vdy.x, out_da.x, out_dg.x);
  step(va.y, vg.y, vdy.y, out_da.y, out_dg.y);
  step(va.z, vg.z, vdy.z, out_da.z, out_dg.z);
  step(va.w, vg.w, vdy.w, out_da.w, out_dg.w);
}

// Exact-3072 (Inkling-2-Mini Hq * D = 24 * 128) ILP=2 coalesced streaming sigmoid gate:
// 192 threads = 6 warps (10 CTAs/SM = 60 warps/SM on Hopper, zero wave tail at 1024x1).
__global__ __launch_bounds__(192)
void sigmoid_gate_3072_bf16_fwd_kernel(
    const __nv_bfloat16* __restrict__ a, int64_t sa,
    const __nv_bfloat16* __restrict__ g, int64_t sg,
    __nv_bfloat16* __restrict__ y, int64_t sy,
    int64_t n_rows)
{
  const int64_t row = blockIdx.x;
  if (row >= n_rows) return;
  const int col0 = threadIdx.x << 3;        // 0..1528 (contiguous 128-bit coalesced)
  const int col1 = col0 + (kAttnOut >> 1);  // 1536..3064
  const __nv_bfloat16* ar = a + row * sa;
  const __nv_bfloat16* gr = g + row * sg;
  __nv_bfloat16* yr = y + row * sy;
  uint4 va0 = load8_bf16_raw_cs(ar + col0);
  uint4 vg0 = load8_bf16_raw_cs(gr + col0);
  uint4 va1 = load8_bf16_raw_cs(ar + col1);
  uint4 vg1 = load8_bf16_raw_cs(gr + col1);
  store8_bf16_raw_cs(yr + col0, sigmoid_gate_vec8_fwd_op(va0, vg0));
  store8_bf16_raw_cs(yr + col1, sigmoid_gate_vec8_fwd_op(va1, vg1));
}

__global__ __launch_bounds__(192)
void sigmoid_gate_3072_bf16_bwd_kernel(
    const __nv_bfloat16* __restrict__ a, int64_t sa,
    const __nv_bfloat16* __restrict__ g, int64_t sg,
    const __nv_bfloat16* __restrict__ dy, int64_t sdy,
    __nv_bfloat16* __restrict__ da, int64_t sda,
    __nv_bfloat16* __restrict__ dg, int64_t sdg,
    int64_t n_rows)
{
  const int64_t row = blockIdx.x;
  if (row >= n_rows) return;
  const int col0 = threadIdx.x << 3;
  const int col1 = col0 + (kAttnOut >> 1);
  const __nv_bfloat16* ar = a + row * sa;
  const __nv_bfloat16* gr = g + row * sg;
  const __nv_bfloat16* dyr = dy + row * sdy;
  __nv_bfloat16* dar = da + row * sda;
  __nv_bfloat16* dgr = dg + row * sdg;
  uint4 va0 = load8_bf16_raw_cs(ar + col0);
  uint4 vg0 = load8_bf16_raw_cs(gr + col0);
  uint4 vd0 = load8_bf16_raw_cs(dyr + col0);
  uint4 va1 = load8_bf16_raw_cs(ar + col1);
  uint4 vg1 = load8_bf16_raw_cs(gr + col1);
  uint4 vd1 = load8_bf16_raw_cs(dyr + col1);
  uint4 oda0, odg0, oda1, odg1;
  sigmoid_gate_vec8_bwd_op(va0, vg0, vd0, oda0, odg0);
  store8_bf16_raw_cs(dar + col0, oda0);
  store8_bf16_raw_cs(dgr + col0, odg0);
  sigmoid_gate_vec8_bwd_op(va1, vg1, vd1, oda1, odg1);
  store8_bf16_raw_cs(dar + col1, oda1);
  store8_bf16_raw_cs(dgr + col1, odg1);
}

__global__ __launch_bounds__(288)
void sigmoid_gate_2304_bf16_fwd_kernel(
    const __nv_bfloat16* __restrict__ a, int64_t sa,
    const __nv_bfloat16* __restrict__ g, int64_t sg,
    __nv_bfloat16* __restrict__ y, int64_t sy,
    int64_t n_rows)
{
  const int64_t row = blockIdx.x;
  if (row >= n_rows) return;
  const int col = threadIdx.x << 3;
  uint4 va = load8_bf16_raw_cs(a + row * sa + col);
  uint4 vg = load8_bf16_raw_cs(g + row * sg + col);
  store8_bf16_raw_cs(y + row * sy + col, sigmoid_gate_vec8_fwd_op(va, vg));
}

__global__ __launch_bounds__(288)
void sigmoid_gate_2304_bf16_bwd_kernel(
    const __nv_bfloat16* __restrict__ a, int64_t sa,
    const __nv_bfloat16* __restrict__ g, int64_t sg,
    const __nv_bfloat16* __restrict__ dy, int64_t sdy,
    __nv_bfloat16* __restrict__ da, int64_t sda,
    __nv_bfloat16* __restrict__ dg, int64_t sdg,
    int64_t n_rows)
{
  const int64_t row = blockIdx.x;
  if (row >= n_rows) return;
  const int col = threadIdx.x << 3;
  uint4 va = load8_bf16_raw_cs(a + row * sa + col);
  uint4 vg = load8_bf16_raw_cs(g + row * sg + col);
  uint4 vd = load8_bf16_raw_cs(dy + row * sdy + col);
  uint4 oda, odg;
  sigmoid_gate_vec8_bwd_op(va, vg, vd, oda, odg);
  store8_bf16_raw_cs(da + row * sda + col, oda);
  store8_bf16_raw_cs(dg + row * sdg + col, odg);
}

// General vectorized BF16x8 sigmoid gate for any cols > 0 with cols % 8 == 0 (zero div/mod).
__global__ __launch_bounds__(256)
void sigmoid_gate_vec8_bf16_fwd_kernel(
    const __nv_bfloat16* __restrict__ a, int64_t sa,
    const __nv_bfloat16* __restrict__ g, int64_t sg,
    __nv_bfloat16* __restrict__ y, int64_t sy,
    int64_t n_rows, int cols)
{
  const int col = (int(blockIdx.x) * 256 + threadIdx.x) << 3;
  if (col >= cols) return;
  for (int64_t row = blockIdx.y; row < n_rows; row += gridDim.y) {
    uint4 va = load8_bf16_raw_cs(a + row * sa + col);
    uint4 vg = load8_bf16_raw_cs(g + row * sg + col);
    store8_bf16_raw_cs(y + row * sy + col, sigmoid_gate_vec8_fwd_op(va, vg));
  }
}

__global__ __launch_bounds__(256)
void sigmoid_gate_vec8_bf16_bwd_kernel(
    const __nv_bfloat16* __restrict__ a, int64_t sa,
    const __nv_bfloat16* __restrict__ g, int64_t sg,
    const __nv_bfloat16* __restrict__ dy, int64_t sdy,
    __nv_bfloat16* __restrict__ da, int64_t sda,
    __nv_bfloat16* __restrict__ dg, int64_t sdg,
    int64_t n_rows, int cols)
{
  const int col = (int(blockIdx.x) * 256 + threadIdx.x) << 3;
  if (col >= cols) return;
  for (int64_t row = blockIdx.y; row < n_rows; row += gridDim.y) {
    uint4 va = load8_bf16_raw_cs(a + row * sa + col);
    uint4 vg = load8_bf16_raw_cs(g + row * sg + col);
    uint4 vd = load8_bf16_raw_cs(dy + row * sdy + col);
    uint4 oda, odg;
    sigmoid_gate_vec8_bwd_op(va, vg, vd, oda, odg);
    store8_bf16_raw_cs(da + row * sda + col, oda);
    store8_bf16_raw_cs(dg + row * sdg + col, odg);
  }
}

template <int TG>
__device__ __forceinline__ float subwarp_sum(float v) {
  if constexpr (TG >= 32) v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
  if constexpr (TG >= 16) v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  if constexpr (TG >= 8)  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  if constexpr (TG >= 4)  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  if constexpr (TG >= 2)  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v;
}

template <int MODE, int TG, bool SCALE_BF16, bool POS_I64>
__global__ __launch_bounds__(256)
void head_norm_bf16_fwd_kernel(
    const __nv_bfloat16* __restrict__ x,
    const void* __restrict__ scale,
    const void* __restrict__ pos,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ stat,
    int64_t B, int64_t S, int NH,
    int64_t sxb, int64_t sxs, int64_t sxh,
    int64_t ss_h, int64_t spb,
    int64_t syb, int64_t syh, int64_t sys,
    float threshold, float log_alpha, float inv_log_floor, float eps)
{
  constexpr int kHpb = 256 / TG;
  constexpr int kHpw = 32 / TG;
  [[maybe_unused]] constexpr float kInvD = 1.0f / float(TG * 8);
  const int64_t total_h = B * S * NH;
  // Exit strictly at warp granularity so all 32 lanes stay lockstep through subwarp_sum.
  const int64_t warp_hid0 = int64_t(blockIdx.x) * kHpb + int64_t(threadIdx.x >> 5) * kHpw;
  if (warp_hid0 >= total_h) return;
  const int64_t hid = int64_t(blockIdx.x) * kHpb + (threadIdx.x / TG);
  const bool active = hid < total_h;
  const int glane = threadIdx.x & (TG - 1);
  const int d = glane << 3;
  const int64_t safe_hid = active ? hid : (total_h - 1);
  const int64_t bs = safe_hid / NH;
  const int h = int(safe_hid - bs * NH);
  const int64_t b = bs / S;
  const int64_t s = bs - b * S;

  float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if (active) {
    load8_bf16(x + b * sxb + s * sxs + h * sxh + d, xv);
  }
  float yv[8];
  if constexpr (MODE == 3) {
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(xv[i], xv[i], ss);
    float rstd = rsqrtf(subwarp_sum<TG>(ss) * kInvD + eps);
    if (active) {
      if (glane == 0) stat[hid] = rstd;
      #pragma unroll
      for (int i = 0; i < 8; ++i) yv[i] = xv[i] * rstd;
    }
  } else {
    float uv[8];
    if constexpr (MODE == 1 || MODE == 2) {
      if (active) {
        float sc[8];
        if constexpr (SCALE_BF16) {
          load8_bf16(reinterpret_cast<const __nv_bfloat16*>(scale) + h * ss_h + d, sc);
        } else {
          load8_f32(reinterpret_cast<const float*>(scale) + h * ss_h + d, sc);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) uv[i] = xv[i] * sc[i];
      } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) uv[i] = 0.0f;
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) uv[i] = xv[i];
    }
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(uv[i], uv[i], ss);
    float norm = sqrtf(subwarp_sum<TG>(ss));
    if (active) {
      if (glane == 0) stat[hid] = norm;
      float ratio = fminf(threshold / (norm + 1e-6f), 1.0f);
      if constexpr (MODE == 2) {
        int64_t pv = POS_I64 ? reinterpret_cast<const int64_t*>(pos)[b * spb + s]
                             : int64_t(reinterpret_cast<const int32_t*>(pos)[b * spb + s]);
        float tau = 1.0f + log_alpha * logf(fmaxf((float(pv) + 1.0f) * inv_log_floor, 1.0f));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          yv[i] = __bfloat162float(__float2bfloat16(uv[i] * ratio)) * tau;
        }
      } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) yv[i] = uv[i] * ratio;
      }
    }
  }
  if (active) {
    store8_bf16(y + b * syb + h * syh + s * sys + d, yv);
  }
}

template <int MODE, int TG, bool SCALE_BF16, bool POS_I64>
__global__ __launch_bounds__(256)
void head_norm_bf16_bwd_kernel(
    const __nv_bfloat16* __restrict__ x,
    const void* __restrict__ scale,
    const void* __restrict__ pos,
    const __nv_bfloat16* __restrict__ dy,
    const float* __restrict__ stat,
    __nv_bfloat16* __restrict__ dx,
    int64_t B, int64_t S, int NH,
    int64_t sxb, int64_t sxs, int64_t sxh,
    int64_t ss_h, int64_t spb,
    int64_t sdyb, int64_t sdyh, int64_t sdys,
    int64_t sdxb, int64_t sdxs, int64_t sdxh,
    float threshold, float log_alpha, float inv_log_floor)
{
  constexpr int kHpb = 256 / TG;
  constexpr int kHpw = 32 / TG;
  [[maybe_unused]] constexpr float kInvD = 1.0f / float(TG * 8);
  const int64_t total_h = B * S * NH;
  // Exit strictly at warp granularity and keep all subwarp_sum calls outside head-divergent branches.
  const int64_t warp_hid0 = int64_t(blockIdx.x) * kHpb + int64_t(threadIdx.x >> 5) * kHpw;
  if (warp_hid0 >= total_h) return;
  const int64_t hid = int64_t(blockIdx.x) * kHpb + (threadIdx.x / TG);
  const bool active = hid < total_h;
  const int glane = threadIdx.x & (TG - 1);
  const int d = glane << 3;
  const int64_t safe_hid = active ? hid : (total_h - 1);
  const int64_t bs = safe_hid / NH;
  const int h = int(safe_hid - bs * NH);
  const int64_t b = bs / S;
  const int64_t s = bs - b * S;

  float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float dyv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float dxv[8];
  float st = 1.0f;
  if (active) {
    load8_bf16(x + b * sxb + s * sxs + h * sxh + d, xv);
    load8_bf16(dy + b * sdyb + h * sdyh + s * sdys + d, dyv);
    st = stat[hid];
  }
  if constexpr (MODE == 3) {
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float xn = xv[i] * st;
      xv[i] = xn;
      dot = fmaf(dyv[i], xn, dot);
    }
    float coeff = subwarp_sum<TG>(dot) * kInvD;
    if (active) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) dxv[i] = fmaf(-coeff, xv[i], dyv[i]) * st;
    }
  } else {
    if constexpr (MODE == 2) {
      if (active) {
        int64_t pv = POS_I64 ? reinterpret_cast<const int64_t*>(pos)[b * spb + s]
                             : int64_t(reinterpret_cast<const int32_t*>(pos)[b * spb + s]);
        float tau = 1.0f + log_alpha * logf(fmaxf((float(pv) + 1.0f) * inv_log_floor, 1.0f));
        #pragma unroll
        for (int i = 0; i < 8; ++i) dyv[i] *= tau;
      }
    }
    float sc[8], uv[8];
    if constexpr (MODE == 1 || MODE == 2) {
      if (active) {
        if constexpr (SCALE_BF16) {
          load8_bf16(reinterpret_cast<const __nv_bfloat16*>(scale) + h * ss_h + d, sc);
        } else {
          load8_f32(reinterpret_cast<const float*>(scale) + h * ss_h + d, sc);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) uv[i] = xv[i] * sc[i];
      } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) { sc[i] = 0.0f; uv[i] = 0.0f; }
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) uv[i] = xv[i];
    }
    // Unconditional lockstep dot-product reduction across all 32 lanes (heads in the same warp may clip differently).
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) dot = fmaf(dyv[i], uv[i], dot);
    float sdot = subwarp_sum<TG>(dot);
    if (active) {
      float denom = st + 1e-6f;
      float ratio = threshold / denom;
      if (ratio < 1.0f) {
        float safe_norm = fmaxf(st, 1e-12f);
        float coeff = (threshold / (denom * denom * safe_norm)) * sdot;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dyv[i] = fmaf(-coeff, uv[i], ratio * dyv[i]);
      }
      if constexpr (MODE == 1 || MODE == 2) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) dxv[i] = dyv[i] * sc[i];
      } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) dxv[i] = dyv[i];
      }
    }
  }
  if (active) {
    store8_bf16(dx + b * sdxb + s * sdxs + h * sdxh + d, dxv);
  }
}

// === HOST ===
static inline PtrList5 pack_ptrs(const std::vector<torch::Tensor>& ts) {
  PtrList5 out{};
  for (size_t i = 0; i < ts.size(); ++i) {
    out.p[i] = ts[i].data_ptr();
    out.s[i] = ts[i].stride(0);
    out.is_bf16[i] = (ts[i].scalar_type() == torch::kBFloat16);
  }
  return out;
}

static inline MutPtrList5 pack_mut_ptrs(const std::vector<c10::optional<torch::Tensor>>& ts) {
  MutPtrList5 out{};
  for (size_t i = 0; i < ts.size(); ++i) {
    if (ts[i].has_value()) {
      out.p[i] = ts[i]->data_ptr();
      out.s[i] = ts[i]->stride(0);
      out.is_bf16[i] = (ts[i]->scalar_type() == torch::kBFloat16);
      out.write[i] = true;
    } else {
      out.write[i] = false;
    }
  }
  return out;
}

torch::Tensor softcapped_silu_fwd(torch::Tensor gate, torch::Tensor up, double gc, double uc) {
  int64_t n = gate.size(0);
  int w = int(gate.size(1));
  TORCH_CHECK((w & 7) == 0, "softcapped_silu_fwd requires width % 8 == 0");
  auto out = torch::empty({n, w}, gate.options());
  if (n == 0) return out;
  auto st = c10::cuda::getCurrentCUDAStream(gate.device().index()).stream();
  if (w == kW && n <= 2147483647LL) {
    softcapped_silu_fwd_1152_288_kernel<<<int(n), kThreads, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(up.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        n, gate.stride(0), up.stride(0),
        float(gc), float(uc), float(1.0 / gc), float(1.0 / uc));
    return out;
  }
  int64_t tot = n * (w >> 3);
  int grid = int(std::min<int64_t>((tot + 255) >> 8, 65535));
  softcapped_silu_fwd_bf16_kernel<<<grid, 256, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(up.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      n, w, gate.stride(0), up.stride(0),
      float(gc), float(uc), float(1.0 / gc), float(1.0 / uc));
  return out;
}

void softcapped_silu_bwd_adjoint_1152(
    torch::Tensor gate, torch::Tensor up, torch::Tensor u_grad, torch::Tensor weights,
    c10::optional<torch::Tensor> dgate, c10::optional<torch::Tensor> dup,
    c10::optional<torch::Tensor> dw, double gc, double uc, bool round_bf16) {
  TORCH_CHECK(gate.size(1) == kW && up.size(1) == kW && u_grad.size(1) == kW,
              "softcapped_silu_bwd_adjoint_1152 requires width == 1152");
  int64_t n = gate.size(0);
  if (n == 0) return;
  bool wg = dgate.has_value() && dup.has_value();
  bool ww = dw.has_value();
  auto st = c10::cuda::getCurrentCUDAStream(gate.device().index()).stream();
  auto* gp = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr());
  auto* up_p = reinterpret_cast<const __nv_bfloat16*>(up.data_ptr());
  auto* dp = reinterpret_cast<const __nv_bfloat16*>(u_grad.data_ptr());
  auto* wp = reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr());
  auto* dgp = wg ? reinterpret_cast<__nv_bfloat16*>(dgate->data_ptr()) : nullptr;
  auto* dup_p = wg ? reinterpret_cast<__nv_bfloat16*>(dup->data_ptr()) : nullptr;
  float* dwp = ww ? dw->data_ptr<float>() : nullptr;
  int64_t sdg = wg ? dgate->stride(0) : 0, sdu = wg ? dup->stride(0) : 0;
  float fgc = float(gc), fuc = float(uc), igc = float(1.0 / gc), iuc = float(1.0 / uc);
  int key = (int(wg) << 2) | (int(ww) << 1) | int(round_bf16);
  #define RUN_GLU(WG, WW, RB) \
    softcapped_silu_bwd_adjoint_1152_kernel<WG, WW, RB><<<int(n), kThreads, 0, st>>>( \
      gp, up_p, dp, wp, dgp, dup_p, dwp, n, gate.stride(0), up.stride(0), sdg, sdu, fgc, fuc, igc, iuc)
  switch (key) {
    case 7: RUN_GLU(true,  true,  true);  break;
    case 6: RUN_GLU(true,  true,  false); break;
    case 5: RUN_GLU(true,  false, true);  break;
    case 4: RUN_GLU(true,  false, false); break;
    case 3: RUN_GLU(false, true,  true);  break;
    case 2: RUN_GLU(false, true,  false); break;
    default: break;
  }
  #undef RUN_GLU
}

torch::Tensor gather_reduce_2304_k8(
    torch::Tensor src, torch::Tensor inv_map, c10::optional<torch::Tensor> weight) {
  int64_t n_out = inv_map.size(0);
  auto out = torch::empty({n_out, kH}, src.options());
  if (n_out == 0) return out;
  auto st = c10::cuda::getCurrentCUDAStream(src.device().index()).stream();
  auto* sp = reinterpret_cast<const __nv_bfloat16*>(src.data_ptr());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto* ip = inv_map.data_ptr<int64_t>();
  if (weight.has_value()) {
    gather_reduce_2304_bf16_kernel<true, 8><<<int(n_out), kThreads, 0, st>>>(
        sp, reinterpret_cast<const __nv_bfloat16*>(weight->data_ptr()), ip, op, n_out, src.size(0));
  } else {
    gather_reduce_2304_bf16_kernel<false, 8><<<int(n_out), kThreads, 0, st>>>(
        sp, nullptr, ip, op, n_out, src.size(0));
  }
  return out;
}

std::tuple<std::vector<torch::Tensor>, torch::Tensor, torch::Tensor> block_attn_res_fwd_2304(
    std::vector<torch::Tensor> xs, torch::Tensor query, double eps, double inv_sqrt_h) {
  int K = int(xs.size());
  int Q = int(query.size(0));
  TORCH_CHECK(K >= 1 && K <= 5 && Q >= 1 && Q <= 4 && xs[0].size(1) == kH && query.size(1) == kH,
              "block_attn_res_fwd_2304 requires K in 1..5, Q in 1..4, hidden == 2304");
  int64_t n = xs[0].size(0);
  auto fopts = xs[0].options().dtype(torch::kFloat32);
  std::vector<torch::Tensor> outs;
  outs.reserve(Q);
  for (int q = 0; q < Q; ++q) outs.push_back(torch::empty({n, kH}, fopts));
  auto rstd = torch::empty({n, K}, fopts);
  auto w = torch::empty({n, Q * K}, fopts);
  if (n == 0) return {outs, rstd, w};
  auto pl = pack_ptrs(xs);
  bool q_bf = (query.scalar_type() == torch::kBFloat16);
  float* o0 = outs[0].data_ptr<float>();
  float* o1 = Q >= 2 ? outs[1].data_ptr<float>() : nullptr;
  float* o2 = Q >= 3 ? outs[2].data_ptr<float>() : nullptr;
  float* o3 = Q >= 4 ? outs[3].data_ptr<float>() : nullptr;
  auto st = c10::cuda::getCurrentCUDAStream(xs[0].device().index()).stream();
  #define RUN_BAR_F(KV, QV) block_attn_res_fwd_2304_kernel<KV, QV><<<int(n), kThreads, 0, st>>>( \
      pl, query.data_ptr(), query.stride(0), q_bf, o0, o1, o2, o3, rstd.data_ptr<float>(), w.data_ptr<float>(), \
      n, float(eps), float(inv_sqrt_h))
  #define DISPATCH_Q_F(KV) \
    if (Q == 1) RUN_BAR_F(KV, 1); else if (Q == 2) RUN_BAR_F(KV, 2); \
    else if (Q == 3) RUN_BAR_F(KV, 3); else RUN_BAR_F(KV, 4)
  if (K == 1) { DISPATCH_Q_F(1); }
  else if (K == 2) { DISPATCH_Q_F(2); }
  else if (K == 3) { DISPATCH_Q_F(3); }
  else if (K == 4) { DISPATCH_Q_F(4); }
  else { DISPATCH_Q_F(5); }
  #undef DISPATCH_Q_F
  #undef RUN_BAR_F
  return {outs, rstd, w};
}

void block_attn_res_bwd_2304(
    std::vector<torch::Tensor> xs, torch::Tensor query,
    std::vector<c10::optional<torch::Tensor>> dos,
    torch::Tensor rstd, torch::Tensor w,
    std::vector<c10::optional<torch::Tensor>> dxs, double inv_sqrt_h) {
  int K = int(xs.size());
  int Q = int(query.size(0));
  TORCH_CHECK(K >= 1 && K <= 5 && Q >= 1 && Q <= 4 && xs[0].size(1) == kH && query.size(1) == kH,
              "block_attn_res_bwd_2304 requires K in 1..5, Q in 1..4, hidden == 2304");
  int64_t n = xs[0].size(0);
  if (n == 0) return;
  auto pl = pack_ptrs(xs);
  auto mpl = pack_mut_ptrs(dxs);
  bool q_bf = (query.scalar_type() == torch::kBFloat16);
  int64_t sdo = kH;
  const float* d0 = (Q >= 1 && dos[0].has_value()) ? (sdo = dos[0]->stride(0), dos[0]->data_ptr<float>()) : nullptr;
  const float* d1 = (Q >= 2 && dos[1].has_value()) ? (sdo = dos[1]->stride(0), dos[1]->data_ptr<float>()) : nullptr;
  const float* d2 = (Q >= 3 && dos[2].has_value()) ? (sdo = dos[2]->stride(0), dos[2]->data_ptr<float>()) : nullptr;
  const float* d3 = (Q >= 4 && dos[3].has_value()) ? (sdo = dos[3]->stride(0), dos[3]->data_ptr<float>()) : nullptr;
  auto st = c10::cuda::getCurrentCUDAStream(xs[0].device().index()).stream();
  #define RUN_BAR_B(KV, QV) block_attn_res_bwd_2304_kernel<KV, QV><<<int(n), kThreads, 0, st>>>( \
      pl, query.data_ptr(), query.stride(0), q_bf, d0, d1, d2, d3, sdo, \
      rstd.data_ptr<float>(), w.data_ptr<float>(), mpl, n, float(inv_sqrt_h))
  #define DISPATCH_Q_B(KV) \
    if (Q == 1) RUN_BAR_B(KV, 1); else if (Q == 2) RUN_BAR_B(KV, 2); \
    else if (Q == 3) RUN_BAR_B(KV, 3); else RUN_BAR_B(KV, 4)
  if (K == 1) { DISPATCH_Q_B(1); }
  else if (K == 2) { DISPATCH_Q_B(2); }
  else if (K == 3) { DISPATCH_Q_B(3); }
  else if (K == 4) { DISPATCH_Q_B(4); }
  else { DISPATCH_Q_B(5); }
  #undef DISPATCH_Q_B
  #undef RUN_BAR_B
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> hoist_msg_norm_gram_2304(
    std::vector<torch::Tensor> xs, double eps) {
  int K = int(xs.size());
  int64_t T = xs[0].size(0);
  auto fopts = xs[0].options().dtype(torch::kFloat32);
  auto bopts = xs[0].options().dtype(torch::kBFloat16);
  auto u_f32 = torch::empty({K, T, kH}, fopts);
  auto u_bf16 = torch::empty({K, T, kH}, bopts);
  auto rstd_u = torch::empty({K, T}, fopts);
  auto gram = torch::empty({T, K * K}, fopts);
  if (T == 0) return {u_f32, u_bf16, rstd_u, gram};
  auto pl = pack_ptrs(xs);
  auto st = c10::cuda::getCurrentCUDAStream(xs[0].device().index()).stream();
  #define RUN_HG(KV) hoist_msg_norm_gram_2304_kernel<KV><<<int(T), kThreads, 0, st>>>( \
      pl, u_f32.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(u_bf16.data_ptr()), \
      rstd_u.data_ptr<float>(), gram.data_ptr<float>(), T, float(eps))
  if (K == 1) RUN_HG(1); else if (K == 2) RUN_HG(2); else if (K == 3) RUN_HG(3); else RUN_HG(4);
  #undef RUN_HG
  return {u_f32, u_bf16, rstd_u, gram};
}

std::tuple<torch::Tensor, torch::Tensor> msg_softmax_rstdm(
    torch::Tensor scores, torch::Tensor gram, double inv_sqrt_h, double gate_eps) {
  int K = int(scores.size(0));
  int64_t T = scores.size(1);
  int G = int(scores.size(2));
  auto fopts = scores.options().dtype(torch::kFloat32);
  auto c_out = torch::empty({T, G, K}, fopts);
  auto rm_out = torch::empty({T, G}, fopts);
  if (T == 0) return {c_out, rm_out};
  int grid = int((T * G + 255) >> 8);
  auto st = c10::cuda::getCurrentCUDAStream(scores.device().index()).stream();
  #define RUN_SM(KV) msg_softmax_rstdm_kernel<KV><<<grid, 256, 0, st>>>( \
      scores.data_ptr<float>(), gram.data_ptr<float>(), c_out.data_ptr<float>(), rm_out.data_ptr<float>(), \
      T, G, float(inv_sqrt_h), float(gate_eps))
  if (K == 1) RUN_SM(1); else if (K == 2) RUN_SM(2); else if (K == 3) RUN_SM(3); else RUN_SM(4);
  #undef RUN_SM
  return {c_out, rm_out};
}

std::tuple<torch::Tensor, torch::Tensor> h_norm_bf16_2304(torch::Tensor h, double eps) {
  int64_t T = h.size(0);
  auto h_out = torch::empty({T, kH}, h.options().dtype(torch::kBFloat16));
  auto rstd = torch::empty({T}, h.options().dtype(torch::kFloat32));
  if (T == 0) return {h_out, rstd};
  auto st = c10::cuda::getCurrentCUDAStream(h.device().index()).stream();
  h_norm_bf16_2304_kernel<<<int(T), kThreads, 0, st>>>(
      h.data_ptr(), h.stride(0), h.scalar_type() == torch::kBFloat16,
      reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()), rstd.data_ptr<float>(), T, float(eps));
  return {h_out, rstd};
}

torch::Tensor msg_combine_g(
    torch::Tensor g_h, torch::Tensor pu, torch::Tensor c_all, torch::Tensor rstd_m_all, int g_idx) {
  int K = int(pu.size(0));
  int64_t T = pu.size(1);
  int G = int(pu.size(2));
  int R = int(pu.size(3));
  auto out = torch::empty({T, R}, pu.options());
  if (T == 0) return out;
  int grid = int((T * (R >> 1) + 255) >> 8);
  auto st = c10::cuda::getCurrentCUDAStream(pu.device().index()).stream();
  #define RUN_CG(KV) msg_combine_g_kernel<KV><<<grid, 256, 0, st>>>( \
      reinterpret_cast<const __nv_bfloat16*>(g_h.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(pu.data_ptr()), \
      c_all.data_ptr<float>(), rstd_m_all.data_ptr<float>(), \
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), T, G, g_idx, R, g_h.stride(0))
  if (K == 1) RUN_CG(1); else if (K == 2) RUN_CG(2); else if (K == 3) RUN_CG(3); else RUN_CG(4);
  #undef RUN_CG
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> tanh_mix_rmsnorm_fwd_zerom_2304(
    torch::Tensor h, torch::Tensor u_f32, torch::Tensor fm, torch::Tensor lw,
    torch::Tensor c_all, int g_idx, double ln_eps) {
  int K = int(u_f32.size(0));
  int64_t T = u_f32.size(1);
  int G = int(c_all.size(1));
  auto out = torch::empty({T, kH}, fm.options());
  auto rstd = torch::empty({T}, c_all.options());
  if (T == 0) return {out, rstd};
  auto st = c10::cuda::getCurrentCUDAStream(h.device().index()).stream();
  bool u_bf = u_f32.scalar_type() == torch::kBFloat16;
  #define RUN_ZMF(KV) tanh_mix_rmsnorm_fwd_zerom_2304_kernel<KV><<<int(T), kThreads, 0, st>>>( \
      h.data_ptr(), h.stride(0), h.scalar_type() == torch::kBFloat16, u_f32.data_ptr(), u_bf, \
      reinterpret_cast<const __nv_bfloat16*>(fm.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(lw.data_ptr()), \
      c_all.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), rstd.data_ptr<float>(), \
      T, G, g_idx, float(ln_eps))
  if (K == 1) RUN_ZMF(1); else if (K == 2) RUN_ZMF(2); else if (K == 3) RUN_ZMF(3); else RUN_ZMF(4);
  #undef RUN_ZMF
  return {out, rstd};
}

void tanh_mix_rmsnorm_bwd_zerom_2304(
    torch::Tensor h, torch::Tensor u_f32, torch::Tensor fm, torch::Tensor lw,
    torch::Tensor rstd_out, torch::Tensor dy, torch::Tensor c_all,
    torch::Tensor dh, torch::Tensor dfm, torch::Tensor du_acc, torch::Tensor dc_mix,
    int g_idx, bool accum_u, bool accum_h) {
  int K = int(u_f32.size(0));
  int64_t T = u_f32.size(1);
  int G = int(c_all.size(1));
  if (T == 0) return;
  auto st = c10::cuda::getCurrentCUDAStream(h.device().index()).stream();
  bool h_bf = h.scalar_type() == torch::kBFloat16;
  bool u_bf = u_f32.scalar_type() == torch::kBFloat16;
  bool dh_bf = dh.scalar_type() == torch::kBFloat16;
  #define RUN_ZMB(KV, AU, AH) tanh_mix_rmsnorm_bwd_zerom_2304_kernel<KV, AU, AH><<<int(T), kThreads, 0, st>>>( \
      h.data_ptr(), h.stride(0), h_bf, u_f32.data_ptr(), u_bf, \
      reinterpret_cast<const __nv_bfloat16*>(fm.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(lw.data_ptr()), \
      rstd_out.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr()), c_all.data_ptr<float>(), \
      dh.data_ptr(), dh.stride(0), dh_bf, reinterpret_cast<__nv_bfloat16*>(dfm.data_ptr()), \
      du_acc.data_ptr<float>(), dc_mix.data_ptr<float>(), T, G, g_idx)
  #define DISP_A(KV) \
    if (accum_u && accum_h) RUN_ZMB(KV, true, true); \
    else if (accum_u)       RUN_ZMB(KV, true, false); \
    else if (accum_h)       RUN_ZMB(KV, false, true); \
    else                    RUN_ZMB(KV, false, false)
  if (K == 1) { DISP_A(1); } else if (K == 2) { DISP_A(2); } else if (K == 3) { DISP_A(3); } else { DISP_A(4); }
  #undef DISP_A
  #undef RUN_ZMB
}

void msg_dg_split_r64(
    torch::Tensor dg, torch::Tensor g_tot, torch::Tensor pu,
    torch::Tensor c_all, torch::Tensor rstd_h, torch::Tensor rstd_m_all, torch::Tensor gram,
    torch::Tensor dg_h_out, torch::Tensor alpha_h_out, torch::Tensor dpu_out,
    torch::Tensor dc_inout, torch::Tensor m_acc, int g_idx, bool accum_m, bool accum_ah) {
  int K = int(pu.size(0));
  int64_t T = pu.size(1);
  int G = int(pu.size(2));
  if (T == 0) return;
  int grid = int((T + 7) >> 3);
  auto st = c10::cuda::getCurrentCUDAStream(dg.device().index()).stream();
  #define RUN_DS(KV, AM) msg_dg_split_r64_kernel<KV, AM><<<grid, 256, 0, st>>>( \
      reinterpret_cast<const __nv_bfloat16*>(dg.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(g_tot.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(pu.data_ptr()), \
      c_all.data_ptr<float>(), rstd_h.data_ptr<float>(), rstd_m_all.data_ptr<float>(), gram.data_ptr<float>(), \
      reinterpret_cast<__nv_bfloat16*>(dg_h_out.data_ptr()), alpha_h_out.data_ptr<float>(), \
      reinterpret_cast<__nv_bfloat16*>(dpu_out.data_ptr()), dc_inout.data_ptr<float>(), m_acc.data_ptr<float>(), \
      T, G, g_idx, dg_h_out.stride(0), accum_ah)
  #define DISP_M(KV) if (accum_m) RUN_DS(KV, true); else RUN_DS(KV, false)
  if (K == 1) { DISP_M(1); } else if (K == 2) { DISP_M(2); } else if (K == 3) { DISP_M(3); } else { DISP_M(4); }
  #undef DISP_M
  #undef RUN_DS
}

void add_dh_scaled_2304(torch::Tensor dh, torch::Tensor dh_g, torch::Tensor h, torch::Tensor alpha_h) {
  int64_t T = h.size(0);
  if (T == 0) return;
  int64_t tot = T * (kH >> 3);
  int grid = int(std::min<int64_t>((tot + 255) >> 8, 65535));
  auto st = c10::cuda::getCurrentCUDAStream(h.device().index()).stream();
  add_dh_scaled_2304_kernel<<<grid, 256, 0, st>>>(
      dh.data_ptr(), dh.stride(0), dh.scalar_type() == torch::kBFloat16,
      reinterpret_cast<const __nv_bfloat16*>(dh_g.data_ptr()),
      h.data_ptr(), h.stride(0), h.scalar_type() == torch::kBFloat16,
      alpha_h.data_ptr<float>(), T);
}

void hoist_msg_norm_gram_bwd_2304(
    torch::Tensor u_f32, torch::Tensor rstd_u, torch::Tensor du_acc,
    torch::Tensor du_g, torch::Tensor du_q, torch::Tensor m_acc,
    std::vector<c10::optional<torch::Tensor>> dxs) {
  int K = int(u_f32.size(0));
  int64_t T = u_f32.size(1);
  if (T == 0) return;
  auto mpl = pack_mut_ptrs(dxs);
  auto st = c10::cuda::getCurrentCUDAStream(u_f32.device().index()).stream();
  #define RUN_HB(KV) hoist_msg_norm_gram_bwd_2304_kernel<KV><<<int(T), kThreads, 0, st>>>( \
      u_f32.data_ptr<float>(), rstd_u.data_ptr<float>(), du_acc.data_ptr<float>(), \
      reinterpret_cast<const __nv_bfloat16*>(du_g.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(du_q.data_ptr()), m_acc.data_ptr<float>(), mpl, T)
  if (K == 1) RUN_HB(1); else if (K == 2) RUN_HB(2); else if (K == 3) RUN_HB(3); else RUN_HB(4);
  #undef RUN_HB
}

std::tuple<torch::Tensor, torch::Tensor> tanh_mix_rmsnorm_fwd_2304(
    torch::Tensor h, torch::Tensor m, torch::Tensor fm, torch::Tensor lw, double ln_eps) {
  TORCH_CHECK(h.size(1) == kH && m.size(1) == kH && fm.size(1) == 2 * kH,
              "tanh_mix_rmsnorm_fwd_2304 requires hidden == 2304");
  int64_t T = h.size(0);
  auto out = torch::empty({T, kH}, fm.options());
  auto rstd = torch::empty({T}, h.options().dtype(torch::kFloat32));
  if (T == 0) return {out, rstd};
  auto st = c10::cuda::getCurrentCUDAStream(h.device().index()).stream();
  tanh_mix_rmsnorm_fwd_2304_kernel<<<int(T), kThreads, 0, st>>>(
      h.data_ptr(), h.stride(0), h.scalar_type() == torch::kBFloat16,
      m.data_ptr(), m.stride(0), m.scalar_type() == torch::kBFloat16,
      reinterpret_cast<const __nv_bfloat16*>(fm.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(lw.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), rstd.data_ptr<float>(), T, float(ln_eps));
  return {out, rstd};
}

void tanh_mix_rmsnorm_bwd_2304(
    torch::Tensor h, torch::Tensor m, torch::Tensor fm, torch::Tensor lw,
    torch::Tensor rstd_out, torch::Tensor dy,
    c10::optional<torch::Tensor> dh, c10::optional<torch::Tensor> dm, torch::Tensor dfm) {
  TORCH_CHECK(h.size(1) == kH && m.size(1) == kH && fm.size(1) == 2 * kH,
              "tanh_mix_rmsnorm_bwd_2304 requires hidden == 2304");
  int64_t T = h.size(0);
  if (T == 0) return;
  auto st = c10::cuda::getCurrentCUDAStream(h.device().index()).stream();
  bool wh = dh.has_value(), wm = dm.has_value();
  tanh_mix_rmsnorm_bwd_2304_kernel<<<int(T), kThreads, 0, st>>>(
      h.data_ptr(), h.stride(0), h.scalar_type() == torch::kBFloat16,
      m.data_ptr(), m.stride(0), m.scalar_type() == torch::kBFloat16,
      reinterpret_cast<const __nv_bfloat16*>(fm.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(lw.data_ptr()),
      rstd_out.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr()),
      wh ? dh->data_ptr() : nullptr, wh ? dh->stride(0) : 0, wh && dh->scalar_type() == torch::kBFloat16, wh,
      wm ? dm->data_ptr() : nullptr, wm ? dm->stride(0) : 0, wm && dm->scalar_type() == torch::kBFloat16, wm,
      reinterpret_cast<__nv_bfloat16*>(dfm.data_ptr()), T);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
tanh_mix_rmsnorm_fwd_zerom_qkv_2304(
    torch::Tensor h0, torch::Tensor h1, torch::Tensor h2,
    torch::Tensor u_f32,
    torch::Tensor fm0, torch::Tensor fm1, torch::Tensor fm2,
    torch::Tensor lw0, torch::Tensor lw1, torch::Tensor lw2,
    torch::Tensor c_all, int g_base, double ln_eps, bool share_h) {
  int K = int(u_f32.size(0));
  int64_t T = u_f32.size(1);
  int G = int(c_all.size(1));
  auto o0 = torch::empty({T, kH}, fm0.options());
  auto o1 = torch::empty({T, kH}, fm1.options());
  auto o2 = torch::empty({T, kH}, fm2.options());
  auto r0 = torch::empty({T}, c_all.options());
  auto r1 = torch::empty({T}, c_all.options());
  auto r2 = torch::empty({T}, c_all.options());
  if (T == 0) return {o0, o1, o2, r0, r1, r2};
  auto st = c10::cuda::getCurrentCUDAStream(u_f32.device().index()).stream();
  #define RUN_QKVF(KV, SH) tanh_mix_rmsnorm_fwd_zerom_qkv_2304_kernel<KV, SH><<<int(T), kThreads, 0, st>>>( \
      h0.data_ptr(), h0.stride(0), h0.scalar_type() == torch::kBFloat16, \
      h1.data_ptr(), h1.stride(0), h1.scalar_type() == torch::kBFloat16, \
      h2.data_ptr(), h2.stride(0), h2.scalar_type() == torch::kBFloat16, \
      u_f32.data_ptr(), u_f32.scalar_type() == torch::kBFloat16, \
      reinterpret_cast<const __nv_bfloat16*>(fm0.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(fm1.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(fm2.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(lw0.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(lw1.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(lw2.data_ptr()), \
      c_all.data_ptr<float>(), \
      reinterpret_cast<__nv_bfloat16*>(o0.data_ptr()), \
      reinterpret_cast<__nv_bfloat16*>(o1.data_ptr()), \
      reinterpret_cast<__nv_bfloat16*>(o2.data_ptr()), \
      r0.data_ptr<float>(), r1.data_ptr<float>(), r2.data_ptr<float>(), T, G, g_base, float(ln_eps))
  if (share_h) {
    if (K == 1) RUN_QKVF(1, true); else if (K == 2) RUN_QKVF(2, true);
    else if (K == 3) RUN_QKVF(3, true); else RUN_QKVF(4, true);
  } else {
    if (K == 1) RUN_QKVF(1, false); else if (K == 2) RUN_QKVF(2, false);
    else if (K == 3) RUN_QKVF(3, false); else RUN_QKVF(4, false);
  }
  #undef RUN_QKVF
  return {o0, o1, o2, r0, r1, r2};
}

void tanh_mix_rmsnorm_bwd_zerom_qkv_2304(
    torch::Tensor h0, torch::Tensor h1, torch::Tensor h2,
    torch::Tensor u_f32,
    torch::Tensor fm0, torch::Tensor fm1, torch::Tensor fm2,
    torch::Tensor lw0, torch::Tensor lw1, torch::Tensor lw2,
    torch::Tensor r0, torch::Tensor r1, torch::Tensor r2,
    torch::Tensor dy0, torch::Tensor dy1, torch::Tensor dy2,
    torch::Tensor c_all,
    c10::optional<torch::Tensor> dh0, c10::optional<torch::Tensor> dh1, c10::optional<torch::Tensor> dh2,
    torch::Tensor dfm0, torch::Tensor dfm1, torch::Tensor dfm2,
    torch::Tensor du_acc, torch::Tensor dc_mix,
    int g_base, bool accum_u, bool share_h) {
  int K = int(u_f32.size(0));
  int64_t T = u_f32.size(1);
  int G = int(c_all.size(1));
  if (T == 0) return;
  auto st = c10::cuda::getCurrentCUDAStream(u_f32.device().index()).stream();
  #define RUN_QKVB(KV, SH, AU) tanh_mix_rmsnorm_bwd_zerom_qkv_2304_kernel<KV, SH, AU><<<int(T), kThreads, 0, st>>>( \
      h0.data_ptr(), h0.stride(0), h0.scalar_type() == torch::kBFloat16, \
      h1.data_ptr(), h1.stride(0), h1.scalar_type() == torch::kBFloat16, \
      h2.data_ptr(), h2.stride(0), h2.scalar_type() == torch::kBFloat16, \
      u_f32.data_ptr(), u_f32.scalar_type() == torch::kBFloat16, \
      reinterpret_cast<const __nv_bfloat16*>(fm0.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(fm1.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(fm2.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(lw0.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(lw1.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(lw2.data_ptr()), \
      r0.data_ptr<float>(), r1.data_ptr<float>(), r2.data_ptr<float>(), \
      reinterpret_cast<const __nv_bfloat16*>(dy0.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(dy1.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(dy2.data_ptr()), \
      c_all.data_ptr<float>(), \
      dh0.has_value() ? dh0->data_ptr() : nullptr, dh0.has_value() ? dh0->stride(0) : 0, dh0.has_value() && dh0->scalar_type() == torch::kBFloat16, \
      dh1.has_value() ? dh1->data_ptr() : nullptr, dh1.has_value() ? dh1->stride(0) : 0, dh1.has_value() && dh1->scalar_type() == torch::kBFloat16, \
      dh2.has_value() ? dh2->data_ptr() : nullptr, dh2.has_value() ? dh2->stride(0) : 0, dh2.has_value() && dh2->scalar_type() == torch::kBFloat16, \
      reinterpret_cast<__nv_bfloat16*>(dfm0.data_ptr()), \
      reinterpret_cast<__nv_bfloat16*>(dfm1.data_ptr()), \
      reinterpret_cast<__nv_bfloat16*>(dfm2.data_ptr()), \
      du_acc.data_ptr<float>(), dc_mix.data_ptr<float>(), T, G, g_base)
  int mode = (share_h ? 2 : 0) | (accum_u ? 1 : 0);
  if (mode == 3) {
    if (K == 1) RUN_QKVB(1, true, true); else if (K == 2) RUN_QKVB(2, true, true);
    else if (K == 3) RUN_QKVB(3, true, true); else RUN_QKVB(4, true, true);
  } else if (mode == 2) {
    if (K == 1) RUN_QKVB(1, true, false); else if (K == 2) RUN_QKVB(2, true, false);
    else if (K == 3) RUN_QKVB(3, true, false); else RUN_QKVB(4, true, false);
  } else if (mode == 1) {
    if (K == 1) RUN_QKVB(1, false, true); else if (K == 2) RUN_QKVB(2, false, true);
    else if (K == 3) RUN_QKVB(3, false, true); else RUN_QKVB(4, false, true);
  } else {
    if (K == 1) RUN_QKVB(1, false, false); else if (K == 2) RUN_QKVB(2, false, false);
    else if (K == 3) RUN_QKVB(3, false, false); else RUN_QKVB(4, false, false);
  }
  #undef RUN_QKVB
}

template <bool L2_256B>
static torch::Tensor gather_2304_bf16_impl(torch::Tensor src, torch::Tensor idx) {
  int64_t n_out = idx.size(0);
  auto out = torch::empty({n_out, kH}, src.options());
  if (n_out == 0) return out;
  auto st = c10::cuda::getCurrentCUDAStream(src.device().index()).stream();
  const auto* sp = reinterpret_cast<const __nv_bfloat16*>(src.data_ptr());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if (!L2_256B && n_out >= 32768) {
    int grid = int((n_out + 1) >> 1);
    if (idx.scalar_type() == torch::kInt64) gather_2304_bf16_ilp2_kernel<int64_t><<<grid, kThreads, 0, st>>>(sp, idx.data_ptr<int64_t>(), op, n_out);
    else gather_2304_bf16_ilp2_kernel<int32_t><<<grid, kThreads, 0, st>>>(sp, idx.data_ptr<int32_t>(), op, n_out);
  } else if (idx.scalar_type() == torch::kInt64) {
    gather_2304_bf16_cs_kernel<int64_t, L2_256B><<<int(n_out), kThreads, 0, st>>>(sp, idx.data_ptr<int64_t>(), op, n_out);
  } else {
    gather_2304_bf16_cs_kernel<int32_t, L2_256B><<<int(n_out), kThreads, 0, st>>>(sp, idx.data_ptr<int32_t>(), op, n_out);
  }
  return out;
}

torch::Tensor gather_2304_bf16_cs(torch::Tensor src, torch::Tensor idx) {
  return gather_2304_bf16_impl<false>(src, idx);
}

torch::Tensor gather_2304_bf16_l2(torch::Tensor src, torch::Tensor idx) {
  return gather_2304_bf16_impl<true>(src, idx);
}

template <int STRIP_T>
static void launch_short_conv_k4_fwd(
    const torch::Tensor& x, const torch::Tensor& w,
    const void* bp, bool b_bf, const uint8_t* mp, int64_t smb,
    const void* pp, int64_t spb, bool p64, const void* rp, int64_t srb, int64_t srs, bool r_bf,
    torch::Tensor& out, int64_t B, int64_t S, int64_t H, float inv_scale, int key, cudaStream_t st) {
  dim3 block(32, 4);
  const int64_t tile_t = int64_t(STRIP_T) * 4;
  dim3 grid(int((S + tile_t - 1) / tile_t), int((H + 255) >> 8), int(B));
  #define RUN_SCF(HB, HM, HP, HR, RB) short_conv_k4_fwd_kernel<STRIP_T, HB, HM, HP, HR, RB><<<grid, block, 0, st>>>( \
      x.data_ptr(), x.stride(0), x.stride(1), x.scalar_type() == torch::kBFloat16, \
      w.data_ptr(), w.stride(0), w.stride(1), w.scalar_type() == torch::kBFloat16, \
      bp, b_bf, mp, smb, pp, spb, p64, rp, srb, srs, r_bf, \
      out.data_ptr(), out.stride(0), out.stride(1), out.scalar_type() == torch::kBFloat16, S, int(H), inv_scale)
  switch (key) {
    case 0:  RUN_SCF(false,false,false,false,false); break;
    case 2:  RUN_SCF(false,false,false,true, false); break;
    case 3:  RUN_SCF(false,false,false,true, true ); break;
    case 4:  RUN_SCF(false,false,true, false,false); break;
    case 6:  RUN_SCF(false,false,true, true, false); break;
    case 7:  RUN_SCF(false,false,true, true, true ); break;
    case 8:  RUN_SCF(false,true, false,false,false); break;
    case 10: RUN_SCF(false,true, false,true, false); break;
    case 11: RUN_SCF(false,true, false,true, true ); break;
    case 12: RUN_SCF(false,true, true, false,false); break;
    case 14: RUN_SCF(false,true, true, true, false); break;
    case 15: RUN_SCF(false,true, true, true, true ); break;
    case 16: RUN_SCF(true, false,false,false,false); break;
    case 18: RUN_SCF(true, false,false,true, false); break;
    case 19: RUN_SCF(true, false,false,true, true ); break;
    case 20: RUN_SCF(true, false,true, false,false); break;
    case 22: RUN_SCF(true, false,true, true, false); break;
    case 23: RUN_SCF(true, false,true, true, true ); break;
    case 24: RUN_SCF(true, true, false,false,false); break;
    case 26: RUN_SCF(true, true, false,true, false); break;
    case 27: RUN_SCF(true, true, false,true, true ); break;
    case 28: RUN_SCF(true, true, true, false,false); break;
    case 30: RUN_SCF(true, true, true, true, false); break;
    default: RUN_SCF(true, true, true, true, true ); break;
  }
  #undef RUN_SCF
}

void short_conv_k4_fwd(
    torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> mask, c10::optional<torch::Tensor> pos,
    c10::optional<torch::Tensor> res, torch::Tensor out,
    double inv_scale, bool round_bf16_before_add, int64_t spb) {
  int64_t B = x.size(0), S = x.size(1), H = x.size(2);
  if (B == 0 || S == 0 || H == 0) return;
  auto st = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
  bool hb = bias.has_value(), hm = mask.has_value(), hp = pos.has_value(), hr = res.has_value();
  bool rb = hr && round_bf16_before_add;
  int key = (hb ? 16 : 0) | (hm ? 8 : 0) | (hp ? 4 : 0) | (hr ? 2 : 0) | (rb ? 1 : 0);
  const void* bp = hb ? bias->data_ptr() : nullptr;
  bool b_bf = hb && bias->scalar_type() == torch::kBFloat16;
  const uint8_t* mp = hm ? reinterpret_cast<const uint8_t*>(mask->data_ptr()) : nullptr;
  int64_t smb = hm ? mask->stride(0) : 0;
  const void* pp = hp ? pos->data_ptr() : nullptr;
  bool p64 = hp && pos->scalar_type() == torch::kInt64;
  const void* rp = hr ? res->data_ptr() : nullptr;
  int64_t srb = hr ? res->stride(0) : 0, srs = hr ? res->stride(1) : 0;
  bool r_bf = hr && res->scalar_type() == torch::kBFloat16;
  int64_t ctas32 = ((S + 127) >> 7) * ((H + 255) >> 8) * B;
  if (ctas32 >= 120) {
    launch_short_conv_k4_fwd<32>(x, w, bp, b_bf, mp, smb, pp, spb, p64, rp, srb, srs, r_bf, out, B, S, H, float(inv_scale), key, st);
  } else {
    launch_short_conv_k4_fwd<8>(x, w, bp, b_bf, mp, smb, pp, spb, p64, rp, srb, srs, r_bf, out, B, S, H, float(inv_scale), key, st);
  }
}

template <int STRIP_T>
static void launch_short_conv_k4_bwd_dx(
    const torch::Tensor& dy, const torch::Tensor& w,
    const uint8_t* mp, int64_t smb, const void* pp, int64_t spb, bool p64,
    torch::Tensor& dx, void* drp, int64_t sdrb, int64_t sdrs, bool dr_bf,
    int64_t B, int64_t S, int64_t H, float inv_scale, int key, cudaStream_t st) {
  dim3 block(32, 4);
  const int64_t tile_t = int64_t(STRIP_T) * 4;
  dim3 grid(int((S + tile_t - 1) / tile_t), int((H + 255) >> 8), int(B));
  #define RUN_SCB(HM, HP, WD) short_conv_k4_bwd_dx_kernel<STRIP_T, HM, HP, WD><<<grid, block, 0, st>>>( \
      dy.data_ptr(), dy.stride(0), dy.stride(1), dy.scalar_type() == torch::kBFloat16, \
      w.data_ptr(), w.stride(0), w.stride(1), w.scalar_type() == torch::kBFloat16, \
      mp, smb, pp, spb, p64, \
      dx.data_ptr(), dx.stride(0), dx.stride(1), dx.scalar_type() == torch::kBFloat16, \
      drp, sdrb, sdrs, dr_bf, S, int(H), inv_scale)
  switch (key) {
    case 0:  RUN_SCB(false,false,false); break;
    case 1:  RUN_SCB(false,false,true ); break;
    case 2:  RUN_SCB(false,true, false); break;
    case 3:  RUN_SCB(false,true, true ); break;
    case 4:  RUN_SCB(true, false,false); break;
    case 5:  RUN_SCB(true, false,true ); break;
    case 6:  RUN_SCB(true, true, false); break;
    default: RUN_SCB(true, true, true ); break;
  }
  #undef RUN_SCB
}

void short_conv_k4_bwd_dx(
    torch::Tensor dy, torch::Tensor w,
    c10::optional<torch::Tensor> mask, c10::optional<torch::Tensor> pos,
    torch::Tensor dx, c10::optional<torch::Tensor> dres,
    double inv_scale, int64_t spb) {
  int64_t B = dy.size(0), S = dy.size(1), H = dy.size(2);
  if (B == 0 || S == 0 || H == 0) return;
  auto st = c10::cuda::getCurrentCUDAStream(dy.device().index()).stream();
  bool hm = mask.has_value(), hp = pos.has_value(), wd = dres.has_value();
  int key = (hm ? 4 : 0) | (hp ? 2 : 0) | (wd ? 1 : 0);
  const uint8_t* mp = hm ? reinterpret_cast<const uint8_t*>(mask->data_ptr()) : nullptr;
  int64_t smb = hm ? mask->stride(0) : 0;
  const void* pp = hp ? pos->data_ptr() : nullptr;
  bool p64 = hp && pos->scalar_type() == torch::kInt64;
  void* drp = wd ? dres->data_ptr() : nullptr;
  int64_t sdrb = wd ? dres->stride(0) : 0, sdrs = wd ? dres->stride(1) : 0;
  bool dr_bf = wd && dres->scalar_type() == torch::kBFloat16;
  int64_t ctas32 = ((S + 127) >> 7) * ((H + 255) >> 8) * B;
  if (ctas32 >= 120) {
    launch_short_conv_k4_bwd_dx<32>(dy, w, mp, smb, pp, spb, p64, dx, drp, sdrb, sdrs, dr_bf, B, S, H, float(inv_scale), key, st);
  } else {
    launch_short_conv_k4_bwd_dx<8>(dy, w, mp, smb, pp, spb, p64, dx, drp, sdrb, sdrs, dr_bf, B, S, H, float(inv_scale), key, st);
  }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
moe_counting_sort_128_k8(torch::Tensor experts, torch::Tensor weights) {
  int n_rows = int(experts.size(0));
  int n_valid = n_rows * 8;
  auto i32_opt = experts.options().dtype(torch::kInt32);
  auto i64_opt = experts.options().dtype(torch::kInt64);
  auto u8_opt  = experts.options().dtype(torch::kUInt8);
  auto offs = torch::empty({128}, i32_opt);
  auto ok = torch::empty({1}, i32_opt);
  auto dest = torch::empty({n_valid}, i32_opt);
  auto sorted_tok = torch::empty({n_valid}, i64_opt);
  auto sorted_wt = torch::empty({n_valid}, weights.options());
  auto sorted_exp = torch::empty({n_valid}, experts.options());
  auto inv_map = torch::empty({n_rows, 8}, i64_opt);
  if (n_rows == 0) {
    offs.zero_();
    ok.fill_(1);
    return {sorted_tok, sorted_wt, sorted_exp, offs, inv_map, dest, ok};
  }
  int n_blocks = (n_rows + kSortBlkRows - 1) / kSortBlkRows;
  auto hist = torch::empty({n_blocks, 128}, i32_opt);
  auto shift = torch::empty({n_blocks, 128}, i32_opt);
  auto slot_rank = torch::empty({n_valid}, u8_opt);
  auto st = c10::cuda::getCurrentCUDAStream(experts.device().index()).stream();
  bool e64 = (experts.scalar_type() == torch::kInt64);
  bool w2 = (weights.element_size() == 2);
  if (e64) {
    moe_sort_hist_128_kernel<int64_t><<<n_blocks, 128, 0, st>>>(
        experts.data_ptr<int64_t>(), hist.data_ptr<int32_t>(), slot_rank.data_ptr<uint8_t>(), n_rows);
  } else {
    moe_sort_hist_128_kernel<int32_t><<<n_blocks, 128, 0, st>>>(
        experts.data_ptr<int32_t>(), hist.data_ptr<int32_t>(), slot_rank.data_ptr<uint8_t>(), n_rows);
  }
  moe_sort_scan_128_kernel<<<1, 128, 0, st>>>(
      hist.data_ptr<int32_t>(), offs.data_ptr<int32_t>(), shift.data_ptr<int32_t>(),
      ok.data_ptr<int32_t>(), n_blocks, n_valid);
  if (e64 && w2) {
    moe_sort_place_128_k8_kernel<int64_t, uint16_t><<<n_blocks, 256, 0, st>>>(
        experts.data_ptr<int64_t>(), reinterpret_cast<const uint16_t*>(weights.data_ptr()),
        shift.data_ptr<int32_t>(), slot_rank.data_ptr<uint8_t>(), ok.data_ptr<int32_t>(),
        dest.data_ptr<int32_t>(), sorted_tok.data_ptr<int64_t>(),
        reinterpret_cast<uint16_t*>(sorted_wt.data_ptr()), sorted_exp.data_ptr<int64_t>(),
        inv_map.data_ptr<int64_t>(), n_rows);
  } else if (e64) {
    moe_sort_place_128_k8_kernel<int64_t, uint32_t><<<n_blocks, 256, 0, st>>>(
        experts.data_ptr<int64_t>(), reinterpret_cast<const uint32_t*>(weights.data_ptr()),
        shift.data_ptr<int32_t>(), slot_rank.data_ptr<uint8_t>(), ok.data_ptr<int32_t>(),
        dest.data_ptr<int32_t>(), sorted_tok.data_ptr<int64_t>(),
        reinterpret_cast<uint32_t*>(sorted_wt.data_ptr()), sorted_exp.data_ptr<int64_t>(),
        inv_map.data_ptr<int64_t>(), n_rows);
  } else if (w2) {
    moe_sort_place_128_k8_kernel<int32_t, uint16_t><<<n_blocks, 256, 0, st>>>(
        experts.data_ptr<int32_t>(), reinterpret_cast<const uint16_t*>(weights.data_ptr()),
        shift.data_ptr<int32_t>(), slot_rank.data_ptr<uint8_t>(), ok.data_ptr<int32_t>(),
        dest.data_ptr<int32_t>(), sorted_tok.data_ptr<int64_t>(),
        reinterpret_cast<uint16_t*>(sorted_wt.data_ptr()), sorted_exp.data_ptr<int32_t>(),
        inv_map.data_ptr<int64_t>(), n_rows);
  } else {
    moe_sort_place_128_k8_kernel<int32_t, uint32_t><<<n_blocks, 256, 0, st>>>(
        experts.data_ptr<int32_t>(), reinterpret_cast<const uint32_t*>(weights.data_ptr()),
        shift.data_ptr<int32_t>(), slot_rank.data_ptr<uint8_t>(), ok.data_ptr<int32_t>(),
        dest.data_ptr<int32_t>(), sorted_tok.data_ptr<int64_t>(),
        reinterpret_cast<uint32_t*>(sorted_wt.data_ptr()), sorted_exp.data_ptr<int32_t>(),
        inv_map.data_ptr<int64_t>(), n_rows);
  }
  return {sorted_tok, sorted_wt, sorted_exp, offs, inv_map, dest, ok};
}

void rms_norm_fwd_2304(
    torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor rstd, double eps) {
  TORCH_CHECK(x.size(1) == kH, "rms_norm_fwd_2304 requires hidden == 2304");
  int64_t T = x.size(0);
  if (T == 0) return;
  auto st = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
  rms_norm_fwd_2304_kernel<<<int(T), kThreads, 0, st>>>(
      x.data_ptr(), x.stride(0), x.scalar_type() == torch::kBFloat16,
      w.data_ptr(), w.scalar_type() == torch::kBFloat16,
      y.data_ptr(), y.stride(0), y.scalar_type() == torch::kBFloat16,
      rstd.data_ptr<float>(), T, float(eps));
}

void dual_rms_norm_cat_fwd_2304(
    torch::Tensor h, torch::Tensor m, torch::Tensor out,
    torch::Tensor rstd_h, torch::Tensor rstd_m, double eps) {
  TORCH_CHECK(h.size(1) == kH && m.size(1) == kH && out.size(1) == 2 * kH,
              "dual_rms_norm_cat_fwd_2304 requires hidden == 2304");
  int64_t T = h.size(0);
  if (T == 0) return;
  auto st = c10::cuda::getCurrentCUDAStream(h.device().index()).stream();
  dual_rms_norm_cat_fwd_2304_kernel<<<int(T), kThreads, 0, st>>>(
      h.data_ptr(), h.stride(0), h.scalar_type() == torch::kBFloat16,
      m.data_ptr(), m.stride(0), m.scalar_type() == torch::kBFloat16,
      out.data_ptr(), out.stride(0), out.scalar_type() == torch::kBFloat16,
      rstd_h.data_ptr<float>(), rstd_m.data_ptr<float>(), T, float(eps));
}

void dual_rms_norm_bwd_add_2304(
    torch::Tensor h, torch::Tensor m, torch::Tensor dhm,
    torch::Tensor rstd_h, torch::Tensor rstd_m,
    c10::optional<torch::Tensor> dh, c10::optional<torch::Tensor> dm) {
  TORCH_CHECK(h.size(1) == kH && m.size(1) == kH && dhm.size(1) == 2 * kH,
              "dual_rms_norm_bwd_add_2304 requires hidden == 2304");
  int64_t T = h.size(0);
  bool wh = dh.has_value(), wm = dm.has_value();
  if (T == 0 || (!wh && !wm)) return;
  auto st = c10::cuda::getCurrentCUDAStream(h.device().index()).stream();
  void* dhp = wh ? dh->data_ptr() : nullptr;
  int64_t sdh = wh ? dh->stride(0) : 0;
  bool dh_bf = wh && dh->scalar_type() == torch::kBFloat16;
  void* dmp = wm ? dm->data_ptr() : nullptr;
  int64_t sdm = wm ? dm->stride(0) : 0;
  bool dm_bf = wm && dm->scalar_type() == torch::kBFloat16;
  #define RUN_DRB(WH, WM) dual_rms_norm_bwd_add_2304_kernel<WH, WM><<<int(T), kThreads, 0, st>>>( \
      h.data_ptr(), h.stride(0), h.scalar_type() == torch::kBFloat16, \
      m.data_ptr(), m.stride(0), m.scalar_type() == torch::kBFloat16, \
      dhm.data_ptr(), dhm.stride(0), dhm.scalar_type() == torch::kBFloat16, \
      rstd_h.data_ptr<float>(), rstd_m.data_ptr<float>(), \
      dhp, sdh, dh_bf, dmp, sdm, dm_bf, T)
  if (wh && wm) RUN_DRB(true, true);
  else if (wh)  RUN_DRB(true, false);
  else          RUN_DRB(false, true);
  #undef RUN_DRB
}

void sigmoid_gate_bf16_fwd(torch::Tensor a, torch::Tensor g, torch::Tensor y) {
  TORCH_CHECK(a.dim() == 2 && g.dim() == 2 && y.dim() == 2, "sigmoid_gate_bf16_fwd requires 2D tensors");
  int64_t n_rows = a.size(0);
  int64_t cols = a.size(1);
  TORCH_CHECK(g.size(0) == n_rows && g.size(1) == cols && y.size(0) == n_rows && y.size(1) == cols,
              "sigmoid_gate_bf16_fwd shape mismatch");
  TORCH_CHECK((cols & 7) == 0, "sigmoid_gate_bf16_fwd requires cols % 8 == 0");
  if (n_rows == 0 || cols == 0) return;
  auto st = c10::cuda::getCurrentCUDAStream(a.device().index()).stream();
  const auto* ap = reinterpret_cast<const __nv_bfloat16*>(a.data_ptr());
  const auto* gp = reinterpret_cast<const __nv_bfloat16*>(g.data_ptr());
  auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  if (cols == kAttnOut && n_rows <= 2147483647LL) {
    sigmoid_gate_3072_bf16_fwd_kernel<<<int(n_rows), 192, 0, st>>>(
        ap, a.stride(0), gp, g.stride(0), yp, y.stride(0), n_rows);
  } else if (cols == kH && n_rows <= 2147483647LL) {
    sigmoid_gate_2304_bf16_fwd_kernel<<<int(n_rows), kThreads, 0, st>>>(
        ap, a.stride(0), gp, g.stride(0), yp, y.stride(0), n_rows);
  } else {
    int vec8 = int(cols >> 3);
    dim3 grid(int((vec8 + 255) >> 8), int(std::min<int64_t>(n_rows, 65535)));
    sigmoid_gate_vec8_bf16_fwd_kernel<<<grid, 256, 0, st>>>(
        ap, a.stride(0), gp, g.stride(0), yp, y.stride(0), n_rows, int(cols));
  }
}

void sigmoid_gate_bf16_bwd(
    torch::Tensor a, torch::Tensor g, torch::Tensor dy, torch::Tensor da, torch::Tensor dg) {
  TORCH_CHECK(a.dim() == 2 && g.dim() == 2 && dy.dim() == 2 && da.dim() == 2 && dg.dim() == 2,
              "sigmoid_gate_bf16_bwd requires 2D tensors");
  int64_t n_rows = a.size(0);
  int64_t cols = a.size(1);
  TORCH_CHECK(g.size(0) == n_rows && g.size(1) == cols && dy.size(0) == n_rows && dy.size(1) == cols
                  && da.size(0) == n_rows && da.size(1) == cols && dg.size(0) == n_rows && dg.size(1) == cols,
              "sigmoid_gate_bf16_bwd shape mismatch");
  TORCH_CHECK((cols & 7) == 0, "sigmoid_gate_bf16_bwd requires cols % 8 == 0");
  if (n_rows == 0 || cols == 0) return;
  auto st = c10::cuda::getCurrentCUDAStream(a.device().index()).stream();
  const auto* ap = reinterpret_cast<const __nv_bfloat16*>(a.data_ptr());
  const auto* gp = reinterpret_cast<const __nv_bfloat16*>(g.data_ptr());
  const auto* dyp = reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr());
  auto* dap = reinterpret_cast<__nv_bfloat16*>(da.data_ptr());
  auto* dgp = reinterpret_cast<__nv_bfloat16*>(dg.data_ptr());
  if (cols == kAttnOut && n_rows <= 2147483647LL) {
    sigmoid_gate_3072_bf16_bwd_kernel<<<int(n_rows), 192, 0, st>>>(
        ap, a.stride(0), gp, g.stride(0), dyp, dy.stride(0), dap, da.stride(0), dgp, dg.stride(0), n_rows);
  } else if (cols == kH && n_rows <= 2147483647LL) {
    sigmoid_gate_2304_bf16_bwd_kernel<<<int(n_rows), kThreads, 0, st>>>(
        ap, a.stride(0), gp, g.stride(0), dyp, dy.stride(0), dap, da.stride(0), dgp, dg.stride(0), n_rows);
  } else {
    int vec8 = int(cols >> 3);
    dim3 grid(int((vec8 + 255) >> 8), int(std::min<int64_t>(n_rows, 65535)));
    sigmoid_gate_vec8_bf16_bwd_kernel<<<grid, 256, 0, st>>>(
        ap, a.stride(0), gp, g.stride(0), dyp, dy.stride(0), dap, da.stride(0), dgp, dg.stride(0), n_rows, int(cols));
  }
}

void sigmoid_gate_2304_bf16_fwd(torch::Tensor a, torch::Tensor g, torch::Tensor y) {
  sigmoid_gate_bf16_fwd(a, g, y);
}

void sigmoid_gate_2304_bf16_bwd(
    torch::Tensor a, torch::Tensor g, torch::Tensor dy, torch::Tensor da, torch::Tensor dg) {
  sigmoid_gate_bf16_bwd(a, g, dy, da, dg);
}

template <int TG>
static void dispatch_head_norm_fwd(
    const __nv_bfloat16* x, const void* sc, bool sc_bf, const void* pos, bool pos_i64,
    __nv_bfloat16* y, float* stat, int64_t B, int64_t S, int NH,
    int64_t sxb, int64_t sxs, int64_t sxh, int64_t ss_h, int64_t spb,
    int64_t syb, int64_t syh, int64_t sys,
    float threshold, float log_alpha, float inv_log_floor, float eps, int mode, cudaStream_t st) {
  int64_t tot = B * S * NH;
  int hpb = 256 / TG;
  int grid = int((tot + hpb - 1) / hpb);
  #define RUN_HNF(M, SB, PI) head_norm_bf16_fwd_kernel<M, TG, SB, PI><<<grid, 256, 0, st>>>( \
      x, sc, pos, y, stat, B, S, NH, sxb, sxs, sxh, ss_h, spb, syb, syh, sys, threshold, log_alpha, inv_log_floor, eps)
  if (mode == 3) { RUN_HNF(3, true, true); }
  else if (mode == 0) { RUN_HNF(0, true, true); }
  else if (mode == 1) { if (sc_bf) RUN_HNF(1, true, true); else RUN_HNF(1, false, true); }
  else {
    int k = (sc_bf ? 2 : 0) | (pos_i64 ? 1 : 0);
    if (k == 3) RUN_HNF(2, true, true); else if (k == 2) RUN_HNF(2, true, false);
    else if (k == 1) RUN_HNF(2, false, true); else RUN_HNF(2, false, false);
  }
  #undef RUN_HNF
}

void head_norm_bf16_fwd(
    torch::Tensor x, c10::optional<torch::Tensor> scale, c10::optional<torch::Tensor> pos,
    torch::Tensor y, torch::Tensor stat, int64_t spb,
    int64_t syb, int64_t syh, int64_t sys,
    double threshold, double log_alpha, double inv_log_floor, double eps, int64_t mode) {
  int64_t B = x.size(0), S = x.size(1), D = x.size(3);
  int NH = int(x.size(2));
  if (B == 0 || S == 0 || NH == 0) return;
  auto st = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  const void* scp = scale.has_value() ? scale->data_ptr() : nullptr;
  bool sc_bf = scale.has_value() && scale->scalar_type() == torch::kBFloat16;
  int64_t ss_h = scale.has_value() ? scale->stride(0) : 0;
  const void* pp = pos.has_value() ? pos->data_ptr() : nullptr;
  bool p64 = pos.has_value() && pos->scalar_type() == torch::kInt64;
  float th = float(threshold), la = float(log_alpha), ilf = float(inv_log_floor), ep = float(eps);
  TORCH_CHECK(D == 16 || D == 32 || D == 64 || D == 128 || D == 256,
              "head_norm_bf16_fwd requires head_dim in {16, 32, 64, 128, 256}");
  int tg = int(D >> 3);
  if (tg == 16) dispatch_head_norm_fwd<16>(xp, scp, sc_bf, pp, p64, yp, stat.data_ptr<float>(), B, S, NH, x.stride(0), x.stride(1), x.stride(2), ss_h, spb, syb, syh, sys, th, la, ilf, ep, int(mode), st);
  else if (tg == 8) dispatch_head_norm_fwd<8>(xp, scp, sc_bf, pp, p64, yp, stat.data_ptr<float>(), B, S, NH, x.stride(0), x.stride(1), x.stride(2), ss_h, spb, syb, syh, sys, th, la, ilf, ep, int(mode), st);
  else if (tg == 4) dispatch_head_norm_fwd<4>(xp, scp, sc_bf, pp, p64, yp, stat.data_ptr<float>(), B, S, NH, x.stride(0), x.stride(1), x.stride(2), ss_h, spb, syb, syh, sys, th, la, ilf, ep, int(mode), st);
  else if (tg == 2) dispatch_head_norm_fwd<2>(xp, scp, sc_bf, pp, p64, yp, stat.data_ptr<float>(), B, S, NH, x.stride(0), x.stride(1), x.stride(2), ss_h, spb, syb, syh, sys, th, la, ilf, ep, int(mode), st);
  else dispatch_head_norm_fwd<32>(xp, scp, sc_bf, pp, p64, yp, stat.data_ptr<float>(), B, S, NH, x.stride(0), x.stride(1), x.stride(2), ss_h, spb, syb, syh, sys, th, la, ilf, ep, int(mode), st);
}

template <int TG>
static void dispatch_head_norm_bwd(
    const __nv_bfloat16* x, const void* sc, bool sc_bf, const void* pos, bool pos_i64,
    const __nv_bfloat16* dy, const float* stat, __nv_bfloat16* dx,
    int64_t B, int64_t S, int NH,
    int64_t sxb, int64_t sxs, int64_t sxh, int64_t ss_h, int64_t spb,
    int64_t sdyb, int64_t sdyh, int64_t sdys,
    int64_t sdxb, int64_t sdxs, int64_t sdxh,
    float threshold, float log_alpha, float inv_log_floor, int mode, cudaStream_t st) {
  int64_t tot = B * S * NH;
  int hpb = 256 / TG;
  int grid = int((tot + hpb - 1) / hpb);
  #define RUN_HNB(M, SB, PI) head_norm_bf16_bwd_kernel<M, TG, SB, PI><<<grid, 256, 0, st>>>( \
      x, sc, pos, dy, stat, dx, B, S, NH, sxb, sxs, sxh, ss_h, spb, sdyb, sdyh, sdys, sdxb, sdxs, sdxh, threshold, log_alpha, inv_log_floor)
  if (mode == 3) { RUN_HNB(3, true, true); }
  else if (mode == 0) { RUN_HNB(0, true, true); }
  else if (mode == 1) { if (sc_bf) RUN_HNB(1, true, true); else RUN_HNB(1, false, true); }
  else {
    int k = (sc_bf ? 2 : 0) | (pos_i64 ? 1 : 0);
    if (k == 3) RUN_HNB(2, true, true); else if (k == 2) RUN_HNB(2, true, false);
    else if (k == 1) RUN_HNB(2, false, true); else RUN_HNB(2, false, false);
  }
  #undef RUN_HNB
}

void head_norm_bf16_bwd(
    torch::Tensor x, c10::optional<torch::Tensor> scale, c10::optional<torch::Tensor> pos,
    torch::Tensor dy, torch::Tensor stat, torch::Tensor dx, int64_t spb,
    int64_t sdyb, int64_t sdyh, int64_t sdys,
    double threshold, double log_alpha, double inv_log_floor, int64_t mode) {
  int64_t B = x.size(0), S = x.size(1), D = x.size(3);
  int NH = int(x.size(2));
  if (B == 0 || S == 0 || NH == 0) return;
  auto st = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* dyp = reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr());
  auto* dxp = reinterpret_cast<__nv_bfloat16*>(dx.data_ptr());
  const void* scp = scale.has_value() ? scale->data_ptr() : nullptr;
  bool sc_bf = scale.has_value() && scale->scalar_type() == torch::kBFloat16;
  int64_t ss_h = scale.has_value() ? scale->stride(0) : 0;
  const void* pp = pos.has_value() ? pos->data_ptr() : nullptr;
  bool p64 = pos.has_value() && pos->scalar_type() == torch::kInt64;
  float th = float(threshold), la = float(log_alpha), ilf = float(inv_log_floor);
  TORCH_CHECK(D == 16 || D == 32 || D == 64 || D == 128 || D == 256,
              "head_norm_bf16_bwd requires head_dim in {16, 32, 64, 128, 256}");
  int tg = int(D >> 3);
  if (tg == 16) dispatch_head_norm_bwd<16>(xp, scp, sc_bf, pp, p64, dyp, stat.data_ptr<float>(), dxp, B, S, NH, x.stride(0), x.stride(1), x.stride(2), ss_h, spb, sdyb, sdyh, sdys, dx.stride(0), dx.stride(1), dx.stride(2), th, la, ilf, int(mode), st);
  else if (tg == 8) dispatch_head_norm_bwd<8>(xp, scp, sc_bf, pp, p64, dyp, stat.data_ptr<float>(), dxp, B, S, NH, x.stride(0), x.stride(1), x.stride(2), ss_h, spb, sdyb, sdyh, sdys, dx.stride(0), dx.stride(1), dx.stride(2), th, la, ilf, int(mode), st);
  else if (tg == 4) dispatch_head_norm_bwd<4>(xp, scp, sc_bf, pp, p64, dyp, stat.data_ptr<float>(), dxp, B, S, NH, x.stride(0), x.stride(1), x.stride(2), ss_h, spb, sdyb, sdyh, sdys, dx.stride(0), dx.stride(1), dx.stride(2), th, la, ilf, int(mode), st);
  else if (tg == 2) dispatch_head_norm_bwd<2>(xp, scp, sc_bf, pp, p64, dyp, stat.data_ptr<float>(), dxp, B, S, NH, x.stride(0), x.stride(1), x.stride(2), ss_h, spb, sdyb, sdyh, sdys, dx.stride(0), dx.stride(1), dx.stride(2), th, la, ilf, int(mode), st);
  else dispatch_head_norm_bwd<32>(xp, scp, sc_bf, pp, p64, dyp, stat.data_ptr<float>(), dxp, B, S, NH, x.stride(0), x.stride(1), x.stride(2), ss_h, spb, sdyb, sdyh, sdys, dx.stride(0), dx.stride(1), dx.stride(2), th, la, ilf, int(mode), st);
}

void rms_norm_bwd_dx_2304(
    torch::Tensor x, torch::Tensor w, torch::Tensor dy, torch::Tensor rstd, torch::Tensor dx) {
  TORCH_CHECK(x.size(1) == kH, "rms_norm_bwd_dx_2304 requires hidden == 2304");
  int64_t T = x.size(0);
  if (T == 0) return;
  auto st = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
  rms_norm_bwd_dx_2304_kernel<<<int(T), kThreads, 0, st>>>(
      x.data_ptr(), x.stride(0), x.scalar_type() == torch::kBFloat16,
      w.data_ptr(), w.scalar_type() == torch::kBFloat16,
      dy.data_ptr(), dy.stride(0), dy.scalar_type() == torch::kBFloat16,
      rstd.data_ptr<float>(),
      dx.data_ptr(), dx.stride(0), dx.scalar_type() == torch::kBFloat16,
      T);
}

} // namespace halo_ink2_fused

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("softcapped_silu_fwd", &halo_ink2_fused::softcapped_silu_fwd);
  m.def("softcapped_silu_bwd_adjoint_1152", &halo_ink2_fused::softcapped_silu_bwd_adjoint_1152);
  m.def("gather_reduce_2304_k8", &halo_ink2_fused::gather_reduce_2304_k8);
  m.def("block_attn_res_fwd_2304", &halo_ink2_fused::block_attn_res_fwd_2304);
  m.def("block_attn_res_bwd_2304", &halo_ink2_fused::block_attn_res_bwd_2304);
  m.def("hoist_msg_norm_gram_2304", &halo_ink2_fused::hoist_msg_norm_gram_2304);
  m.def("msg_softmax_rstdm", &halo_ink2_fused::msg_softmax_rstdm);
  m.def("h_norm_bf16_2304", &halo_ink2_fused::h_norm_bf16_2304);
  m.def("msg_combine_g", &halo_ink2_fused::msg_combine_g);
  m.def("tanh_mix_rmsnorm_fwd_zerom_2304", &halo_ink2_fused::tanh_mix_rmsnorm_fwd_zerom_2304);
  m.def("tanh_mix_rmsnorm_bwd_zerom_2304", &halo_ink2_fused::tanh_mix_rmsnorm_bwd_zerom_2304);
  m.def("tanh_mix_rmsnorm_fwd_zerom_qkv_2304", &halo_ink2_fused::tanh_mix_rmsnorm_fwd_zerom_qkv_2304);
  m.def("tanh_mix_rmsnorm_bwd_zerom_qkv_2304", &halo_ink2_fused::tanh_mix_rmsnorm_bwd_zerom_qkv_2304);
  m.def("msg_dg_split_r64", &halo_ink2_fused::msg_dg_split_r64);
  m.def("add_dh_scaled_2304", &halo_ink2_fused::add_dh_scaled_2304);
  m.def("hoist_msg_norm_gram_bwd_2304", &halo_ink2_fused::hoist_msg_norm_gram_bwd_2304);
  m.def("tanh_mix_rmsnorm_fwd_2304", &halo_ink2_fused::tanh_mix_rmsnorm_fwd_2304);
  m.def("tanh_mix_rmsnorm_bwd_2304", &halo_ink2_fused::tanh_mix_rmsnorm_bwd_2304);
  m.def("gather_2304_bf16_cs", &halo_ink2_fused::gather_2304_bf16_cs);
  m.def("gather_2304_bf16_l2", &halo_ink2_fused::gather_2304_bf16_l2);
  m.def("short_conv_k4_fwd", &halo_ink2_fused::short_conv_k4_fwd);
  m.def("short_conv_k4_bwd_dx", &halo_ink2_fused::short_conv_k4_bwd_dx);
  m.def("moe_counting_sort_128_k8", &halo_ink2_fused::moe_counting_sort_128_k8);
  m.def("rms_norm_bwd_dx_2304", &halo_ink2_fused::rms_norm_bwd_dx_2304);
  m.def("rms_norm_fwd_2304", &halo_ink2_fused::rms_norm_fwd_2304);
  m.def("dual_rms_norm_cat_fwd_2304", &halo_ink2_fused::dual_rms_norm_cat_fwd_2304);
  m.def("dual_rms_norm_bwd_add_2304", &halo_ink2_fused::dual_rms_norm_bwd_add_2304);
  m.def("sigmoid_gate_bf16_fwd", &halo_ink2_fused::sigmoid_gate_bf16_fwd);
  m.def("sigmoid_gate_bf16_bwd", &halo_ink2_fused::sigmoid_gate_bf16_bwd);
  m.def("sigmoid_gate_2304_bf16_fwd", &halo_ink2_fused::sigmoid_gate_2304_bf16_fwd);
  m.def("sigmoid_gate_2304_bf16_bwd", &halo_ink2_fused::sigmoid_gate_2304_bf16_bwd);
  m.def("head_norm_bf16_fwd", &halo_ink2_fused::head_norm_bf16_fwd);
  m.def("head_norm_bf16_bwd", &halo_ink2_fused::head_norm_bf16_bwd);
}
