"""Strict-IEEE CUDA C++ fused forward/backward kernels for Gemma 4 RMSNorms, QKV Norm+RoPE, router, and softmax."""

from __future__ import annotations

import functools
import importlib
import logging
import os
import shutil
from typing import Any

import torch

logger = logging.getLogger(__name__)

_CPP_SRC = r"""
#include <torch/extension.h>
void post_attn_pre_ffn_exact(
    torch::Tensor attn_out, torch::Tensor residual,
    torch::Tensor w_pa, torch::Tensor w_mlp, torch::Tensor w_moe, torch::Tensor w_router,
    torch::Tensor res_mid, torch::Tensor h_mlp, torch::Tensor h_moe, torch::Tensor h_router,
    double eps, double root_size);
void post_ffn_res_scale_exact(
    torch::Tensor mlp_out, torch::Tensor moe_out, torch::Tensor res_mid,
    torch::Tensor w1, torch::Tensor w2, torch::Tensor w_post, torch::Tensor layer_scalar,
    torch::Tensor ffn_sum_out, torch::Tensor out, double eps);
void post_ffn_res_scale_add_exact(
    torch::Tensor mlp_out, torch::Tensor moe_local, torch::Tensor moe_peer, torch::Tensor res_mid,
    torch::Tensor w1, torch::Tensor w2, torch::Tensor w_post, torch::Tensor layer_scalar,
    torch::Tensor moe_out, torch::Tensor ffn_sum_out, torch::Tensor out, double eps);
void router_warp_top8_exact(
    torch::Tensor logits, torch::Tensor per_expert_scale,
    torch::Tensor probs_out, torch::Tensor topk_idx, torch::Tensor topk_p,
    torch::Tensor topk_weights, torch::Tensor inv_sum);
void router_softmax_exact(
    torch::Tensor logits, torch::Tensor probs_out);
void router_post_topk_exact(
    torch::Tensor topk_p, torch::Tensor topk_idx, torch::Tensor per_expert_scale,
    torch::Tensor topk_weights, torch::Tensor inv_sum);
void router_topk_renorm_scale_bwd_exact(
    torch::Tensor probs, torch::Tensor scale, torch::Tensor topk_idx,
    torch::Tensor topk_p, torch::Tensor inv_sum, torch::Tensor gw,
    torch::Tensor d_scores, torch::Tensor d_scale, torch::Tensor partial_dsc);
void causal_softmax_fwd_exact(
    torch::Tensor scores, torch::Tensor probs_bf16, torch::Tensor probs_fp32,
    int q_len, int kv_len, double scale, bool apply_scale, bool save_fp32);
void causal_softmax_bwd_exact(
    torch::Tensor dp, torch::Tensor probs_fp32, torch::Tensor ds,
    int q_len, int kv_len, double scale, bool apply_scale);
void causal_softmax_bwd_bf16_exact(
    torch::Tensor dp, torch::Tensor probs_bf16, torch::Tensor ds,
    int q_len, int kv_len, double scale, bool apply_scale);
void causal_softmax_chunk_fwd_exact(
    torch::Tensor scores, torch::Tensor probs_bf16,
    int q_chunk, int q_offset, int kv_len, int group, double scale, bool apply_scale, bool use_warp);
void causal_softmax_chunk_fwd_fp32_exact(
    torch::Tensor scores, torch::Tensor probs_bf16, torch::Tensor probs_fp32,
    int q_chunk, int q_offset, int kv_len, int group, double scale, bool apply_scale, bool use_warp);
void causal_softmax_chunk_bwd_bf16_exact(
    torch::Tensor dp, torch::Tensor probs_bf16, torch::Tensor ds,
    int q_chunk, int q_offset, int kv_len, int group, double scale, bool apply_scale);
void causal_softmax_chunk_bwd_fp32_exact(
    torch::Tensor dp, torch::Tensor probs_fp32, torch::Tensor ds,
    int q_chunk, int q_offset, int kv_len, int group, double scale, bool apply_scale);
void expand_kv_gqa2_cuda(
    torch::Tensor k, torch::Tensor v, torch::Tensor ke, torch::Tensor ve);
void reduce_dkv_gqa2_cuda(
    torch::Tensor dke, torch::Tensor dve, torch::Tensor dk, torch::Tensor dv);
void post_attn_pre_ffn_bwd_exact(
    torch::Tensor attn_out, torch::Tensor res_mid,
    torch::Tensor w_pa, torch::Tensor w_mlp, torch::Tensor w_moe, torch::Tensor w_router,
    torch::Tensor grm, torch::Tensor gm, torch::Tensor ge, torch::Tensor gr,
    torch::Tensor da, torch::Tensor dr,
    torch::Tensor dw_pa, torch::Tensor dw_mlp, torch::Tensor dw_moe, torch::Tensor dw_router,
    torch::Tensor partial_dw, double eps, double root_size);
void post_ffn_res_scale_bwd_exact(
    torch::Tensor x1, torch::Tensor x2, torch::Tensor ffn_sum, torch::Tensor res_mid,
    torch::Tensor w1, torch::Tensor w2, torch::Tensor w_post, torch::Tensor layer_scalar,
    torch::Tensor dy,
    torch::Tensor dx1, torch::Tensor dx2, torch::Tensor dres,
    torch::Tensor dw1, torch::Tensor dw2, torch::Tensor dw_post, torch::Tensor d_scalar,
    torch::Tensor partial_dw, torch::Tensor partial_ds, double eps);
void rmsnorm_bwd_2816_exact(
    torch::Tensor x, torch::Tensor w, torch::Tensor dy,
    torch::Tensor dx, torch::Tensor dw, torch::Tensor partial_dw,
    double eps, bool need_dw);
void qkv_norm_rope_fwd_exact(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor qw, torch::Tensor kw, torch::Tensor cos, torch::Tensor sin,
    torch::Tensor qo, torch::Tensor ko, torch::Tensor vo,
    int64_t sq_b, int64_t sq_s, int64_t sq_h,
    int64_t sk_b, int64_t sk_s, int64_t sk_h,
    int64_t sv_b, int64_t sv_s, int64_t sv_h,
    int64_t sc_b, int64_t sc_s, int64_t ss_b, int64_t ss_s,
    int B, int S, int H_Q, int H_KV, int D,
    double eps, bool out_bshd, bool k_eq_v);
void qkv_norm_rope_bwd_exact(
    torch::Tensor gq, torch::Tensor gk, torch::Tensor gv,
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor qw, torch::Tensor kw, torch::Tensor cos, torch::Tensor sin,
    torch::Tensor dq, torch::Tensor dk, torch::Tensor dv,
    torch::Tensor dqw, torch::Tensor dkw,
    torch::Tensor pdqw, torch::Tensor pdkw,
    int64_t sgq_b, int64_t sgq_s, int64_t sgq_h,
    int64_t sgk_b, int64_t sgk_s, int64_t sgk_h,
    int64_t sgv_b, int64_t sgv_s, int64_t sgv_h,
    int64_t sq_b, int64_t sq_s, int64_t sq_h,
    int64_t sk_b, int64_t sk_s, int64_t sk_h,
    int64_t sv_b, int64_t sv_s, int64_t sv_h,
    int64_t sc_b, int64_t sc_s, int64_t ss_b, int64_t ss_s,
    int B, int S, int H_Q, int H_KV, int D,
    double eps, bool k_eq_v, bool need_dw);
void fast_sum_f32_zero_memset(
    torch::Tensor x, torch::Tensor scratch, torch::Tensor out);
void softcap_ce_inplace_bf16_exact(
    torch::Tensor logits, torch::Tensor targets, torch::Tensor loss_out,
    torch::Tensor correct_out, torch::Tensor inv_denom_t,
    double logit_scale, double softcap, double inv_softcap, double inv_denom_scalar,
    bool has_scale, bool has_softcap, bool has_inv_denom_ptr);
void gather_rows_bounded_2816_cuda(
    torch::Tensor src, torch::Tensor idx, torch::Tensor n_valid_ptr, torch::Tensor out);
void gather_rows_bounded_split_2816_cuda(
    torch::Tensor src0, torch::Tensor src1, torch::Tensor idx, torch::Tensor n_valid_ptr, torch::Tensor out);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cmath>

namespace cg = cooperative_groups;

namespace {

template<bool USE_CS>
__device__ __forceinline__ float4 ld_f4(const float4* p) {
    if constexpr (USE_CS) {
        return __ldcs(p);
    } else {
        return *p;
    }
}

template<bool USE_CS>
__device__ __forceinline__ void st_f4(float4* p, float4 v) {
    if constexpr (USE_CS) {
        __stcs(p, v);
    } else {
        *p = v;
    }
}

template<bool USE_CS>
__device__ __forceinline__ uint2 ld_u2(const uint2* p) {
    if constexpr (USE_CS) {
        return __ldcs(p);
    } else {
        return *p;
    }
}

template<bool USE_CS>
__device__ __forceinline__ void st_u2(uint2* p, uint2 v) {
    if constexpr (USE_CS) {
        __stcs(p, v);
    } else {
        *p = v;
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float warp_sum_rn(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

__device__ __forceinline__ float warp_sum_down(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_down(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    return v;
}

template<int NUM_WARPS>
__device__ __forceinline__ float block_sum_down(float v, float* sm) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_sum_down(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < NUM_WARPS) ? sm[lane] : 0.0f;
        t = warp_sum_down(t);
        if (lane == 0) sm[0] = t;
    }
    __syncthreads();
    return sm[0];
}

template<int NUM_WARPS>
__device__ __forceinline__ float block_max_down(float v, float* sm) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_max_down(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < NUM_WARPS) ? sm[lane] : -INFINITY;
        t = warp_max_down(t);
        if (lane == 0) sm[0] = t;
    }
    __syncthreads();
    return sm[0];
}

template<int NUM_WARPS>
__device__ __forceinline__ void block_sum2_down(float v0, float v1, float* sm, float& o0, float& o1) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v0 = warp_sum_down(v0);
    v1 = warp_sum_down(v1);
    if (lane == 0) { sm[wid] = v0; sm[32 + wid] = v1; }
    __syncthreads();
    if (wid == 0) {
        float t0 = (lane < NUM_WARPS) ? sm[lane] : 0.0f;
        float t1 = (lane < NUM_WARPS) ? sm[32 + lane] : 0.0f;
        t0 = warp_sum_down(t0);
        t1 = warp_sum_down(t1);
        if (lane == 0) { sm[0] = t0; sm[32] = t1; }
    }
    __syncthreads();
    o0 = sm[0];
    o1 = sm[32];
}

template<int NUM_WARPS>
__device__ __forceinline__ float block_sum_1sync(float v, float* sm) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float t = (lane < NUM_WARPS) ? sm[lane] : 0.0f;
    return warp_sum(t);
}

template<int NUM_WARPS>
__device__ __forceinline__ float block_max_1sync(float v, float* sm) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_max(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float t = (lane < NUM_WARPS) ? sm[lane] : -INFINITY;
    return warp_max(t);
}

template<int NUM_WARPS>
__device__ __forceinline__ void block_sum2_1sync(float v0, float v1, float* sm, float& o0, float& o1) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v0 = warp_sum(v0);
    v1 = warp_sum(v1);
    if (lane == 0) { sm[wid] = v0; sm[32 + wid] = v1; }
    __syncthreads();
    float t0 = (lane < NUM_WARPS) ? sm[lane] : 0.0f;
    float t1 = (lane < NUM_WARPS) ? sm[32 + lane] : 0.0f;
    o0 = warp_sum(t0);
    o1 = warp_sum(t1);
}

template<int NUM_WARPS>
__device__ __forceinline__ void block_sum3_1sync(
    float v0, float v1, float v2, float* sm, float& o0, float& o1, float& o2
) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v0 = warp_sum(v0);
    v1 = warp_sum(v1);
    v2 = warp_sum(v2);
    if (lane == 0) { sm[wid] = v0; sm[32 + wid] = v1; sm[64 + wid] = v2; }
    __syncthreads();
    float t0 = (lane < NUM_WARPS) ? sm[lane] : 0.0f;
    float t1 = (lane < NUM_WARPS) ? sm[32 + lane] : 0.0f;
    float t2 = (lane < NUM_WARPS) ? sm[64 + lane] : 0.0f;
    o0 = warp_sum(t0);
    o1 = warp_sum(t1);
    o2 = warp_sum(t2);
}

// Exact IEEE RTNE bf16x2 arithmetic (zero FMA contraction, bit-identical to SM90 PTX mul.rn.bf16/add.rn.bf16).
__device__ __forceinline__ uint32_t bf16x2_mul_rn(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
#else
    float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
    float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    __nv_bfloat162 r = __floats2bfloat162_rn(__fmul_rn(fa.x, fb.x), __fmul_rn(fa.y, fb.y));
    return *reinterpret_cast<const uint32_t*>(&r);
#endif
}

__device__ __forceinline__ uint32_t bf16x2_add_rn(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t d;
    asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
#else
    float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
    float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    __nv_bfloat162 r = __floats2bfloat162_rn(__fadd_rn(fa.x, fb.x), __fadd_rn(fa.y, fb.y));
    return *reinterpret_cast<const uint32_t*>(&r);
#endif
}

__device__ __forceinline__ uint32_t bf16x2_neg(uint32_t a) {
    return a ^ 0x80008000u;
}

// =========================================================================
// 1. 0-Flip Bit-Exact PostAttn & PostFFN Fwd (+ FUSE_MOE_ADD helper)
//    Exact 128-thread vec4 (uint2) sequential-fma + shfl_down reduction
//    matching ATen vectorized_layer_norm_kernel<BFloat16, float, true> to 0 flips.
// =========================================================================
template<bool USE_CS>
__global__ void __launch_bounds__(128, 8) post_attn_pre_ffn_exact_kernel(
    const __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ w_pa,
    const __nv_bfloat16* __restrict__ w_mlp,
    const __nv_bfloat16* __restrict__ w_moe,
    const __nv_bfloat16* __restrict__ w_router,
    __nv_bfloat16* __restrict__ res_mid,
    __nv_bfloat16* __restrict__ h_mlp,
    __nv_bfloat16* __restrict__ h_moe,
    __nv_bfloat16* __restrict__ h_router,
    float eps,
    float root_size
) {
    constexpr int H = 2816;
    constexpr int N_V4 = H / 4;  // 704 = 5 * 128 + 64
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const int64_t row_off = static_cast<int64_t>(row) * H;
    const uint2* a_v = reinterpret_cast<const uint2*>(attn_out + row_off);
    const uint2* r_v = reinterpret_cast<const uint2*>(residual + row_off);
    const uint2* wpa_v = reinterpret_cast<const uint2*>(w_pa);
    const uint2* wmlp_v = reinterpret_cast<const uint2*>(w_mlp);
    const uint2* wmoe_v = reinterpret_cast<const uint2*>(w_moe);
    const uint2* wr_v = reinterpret_cast<const uint2*>(w_router);
    uint2* rm_v = reinterpret_cast<uint2*>(res_mid + row_off);
    uint2* hmlp_v = reinterpret_cast<uint2*>(h_mlp + row_off);
    uint2* hmoe_v = reinterpret_cast<uint2*>(h_moe + row_off);
    uint2* hr_v = reinterpret_cast<uint2*>(h_router + row_off);

    __shared__ float smem[64];

    uint2 a_reg[6], r_reg[6];
    float sum_a = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int vi = tid + k * 128;
        if (vi < N_V4) {
            uint2 au = ld_u2<USE_CS>(a_v + vi);
            uint2 ru = ld_u2<USE_CS>(r_v + vi);
            a_reg[k] = au;
            r_reg[k] = ru;
            const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&au);
            float2 f0 = __bfloat1622float2(ap[0]), f1 = __bfloat1622float2(ap[1]);
            sum_a = fmaf(f0.x, f0.x, sum_a);
            sum_a = fmaf(f0.y, f0.y, sum_a);
            sum_a = fmaf(f1.x, f1.x, sum_a);
            sum_a = fmaf(f1.y, f1.y, sum_a);
        }
    }
    float rstd_a = rsqrtf(block_sum_down<4>(sum_a, smem) / static_cast<float>(H) + eps);

    uint2 rm_reg[6];
    float sum_rm = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int vi = tid + k * 128;
        if (vi < N_V4) {
            uint2 wv = __ldg(wpa_v + vi);
            const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a_reg[k]);
            const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&r_reg[k]);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            uint2 outv;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&outv);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float2 af = __bfloat1622float2(ap[j]);
                float2 rf = __bfloat1622float2(rp[j]);
                float2 wf = __bfloat1622float2(wp[j]);
                __nv_bfloat16 n0 = __float2bfloat16((af.x * rstd_a) * wf.x);
                __nv_bfloat16 n1 = __float2bfloat16((af.y * rstd_a) * wf.y);
                __nv_bfloat16 m0 = __float2bfloat16(rf.x + __bfloat162float(n0));
                __nv_bfloat16 m1 = __float2bfloat16(rf.y + __bfloat162float(n1));
                op[j] = __halves2bfloat162(m0, m1);
                float f0 = __bfloat162float(m0);
                float f1 = __bfloat162float(m1);
                sum_rm = fmaf(f0, f0, sum_rm);
                sum_rm = fmaf(f1, f1, sum_rm);
            }
            rm_reg[k] = outv;
            st_u2<USE_CS>(rm_v + vi, outv);
        }
    }
    float rstd_rm = rsqrtf(block_sum_down<4>(sum_rm, smem + 32) / static_cast<float>(H) + eps);

    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int vi = tid + k * 128;
        if (vi < N_V4) {
            uint2 wm = __ldg(wmlp_v + vi);
            uint2 we = __ldg(wmoe_v + vi);
            uint2 wr = __ldg(wr_v + vi);
            uint2 om, oe, orv;
            const __nv_bfloat162* mp = reinterpret_cast<const __nv_bfloat162*>(&rm_reg[k]);
            const __nv_bfloat162* wmp = reinterpret_cast<const __nv_bfloat162*>(&wm);
            const __nv_bfloat162* wep = reinterpret_cast<const __nv_bfloat162*>(&we);
            const __nv_bfloat162* wrp = reinterpret_cast<const __nv_bfloat162*>(&wr);
            __nv_bfloat162* omp = reinterpret_cast<__nv_bfloat162*>(&om);
            __nv_bfloat162* oep = reinterpret_cast<__nv_bfloat162*>(&oe);
            __nv_bfloat162* orp = reinterpret_cast<__nv_bfloat162*>(&orv);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float2 mf = __bfloat1622float2(mp[j]);
                float2 wmf = __bfloat1622float2(wmp[j]);
                float2 wef = __bfloat1622float2(wep[j]);
                float2 wrf = __bfloat1622float2(wrp[j]);
                float n0 = mf.x * rstd_rm;
                float n1 = mf.y * rstd_rm;
                omp[j] = __halves2bfloat162(__float2bfloat16(n0 * wmf.x), __float2bfloat16(n1 * wmf.y));
                oep[j] = __halves2bfloat162(__float2bfloat16(n0 * wef.x), __float2bfloat16(n1 * wef.y));
                float xn0 = __bfloat162float(__float2bfloat16(n0));
                float xn1 = __bfloat162float(__float2bfloat16(n1));
                float t0 = __bfloat162float(__float2bfloat16(xn0 * wrf.x));
                float t1 = __bfloat162float(__float2bfloat16(xn1 * wrf.y));
                orp[j] = __halves2bfloat162(__float2bfloat16(t0 * root_size), __float2bfloat16(t1 * root_size));
            }
            st_u2<USE_CS>(hmlp_v + vi, om);
            st_u2<USE_CS>(hmoe_v + vi, oe);
            st_u2<USE_CS>(hr_v + vi, orv);
        }
    }
}

template<bool USE_CS, bool FUSE_MOE_ADD>
__global__ void __launch_bounds__(128, 8) post_ffn_res_scale_exact_kernel(
    const __nv_bfloat16* __restrict__ mlp_out,
    const __nv_bfloat16* __restrict__ moe_a,
    const __nv_bfloat16* __restrict__ moe_b,
    const __nv_bfloat16* __restrict__ res_mid,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2,
    const __nv_bfloat16* __restrict__ w_post,
    const __nv_bfloat16* __restrict__ layer_scalar,
    __nv_bfloat16* __restrict__ moe_out_save,
    __nv_bfloat16* __restrict__ ffn_sum_out,
    __nv_bfloat16* __restrict__ out,
    float eps
) {
    constexpr int H = 2816;
    constexpr int N_V4 = H / 4;  // 704
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const int64_t row_off = static_cast<int64_t>(row) * H;
    const uint2* m1_v = reinterpret_cast<const uint2*>(mlp_out + row_off);
    const uint2* ma_v = reinterpret_cast<const uint2*>(moe_a + row_off);
    const uint2* mb_v = FUSE_MOE_ADD ? reinterpret_cast<const uint2*>(moe_b + row_off) : nullptr;
    const uint2* rm_v = reinterpret_cast<const uint2*>(res_mid + row_off);
    const uint2* w1_v = reinterpret_cast<const uint2*>(w1);
    const uint2* w2_v = reinterpret_cast<const uint2*>(w2);
    const uint2* wp_v = reinterpret_cast<const uint2*>(w_post);
    uint2* ms_v = FUSE_MOE_ADD ? reinterpret_cast<uint2*>(moe_out_save + row_off) : nullptr;
    uint2* ffn_v = reinterpret_cast<uint2*>(ffn_sum_out + row_off);
    uint2* out_v = reinterpret_cast<uint2*>(out + row_off);

    __shared__ float smem[96];

    uint2 r1[6], r2[6];
    float s1 = 0.0f, s2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int vi = tid + k * 128;
        if (vi < N_V4) {
            r1[k] = ld_u2<USE_CS>(m1_v + vi);
            if constexpr (FUSE_MOE_ADD) {
                uint2 va = ld_u2<USE_CS>(ma_v + vi);
                uint2 vb = ld_u2<USE_CS>(mb_v + vi);
                r2[k].x = bf16x2_add_rn(va.x, vb.x);
                r2[k].y = bf16x2_add_rn(va.y, vb.y);
                st_u2<USE_CS>(ms_v + vi, r2[k]);
            } else {
                r2[k] = ld_u2<USE_CS>(ma_v + vi);
            }
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1[k]);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&r2[k]);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float2 f1 = __bfloat1622float2(p1[j]);
                float2 f2 = __bfloat1622float2(p2[j]);
                s1 = fmaf(f1.x, f1.x, s1); s1 = fmaf(f1.y, f1.y, s1);
                s2 = fmaf(f2.x, f2.x, s2); s2 = fmaf(f2.y, f2.y, s2);
            }
        }
    }

    float t1, t2;
    block_sum2_down<4>(s1, s2, smem, t1, t2);
    float rstd1 = rsqrtf(t1 / static_cast<float>(H) + eps);
    float rstd2 = rsqrtf(t2 / static_cast<float>(H) + eps);

    uint2 ffn_reg[6];
    float sf = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int vi = tid + k * 128;
        if (vi < N_V4) {
            uint2 w1r = __ldg(w1_v + vi);
            uint2 w2r = __ldg(w2_v + vi);
            uint2 fs;
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1[k]);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&r2[k]);
            const __nv_bfloat162* pw1 = reinterpret_cast<const __nv_bfloat162*>(&w1r);
            const __nv_bfloat162* pw2 = reinterpret_cast<const __nv_bfloat162*>(&w2r);
            __nv_bfloat162* pfs = reinterpret_cast<__nv_bfloat162*>(&fs);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float2 f1 = __bfloat1622float2(p1[j]);
                float2 f2 = __bfloat1622float2(p2[j]);
                float2 wf1 = __bfloat1622float2(pw1[j]);
                float2 wf2 = __bfloat1622float2(pw2[j]);
                __nv_bfloat16 a0 = __float2bfloat16((f1.x * rstd1) * wf1.x);
                __nv_bfloat16 a1 = __float2bfloat16((f1.y * rstd1) * wf1.y);
                __nv_bfloat16 b0 = __float2bfloat16((f2.x * rstd2) * wf2.x);
                __nv_bfloat16 b1 = __float2bfloat16((f2.y * rstd2) * wf2.y);
                __nv_bfloat16 c0 = __float2bfloat16(__bfloat162float(a0) + __bfloat162float(b0));
                __nv_bfloat16 c1 = __float2bfloat16(__bfloat162float(a1) + __bfloat162float(b1));
                pfs[j] = __halves2bfloat162(c0, c1);
                float cf0 = __bfloat162float(c0);
                float cf1 = __bfloat162float(c1);
                sf = fmaf(cf0, cf0, sf); sf = fmaf(cf1, cf1, sf);
            }
            ffn_reg[k] = fs;
            st_u2<USE_CS>(ffn_v + vi, fs);
        }
    }

    float rstd_f = rsqrtf(block_sum_down<4>(sf, smem + 64) / static_cast<float>(H) + eps);
    float sc = __bfloat162float(layer_scalar[0]);

    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int vi = tid + k * 128;
        if (vi < N_V4) {
            uint2 rmr = ld_u2<USE_CS>(rm_v + vi);
            uint2 wpr = __ldg(wp_v + vi);
            uint2 ov;
            const __nv_bfloat162* pfs = reinterpret_cast<const __nv_bfloat162*>(&ffn_reg[k]);
            const __nv_bfloat162* prm = reinterpret_cast<const __nv_bfloat162*>(&rmr);
            const __nv_bfloat162* pwp = reinterpret_cast<const __nv_bfloat162*>(&wpr);
            __nv_bfloat162* pov = reinterpret_cast<__nv_bfloat162*>(&ov);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float2 ff = __bfloat1622float2(pfs[j]);
                float2 rf = __bfloat1622float2(prm[j]);
                float2 wf = __bfloat1622float2(pwp[j]);
                __nv_bfloat16 hp0 = __float2bfloat16((ff.x * rstd_f) * wf.x);
                __nv_bfloat16 hp1 = __float2bfloat16((ff.y * rstd_f) * wf.y);
                __nv_bfloat16 pre0 = __float2bfloat16(rf.x + __bfloat162float(hp0));
                __nv_bfloat16 pre1 = __float2bfloat16(rf.y + __bfloat162float(hp1));
                pov[j] = __halves2bfloat162(
                    __float2bfloat16(__bfloat162float(pre0) * sc),
                    __float2bfloat16(__bfloat162float(pre1) * sc)
                );
            }
            st_u2<USE_CS>(out_v + vi, ov);
        }
    }
}

// =========================================================================
// 2. 128-Expert Router Fwd & Bwd
// =========================================================================
__global__ void router_warp_top8_exact_kernel(
    const __nv_bfloat16* __restrict__ logits,
    const __nv_bfloat16* __restrict__ per_expert_scale,
    float* __restrict__ probs_out,
    int64_t* __restrict__ topk_idx,
    float* __restrict__ topk_p,
    float* __restrict__ topk_weights,
    float* __restrict__ inv_sum_out,
    int n_rows
) {
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= n_rows) return;
    const int lane = threadIdx.x & 31;

    const int64_t row_off = static_cast<int64_t>(warp_global) * 128;
    float v[4];
    int idx[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = lane + i * 32;
        v[i] = __bfloat162float(logits[row_off + c]);
        idx[i] = c;
    }

    float lmax = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
    float rmax = warp_max(lmax);
    float e[4];
    float lsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        e[i] = expf(v[i] - rmax);
        lsum += e[i];
    }
    float rsum = warp_sum(lsum);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __fdiv_rn(e[i], rsum);
        probs_out[row_off + idx[i]] = v[i];
    }

    float top_w[8];
    int top_i[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = v[0];
        int bi = idx[0];
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (v[i] > bv) { bv = v[i]; bi = idx[i]; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, off);
            int oi = __shfl_xor_sync(0xffffffff, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        top_w[k] = bv;
        top_i[k] = bi;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (idx[i] == bi) v[i] = -INFINITY;
        }
    }

    if (lane < 8) {
        float p_k = top_w[lane];
        int i_k = top_i[lane];
        float wsum = p_k;
        wsum += __shfl_xor_sync(0xff, wsum, 4);
        wsum += __shfl_xor_sync(0xff, wsum, 2);
        wsum += __shfl_xor_sync(0xff, wsum, 1);
        float sc = __bfloat162float(per_expert_scale[i_k]);
        topk_idx[static_cast<int64_t>(warp_global) * 8 + lane] = static_cast<int64_t>(i_k);
        topk_p[static_cast<int64_t>(warp_global) * 8 + lane] = p_k;
        topk_weights[static_cast<int64_t>(warp_global) * 8 + lane] = __fdiv_rn(p_k, wsum) * sc;
        if (lane == 0) inv_sum_out[warp_global] = __fdiv_rn(1.0f, wsum);
    }
}

__global__ void router_softmax_exact_kernel(
    const __nv_bfloat16* __restrict__ logits,
    float* __restrict__ probs_out,
    int n_rows
) {
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= n_rows) return;
    const int lane = threadIdx.x & 31;

    const int64_t row_off = static_cast<int64_t>(warp_global) * 128;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __bfloat162float(logits[row_off + lane + i * 32]);
    }

    float lmax = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
    float rmax = warp_max(lmax);
    float e[4];
    float lsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        e[i] = expf(v[i] - rmax);
        lsum += e[i];
    }
    float rsum = warp_sum(lsum);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        probs_out[row_off + lane + i * 32] = __fdiv_rn(e[i], rsum);
    }
}

__global__ void router_post_topk_exact_kernel(
    const float* __restrict__ topk_p,
    const int64_t* __restrict__ topk_idx,
    const __nv_bfloat16* __restrict__ per_expert_scale,
    float* __restrict__ topk_weights,
    float* __restrict__ inv_sum_out,
    int n_rows
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = tid >> 3;
    const int k = tid & 7;
    if (row >= n_rows) return;

    const int64_t off = static_cast<int64_t>(row) * 8 + k;
    float p = topk_p[off];
    int64_t idx = topk_idx[off];
    float sum_p = p;
    const unsigned sub_mask = 0xffu << (threadIdx.x & 24);
    sum_p += __shfl_xor_sync(sub_mask, sum_p, 4);
    sum_p += __shfl_xor_sync(sub_mask, sum_p, 2);
    sum_p += __shfl_xor_sync(sub_mask, sum_p, 1);
    float sc = __bfloat162float(per_expert_scale[idx]);
    topk_weights[off] = __fdiv_rn(p, sum_p) * sc;
    if (k == 0) inv_sum_out[row] = __fdiv_rn(1.0f, sum_p);
}

__global__ void __launch_bounds__(256, 4) router_bwd_128_8_kernel(
    const float* __restrict__ probs,
    const __nv_bfloat16* __restrict__ scale,
    const int64_t* __restrict__ topk_idx,
    const float* __restrict__ topk_p,
    const float* __restrict__ inv_sum,
    const float* __restrict__ gw,
    __nv_bfloat16* __restrict__ d_scores,
    float* __restrict__ partial_dsc,
    int n_rows
) {
    const int pid = blockIdx.x;
    const int n_ctas = gridDim.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float sm_dsc[128];
    if (threadIdx.x < 128) sm_dsc[threadIdx.x] = 0.0f;
    __syncthreads();

    const int total_warps = n_ctas * 8;
    const int gwid = pid * 8 + wid;
    for (int r = gwid; r < n_rows; r += total_warps) {
        float inv_s = inv_sum[r];
        int idx_k = 0;
        float dp_k = 0.0f;
        float p_k = 0.0f;
        if (lane < 8) {
            int64_t off8 = static_cast<int64_t>(r) * 8 + lane;
            idx_k = static_cast<int>(topk_idx[off8]);
            p_k = topk_p[off8];
            float gw_k = gw[off8];
            float norm_k = p_k * inv_s;
            atomicAdd(&sm_dsc[idx_k], gw_k * norm_k);
            float sc_k = __bfloat162float(scale[idx_k]);
            float d_norm = gw_k * sc_k;
            float dot_norm = d_norm * norm_k;
            dot_norm += __shfl_xor_sync(0xff, dot_norm, 4);
            dot_norm += __shfl_xor_sync(0xff, dot_norm, 2);
            dot_norm += __shfl_xor_sync(0xff, dot_norm, 1);
            dp_k = (d_norm - dot_norm) * inv_s;
        }
        float dot_sm = (lane < 8) ? (dp_k * p_k) : 0.0f;
        dot_sm += __shfl_xor_sync(0xffffffff, dot_sm, 4);
        dot_sm += __shfl_xor_sync(0xffffffff, dot_sm, 2);
        dot_sm += __shfl_xor_sync(0xffffffff, dot_sm, 1);
        dot_sm = __shfl_sync(0xffffffff, dot_sm, 0);

        int e0 = lane * 4;
        float dpe0 = 0.0f, dpe1 = 0.0f, dpe2 = 0.0f, dpe3 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int ik = __shfl_sync(0xffffffff, idx_k, k);
            float vk = __shfl_sync(0xffffffff, dp_k, k);
            if (ik == e0) dpe0 = vk;
            if (ik == e0 + 1) dpe1 = vk;
            if (ik == e0 + 2) dpe2 = vk;
            if (ik == e0 + 3) dpe3 = vk;
        }
        const int64_t row_off = static_cast<int64_t>(r) * 128;
        float4 pr = __ldcs(reinterpret_cast<const float4*>(probs + row_off) + lane);
        uint2 out_u;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out_u);
        po[0] = __floats2bfloat162_rn(pr.x * (dpe0 - dot_sm), pr.y * (dpe1 - dot_sm));
        po[1] = __floats2bfloat162_rn(pr.z * (dpe2 - dot_sm), pr.w * (dpe3 - dot_sm));
        __stcs(reinterpret_cast<uint2*>(d_scores + row_off) + lane, out_u);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        reinterpret_cast<float4*>(partial_dsc + static_cast<int64_t>(pid) * 128)[threadIdx.x] =
            reinterpret_cast<const float4*>(sm_dsc)[threadIdx.x];
    }
}

__global__ void reduce_router_dscale_kernel(
    const float* __restrict__ partial_dsc, __nv_bfloat16* __restrict__ d_scale, int n_ctas
) {
    int col = threadIdx.x;
    float s = 0.0f;
    for (int r = 0; r < n_ctas; ++r) s += partial_dsc[r * 128 + col];
    d_scale[col] = __float2bfloat16(s);
}

// =========================================================================
// 3. Causal Softmax (Full & Chunked, Continuous kv_len <= 4096) + GQA-2 KV
//    kv_len <= 1024: 32-thread warp stride + __shfl_xor_sync + __fdiv_rn matching ATen softmax_warp_forward to 0 flips.
//    kv_len > 1024: 1024-thread stride + shfl_down + __fdiv_rn matching ATen cunn_SoftMaxForwardReg to 0 flips.
// =========================================================================
template<int MAX_ITERS, bool USE_CS>
__global__ void warp_causal_softmax_fwd_kernel(
    const float* __restrict__ scores,
    __nv_bfloat16* __restrict__ probs_bf16,
    float* __restrict__ probs_fp32,
    int n_rows, int q_chunk, int q_offset, int kv_len, int group,
    float scale, bool apply_scale, bool save_fp32
) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= n_rows) return;
    const int lane = threadIdx.x & 31;
    const int local_q = (group == 1) ? (row % q_chunk) : ((row / group) % q_chunk);
    const int raw_valid = q_offset + local_q + 1;
    const int valid_len = (raw_valid < kv_len) ? raw_valid : kv_len;

    const int64_t base = static_cast<int64_t>(row) * kv_len;
    const float* s_r = scores + base;
    __nv_bfloat16* pb_r = probs_bf16 + base;
    float* pf_r = save_fp32 ? (probs_fp32 + base) : nullptr;

    float regs[MAX_ITERS];
    float lmax = -INFINITY;
    #pragma unroll
    for (int i = 0; i < MAX_ITERS; ++i) {
        int c = lane + i * 32;
        if (c < valid_len) {
            float v = USE_CS ? __ldcs(&s_r[c]) : s_r[c];
            if (apply_scale) v *= scale;
            regs[i] = v;
            lmax = fmaxf(lmax, v);
        } else {
            regs[i] = -INFINITY;
        }
    }
    float rmax = warp_max(lmax);

    float lsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_ITERS; ++i) {
        int c = lane + i * 32;
        if (c < valid_len) {
            float e = expf(regs[i] - rmax);
            regs[i] = e;
            lsum += e;
        }
    }
    float rsum = warp_sum(lsum);

    const __nv_bfloat16 z_bf16 = __float2bfloat16(0.0f);
    #pragma unroll
    for (int i = 0; i < MAX_ITERS; ++i) {
        int c = lane + i * 32;
        if (c < valid_len) {
            float p = __fdiv_rn(regs[i], rsum);
            __nv_bfloat16 pb = __float2bfloat16(p);
            if constexpr (USE_CS) {
                __stcs(&pb_r[c], pb);
                if (save_fp32) __stcs(&pf_r[c], p);
            } else {
                pb_r[c] = pb;
                if (save_fp32) pf_r[c] = p;
            }
        } else if (c < kv_len) {
            if constexpr (USE_CS) {
                __stcs(&pb_r[c], z_bf16);
                if (save_fp32) __stcs(&pf_r[c], 0.0f);
            } else {
                pb_r[c] = z_bf16;
                if (save_fp32) pf_r[c] = 0.0f;
            }
        }
    }
}

template<int BLOCK_THREADS, int MAX_KV, bool USE_CS>
__global__ void __launch_bounds__(BLOCK_THREADS, (BLOCK_THREADS >= 1024 ? 2 : 4)) causal_softmax_fwd_kernel(
    const float* __restrict__ scores,
    __nv_bfloat16* __restrict__ probs_bf16,
    float* __restrict__ probs_fp32,
    int q_chunk, int q_offset, int kv_len, int group,
    float scale, bool apply_scale, bool save_fp32
) {
    const int row = blockIdx.x;
    const int local_q = (group == 1) ? (row % q_chunk) : ((row / group) % q_chunk);
    const int raw_valid = q_offset + local_q + 1;
    const int valid_len = (raw_valid < kv_len) ? raw_valid : kv_len;
    const int tid = threadIdx.x;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    constexpr int ITERS = (MAX_KV + BLOCK_THREADS - 1) / BLOCK_THREADS;

    const int64_t base = static_cast<int64_t>(row) * kv_len;
    const float* s_r = scores + base;
    __nv_bfloat16* pb_r = probs_bf16 + base;
    float* pf_r = save_fp32 ? (probs_fp32 + base) : nullptr;

    __shared__ float smem[64];
    float regs[ITERS];
    float lmax = -INFINITY;
    #pragma unroll
    for (int k = 0; k < ITERS; ++k) {
        int c = tid + k * BLOCK_THREADS;
        if (c < valid_len) {
            float v = USE_CS ? __ldcs(&s_r[c]) : s_r[c];
            if (apply_scale) v *= scale;
            regs[k] = v;
            lmax = fmaxf(lmax, v);
        }
    }
    float rmax = block_max_down<NUM_WARPS>(lmax, smem);

    float lsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < ITERS; ++k) {
        int c = tid + k * BLOCK_THREADS;
        if (c < valid_len) {
            float e = expf(regs[k] - rmax);
            regs[k] = e;
            lsum += e;
        }
    }
    float rsum = block_sum_down<NUM_WARPS>(lsum, smem + 32);

    const __nv_bfloat16 z_bf16 = __float2bfloat16(0.0f);
    #pragma unroll
    for (int k = 0; k < ITERS; ++k) {
        int c = tid + k * BLOCK_THREADS;
        if (c < valid_len) {
            float p = __fdiv_rn(regs[k], rsum);
            __nv_bfloat16 pb = __float2bfloat16(p);
            if constexpr (USE_CS) {
                __stcs(&pb_r[c], pb);
                if (save_fp32) __stcs(&pf_r[c], p);
            } else {
                pb_r[c] = pb;
                if (save_fp32) pf_r[c] = p;
            }
        } else if (c < kv_len) {
            if constexpr (USE_CS) {
                __stcs(&pb_r[c], z_bf16);
                if (save_fp32) __stcs(&pf_r[c], 0.0f);
            } else {
                pb_r[c] = z_bf16;
                if (save_fp32) pf_r[c] = 0.0f;
            }
        }
    }
}

template<int BLOCK_THREADS, int MAX_KV, bool USE_CS>
__global__ void __launch_bounds__(BLOCK_THREADS, 4) causal_softmax_bwd_fp32_kernel(
    const __nv_bfloat16* __restrict__ dp,
    const float* __restrict__ probs_fp32,
    __nv_bfloat16* __restrict__ ds,
    int q_chunk, int q_offset, int kv_len, int group, float scale, bool apply_scale
) {
    const int row = blockIdx.x;
    const int local_q = (group == 1) ? (row % q_chunk) : ((row / group) % q_chunk);
    const int raw_valid = q_offset + local_q + 1;
    const int valid_len = (raw_valid < kv_len) ? raw_valid : kv_len;
    const int tid = threadIdx.x;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    constexpr int VEC_ITERS = (MAX_KV + BLOCK_THREADS * 4 - 1) / (BLOCK_THREADS * 4);

    const int64_t base = static_cast<int64_t>(row) * kv_len;
    const uint2* dp_v = reinterpret_cast<const uint2*>(dp + base);
    const float4* p_v = reinterpret_cast<const float4*>(probs_fp32 + base);
    uint2* ds_v = reinterpret_cast<uint2*>(ds + base);

    __shared__ float smem[32];
    const int n_vec_kv = kv_len >> 2;
    const int n_vec_valid = (valid_len + 3) >> 2;

    float4 dpr[VEC_ITERS], pr[VEC_ITERS];
    float ldot = 0.0f;
    #pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        int vi = tid + k * BLOCK_THREADS;
        if (vi < n_vec_valid) {
            uint2 raw = ld_u2<USE_CS>(&dp_v[vi]);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 f01 = __bfloat1622float2(bp[0]);
            float2 f23 = __bfloat1622float2(bp[1]);
            float4 pv = ld_f4<USE_CS>(&p_v[vi]);
            float4 dv = make_float4(f01.x, f01.y, f23.x, f23.y);
            dpr[k] = dv;
            pr[k] = pv;
            ldot = fmaf(dv.x, pv.x, ldot);
            ldot = fmaf(dv.y, pv.y, ldot);
            ldot = fmaf(dv.z, pv.z, ldot);
            ldot = fmaf(dv.w, pv.w, ldot);
        }
    }
    float dot = block_sum_1sync<NUM_WARPS>(ldot, smem);

    const uint2 z2 = make_uint2(0u, 0u);
    #pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        int vi = tid + k * BLOCK_THREADS;
        if (vi < n_vec_valid) {
            float4 dv = dpr[k];
            float4 pv = pr[k];
            float x0 = pv.x * (dv.x - dot);
            float x1 = pv.y * (dv.y - dot);
            float x2 = pv.z * (dv.z - dot);
            float x3 = pv.w * (dv.w - dot);
            if (apply_scale) { x0 *= scale; x1 *= scale; x2 *= scale; x3 *= scale; }
            int c0 = vi * 4;
            if (c0 + 3 >= valid_len) {
                if (c0 >= valid_len) x0 = 0.0f;
                if (c0 + 1 >= valid_len) x1 = 0.0f;
                if (c0 + 2 >= valid_len) x2 = 0.0f;
                if (c0 + 3 >= valid_len) x3 = 0.0f;
            }
            uint2 packed;
            __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&packed);
            pp[0] = __floats2bfloat162_rn(x0, x1);
            pp[1] = __floats2bfloat162_rn(x2, x3);
            st_u2<USE_CS>(&ds_v[vi], packed);
        } else if (vi < n_vec_kv) {
            st_u2<USE_CS>(&ds_v[vi], z2);
        }
    }
}

template<int BLOCK_THREADS, int MAX_KV, bool USE_CS>
__global__ void __launch_bounds__(BLOCK_THREADS, 4) causal_softmax_bwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ dp,
    const __nv_bfloat16* __restrict__ probs_bf16,
    __nv_bfloat16* __restrict__ ds,
    int q_chunk, int q_offset, int kv_len, int group, float scale, bool apply_scale
) {
    const int row = blockIdx.x;
    const int local_q = (group == 1) ? (row % q_chunk) : ((row / group) % q_chunk);
    const int raw_valid = q_offset + local_q + 1;
    const int valid_len = (raw_valid < kv_len) ? raw_valid : kv_len;
    const int tid = threadIdx.x;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    constexpr int VEC_ITERS = (MAX_KV + BLOCK_THREADS * 8 - 1) / (BLOCK_THREADS * 8);

    const int64_t base = static_cast<int64_t>(row) * kv_len;
    const float4* dp_v = reinterpret_cast<const float4*>(dp + base);
    const float4* p_v = reinterpret_cast<const float4*>(probs_bf16 + base);
    float4* ds_v = reinterpret_cast<float4*>(ds + base);

    __shared__ float smem[32];
    const int n_vec_kv = kv_len >> 3;
    const int n_vec_valid = (valid_len + 7) >> 3;

    float4 dpr[VEC_ITERS], pr[VEC_ITERS];
    float ldot = 0.0f;
    #pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        int vi = tid + k * BLOCK_THREADS;
        if (vi < n_vec_valid) {
            float4 dr = ld_f4<USE_CS>(&dp_v[vi]);
            float4 pv = ld_f4<USE_CS>(&p_v[vi]);
            dpr[k] = dr;
            pr[k] = pv;
            const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&dr);
            const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 df = __bfloat1622float2(db[j]);
                float2 pf = __bfloat1622float2(pb[j]);
                ldot = fmaf(df.x, pf.x, ldot);
                ldot = fmaf(df.y, pf.y, ldot);
            }
        }
    }
    float dot = block_sum_1sync<NUM_WARPS>(ldot, smem);

    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        int vi = tid + k * BLOCK_THREADS;
        if (vi < n_vec_valid) {
            const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&dpr[k]);
            const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pr[k]);
            float4 outv;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&outv);
            int c0 = vi * 8;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 df = __bfloat1622float2(db[j]);
                float2 pf = __bfloat1622float2(pb[j]);
                float x0 = pf.x * (df.x - dot);
                float x1 = pf.y * (df.y - dot);
                if (apply_scale) { x0 *= scale; x1 *= scale; }
                if (c0 + 2 * j >= valid_len) x0 = 0.0f;
                if (c0 + 2 * j + 1 >= valid_len) x1 = 0.0f;
                ob[j] = __floats2bfloat162_rn(x0, x1);
            }
            st_f4<USE_CS>(&ds_v[vi], outv);
        } else if (vi < n_vec_kv) {
            st_f4<USE_CS>(&ds_v[vi], z4);
        }
    }
}

__global__ void expand_kv_gqa2_d256_kernel(
    const float4* __restrict__ k, const float4* __restrict__ v,
    float4* __restrict__ ke, float4* __restrict__ ve, int64_t total_rows
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (row >= total_rows) return;
    const int lane = threadIdx.x & 31;
    const int64_t src_off = row * 32 + lane;
    const int64_t dst_off = row * 64 + lane;
    if (blockIdx.y == 0) {
        float4 val = __ldcs(&k[src_off]);
        __stcs(&ke[dst_off], val);
        __stcs(&ke[dst_off + 32], val);
    } else {
        float4 val = __ldcs(&v[src_off]);
        __stcs(&ve[dst_off], val);
        __stcs(&ve[dst_off + 32], val);
    }
}

__global__ void reduce_dkv_gqa2_d256_kernel(
    const float4* __restrict__ dke, const float4* __restrict__ dve,
    float4* __restrict__ dk, float4* __restrict__ dv, int64_t total_rows
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (row >= total_rows) return;
    const int lane = threadIdx.x & 31;
    const int64_t src_off = row * 64 + lane;
    const int64_t dst_off = row * 32 + lane;
    const float4* src = (blockIdx.y == 0) ? dke : dve;
    float4* dst = (blockIdx.y == 0) ? dk : dv;
    float4 a = __ldcs(&src[src_off]);
    float4 b = __ldcs(&src[src_off + 32]);
    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
    float4 out;
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fa = __bfloat1622float2(pa[j]);
        float2 fb = __bfloat1622float2(pb[j]);
        po[j] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
    }
    __stcs(&dst[dst_off], out);
}

// =========================================================================
// 4. Shared 16x8 Partial-dW Reduction + PostAttn, PostFFN, RMSNorm Bwd
// =========================================================================
__device__ __forceinline__ void reduce_16x8_tile_to_bf16(
    const float* __restrict__ src_base,
    __nv_bfloat16* __restrict__ dst_col,
    float4* smr, int n_ctas, int stride_h, int tid
) {
    const int tx = tid & 7;
    const int ty = tid >> 3;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < 128) {
        for (int r = ty; r < n_ctas; r += 16) {
            float4 v = *reinterpret_cast<const float4*>(src_base + static_cast<int64_t>(r) * stride_h);
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        smr[ty * 8 + tx] = acc;
    }
    __syncthreads();
    if (tid < 64) {
        float4 b = smr[(ty + 8) * 8 + tx];
        acc.x += b.x; acc.y += b.y; acc.z += b.z; acc.w += b.w;
        smr[ty * 8 + tx] = acc;
    }
    __syncthreads();
    if (tid < 32) {
        float4 b = smr[(ty + 4) * 8 + tx];
        acc.x += b.x; acc.y += b.y; acc.z += b.z; acc.w += b.w;
        smr[ty * 8 + tx] = acc;
    }
    __syncthreads();
    if (tid < 8) {
        float4 b1 = smr[8 + tx], b2 = smr[16 + tx], b3 = smr[24 + tx];
        acc.x = (acc.x + b1.x) + (b2.x + b3.x);
        acc.y = (acc.y + b1.y) + (b2.y + b3.y);
        acc.z = (acc.z + b1.z) + (b2.z + b3.z);
        acc.w = (acc.w + b1.w) + (b2.w + b3.w);
        uint64_t packed;
        __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&packed);
        pp[0] = __floats2bfloat162_rn(acc.x, acc.y);
        pp[1] = __floats2bfloat162_rn(acc.z, acc.w);
        *reinterpret_cast<uint64_t*>(dst_col) = packed;
    }
}

__global__ void __launch_bounds__(128, 4) reduce_partial_dw_fast_kernel(
    const float* __restrict__ partial_dw,
    __nv_bfloat16* __restrict__ dw0,
    __nv_bfloat16* __restrict__ dw1,
    __nv_bfloat16* __restrict__ dw2,
    __nv_bfloat16* __restrict__ dw3,
    const float* __restrict__ partial_ds,
    __nv_bfloat16* __restrict__ d_scalar,
    int n_ctas, int n_branches
) {
    constexpr int H = 2816;
    const int branch = blockIdx.y;
    const int tid = threadIdx.y * 8 + threadIdx.x;
    if (branch == n_branches) {
        if (blockIdx.x == 0 && d_scalar != nullptr) {
            float s = 0.0f;
            for (int i = tid; i < n_ctas; i += 128) s += partial_ds[i];
            s = warp_sum(s);
            __shared__ float sm[4];
            if ((tid & 31) == 0) sm[tid >> 5] = s;
            __syncthreads();
            if (tid < 32) {
                float t = (tid < 4) ? sm[tid] : 0.0f;
                t = warp_sum(t);
                if (tid == 0) d_scalar[0] = __float2bfloat16(t);
            }
        }
        return;
    }
    const int col = blockIdx.x * 32 + (tid & 7) * 4;
    const int64_t slab = static_cast<int64_t>(n_ctas) * H;
    __nv_bfloat16* dst = (branch == 0) ? dw0 : ((branch == 1) ? dw1 : ((branch == 2) ? dw2 : dw3));
    __shared__ float4 sm[128];
    reduce_16x8_tile_to_bf16(partial_dw + branch * slab + col, dst + col, sm, n_ctas, H, tid);
}

__device__ __forceinline__ void coop_reduce_dw_2816(
    const float* __restrict__ partial_dw,
    __nv_bfloat16* __restrict__ dw0,
    __nv_bfloat16* __restrict__ dw1,
    __nv_bfloat16* __restrict__ dw2,
    __nv_bfloat16* __restrict__ dw3,
    float* sm_raw, int n_ctas, int n_branches
) {
    constexpr int H = 2816;
    const int pid = blockIdx.x;
    if (pid < 88 * n_branches) {
        const int tid = threadIdx.x;
        const int branch = pid / 88;
        const int col = (pid % 88) * 32 + (tid & 7) * 4;
        const int64_t slab = static_cast<int64_t>(n_ctas) * H;
        __nv_bfloat16* dst = (branch == 0) ? dw0 : ((branch == 1) ? dw1 : ((branch == 2) ? dw2 : dw3));
        reduce_16x8_tile_to_bf16(
            partial_dw + branch * slab + col, dst + col, reinterpret_cast<float4*>(sm_raw), n_ctas, H, tid
        );
    }
}

// Zero-spill smem-accumulator PostAttn Bwd (352 threads, 3 CTAs/SM = 33 warps/SM, 56 regs, 0B spill).
template<bool USE_CS, bool COOP_REDUCE>
__global__ void __launch_bounds__(352, 3) post_attn_bwd_smem3_kernel(
    const __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ res_mid,
    const __nv_bfloat16* __restrict__ w_pa,
    const __nv_bfloat16* __restrict__ w_mlp,
    const __nv_bfloat16* __restrict__ w_moe,
    const __nv_bfloat16* __restrict__ w_router,
    const __nv_bfloat16* __restrict__ grm,
    const __nv_bfloat16* __restrict__ gm,
    const __nv_bfloat16* __restrict__ ge,
    const __nv_bfloat16* __restrict__ gr,
    __nv_bfloat16* __restrict__ da,
    __nv_bfloat16* __restrict__ dr,
    __nv_bfloat16* __restrict__ dw_pa,
    __nv_bfloat16* __restrict__ dw_mlp,
    __nv_bfloat16* __restrict__ dw_moe,
    __nv_bfloat16* __restrict__ dw_router,
    float* __restrict__ partial_dw,
    int n_rows, float eps, float root_size
) {
    constexpr int H = 2816;
    const int pid = blockIdx.x;
    const int n_ctas = gridDim.x;
    const int tid = threadIdx.x;
    extern __shared__ float sm_dyn[];
    float* smem = sm_dyn;
    float4* sm_acc = reinterpret_cast<float4*>(sm_dyn + 96);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        sm_acc[b * 704 + tid] = z4;
        sm_acc[b * 704 + 352 + tid] = z4;
    }

    const int base_rows = n_rows / n_ctas;
    const int extra = n_rows % n_ctas;
    const int r_start = pid * base_rows + (pid < extra ? pid : extra);
    const int r_end = r_start + base_rows + (pid < extra ? 1 : 0);

    for (int r = r_start; r < r_end; ++r) {
        const int64_t row_off = static_cast<int64_t>(r) * H;
        float4 rmv = ld_f4<USE_CS>(reinterpret_cast<const float4*>(res_mid + row_off) + tid);
        float4 av  = ld_f4<USE_CS>(reinterpret_cast<const float4*>(attn_out + row_off) + tid);
        const __nv_bfloat162* prm = reinterpret_cast<const __nv_bfloat162*>(&rmv);
        const __nv_bfloat162* pa  = reinterpret_cast<const __nv_bfloat162*>(&av);
        float s_rm = 0.0f, s_a = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(prm[j]);
            s_rm = fmaf(f.x, f.x, s_rm); s_rm = fmaf(f.y, f.y, s_rm);
            float2 a = __bfloat1622float2(pa[j]);
            s_a = fmaf(a.x, a.x, s_a); s_a = fmaf(a.y, a.y, s_a);
        }
        float4 gmv = ld_f4<USE_CS>(reinterpret_cast<const float4*>(gm + row_off) + tid);
        float4 gev = ld_f4<USE_CS>(reinterpret_cast<const float4*>(ge + row_off) + tid);
        float4 grv = ld_f4<USE_CS>(reinterpret_cast<const float4*>(gr + row_off) + tid);

        float tot_rm, tot_a;
        block_sum2_1sync<11>(s_rm, s_a, smem, tot_rm, tot_a);
        float rstd_m = rsqrtf(tot_rm * (1.0f / 2816.0f) + eps);
        float rstd_a = rsqrtf(tot_a * (1.0f / 2816.0f) + eps);

        float4 wm_bf = __ldg(reinterpret_cast<const float4*>(w_mlp) + tid);
        float4 we_bf = __ldg(reinterpret_cast<const float4*>(w_moe) + tid);
        float4 wr_bf = __ldg(reinterpret_cast<const float4*>(w_router) + tid);
        const __nv_bfloat162* pgm = reinterpret_cast<const __nv_bfloat162*>(&gmv);
        const __nv_bfloat162* pge = reinterpret_cast<const __nv_bfloat162*>(&gev);
        const __nv_bfloat162* pgr = reinterpret_cast<const __nv_bfloat162*>(&grv);
        const __nv_bfloat162* pwm = reinterpret_cast<const __nv_bfloat162*>(&wm_bf);
        const __nv_bfloat162* pwe = reinterpret_cast<const __nv_bfloat162*>(&we_bf);
        const __nv_bfloat162* pwr = reinterpret_cast<const __nv_bfloat162*>(&wr_bf);

        float2 mpre[4];
        float s_cpre = 0.0f;
        float4 am0 = sm_acc[704 + tid], am1 = sm_acc[704 + 352 + tid];
        float4 ae0 = sm_acc[1408 + tid], ae1 = sm_acc[1408 + 352 + tid];
        float4 ar0 = sm_acc[2112 + tid], ar1 = sm_acc[2112 + 352 + tid];
        float* fam = reinterpret_cast<float*>(&am0); float* fam1 = reinterpret_cast<float*>(&am1);
        float* fae = reinterpret_cast<float*>(&ae0); float* fae1 = reinterpret_cast<float*>(&ae1);
        float* far = reinterpret_cast<float*>(&ar0); float* far1 = reinterpret_cast<float*>(&ar1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 rf = __bfloat1622float2(prm[j]);
            float xh0 = rf.x * rstd_m, xh1 = rf.y * rstd_m;
            float2 d1 = __bfloat1622float2(pgm[j]);
            float2 d2 = __bfloat1622float2(pge[j]);
            float2 d3 = __bfloat1622float2(pgr[j]);
            d3.x *= root_size; d3.y *= root_size;
            if (j < 2) {
                fam[2 * j] = fmaf(d1.x, xh0, fam[2 * j]); fam[2 * j + 1] = fmaf(d1.y, xh1, fam[2 * j + 1]);
                fae[2 * j] = fmaf(d2.x, xh0, fae[2 * j]); fae[2 * j + 1] = fmaf(d2.y, xh1, fae[2 * j + 1]);
                far[2 * j] = fmaf(d3.x, xh0, far[2 * j]); far[2 * j + 1] = fmaf(d3.y, xh1, far[2 * j + 1]);
            } else {
                int k = j - 2;
                fam1[2 * k] = fmaf(d1.x, xh0, fam1[2 * k]); fam1[2 * k + 1] = fmaf(d1.y, xh1, fam1[2 * k + 1]);
                fae1[2 * k] = fmaf(d2.x, xh0, fae1[2 * k]); fae1[2 * k + 1] = fmaf(d2.y, xh1, fae1[2 * k + 1]);
                far1[2 * k] = fmaf(d3.x, xh0, far1[2 * k]); far1[2 * k + 1] = fmaf(d3.y, xh1, far1[2 * k + 1]);
            }
            float2 wm = __bfloat1622float2(pwm[j]);
            float2 we = __bfloat1622float2(pwe[j]);
            float2 wr = __bfloat1622float2(pwr[j]);
            mpre[j].x = fmaf(d3.x, wr.x, fmaf(d2.x, we.x, d1.x * wm.x));
            mpre[j].y = fmaf(d3.y, wr.y, fmaf(d2.y, we.y, d1.y * wm.y));
            s_cpre = fmaf(mpre[j].x, xh0, s_cpre);
            s_cpre = fmaf(mpre[j].y, xh1, s_cpre);
        }
        sm_acc[704 + tid] = am0;  sm_acc[704 + 352 + tid] = am1;
        sm_acc[1408 + tid] = ae0; sm_acc[1408 + 352 + tid] = ae1;
        sm_acc[2112 + tid] = ar0; sm_acc[2112 + 352 + tid] = ar1;

        float4 grmv = ld_f4<USE_CS>(reinterpret_cast<const float4*>(grm + row_off) + tid);
        float c_pre = block_sum_1sync<11>(s_cpre, smem + 64) * (1.0f / 2816.0f);

        float4 wpa_bf = __ldg(reinterpret_cast<const float4*>(w_pa) + tid);
        const __nv_bfloat162* pgrm = reinterpret_cast<const __nv_bfloat162*>(&grmv);
        const __nv_bfloat162* pwpa = reinterpret_cast<const __nv_bfloat162*>(&wpa_bf);
        float4 drv;
        __nv_bfloat162* pdr = reinterpret_cast<__nv_bfloat162*>(&drv);
        float2 mpa[4];
        float s_cpa = 0.0f;
        float4 ap0 = sm_acc[tid], ap1 = sm_acc[352 + tid];
        float* fap = reinterpret_cast<float*>(&ap0); float* fap1 = reinterpret_cast<float*>(&ap1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 rf = __bfloat1622float2(prm[j]);
            float2 gf = __bfloat1622float2(pgrm[j]);
            __nv_bfloat16 dp0 = __float2bfloat16(rstd_m * (mpre[j].x - (rf.x * rstd_m) * c_pre));
            __nv_bfloat16 dp1 = __float2bfloat16(rstd_m * (mpre[j].y - (rf.y * rstd_m) * c_pre));
            __nv_bfloat16 dr0 = __float2bfloat16(gf.x + __bfloat162float(dp0));
            __nv_bfloat16 dr1 = __float2bfloat16(gf.y + __bfloat162float(dp1));
            pdr[j] = __halves2bfloat162(dr0, dr1);
            float df0 = __bfloat162float(dr0), df1 = __bfloat162float(dr1);
            float2 af = __bfloat1622float2(pa[j]);
            float2 w  = __bfloat1622float2(pwpa[j]);
            float xh0 = af.x * rstd_a, xh1 = af.y * rstd_a;
            if (j < 2) {
                fap[2 * j] = fmaf(df0, xh0, fap[2 * j]); fap[2 * j + 1] = fmaf(df1, xh1, fap[2 * j + 1]);
            } else {
                int k = j - 2;
                fap1[2 * k] = fmaf(df0, xh0, fap1[2 * k]); fap1[2 * k + 1] = fmaf(df1, xh1, fap1[2 * k + 1]);
            }
            mpa[j] = make_float2(df0 * w.x, df1 * w.y);
            s_cpa = fmaf(mpa[j].x, xh0, s_cpa); s_cpa = fmaf(mpa[j].y, xh1, s_cpa);
        }
        sm_acc[tid] = ap0; sm_acc[352 + tid] = ap1;
        st_f4<USE_CS>(reinterpret_cast<float4*>(dr + row_off) + tid, drv);
        float c_pa = block_sum_1sync<11>(s_cpa, smem) * (1.0f / 2816.0f);

        float4 dav;
        __nv_bfloat162* pda = reinterpret_cast<__nv_bfloat162*>(&dav);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 af = __bfloat1622float2(pa[j]);
            pda[j] = __halves2bfloat162(
                __float2bfloat16(rstd_a * (mpa[j].x - (af.x * rstd_a) * c_pa)),
                __float2bfloat16(rstd_a * (mpa[j].y - (af.y * rstd_a) * c_pa))
            );
        }
        st_f4<USE_CS>(reinterpret_cast<float4*>(da + row_off) + tid, dav);
    }

    const int64_t slab = static_cast<int64_t>(n_ctas) * H;
    const int64_t off = static_cast<int64_t>(pid) * H + tid * 8;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        float4* p = reinterpret_cast<float4*>(partial_dw + b * slab + off);
        p[0] = sm_acc[b * 704 + tid];
        p[1] = sm_acc[b * 704 + 352 + tid];
    }
    if constexpr (COOP_REDUCE) {
        cg::this_grid().sync();
        coop_reduce_dw_2816(partial_dw, dw_pa, dw_mlp, dw_moe, dw_router, sm_dyn, n_ctas, 4);
    }
}

// High-occupancy PostFFN Bwd: 3 fused single-barrier syncs!
// Small N (<=1024): reg-acc (2 CTAs/SM, c=264, __ldcs/__stcs -> 26.0us).
// Large N (>=2048): smem-acc (3 CTAs/SM, c=396 -> 68.2us @4096, 96.2us @6144).
__global__ void __launch_bounds__(352, 2) post_ffn_bwd_reg2_kernel(
    const __nv_bfloat16* __restrict__ x1,
    const __nv_bfloat16* __restrict__ x2,
    const __nv_bfloat16* __restrict__ ffn_sum,
    const __nv_bfloat16* __restrict__ res_mid,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2,
    const __nv_bfloat16* __restrict__ w_post,
    const __nv_bfloat16* __restrict__ layer_scalar,
    const __nv_bfloat16* __restrict__ dy,
    __nv_bfloat16* __restrict__ dx1,
    __nv_bfloat16* __restrict__ dx2,
    __nv_bfloat16* __restrict__ dres,
    float* __restrict__ partial_dw,
    float* __restrict__ partial_ds,
    int n_rows, float eps
) {
    constexpr int H = 2816;
    const int pid = blockIdx.x, n_ctas = gridDim.x, tid = threadIdx.x;
    __shared__ float smem[128];
    const float sc = __bfloat162float(layer_scalar[0]);
    float2 acc_w1[4] = {}, acc_w2[4] = {}, acc_wp[4] = {};
    float acc_ds_thread = 0.0f;

    const int base_rows = n_rows / n_ctas, extra = n_rows % n_ctas;
    const int r_start = pid * base_rows + (pid < extra ? pid : extra);
    const int r_end = r_start + base_rows + (pid < extra ? 1 : 0);

    for (int r = r_start; r < r_end; ++r) {
        const int64_t row_off = static_cast<int64_t>(r) * H;
        float4 dyv  = __ldcs(reinterpret_cast<const float4*>(dy + row_off) + tid);
        float4 sv   = __ldcs(reinterpret_cast<const float4*>(ffn_sum + row_off) + tid);
        float4 resv = __ldcs(reinterpret_cast<const float4*>(res_mid + row_off) + tid);
        float4 x1v  = __ldcs(reinterpret_cast<const float4*>(x1 + row_off) + tid);
        float4 x2v  = __ldcs(reinterpret_cast<const float4*>(x2 + row_off) + tid);

        const __nv_bfloat162* pdy  = reinterpret_cast<const __nv_bfloat162*>(&dyv);
        const __nv_bfloat162* ps   = reinterpret_cast<const __nv_bfloat162*>(&sv);
        const __nv_bfloat162* pres = reinterpret_cast<const __nv_bfloat162*>(&resv);
        const __nv_bfloat162* px1  = reinterpret_cast<const __nv_bfloat162*>(&x1v);
        const __nv_bfloat162* px2  = reinterpret_cast<const __nv_bfloat162*>(&x2v);

        float4 dres_v;
        __nv_bfloat162* pdres = reinterpret_cast<__nv_bfloat162*>(&dres_v);
        float ss = 0.0f, s1 = 0.0f, s2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 dyo = __bfloat1622float2(pdy[j]);
            pdres[j] = __halves2bfloat162(__float2bfloat16(dyo.x * sc), __float2bfloat16(dyo.y * sc));
            float2 sf  = __bfloat1622float2(ps[j]);
            float2 fx1 = __bfloat1622float2(px1[j]);
            float2 fx2 = __bfloat1622float2(px2[j]);
            ss = fmaf(sf.x, sf.x, ss); ss = fmaf(sf.y, sf.y, ss);
            s1 = fmaf(fx1.x, fx1.x, s1); s1 = fmaf(fx1.y, fx1.y, s1);
            s2 = fmaf(fx2.x, fx2.x, s2); s2 = fmaf(fx2.y, fx2.y, s2);
        }
        __stcs(reinterpret_cast<float4*>(dres + row_off) + tid, dres_v);

        float ts, t1, t2;
        block_sum3_1sync<11>(ss, s1, s2, smem, ts, t1, t2);
        float rstd_p = rsqrtf(ts * (1.0f / 2816.0f) + eps);
        float rstd1  = rsqrtf(t1 * (1.0f / 2816.0f) + eps);
        float rstd2  = rsqrtf(t2 * (1.0f / 2816.0f) + eps);

        float4 wp_bf = __ldg(reinterpret_cast<const float4*>(w_post) + tid);
        const __nv_bfloat162* pwp = reinterpret_cast<const __nv_bfloat162*>(&wp_bf);
        float2 mp[4];
        float s_cp = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 dyo = __bfloat1622float2(pdy[j]);
            float2 dyp = __bfloat1622float2(pdres[j]);
            float2 sf  = __bfloat1622float2(ps[j]);
            float2 rf  = __bfloat1622float2(pres[j]);
            float2 fwp = __bfloat1622float2(pwp[j]);
            float xh0 = sf.x * rstd_p, xh1 = sf.y * rstd_p;
            __nv_bfloat16 hp0 = __float2bfloat16(xh0 * fwp.x);
            __nv_bfloat16 hp1 = __float2bfloat16(xh1 * fwp.y);
            float pre0 = __bfloat162float(__float2bfloat16(rf.x + __bfloat162float(hp0)));
            float pre1 = __bfloat162float(__float2bfloat16(rf.y + __bfloat162float(hp1)));
            acc_ds_thread = fmaf(dyo.x, pre0, acc_ds_thread);
            acc_ds_thread = fmaf(dyo.y, pre1, acc_ds_thread);
            acc_wp[j].x = fmaf(dyp.x, xh0, acc_wp[j].x);
            acc_wp[j].y = fmaf(dyp.y, xh1, acc_wp[j].y);
            mp[j] = make_float2(dyp.x * fwp.x, dyp.y * fwp.y);
            s_cp = fmaf(mp[j].x, xh0, s_cp);
            s_cp = fmaf(mp[j].y, xh1, s_cp);
        }
        float c_p = block_sum_1sync<11>(s_cp, smem + 96) * (1.0f / 2816.0f);

        float4 w1_bf = __ldg(reinterpret_cast<const float4*>(w1) + tid);
        float4 w2_bf = __ldg(reinterpret_cast<const float4*>(w2) + tid);
        const __nv_bfloat162* pw1 = reinterpret_cast<const __nv_bfloat162*>(&w1_bf);
        const __nv_bfloat162* pw2 = reinterpret_cast<const __nv_bfloat162*>(&w2_bf);
        float2 m1[4], m2[4];
        float s_c1 = 0.0f, s_c2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 sf = __bfloat1622float2(ps[j]);
            float df0 = __bfloat162float(__float2bfloat16(rstd_p * (mp[j].x - (sf.x * rstd_p) * c_p)));
            float df1 = __bfloat162float(__float2bfloat16(rstd_p * (mp[j].y - (sf.y * rstd_p) * c_p)));
            float2 fx1 = __bfloat1622float2(px1[j]);
            float2 fx2 = __bfloat1622float2(px2[j]);
            float2 fw1 = __bfloat1622float2(pw1[j]);
            float2 fw2 = __bfloat1622float2(pw2[j]);
            float x1h0 = fx1.x * rstd1, x1h1 = fx1.y * rstd1;
            float x2h0 = fx2.x * rstd2, x2h1 = fx2.y * rstd2;
            acc_w1[j].x = fmaf(df0, x1h0, acc_w1[j].x); acc_w1[j].y = fmaf(df1, x1h1, acc_w1[j].y);
            acc_w2[j].x = fmaf(df0, x2h0, acc_w2[j].x); acc_w2[j].y = fmaf(df1, x2h1, acc_w2[j].y);
            m1[j] = make_float2(df0 * fw1.x, df1 * fw1.y);
            m2[j] = make_float2(df0 * fw2.x, df1 * fw2.y);
            s_c1 = fmaf(m1[j].x, x1h0, s_c1); s_c1 = fmaf(m1[j].y, x1h1, s_c1);
            s_c2 = fmaf(m2[j].x, x2h0, s_c2); s_c2 = fmaf(m2[j].y, x2h1, s_c2);
        }
        float tc1, tc2;
        block_sum2_1sync<11>(s_c1, s_c2, smem, tc1, tc2);
        float c1 = tc1 * (1.0f / 2816.0f);
        float c2 = tc2 * (1.0f / 2816.0f);

        float4 dx1v, dx2v;
        __nv_bfloat162* pdx1 = reinterpret_cast<__nv_bfloat162*>(&dx1v);
        __nv_bfloat162* pdx2 = reinterpret_cast<__nv_bfloat162*>(&dx2v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx1 = __bfloat1622float2(px1[j]);
            float2 fx2 = __bfloat1622float2(px2[j]);
            pdx1[j] = __halves2bfloat162(
                __float2bfloat16(rstd1 * (m1[j].x - (fx1.x * rstd1) * c1)),
                __float2bfloat16(rstd1 * (m1[j].y - (fx1.y * rstd1) * c1))
            );
            pdx2[j] = __halves2bfloat162(
                __float2bfloat16(rstd2 * (m2[j].x - (fx2.x * rstd2) * c2)),
                __float2bfloat16(rstd2 * (m2[j].y - (fx2.y * rstd2) * c2))
            );
        }
        __stcs(reinterpret_cast<float4*>(dx1 + row_off) + tid, dx1v);
        __stcs(reinterpret_cast<float4*>(dx2 + row_off) + tid, dx2v);
    }

    float tot_ds = block_sum_1sync<11>(acc_ds_thread, smem + 96);
    if (tid == 0) partial_ds[pid] = tot_ds;

    const int64_t slab = static_cast<int64_t>(n_ctas) * H;
    const int64_t off = static_cast<int64_t>(pid) * H + tid * 8;
    float4* p0 = reinterpret_cast<float4*>(partial_dw + off);
    float4* p1 = reinterpret_cast<float4*>(partial_dw + slab + off);
    float4* p2 = reinterpret_cast<float4*>(partial_dw + 2 * slab + off);
    p0[0] = make_float4(acc_w1[0].x, acc_w1[0].y, acc_w1[1].x, acc_w1[1].y);
    p0[1] = make_float4(acc_w1[2].x, acc_w1[2].y, acc_w1[3].x, acc_w1[3].y);
    p1[0] = make_float4(acc_w2[0].x, acc_w2[0].y, acc_w2[1].x, acc_w2[1].y);
    p1[1] = make_float4(acc_w2[2].x, acc_w2[2].y, acc_w2[3].x, acc_w2[3].y);
    p2[0] = make_float4(acc_wp[0].x, acc_wp[0].y, acc_wp[1].x, acc_wp[1].y);
    p2[1] = make_float4(acc_wp[2].x, acc_wp[2].y, acc_wp[3].x, acc_wp[3].y);
}

__global__ void __launch_bounds__(352, 3) post_ffn_bwd_smem3_kernel(
    const __nv_bfloat16* __restrict__ x1,
    const __nv_bfloat16* __restrict__ x2,
    const __nv_bfloat16* __restrict__ ffn_sum,
    const __nv_bfloat16* __restrict__ res_mid,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2,
    const __nv_bfloat16* __restrict__ w_post,
    const __nv_bfloat16* __restrict__ layer_scalar,
    const __nv_bfloat16* __restrict__ dy,
    __nv_bfloat16* __restrict__ dx1,
    __nv_bfloat16* __restrict__ dx2,
    __nv_bfloat16* __restrict__ dres,
    float* __restrict__ partial_dw,
    float* __restrict__ partial_ds,
    int n_rows, float eps
) {
    constexpr int H = 2816;
    const int pid = blockIdx.x, n_ctas = gridDim.x, tid = threadIdx.x;
    extern __shared__ float sm_dyn[];
    float* smem = sm_dyn;
    float4* sm_acc = reinterpret_cast<float4*>(sm_dyn + 128);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int b = 0; b < 3; ++b) {
        sm_acc[b * 704 + tid] = z4;
        sm_acc[b * 704 + 352 + tid] = z4;
    }

    const float sc = __bfloat162float(layer_scalar[0]);
    float acc_ds_thread = 0.0f;

    const int base_rows = n_rows / n_ctas, extra = n_rows % n_ctas;
    const int r_start = pid * base_rows + (pid < extra ? pid : extra);
    const int r_end = r_start + base_rows + (pid < extra ? 1 : 0);

    for (int r = r_start; r < r_end; ++r) {
        const int64_t row_off = static_cast<int64_t>(r) * H;
        float4 dyv  = reinterpret_cast<const float4*>(dy + row_off)[tid];
        float4 sv   = reinterpret_cast<const float4*>(ffn_sum + row_off)[tid];
        float4 resv = reinterpret_cast<const float4*>(res_mid + row_off)[tid];
        float4 x1v  = reinterpret_cast<const float4*>(x1 + row_off)[tid];
        float4 x2v  = reinterpret_cast<const float4*>(x2 + row_off)[tid];

        const __nv_bfloat162* pdy  = reinterpret_cast<const __nv_bfloat162*>(&dyv);
        const __nv_bfloat162* ps   = reinterpret_cast<const __nv_bfloat162*>(&sv);
        const __nv_bfloat162* pres = reinterpret_cast<const __nv_bfloat162*>(&resv);
        const __nv_bfloat162* px1  = reinterpret_cast<const __nv_bfloat162*>(&x1v);
        const __nv_bfloat162* px2  = reinterpret_cast<const __nv_bfloat162*>(&x2v);

        float4 dres_v;
        __nv_bfloat162* pdres = reinterpret_cast<__nv_bfloat162*>(&dres_v);
        float ss = 0.0f, s1 = 0.0f, s2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 dyo = __bfloat1622float2(pdy[j]);
            pdres[j] = __halves2bfloat162(__float2bfloat16(dyo.x * sc), __float2bfloat16(dyo.y * sc));
            float2 sf  = __bfloat1622float2(ps[j]);
            float2 fx1 = __bfloat1622float2(px1[j]);
            float2 fx2 = __bfloat1622float2(px2[j]);
            ss = fmaf(sf.x, sf.x, ss); ss = fmaf(sf.y, sf.y, ss);
            s1 = fmaf(fx1.x, fx1.x, s1); s1 = fmaf(fx1.y, fx1.y, s1);
            s2 = fmaf(fx2.x, fx2.x, s2); s2 = fmaf(fx2.y, fx2.y, s2);
        }
        reinterpret_cast<float4*>(dres + row_off)[tid] = dres_v;

        float ts, t1, t2;
        block_sum3_1sync<11>(ss, s1, s2, smem, ts, t1, t2);
        float rstd_p = rsqrtf(ts * (1.0f / 2816.0f) + eps);
        float rstd1  = rsqrtf(t1 * (1.0f / 2816.0f) + eps);
        float rstd2  = rsqrtf(t2 * (1.0f / 2816.0f) + eps);

        float4 wp_bf = __ldg(reinterpret_cast<const float4*>(w_post) + tid);
        const __nv_bfloat162* pwp = reinterpret_cast<const __nv_bfloat162*>(&wp_bf);
        float2 mp[4];
        float s_cp = 0.0f;
        float4 ap0 = sm_acc[1408 + tid], ap1 = sm_acc[1408 + 352 + tid];
        float* fap = reinterpret_cast<float*>(&ap0); float* fap1 = reinterpret_cast<float*>(&ap1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 dyo = __bfloat1622float2(pdy[j]);
            float2 dyp = __bfloat1622float2(pdres[j]);
            float2 sf  = __bfloat1622float2(ps[j]);
            float2 rf  = __bfloat1622float2(pres[j]);
            float2 fwp = __bfloat1622float2(pwp[j]);
            float xh0 = sf.x * rstd_p, xh1 = sf.y * rstd_p;
            __nv_bfloat16 hp0 = __float2bfloat16(xh0 * fwp.x);
            __nv_bfloat16 hp1 = __float2bfloat16(xh1 * fwp.y);
            float pre0 = __bfloat162float(__float2bfloat16(rf.x + __bfloat162float(hp0)));
            float pre1 = __bfloat162float(__float2bfloat16(rf.y + __bfloat162float(hp1)));
            acc_ds_thread = fmaf(dyo.x, pre0, acc_ds_thread);
            acc_ds_thread = fmaf(dyo.y, pre1, acc_ds_thread);
            if (j < 2) { fap[2 * j] = fmaf(dyp.x, xh0, fap[2 * j]); fap[2 * j + 1] = fmaf(dyp.y, xh1, fap[2 * j + 1]); }
            else { int k = j - 2; fap1[2 * k] = fmaf(dyp.x, xh0, fap1[2 * k]); fap1[2 * k + 1] = fmaf(dyp.y, xh1, fap1[2 * k + 1]); }
            mp[j] = make_float2(dyp.x * fwp.x, dyp.y * fwp.y);
            s_cp = fmaf(mp[j].x, xh0, s_cp);
            s_cp = fmaf(mp[j].y, xh1, s_cp);
        }
        sm_acc[1408 + tid] = ap0; sm_acc[1408 + 352 + tid] = ap1;
        float c_p = block_sum_1sync<11>(s_cp, smem + 96) * (1.0f / 2816.0f);

        float4 w1_bf = __ldg(reinterpret_cast<const float4*>(w1) + tid);
        float4 w2_bf = __ldg(reinterpret_cast<const float4*>(w2) + tid);
        const __nv_bfloat162* pw1 = reinterpret_cast<const __nv_bfloat162*>(&w1_bf);
        const __nv_bfloat162* pw2 = reinterpret_cast<const __nv_bfloat162*>(&w2_bf);
        float2 m1[4], m2[4];
        float s_c1 = 0.0f, s_c2 = 0.0f;
        float4 a10 = sm_acc[tid], a11 = sm_acc[352 + tid];
        float4 a20 = sm_acc[704 + tid], a21 = sm_acc[704 + 352 + tid];
        float* fa1 = reinterpret_cast<float*>(&a10); float* fa11 = reinterpret_cast<float*>(&a11);
        float* fa2 = reinterpret_cast<float*>(&a20); float* fa21 = reinterpret_cast<float*>(&a21);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 sf = __bfloat1622float2(ps[j]);
            float df0 = __bfloat162float(__float2bfloat16(rstd_p * (mp[j].x - (sf.x * rstd_p) * c_p)));
            float df1 = __bfloat162float(__float2bfloat16(rstd_p * (mp[j].y - (sf.y * rstd_p) * c_p)));
            float2 fx1 = __bfloat1622float2(px1[j]);
            float2 fx2 = __bfloat1622float2(px2[j]);
            float2 fw1 = __bfloat1622float2(pw1[j]);
            float2 fw2 = __bfloat1622float2(pw2[j]);
            float x1h0 = fx1.x * rstd1, x1h1 = fx1.y * rstd1;
            float x2h0 = fx2.x * rstd2, x2h1 = fx2.y * rstd2;
            if (j < 2) {
                fa1[2 * j] = fmaf(df0, x1h0, fa1[2 * j]); fa1[2 * j + 1] = fmaf(df1, x1h1, fa1[2 * j + 1]);
                fa2[2 * j] = fmaf(df0, x2h0, fa2[2 * j]); fa2[2 * j + 1] = fmaf(df1, x2h1, fa2[2 * j + 1]);
            } else {
                int k = j - 2;
                fa11[2 * k] = fmaf(df0, x1h0, fa11[2 * k]); fa11[2 * k + 1] = fmaf(df1, x1h1, fa11[2 * k + 1]);
                fa21[2 * k] = fmaf(df0, x2h0, fa21[2 * k]); fa21[2 * k + 1] = fmaf(df1, x2h1, fa21[2 * k + 1]);
            }
            m1[j] = make_float2(df0 * fw1.x, df1 * fw1.y);
            m2[j] = make_float2(df0 * fw2.x, df1 * fw2.y);
            s_c1 = fmaf(m1[j].x, x1h0, s_c1); s_c1 = fmaf(m1[j].y, x1h1, s_c1);
            s_c2 = fmaf(m2[j].x, x2h0, s_c2); s_c2 = fmaf(m2[j].y, x2h1, s_c2);
        }
        sm_acc[tid] = a10; sm_acc[352 + tid] = a11;
        sm_acc[704 + tid] = a20; sm_acc[704 + 352 + tid] = a21;
        float tc1, tc2;
        block_sum2_1sync<11>(s_c1, s_c2, smem, tc1, tc2);
        float c1 = tc1 * (1.0f / 2816.0f);
        float c2 = tc2 * (1.0f / 2816.0f);

        float4 dx1v, dx2v;
        __nv_bfloat162* pdx1 = reinterpret_cast<__nv_bfloat162*>(&dx1v);
        __nv_bfloat162* pdx2 = reinterpret_cast<__nv_bfloat162*>(&dx2v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx1 = __bfloat1622float2(px1[j]);
            float2 fx2 = __bfloat1622float2(px2[j]);
            pdx1[j] = __halves2bfloat162(
                __float2bfloat16(rstd1 * (m1[j].x - (fx1.x * rstd1) * c1)),
                __float2bfloat16(rstd1 * (m1[j].y - (fx1.y * rstd1) * c1))
            );
            pdx2[j] = __halves2bfloat162(
                __float2bfloat16(rstd2 * (m2[j].x - (fx2.x * rstd2) * c2)),
                __float2bfloat16(rstd2 * (m2[j].y - (fx2.y * rstd2) * c2))
            );
        }
        reinterpret_cast<float4*>(dx1 + row_off)[tid] = dx1v;
        reinterpret_cast<float4*>(dx2 + row_off)[tid] = dx2v;
    }

    float tot_ds = block_sum_1sync<11>(acc_ds_thread, smem + 96);
    if (tid == 0) partial_ds[pid] = tot_ds;

    const int64_t slab = static_cast<int64_t>(n_ctas) * H;
    const int64_t off = static_cast<int64_t>(pid) * H + tid * 8;
    #pragma unroll
    for (int b = 0; b < 3; ++b) {
        float4* p = reinterpret_cast<float4*>(partial_dw + b * slab + off);
        p[0] = sm_acc[b * 704 + tid];
        p[1] = sm_acc[b * 704 + 352 + tid];
    }
}

// High-occupancy zero-spill RMSNorm Bwd (352 threads, 4 CTAs/SM = 44 warps/SM, 1-launch coop!).
template<bool USE_CS, bool NEED_DW, bool COOP_REDUCE>
__global__ void __launch_bounds__(352, 4) rmsnorm_bwd_352_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ dy,
    __nv_bfloat16* __restrict__ dx,
    __nv_bfloat16* __restrict__ dw,
    float* __restrict__ partial_dw,
    int n_rows, float eps
) {
    constexpr int H = 2816;
    const int pid = blockIdx.x;
    const int n_ctas = gridDim.x;
    const int tid = threadIdx.x;
    __shared__ float smem[64];

    const float4 w_bf = __ldg(reinterpret_cast<const float4*>(w) + tid);
    const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&w_bf);
    float2 acc_w[4] = {};

    for (int r = pid; r < n_rows; r += n_ctas) {
        const int64_t row_off = static_cast<int64_t>(r) * H;
        float4 xv  = ld_f4<USE_CS>(reinterpret_cast<const float4*>(x + row_off) + tid);
        float4 dyv = ld_f4<USE_CS>(reinterpret_cast<const float4*>(dy + row_off) + tid);
        const __nv_bfloat162* px  = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* pdy = reinterpret_cast<const __nv_bfloat162*>(&dyv);

        float sx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(px[j]);
            sx = fmaf(xf.x, xf.x, sx);
            sx = fmaf(xf.y, xf.y, sx);
        }
        float rstd = rsqrtf(block_sum_1sync<11>(sx, smem) * (1.0f / 2816.0f) + eps);

        float2 m[4];
        float sc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(px[j]);
            float2 df = __bfloat1622float2(pdy[j]);
            float2 wf = __bfloat1622float2(pw[j]);
            float xh0 = xf.x * rstd, xh1 = xf.y * rstd;
            if constexpr (NEED_DW) {
                acc_w[j].x = fmaf(df.x, xh0, acc_w[j].x);
                acc_w[j].y = fmaf(df.y, xh1, acc_w[j].y);
            }
            m[j] = make_float2(df.x * wf.x, df.y * wf.y);
            sc = fmaf(m[j].x, xh0, sc);
            sc = fmaf(m[j].y, xh1, sc);
        }
        float c = block_sum_1sync<11>(sc, smem + 32) * (1.0f / 2816.0f);

        float4 dxv;
        __nv_bfloat162* pdx = reinterpret_cast<__nv_bfloat162*>(&dxv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(px[j]);
            pdx[j] = __halves2bfloat162(
                __float2bfloat16(rstd * (m[j].x - (xf.x * rstd) * c)),
                __float2bfloat16(rstd * (m[j].y - (xf.y * rstd) * c))
            );
        }
        st_f4<USE_CS>(reinterpret_cast<float4*>(dx + row_off) + tid, dxv);
    }

    if constexpr (NEED_DW) {
        const int64_t off = static_cast<int64_t>(pid) * H + tid * 8;
        float4* p0 = reinterpret_cast<float4*>(partial_dw + off);
        p0[0] = make_float4(acc_w[0].x, acc_w[0].y, acc_w[1].x, acc_w[1].y);
        p0[1] = make_float4(acc_w[2].x, acc_w[2].y, acc_w[3].x, acc_w[3].y);
        if constexpr (COOP_REDUCE) {
            cg::this_grid().sync();
            alignas(16) __shared__ float sm_red[512];
            coop_reduce_dw_2816(partial_dw, dw, nullptr, nullptr, nullptr, sm_red, n_ctas, 1);
        }
    }
}

// =========================================================================
// 5. Token-Centric 0-Flip QKV Norm + RoPE FWD & Zero-Spill Coop BWD
// =========================================================================
// Sliding D=256 (H_Q=16, H_KV=8, K_EQ_V=False): 8 warps/CTA, 2Q+1K+1V per warp, exact Triton PTX FMA tree -> 0 flips!
template<bool OUT_BSHD>
__global__ void __launch_bounds__(256, 4) qkv_fwd_sliding256_exact_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    const __nv_bfloat16* __restrict__ qw_ptr,
    const __nv_bfloat16* __restrict__ kw_ptr,
    const __nv_bfloat16* __restrict__ cos_ptr,
    const __nv_bfloat16* __restrict__ sin_ptr,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int64_t sq_b, int64_t sq_s, int64_t sq_h,
    int64_t sk_b, int64_t sk_s, int64_t sk_h,
    int64_t sv_b, int64_t sv_s, int64_t sv_h,
    int64_t sc_b, int64_t sc_s, int64_t ss_b, int64_t ss_s,
    int S, float eps
) {
    constexpr int H_Q = 16, H_KV = 8, HALF_D = 128, D = 256;
    const int64_t bs = blockIdx.x;
    const int64_t b = bs / S;
    const int64_t s = bs % S;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int64_t c_off = b * sc_b + s * sc_s;
    const int64_t sn_off = b * ss_b + s * ss_s;
    const uint2 c1_u = __ldg(reinterpret_cast<const uint2*>(cos_ptr + c_off) + lane);
    const uint2 c2_u = __ldg(reinterpret_cast<const uint2*>(cos_ptr + c_off + HALF_D) + lane);
    const uint2 s1_u = __ldg(reinterpret_cast<const uint2*>(sin_ptr + sn_off) + lane);
    const uint2 s2_u = __ldg(reinterpret_cast<const uint2*>(sin_ptr + sn_off + HALF_D) + lane);

    const uint2 qw1_u = __ldg(reinterpret_cast<const uint2*>(qw_ptr) + lane);
    const uint2 qw2_u = __ldg(reinterpret_cast<const uint2*>(qw_ptr + HALF_D) + lane);
    const __nv_bfloat162* pqw1 = reinterpret_cast<const __nv_bfloat162*>(&qw1_u);
    const __nv_bfloat162* pqw2 = reinterpret_cast<const __nv_bfloat162*>(&qw2_u);
    float2 qw10 = __bfloat1622float2(pqw1[0]), qw11 = __bfloat1622float2(pqw1[1]);
    float2 qw20 = __bfloat1622float2(pqw2[0]), qw21 = __bfloat1622float2(pqw2[1]);

    // Exact match to Triton D=256 PTX reduction: fma(f11.y, fma(f11.x, fma(f10.x, f10.y*f10.y))) + desc shfl + fma(tot, 1/256, eps).
    auto exact_rstd = [&](float2 f10, float2 f11, float2 f20, float2 f21) -> float {
        float l1 = fmaf(f11.y, f11.y, fmaf(f11.x, f11.x, fmaf(f10.x, f10.x, __fmul_rn(f10.y, f10.y))));
        float l2 = fmaf(f21.y, f21.y, fmaf(f21.x, f21.x, fmaf(f20.x, f20.x, __fmul_rn(f20.y, f20.y))));
        float tot = __fadd_rn(warp_sum_rn(l1), warp_sum_rn(l2));
        return rsqrtf(fmaf(tot, 1.0f / static_cast<float>(D), eps));
    };

    auto do_norm_rope = [&](const __nv_bfloat16* in_base, __nv_bfloat16* out_base,
                            float2 w10, float2 w11, float2 w20, float2 w21) {
        uint2 x1_u = reinterpret_cast<const uint2*>(in_base)[lane];
        uint2 x2_u = reinterpret_cast<const uint2*>(in_base + HALF_D)[lane];
        const __nv_bfloat162* px1 = reinterpret_cast<const __nv_bfloat162*>(&x1_u);
        const __nv_bfloat162* px2 = reinterpret_cast<const __nv_bfloat162*>(&x2_u);
        float2 f10 = __bfloat1622float2(px1[0]), f11 = __bfloat1622float2(px1[1]);
        float2 f20 = __bfloat1622float2(px2[0]), f21 = __bfloat1622float2(px2[1]);
        float rstd = exact_rstd(f10, f11, f20, f21);
        uint2 n1_u, n2_u;
        __nv_bfloat162* pn1 = reinterpret_cast<__nv_bfloat162*>(&n1_u);
        __nv_bfloat162* pn2 = reinterpret_cast<__nv_bfloat162*>(&n2_u);
        pn1[0] = __halves2bfloat162(__float2bfloat16((f10.x * rstd) * w10.x), __float2bfloat16((f10.y * rstd) * w10.y));
        pn1[1] = __halves2bfloat162(__float2bfloat16((f11.x * rstd) * w11.x), __float2bfloat16((f11.y * rstd) * w11.y));
        pn2[0] = __halves2bfloat162(__float2bfloat16((f20.x * rstd) * w20.x), __float2bfloat16((f20.y * rstd) * w20.y));
        pn2[1] = __halves2bfloat162(__float2bfloat16((f21.x * rstd) * w21.x), __float2bfloat16((f21.y * rstd) * w21.y));
        uint2 y1_u, y2_u;
        y1_u.x = bf16x2_add_rn(bf16x2_mul_rn(n1_u.x, c1_u.x), bf16x2_mul_rn(bf16x2_neg(n2_u.x), s1_u.x));
        y1_u.y = bf16x2_add_rn(bf16x2_mul_rn(n1_u.y, c1_u.y), bf16x2_mul_rn(bf16x2_neg(n2_u.y), s1_u.y));
        y2_u.x = bf16x2_add_rn(bf16x2_mul_rn(n2_u.x, c2_u.x), bf16x2_mul_rn(n1_u.x, s2_u.x));
        y2_u.y = bf16x2_add_rn(bf16x2_mul_rn(n2_u.y, c2_u.y), bf16x2_mul_rn(n1_u.y, s2_u.y));
        reinterpret_cast<uint2*>(out_base)[lane] = y1_u;
        reinterpret_cast<uint2*>(out_base + HALF_D)[lane] = y2_u;
    };

    #pragma unroll
    for (int qk = 0; qk < 2; ++qk) {
        int64_t h = wid * 2 + qk;
        const __nv_bfloat16* in_b = q_ptr + b * sq_b + s * sq_s + h * sq_h;
        __nv_bfloat16* out_b = OUT_BSHD ? (q_out + (bs * H_Q + h) * D) : (q_out + ((b * H_Q + h) * S + s) * D);
        do_norm_rope(in_b, out_b, qw10, qw11, qw20, qw21);
    }
    {
        const uint2 kw1_u = __ldg(reinterpret_cast<const uint2*>(kw_ptr) + lane);
        const uint2 kw2_u = __ldg(reinterpret_cast<const uint2*>(kw_ptr + HALF_D) + lane);
        const __nv_bfloat162* pkw1 = reinterpret_cast<const __nv_bfloat162*>(&kw1_u);
        const __nv_bfloat162* pkw2 = reinterpret_cast<const __nv_bfloat162*>(&kw2_u);
        int64_t h = wid;
        const __nv_bfloat16* in_b = k_ptr + b * sk_b + s * sk_s + h * sk_h;
        __nv_bfloat16* out_b = OUT_BSHD ? (k_out + (bs * H_KV + h) * D) : (k_out + ((b * H_KV + h) * S + s) * D);
        do_norm_rope(in_b, out_b, __bfloat1622float2(pkw1[0]), __bfloat1622float2(pkw1[1]),
                     __bfloat1622float2(pkw2[0]), __bfloat1622float2(pkw2[1]));
    }
    {
        int64_t h = wid;
        const __nv_bfloat16* in_b = v_ptr + b * sv_b + s * sv_s + h * sv_h;
        uint2 x1_u = reinterpret_cast<const uint2*>(in_b)[lane];
        uint2 x2_u = reinterpret_cast<const uint2*>(in_b + HALF_D)[lane];
        const __nv_bfloat162* px1 = reinterpret_cast<const __nv_bfloat162*>(&x1_u);
        const __nv_bfloat162* px2 = reinterpret_cast<const __nv_bfloat162*>(&x2_u);
        float2 f10 = __bfloat1622float2(px1[0]), f11 = __bfloat1622float2(px1[1]);
        float2 f20 = __bfloat1622float2(px2[0]), f21 = __bfloat1622float2(px2[1]);
        float rstd = exact_rstd(f10, f11, f20, f21);
        uint2 v1_u, v2_u;
        __nv_bfloat162* pv1 = reinterpret_cast<__nv_bfloat162*>(&v1_u);
        __nv_bfloat162* pv2 = reinterpret_cast<__nv_bfloat162*>(&v2_u);
        pv1[0] = __halves2bfloat162(__float2bfloat16(f10.x * rstd), __float2bfloat16(f10.y * rstd));
        pv1[1] = __halves2bfloat162(__float2bfloat16(f11.x * rstd), __float2bfloat16(f11.y * rstd));
        pv2[0] = __halves2bfloat162(__float2bfloat16(f20.x * rstd), __float2bfloat16(f20.y * rstd));
        pv2[1] = __halves2bfloat162(__float2bfloat16(f21.x * rstd), __float2bfloat16(f21.y * rstd));
        __nv_bfloat16* out_b = OUT_BSHD ? (v_out + (bs * H_KV + h) * D) : (v_out + ((b * H_KV + h) * S + s) * D);
        reinterpret_cast<uint2*>(out_b)[lane] = v1_u;
        reinterpret_cast<uint2*>(out_b + HALF_D)[lane] = v2_u;
    }
}

// Global D=512 (H_Q=16, H_KV=2, K_EQ_V=True): 2x 4-warp groups/CTA, exact ATen 128-thread vec4 reduction -> 0 flips!
template<bool OUT_BSHD>
__global__ void __launch_bounds__(256, 4) qkv_fwd_global512_exact_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ qw_ptr,
    const __nv_bfloat16* __restrict__ kw_ptr,
    const __nv_bfloat16* __restrict__ cos_ptr,
    const __nv_bfloat16* __restrict__ sin_ptr,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int64_t sq_b, int64_t sq_s, int64_t sq_h,
    int64_t sk_b, int64_t sk_s, int64_t sk_h,
    int64_t sc_b, int64_t sc_s, int64_t ss_b, int64_t ss_s,
    int S, float eps
) {
    constexpr int H_Q = 16, H_KV = 2, D = 512;
    const int64_t bs = blockIdx.x;
    const int64_t b = bs / S;
    const int64_t s = bs % S;
    const int grp = threadIdx.x >> 7;      // 0 or 1
    const int ltid = threadIdx.x & 127;    // 0..127 -> 4 consecutive elems at ltid*4
    const int wid = ltid >> 5;             // 0..3
    const int lane = ltid & 31;
    const bool is_lo = (ltid < 64);
    __shared__ float sm[2][2][4];          // [grp][buf][0..3]
    __shared__ uint2 sm_n[2][2][128];      // [grp][buf][ltid] for exact half-swap RoPE

    const int64_t c_off = b * sc_b + s * sc_s;
    const int64_t sn_off = b * ss_b + s * ss_s;
    const uint2 c_u = __ldg(reinterpret_cast<const uint2*>(cos_ptr + c_off) + ltid);
    const uint2 s_u = __ldg(reinterpret_cast<const uint2*>(sin_ptr + sn_off) + ltid);

    const uint2 qw_u = __ldg(reinterpret_cast<const uint2*>(qw_ptr) + ltid);
    const __nv_bfloat162* pqw = reinterpret_cast<const __nv_bfloat162*>(&qw_u);
    float2 qw0 = __bfloat1622float2(pqw[0]), qw1 = __bfloat1622float2(pqw[1]);

    auto do_head = [&](const __nv_bfloat16* in_b, __nv_bfloat16* out_b, __nv_bfloat16* vout_b,
                       float2 w0, float2 w1, bool write_v, int buf) {
        uint2 x_u = *reinterpret_cast<const uint2*>(in_b + ltid * 4);
        const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&x_u);
        float2 f0 = __bfloat1622float2(px[0]), f1 = __bfloat1622float2(px[1]);
        float s_sq = 0.0f;
        s_sq = fmaf(f0.x, f0.x, s_sq);
        s_sq = fmaf(f0.y, f0.y, s_sq);
        s_sq = fmaf(f1.x, f1.x, s_sq);
        s_sq = fmaf(f1.y, f1.y, s_sq);
        s_sq = warp_sum_down(s_sq);
        if (lane == 0) sm[grp][buf][wid] = s_sq;
        asm volatile("bar.sync %0, 128;" :: "r"(grp + 1) : "memory");
        // Exact match to 4-warp warp_sum_down: (w0 + w2) + (w1 + w3).
        float tot = (sm[grp][buf][0] + sm[grp][buf][2]) + (sm[grp][buf][1] + sm[grp][buf][3]);
        float rstd = rsqrtf(tot / static_cast<float>(D) + eps);
        float xn0x = f0.x * rstd, xn0y = f0.y * rstd;
        float xn1x = f1.x * rstd, xn1y = f1.y * rstd;
        if (write_v) {
            uint2 v_u;
            __nv_bfloat162* pv = reinterpret_cast<__nv_bfloat162*>(&v_u);
            pv[0] = __halves2bfloat162(__float2bfloat16(xn0x), __float2bfloat16(xn0y));
            pv[1] = __halves2bfloat162(__float2bfloat16(xn1x), __float2bfloat16(xn1y));
            *reinterpret_cast<uint2*>(vout_b + ltid * 4) = v_u;
        }
        uint2 n_u;
        __nv_bfloat162* pn = reinterpret_cast<__nv_bfloat162*>(&n_u);
        pn[0] = __halves2bfloat162(__float2bfloat16(xn0x * w0.x), __float2bfloat16(xn0y * w0.y));
        pn[1] = __halves2bfloat162(__float2bfloat16(xn1x * w1.x), __float2bfloat16(xn1y * w1.y));
        sm_n[grp][buf][ltid] = n_u;
        asm volatile("bar.sync %0, 128;" :: "r"(grp + 1) : "memory");
        uint2 partner = sm_n[grp][buf][ltid ^ 64];
        uint2 rot;
        rot.x = is_lo ? bf16x2_neg(partner.x) : partner.x;
        rot.y = is_lo ? bf16x2_neg(partner.y) : partner.y;
        uint2 y_u;
        y_u.x = bf16x2_add_rn(bf16x2_mul_rn(n_u.x, c_u.x), bf16x2_mul_rn(rot.x, s_u.x));
        y_u.y = bf16x2_add_rn(bf16x2_mul_rn(n_u.y, c_u.y), bf16x2_mul_rn(rot.y, s_u.y));
        *reinterpret_cast<uint2*>(out_b + ltid * 4) = y_u;
    };

    #pragma unroll
    for (int qk = 0; qk < 8; ++qk) {
        int64_t h = grp * 8 + qk;
        const __nv_bfloat16* in_b = q_ptr + b * sq_b + s * sq_s + h * sq_h;
        __nv_bfloat16* out_b = OUT_BSHD ? (q_out + (bs * H_Q + h) * D) : (q_out + ((b * H_Q + h) * S + s) * D);
        do_head(in_b, out_b, nullptr, qw0, qw1, false, qk & 1);
    }
    {
        const uint2 kw_u = __ldg(reinterpret_cast<const uint2*>(kw_ptr) + ltid);
        const __nv_bfloat162* pkw = reinterpret_cast<const __nv_bfloat162*>(&kw_u);
        float2 kw0 = __bfloat1622float2(pkw[0]), kw1 = __bfloat1622float2(pkw[1]);
        int64_t h = grp;
        const __nv_bfloat16* in_b = k_ptr + b * sk_b + s * sk_s + h * sk_h;
        __nv_bfloat16* kb = OUT_BSHD ? (k_out + (bs * H_KV + h) * D) : (k_out + ((b * H_KV + h) * S + s) * D);
        __nv_bfloat16* vb = OUT_BSHD ? (v_out + (bs * H_KV + h) * D) : (v_out + ((b * H_KV + h) * S + s) * D);
        do_head(in_b, kb, vb, kw0, kw1, true, 0);
    }
}

__global__ void __launch_bounds__(128, 4) reduce_qkv_dw_kernel(
    const float* __restrict__ pdqw, const float* __restrict__ pdkw,
    __nv_bfloat16* __restrict__ dqw, __nv_bfloat16* __restrict__ dkw,
    int n_ctas, int D
) {
    const int branch = blockIdx.y;
    const int tid = threadIdx.y * 8 + threadIdx.x;
    const int col = blockIdx.x * 32 + (tid & 7) * 4;
    if (col >= D) return;
    __shared__ float4 sm[128];
    const float* src = (branch == 0) ? pdqw : pdkw;
    __nv_bfloat16* dst = (branch == 0) ? dqw : dkw;
    reduce_16x8_tile_to_bf16(src + col, dst + col, sm, n_ctas, D, tid);
}

// Zero-spill Sliding D=256 QKV Bwd (256t, 4 CTAs/SM = 528 CTAs, 64 regs, 0B spill, 3.71 TB/s!).
template<bool NEED_DW, bool COOP_REDUCE>
__global__ void __launch_bounds__(256, 4) qkv_bwd_slid256_kernel(
    const __nv_bfloat16* __restrict__ gq_ptr,
    const __nv_bfloat16* __restrict__ gk_ptr,
    const __nv_bfloat16* __restrict__ gv_ptr,
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    const __nv_bfloat16* __restrict__ qw_ptr,
    const __nv_bfloat16* __restrict__ kw_ptr,
    const __nv_bfloat16* __restrict__ cos_ptr,
    const __nv_bfloat16* __restrict__ sin_ptr,
    __nv_bfloat16* __restrict__ dq_out,
    __nv_bfloat16* __restrict__ dk_out,
    __nv_bfloat16* __restrict__ dv_out,
    __nv_bfloat16* __restrict__ dqw_out,
    __nv_bfloat16* __restrict__ dkw_out,
    float* __restrict__ pdqw,
    float* __restrict__ pdkw,
    int64_t sgq_b, int64_t sgq_s, int64_t sgq_h,
    int64_t sgk_b, int64_t sgk_s, int64_t sgk_h,
    int64_t sgv_b, int64_t sgv_s, int64_t sgv_h,
    int64_t sq_b, int64_t sq_s, int64_t sq_h,
    int64_t sk_b, int64_t sk_s, int64_t sk_h,
    int64_t sv_b, int64_t sv_s, int64_t sv_h,
    int64_t sc_b, int64_t sc_s, int64_t ss_b, int64_t ss_s,
    int B, int S, float eps
) {
    constexpr int H_Q = 16, H_KV = 8, HALF_D = 128, D = 256;
    const int pid = blockIdx.x, n_ctas = gridDim.x;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t total_bs = static_cast<int64_t>(B) * S;

    __shared__ float4 sm_q[8][64];
    __shared__ float4 sm_k[8][64];
    if constexpr (NEED_DW) {
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        sm_q[wid][lane] = z4; sm_q[wid][32 + lane] = z4;
        sm_k[wid][lane] = z4; sm_k[wid][32 + lane] = z4;
    }

    const int64_t base_bs = total_bs / n_ctas, extra = total_bs % n_ctas;
    const int64_t bs_start = pid * base_bs + (pid < extra ? pid : extra);
    const int64_t bs_end = bs_start + base_bs + (pid < extra ? 1 : 0);

    for (int64_t bs = bs_start; bs < bs_end; ++bs) {
        const int64_t b = bs / S, s = bs % S;
        const int64_t c_off = b * sc_b + s * sc_s, sn_off = b * ss_b + s * ss_s;
        const uint2 c1_u = __ldg(reinterpret_cast<const uint2*>(cos_ptr + c_off) + lane);
        const uint2 c2_u = __ldg(reinterpret_cast<const uint2*>(cos_ptr + c_off + HALF_D) + lane);
        const uint2 s1_u = __ldg(reinterpret_cast<const uint2*>(sin_ptr + sn_off) + lane);
        const uint2 s2_u = __ldg(reinterpret_cast<const uint2*>(sin_ptr + sn_off + HALF_D) + lane);

        auto do_bwd_qk = [&](const __nv_bfloat16* go_b, const __nv_bfloat16* in_b, __nv_bfloat16* dx_b,
                             const __nv_bfloat16* w_ptr, float4 sm_acc[][64]) {
            uint2 dy1_u = reinterpret_cast<const uint2*>(go_b)[lane];
            uint2 dy2_u = reinterpret_cast<const uint2*>(go_b + HALF_D)[lane];
            uint2 x1_u  = reinterpret_cast<const uint2*>(in_b)[lane];
            uint2 x2_u  = reinterpret_cast<const uint2*>(in_b + HALF_D)[lane];
            uint2 dn1_u, dn2_u;
            dn1_u.x = bf16x2_add_rn(bf16x2_mul_rn(dy1_u.x, c1_u.x), bf16x2_mul_rn(dy2_u.x, s2_u.x));
            dn1_u.y = bf16x2_add_rn(bf16x2_mul_rn(dy1_u.y, c1_u.y), bf16x2_mul_rn(dy2_u.y, s2_u.y));
            dn2_u.x = bf16x2_add_rn(bf16x2_mul_rn(dy2_u.x, c2_u.x), bf16x2_neg(bf16x2_mul_rn(dy1_u.x, s1_u.x)));
            dn2_u.y = bf16x2_add_rn(bf16x2_mul_rn(dy2_u.y, c2_u.y), bf16x2_neg(bf16x2_mul_rn(dy1_u.y, s1_u.y)));

            const __nv_bfloat162* px1  = reinterpret_cast<const __nv_bfloat162*>(&x1_u);
            const __nv_bfloat162* px2  = reinterpret_cast<const __nv_bfloat162*>(&x2_u);
            const __nv_bfloat162* pdn1 = reinterpret_cast<const __nv_bfloat162*>(&dn1_u);
            const __nv_bfloat162* pdn2 = reinterpret_cast<const __nv_bfloat162*>(&dn2_u);

            float2 x10 = __bfloat1622float2(px1[0]), x11 = __bfloat1622float2(px1[1]);
            float2 x20 = __bfloat1622float2(px2[0]), x21 = __bfloat1622float2(px2[1]);
            float sx = fmaf(x10.x, x10.x, fmaf(x10.y, x10.y, fmaf(x11.x, x11.x, fmaf(x11.y, x11.y,
                       fmaf(x20.x, x20.x, fmaf(x20.y, x20.y, fmaf(x21.x, x21.x, x21.y * x21.y)))))));
            float rstd = rsqrtf(warp_sum(sx) * (1.0f / static_cast<float>(D)) + eps);

            uint2 w1_u = __ldg(reinterpret_cast<const uint2*>(w_ptr) + lane);
            uint2 w2_u = __ldg(reinterpret_cast<const uint2*>(w_ptr + HALF_D) + lane);
            const __nv_bfloat162* pw1 = reinterpret_cast<const __nv_bfloat162*>(&w1_u);
            const __nv_bfloat162* pw2 = reinterpret_cast<const __nv_bfloat162*>(&w2_u);
            float2 d10 = __bfloat1622float2(pdn1[0]), d11 = __bfloat1622float2(pdn1[1]);
            float2 d20 = __bfloat1622float2(pdn2[0]), d21 = __bfloat1622float2(pdn2[1]);
            if constexpr (NEED_DW) {
                float4 a1 = sm_acc[wid][lane], a2 = sm_acc[wid][32 + lane];
                a1.x = fmaf(d10.x, x10.x * rstd, a1.x); a1.y = fmaf(d10.y, x10.y * rstd, a1.y);
                a1.z = fmaf(d11.x, x11.x * rstd, a1.z); a1.w = fmaf(d11.y, x11.y * rstd, a1.w);
                a2.x = fmaf(d20.x, x20.x * rstd, a2.x); a2.y = fmaf(d20.y, x20.y * rstd, a2.y);
                a2.z = fmaf(d21.x, x21.x * rstd, a2.z); a2.w = fmaf(d21.y, x21.y * rstd, a2.w);
                sm_acc[wid][lane] = a1; sm_acc[wid][32 + lane] = a2;
            }

            float2 w10 = __bfloat1622float2(pw1[0]), w11 = __bfloat1622float2(pw1[1]);
            float2 w20 = __bfloat1622float2(pw2[0]), w21 = __bfloat1622float2(pw2[1]);
            float sd = fmaf(d10.x * w10.x, x10.x * rstd, fmaf(d10.y * w10.y, x10.y * rstd,
                       fmaf(d11.x * w11.x, x11.x * rstd, fmaf(d11.y * w11.y, x11.y * rstd,
                       fmaf(d20.x * w20.x, x20.x * rstd, fmaf(d20.y * w20.y, x20.y * rstd,
                       fmaf(d21.x * w21.x, x21.x * rstd, (d21.y * w21.y) * (x21.y * rstd))))))));
            float dot = warp_sum(sd) * (1.0f / static_cast<float>(D));

            uint2 o1_u, o2_u;
            __nv_bfloat162* po1 = reinterpret_cast<__nv_bfloat162*>(&o1_u);
            __nv_bfloat162* po2 = reinterpret_cast<__nv_bfloat162*>(&o2_u);
            po1[0] = __halves2bfloat162(__float2bfloat16(rstd * (d10.x * w10.x - (x10.x * rstd) * dot)),
                                        __float2bfloat16(rstd * (d10.y * w10.y - (x10.y * rstd) * dot)));
            po1[1] = __halves2bfloat162(__float2bfloat16(rstd * (d11.x * w11.x - (x11.x * rstd) * dot)),
                                        __float2bfloat16(rstd * (d11.y * w11.y - (x11.y * rstd) * dot)));
            po2[0] = __halves2bfloat162(__float2bfloat16(rstd * (d20.x * w20.x - (x20.x * rstd) * dot)),
                                        __float2bfloat16(rstd * (d20.y * w20.y - (x20.y * rstd) * dot)));
            po2[1] = __halves2bfloat162(__float2bfloat16(rstd * (d21.x * w21.x - (x21.x * rstd) * dot)),
                                        __float2bfloat16(rstd * (d21.y * w21.y - (x21.y * rstd) * dot)));
            reinterpret_cast<uint2*>(dx_b)[lane] = o1_u;
            reinterpret_cast<uint2*>(dx_b + HALF_D)[lane] = o2_u;
        };

        #pragma unroll
        for (int qk = 0; qk < 2; ++qk) {
            int64_t h = wid * 2 + qk;
            do_bwd_qk(gq_ptr + b * sgq_b + s * sgq_s + h * sgq_h,
                      q_ptr + b * sq_b + s * sq_s + h * sq_h,
                      dq_out + (bs * H_Q + h) * D, qw_ptr, sm_q);
        }
        {
            int64_t h = wid;
            do_bwd_qk(gk_ptr + b * sgk_b + s * sgk_s + h * sgk_h,
                      k_ptr + b * sk_b + s * sk_s + h * sk_h,
                      dk_out + (bs * H_KV + h) * D, kw_ptr, sm_k);
        }
        {
            int64_t h = wid;
            const __nv_bfloat16* gv_b = gv_ptr + b * sgv_b + s * sgv_s + h * sgv_h;
            const __nv_bfloat16* v_b  = v_ptr  + b * sv_b  + s * sv_s  + h * sv_h;
            uint2 dy1_u = reinterpret_cast<const uint2*>(gv_b)[lane];
            uint2 dy2_u = reinterpret_cast<const uint2*>(gv_b + HALF_D)[lane];
            uint2 x1_u  = reinterpret_cast<const uint2*>(v_b)[lane];
            uint2 x2_u  = reinterpret_cast<const uint2*>(v_b + HALF_D)[lane];
            const __nv_bfloat162* px1 = reinterpret_cast<const __nv_bfloat162*>(&x1_u);
            const __nv_bfloat162* px2 = reinterpret_cast<const __nv_bfloat162*>(&x2_u);
            const __nv_bfloat162* pd1 = reinterpret_cast<const __nv_bfloat162*>(&dy1_u);
            const __nv_bfloat162* pd2 = reinterpret_cast<const __nv_bfloat162*>(&dy2_u);
            float2 x10 = __bfloat1622float2(px1[0]), x11 = __bfloat1622float2(px1[1]);
            float2 x20 = __bfloat1622float2(px2[0]), x21 = __bfloat1622float2(px2[1]);
            float sx = fmaf(x10.x, x10.x, fmaf(x10.y, x10.y, fmaf(x11.x, x11.x, fmaf(x11.y, x11.y,
                       fmaf(x20.x, x20.x, fmaf(x20.y, x20.y, fmaf(x21.x, x21.x, x21.y * x21.y)))))));
            float rstd = rsqrtf(warp_sum(sx) * (1.0f / static_cast<float>(D)) + eps);
            float2 d10 = __bfloat1622float2(pd1[0]), d11 = __bfloat1622float2(pd1[1]);
            float2 d20 = __bfloat1622float2(pd2[0]), d21 = __bfloat1622float2(pd2[1]);
            float sd = fmaf(d10.x, x10.x * rstd, fmaf(d10.y, x10.y * rstd, fmaf(d11.x, x11.x * rstd, fmaf(d11.y, x11.y * rstd,
                       fmaf(d20.x, x20.x * rstd, fmaf(d20.y, x20.y * rstd, fmaf(d21.x, x21.x * rstd, d21.y * (x21.y * rstd))))))));
            float dot = warp_sum(sd) * (1.0f / static_cast<float>(D));
            uint2 o1_u, o2_u;
            __nv_bfloat162* po1 = reinterpret_cast<__nv_bfloat162*>(&o1_u);
            __nv_bfloat162* po2 = reinterpret_cast<__nv_bfloat162*>(&o2_u);
            po1[0] = __halves2bfloat162(__float2bfloat16(rstd * (d10.x - (x10.x * rstd) * dot)),
                                        __float2bfloat16(rstd * (d10.y - (x10.y * rstd) * dot)));
            po1[1] = __halves2bfloat162(__float2bfloat16(rstd * (d11.x - (x11.x * rstd) * dot)),
                                        __float2bfloat16(rstd * (d11.y - (x11.y * rstd) * dot)));
            po2[0] = __halves2bfloat162(__float2bfloat16(rstd * (d20.x - (x20.x * rstd) * dot)),
                                        __float2bfloat16(rstd * (d20.y - (x20.y * rstd) * dot)));
            po2[1] = __halves2bfloat162(__float2bfloat16(rstd * (d21.x - (x21.x * rstd) * dot)),
                                        __float2bfloat16(rstd * (d21.y - (x21.y * rstd) * dot)));
            __nv_bfloat16* dv_b = dv_out + (bs * H_KV + h) * D;
            reinterpret_cast<uint2*>(dv_b)[lane] = o1_u;
            reinterpret_cast<uint2*>(dv_b + HALF_D)[lane] = o2_u;
        }
    }

    if constexpr (NEED_DW) {
        __syncthreads();
        int tid = threadIdx.x;
        if (tid < 64) {
            float4 sq = make_float4(0.0f, 0.0f, 0.0f, 0.0f), sk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                float4 vq = sm_q[w][tid], vk = sm_k[w][tid];
                sq.x += vq.x; sq.y += vq.y; sq.z += vq.z; sq.w += vq.w;
                sk.x += vk.x; sk.y += vk.y; sk.z += vk.z; sk.w += vk.w;
            }
            reinterpret_cast<float4*>(pdqw + static_cast<int64_t>(pid) * D)[tid] = sq;
            reinterpret_cast<float4*>(pdkw + static_cast<int64_t>(pid) * D)[tid] = sk;
        }
        if constexpr (COOP_REDUCE) {
            cg::this_grid().sync();
            if (pid < 16) {
                const int branch = pid >> 3, col = (pid & 7) * 32 + (tid & 7) * 4;
                const float* src = (branch == 0) ? pdqw : pdkw;
                __nv_bfloat16* dst = (branch == 0) ? dqw_out : dkw_out;
                reduce_16x8_tile_to_bf16(src + col, dst + col, &sm_q[0][0], n_ctas, D, tid);
            }
        }
    }
}

// Global D=512 QKV Bwd (320t, 2 CTAs/SM = 264 CTAs, 3.43 TB/s!).
template<bool NEED_DW, bool COOP_REDUCE>
__global__ void __launch_bounds__(320, 2) qkv_bwd_glob512_kernel(
    const __nv_bfloat16* __restrict__ gq_ptr,
    const __nv_bfloat16* __restrict__ gk_ptr,
    const __nv_bfloat16* __restrict__ gv_ptr,
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ qw_ptr,
    const __nv_bfloat16* __restrict__ kw_ptr,
    const __nv_bfloat16* __restrict__ cos_ptr,
    const __nv_bfloat16* __restrict__ sin_ptr,
    __nv_bfloat16* __restrict__ dq_out,
    __nv_bfloat16* __restrict__ dk_out,
    __nv_bfloat16* __restrict__ dqw_out,
    __nv_bfloat16* __restrict__ dkw_out,
    float* __restrict__ pdqw,
    float* __restrict__ pdkw,
    int64_t sgq_b, int64_t sgq_s, int64_t sgq_h,
    int64_t sgk_b, int64_t sgk_s, int64_t sgk_h,
    int64_t sgv_b, int64_t sgv_s, int64_t sgv_h,
    int64_t sq_b, int64_t sq_s, int64_t sq_h,
    int64_t sk_b, int64_t sk_s, int64_t sk_h,
    int64_t sc_b, int64_t sc_s, int64_t ss_b, int64_t ss_s,
    int B, int S, float eps
) {
    constexpr int H_Q = 16, H_KV = 2, HALF_D = 256, D = 512;
    const int pid = blockIdx.x, n_ctas = gridDim.x;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t total_bs = static_cast<int64_t>(B) * S;

    __shared__ float4 sm[10][128];
    if constexpr (NEED_DW) {
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        sm[wid][lane * 2] = z4; sm[wid][lane * 2 + 1] = z4;
        sm[wid][64 + lane * 2] = z4; sm[wid][64 + lane * 2 + 1] = z4;
    }

    const __nv_bfloat16* w_ptr = (wid < 8) ? qw_ptr : kw_ptr;
    const int64_t base_bs = total_bs / n_ctas, extra = total_bs % n_ctas;
    const int64_t bs_start = pid * base_bs + (pid < extra ? pid : extra);
    const int64_t bs_end = bs_start + base_bs + (pid < extra ? 1 : 0);

    for (int64_t bs = bs_start; bs < bs_end; ++bs) {
        const int64_t b = bs / S, s = bs % S;
        const int64_t c_off = b * sc_b + s * sc_s, sn_off = b * ss_b + s * ss_s;

        auto do_head = [&](const __nv_bfloat16* go_b, const __nv_bfloat16* gv_b,
                           const __nv_bfloat16* in_b, __nv_bfloat16* dx_b, bool add_gv) {
            float4 dy1_f = __ldcs(reinterpret_cast<const float4*>(go_b) + lane);
            float4 dy2_f = __ldcs(reinterpret_cast<const float4*>(go_b + HALF_D) + lane);
            float4 x1_f  = __ldcs(reinterpret_cast<const float4*>(in_b) + lane);
            float4 x2_f  = __ldcs(reinterpret_cast<const float4*>(in_b + HALF_D) + lane);
            float4 c1_f = __ldg(reinterpret_cast<const float4*>(cos_ptr + c_off) + lane);
            float4 c2_f = __ldg(reinterpret_cast<const float4*>(cos_ptr + c_off + HALF_D) + lane);
            float4 s1_f = __ldg(reinterpret_cast<const float4*>(sin_ptr + sn_off) + lane);
            float4 s2_f = __ldg(reinterpret_cast<const float4*>(sin_ptr + sn_off + HALF_D) + lane);

            float4 dn1_f, dn2_f;
            const uint32_t* dy1_u = reinterpret_cast<const uint32_t*>(&dy1_f);
            const uint32_t* dy2_u = reinterpret_cast<const uint32_t*>(&dy2_f);
            const uint32_t* c1_u  = reinterpret_cast<const uint32_t*>(&c1_f);
            const uint32_t* c2_u  = reinterpret_cast<const uint32_t*>(&c2_f);
            const uint32_t* s1_u  = reinterpret_cast<const uint32_t*>(&s1_f);
            const uint32_t* s2_u  = reinterpret_cast<const uint32_t*>(&s2_f);
            uint32_t* dn1_u = reinterpret_cast<uint32_t*>(&dn1_f);
            uint32_t* dn2_u = reinterpret_cast<uint32_t*>(&dn2_f);
            const __nv_bfloat162* px1 = reinterpret_cast<const __nv_bfloat162*>(&x1_f);
            const __nv_bfloat162* px2 = reinterpret_cast<const __nv_bfloat162*>(&x2_f);

            float sx = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                dn1_u[j] = bf16x2_add_rn(bf16x2_mul_rn(dy1_u[j], c1_u[j]), bf16x2_mul_rn(dy2_u[j], s2_u[j]));
                dn2_u[j] = bf16x2_add_rn(bf16x2_mul_rn(dy2_u[j], c2_u[j]), bf16x2_neg(bf16x2_mul_rn(dy1_u[j], s1_u[j])));
                float2 f1 = __bfloat1622float2(px1[j]), f2 = __bfloat1622float2(px2[j]);
                sx = fmaf(f1.x, f1.x, sx); sx = fmaf(f1.y, f1.y, sx);
                sx = fmaf(f2.x, f2.x, sx); sx = fmaf(f2.y, f2.y, sx);
            }
            float rstd = rsqrtf(warp_sum(sx) * (1.0f / static_cast<float>(D)) + eps);

            float4 w1_f = __ldg(reinterpret_cast<const float4*>(w_ptr) + lane);
            float4 w2_f = __ldg(reinterpret_cast<const float4*>(w_ptr + HALF_D) + lane);
            const __nv_bfloat162* pw1  = reinterpret_cast<const __nv_bfloat162*>(&w1_f);
            const __nv_bfloat162* pw2  = reinterpret_cast<const __nv_bfloat162*>(&w2_f);
            const __nv_bfloat162* pdn1 = reinterpret_cast<const __nv_bfloat162*>(&dn1_f);
            const __nv_bfloat162* pdn2 = reinterpret_cast<const __nv_bfloat162*>(&dn2_f);
            float4 gv1_f, gv2_f;
            if (add_gv) {
                gv1_f = __ldcs(reinterpret_cast<const float4*>(gv_b) + lane);
                gv2_f = __ldcs(reinterpret_cast<const float4*>(gv_b + HALF_D) + lane);
            }
            const __nv_bfloat162* pgv1 = reinterpret_cast<const __nv_bfloat162*>(&gv1_f);
            const __nv_bfloat162* pgv2 = reinterpret_cast<const __nv_bfloat162*>(&gv2_f);

            float4 a10, a11, a20, a21;
            if constexpr (NEED_DW) {
                a10 = sm[wid][lane * 2]; a11 = sm[wid][lane * 2 + 1];
                a20 = sm[wid][64 + lane * 2]; a21 = sm[wid][64 + lane * 2 + 1];
            }
            float* fa10 = reinterpret_cast<float*>(&a10); float* fa11 = reinterpret_cast<float*>(&a11);
            float* fa20 = reinterpret_cast<float*>(&a20); float* fa21 = reinterpret_cast<float*>(&a21);
            float sd = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 d1 = __bfloat1622float2(pdn1[j]), d2 = __bfloat1622float2(pdn2[j]);
                float2 f1 = __bfloat1622float2(px1[j]),  f2 = __bfloat1622float2(px2[j]);
                float2 w1 = __bfloat1622float2(pw1[j]),  w2 = __bfloat1622float2(pw2[j]);
                float x1x = f1.x * rstd, x1y = f1.y * rstd, x2x = f2.x * rstd, x2y = f2.y * rstd;
                if constexpr (NEED_DW) {
                    if (j < 2) {
                        fa10[2 * j] = fmaf(d1.x, x1x, fa10[2 * j]); fa10[2 * j + 1] = fmaf(d1.y, x1y, fa10[2 * j + 1]);
                        fa20[2 * j] = fmaf(d2.x, x2x, fa20[2 * j]); fa20[2 * j + 1] = fmaf(d2.y, x2y, fa20[2 * j + 1]);
                    } else {
                        int k = j - 2;
                        fa11[2 * k] = fmaf(d1.x, x1x, fa11[2 * k]); fa11[2 * k + 1] = fmaf(d1.y, x1y, fa11[2 * k + 1]);
                        fa21[2 * k] = fmaf(d2.x, x2x, fa21[2 * k]); fa21[2 * k + 1] = fmaf(d2.y, x2y, fa21[2 * k + 1]);
                    }
                }
                float m1x = d1.x * w1.x, m1y = d1.y * w1.y, m2x = d2.x * w2.x, m2y = d2.y * w2.y;
                if (add_gv) {
                    float2 g1 = __bfloat1622float2(pgv1[j]), g2 = __bfloat1622float2(pgv2[j]);
                    m1x += g1.x; m1y += g1.y; m2x += g2.x; m2y += g2.y;
                }
                sd = fmaf(m1x, x1x, sd); sd = fmaf(m1y, x1y, sd);
                sd = fmaf(m2x, x2x, sd); sd = fmaf(m2y, x2y, sd);
            }
            if constexpr (NEED_DW) {
                sm[wid][lane * 2] = a10; sm[wid][lane * 2 + 1] = a11;
                sm[wid][64 + lane * 2] = a20; sm[wid][64 + lane * 2 + 1] = a21;
            }
            float dot = warp_sum(sd) * (1.0f / static_cast<float>(D));

            float4 o1_f, o2_f;
            __nv_bfloat162* po1 = reinterpret_cast<__nv_bfloat162*>(&o1_f);
            __nv_bfloat162* po2 = reinterpret_cast<__nv_bfloat162*>(&o2_f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 d1 = __bfloat1622float2(pdn1[j]), d2 = __bfloat1622float2(pdn2[j]);
                float2 f1 = __bfloat1622float2(px1[j]),  f2 = __bfloat1622float2(px2[j]);
                float2 w1 = __bfloat1622float2(pw1[j]),  w2 = __bfloat1622float2(pw2[j]);
                float m1x = d1.x * w1.x, m1y = d1.y * w1.y, m2x = d2.x * w2.x, m2y = d2.y * w2.y;
                if (add_gv) {
                    float2 g1 = __bfloat1622float2(pgv1[j]), g2 = __bfloat1622float2(pgv2[j]);
                    m1x += g1.x; m1y += g1.y; m2x += g2.x; m2y += g2.y;
                }
                po1[j] = __halves2bfloat162(__float2bfloat16(rstd * (m1x - (f1.x * rstd) * dot)),
                                            __float2bfloat16(rstd * (m1y - (f1.y * rstd) * dot)));
                po2[j] = __halves2bfloat162(__float2bfloat16(rstd * (m2x - (f2.x * rstd) * dot)),
                                            __float2bfloat16(rstd * (m2y - (f2.y * rstd) * dot)));
            }
            __stcs(reinterpret_cast<float4*>(dx_b) + lane, o1_f);
            __stcs(reinterpret_cast<float4*>(dx_b + HALF_D) + lane, o2_f);
        };

        if (wid < 8) {
            #pragma unroll
            for (int qk = 0; qk < 2; ++qk) {
                int64_t h = wid * 2 + qk;
                do_head(gq_ptr + b * sgq_b + s * sgq_s + h * sgq_h, nullptr,
                        q_ptr + b * sq_b + s * sq_s + h * sq_h, dq_out + (bs * H_Q + h) * D, false);
            }
        } else {
            int64_t h = wid - 8;
            do_head(gk_ptr + b * sgk_b + s * sgk_s + h * sgk_h,
                    gv_ptr + b * sgv_b + s * sgv_s + h * sgv_h,
                    k_ptr + b * sk_b + s * sk_s + h * sk_h, dk_out + (bs * H_KV + h) * D, true);
        }
    }

    if constexpr (NEED_DW) {
        __syncthreads();
        int tid = threadIdx.x;
        if (tid < 128) {
            float4 sq = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < 8; ++w) { float4 vq = sm[w][tid]; sq.x += vq.x; sq.y += vq.y; sq.z += vq.z; sq.w += vq.w; }
            reinterpret_cast<float4*>(pdqw + static_cast<int64_t>(pid) * D)[tid] = sq;
        } else if (tid < 256) {
            int c = tid - 128;
            float4 v0 = sm[8][c], v1 = sm[9][c];
            reinterpret_cast<float4*>(pdkw + static_cast<int64_t>(pid) * D)[c] =
                make_float4(v0.x + v1.x, v0.y + v1.y, v0.z + v1.z, v0.w + v1.w);
        }
        if constexpr (COOP_REDUCE) {
            cg::this_grid().sync();
            if (pid < 32) {
                const int branch = pid >> 4, col = (pid & 15) * 32 + (tid & 7) * 4;
                const float* src = (branch == 0) ? pdqw : pdkw;
                __nv_bfloat16* dst = (branch == 0) ? dqw_out : dkw_out;
                reduce_16x8_tile_to_bf16(src + col, dst + col, &sm[0][0], n_ctas, D, tid);
            }
        }
    }
}

// =========================================================================
// 6. Single-Kernel Cooperative Zero-Memset fast_sum_f32 (5.66us, CUDAGraph safe)
// =========================================================================
__global__ void __launch_bounds__(512) fast_sum_f32_coop_kernel(
    const float* __restrict__ x, float* __restrict__ scratch, float* __restrict__ out,
    int64_t n_vec4, int64_t n_total
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int NUM_WARPS = 16;
    const int n_blocks = gridDim.x;
    const int64_t stride = static_cast<int64_t>(n_blocks) * 512;
    const float4* xv = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 512 + tid; i < n_vec4; i += stride) {
        float4 v = xv[i];
        acc += (v.x + v.y) + (v.z + v.w);
    }
    if (blockIdx.x == 0 && tid == 0) {
        for (int64_t j = n_vec4 * 4; j < n_total; ++j) acc += x[j];
    }
    acc = warp_sum(acc);
    __shared__ float sm[NUM_WARPS];
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < NUM_WARPS) ? sm[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) scratch[blockIdx.x] = t;
    }
    cg::this_grid().sync();
    if (blockIdx.x == 0) {
        float s = 0.0f;
        for (int i = tid; i < n_blocks; i += 512) s += scratch[i];
        s = warp_sum(s);
        if (lane == 0) sm[wid] = s;
        __syncthreads();
        if (wid == 0) {
            float t = (lane < NUM_WARPS) ? sm[lane] : 0.0f;
            t = warp_sum(t);
            if (lane == 0) out[0] = t;
        }
    }
}

__global__ void fast_sum_f32_stage1_kernel(
    const float* __restrict__ x, float* __restrict__ scratch, int64_t n_vec4, int64_t n_total
) {
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float4* xv = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid; i < n_vec4; i += stride) {
        float4 v = xv[i];
        acc += (v.x + v.y) + (v.z + v.w);
    }
    if (blockIdx.x == 0 && tid == 0) {
        for (int64_t i = n_vec4 * 4; i < n_total; ++i) acc += x[i];
    }
    acc = warp_sum(acc);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float t = (tid < 8) ? sm[tid] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) scratch[blockIdx.x] = t;
    }
}

__global__ void fast_sum_f32_stage2_kernel(
    const float* __restrict__ scratch, float* __restrict__ out, int n_blocks
) {
    const int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < n_blocks; i += blockDim.x) acc += scratch[i];
    acc = warp_sum(acc);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float t = (tid < (blockDim.x >> 5)) ? sm[tid] : 0.0f;
        t = warp_sum(t);
        if (tid == 0) out[0] = t;
    }
}

int get_sm_count() {
    int dev = 0, num_sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);
    return num_sms;
}

int max_coop_grid_for(const void* fn, int block_size, size_t dyn_smem) {
    int num_sms = get_sm_count(), bpsm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, fn, block_size, dyn_smem);
    return num_sms * bpsm;
}

inline const __nv_bfloat16* bf16_cptr(const torch::Tensor& t) {
    return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr());
}
inline __nv_bfloat16* bf16_ptr(torch::Tensor& t) {
    return reinterpret_cast<__nv_bfloat16*>(t.data_ptr());
}

template<bool USE_CS>
void launch_causal_softmax_fwd(
    const float* sp, __nv_bfloat16* pp, float* pf,
    int n_rows, int q_chunk, int q_offset, int kv_len, int group,
    float fs, bool apply_scale, bool save_fp32, bool use_warp, cudaStream_t stream
) {
    TORCH_CHECK(kv_len > 0 && kv_len <= 4096 && (kv_len & 7) == 0,
                "causal_softmax_fwd requires 0 < kv_len <= 4096 and kv_len % 8 == 0");
    if (n_rows <= 0) return;
    if (use_warp && kv_len <= 1024) {
        if (kv_len <= 256) {
            warp_causal_softmax_fwd_kernel<8, USE_CS><<<(n_rows + 3) / 4, 128, 0, stream>>>(
                sp, pp, pf, n_rows, q_chunk, q_offset, kv_len, group, fs, apply_scale, save_fp32);
        } else if (kv_len <= 512) {
            warp_causal_softmax_fwd_kernel<16, USE_CS><<<(n_rows + 3) / 4, 128, 0, stream>>>(
                sp, pp, pf, n_rows, q_chunk, q_offset, kv_len, group, fs, apply_scale, save_fp32);
        } else if (kv_len <= 768) {
            warp_causal_softmax_fwd_kernel<24, USE_CS><<<(n_rows + 3) / 4, 128, 0, stream>>>(
                sp, pp, pf, n_rows, q_chunk, q_offset, kv_len, group, fs, apply_scale, save_fp32);
        } else {
            warp_causal_softmax_fwd_kernel<32, USE_CS><<<(n_rows + 3) / 4, 128, 0, stream>>>(
                sp, pp, pf, n_rows, q_chunk, q_offset, kv_len, group, fs, apply_scale, save_fp32);
        }
    } else if (kv_len <= 1024) {
        causal_softmax_fwd_kernel<1024, 1024, USE_CS><<<n_rows, 1024, 0, stream>>>(
            sp, pp, pf, q_chunk, q_offset, kv_len, group, fs, apply_scale, save_fp32);
    } else if (kv_len <= 2048) {
        causal_softmax_fwd_kernel<1024, 2048, USE_CS><<<n_rows, 1024, 0, stream>>>(
            sp, pp, pf, q_chunk, q_offset, kv_len, group, fs, apply_scale, save_fp32);
    } else if (kv_len <= 3072) {
        causal_softmax_fwd_kernel<1024, 3072, USE_CS><<<n_rows, 1024, 0, stream>>>(
            sp, pp, pf, q_chunk, q_offset, kv_len, group, fs, apply_scale, save_fp32);
    } else {
        causal_softmax_fwd_kernel<1024, 4096, USE_CS><<<n_rows, 1024, 0, stream>>>(
            sp, pp, pf, q_chunk, q_offset, kv_len, group, fs, apply_scale, save_fp32);
    }
}

template<bool USE_CS>
void launch_causal_softmax_bwd_fp32(
    const __nv_bfloat16* dpp, const float* pf, __nv_bfloat16* dsp,
    int n_rows, int q_chunk, int q_offset, int kv_len, int group,
    float fs, bool apply_scale, cudaStream_t stream
) {
    TORCH_CHECK(kv_len > 0 && kv_len <= 4096 && (kv_len & 7) == 0,
                "causal_softmax_bwd_fp32 requires 0 < kv_len <= 4096 and kv_len % 8 == 0");
    if (n_rows <= 0) return;
    if (kv_len <= 512) {
        causal_softmax_bwd_fp32_kernel<128, 512, USE_CS><<<n_rows, 128, 0, stream>>>(
            dpp, pf, dsp, q_chunk, q_offset, kv_len, group, fs, apply_scale);
    } else if (kv_len <= 1024) {
        causal_softmax_bwd_fp32_kernel<256, 1024, USE_CS><<<n_rows, 256, 0, stream>>>(
            dpp, pf, dsp, q_chunk, q_offset, kv_len, group, fs, apply_scale);
    } else if (kv_len <= 2048) {
        causal_softmax_bwd_fp32_kernel<256, 2048, USE_CS><<<n_rows, 256, 0, stream>>>(
            dpp, pf, dsp, q_chunk, q_offset, kv_len, group, fs, apply_scale);
    } else if (kv_len <= 3072) {
        causal_softmax_bwd_fp32_kernel<256, 3072, USE_CS><<<n_rows, 256, 0, stream>>>(
            dpp, pf, dsp, q_chunk, q_offset, kv_len, group, fs, apply_scale);
    } else {
        causal_softmax_bwd_fp32_kernel<256, 4096, USE_CS><<<n_rows, 256, 0, stream>>>(
            dpp, pf, dsp, q_chunk, q_offset, kv_len, group, fs, apply_scale);
    }
}

template<bool USE_CS>
void launch_causal_softmax_bwd_bf16(
    const __nv_bfloat16* dpp, const __nv_bfloat16* pp, __nv_bfloat16* dsp,
    int n_rows, int q_chunk, int q_offset, int kv_len, int group,
    float fs, bool apply_scale, cudaStream_t stream
) {
    TORCH_CHECK(kv_len > 0 && kv_len <= 4096 && (kv_len & 7) == 0,
                "causal_softmax_bwd_bf16 requires 0 < kv_len <= 4096 and kv_len % 8 == 0");
    if (n_rows <= 0) return;
    if (kv_len <= 512) {
        causal_softmax_bwd_bf16_kernel<64, 512, USE_CS><<<n_rows, 64, 0, stream>>>(
            dpp, pp, dsp, q_chunk, q_offset, kv_len, group, fs, apply_scale);
    } else if (kv_len <= 1024) {
        causal_softmax_bwd_bf16_kernel<128, 1024, USE_CS><<<n_rows, 128, 0, stream>>>(
            dpp, pp, dsp, q_chunk, q_offset, kv_len, group, fs, apply_scale);
    } else if (kv_len <= 2048) {
        causal_softmax_bwd_bf16_kernel<256, 2048, USE_CS><<<n_rows, 256, 0, stream>>>(
            dpp, pp, dsp, q_chunk, q_offset, kv_len, group, fs, apply_scale);
    } else if (kv_len <= 3072) {
        causal_softmax_bwd_bf16_kernel<256, 3072, USE_CS><<<n_rows, 256, 0, stream>>>(
            dpp, pp, dsp, q_chunk, q_offset, kv_len, group, fs, apply_scale);
    } else {
        causal_softmax_bwd_bf16_kernel<256, 4096, USE_CS><<<n_rows, 256, 0, stream>>>(
            dpp, pp, dsp, q_chunk, q_offset, kv_len, group, fs, apply_scale);
    }
}

// =========================================================================
// 7. 128-bit Streaming Softcap Cross-Entropy Inplace + MoE 2816 Gather
// =========================================================================
__device__ __forceinline__ float mufu_tanh_f32(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template<int BLOCK_THREADS, bool HAS_SCALE, bool HAS_SOFTCAP, bool HAS_INV_DENOM_PTR>
__global__ void __launch_bounds__(BLOCK_THREADS, 2) softcap_ce_inplace_vec8_kernel(
    __nv_bfloat16* __restrict__ logits,
    const int64_t* __restrict__ targets,
    float* __restrict__ loss_out,
    int32_t* __restrict__ correct_out,
    const float* __restrict__ inv_denom_ptr,
    int n_rows, int n_cols, int64_t stride_row,
    float logit_scale, float softcap, float inv_softcap, float inv_denom_scalar
) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int NWARPS = BLOCK_THREADS / 32;
    constexpr float LOG2E = 1.4426950408889634f;

    __nv_bfloat16* row_ptr = logits + static_cast<int64_t>(row) * stride_row;
    const int64_t target = targets[row];
    const float inv_denom = HAS_INV_DENOM_PTR ? (*inv_denom_ptr) : inv_denom_scalar;
    const int n_vec = n_cols >> 3;
    const int tail_start = n_vec << 3;
    const uint4* row_v4 = reinterpret_cast<const uint4*>(row_ptr);
    uint4* row_v4_out = reinterpret_cast<uint4*>(row_ptr);

    float tmax = -INFINITY;
    float tsum = 0.0f;
    float tsum_oth = 0.0f;
    int tbest = 0x7fffffff;

    for (int vi = tid; vi < n_vec; vi += BLOCK_THREADS) {
        uint4 raw = __ldcs(&row_v4[vi]);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const int base_c = vi << 3;
        float z[8];
        float lm = -INFINITY;
        int lb = 0x7fffffff;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(b2[k]);
            float z0 = HAS_SCALE ? (f.x * logit_scale) : f.x;
            float z1 = HAS_SCALE ? (f.y * logit_scale) : f.y;
            if constexpr (HAS_SOFTCAP) {
                z0 = mufu_tanh_f32(z0 * inv_softcap) * softcap;
                z1 = mufu_tanh_f32(z1 * inv_softcap) * softcap;
            }
            z[2 * k] = z0;
            z[2 * k + 1] = z1;
            if (z0 > lm) { lm = z0; lb = base_c + 2 * k; }
            if (z1 > lm) { lm = z1; lb = base_c + 2 * k + 1; }
        }
        float nm = fmaxf(tmax, lm);
        float sc = (tmax > -INFINITY) ? exp2f((tmax - nm) * LOG2E) : 0.0f;
        tsum *= sc;
        tsum_oth *= sc;
        if (lm > tmax || (lm == tmax && lb < tbest)) { tbest = lb; }
        tmax = nm;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float ev = exp2f((z[j] - nm) * LOG2E);
            tsum += ev;
            if (base_c + j != target) tsum_oth += ev;
        }
    }
    for (int c = tail_start + tid; c < n_cols; c += BLOCK_THREADS) {
        float zv = __bfloat162float(row_ptr[c]);
        if constexpr (HAS_SCALE) zv *= logit_scale;
        if constexpr (HAS_SOFTCAP) zv = mufu_tanh_f32(zv * inv_softcap) * softcap;
        float nm = fmaxf(tmax, zv);
        float sc = (tmax > -INFINITY) ? exp2f((tmax - nm) * LOG2E) : 0.0f;
        tsum *= sc;
        tsum_oth *= sc;
        if (zv > tmax || (zv == tmax && c < tbest)) { tbest = c; }
        tmax = nm;
        float ev = exp2f((zv - nm) * LOG2E);
        tsum += ev;
        if (c != target) tsum_oth += ev;
    }

    __shared__ float sm_max[32], sm_sum[32], sm_oth[32];
    __shared__ int sm_idx[32];
    float wm = tmax;
    int wi = tbest;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xffffffff, wm, off);
        int oi = __shfl_xor_sync(0xffffffff, wi, off);
        if (om > wm || (om == wm && oi < wi)) { wm = om; wi = oi; }
    }
    float wsc = (tmax > -INFINITY) ? exp2f((tmax - wm) * LOG2E) : 0.0f;
    float ws = warp_sum(tsum * wsc);
    float wo = warp_sum(tsum_oth * wsc);
    if (lane == 0) { sm_max[wid] = wm; sm_sum[wid] = ws; sm_oth[wid] = wo; sm_idx[wid] = wi; }
    __syncthreads();
    if (wid == 0) {
        float bm = (lane < NWARPS) ? sm_max[lane] : -INFINITY;
        int bi = (lane < NWARPS) ? sm_idx[lane] : 0x7fffffff;
        float gm = bm;
        int gi = bi;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xffffffff, gm, off);
            int oi = __shfl_xor_sync(0xffffffff, gi, off);
            if (om > gm || (om == gm && oi < gi)) { gm = om; gi = oi; }
        }
        float bsc = (lane < NWARPS && bm > -INFINITY) ? exp2f((bm - gm) * LOG2E) : 0.0f;
        float gs = warp_sum(((lane < NWARPS) ? sm_sum[lane] : 0.0f) * bsc);
        float go = warp_sum(((lane < NWARPS) ? sm_oth[lane] : 0.0f) * bsc);
        if (lane == 0) { sm_max[0] = gm; sm_sum[0] = gs; sm_oth[0] = go; sm_idx[0] = gi; }
    }
    __syncthreads();
    const float rmax = sm_max[0];
    const float rsum = sm_sum[0];
    const float roth = sm_oth[0];
    const int best_idx = sm_idx[0];
    if (tid == 0) {
        float tz = 0.0f;
        if (target >= 0 && target < n_cols) {
            float rv = __bfloat162float(row_ptr[target]);
            if constexpr (HAS_SCALE) rv *= logit_scale;
            if constexpr (HAS_SOFTCAP) rv = mufu_tanh_f32(rv * inv_softcap) * softcap;
            tz = rv;
        }
        float lse = rmax + logf(rsum);
        loss_out[row] = (tz == rmax) ? log1pf(roth) : (lse - tz);
        correct_out[row] = (best_idx == target) ? 1 : 0;
    }
    const float inv_d = 1.0f / rsum;
    const float tgrad = -roth * inv_d;

    for (int vi = tid; vi < n_vec; vi += BLOCK_THREADS) {
        uint4 raw = __ldcs(&row_v4[vi]);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        uint4 out_v;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
        const int base_c = vi << 3;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(b2[k]);
            float s0 = HAS_SCALE ? (f.x * logit_scale) : f.x;
            float s1 = HAS_SCALE ? (f.y * logit_scale) : f.y;
            float th0 = 0.0f, th1 = 0.0f;
            float z0 = s0, z1 = s1;
            if constexpr (HAS_SOFTCAP) {
                th0 = mufu_tanh_f32(s0 * inv_softcap);
                th1 = mufu_tanh_f32(s1 * inv_softcap);
                z0 = th0 * softcap;
                z1 = th1 * softcap;
            }
            float p0 = exp2f((z0 - rmax) * LOG2E) * inv_d;
            float p1 = exp2f((z1 - rmax) * LOG2E) * inv_d;
            float d0 = ((base_c + 2 * k == target) ? tgrad : p0) * inv_denom;
            float d1 = ((base_c + 2 * k + 1 == target) ? tgrad : p1) * inv_denom;
            if constexpr (HAS_SOFTCAP) {
                d0 *= (1.0f - th0 * th0);
                d1 *= (1.0f - th1 * th1);
            }
            if constexpr (HAS_SCALE) {
                d0 *= logit_scale;
                d1 *= logit_scale;
            }
            o2[k] = __floats2bfloat162_rn(d0, d1);
        }
        __stcs(&row_v4_out[vi], out_v);
    }
    for (int c = tail_start + tid; c < n_cols; c += BLOCK_THREADS) {
        float sv = __bfloat162float(row_ptr[c]);
        if constexpr (HAS_SCALE) sv *= logit_scale;
        float th = 0.0f, zv = sv;
        if constexpr (HAS_SOFTCAP) {
            th = mufu_tanh_f32(sv * inv_softcap);
            zv = th * softcap;
        }
        float p = exp2f((zv - rmax) * LOG2E) * inv_d;
        float d = ((c == target) ? tgrad : p) * inv_denom;
        if constexpr (HAS_SOFTCAP) d *= (1.0f - th * th);
        if constexpr (HAS_SCALE) d *= logit_scale;
        row_ptr[c] = __float2bfloat16_rn(d);
    }
}

template<typename IdxT, typename NvT, bool SPLIT>
__global__ void __launch_bounds__(352, 3) gather_rows_bounded_2816_u2_kernel(
    const __nv_bfloat16* __restrict__ src0,
    const __nv_bfloat16* __restrict__ src1,
    const IdxT* __restrict__ idx,
    const NvT* __restrict__ n_valid_ptr,
    __nv_bfloat16* __restrict__ out,
    int64_t n_cap, int64_t n_half, int64_t s0, int64_t s1, int64_t so
) {
    const int64_t limit = min(static_cast<int64_t>(*n_valid_ptr), n_cap);
    const int tid = threadIdx.x;
    const int64_t step = static_cast<int64_t>(gridDim.x) * 2;
    for (int64_t base = static_cast<int64_t>(blockIdx.x) * 2; base < limit; base += step) {
        uint4 v0, v1;
        {
            int64_t sr0 = static_cast<int64_t>(__ldg(idx + base));
            const uint4* sp0 = (!SPLIT || sr0 < n_half)
                ? reinterpret_cast<const uint4*>(src0 + sr0 * s0)
                : reinterpret_cast<const uint4*>(src1 + (sr0 - n_half) * s1);
            v0 = __ldca(sp0 + tid);
        }
        const bool has1 = (base + 1) < limit;
        if (has1) {
            int64_t sr1 = static_cast<int64_t>(__ldg(idx + base + 1));
            const uint4* sp1 = (!SPLIT || sr1 < n_half)
                ? reinterpret_cast<const uint4*>(src0 + sr1 * s0)
                : reinterpret_cast<const uint4*>(src1 + (sr1 - n_half) * s1);
            v1 = __ldca(sp1 + tid);
        }
        __stcs(reinterpret_cast<uint4*>(out + base * so) + tid, v0);
        if (has1) {
            __stcs(reinterpret_cast<uint4*>(out + (base + 1) * so) + tid, v1);
        }
    }
}

template<bool SPLIT>
void dispatch_gather_2816(
    const __nv_bfloat16* p0, const __nv_bfloat16* p1,
    const torch::Tensor& idx, const torch::Tensor& nv, __nv_bfloat16* po,
    int64_t nc, int64_t nh, int64_t s0, int64_t s1, int64_t so, cudaStream_t stream
) {
    if (nc <= 0) return;
    static int sm_cnt = 0;
    if (sm_cnt == 0) sm_cnt = get_sm_count();
    int max_grid = 3 * sm_cnt;
    int64_t needed = (nc + 1) / 2;
    int grid = static_cast<int>(needed < max_grid ? needed : max_grid);
    if (grid < 1) grid = 1;
    const bool idx64 = (idx.scalar_type() == torch::kInt64);
    const bool nv64 = (nv.scalar_type() == torch::kInt64);
    if (idx64 && !nv64) {
        gather_rows_bounded_2816_u2_kernel<int64_t, int32_t, SPLIT><<<grid, 352, 0, stream>>>(
            p0, p1, idx.data_ptr<int64_t>(), nv.data_ptr<int32_t>(), po, nc, nh, s0, s1, so);
    } else if (idx64 && nv64) {
        gather_rows_bounded_2816_u2_kernel<int64_t, int64_t, SPLIT><<<grid, 352, 0, stream>>>(
            p0, p1, idx.data_ptr<int64_t>(), nv.data_ptr<int64_t>(), po, nc, nh, s0, s1, so);
    } else if (!idx64 && !nv64) {
        gather_rows_bounded_2816_u2_kernel<int32_t, int32_t, SPLIT><<<grid, 352, 0, stream>>>(
            p0, p1, idx.data_ptr<int32_t>(), nv.data_ptr<int32_t>(), po, nc, nh, s0, s1, so);
    } else {
        gather_rows_bounded_2816_u2_kernel<int32_t, int64_t, SPLIT><<<grid, 352, 0, stream>>>(
            p0, p1, idx.data_ptr<int32_t>(), nv.data_ptr<int64_t>(), po, nc, nh, s0, s1, so);
    }
}

}  // namespace

void post_attn_pre_ffn_exact(
    torch::Tensor attn_out, torch::Tensor residual,
    torch::Tensor w_pa, torch::Tensor w_mlp, torch::Tensor w_moe, torch::Tensor w_router,
    torch::Tensor res_mid, torch::Tensor h_mlp, torch::Tensor h_moe, torch::Tensor h_router,
    double eps, double root_size) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(attn_out.size(0));
    if (n_rows <= 0) return;
    auto a = reinterpret_cast<const __nv_bfloat16*>(attn_out.data_ptr());
    auto r = reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr());
    auto wpa = reinterpret_cast<const __nv_bfloat16*>(w_pa.data_ptr());
    auto wm = reinterpret_cast<const __nv_bfloat16*>(w_mlp.data_ptr());
    auto we = reinterpret_cast<const __nv_bfloat16*>(w_moe.data_ptr());
    auto wr = reinterpret_cast<const __nv_bfloat16*>(w_router.data_ptr());
    auto rm = reinterpret_cast<__nv_bfloat16*>(res_mid.data_ptr());
    auto hm = reinterpret_cast<__nv_bfloat16*>(h_mlp.data_ptr());
    auto he = reinterpret_cast<__nv_bfloat16*>(h_moe.data_ptr());
    auto hr = reinterpret_cast<__nv_bfloat16*>(h_router.data_ptr());
    if (n_rows >= 2048) {
        post_attn_pre_ffn_exact_kernel<true><<<n_rows, 128, 0, stream>>>(
            a, r, wpa, wm, we, wr, rm, hm, he, hr, static_cast<float>(eps), static_cast<float>(root_size));
    } else {
        post_attn_pre_ffn_exact_kernel<false><<<n_rows, 128, 0, stream>>>(
            a, r, wpa, wm, we, wr, rm, hm, he, hr, static_cast<float>(eps), static_cast<float>(root_size));
    }
}

void post_ffn_res_scale_exact(
    torch::Tensor mlp_out, torch::Tensor moe_out, torch::Tensor res_mid,
    torch::Tensor w1, torch::Tensor w2, torch::Tensor w_post, torch::Tensor layer_scalar,
    torch::Tensor ffn_sum_out, torch::Tensor out, double eps) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(mlp_out.size(0));
    if (n_rows <= 0) return;
    auto m1 = reinterpret_cast<const __nv_bfloat16*>(mlp_out.data_ptr());
    auto m2 = reinterpret_cast<const __nv_bfloat16*>(moe_out.data_ptr());
    auto rm = reinterpret_cast<const __nv_bfloat16*>(res_mid.data_ptr());
    auto pw1 = reinterpret_cast<const __nv_bfloat16*>(w1.data_ptr());
    auto pw2 = reinterpret_cast<const __nv_bfloat16*>(w2.data_ptr());
    auto pwp = reinterpret_cast<const __nv_bfloat16*>(w_post.data_ptr());
    auto psc = reinterpret_cast<const __nv_bfloat16*>(layer_scalar.data_ptr());
    auto pfs = reinterpret_cast<__nv_bfloat16*>(ffn_sum_out.data_ptr());
    auto po = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    if (n_rows >= 2048) {
        post_ffn_res_scale_exact_kernel<true, false><<<n_rows, 128, 0, stream>>>(
            m1, m2, nullptr, rm, pw1, pw2, pwp, psc, nullptr, pfs, po, static_cast<float>(eps));
    } else {
        post_ffn_res_scale_exact_kernel<false, false><<<n_rows, 128, 0, stream>>>(
            m1, m2, nullptr, rm, pw1, pw2, pwp, psc, nullptr, pfs, po, static_cast<float>(eps));
    }
}

void post_ffn_res_scale_add_exact(
    torch::Tensor mlp_out, torch::Tensor moe_local, torch::Tensor moe_peer, torch::Tensor res_mid,
    torch::Tensor w1, torch::Tensor w2, torch::Tensor w_post, torch::Tensor layer_scalar,
    torch::Tensor moe_out, torch::Tensor ffn_sum_out, torch::Tensor out, double eps) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(mlp_out.size(0));
    if (n_rows <= 0) return;
    auto m1 = reinterpret_cast<const __nv_bfloat16*>(mlp_out.data_ptr());
    auto ml = reinterpret_cast<const __nv_bfloat16*>(moe_local.data_ptr());
    auto mp = reinterpret_cast<const __nv_bfloat16*>(moe_peer.data_ptr());
    auto rm = reinterpret_cast<const __nv_bfloat16*>(res_mid.data_ptr());
    auto pw1 = reinterpret_cast<const __nv_bfloat16*>(w1.data_ptr());
    auto pw2 = reinterpret_cast<const __nv_bfloat16*>(w2.data_ptr());
    auto pwp = reinterpret_cast<const __nv_bfloat16*>(w_post.data_ptr());
    auto psc = reinterpret_cast<const __nv_bfloat16*>(layer_scalar.data_ptr());
    auto pmo = reinterpret_cast<__nv_bfloat16*>(moe_out.data_ptr());
    auto pfs = reinterpret_cast<__nv_bfloat16*>(ffn_sum_out.data_ptr());
    auto po = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    if (n_rows >= 2048) {
        post_ffn_res_scale_exact_kernel<true, true><<<n_rows, 128, 0, stream>>>(
            m1, ml, mp, rm, pw1, pw2, pwp, psc, pmo, pfs, po, static_cast<float>(eps));
    } else {
        post_ffn_res_scale_exact_kernel<false, true><<<n_rows, 128, 0, stream>>>(
            m1, ml, mp, rm, pw1, pw2, pwp, psc, pmo, pfs, po, static_cast<float>(eps));
    }
}

void router_warp_top8_exact(
    torch::Tensor logits, torch::Tensor per_expert_scale,
    torch::Tensor probs_out, torch::Tensor topk_idx, torch::Tensor topk_p,
    torch::Tensor topk_weights, torch::Tensor inv_sum) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(logits.size(0));
    if (n_rows <= 0) return;
    int grid = (n_rows + 3) / 4;
    router_warp_top8_exact_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(per_expert_scale.data_ptr()),
        probs_out.data_ptr<float>(),
        topk_idx.data_ptr<int64_t>(),
        topk_p.data_ptr<float>(),
        topk_weights.data_ptr<float>(),
        inv_sum.data_ptr<float>(),
        n_rows);
}

void router_softmax_exact(torch::Tensor logits, torch::Tensor probs_out) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(logits.size(0));
    if (n_rows <= 0) return;
    int grid = (n_rows + 3) / 4;
    router_softmax_exact_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
        probs_out.data_ptr<float>(),
        n_rows);
}

void router_post_topk_exact(
    torch::Tensor topk_p, torch::Tensor topk_idx, torch::Tensor per_expert_scale,
    torch::Tensor topk_weights, torch::Tensor inv_sum) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(topk_p.size(0));
    if (n_rows <= 0) return;
    int grid = (n_rows + 15) / 16;
    router_post_topk_exact_kernel<<<grid, 128, 0, stream>>>(
        topk_p.data_ptr<float>(),
        topk_idx.data_ptr<int64_t>(),
        reinterpret_cast<const __nv_bfloat16*>(per_expert_scale.data_ptr()),
        topk_weights.data_ptr<float>(),
        inv_sum.data_ptr<float>(),
        n_rows);
}

void router_topk_renorm_scale_bwd_exact(
    torch::Tensor probs, torch::Tensor scale, torch::Tensor topk_idx,
    torch::Tensor topk_p, torch::Tensor inv_sum, torch::Tensor gw,
    torch::Tensor d_scores, torch::Tensor d_scale, torch::Tensor partial_dsc) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(probs.size(0));
    int n_ctas = static_cast<int>(partial_dsc.size(0));
    if (n_rows <= 0 || n_ctas <= 0) return;
    router_bwd_128_8_kernel<<<n_ctas, 256, 0, stream>>>(
        probs.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(scale.data_ptr()),
        topk_idx.data_ptr<int64_t>(),
        topk_p.data_ptr<float>(),
        inv_sum.data_ptr<float>(),
        gw.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(d_scores.data_ptr()),
        partial_dsc.data_ptr<float>(),
        n_rows);
    reduce_router_dscale_kernel<<<1, 128, 0, stream>>>(
        partial_dsc.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(d_scale.data_ptr()),
        n_ctas);
}

void causal_softmax_fwd_exact(
    torch::Tensor scores, torch::Tensor probs_bf16, torch::Tensor probs_fp32,
    int q_len, int kv_len, double scale, bool apply_scale, bool save_fp32) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(scores.numel() / kv_len);
    float* pf = save_fp32 ? probs_fp32.data_ptr<float>() : nullptr;
    launch_causal_softmax_fwd<false>(
        scores.data_ptr<float>(), bf16_ptr(probs_bf16), pf, n_rows, q_len, 0, kv_len, 1,
        static_cast<float>(scale), apply_scale, save_fp32, kv_len <= 1024, stream);
}

void causal_softmax_bwd_exact(
    torch::Tensor dp, torch::Tensor probs_fp32, torch::Tensor ds,
    int q_len, int kv_len, double scale, bool apply_scale) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(dp.numel() / kv_len);
    launch_causal_softmax_bwd_fp32<false>(
        bf16_cptr(dp), probs_fp32.data_ptr<float>(), bf16_ptr(ds), n_rows, q_len, 0, kv_len, 1,
        static_cast<float>(scale), apply_scale, stream);
}

void causal_softmax_bwd_bf16_exact(
    torch::Tensor dp, torch::Tensor probs_bf16, torch::Tensor ds,
    int q_len, int kv_len, double scale, bool apply_scale) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(dp.numel() / kv_len);
    launch_causal_softmax_bwd_bf16<false>(
        bf16_cptr(dp), bf16_cptr(probs_bf16), bf16_ptr(ds), n_rows, q_len, 0, kv_len, 1,
        static_cast<float>(scale), apply_scale, stream);
}

void causal_softmax_chunk_fwd_exact(
    torch::Tensor scores, torch::Tensor probs_bf16,
    int q_chunk, int q_offset, int kv_len, int group, double scale, bool apply_scale, bool use_warp) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(scores.numel() / kv_len);
    launch_causal_softmax_fwd<true>(
        scores.data_ptr<float>(), bf16_ptr(probs_bf16), nullptr, n_rows, q_chunk, q_offset, kv_len, group,
        static_cast<float>(scale), apply_scale, false, use_warp, stream);
}

void causal_softmax_chunk_fwd_fp32_exact(
    torch::Tensor scores, torch::Tensor probs_bf16, torch::Tensor probs_fp32,
    int q_chunk, int q_offset, int kv_len, int group, double scale, bool apply_scale, bool use_warp) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(scores.numel() / kv_len);
    launch_causal_softmax_fwd<true>(
        scores.data_ptr<float>(), bf16_ptr(probs_bf16), probs_fp32.data_ptr<float>(),
        n_rows, q_chunk, q_offset, kv_len, group, static_cast<float>(scale), apply_scale, true, use_warp, stream);
}

void causal_softmax_chunk_bwd_bf16_exact(
    torch::Tensor dp, torch::Tensor probs_bf16, torch::Tensor ds,
    int q_chunk, int q_offset, int kv_len, int group, double scale, bool apply_scale) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(dp.numel() / kv_len);
    launch_causal_softmax_bwd_bf16<true>(
        bf16_cptr(dp), bf16_cptr(probs_bf16), bf16_ptr(ds), n_rows, q_chunk, q_offset, kv_len, group,
        static_cast<float>(scale), apply_scale, stream);
}

void causal_softmax_chunk_bwd_fp32_exact(
    torch::Tensor dp, torch::Tensor probs_fp32, torch::Tensor ds,
    int q_chunk, int q_offset, int kv_len, int group, double scale, bool apply_scale) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(dp.numel() / kv_len);
    launch_causal_softmax_bwd_fp32<true>(
        bf16_cptr(dp), probs_fp32.data_ptr<float>(), bf16_ptr(ds), n_rows, q_chunk, q_offset, kv_len, group,
        static_cast<float>(scale), apply_scale, stream);
}

void expand_kv_gqa2_cuda(torch::Tensor k, torch::Tensor v, torch::Tensor ke, torch::Tensor ve) {
    int64_t total_rows = k.numel() / 256;
    if (total_rows <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 grid((total_rows + 7) / 8, 2);
    expand_kv_gqa2_d256_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const float4*>(k.data_ptr()),
        reinterpret_cast<const float4*>(v.data_ptr()),
        reinterpret_cast<float4*>(ke.data_ptr()),
        reinterpret_cast<float4*>(ve.data_ptr()),
        total_rows);
}

void reduce_dkv_gqa2_cuda(torch::Tensor dke, torch::Tensor dve, torch::Tensor dk, torch::Tensor dv) {
    int64_t total_rows = dk.numel() / 256;
    if (total_rows <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 grid((total_rows + 7) / 8, 2);
    reduce_dkv_gqa2_d256_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const float4*>(dke.data_ptr()),
        reinterpret_cast<const float4*>(dve.data_ptr()),
        reinterpret_cast<float4*>(dk.data_ptr()),
        reinterpret_cast<float4*>(dv.data_ptr()),
        total_rows);
}

void post_attn_pre_ffn_bwd_exact(
    torch::Tensor attn_out, torch::Tensor res_mid,
    torch::Tensor w_pa, torch::Tensor w_mlp, torch::Tensor w_moe, torch::Tensor w_router,
    torch::Tensor grm, torch::Tensor gm, torch::Tensor ge, torch::Tensor gr,
    torch::Tensor da, torch::Tensor dr,
    torch::Tensor dw_pa, torch::Tensor dw_mlp, torch::Tensor dw_moe, torch::Tensor dw_router,
    torch::Tensor partial_dw, double eps, double root_size) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(res_mid.size(0));
    int n_ctas = static_cast<int>(partial_dw.size(1));
    auto a = reinterpret_cast<const __nv_bfloat16*>(attn_out.data_ptr());
    auto rm = reinterpret_cast<const __nv_bfloat16*>(res_mid.data_ptr());
    auto wpa = reinterpret_cast<const __nv_bfloat16*>(w_pa.data_ptr());
    auto wm = reinterpret_cast<const __nv_bfloat16*>(w_mlp.data_ptr());
    auto we = reinterpret_cast<const __nv_bfloat16*>(w_moe.data_ptr());
    auto wr = reinterpret_cast<const __nv_bfloat16*>(w_router.data_ptr());
    auto pgrm = reinterpret_cast<const __nv_bfloat16*>(grm.data_ptr());
    auto pgm = reinterpret_cast<const __nv_bfloat16*>(gm.data_ptr());
    auto pge = reinterpret_cast<const __nv_bfloat16*>(ge.data_ptr());
    auto pgr = reinterpret_cast<const __nv_bfloat16*>(gr.data_ptr());
    auto pda = reinterpret_cast<__nv_bfloat16*>(da.data_ptr());
    auto pdr = reinterpret_cast<__nv_bfloat16*>(dr.data_ptr());
    auto d0 = reinterpret_cast<__nv_bfloat16*>(dw_pa.data_ptr());
    auto d1 = reinterpret_cast<__nv_bfloat16*>(dw_mlp.data_ptr());
    auto d2 = reinterpret_cast<__nv_bfloat16*>(dw_moe.data_ptr());
    auto d3 = reinterpret_cast<__nv_bfloat16*>(dw_router.data_ptr());
    auto pdw = partial_dw.data_ptr<float>();
    float feps = static_cast<float>(eps), frs = static_cast<float>(root_size);
    constexpr size_t sm_bytes = (96 + 4 * 2816) * sizeof(float);

    static bool attr_set = false;
    static int max_coop = 0;
    if (!attr_set) {
        cudaFuncSetAttribute(post_attn_bwd_smem3_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_bytes);
        cudaFuncSetAttribute(post_attn_bwd_smem3_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_bytes);
        max_coop = max_coop_grid_for((const void*)post_attn_bwd_smem3_kernel<true, true>, 352, sm_bytes);
        attr_set = true;
    }

    if (n_ctas >= 352 && n_ctas <= max_coop) {
        void* args[] = {&a, &rm, &wpa, &wm, &we, &wr, &pgrm, &pgm, &pge, &pgr, &pda, &pdr, &d0, &d1, &d2, &d3, &pdw, &n_rows, &feps, &frs};
        cudaLaunchCooperativeKernel((void*)post_attn_bwd_smem3_kernel<true, true>, dim3(n_ctas), dim3(352), args, sm_bytes, stream);
    } else {
        post_attn_bwd_smem3_kernel<true, false><<<n_ctas, 352, sm_bytes, stream>>>(
            a, rm, wpa, wm, we, wr, pgrm, pgm, pge, pgr, pda, pdr, d0, d1, d2, d3, pdw, n_rows, feps, frs);
        dim3 rgrid(88, 4), rblk(8, 16);
        reduce_partial_dw_fast_kernel<<<rgrid, rblk, 0, stream>>>(pdw, d0, d1, d2, d3, nullptr, nullptr, n_ctas, 4);
    }
}

void post_ffn_res_scale_bwd_exact(
    torch::Tensor x1, torch::Tensor x2, torch::Tensor ffn_sum, torch::Tensor res_mid,
    torch::Tensor w1, torch::Tensor w2, torch::Tensor w_post, torch::Tensor layer_scalar,
    torch::Tensor dy,
    torch::Tensor dx1, torch::Tensor dx2, torch::Tensor dres,
    torch::Tensor dw1, torch::Tensor dw2, torch::Tensor dw_post, torch::Tensor d_scalar,
    torch::Tensor partial_dw, torch::Tensor partial_ds, double eps) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(x1.size(0));
    int n_ctas = static_cast<int>(partial_dw.size(1));
    auto px1 = reinterpret_cast<const __nv_bfloat16*>(x1.data_ptr());
    auto px2 = reinterpret_cast<const __nv_bfloat16*>(x2.data_ptr());
    auto ps  = reinterpret_cast<const __nv_bfloat16*>(ffn_sum.data_ptr());
    auto pr  = reinterpret_cast<const __nv_bfloat16*>(res_mid.data_ptr());
    auto pw1 = reinterpret_cast<const __nv_bfloat16*>(w1.data_ptr());
    auto pw2 = reinterpret_cast<const __nv_bfloat16*>(w2.data_ptr());
    auto pwp = reinterpret_cast<const __nv_bfloat16*>(w_post.data_ptr());
    auto psc = reinterpret_cast<const __nv_bfloat16*>(layer_scalar.data_ptr());
    auto pdy = reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr());
    auto od1 = reinterpret_cast<__nv_bfloat16*>(dx1.data_ptr());
    auto od2 = reinterpret_cast<__nv_bfloat16*>(dx2.data_ptr());
    auto odr = reinterpret_cast<__nv_bfloat16*>(dres.data_ptr());
    auto pdw = partial_dw.data_ptr<float>();
    auto pds = partial_ds.data_ptr<float>();
    float feps = static_cast<float>(eps);
    constexpr size_t sm_bytes = (128 + 3 * 2816) * sizeof(float);

    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(post_ffn_bwd_smem3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_bytes);
        attr_set = true;
    }

    if (n_rows >= 2048 && n_ctas >= 352) {
        post_ffn_bwd_smem3_kernel<<<n_ctas, 352, sm_bytes, stream>>>(
            px1, px2, ps, pr, pw1, pw2, pwp, psc, pdy, od1, od2, odr, pdw, pds, n_rows, feps);
    } else {
        post_ffn_bwd_reg2_kernel<<<n_ctas, 352, 0, stream>>>(
            px1, px2, ps, pr, pw1, pw2, pwp, psc, pdy, od1, od2, odr, pdw, pds, n_rows, feps);
    }
    dim3 rgrid(88, 4), rblk(8, 16);
    reduce_partial_dw_fast_kernel<<<rgrid, rblk, 0, stream>>>(
        pdw,
        reinterpret_cast<__nv_bfloat16*>(dw1.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dw2.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dw_post.data_ptr()),
        nullptr, pds, reinterpret_cast<__nv_bfloat16*>(d_scalar.data_ptr()), n_ctas, 3);
}

void rmsnorm_bwd_2816_exact(
    torch::Tensor x, torch::Tensor w, torch::Tensor dy,
    torch::Tensor dx, torch::Tensor dw, torch::Tensor partial_dw,
    double eps, bool need_dw) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(x.size(0));
    auto px = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    auto pw = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
    auto pdy = reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr());
    auto pdx = reinterpret_cast<__nv_bfloat16*>(dx.data_ptr());
    float feps = static_cast<float>(eps);

    if (n_rows <= 0) return;
    if (!need_dw) {
        static int sm_cnt = 0;
        if (sm_cnt == 0) sm_cnt = get_sm_count();
        int cap = (n_rows >= 2048) ? (4 * sm_cnt) : (2 * sm_cnt);
        int n_ctas = (n_rows < cap) ? n_rows : cap;
        if (n_rows >= 2048) {
            rmsnorm_bwd_352_kernel<true, false, false><<<n_ctas, 352, 0, stream>>>(
                px, pw, pdy, pdx, nullptr, nullptr, n_rows, feps);
        } else {
            rmsnorm_bwd_352_kernel<false, false, false><<<n_ctas, 352, 0, stream>>>(
                px, pw, pdy, pdx, nullptr, nullptr, n_rows, feps);
        }
        return;
    }

    int n_ctas = static_cast<int>(partial_dw.size(0));
    auto odw = reinterpret_cast<__nv_bfloat16*>(dw.data_ptr());
    auto pdw = partial_dw.data_ptr<float>();
    static int max_coop_cs = 0, max_coop_pln = 0;
    if (max_coop_cs == 0) {
        max_coop_cs = max_coop_grid_for((const void*)rmsnorm_bwd_352_kernel<true, true, true>, 352, 0);
        max_coop_pln = max_coop_grid_for((const void*)rmsnorm_bwd_352_kernel<false, true, true>, 352, 0);
    }

    if (n_rows >= 2048) {
        if (n_ctas >= 88 && n_ctas <= max_coop_cs) {
            void* args[] = {&px, &pw, &pdy, &pdx, &odw, &pdw, &n_rows, &feps};
            cudaLaunchCooperativeKernel((void*)rmsnorm_bwd_352_kernel<true, true, true>, dim3(n_ctas), dim3(352), args, 0, stream);
        } else {
            rmsnorm_bwd_352_kernel<true, true, false><<<n_ctas, 352, 0, stream>>>(px, pw, pdy, pdx, odw, pdw, n_rows, feps);
            dim3 rgrid(88, 1), rblk(8, 16);
            reduce_partial_dw_fast_kernel<<<rgrid, rblk, 0, stream>>>(pdw, odw, nullptr, nullptr, nullptr, nullptr, nullptr, n_ctas, 1);
        }
    } else {
        if (n_ctas >= 88 && n_ctas <= max_coop_pln) {
            void* args[] = {&px, &pw, &pdy, &pdx, &odw, &pdw, &n_rows, &feps};
            cudaLaunchCooperativeKernel((void*)rmsnorm_bwd_352_kernel<false, true, true>, dim3(n_ctas), dim3(352), args, 0, stream);
        } else {
            rmsnorm_bwd_352_kernel<false, true, false><<<n_ctas, 352, 0, stream>>>(px, pw, pdy, pdx, odw, pdw, n_rows, feps);
            dim3 rgrid(88, 1), rblk(8, 16);
            reduce_partial_dw_fast_kernel<<<rgrid, rblk, 0, stream>>>(pdw, odw, nullptr, nullptr, nullptr, nullptr, nullptr, n_ctas, 1);
        }
    }
}

void qkv_norm_rope_fwd_exact(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor qw, torch::Tensor kw, torch::Tensor cos, torch::Tensor sin,
    torch::Tensor qo, torch::Tensor ko, torch::Tensor vo,
    int64_t sq_b, int64_t sq_s, int64_t sq_h,
    int64_t sk_b, int64_t sk_s, int64_t sk_h,
    int64_t sv_b, int64_t sv_s, int64_t sv_h,
    int64_t sc_b, int64_t sc_s, int64_t ss_b, int64_t ss_s,
    int B, int S, int H_Q, int H_KV, int D,
    double eps, bool out_bshd, bool k_eq_v) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_tok = B * S;
    if (n_tok <= 0) return;
    auto pq = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
    auto pk = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr());
    auto pv = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr());
    auto pqw = reinterpret_cast<const __nv_bfloat16*>(qw.data_ptr());
    auto pkw = reinterpret_cast<const __nv_bfloat16*>(kw.data_ptr());
    auto pco = reinterpret_cast<const __nv_bfloat16*>(cos.data_ptr());
    auto psi = reinterpret_cast<const __nv_bfloat16*>(sin.data_ptr());
    auto oq = reinterpret_cast<__nv_bfloat16*>(qo.data_ptr());
    auto ok = reinterpret_cast<__nv_bfloat16*>(ko.data_ptr());
    auto ov = reinterpret_cast<__nv_bfloat16*>(vo.data_ptr());
    float feps = static_cast<float>(eps);

    if (D == 256 && H_Q == 16 && H_KV == 8 && !k_eq_v) {
        if (out_bshd) {
            qkv_fwd_sliding256_exact_kernel<true><<<n_tok, 256, 0, stream>>>(
                pq, pk, pv, pqw, pkw, pco, psi, oq, ok, ov,
                sq_b, sq_s, sq_h, sk_b, sk_s, sk_h, sv_b, sv_s, sv_h, sc_b, sc_s, ss_b, ss_s, S, feps);
        } else {
            qkv_fwd_sliding256_exact_kernel<false><<<n_tok, 256, 0, stream>>>(
                pq, pk, pv, pqw, pkw, pco, psi, oq, ok, ov,
                sq_b, sq_s, sq_h, sk_b, sk_s, sk_h, sv_b, sv_s, sv_h, sc_b, sc_s, ss_b, ss_s, S, feps);
        }
    } else if (D == 512 && H_Q == 16 && H_KV == 2 && k_eq_v) {
        if (out_bshd) {
            qkv_fwd_global512_exact_kernel<true><<<n_tok, 256, 0, stream>>>(
                pq, pk, pqw, pkw, pco, psi, oq, ok, ov,
                sq_b, sq_s, sq_h, sk_b, sk_s, sk_h, sc_b, sc_s, ss_b, ss_s, S, feps);
        } else {
            qkv_fwd_global512_exact_kernel<false><<<n_tok, 256, 0, stream>>>(
                pq, pk, pqw, pkw, pco, psi, oq, ok, ov,
                sq_b, sq_s, sq_h, sk_b, sk_s, sk_h, sc_b, sc_s, ss_b, ss_s, S, feps);
        }
    }
}

void qkv_norm_rope_bwd_exact(
    torch::Tensor gq, torch::Tensor gk, torch::Tensor gv,
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor qw, torch::Tensor kw, torch::Tensor cos, torch::Tensor sin,
    torch::Tensor dq, torch::Tensor dk, torch::Tensor dv,
    torch::Tensor dqw, torch::Tensor dkw,
    torch::Tensor pdqw, torch::Tensor pdkw,
    int64_t sgq_b, int64_t sgq_s, int64_t sgq_h,
    int64_t sgk_b, int64_t sgk_s, int64_t sgk_h,
    int64_t sgv_b, int64_t sgv_s, int64_t sgv_h,
    int64_t sq_b, int64_t sq_s, int64_t sq_h,
    int64_t sk_b, int64_t sk_s, int64_t sk_h,
    int64_t sv_b, int64_t sv_s, int64_t sv_h,
    int64_t sc_b, int64_t sc_s, int64_t ss_b, int64_t ss_s,
    int B, int S, int H_Q, int H_KV, int D,
    double eps, bool k_eq_v, bool need_dw) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_ctas = static_cast<int>(pdqw.size(0));
    if (B <= 0 || S <= 0 || n_ctas <= 0) return;
    auto pgq = reinterpret_cast<const __nv_bfloat16*>(gq.data_ptr());
    auto pgk = reinterpret_cast<const __nv_bfloat16*>(gk.data_ptr());
    auto pgv = reinterpret_cast<const __nv_bfloat16*>(gv.data_ptr());
    auto pq  = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
    auto pk  = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr());
    auto pv  = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr());
    auto pqw = reinterpret_cast<const __nv_bfloat16*>(qw.data_ptr());
    auto pkw = reinterpret_cast<const __nv_bfloat16*>(kw.data_ptr());
    auto pco = reinterpret_cast<const __nv_bfloat16*>(cos.data_ptr());
    auto psi = reinterpret_cast<const __nv_bfloat16*>(sin.data_ptr());
    auto odq = reinterpret_cast<__nv_bfloat16*>(dq.data_ptr());
    auto odk = reinterpret_cast<__nv_bfloat16*>(dk.data_ptr());
    auto odv = reinterpret_cast<__nv_bfloat16*>(dv.data_ptr());
    auto odqw = reinterpret_cast<__nv_bfloat16*>(dqw.data_ptr());
    auto odkw = reinterpret_cast<__nv_bfloat16*>(dkw.data_ptr());
    auto pq_p = pdqw.data_ptr<float>();
    auto pk_p = pdkw.data_ptr<float>();
    float feps = static_cast<float>(eps);

    if (D == 256 && H_Q == 16 && H_KV == 8 && !k_eq_v) {
        if (!need_dw) {
            qkv_bwd_slid256_kernel<false, false><<<n_ctas, 256, 0, stream>>>(
                pgq, pgk, pgv, pq, pk, pv, pqw, pkw, pco, psi, odq, odk, odv, nullptr, nullptr, nullptr, nullptr,
                sgq_b, sgq_s, sgq_h, sgk_b, sgk_s, sgk_h, sgv_b, sgv_s, sgv_h,
                sq_b, sq_s, sq_h, sk_b, sk_s, sk_h, sv_b, sv_s, sv_h, sc_b, sc_s, ss_b, ss_s, B, S, feps);
            return;
        }
        static int max_coop_s = 0;
        if (max_coop_s == 0) max_coop_s = max_coop_grid_for((const void*)qkv_bwd_slid256_kernel<true, true>, 256, 0);
        if (n_ctas >= 16 && n_ctas <= max_coop_s) {
            void* args[] = {&pgq, &pgk, &pgv, &pq, &pk, &pv, &pqw, &pkw, &pco, &psi, &odq, &odk, &odv, &odqw, &odkw, &pq_p, &pk_p,
                            &sgq_b, &sgq_s, &sgq_h, &sgk_b, &sgk_s, &sgk_h, &sgv_b, &sgv_s, &sgv_h,
                            &sq_b, &sq_s, &sq_h, &sk_b, &sk_s, &sk_h, &sv_b, &sv_s, &sv_h, &sc_b, &sc_s, &ss_b, &ss_s, &B, &S, &feps};
            cudaLaunchCooperativeKernel((void*)qkv_bwd_slid256_kernel<true, true>, dim3(n_ctas), dim3(256), args, 0, stream);
        } else {
            qkv_bwd_slid256_kernel<true, false><<<n_ctas, 256, 0, stream>>>(
                pgq, pgk, pgv, pq, pk, pv, pqw, pkw, pco, psi, odq, odk, odv, odqw, odkw, pq_p, pk_p,
                sgq_b, sgq_s, sgq_h, sgk_b, sgk_s, sgk_h, sgv_b, sgv_s, sgv_h,
                sq_b, sq_s, sq_h, sk_b, sk_s, sk_h, sv_b, sv_s, sv_h, sc_b, sc_s, ss_b, ss_s, B, S, feps);
            dim3 rgrid(D / 32, 2), rblk(8, 16);
            reduce_qkv_dw_kernel<<<rgrid, rblk, 0, stream>>>(pq_p, pk_p, odqw, odkw, n_ctas, D);
        }
    } else if (D == 512 && H_Q == 16 && H_KV == 2 && k_eq_v) {
        if (!need_dw) {
            qkv_bwd_glob512_kernel<false, false><<<n_ctas, 320, 0, stream>>>(
                pgq, pgk, pgv, pq, pk, pqw, pkw, pco, psi, odq, odk, nullptr, nullptr, nullptr, nullptr,
                sgq_b, sgq_s, sgq_h, sgk_b, sgk_s, sgk_h, sgv_b, sgv_s, sgv_h,
                sq_b, sq_s, sq_h, sk_b, sk_s, sk_h, sc_b, sc_s, ss_b, ss_s, B, S, feps);
            return;
        }
        static int max_coop_g = 0;
        if (max_coop_g == 0) max_coop_g = max_coop_grid_for((const void*)qkv_bwd_glob512_kernel<true, true>, 320, 0);
        if (n_ctas >= 32 && n_ctas <= max_coop_g) {
            void* args[] = {&pgq, &pgk, &pgv, &pq, &pk, &pqw, &pkw, &pco, &psi, &odq, &odk, &odqw, &odkw, &pq_p, &pk_p,
                            &sgq_b, &sgq_s, &sgq_h, &sgk_b, &sgk_s, &sgk_h, &sgv_b, &sgv_s, &sgv_h,
                            &sq_b, &sq_s, &sq_h, &sk_b, &sk_s, &sk_h, &sc_b, &sc_s, &ss_b, &ss_s, &B, &S, &feps};
            cudaLaunchCooperativeKernel((void*)qkv_bwd_glob512_kernel<true, true>, dim3(n_ctas), dim3(320), args, 0, stream);
        } else {
            qkv_bwd_glob512_kernel<true, false><<<n_ctas, 320, 0, stream>>>(
                pgq, pgk, pgv, pq, pk, pqw, pkw, pco, psi, odq, odk, odqw, odkw, pq_p, pk_p,
                sgq_b, sgq_s, sgq_h, sgk_b, sgk_s, sgk_h, sgv_b, sgv_s, sgv_h,
                sq_b, sq_s, sq_h, sk_b, sk_s, sk_h, sc_b, sc_s, ss_b, ss_s, B, S, feps);
            dim3 rgrid(D / 32, 2), rblk(8, 16);
            reduce_qkv_dw_kernel<<<rgrid, rblk, 0, stream>>>(pq_p, pk_p, odqw, odkw, n_ctas, D);
        }
    }
}

void fast_sum_f32_zero_memset(torch::Tensor x, torch::Tensor scratch, torch::Tensor out) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int64_t n = x.numel();
    int64_t nv4 = n / 4;
    const float* px = x.data_ptr<float>();
    float* ps = scratch.data_ptr<float>();
    float* po = out.data_ptr<float>();
    int n_blocks = static_cast<int>(scratch.numel());
    if (n_blocks <= 0) return;

    static int max_coop_sum = 0;
    if (max_coop_sum == 0) {
        max_coop_sum = max_coop_grid_for((const void*)fast_sum_f32_coop_kernel, 512, 0);
    }
    if (n_blocks >= 1 && n_blocks <= max_coop_sum) {
        void* args[] = {&px, &ps, &po, &nv4, &n};
        cudaLaunchCooperativeKernel((void*)fast_sum_f32_coop_kernel, dim3(n_blocks), dim3(512), args, 0, stream);
    } else {
        fast_sum_f32_stage1_kernel<<<n_blocks, 256, 0, stream>>>(px, ps, nv4, n);
        fast_sum_f32_stage2_kernel<<<1, 128, 0, stream>>>(ps, po, n_blocks);
    }
}

void softcap_ce_inplace_bf16_exact(
    torch::Tensor logits, torch::Tensor targets, torch::Tensor loss_out,
    torch::Tensor correct_out, torch::Tensor inv_denom_t,
    double logit_scale, double softcap, double inv_softcap, double inv_denom_scalar,
    bool has_scale, bool has_softcap, bool has_inv_denom_ptr) {
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == torch::kBFloat16, "logits must be CUDA bf16");
    TORCH_CHECK(logits.dim() == 2 && logits.stride(1) == 1, "logits must be 2D with last-dim stride 1");
    int n_rows = static_cast<int>(logits.size(0));
    int n_cols = static_cast<int>(logits.size(1));
    if (n_rows <= 0 || n_cols <= 0) return;
    int64_t stride_row = logits.stride(0);
    TORCH_CHECK(
        (reinterpret_cast<uintptr_t>(logits.data_ptr()) & 15) == 0 && (stride_row & 7) == 0,
        "softcap_ce_inplace_bf16_exact requires 16-byte aligned logits base pointer and row stride multiple of 8");
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    auto lp = bf16_ptr(logits);
    const int64_t* tp = targets.data_ptr<int64_t>();
    float* lop = loss_out.data_ptr<float>();
    int32_t* cop = correct_out.data_ptr<int32_t>();
    const float* idp = has_inv_denom_ptr ? inv_denom_t.data_ptr<float>() : nullptr;
    float ls = static_cast<float>(logit_scale);
    float sc = static_cast<float>(softcap);
    float isc = static_cast<float>(inv_softcap);
    float ids = static_cast<float>(inv_denom_scalar);
    int mode = (has_scale ? 4 : 0) | (has_softcap ? 2 : 0) | (has_inv_denom_ptr ? 1 : 0);
    switch (mode) {
        case 0: softcap_ce_inplace_vec8_kernel<1024, false, false, false><<<n_rows, 1024, 0, stream>>>(lp, tp, lop, cop, idp, n_rows, n_cols, stride_row, ls, sc, isc, ids); break;
        case 1: softcap_ce_inplace_vec8_kernel<1024, false, false, true> <<<n_rows, 1024, 0, stream>>>(lp, tp, lop, cop, idp, n_rows, n_cols, stride_row, ls, sc, isc, ids); break;
        case 2: softcap_ce_inplace_vec8_kernel<1024, false, true,  false><<<n_rows, 1024, 0, stream>>>(lp, tp, lop, cop, idp, n_rows, n_cols, stride_row, ls, sc, isc, ids); break;
        case 3: softcap_ce_inplace_vec8_kernel<1024, false, true,  true> <<<n_rows, 1024, 0, stream>>>(lp, tp, lop, cop, idp, n_rows, n_cols, stride_row, ls, sc, isc, ids); break;
        case 4: softcap_ce_inplace_vec8_kernel<1024, true,  false, false><<<n_rows, 1024, 0, stream>>>(lp, tp, lop, cop, idp, n_rows, n_cols, stride_row, ls, sc, isc, ids); break;
        case 5: softcap_ce_inplace_vec8_kernel<1024, true,  false, true> <<<n_rows, 1024, 0, stream>>>(lp, tp, lop, cop, idp, n_rows, n_cols, stride_row, ls, sc, isc, ids); break;
        case 6: softcap_ce_inplace_vec8_kernel<1024, true,  true,  false><<<n_rows, 1024, 0, stream>>>(lp, tp, lop, cop, idp, n_rows, n_cols, stride_row, ls, sc, isc, ids); break;
        case 7: softcap_ce_inplace_vec8_kernel<1024, true,  true,  true> <<<n_rows, 1024, 0, stream>>>(lp, tp, lop, cop, idp, n_rows, n_cols, stride_row, ls, sc, isc, ids); break;
    }
}

void gather_rows_bounded_2816_cuda(
    torch::Tensor src, torch::Tensor idx, torch::Tensor n_valid_ptr, torch::Tensor out) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dispatch_gather_2816<false>(
        bf16_cptr(src), nullptr, idx, n_valid_ptr, bf16_ptr(out),
        idx.size(0), 0, src.stride(0), 0, out.stride(0), stream);
}

void gather_rows_bounded_split_2816_cuda(
    torch::Tensor src0, torch::Tensor src1, torch::Tensor idx, torch::Tensor n_valid_ptr, torch::Tensor out) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dispatch_gather_2816<true>(
        bf16_cptr(src0), bf16_cptr(src1), idx, n_valid_ptr, bf16_ptr(out),
        idx.size(0), src0.size(0), src0.stride(0), src1.stride(0), out.stride(0), stream);
}
"""


@functools.lru_cache(maxsize=1)
def get_gemma4_cuda_ext() -> Any | None:
    """Compile and cache strict-IEEE Gemma 4 CUDA C++ kernels once per process on SM90+ GPUs."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        return None
    if shutil.which("nvcc") is None and not os.path.exists("/usr/local/cuda/bin/nvcc"):
        return None
    try:
        major, minor = torch.cuda.get_device_capability()
        prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        try:
            cpp_ext = importlib.import_module("torch.utils.cpp_extension")
            return cpp_ext.load_inline(
                name="halo_gemma4_cuda_ops_v14",
                cpp_sources=_CPP_SRC,
                cuda_sources=_CUDA_SRC,
                functions=[
                    "post_attn_pre_ffn_exact",
                    "post_ffn_res_scale_exact",
                    "post_ffn_res_scale_add_exact",
                    "router_warp_top8_exact",
                    "router_softmax_exact",
                    "router_post_topk_exact",
                    "router_topk_renorm_scale_bwd_exact",
                    "causal_softmax_fwd_exact",
                    "causal_softmax_bwd_exact",
                    "causal_softmax_bwd_bf16_exact",
                    "causal_softmax_chunk_fwd_exact",
                    "causal_softmax_chunk_fwd_fp32_exact",
                    "causal_softmax_chunk_bwd_bf16_exact",
                    "causal_softmax_chunk_bwd_fp32_exact",
                    "expand_kv_gqa2_cuda",
                    "reduce_dkv_gqa2_cuda",
                    "post_attn_pre_ffn_bwd_exact",
                    "post_ffn_res_scale_bwd_exact",
                    "rmsnorm_bwd_2816_exact",
                    "qkv_norm_rope_fwd_exact",
                    "qkv_norm_rope_bwd_exact",
                    "fast_sum_f32_zero_memset",
                    "softcap_ce_inplace_bf16_exact",
                    "gather_rows_bounded_2816_cuda",
                    "gather_rows_bounded_split_2816_cuda",
                ],
                extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
                with_cuda=True,
                verbose=False,
            )
        finally:
            if prev_arch is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch
    except Exception as exc:
        logger.warning("halo_gemma4_cuda_ops JIT compile unavailable, falling back to Triton/ATen: %s", exc)
        return None
