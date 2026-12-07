"""Strict-IEEE CUDA C++ fused forward kernels for Gemma 4 RMSNorms, 128-expert warp router, and causal softmax."""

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
void router_warp_top8_exact(
    torch::Tensor logits, torch::Tensor per_expert_scale,
    torch::Tensor probs_out, torch::Tensor topk_idx, torch::Tensor topk_p,
    torch::Tensor topk_weights, torch::Tensor inv_sum);
void router_softmax_exact(
    torch::Tensor logits, torch::Tensor probs_out);
void router_post_topk_exact(
    torch::Tensor topk_p, torch::Tensor topk_idx, torch::Tensor per_expert_scale,
    torch::Tensor topk_weights, torch::Tensor inv_sum);
void causal_softmax_fwd_exact(
    torch::Tensor scores, torch::Tensor probs_bf16, torch::Tensor probs_fp32,
    int q_len, int kv_len, double scale, bool apply_scale, bool save_fp32);
void causal_softmax_bwd_exact(
    torch::Tensor dp, torch::Tensor probs_fp32, torch::Tensor ds,
    int q_len, int kv_len, double scale, bool apply_scale);
void causal_softmax_bwd_bf16_exact(
    torch::Tensor dp, torch::Tensor probs_bf16, torch::Tensor ds,
    int q_len, int kv_len, double scale, bool apply_scale);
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
void fast_sum_f32_zero_memset(
    torch::Tensor x, torch::Tensor scratch, torch::Tensor out);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

template<int BLOCK_THREADS, int H>
__global__ void post_attn_pre_ffn_exact_kernel(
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
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    constexpr int N_VEC = H / 8;
    constexpr int VEC_ITERS = (N_VEC + BLOCK_THREADS - 1) / BLOCK_THREADS;

    const int64_t row_off = static_cast<int64_t>(row) * H;
    const float4* a_v = reinterpret_cast<const float4*>(attn_out + row_off);
    const float4* r_v = reinterpret_cast<const float4*>(residual + row_off);
    const float4* wpa_v = reinterpret_cast<const float4*>(w_pa);
    const float4* wmlp_v = reinterpret_cast<const float4*>(w_mlp);
    const float4* wmoe_v = reinterpret_cast<const float4*>(w_moe);
    const float4* wr_v = reinterpret_cast<const float4*>(w_router);
    float4* rm_v = reinterpret_cast<float4*>(res_mid + row_off);
    float4* hmlp_v = reinterpret_cast<float4*>(h_mlp + row_off);
    float4* hmoe_v = reinterpret_cast<float4*>(h_moe + row_off);
    float4* hr_v = reinterpret_cast<float4*>(h_router + row_off);

    __shared__ float smem[NUM_WARPS];

    float4 a_reg[VEC_ITERS];
    float sum_a = 0.0f;
    #pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        int idx = tid + k * BLOCK_THREADS;
        if (idx < N_VEC) {
            float4 v = a_v[idx];
            a_reg[k] = v;
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                sum_a = fmaf(f.x, f.x, sum_a);
                sum_a = fmaf(f.y, f.y, sum_a);
            }
        }
    }
    sum_a = warp_sum(sum_a);
    if (lane == 0) smem[wid] = sum_a;
    __syncthreads();
    float tot_a = (tid < NUM_WARPS) ? smem[tid] : 0.0f;
    if (wid == 0) {
        tot_a = warp_sum(tot_a);
        if (lane == 0) smem[0] = rsqrtf(tot_a / static_cast<float>(H) + eps);
    }
    __syncthreads();
    float rstd_a = smem[0];

    float4 rm_reg[VEC_ITERS];
    float sum_rm = 0.0f;
    #pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        int idx = tid + k * BLOCK_THREADS;
        if (idx < N_VEC) {
            float4 rv = r_v[idx];
            float4 wv = wpa_v[idx];
            float4 outv;
            const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a_reg[k]);
            const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&outv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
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
            rm_v[idx] = outv;
        }
    }
    sum_rm = warp_sum(sum_rm);
    if (lane == 0) smem[wid] = sum_rm;
    __syncthreads();
    float tot_rm = (tid < NUM_WARPS) ? smem[tid] : 0.0f;
    if (wid == 0) {
        tot_rm = warp_sum(tot_rm);
        if (lane == 0) smem[0] = rsqrtf(tot_rm / static_cast<float>(H) + eps);
    }
    __syncthreads();
    float rstd_rm = smem[0];

    #pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        int idx = tid + k * BLOCK_THREADS;
        if (idx < N_VEC) {
            float4 wm = wmlp_v[idx];
            float4 we = wmoe_v[idx];
            float4 wr = wr_v[idx];
            float4 om, oe, orv;
            const __nv_bfloat162* mp = reinterpret_cast<const __nv_bfloat162*>(&rm_reg[k]);
            const __nv_bfloat162* wmp = reinterpret_cast<const __nv_bfloat162*>(&wm);
            const __nv_bfloat162* wep = reinterpret_cast<const __nv_bfloat162*>(&we);
            const __nv_bfloat162* wrp = reinterpret_cast<const __nv_bfloat162*>(&wr);
            __nv_bfloat162* omp = reinterpret_cast<__nv_bfloat162*>(&om);
            __nv_bfloat162* oep = reinterpret_cast<__nv_bfloat162*>(&oe);
            __nv_bfloat162* orp = reinterpret_cast<__nv_bfloat162*>(&orv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 mf = __bfloat1622float2(mp[j]);
                float2 wmf = __bfloat1622float2(wmp[j]);
                float2 wef = __bfloat1622float2(wep[j]);
                float2 wrf = __bfloat1622float2(wrp[j]);
                float n0 = mf.x * rstd_rm;
                float n1 = mf.y * rstd_rm;
                omp[j] = __halves2bfloat162(__float2bfloat16(n0 * wmf.x), __float2bfloat16(n1 * wmf.y));
                oep[j] = __halves2bfloat162(__float2bfloat16(n0 * wef.x), __float2bfloat16(n1 * wef.y));
                // Bit-exact match to (x_norm * scale).bf16 * root_size_fp32 -> bf16
                float xn0 = __bfloat162float(__float2bfloat16(n0));
                float xn1 = __bfloat162float(__float2bfloat16(n1));
                float t0 = __bfloat162float(__float2bfloat16(xn0 * wrf.x));
                float t1 = __bfloat162float(__float2bfloat16(xn1 * wrf.y));
                orp[j] = __halves2bfloat162(__float2bfloat16(t0 * root_size), __float2bfloat16(t1 * root_size));
            }
            hmlp_v[idx] = om;
            hmoe_v[idx] = oe;
            hr_v[idx] = orv;
        }
    }
}

template<int BLOCK_THREADS, int H>
__global__ void post_ffn_res_scale_exact_kernel(
    const __nv_bfloat16* __restrict__ mlp_out,
    const __nv_bfloat16* __restrict__ moe_out,
    const __nv_bfloat16* __restrict__ res_mid,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2,
    const __nv_bfloat16* __restrict__ w_post,
    const __nv_bfloat16* __restrict__ layer_scalar,
    __nv_bfloat16* __restrict__ ffn_sum_out,
    __nv_bfloat16* __restrict__ out,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    constexpr int N_VEC = H / 8;
    constexpr int VEC_ITERS = (N_VEC + BLOCK_THREADS - 1) / BLOCK_THREADS;

    const int64_t row_off = static_cast<int64_t>(row) * H;
    const float4* m1_v = reinterpret_cast<const float4*>(mlp_out + row_off);
    const float4* m2_v = reinterpret_cast<const float4*>(moe_out + row_off);
    const float4* rm_v = reinterpret_cast<const float4*>(res_mid + row_off);
    const float4* w1_v = reinterpret_cast<const float4*>(w1);
    const float4* w2_v = reinterpret_cast<const float4*>(w2);
    const float4* wp_v = reinterpret_cast<const float4*>(w_post);
    float4* ffn_v = reinterpret_cast<float4*>(ffn_sum_out + row_off);
    float4* out_v = reinterpret_cast<float4*>(out + row_off);

    __shared__ float smem1[NUM_WARPS];
    __shared__ float smem2[NUM_WARPS];

    float4 r1[VEC_ITERS], r2[VEC_ITERS];
    float s1 = 0.0f, s2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        int idx = tid + k * BLOCK_THREADS;
        if (idx < N_VEC) {
            r1[k] = m1_v[idx];
            r2[k] = m2_v[idx];
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1[k]);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&r2[k]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f1 = __bfloat1622float2(p1[j]);
                float2 f2 = __bfloat1622float2(p2[j]);
                s1 = fmaf(f1.x, f1.x, s1); s1 = fmaf(f1.y, f1.y, s1);
                s2 = fmaf(f2.x, f2.x, s2); s2 = fmaf(f2.y, f2.y, s2);
            }
        }
    }
    s1 = warp_sum(s1);
    s2 = warp_sum(s2);
    if (lane == 0) { smem1[wid] = s1; smem2[wid] = s2; }
    __syncthreads();
    float t1 = (tid < NUM_WARPS) ? smem1[tid] : 0.0f;
    float t2 = (tid < NUM_WARPS) ? smem2[tid] : 0.0f;
    if (wid == 0) {
        t1 = warp_sum(t1);
        t2 = warp_sum(t2);
        if (lane == 0) {
            smem1[0] = rsqrtf(t1 / static_cast<float>(H) + eps);
            smem2[0] = rsqrtf(t2 / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();
    float rstd1 = smem1[0];
    float rstd2 = smem2[0];

    float4 ffn_reg[VEC_ITERS];
    float sf = 0.0f;
    #pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        int idx = tid + k * BLOCK_THREADS;
        if (idx < N_VEC) {
            float4 w1r = w1_v[idx];
            float4 w2r = w2_v[idx];
            float4 fs;
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1[k]);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&r2[k]);
            const __nv_bfloat162* pw1 = reinterpret_cast<const __nv_bfloat162*>(&w1r);
            const __nv_bfloat162* pw2 = reinterpret_cast<const __nv_bfloat162*>(&w2r);
            __nv_bfloat162* pfs = reinterpret_cast<__nv_bfloat162*>(&fs);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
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
            ffn_v[idx] = fs;
        }
    }
    sf = warp_sum(sf);
    if (lane == 0) smem1[wid] = sf;
    __syncthreads();
    float tf = (tid < NUM_WARPS) ? smem1[tid] : 0.0f;
    if (wid == 0) {
        tf = warp_sum(tf);
        if (lane == 0) smem1[0] = rsqrtf(tf / static_cast<float>(H) + eps);
    }
    __syncthreads();
    float rstd_f = smem1[0];
    float sc = __bfloat162float(layer_scalar[0]);

    #pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        int idx = tid + k * BLOCK_THREADS;
        if (idx < N_VEC) {
            float4 rmr = rm_v[idx];
            float4 wpr = wp_v[idx];
            float4 ov;
            const __nv_bfloat162* pfs = reinterpret_cast<const __nv_bfloat162*>(&ffn_reg[k]);
            const __nv_bfloat162* prm = reinterpret_cast<const __nv_bfloat162*>(&rmr);
            const __nv_bfloat162* pwp = reinterpret_cast<const __nv_bfloat162*>(&wpr);
            __nv_bfloat162* pov = reinterpret_cast<__nv_bfloat162*>(&ov);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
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
            out_v[idx] = ov;
        }
    }
}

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
    uint64_t raw = *reinterpret_cast<const uint64_t*>(logits + row_off + lane * 4);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f01 = __bfloat1622float2(p2[0]);
    float2 f23 = __bfloat1622float2(p2[1]);
    float v[4] = {f01.x, f01.y, f23.x, f23.y};
    int idx[4] = {lane * 4, lane * 4 + 1, lane * 4 + 2, lane * 4 + 3};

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
    float inv_s = 1.0f / rsum;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = e[i] * inv_s;
    }
    *reinterpret_cast<float4*>(probs_out + row_off + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);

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
        topk_weights[static_cast<int64_t>(warp_global) * 8 + lane] = (p_k / wsum) * sc;
        if (lane == 0) inv_sum_out[warp_global] = 1.0f / wsum;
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
    uint64_t raw = *reinterpret_cast<const uint64_t*>(logits + row_off + lane * 4);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f01 = __bfloat1622float2(p2[0]);
    float2 f23 = __bfloat1622float2(p2[1]);
    float v[4] = {f01.x, f01.y, f23.x, f23.y};

    float lmax = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
    float rmax = warp_max(lmax);
    float e0 = expf(v[0] - rmax);
    float e1 = expf(v[1] - rmax);
    float e2 = expf(v[2] - rmax);
    float e3 = expf(v[3] - rmax);
    float rsum = warp_sum((e0 + e1) + (e2 + e3));
    float inv_s = 1.0f / rsum;
    *reinterpret_cast<float4*>(probs_out + row_off + lane * 4) =
        make_float4(e0 * inv_s, e1 * inv_s, e2 * inv_s, e3 * inv_s);
}

__global__ void router_post_topk_exact_kernel(
    const float* __restrict__ topk_p,
    const int64_t* __restrict__ topk_idx,
    const __nv_bfloat16* __restrict__ per_expert_scale,
    float* __restrict__ topk_weights,
    float* __restrict__ inv_sum_out,
    int n_rows
) {
    // 1 lane per element, 8 lanes per row -> 4 rows per warp, 16 rows per 128-thread CTA!
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = tid >> 3;
    const int k = tid & 7;
    if (row >= n_rows) return;

    const int64_t off = static_cast<int64_t>(row) * 8 + k;
    float p = topk_p[off];
    int64_t idx = topk_idx[off];
    float sum_p = p;
    sum_p += __shfl_xor_sync(0xffffffff, sum_p, 4);
    sum_p += __shfl_xor_sync(0xffffffff, sum_p, 2);
    sum_p += __shfl_xor_sync(0xffffffff, sum_p, 1);
    float sc = __bfloat162float(per_expert_scale[idx]);
    topk_weights[off] = (p / sum_p) * sc;
    if (k == 0) inv_sum_out[row] = 1.0f / sum_p;
}

template<int BLOCK_THREADS, int MAX_S>
__global__ void causal_softmax_fwd_exact_kernel(
    const float* __restrict__ scores,
    __nv_bfloat16* __restrict__ probs_bf16,
    float* __restrict__ probs_fp32,
    int q_len,
    float scale,
    bool apply_scale,
    bool save_fp32
) {
    const int row = blockIdx.x;
    const int q_pos = row % q_len;
    const int valid_len = q_pos + 1;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    constexpr int VEC_ITERS = MAX_S / (BLOCK_THREADS * 4);

    const int64_t base = static_cast<int64_t>(row) * MAX_S;
    const float4* s_v = reinterpret_cast<const float4*>(scores + base);
    uint64_t* pb_v = reinterpret_cast<uint64_t*>(probs_bf16 + base);
    float4* pf_v = save_fp32 ? reinterpret_cast<float4*>(probs_fp32 + base) : nullptr;

    __shared__ float smem[NUM_WARPS];
    const int n_vec_valid = (valid_len + 3) >> 2;

    float4 regs[VEC_ITERS];
    float lmax = -INFINITY;
    #pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        int vi = tid + k * BLOCK_THREADS;
        if (vi < n_vec_valid) {
            float4 v = s_v[vi];
            int c0 = vi * 4;
            if (apply_scale) { v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale; }
            if (c0 + 3 >= valid_len) {
                if (c0 >= valid_len) v.x = -INFINITY;
                if (c0 + 1 >= valid_len) v.y = -INFINITY;
                if (c0 + 2 >= valid_len) v.z = -INFINITY;
                if (c0 + 3 >= valid_len) v.w = -INFINITY;
            }
            regs[k] = v;
            lmax = fmaxf(lmax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    }
    lmax = warp_max(lmax);
    if (lane == 0) smem[wid] = lmax;
    __syncthreads();
    float rmax = (tid < NUM_WARPS) ? smem[tid] : -INFINITY;
    if (wid == 0) {
        rmax = warp_max(rmax);
        if (lane == 0) smem[0] = rmax;
    }
    __syncthreads();
    rmax = smem[0];

    float lsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        int vi = tid + k * BLOCK_THREADS;
        if (vi < n_vec_valid) {
            float4 v = regs[k];
            int c0 = vi * 4;
            v.x = (c0 < valid_len) ? expf(v.x - rmax) : 0.0f;
            v.y = (c0 + 1 < valid_len) ? expf(v.y - rmax) : 0.0f;
            v.z = (c0 + 2 < valid_len) ? expf(v.z - rmax) : 0.0f;
            v.w = (c0 + 3 < valid_len) ? expf(v.w - rmax) : 0.0f;
            regs[k] = v;
            lsum += (v.x + v.y) + (v.z + v.w);
        }
    }
    lsum = warp_sum(lsum);
    if (lane == 0) smem[wid] = lsum;
    __syncthreads();
    float rsum = (tid < NUM_WARPS) ? smem[tid] : 0.0f;
    if (wid == 0) {
        rsum = warp_sum(rsum);
        if (lane == 0) smem[0] = 1.0f / rsum;
    }
    __syncthreads();
    float inv_sum = smem[0];

    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        int vi = tid + k * BLOCK_THREADS;
        if (vi < n_vec_valid) {
            float4 v = regs[k];
            v.x *= inv_sum; v.y *= inv_sum; v.z *= inv_sum; v.w *= inv_sum;
            uint64_t packed;
            __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&packed);
            pp[0] = __floats2bfloat162_rn(v.x, v.y);
            pp[1] = __floats2bfloat162_rn(v.z, v.w);
            pb_v[vi] = packed;
            if (save_fp32) pf_v[vi] = v;
        } else {
            pb_v[vi] = 0ULL;
            if (save_fp32) pf_v[vi] = z4;
        }
    }
}

template<int BLOCK_THREADS, int MAX_S>
__global__ void causal_softmax_bwd_exact_kernel(
    const __nv_bfloat16* __restrict__ dp,
    const float* __restrict__ probs_fp32,
    __nv_bfloat16* __restrict__ ds,
    int q_len,
    float scale,
    bool apply_scale
) {
    const int row = blockIdx.x;
    const int q_pos = row % q_len;
    const int valid_len = q_pos + 1;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    constexpr int VEC_ITERS = MAX_S / (BLOCK_THREADS * 4);

    const int64_t base = static_cast<int64_t>(row) * MAX_S;
    const uint64_t* dp_v = reinterpret_cast<const uint64_t*>(dp + base);
    const float4* p_v = reinterpret_cast<const float4*>(probs_fp32 + base);
    uint64_t* ds_v = reinterpret_cast<uint64_t*>(ds + base);

    __shared__ float smem[NUM_WARPS];
    const int n_vec_valid = (valid_len + 3) >> 2;

    float4 dpr[VEC_ITERS], pr[VEC_ITERS];
    float ldot = 0.0f;
    #pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        int vi = tid + k * BLOCK_THREADS;
        if (vi < n_vec_valid) {
            uint64_t raw = dp_v[vi];
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 f01 = __bfloat1622float2(bp[0]);
            float2 f23 = __bfloat1622float2(bp[1]);
            float4 pv = p_v[vi];
            float4 dv = make_float4(f01.x, f01.y, f23.x, f23.y);
            dpr[k] = dv;
            pr[k] = pv;
            ldot = fmaf(dv.x, pv.x, ldot);
            ldot = fmaf(dv.y, pv.y, ldot);
            ldot = fmaf(dv.z, pv.z, ldot);
            ldot = fmaf(dv.w, pv.w, ldot);
        }
    }
    ldot = warp_sum(ldot);
    if (lane == 0) smem[wid] = ldot;
    __syncthreads();
    float dot = (tid < NUM_WARPS) ? smem[tid] : 0.0f;
    if (wid == 0) {
        dot = warp_sum(dot);
        if (lane == 0) smem[0] = dot;
    }
    __syncthreads();
    dot = smem[0];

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
            uint64_t packed;
            __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&packed);
            pp[0] = __floats2bfloat162_rn(x0, x1);
            pp[1] = __floats2bfloat162_rn(x2, x3);
            ds_v[vi] = packed;
        } else {
            ds_v[vi] = 0ULL;
        }
    }
}

__device__ __forceinline__ float block_sum_11warps(float v, float* smem) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float tot = (tid < 11) ? smem[tid] : 0.0f;
    if (wid == 0) {
        tot = warp_sum(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    return smem[0];
}

__global__ void post_attn_bwd_352_kernel(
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
    float* __restrict__ partial_dw,
    int n_rows, float eps, float root_size
) {
    constexpr int H = 2816;
    const int pid = blockIdx.x;
    const int n_ctas = gridDim.x;
    const int tid = threadIdx.x;
    __shared__ float smem[16];

    float4 wpav = reinterpret_cast<const float4*>(w_pa)[tid];
    float4 wmv = reinterpret_cast<const float4*>(w_mlp)[tid];
    float4 wev = reinterpret_cast<const float4*>(w_moe)[tid];
    float4 wrv = reinterpret_cast<const float4*>(w_router)[tid];
    float2 wpa[4], wm[4], we[4], wr[4];
    const __nv_bfloat162* p_wpa = reinterpret_cast<const __nv_bfloat162*>(&wpav);
    const __nv_bfloat162* p_wm = reinterpret_cast<const __nv_bfloat162*>(&wmv);
    const __nv_bfloat162* p_we = reinterpret_cast<const __nv_bfloat162*>(&wev);
    const __nv_bfloat162* p_wr = reinterpret_cast<const __nv_bfloat162*>(&wrv);
    float2 acc_wpa[4], acc_wm[4], acc_we[4], acc_wr[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        wpa[j] = __bfloat1622float2(p_wpa[j]);
        wm[j] = __bfloat1622float2(p_wm[j]);
        we[j] = __bfloat1622float2(p_we[j]);
        wr[j] = __bfloat1622float2(p_wr[j]);
        acc_wpa[j] = make_float2(0.0f, 0.0f);
        acc_wm[j] = make_float2(0.0f, 0.0f);
        acc_we[j] = make_float2(0.0f, 0.0f);
        acc_wr[j] = make_float2(0.0f, 0.0f);
    }

    const int base_rows = n_rows / n_ctas;
    const int extra = n_rows % n_ctas;
    const int r_start = pid * base_rows + (pid < extra ? pid : extra);
    const int r_end = r_start + base_rows + (pid < extra ? 1 : 0);

    for (int r = r_start; r < r_end; ++r) {
        const int64_t row_off = static_cast<int64_t>(r) * H;
        float4 rmv = reinterpret_cast<const float4*>(res_mid + row_off)[tid];
        const __nv_bfloat162* prm = reinterpret_cast<const __nv_bfloat162*>(&rmv);
        float2 rm[4];
        float s_rm = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            rm[j] = __bfloat1622float2(prm[j]);
            s_rm = fmaf(rm[j].x, rm[j].x, s_rm);
            s_rm = fmaf(rm[j].y, rm[j].y, s_rm);
        }
        float rstd_m = rsqrtf(block_sum_11warps(s_rm, smem) / 2816.0f + eps);

        float4 gmv = reinterpret_cast<const float4*>(gm + row_off)[tid];
        float4 gev = reinterpret_cast<const float4*>(ge + row_off)[tid];
        float4 grv = reinterpret_cast<const float4*>(gr + row_off)[tid];
        const __nv_bfloat162* pgm = reinterpret_cast<const __nv_bfloat162*>(&gmv);
        const __nv_bfloat162* pge = reinterpret_cast<const __nv_bfloat162*>(&gev);
        const __nv_bfloat162* pgr = reinterpret_cast<const __nv_bfloat162*>(&grv);

        float2 xhm[4], mpre[4];
        float s_cpre = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            xhm[j] = make_float2(rm[j].x * rstd_m, rm[j].y * rstd_m);
            float2 d1 = __bfloat1622float2(pgm[j]);
            float2 d2 = __bfloat1622float2(pge[j]);
            float2 d3 = __bfloat1622float2(pgr[j]);
            d3.x *= root_size; d3.y *= root_size;
            acc_wm[j].x = fmaf(d1.x, xhm[j].x, acc_wm[j].x);
            acc_wm[j].y = fmaf(d1.y, xhm[j].y, acc_wm[j].y);
            acc_we[j].x = fmaf(d2.x, xhm[j].x, acc_we[j].x);
            acc_we[j].y = fmaf(d2.y, xhm[j].y, acc_we[j].y);
            acc_wr[j].x = fmaf(d3.x, xhm[j].x, acc_wr[j].x);
            acc_wr[j].y = fmaf(d3.y, xhm[j].y, acc_wr[j].y);
            mpre[j].x = fmaf(d3.x, wr[j].x, fmaf(d2.x, we[j].x, d1.x * wm[j].x));
            mpre[j].y = fmaf(d3.y, wr[j].y, fmaf(d2.y, we[j].y, d1.y * wm[j].y));
            s_cpre = fmaf(mpre[j].x, xhm[j].x, s_cpre);
            s_cpre = fmaf(mpre[j].y, xhm[j].y, s_cpre);
        }
        float c_pre = block_sum_11warps(s_cpre, smem) / 2816.0f;

        float4 grmv = reinterpret_cast<const float4*>(grm + row_off)[tid];
        float4 av = reinterpret_cast<const float4*>(attn_out + row_off)[tid];
        const __nv_bfloat162* pgrm = reinterpret_cast<const __nv_bfloat162*>(&grmv);
        const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&av);

        float4 drv;
        __nv_bfloat162* pdr = reinterpret_cast<__nv_bfloat162*>(&drv);
        float2 dres_f[4], af[4];
        float s_a = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 gf = __bfloat1622float2(pgrm[j]);
            __nv_bfloat16 dp0 = __float2bfloat16(rstd_m * (mpre[j].x - xhm[j].x * c_pre));
            __nv_bfloat16 dp1 = __float2bfloat16(rstd_m * (mpre[j].y - xhm[j].y * c_pre));
            __nv_bfloat16 dr0 = __float2bfloat16(gf.x + __bfloat162float(dp0));
            __nv_bfloat16 dr1 = __float2bfloat16(gf.y + __bfloat162float(dp1));
            pdr[j] = __halves2bfloat162(dr0, dr1);
            dres_f[j] = make_float2(__bfloat162float(dr0), __bfloat162float(dr1));
            af[j] = __bfloat1622float2(pa[j]);
            s_a = fmaf(af[j].x, af[j].x, s_a);
            s_a = fmaf(af[j].y, af[j].y, s_a);
        }
        reinterpret_cast<float4*>(dr + row_off)[tid] = drv;
        float rstd_a = rsqrtf(block_sum_11warps(s_a, smem) / 2816.0f + eps);

        float2 xha[4], mpa[4];
        float s_cpa = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            xha[j] = make_float2(af[j].x * rstd_a, af[j].y * rstd_a);
            acc_wpa[j].x = fmaf(dres_f[j].x, xha[j].x, acc_wpa[j].x);
            acc_wpa[j].y = fmaf(dres_f[j].y, xha[j].y, acc_wpa[j].y);
            mpa[j] = make_float2(dres_f[j].x * wpa[j].x, dres_f[j].y * wpa[j].y);
            s_cpa = fmaf(mpa[j].x, xha[j].x, s_cpa);
            s_cpa = fmaf(mpa[j].y, xha[j].y, s_cpa);
        }
        float c_pa = block_sum_11warps(s_cpa, smem) / 2816.0f;

        float4 dav;
        __nv_bfloat162* pda = reinterpret_cast<__nv_bfloat162*>(&dav);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            pda[j] = __halves2bfloat162(
                __float2bfloat16(rstd_a * (mpa[j].x - xha[j].x * c_pa)),
                __float2bfloat16(rstd_a * (mpa[j].y - xha[j].y * c_pa))
            );
        }
        reinterpret_cast<float4*>(da + row_off)[tid] = dav;
    }

    const int64_t slab = static_cast<int64_t>(n_ctas) * H;
    const int64_t off = static_cast<int64_t>(pid) * H + tid * 8;
    float4* p0 = reinterpret_cast<float4*>(partial_dw + off);
    float4* p1 = reinterpret_cast<float4*>(partial_dw + slab + off);
    float4* p2 = reinterpret_cast<float4*>(partial_dw + 2 * slab + off);
    float4* p3 = reinterpret_cast<float4*>(partial_dw + 3 * slab + off);
    p0[0] = make_float4(acc_wpa[0].x, acc_wpa[0].y, acc_wpa[1].x, acc_wpa[1].y);
    p0[1] = make_float4(acc_wpa[2].x, acc_wpa[2].y, acc_wpa[3].x, acc_wpa[3].y);
    p1[0] = make_float4(acc_wm[0].x, acc_wm[0].y, acc_wm[1].x, acc_wm[1].y);
    p1[1] = make_float4(acc_wm[2].x, acc_wm[2].y, acc_wm[3].x, acc_wm[3].y);
    p2[0] = make_float4(acc_we[0].x, acc_we[0].y, acc_we[1].x, acc_we[1].y);
    p2[1] = make_float4(acc_we[2].x, acc_we[2].y, acc_we[3].x, acc_we[3].y);
    p3[0] = make_float4(acc_wr[0].x, acc_wr[0].y, acc_wr[1].x, acc_wr[1].y);
    p3[1] = make_float4(acc_wr[2].x, acc_wr[2].y, acc_wr[3].x, acc_wr[3].y);
}

__global__ void post_ffn_bwd_352_kernel(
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
    const int pid = blockIdx.x;
    const int n_ctas = gridDim.x;
    const int tid = threadIdx.x;
    __shared__ float smem[16];

    float sc = __bfloat162float(layer_scalar[0]);
    float4 w1v = reinterpret_cast<const float4*>(w1)[tid];
    float4 w2v = reinterpret_cast<const float4*>(w2)[tid];
    float4 wpv = reinterpret_cast<const float4*>(w_post)[tid];
    float2 fw1[4], fw2[4], fwp[4];
    const __nv_bfloat162* pw1 = reinterpret_cast<const __nv_bfloat162*>(&w1v);
    const __nv_bfloat162* pw2 = reinterpret_cast<const __nv_bfloat162*>(&w2v);
    const __nv_bfloat162* pwp = reinterpret_cast<const __nv_bfloat162*>(&wpv);
    float2 acc_w1[4], acc_w2[4], acc_wp[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        fw1[j] = __bfloat1622float2(pw1[j]);
        fw2[j] = __bfloat1622float2(pw2[j]);
        fwp[j] = __bfloat1622float2(pwp[j]);
        acc_w1[j] = make_float2(0.0f, 0.0f);
        acc_w2[j] = make_float2(0.0f, 0.0f);
        acc_wp[j] = make_float2(0.0f, 0.0f);
    }
    float acc_ds_thread = 0.0f;

    const int base_rows = n_rows / n_ctas;
    const int extra = n_rows % n_ctas;
    const int r_start = pid * base_rows + (pid < extra ? pid : extra);
    const int r_end = r_start + base_rows + (pid < extra ? 1 : 0);

    for (int r = r_start; r < r_end; ++r) {
        const int64_t row_off = static_cast<int64_t>(r) * H;
        float4 dyv = reinterpret_cast<const float4*>(dy + row_off)[tid];
        float4 sv = reinterpret_cast<const float4*>(ffn_sum + row_off)[tid];
        float4 resv = reinterpret_cast<const float4*>(res_mid + row_off)[tid];
        const __nv_bfloat162* pdy = reinterpret_cast<const __nv_bfloat162*>(&dyv);
        const __nv_bfloat162* ps = reinterpret_cast<const __nv_bfloat162*>(&sv);
        const __nv_bfloat162* pres = reinterpret_cast<const __nv_bfloat162*>(&resv);

        float2 dyo[4], dyp[4], sf[4];
        float4 dres_v;
        __nv_bfloat162* pdres = reinterpret_cast<__nv_bfloat162*>(&dres_v);
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dyo[j] = __bfloat1622float2(pdy[j]);
            __nv_bfloat16 p0 = __float2bfloat16(dyo[j].x * sc);
            __nv_bfloat16 p1 = __float2bfloat16(dyo[j].y * sc);
            pdres[j] = __halves2bfloat162(p0, p1);
            dyp[j] = make_float2(__bfloat162float(p0), __bfloat162float(p1));
            sf[j] = __bfloat1622float2(ps[j]);
            ss = fmaf(sf[j].x, sf[j].x, ss);
            ss = fmaf(sf[j].y, sf[j].y, ss);
        }
        reinterpret_cast<float4*>(dres + row_off)[tid] = dres_v;
        float rstd_p = rsqrtf(block_sum_11warps(ss, smem) / 2816.0f + eps);

        float2 xhp[4], mp[4];
        float s_cp = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 rf = __bfloat1622float2(pres[j]);
            xhp[j] = make_float2(sf[j].x * rstd_p, sf[j].y * rstd_p);
            __nv_bfloat16 hp0 = __float2bfloat16(xhp[j].x * fwp[j].x);
            __nv_bfloat16 hp1 = __float2bfloat16(xhp[j].y * fwp[j].y);
            float pre0 = __bfloat162float(__float2bfloat16(rf.x + __bfloat162float(hp0)));
            float pre1 = __bfloat162float(__float2bfloat16(rf.y + __bfloat162float(hp1)));
            acc_ds_thread = fmaf(dyo[j].x, pre0, acc_ds_thread);
            acc_ds_thread = fmaf(dyo[j].y, pre1, acc_ds_thread);
            acc_wp[j].x = fmaf(dyp[j].x, xhp[j].x, acc_wp[j].x);
            acc_wp[j].y = fmaf(dyp[j].y, xhp[j].y, acc_wp[j].y);
            mp[j] = make_float2(dyp[j].x * fwp[j].x, dyp[j].y * fwp[j].y);
            s_cp = fmaf(mp[j].x, xhp[j].x, s_cp);
            s_cp = fmaf(mp[j].y, xhp[j].y, s_cp);
        }
        float c_p = block_sum_11warps(s_cp, smem) / 2816.0f;

        float2 dffn[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dffn[j].x = __bfloat162float(__float2bfloat16(rstd_p * (mp[j].x - xhp[j].x * c_p)));
            dffn[j].y = __bfloat162float(__float2bfloat16(rstd_p * (mp[j].y - xhp[j].y * c_p)));
        }

        float4 x1v = reinterpret_cast<const float4*>(x1 + row_off)[tid];
        const __nv_bfloat162* px1 = reinterpret_cast<const __nv_bfloat162*>(&x1v);
        float2 fx1[4];
        float s1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            fx1[j] = __bfloat1622float2(px1[j]);
            s1 = fmaf(fx1[j].x, fx1[j].x, s1);
            s1 = fmaf(fx1[j].y, fx1[j].y, s1);
        }
        float rstd1 = rsqrtf(block_sum_11warps(s1, smem) / 2816.0f + eps);
        float2 xh1[4], m1[4];
        float s_c1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            xh1[j] = make_float2(fx1[j].x * rstd1, fx1[j].y * rstd1);
            acc_w1[j].x = fmaf(dffn[j].x, xh1[j].x, acc_w1[j].x);
            acc_w1[j].y = fmaf(dffn[j].y, xh1[j].y, acc_w1[j].y);
            m1[j] = make_float2(dffn[j].x * fw1[j].x, dffn[j].y * fw1[j].y);
            s_c1 = fmaf(m1[j].x, xh1[j].x, s_c1);
            s_c1 = fmaf(m1[j].y, xh1[j].y, s_c1);
        }
        float c1 = block_sum_11warps(s_c1, smem) / 2816.0f;
        float4 dx1v;
        __nv_bfloat162* pdx1 = reinterpret_cast<__nv_bfloat162*>(&dx1v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            pdx1[j] = __halves2bfloat162(
                __float2bfloat16(rstd1 * (m1[j].x - xh1[j].x * c1)),
                __float2bfloat16(rstd1 * (m1[j].y - xh1[j].y * c1))
            );
        }
        reinterpret_cast<float4*>(dx1 + row_off)[tid] = dx1v;

        float4 x2v = reinterpret_cast<const float4*>(x2 + row_off)[tid];
        const __nv_bfloat162* px2 = reinterpret_cast<const __nv_bfloat162*>(&x2v);
        float2 fx2[4];
        float s2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            fx2[j] = __bfloat1622float2(px2[j]);
            s2 = fmaf(fx2[j].x, fx2[j].x, s2);
            s2 = fmaf(fx2[j].y, fx2[j].y, s2);
        }
        float rstd2 = rsqrtf(block_sum_11warps(s2, smem) / 2816.0f + eps);
        float2 xh2[4], m2[4];
        float s_c2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            xh2[j] = make_float2(fx2[j].x * rstd2, fx2[j].y * rstd2);
            acc_w2[j].x = fmaf(dffn[j].x, xh2[j].x, acc_w2[j].x);
            acc_w2[j].y = fmaf(dffn[j].y, xh2[j].y, acc_w2[j].y);
            m2[j] = make_float2(dffn[j].x * fw2[j].x, dffn[j].y * fw2[j].y);
            s_c2 = fmaf(m2[j].x, xh2[j].x, s_c2);
            s_c2 = fmaf(m2[j].y, xh2[j].y, s_c2);
        }
        float c2 = block_sum_11warps(s_c2, smem) / 2816.0f;
        float4 dx2v;
        __nv_bfloat162* pdx2 = reinterpret_cast<__nv_bfloat162*>(&dx2v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            pdx2[j] = __halves2bfloat162(
                __float2bfloat16(rstd2 * (m2[j].x - xh2[j].x * c2)),
                __float2bfloat16(rstd2 * (m2[j].y - xh2[j].y * c2))
            );
        }
        reinterpret_cast<float4*>(dx2 + row_off)[tid] = dx2v;
    }

    float tot_ds = block_sum_11warps(acc_ds_thread, smem);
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

__global__ void reduce_partial_dw_multi_kernel(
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
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (branch == n_branches) {
        if (blockIdx.x == 0 && d_scalar != nullptr) {
            int tid = threadIdx.x;
            float s = 0.0f;
            for (int i = tid; i < n_ctas; i += blockDim.x) s += partial_ds[i];
            s = warp_sum(s);
            __shared__ float sm[8];
            if ((tid & 31) == 0) sm[tid >> 5] = s;
            __syncthreads();
            if (tid < 32) {
                float t = (tid < (blockDim.x >> 5)) ? sm[tid] : 0.0f;
                t = warp_sum(t);
                if (tid == 0) d_scalar[0] = __float2bfloat16(t);
            }
        }
        return;
    }
    if (col >= H) return;
    const int64_t slab = static_cast<int64_t>(n_ctas) * H;
    const float* base = partial_dw + branch * slab + col;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int r = 0; r < n_ctas; ++r) {
        float4 v = *reinterpret_cast<const float4*>(base + static_cast<int64_t>(r) * H);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    __nv_bfloat16* dst = (branch == 0) ? dw0 : ((branch == 1) ? dw1 : ((branch == 2) ? dw2 : dw3));
    uint64_t packed;
    __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&packed);
    pp[0] = __floats2bfloat162_rn(acc.x, acc.y);
    pp[1] = __floats2bfloat162_rn(acc.z, acc.w);
    *reinterpret_cast<uint64_t*>(dst + col) = packed;
}

__global__ void fast_sum_f32_stage1_kernel(
    const float* __restrict__ x, float* __restrict__ scratch, int64_t n_vec4, int64_t n_total
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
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

template<int BLOCK_THREADS, int MAX_S>
__global__ void causal_softmax_bwd_bf16_exact_kernel(
    const __nv_bfloat16* __restrict__ dp,
    const __nv_bfloat16* __restrict__ probs_bf16,
    __nv_bfloat16* __restrict__ ds,
    int q_len, float scale, bool apply_scale
) {
    const int row = blockIdx.x;
    const int q_pos = row % q_len;
    const int valid_len = q_pos + 1;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    constexpr int VEC_ITERS = MAX_S / (BLOCK_THREADS * 8);

    const int64_t base = static_cast<int64_t>(row) * MAX_S;
    const float4* dp_v = reinterpret_cast<const float4*>(dp + base);
    const float4* p_v = reinterpret_cast<const float4*>(probs_bf16 + base);
    float4* ds_v = reinterpret_cast<float4*>(ds + base);

    __shared__ float smem[NUM_WARPS];
    const int n_vec_valid = (valid_len + 7) >> 3;

    float4 dpr[VEC_ITERS], pr[VEC_ITERS];
    float ldot = 0.0f;
    #pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        int vi = tid + k * BLOCK_THREADS;
        if (vi < n_vec_valid) {
            float4 dr = dp_v[vi];
            float4 pv = p_v[vi];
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
    ldot = warp_sum(ldot);
    if (lane == 0) smem[wid] = ldot;
    __syncthreads();
    float dot = (tid < NUM_WARPS) ? smem[tid] : 0.0f;
    if (wid == 0) {
        dot = warp_sum(dot);
        if (lane == 0) smem[0] = dot;
    }
    __syncthreads();
    dot = smem[0];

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
            ds_v[vi] = outv;
        } else {
            ds_v[vi] = z4;
        }
    }
}

}  // namespace

void post_attn_pre_ffn_exact(
    torch::Tensor attn_out, torch::Tensor residual,
    torch::Tensor w_pa, torch::Tensor w_mlp, torch::Tensor w_moe, torch::Tensor w_router,
    torch::Tensor res_mid, torch::Tensor h_mlp, torch::Tensor h_moe, torch::Tensor h_router,
    double eps, double root_size) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    post_attn_pre_ffn_exact_kernel<256, 2816><<<attn_out.size(0), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(attn_out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_pa.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_mlp.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_moe.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_router.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(res_mid.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(h_mlp.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(h_moe.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(h_router.data_ptr()),
        static_cast<float>(eps), static_cast<float>(root_size));
}

void post_ffn_res_scale_exact(
    torch::Tensor mlp_out, torch::Tensor moe_out, torch::Tensor res_mid,
    torch::Tensor w1, torch::Tensor w2, torch::Tensor w_post, torch::Tensor layer_scalar,
    torch::Tensor ffn_sum_out, torch::Tensor out, double eps) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    post_ffn_res_scale_exact_kernel<256, 2816><<<mlp_out.size(0), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(mlp_out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(moe_out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(res_mid.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w1.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w2.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_post.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(layer_scalar.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(ffn_sum_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<float>(eps));
}

void router_warp_top8_exact(
    torch::Tensor logits, torch::Tensor per_expert_scale,
    torch::Tensor probs_out, torch::Tensor topk_idx, torch::Tensor topk_p,
    torch::Tensor topk_weights, torch::Tensor inv_sum) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(logits.size(0));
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
    int grid = (n_rows + 15) / 16;
    router_post_topk_exact_kernel<<<grid, 128, 0, stream>>>(
        topk_p.data_ptr<float>(),
        topk_idx.data_ptr<int64_t>(),
        reinterpret_cast<const __nv_bfloat16*>(per_expert_scale.data_ptr()),
        topk_weights.data_ptr<float>(),
        inv_sum.data_ptr<float>(),
        n_rows);
}

void causal_softmax_fwd_exact(
    torch::Tensor scores, torch::Tensor probs_bf16, torch::Tensor probs_fp32,
    int q_len, int kv_len, double scale, bool apply_scale, bool save_fp32) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(scores.numel() / kv_len);
    float* pf = save_fp32 ? probs_fp32.data_ptr<float>() : nullptr;
    if (kv_len == 4096) {
        causal_softmax_fwd_exact_kernel<256, 4096><<<n_rows, 256, 0, stream>>>(
            scores.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(probs_bf16.data_ptr()),
            pf, q_len, static_cast<float>(scale), apply_scale, save_fp32);
    } else if (kv_len == 2048) {
        causal_softmax_fwd_exact_kernel<256, 2048><<<n_rows, 256, 0, stream>>>(
            scores.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(probs_bf16.data_ptr()),
            pf, q_len, static_cast<float>(scale), apply_scale, save_fp32);
    } else if (kv_len == 1024) {
        causal_softmax_fwd_exact_kernel<256, 1024><<<n_rows, 256, 0, stream>>>(
            scores.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(probs_bf16.data_ptr()),
            pf, q_len, static_cast<float>(scale), apply_scale, save_fp32);
    }
}

void causal_softmax_bwd_exact(
    torch::Tensor dp, torch::Tensor probs_fp32, torch::Tensor ds,
    int q_len, int kv_len, double scale, bool apply_scale) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(dp.numel() / kv_len);
    if (kv_len == 4096) {
        causal_softmax_bwd_exact_kernel<256, 4096><<<n_rows, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dp.data_ptr()), probs_fp32.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(ds.data_ptr()), q_len, static_cast<float>(scale), apply_scale);
    } else if (kv_len == 2048) {
        causal_softmax_bwd_exact_kernel<256, 2048><<<n_rows, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dp.data_ptr()), probs_fp32.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(ds.data_ptr()), q_len, static_cast<float>(scale), apply_scale);
    } else if (kv_len == 1024) {
        causal_softmax_bwd_exact_kernel<256, 1024><<<n_rows, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dp.data_ptr()), probs_fp32.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(ds.data_ptr()), q_len, static_cast<float>(scale), apply_scale);
    }
}

void causal_softmax_bwd_bf16_exact(
    torch::Tensor dp, torch::Tensor probs_bf16, torch::Tensor ds,
    int q_len, int kv_len, double scale, bool apply_scale) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int n_rows = static_cast<int>(dp.numel() / kv_len);
    if (kv_len == 4096) {
        causal_softmax_bwd_bf16_exact_kernel<256, 4096><<<n_rows, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dp.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(probs_bf16.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(ds.data_ptr()), q_len, static_cast<float>(scale), apply_scale);
    } else if (kv_len == 2048) {
        causal_softmax_bwd_bf16_exact_kernel<256, 2048><<<n_rows, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dp.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(probs_bf16.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(ds.data_ptr()), q_len, static_cast<float>(scale), apply_scale);
    } else if (kv_len == 1024) {
        causal_softmax_bwd_bf16_exact_kernel<128, 1024><<<n_rows, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dp.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(probs_bf16.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(ds.data_ptr()), q_len, static_cast<float>(scale), apply_scale);
    }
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
    post_attn_bwd_352_kernel<<<n_ctas, 352, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(attn_out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(res_mid.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_pa.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_mlp.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_moe.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_router.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(grm.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(gm.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(ge.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(gr.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(da.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dr.data_ptr()),
        partial_dw.data_ptr<float>(), n_rows, static_cast<float>(eps), static_cast<float>(root_size));
    dim3 rgrid(11, 4);
    reduce_partial_dw_multi_kernel<<<rgrid, 64, 0, stream>>>(
        partial_dw.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(dw_pa.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dw_mlp.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dw_moe.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dw_router.data_ptr()),
        nullptr, nullptr, n_ctas, 4);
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
    post_ffn_bwd_352_kernel<<<n_ctas, 352, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x1.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(x2.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(ffn_sum.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(res_mid.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w1.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w2.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_post.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(layer_scalar.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dx1.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dx2.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dres.data_ptr()),
        partial_dw.data_ptr<float>(), partial_ds.data_ptr<float>(), n_rows, static_cast<float>(eps));
    dim3 rgrid(11, 4);
    reduce_partial_dw_multi_kernel<<<rgrid, 64, 0, stream>>>(
        partial_dw.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(dw1.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dw2.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dw_post.data_ptr()),
        nullptr, partial_ds.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(d_scalar.data_ptr()), n_ctas, 3);
}

void fast_sum_f32_zero_memset(torch::Tensor x, torch::Tensor scratch, torch::Tensor out) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    int64_t n = x.numel();
    int n_blocks = static_cast<int>(scratch.numel());
    fast_sum_f32_stage1_kernel<<<n_blocks, 256, 0, stream>>>(
        x.data_ptr<float>(), scratch.data_ptr<float>(), n / 4, n);
    fast_sum_f32_stage2_kernel<<<1, 128, 0, stream>>>(
        scratch.data_ptr<float>(), out.data_ptr<float>(), n_blocks);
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
        if not prev_arch:
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        try:
            cpp_ext = importlib.import_module("torch.utils.cpp_extension")
            return cpp_ext.load_inline(
                name="halo_gemma4_cuda_ops_v4",
                cpp_sources=_CPP_SRC,
                cuda_sources=_CUDA_SRC,
                functions=[
                    "post_attn_pre_ffn_exact",
                    "post_ffn_res_scale_exact",
                    "router_warp_top8_exact",
                    "router_softmax_exact",
                    "router_post_topk_exact",
                    "causal_softmax_fwd_exact",
                    "causal_softmax_bwd_exact",
                    "causal_softmax_bwd_bf16_exact",
                    "post_attn_pre_ffn_bwd_exact",
                    "post_ffn_res_scale_bwd_exact",
                    "fast_sum_f32_zero_memset",
                ],
                extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
                with_cuda=True,
                verbose=False,
            )
        finally:
            if not prev_arch:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
    except Exception as exc:
        logger.warning("halo_gemma4_cuda_ops JIT compile unavailable, falling back to Triton/ATen: %s", exc)
        return None
