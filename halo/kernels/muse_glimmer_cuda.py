"""Standalone SM90+ JIT CUDA C++ 128-bit streaming BF16x8 kernels for Muse Glimmer SwiGLU, sigmoid gate, and RMSNorm."""

from __future__ import annotations

import functools
import importlib
import logging
import os
import shutil
from typing import Any

import torch

from halo.env import env_flag

logger = logging.getLogger(__name__)

_CPP_SRC = r"""
#include <torch/extension.h>

void swiglu_fwd_v8(torch::Tensor g, torch::Tensor u, torch::Tensor out);
void swiglu_bwd_v8(torch::Tensor g, torch::Tensor u, torch::Tensor dy, torch::Tensor dg, torch::Tensor du);
void sigmoid_gate_fwd_v8(torch::Tensor a, torch::Tensor g, torch::Tensor out);
void sigmoid_gate_bwd_v8(torch::Tensor a, torch::Tensor g, torch::Tensor dy, torch::Tensor da, torch::Tensor dg);
void centered_rmsnorm_fwd_v8(
    torch::Tensor x, torch::Tensor w, torch::Tensor res, torch::Tensor y, torch::Tensor rstd,
    double eps, bool has_residual);
void centered_rmsnorm_bwd_dx_v8(
    torch::Tensor x, torch::Tensor w, torch::Tensor dy, torch::Tensor rstd, torch::Tensor dx);
void centered_rmsnorm_res_prenorm_fwd_v8(
    torch::Tensor x, torch::Tensor res, torch::Tensor w_post, torch::Tensor w_pre,
    torch::Tensor res_mid, torch::Tensor y, torch::Tensor rstd_post, torch::Tensor rstd_pre,
    double eps_post, double eps_pre);
void centered_rmsnorm_res_prenorm_bwd_dx_v8(
    torch::Tensor x, torch::Tensor res_mid, torch::Tensor w_post, torch::Tensor w_pre,
    torch::Tensor dres_skip, torch::Tensor dy, torch::Tensor rstd_post, torch::Tensor rstd_pre,
    torch::Tensor dx, torch::Tensor dres_mid, bool has_dres_skip, bool has_dy, bool write_dx, bool write_dres);
void masked_scale_add_v8(torch::Tensor dx, torch::Tensor dxl, torch::Tensor mask, double inv_keep);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <algorithm>

namespace {

constexpr int NORM_THREADS = 256;
constexpr int NORM_WARPS = NORM_THREADS / 32;
constexpr int MAX_NORM_ITERS = 4;  // Supports N <= 256 * 4 * 8 = 8192

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* sm) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float bv = (lane < NORM_WARPS) ? sm[lane] : 0.0f;
        bv = warp_sum(bv);
        if (lane == 0) sm[0] = bv;
    }
    __syncthreads();
    return sm[0];
}

__global__ void __launch_bounds__(256, 4) swiglu_fwd_v8_kernel(
    const uint4* __restrict__ g, const uint4* __restrict__ u, uint4* __restrict__ out, int64_t n_vec
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < n_vec; i += stride) {
        uint4 gv = __ldcs(&g[i]);
        uint4 uv = __ldcs(&u[i]);
        uint4 ov;
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 gf = __bfloat1622float2(gb[k]);
            float2 uf = __bfloat1622float2(ub[k]);
            float s0 = 1.0f / (1.0f + expf(-gf.x));
            float s1 = 1.0f / (1.0f + expf(-gf.y));
            ob[k] = __floats2bfloat162_rn((gf.x * s0) * uf.x, (gf.y * s1) * uf.y);
        }
        __stcs(&out[i], ov);
    }
}

__global__ void __launch_bounds__(256, 4) swiglu_bwd_v8_kernel(
    const uint4* __restrict__ g,
    const uint4* __restrict__ u,
    const uint4* __restrict__ dy,
    uint4* __restrict__ dg,
    uint4* __restrict__ du,
    int64_t n_vec
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < n_vec; i += stride) {
        uint4 gv = __ldcs(&g[i]);
        uint4 uv = __ldcs(&u[i]);
        uint4 dv = __ldcs(&dy[i]);
        uint4 dgo, duo;
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
        const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&dv);
        __nv_bfloat162* dgb = reinterpret_cast<__nv_bfloat162*>(&dgo);
        __nv_bfloat162* dub = reinterpret_cast<__nv_bfloat162*>(&duo);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 gf = __bfloat1622float2(gb[k]);
            float2 uf = __bfloat1622float2(ub[k]);
            float2 df = __bfloat1622float2(db[k]);
            float s0 = 1.0f / (1.0f + expf(-gf.x));
            float s1 = 1.0f / (1.0f + expf(-gf.y));
            float silu0 = gf.x * s0;
            float silu1 = gf.y * s1;
            float dsilu0 = s0 * (1.0f + gf.x * (1.0f - s0));
            float dsilu1 = s1 * (1.0f + gf.y * (1.0f - s1));
            dgb[k] = __floats2bfloat162_rn(df.x * uf.x * dsilu0, df.y * uf.y * dsilu1);
            dub[k] = __floats2bfloat162_rn(df.x * silu0, df.y * silu1);
        }
        __stcs(&dg[i], dgo);
        __stcs(&du[i], duo);
    }
}

__global__ void __launch_bounds__(256, 4) sigmoid_gate_fwd_v8_kernel(
    const uint4* __restrict__ a, const uint4* __restrict__ g, uint4* __restrict__ out, int64_t n_vec
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < n_vec; i += stride) {
        uint4 av = __ldcs(&a[i]);
        uint4 gv = __ldcs(&g[i]);
        uint4 ov;
        const __nv_bfloat162* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 af = __bfloat1622float2(ab[k]);
            float2 gf = __bfloat1622float2(gb[k]);
            float s0 = 1.0f / (1.0f + expf(-gf.x));
            float s1 = 1.0f / (1.0f + expf(-gf.y));
            ob[k] = __floats2bfloat162_rn(af.x * s0, af.y * s1);
        }
        __stcs(&out[i], ov);
    }
}

__global__ void __launch_bounds__(256, 4) sigmoid_gate_bwd_v8_kernel(
    const uint4* __restrict__ a,
    const uint4* __restrict__ g,
    const uint4* __restrict__ dy,
    uint4* __restrict__ da,
    uint4* __restrict__ dg,
    int64_t n_vec
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < n_vec; i += stride) {
        uint4 av = __ldcs(&a[i]);
        uint4 gv = __ldcs(&g[i]);
        uint4 dv = __ldcs(&dy[i]);
        uint4 dao, dgo;
        const __nv_bfloat162* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&dv);
        __nv_bfloat162* dab = reinterpret_cast<__nv_bfloat162*>(&dao);
        __nv_bfloat162* dgb = reinterpret_cast<__nv_bfloat162*>(&dgo);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 af = __bfloat1622float2(ab[k]);
            float2 gf = __bfloat1622float2(gb[k]);
            float2 df = __bfloat1622float2(db[k]);
            float s0 = 1.0f / (1.0f + expf(-gf.x));
            float s1 = 1.0f / (1.0f + expf(-gf.y));
            dab[k] = __floats2bfloat162_rn(df.x * s0, df.y * s1);
            dgb[k] = __floats2bfloat162_rn(df.x * af.x * s0 * (1.0f - s0), df.y * af.y * s1 * (1.0f - s1));
        }
        __stcs(&da[i], dao);
        __stcs(&dg[i], dgo);
    }
}

template<bool HAS_RESIDUAL>
__global__ void __launch_bounds__(NORM_THREADS, 4) centered_rmsnorm_fwd_v8_kernel(
    const uint4* __restrict__ x,
    const uint4* __restrict__ w,
    const uint4* __restrict__ res,
    uint4* __restrict__ y,
    float* __restrict__ rstd_out,
    int n_rows,
    int n_vec,
    float inv_n,
    float eps
) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid = threadIdx.x;
    const int64_t row_off = static_cast<int64_t>(row) * n_vec;

    uint4 x_buf[MAX_NORM_ITERS];
    float ss = 0.0f;
    #pragma unroll
    for (int it = 0; it < MAX_NORM_ITERS; ++it) {
        int vi = tid + it * NORM_THREADS;
        if (vi < n_vec) {
            uint4 xv = __ldcs(&x[row_off + vi]);
            x_buf[it] = xv;
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xf = __bfloat1622float2(xb[k]);
                ss += xf.x * xf.x + xf.y * xf.y;
            }
        }
    }
    __shared__ float sm[NORM_WARPS];
    float total_ss = block_sum(ss, sm);
    float rstd = rsqrtf(total_ss * inv_n + eps);
    if (tid == 0) rstd_out[row] = rstd;

    #pragma unroll
    for (int it = 0; it < MAX_NORM_ITERS; ++it) {
        int vi = tid + it * NORM_THREADS;
        if (vi < n_vec) {
            uint4 wv = __ldg(&w[vi]);
            uint4 rv = HAS_RESIDUAL ? __ldcs(&res[row_off + vi]) : make_uint4(0, 0, 0, 0);
            uint4 yv;
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x_buf[it]);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rv);
            __nv_bfloat162* yb = reinterpret_cast<__nv_bfloat162*>(&yv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xf = __bfloat1622float2(xb[k]);
                float2 wf = __bfloat1622float2(wb[k]);
                float y0 = (xf.x * rstd) * (1.0f + wf.x);
                float y1 = (xf.y * rstd) * (1.0f + wf.y);
                if constexpr (HAS_RESIDUAL) {
                    float2 rf = __bfloat1622float2(rb[k]);
                    y0 += rf.x;
                    y1 += rf.y;
                }
                yb[k] = __floats2bfloat162_rn(y0, y1);
            }
            __stcs(&y[row_off + vi], yv);
        }
    }
}

__global__ void __launch_bounds__(NORM_THREADS, 4) centered_rmsnorm_bwd_dx_v8_kernel(
    const uint4* __restrict__ x,
    const uint4* __restrict__ w,
    const uint4* __restrict__ dy,
    const float* __restrict__ rstd_in,
    uint4* __restrict__ dx,
    int n_rows,
    int n_vec,
    float inv_n
) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid = threadIdx.x;
    const int64_t row_off = static_cast<int64_t>(row) * n_vec;
    const float rstd = rstd_in[row];

    uint4 x_buf[MAX_NORM_ITERS];
    uint4 dy_buf[MAX_NORM_ITERS];
    float dot = 0.0f;
    #pragma unroll
    for (int it = 0; it < MAX_NORM_ITERS; ++it) {
        int vi = tid + it * NORM_THREADS;
        if (vi < n_vec) {
            uint4 xv = __ldcs(&x[row_off + vi]);
            uint4 dv = __ldcs(&dy[row_off + vi]);
            uint4 wv = __ldg(&w[vi]);
            x_buf[it] = xv;
            dy_buf[it] = dv;
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&dv);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xf = __bfloat1622float2(xb[k]);
                float2 df = __bfloat1622float2(db[k]);
                float2 wf = __bfloat1622float2(wb[k]);
                dot += (df.x * (1.0f + wf.x)) * (xf.x * rstd) + (df.y * (1.0f + wf.y)) * (xf.y * rstd);
            }
        }
    }
    __shared__ float sm[NORM_WARPS];
    float mean_dot = block_sum(dot, sm) * inv_n;

    #pragma unroll
    for (int it = 0; it < MAX_NORM_ITERS; ++it) {
        int vi = tid + it * NORM_THREADS;
        if (vi < n_vec) {
            uint4 wv = __ldg(&w[vi]);
            uint4 dxv;
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x_buf[it]);
            const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&dy_buf[it]);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            __nv_bfloat162* dxb = reinterpret_cast<__nv_bfloat162*>(&dxv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xf = __bfloat1622float2(xb[k]);
                float2 df = __bfloat1622float2(db[k]);
                float2 wf = __bfloat1622float2(wb[k]);
                float xn0 = xf.x * rstd;
                float xn1 = xf.y * rstd;
                float g0 = df.x * (1.0f + wf.x);
                float g1 = df.y * (1.0f + wf.y);
                dxb[k] = __floats2bfloat162_rn((g0 - xn0 * mean_dot) * rstd, (g1 - xn1 * mean_dot) * rstd);
            }
            __stcs(&dx[row_off + vi], dxv);
        }
    }
}

__global__ void __launch_bounds__(NORM_THREADS, 4) centered_rmsnorm_res_prenorm_fwd_v8_kernel(
    const uint4* __restrict__ x,
    const uint4* __restrict__ res,
    const uint4* __restrict__ w_post,
    const uint4* __restrict__ w_pre,
    uint4* __restrict__ res_mid,
    uint4* __restrict__ y,
    float* __restrict__ rstd_post_out,
    float* __restrict__ rstd_pre_out,
    int n_rows,
    int n_vec,
    float inv_n,
    float eps_post,
    float eps_pre
) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid = threadIdx.x;
    const int64_t row_off = static_cast<int64_t>(row) * n_vec;

    uint4 x_buf[MAX_NORM_ITERS];
    uint4 rm_buf[MAX_NORM_ITERS];
    float ss1 = 0.0f;
    #pragma unroll
    for (int it = 0; it < MAX_NORM_ITERS; ++it) {
        int vi = tid + it * NORM_THREADS;
        if (vi < n_vec) {
            uint4 xv = __ldcs(&x[row_off + vi]);
            x_buf[it] = xv;
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xf = __bfloat1622float2(xb[k]);
                ss1 += xf.x * xf.x + xf.y * xf.y;
            }
        }
    }
    __shared__ float sm[NORM_WARPS];
    float rstd_post = rsqrtf(block_sum(ss1, sm) * inv_n + eps_post);
    if (tid == 0) rstd_post_out[row] = rstd_post;

    float ss2 = 0.0f;
    #pragma unroll
    for (int it = 0; it < MAX_NORM_ITERS; ++it) {
        int vi = tid + it * NORM_THREADS;
        if (vi < n_vec) {
            uint4 rv = __ldcs(&res[row_off + vi]);
            uint4 wpv = __ldg(&w_post[vi]);
            uint4 rmv;
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x_buf[it]);
            const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rv);
            const __nv_bfloat162* wpb = reinterpret_cast<const __nv_bfloat162*>(&wpv);
            __nv_bfloat162* rmb = reinterpret_cast<__nv_bfloat162*>(&rmv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xf = __bfloat1622float2(xb[k]);
                float2 rf = __bfloat1622float2(rb[k]);
                float2 wpf = __bfloat1622float2(wpb[k]);
                float m0 = rf.x + (xf.x * rstd_post) * (1.0f + wpf.x);
                float m1 = rf.y + (xf.y * rstd_post) * (1.0f + wpf.y);
                __nv_bfloat162 m_bf = __floats2bfloat162_rn(m0, m1);
                rmb[k] = m_bf;
                float2 mf = __bfloat1622float2(m_bf);
                ss2 += mf.x * mf.x + mf.y * mf.y;
            }
            rm_buf[it] = rmv;
            __stcs(&res_mid[row_off + vi], rmv);
        }
    }
    float rstd_pre = rsqrtf(block_sum(ss2, sm) * inv_n + eps_pre);
    if (tid == 0) rstd_pre_out[row] = rstd_pre;

    #pragma unroll
    for (int it = 0; it < MAX_NORM_ITERS; ++it) {
        int vi = tid + it * NORM_THREADS;
        if (vi < n_vec) {
            uint4 wv = __ldg(&w_pre[vi]);
            uint4 yv;
            const __nv_bfloat162* rmb = reinterpret_cast<const __nv_bfloat162*>(&rm_buf[it]);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            __nv_bfloat162* yb = reinterpret_cast<__nv_bfloat162*>(&yv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 mf = __bfloat1622float2(rmb[k]);
                float2 wf = __bfloat1622float2(wb[k]);
                yb[k] = __floats2bfloat162_rn((mf.x * rstd_pre) * (1.0f + wf.x), (mf.y * rstd_pre) * (1.0f + wf.y));
            }
            __stcs(&y[row_off + vi], yv);
        }
    }
}

template<bool HAS_DRES_SKIP, bool HAS_DY, bool WRITE_DX, bool WRITE_DRES>
__global__ void __launch_bounds__(NORM_THREADS, 4) centered_rmsnorm_res_prenorm_bwd_dx_v8_kernel(
    const uint4* __restrict__ x,
    const uint4* __restrict__ res_mid,
    const uint4* __restrict__ w_post,
    const uint4* __restrict__ w_pre,
    const uint4* __restrict__ dres_skip,
    const uint4* __restrict__ dy,
    const float* __restrict__ rstd_post_in,
    const float* __restrict__ rstd_pre_in,
    uint4* __restrict__ dx,
    uint4* __restrict__ dres_mid,
    int n_rows,
    int n_vec,
    float inv_n
) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid = threadIdx.x;
    const int64_t row_off = static_cast<int64_t>(row) * n_vec;
    const float rstd_post = rstd_post_in[row];
    const float rstd_pre = rstd_pre_in[row];

    uint4 rm_buf[MAX_NORM_ITERS];
    uint4 dy_buf[MAX_NORM_ITERS];
    float dot_pre = 0.0f;
    if constexpr (HAS_DY) {
        #pragma unroll
        for (int it = 0; it < MAX_NORM_ITERS; ++it) {
            int vi = tid + it * NORM_THREADS;
            if (vi < n_vec) {
                uint4 rmv = __ldcs(&res_mid[row_off + vi]);
                uint4 dv = __ldcs(&dy[row_off + vi]);
                uint4 wv = __ldg(&w_pre[vi]);
                rm_buf[it] = rmv;
                dy_buf[it] = dv;
                const __nv_bfloat162* rmb = reinterpret_cast<const __nv_bfloat162*>(&rmv);
                const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&dv);
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 mf = __bfloat1622float2(rmb[k]);
                    float2 df = __bfloat1622float2(db[k]);
                    float2 wf = __bfloat1622float2(wb[k]);
                    dot_pre += (df.x * (1.0f + wf.x)) * (mf.x * rstd_pre) + (df.y * (1.0f + wf.y)) * (mf.y * rstd_pre);
                }
            }
        }
    }
    __shared__ float sm[NORM_WARPS];
    float mean_dot_pre = HAS_DY ? (block_sum(dot_pre, sm) * inv_n) : 0.0f;

    uint4 x_buf[MAX_NORM_ITERS];
    uint4 dm_buf[MAX_NORM_ITERS];
    float dot_post = 0.0f;
    #pragma unroll
    for (int it = 0; it < MAX_NORM_ITERS; ++it) {
        int vi = tid + it * NORM_THREADS;
        if (vi < n_vec) {
            uint4 dsv = HAS_DRES_SKIP ? __ldcs(&dres_skip[row_off + vi]) : make_uint4(0, 0, 0, 0);
            uint4 wprev = HAS_DY ? __ldg(&w_pre[vi]) : make_uint4(0, 0, 0, 0);
            uint4 xv = WRITE_DX ? __ldcs(&x[row_off + vi]) : make_uint4(0, 0, 0, 0);
            uint4 wpostv = WRITE_DX ? __ldg(&w_post[vi]) : make_uint4(0, 0, 0, 0);
            if constexpr (WRITE_DX) x_buf[it] = xv;
            uint4 dmv;
            const __nv_bfloat162* rmb = reinterpret_cast<const __nv_bfloat162*>(&rm_buf[it]);
            const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&dy_buf[it]);
            const __nv_bfloat162* dsb = reinterpret_cast<const __nv_bfloat162*>(&dsv);
            const __nv_bfloat162* wpreb = reinterpret_cast<const __nv_bfloat162*>(&wprev);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* wpostb = reinterpret_cast<const __nv_bfloat162*>(&wpostv);
            __nv_bfloat162* dmb = reinterpret_cast<__nv_bfloat162*>(&dmv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float dm0 = 0.0f, dm1 = 0.0f;
                if constexpr (HAS_DRES_SKIP) {
                    float2 dsf = __bfloat1622float2(dsb[k]);
                    dm0 += dsf.x;
                    dm1 += dsf.y;
                }
                if constexpr (HAS_DY) {
                    float2 mf = __bfloat1622float2(rmb[k]);
                    float2 df = __bfloat1622float2(db[k]);
                    float2 wpf = __bfloat1622float2(wpreb[k]);
                    float mn0 = mf.x * rstd_pre;
                    float mn1 = mf.y * rstd_pre;
                    dm0 += (df.x * (1.0f + wpf.x) - mn0 * mean_dot_pre) * rstd_pre;
                    dm1 += (df.y * (1.0f + wpf.y) - mn1 * mean_dot_pre) * rstd_pre;
                }
                __nv_bfloat162 dm_bf = __floats2bfloat162_rn(dm0, dm1);
                dmb[k] = dm_bf;
                if constexpr (WRITE_DX) {
                    float2 xf = __bfloat1622float2(xb[k]);
                    float2 wof = __bfloat1622float2(wpostb[k]);
                    dot_post += (dm0 * (1.0f + wof.x)) * (xf.x * rstd_post) + (dm1 * (1.0f + wof.y)) * (xf.y * rstd_post);
                }
            }
            if constexpr (WRITE_DRES) __stcs(&dres_mid[row_off + vi], dmv);
            if constexpr (WRITE_DX) dm_buf[it] = dmv;
        }
    }

    if constexpr (WRITE_DX) {
        float mean_dot_post = block_sum(dot_post, sm) * inv_n;
        #pragma unroll
        for (int it = 0; it < MAX_NORM_ITERS; ++it) {
            int vi = tid + it * NORM_THREADS;
            if (vi < n_vec) {
                uint4 wpostv = __ldg(&w_post[vi]);
                uint4 dxv;
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x_buf[it]);
                const __nv_bfloat162* dmb = reinterpret_cast<const __nv_bfloat162*>(&dm_buf[it]);
                const __nv_bfloat162* wpostb = reinterpret_cast<const __nv_bfloat162*>(&wpostv);
                __nv_bfloat162* dxb = reinterpret_cast<__nv_bfloat162*>(&dxv);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 xf = __bfloat1622float2(xb[k]);
                    float2 dmf = __bfloat1622float2(dmb[k]);
                    float2 wof = __bfloat1622float2(wpostb[k]);
                    float xn0 = xf.x * rstd_post;
                    float xn1 = xf.y * rstd_post;
                    float g0 = dmf.x * (1.0f + wof.x);
                    float g1 = dmf.y * (1.0f + wof.y);
                    dxb[k] = __floats2bfloat162_rn((g0 - xn0 * mean_dot_post) * rstd_post, (g1 - xn1 * mean_dot_post) * rstd_post);
                }
                __stcs(&dx[row_off + vi], dxv);
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) masked_scale_add_v8_kernel(
    uint4* __restrict__ dx,
    const uint4* __restrict__ dxl,
    const uint64_t* __restrict__ mask,
    int64_t n_vec,
    float inv_keep
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < n_vec; i += stride) {
        uint64_t mv = __ldcs(&mask[i]);
        if (mv == 0ULL) continue;
        uint4 dxv = __ldcs(&dx[i]);
        uint4 dlv = __ldcs(&dxl[i]);
        __nv_bfloat162* dxb = reinterpret_cast<__nv_bfloat162*>(&dxv);
        const __nv_bfloat162* dlb = reinterpret_cast<const __nv_bfloat162*>(&dlv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t m0 = (mv >> (16 * k)) & 0xffU;
            uint32_t m1 = (mv >> (16 * k + 8)) & 0xffU;
            float2 dxf = __bfloat1622float2(dxb[k]);
            float2 dlf = __bfloat1622float2(dlb[k]);
            float o0 = m0 ? (dxf.x + dlf.x * inv_keep) : dxf.x;
            float o1 = m1 ? (dxf.y + dlf.y * inv_keep) : dxf.y;
            dxb[k] = __floats2bfloat162_rn(o0, o1);
        }
        __stcs(&dx[i], dxv);
    }
}

}  // namespace

void swiglu_fwd_v8(torch::Tensor g, torch::Tensor u, torch::Tensor out) {
    int64_t n_vec = g.numel() >> 3;
    if (n_vec <= 0) return;
    int threads = 256;
    int blocks = static_cast<int>(std::min<int64_t>((n_vec + threads - 1) / threads, 1056));
    swiglu_fwd_v8_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        reinterpret_cast<const uint4*>(g.data_ptr()),
        reinterpret_cast<const uint4*>(u.data_ptr()),
        reinterpret_cast<uint4*>(out.data_ptr()),
        n_vec);
}

void swiglu_bwd_v8(torch::Tensor g, torch::Tensor u, torch::Tensor dy, torch::Tensor dg, torch::Tensor du) {
    int64_t n_vec = g.numel() >> 3;
    if (n_vec <= 0) return;
    int threads = 256;
    int blocks = static_cast<int>(std::min<int64_t>((n_vec + threads - 1) / threads, 1056));
    swiglu_bwd_v8_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        reinterpret_cast<const uint4*>(g.data_ptr()),
        reinterpret_cast<const uint4*>(u.data_ptr()),
        reinterpret_cast<const uint4*>(dy.data_ptr()),
        reinterpret_cast<uint4*>(dg.data_ptr()),
        reinterpret_cast<uint4*>(du.data_ptr()),
        n_vec);
}

void sigmoid_gate_fwd_v8(torch::Tensor a, torch::Tensor g, torch::Tensor out) {
    int64_t n_vec = a.numel() >> 3;
    if (n_vec <= 0) return;
    int threads = 256;
    int blocks = static_cast<int>(std::min<int64_t>((n_vec + threads - 1) / threads, 1056));
    sigmoid_gate_fwd_v8_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        reinterpret_cast<const uint4*>(a.data_ptr()),
        reinterpret_cast<const uint4*>(g.data_ptr()),
        reinterpret_cast<uint4*>(out.data_ptr()),
        n_vec);
}

void sigmoid_gate_bwd_v8(torch::Tensor a, torch::Tensor g, torch::Tensor dy, torch::Tensor da, torch::Tensor dg) {
    int64_t n_vec = a.numel() >> 3;
    if (n_vec <= 0) return;
    int threads = 256;
    int blocks = static_cast<int>(std::min<int64_t>((n_vec + threads - 1) / threads, 1056));
    sigmoid_gate_bwd_v8_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        reinterpret_cast<const uint4*>(a.data_ptr()),
        reinterpret_cast<const uint4*>(g.data_ptr()),
        reinterpret_cast<const uint4*>(dy.data_ptr()),
        reinterpret_cast<uint4*>(da.data_ptr()),
        reinterpret_cast<uint4*>(dg.data_ptr()),
        n_vec);
}

void centered_rmsnorm_fwd_v8(
    torch::Tensor x, torch::Tensor w, torch::Tensor res, torch::Tensor y, torch::Tensor rstd,
    double eps, bool has_residual
) {
    int n_rows = static_cast<int>(x.size(0));
    int n_cols = static_cast<int>(x.size(1));
    if (n_rows <= 0 || n_cols <= 0) return;
    int n_vec = n_cols >> 3;
    float inv_n = 1.0f / static_cast<float>(n_cols);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    if (has_residual) {
        centered_rmsnorm_fwd_v8_kernel<true><<<n_rows, NORM_THREADS, 0, stream>>>(
            reinterpret_cast<const uint4*>(x.data_ptr()),
            reinterpret_cast<const uint4*>(w.data_ptr()),
            reinterpret_cast<const uint4*>(res.data_ptr()),
            reinterpret_cast<uint4*>(y.data_ptr()),
            rstd.data_ptr<float>(),
            n_rows, n_vec, inv_n, static_cast<float>(eps));
    } else {
        centered_rmsnorm_fwd_v8_kernel<false><<<n_rows, NORM_THREADS, 0, stream>>>(
            reinterpret_cast<const uint4*>(x.data_ptr()),
            reinterpret_cast<const uint4*>(w.data_ptr()),
            nullptr,
            reinterpret_cast<uint4*>(y.data_ptr()),
            rstd.data_ptr<float>(),
            n_rows, n_vec, inv_n, static_cast<float>(eps));
    }
}

void centered_rmsnorm_bwd_dx_v8(
    torch::Tensor x, torch::Tensor w, torch::Tensor dy, torch::Tensor rstd, torch::Tensor dx
) {
    int n_rows = static_cast<int>(x.size(0));
    int n_cols = static_cast<int>(x.size(1));
    if (n_rows <= 0 || n_cols <= 0) return;
    int n_vec = n_cols >> 3;
    float inv_n = 1.0f / static_cast<float>(n_cols);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    centered_rmsnorm_bwd_dx_v8_kernel<<<n_rows, NORM_THREADS, 0, stream>>>(
        reinterpret_cast<const uint4*>(x.data_ptr()),
        reinterpret_cast<const uint4*>(w.data_ptr()),
        reinterpret_cast<const uint4*>(dy.data_ptr()),
        rstd.data_ptr<float>(),
        reinterpret_cast<uint4*>(dx.data_ptr()),
        n_rows, n_vec, inv_n);
}

void centered_rmsnorm_res_prenorm_fwd_v8(
    torch::Tensor x, torch::Tensor res, torch::Tensor w_post, torch::Tensor w_pre,
    torch::Tensor res_mid, torch::Tensor y, torch::Tensor rstd_post, torch::Tensor rstd_pre,
    double eps_post, double eps_pre
) {
    int n_rows = static_cast<int>(x.size(0));
    int n_cols = static_cast<int>(x.size(1));
    if (n_rows <= 0 || n_cols <= 0) return;
    int n_vec = n_cols >> 3;
    float inv_n = 1.0f / static_cast<float>(n_cols);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    centered_rmsnorm_res_prenorm_fwd_v8_kernel<<<n_rows, NORM_THREADS, 0, stream>>>(
        reinterpret_cast<const uint4*>(x.data_ptr()),
        reinterpret_cast<const uint4*>(res.data_ptr()),
        reinterpret_cast<const uint4*>(w_post.data_ptr()),
        reinterpret_cast<const uint4*>(w_pre.data_ptr()),
        reinterpret_cast<uint4*>(res_mid.data_ptr()),
        reinterpret_cast<uint4*>(y.data_ptr()),
        rstd_post.data_ptr<float>(),
        rstd_pre.data_ptr<float>(),
        n_rows, n_vec, inv_n, static_cast<float>(eps_post), static_cast<float>(eps_pre));
}

void centered_rmsnorm_res_prenorm_bwd_dx_v8(
    torch::Tensor x, torch::Tensor res_mid, torch::Tensor w_post, torch::Tensor w_pre,
    torch::Tensor dres_skip, torch::Tensor dy, torch::Tensor rstd_post, torch::Tensor rstd_pre,
    torch::Tensor dx, torch::Tensor dres_mid, bool has_dres_skip, bool has_dy, bool write_dx, bool write_dres
) {
    int n_rows = static_cast<int>(x.size(0));
    int n_cols = static_cast<int>(x.size(1));
    if (n_rows <= 0 || n_cols <= 0) return;
    int n_vec = n_cols >> 3;
    float inv_n = 1.0f / static_cast<float>(n_cols);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const uint4* xp = reinterpret_cast<const uint4*>(x.data_ptr());
    const uint4* rmp = reinterpret_cast<const uint4*>(res_mid.data_ptr());
    const uint4* wop = reinterpret_cast<const uint4*>(w_post.data_ptr());
    const uint4* wpp = reinterpret_cast<const uint4*>(w_pre.data_ptr());
    const uint4* dsp = has_dres_skip ? reinterpret_cast<const uint4*>(dres_skip.data_ptr()) : nullptr;
    const uint4* dyp = has_dy ? reinterpret_cast<const uint4*>(dy.data_ptr()) : nullptr;
    const float* rpop = rstd_post.data_ptr<float>();
    const float* rprp = rstd_pre.data_ptr<float>();
    uint4* dxp = write_dx ? reinterpret_cast<uint4*>(dx.data_ptr()) : nullptr;
    uint4* dmp = write_dres ? reinterpret_cast<uint4*>(dres_mid.data_ptr()) : nullptr;
    int mode = (has_dres_skip ? 8 : 0) | (has_dy ? 4 : 0) | (write_dx ? 2 : 0) | (write_dres ? 1 : 0);
    switch (mode) {
        case 15: centered_rmsnorm_res_prenorm_bwd_dx_v8_kernel<true, true, true, true><<<n_rows, NORM_THREADS, 0, stream>>>(xp, rmp, wop, wpp, dsp, dyp, rpop, rprp, dxp, dmp, n_rows, n_vec, inv_n); break;
        case 14: centered_rmsnorm_res_prenorm_bwd_dx_v8_kernel<true, true, true, false><<<n_rows, NORM_THREADS, 0, stream>>>(xp, rmp, wop, wpp, dsp, dyp, rpop, rprp, dxp, dmp, n_rows, n_vec, inv_n); break;
        case 13: centered_rmsnorm_res_prenorm_bwd_dx_v8_kernel<true, true, false, true><<<n_rows, NORM_THREADS, 0, stream>>>(xp, rmp, wop, wpp, dsp, dyp, rpop, rprp, dxp, dmp, n_rows, n_vec, inv_n); break;
        case 11: centered_rmsnorm_res_prenorm_bwd_dx_v8_kernel<true, false, true, true><<<n_rows, NORM_THREADS, 0, stream>>>(xp, rmp, wop, wpp, dsp, dyp, rpop, rprp, dxp, dmp, n_rows, n_vec, inv_n); break;
        case 7:  centered_rmsnorm_res_prenorm_bwd_dx_v8_kernel<false, true, true, true><<<n_rows, NORM_THREADS, 0, stream>>>(xp, rmp, wop, wpp, dsp, dyp, rpop, rprp, dxp, dmp, n_rows, n_vec, inv_n); break;
        case 6:  centered_rmsnorm_res_prenorm_bwd_dx_v8_kernel<false, true, true, false><<<n_rows, NORM_THREADS, 0, stream>>>(xp, rmp, wop, wpp, dsp, dyp, rpop, rprp, dxp, dmp, n_rows, n_vec, inv_n); break;
        case 5:  centered_rmsnorm_res_prenorm_bwd_dx_v8_kernel<false, true, false, true><<<n_rows, NORM_THREADS, 0, stream>>>(xp, rmp, wop, wpp, dsp, dyp, rpop, rprp, dxp, dmp, n_rows, n_vec, inv_n); break;
        case 10: centered_rmsnorm_res_prenorm_bwd_dx_v8_kernel<true, false, true, false><<<n_rows, NORM_THREADS, 0, stream>>>(xp, rmp, wop, wpp, dsp, dyp, rpop, rprp, dxp, dmp, n_rows, n_vec, inv_n); break;
        case 9:  centered_rmsnorm_res_prenorm_bwd_dx_v8_kernel<true, false, false, true><<<n_rows, NORM_THREADS, 0, stream>>>(xp, rmp, wop, wpp, dsp, dyp, rpop, rprp, dxp, dmp, n_rows, n_vec, inv_n); break;
        default: break;
    }
}

void masked_scale_add_v8(torch::Tensor dx, torch::Tensor dxl, torch::Tensor mask, double inv_keep) {
    int64_t n_vec = dx.numel() >> 3;
    if (n_vec <= 0) return;
    int threads = 256;
    int blocks = static_cast<int>(std::min<int64_t>((n_vec + threads - 1) / threads, 1056));
    masked_scale_add_v8_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        reinterpret_cast<uint4*>(dx.data_ptr()),
        reinterpret_cast<const uint4*>(dxl.data_ptr()),
        reinterpret_cast<const uint64_t*>(mask.data_ptr()),
        n_vec,
        static_cast<float>(inv_keep));
}
"""


def cuda_muse_glimmer_ops_enabled() -> bool:
    return env_flag("HALO_CUDA_MUSE_GLIMMER_OPS", True) and not torch.are_deterministic_algorithms_enabled()


def is_vec8_bf16_aligned(*tensors: torch.Tensor) -> bool:
    """True when every tensor is contiguous CUDA BF16 with 16-byte aligned base pointer and multiple-of-8 numel."""
    for t in tensors:
        if (
            not t.is_cuda
            or t.dtype != torch.bfloat16
            or not t.is_contiguous()
            or (t.numel() & 7) != 0
            or (t.data_ptr() & 15) != 0
        ):
            return False
    return True


def is_norm_vec8_bf16_aligned(n_cols: int, *tensors: torch.Tensor) -> bool:
    if n_cols <= 0 or n_cols > 8192 or (n_cols & 7) != 0:
        return False
    return is_vec8_bf16_aligned(*tensors)


def is_mask_vec8_aligned(dx: torch.Tensor, dxl: torch.Tensor, mask: torch.Tensor) -> bool:
    """True when ``dx``/``dxl`` are 16-byte aligned BF16x8 and ``mask`` is 8-byte aligned contiguous uint8."""
    return (
        is_vec8_bf16_aligned(dx, dxl)
        and mask.is_cuda
        and mask.dtype == torch.uint8
        and mask.is_contiguous()
        and mask.numel() == dx.numel()
        and (mask.data_ptr() & 7) == 0
    )


@functools.lru_cache(maxsize=1)
def get_muse_glimmer_cuda_ext() -> Any | None:
    """Compile and cache the standalone 128-bit Muse Glimmer CUDA C++ extension once per process on SM90+ GPUs."""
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
                name="halo_muse_glimmer_cuda_v2",
                cpp_sources=_CPP_SRC,
                cuda_sources=_CUDA_SRC,
                functions=[
                    "swiglu_fwd_v8",
                    "swiglu_bwd_v8",
                    "sigmoid_gate_fwd_v8",
                    "sigmoid_gate_bwd_v8",
                    "centered_rmsnorm_fwd_v8",
                    "centered_rmsnorm_bwd_dx_v8",
                    "centered_rmsnorm_res_prenorm_fwd_v8",
                    "centered_rmsnorm_res_prenorm_bwd_dx_v8",
                    "masked_scale_add_v8",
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
        logger.warning("halo_muse_glimmer_cuda JIT compile unavailable, falling back to Triton: %s", exc)
        return None
