"""Standalone SM90+ JIT CUDA C++ kernel for 128-bit streaming BF16 in-place softcapped cross-entropy."""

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

void softcap_ce_inplace_bf16_exact(
    torch::Tensor logits,
    torch::Tensor targets,
    torch::Tensor loss_out,
    torch::Tensor correct_out,
    torch::Tensor inv_denom_t,
    double logit_scale,
    double softcap,
    double inv_softcap,
    double inv_denom_scalar,
    bool has_scale,
    bool has_softcap,
    bool has_inv_denom_ptr);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    return v;
}

__device__ __forceinline__ float mufu_tanh_f32(float x) {
#if __CUDA_ARCH__ >= 750
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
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
    const float eff_inv_cap = HAS_SCALE ? (logit_scale * inv_softcap) : inv_softcap;
    const float eff_inv_denom = HAS_SCALE ? (inv_denom * logit_scale) : inv_denom;
    const int n_vec = n_cols >> 3;
    const int tail_start = n_vec << 3;
    const uint4* row_v4 = reinterpret_cast<const uint4*>(row_ptr);
    uint4* row_v4_out = reinterpret_cast<uint4*>(row_ptr);

    float tmax = -INFINITY;
    float tsum = 0.0f;
    float tsum_oth = 0.0f;
    float ttz = 0.0f;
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
            float z0, z1;
            if constexpr (HAS_SOFTCAP) {
                z0 = mufu_tanh_f32(f.x * eff_inv_cap) * softcap;
                z1 = mufu_tanh_f32(f.y * eff_inv_cap) * softcap;
            } else {
                z0 = HAS_SCALE ? (f.x * logit_scale) : f.x;
                z1 = HAS_SCALE ? (f.y * logit_scale) : f.y;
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
            if (base_c + j == target) {
                ttz = z[j];
            } else {
                tsum_oth += ev;
            }
        }
    }
    for (int c = tail_start + tid; c < n_cols; c += BLOCK_THREADS) {
        float zv = __bfloat162float(row_ptr[c]);
        if constexpr (HAS_SOFTCAP) {
            zv = mufu_tanh_f32(zv * eff_inv_cap) * softcap;
        } else if constexpr (HAS_SCALE) {
            zv *= logit_scale;
        }
        float nm = fmaxf(tmax, zv);
        float sc = (tmax > -INFINITY) ? exp2f((tmax - nm) * LOG2E) : 0.0f;
        tsum *= sc;
        tsum_oth *= sc;
        if (zv > tmax || (zv == tmax && c < tbest)) { tbest = c; }
        tmax = nm;
        float ev = exp2f((zv - nm) * LOG2E);
        tsum += ev;
        if (c == target) {
            ttz = zv;
        } else {
            tsum_oth += ev;
        }
    }

    __shared__ float sm_max[32], sm_sum[32], sm_oth[32], sm_tz[32];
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
    float wtz = warp_sum(ttz);
    if (lane == 0) { sm_max[wid] = wm; sm_sum[wid] = ws; sm_oth[wid] = wo; sm_tz[wid] = wtz; sm_idx[wid] = wi; }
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
        float gtz = warp_sum((lane < NWARPS) ? sm_tz[lane] : 0.0f);
        if (lane == 0) { sm_max[0] = gm; sm_sum[0] = gs; sm_oth[0] = go; sm_tz[0] = gtz; sm_idx[0] = gi; }
    }
    __syncthreads();
    const float rmax = sm_max[0];
    const float rsum = sm_sum[0];
    const float roth = sm_oth[0];
    const float tz = sm_tz[0];
    const int best_idx = sm_idx[0];
    if (tid == 0) {
        float lse = rmax + logf(rsum);
        loss_out[row] = (target >= 0 && target < n_cols && tz == rmax) ? log1pf(roth) : (lse - tz);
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
            float th0 = 0.0f, th1 = 0.0f;
            float z0, z1;
            if constexpr (HAS_SOFTCAP) {
                th0 = mufu_tanh_f32(f.x * eff_inv_cap);
                th1 = mufu_tanh_f32(f.y * eff_inv_cap);
                z0 = th0 * softcap;
                z1 = th1 * softcap;
            } else {
                z0 = HAS_SCALE ? (f.x * logit_scale) : f.x;
                z1 = HAS_SCALE ? (f.y * logit_scale) : f.y;
            }
            float p0 = exp2f((z0 - rmax) * LOG2E) * inv_d;
            float p1 = exp2f((z1 - rmax) * LOG2E) * inv_d;
            float d0 = ((base_c + 2 * k == target) ? tgrad : p0) * eff_inv_denom;
            float d1 = ((base_c + 2 * k + 1 == target) ? tgrad : p1) * eff_inv_denom;
            if constexpr (HAS_SOFTCAP) {
                d0 *= (1.0f - th0 * th0);
                d1 *= (1.0f - th1 * th1);
            }
            o2[k] = __floats2bfloat162_rn(d0, d1);
        }
        __stcs(&row_v4_out[vi], out_v);
    }
    for (int c = tail_start + tid; c < n_cols; c += BLOCK_THREADS) {
        float rv = __bfloat162float(row_ptr[c]);
        float th = 0.0f, zv;
        if constexpr (HAS_SOFTCAP) {
            th = mufu_tanh_f32(rv * eff_inv_cap);
            zv = th * softcap;
        } else {
            zv = HAS_SCALE ? (rv * logit_scale) : rv;
        }
        float p = exp2f((zv - rmax) * LOG2E) * inv_d;
        float d = ((c == target) ? tgrad : p) * eff_inv_denom;
        if constexpr (HAS_SOFTCAP) d *= (1.0f - th * th);
        row_ptr[c] = __float2bfloat16_rn(d);
    }
}

}  // namespace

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
    auto* lp = reinterpret_cast<__nv_bfloat16*>(logits.data_ptr<at::BFloat16>());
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
"""


@functools.lru_cache(maxsize=1)
def get_softcap_ce_cuda_ext() -> Any | None:
    """Compile and cache the standalone BF16 softcapped CE CUDA extension once per process on SM90+ GPUs."""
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
                name="halo_softcap_ce_cuda_v1",
                cpp_sources=_CPP_SRC,
                cuda_sources=_CUDA_SRC,
                functions=["softcap_ce_inplace_bf16_exact"],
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
        logger.warning("halo_softcap_ce_cuda JIT compile unavailable, falling back to Triton: %s", exc)
        return None
