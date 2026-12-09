"""Hopper SM90a WGMMA+TMA D=512 global causal attention for Gemma-4.

Provides a 0-spill SM90a Half-SFU WGMMA+TMA forward kernel paired with a 1-pass exact-dot
chunked LSE-recompute backward engine and a 0-scratch 1-CTA SM90a B2 fallback."""

from __future__ import annotations

import functools
import importlib
import logging
import math
import os
import shutil
from typing import Any

import torch

from halo.env import env_flag, env_non_negative_int, env_str
from halo.hardware import is_hopper_gpu
from halo.kernels.fp32_matmul import to_autocast_dtype

logger = logging.getLogger(__name__)

D512_HEAD_DIM = 512

_CPP_SRC = r"""
#include <torch/extension.h>

void d512_fwd_sm90a(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor o_bf16, torch::Tensor o_fp32, torch::Tensor lse,
    torch::Tensor cu_seqlens, int max_len, double sm_scale,
    bool save_o_fp32);

void d512_bwd_sm90a(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor o_ref, torch::Tensor grad_out, torch::Tensor lse,
    torch::Tensor dq, torch::Tensor dk, torch::Tensor dv,
    torch::Tensor cu_seqlens, int max_len, double sm_scale,
    bool need_q, bool need_k, bool need_v,
    bool o_is_fp32, int g_split_override);

void d512_bwd_prep_chunked(
    torch::Tensor q, torch::Tensor grad_out, torch::Tensor lse,
    torch::Tensor q_sg, torch::Tensor do_sg, torch::Tensor lse_sg,
    int h_kv, int gqa_group);

void d512_bwd_recompute_p_ds_inplace(
    torch::Tensor scores_f32, torch::Tensor dp_ds_bf16, torch::Tensor p_bf16,
    torch::Tensor lse_sg,
    int s_total, int s0, int s1, int chunk_rows, int gqa_group,
    double sm_scale, bool compute_ds);

void d512_bwd_transpose_dq_to_bhsd(
    torch::Tensor dq_sg, torch::Tensor dq_out,
    int h_kv, int gqa_group, double sm_scale);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>
#include <cmath>

namespace halo_d512 {

static constexpr float kLog2e = 1.44269504088896340736f;
static constexpr uint64_t kSwizzle128B = 1ULL;

using TensorMapEncodeFn = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static TensorMapEncodeFn get_tma_encode_fn() {
    static TensorMapEncodeFn fn = nullptr;
    if (fn == nullptr) {
        void* sym = nullptr;
        cudaError_t err = cudaGetDriverEntryPoint(
            "cuTensorMapEncodeTiled", &sym, cudaEnableDefault);
        TORCH_CHECK(err == cudaSuccess && sym != nullptr,
                    "cuTensorMapEncodeTiled driver entry point unavailable: ",
                    cudaGetErrorString(err));
        fn = reinterpret_cast<TensorMapEncodeFn>(sym);
    }
    return fn;
}

static CUtensorMap make_4d_tma_bf16_sw128(
    const void* ptr,
    uint64_t dim_seq, uint64_t dim_h, uint64_t dim_b,
    uint64_t stride_s_elems, uint64_t stride_h_elems, uint64_t stride_b_elems,
    uint32_t box_seq
) {
    CUtensorMap desc{};
    const uint64_t s_bytes = (dim_seq > 1) ? (stride_s_elems * 2ULL) : 1024ULL;
    const uint64_t h_bytes = (dim_h > 1) ? (stride_h_elems * 2ULL) : 1024ULL;
    const uint64_t b_bytes = (dim_b > 1) ? (stride_b_elems * 2ULL) : 1024ULL;
    TORCH_CHECK((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0, "TMA base ptr must be 16B aligned");
    TORCH_CHECK((s_bytes & 15u) == 0 && (h_bytes & 15u) == 0 && (b_bytes & 15u) == 0,
                "TMA global strides must be 16B aligned");

    const cuuint64_t global_dim[4] = {512ULL, dim_seq, dim_h, dim_b};
    const cuuint64_t global_strides[3] = {s_bytes, h_bytes, b_bytes};
    const cuuint32_t box_dim[4] = {64u, box_seq, 1u, 1u};
    const cuuint32_t elem_strides[4] = {1u, 1u, 1u, 1u};

    CUresult res = get_tma_encode_fn()(
        &desc,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        4u,
        const_cast<void*>(ptr),
        global_dim,
        global_strides,
        box_dim,
        elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed with CUresult=", static_cast<int>(res));
    return desc;
}

// ============================================================================
// Hopper SM90a PTX Primitives
// ============================================================================

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

template <int N>
__device__ __forceinline__ void warpgroup_reg_alloc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
}

template <int N>
__device__ __forceinline__ void warpgroup_reg_dealloc() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
}

__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, uint32_t arrive_count) {
    uint32_t addr = smem_u32(mbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                 :: "r"(addr), "r"(arrive_count) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
    uint32_t addr = smem_u32(mbar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* mbar) {
    uint32_t addr = smem_u32(mbar);
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"
                 :: "r"(addr) : "memory");
}

__device__ __forceinline__ void mbarrier_wait(uint64_t* mbar, uint32_t phase) {
    uint32_t addr = smem_u32(mbar);
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@P1 bra.uni DONE;\n"
        "bra.uni LAB_WAIT;\n"
        "DONE:\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void fence_mbarrier_init() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ uint64_t l2_policy_evict_last() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ uint64_t l2_policy_evict_first() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ void tma_load_4d(
    void* smem_dst, const CUtensorMap* desc, uint64_t* mbar,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3, uint64_t cache_hint
) {
    uint32_t dst_addr = smem_u32(smem_dst);
    uint32_t mbar_addr = smem_u32(mbar);
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
        :: "r"(dst_addr), "l"(desc), "r"(c0), "r"(c1), "r"(c2), "r"(c3),
           "r"(mbar_addr), "l"(cache_hint)
        : "memory");
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void bar_sync_consumers(int bar_id, int count) {
    asm volatile("bar.sync %0, %1;\n" :: "r"(bar_id), "r"(count) : "memory");
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint64_t make_wgmma_desc(
    uint32_t smem_addr, uint32_t lbo_bytes, uint32_t sbo_bytes, uint64_t swizzle_type
) {
    uint64_t d = 0;
    d |= static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4);
    d |= static_cast<uint64_t>((lbo_bytes & 0x3FFFFu) >> 4) << 16;
    d |= static_cast<uint64_t>((sbo_bytes & 0x3FFFFu) >> 4) << 32;
    d |= swizzle_type << 62;
    return d;
}

__device__ __forceinline__ int sw128_k64_idx(int row, int col) {
    return row * 64 + (((col >> 3) ^ (row & 7)) << 3) + (col & 7);
}

template <int ScaleD, int TransA, int TransB>
__device__ __forceinline__ void wgmma_m64n64k16_ss(
    float d[32], uint64_t desc_a, uint64_t desc_b
) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, p, 1, 1, %35, %36;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "r"(ScaleD), "n"(TransA), "n"(TransB));
}

template <int ScaleD, int TransA, int TransB>
__device__ __forceinline__ void wgmma_m64n32k16_ss(
    float d[16], uint64_t desc_a, uint64_t desc_b
) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %18, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15}, "
        "%16, %17, p, 1, 1, %19, %20;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "l"(desc_a), "l"(desc_b), "r"(ScaleD), "n"(TransA), "n"(TransB));
}

template <int ScaleD, int TransB>
__device__ __forceinline__ void wgmma_m64n256k16_rs(
    float d[128], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b
) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %133, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
        "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
        " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
        " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
        " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31,  "
        " %32,  %33,  %34,  %35,  %36,  %37,  %38,  %39,  "
        " %40,  %41,  %42,  %43,  %44,  %45,  %46,  %47,  "
        " %48,  %49,  %50,  %51,  %52,  %53,  %54,  %55,  "
        " %56,  %57,  %58,  %59,  %60,  %61,  %62,  %63,  "
        " %64,  %65,  %66,  %67,  %68,  %69,  %70,  %71,  "
        " %72,  %73,  %74,  %75,  %76,  %77,  %78,  %79,  "
        " %80,  %81,  %82,  %83,  %84,  %85,  %86,  %87,  "
        " %88,  %89,  %90,  %91,  %92,  %93,  %94,  %95,  "
        " %96,  %97,  %98,  %99,  %100, %101, %102, %103, "
        " %104, %105, %106, %107, %108, %109, %110, %111, "
        " %112, %113, %114, %115, %116, %117, %118, %119, "
        " %120, %121, %122, %123, %124, %125, %126, %127}, "
        "{%128, %129, %130, %131}, %132, p, 1, 1, %134;\n"
        "}\n"
        : "+f"(d[0]),   "+f"(d[1]),   "+f"(d[2]),   "+f"(d[3]),
          "+f"(d[4]),   "+f"(d[5]),   "+f"(d[6]),   "+f"(d[7]),
          "+f"(d[8]),   "+f"(d[9]),   "+f"(d[10]),  "+f"(d[11]),
          "+f"(d[12]),  "+f"(d[13]),  "+f"(d[14]),  "+f"(d[15]),
          "+f"(d[16]),  "+f"(d[17]),  "+f"(d[18]),  "+f"(d[19]),
          "+f"(d[20]),  "+f"(d[21]),  "+f"(d[22]),  "+f"(d[23]),
          "+f"(d[24]),  "+f"(d[25]),  "+f"(d[26]),  "+f"(d[27]),
          "+f"(d[28]),  "+f"(d[29]),  "+f"(d[30]),  "+f"(d[31]),
          "+f"(d[32]),  "+f"(d[33]),  "+f"(d[34]),  "+f"(d[35]),
          "+f"(d[36]),  "+f"(d[37]),  "+f"(d[38]),  "+f"(d[39]),
          "+f"(d[40]),  "+f"(d[41]),  "+f"(d[42]),  "+f"(d[43]),
          "+f"(d[44]),  "+f"(d[45]),  "+f"(d[46]),  "+f"(d[47]),
          "+f"(d[48]),  "+f"(d[49]),  "+f"(d[50]),  "+f"(d[51]),
          "+f"(d[52]),  "+f"(d[53]),  "+f"(d[54]),  "+f"(d[55]),
          "+f"(d[56]),  "+f"(d[57]),  "+f"(d[58]),  "+f"(d[59]),
          "+f"(d[60]),  "+f"(d[61]),  "+f"(d[62]),  "+f"(d[63]),
          "+f"(d[64]),  "+f"(d[65]),  "+f"(d[66]),  "+f"(d[67]),
          "+f"(d[68]),  "+f"(d[69]),  "+f"(d[70]),  "+f"(d[71]),
          "+f"(d[72]),  "+f"(d[73]),  "+f"(d[74]),  "+f"(d[75]),
          "+f"(d[76]),  "+f"(d[77]),  "+f"(d[78]),  "+f"(d[79]),
          "+f"(d[80]),  "+f"(d[81]),  "+f"(d[82]),  "+f"(d[83]),
          "+f"(d[84]),  "+f"(d[85]),  "+f"(d[86]),  "+f"(d[87]),
          "+f"(d[88]),  "+f"(d[89]),  "+f"(d[90]),  "+f"(d[91]),
          "+f"(d[92]),  "+f"(d[93]),  "+f"(d[94]),  "+f"(d[95]),
          "+f"(d[96]),  "+f"(d[97]),  "+f"(d[98]),  "+f"(d[99]),
          "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]),
          "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]),
          "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]),
          "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]),
          "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
          "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]),
          "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(ScaleD), "n"(TransB));
}

// ============================================================================
// Forward Kernel (v6): 1P + 2C WGs (384 threads), Vertical Split-D (2 x 256)
// Br = 64, Bc = 64, Half-SFU row0/row1 split, warp-uniform UR descriptors
// ============================================================================

struct alignas(1024) FwdSmem {
    __nv_bfloat16 q[64 * 512];        // 64 KB: 8 strips of [64, 64]
    __nv_bfloat16 k[64 * 512];        // 64 KB: 8 strips of [64, 64]
    __nv_bfloat16 v[64 * 512];        // 64 KB: 8 strips of [64, 64]
    float s_exch[2][32 * 64];         // 16 KB: WG0 sends row1->[0], WG1 sends row0->[1]
    uint32_t p_exch[2][8][128];       //  8 KB: 0-bank-conflict packed BF16 P exchange
    float alpha_exch[2][32];          // 256 B: online softmax rescale factor exchange
    float ml_exch[2][2][32];          // 512 B: epilogue [c_wg][0=m, 1=l][r_half]
    uint64_t mbar_q;
    uint64_t mbar_k;
    uint64_t mbar_v;
    uint64_t mbar_consumed_k;
    uint64_t mbar_consumed_v;
};

template <bool SAVE_O_FP32>
__global__ void __launch_bounds__(384, 1)
fwd_d512_sm90a_kernel(
    const __grid_constant__ CUtensorMap tma_q,
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    __nv_bfloat16* __restrict__ o_bf16,
    float* __restrict__ o_fp32,
    float* __restrict__ lse_out,
    const int32_t* __restrict__ cu_seqlens,
    int64_t o_stride_b, int64_t o_stride_s, int64_t o_stride_h,
    int64_t lse_stride_b, int64_t lse_stride_h,
    int32_t seq_len, int32_t num_q_blocks, int32_t h_kv, int32_t gqa_group,
    float qk_scale_log2
) {
    extern __shared__ __align__(1024) char smem_raw[];
    FwdSmem& smem = *reinterpret_cast<FwdSmem*>(smem_raw);

    const int tid = threadIdx.x;
    const int wg_id = tid >> 7;
    const int lane_in_wg = tid & 127;

    // GQA-grouped CTA swizzling: all Q heads sharing a KV head hit L2 together.
    const int g_idx = blockIdx.x;
    const int q_block = num_q_blocks - 1 - static_cast<int>(blockIdx.y);
    const int bz = blockIdx.z;
    const int doc_idx = bz / h_kv;
    const int kv_head = bz % h_kv;
    const int q_head = kv_head * gqa_group + g_idx;

    int32_t doc_start = 0;
    int32_t doc_len = seq_len;
    int32_t batch_coord = doc_idx;
    if (cu_seqlens != nullptr) {
        doc_start = cu_seqlens[doc_idx];
        doc_len = cu_seqlens[doc_idx + 1] - doc_start;
        batch_coord = 0;
    }

    const int32_t q_start = q_block * 64;
    if (q_start >= doc_len) {
        return;
    }
    const int32_t q_end = min(q_start + 64, doc_len);
    const int32_t num_kv_blocks = (q_end + 63) / 64;

    if (tid == 0) {
        mbarrier_init(&smem.mbar_q, 1);
        mbarrier_init(&smem.mbar_k, 1);
        mbarrier_init(&smem.mbar_v, 1);
        mbarrier_init(&smem.mbar_consumed_k, 8);
        mbarrier_init(&smem.mbar_consumed_v, 8);
        fence_mbarrier_init();
    }
    __syncthreads();

    if (wg_id == 0) {
        warpgroup_reg_dealloc<40>();
        if (lane_in_wg == 0) {
            const uint64_t hint_first = l2_policy_evict_first();
            const uint64_t hint_last = l2_policy_evict_last();

            mbarrier_arrive_expect_tx(&smem.mbar_q, 64u * 512u * 2u);
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                tma_load_4d(smem.q + s * 64 * 64, &tma_q, &smem.mbar_q,
                            s * 64, doc_start + q_start, q_head, batch_coord, hint_first);
            }

            uint32_t cons_k_phase = 0u;
            uint32_t cons_v_phase = 0u;

            auto issue_kv_load = [&](__nv_bfloat16* dst, const CUtensorMap* desc,
                                     uint64_t* mbar, int32_t kv_pos) {
                mbarrier_arrive_expect_tx(mbar, 64u * 512u * 2u);
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    tma_load_4d(dst + s * 64 * 64, desc, mbar,
                                s * 64, kv_pos, kv_head, batch_coord, hint_last);
                }
            };

            issue_kv_load(smem.k, &tma_k, &smem.mbar_k, doc_start);
            issue_kv_load(smem.v, &tma_v, &smem.mbar_v, doc_start);
            if (num_kv_blocks > 1) {
                mbarrier_wait(&smem.mbar_consumed_k, cons_k_phase);
                cons_k_phase ^= 1u;
                issue_kv_load(smem.k, &tma_k, &smem.mbar_k, doc_start + 64);
            }

            for (int kb = 1; kb < num_kv_blocks; ++kb) {
                if (kb + 1 < num_kv_blocks) {
                    mbarrier_wait(&smem.mbar_consumed_k, cons_k_phase);
                    cons_k_phase ^= 1u;
                    issue_kv_load(smem.k, &tma_k, &smem.mbar_k, doc_start + (kb + 1) * 64);
                }
                mbarrier_wait(&smem.mbar_consumed_v, cons_v_phase);
                cons_v_phase ^= 1u;
                issue_kv_load(smem.v, &tma_v, &smem.mbar_v, doc_start + kb * 64);
            }
        }
        return;
    }

    warpgroup_reg_alloc<232>();

    // Broadcast c_wg so ptxas keeps WGMMA descriptors in UR registers (0 spills).
    const int c_wg = __shfl_sync(0xffffffff, wg_id - 1, 0);
    const int warp_id = lane_in_wg >> 5;
    const int lane_id = lane_in_wg & 31;
    const int group_id = lane_id >> 2;
    const int t_in_group = lane_id & 3;
    const int r_half = warp_id * 8 + group_id;
    const int row0 = warp_id * 16 + group_id;
    const int row1 = row0 + 8;

    const uint32_t q_half_smem = smem_u32(smem.q) + static_cast<uint32_t>(c_wg) * (4u * 64u * 64u * 2u);
    const uint32_t k_half_smem = smem_u32(smem.k) + static_cast<uint32_t>(c_wg) * (4u * 64u * 64u * 2u);
    const uint32_t v_half_smem = smem_u32(smem.v) + static_cast<uint32_t>(c_wg) * (4u * 64u * 64u * 2u);
    static constexpr uint32_t kStripBytes = 64u * 64u * 2u;
    const uint64_t desc_q_base = make_wgmma_desc(q_half_smem, 16u, 1024u, kSwizzle128B);
    const uint64_t desc_k_base = make_wgmma_desc(k_half_smem, 16u, 1024u, kSwizzle128B);
    const uint64_t desc_v_base = make_wgmma_desc(v_half_smem, kStripBytes, 1024u, kSwizzle128B);

    float* my_s = smem.s_exch[c_wg];
    float* peer_s = smem.s_exch[c_wg ^ 1];
    const int32_t g_row0 = q_start + row0;
    const int32_t g_row1 = q_start + row1;
    const int32_t g_row_own = (c_wg == 0) ? g_row0 : g_row1;

    float acc[128];
    #pragma unroll
    for (int i = 0; i < 128; ++i) acc[i] = 0.0f;

    float m_own = -1e38f;
    float l_own = 0.0f;
    uint32_t p_hi[16];

    mbarrier_wait(&smem.mbar_q, 0u);
    uint32_t k_phase = 0u;
    uint32_t v_phase = 0u;

    // ---- Prologue: kb = 0 (Q @ K[0]^T + Half-SFU Softmax -> p_hi) ----
    {
        const bool is_causal_tile = (64 > q_start);
        mbarrier_wait(&smem.mbar_k, k_phase);
        k_phase ^= 1u;

        float s_reg[32];
        wgmma_fence();
        #pragma unroll
        for (int strip = 0; strip < 4; ++strip) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint64_t off = static_cast<uint64_t>(strip * 512 + ks * 2);
                if (strip == 0 && ks == 0) {
                    wgmma_m64n64k16_ss<0, 0, 0>(s_reg, desc_q_base + off, desc_k_base + off);
                } else {
                    wgmma_m64n64k16_ss<1, 0, 0>(s_reg, desc_q_base + off, desc_k_base + off);
                }
            }
        }
        wgmma_commit();
        wgmma_wait<0>();

        if (lane_id == 0) {
            mbarrier_arrive(&smem.mbar_consumed_k);
        }

        float s_own[16];
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int sw_c = ((q ^ group_id) * 8) + t_in_group * 2;
            if (c_wg == 0) {
                *reinterpret_cast<float2*>(&my_s[r_half * 64 + sw_c]) = make_float2(s_reg[4 * q + 2], s_reg[4 * q + 3]);
                s_own[2 * q + 0] = s_reg[4 * q + 0];
                s_own[2 * q + 1] = s_reg[4 * q + 1];
            } else {
                *reinterpret_cast<float2*>(&my_s[r_half * 64 + sw_c]) = make_float2(s_reg[4 * q + 0], s_reg[4 * q + 1]);
                s_own[2 * q + 0] = s_reg[4 * q + 2];
                s_own[2 * q + 1] = s_reg[4 * q + 3];
            }
        }
        bar_sync_consumers(1, 256);

        float row_max = -1e38f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int c = q * 8 + t_in_group * 2;
            const int sw_c = ((q ^ group_id) * 8) + t_in_group * 2;
            float2 pr = *reinterpret_cast<const float2*>(&peer_s[r_half * 64 + sw_c]);
            float v0 = (s_own[2 * q + 0] + pr.x) * qk_scale_log2;
            float v1 = (s_own[2 * q + 1] + pr.y) * qk_scale_log2;
            if (is_causal_tile) {
                if (c > g_row_own || c >= doc_len) v0 = -1e38f;
                if (c + 1 > g_row_own || c + 1 >= doc_len) v1 = -1e38f;
            }
            s_own[2 * q + 0] = v0;
            s_own[2 * q + 1] = v1;
            row_max = fmaxf(row_max, fmaxf(v0, v1));
        }
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 1));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 2));
        m_own = row_max;

        float row_sum = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int b = ks * 4;
            float e0 = (s_own[b + 0] > -1e37f) ? fast_exp2f(s_own[b + 0] - m_own) : 0.0f;
            float e1 = (s_own[b + 1] > -1e37f) ? fast_exp2f(s_own[b + 1] - m_own) : 0.0f;
            float e2 = (s_own[b + 2] > -1e37f) ? fast_exp2f(s_own[b + 2] - m_own) : 0.0f;
            float e3 = (s_own[b + 3] > -1e37f) ? fast_exp2f(s_own[b + 3] - m_own) : 0.0f;
            row_sum += (e0 + e1) + (e2 + e3);
            smem.p_exch[c_wg][ks * 2 + 0][lane_in_wg] = pack_bf16x2(e0, e1);
            smem.p_exch[c_wg][ks * 2 + 1][lane_in_wg] = pack_bf16x2(e2, e3);
        }
        row_sum += __shfl_xor_sync(0xffffffff, row_sum, 1);
        row_sum += __shfl_xor_sync(0xffffffff, row_sum, 2);
        l_own = row_sum;

        bar_sync_consumers(1, 256);

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            p_hi[ks * 4 + 0] = smem.p_exch[0][ks * 2 + 0][lane_in_wg];
            p_hi[ks * 4 + 1] = smem.p_exch[1][ks * 2 + 0][lane_in_wg];
            p_hi[ks * 4 + 2] = smem.p_exch[0][ks * 2 + 1][lane_in_wg];
            p_hi[ks * 4 + 3] = smem.p_exch[1][ks * 2 + 1][lane_in_wg];
        }
    }

    // ---- Main Pipelined Loop: overlap P[kb-1]@V[kb-1] with Half-SFU Softmax(S[kb]) ----
    for (int kb = 1; kb < num_kv_blocks; ++kb) {
        const int32_t kv_start = kb * 64;
        const bool is_causal_tile = (kv_start + 64 > q_start);

        mbarrier_wait(&smem.mbar_k, k_phase);
        k_phase ^= 1u;

        float s_reg[32];
        wgmma_fence();
        #pragma unroll
        for (int strip = 0; strip < 4; ++strip) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint64_t off = static_cast<uint64_t>(strip * 512 + ks * 2);
                if (strip == 0 && ks == 0) {
                    wgmma_m64n64k16_ss<0, 0, 0>(s_reg, desc_q_base + off, desc_k_base + off);
                } else {
                    wgmma_m64n64k16_ss<1, 0, 0>(s_reg, desc_q_base + off, desc_k_base + off);
                }
            }
        }
        wgmma_commit();

        mbarrier_wait(&smem.mbar_v, v_phase);
        v_phase ^= 1u;

        wgmma_fence();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint64_t v_desc = desc_v_base + static_cast<uint64_t>(ks * 128);
            wgmma_m64n256k16_rs<1, 1>(
                acc, p_hi[ks * 4 + 0], p_hi[ks * 4 + 1], p_hi[ks * 4 + 2], p_hi[ks * 4 + 3], v_desc);
        }
        wgmma_commit();

        wgmma_wait<1>();

        if (lane_id == 0) {
            mbarrier_arrive(&smem.mbar_consumed_k);
        }

        float s_own[16];
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int sw_c = ((q ^ group_id) * 8) + t_in_group * 2;
            if (c_wg == 0) {
                *reinterpret_cast<float2*>(&my_s[r_half * 64 + sw_c]) = make_float2(s_reg[4 * q + 2], s_reg[4 * q + 3]);
                s_own[2 * q + 0] = s_reg[4 * q + 0];
                s_own[2 * q + 1] = s_reg[4 * q + 1];
            } else {
                *reinterpret_cast<float2*>(&my_s[r_half * 64 + sw_c]) = make_float2(s_reg[4 * q + 0], s_reg[4 * q + 1]);
                s_own[2 * q + 0] = s_reg[4 * q + 2];
                s_own[2 * q + 1] = s_reg[4 * q + 3];
            }
        }
        bar_sync_consumers(1, 256);

        float row_max = -1e38f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int c = q * 8 + t_in_group * 2;
            const int sw_c = ((q ^ group_id) * 8) + t_in_group * 2;
            float2 pr = *reinterpret_cast<const float2*>(&peer_s[r_half * 64 + sw_c]);
            float v0 = (s_own[2 * q + 0] + pr.x) * qk_scale_log2;
            float v1 = (s_own[2 * q + 1] + pr.y) * qk_scale_log2;
            if (is_causal_tile) {
                const int32_t gc0 = kv_start + c;
                if (gc0 > g_row_own || gc0 >= doc_len) v0 = -1e38f;
                if (gc0 + 1 > g_row_own || gc0 + 1 >= doc_len) v1 = -1e38f;
            }
            s_own[2 * q + 0] = v0;
            s_own[2 * q + 1] = v1;
            row_max = fmaxf(row_max, fmaxf(v0, v1));
        }
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 1));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 2));

        const float new_m = fmaxf(m_own, row_max);
        const float alpha_own = (new_m > m_own) ? fast_exp2f(m_own - new_m) : 1.0f;

        float row_sum = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int b = ks * 4;
            float e0 = (s_own[b + 0] > -1e37f) ? fast_exp2f(s_own[b + 0] - new_m) : 0.0f;
            float e1 = (s_own[b + 1] > -1e37f) ? fast_exp2f(s_own[b + 1] - new_m) : 0.0f;
            float e2 = (s_own[b + 2] > -1e37f) ? fast_exp2f(s_own[b + 2] - new_m) : 0.0f;
            float e3 = (s_own[b + 3] > -1e37f) ? fast_exp2f(s_own[b + 3] - new_m) : 0.0f;
            row_sum += (e0 + e1) + (e2 + e3);
            smem.p_exch[c_wg][ks * 2 + 0][lane_in_wg] = pack_bf16x2(e0, e1);
            smem.p_exch[c_wg][ks * 2 + 1][lane_in_wg] = pack_bf16x2(e2, e3);
        }
        row_sum += __shfl_xor_sync(0xffffffff, row_sum, 1);
        row_sum += __shfl_xor_sync(0xffffffff, row_sum, 2);
        l_own = fmaf(l_own, alpha_own, row_sum);
        m_own = new_m;

        if (t_in_group == 0) {
            smem.alpha_exch[c_wg][r_half] = alpha_own;
        }
        bar_sync_consumers(1, 256);

        wgmma_wait<0>();

        if (lane_id == 0) {
            mbarrier_arrive(&smem.mbar_consumed_v);
        }

        const float peer_alpha = smem.alpha_exch[c_wg ^ 1][r_half];
        const float alpha0 = (c_wg == 0) ? alpha_own : peer_alpha;
        const float alpha1 = (c_wg == 0) ? peer_alpha : alpha_own;
        if (__any_sync(0xffffffff, alpha0 != 1.0f || alpha1 != 1.0f)) {
            #pragma unroll
            for (int i = 0; i < 128; i += 4) {
                acc[i + 0] *= alpha0;
                acc[i + 1] *= alpha0;
                acc[i + 2] *= alpha1;
                acc[i + 3] *= alpha1;
            }
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            p_hi[ks * 4 + 0] = smem.p_exch[0][ks * 2 + 0][lane_in_wg];
            p_hi[ks * 4 + 1] = smem.p_exch[1][ks * 2 + 0][lane_in_wg];
            p_hi[ks * 4 + 2] = smem.p_exch[0][ks * 2 + 1][lane_in_wg];
            p_hi[ks * 4 + 3] = smem.p_exch[1][ks * 2 + 1][lane_in_wg];
        }
    }

    // ---- Epilogue: P[last] @ V[last] ----
    mbarrier_wait(&smem.mbar_v, v_phase);
    wgmma_fence();
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const uint64_t v_desc = desc_v_base + static_cast<uint64_t>(ks * 128);
        wgmma_m64n256k16_rs<1, 1>(
            acc, p_hi[ks * 4 + 0], p_hi[ks * 4 + 1], p_hi[ks * 4 + 2], p_hi[ks * 4 + 3], v_desc);
    }
    wgmma_commit();
    wgmma_wait<0>();

    if (t_in_group == 0) {
        smem.ml_exch[c_wg][0][r_half] = m_own;
        smem.ml_exch[c_wg][1][r_half] = l_own;
    }
    bar_sync_consumers(1, 256);

    const float peer_m = smem.ml_exch[c_wg ^ 1][0][r_half];
    const float peer_l = smem.ml_exch[c_wg ^ 1][1][r_half];
    const float m0 = (c_wg == 0) ? m_own : peer_m;
    const float l0 = (c_wg == 0) ? l_own : peer_l;
    const float m1 = (c_wg == 0) ? peer_m : m_own;
    const float l1 = (c_wg == 0) ? peer_l : l_own;

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int d_base = c_wg * 256;
    const int64_t o_bh = static_cast<int64_t>(batch_coord) * o_stride_b
                       + static_cast<int64_t>(q_head) * o_stride_h;

    if (g_row0 < doc_len) {
        const int64_t r0_off = o_bh + static_cast<int64_t>(doc_start + g_row0) * o_stride_s + d_base;
        __nv_bfloat16* dst0 = o_bf16 + r0_off;
        #pragma unroll
        for (int q = 0; q < 32; ++q) {
            const int c = q * 8 + t_in_group * 2;
            const float v0 = acc[4 * q + 0] * inv_l0;
            const float v1 = acc[4 * q + 1] * inv_l0;
            *reinterpret_cast<__nv_bfloat162*>(dst0 + c) = __floats2bfloat162_rn(v0, v1);
            if constexpr (SAVE_O_FP32) {
                *reinterpret_cast<float2*>(o_fp32 + r0_off + c) = make_float2(v0, v1);
            }
        }
        if (c_wg == 0 && t_in_group == 0) {
            const float lse0 = (l0 > 0.0f) ? (m0 + log2f(l0)) : -1e38f;
            lse_out[static_cast<int64_t>(batch_coord) * lse_stride_b
                    + static_cast<int64_t>(q_head) * lse_stride_h
                    + static_cast<int64_t>(doc_start + g_row0)] = lse0;
        }
    }
    if (g_row1 < doc_len) {
        const int64_t r1_off = o_bh + static_cast<int64_t>(doc_start + g_row1) * o_stride_s + d_base;
        __nv_bfloat16* dst1 = o_bf16 + r1_off;
        #pragma unroll
        for (int q = 0; q < 32; ++q) {
            const int c = q * 8 + t_in_group * 2;
            const float v2 = acc[4 * q + 2] * inv_l1;
            const float v3 = acc[4 * q + 3] * inv_l1;
            *reinterpret_cast<__nv_bfloat162*>(dst1 + c) = __floats2bfloat162_rn(v2, v3);
            if constexpr (SAVE_O_FP32) {
                *reinterpret_cast<float2*>(o_fp32 + r1_off + c) = make_float2(v2, v3);
            }
        }
        if (c_wg == 0 && t_in_group == 0) {
            const float lse1 = (l1 > 0.0f) ? (m1 + log2f(l1)) : -1e38f;
            lse_out[static_cast<int64_t>(batch_coord) * lse_stride_b
                    + static_cast<int64_t>(q_head) * lse_stride_h
                    + static_cast<int64_t>(doc_start + g_row1)] = lse1;
        }
    }
}

// ============================================================================
// Backward Preprocess: delta[b, h, s] = sum_d(O[b, s, h, d] * dO[b, s, h, d])
// ============================================================================

template <bool O_FP32>
__global__ void bwd_preprocess_delta_kernel(
    const void* __restrict__ o_ptr,
    const __nv_bfloat16* __restrict__ do_ptr,
    float* __restrict__ delta_out,
    int64_t o_sb, int64_t o_ss, int64_t o_sh,
    int64_t do_sb, int64_t do_ss, int64_t do_sh,
    int64_t del_sb, int64_t del_sh,
    int32_t B, int32_t S, int32_t H_Q
) {
    const int64_t row_id = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int64_t total_rows = static_cast<int64_t>(B) * H_Q * S;
    if (row_id >= total_rows) return;
    const int lane = threadIdx.x & 31;
    const int32_t s = static_cast<int32_t>(row_id % S);
    const int64_t bh = row_id / S;
    const int32_t h = static_cast<int32_t>(bh % H_Q);
    const int32_t b = static_cast<int32_t>(bh / H_Q);

    const int64_t o_off = b * o_sb + s * o_ss + h * o_sh;
    const int64_t do_off = b * do_sb + s * do_ss + h * do_sh;
    const int d0 = lane * 8;
    const int d1 = 256 + lane * 8;

    float sum = 0.0f;
    const uint4 g0 = *reinterpret_cast<const uint4*>(do_ptr + do_off + d0);
    const uint4 g1 = *reinterpret_cast<const uint4*>(do_ptr + do_off + d1);
    const __nv_bfloat162* gp0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
    const __nv_bfloat162* gp1 = reinterpret_cast<const __nv_bfloat162*>(&g1);

    if constexpr (O_FP32) {
        const float* op = reinterpret_cast<const float*>(o_ptr) + o_off;
        const float4 f0a = *reinterpret_cast<const float4*>(op + d0 + 0);
        const float4 f0b = *reinterpret_cast<const float4*>(op + d0 + 4);
        const float4 f1a = *reinterpret_cast<const float4*>(op + d1 + 0);
        const float4 f1b = *reinterpret_cast<const float4*>(op + d1 + 4);
        const float2 a0 = __bfloat1622float2(gp0[0]);
        const float2 a1 = __bfloat1622float2(gp0[1]);
        const float2 a2 = __bfloat1622float2(gp0[2]);
        const float2 a3 = __bfloat1622float2(gp0[3]);
        const float2 b0 = __bfloat1622float2(gp1[0]);
        const float2 b1 = __bfloat1622float2(gp1[1]);
        const float2 b2 = __bfloat1622float2(gp1[2]);
        const float2 b3 = __bfloat1622float2(gp1[3]);
        sum = fmaf(f0a.x, a0.x, sum); sum = fmaf(f0a.y, a0.y, sum);
        sum = fmaf(f0a.z, a1.x, sum); sum = fmaf(f0a.w, a1.y, sum);
        sum = fmaf(f0b.x, a2.x, sum); sum = fmaf(f0b.y, a2.y, sum);
        sum = fmaf(f0b.z, a3.x, sum); sum = fmaf(f0b.w, a3.y, sum);
        sum = fmaf(f1a.x, b0.x, sum); sum = fmaf(f1a.y, b0.y, sum);
        sum = fmaf(f1a.z, b1.x, sum); sum = fmaf(f1a.w, b1.y, sum);
        sum = fmaf(f1b.x, b2.x, sum); sum = fmaf(f1b.y, b2.y, sum);
        sum = fmaf(f1b.z, b3.x, sum); sum = fmaf(f1b.w, b3.y, sum);
    } else {
        const __nv_bfloat16* op = reinterpret_cast<const __nv_bfloat16*>(o_ptr) + o_off;
        const uint4 o0 = *reinterpret_cast<const uint4*>(op + d0);
        const uint4 o1 = *reinterpret_cast<const uint4*>(op + d1);
        const __nv_bfloat162* op0 = reinterpret_cast<const __nv_bfloat162*>(&o0);
        const __nv_bfloat162* op1 = reinterpret_cast<const __nv_bfloat162*>(&o1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 ov0 = __bfloat1622float2(op0[i]);
            float2 gv0 = __bfloat1622float2(gp0[i]);
            float2 ov1 = __bfloat1622float2(op1[i]);
            float2 gv1 = __bfloat1622float2(gp1[i]);
            sum = fmaf(ov0.x, gv0.x, sum);
            sum = fmaf(ov0.y, gv0.y, sum);
            sum = fmaf(ov1.x, gv1.x, sum);
            sum = fmaf(ov1.y, gv1.y, sum);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, off);
    }
    if (lane == 0) {
        delta_out[b * del_sb + h * del_sh + s] = sum;
    }
}

// ============================================================================
// Engine B (Chunked LSE-Recompute Backward) Coalesced CUDA Helper Kernels
// ============================================================================

template <int NUM_WARPS>
__device__ __forceinline__ float block_sum_f32(float v, float* sm) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < NUM_WARPS) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            t += __shfl_xor_sync(0xffffffff, t, off);
        }
        if (lane == 0) sm[0] = t;
    }
    __syncthreads();
    return sm[0];
}

__global__ void bwd_prep_chunked_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ do_ptr,
    const float* __restrict__ lse_ptr,
    __nv_bfloat16* __restrict__ q_sg_out,
    __nv_bfloat16* __restrict__ do_sg_out,
    float* __restrict__ lse_sg_out,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t do_sb, int64_t do_ss, int64_t do_sh,
    int64_t lse_sb, int64_t lse_sh,
    int32_t B, int32_t S, int32_t H_KV, int32_t G
) {
    // 4 warps/block = 4 (b, hkv, s, g) rows; 1 warp moves all 512 BF16 dims (32B/lane).
    const int64_t row_id = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int64_t sg_per_bh = static_cast<int64_t>(S) * G;
    const int64_t total_rows = static_cast<int64_t>(B) * H_KV * sg_per_bh;
    if (row_id >= total_rows) return;

    const int lane = threadIdx.x & 31;
    const int64_t sg_idx = row_id % sg_per_bh;
    const int64_t bh = row_id / sg_per_bh;
    const int32_t b = static_cast<int32_t>(bh / H_KV);
    const int32_t hkv = static_cast<int32_t>(bh % H_KV);
    const int32_t s = static_cast<int32_t>(sg_idx / G);
    const int32_t g = static_cast<int32_t>(sg_idx % G);
    const int32_t h_q = hkv * G + g;

    const int d0 = lane * 8;
    const int d1 = 256 + lane * 8;
    const int64_t dst_off = row_id * 512;

    const int64_t q_off = b * q_sb + h_q * q_sh + s * q_ss;
    *reinterpret_cast<uint4*>(q_sg_out + dst_off + d0) = *reinterpret_cast<const uint4*>(q_ptr + q_off + d0);
    *reinterpret_cast<uint4*>(q_sg_out + dst_off + d1) = *reinterpret_cast<const uint4*>(q_ptr + q_off + d1);

    const int64_t do_off = b * do_sb + s * do_ss + h_q * do_sh;
    *reinterpret_cast<uint4*>(do_sg_out + dst_off + d0) = *reinterpret_cast<const uint4*>(do_ptr + do_off + d0);
    *reinterpret_cast<uint4*>(do_sg_out + dst_off + d1) = *reinterpret_cast<const uint4*>(do_ptr + do_off + d1);

    if (lane == 0) {
        lse_sg_out[row_id] = lse_ptr[b * lse_sb + h_q * lse_sh + s];
    }
}

template <int BLOCK_THREADS, int VEC_ITERS>
__global__ void __launch_bounds__(BLOCK_THREADS)
bwd_recompute_p_ds_1pass_kernel(
    const float* __restrict__ scores_f32,
    __nv_bfloat16* __restrict__ dp_ds_bf16,
    __nv_bfloat16* __restrict__ p_bf16,
    const float* __restrict__ lse_sg,
    int32_t s_total, int32_t s0, int32_t s1, int32_t chunk_rows, int32_t G,
    float scale_log2
) {
    // 1-pass register-resident recompute: computes exact dot = sum_j(P_fp32 * dP_bf16) so
    // BF16 rounding in dP cancels identically on spiky unit-RMS rows (0 extra HBM traffic).
    const int64_t row_id = blockIdx.x;
    const int32_t local_row = static_cast<int32_t>(row_id % chunk_rows);
    const int64_t bh = row_id / chunk_rows;
    const int32_t q_pos = s0 + (local_row / G);
    const int32_t valid_len = min(q_pos + 1, s1);

    const int64_t sg_row = bh * (static_cast<int64_t>(s_total) * G) + static_cast<int64_t>(s0) * G + local_row;
    const float lse = lse_sg[sg_row];

    const int64_t row_base = row_id * s1;
    const float4* s_v = reinterpret_cast<const float4*>(scores_f32 + row_base);
    uint4* dp_v = reinterpret_cast<uint4*>(dp_ds_bf16 + row_base);
    uint4* p_v = reinterpret_cast<uint4*>(p_bf16 + row_base);

    const int32_t n_vec8 = s1 >> 3;
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    __shared__ float sm[NUM_WARPS];

    float p_reg[VEC_ITERS][8];
    float dp_reg[VEC_ITERS][8];
    float local_dot = 0.0f;

    #pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        const int32_t v = threadIdx.x + k * BLOCK_THREADS;
        if (v < n_vec8) {
            const int32_t c0 = v << 3;
            if (c0 >= valid_len) {
                p_v[v] = zero_u4;
                dp_v[v] = zero_u4;
            } else {
                const float4 sa = __ldcs(&s_v[v * 2 + 0]);
                const float4 sb = __ldcs(&s_v[v * 2 + 1]);
                float p0 = fast_exp2f(sa.x * scale_log2 - lse);
                float p1 = fast_exp2f(sa.y * scale_log2 - lse);
                float p2 = fast_exp2f(sa.z * scale_log2 - lse);
                float p3 = fast_exp2f(sa.w * scale_log2 - lse);
                float p4 = fast_exp2f(sb.x * scale_log2 - lse);
                float p5 = fast_exp2f(sb.y * scale_log2 - lse);
                float p6 = fast_exp2f(sb.z * scale_log2 - lse);
                float p7 = fast_exp2f(sb.w * scale_log2 - lse);
                if (c0 + 7 >= valid_len) {
                    if (c0 + 1 >= valid_len) p1 = 0.0f;
                    if (c0 + 2 >= valid_len) p2 = 0.0f;
                    if (c0 + 3 >= valid_len) p3 = 0.0f;
                    if (c0 + 4 >= valid_len) p4 = 0.0f;
                    if (c0 + 5 >= valid_len) p5 = 0.0f;
                    if (c0 + 6 >= valid_len) p6 = 0.0f;
                    if (c0 + 7 >= valid_len) p7 = 0.0f;
                }
                uint4 pv;
                pv.x = pack_bf16x2(p0, p1);
                pv.y = pack_bf16x2(p2, p3);
                pv.z = pack_bf16x2(p4, p5);
                pv.w = pack_bf16x2(p6, p7);
                p_v[v] = pv;

                const uint4 dv = dp_v[v];
                const float2 d01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.x));
                const float2 d23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.y));
                const float2 d45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.z));
                const float2 d67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.w));

                p_reg[k][0] = p0; p_reg[k][1] = p1; p_reg[k][2] = p2; p_reg[k][3] = p3;
                p_reg[k][4] = p4; p_reg[k][5] = p5; p_reg[k][6] = p6; p_reg[k][7] = p7;
                dp_reg[k][0] = d01.x; dp_reg[k][1] = d01.y; dp_reg[k][2] = d23.x; dp_reg[k][3] = d23.y;
                dp_reg[k][4] = d45.x; dp_reg[k][5] = d45.y; dp_reg[k][6] = d67.x; dp_reg[k][7] = d67.y;

                local_dot = fmaf(p0, d01.x, local_dot); local_dot = fmaf(p1, d01.y, local_dot);
                local_dot = fmaf(p2, d23.x, local_dot); local_dot = fmaf(p3, d23.y, local_dot);
                local_dot = fmaf(p4, d45.x, local_dot); local_dot = fmaf(p5, d45.y, local_dot);
                local_dot = fmaf(p6, d67.x, local_dot); local_dot = fmaf(p7, d67.y, local_dot);
            }
        }
    }

    const float dot = block_sum_f32<NUM_WARPS>(local_dot, sm);

    #pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        const int32_t v = threadIdx.x + k * BLOCK_THREADS;
        if (v < n_vec8 && (v << 3) < valid_len) {
            uint4 dsv;
            dsv.x = pack_bf16x2(p_reg[k][0] * (dp_reg[k][0] - dot), p_reg[k][1] * (dp_reg[k][1] - dot));
            dsv.y = pack_bf16x2(p_reg[k][2] * (dp_reg[k][2] - dot), p_reg[k][3] * (dp_reg[k][3] - dot));
            dsv.z = pack_bf16x2(p_reg[k][4] * (dp_reg[k][4] - dot), p_reg[k][5] * (dp_reg[k][5] - dot));
            dsv.w = pack_bf16x2(p_reg[k][6] * (dp_reg[k][6] - dot), p_reg[k][7] * (dp_reg[k][7] - dot));
            dp_v[v] = dsv;
        }
    }
}

__global__ void __launch_bounds__(512)
bwd_recompute_p_ds_2pass_kernel(
    const float* __restrict__ scores_f32,
    __nv_bfloat16* __restrict__ dp_ds_bf16,
    __nv_bfloat16* __restrict__ p_bf16,
    const float* __restrict__ lse_sg,
    int32_t s_total, int32_t s0, int32_t s1, int32_t chunk_rows, int32_t G,
    float scale_log2
) {
    // General 2-pass exact-dot kernel for s1 > 8192 (0 spills, L2-resident pass 2).
    const int64_t row_id = blockIdx.x;
    const int32_t local_row = static_cast<int32_t>(row_id % chunk_rows);
    const int64_t bh = row_id / chunk_rows;
    const int32_t q_pos = s0 + (local_row / G);
    const int32_t valid_len = min(q_pos + 1, s1);

    const int64_t sg_row = bh * (static_cast<int64_t>(s_total) * G) + static_cast<int64_t>(s0) * G + local_row;
    const float lse = lse_sg[sg_row];

    const int64_t row_base = row_id * s1;
    const float4* s_v = reinterpret_cast<const float4*>(scores_f32 + row_base);
    uint4* dp_v = reinterpret_cast<uint4*>(dp_ds_bf16 + row_base);
    uint4* p_v = reinterpret_cast<uint4*>(p_bf16 + row_base);

    const int32_t n_vec8 = s1 >> 3;
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    __shared__ float sm[16];
    float local_dot = 0.0f;

    for (int32_t v = threadIdx.x; v < n_vec8; v += 512) {
        const int32_t c0 = v << 3;
        if (c0 >= valid_len) {
            p_v[v] = zero_u4;
            dp_v[v] = zero_u4;
            continue;
        }
        const float4 sa = __ldcs(&s_v[v * 2 + 0]);
        const float4 sb = __ldcs(&s_v[v * 2 + 1]);
        float p0 = fast_exp2f(sa.x * scale_log2 - lse);
        float p1 = fast_exp2f(sa.y * scale_log2 - lse);
        float p2 = fast_exp2f(sa.z * scale_log2 - lse);
        float p3 = fast_exp2f(sa.w * scale_log2 - lse);
        float p4 = fast_exp2f(sb.x * scale_log2 - lse);
        float p5 = fast_exp2f(sb.y * scale_log2 - lse);
        float p6 = fast_exp2f(sb.z * scale_log2 - lse);
        float p7 = fast_exp2f(sb.w * scale_log2 - lse);
        if (c0 + 7 >= valid_len) {
            if (c0 + 1 >= valid_len) p1 = 0.0f;
            if (c0 + 2 >= valid_len) p2 = 0.0f;
            if (c0 + 3 >= valid_len) p3 = 0.0f;
            if (c0 + 4 >= valid_len) p4 = 0.0f;
            if (c0 + 5 >= valid_len) p5 = 0.0f;
            if (c0 + 6 >= valid_len) p6 = 0.0f;
            if (c0 + 7 >= valid_len) p7 = 0.0f;
        }
        uint4 pv;
        pv.x = pack_bf16x2(p0, p1);
        pv.y = pack_bf16x2(p2, p3);
        pv.z = pack_bf16x2(p4, p5);
        pv.w = pack_bf16x2(p6, p7);
        p_v[v] = pv;

        const uint4 dv = dp_v[v];
        const float2 d01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.x));
        const float2 d23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.y));
        const float2 d45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.z));
        const float2 d67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.w));
        local_dot = fmaf(p0, d01.x, local_dot); local_dot = fmaf(p1, d01.y, local_dot);
        local_dot = fmaf(p2, d23.x, local_dot); local_dot = fmaf(p3, d23.y, local_dot);
        local_dot = fmaf(p4, d45.x, local_dot); local_dot = fmaf(p5, d45.y, local_dot);
        local_dot = fmaf(p6, d67.x, local_dot); local_dot = fmaf(p7, d67.y, local_dot);
    }

    const float dot = block_sum_f32<16>(local_dot, sm);
    const int32_t valid_vec8 = (valid_len + 7) >> 3;

    for (int32_t v = threadIdx.x; v < valid_vec8; v += 512) {
        const uint4 pv = p_v[v];
        const uint4 dv = dp_v[v];
        const float2 p01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv.x));
        const float2 p23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv.y));
        const float2 p45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv.z));
        const float2 p67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv.w));
        const float2 d01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.x));
        const float2 d23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.y));
        const float2 d45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.z));
        const float2 d67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.w));
        uint4 dsv;
        dsv.x = pack_bf16x2(p01.x * (d01.x - dot), p01.y * (d01.y - dot));
        dsv.y = pack_bf16x2(p23.x * (d23.x - dot), p23.y * (d23.y - dot));
        dsv.z = pack_bf16x2(p45.x * (d45.x - dot), p45.y * (d45.y - dot));
        dsv.w = pack_bf16x2(p67.x * (d67.x - dot), p67.y * (d67.y - dot));
        dp_v[v] = dsv;
    }
}

__global__ void __launch_bounds__(256)
bwd_recompute_p_only_kernel(
    const float* __restrict__ scores_f32,
    __nv_bfloat16* __restrict__ p_bf16,
    const float* __restrict__ lse_sg,
    int32_t s_total, int32_t s0, int32_t s1, int32_t chunk_rows, int32_t G,
    float scale_log2
) {
    const int64_t row_id = blockIdx.x;
    const int32_t local_row = static_cast<int32_t>(row_id % chunk_rows);
    const int64_t bh = row_id / chunk_rows;
    const int32_t q_pos = s0 + (local_row / G);
    const int32_t valid_len = min(q_pos + 1, s1);

    const int64_t sg_row = bh * (static_cast<int64_t>(s_total) * G) + static_cast<int64_t>(s0) * G + local_row;
    const float lse = lse_sg[sg_row];

    const int64_t row_base = row_id * s1;
    const float4* s_v = reinterpret_cast<const float4*>(scores_f32 + row_base);
    uint4* p_v = reinterpret_cast<uint4*>(p_bf16 + row_base);
    const int32_t n_vec8 = s1 >> 3;
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

    for (int32_t v = threadIdx.x; v < n_vec8; v += 256) {
        const int32_t c0 = v << 3;
        if (c0 >= valid_len) {
            p_v[v] = zero_u4;
            continue;
        }
        const float4 sa = __ldcs(&s_v[v * 2 + 0]);
        const float4 sb = __ldcs(&s_v[v * 2 + 1]);
        float p0 = fast_exp2f(sa.x * scale_log2 - lse);
        float p1 = fast_exp2f(sa.y * scale_log2 - lse);
        float p2 = fast_exp2f(sa.z * scale_log2 - lse);
        float p3 = fast_exp2f(sa.w * scale_log2 - lse);
        float p4 = fast_exp2f(sb.x * scale_log2 - lse);
        float p5 = fast_exp2f(sb.y * scale_log2 - lse);
        float p6 = fast_exp2f(sb.z * scale_log2 - lse);
        float p7 = fast_exp2f(sb.w * scale_log2 - lse);
        if (c0 + 7 >= valid_len) {
            if (c0 + 1 >= valid_len) p1 = 0.0f;
            if (c0 + 2 >= valid_len) p2 = 0.0f;
            if (c0 + 3 >= valid_len) p3 = 0.0f;
            if (c0 + 4 >= valid_len) p4 = 0.0f;
            if (c0 + 5 >= valid_len) p5 = 0.0f;
            if (c0 + 6 >= valid_len) p6 = 0.0f;
            if (c0 + 7 >= valid_len) p7 = 0.0f;
        }
        uint4 pv;
        pv.x = pack_bf16x2(p0, p1);
        pv.y = pack_bf16x2(p2, p3);
        pv.z = pack_bf16x2(p4, p5);
        pv.w = pack_bf16x2(p6, p7);
        p_v[v] = pv;
    }
}

template <bool APPLY_SCALE>
__global__ void bwd_transpose_dq_to_bhsd_kernel(
    const __nv_bfloat16* __restrict__ dq_sg,
    __nv_bfloat16* __restrict__ dq_out,
    int64_t out_sb, int64_t out_sh, int64_t out_ss,
    int32_t B, int32_t S, int32_t H_KV, int32_t G, float sm_scale
) {
    const int64_t row_id = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int64_t sg_per_bh = static_cast<int64_t>(S) * G;
    const int64_t total_rows = static_cast<int64_t>(B) * H_KV * sg_per_bh;
    if (row_id >= total_rows) return;

    const int lane = threadIdx.x & 31;
    const int64_t sg_idx = row_id % sg_per_bh;
    const int64_t bh = row_id / sg_per_bh;
    const int32_t b = static_cast<int32_t>(bh / H_KV);
    const int32_t hkv = static_cast<int32_t>(bh % H_KV);
    const int32_t s = static_cast<int32_t>(sg_idx / G);
    const int32_t g = static_cast<int32_t>(sg_idx % G);
    const int32_t h_q = hkv * G + g;

    const int d0 = lane * 8;
    const int d1 = 256 + lane * 8;
    const int64_t src_off = row_id * 512;
    const int64_t dst_off = b * out_sb + h_q * out_sh + s * out_ss;

    uint4 v0 = *reinterpret_cast<const uint4*>(dq_sg + src_off + d0);
    uint4 v1 = *reinterpret_cast<const uint4*>(dq_sg + src_off + d1);
    if constexpr (APPLY_SCALE) {
        __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&v0);
        __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&v1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 a = __bfloat1622float2(p0[i]);
            float2 c = __bfloat1622float2(p1[i]);
            p0[i] = __floats2bfloat162_rn(a.x * sm_scale, a.y * sm_scale);
            p1[i] = __floats2bfloat162_rn(c.x * sm_scale, c.y * sm_scale);
        }
    }
    *reinterpret_cast<uint4*>(dq_out + dst_off + d0) = v0;
    *reinterpret_cast<uint4*>(dq_out + dst_off + d1) = v1;
}

// ============================================================================
// Engine A (0-Scratch 1-CTA SM90a B2): Fused dK + dV with dK-before-dV Overlap
// 1P + 2C WGs (384 threads), Bm = 64, Bn = 32, Split-GQA, L2-local flipped grid
// ============================================================================

struct alignas(1024) BwdDkDvSmem {
    __nv_bfloat16 q[64 * 512];        // 64 KB (reused as 32x512 FP32 dK epilogue)
    __nv_bfloat16 d_o[64 * 512];      // 64 KB (reused as 32x512 FP32 dV epilogue)
    __nv_bfloat16 k[32 * 512];        // 32 KB: 8 strips of [32, 64]
    __nv_bfloat16 v[32 * 512];        // 32 KB: 8 strips of [32, 64]
    float exch[2][64 * 32];           // 16 KB: WG0->[0], WG1->[1]
    __nv_bfloat16 p_sw128[32 * 64];   //  4 KB: SWIZZLE_128B K-major [N=32, K=64]
    __nv_bfloat16 ds_sw128[32 * 64];  //  4 KB: SWIZZLE_128B K-major [N=32, K=64]
    float lse_tile[64];
    float delta_tile[64];
    uint64_t mbar_kv;
    uint64_t mbar_q;
    uint64_t mbar_do;
    uint64_t mbar_consumed_q;
    uint64_t mbar_consumed_do;
};

template <bool DIRECT_BF16_OUT>
__global__ void __launch_bounds__(384, 1)
bwd_dkdv_d512_sm90a_kernel(
    const __grid_constant__ CUtensorMap tma_q,
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __grid_constant__ CUtensorMap tma_do,
    const float* __restrict__ lse_ptr,
    const float* __restrict__ delta_ptr,
    void* __restrict__ dk_out,
    void* __restrict__ dv_out,
    const int32_t* __restrict__ cu_seqlens,
    int64_t lse_stride_b, int64_t lse_stride_h,
    int64_t dkv_stride_b, int64_t dkv_stride_s, int64_t dkv_stride_h,
    int32_t seq_len, int32_t gqa_group, int32_t g_sub, int32_t g_split,
    float sm_scale, float qk_scale_log2
) {
    extern __shared__ __align__(1024) char smem_raw[];
    BwdDkDvSmem& smem = *reinterpret_cast<BwdDkDvSmem*>(smem_raw);

    const int tid = threadIdx.x;
    const int wg_id = tid >> 7;
    const int lane_in_wg = tid & 127;

    // Flipped L2-local grid: adjacent CTAs share Q/dO streams across kv_blocks.
    const int kv_block = blockIdx.x;
    const int h_slot = blockIdx.y;
    const int kv_head = h_slot / g_split;
    const int grp_idx = h_slot % g_split;
    const int doc_idx = blockIdx.z;

    int32_t doc_start = 0;
    int32_t doc_len = seq_len;
    int32_t batch_coord = doc_idx;
    if (cu_seqlens != nullptr) {
        doc_start = cu_seqlens[doc_idx];
        doc_len = cu_seqlens[doc_idx + 1] - doc_start;
        batch_coord = 0;
    }

    const int32_t kv_start = kv_block * 32;
    if (kv_start >= doc_len) return;

    const int32_t q_block_start = kv_start / 64;
    const int32_t q_block_end = (doc_len + 63) / 64;
    const int32_t n_qb = q_block_end - q_block_start;
    const int32_t q_head_base = kv_head * gqa_group + grp_idx * g_sub;

    if (tid == 0) {
        mbarrier_init(&smem.mbar_kv, 1);
        mbarrier_init(&smem.mbar_q, 1);
        mbarrier_init(&smem.mbar_do, 1);
        mbarrier_init(&smem.mbar_consumed_q, 8);
        mbarrier_init(&smem.mbar_consumed_do, 8);
        fence_mbarrier_init();
    }
    __syncthreads();

    if (wg_id == 0) {
        warpgroup_reg_dealloc<40>();
        if (lane_in_wg == 0) {
            const uint64_t hint_last = l2_policy_evict_last();

            mbarrier_arrive_expect_tx(&smem.mbar_kv, 2u * 32u * 512u * 2u);
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                tma_load_4d(smem.k + s * 32 * 64, &tma_k, &smem.mbar_kv,
                            s * 64, doc_start + kv_start, kv_head, batch_coord, hint_last);
                tma_load_4d(smem.v + s * 32 * 64, &tma_v, &smem.mbar_kv,
                            s * 64, doc_start + kv_start, kv_head, batch_coord, hint_last);
            }

            uint32_t cons_q_phase = 0u;
            uint32_t cons_do_phase = 0u;
            bool first_iter = true;
            for (int g = 0; g < g_sub; ++g) {
                const int32_t q_head = q_head_base + g;
                for (int step = 0; step < n_qb; ++step) {
                    const int32_t qb = q_block_start + step;
                    const int32_t q_pos = doc_start + qb * 64;
                    if (first_iter) {
                        mbarrier_arrive_expect_tx(&smem.mbar_q, 64u * 512u * 2u);
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) {
                            tma_load_4d(smem.q + s * 64 * 64, &tma_q, &smem.mbar_q,
                                        s * 64, q_pos, q_head, batch_coord, hint_last);
                        }
                        mbarrier_arrive_expect_tx(&smem.mbar_do, 64u * 512u * 2u);
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) {
                            tma_load_4d(smem.d_o + s * 64 * 64, &tma_do, &smem.mbar_do,
                                        s * 64, q_pos, q_head, batch_coord, hint_last);
                        }
                        first_iter = false;
                    } else {
                        // Consumer runs dK BEFORE dV: releases Q first (overlaps Q[next] with dV),
                        // then releases dO (overlaps dO[next] with S[next])!
                        mbarrier_wait(&smem.mbar_consumed_q, cons_q_phase);
                        cons_q_phase ^= 1u;
                        mbarrier_arrive_expect_tx(&smem.mbar_q, 64u * 512u * 2u);
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) {
                            tma_load_4d(smem.q + s * 64 * 64, &tma_q, &smem.mbar_q,
                                        s * 64, q_pos, q_head, batch_coord, hint_last);
                        }
                        mbarrier_wait(&smem.mbar_consumed_do, cons_do_phase);
                        cons_do_phase ^= 1u;
                        mbarrier_arrive_expect_tx(&smem.mbar_do, 64u * 512u * 2u);
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) {
                            tma_load_4d(smem.d_o + s * 64 * 64, &tma_do, &smem.mbar_do,
                                        s * 64, q_pos, q_head, batch_coord, hint_last);
                        }
                    }
                }
            }
        }
        return;
    }

    warpgroup_reg_alloc<232>();

    const int c_wg = __shfl_sync(0xffffffff, wg_id - 1, 0);
    const int warp_id = lane_in_wg >> 5;
    const int lane_id = lane_in_wg & 31;
    const int group_id = lane_id >> 2;
    const int t_in_group = lane_id & 3;
    const int row0 = warp_id * 16 + group_id;
    const int row1 = row0 + 8;
    const int g_sw = group_id & 3;

    const uint32_t q_half_smem = smem_u32(smem.q) + static_cast<uint32_t>(c_wg) * (4u * 64u * 64u * 2u);
    const uint32_t do_half_smem = smem_u32(smem.d_o) + static_cast<uint32_t>(c_wg) * (4u * 64u * 64u * 2u);
    const uint32_t k_half_smem = smem_u32(smem.k) + static_cast<uint32_t>(c_wg) * (4u * 32u * 64u * 2u);
    const uint32_t v_half_smem = smem_u32(smem.v) + static_cast<uint32_t>(c_wg) * (4u * 32u * 64u * 2u);
    const uint32_t p_smem = smem_u32(smem.p_sw128);
    const uint32_t ds_smem = smem_u32(smem.ds_sw128);

    const uint64_t desc_q_base = make_wgmma_desc(q_half_smem, 16u, 1024u, kSwizzle128B);
    const uint64_t desc_do_base = make_wgmma_desc(do_half_smem, 16u, 1024u, kSwizzle128B);
    const uint64_t desc_k_base = make_wgmma_desc(k_half_smem, 16u, 1024u, kSwizzle128B);
    const uint64_t desc_v_base = make_wgmma_desc(v_half_smem, 16u, 1024u, kSwizzle128B);
    const uint64_t desc_p_base = make_wgmma_desc(p_smem, 16u, 1024u, kSwizzle128B);
    const uint64_t desc_ds_base = make_wgmma_desc(ds_smem, 16u, 1024u, kSwizzle128B);

    float* my_e = smem.exch[c_wg];
    float* peer_e = smem.exch[c_wg ^ 1];

    float dk_t[4][16];
    float dv_t[4][16];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            dk_t[s][i] = 0.0f;
            dv_t[s][i] = 0.0f;
        }
    }

    mbarrier_wait(&smem.mbar_kv, 0u);

    uint32_t q_phase = 0u;
    uint32_t do_phase = 0u;

    for (int g = 0; g < g_sub; ++g) {
        const int32_t q_head = q_head_base + g;
        const int64_t lse_bh = static_cast<int64_t>(batch_coord) * lse_stride_b
                             + static_cast<int64_t>(q_head) * lse_stride_h;

        for (int step = 0; step < n_qb; ++step) {
            const int32_t qb = q_block_start + step;
            const int32_t q_start = qb * 64;
            const bool is_diag = (q_start < kv_start + 32) || (q_start + 64 > doc_len) || (kv_start + 32 > doc_len);

            if (c_wg == 0 && lane_in_wg < 64) {
                const int32_t gr = q_start + lane_in_wg;
                if (gr < doc_len) {
                    const int64_t idx = lse_bh + static_cast<int64_t>(doc_start + gr);
                    smem.lse_tile[lane_in_wg] = lse_ptr[idx];
                    smem.delta_tile[lane_in_wg] = delta_ptr[idx];
                } else {
                    smem.lse_tile[lane_in_wg] = 1e38f;
                    smem.delta_tile[lane_in_wg] = 0.0f;
                }
            }

            mbarrier_wait(&smem.mbar_q, q_phase);
            q_phase ^= 1u;

            // GEMM 1: S = Q[64, 512] @ K[32, 512]^T (overlaps with dO[step] TMA load!)
            float s_reg[16];
            wgmma_fence();
            #pragma unroll
            for (int strip = 0; strip < 4; ++strip) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint64_t q_off = static_cast<uint64_t>(strip * 512 + ks * 2);
                    const uint64_t k_off = static_cast<uint64_t>(strip * 256 + ks * 2);
                    if (strip == 0 && ks == 0) {
                        wgmma_m64n32k16_ss<0, 0, 0>(s_reg, desc_q_base + q_off, desc_k_base + k_off);
                    } else {
                        wgmma_m64n32k16_ss<1, 0, 0>(s_reg, desc_q_base + q_off, desc_k_base + k_off);
                    }
                }
            }
            wgmma_commit();

            mbarrier_wait(&smem.mbar_do, do_phase);
            do_phase ^= 1u;

            // GEMM 2: dP = dO[64, 512] @ V[32, 512]^T (back-to-back with GEMM 1)
            float dp_reg[16];
            wgmma_fence();
            #pragma unroll
            for (int strip = 0; strip < 4; ++strip) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint64_t do_off = static_cast<uint64_t>(strip * 512 + ks * 2);
                    const uint64_t v_off = static_cast<uint64_t>(strip * 256 + ks * 2);
                    if (strip == 0 && ks == 0) {
                        wgmma_m64n32k16_ss<0, 0, 0>(dp_reg, desc_do_base + do_off, desc_v_base + v_off);
                    } else {
                        wgmma_m64n32k16_ss<1, 0, 0>(dp_reg, desc_do_base + do_off, desc_v_base + v_off);
                    }
                }
            }
            wgmma_commit();

            // Wait ONLY for S while dP executes on Tensor Cores.
            wgmma_wait<1>();

            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int sw_c = ((q ^ g_sw) * 8) + t_in_group * 2;
                *reinterpret_cast<float2*>(&my_e[row0 * 32 + sw_c]) = make_float2(s_reg[4 * q + 0], s_reg[4 * q + 1]);
                *reinterpret_cast<float2*>(&my_e[row1 * 32 + sw_c]) = make_float2(s_reg[4 * q + 2], s_reg[4 * q + 3]);
            }
            bar_sync_consumers(1, 256);

            const float lse0 = smem.lse_tile[row0];
            const float lse1 = smem.lse_tile[row1];
            const int32_t g_row0 = q_start + row0;
            const int32_t g_row1 = q_start + row1;

            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int c = q * 8 + t_in_group * 2;
                const int sw_c = ((q ^ g_sw) * 8) + t_in_group * 2;
                float2 p0 = *reinterpret_cast<const float2*>(&peer_e[row0 * 32 + sw_c]);
                float2 p1 = *reinterpret_cast<const float2*>(&peer_e[row1 * 32 + sw_c]);
                float v0 = fast_exp2f((s_reg[4 * q + 0] + p0.x) * qk_scale_log2 - lse0);
                float v1 = fast_exp2f((s_reg[4 * q + 1] + p0.y) * qk_scale_log2 - lse0);
                float v2 = fast_exp2f((s_reg[4 * q + 2] + p1.x) * qk_scale_log2 - lse1);
                float v3 = fast_exp2f((s_reg[4 * q + 3] + p1.y) * qk_scale_log2 - lse1);
                if (is_diag) {
                    const int32_t gc0 = kv_start + c;
                    const int32_t gc1 = gc0 + 1;
                    if (g_row0 >= doc_len || gc0 >= doc_len || gc0 > g_row0) v0 = 0.0f;
                    if (g_row0 >= doc_len || gc1 >= doc_len || gc1 > g_row0) v1 = 0.0f;
                    if (g_row1 >= doc_len || gc0 >= doc_len || gc0 > g_row1) v2 = 0.0f;
                    if (g_row1 >= doc_len || gc1 >= doc_len || gc1 > g_row1) v3 = 0.0f;
                }
                s_reg[4 * q + 0] = v0;
                s_reg[4 * q + 1] = v1;
                s_reg[4 * q + 2] = v2;
                s_reg[4 * q + 3] = v3;
                if (c_wg == 0) {
                    smem.p_sw128[sw128_k64_idx(c + 0, row0)] = __float2bfloat16_rn(v0);
                    smem.p_sw128[sw128_k64_idx(c + 1, row0)] = __float2bfloat16_rn(v1);
                } else {
                    smem.p_sw128[sw128_k64_idx(c + 0, row1)] = __float2bfloat16_rn(v2);
                    smem.p_sw128[sw128_k64_idx(c + 1, row1)] = __float2bfloat16_rn(v3);
                }
            }
            bar_sync_consumers(1, 256);

            // Wait for dP, exchange dP, compute dS, write ds_sw128.
            wgmma_wait<0>();

            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int sw_c = ((q ^ g_sw) * 8) + t_in_group * 2;
                *reinterpret_cast<float2*>(&my_e[row0 * 32 + sw_c]) = make_float2(dp_reg[4 * q + 0], dp_reg[4 * q + 1]);
                *reinterpret_cast<float2*>(&my_e[row1 * 32 + sw_c]) = make_float2(dp_reg[4 * q + 2], dp_reg[4 * q + 3]);
            }
            bar_sync_consumers(1, 256);

            const float del0 = smem.delta_tile[row0];
            const float del1 = smem.delta_tile[row1];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int c = q * 8 + t_in_group * 2;
                const int sw_c = ((q ^ g_sw) * 8) + t_in_group * 2;
                float2 p0 = *reinterpret_cast<const float2*>(&peer_e[row0 * 32 + sw_c]);
                float2 p1 = *reinterpret_cast<const float2*>(&peer_e[row1 * 32 + sw_c]);
                float ds0 = s_reg[4 * q + 0] * ((dp_reg[4 * q + 0] + p0.x) - del0);
                float ds1 = s_reg[4 * q + 1] * ((dp_reg[4 * q + 1] + p0.y) - del0);
                float ds2 = s_reg[4 * q + 2] * ((dp_reg[4 * q + 2] + p1.x) - del1);
                float ds3 = s_reg[4 * q + 3] * ((dp_reg[4 * q + 3] + p1.y) - del1);
                if (c_wg == 0) {
                    smem.ds_sw128[sw128_k64_idx(c + 0, row0)] = __float2bfloat16_rn(ds0);
                    smem.ds_sw128[sw128_k64_idx(c + 1, row0)] = __float2bfloat16_rn(ds1);
                } else {
                    smem.ds_sw128[sw128_k64_idx(c + 0, row1)] = __float2bfloat16_rn(ds2);
                    smem.ds_sw128[sw128_k64_idx(c + 1, row1)] = __float2bfloat16_rn(ds3);
                }
            }
            bar_sync_consumers(1, 256);

            // GEMM 3 (dK) FIRST, GEMM 4 (dV) SECOND back-to-back:
            // wait<1> releases Q early so Producer loads Q[next] during GEMM 4 (dV)!
            wgmma_fence();
            #pragma unroll
            for (int strip = 0; strip < 4; ++strip) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint64_t qt_off = static_cast<uint64_t>(strip * 512 + ks * 128);
                    const uint64_t ds_off = static_cast<uint64_t>(ks * 2);
                    wgmma_m64n32k16_ss<1, 1, 0>(dk_t[strip], desc_q_base + qt_off, desc_ds_base + ds_off);
                }
            }
            wgmma_commit();

            wgmma_fence();
            #pragma unroll
            for (int strip = 0; strip < 4; ++strip) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint64_t dot_off = static_cast<uint64_t>(strip * 512 + ks * 128);
                    const uint64_t p_off = static_cast<uint64_t>(ks * 2);
                    wgmma_m64n32k16_ss<1, 1, 0>(dv_t[strip], desc_do_base + dot_off, desc_p_base + p_off);
                }
            }
            wgmma_commit();

            // Release Q as soon as GEMM 3 (dK) finishes while GEMM 4 (dV) is still running.
            wgmma_wait<1>();
            if (lane_id == 0) {
                mbarrier_arrive(&smem.mbar_consumed_q);
            }

            // Release dO as soon as GEMM 4 (dV) finishes; overlaps dO[next] with S[next].
            wgmma_wait<0>();
            if (lane_id == 0) {
                mbarrier_arrive(&smem.mbar_consumed_do);
            }
        }
    }

    bar_sync_consumers(1, 256);
    float* sk_epi = reinterpret_cast<float*>(smem.q);
    float* sv_epi = reinterpret_cast<float*>(smem.d_o);
    const int d_base = c_wg * 256;

    #pragma unroll
    for (int strip = 0; strip < 4; ++strip) {
        const int d0 = d_base + strip * 64 + row0;
        const int d1 = d_base + strip * 64 + row1;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int n0 = q * 8 + t_in_group * 2;
            const int n1 = n0 + 1;
            sk_epi[n0 * 512 + d0] = dk_t[strip][4 * q + 0];
            sk_epi[n1 * 512 + d0] = dk_t[strip][4 * q + 1];
            sk_epi[n0 * 512 + d1] = dk_t[strip][4 * q + 2];
            sk_epi[n1 * 512 + d1] = dk_t[strip][4 * q + 3];

            sv_epi[n0 * 512 + d0] = dv_t[strip][4 * q + 0];
            sv_epi[n1 * 512 + d0] = dv_t[strip][4 * q + 1];
            sv_epi[n0 * 512 + d1] = dv_t[strip][4 * q + 2];
            sv_epi[n1 * 512 + d1] = dv_t[strip][4 * q + 3];
        }
    }
    bar_sync_consumers(1, 256);

    const int c_tid = c_wg * 128 + lane_in_wg;
    const int out_h = DIRECT_BF16_OUT ? kv_head : h_slot;
    const int64_t bh_off = static_cast<int64_t>(batch_coord) * dkv_stride_b
                         + static_cast<int64_t>(out_h) * dkv_stride_h;
    const int col_vec = (c_tid & 63) * 8;
    const int row_base = c_tid >> 6;

    for (int r = row_base; r < 32; r += 4) {
        const int32_t g_kv = kv_start + r;
        if (g_kv >= doc_len) continue;
        const int64_t row_off = bh_off + static_cast<int64_t>(doc_start + g_kv) * dkv_stride_s + col_vec;
        const float* pk = &sk_epi[r * 512 + col_vec];
        const float* pv = &sv_epi[r * 512 + col_vec];
        if constexpr (DIRECT_BF16_OUT) {
            if (dk_out != nullptr) {
                __nv_bfloat16* dk_b = reinterpret_cast<__nv_bfloat16*>(dk_out) + row_off;
                #pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    *reinterpret_cast<__nv_bfloat162*>(dk_b + j) = __floats2bfloat162_rn(
                        pk[j] * sm_scale, pk[j + 1] * sm_scale);
                }
            }
            if (dv_out != nullptr) {
                __nv_bfloat16* dv_b = reinterpret_cast<__nv_bfloat16*>(dv_out) + row_off;
                #pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    *reinterpret_cast<__nv_bfloat162*>(dv_b + j) = __floats2bfloat162_rn(pv[j], pv[j + 1]);
                }
            }
        } else {
            if (dk_out != nullptr) {
                float* dk_f = reinterpret_cast<float*>(dk_out) + row_off;
                *reinterpret_cast<float4*>(dk_f + 0) = *reinterpret_cast<const float4*>(pk + 0);
                *reinterpret_cast<float4*>(dk_f + 4) = *reinterpret_cast<const float4*>(pk + 4);
            }
            if (dv_out != nullptr) {
                float* dv_f = reinterpret_cast<float*>(dv_out) + row_off;
                *reinterpret_cast<float4*>(dv_f + 0) = *reinterpret_cast<const float4*>(pv + 0);
                *reinterpret_cast<float4*>(dv_f + 4) = *reinterpret_cast<const float4*>(pv + 4);
            }
        }
    }
}

// ============================================================================
// Engine A (0-Scratch 1-CTA SM90a B2): Deterministic Atomic-Free dQ
// 1P + 2C WGs (384 threads), Br = 64, Bc = 32, warp-uniform UR descriptors
// ============================================================================

struct alignas(1024) BwdDqSmem {
    __nv_bfloat16 q[64 * 512];
    __nv_bfloat16 d_o[64 * 512];
    __nv_bfloat16 k[32 * 512];
    __nv_bfloat16 v[32 * 512];
    float exch[2][64 * 32];
    float lse_tile[64];
    float delta_tile[64];
    uint64_t mbar_qdo;
    uint64_t mbar_v;
    uint64_t mbar_k;
    uint64_t mbar_consumed_v;
    uint64_t mbar_consumed_k;
};

__global__ void __launch_bounds__(384, 1)
bwd_dq_d512_sm90a_kernel(
    const __grid_constant__ CUtensorMap tma_q,
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __grid_constant__ CUtensorMap tma_do,
    const float* __restrict__ lse_ptr,
    const float* __restrict__ delta_ptr,
    __nv_bfloat16* __restrict__ dq_out,
    const int32_t* __restrict__ cu_seqlens,
    int64_t lse_stride_b, int64_t lse_stride_h,
    int64_t dq_stride_b, int64_t dq_stride_s, int64_t dq_stride_h,
    int32_t seq_len, int32_t num_q_blocks, int32_t h_kv, int32_t gqa_group,
    float sm_scale, float qk_scale_log2
) {
    extern __shared__ __align__(1024) char smem_raw[];
    BwdDqSmem& smem = *reinterpret_cast<BwdDqSmem*>(smem_raw);

    const int tid = threadIdx.x;
    const int wg_id = tid >> 7;
    const int lane_in_wg = tid & 127;

    const int g_idx = blockIdx.x;
    const int q_block = num_q_blocks - 1 - static_cast<int>(blockIdx.y);
    const int bz = blockIdx.z;
    const int doc_idx = bz / h_kv;
    const int kv_head = bz % h_kv;
    const int q_head = kv_head * gqa_group + g_idx;

    int32_t doc_start = 0;
    int32_t doc_len = seq_len;
    int32_t batch_coord = doc_idx;
    if (cu_seqlens != nullptr) {
        doc_start = cu_seqlens[doc_idx];
        doc_len = cu_seqlens[doc_idx + 1] - doc_start;
        batch_coord = 0;
    }

    const int32_t q_start = q_block * 64;
    if (q_start >= doc_len) return;
    const int32_t q_end = min(q_start + 64, doc_len);
    const int32_t num_kv_blocks = (q_end + 31) / 32;

    if (tid == 0) {
        mbarrier_init(&smem.mbar_qdo, 1);
        mbarrier_init(&smem.mbar_v, 1);
        mbarrier_init(&smem.mbar_k, 1);
        mbarrier_init(&smem.mbar_consumed_v, 8);
        mbarrier_init(&smem.mbar_consumed_k, 8);
        fence_mbarrier_init();
    }
    if (tid < 64) {
        const int32_t gr = q_start + tid;
        if (gr < doc_len) {
            const int64_t idx = static_cast<int64_t>(batch_coord) * lse_stride_b
                              + static_cast<int64_t>(q_head) * lse_stride_h
                              + static_cast<int64_t>(doc_start + gr);
            smem.lse_tile[tid] = lse_ptr[idx];
            smem.delta_tile[tid] = delta_ptr[idx];
        } else {
            smem.lse_tile[tid] = 1e38f;
            smem.delta_tile[tid] = 0.0f;
        }
    }
    __syncthreads();

    if (wg_id == 0) {
        warpgroup_reg_dealloc<40>();
        if (lane_in_wg == 0) {
            const uint64_t hint_first = l2_policy_evict_first();
            const uint64_t hint_last = l2_policy_evict_last();

            mbarrier_arrive_expect_tx(&smem.mbar_qdo, 2u * 64u * 512u * 2u);
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                tma_load_4d(smem.q + s * 64 * 64, &tma_q, &smem.mbar_qdo,
                            s * 64, doc_start + q_start, q_head, batch_coord, hint_first);
                tma_load_4d(smem.d_o + s * 64 * 64, &tma_do, &smem.mbar_qdo,
                            s * 64, doc_start + q_start, q_head, batch_coord, hint_first);
            }

            uint32_t cons_v_phase = 0u;
            uint32_t cons_k_phase = 0u;
            for (int kb = 0; kb < num_kv_blocks; ++kb) {
                const int32_t kv_pos = doc_start + kb * 32;
                if (kb > 0) {
                    mbarrier_wait(&smem.mbar_consumed_v, cons_v_phase);
                    cons_v_phase ^= 1u;
                }
                mbarrier_arrive_expect_tx(&smem.mbar_v, 32u * 512u * 2u);
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    tma_load_4d(smem.v + s * 32 * 64, &tma_v, &smem.mbar_v,
                                s * 64, kv_pos, kv_head, batch_coord, hint_last);
                }

                if (kb > 0) {
                    mbarrier_wait(&smem.mbar_consumed_k, cons_k_phase);
                    cons_k_phase ^= 1u;
                }
                mbarrier_arrive_expect_tx(&smem.mbar_k, 32u * 512u * 2u);
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    tma_load_4d(smem.k + s * 32 * 64, &tma_k, &smem.mbar_k,
                                s * 64, kv_pos, kv_head, batch_coord, hint_last);
                }
            }
        }
        return;
    }

    warpgroup_reg_alloc<232>();

    const int c_wg = __shfl_sync(0xffffffff, wg_id - 1, 0);
    const int warp_id = lane_in_wg >> 5;
    const int lane_id = lane_in_wg & 31;
    const int group_id = lane_id >> 2;
    const int t_in_group = lane_id & 3;
    const int row0 = warp_id * 16 + group_id;
    const int row1 = row0 + 8;
    const int g_sw = group_id & 3;

    const uint32_t q_half_smem = smem_u32(smem.q) + static_cast<uint32_t>(c_wg) * (4u * 64u * 64u * 2u);
    const uint32_t do_half_smem = smem_u32(smem.d_o) + static_cast<uint32_t>(c_wg) * (4u * 64u * 64u * 2u);
    const uint32_t k_half_smem = smem_u32(smem.k) + static_cast<uint32_t>(c_wg) * (4u * 32u * 64u * 2u);
    const uint32_t v_half_smem = smem_u32(smem.v) + static_cast<uint32_t>(c_wg) * (4u * 32u * 64u * 2u);
    static constexpr uint32_t kKVStripBytes = 32u * 64u * 2u;

    const uint64_t desc_q_base = make_wgmma_desc(q_half_smem, 16u, 1024u, kSwizzle128B);
    const uint64_t desc_do_base = make_wgmma_desc(do_half_smem, 16u, 1024u, kSwizzle128B);
    const uint64_t desc_k_base = make_wgmma_desc(k_half_smem, 16u, 1024u, kSwizzle128B);
    const uint64_t desc_v_base = make_wgmma_desc(v_half_smem, 16u, 1024u, kSwizzle128B);
    const uint64_t desc_kt_base = make_wgmma_desc(k_half_smem, kKVStripBytes, 1024u, kSwizzle128B);

    float* my_e = smem.exch[c_wg];
    float* peer_e = smem.exch[c_wg ^ 1];

    float dq_acc[128];
    #pragma unroll
    for (int i = 0; i < 128; ++i) dq_acc[i] = 0.0f;

    const float lse0 = smem.lse_tile[row0];
    const float lse1 = smem.lse_tile[row1];
    const float del0 = smem.delta_tile[row0];
    const float del1 = smem.delta_tile[row1];
    const int32_t g_row0 = q_start + row0;
    const int32_t g_row1 = q_start + row1;

    mbarrier_wait(&smem.mbar_qdo, 0u);
    uint32_t v_phase = 0u;
    uint32_t k_phase = 0u;

    for (int kb = 0; kb < num_kv_blocks; ++kb) {
        const int32_t kv_start = kb * 32;
        const bool is_diag = (kv_start + 32 > q_start);

        mbarrier_wait(&smem.mbar_v, v_phase);
        v_phase ^= 1u;

        // GEMM 1: dP = dO[64, 512] @ V[32, 512]^T
        float dp_reg[16];
        wgmma_fence();
        #pragma unroll
        for (int strip = 0; strip < 4; ++strip) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint64_t do_off = static_cast<uint64_t>(strip * 512 + ks * 2);
                const uint64_t v_off = static_cast<uint64_t>(strip * 256 + ks * 2);
                if (strip == 0 && ks == 0) {
                    wgmma_m64n32k16_ss<0, 0, 0>(dp_reg, desc_do_base + do_off, desc_v_base + v_off);
                } else {
                    wgmma_m64n32k16_ss<1, 0, 0>(dp_reg, desc_do_base + do_off, desc_v_base + v_off);
                }
            }
        }
        wgmma_commit();

        mbarrier_wait(&smem.mbar_k, k_phase);
        k_phase ^= 1u;

        // GEMM 2: S = Q[64, 512] @ K[32, 512]^T
        float s_reg[16];
        wgmma_fence();
        #pragma unroll
        for (int strip = 0; strip < 4; ++strip) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint64_t q_off = static_cast<uint64_t>(strip * 512 + ks * 2);
                const uint64_t k_off = static_cast<uint64_t>(strip * 256 + ks * 2);
                if (strip == 0 && ks == 0) {
                    wgmma_m64n32k16_ss<0, 0, 0>(s_reg, desc_q_base + q_off, desc_k_base + k_off);
                } else {
                    wgmma_m64n32k16_ss<1, 0, 0>(s_reg, desc_q_base + q_off, desc_k_base + k_off);
                }
            }
        }
        wgmma_commit();

        wgmma_wait<1>();

        if (lane_id == 0) {
            mbarrier_arrive(&smem.mbar_consumed_v);
        }

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int sw_c = ((q ^ g_sw) * 8) + t_in_group * 2;
            *reinterpret_cast<float2*>(&my_e[row0 * 32 + sw_c]) = make_float2(dp_reg[4 * q + 0], dp_reg[4 * q + 1]);
            *reinterpret_cast<float2*>(&my_e[row1 * 32 + sw_c]) = make_float2(dp_reg[4 * q + 2], dp_reg[4 * q + 3]);
        }
        bar_sync_consumers(1, 256);

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int sw_c = ((q ^ g_sw) * 8) + t_in_group * 2;
            float2 p0 = *reinterpret_cast<const float2*>(&peer_e[row0 * 32 + sw_c]);
            float2 p1 = *reinterpret_cast<const float2*>(&peer_e[row1 * 32 + sw_c]);
            dp_reg[4 * q + 0] += p0.x;
            dp_reg[4 * q + 1] += p0.y;
            dp_reg[4 * q + 2] += p1.x;
            dp_reg[4 * q + 3] += p1.y;
        }
        bar_sync_consumers(1, 256);

        wgmma_wait<0>();

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int sw_c = ((q ^ g_sw) * 8) + t_in_group * 2;
            *reinterpret_cast<float2*>(&my_e[row0 * 32 + sw_c]) = make_float2(s_reg[4 * q + 0], s_reg[4 * q + 1]);
            *reinterpret_cast<float2*>(&my_e[row1 * 32 + sw_c]) = make_float2(s_reg[4 * q + 2], s_reg[4 * q + 3]);
        }
        bar_sync_consumers(1, 256);

        uint32_t ds_pack[8];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int b = ks * 8;
            const int q0 = ks * 2;
            const int q1 = ks * 2 + 1;
            const int c0 = q0 * 8 + t_in_group * 2;
            const int c1 = q1 * 8 + t_in_group * 2;
            const int sw_c0 = ((q0 ^ g_sw) * 8) + t_in_group * 2;
            const int sw_c1 = ((q1 ^ g_sw) * 8) + t_in_group * 2;
            float2 p0a = *reinterpret_cast<const float2*>(&peer_e[row0 * 32 + sw_c0]);
            float2 p1a = *reinterpret_cast<const float2*>(&peer_e[row1 * 32 + sw_c0]);
            float2 p0b = *reinterpret_cast<const float2*>(&peer_e[row0 * 32 + sw_c1]);
            float2 p1b = *reinterpret_cast<const float2*>(&peer_e[row1 * 32 + sw_c1]);

            float p0 = fast_exp2f((s_reg[b + 0] + p0a.x) * qk_scale_log2 - lse0);
            float p1 = fast_exp2f((s_reg[b + 1] + p0a.y) * qk_scale_log2 - lse0);
            float p2 = fast_exp2f((s_reg[b + 2] + p1a.x) * qk_scale_log2 - lse1);
            float p3 = fast_exp2f((s_reg[b + 3] + p1a.y) * qk_scale_log2 - lse1);
            float p4 = fast_exp2f((s_reg[b + 4] + p0b.x) * qk_scale_log2 - lse0);
            float p5 = fast_exp2f((s_reg[b + 5] + p0b.y) * qk_scale_log2 - lse0);
            float p6 = fast_exp2f((s_reg[b + 6] + p1b.x) * qk_scale_log2 - lse1);
            float p7 = fast_exp2f((s_reg[b + 7] + p1b.y) * qk_scale_log2 - lse1);

            if (is_diag) {
                const int32_t g0 = kv_start + c0, g1 = g0 + 1, g4 = kv_start + c1, g5 = g4 + 1;
                if (g_row0 >= doc_len || g0 >= doc_len || g0 > g_row0) p0 = 0.0f;
                if (g_row0 >= doc_len || g1 >= doc_len || g1 > g_row0) p1 = 0.0f;
                if (g_row1 >= doc_len || g0 >= doc_len || g0 > g_row1) p2 = 0.0f;
                if (g_row1 >= doc_len || g1 >= doc_len || g1 > g_row1) p3 = 0.0f;
                if (g_row0 >= doc_len || g4 >= doc_len || g4 > g_row0) p4 = 0.0f;
                if (g_row0 >= doc_len || g5 >= doc_len || g5 > g_row0) p5 = 0.0f;
                if (g_row1 >= doc_len || g4 >= doc_len || g4 > g_row1) p6 = 0.0f;
                if (g_row1 >= doc_len || g5 >= doc_len || g5 > g_row1) p7 = 0.0f;
            }

            ds_pack[ks * 4 + 0] = pack_bf16x2(p0 * (dp_reg[b + 0] - del0), p1 * (dp_reg[b + 1] - del0));
            ds_pack[ks * 4 + 1] = pack_bf16x2(p2 * (dp_reg[b + 2] - del1), p3 * (dp_reg[b + 3] - del1));
            ds_pack[ks * 4 + 2] = pack_bf16x2(p4 * (dp_reg[b + 4] - del0), p5 * (dp_reg[b + 5] - del0));
            ds_pack[ks * 4 + 3] = pack_bf16x2(p6 * (dp_reg[b + 6] - del1), p7 * (dp_reg[b + 7] - del1));
        }
        bar_sync_consumers(1, 256);

        wgmma_fence();
        wgmma_m64n256k16_rs<1, 1>(dq_acc, ds_pack[0], ds_pack[1], ds_pack[2], ds_pack[3], desc_kt_base);
        wgmma_m64n256k16_rs<1, 1>(dq_acc, ds_pack[4], ds_pack[5], ds_pack[6], ds_pack[7], desc_kt_base + 128ULL);
        wgmma_commit();
        wgmma_wait<0>();

        if (lane_id == 0) {
            mbarrier_arrive(&smem.mbar_consumed_k);
        }
    }

    const int d_base = c_wg * 256;
    const int64_t dq_bh = static_cast<int64_t>(batch_coord) * dq_stride_b
                        + static_cast<int64_t>(q_head) * dq_stride_h;
    if (g_row0 < doc_len) {
        __nv_bfloat16* dst0 = dq_out + dq_bh + static_cast<int64_t>(doc_start + g_row0) * dq_stride_s + d_base;
        #pragma unroll
        for (int q = 0; q < 32; ++q) {
            const int c = q * 8 + t_in_group * 2;
            *reinterpret_cast<__nv_bfloat162*>(dst0 + c) = __floats2bfloat162_rn(
                dq_acc[4 * q + 0] * sm_scale, dq_acc[4 * q + 1] * sm_scale);
        }
    }
    if (g_row1 < doc_len) {
        __nv_bfloat16* dst1 = dq_out + dq_bh + static_cast<int64_t>(doc_start + g_row1) * dq_stride_s + d_base;
        #pragma unroll
        for (int q = 0; q < 32; ++q) {
            const int c = q * 8 + t_in_group * 2;
            *reinterpret_cast<__nv_bfloat162*>(dst1 + c) = __floats2bfloat162_rn(
                dq_acc[4 * q + 2] * sm_scale, dq_acc[4 * q + 3] * sm_scale);
        }
    }
}

// ============================================================================
// Backward Epilogue: Split-GQA FP32->BF16 Reduce for Engine A
// ============================================================================

__global__ void bwd_reduce_dkdv_kernel(
    const float* __restrict__ dk_tmp,
    const float* __restrict__ dv_tmp,
    __nv_bfloat16* __restrict__ dk_out,
    __nv_bfloat16* __restrict__ dv_out,
    int64_t tmp_sb, int64_t tmp_ss, int64_t tmp_sh,
    int64_t out_sb, int64_t out_ss, int64_t out_sh,
    int32_t B, int32_t S, int32_t H_KV, int32_t g_split,
    float sm_scale
) {
    const int64_t row_id = blockIdx.x;
    const int64_t total_rows = static_cast<int64_t>(B) * H_KV * S;
    if (row_id >= total_rows) return;
    const int32_t s = static_cast<int32_t>(row_id % S);
    const int64_t bh = row_id / S;
    const int32_t hkv = static_cast<int32_t>(bh % H_KV);
    const int32_t b = static_cast<int32_t>(bh / H_KV);
    const int d_off = threadIdx.x * 4;

    const int64_t tmp_base = b * tmp_sb + s * tmp_ss + static_cast<int64_t>(hkv * g_split) * tmp_sh + d_off;
    const int64_t out_off = b * out_sb + s * out_ss + hkv * out_sh + d_off;

    if (dk_out != nullptr) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int g = 0; g < g_split; ++g) {
            const float4 v = *reinterpret_cast<const float4*>(dk_tmp + tmp_base + static_cast<int64_t>(g) * tmp_sh);
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(dk_out + out_off);
        dst[0] = __floats2bfloat162_rn(acc.x * sm_scale, acc.y * sm_scale);
        dst[1] = __floats2bfloat162_rn(acc.z * sm_scale, acc.w * sm_scale);
    }
    if (dv_out != nullptr) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int g = 0; g < g_split; ++g) {
            const float4 v = *reinterpret_cast<const float4*>(dv_tmp + tmp_base + static_cast<int64_t>(g) * tmp_sh);
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(dv_out + out_off);
        dst[0] = __floats2bfloat162_rn(acc.x, acc.y);
        dst[1] = __floats2bfloat162_rn(acc.z, acc.w);
    }
}

static void set_max_smem_attr(const void* fn, size_t smem_bytes) {
    cudaError_t err = cudaFuncSetAttribute(
        fn,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes));
    TORCH_CHECK(err == cudaSuccess,
                "cudaFuncSetAttribute(MaxDynamicSharedMemorySize=", smem_bytes,
                ") failed: ", cudaGetErrorString(err));
}

template <bool SAVE_O_FP32>
static void launch_fwd_impl(
    const CUtensorMap& tma_q, const CUtensorMap& tma_k, const CUtensorMap& tma_v,
    __nv_bfloat16* o_bf16, float* o_fp32, float* lse, const int32_t* cu,
    int64_t o_sb, int64_t o_ss, int64_t o_sh,
    int64_t lse_sb, int64_t lse_sh,
    int32_t seq_len, int32_t num_q_blocks, int32_t h_kv, int32_t num_docs, int32_t gqa_group,
    float qk_scale_log2, cudaStream_t stream
) {
    auto fn = fwd_d512_sm90a_kernel<SAVE_O_FP32>;
    static bool configured = false;
    if (!configured) {
        set_max_smem_attr(reinterpret_cast<const void*>(fn), sizeof(FwdSmem));
        configured = true;
    }
    dim3 grid(gqa_group, num_q_blocks, num_docs * h_kv);
    dim3 block(384);
    fn<<<grid, block, sizeof(FwdSmem), stream>>>(
        tma_q, tma_k, tma_v, o_bf16, o_fp32, lse, cu,
        o_sb, o_ss, o_sh, lse_sb, lse_sh, seq_len, num_q_blocks, h_kv, gqa_group, qk_scale_log2);
}

template <bool DIRECT_BF16_OUT>
static void launch_dkdv_impl(
    const CUtensorMap& tma_q, const CUtensorMap& tma_k,
    const CUtensorMap& tma_v, const CUtensorMap& tma_do,
    const float* lse, const float* delta,
    void* dk_out, void* dv_out, const int32_t* cu,
    int64_t lse_sb, int64_t lse_sh,
    int64_t dkv_sb, int64_t dkv_ss, int64_t dkv_sh,
    int32_t seq_len, int32_t num_kv_blocks, int32_t h_kv, int32_t num_docs,
    int32_t gqa_group, int32_t g_sub, int32_t g_split,
    float sm_scale, float qk_scale_log2, cudaStream_t stream
) {
    auto fn = bwd_dkdv_d512_sm90a_kernel<DIRECT_BF16_OUT>;
    static bool configured = false;
    if (!configured) {
        set_max_smem_attr(reinterpret_cast<const void*>(fn), sizeof(BwdDkDvSmem));
        configured = true;
    }
    dim3 grid(num_kv_blocks, h_kv * g_split, num_docs);
    dim3 block(384);
    fn<<<grid, block, sizeof(BwdDkDvSmem), stream>>>(
        tma_q, tma_k, tma_v, tma_do, lse, delta, dk_out, dv_out, cu,
        lse_sb, lse_sh, dkv_sb, dkv_ss, dkv_sh,
        seq_len, gqa_group, g_sub, g_split, sm_scale, qk_scale_log2);
}

static void launch_dq_impl(
    const CUtensorMap& tma_q, const CUtensorMap& tma_k,
    const CUtensorMap& tma_v, const CUtensorMap& tma_do,
    const float* lse, const float* delta,
    __nv_bfloat16* dq_out, const int32_t* cu,
    int64_t lse_sb, int64_t lse_sh,
    int64_t dq_sb, int64_t dq_ss, int64_t dq_sh,
    int32_t seq_len, int32_t num_q_blocks, int32_t h_kv, int32_t num_docs, int32_t gqa_group,
    float sm_scale, float qk_scale_log2, cudaStream_t stream
) {
    static bool configured = false;
    if (!configured) {
        set_max_smem_attr(reinterpret_cast<const void*>(bwd_dq_d512_sm90a_kernel), sizeof(BwdDqSmem));
        configured = true;
    }
    dim3 grid(gqa_group, num_q_blocks, num_docs * h_kv);
    dim3 block(384);
    bwd_dq_d512_sm90a_kernel<<<grid, block, sizeof(BwdDqSmem), stream>>>(
        tma_q, tma_k, tma_v, tma_do, lse, delta, dq_out, cu,
        lse_sb, lse_sh, dq_sb, dq_ss, dq_sh,
        seq_len, num_q_blocks, h_kv, gqa_group, sm_scale, qk_scale_log2);
}

}  // namespace halo_d512

// ============================================================================
// C++ PyTorch Entry Points
// ============================================================================

void d512_fwd_sm90a(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor o_bf16, torch::Tensor o_fp32, torch::Tensor lse,
    torch::Tensor cu_seqlens, int max_len, double sm_scale,
    bool save_o_fp32
) {
    const int32_t B = static_cast<int32_t>(q.size(0));
    const int32_t H_Q = static_cast<int32_t>(q.size(1));
    const int32_t S = static_cast<int32_t>(q.size(2));
    const int32_t H_KV = static_cast<int32_t>(k.size(1));
    const int32_t gqa_group = H_Q / H_KV;
    if (B == 0 || S == 0 || max_len <= 0) return;

    const bool is_varlen = cu_seqlens.numel() >= 2;
    const int32_t num_docs = is_varlen ? static_cast<int32_t>(cu_seqlens.numel() - 1) : B;
    const int32_t num_q_blocks = (max_len + 63) / 64;

    CUtensorMap tma_q = halo_d512::make_4d_tma_bf16_sw128(
        q.data_ptr(), S, H_Q, B, q.stride(2), q.stride(1), q.stride(0), 64u);
    CUtensorMap tma_k = halo_d512::make_4d_tma_bf16_sw128(
        k.data_ptr(), S, H_KV, B, k.stride(2), k.stride(1), k.stride(0), 64u);
    CUtensorMap tma_v = halo_d512::make_4d_tma_bf16_sw128(
        v.data_ptr(), S, H_KV, B, v.stride(2), v.stride(1), v.stride(0), 64u);

    auto* o_b_ptr = reinterpret_cast<__nv_bfloat16*>(o_bf16.data_ptr());
    float* o_f_ptr = save_o_fp32 ? o_fp32.data_ptr<float>() : nullptr;
    float* lse_ptr = lse.data_ptr<float>();
    const int32_t* cu_ptr = is_varlen ? cu_seqlens.data_ptr<int32_t>() : nullptr;
    const float qk_scale_log2 = static_cast<float>(sm_scale) * halo_d512::kLog2e;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    if (save_o_fp32) {
        halo_d512::launch_fwd_impl<true>(
            tma_q, tma_k, tma_v, o_b_ptr, o_f_ptr, lse_ptr, cu_ptr,
            o_bf16.stride(0), o_bf16.stride(1), o_bf16.stride(2),
            lse.stride(0), lse.stride(1), S, num_q_blocks, H_KV, num_docs, gqa_group, qk_scale_log2, stream);
    } else {
        halo_d512::launch_fwd_impl<false>(
            tma_q, tma_k, tma_v, o_b_ptr, o_f_ptr, lse_ptr, cu_ptr,
            o_bf16.stride(0), o_bf16.stride(1), o_bf16.stride(2),
            lse.stride(0), lse.stride(1), S, num_q_blocks, H_KV, num_docs, gqa_group, qk_scale_log2, stream);
    }
}

void d512_bwd_sm90a(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor o_ref, torch::Tensor grad_out, torch::Tensor lse,
    torch::Tensor dq, torch::Tensor dk, torch::Tensor dv,
    torch::Tensor cu_seqlens, int max_len, double sm_scale,
    bool need_q, bool need_k, bool need_v,
    bool o_is_fp32, int g_split_override
) {
    const int32_t B = static_cast<int32_t>(q.size(0));
    const int32_t H_Q = static_cast<int32_t>(q.size(1));
    const int32_t S = static_cast<int32_t>(q.size(2));
    const int32_t H_KV = static_cast<int32_t>(k.size(1));
    const int32_t gqa_group = H_Q / H_KV;
    if (B == 0 || S == 0 || max_len <= 0 || !(need_q || need_k || need_v)) return;

    const bool is_varlen = cu_seqlens.numel() >= 2;
    const int32_t num_docs = is_varlen ? static_cast<int32_t>(cu_seqlens.numel() - 1) : B;
    const int32_t num_q_blocks = (max_len + 63) / 64;
    const int32_t num_kv_blocks = (max_len + 31) / 32;
    const int32_t* cu_ptr = is_varlen ? cu_seqlens.data_ptr<int32_t>() : nullptr;
    const float f_scale = static_cast<float>(sm_scale);
    const float qk_scale_log2 = f_scale * halo_d512::kLog2e;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // 1. Preprocess delta[B, H_Q, S]
    auto delta = torch::empty({B, H_Q, S}, torch::TensorOptions().dtype(torch::kFloat32).device(q.device()));
    const int64_t total_rows = static_cast<int64_t>(B) * H_Q * S;
    const dim3 pre_grid(static_cast<unsigned int>((total_rows + 3) / 4));
    if (o_is_fp32) {
        halo_d512::bwd_preprocess_delta_kernel<true><<<pre_grid, 128, 0, stream>>>(
            o_ref.data_ptr(), reinterpret_cast<const __nv_bfloat16*>(grad_out.data_ptr()),
            delta.data_ptr<float>(),
            o_ref.stride(0), o_ref.stride(1), o_ref.stride(2),
            grad_out.stride(0), grad_out.stride(1), grad_out.stride(2),
            delta.stride(0), delta.stride(1), B, S, H_Q);
    } else {
        halo_d512::bwd_preprocess_delta_kernel<false><<<pre_grid, 128, 0, stream>>>(
            o_ref.data_ptr(), reinterpret_cast<const __nv_bfloat16*>(grad_out.data_ptr()),
            delta.data_ptr<float>(),
            o_ref.stride(0), o_ref.stride(1), o_ref.stride(2),
            grad_out.stride(0), grad_out.stride(1), grad_out.stride(2),
            delta.stride(0), delta.stride(1), B, S, H_Q);
    }

    CUtensorMap tma_q = halo_d512::make_4d_tma_bf16_sw128(
        q.data_ptr(), S, H_Q, B, q.stride(2), q.stride(1), q.stride(0), 64u);
    CUtensorMap tma_k = halo_d512::make_4d_tma_bf16_sw128(
        k.data_ptr(), S, H_KV, B, k.stride(2), k.stride(1), k.stride(0), 32u);
    CUtensorMap tma_v = halo_d512::make_4d_tma_bf16_sw128(
        v.data_ptr(), S, H_KV, B, v.stride(2), v.stride(1), v.stride(0), 32u);
    CUtensorMap tma_do = halo_d512::make_4d_tma_bf16_sw128(
        grad_out.data_ptr(), S, H_Q, B, grad_out.stride(1), grad_out.stride(2), grad_out.stride(0), 64u);

    // 2. Deterministic atomic-free dQ (1-CTA, Br=64, Bc=32)
    if (need_q) {
        halo_d512::launch_dq_impl(
            tma_q, tma_k, tma_v, tma_do,
            lse.data_ptr<float>(), delta.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(dq.data_ptr()),
            cu_ptr,
            lse.stride(0), lse.stride(1),
            dq.stride(0), dq.stride(2), dq.stride(1),
            S, num_q_blocks, H_KV, num_docs, gqa_group, f_scale, qk_scale_log2, stream);
    }

    if (!(need_k || need_v)) return;

    // 3. Split-GQA factor for 1-CTA dKdV (flipped L2-local grid)
    int32_t g_split = 1;
    if (g_split_override > 0) {
        int32_t req = std::min(g_split_override, gqa_group);
        while (req > 1 && (gqa_group % req != 0)) req >>= 1;
        g_split = std::max(1, req);
    } else {
        const int64_t base_ctas = static_cast<int64_t>(num_docs) * H_KV * num_kv_blocks;
        while ((g_split * 2 <= gqa_group) && (gqa_group % (g_split * 2) == 0) && (base_ctas * g_split < 256)) {
            g_split *= 2;
        }
    }
    const int32_t g_sub = gqa_group / g_split;

    if (g_split == 1) {
        void* dk_p = need_k ? dk.data_ptr() : nullptr;
        void* dv_p = need_v ? dv.data_ptr() : nullptr;
        const int64_t dkv_sb = need_k ? dk.stride(0) : dv.stride(0);
        const int64_t dkv_ss = need_k ? dk.stride(2) : dv.stride(2);
        const int64_t dkv_sh = need_k ? dk.stride(1) : dv.stride(1);
        halo_d512::launch_dkdv_impl<true>(
            tma_q, tma_k, tma_v, tma_do, lse.data_ptr<float>(), delta.data_ptr<float>(),
            dk_p, dv_p, cu_ptr,
            lse.stride(0), lse.stride(1), dkv_sb, dkv_ss, dkv_sh,
            S, num_kv_blocks, H_KV, num_docs, gqa_group, g_sub, 1, f_scale, qk_scale_log2, stream);
    } else {
        auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(q.device());
        auto dk_tmp = need_k ? torch::empty({B, S, H_KV * g_split, 512}, opts_f32) : torch::empty({0}, opts_f32);
        auto dv_tmp = need_v ? torch::empty({B, S, H_KV * g_split, 512}, opts_f32) : torch::empty({0}, opts_f32);
        const auto& ref_tmp = need_k ? dk_tmp : dv_tmp;
        void* dk_p = need_k ? dk_tmp.data_ptr() : nullptr;
        void* dv_p = need_v ? dv_tmp.data_ptr() : nullptr;
        halo_d512::launch_dkdv_impl<false>(
            tma_q, tma_k, tma_v, tma_do, lse.data_ptr<float>(), delta.data_ptr<float>(),
            dk_p, dv_p, cu_ptr,
            lse.stride(0), lse.stride(1),
            ref_tmp.stride(0), ref_tmp.stride(1), ref_tmp.stride(2),
            S, num_kv_blocks, H_KV, num_docs, gqa_group, g_sub, g_split, f_scale, qk_scale_log2, stream);

        const int64_t kv_rows = static_cast<int64_t>(B) * H_KV * S;
        const int64_t out_sb = need_k ? dk.stride(0) : dv.stride(0);
        const int64_t out_ss = need_k ? dk.stride(2) : dv.stride(2);
        const int64_t out_sh = need_k ? dk.stride(1) : dv.stride(1);
        halo_d512::bwd_reduce_dkdv_kernel<<<static_cast<unsigned int>(kv_rows), 128, 0, stream>>>(
            need_k ? dk_tmp.data_ptr<float>() : nullptr,
            need_v ? dv_tmp.data_ptr<float>() : nullptr,
            need_k ? reinterpret_cast<__nv_bfloat16*>(dk.data_ptr()) : nullptr,
            need_v ? reinterpret_cast<__nv_bfloat16*>(dv.data_ptr()) : nullptr,
            ref_tmp.stride(0), ref_tmp.stride(1), ref_tmp.stride(2),
            out_sb, out_ss, out_sh,
            B, S, H_KV, g_split, f_scale);
    }
}

void d512_bwd_prep_chunked(
    torch::Tensor q, torch::Tensor grad_out, torch::Tensor lse,
    torch::Tensor q_sg, torch::Tensor do_sg, torch::Tensor lse_sg,
    int h_kv, int gqa_group
) {
    const int32_t B = static_cast<int32_t>(q.size(0));
    const int32_t S = static_cast<int32_t>(q.size(2));
    const int64_t total_rows = static_cast<int64_t>(B) * h_kv * S * gqa_group;
    if (total_rows <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const dim3 grid(static_cast<unsigned int>((total_rows + 3) / 4));
    halo_d512::bwd_prep_chunked_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(grad_out.data_ptr()),
        lse.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(q_sg.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(do_sg.data_ptr()),
        lse_sg.data_ptr<float>(),
        q.stride(0), q.stride(1), q.stride(2),
        grad_out.stride(0), grad_out.stride(1), grad_out.stride(2),
        lse.stride(0), lse.stride(1), B, S, h_kv, gqa_group);
}

void d512_bwd_recompute_p_ds_inplace(
    torch::Tensor scores_f32, torch::Tensor dp_ds_bf16, torch::Tensor p_bf16,
    torch::Tensor lse_sg,
    int s_total, int s0, int s1, int chunk_rows, int gqa_group,
    double sm_scale, bool compute_ds
) {
    const int64_t total_rows = scores_f32.size(0) * scores_f32.size(1);
    if (total_rows <= 0 || s1 <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const float scale_log2 = static_cast<float>(sm_scale) * halo_d512::kLog2e;
    auto* p_p = reinterpret_cast<__nv_bfloat16*>(p_bf16.data_ptr());
    const auto grid = static_cast<unsigned int>(total_rows);
    if (!compute_ds) {
        halo_d512::bwd_recompute_p_only_kernel<<<grid, 256, 0, stream>>>(
            scores_f32.data_ptr<float>(), p_p, lse_sg.data_ptr<float>(),
            s_total, s0, s1, chunk_rows, gqa_group, scale_log2);
        return;
    }
    auto* dp_p = reinterpret_cast<__nv_bfloat16*>(dp_ds_bf16.data_ptr());
    if (s1 <= 512) {
        halo_d512::bwd_recompute_p_ds_1pass_kernel<64, 1><<<grid, 64, 0, stream>>>(
            scores_f32.data_ptr<float>(), dp_p, p_p, lse_sg.data_ptr<float>(),
            s_total, s0, s1, chunk_rows, gqa_group, scale_log2);
    } else if (s1 <= 1024) {
        halo_d512::bwd_recompute_p_ds_1pass_kernel<128, 1><<<grid, 128, 0, stream>>>(
            scores_f32.data_ptr<float>(), dp_p, p_p, lse_sg.data_ptr<float>(),
            s_total, s0, s1, chunk_rows, gqa_group, scale_log2);
    } else if (s1 <= 2048) {
        halo_d512::bwd_recompute_p_ds_1pass_kernel<256, 1><<<grid, 256, 0, stream>>>(
            scores_f32.data_ptr<float>(), dp_p, p_p, lse_sg.data_ptr<float>(),
            s_total, s0, s1, chunk_rows, gqa_group, scale_log2);
    } else if (s1 <= 4096) {
        halo_d512::bwd_recompute_p_ds_1pass_kernel<256, 2><<<grid, 256, 0, stream>>>(
            scores_f32.data_ptr<float>(), dp_p, p_p, lse_sg.data_ptr<float>(),
            s_total, s0, s1, chunk_rows, gqa_group, scale_log2);
    } else if (s1 <= 8192) {
        halo_d512::bwd_recompute_p_ds_1pass_kernel<512, 2><<<grid, 512, 0, stream>>>(
            scores_f32.data_ptr<float>(), dp_p, p_p, lse_sg.data_ptr<float>(),
            s_total, s0, s1, chunk_rows, gqa_group, scale_log2);
    } else {
        halo_d512::bwd_recompute_p_ds_2pass_kernel<<<grid, 512, 0, stream>>>(
            scores_f32.data_ptr<float>(), dp_p, p_p, lse_sg.data_ptr<float>(),
            s_total, s0, s1, chunk_rows, gqa_group, scale_log2);
    }
}

void d512_bwd_transpose_dq_to_bhsd(
    torch::Tensor dq_sg, torch::Tensor dq_out,
    int h_kv, int gqa_group, double sm_scale
) {
    const int32_t B = static_cast<int32_t>(dq_out.size(0));
    const int32_t S = static_cast<int32_t>(dq_out.size(2));
    const int64_t total_rows = static_cast<int64_t>(B) * h_kv * S * gqa_group;
    if (total_rows <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const dim3 grid(static_cast<unsigned int>((total_rows + 3) / 4));
    const float f_scale = static_cast<float>(sm_scale);
    const auto* src_p = reinterpret_cast<const __nv_bfloat16*>(dq_sg.data_ptr());
    auto* dst_p = reinterpret_cast<__nv_bfloat16*>(dq_out.data_ptr());
    if (f_scale == 1.0f) {
        halo_d512::bwd_transpose_dq_to_bhsd_kernel<false><<<grid, 128, 0, stream>>>(
            src_p, dst_p, dq_out.stride(0), dq_out.stride(1), dq_out.stride(2),
            B, S, h_kv, gqa_group, 1.0f);
    } else {
        halo_d512::bwd_transpose_dq_to_bhsd_kernel<true><<<grid, 128, 0, stream>>>(
            src_p, dst_p, dq_out.stride(0), dq_out.stride(1), dq_out.stride(2),
            B, S, h_kv, gqa_group, f_scale);
    }
}
"""


def _is_tma_aligned_bhsd(t: torch.Tensor) -> bool:
    """True when ``t`` has shape ``[B, H, S, 512]`` with contiguous D and 16B-aligned base and strides."""
    if t.ndim != 4 or t.shape[-1] != D512_HEAD_DIM or t.stride(-1) != 1:
        return False
    if (t.data_ptr() & 15) != 0:
        return False
    b, h, s, _ = t.shape
    if s > 1 and ((t.stride(2) * 2) & 15) != 0:
        return False
    if h > 1 and ((t.stride(1) * 2) & 15) != 0:
        return False
    return not (b > 1 and ((t.stride(0) * 2) & 15) != 0)


def _prep_bhsd_input(t: torch.Tensor) -> torch.Tensor:
    return t if _is_tma_aligned_bhsd(t) else t.contiguous()


def _prep_bshd_grad(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if t.dtype != dtype or t.stride(-1) != 1 or (t.data_ptr() & 15) != 0:
        return t.to(dtype).contiguous()
    b, s, h, _ = t.shape
    if s > 1 and ((t.stride(1) * 2) & 15) != 0:
        return t.contiguous()
    if h > 1 and ((t.stride(2) * 2) & 15) != 0:
        return t.contiguous()
    if b > 1 and ((t.stride(0) * 2) & 15) != 0:
        return t.contiguous()
    return t


def _alloc_matching_bhsd(ref: torch.Tensor) -> torch.Tensor:
    """Allocate a zero-transpose gradient buffer matching ``ref``'s physical BSHD or BHSD layout."""
    b, h, s, d = ref.shape
    if ref.transpose(1, 2).is_contiguous():
        return torch.empty((b, s, h, d), device=ref.device, dtype=ref.dtype).transpose(1, 2)
    return torch.empty((b, h, s, d), device=ref.device, dtype=ref.dtype)


def _select_chunked_bwd_chunk_size(
    batch: int, h_q: int, seq_len: int, *, compute_ds: bool, chunk_override: int = 0
) -> int:
    """Select power-of-2 Q-chunk size for Engine B within scratch memory budget, or 0 to fall back to Engine A."""
    if seq_len < 256 or (seq_len % 8) != 0:
        return 0
    if chunk_override > 0:
        if chunk_override >= 64 and (chunk_override % 8) == 0:
            return min(chunk_override, seq_len)
        return 0
    budget_mb = env_non_negative_int("HALO_D512_SM90_BWD_SCRATCH_MB", 512)
    if budget_mb <= 0:
        return 0
    budget_bytes = budget_mb * 1024 * 1024
    # Scratch per max chunk: S_c (4B) + P_c (2B) + optional in-place dP/dS (2B).
    bytes_per_elem = 8 if compute_ds else 6
    max_chunk = min(1024, seq_len // 4) if seq_len >= 1024 else min(512, seq_len // 2)
    for cand in (512, 256, 1024, 128):
        if cand > max_chunk:
            continue
        if batch * h_q * cand * seq_len * bytes_per_elem <= budget_bytes:
            return cand
    return 0


def _run_chunked_lse_bwd(
    ext: Any,
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    go_c: torch.Tensor,
    lse: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    sm_scale: float,
    need_q: bool,
    need_k: bool,
    need_v: bool,
    chunk_size: int,
) -> None:
    """Engine B: block-triangular chunked LSE-recompute backward with O(chunk*S) single scratch allocation."""
    b, h_q, s, d = q_c.shape
    h_kv = k_c.shape[1]
    group = h_q // h_kv
    bh = b * h_kv
    compute_ds = need_q or need_k

    q_sg = torch.empty((bh, s * group, d), device=q_c.device, dtype=torch.bfloat16)
    do_sg = torch.empty((bh, s * group, d), device=q_c.device, dtype=torch.bfloat16)
    lse_sg = torch.empty((bh, s * group), device=q_c.device, dtype=torch.float32)
    ext.d512_bwd_prep_chunked(q_c, go_c, lse, q_sg, do_sg, lse_sg, h_kv, group)

    k_r = (k_c if k_c.is_contiguous() else k_c.contiguous()).view(bh, s, d)
    v_r = (v_c if v_c.is_contiguous() else v_c.contiguous()).view(bh, s, d)
    dq_sg = torch.empty((bh, s * group, d), device=q_c.device, dtype=torch.bfloat16) if need_q else None
    dk_f32: torch.Tensor | None = None
    dv_f32: torch.Tensor | None = None

    # Pre-allocate reusable chunk scratch once for max chunk dimensions (0 allocator churn, CUDAGraph safe).
    max_elems = bh * chunk_size * group * s
    s_buf = torch.empty((max_elems,), device=q_c.device, dtype=torch.float32)
    p_buf = torch.empty((max_elems,), device=q_c.device, dtype=torch.bfloat16)
    dp_ds_buf = (
        torch.empty((max_elems,), device=q_c.device, dtype=torch.bfloat16)
        if compute_ds
        else q_c.new_empty((0,), dtype=torch.bfloat16)
    )

    n_chunks = (s + chunk_size - 1) // chunk_size
    for c in range(n_chunks - 1, -1, -1):
        s0 = c * chunk_size
        s1 = min(s0 + chunk_size, s)
        cur_chunk = s1 - s0
        rows = cur_chunk * group
        elems = bh * rows * s1

        qc = q_sg[:, s0 * group : s1 * group, :]
        goc = do_sg[:, s0 * group : s1 * group, :]
        kc = k_r[:, :s1, :]
        vc = v_r[:, :s1, :]

        sc = s_buf[:elems].view(bh, rows, s1)
        torch.bmm(qc, kc.transpose(1, 2), out_dtype=torch.float32, out=sc)

        pc = p_buf[:elems].view(bh, rows, s1)
        if compute_ds:
            dp_ds = dp_ds_buf[:elems].view(bh, rows, s1)
            torch.bmm(goc, vc.transpose(1, 2), out=dp_ds)
        else:
            dp_ds = dp_ds_buf

        # Single register-resident pass: recompute P and exact dot=sum(P*dP), overwrite dP with dS.
        ext.d512_bwd_recompute_p_ds_inplace(sc, dp_ds, pc, lse_sg, s, s0, s1, rows, group, sm_scale, compute_ds)

        # Consume dS while hot in L2 (dQ, dK), then consume P (dV).
        if need_q:
            torch.bmm(dp_ds, kc, out=dq_sg[:, s0 * group : s1 * group, :])
        if need_k:
            if dk_f32 is None:
                dk_f32 = torch.bmm(dp_ds.transpose(1, 2), qc, out_dtype=torch.float32)
            else:
                torch.baddbmm(
                    dk_f32[:, :s1, :], dp_ds.transpose(1, 2), qc, out_dtype=torch.float32, out=dk_f32[:, :s1, :]
                )
        if need_v:
            if dv_f32 is None:
                dv_f32 = torch.bmm(pc.transpose(1, 2), goc, out_dtype=torch.float32)
            else:
                torch.baddbmm(
                    dv_f32[:, :s1, :], pc.transpose(1, 2), goc, out_dtype=torch.float32, out=dv_f32[:, :s1, :]
                )

    if need_q:
        ext.d512_bwd_transpose_dq_to_bhsd(dq_sg, dq, h_kv, group, sm_scale)
    if need_k and dk_f32 is not None:
        if sm_scale != 1.0:
            dk_f32.mul_(sm_scale)
        dk.copy_(dk_f32.view(b, h_kv, s, d))
    if need_v and dv_f32 is not None:
        dv.copy_(dv_f32.view(b, h_kv, s, d))


@functools.lru_cache(maxsize=1)
def get_gemma4_d512_ext() -> Any | None:
    """Compile and cache Hopper SM90a WGMMA+TMA D=512 causal attention CUDA extension once per process."""
    if not (torch.cuda.is_available() and is_hopper_gpu()):
        return None
    if shutil.which("nvcc") is None and not os.path.exists("/usr/local/cuda/bin/nvcc"):
        return None
    try:
        prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        try:
            cpp_ext = importlib.import_module("torch.utils.cpp_extension")
            return cpp_ext.load_inline(
                name="halo_gemma4_d512_sm90a_v6_3",
                cpp_sources=_CPP_SRC,
                cuda_sources=_CUDA_SRC,
                functions=[
                    "d512_fwd_sm90a",
                    "d512_bwd_sm90a",
                    "d512_bwd_prep_chunked",
                    "d512_bwd_recompute_p_ds_inplace",
                    "d512_bwd_transpose_dq_to_bhsd",
                ],
                extra_cuda_cflags=[
                    "-O3",
                    "--expt-relaxed-constexpr",
                    "-gencode=arch=compute_90a,code=sm_90a",
                ],
                with_cuda=True,
                verbose=False,
            )
        finally:
            if prev_arch is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch
    except Exception as exc:
        logger.warning("halo_gemma4_d512_sm90a JIT compile unavailable, falling back: %s", exc)
        return None


def sm90_d512_min_seq() -> int:
    """Minimum sequence length for routing global D=512 attention to the SM90a WGMMA+TMA kernel."""
    return env_non_negative_int("HALO_D512_SM90_MIN_SEQ", 8192)


def can_use_gemma4_d512_sm90(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    is_causal: bool = True,
) -> bool:
    """True when ``(query, key, value)`` qualify for the Hopper SM90a WGMMA+TMA D=512 causal kernel."""
    if not (
        is_causal
        and env_flag("HALO_GEMMA4_D512_SM90", True)
        and query.is_cuda
        and query.device.type == "cuda"
        and key.device.type == "cuda"
        and value.device.type == "cuda"
        and query.dtype == torch.bfloat16
        and key.dtype == torch.bfloat16
        and value.dtype == torch.bfloat16
        and query.ndim == 4
        and key.ndim == 4
        and value.ndim == 4
        and is_hopper_gpu()
    ):
        return False
    b, h_q, s, d = query.shape
    if d != D512_HEAD_DIM or key.shape[-1] != D512_HEAD_DIM or value.shape[-1] != D512_HEAD_DIM:
        return False
    if key.shape[0] != b or value.shape[0] != b or key.shape[2] != s or value.shape[2] != s:
        return False
    h_kv = key.shape[1]
    if h_kv <= 0 or value.shape[1] != h_kv or h_q % h_kv != 0:
        return False
    if s < sm90_d512_min_seq():
        return False
    return get_gemma4_d512_ext() is not None


class _Gemma4D512SM90Attention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        max_len: int,
        sm_scale: float,
        save_o_fp32: bool,
        bwd_mode: str,
        g_split: int,
        bwd_chunk: int,
    ) -> torch.Tensor:
        ext = get_gemma4_d512_ext()
        assert ext is not None
        q_in, k_in, v_in = to_autocast_dtype(query, key, value)
        q_c = _prep_bhsd_input(q_in)
        k_c = _prep_bhsd_input(k_in)
        v_c = _prep_bhsd_input(v_in)

        b, h_q, s, _ = q_c.shape
        out_bf16 = torch.empty((b, s, h_q, D512_HEAD_DIM), device=q_c.device, dtype=torch.bfloat16)
        records_grad = any(ctx.needs_input_grad[:3])
        keep_o_fp32 = bool(save_o_fp32 and records_grad)
        out_fp32 = (
            torch.empty((b, s, h_q, D512_HEAD_DIM), device=q_c.device, dtype=torch.float32)
            if keep_o_fp32
            else q_c.new_empty((0,), dtype=torch.float32)
        )
        lse = torch.empty((b, h_q, s), device=q_c.device, dtype=torch.float32)
        cu_i32 = (
            cu_seqlens.to(torch.int32).contiguous()
            if cu_seqlens is not None
            else q_c.new_empty((0,), dtype=torch.int32)
        )
        if b > 0 and s > 0 and max_len > 0:
            ext.d512_fwd_sm90a(
                q_c,
                k_c,
                v_c,
                out_bf16,
                out_fp32,
                lse,
                cu_i32,
                int(max_len),
                float(sm_scale),
                keep_o_fp32,
            )

        if records_grad:
            ctx.save_for_backward(q_c, k_c, v_c, out_fp32 if keep_o_fp32 else out_bf16, lse, cu_i32)
            ctx.meta = (
                int(max_len),
                float(sm_scale),
                keep_o_fp32,
                bwd_mode,
                int(g_split),
                int(bwd_chunk),
                query.dtype,
                key.dtype,
                value.dtype,
            )
        return out_bf16

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        if not (need_q or need_k or need_v):
            return (None,) * 10

        q_c, k_c, v_c, o_ref, lse, cu_i32 = ctx.saved_tensors
        max_len, sm_scale, o_is_fp32, bwd_mode, g_split, bwd_chunk, qd, kd, vd = ctx.meta
        b, h_q, s, _ = q_c.shape

        dq = _alloc_matching_bhsd(q_c) if need_q else q_c.new_empty((0,))
        dk = _alloc_matching_bhsd(k_c) if need_k else k_c.new_empty((0,))
        dv = _alloc_matching_bhsd(v_c) if need_v else v_c.new_empty((0,))

        if b > 0 and s > 0 and max_len > 0:
            ext = get_gemma4_d512_ext()
            assert ext is not None
            go_c = _prep_bshd_grad(grad_out, torch.bfloat16)
            is_varlen = cu_i32.numel() >= 2
            chunk_size = (
                _select_chunked_bwd_chunk_size(b, h_q, s, compute_ds=(need_q or need_k), chunk_override=bwd_chunk)
                if (
                    not is_varlen
                    and not torch.are_deterministic_algorithms_enabled()
                    and bwd_mode in ("auto", "chunked")
                )
                else 0
            )
            if chunk_size > 0:
                _run_chunked_lse_bwd(
                    ext,
                    q_c,
                    k_c,
                    v_c,
                    go_c,
                    lse,
                    dq,
                    dk,
                    dv,
                    sm_scale,
                    need_q,
                    need_k,
                    need_v,
                    chunk_size,
                )
            else:
                ext.d512_bwd_sm90a(
                    q_c,
                    k_c,
                    v_c,
                    o_ref,
                    go_c,
                    lse,
                    dq,
                    dk,
                    dv,
                    cu_i32,
                    max_len,
                    sm_scale,
                    need_q,
                    need_k,
                    need_v,
                    o_is_fp32,
                    g_split,
                )
        else:
            if need_q:
                dq.zero_()
            if need_k:
                dk.zero_()
            if need_v:
                dv.zero_()

        dq_out = (dq.to(qd) if dq.dtype != qd else dq) if need_q else None
        dk_out = (dk.to(kd) if dk.dtype != kd else dk) if need_k else None
        dv_out = (dv.to(vd) if dv.dtype != vd else dv) if need_v else None
        return dq_out, dk_out, dv_out, None, None, None, None, None, None, None


def gemma4_d512_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaling: float | None = None,
    *,
    documents: tuple[torch.Tensor, int] | None = None,
    save_o_fp32: bool | None = None,
    bwd_mode: str | None = None,
    g_split: int | None = None,
    bwd_chunk: int | None = None,
) -> torch.Tensor:
    """Hopper SM90a WGMMA+TMA causal global attention for ``[B, H, S, 512]`` returning ``[B, S, H, 512]``."""
    b, h_q, s, d = query.shape
    sm_scale = (d**-0.5) if scaling is None else float(scaling)
    if not query.is_cuda or math.isnan(sm_scale):
        raise ValueError("gemma4_d512_causal_attention requires CUDA tensors and finite scaling")

    if documents is not None:
        cu_seqlens, max_len = documents
        if cu_seqlens.numel() == b + 1 and max_len == s and b >= 1:
            cu_arg: torch.Tensor | None = None
            q_arg, k_arg, v_arg = query, key, value
        else:
            # Flatten packed documents into [1, H, B*S, 512] for 3D-style varlen TMA indexing.
            q_arg = query.transpose(1, 2).contiguous().view(1, b * s, h_q, d).transpose(1, 2)
            k_arg = key.transpose(1, 2).contiguous().view(1, b * s, key.shape[1], d).transpose(1, 2)
            v_arg = value.transpose(1, 2).contiguous().view(1, b * s, value.shape[1], d).transpose(1, 2)
            cu_arg = cu_seqlens
    else:
        cu_arg = None
        max_len = s
        q_arg, k_arg, v_arg = query, key, value

    mode_str = (bwd_mode or env_str("HALO_D512_SM90_BWD_MODE") or "auto").strip().lower()
    if mode_str not in ("auto", "chunked", "b2"):
        mode_str = "auto"
    o_fp32_flag = env_flag("HALO_D512_SM90_SAVE_O_FP32", False) if save_o_fp32 is None else bool(save_o_fp32)
    g_split_val = 0 if g_split is None else int(g_split)
    bwd_chunk_val = 0 if bwd_chunk is None else int(bwd_chunk)

    with torch.autocast(query.device.type, enabled=False):
        out = _Gemma4D512SM90Attention.apply(
            q_arg,
            k_arg,
            v_arg,
            cu_arg,
            int(max_len),
            sm_scale,
            o_fp32_flag,
            mode_str,
            g_split_val,
            bwd_chunk_val,
        )
    return out.view(b, s, h_q, d)


def warm_gemma4_d512_sm90_kernels(
    *,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    head_configs: tuple[tuple[int, int], ...] = ((16, 2),),
) -> None:
    """Compile and warm Hopper SM90a D=512 forward/backward kernels outside CUDA graph capture."""
    if (
        device.type != "cuda"
        or dtype != torch.bfloat16
        or not is_hopper_gpu()
        or not env_flag("HALO_GEMMA4_D512_SM90", True)
        or get_gemma4_d512_ext() is None
    ):
        return
    for h_q, h_kv in sorted(set(head_configs)):
        if h_kv <= 0 or h_q % h_kv != 0:
            continue
        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
        ):
            for seq, mode in ((256, "chunked"), (128, "b2")):
                q = torch.zeros((1, h_q, seq, D512_HEAD_DIM), device=device, dtype=dtype, requires_grad=True)
                k = torch.zeros((1, h_kv, seq, D512_HEAD_DIM), device=device, dtype=dtype, requires_grad=True)
                v = torch.zeros((1, h_kv, seq, D512_HEAD_DIM), device=device, dtype=dtype, requires_grad=True)
                out = gemma4_d512_causal_attention(q, k, v, scaling=1.0, bwd_mode=mode)
                torch.autograd.grad(out.sum(), (q, k, v))
