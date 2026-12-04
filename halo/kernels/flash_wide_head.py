"""Triton Split-D Hopper FlashAttention for wide causal/varlen heads (head_dim=512) with native GQA."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from halo.kernels.fp32_matmul import to_autocast_dtype

WIDE_FLASH_HEAD_DIM = 512
_D_CHUNK = 128
_RCP_LN2 = 1.4426950408889634  # 1 / ln(2)


@triton.jit(
    do_not_specialize=[
        "stride_q_t",
        "stride_q_h",
        "stride_k_t",
        "stride_k_h",
        "stride_v_t",
        "stride_v_h",
        "stride_o_t",
        "stride_o_h",
        "stride_lse_h",
        "sm_scale",
        "qk_scale",
    ]
)
def _wide_flash_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    lse_ptr,
    cu_seqlens_ptr,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_k_h,
    stride_v_t,
    stride_v_h,
    stride_o_t,
    stride_o_h,
    stride_lse_h,
    sm_scale,
    qk_scale,
    H_q: tl.constexpr,
    H_kv: tl.constexpr,
    G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D_CHUNK: tl.constexpr,
):
    q_block = tl.program_id(0)
    bh = tl.program_id(1)
    doc_idx = bh // H_q
    q_head = bh % H_q
    kv_head = q_head // G

    doc_start = tl.load(cu_seqlens_ptr + doc_idx).to(tl.int64)
    doc_end = tl.load(cu_seqlens_ptr + doc_idx + 1).to(tl.int64)
    doc_len = (doc_end - doc_start).to(tl.int32)
    q_start = q_block * BLOCK_M
    if q_start >= doc_len:
        return

    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D_CHUNK)
    q_mask = offs_m < doc_len

    q_base = q_ptr + (doc_start + offs_m[:, None].to(tl.int64)) * stride_q_t + q_head * stride_q_h
    q0 = tl.load(q_base + 0 * D_CHUNK + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    q1 = tl.load(q_base + 1 * D_CHUNK + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    q2 = tl.load(q_base + 2 * D_CHUNK + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    q3 = tl.load(q_base + 3 * D_CHUNK + offs_d[None, :], mask=q_mask[:, None], other=0.0)

    k_base = k_ptr + doc_start * stride_k_t + kv_head * stride_k_h
    v_base = v_ptr + doc_start * stride_v_t + kv_head * stride_v_h

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_M, D_CHUNK], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_M, D_CHUNK], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_M, D_CHUNK], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_M, D_CHUNK], dtype=tl.float32)

    q_end = tl.minimum(q_start + BLOCK_M, doc_len)
    # Full blocks strictly left of the causal diagonal require no element-wise mask check.
    full_end = (q_start // BLOCK_N) * BLOCK_N
    for kv_start in range(0, full_end, BLOCK_N):
        offs_n = kv_start + offs_n_base
        k_ptrs = k_base + offs_n[:, None].to(tl.int64) * stride_k_t + offs_d[None, :]
        v_ptrs = v_base + offs_n[:, None].to(tl.int64) * stride_v_t + offs_d[None, :]

        k0 = tl.load(k_ptrs + 0 * D_CHUNK)
        qk = tl.dot(q0, tl.trans(k0))
        k1 = tl.load(k_ptrs + 1 * D_CHUNK)
        qk += tl.dot(q1, tl.trans(k1))
        k2 = tl.load(k_ptrs + 2 * D_CHUNK)
        qk += tl.dot(q2, tl.trans(k2))
        k3 = tl.load(k_ptrs + 3 * D_CHUNK)
        qk += tl.dot(q3, tl.trans(k3))

        qk = qk * qk_scale
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

        p_cast = p.to(q0.dtype)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_cast, tl.load(v_ptrs + 0 * D_CHUNK))
        acc1 = acc1 * alpha[:, None] + tl.dot(p_cast, tl.load(v_ptrs + 1 * D_CHUNK))
        acc2 = acc2 * alpha[:, None] + tl.dot(p_cast, tl.load(v_ptrs + 2 * D_CHUNK))
        acc3 = acc3 * alpha[:, None] + tl.dot(p_cast, tl.load(v_ptrs + 3 * D_CHUNK))

    for kv_start in range(full_end, q_end, BLOCK_N):
        offs_n = kv_start + offs_n_base
        kv_mask = offs_n < doc_len
        k_ptrs = k_base + offs_n[:, None].to(tl.int64) * stride_k_t + offs_d[None, :]
        v_ptrs = v_base + offs_n[:, None].to(tl.int64) * stride_v_t + offs_d[None, :]

        k0 = tl.load(k_ptrs + 0 * D_CHUNK, mask=kv_mask[:, None], other=0.0)
        qk = tl.dot(q0, tl.trans(k0))
        k1 = tl.load(k_ptrs + 1 * D_CHUNK, mask=kv_mask[:, None], other=0.0)
        qk += tl.dot(q1, tl.trans(k1))
        k2 = tl.load(k_ptrs + 2 * D_CHUNK, mask=kv_mask[:, None], other=0.0)
        qk += tl.dot(q2, tl.trans(k2))
        k3 = tl.load(k_ptrs + 3 * D_CHUNK, mask=kv_mask[:, None], other=0.0)
        qk += tl.dot(q3, tl.trans(k3))

        causal_mask = kv_mask[None, :] & (offs_m[:, None] >= offs_n[None, :])
        qk = tl.where(causal_mask, qk * qk_scale, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        # Clamp m_i - m_ij for all-masked rows where both are -inf (-inf - -inf = NaN).
        alpha = tl.where(m_ij > -float("inf"), tl.math.exp2(m_i - m_ij), 0.0)
        p = tl.where(causal_mask, tl.math.exp2(qk - m_ij[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

        p_cast = p.to(q0.dtype)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_cast, tl.load(v_ptrs + 0 * D_CHUNK, mask=kv_mask[:, None], other=0.0))
        acc1 = acc1 * alpha[:, None] + tl.dot(p_cast, tl.load(v_ptrs + 1 * D_CHUNK, mask=kv_mask[:, None], other=0.0))
        acc2 = acc2 * alpha[:, None] + tl.dot(p_cast, tl.load(v_ptrs + 2 * D_CHUNK, mask=kv_mask[:, None], other=0.0))
        acc3 = acc3 * alpha[:, None] + tl.dot(p_cast, tl.load(v_ptrs + 3 * D_CHUNK, mask=kv_mask[:, None], other=0.0))

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    o_base = o_ptr + (doc_start + offs_m[:, None].to(tl.int64)) * stride_o_t + q_head * stride_o_h
    tl.store(o_base + 0 * D_CHUNK + offs_d[None, :], (acc0 * inv_l[:, None]).to(o_ptr.dtype.element_ty), mask=q_mask[:, None])
    tl.store(o_base + 1 * D_CHUNK + offs_d[None, :], (acc1 * inv_l[:, None]).to(o_ptr.dtype.element_ty), mask=q_mask[:, None])
    tl.store(o_base + 2 * D_CHUNK + offs_d[None, :], (acc2 * inv_l[:, None]).to(o_ptr.dtype.element_ty), mask=q_mask[:, None])
    tl.store(o_base + 3 * D_CHUNK + offs_d[None, :], (acc3 * inv_l[:, None]).to(o_ptr.dtype.element_ty), mask=q_mask[:, None])

    lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), -float("inf"))
    tl.store(lse_ptr + q_head * stride_lse_h + (doc_start + offs_m.to(tl.int64)), lse, mask=q_mask)


@triton.jit(
    do_not_specialize=[
        "stride_o_t",
        "stride_o_h",
        "stride_do_t",
        "stride_do_h",
        "stride_delta_h",
    ]
)
def _wide_flash_bwd_preprocess_kernel(
    o_ptr,
    do_ptr,
    delta_ptr,
    stride_o_t,
    stride_o_h,
    stride_do_t,
    stride_do_h,
    stride_delta_h,
    H_q: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    offs_d = tl.arange(0, BLOCK_D)
    o = tl.load(o_ptr + tok * stride_o_t + h * stride_o_h + offs_d).to(tl.float32)
    do = tl.load(do_ptr + tok * stride_do_t + h * stride_do_h + offs_d).to(tl.float32)
    tl.store(delta_ptr + h * stride_delta_h + tok, tl.sum(o * do, axis=0))


@triton.jit(
    do_not_specialize=[
        "stride_q_t",
        "stride_q_h",
        "stride_k_t",
        "stride_k_h",
        "stride_v_t",
        "stride_v_h",
        "stride_do_t",
        "stride_do_h",
        "stride_dq_t",
        "stride_dq_h",
        "stride_lse_h",
        "stride_delta_h",
        "sm_scale",
        "qk_scale",
    ]
)
def _wide_flash_bwd_dq_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    dq_ptr,
    cu_seqlens_ptr,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_k_h,
    stride_v_t,
    stride_v_h,
    stride_do_t,
    stride_do_h,
    stride_dq_t,
    stride_dq_h,
    stride_lse_h,
    stride_delta_h,
    sm_scale,
    qk_scale,
    H_q: tl.constexpr,
    G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D_CHUNK: tl.constexpr,
):
    q_block = tl.program_id(0)
    bh = tl.program_id(1)
    doc_idx = bh // H_q
    q_head = bh % H_q
    kv_head = q_head // G

    doc_start = tl.load(cu_seqlens_ptr + doc_idx).to(tl.int64)
    doc_end = tl.load(cu_seqlens_ptr + doc_idx + 1).to(tl.int64)
    doc_len = (doc_end - doc_start).to(tl.int32)
    q_start = q_block * BLOCK_M
    if q_start >= doc_len:
        return

    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D_CHUNK)
    q_mask = offs_m < doc_len

    tok_q = doc_start + offs_m.to(tl.int64)
    q_base = q_ptr + tok_q[:, None] * stride_q_t + q_head * stride_q_h
    do_base = do_ptr + tok_q[:, None] * stride_do_t + q_head * stride_do_h
    q0 = tl.load(q_base + 0 * D_CHUNK + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    q1 = tl.load(q_base + 1 * D_CHUNK + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    q2 = tl.load(q_base + 2 * D_CHUNK + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    q3 = tl.load(q_base + 3 * D_CHUNK + offs_d[None, :], mask=q_mask[:, None], other=0.0)

    do0 = tl.load(do_base + 0 * D_CHUNK + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    do1 = tl.load(do_base + 1 * D_CHUNK + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    do2 = tl.load(do_base + 2 * D_CHUNK + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    do3 = tl.load(do_base + 3 * D_CHUNK + offs_d[None, :], mask=q_mask[:, None], other=0.0)

    lse_m = tl.load(lse_ptr + q_head * stride_lse_h + tok_q, mask=q_mask, other=-float("inf"))
    delta_m = tl.load(delta_ptr + q_head * stride_delta_h + tok_q, mask=q_mask, other=0.0)

    dq0 = tl.zeros([BLOCK_M, D_CHUNK], dtype=tl.float32)
    dq1 = tl.zeros([BLOCK_M, D_CHUNK], dtype=tl.float32)
    dq2 = tl.zeros([BLOCK_M, D_CHUNK], dtype=tl.float32)
    dq3 = tl.zeros([BLOCK_M, D_CHUNK], dtype=tl.float32)

    k_base = k_ptr + doc_start * stride_k_t + kv_head * stride_k_h
    v_base = v_ptr + doc_start * stride_v_t + kv_head * stride_v_h
    q_end = tl.minimum(q_start + BLOCK_M, doc_len)
    full_end = (q_start // BLOCK_N) * BLOCK_N

    for kv_start in range(0, full_end, BLOCK_N):
        offs_n = kv_start + offs_n_base
        k_ptrs = k_base + offs_n[:, None].to(tl.int64) * stride_k_t + offs_d[None, :]
        v_ptrs = v_base + offs_n[:, None].to(tl.int64) * stride_v_t + offs_d[None, :]

        k0 = tl.load(k_ptrs + 0 * D_CHUNK)
        k1 = tl.load(k_ptrs + 1 * D_CHUNK)
        k2 = tl.load(k_ptrs + 2 * D_CHUNK)
        k3 = tl.load(k_ptrs + 3 * D_CHUNK)

        qk = tl.dot(q0, tl.trans(k0))
        qk += tl.dot(q1, tl.trans(k1))
        qk += tl.dot(q2, tl.trans(k2))
        qk += tl.dot(q3, tl.trans(k3))

        p = tl.math.exp2(qk * qk_scale - lse_m[:, None])

        dp = tl.dot(do0, tl.trans(tl.load(v_ptrs + 0 * D_CHUNK)))
        dp += tl.dot(do1, tl.trans(tl.load(v_ptrs + 1 * D_CHUNK)))
        dp += tl.dot(do2, tl.trans(tl.load(v_ptrs + 2 * D_CHUNK)))
        dp += tl.dot(do3, tl.trans(tl.load(v_ptrs + 3 * D_CHUNK)))

        ds = (p * (dp - delta_m[:, None])).to(q0.dtype)
        dq0 += tl.dot(ds, k0)
        dq1 += tl.dot(ds, k1)
        dq2 += tl.dot(ds, k2)
        dq3 += tl.dot(ds, k3)

    for kv_start in range(full_end, q_end, BLOCK_N):
        offs_n = kv_start + offs_n_base
        kv_mask = offs_n < doc_len
        k_ptrs = k_base + offs_n[:, None].to(tl.int64) * stride_k_t + offs_d[None, :]
        v_ptrs = v_base + offs_n[:, None].to(tl.int64) * stride_v_t + offs_d[None, :]

        k0 = tl.load(k_ptrs + 0 * D_CHUNK, mask=kv_mask[:, None], other=0.0)
        k1 = tl.load(k_ptrs + 1 * D_CHUNK, mask=kv_mask[:, None], other=0.0)
        k2 = tl.load(k_ptrs + 2 * D_CHUNK, mask=kv_mask[:, None], other=0.0)
        k3 = tl.load(k_ptrs + 3 * D_CHUNK, mask=kv_mask[:, None], other=0.0)

        qk = tl.dot(q0, tl.trans(k0))
        qk += tl.dot(q1, tl.trans(k1))
        qk += tl.dot(q2, tl.trans(k2))
        qk += tl.dot(q3, tl.trans(k3))

        causal_mask = (q_mask[:, None] & kv_mask[None, :]) & (offs_m[:, None] >= offs_n[None, :])
        p = tl.where(causal_mask, tl.math.exp2(qk * qk_scale - lse_m[:, None]), 0.0)

        dp = tl.dot(do0, tl.trans(tl.load(v_ptrs + 0 * D_CHUNK, mask=kv_mask[:, None], other=0.0)))
        dp += tl.dot(do1, tl.trans(tl.load(v_ptrs + 1 * D_CHUNK, mask=kv_mask[:, None], other=0.0)))
        dp += tl.dot(do2, tl.trans(tl.load(v_ptrs + 2 * D_CHUNK, mask=kv_mask[:, None], other=0.0)))
        dp += tl.dot(do3, tl.trans(tl.load(v_ptrs + 3 * D_CHUNK, mask=kv_mask[:, None], other=0.0)))

        ds = tl.where(causal_mask, p * (dp - delta_m[:, None]), 0.0).to(q0.dtype)
        dq0 += tl.dot(ds, k0)
        dq1 += tl.dot(ds, k1)
        dq2 += tl.dot(ds, k2)
        dq3 += tl.dot(ds, k3)

    dq_base = dq_ptr + tok_q[:, None] * stride_dq_t + q_head * stride_dq_h
    out_dtype = dq_ptr.dtype.element_ty
    tl.store(dq_base + 0 * D_CHUNK + offs_d[None, :], (dq0 * sm_scale).to(out_dtype), mask=q_mask[:, None])
    tl.store(dq_base + 1 * D_CHUNK + offs_d[None, :], (dq1 * sm_scale).to(out_dtype), mask=q_mask[:, None])
    tl.store(dq_base + 2 * D_CHUNK + offs_d[None, :], (dq2 * sm_scale).to(out_dtype), mask=q_mask[:, None])
    tl.store(dq_base + 3 * D_CHUNK + offs_d[None, :], (dq3 * sm_scale).to(out_dtype), mask=q_mask[:, None])


@triton.jit(
    do_not_specialize=[
        "stride_q_t",
        "stride_q_h",
        "stride_k_t",
        "stride_k_h",
        "stride_v_t",
        "stride_v_h",
        "stride_do_t",
        "stride_do_h",
        "stride_dk_t",
        "stride_dk_h",
        "stride_dv_t",
        "stride_dv_h",
        "stride_lse_h",
        "stride_delta_h",
        "sm_scale",
        "qk_scale",
    ]
)
def _wide_flash_bwd_dkdv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    dk_ptr,
    dv_ptr,
    cu_seqlens_ptr,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_k_h,
    stride_v_t,
    stride_v_h,
    stride_do_t,
    stride_do_h,
    stride_dk_t,
    stride_dk_h,
    stride_dv_t,
    stride_dv_h,
    stride_lse_h,
    stride_delta_h,
    sm_scale,
    qk_scale,
    H_kv: tl.constexpr,
    G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D_CHUNK: tl.constexpr,
):
    kv_block = tl.program_id(0)
    bh = tl.program_id(1)
    doc_idx = bh // H_kv
    kv_head = bh % H_kv

    doc_start = tl.load(cu_seqlens_ptr + doc_idx).to(tl.int64)
    doc_end = tl.load(cu_seqlens_ptr + doc_idx + 1).to(tl.int64)
    doc_len = (doc_end - doc_start).to(tl.int32)
    kv_start = kv_block * BLOCK_N
    if kv_start >= doc_len:
        return

    offs_n = kv_start + tl.arange(0, BLOCK_N)
    offs_m_base = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D_CHUNK)
    kv_mask = offs_n < doc_len

    tok_kv = doc_start + offs_n.to(tl.int64)
    k_base = k_ptr + tok_kv[:, None] * stride_k_t + kv_head * stride_k_h
    v_base = v_ptr + tok_kv[:, None] * stride_v_t + kv_head * stride_v_h

    k0 = tl.load(k_base + 0 * D_CHUNK + offs_d[None, :], mask=kv_mask[:, None], other=0.0)
    k1 = tl.load(k_base + 1 * D_CHUNK + offs_d[None, :], mask=kv_mask[:, None], other=0.0)
    k2 = tl.load(k_base + 2 * D_CHUNK + offs_d[None, :], mask=kv_mask[:, None], other=0.0)
    k3 = tl.load(k_base + 3 * D_CHUNK + offs_d[None, :], mask=kv_mask[:, None], other=0.0)

    v0 = tl.load(v_base + 0 * D_CHUNK + offs_d[None, :], mask=kv_mask[:, None], other=0.0)
    v1 = tl.load(v_base + 1 * D_CHUNK + offs_d[None, :], mask=kv_mask[:, None], other=0.0)
    v2 = tl.load(v_base + 2 * D_CHUNK + offs_d[None, :], mask=kv_mask[:, None], other=0.0)
    v3 = tl.load(v_base + 3 * D_CHUNK + offs_d[None, :], mask=kv_mask[:, None], other=0.0)

    dk0 = tl.zeros([BLOCK_N, D_CHUNK], dtype=tl.float32)
    dk1 = tl.zeros([BLOCK_N, D_CHUNK], dtype=tl.float32)
    dk2 = tl.zeros([BLOCK_N, D_CHUNK], dtype=tl.float32)
    dk3 = tl.zeros([BLOCK_N, D_CHUNK], dtype=tl.float32)

    dv0 = tl.zeros([BLOCK_N, D_CHUNK], dtype=tl.float32)
    dv1 = tl.zeros([BLOCK_N, D_CHUNK], dtype=tl.float32)
    dv2 = tl.zeros([BLOCK_N, D_CHUNK], dtype=tl.float32)
    dv3 = tl.zeros([BLOCK_N, D_CHUNK], dtype=tl.float32)

    kT0 = tl.trans(k0)
    kT1 = tl.trans(k1)
    kT2 = tl.trans(k2)
    kT3 = tl.trans(k3)
    vT0 = tl.trans(v0)
    vT1 = tl.trans(v1)
    vT2 = tl.trans(v2)
    vT3 = tl.trans(v3)

    q_diag_start = (kv_start // BLOCK_M) * BLOCK_M
    kv_end = tl.minimum(kv_start + BLOCK_N, doc_len)
    # Blocks starting strictly after the last KV token in this tile have no causal boundary inside them.
    full_q_start = tl.cdiv(kv_end, BLOCK_M) * BLOCK_M

    for g in range(G):
        q_head = kv_head * G + g
        q_head_base = q_ptr + doc_start * stride_q_t + q_head * stride_q_h
        do_head_base = do_ptr + doc_start * stride_do_t + q_head * stride_do_h
        lse_head_base = lse_ptr + q_head * stride_lse_h + doc_start
        delta_head_base = delta_ptr + q_head * stride_delta_h + doc_start

        diag_hi = tl.minimum(full_q_start, doc_len)
        for q_start in range(q_diag_start, diag_hi, BLOCK_M):
            offs_m = q_start + offs_m_base
            q_mask = offs_m < doc_len
            q_ptrs = q_head_base + offs_m[:, None].to(tl.int64) * stride_q_t + offs_d[None, :]
            do_ptrs = do_head_base + offs_m[:, None].to(tl.int64) * stride_do_t + offs_d[None, :]

            q0 = tl.load(q_ptrs + 0 * D_CHUNK, mask=q_mask[:, None], other=0.0)
            q1 = tl.load(q_ptrs + 1 * D_CHUNK, mask=q_mask[:, None], other=0.0)
            q2 = tl.load(q_ptrs + 2 * D_CHUNK, mask=q_mask[:, None], other=0.0)
            q3 = tl.load(q_ptrs + 3 * D_CHUNK, mask=q_mask[:, None], other=0.0)

            do0 = tl.load(do_ptrs + 0 * D_CHUNK, mask=q_mask[:, None], other=0.0)
            do1 = tl.load(do_ptrs + 1 * D_CHUNK, mask=q_mask[:, None], other=0.0)
            do2 = tl.load(do_ptrs + 2 * D_CHUNK, mask=q_mask[:, None], other=0.0)
            do3 = tl.load(do_ptrs + 3 * D_CHUNK, mask=q_mask[:, None], other=0.0)

            lse_m = tl.load(lse_head_base + offs_m.to(tl.int64), mask=q_mask, other=-float("inf"))
            delta_m = tl.load(delta_head_base + offs_m.to(tl.int64), mask=q_mask, other=0.0)

            qk = tl.dot(q0, kT0)
            qk += tl.dot(q1, kT1)
            qk += tl.dot(q2, kT2)
            qk += tl.dot(q3, kT3)

            causal_mask = (q_mask[:, None] & kv_mask[None, :]) & (offs_m[:, None] >= offs_n[None, :])
            p = tl.where(causal_mask, tl.math.exp2(qk * qk_scale - lse_m[:, None]), 0.0)
            pT = tl.trans(p.to(q0.dtype))
            dv0 += tl.dot(pT, do0)
            dv1 += tl.dot(pT, do1)
            dv2 += tl.dot(pT, do2)
            dv3 += tl.dot(pT, do3)

            dp = tl.dot(do0, vT0)
            dp += tl.dot(do1, vT1)
            dp += tl.dot(do2, vT2)
            dp += tl.dot(do3, vT3)

            ds = tl.where(causal_mask, p * (dp - delta_m[:, None]), 0.0)
            dsT = tl.trans(ds.to(q0.dtype))
            dk0 += tl.dot(dsT, q0)
            dk1 += tl.dot(dsT, q1)
            dk2 += tl.dot(dsT, q2)
            dk3 += tl.dot(dsT, q3)

        for q_start in range(full_q_start, doc_len, BLOCK_M):
            offs_m = q_start + offs_m_base
            q_mask = offs_m < doc_len
            q_ptrs = q_head_base + offs_m[:, None].to(tl.int64) * stride_q_t + offs_d[None, :]
            do_ptrs = do_head_base + offs_m[:, None].to(tl.int64) * stride_do_t + offs_d[None, :]

            q0 = tl.load(q_ptrs + 0 * D_CHUNK, mask=q_mask[:, None], other=0.0)
            q1 = tl.load(q_ptrs + 1 * D_CHUNK, mask=q_mask[:, None], other=0.0)
            q2 = tl.load(q_ptrs + 2 * D_CHUNK, mask=q_mask[:, None], other=0.0)
            q3 = tl.load(q_ptrs + 3 * D_CHUNK, mask=q_mask[:, None], other=0.0)

            do0 = tl.load(do_ptrs + 0 * D_CHUNK, mask=q_mask[:, None], other=0.0)
            do1 = tl.load(do_ptrs + 1 * D_CHUNK, mask=q_mask[:, None], other=0.0)
            do2 = tl.load(do_ptrs + 2 * D_CHUNK, mask=q_mask[:, None], other=0.0)
            do3 = tl.load(do_ptrs + 3 * D_CHUNK, mask=q_mask[:, None], other=0.0)

            lse_m = tl.load(lse_head_base + offs_m.to(tl.int64), mask=q_mask, other=-float("inf"))
            delta_m = tl.load(delta_head_base + offs_m.to(tl.int64), mask=q_mask, other=0.0)

            qk = tl.dot(q0, kT0)
            qk += tl.dot(q1, kT1)
            qk += tl.dot(q2, kT2)
            qk += tl.dot(q3, kT3)

            valid_mask = q_mask[:, None] & kv_mask[None, :]
            p = tl.where(valid_mask, tl.math.exp2(qk * qk_scale - lse_m[:, None]), 0.0)
            pT = tl.trans(p.to(q0.dtype))
            dv0 += tl.dot(pT, do0)
            dv1 += tl.dot(pT, do1)
            dv2 += tl.dot(pT, do2)
            dv3 += tl.dot(pT, do3)

            dp = tl.dot(do0, vT0)
            dp += tl.dot(do1, vT1)
            dp += tl.dot(do2, vT2)
            dp += tl.dot(do3, vT3)

            ds = tl.where(valid_mask, p * (dp - delta_m[:, None]), 0.0)
            dsT = tl.trans(ds.to(q0.dtype))
            dk0 += tl.dot(dsT, q0)
            dk1 += tl.dot(dsT, q1)
            dk2 += tl.dot(dsT, q2)
            dk3 += tl.dot(dsT, q3)

    out_dtype = dk_ptr.dtype.element_ty
    dk_base = dk_ptr + tok_kv[:, None] * stride_dk_t + kv_head * stride_dk_h
    dv_base = dv_ptr + tok_kv[:, None] * stride_dv_t + kv_head * stride_dv_h

    tl.store(dk_base + 0 * D_CHUNK + offs_d[None, :], (dk0 * sm_scale).to(out_dtype), mask=kv_mask[:, None])
    tl.store(dk_base + 1 * D_CHUNK + offs_d[None, :], (dk1 * sm_scale).to(out_dtype), mask=kv_mask[:, None])
    tl.store(dk_base + 2 * D_CHUNK + offs_d[None, :], (dk2 * sm_scale).to(out_dtype), mask=kv_mask[:, None])
    tl.store(dk_base + 3 * D_CHUNK + offs_d[None, :], (dk3 * sm_scale).to(out_dtype), mask=kv_mask[:, None])

    tl.store(dv_base + 0 * D_CHUNK + offs_d[None, :], dv0.to(out_dtype), mask=kv_mask[:, None])
    tl.store(dv_base + 1 * D_CHUNK + offs_d[None, :], dv1.to(out_dtype), mask=kv_mask[:, None])
    tl.store(dv_base + 2 * D_CHUNK + offs_d[None, :], dv2.to(out_dtype), mask=kv_mask[:, None])
    tl.store(dv_base + 3 * D_CHUNK + offs_d[None, :], dv3.to(out_dtype), mask=kv_mask[:, None])


def _validate_wide_flash_shapes(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor
) -> tuple[int, int, int, int]:
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(f"Expected 3D [T, H, D] tensors, got {q.shape}, {k.shape}, {v.shape}")
    total_t, h_q, head_dim = q.shape
    h_kv = k.shape[1]
    if head_dim != WIDE_FLASH_HEAD_DIM or k.shape[-1] != WIDE_FLASH_HEAD_DIM or v.shape[-1] != WIDE_FLASH_HEAD_DIM:
        raise ValueError(f"Wide flash expects head_dim={WIDE_FLASH_HEAD_DIM}, got {head_dim}, {k.shape[-1]}, {v.shape[-1]}")
    if k.shape[0] != total_t or v.shape[0] != total_t or v.shape[1] != h_kv:
        raise ValueError(f"Incompatible K/V shapes {k.shape}, {v.shape} for Q shape {q.shape}")
    if h_q % h_kv != 0:
        raise ValueError(f"Expected H_q divisible by H_kv, got {h_q} and {h_kv}")
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
        raise ValueError(f"Expected 1D cu_seqlens with >=2 elements, got {cu_seqlens.shape}")
    return total_t, h_q, h_kv, h_q // h_kv


class WideFlashAttentionFunction(torch.autograd.Function):
    """Split-D causal/varlen FlashAttention for head_dim=512 with native GQA and zero-atomic backward."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_len: int,
        sm_scale: float,
    ) -> torch.Tensor:
        q = q if q.is_contiguous() else q.contiguous()
        k = k if k.is_contiguous() else k.contiguous()
        v = v if v.is_contiguous() else v.contiguous()
        cu_i32 = cu_seqlens if cu_seqlens.dtype == torch.int32 else cu_seqlens.to(torch.int32)
        total_t, h_q, h_kv, group = _validate_wide_flash_shapes(q, k, v, cu_i32)

        num_docs = cu_i32.numel() - 1
        out = torch.empty_like(q)
        lse = torch.empty((h_q, total_t), device=q.device, dtype=torch.float32)
        if total_t == 0 or max_len <= 0:
            ctx.save_for_backward(q, k, v, out, lse, cu_i32)
            ctx.max_len = 0
            ctx.sm_scale = float(sm_scale)
            ctx.h_q = h_q
            ctx.h_kv = h_kv
            ctx.group = group
            return out
        block_m, block_n = 64, 64
        grid = (triton.cdiv(max_len, block_m), num_docs * h_q)
        qk_scale = float(sm_scale) * _RCP_LN2
        _wide_flash_fwd_kernel[grid](
            q,
            k,
            v,
            out,
            lse,
            cu_i32,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            out.stride(0),
            out.stride(1),
            lse.stride(0),
            float(sm_scale),
            qk_scale,
            H_q=h_q,
            H_kv=h_kv,
            G=group,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            D_CHUNK=_D_CHUNK,
            num_warps=8,
            num_stages=2,
        )
        ctx.save_for_backward(q, k, v, out, lse, cu_i32)
        ctx.max_len = int(max_len)
        ctx.sm_scale = float(sm_scale)
        ctx.h_q = h_q
        ctx.h_kv = h_kv
        ctx.group = group
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, out, lse, cu_i32 = ctx.saved_tensors
        if not any(ctx.needs_input_grad[:3]):
            return None, None, None, None, None, None

        grad_out = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        total_t, h_q, h_kv, group = q.shape[0], ctx.h_q, ctx.h_kv, ctx.group
        if total_t == 0 or ctx.max_len <= 0:
            return (
                torch.zeros_like(q) if ctx.needs_input_grad[0] else None,
                torch.zeros_like(k) if ctx.needs_input_grad[1] else None,
                torch.zeros_like(v) if ctx.needs_input_grad[2] else None,
                None,
                None,
                None,
            )
        num_docs = cu_i32.numel() - 1
        sm_scale = ctx.sm_scale
        qk_scale = sm_scale * _RCP_LN2

        delta = torch.empty((h_q, total_t), device=q.device, dtype=torch.float32)
        _wide_flash_bwd_preprocess_kernel[(total_t, h_q)](
            out,
            grad_out,
            delta,
            out.stride(0),
            out.stride(1),
            grad_out.stride(0),
            grad_out.stride(1),
            delta.stride(0),
            H_q=h_q,
            BLOCK_D=WIDE_FLASH_HEAD_DIM,
            num_warps=4,
        )

        if ctx.needs_input_grad[0]:
            dq = torch.empty_like(q)
            dq_block_m, dq_block_n = 32, 64
            _wide_flash_bwd_dq_kernel[(triton.cdiv(ctx.max_len, dq_block_m), num_docs * h_q)](
                q,
                k,
                v,
                grad_out,
                lse,
                delta,
                dq,
                cu_i32,
                q.stride(0),
                q.stride(1),
                k.stride(0),
                k.stride(1),
                v.stride(0),
                v.stride(1),
                grad_out.stride(0),
                grad_out.stride(1),
                dq.stride(0),
                dq.stride(1),
                lse.stride(0),
                delta.stride(0),
                sm_scale,
                qk_scale,
                H_q=h_q,
                G=group,
                BLOCK_M=dq_block_m,
                BLOCK_N=dq_block_n,
                D_CHUNK=_D_CHUNK,
                num_warps=8,
                num_stages=2,
            )
        else:
            dq = None

        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            dk = torch.empty_like(k)
            dv = torch.empty_like(v)
            dk_block_m, dk_block_n = 32, 32
            _wide_flash_bwd_dkdv_kernel[(triton.cdiv(ctx.max_len, dk_block_n), num_docs * h_kv)](
                q,
                k,
                v,
                grad_out,
                lse,
                delta,
                dk,
                dv,
                cu_i32,
                q.stride(0),
                q.stride(1),
                k.stride(0),
                k.stride(1),
                v.stride(0),
                v.stride(1),
                grad_out.stride(0),
                grad_out.stride(1),
                dk.stride(0),
                dk.stride(1),
                dv.stride(0),
                dv.stride(1),
                lse.stride(0),
                delta.stride(0),
                sm_scale,
                qk_scale,
                H_kv=h_kv,
                G=group,
                BLOCK_M=dk_block_m,
                BLOCK_N=dk_block_n,
                D_CHUNK=_D_CHUNK,
                num_warps=8,
                num_stages=1,
            )
        else:
            dk = dv = None

        return dq, dk if ctx.needs_input_grad[1] else None, dv if ctx.needs_input_grad[2] else None, None, None, None


def wide_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    documents: tuple[torch.Tensor, int],
    scaling: float | None = None,
) -> torch.Tensor:
    """Split-D causal/varlen attention with native GQA for ``[B, H, S, 512]`` returning ``[B, S, H, 512]``."""
    batch, heads, seq, dim = query.shape
    cu_seqlens, max_len = documents
    sm_scale = (dim**-0.5) if scaling is None else float(scaling)
    query, key, value = to_autocast_dtype(query, key, value)
    if not query.is_cuda or math.isnan(sm_scale):
        raise ValueError("wide_flash_attention requires CUDA tensors and finite scaling")
    q = query.transpose(1, 2).reshape(batch * seq, heads, dim).contiguous()
    k = key.transpose(1, 2).reshape(batch * seq, key.shape[1], dim).contiguous()
    v = value.transpose(1, 2).reshape(batch * seq, value.shape[1], dim).contiguous()
    with torch.autocast(query.device.type, enabled=False):
        out = WideFlashAttentionFunction.apply(q, k, v, cu_seqlens, max_len, sm_scale)
    return out.view(batch, seq, heads, dim)


def warm_wide_flash_kernels(head_configs, *, dtype: torch.dtype, device: torch.device) -> None:
    """Compile forward and backward split-D kernels once per ``(H_q, H_kv, dtype)`` ahead of EP collectives."""
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return
    seen: set[tuple[int, int]] = set()
    seq = 128
    cu = torch.tensor([0, seq], device=device, dtype=torch.int32)
    for call in head_configs:
        if call.head_dim != WIDE_FLASH_HEAD_DIM or call.v_head_dim != WIDE_FLASH_HEAD_DIM:
            continue
        geom = (call.heads, call.kv_heads)
        if geom in seen:
            continue
        seen.add(geom)
        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
        ):
                q = torch.zeros((1, call.heads, seq, WIDE_FLASH_HEAD_DIM), device=device, dtype=dtype, requires_grad=True)
                k = torch.zeros((1, call.kv_heads, seq, WIDE_FLASH_HEAD_DIM), device=device, dtype=dtype, requires_grad=True)
                v = torch.zeros((1, call.kv_heads, seq, WIDE_FLASH_HEAD_DIM), device=device, dtype=dtype, requires_grad=True)
                out = wide_flash_attention(q, k, v, (cu, seq), call.scaling)
                torch.autograd.grad(out.sum(), (q, k, v))
