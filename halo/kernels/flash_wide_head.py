"""Hopper SM90a (Triton 3.6 TMA) causal/varlen FlashAttention for head_dim=512 with native GQA."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from halo.kernels.fp32_matmul import to_autocast_dtype

WIDE_FLASH_HEAD_DIM = 512
_D_HALF = 256
_RCP_LN2 = 1.4426950408889634


def _ensure_tma_allocator() -> None:
    def _alloc_fn(size: int, align: int, _stream: int | None) -> torch.Tensor:
        return torch.empty(size, dtype=torch.int8, device="cuda")

    if hasattr(triton, "set_allocator"):
        triton.set_allocator(_alloc_fn)


def _prep_bshd_view(x: torch.Tensor, batch: int, seq: int, heads: int, dim: int) -> torch.Tensor:
    xt = x.transpose(1, 2)
    if xt.is_contiguous():
        return xt.view(batch * seq, heads, dim)
    if batch == 1 and xt.stride(-1) == 1:
        return xt.view(seq, heads, dim)
    return xt.contiguous().view(batch * seq, heads, dim)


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
        "qk_scale",
    ]
)
def _d512_fwd_tma_head_kernel(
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
    qk_scale,
    H_q: tl.constexpr,
    G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D_CHUNK: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    bh = tl.program_id(0)
    q_block = tl.num_programs(1) - 1 - tl.program_id(1)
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
    q_mask = offs_m < doc_len
    offs_d = tl.arange(0, D_CHUNK)
    q_ptrs = q_ptr + (doc_start + offs_m[:, None].to(tl.int64)) * stride_q_t + q_head * stride_q_h + offs_d[None, :]
    q0 = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)
    q1 = tl.load(q_ptrs + D_CHUNK, mask=q_mask[:, None], other=0.0)

    k_desc = tl.make_tensor_descriptor(
        k_ptr + doc_start * stride_k_t + kv_head * stride_k_h,
        shape=[doc_len, 512],
        strides=[stride_k_t, 1],
        block_shape=[BLOCK_N, D_CHUNK],
    )
    v_desc = tl.make_tensor_descriptor(
        v_ptr + doc_start * stride_v_t + kv_head * stride_v_h,
        shape=[doc_len, 512],
        strides=[stride_v_t, 1],
        block_shape=[BLOCK_N, D_CHUNK],
    )
    o_desc = tl.make_tensor_descriptor(
        o_ptr + doc_start * stride_o_t + q_head * stride_o_h,
        shape=[doc_len, 512],
        strides=[stride_o_t, 1],
        block_shape=[BLOCK_M, D_CHUNK],
    )

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_M, D_CHUNK], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_M, D_CHUNK], dtype=tl.float32)

    q_end = tl.minimum(q_start + BLOCK_M, doc_len)
    full_end = (q_start // BLOCK_N) * BLOCK_N
    offs_n_base = tl.arange(0, BLOCK_N)

    for kv_start in tl.range(0, full_end, BLOCK_N, num_stages=NUM_STAGES):
        qk = tl.dot(q0, tl.trans(k_desc.load([kv_start, 0])))
        qk += tl.dot(q1, tl.trans(k_desc.load([kv_start, D_CHUNK])))
        qk = qk * qk_scale
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

        p_cast = p.to(q0.dtype)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_cast, v_desc.load([kv_start, 0]))
        acc1 = acc1 * alpha[:, None] + tl.dot(p_cast, v_desc.load([kv_start, D_CHUNK]))

    for kv_start in tl.range(full_end, q_end, BLOCK_N, num_stages=1):
        offs_n = kv_start + offs_n_base
        qk = tl.dot(q0, tl.trans(k_desc.load([kv_start, 0])))
        qk += tl.dot(q1, tl.trans(k_desc.load([kv_start, D_CHUNK])))
        causal_mask = (offs_n[None, :] < doc_len) & (offs_m[:, None] >= offs_n[None, :])
        qk = tl.where(causal_mask, qk * qk_scale, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.where(m_ij > -float("inf"), tl.math.exp2(m_i - m_ij), 0.0)
        p = tl.where(causal_mask, tl.math.exp2(qk - m_ij[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

        p_cast = p.to(q0.dtype)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_cast, v_desc.load([kv_start, 0]))
        acc1 = acc1 * alpha[:, None] + tl.dot(p_cast, v_desc.load([kv_start, D_CHUNK]))

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_dtype = o_ptr.dtype.element_ty
    o_desc.store([q_start, 0], (acc0 * inv_l[:, None]).to(out_dtype))
    o_desc.store([q_start, D_CHUNK], (acc1 * inv_l[:, None]).to(out_dtype))

    lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), -float("inf"))
    tl.store(lse_ptr + q_head * stride_lse_h + (doc_start + offs_m.to(tl.int64)), lse, mask=q_mask)


@triton.jit(
    do_not_specialize=[
        "stride_o_t",
        "stride_o_h",
        "stride_do_t",
        "stride_do_h",
        "stride_delta_h",
        "total_t",
    ]
)
def _d512_bwd_preprocess_kernel(
    o_ptr,
    do_ptr,
    delta_ptr,
    stride_o_t,
    stride_o_h,
    stride_do_t,
    stride_do_h,
    stride_delta_h,
    total_t,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t_block = tl.program_id(0)
    h = tl.program_id(1)
    offs_t = t_block * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = offs_t < total_t
    offs_d = tl.arange(0, BLOCK_D)
    o = tl.load(
        o_ptr + offs_t[:, None].to(tl.int64) * stride_o_t + h * stride_o_h + offs_d[None, :],
        mask=t_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    do = tl.load(
        do_ptr + offs_t[:, None].to(tl.int64) * stride_do_t + h * stride_do_h + offs_d[None, :],
        mask=t_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    tl.store(delta_ptr + h * stride_delta_h + offs_t.to(tl.int64), tl.sum(o * do, axis=1), mask=t_mask)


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
def _d512_bwd_dq_tma_kernel(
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
    NUM_STAGES: tl.constexpr,
):
    bh = tl.program_id(0)
    q_block = tl.num_programs(1) - 1 - tl.program_id(1)
    doc_idx = bh // H_q
    q_head = bh % H_q
    kv_head = q_head // G

    doc_start = tl.load(cu_seqlens_ptr + doc_idx).to(tl.int64)
    doc_end = tl.load(cu_seqlens_ptr + doc_idx + 1).to(tl.int64)
    doc_len = (doc_end - doc_start).to(tl.int32)
    q_start = q_block * BLOCK_M
    if q_start >= doc_len:
        return

    q_desc = tl.make_tensor_descriptor(
        q_ptr + doc_start * stride_q_t + q_head * stride_q_h,
        shape=[doc_len, 512],
        strides=[stride_q_t, 1],
        block_shape=[BLOCK_M, D_CHUNK],
    )
    do_desc = tl.make_tensor_descriptor(
        do_ptr + doc_start * stride_do_t + q_head * stride_do_h,
        shape=[doc_len, 512],
        strides=[stride_do_t, 1],
        block_shape=[BLOCK_M, D_CHUNK],
    )
    dq_desc = tl.make_tensor_descriptor(
        dq_ptr + doc_start * stride_dq_t + q_head * stride_dq_h,
        shape=[doc_len, 512],
        strides=[stride_dq_t, 1],
        block_shape=[BLOCK_M, D_CHUNK],
    )
    k_desc = tl.make_tensor_descriptor(
        k_ptr + doc_start * stride_k_t + kv_head * stride_k_h,
        shape=[doc_len, 512],
        strides=[stride_k_t, 1],
        block_shape=[BLOCK_N, D_CHUNK],
    )
    v_desc = tl.make_tensor_descriptor(
        v_ptr + doc_start * stride_v_t + kv_head * stride_v_h,
        shape=[doc_len, 512],
        strides=[stride_v_t, 1],
        block_shape=[BLOCK_N, D_CHUNK],
    )

    offs_m = q_start + tl.arange(0, BLOCK_M)
    q_mask = offs_m < doc_len
    tok_q = doc_start + offs_m.to(tl.int64)
    lse_m = tl.load(lse_ptr + q_head * stride_lse_h + tok_q, mask=q_mask, other=float("inf"))
    delta_m = tl.load(delta_ptr + q_head * stride_delta_h + tok_q, mask=q_mask, other=0.0)

    dq0 = tl.zeros([BLOCK_M, D_CHUNK], dtype=tl.float32)
    dq1 = tl.zeros([BLOCK_M, D_CHUNK], dtype=tl.float32)

    q_end = tl.minimum(q_start + BLOCK_M, doc_len)
    full_end = (q_start // BLOCK_N) * BLOCK_N
    offs_n_base = tl.arange(0, BLOCK_N)
    dtype_q = q_ptr.dtype.element_ty

    for kv_start in tl.range(0, full_end, BLOCK_N, num_stages=NUM_STAGES):
        qk = tl.dot(q_desc.load([q_start, 0]), tl.trans(k_desc.load([kv_start, 0])))
        qk += tl.dot(q_desc.load([q_start, D_CHUNK]), tl.trans(k_desc.load([kv_start, D_CHUNK])))
        p = tl.math.exp2(qk * qk_scale - lse_m[:, None])

        dp = tl.dot(do_desc.load([q_start, 0]), tl.trans(v_desc.load([kv_start, 0])))
        dp += tl.dot(do_desc.load([q_start, D_CHUNK]), tl.trans(v_desc.load([kv_start, D_CHUNK])))
        ds = (p * (dp - delta_m[:, None])).to(dtype_q)
        dq0 += tl.dot(ds, k_desc.load([kv_start, 0]))
        dq1 += tl.dot(ds, k_desc.load([kv_start, D_CHUNK]))

    for kv_start in tl.range(full_end, q_end, BLOCK_N, num_stages=1):
        offs_n = kv_start + offs_n_base
        qk = tl.dot(q_desc.load([q_start, 0]), tl.trans(k_desc.load([kv_start, 0])))
        qk += tl.dot(q_desc.load([q_start, D_CHUNK]), tl.trans(k_desc.load([kv_start, D_CHUNK])))
        causal_mask = (q_mask[:, None] & (offs_n[None, :] < doc_len)) & (offs_m[:, None] >= offs_n[None, :])
        p = tl.where(causal_mask, tl.math.exp2(qk * qk_scale - lse_m[:, None]), 0.0)

        dp = tl.dot(do_desc.load([q_start, 0]), tl.trans(v_desc.load([kv_start, 0])))
        dp += tl.dot(do_desc.load([q_start, D_CHUNK]), tl.trans(v_desc.load([kv_start, D_CHUNK])))
        ds = tl.where(causal_mask, p * (dp - delta_m[:, None]), 0.0).to(dtype_q)
        dq0 += tl.dot(ds, k_desc.load([kv_start, 0]))
        dq1 += tl.dot(ds, k_desc.load([kv_start, D_CHUNK]))

    out_dtype = dq_ptr.dtype.element_ty
    dq_desc.store([q_start, 0], (dq0 * sm_scale).to(out_dtype))
    dq_desc.store([q_start, D_CHUNK], (dq1 * sm_scale).to(out_dtype))


@triton.jit(
    do_not_specialize=[
        "stride_q_t",
        "stride_q_h",
        "stride_k_t",
        "stride_k_h",
        "stride_do_t",
        "stride_do_h",
        "stride_dv_t",
        "stride_dv_g",
        "stride_lse_h",
        "qk_scale",
    ]
)
def _d512_bwd_dv_tma_kernel(
    q_ptr,
    k_ptr,
    do_ptr,
    lse_ptr,
    dv_out_ptr,
    cu_seqlens_ptr,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_k_h,
    stride_do_t,
    stride_do_h,
    stride_dv_t,
    stride_dv_g,
    stride_lse_h,
    qk_scale,
    H_kv: tl.constexpr,
    G: tl.constexpr,
    G_SUB: tl.constexpr,
    N_GROUPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D_CHUNK: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    bh_g = tl.program_id(0)
    kv_block = tl.program_id(1)
    grp_idx = bh_g % N_GROUPS
    bh_kv = bh_g // N_GROUPS
    doc_idx = bh_kv // H_kv
    kv_head = bh_kv % H_kv

    doc_start = tl.load(cu_seqlens_ptr + doc_idx).to(tl.int64)
    doc_end = tl.load(cu_seqlens_ptr + doc_idx + 1).to(tl.int64)
    doc_len = (doc_end - doc_start).to(tl.int32)
    kv_start = kv_block * BLOCK_N
    if kv_start >= doc_len:
        return

    k_desc = tl.make_tensor_descriptor(
        k_ptr + doc_start * stride_k_t + kv_head * stride_k_h,
        shape=[doc_len, 512],
        strides=[stride_k_t, 1],
        block_shape=[BLOCK_N, D_CHUNK],
    )
    out_slot = kv_head * N_GROUPS + grp_idx
    dv_desc = tl.make_tensor_descriptor(
        dv_out_ptr + doc_start * stride_dv_t + out_slot * stride_dv_g,
        shape=[doc_len, 512],
        strides=[stride_dv_t, 1],
        block_shape=[BLOCK_N, D_CHUNK],
    )

    kT0 = tl.trans(k_desc.load([kv_start, 0]))
    kT1 = tl.trans(k_desc.load([kv_start, D_CHUNK]))
    dv0 = tl.zeros([BLOCK_N, D_CHUNK], dtype=tl.float32)
    dv1 = tl.zeros([BLOCK_N, D_CHUNK], dtype=tl.float32)

    offs_n = kv_start + tl.arange(0, BLOCK_N)
    kv_mask = offs_n < doc_len
    q_diag_start = (kv_start // BLOCK_M) * BLOCK_M
    kv_end = tl.minimum(kv_start + BLOCK_N, doc_len)
    full_q_start = tl.cdiv(kv_end, BLOCK_M) * BLOCK_M
    diag_hi = tl.minimum(full_q_start, doc_len)
    q_head_base = kv_head * G + grp_idx * G_SUB
    dtype_q = q_ptr.dtype.element_ty

    for g in range(G_SUB):
        q_head = q_head_base + g
        q_desc = tl.make_tensor_descriptor(
            q_ptr + doc_start * stride_q_t + q_head * stride_q_h,
            shape=[doc_len, 512],
            strides=[stride_q_t, 1],
            block_shape=[BLOCK_M, D_CHUNK],
        )
        do_desc = tl.make_tensor_descriptor(
            do_ptr + doc_start * stride_do_t + q_head * stride_do_h,
            shape=[doc_len, 512],
            strides=[stride_do_t, 1],
            block_shape=[BLOCK_M, D_CHUNK],
        )
        for q_start in tl.range(q_diag_start, diag_hi, BLOCK_M, num_stages=1):
            offs_m = q_start + tl.arange(0, BLOCK_M)
            q_mask = offs_m < doc_len
            qk = tl.dot(q_desc.load([q_start, 0]), kT0) + tl.dot(q_desc.load([q_start, D_CHUNK]), kT1)
            lse_m = tl.load(
                lse_ptr + q_head * stride_lse_h + (doc_start + offs_m.to(tl.int64)),
                mask=q_mask,
                other=float("inf"),
            )
            causal_mask = (q_mask[:, None] & kv_mask[None, :]) & (offs_m[:, None] >= offs_n[None, :])
            pT = tl.trans(tl.where(causal_mask, tl.math.exp2(qk * qk_scale - lse_m[:, None]), 0.0).to(dtype_q))
            dv0 += tl.dot(pT, do_desc.load([q_start, 0]))
            dv1 += tl.dot(pT, do_desc.load([q_start, D_CHUNK]))

        for q_start in tl.range(full_q_start, doc_len, BLOCK_M, num_stages=NUM_STAGES):
            offs_m = q_start + tl.arange(0, BLOCK_M)
            q_mask = offs_m < doc_len
            qk = tl.dot(q_desc.load([q_start, 0]), kT0) + tl.dot(q_desc.load([q_start, D_CHUNK]), kT1)
            lse_m = tl.load(
                lse_ptr + q_head * stride_lse_h + (doc_start + offs_m.to(tl.int64)),
                mask=q_mask,
                other=float("inf"),
            )
            pT = tl.trans(tl.math.exp2(qk * qk_scale - lse_m[:, None]).to(dtype_q))
            dv0 += tl.dot(pT, do_desc.load([q_start, 0]))
            dv1 += tl.dot(pT, do_desc.load([q_start, D_CHUNK]))

    out_dtype = dv_out_ptr.dtype.element_ty
    dv_desc.store([kv_start, 0], dv0.to(out_dtype))
    dv_desc.store([kv_start, D_CHUNK], dv1.to(out_dtype))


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
        "stride_dk_g",
        "stride_lse_h",
        "stride_delta_h",
        "sm_scale",
        "qk_scale",
    ]
)
def _d512_bwd_dk_tma_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    dk_out_ptr,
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
    stride_dk_g,
    stride_lse_h,
    stride_delta_h,
    sm_scale,
    qk_scale,
    H_kv: tl.constexpr,
    G: tl.constexpr,
    G_SUB: tl.constexpr,
    N_GROUPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D_CHUNK: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
):
    bh_g = tl.program_id(0)
    kv_block = tl.program_id(1)
    grp_idx = bh_g % N_GROUPS
    bh_kv = bh_g // N_GROUPS
    doc_idx = bh_kv // H_kv
    kv_head = bh_kv % H_kv

    doc_start = tl.load(cu_seqlens_ptr + doc_idx).to(tl.int64)
    doc_end = tl.load(cu_seqlens_ptr + doc_idx + 1).to(tl.int64)
    doc_len = (doc_end - doc_start).to(tl.int32)
    kv_start = kv_block * BLOCK_N
    if kv_start >= doc_len:
        return

    k_desc = tl.make_tensor_descriptor(
        k_ptr + doc_start * stride_k_t + kv_head * stride_k_h,
        shape=[doc_len, 512],
        strides=[stride_k_t, 1],
        block_shape=[BLOCK_N, D_CHUNK],
    )
    out_slot = kv_head * N_GROUPS + grp_idx
    dk_desc = tl.make_tensor_descriptor(
        dk_out_ptr + doc_start * stride_dk_t + out_slot * stride_dk_g,
        shape=[doc_len, 512],
        strides=[stride_dk_t, 1],
        block_shape=[BLOCK_N, D_CHUNK],
    )

    kT0 = tl.trans(k_desc.load([kv_start, 0]))
    kT1 = tl.trans(k_desc.load([kv_start, D_CHUNK]))
    dk0 = tl.zeros([BLOCK_N, D_CHUNK], dtype=tl.float32)
    dk1 = tl.zeros([BLOCK_N, D_CHUNK], dtype=tl.float32)

    offs_n = kv_start + tl.arange(0, BLOCK_N)
    kv_mask = offs_n < doc_len
    offs_d = tl.arange(0, D_CHUNK)
    v_ptrs = v_ptr + (doc_start + offs_n[:, None].to(tl.int64)) * stride_v_t + kv_head * stride_v_h + offs_d[None, :]

    q_diag_start = (kv_start // BLOCK_M) * BLOCK_M
    kv_end = tl.minimum(kv_start + BLOCK_N, doc_len)
    full_q_start = tl.cdiv(kv_end, BLOCK_M) * BLOCK_M
    diag_hi = tl.minimum(full_q_start, doc_len)
    q_head_base = kv_head * G + grp_idx * G_SUB
    dtype_q = q_ptr.dtype.element_ty

    for g in range(G_SUB):
        q_head = q_head_base + g
        q_desc = tl.make_tensor_descriptor(
            q_ptr + doc_start * stride_q_t + q_head * stride_q_h,
            shape=[doc_len, 512],
            strides=[stride_q_t, 1],
            block_shape=[BLOCK_M, D_CHUNK],
        )
        do_desc = tl.make_tensor_descriptor(
            do_ptr + doc_start * stride_do_t + q_head * stride_do_h,
            shape=[doc_len, 512],
            strides=[stride_do_t, 1],
            block_shape=[BLOCK_M, D_CHUNK],
        )
        for q_start in tl.range(q_diag_start, diag_hi, BLOCK_M, num_stages=1):
            offs_m = q_start + tl.arange(0, BLOCK_M)
            q_mask = offs_m < doc_len
            q0 = q_desc.load([q_start, 0])
            q1 = q_desc.load([q_start, D_CHUNK])
            qk = tl.dot(q0, kT0) + tl.dot(q1, kT1)
            tok_q = doc_start + offs_m.to(tl.int64)
            lse_m = tl.load(lse_ptr + q_head * stride_lse_h + tok_q, mask=q_mask, other=float("inf"))
            delta_m = tl.load(delta_ptr + q_head * stride_delta_h + tok_q, mask=q_mask, other=0.0)
            causal_mask = (q_mask[:, None] & kv_mask[None, :]) & (offs_m[:, None] >= offs_n[None, :])
            p = tl.where(causal_mask, tl.math.exp2(qk * qk_scale - lse_m[:, None]), 0.0)
            vT0 = tl.trans(tl.load(v_ptrs, mask=kv_mask[:, None], other=0.0))
            dp = tl.dot(do_desc.load([q_start, 0]), vT0)
            vT1 = tl.trans(tl.load(v_ptrs + D_CHUNK, mask=kv_mask[:, None], other=0.0))
            dp += tl.dot(do_desc.load([q_start, D_CHUNK]), vT1)
            dsT = tl.trans(tl.where(causal_mask, p * (dp - delta_m[:, None]), 0.0).to(dtype_q))
            dk0 += tl.dot(dsT, q0)
            dk1 += tl.dot(dsT, q1)

        for q_start in tl.range(full_q_start, doc_len, BLOCK_M, num_stages=NUM_STAGES):
            offs_m = q_start + tl.arange(0, BLOCK_M)
            q_mask = offs_m < doc_len
            q0 = q_desc.load([q_start, 0])
            q1 = q_desc.load([q_start, D_CHUNK])
            qk = tl.dot(q0, kT0) + tl.dot(q1, kT1)
            tok_q = doc_start + offs_m.to(tl.int64)
            lse_m = tl.load(lse_ptr + q_head * stride_lse_h + tok_q, mask=q_mask, other=float("inf"))
            delta_m = tl.load(delta_ptr + q_head * stride_delta_h + tok_q, mask=q_mask, other=0.0)
            p = tl.math.exp2(qk * qk_scale - lse_m[:, None])
            vT0 = tl.trans(tl.load(v_ptrs, mask=kv_mask[:, None], other=0.0))
            dp = tl.dot(do_desc.load([q_start, 0]), vT0)
            vT1 = tl.trans(tl.load(v_ptrs + D_CHUNK, mask=kv_mask[:, None], other=0.0))
            dp += tl.dot(do_desc.load([q_start, D_CHUNK]), vT1)
            dsT = tl.trans((p * (dp - delta_m[:, None])).to(dtype_q))
            dk0 += tl.dot(dsT, q0)
            dk1 += tl.dot(dsT, q1)

    k_scale = sm_scale if APPLY_SCALE else 1.0
    dk_desc.store([kv_start, 0], (dk0 * k_scale).to(dk_out_ptr.dtype.element_ty))
    dk_desc.store([kv_start, D_CHUNK], (dk1 * k_scale).to(dk_out_ptr.dtype.element_ty))


@triton.jit(
    do_not_specialize=[
        "stride_tmp_t",
        "stride_tmp_g",
        "stride_out_t",
        "stride_out_h",
        "scale",
        "total_t",
    ]
)
def _d512_reduce_kv_single_kernel(
    tmp_ptr,
    out_ptr,
    stride_tmp_t,
    stride_tmp_g,
    stride_out_t,
    stride_out_h,
    scale,
    total_t,
    N_GROUPS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)
    if tok >= total_t:
        return
    offs_d = tl.arange(0, BLOCK_D)
    offs_g = tl.arange(0, N_GROUPS)
    grps = kv_head * N_GROUPS + offs_g
    acc = tl.sum(
        tl.load(tmp_ptr + tok * stride_tmp_t + grps[:, None] * stride_tmp_g + offs_d[None, :]).to(tl.float32),
        axis=0,
    )
    tl.store(out_ptr + tok * stride_out_t + kv_head * stride_out_h + offs_d, (acc * scale).to(out_ptr.dtype.element_ty))


def _validate_wide_flash_shapes(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor
) -> tuple[int, int, int, int]:
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(f"Expected 3D [T, H, D] tensors, got {q.shape}, {k.shape}, {v.shape}")
    total_t, h_q, head_dim = q.shape
    h_kv = k.shape[1]
    if head_dim != WIDE_FLASH_HEAD_DIM or k.shape[-1] != WIDE_FLASH_HEAD_DIM or v.shape[-1] != WIDE_FLASH_HEAD_DIM:
        raise ValueError(
            f"Wide flash expects head_dim={WIDE_FLASH_HEAD_DIM}, got {head_dim}, {k.shape[-1]}, {v.shape[-1]}"
        )
    if k.shape[0] != total_t or v.shape[0] != total_t or v.shape[1] != h_kv:
        raise ValueError(f"Incompatible K/V shapes {k.shape}, {v.shape} for Q shape {q.shape}")
    if h_q % h_kv != 0:
        raise ValueError(f"Expected H_q divisible by H_kv, got {h_q} and {h_kv}")
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
        raise ValueError(f"Expected 1D cu_seqlens with >=2 elements, got {cu_seqlens.shape}")
    return total_t, h_q, h_kv, h_q // h_kv


class WideFlashAttentionFunction(torch.autograd.Function):
    """Hopper SM90a TMA causal/varlen FlashAttention for head_dim=512 with native GQA."""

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
        _ensure_tma_allocator()
        if q.stride(-1) != 1:
            q = q.contiguous()
        if k.stride(-1) != 1:
            k = k.contiguous()
        if v.stride(-1) != 1:
            v = v.contiguous()
        cu_i32 = cu_seqlens if cu_seqlens.dtype == torch.int32 else cu_seqlens.to(torch.int32)
        total_t, h_q, h_kv, group = _validate_wide_flash_shapes(q, k, v, cu_i32)

        num_docs = cu_i32.numel() - 1
        out = torch.empty((total_t, h_q, WIDE_FLASH_HEAD_DIM), device=q.device, dtype=q.dtype)
        lse = torch.empty((h_q, total_t), device=q.device, dtype=torch.float32)
        if total_t == 0 or max_len <= 0:
            ctx.save_for_backward(q, k, v, out, lse, cu_i32)
            ctx.max_len = 0
            ctx.sm_scale = float(sm_scale)
            ctx.h_q = h_q
            ctx.h_kv = h_kv
            ctx.group = group
            return out

        block_m, block_n = 64, 32
        max_q_blocks = triton.cdiv(max_len, block_m)
        qk_scale = float(sm_scale) * _RCP_LN2
        _d512_fwd_tma_head_kernel[(num_docs * h_q, max_q_blocks)](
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
            qk_scale,
            H_q=h_q,
            G=group,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            D_CHUNK=_D_HALF,
            NUM_STAGES=2,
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

        _ensure_tma_allocator()
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()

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
        pre_bt = 8
        _d512_bwd_preprocess_kernel[(triton.cdiv(total_t, pre_bt), h_q)](
            out,
            grad_out,
            delta,
            out.stride(0),
            out.stride(1),
            grad_out.stride(0),
            grad_out.stride(1),
            delta.stride(0),
            total_t,
            BLOCK_T=pre_bt,
            BLOCK_D=WIDE_FLASH_HEAD_DIM,
            num_warps=4,
        )

        if ctx.needs_input_grad[0]:
            dq = torch.empty_like(q)
            dq_bm, dq_bn = 64, 64
            max_q_blocks = triton.cdiv(ctx.max_len, dq_bm)
            _d512_bwd_dq_tma_kernel[(num_docs * h_q, max_q_blocks)](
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
                BLOCK_M=dq_bm,
                BLOCK_N=dq_bn,
                D_CHUNK=_D_HALF,
                NUM_STAGES=1,
                num_warps=8,
                num_stages=1,
            )
        else:
            dq = None

        need_dk = ctx.needs_input_grad[1]
        need_dv = ctx.needs_input_grad[2]
        if need_dk or need_dv:
            kv_bm, kv_bn = 32, 64
            kv_blocks = triton.cdiv(ctx.max_len, kv_bn)

            if need_dv:
                dv = torch.empty((total_t, h_kv, WIDE_FLASH_HEAD_DIM), device=k.device, dtype=k.dtype)
                dv_gsub = 2 if (group % 2 == 0 and group >= 2) else 1
                dv_ng = group // dv_gsub
                if dv_ng == 1:
                    _d512_bwd_dv_tma_kernel[(num_docs * h_kv, kv_blocks)](
                        q,
                        k,
                        grad_out,
                        lse,
                        dv,
                        cu_i32,
                        q.stride(0),
                        q.stride(1),
                        k.stride(0),
                        k.stride(1),
                        grad_out.stride(0),
                        grad_out.stride(1),
                        dv.stride(0),
                        dv.stride(1),
                        lse.stride(0),
                        qk_scale,
                        H_kv=h_kv,
                        G=group,
                        G_SUB=dv_gsub,
                        N_GROUPS=1,
                        BLOCK_M=kv_bm,
                        BLOCK_N=kv_bn,
                        D_CHUNK=_D_HALF,
                        NUM_STAGES=2,
                        num_warps=8,
                        num_stages=2,
                    )
                else:
                    dv_tmp = torch.empty((total_t, h_kv * dv_ng, WIDE_FLASH_HEAD_DIM), device=k.device, dtype=k.dtype)
                    _d512_bwd_dv_tma_kernel[(num_docs * h_kv * dv_ng, kv_blocks)](
                        q,
                        k,
                        grad_out,
                        lse,
                        dv_tmp,
                        cu_i32,
                        q.stride(0),
                        q.stride(1),
                        k.stride(0),
                        k.stride(1),
                        grad_out.stride(0),
                        grad_out.stride(1),
                        dv_tmp.stride(0),
                        dv_tmp.stride(1),
                        lse.stride(0),
                        qk_scale,
                        H_kv=h_kv,
                        G=group,
                        G_SUB=dv_gsub,
                        N_GROUPS=dv_ng,
                        BLOCK_M=kv_bm,
                        BLOCK_N=kv_bn,
                        D_CHUNK=_D_HALF,
                        NUM_STAGES=2,
                        num_warps=8,
                        num_stages=2,
                    )
                    _d512_reduce_kv_single_kernel[(total_t, h_kv)](
                        dv_tmp,
                        dv,
                        dv_tmp.stride(0),
                        dv_tmp.stride(1),
                        dv.stride(0),
                        dv.stride(1),
                        1.0,
                        total_t,
                        N_GROUPS=dv_ng,
                        BLOCK_D=WIDE_FLASH_HEAD_DIM,
                        num_warps=4,
                    )
            else:
                dv = None

            if need_dk:
                dk = torch.empty((total_t, h_kv, WIDE_FLASH_HEAD_DIM), device=k.device, dtype=k.dtype)
                dk_ng = group
                if dk_ng == 1:
                    _d512_bwd_dk_tma_kernel[(num_docs * h_kv, kv_blocks)](
                        q,
                        k,
                        v,
                        grad_out,
                        lse,
                        delta,
                        dk,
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
                        lse.stride(0),
                        delta.stride(0),
                        sm_scale,
                        qk_scale,
                        H_kv=h_kv,
                        G=group,
                        G_SUB=1,
                        N_GROUPS=1,
                        BLOCK_M=kv_bm,
                        BLOCK_N=kv_bn,
                        D_CHUNK=_D_HALF,
                        NUM_STAGES=2,
                        APPLY_SCALE=True,
                        num_warps=8,
                        num_stages=2,
                    )
                else:
                    dk_tmp = torch.empty((total_t, h_kv * dk_ng, WIDE_FLASH_HEAD_DIM), device=k.device, dtype=k.dtype)
                    _d512_bwd_dk_tma_kernel[(num_docs * h_kv * dk_ng, kv_blocks)](
                        q,
                        k,
                        v,
                        grad_out,
                        lse,
                        delta,
                        dk_tmp,
                        cu_i32,
                        q.stride(0),
                        q.stride(1),
                        k.stride(0),
                        k.stride(1),
                        v.stride(0),
                        v.stride(1),
                        grad_out.stride(0),
                        grad_out.stride(1),
                        dk_tmp.stride(0),
                        dk_tmp.stride(1),
                        lse.stride(0),
                        delta.stride(0),
                        sm_scale,
                        qk_scale,
                        H_kv=h_kv,
                        G=group,
                        G_SUB=1,
                        N_GROUPS=dk_ng,
                        BLOCK_M=kv_bm,
                        BLOCK_N=kv_bn,
                        D_CHUNK=_D_HALF,
                        NUM_STAGES=2,
                        APPLY_SCALE=False,
                        num_warps=8,
                        num_stages=2,
                    )
                    _d512_reduce_kv_single_kernel[(total_t, h_kv)](
                        dk_tmp,
                        dk,
                        dk_tmp.stride(0),
                        dk_tmp.stride(1),
                        dk.stride(0),
                        dk.stride(1),
                        sm_scale,
                        total_t,
                        N_GROUPS=dk_ng,
                        BLOCK_D=WIDE_FLASH_HEAD_DIM,
                        num_warps=4,
                    )
            else:
                dk = None
        else:
            dk = dv = None

        return dq, dk, dv, None, None, None


def wide_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    documents: tuple[torch.Tensor, int],
    scaling: float | None = None,
) -> torch.Tensor:
    """Hopper SM90a TMA causal/varlen attention with native GQA for ``[B, H, S, 512]`` returning ``[B, S, H, 512]``."""
    batch, heads, seq, dim = query.shape
    cu_seqlens, max_len = documents
    sm_scale = (dim**-0.5) if scaling is None else float(scaling)
    query, key, value = to_autocast_dtype(query, key, value)
    if not query.is_cuda or math.isnan(sm_scale):
        raise ValueError("wide_flash_attention requires CUDA tensors and finite scaling")
    q = _prep_bshd_view(query, batch, seq, heads, dim)
    k = _prep_bshd_view(key, batch, seq, key.shape[1], dim)
    v = _prep_bshd_view(value, batch, seq, value.shape[1], dim)
    with torch.autocast(query.device.type, enabled=False):
        out = WideFlashAttentionFunction.apply(q, k, v, cu_seqlens, max_len, sm_scale)
    return out.view(batch, seq, heads, dim)


def warm_wide_flash_kernels(head_configs, *, dtype: torch.dtype, device: torch.device) -> None:
    """Compile forward and backward SM90a TMA kernels once per ``(H_q, H_kv, dtype)``."""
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
