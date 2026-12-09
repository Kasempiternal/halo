"""Fused Triton kernels and shared-input projections for Muse Glimmer's text decoder: 1-pass persistent centered/scaled
RMSNorm, post-norm residual + pre-norm fusion, paired QK-norm/RoPE, streaming sigmoid/SwiGLU, and shared-input Full-FT
and LoRA linears."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.muse_glimmer_cuda import (
    cuda_muse_glimmer_ops_enabled,
    get_muse_glimmer_cuda_ext,
    is_norm_vec8_bf16_aligned,
    is_vec8_bf16_aligned,
)

_MAX_NORM_BLOCK = 8192
_MAX_HEAD_DIM = 256
_NORM_MAX_CTAS = 256
_ELEMWISE_BLOCK = 4096
_ELEMWISE_WARPS = 8
_QK_HEADS_PER_CTA = 4


def _norm_block(width: int) -> tuple[int, int]:
    block = triton.next_power_of_2(width)
    warps = 4 if block <= 1024 else (8 if block <= 4096 else 16)
    return block, warps


@triton.jit(do_not_specialize=["n_rows", "stride_x", "stride_res", "stride_y"])
def _rmsnorm_fwd_kernel(
    x_ptr,
    w_ptr,
    res_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    stride_x,
    stride_res,
    stride_y,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    IS_CENTERED: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w_eff = (1.0 + w) if IS_CENTERED else w
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    y = (x * rstd) * w_eff
    if HAS_RESIDUAL:
        res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        y = y + res
    tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + row * stride_y + cols, y, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "stride_x", "stride_dy", "stride_dx"])
def _rmsnorm_bwd_fused_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    dw_partial_ptr,
    n_rows,
    stride_x,
    stride_dy,
    stride_dx,
    IS_CENTERED: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DW: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Persistent 1-pass RMSNorm backward computing ``dx`` and partial ``dw`` in a single read of ``x`` and ``dy``."""
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    if NEED_DX:
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w_eff = (1.0 + w) if IS_CENTERED else w
    acc_dw = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for row in range(pid, n_rows, num_ctas):
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        xn = x * rstd
        if NEED_DW:
            acc_dw += dy * xn
        if NEED_DX:
            g = dy * w_eff
            dot = tl.sum(g * xn, axis=0) / N
            dx = (g - xn * dot) * rstd
            tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask, eviction_policy="evict_first")

    if NEED_DW:
        tl.store(dw_partial_ptr + pid * N + cols, acc_dw, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "stride_x", "stride_res", "stride_rm", "stride_y"])
def _centered_rmsnorm_residual_pre_norm_fwd_kernel(
    x_ptr,
    res_ptr,
    w_post_ptr,
    w_pre_ptr,
    res_mid_ptr,
    y_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    n_rows,
    stride_x,
    stride_res,
    stride_rm,
    stride_y,
    eps_post,
    eps_pre,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    rstd_post = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps_post)
    res_mid = res + (x * rstd_post) * (1.0 + w_post)
    res_mid_out = res_mid.to(res_mid_ptr.dtype.element_ty)
    tl.store(res_mid_ptr + row * stride_rm + cols, res_mid_out, mask=mask, eviction_policy="evict_first")
    tl.store(rstd_post_ptr + row, rstd_post)

    rm = res_mid_out.to(tl.float32)
    rstd_pre = tl.rsqrt(tl.sum(rm * rm, axis=0) / N + eps_pre)
    y = (rm * rstd_pre) * (1.0 + w_pre)
    tl.store(rstd_pre_ptr + row, rstd_pre)
    tl.store(y_ptr + row * stride_y + cols, y, mask=mask, eviction_policy="evict_first")


@triton.jit(
    do_not_specialize=["n_rows", "stride_x", "stride_rm", "stride_drs", "stride_dy", "stride_dx", "stride_drm"]
)
def _centered_rmsnorm_residual_pre_norm_bwd_fused_kernel(
    x_ptr,
    res_mid_ptr,
    w_post_ptr,
    w_pre_ptr,
    dres_skip_ptr,
    dy_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    dx_ptr,
    dres_mid_ptr,
    dw_post_partial_ptr,
    dw_pre_partial_ptr,
    n_rows,
    stride_x,
    stride_rm,
    stride_drs,
    stride_dy,
    stride_dx,
    stride_drm,
    HAS_DRES_SKIP: tl.constexpr,
    HAS_DY: tl.constexpr,
    WRITE_DX: tl.constexpr,
    WRITE_DRES: tl.constexpr,
    NEED_DW_POST: tl.constexpr,
    NEED_DW_PRE: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Persistent 1-pass backward for ``post_norm + residual + pre_norm``, fusing both ``dx`` and both ``dw`` partials."""
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    acc_dw_post = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_dw_pre = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for row in range(pid, n_rows, num_ctas):
        d_rm = tl.zeros((BLOCK_N,), dtype=tl.float32)
        if HAS_DRES_SKIP:
            d_rm += tl.load(dres_skip_ptr + row * stride_drs + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        if HAS_DY:
            rm = tl.load(res_mid_ptr + row * stride_rm + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            rstd_pre = tl.load(rstd_pre_ptr + row)
            rn = rm * rstd_pre
            if NEED_DW_PRE:
                acc_dw_pre += dy * rn
            w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            g_pre = dy * (1.0 + w_pre)
            dot_pre = tl.sum(g_pre * rn, axis=0) / N
            d_rm += (g_pre - rn * dot_pre) * rstd_pre

        if WRITE_DRES:
            tl.store(dres_mid_ptr + row * stride_drm + cols, d_rm, mask=mask, eviction_policy="evict_first")

        if WRITE_DX or NEED_DW_POST:
            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd_post = tl.load(rstd_post_ptr + row)
            xn = x * rstd_post
            if NEED_DW_POST:
                acc_dw_post += d_rm * xn
            if WRITE_DX:
                w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                g_post = d_rm * (1.0 + w_post)
                dot_post = tl.sum(g_post * xn, axis=0) / N
                dx = (g_post - xn * dot_post) * rstd_post
                tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask, eviction_policy="evict_first")

    if NEED_DW_POST:
        tl.store(dw_post_partial_ptr + pid * N + cols, acc_dw_post, mask=mask)
    if NEED_DW_PRE and HAS_DY:
        tl.store(dw_pre_partial_ptr + pid * N + cols, acc_dw_pre, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "stride_x", "stride_y"])
def _weightless_rmsnorm_fwd_kernel(
    x_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    stride_x,
    stride_y,
    eps,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + row * stride_y + cols, x * rstd, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "stride_x", "stride_dy", "stride_dx"])
def _weightless_rmsnorm_bwd_kernel(
    x_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    n_rows,
    stride_x,
    stride_dy,
    stride_dx,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    xn = x * rstd
    dot = tl.sum(dy * xn, axis=0) / N
    tl.store(dx_ptr + row * stride_dx + cols, (dy - xn * dot) * rstd, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["batch_size", "seq_len", "n_heads"])
def _qk_norm_scale_rope_fwd_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    y_ptr,
    rstd_ptr,
    batch_size,
    seq_len,
    n_heads,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_yb,
    stride_yh,
    stride_ys,
    stride_cb,
    stride_cs,
    eps,
    scale,
    APPLY_ROPE: tl.constexpr,
    HALF_D: tl.constexpr,
):
    """Reads ``[B, S, H, D]`` and writes ``[B, H, S, D]`` (or strided BSHD view) in one pass."""
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    b = tok // seq_len
    s = tok % seq_len
    if b >= batch_size:
        return
    j = tl.arange(0, HALF_D)
    x_base = x_ptr + b * stride_xb + s * stride_xs + head * stride_xh
    x0 = tl.load(x_base + j).to(tl.float32)
    x1 = tl.load(x_base + HALF_D + j).to(tl.float32)

    rstd = tl.rsqrt((tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / (2.0 * HALF_D) + eps)
    tl.store(rstd_ptr + tok * n_heads + head, rstd)

    rs = rstd * scale
    u0 = x0 * rs
    u1 = x1 * rs
    if APPLY_ROPE:
        c_base = cos_ptr + b * stride_cb + s * stride_cs
        s_base = sin_ptr + b * stride_cb + s * stride_cs
        c0 = tl.load(c_base + j).to(tl.float32)
        c1 = tl.load(c_base + HALF_D + j).to(tl.float32)
        s0 = tl.load(s_base + j).to(tl.float32)
        s1 = tl.load(s_base + HALF_D + j).to(tl.float32)
        y0 = u0 * c0 - u1 * s0
        y1 = u1 * c1 + u0 * s1
    else:
        y0 = u0
        y1 = u1

    y_base = y_ptr + b * stride_yb + head * stride_yh + s * stride_ys
    tl.store(y_base + j, y0)
    tl.store(y_base + HALF_D + j, y1)


@triton.jit(do_not_specialize=["batch_size", "seq_len", "n_heads"])
def _qk_norm_scale_rope_bwd_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    batch_size,
    seq_len,
    n_heads,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_dyb,
    stride_dyh,
    stride_dys,
    stride_dxb,
    stride_dxs,
    stride_dxh,
    stride_cb,
    stride_cs,
    scale,
    APPLY_ROPE: tl.constexpr,
    HALF_D: tl.constexpr,
):
    """Reads ``dy [B, H, S, D]`` and writes ``dx [B, S, H, D]`` in one pass."""
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    b = tok // seq_len
    s = tok % seq_len
    if b >= batch_size:
        return
    j = tl.arange(0, HALF_D)
    dy_base = dy_ptr + b * stride_dyb + head * stride_dyh + s * stride_dys
    dy0 = tl.load(dy_base + j).to(tl.float32)
    dy1 = tl.load(dy_base + HALF_D + j).to(tl.float32)

    if APPLY_ROPE:
        c_base = cos_ptr + b * stride_cb + s * stride_cs
        s_base = sin_ptr + b * stride_cb + s * stride_cs
        c0 = tl.load(c_base + j).to(tl.float32)
        c1 = tl.load(c_base + HALF_D + j).to(tl.float32)
        s0 = tl.load(s_base + j).to(tl.float32)
        s1 = tl.load(s_base + HALF_D + j).to(tl.float32)
        g0 = (dy0 * c0 + dy1 * s1) * scale
        g1 = (dy1 * c1 - dy0 * s0) * scale
    else:
        g0 = dy0 * scale
        g1 = dy1 * scale

    x_base = x_ptr + b * stride_xb + s * stride_xs + head * stride_xh
    x0 = tl.load(x_base + j).to(tl.float32)
    x1 = tl.load(x_base + HALF_D + j).to(tl.float32)
    rstd = tl.load(rstd_ptr + tok * n_heads + head)

    u0 = x0 * rstd
    u1 = x1 * rstd
    dot = (tl.sum(g0 * u0, axis=0) + tl.sum(g1 * u1, axis=0)) / (2.0 * HALF_D)
    dx0 = (g0 - u0 * dot) * rstd
    dx1 = (g1 - u1 * dot) * rstd

    dx_base = dx_ptr + b * stride_dxb + s * stride_dxs + head * stride_dxh
    tl.store(dx_base + j, dx0)
    tl.store(dx_base + HALF_D + j, dx1)


@triton.jit(do_not_specialize=["batch_size", "seq_len", "n_q_heads", "n_k_heads"])
def _qk_norm_scale_rope_pair_fwd_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    yq_ptr,
    yk_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    batch_size,
    seq_len,
    n_q_heads,
    n_k_heads,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_yqb,
    stride_yqh,
    stride_yqs,
    stride_ykb,
    stride_ykh,
    stride_yks,
    stride_cb,
    stride_cs,
    eps,
    q_scale,
    APPLY_ROPE: tl.constexpr,
    HALF_D: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
):
    """Fused Q+K weightless RMSNorm + Q-scale + RoPE processing ``HEADS_PER_CTA`` heads per CTA to reuse cos/sin."""
    tok = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64) * HEADS_PER_CTA
    b = tok // seq_len
    s = tok % seq_len
    if b >= batch_size:
        return
    j = tl.arange(0, HALF_D)
    if APPLY_ROPE:
        c_base = cos_ptr + b * stride_cb + s * stride_cs
        s_base = sin_ptr + b * stride_cb + s * stride_cs
        c0 = tl.load(c_base + j).to(tl.float32)
        c1 = tl.load(c_base + HALF_D + j).to(tl.float32)
        s0 = tl.load(s_base + j).to(tl.float32)
        s1 = tl.load(s_base + HALF_D + j).to(tl.float32)

    total_heads = n_q_heads + n_k_heads
    for hi in tl.static_range(HEADS_PER_CTA):
        h = h_blk + hi
        if h < n_q_heads:
            x_base = q_ptr + b * stride_qb + s * stride_qs + h * stride_qh
            x0 = tl.load(x_base + j, eviction_policy="evict_first").to(tl.float32)
            x1 = tl.load(x_base + HALF_D + j, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.rsqrt((tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / (2.0 * HALF_D) + eps)
            tl.store(rstd_q_ptr + tok * n_q_heads + h, rstd)
            rs = rstd * q_scale
            u0 = x0 * rs
            u1 = x1 * rs
            if APPLY_ROPE:
                y0 = u0 * c0 - u1 * s0
                y1 = u1 * c1 + u0 * s1
            else:
                y0 = u0
                y1 = u1
            y_base = yq_ptr + b * stride_yqb + h * stride_yqh + s * stride_yqs
            tl.store(y_base + j, y0, eviction_policy="evict_first")
            tl.store(y_base + HALF_D + j, y1, eviction_policy="evict_first")
        elif h < total_heads:
            kh = h - n_q_heads
            x_base = k_ptr + b * stride_kb + s * stride_ks + kh * stride_kh
            x0 = tl.load(x_base + j, eviction_policy="evict_first").to(tl.float32)
            x1 = tl.load(x_base + HALF_D + j, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.rsqrt((tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / (2.0 * HALF_D) + eps)
            tl.store(rstd_k_ptr + tok * n_k_heads + kh, rstd)
            u0 = x0 * rstd
            u1 = x1 * rstd
            if APPLY_ROPE:
                y0 = u0 * c0 - u1 * s0
                y1 = u1 * c1 + u0 * s1
            else:
                y0 = u0
                y1 = u1
            y_base = yk_ptr + b * stride_ykb + kh * stride_ykh + s * stride_yks
            tl.store(y_base + j, y0, eviction_policy="evict_first")
            tl.store(y_base + HALF_D + j, y1, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["batch_size", "seq_len", "n_q_heads", "n_k_heads"])
def _qk_norm_scale_rope_pair_bwd_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    dyq_ptr,
    dyk_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    dxq_ptr,
    dxk_ptr,
    batch_size,
    seq_len,
    n_q_heads,
    n_k_heads,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_dyqb,
    stride_dyqh,
    stride_dyqs,
    stride_dykb,
    stride_dykh,
    stride_dyks,
    stride_dxqb,
    stride_dxqs,
    stride_dxqh,
    stride_dxkb,
    stride_dxks,
    stride_dxkh,
    stride_cb,
    stride_cs,
    q_scale,
    APPLY_ROPE: tl.constexpr,
    HALF_D: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
):
    """Fused Q+K backward reusing cos/sin across ``HEADS_PER_CTA`` heads per CTA."""
    tok = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64) * HEADS_PER_CTA
    b = tok // seq_len
    s = tok % seq_len
    if b >= batch_size:
        return
    j = tl.arange(0, HALF_D)
    if APPLY_ROPE:
        c_base = cos_ptr + b * stride_cb + s * stride_cs
        s_base = sin_ptr + b * stride_cb + s * stride_cs
        c0 = tl.load(c_base + j).to(tl.float32)
        c1 = tl.load(c_base + HALF_D + j).to(tl.float32)
        s0 = tl.load(s_base + j).to(tl.float32)
        s1 = tl.load(s_base + HALF_D + j).to(tl.float32)

    total_heads = n_q_heads + n_k_heads
    for hi in tl.static_range(HEADS_PER_CTA):
        h = h_blk + hi
        if h < n_q_heads:
            dy_base = dyq_ptr + b * stride_dyqb + h * stride_dyqh + s * stride_dyqs
            dy0 = tl.load(dy_base + j, eviction_policy="evict_first").to(tl.float32)
            dy1 = tl.load(dy_base + HALF_D + j, eviction_policy="evict_first").to(tl.float32)
            if APPLY_ROPE:
                g0 = (dy0 * c0 + dy1 * s1) * q_scale
                g1 = (dy1 * c1 - dy0 * s0) * q_scale
            else:
                g0 = dy0 * q_scale
                g1 = dy1 * q_scale
            x_base = q_ptr + b * stride_qb + s * stride_qs + h * stride_qh
            x0 = tl.load(x_base + j, eviction_policy="evict_first").to(tl.float32)
            x1 = tl.load(x_base + HALF_D + j, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.load(rstd_q_ptr + tok * n_q_heads + h)
            u0 = x0 * rstd
            u1 = x1 * rstd
            dot = (tl.sum(g0 * u0, axis=0) + tl.sum(g1 * u1, axis=0)) / (2.0 * HALF_D)
            dx_base = dxq_ptr + b * stride_dxqb + s * stride_dxqs + h * stride_dxqh
            tl.store(dx_base + j, (g0 - u0 * dot) * rstd, eviction_policy="evict_first")
            tl.store(dx_base + HALF_D + j, (g1 - u1 * dot) * rstd, eviction_policy="evict_first")
        elif h < total_heads:
            kh = h - n_q_heads
            dy_base = dyk_ptr + b * stride_dykb + kh * stride_dykh + s * stride_dyks
            dy0 = tl.load(dy_base + j, eviction_policy="evict_first").to(tl.float32)
            dy1 = tl.load(dy_base + HALF_D + j, eviction_policy="evict_first").to(tl.float32)
            if APPLY_ROPE:
                g0 = dy0 * c0 + dy1 * s1
                g1 = dy1 * c1 - dy0 * s0
            else:
                g0 = dy0
                g1 = dy1
            x_base = k_ptr + b * stride_kb + s * stride_ks + kh * stride_kh
            x0 = tl.load(x_base + j, eviction_policy="evict_first").to(tl.float32)
            x1 = tl.load(x_base + HALF_D + j, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.load(rstd_k_ptr + tok * n_k_heads + kh)
            u0 = x0 * rstd
            u1 = x1 * rstd
            dot = (tl.sum(g0 * u0, axis=0) + tl.sum(g1 * u1, axis=0)) / (2.0 * HALF_D)
            dx_base = dxk_ptr + b * stride_dxkb + s * stride_dxks + kh * stride_dxkh
            tl.store(dx_base + j, (g0 - u0 * dot) * rstd, eviction_policy="evict_first")
            tl.store(dx_base + HALF_D + j, (g1 - u1 * dot) * rstd, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_fwd_kernel(a_ptr, g_ptr, o_ptr, n_elements, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tl.multiple_of(off, 8)
    mask = off < n_elements
    a = tl.load(a_ptr + off, mask=mask, eviction_policy="evict_first").to(tl.float32)
    g = tl.load(g_ptr + off, mask=mask, eviction_policy="evict_first").to(tl.float32)
    tl.store(o_ptr + off, a * tl.sigmoid(g), mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_bwd_kernel(a_ptr, g_ptr, do_ptr, da_ptr, dg_ptr, n_elements, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tl.multiple_of(off, 8)
    mask = off < n_elements
    a = tl.load(a_ptr + off, mask=mask, eviction_policy="evict_first").to(tl.float32)
    g = tl.load(g_ptr + off, mask=mask, eviction_policy="evict_first").to(tl.float32)
    do = tl.load(do_ptr + off, mask=mask, eviction_policy="evict_first").to(tl.float32)
    sig = tl.sigmoid(g)
    tl.store(da_ptr + off, do * sig, mask=mask, eviction_policy="evict_first")
    tl.store(dg_ptr + off, do * a * sig * (1.0 - sig), mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_elements"])
def _swiglu_fwd_kernel(g_ptr, u_ptr, o_ptr, n_elements, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tl.multiple_of(off, 8)
    mask = off < n_elements
    g = tl.load(g_ptr + off, mask=mask, eviction_policy="evict_first").to(tl.float32)
    u = tl.load(u_ptr + off, mask=mask, eviction_policy="evict_first").to(tl.float32)
    tl.store(o_ptr + off, g * tl.sigmoid(g) * u, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_elements"])
def _swiglu_bwd_kernel(g_ptr, u_ptr, do_ptr, dg_ptr, du_ptr, n_elements, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tl.multiple_of(off, 8)
    mask = off < n_elements
    g = tl.load(g_ptr + off, mask=mask, eviction_policy="evict_first").to(tl.float32)
    u = tl.load(u_ptr + off, mask=mask, eviction_policy="evict_first").to(tl.float32)
    do = tl.load(do_ptr + off, mask=mask, eviction_policy="evict_first").to(tl.float32)
    sig = tl.sigmoid(g)
    silu = g * sig
    tl.store(dg_ptr + off, do * u * (sig * (1.0 + g * (1.0 - sig))), mask=mask, eviction_policy="evict_first")
    tl.store(du_ptr + off, do * silu, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_elements"])
def _masked_scale_add_kernel(dx_ptr, dxl_ptr, mask_ptr, n_elements, inv_keep, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tl.multiple_of(off, 8)
    in_bounds = off < n_elements
    dx = tl.load(dx_ptr + off, mask=in_bounds, other=0.0, eviction_policy="evict_first").to(tl.float32)
    dxl = tl.load(dxl_ptr + off, mask=in_bounds, other=0.0, eviction_policy="evict_first").to(tl.float32)
    keep = tl.load(mask_ptr + off, mask=in_bounds, other=0, eviction_policy="evict_first") != 0
    tl.store(dx_ptr + off, tl.where(keep, dx + dxl * inv_keep, dx), mask=in_bounds, eviction_policy="evict_first")


def _rmsnorm_bwd_fused(
    x2d: torch.Tensor,
    weight: torch.Tensor,
    dy2d: torch.Tensor,
    rstd: torch.Tensor,
    *,
    is_centered: bool,
    need_dx: bool,
    need_dw: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    n_rows, width = x2d.shape
    if n_rows == 0:
        dx = torch.empty_like(x2d) if need_dx else None
        dw = torch.zeros_like(weight) if need_dw else None
        return dx, dw
    if not need_dx and not need_dw:
        return None, None
    if is_centered and need_dx and not need_dw and cuda_muse_glimmer_ops_enabled():
        ext = get_muse_glimmer_cuda_ext()
        if ext is not None and is_norm_vec8_bf16_aligned(width, x2d, weight, dy2d):
            dx = torch.empty_like(x2d)
            if (dx.data_ptr() & 15) == 0:
                ext.centered_rmsnorm_bwd_dx_v8(x2d, weight, dy2d, rstd, dx)
                return dx, None
    n_ctas = min(n_rows, _NORM_MAX_CTAS)
    dx = torch.empty_like(x2d) if need_dx else x2d
    dw_partial = torch.empty((n_ctas, width), device=x2d.device, dtype=torch.float32) if need_dw else rstd
    block_n, warps = _norm_block(width)
    _rmsnorm_bwd_fused_kernel[(n_ctas,)](
        x2d,
        weight,
        dy2d,
        rstd,
        dx,
        dw_partial,
        n_rows,
        x2d.stride(0),
        dy2d.stride(0),
        dx.stride(0),
        IS_CENTERED=is_centered,
        NEED_DX=need_dx,
        NEED_DW=need_dw,
        N=width,
        BLOCK_N=block_n,
        num_warps=warps,
    )
    return (dx if need_dx else None), (dw_partial.sum(dim=0).to(weight.dtype) if need_dw else None)


class _RMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, is_centered: bool) -> torch.Tensor:
        shape = x.shape
        width = shape[-1]
        x2d = x.contiguous().view(-1, width)
        n_rows = x2d.shape[0]
        y = torch.empty_like(x2d)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        if n_rows > 0:
            ext = get_muse_glimmer_cuda_ext() if (is_centered and cuda_muse_glimmer_ops_enabled()) else None
            if ext is not None and is_norm_vec8_bf16_aligned(width, x2d, weight, y):
                ext.centered_rmsnorm_fwd_v8(x2d, weight, x2d, y, rstd, float(eps), False)
            else:
                block_n, warps = _norm_block(width)
                _rmsnorm_fwd_kernel[(n_rows,)](
                    x2d,
                    weight,
                    x2d,
                    y,
                    rstd,
                    n_rows,
                    x2d.stride(0),
                    0,
                    y.stride(0),
                    eps,
                    HAS_RESIDUAL=False,
                    IS_CENTERED=is_centered,
                    N=width,
                    BLOCK_N=block_n,
                    num_warps=warps,
                )
        ctx.save_for_backward(x2d, weight, rstd)
        ctx.shape = shape
        ctx.is_centered = is_centered
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        dy2d = dy.contiguous().view(-1, x2d.shape[-1])
        dx, dw = _rmsnorm_bwd_fused(
            x2d,
            weight,
            dy2d,
            rstd,
            is_centered=ctx.is_centered,
            need_dx=ctx.needs_input_grad[0],
            need_dw=ctx.needs_input_grad[1],
        )
        return (dx.view(ctx.shape) if dx is not None else None), dw, None, None


class _CenteredRMSNormResidualAddFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        shape = x.shape
        width = shape[-1]
        x2d = x.contiguous().view(-1, width)
        res2d = residual.contiguous().view(-1, width)
        n_rows = x2d.shape[0]
        y = torch.empty_like(x2d)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        if n_rows > 0:
            ext = get_muse_glimmer_cuda_ext() if cuda_muse_glimmer_ops_enabled() else None
            if ext is not None and is_norm_vec8_bf16_aligned(width, x2d, weight, res2d, y):
                ext.centered_rmsnorm_fwd_v8(x2d, weight, res2d, y, rstd, float(eps), True)
            else:
                block_n, warps = _norm_block(width)
                _rmsnorm_fwd_kernel[(n_rows,)](
                    x2d,
                    weight,
                    res2d,
                    y,
                    rstd,
                    n_rows,
                    x2d.stride(0),
                    res2d.stride(0),
                    y.stride(0),
                    eps,
                    HAS_RESIDUAL=True,
                    IS_CENTERED=True,
                    N=width,
                    BLOCK_N=block_n,
                    num_warps=warps,
                )
        ctx.save_for_backward(x2d, weight, rstd)
        ctx.shape = shape
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        dy2d = dy.contiguous().view(-1, x2d.shape[-1])
        dx, dw = _rmsnorm_bwd_fused(
            x2d,
            weight,
            dy2d,
            rstd,
            is_centered=True,
            need_dx=ctx.needs_input_grad[0],
            need_dw=ctx.needs_input_grad[2],
        )
        dres = dy if ctx.needs_input_grad[1] else None
        return (dx.view(ctx.shape) if dx is not None else None), dres, dw, None


class _CenteredRMSNormResidualPreNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_weight: torch.Tensor,
        pre_weight: torch.Tensor,
        post_eps: float,
        pre_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shape = x.shape
        width = shape[-1]
        x2d = x.contiguous().view(-1, width)
        res2d = residual.contiguous().view(-1, width)
        n_rows = x2d.shape[0]
        res_mid = torch.empty_like(x2d)
        y = torch.empty_like(x2d)
        rstd_post = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        rstd_pre = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        if n_rows > 0:
            ext = get_muse_glimmer_cuda_ext() if cuda_muse_glimmer_ops_enabled() else None
            if ext is not None and is_norm_vec8_bf16_aligned(width, x2d, res2d, post_weight, pre_weight, res_mid, y):
                ext.centered_rmsnorm_res_prenorm_fwd_v8(
                    x2d, res2d, post_weight, pre_weight, res_mid, y, rstd_post, rstd_pre, float(post_eps), float(pre_eps)
                )
            else:
                block_n, warps = _norm_block(width)
                _centered_rmsnorm_residual_pre_norm_fwd_kernel[(n_rows,)](
                    x2d,
                    res2d,
                    post_weight,
                    pre_weight,
                    res_mid,
                    y,
                    rstd_post,
                    rstd_pre,
                    n_rows,
                    x2d.stride(0),
                    res2d.stride(0),
                    res_mid.stride(0),
                    y.stride(0),
                    post_eps,
                    pre_eps,
                    N=width,
                    BLOCK_N=block_n,
                    num_warps=warps,
                )
        ctx.save_for_backward(x2d, res_mid, post_weight, pre_weight, rstd_post, rstd_pre)
        ctx.shape = shape
        return res_mid.view(shape), y.view(shape)

    @staticmethod
    def backward(ctx, d_res_skip: torch.Tensor | None, dy: torch.Tensor | None):
        x2d, res_mid, post_weight, pre_weight, rstd_post, rstd_pre = ctx.saved_tensors
        width = x2d.shape[-1]
        n_rows = x2d.shape[0]
        has_drs = d_res_skip is not None
        has_dy = dy is not None

        need_dx = ctx.needs_input_grad[0]
        need_dres = ctx.needs_input_grad[1]
        need_dw_post = ctx.needs_input_grad[2]
        need_dw_pre = ctx.needs_input_grad[3]

        if n_rows == 0:
            return (
                torch.empty(ctx.shape, device=x2d.device, dtype=x2d.dtype) if need_dx else None,
                torch.empty(ctx.shape, device=x2d.device, dtype=x2d.dtype) if need_dres else None,
                torch.zeros_like(post_weight) if need_dw_post else None,
                torch.zeros_like(pre_weight) if need_dw_pre else None,
                None,
                None,
            )

        drs2d = d_res_skip.contiguous().view(-1, width) if has_drs else x2d
        dy2d = dy.contiguous().view(-1, width) if has_dy else x2d
        dx = torch.empty_like(x2d) if need_dx else x2d
        dres_mid = torch.empty_like(x2d) if need_dres else x2d
        if not need_dw_post and not need_dw_pre and (need_dx or need_dres) and cuda_muse_glimmer_ops_enabled():
            ext = get_muse_glimmer_cuda_ext()
            if ext is not None and is_norm_vec8_bf16_aligned(
                width, x2d, res_mid, post_weight, pre_weight, drs2d, dy2d, dx, dres_mid
            ):
                ext.centered_rmsnorm_res_prenorm_bwd_dx_v8(
                    x2d,
                    res_mid,
                    post_weight,
                    pre_weight,
                    drs2d,
                    dy2d,
                    rstd_post,
                    rstd_pre,
                    dx,
                    dres_mid,
                    has_drs,
                    has_dy,
                    need_dx,
                    need_dres,
                )
                return (
                    dx.view(ctx.shape) if need_dx else None,
                    dres_mid.view(ctx.shape) if need_dres else None,
                    None,
                    None,
                    None,
                    None,
                )

        n_ctas = min(n_rows, _NORM_MAX_CTAS)
        dw_post_partial = torch.empty((n_ctas, width), device=x2d.device, dtype=torch.float32) if need_dw_post else rstd_post
        dw_pre_partial = (
            torch.empty((n_ctas, width), device=x2d.device, dtype=torch.float32) if (need_dw_pre and has_dy) else rstd_pre
        )
        block_n, warps = _norm_block(width)
        _centered_rmsnorm_residual_pre_norm_bwd_fused_kernel[(n_ctas,)](
            x2d,
            res_mid,
            post_weight,
            pre_weight,
            drs2d,
            dy2d,
            rstd_post,
            rstd_pre,
            dx,
            dres_mid,
            dw_post_partial,
            dw_pre_partial,
            n_rows,
            x2d.stride(0),
            res_mid.stride(0),
            drs2d.stride(0),
            dy2d.stride(0),
            dx.stride(0),
            dres_mid.stride(0),
            HAS_DRES_SKIP=has_drs,
            HAS_DY=has_dy,
            WRITE_DX=need_dx,
            WRITE_DRES=need_dres,
            NEED_DW_POST=need_dw_post,
            NEED_DW_PRE=need_dw_pre,
            N=width,
            BLOCK_N=block_n,
            num_warps=warps,
        )
        dw_post = dw_post_partial.sum(dim=0).to(post_weight.dtype) if need_dw_post else None
        if need_dw_pre:
            dw_pre = dw_pre_partial.sum(dim=0).to(pre_weight.dtype) if has_dy else torch.zeros_like(pre_weight)
        else:
            dw_pre = None
        return (
            dx.view(ctx.shape) if need_dx else None,
            dres_mid.view(ctx.shape) if need_dres else None,
            dw_post,
            dw_pre,
            None,
            None,
        )


class _WeightlessRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float) -> torch.Tensor:
        shape = x.shape
        width = shape[-1]
        x2d = x.contiguous().view(-1, width)
        n_rows = x2d.shape[0]
        y = torch.empty_like(x2d)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        if n_rows > 0:
            block_n, warps = _norm_block(width)
            _weightless_rmsnorm_fwd_kernel[(n_rows,)](
                x2d,
                y,
                rstd,
                n_rows,
                x2d.stride(0),
                y.stride(0),
                eps,
                N=width,
                BLOCK_N=block_n,
                num_warps=warps,
            )
        ctx.save_for_backward(x2d, rstd)
        ctx.shape = shape
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, rstd = ctx.saved_tensors
        width = x2d.shape[-1]
        dy2d = dy.contiguous().view(-1, width)
        n_rows = x2d.shape[0]
        dx = torch.empty_like(x2d)
        if n_rows > 0:
            block_n, warps = _norm_block(width)
            _weightless_rmsnorm_bwd_kernel[(n_rows,)](
                x2d,
                dy2d,
                rstd,
                dx,
                n_rows,
                x2d.stride(0),
                dy2d.stride(0),
                dx.stride(0),
                N=width,
                BLOCK_N=block_n,
                num_warps=warps,
            )
        return dx.view(ctx.shape), None


class _QKNormScaleRoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        scale: float,
        bshd_layout: bool,
    ) -> torch.Tensor:
        batch, seq, heads, dim = x.shape
        x4d = x if x.stride(-1) == 1 else x.contiguous()
        if bshd_layout:
            y = torch.empty((batch, seq, heads, dim), device=x.device, dtype=x.dtype).transpose(1, 2)
        else:
            y = torch.empty((batch, heads, seq, dim), device=x.device, dtype=x.dtype)
        rstd = torch.empty((batch * seq, heads), device=x.device, dtype=torch.float32)
        apply_rope = cos is not None and sin is not None
        cos_t = cos.contiguous() if apply_rope else x4d
        sin_t = sin.contiguous() if apply_rope else x4d
        stride_cb = cos_t.stride(0) if apply_rope and cos_t.shape[0] > 1 else 0
        stride_cs = cos_t.stride(1) if apply_rope else 0
        _qk_norm_scale_rope_fwd_kernel[(batch * seq, heads)](
            x4d,
            cos_t,
            sin_t,
            y,
            rstd,
            batch,
            seq,
            heads,
            x4d.stride(0),
            x4d.stride(1),
            x4d.stride(2),
            y.stride(0),
            y.stride(1),
            y.stride(2),
            stride_cb,
            stride_cs,
            eps,
            scale,
            APPLY_ROPE=apply_rope,
            HALF_D=dim // 2,
            num_warps=2,
        )
        empty = x.new_empty(0)
        ctx.save_for_backward(x4d, cos_t if apply_rope else empty, sin_t if apply_rope else empty, rstd)
        ctx.apply_rope = apply_rope
        ctx.scale = scale
        ctx.shape = (batch, seq, heads, dim)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x4d, cos_t, sin_t, rstd = ctx.saved_tensors
        batch, seq, heads, dim = ctx.shape
        dy4d = dy if dy.stride(-1) == 1 else dy.contiguous()
        dx = torch.empty((batch, seq, heads, dim), device=x4d.device, dtype=x4d.dtype)
        stride_cb = cos_t.stride(0) if ctx.apply_rope and cos_t.shape[0] > 1 else 0
        stride_cs = cos_t.stride(1) if ctx.apply_rope else 0
        _qk_norm_scale_rope_bwd_kernel[(batch * seq, heads)](
            x4d,
            cos_t,
            sin_t,
            dy4d,
            rstd,
            dx,
            batch,
            seq,
            heads,
            x4d.stride(0),
            x4d.stride(1),
            x4d.stride(2),
            dy4d.stride(0),
            dy4d.stride(1),
            dy4d.stride(2),
            dx.stride(0),
            dx.stride(1),
            dx.stride(2),
            stride_cb,
            stride_cs,
            ctx.scale,
            APPLY_ROPE=ctx.apply_rope,
            HALF_D=dim // 2,
            num_warps=2,
        )
        return dx, None, None, None, None, None


class _QKNormScaleRoPEPairFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        q_scale: float,
        bshd_layout: bool,
        return_bshd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq, q_heads, dim = q.shape
        k_heads = k.shape[2]
        q4d = q if q.stride(-1) == 1 else q.contiguous()
        k4d = k if k.stride(-1) == 1 else k.contiguous()
        if bshd_layout or return_bshd:
            yq_bshd = torch.empty((batch, seq, q_heads, dim), device=q.device, dtype=q.dtype)
            yk_bshd = torch.empty((batch, seq, k_heads, dim), device=k.device, dtype=k.dtype)
            yq_view = yq_bshd.transpose(1, 2)
            yk_view = yk_bshd.transpose(1, 2)
        else:
            yq_view = torch.empty((batch, q_heads, seq, dim), device=q.device, dtype=q.dtype)
            yk_view = torch.empty((batch, k_heads, seq, dim), device=k.device, dtype=k.dtype)
            yq_bshd = yq_view
            yk_bshd = yk_view
        rstd_q = torch.empty((batch * seq, q_heads), device=q.device, dtype=torch.float32)
        rstd_k = torch.empty((batch * seq, k_heads), device=k.device, dtype=torch.float32)
        apply_rope = cos is not None and sin is not None
        cos_t = cos.contiguous() if apply_rope else q4d
        sin_t = sin.contiguous() if apply_rope else q4d
        stride_cb = cos_t.stride(0) if apply_rope and cos_t.shape[0] > 1 else 0
        stride_cs = cos_t.stride(1) if apply_rope else 0
        head_blocks = triton.cdiv(q_heads + k_heads, _QK_HEADS_PER_CTA)
        _qk_norm_scale_rope_pair_fwd_kernel[(batch * seq, head_blocks)](
            q4d,
            k4d,
            cos_t,
            sin_t,
            yq_view,
            yk_view,
            rstd_q,
            rstd_k,
            batch,
            seq,
            q_heads,
            k_heads,
            q4d.stride(0),
            q4d.stride(1),
            q4d.stride(2),
            k4d.stride(0),
            k4d.stride(1),
            k4d.stride(2),
            yq_view.stride(0),
            yq_view.stride(1),
            yq_view.stride(2),
            yk_view.stride(0),
            yk_view.stride(1),
            yk_view.stride(2),
            stride_cb,
            stride_cs,
            eps,
            q_scale,
            APPLY_ROPE=apply_rope,
            HALF_D=dim // 2,
            HEADS_PER_CTA=_QK_HEADS_PER_CTA,
            num_warps=2,
        )
        empty = q.new_empty(0)
        ctx.save_for_backward(q4d, k4d, cos_t if apply_rope else empty, sin_t if apply_rope else empty, rstd_q, rstd_k)
        ctx.apply_rope = apply_rope
        ctx.q_scale = q_scale
        ctx.dims = (batch, seq, q_heads, k_heads, dim)
        ctx.return_bshd = return_bshd
        if return_bshd:
            return yq_bshd, yk_bshd
        return yq_view, yk_view

    @staticmethod
    def backward(ctx, dy_q: torch.Tensor | None, dy_k: torch.Tensor | None):
        q4d, k4d, cos_t, sin_t, rstd_q, rstd_k = ctx.saved_tensors
        batch, seq, q_heads, k_heads, dim = ctx.dims
        if dy_q is None:
            dy_q = torch.zeros((batch, q_heads, seq, dim), device=q4d.device, dtype=q4d.dtype)
        elif ctx.return_bshd:
            dy_q = dy_q.transpose(1, 2)
        if dy_k is None:
            dy_k = torch.zeros((batch, k_heads, seq, dim), device=k4d.device, dtype=k4d.dtype)
        elif ctx.return_bshd:
            dy_k = dy_k.transpose(1, 2)
        dyq4d = dy_q if dy_q.stride(-1) == 1 else dy_q.contiguous()
        dyk4d = dy_k if dy_k.stride(-1) == 1 else dy_k.contiguous()
        dx_q = torch.empty((batch, seq, q_heads, dim), device=q4d.device, dtype=q4d.dtype)
        dx_k = torch.empty((batch, seq, k_heads, dim), device=k4d.device, dtype=k4d.dtype)
        stride_cb = cos_t.stride(0) if ctx.apply_rope and cos_t.shape[0] > 1 else 0
        stride_cs = cos_t.stride(1) if ctx.apply_rope else 0
        head_blocks = triton.cdiv(q_heads + k_heads, _QK_HEADS_PER_CTA)
        _qk_norm_scale_rope_pair_bwd_kernel[(batch * seq, head_blocks)](
            q4d,
            k4d,
            cos_t,
            sin_t,
            dyq4d,
            dyk4d,
            rstd_q,
            rstd_k,
            dx_q,
            dx_k,
            batch,
            seq,
            q_heads,
            k_heads,
            q4d.stride(0),
            q4d.stride(1),
            q4d.stride(2),
            k4d.stride(0),
            k4d.stride(1),
            k4d.stride(2),
            dyq4d.stride(0),
            dyq4d.stride(1),
            dyq4d.stride(2),
            dyk4d.stride(0),
            dyk4d.stride(1),
            dyk4d.stride(2),
            dx_q.stride(0),
            dx_q.stride(1),
            dx_q.stride(2),
            dx_k.stride(0),
            dx_k.stride(1),
            dx_k.stride(2),
            stride_cb,
            stride_cs,
            ctx.q_scale,
            APPLY_ROPE=ctx.apply_rope,
            HALF_D=dim // 2,
            HEADS_PER_CTA=_QK_HEADS_PER_CTA,
            num_warps=2,
        )
        return dx_q, dx_k, None, None, None, None, None, None


class _SigmoidGateFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        a = attn_out.contiguous()
        g = gate.contiguous()
        out = torch.empty_like(a)
        n = a.numel()
        if n > 0:
            ext = get_muse_glimmer_cuda_ext() if cuda_muse_glimmer_ops_enabled() else None
            if ext is not None and is_vec8_bf16_aligned(a, g, out):
                ext.sigmoid_gate_fwd_v8(a, g, out)
            else:
                _sigmoid_gate_fwd_kernel[(triton.cdiv(n, _ELEMWISE_BLOCK),)](
                    a, g, out, n, BLOCK=_ELEMWISE_BLOCK, num_warps=_ELEMWISE_WARPS
                )
        ctx.save_for_backward(a, g)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        a, g = ctx.saved_tensors
        do = dout.contiguous()
        da = torch.empty_like(a)
        dg = torch.empty_like(g)
        n = a.numel()
        if n > 0:
            ext = get_muse_glimmer_cuda_ext() if cuda_muse_glimmer_ops_enabled() else None
            if ext is not None and is_vec8_bf16_aligned(a, g, do, da, dg):
                ext.sigmoid_gate_bwd_v8(a, g, do, da, dg)
            else:
                _sigmoid_gate_bwd_kernel[(triton.cdiv(n, _ELEMWISE_BLOCK),)](
                    a, g, do, da, dg, n, BLOCK=_ELEMWISE_BLOCK, num_warps=_ELEMWISE_WARPS
                )
        return da, dg


class _FusedSwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        g = gate.contiguous()
        u = up.contiguous()
        out = torch.empty_like(g)
        n = g.numel()
        if n > 0:
            ext = get_muse_glimmer_cuda_ext() if cuda_muse_glimmer_ops_enabled() else None
            if ext is not None and is_vec8_bf16_aligned(g, u, out):
                ext.swiglu_fwd_v8(g, u, out)
            else:
                _swiglu_fwd_kernel[(triton.cdiv(n, _ELEMWISE_BLOCK),)](
                    g, u, out, n, BLOCK=_ELEMWISE_BLOCK, num_warps=_ELEMWISE_WARPS
                )
        ctx.save_for_backward(g, u)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        g, u = ctx.saved_tensors
        do = dout.contiguous()
        dg = torch.empty_like(g)
        du = torch.empty_like(u)
        n = g.numel()
        if n > 0:
            ext = get_muse_glimmer_cuda_ext() if cuda_muse_glimmer_ops_enabled() else None
            if ext is not None and is_vec8_bf16_aligned(g, u, do, dg, du):
                ext.swiglu_bwd_v8(g, u, do, dg, du)
            else:
                _swiglu_bwd_kernel[(triton.cdiv(n, _ELEMWISE_BLOCK),)](
                    g, u, do, dg, du, n, BLOCK=_ELEMWISE_BLOCK, num_warps=_ELEMWISE_WARPS
                )
        return dg, du


class _FusedSharedLinear2Function(torch.autograd.Function):
    """Two Full-FT biasless linears sharing input ``x`` (``gate_proj``, ``up_proj``), saving ``x`` once and
    accumulating ``dx`` in-place via cuBLAS ``addmm_``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shape = x.shape
        x2d = x.contiguous().view(-1, shape[-1])
        o0 = torch.mm(x2d, w0.t())
        o1 = torch.mm(x2d, w1.t())
        ctx.save_for_backward(x2d, w0, w1)
        ctx.shape = shape
        return o0.view(*shape[:-1], w0.shape[0]), o1.view(*shape[:-1], w1.shape[0])

    @staticmethod
    def backward(ctx, do0: torch.Tensor | None, do1: torch.Tensor | None):
        x2d, w0, w1 = ctx.saved_tensors
        do0_2d = do0.contiguous().view(-1, w0.shape[0]) if do0 is not None else None
        do1_2d = do1.contiguous().view(-1, w1.shape[0]) if do1 is not None else None

        dx = None
        if ctx.needs_input_grad[0]:
            if do0_2d is not None:
                dx = torch.mm(do0_2d, w0)
                if do1_2d is not None:
                    dx.addmm_(do1_2d, w1, beta=1.0, alpha=1.0)
            elif do1_2d is not None:
                dx = torch.mm(do1_2d, w1)
            else:
                dx = torch.zeros_like(x2d)
            dx = dx.view(ctx.shape)

        dw0 = (
            (torch.mm(do0_2d.t(), x2d) if do0_2d is not None else torch.zeros_like(w0))
            if ctx.needs_input_grad[1]
            else None
        )
        dw1 = (
            (torch.mm(do1_2d.t(), x2d) if do1_2d is not None else torch.zeros_like(w1))
            if ctx.needs_input_grad[2]
            else None
        )
        return dx, dw0, dw1


class _FusedSharedLinear4Function(torch.autograd.Function):
    """Four Full-FT biasless linears sharing input ``x`` (``q, k, v, gate``), saving ``x`` once and accumulating
    ``dx`` in-place via three cuBLAS ``addmm_`` calls (eliminating 3 ``[M, H]`` grad allocations and 3 add kernels)."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        shape = x.shape
        x2d = x.contiguous().view(-1, shape[-1])
        o0 = torch.mm(x2d, w0.t())
        o1 = torch.mm(x2d, w1.t())
        o2 = torch.mm(x2d, w2.t())
        o3 = torch.mm(x2d, w3.t())
        ctx.save_for_backward(x2d, w0, w1, w2, w3)
        ctx.shape = shape
        return (
            o0.view(*shape[:-1], w0.shape[0]),
            o1.view(*shape[:-1], w1.shape[0]),
            o2.view(*shape[:-1], w2.shape[0]),
            o3.view(*shape[:-1], w3.shape[0]),
        )

    @staticmethod
    def backward(
        ctx,
        do0: torch.Tensor | None,
        do1: torch.Tensor | None,
        do2: torch.Tensor | None,
        do3: torch.Tensor | None,
    ):
        x2d, w0, w1, w2, w3 = ctx.saved_tensors
        ws = (w0, w1, w2, w3)
        dos = (
            do0.contiguous().view(-1, w0.shape[0]) if do0 is not None else None,
            do1.contiguous().view(-1, w1.shape[0]) if do1 is not None else None,
            do2.contiguous().view(-1, w2.shape[0]) if do2 is not None else None,
            do3.contiguous().view(-1, w3.shape[0]) if do3 is not None else None,
        )

        dx = None
        if ctx.needs_input_grad[0]:
            for d_i, w_i in zip(dos, ws, strict=True):
                if d_i is None:
                    continue
                if dx is None:
                    dx = torch.mm(d_i, w_i)
                else:
                    dx.addmm_(d_i, w_i, beta=1.0, alpha=1.0)
            dx = (torch.zeros_like(x2d) if dx is None else dx).view(ctx.shape)

        dws = tuple(
            (torch.mm(d_i.t(), x2d) if d_i is not None else torch.zeros_like(w_i))
            if ctx.needs_input_grad[idx + 1]
            else None
            for idx, (d_i, w_i) in enumerate(zip(dos, ws, strict=True))
        )
        return dx, dws[0], dws[1], dws[2], dws[3]


class _FusedLoRALinearFunction(torch.autograd.Function):
    """Frozen base linear plus one active LoRA adapter, with fused dropout mask backward and in-place ``addmm_``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
        dropout_p: float,
    ) -> torch.Tensor:
        shape = x.shape
        x2d = x.contiguous().view(-1, shape[-1])
        if dropout_p > 0.0:
            x_drop, drop_mask = torch._fused_dropout(x2d, p=1.0 - dropout_p)
            mid = torch.mm(x_drop, lora_a.t())
        else:
            x_drop = x2d
            drop_mask = x.new_empty(0, dtype=torch.uint8)
            mid = torch.mm(x2d, lora_a.t())

        out = torch.mm(x2d, weight.t())
        out.addmm_(mid, lora_b.t(), beta=1.0, alpha=scaling)
        ctx.save_for_backward(x_drop, drop_mask, weight, lora_a, lora_b, mid)
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        ctx.shape = shape
        return out.view(*shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        x_drop, drop_mask, weight, lora_a, lora_b, mid = ctx.saved_tensors
        do2d = dout.contiguous().view(-1, weight.shape[0])
        d_mid = torch.mm(do2d, lora_b)
        d_mid.mul_(ctx.scaling)
        if ctx.needs_input_grad[3]:
            d_lora_b = torch.mm(do2d.t(), mid)
            d_lora_b.mul_(ctx.scaling)
        else:
            d_lora_b = None
        d_lora_a = torch.mm(d_mid.t(), x_drop) if ctx.needs_input_grad[2] else None
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.mm(do2d, weight)
            if ctx.dropout_p > 0.0:
                dx_lora = torch.mm(d_mid, lora_a)
                n = dx.numel()
                _masked_scale_add_kernel[(triton.cdiv(n, _ELEMWISE_BLOCK),)](
                    dx,
                    dx_lora,
                    drop_mask,
                    n,
                    1.0 / (1.0 - ctx.dropout_p),
                    BLOCK=_ELEMWISE_BLOCK,
                    num_warps=_ELEMWISE_WARPS,
                )
            else:
                dx.addmm_(d_mid, lora_a, beta=1.0, alpha=1.0)
            dx = dx.view(ctx.shape)
        return dx, None, d_lora_a, d_lora_b, None, None


class _FusedSharedLoRA2Function(torch.autograd.Function):
    """Two frozen-base LoRA projections sharing input ``x``: concatenates ``lora_A`` so ``x_drop`` is read once in
    forward and backward, and accumulates ``dx`` in-place via ``addmm_``."""

    @staticmethod
    def forward(ctx, x, w0, a0, b0, s0: float, w1, a1, b1, s1: float, dropout_p: float):
        shape = x.shape
        x2d = x.contiguous().view(-1, shape[-1])
        if dropout_p > 0.0:
            x_drop, drop_mask = torch._fused_dropout(x2d, p=1.0 - dropout_p)
        else:
            x_drop = x2d
            drop_mask = x.new_empty(0, dtype=torch.uint8)
        r0 = a0.shape[0]
        a_cat = torch.cat((a0, a1), dim=0)
        m_all = torch.mm(x_drop, a_cat.t())
        m0 = m_all[:, :r0]
        m1 = m_all[:, r0:]
        o0 = torch.mm(x2d, w0.t())
        o0.addmm_(m0, b0.t(), beta=1.0, alpha=s0)
        o1 = torch.mm(x2d, w1.t())
        o1.addmm_(m1, b1.t(), beta=1.0, alpha=s1)
        ctx.save_for_backward(x_drop, drop_mask, w0, w1, a_cat, b0, b1, m_all)
        ctx.r0 = r0
        ctx.s0 = s0
        ctx.s1 = s1
        ctx.dropout_p = dropout_p
        ctx.shape = shape
        return o0.view(*shape[:-1], w0.shape[0]), o1.view(*shape[:-1], w1.shape[0])

    @staticmethod
    def backward(ctx, do0: torch.Tensor, do1: torch.Tensor):
        x_drop, drop_mask, w0, w1, a_cat, b0, b1, m_all = ctx.saved_tensors
        r0 = ctx.r0
        do0_2d = do0.contiguous().view(-1, w0.shape[0])
        do1_2d = do1.contiguous().view(-1, w1.shape[0])

        dm0 = torch.mm(do0_2d, b0)
        dm0.mul_(ctx.s0)
        dm1 = torch.mm(do1_2d, b1)
        dm1.mul_(ctx.s1)
        dm_all = torch.cat((dm0, dm1), dim=-1)

        db0 = torch.mm(do0_2d.t(), m_all[:, :r0]).mul_(ctx.s0) if ctx.needs_input_grad[3] else None
        db1 = torch.mm(do1_2d.t(), m_all[:, r0:]).mul_(ctx.s1) if ctx.needs_input_grad[7] else None
        if ctx.needs_input_grad[2] or ctx.needs_input_grad[6]:
            da_all = torch.mm(dm_all.t(), x_drop)
            da0 = da_all[:r0] if ctx.needs_input_grad[2] else None
            da1 = da_all[r0:] if ctx.needs_input_grad[6] else None
        else:
            da0 = da1 = None

        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.mm(do0_2d, w0)
            dx.addmm_(do1_2d, w1, beta=1.0, alpha=1.0)
            if ctx.dropout_p > 0.0:
                dx_lora = torch.mm(dm_all, a_cat)
                n = dx.numel()
                _masked_scale_add_kernel[(triton.cdiv(n, _ELEMWISE_BLOCK),)](
                    dx,
                    dx_lora,
                    drop_mask,
                    n,
                    1.0 / (1.0 - ctx.dropout_p),
                    BLOCK=_ELEMWISE_BLOCK,
                    num_warps=_ELEMWISE_WARPS,
                )
            else:
                dx.addmm_(dm_all, a_cat, beta=1.0, alpha=1.0)
            dx = dx.view(ctx.shape)
        return dx, None, da0, db0, None, None, da1, db1, None, None


class _FusedSharedLoRA3Function(torch.autograd.Function):
    """Three frozen-base LoRA projections sharing input ``x`` with concatenated ``lora_A`` and in-place ``dx``."""

    @staticmethod
    def forward(ctx, x, w0, a0, b0, s0: float, w1, a1, b1, s1: float, w2, a2, b2, s2: float, dropout_p: float):
        shape = x.shape
        x2d = x.contiguous().view(-1, shape[-1])
        if dropout_p > 0.0:
            x_drop, drop_mask = torch._fused_dropout(x2d, p=1.0 - dropout_p)
        else:
            x_drop = x2d
            drop_mask = x.new_empty(0, dtype=torch.uint8)
        r0 = a0.shape[0]
        r1 = r0 + a1.shape[0]
        a_cat = torch.cat((a0, a1, a2), dim=0)
        m_all = torch.mm(x_drop, a_cat.t())
        o0 = torch.mm(x2d, w0.t())
        o0.addmm_(m_all[:, :r0], b0.t(), beta=1.0, alpha=s0)
        o1 = torch.mm(x2d, w1.t())
        o1.addmm_(m_all[:, r0:r1], b1.t(), beta=1.0, alpha=s1)
        o2 = torch.mm(x2d, w2.t())
        o2.addmm_(m_all[:, r1:], b2.t(), beta=1.0, alpha=s2)
        ctx.save_for_backward(x_drop, drop_mask, w0, w1, w2, a_cat, b0, b1, b2, m_all)
        ctx.splits = (r0, r1)
        ctx.s0 = s0
        ctx.s1 = s1
        ctx.s2 = s2
        ctx.dropout_p = dropout_p
        ctx.shape = shape
        return (
            o0.view(*shape[:-1], w0.shape[0]),
            o1.view(*shape[:-1], w1.shape[0]),
            o2.view(*shape[:-1], w2.shape[0]),
        )

    @staticmethod
    def backward(ctx, do0: torch.Tensor, do1: torch.Tensor, do2: torch.Tensor):
        x_drop, drop_mask, w0, w1, w2, a_cat, b0, b1, b2, m_all = ctx.saved_tensors
        r0, r1 = ctx.splits
        do0_2d = do0.contiguous().view(-1, w0.shape[0])
        do1_2d = do1.contiguous().view(-1, w1.shape[0])
        do2_2d = do2.contiguous().view(-1, w2.shape[0])

        dm0 = torch.mm(do0_2d, b0)
        dm0.mul_(ctx.s0)
        dm1 = torch.mm(do1_2d, b1)
        dm1.mul_(ctx.s1)
        dm2 = torch.mm(do2_2d, b2)
        dm2.mul_(ctx.s2)
        dm_all = torch.cat((dm0, dm1, dm2), dim=-1)

        db0 = torch.mm(do0_2d.t(), m_all[:, :r0]).mul_(ctx.s0) if ctx.needs_input_grad[3] else None
        db1 = torch.mm(do1_2d.t(), m_all[:, r0:r1]).mul_(ctx.s1) if ctx.needs_input_grad[7] else None
        db2 = torch.mm(do2_2d.t(), m_all[:, r1:]).mul_(ctx.s2) if ctx.needs_input_grad[11] else None
        if ctx.needs_input_grad[2] or ctx.needs_input_grad[6] or ctx.needs_input_grad[10]:
            da_all = torch.mm(dm_all.t(), x_drop)
            da0 = da_all[:r0] if ctx.needs_input_grad[2] else None
            da1 = da_all[r0:r1] if ctx.needs_input_grad[6] else None
            da2 = da_all[r1:] if ctx.needs_input_grad[10] else None
        else:
            da0 = da1 = da2 = None

        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.mm(do0_2d, w0)
            dx.addmm_(do1_2d, w1, beta=1.0, alpha=1.0)
            dx.addmm_(do2_2d, w2, beta=1.0, alpha=1.0)
            if ctx.dropout_p > 0.0:
                dx_lora = torch.mm(dm_all, a_cat)
                n = dx.numel()
                _masked_scale_add_kernel[(triton.cdiv(n, _ELEMWISE_BLOCK),)](
                    dx,
                    dx_lora,
                    drop_mask,
                    n,
                    1.0 / (1.0 - ctx.dropout_p),
                    BLOCK=_ELEMWISE_BLOCK,
                    num_warps=_ELEMWISE_WARPS,
                )
            else:
                dx.addmm_(dm_all, a_cat, beta=1.0, alpha=1.0)
            dx = dx.view(ctx.shape)
        return dx, None, da0, db0, None, None, da1, db1, None, None, da2, db2, None, None


class _FusedSharedLoRA3PlusLinearFunction(torch.autograd.Function):
    """Three frozen-base LoRA projections (``q, k, v``) plus one frozen biasless linear (``gate``) sharing input ``x``."""

    @staticmethod
    def forward(ctx, x, w0, a0, b0, s0: float, w1, a1, b1, s1: float, w2, a2, b2, s2: float, w3, dropout_p: float):
        shape = x.shape
        x2d = x.contiguous().view(-1, shape[-1])
        if dropout_p > 0.0:
            x_drop, drop_mask = torch._fused_dropout(x2d, p=1.0 - dropout_p)
        else:
            x_drop = x2d
            drop_mask = x.new_empty(0, dtype=torch.uint8)
        r0 = a0.shape[0]
        r1 = r0 + a1.shape[0]
        a_cat = torch.cat((a0, a1, a2), dim=0)
        m_all = torch.mm(x_drop, a_cat.t())
        o0 = torch.mm(x2d, w0.t())
        o0.addmm_(m_all[:, :r0], b0.t(), beta=1.0, alpha=s0)
        o1 = torch.mm(x2d, w1.t())
        o1.addmm_(m_all[:, r0:r1], b1.t(), beta=1.0, alpha=s1)
        o2 = torch.mm(x2d, w2.t())
        o2.addmm_(m_all[:, r1:], b2.t(), beta=1.0, alpha=s2)
        o3 = torch.mm(x2d, w3.t())
        ctx.save_for_backward(x_drop, drop_mask, w0, w1, w2, w3, a_cat, b0, b1, b2, m_all)
        ctx.splits = (r0, r1)
        ctx.scales = (s0, s1, s2)
        ctx.dropout_p = dropout_p
        ctx.shape = shape
        return (
            o0.view(*shape[:-1], w0.shape[0]),
            o1.view(*shape[:-1], w1.shape[0]),
            o2.view(*shape[:-1], w2.shape[0]),
            o3.view(*shape[:-1], w3.shape[0]),
        )

    @staticmethod
    def backward(ctx, do0: torch.Tensor, do1: torch.Tensor, do2: torch.Tensor, do3: torch.Tensor):
        x_drop, drop_mask, w0, w1, w2, w3, a_cat, b0, b1, b2, m_all = ctx.saved_tensors
        r0, r1 = ctx.splits
        s0, s1, s2 = ctx.scales
        do0_2d = do0.contiguous().view(-1, w0.shape[0])
        do1_2d = do1.contiguous().view(-1, w1.shape[0])
        do2_2d = do2.contiguous().view(-1, w2.shape[0])
        do3_2d = do3.contiguous().view(-1, w3.shape[0])

        dm0 = torch.mm(do0_2d, b0)
        dm0.mul_(s0)
        dm1 = torch.mm(do1_2d, b1)
        dm1.mul_(s1)
        dm2 = torch.mm(do2_2d, b2)
        dm2.mul_(s2)
        dm_all = torch.cat((dm0, dm1, dm2), dim=-1)

        db0 = torch.mm(do0_2d.t(), m_all[:, :r0]).mul_(s0) if ctx.needs_input_grad[3] else None
        db1 = torch.mm(do1_2d.t(), m_all[:, r0:r1]).mul_(s1) if ctx.needs_input_grad[7] else None
        db2 = torch.mm(do2_2d.t(), m_all[:, r1:]).mul_(s2) if ctx.needs_input_grad[11] else None
        if ctx.needs_input_grad[2] or ctx.needs_input_grad[6] or ctx.needs_input_grad[10]:
            da_all = torch.mm(dm_all.t(), x_drop)
            da0 = da_all[:r0] if ctx.needs_input_grad[2] else None
            da1 = da_all[r0:r1] if ctx.needs_input_grad[6] else None
            da2 = da_all[r1:] if ctx.needs_input_grad[10] else None
        else:
            da0 = da1 = da2 = None

        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.mm(do0_2d, w0)
            dx.addmm_(do1_2d, w1, beta=1.0, alpha=1.0)
            dx.addmm_(do2_2d, w2, beta=1.0, alpha=1.0)
            dx.addmm_(do3_2d, w3, beta=1.0, alpha=1.0)
            if ctx.dropout_p > 0.0:
                dx_lora = torch.mm(dm_all, a_cat)
                n = dx.numel()
                _masked_scale_add_kernel[(triton.cdiv(n, _ELEMWISE_BLOCK),)](
                    dx,
                    dx_lora,
                    drop_mask,
                    n,
                    1.0 / (1.0 - ctx.dropout_p),
                    BLOCK=_ELEMWISE_BLOCK,
                    num_warps=_ELEMWISE_WARPS,
                )
            else:
                dx.addmm_(dm_all, a_cat, beta=1.0, alpha=1.0)
            dx = dx.view(ctx.shape)
        return dx, None, da0, db0, None, None, da1, db1, None, None, da2, db2, None, None, None


class _FusedSharedLoRA4Function(torch.autograd.Function):
    """Four frozen-base LoRA projections sharing input ``x`` (``q, k, v, gate``) with one concatenated ``lora_A`` GEMM."""

    @staticmethod
    def forward(
        ctx,
        x,
        w0,
        a0,
        b0,
        s0: float,
        w1,
        a1,
        b1,
        s1: float,
        w2,
        a2,
        b2,
        s2: float,
        w3,
        a3,
        b3,
        s3: float,
        dropout_p: float,
    ):
        shape = x.shape
        x2d = x.contiguous().view(-1, shape[-1])
        if dropout_p > 0.0:
            x_drop, drop_mask = torch._fused_dropout(x2d, p=1.0 - dropout_p)
        else:
            x_drop = x2d
            drop_mask = x.new_empty(0, dtype=torch.uint8)
        r0 = a0.shape[0]
        r1 = r0 + a1.shape[0]
        r2 = r1 + a2.shape[0]
        a_cat = torch.cat((a0, a1, a2, a3), dim=0)
        m_all = torch.mm(x_drop, a_cat.t())
        o0 = torch.mm(x2d, w0.t())
        o0.addmm_(m_all[:, :r0], b0.t(), beta=1.0, alpha=s0)
        o1 = torch.mm(x2d, w1.t())
        o1.addmm_(m_all[:, r0:r1], b1.t(), beta=1.0, alpha=s1)
        o2 = torch.mm(x2d, w2.t())
        o2.addmm_(m_all[:, r1:r2], b2.t(), beta=1.0, alpha=s2)
        o3 = torch.mm(x2d, w3.t())
        o3.addmm_(m_all[:, r2:], b3.t(), beta=1.0, alpha=s3)
        ctx.save_for_backward(x_drop, drop_mask, w0, w1, w2, w3, a_cat, b0, b1, b2, b3, m_all)
        ctx.splits = (r0, r1, r2)
        ctx.scales = (s0, s1, s2, s3)
        ctx.dropout_p = dropout_p
        ctx.shape = shape
        return (
            o0.view(*shape[:-1], w0.shape[0]),
            o1.view(*shape[:-1], w1.shape[0]),
            o2.view(*shape[:-1], w2.shape[0]),
            o3.view(*shape[:-1], w3.shape[0]),
        )

    @staticmethod
    def backward(ctx, do0: torch.Tensor, do1: torch.Tensor, do2: torch.Tensor, do3: torch.Tensor):
        x_drop, drop_mask, w0, w1, w2, w3, a_cat, b0, b1, b2, b3, m_all = ctx.saved_tensors
        r0, r1, r2 = ctx.splits
        s0, s1, s2, s3 = ctx.scales
        do0_2d = do0.contiguous().view(-1, w0.shape[0])
        do1_2d = do1.contiguous().view(-1, w1.shape[0])
        do2_2d = do2.contiguous().view(-1, w2.shape[0])
        do3_2d = do3.contiguous().view(-1, w3.shape[0])

        dm0 = torch.mm(do0_2d, b0)
        dm0.mul_(s0)
        dm1 = torch.mm(do1_2d, b1)
        dm1.mul_(s1)
        dm2 = torch.mm(do2_2d, b2)
        dm2.mul_(s2)
        dm3 = torch.mm(do3_2d, b3)
        dm3.mul_(s3)
        dm_all = torch.cat((dm0, dm1, dm2, dm3), dim=-1)

        db0 = torch.mm(do0_2d.t(), m_all[:, :r0]).mul_(s0) if ctx.needs_input_grad[3] else None
        db1 = torch.mm(do1_2d.t(), m_all[:, r0:r1]).mul_(s1) if ctx.needs_input_grad[7] else None
        db2 = torch.mm(do2_2d.t(), m_all[:, r1:r2]).mul_(s2) if ctx.needs_input_grad[11] else None
        db3 = torch.mm(do3_2d.t(), m_all[:, r2:]).mul_(s3) if ctx.needs_input_grad[15] else None
        if ctx.needs_input_grad[2] or ctx.needs_input_grad[6] or ctx.needs_input_grad[10] or ctx.needs_input_grad[14]:
            da_all = torch.mm(dm_all.t(), x_drop)
            da0 = da_all[:r0] if ctx.needs_input_grad[2] else None
            da1 = da_all[r0:r1] if ctx.needs_input_grad[6] else None
            da2 = da_all[r1:r2] if ctx.needs_input_grad[10] else None
            da3 = da_all[r2:] if ctx.needs_input_grad[14] else None
        else:
            da0 = da1 = da2 = da3 = None

        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.mm(do0_2d, w0)
            dx.addmm_(do1_2d, w1, beta=1.0, alpha=1.0)
            dx.addmm_(do2_2d, w2, beta=1.0, alpha=1.0)
            dx.addmm_(do3_2d, w3, beta=1.0, alpha=1.0)
            if ctx.dropout_p > 0.0:
                dx_lora = torch.mm(dm_all, a_cat)
                n = dx.numel()
                _masked_scale_add_kernel[(triton.cdiv(n, _ELEMWISE_BLOCK),)](
                    dx,
                    dx_lora,
                    drop_mask,
                    n,
                    1.0 / (1.0 - ctx.dropout_p),
                    BLOCK=_ELEMWISE_BLOCK,
                    num_warps=_ELEMWISE_WARPS,
                )
            else:
                dx.addmm_(dm_all, a_cat, beta=1.0, alpha=1.0)
            dx = dx.view(ctx.shape)
        return dx, None, da0, db0, None, None, da1, db1, None, None, da2, db2, None, None, da3, db3, None, None


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``(x * rsqrt(mean(x^2) + eps)) * (1 + weight)`` in fp32 cast to ``x.dtype``."""
    if x.is_cuda and weight.is_cuda and x.shape[-1] <= _MAX_NORM_BLOCK:
        return _RMSNormFunction.apply(x, weight, eps, True)
    xf = x.float()
    return ((xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)) * (1.0 + weight.float())).type_as(x)


def scaled_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``(x * rsqrt(mean(x^2) + eps)) * weight`` in fp32 cast to ``x.dtype``."""
    if x.is_cuda and weight.is_cuda and x.shape[-1] <= _MAX_NORM_BLOCK:
        return _RMSNormFunction.apply(x, weight, eps, False)
    xf = x.float()
    return ((xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)) * weight.float()).type_as(x)


def centered_rms_norm_residual_add(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """``residual + centered_rms_norm(x, weight, eps)`` in one kernel."""
    if x.is_cuda and residual.is_cuda and weight.is_cuda and x.shape[-1] <= _MAX_NORM_BLOCK:
        return _CenteredRMSNormResidualAddFunction.apply(x, residual, weight, eps)
    return residual + centered_rms_norm(x, weight, eps)


def centered_rms_norm_residual_pre_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``res_mid = residual + centered_rms_norm(x, post_w)`` and ``centered_rms_norm(res_mid, pre_w)``."""
    if (
        x.is_cuda
        and residual.is_cuda
        and post_weight.is_cuda
        and pre_weight.is_cuda
        and x.shape[-1] <= _MAX_NORM_BLOCK
    ):
        return _CenteredRMSNormResidualPreNormFunction.apply(x, residual, post_weight, pre_weight, post_eps, pre_eps)
    res_mid = residual + centered_rms_norm(x, post_weight, post_eps)
    return res_mid, centered_rms_norm(res_mid, pre_weight, pre_eps)


def weightless_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """``x * rsqrt(mean(x^2) + eps)`` in fp32 cast to ``x.dtype``."""
    if x.is_cuda and x.shape[-1] <= _MAX_NORM_BLOCK:
        return _WeightlessRMSNormFunction.apply(x, eps)
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).type_as(x)


def qk_norm_scale_rope(
    x: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    scale: float,
    *,
    bshd_layout: bool = False,
) -> torch.Tensor:
    """Weightless RMSNorm, optional query ``scale``, optional RoPE, and ``[B, S, H, D] -> [B, H, S, D]`` transpose."""
    dim = x.shape[-1]
    half = dim // 2
    if x.is_cuda and dim % 2 == 0 and dim <= _MAX_HEAD_DIM and half > 0 and (half & (half - 1)) == 0:
        return _QKNormScaleRoPEFunction.apply(x, cos, sin, eps, scale, bshd_layout)
    out = weightless_rms_norm(x, eps).transpose(1, 2)
    if scale != 1.0:
        out = out * scale
    if cos is not None and sin is not None:
        c = cos.unsqueeze(1)
        s = sin.unsqueeze(1)
        rot = torch.cat((-out[..., half:], out[..., :half]), dim=-1)
        out = (out * c) + (rot * s)
    return out


def qk_norm_scale_rope_pair(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    q_scale: float,
    *,
    bshd_layout: bool = False,
    return_bshd: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q+K weightless RMSNorm, query ``q_scale``, and optional RoPE in one launch with 4-head cos/sin reuse."""
    dim = q.shape[-1]
    half = dim // 2
    if (
        q.is_cuda
        and k.is_cuda
        and k.shape[-1] == dim
        and dim % 2 == 0
        and dim <= _MAX_HEAD_DIM
        and half > 0
        and (half & (half - 1)) == 0
    ):
        return _QKNormScaleRoPEPairFunction.apply(q, k, cos, sin, eps, q_scale, bshd_layout, return_bshd)
    q_out = qk_norm_scale_rope(q, cos, sin, eps, q_scale, bshd_layout=bshd_layout)
    k_out = qk_norm_scale_rope(k, cos, sin, eps, 1.0, bshd_layout=bshd_layout)
    if return_bshd:
        return q_out.transpose(1, 2).contiguous(), k_out.transpose(1, 2).contiguous()
    return q_out, k_out


def sigmoid_gate(attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``attn_out * sigmoid(gate)`` without saving ``sigmoid(gate)``."""
    if attn_out.is_cuda and gate.is_cuda:
        return _SigmoidGateFunction.apply(attn_out, gate)
    return attn_out * torch.sigmoid(gate)


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Streaming 1D ``silu(gate) * up`` with fused 1-pass backward."""
    if gate.is_cuda and up.is_cuda:
        return _FusedSwiGLUFunction.apply(gate, up)
    return F.silu(gate) * up


def fused_shared_linear_2(x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two Full-FT biasless linears on shared input ``x`` with in-place ``addmm_`` backward."""
    if x.is_cuda and w0.is_cuda and w1.is_cuda:
        return _FusedSharedLinear2Function.apply(x, w0, w1)
    return F.linear(x, w0), F.linear(x, w1)


def fused_shared_linear_4(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Four Full-FT biasless linears on shared input ``x`` with in-place ``addmm_`` backward."""
    if x.is_cuda and w0.is_cuda and w1.is_cuda and w2.is_cuda and w3.is_cuda:
        return _FusedSharedLinear4Function.apply(x, w0, w1, w2, w3)
    return F.linear(x, w0), F.linear(x, w1), F.linear(x, w2), F.linear(x, w3)


def fused_lora_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """``F.linear(x, weight) + F.linear(F.linear(dropout(x), lora_a), lora_b) * scaling`` for a frozen base."""
    if x.is_cuda and weight.is_cuda and lora_a.is_cuda and lora_b.is_cuda and dropout_p < 1.0:
        return _FusedLoRALinearFunction.apply(x, weight, lora_a, lora_b, scaling, dropout_p)
    x_in = F.dropout(x, p=dropout_p, training=True) if dropout_p > 0.0 else x
    return F.linear(x, weight) + F.linear(F.linear(x_in, lora_a), lora_b) * scaling


def fused_shared_lora_2(
    x: torch.Tensor,
    w0: torch.Tensor,
    a0: torch.Tensor,
    b0: torch.Tensor,
    s0: float,
    w1: torch.Tensor,
    a1: torch.Tensor,
    b1: torch.Tensor,
    s1: float,
    dropout_p: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two frozen-base LoRA linears on shared input ``x`` with concatenated ``lora_A`` and in-place ``dx``."""
    if x.is_cuda and w0.is_cuda and w1.is_cuda and dropout_p < 1.0:
        return _FusedSharedLoRA2Function.apply(x, w0, a0, b0, s0, w1, a1, b1, s1, dropout_p)
    return fused_lora_linear(x, w0, a0, b0, s0, dropout_p), fused_lora_linear(x, w1, a1, b1, s1, dropout_p)


def fused_shared_lora_3(
    x: torch.Tensor,
    w0: torch.Tensor,
    a0: torch.Tensor,
    b0: torch.Tensor,
    s0: float,
    w1: torch.Tensor,
    a1: torch.Tensor,
    b1: torch.Tensor,
    s1: float,
    w2: torch.Tensor,
    a2: torch.Tensor,
    b2: torch.Tensor,
    s2: float,
    dropout_p: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Three frozen-base LoRA linears on shared input ``x`` with concatenated ``lora_A`` and in-place ``dx``."""
    if x.is_cuda and w0.is_cuda and w1.is_cuda and w2.is_cuda and dropout_p < 1.0:
        return _FusedSharedLoRA3Function.apply(x, w0, a0, b0, s0, w1, a1, b1, s1, w2, a2, b2, s2, dropout_p)
    return (
        fused_lora_linear(x, w0, a0, b0, s0, dropout_p),
        fused_lora_linear(x, w1, a1, b1, s1, dropout_p),
        fused_lora_linear(x, w2, a2, b2, s2, dropout_p),
    )


def fused_shared_lora_3_plus_linear(
    x: torch.Tensor,
    w0: torch.Tensor,
    a0: torch.Tensor,
    b0: torch.Tensor,
    s0: float,
    w1: torch.Tensor,
    a1: torch.Tensor,
    b1: torch.Tensor,
    s1: float,
    w2: torch.Tensor,
    a2: torch.Tensor,
    b2: torch.Tensor,
    s2: float,
    w3: torch.Tensor,
    dropout_p: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Three frozen-base LoRA projections plus one frozen biasless linear sharing input ``x``."""
    if x.is_cuda and w0.is_cuda and w1.is_cuda and w2.is_cuda and w3.is_cuda and dropout_p < 1.0:
        return _FusedSharedLoRA3PlusLinearFunction.apply(
            x, w0, a0, b0, s0, w1, a1, b1, s1, w2, a2, b2, s2, w3, dropout_p
        )
    return (
        fused_lora_linear(x, w0, a0, b0, s0, dropout_p),
        fused_lora_linear(x, w1, a1, b1, s1, dropout_p),
        fused_lora_linear(x, w2, a2, b2, s2, dropout_p),
        F.linear(x, w3),
    )


def fused_shared_lora_4(
    x: torch.Tensor,
    w0: torch.Tensor,
    a0: torch.Tensor,
    b0: torch.Tensor,
    s0: float,
    w1: torch.Tensor,
    a1: torch.Tensor,
    b1: torch.Tensor,
    s1: float,
    w2: torch.Tensor,
    a2: torch.Tensor,
    b2: torch.Tensor,
    s2: float,
    w3: torch.Tensor,
    a3: torch.Tensor,
    b3: torch.Tensor,
    s3: float,
    dropout_p: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Four frozen-base LoRA linears on shared input ``x`` with concatenated ``lora_A`` and in-place ``dx``."""
    if x.is_cuda and w0.is_cuda and w1.is_cuda and w2.is_cuda and w3.is_cuda and dropout_p < 1.0:
        return _FusedSharedLoRA4Function.apply(
            x, w0, a0, b0, s0, w1, a1, b1, s1, w2, a2, b2, s2, w3, a3, b3, s3, dropout_p
        )
    return (
        fused_lora_linear(x, w0, a0, b0, s0, dropout_p),
        fused_lora_linear(x, w1, a1, b1, s1, dropout_p),
        fused_lora_linear(x, w2, a2, b2, s2, dropout_p),
        fused_lora_linear(x, w3, a3, b3, s3, dropout_p),
    )


def warm_muse_glimmer_kernels(device: torch.device, dtype: torch.dtype, hidden_size: int, head_dim: int) -> None:
    """Pre-compile Muse Glimmer's CUDA C++ and Triton binaries (forward and backward) at load time."""
    if device.type != "cuda":
        return
    if cuda_muse_glimmer_ops_enabled():
        get_muse_glimmer_cuda_ext()
    if hidden_size <= _MAX_NORM_BLOCK:
        x = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=True)
        res = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=True)
        w = torch.zeros((hidden_size,), device=device, dtype=dtype, requires_grad=True)
        w2 = torch.zeros((hidden_size,), device=device, dtype=dtype, requires_grad=True)
        centered_rms_norm(x, w, 1e-5).sum().backward()
        scaled_rms_norm(x, w, 1e-5).sum().backward()
        centered_rms_norm_residual_add(x, res, w, 1e-8).sum().backward()
        rm, yn = centered_rms_norm_residual_pre_norm(x, res, w, w2, 1e-8, 1e-5)
        (rm.sum() + yn.sum()).backward()
        weightless_rms_norm(x, 1e-5).sum().backward()

    half = head_dim // 2
    if head_dim % 2 == 0 and head_dim <= _MAX_HEAD_DIM and half > 0 and (half & (half - 1)) == 0:
        q = torch.zeros((1, 2, 4, head_dim), device=device, dtype=dtype, requires_grad=True)
        k = torch.zeros((1, 2, 2, head_dim), device=device, dtype=dtype, requires_grad=True)
        cos = torch.ones((1, 2, head_dim), device=device, dtype=dtype)
        sin = torch.zeros((1, 2, head_dim), device=device, dtype=dtype)
        q_o, k_o = qk_norm_scale_rope_pair(q, k, cos, sin, 1e-5, 1.0, bshd_layout=True, return_bshd=True)
        (q_o.sum() + k_o.sum()).backward()
        q_o2, k_o2 = qk_norm_scale_rope_pair(q, k, None, None, 1e-5, 1.0, bshd_layout=True, return_bshd=False)
        (q_o2.sum() + k_o2.sum()).backward()

    a = torch.zeros((2, 64), device=device, dtype=dtype, requires_grad=True)
    g = torch.zeros((2, 64), device=device, dtype=dtype, requires_grad=True)
    sigmoid_gate(a, g).sum().backward()
    fused_swiglu(a, g).sum().backward()
    w_base = torch.zeros((64, 64), device=device, dtype=dtype)
    wa = torch.zeros((8, 64), device=device, dtype=dtype, requires_grad=True)
    wb = torch.zeros((64, 8), device=device, dtype=dtype, requires_grad=True)
    fused_lora_linear(a, w_base, wa, wb, 1.0, 0.05).sum().backward()
