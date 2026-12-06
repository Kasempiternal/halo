"""Fused Triton kernels and epilogue-fused LoRA linear for Muse Glimmer's text decoder: centered ``(1 + w)`` RMSNorm,
post-norm residual add, weightless QK-norm with query scale and RoPE, sigmoid attention gating, and frozen-base
``addmm_`` LoRA projections."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_MAX_NORM_BLOCK = 8192
_MAX_HEAD_DIM = 256
_DW_BLOCK_ROWS = 64
_ELEMWISE_BLOCK = 1024


def _norm_block(width: int) -> tuple[int, int]:
    block = triton.next_power_of_2(width)
    warps = 4 if block <= 1024 else 8
    return block, warps


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rmsnorm_fwd_kernel(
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
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    y = (x * rstd) * (1.0 + w)
    if HAS_RESIDUAL:
        res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
        y = y + res
    tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + row * stride_y + cols, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rmsnorm_bwd_dx_kernel(
    x_ptr,
    w_ptr,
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
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    xn = x * rstd
    g = dy * (1.0 + w)
    dot = tl.sum(g * xn, axis=0) / N
    dx = (g - xn * dot) * rstd
    tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rmsnorm_bwd_dw_partial_kernel(
    x_ptr,
    dy_ptr,
    rstd_ptr,
    dw_partial_ptr,
    n_rows,
    stride_x,
    stride_dy,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    block_id = tl.program_id(0).to(tl.int64)
    row0 = block_id * BLOCK_ROWS
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for r in range(BLOCK_ROWS):
        row = row0 + r
        if row < n_rows:
            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row)
            acc += dy * (x * rstd)
    tl.store(dw_partial_ptr + block_id * N + cols, acc, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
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
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    rstd_post = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps_post)
    res_mid = res + (x * rstd_post) * (1.0 + w_post)
    res_mid_out = res_mid.to(res_mid_ptr.dtype.element_ty)
    tl.store(res_mid_ptr + row * stride_rm + cols, res_mid_out, mask=mask)
    tl.store(rstd_post_ptr + row, rstd_post)

    rm = res_mid_out.to(tl.float32)
    rstd_pre = tl.rsqrt(tl.sum(rm * rm, axis=0) / N + eps_pre)
    y = (rm * rstd_pre) * (1.0 + w_pre)
    tl.store(rstd_pre_ptr + row, rstd_pre)
    tl.store(y_ptr + row * stride_y + cols, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rmsnorm_residual_pre_norm_bwd_kernel(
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
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    d_rm = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if HAS_DRES_SKIP:
        d_rm += tl.load(dres_skip_ptr + row * stride_drs + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_DY:
        rm = tl.load(res_mid_ptr + row * stride_rm + cols, mask=mask, other=0.0).to(tl.float32)
        w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        rstd_pre = tl.load(rstd_pre_ptr + row)
        rn = rm * rstd_pre
        g_pre = dy * (1.0 + w_pre)
        dot_pre = tl.sum(g_pre * rn, axis=0) / N
        d_rm += (g_pre - rn * dot_pre) * rstd_pre

    if WRITE_DRES:
        tl.store(dres_mid_ptr + row * stride_drm + cols, d_rm, mask=mask)

    if WRITE_DX:
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        rstd_post = tl.load(rstd_post_ptr + row)
        xn = x * rstd_post
        g_post = d_rm * (1.0 + w_post)
        dot_post = tl.sum(g_post * xn, axis=0) / N
        dx = (g_post - xn * dot_post) * rstd_post
        tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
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
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + row * stride_y + cols, x * rstd, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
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
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    xn = x * rstd
    dot = tl.sum(dy * xn, axis=0) / N
    tl.store(dx_ptr + row * stride_dx + cols, (dy - xn * dot) * rstd, mask=mask)


@triton.jit(do_not_specialize=["seq_len", "n_heads"])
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
    """Reads ``[B, S, H, D]`` and writes transposed contiguous ``[B, H, S, D]`` in one pass."""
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


@triton.jit(do_not_specialize=["seq_len", "n_heads"])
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
    """Reads transposed ``dy [B, H, S, D]`` and writes ``dx [B, S, H, D]`` in one pass."""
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


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_fwd_kernel(a_ptr, g_ptr, o_ptr, n_elements, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tl.multiple_of(off, 8)
    mask = off < n_elements
    a = tl.load(a_ptr + off, mask=mask).to(tl.float32)
    g = tl.load(g_ptr + off, mask=mask).to(tl.float32)
    tl.store(o_ptr + off, a * tl.sigmoid(g), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_bwd_kernel(a_ptr, g_ptr, do_ptr, da_ptr, dg_ptr, n_elements, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tl.multiple_of(off, 8)
    mask = off < n_elements
    a = tl.load(a_ptr + off, mask=mask).to(tl.float32)
    g = tl.load(g_ptr + off, mask=mask).to(tl.float32)
    do = tl.load(do_ptr + off, mask=mask).to(tl.float32)
    sig = tl.sigmoid(g)
    tl.store(da_ptr + off, do * sig, mask=mask)
    tl.store(dg_ptr + off, do * a * sig * (1.0 - sig), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _masked_scale_add_kernel(dx_ptr, dxl_ptr, mask_ptr, n_elements, inv_keep, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tl.multiple_of(off, 8)
    in_bounds = off < n_elements
    dx = tl.load(dx_ptr + off, mask=in_bounds, other=0.0).to(tl.float32)
    dxl = tl.load(dxl_ptr + off, mask=in_bounds, other=0.0).to(tl.float32)
    keep = tl.load(mask_ptr + off, mask=in_bounds, other=0) != 0
    tl.store(dx_ptr + off, tl.where(keep, dx + dxl * inv_keep, dx), mask=in_bounds)


def _dw_centered_rmsnorm(
    x2d: torch.Tensor, dy2d: torch.Tensor, rstd: torch.Tensor, weight_dtype: torch.dtype
) -> torch.Tensor:
    n_rows, width = x2d.shape
    block_n, warps = _norm_block(width)
    n_blocks = triton.cdiv(n_rows, _DW_BLOCK_ROWS)
    partial = torch.empty((n_blocks, width), device=x2d.device, dtype=torch.float32)
    _centered_rmsnorm_bwd_dw_partial_kernel[(n_blocks,)](
        x2d,
        dy2d,
        rstd,
        partial,
        n_rows,
        x2d.stride(0),
        dy2d.stride(0),
        N=width,
        BLOCK_N=block_n,
        BLOCK_ROWS=_DW_BLOCK_ROWS,
        num_warps=warps,
    )
    return partial.sum(dim=0).to(weight_dtype)


class _CenteredRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        shape = x.shape
        width = shape[-1]
        x2d = x.contiguous().view(-1, width)
        n_rows = x2d.shape[0]
        y = torch.empty_like(x2d)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_n, warps = _norm_block(width)
        _centered_rmsnorm_fwd_kernel[(n_rows,)](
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
        width = x2d.shape[-1]
        dy2d = dy.contiguous().view(-1, width)
        n_rows = x2d.shape[0]
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(x2d)
            block_n, warps = _norm_block(width)
            _centered_rmsnorm_bwd_dx_kernel[(n_rows,)](
                x2d,
                weight,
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
            dx = dx.view(ctx.shape)
        dw = _dw_centered_rmsnorm(x2d, dy2d, rstd, weight.dtype) if ctx.needs_input_grad[1] else None
        return dx, dw, None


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
        block_n, warps = _norm_block(width)
        _centered_rmsnorm_fwd_kernel[(n_rows,)](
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
        width = x2d.shape[-1]
        dy2d = dy.contiguous().view(-1, width)
        n_rows = x2d.shape[0]
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(x2d)
            block_n, warps = _norm_block(width)
            _centered_rmsnorm_bwd_dx_kernel[(n_rows,)](
                x2d,
                weight,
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
            dx = dx.view(ctx.shape)
        dres = dy if ctx.needs_input_grad[1] else None
        dw = _dw_centered_rmsnorm(x2d, dy2d, rstd, weight.dtype) if ctx.needs_input_grad[2] else None
        return dx, dres, dw, None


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
        drs2d = d_res_skip.contiguous().view(-1, width) if has_drs else x2d
        dy2d = dy.contiguous().view(-1, width) if has_dy else x2d

        need_dx = ctx.needs_input_grad[0]
        need_dres = ctx.needs_input_grad[1]
        need_dw_post = ctx.needs_input_grad[2]
        need_dw_pre = ctx.needs_input_grad[3]
        write_dres = need_dres or need_dw_post

        dx = torch.empty_like(x2d) if need_dx else x2d
        dres_mid = torch.empty_like(x2d) if write_dres else x2d
        block_n, warps = _norm_block(width)
        _centered_rmsnorm_residual_pre_norm_bwd_kernel[(n_rows,)](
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
            WRITE_DRES=write_dres,
            N=width,
            BLOCK_N=block_n,
            num_warps=warps,
        )
        dw_post = _dw_centered_rmsnorm(x2d, dres_mid, rstd_post, post_weight.dtype) if need_dw_post else None
        dw_pre = (
            _dw_centered_rmsnorm(res_mid, dy2d, rstd_pre, pre_weight.dtype)
            if (need_dw_pre and has_dy)
            else (torch.zeros_like(pre_weight) if need_dw_pre else None)
        )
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
        x4d = x.contiguous()
        if bshd_layout:
            # Contiguous [B, S, H, D] returned as a zero-copy [B, H, S, D] view so Flash Attention's
            # `.transpose(1, 2)` receives an already-contiguous [B, S, H, D] buffer with no copy.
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
        dx = torch.empty_like(x4d)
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


class _SigmoidGateFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        a = attn_out.contiguous()
        g = gate.contiguous()
        out = torch.empty_like(a)
        n = a.numel()
        _sigmoid_gate_fwd_kernel[(triton.cdiv(n, _ELEMWISE_BLOCK),)](a, g, out, n, BLOCK=_ELEMWISE_BLOCK, num_warps=4)
        ctx.save_for_backward(a, g)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        a, g = ctx.saved_tensors
        do = dout.contiguous()
        da = torch.empty_like(a)
        dg = torch.empty_like(g)
        n = a.numel()
        _sigmoid_gate_bwd_kernel[(triton.cdiv(n, _ELEMWISE_BLOCK),)](
            a, g, do, da, dg, n, BLOCK=_ELEMWISE_BLOCK, num_warps=4
        )
        return da, dg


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
        x2d = x.reshape(-1, shape[-1])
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
        do2d = dout.reshape(-1, weight.shape[0])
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
                    num_warps=4,
                )
            else:
                dx.addmm_(d_mid, lora_a, beta=1.0, alpha=1.0)
            dx = dx.view(ctx.shape)
        return dx, None, d_lora_a, d_lora_b, None, None


class _FusedSharedLoRA2Function(torch.autograd.Function):
    """Two frozen-base LoRA projections sharing input ``x`` (like fused ``gate_up_proj``): runs dropout once, uses
    cuBLAS ``addmm_`` to accumulate ``dx`` and ``dx_lora`` in-place, and runs one masked add."""

    @staticmethod
    def forward(ctx, x, w0, a0, b0, s0: float, w1, a1, b1, s1: float, dropout_p: float):
        shape = x.shape
        x2d = x.reshape(-1, shape[-1])
        if dropout_p > 0.0:
            x_drop, drop_mask = torch._fused_dropout(x2d, p=1.0 - dropout_p)
        else:
            x_drop = x2d
            drop_mask = x.new_empty(0, dtype=torch.uint8)
        m0 = torch.mm(x_drop, a0.t())
        m1 = torch.mm(x_drop, a1.t())
        o0 = torch.mm(x2d, w0.t())
        o0.addmm_(m0, b0.t(), beta=1.0, alpha=s0)
        o1 = torch.mm(x2d, w1.t())
        o1.addmm_(m1, b1.t(), beta=1.0, alpha=s1)
        ctx.save_for_backward(x_drop, drop_mask, w0, a0, b0, m0, w1, a1, b1, m1)
        ctx.s0 = s0
        ctx.s1 = s1
        ctx.dropout_p = dropout_p
        ctx.shape = shape
        return o0.view(*shape[:-1], w0.shape[0]), o1.view(*shape[:-1], w1.shape[0])

    @staticmethod
    def backward(ctx, do0: torch.Tensor, do1: torch.Tensor):
        x_drop, drop_mask, w0, a0, b0, m0, w1, a1, b1, m1 = ctx.saved_tensors
        do0_2d = do0.reshape(-1, w0.shape[0])
        do1_2d = do1.reshape(-1, w1.shape[0])

        dm0 = torch.mm(do0_2d, b0)
        dm0.mul_(ctx.s0)
        dm1 = torch.mm(do1_2d, b1)
        dm1.mul_(ctx.s1)

        db0 = torch.mm(do0_2d.t(), m0).mul_(ctx.s0) if ctx.needs_input_grad[3] else None
        da0 = torch.mm(dm0.t(), x_drop) if ctx.needs_input_grad[2] else None
        db1 = torch.mm(do1_2d.t(), m1).mul_(ctx.s1) if ctx.needs_input_grad[7] else None
        da1 = torch.mm(dm1.t(), x_drop) if ctx.needs_input_grad[6] else None

        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.mm(do0_2d, w0)
            dx.addmm_(do1_2d, w1, beta=1.0, alpha=1.0)
            if ctx.dropout_p > 0.0:
                dx_lora = torch.mm(dm0, a0)
                dx_lora.addmm_(dm1, a1, beta=1.0, alpha=1.0)
                n = dx.numel()
                _masked_scale_add_kernel[(triton.cdiv(n, _ELEMWISE_BLOCK),)](
                    dx,
                    dx_lora,
                    drop_mask,
                    n,
                    1.0 / (1.0 - ctx.dropout_p),
                    BLOCK=_ELEMWISE_BLOCK,
                    num_warps=4,
                )
            else:
                dx.addmm_(dm0, a0, beta=1.0, alpha=1.0)
                dx.addmm_(dm1, a1, beta=1.0, alpha=1.0)
            dx = dx.view(ctx.shape)
        return dx, None, da0, db0, None, None, da1, db1, None, None


class _FusedSharedLoRA3Function(torch.autograd.Function):
    """Three frozen-base LoRA projections sharing input ``x`` (like fused ``qkv_proj``): runs dropout once, uses
    cuBLAS ``addmm_`` to accumulate ``dx`` and ``dx_lora`` in-place, and runs one masked add."""

    @staticmethod
    def forward(ctx, x, w0, a0, b0, s0: float, w1, a1, b1, s1: float, w2, a2, b2, s2: float, dropout_p: float):
        shape = x.shape
        x2d = x.reshape(-1, shape[-1])
        if dropout_p > 0.0:
            x_drop, drop_mask = torch._fused_dropout(x2d, p=1.0 - dropout_p)
        else:
            x_drop = x2d
            drop_mask = x.new_empty(0, dtype=torch.uint8)
        m0 = torch.mm(x_drop, a0.t())
        m1 = torch.mm(x_drop, a1.t())
        m2 = torch.mm(x_drop, a2.t())
        o0 = torch.mm(x2d, w0.t())
        o0.addmm_(m0, b0.t(), beta=1.0, alpha=s0)
        o1 = torch.mm(x2d, w1.t())
        o1.addmm_(m1, b1.t(), beta=1.0, alpha=s1)
        o2 = torch.mm(x2d, w2.t())
        o2.addmm_(m2, b2.t(), beta=1.0, alpha=s2)
        ctx.save_for_backward(x_drop, drop_mask, w0, a0, b0, m0, w1, a1, b1, m1, w2, a2, b2, m2)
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
        x_drop, drop_mask, w0, a0, b0, m0, w1, a1, b1, m1, w2, a2, b2, m2 = ctx.saved_tensors
        do0_2d = do0.reshape(-1, w0.shape[0])
        do1_2d = do1.reshape(-1, w1.shape[0])
        do2_2d = do2.reshape(-1, w2.shape[0])

        dm0 = torch.mm(do0_2d, b0)
        dm0.mul_(ctx.s0)
        dm1 = torch.mm(do1_2d, b1)
        dm1.mul_(ctx.s1)
        dm2 = torch.mm(do2_2d, b2)
        dm2.mul_(ctx.s2)

        db0 = torch.mm(do0_2d.t(), m0).mul_(ctx.s0) if ctx.needs_input_grad[3] else None
        da0 = torch.mm(dm0.t(), x_drop) if ctx.needs_input_grad[2] else None
        db1 = torch.mm(do1_2d.t(), m1).mul_(ctx.s1) if ctx.needs_input_grad[7] else None
        da1 = torch.mm(dm1.t(), x_drop) if ctx.needs_input_grad[6] else None
        db2 = torch.mm(do2_2d.t(), m2).mul_(ctx.s2) if ctx.needs_input_grad[11] else None
        da2 = torch.mm(dm2.t(), x_drop) if ctx.needs_input_grad[10] else None

        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.mm(do0_2d, w0)
            dx.addmm_(do1_2d, w1, beta=1.0, alpha=1.0)
            dx.addmm_(do2_2d, w2, beta=1.0, alpha=1.0)
            if ctx.dropout_p > 0.0:
                dx_lora = torch.mm(dm0, a0)
                dx_lora.addmm_(dm1, a1, beta=1.0, alpha=1.0)
                dx_lora.addmm_(dm2, a2, beta=1.0, alpha=1.0)
                n = dx.numel()
                _masked_scale_add_kernel[(triton.cdiv(n, _ELEMWISE_BLOCK),)](
                    dx,
                    dx_lora,
                    drop_mask,
                    n,
                    1.0 / (1.0 - ctx.dropout_p),
                    BLOCK=_ELEMWISE_BLOCK,
                    num_warps=4,
                )
            else:
                dx.addmm_(dm0, a0, beta=1.0, alpha=1.0)
                dx.addmm_(dm1, a1, beta=1.0, alpha=1.0)
                dx.addmm_(dm2, a2, beta=1.0, alpha=1.0)
            dx = dx.view(ctx.shape)
        return dx, None, da0, db0, None, None, da1, db1, None, None, da2, db2, None, None


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``(x * rsqrt(mean(x^2) + eps)) * (1 + weight)`` in fp32 cast to ``x.dtype``."""
    if x.is_cuda and weight.is_cuda and x.shape[-1] <= _MAX_NORM_BLOCK:
        return _CenteredRMSNormFunction.apply(x, weight, eps)
    xf = x.float()
    return ((xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)) * (1.0 + weight.float())).type_as(x)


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


def sigmoid_gate(attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``attn_out * sigmoid(gate)`` without saving ``sigmoid(gate)``."""
    if attn_out.is_cuda and gate.is_cuda:
        return _SigmoidGateFunction.apply(attn_out, gate)
    return attn_out * torch.sigmoid(gate)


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
    """Two frozen-base LoRA linears on shared input ``x`` with shared dropout and in-place ``dx``."""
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
    """Three frozen-base LoRA linears on shared input ``x`` with shared dropout and in-place ``dx``."""
    if x.is_cuda and w0.is_cuda and w1.is_cuda and w2.is_cuda and dropout_p < 1.0:
        return _FusedSharedLoRA3Function.apply(x, w0, a0, b0, s0, w1, a1, b1, s1, w2, a2, b2, s2, dropout_p)
    return (
        fused_lora_linear(x, w0, a0, b0, s0, dropout_p),
        fused_lora_linear(x, w1, a1, b1, s1, dropout_p),
        fused_lora_linear(x, w2, a2, b2, s2, dropout_p),
    )


def warm_muse_glimmer_kernels(device: torch.device, dtype: torch.dtype, hidden_size: int, head_dim: int) -> None:
    """Pre-compile Muse Glimmer's Triton binaries (forward and backward) at load time."""
    if device.type != "cuda":
        return
    if hidden_size <= _MAX_NORM_BLOCK:
        x = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=True)
        res = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=True)
        w = torch.zeros((hidden_size,), device=device, dtype=dtype, requires_grad=True)
        w2 = torch.zeros((hidden_size,), device=device, dtype=dtype, requires_grad=True)
        centered_rms_norm(x, w, 1e-5).sum().backward()
        centered_rms_norm_residual_add(x, res, w, 1e-8).sum().backward()
        rm, yn = centered_rms_norm_residual_pre_norm(x, res, w, w2, 1e-8, 1e-5)
        (rm.sum() + yn.sum()).backward()
        weightless_rms_norm(x, 1e-5).sum().backward()

    half = head_dim // 2
    if head_dim % 2 == 0 and head_dim <= _MAX_HEAD_DIM and half > 0 and (half & (half - 1)) == 0:
        q = torch.zeros((1, 2, 2, head_dim), device=device, dtype=dtype, requires_grad=True)
        cos = torch.ones((1, 2, head_dim), device=device, dtype=dtype)
        sin = torch.zeros((1, 2, head_dim), device=device, dtype=dtype)
        qk_norm_scale_rope(q, cos, sin, 1e-5, 1.0, bshd_layout=True).sum().backward()
        qk_norm_scale_rope(q, None, None, 1e-5, 1.0, bshd_layout=True).sum().backward()

    a = torch.zeros((2, 64), device=device, dtype=dtype, requires_grad=True)
    g = torch.zeros((2, 64), device=device, dtype=dtype, requires_grad=True)
    sigmoid_gate(a, g).sum().backward()
    w_base = torch.zeros((64, 64), device=device, dtype=dtype)
    wa = torch.zeros((8, 64), device=device, dtype=dtype, requires_grad=True)
    wb = torch.zeros((64, 8), device=device, dtype=dtype, requires_grad=True)
    fused_lora_linear(a, w_base, wa, wb, 1.0, 0.05).sum().backward()
