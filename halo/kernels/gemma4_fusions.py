"""Fused Triton SM90 layer fusion kernels for Gemma 4 26B-A4B (BSHD norm+RoPE, layer boundaries, router)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_MAX_NORM_BLOCK = 8192
_MAX_HEAD_DIM = 512
_MAX_ROUTER_EXPERTS = 256
def _dw_block_rows(n_rows: int) -> int:
    if n_rows <= 1024:
        return 8
    if n_rows <= 4096:
        return 16
    if n_rows <= 16384:
        return 32
    return 64


def _norm_block(width: int) -> tuple[int, int]:
    block = triton.next_power_of_2(width)
    warps = 4 if block <= 1024 else 8
    return block, warps


# ---------------------------------------------------------------------------
# Suite 1: Zero-copy BSHD RMSNorm + RoPE, k_eq_v dual KV, weightless V norm
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["seq_len", "n_heads"])
def _rmsnorm_rope_bshd_fwd_kernel(
    x_ptr,
    w_ptr,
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
    HALF_D: tl.constexpr,
):
    """Reads ``[B, S, H, D]`` looping heads per token to load ``w/cos/sin`` once; exact bf16 intermediate rounding."""
    tok = tl.program_id(0).to(tl.int64)
    b = tok // seq_len
    s = tok % seq_len
    if b >= batch_size:
        return
    j = tl.arange(0, HALF_D)
    w0 = tl.load(w_ptr + j).to(tl.float32)
    w1 = tl.load(w_ptr + HALF_D + j).to(tl.float32)
    c_base = cos_ptr + b * stride_cb + s * stride_cs
    s_base = sin_ptr + b * stride_cb + s * stride_cs
    c0 = tl.load(c_base + j).to(tl.float32)
    c1 = tl.load(c_base + HALF_D + j).to(tl.float32)
    s0 = tl.load(s_base + j).to(tl.float32)
    s1 = tl.load(s_base + HALF_D + j).to(tl.float32)

    out_dtype = y_ptr.dtype.element_ty
    x_tok = x_ptr + b * stride_xb + s * stride_xs
    y_tok = y_ptr + b * stride_yb + s * stride_ys
    rstd_tok = rstd_ptr + tok * n_heads

    for head in range(n_heads):
        x_base = x_tok + head * stride_xh
        x0 = tl.load(x_base + j).to(tl.float32)
        x1 = tl.load(x_base + HALF_D + j).to(tl.float32)
        rstd = tl.rsqrt((tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / (2.0 * HALF_D) + eps)
        tl.store(rstd_tok + head, rstd)

        u0 = ((x0 * rstd) * w0).to(out_dtype).to(tl.float32)
        u1 = ((x1 * rstd) * w1).to(out_dtype).to(tl.float32)
        y0 = (u0 * c0).to(out_dtype).to(tl.float32) + (-u1 * s0).to(out_dtype).to(tl.float32)
        y1 = (u1 * c1).to(out_dtype).to(tl.float32) + (u0 * s1).to(out_dtype).to(tl.float32)

        y_base = y_tok + head * stride_yh
        tl.store(y_base + j, y0)
        tl.store(y_base + HALF_D + j, y1)


@triton.jit(do_not_specialize=["seq_len", "n_heads", "total_toks", "grid_size"])
def _rmsnorm_rope_bshd_bwd_kernel(
    x_ptr,
    w_ptr,
    cos_ptr,
    sin_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    dw_partial_ptr,
    seq_len,
    n_heads,
    total_toks,
    grid_size,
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
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    HALF_D: tl.constexpr,
):
    """Persistent token-strided backward looping heads to load ``w/cos/sin`` once and minimize ``dw_partial`` rows."""
    pid = tl.program_id(0).to(tl.int64)
    step = grid_size.to(tl.int64)
    j = tl.arange(0, HALF_D)
    w0 = tl.load(w_ptr + j).to(tl.float32)
    w1 = tl.load(w_ptr + HALF_D + j).to(tl.float32)

    acc_w0 = tl.zeros((HALF_D,), dtype=tl.float32)
    acc_w1 = tl.zeros((HALF_D,), dtype=tl.float32)

    tok = pid
    while tok < total_toks:
        b = tok // seq_len
        s = tok % seq_len
        c_base = cos_ptr + b * stride_cb + s * stride_cs
        s_base = sin_ptr + b * stride_cb + s * stride_cs
        c0 = tl.load(c_base + j).to(tl.float32)
        c1 = tl.load(c_base + HALF_D + j).to(tl.float32)
        s0 = tl.load(s_base + j).to(tl.float32)
        s1 = tl.load(s_base + HALF_D + j).to(tl.float32)

        x_tok = x_ptr + b * stride_xb + s * stride_xs
        dy_tok = dy_ptr + b * stride_dyb + s * stride_dys
        dx_tok = dx_ptr + b * stride_dxb + s * stride_dxs
        rstd_tok = rstd_ptr + tok * n_heads

        for head in range(n_heads):
            dy_base = dy_tok + head * stride_dyh
            dy0 = tl.load(dy_base + j).to(tl.float32)
            dy1 = tl.load(dy_base + HALF_D + j).to(tl.float32)
            g0 = dy0 * c0 + dy1 * s1
            g1 = dy1 * c1 - dy0 * s0

            x_base = x_tok + head * stride_xh
            x0 = tl.load(x_base + j).to(tl.float32)
            x1 = tl.load(x_base + HALF_D + j).to(tl.float32)
            rstd = tl.load(rstd_tok + head)
            u0 = x0 * rstd
            u1 = x1 * rstd

            if COMPUTE_DW:
                acc_w0 += g0 * u0
                acc_w1 += g1 * u1

            if COMPUTE_DX:
                gw0 = g0 * w0
                gw1 = g1 * w1
                dot = (tl.sum(gw0 * u0, axis=0) + tl.sum(gw1 * u1, axis=0)) / (2.0 * HALF_D)
                dx_base = dx_tok + head * stride_dxh
                tl.store(dx_base + j, (gw0 - u0 * dot) * rstd)
                tl.store(dx_base + HALF_D + j, (gw1 - u1 * dot) * rstd)
        tok += step

    if COMPUTE_DW:
        dw_base = dw_partial_ptr + pid * (2 * HALF_D)
        tl.store(dw_base + j, acc_w0)
        tl.store(dw_base + HALF_D + j, acc_w1)


@triton.jit(do_not_specialize=["seq_len", "n_heads"])
def _keqv_norm_rope_bshd_fwd_kernel(
    k_raw_ptr,
    w_k_ptr,
    cos_ptr,
    sin_ptr,
    k_out_ptr,
    v_out_ptr,
    rstd_ptr,
    batch_size,
    seq_len,
    n_heads,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_cb,
    stride_cs,
    eps,
    HALF_D: tl.constexpr,
):
    """Loops heads per token to load ``w/cos/sin`` once, computing both ``k_out`` (norm+RoPE) and ``v_out``."""
    tok = tl.program_id(0).to(tl.int64)
    b = tok // seq_len
    s = tok % seq_len
    if b >= batch_size:
        return
    j = tl.arange(0, HALF_D)
    w0 = tl.load(w_k_ptr + j).to(tl.float32)
    w1 = tl.load(w_k_ptr + HALF_D + j).to(tl.float32)
    c_base = cos_ptr + b * stride_cb + s * stride_cs
    s_base = sin_ptr + b * stride_cb + s * stride_cs
    c0 = tl.load(c_base + j).to(tl.float32)
    c1 = tl.load(c_base + HALF_D + j).to(tl.float32)
    s0 = tl.load(s_base + j).to(tl.float32)
    s1 = tl.load(s_base + HALF_D + j).to(tl.float32)

    out_dtype = k_out_ptr.dtype.element_ty
    x_tok = k_raw_ptr + b * stride_xb + s * stride_xs
    k_tok = k_out_ptr + b * stride_kb + s * stride_ks
    v_tok = v_out_ptr + b * stride_vb + s * stride_vs
    rstd_tok = rstd_ptr + tok * n_heads

    for head in range(n_heads):
        x_base = x_tok + head * stride_xh
        x0 = tl.load(x_base + j).to(tl.float32)
        x1 = tl.load(x_base + HALF_D + j).to(tl.float32)
        rstd = tl.rsqrt((tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / (2.0 * HALF_D) + eps)
        tl.store(rstd_tok + head, rstd)

        xn0 = x0 * rstd
        xn1 = x1 * rstd
        v_base = v_tok + head * stride_vh
        tl.store(v_base + j, xn0)
        tl.store(v_base + HALF_D + j, xn1)

        u0 = (xn0 * w0).to(out_dtype).to(tl.float32)
        u1 = (xn1 * w1).to(out_dtype).to(tl.float32)
        k0 = (u0 * c0).to(out_dtype).to(tl.float32) + (-u1 * s0).to(out_dtype).to(tl.float32)
        k1 = (u1 * c1).to(out_dtype).to(tl.float32) + (u0 * s1).to(out_dtype).to(tl.float32)
        k_base = k_tok + head * stride_kh
        tl.store(k_base + j, k0)
        tl.store(k_base + HALF_D + j, k1)


@triton.jit(do_not_specialize=["seq_len", "n_heads", "total_toks", "grid_size"])
def _keqv_norm_rope_bshd_bwd_kernel(
    k_raw_ptr,
    w_k_ptr,
    cos_ptr,
    sin_ptr,
    dk_ptr,
    dv_ptr,
    rstd_ptr,
    dk_raw_ptr,
    dw_k_partial_ptr,
    seq_len,
    n_heads,
    total_toks,
    grid_size,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_dkb,
    stride_dkh,
    stride_dks,
    stride_dvb,
    stride_dvh,
    stride_dvs,
    stride_dxb,
    stride_dxs,
    stride_dxh,
    stride_cb,
    stride_cs,
    HAS_DK: tl.constexpr,
    HAS_DV: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    HALF_D: tl.constexpr,
):
    """Persistent token-strided backward combining ``dk`` and ``dv`` across heads in one pass."""
    pid = tl.program_id(0).to(tl.int64)
    step = grid_size.to(tl.int64)
    j = tl.arange(0, HALF_D)
    w0 = tl.load(w_k_ptr + j).to(tl.float32)
    w1 = tl.load(w_k_ptr + HALF_D + j).to(tl.float32)

    acc_w0 = tl.zeros((HALF_D,), dtype=tl.float32)
    acc_w1 = tl.zeros((HALF_D,), dtype=tl.float32)

    tok = pid
    while tok < total_toks:
        b = tok // seq_len
        s = tok % seq_len
        if HAS_DK:
            c_base = cos_ptr + b * stride_cb + s * stride_cs
            s_base = sin_ptr + b * stride_cb + s * stride_cs
            c0 = tl.load(c_base + j).to(tl.float32)
            c1 = tl.load(c_base + HALF_D + j).to(tl.float32)
            s0 = tl.load(s_base + j).to(tl.float32)
            s1 = tl.load(s_base + HALF_D + j).to(tl.float32)

        x_tok = k_raw_ptr + b * stride_xb + s * stride_xs
        dk_tok = dk_ptr + b * stride_dkb + s * stride_dks
        dv_tok = dv_ptr + b * stride_dvb + s * stride_dvs
        dx_tok = dk_raw_ptr + b * stride_dxb + s * stride_dxs
        rstd_tok = rstd_ptr + tok * n_heads

        for head in range(n_heads):
            x_base = x_tok + head * stride_xh
            x0 = tl.load(x_base + j).to(tl.float32)
            x1 = tl.load(x_base + HALF_D + j).to(tl.float32)
            rstd = tl.load(rstd_tok + head)
            u0 = x0 * rstd
            u1 = x1 * rstd

            g0 = tl.zeros((HALF_D,), dtype=tl.float32)
            g1 = tl.zeros((HALF_D,), dtype=tl.float32)

            if HAS_DK:
                dk_base = dk_tok + head * stride_dkh
                dk0 = tl.load(dk_base + j).to(tl.float32)
                dk1 = tl.load(dk_base + HALF_D + j).to(tl.float32)
                gk0 = dk0 * c0 + dk1 * s1
                gk1 = dk1 * c1 - dk0 * s0
                if COMPUTE_DW:
                    acc_w0 += gk0 * u0
                    acc_w1 += gk1 * u1
                if COMPUTE_DX:
                    g0 += gk0 * w0
                    g1 += gk1 * w1

            if HAS_DV and COMPUTE_DX:
                dv_base = dv_tok + head * stride_dvh
                g0 += tl.load(dv_base + j).to(tl.float32)
                g1 += tl.load(dv_base + HALF_D + j).to(tl.float32)

            if COMPUTE_DX:
                dot = (tl.sum(g0 * u0, axis=0) + tl.sum(g1 * u1, axis=0)) / (2.0 * HALF_D)
                dx_base = dx_tok + head * stride_dxh
                tl.store(dx_base + j, (g0 - u0 * dot) * rstd)
                tl.store(dx_base + HALF_D + j, (g1 - u1 * dot) * rstd)
        tok += step

    if COMPUTE_DW:
        dw_base = dw_k_partial_ptr + pid * (2 * HALF_D)
        tl.store(dw_base + j, acc_w0)
        tl.store(dw_base + HALF_D + j, acc_w1)


@triton.jit(do_not_specialize=["seq_len", "n_heads"])
def _weightless_rmsnorm_bshd_fwd_kernel(
    x_ptr,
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
    eps,
    HEAD_DIM: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    b = tok // seq_len
    s = tok % seq_len
    if b >= batch_size:
        return
    cols = tl.arange(0, HEAD_DIM)
    x_base = x_ptr + b * stride_xb + s * stride_xs + head * stride_xh
    x = tl.load(x_base + cols).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / HEAD_DIM + eps)
    tl.store(rstd_ptr + tok * n_heads + head, rstd)
    y_base = y_ptr + b * stride_yb + head * stride_yh + s * stride_ys
    tl.store(y_base + cols, x * rstd)


@triton.jit(do_not_specialize=["seq_len", "n_heads"])
def _weightless_rmsnorm_bshd_bwd_kernel(
    x_ptr,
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
    HEAD_DIM: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    b = tok // seq_len
    s = tok % seq_len
    if b >= batch_size:
        return
    cols = tl.arange(0, HEAD_DIM)
    x_base = x_ptr + b * stride_xb + s * stride_xs + head * stride_xh
    dy_base = dy_ptr + b * stride_dyb + head * stride_dyh + s * stride_dys
    x = tl.load(x_base + cols).to(tl.float32)
    dy = tl.load(dy_base + cols).to(tl.float32)
    rstd = tl.load(rstd_ptr + tok * n_heads + head)
    xn = x * rstd
    dot = tl.sum(dy * xn, axis=0) / HEAD_DIM
    dx_base = dx_ptr + b * stride_dxb + s * stride_dxs + head * stride_dxh
    tl.store(dx_base + cols, (dy - xn * dot) * rstd)


class _RMSNormRoPEBSHDFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        bshd_view: bool,
    ) -> torch.Tensor:
        batch, seq, heads, dim = x.shape
        x4d = x.contiguous()
        w1d = weight.contiguous()
        cos_t = cos.contiguous()
        sin_t = sin.contiguous()
        if bshd_view:
            y = torch.empty((batch, seq, heads, dim), device=x.device, dtype=x.dtype).transpose(1, 2)
        else:
            y = torch.empty((batch, heads, seq, dim), device=x.device, dtype=x.dtype)
        rstd = torch.empty((batch * seq, heads), device=x.device, dtype=torch.float32)
        stride_cb = cos_t.stride(0) if cos_t.ndim == 3 and cos_t.shape[0] > 1 else 0
        stride_cs = cos_t.stride(-2)
        half_d = dim // 2
        warps = 2 if half_d <= 128 else 4
        _rmsnorm_rope_bshd_fwd_kernel[(batch * seq,)](
            x4d,
            w1d,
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
            HALF_D=half_d,
            num_warps=warps,
        )
        ctx.save_for_backward(x4d, w1d, cos_t, sin_t, rstd)
        ctx.shape = (batch, seq, heads, dim)
        ctx.weight_dtype = weight.dtype
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x4d, w1d, cos_t, sin_t, rstd = ctx.saved_tensors
        batch, seq, heads, dim = ctx.shape
        dy4d = dy if dy.stride(-1) == 1 else dy.contiguous()
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        if not need_dx and not need_dw:
            return None, None, None, None, None, None

        total_toks = batch * seq
        grid_size = min(total_toks, 264) if need_dw else min(total_toks, 1056)
        dx = torch.empty_like(x4d) if need_dx else x4d
        dw_partial = (
            torch.empty((grid_size, dim), device=x4d.device, dtype=torch.float32)
            if need_dw
            else w1d.new_empty(0, dtype=torch.float32)
        )
        stride_cb = cos_t.stride(0) if cos_t.ndim == 3 and cos_t.shape[0] > 1 else 0
        stride_cs = cos_t.stride(-2)
        half_d = dim // 2
        warps = 2 if half_d <= 128 else 4
        _rmsnorm_rope_bshd_bwd_kernel[(grid_size,)](
            x4d,
            w1d,
            cos_t,
            sin_t,
            dy4d,
            rstd,
            dx,
            dw_partial,
            seq,
            heads,
            total_toks,
            grid_size,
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
            COMPUTE_DX=need_dx,
            COMPUTE_DW=need_dw,
            HALF_D=half_d,
            num_warps=warps,
        )
        dw = dw_partial.sum(dim=0).to(ctx.weight_dtype) if need_dw else None
        return dx if need_dx else None, dw, None, None, None, None


class _KEqVNormRoPEBSHDFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        k_raw: torch.Tensor,
        k_norm_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        bshd_view: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq, heads, dim = k_raw.shape
        x4d = k_raw.contiguous()
        w1d = k_norm_weight.contiguous()
        cos_t = cos.contiguous()
        sin_t = sin.contiguous()
        if bshd_view:
            k_out = torch.empty((batch, seq, heads, dim), device=k_raw.device, dtype=k_raw.dtype).transpose(1, 2)
            v_out = torch.empty((batch, seq, heads, dim), device=k_raw.device, dtype=k_raw.dtype).transpose(1, 2)
        else:
            k_out = torch.empty((batch, heads, seq, dim), device=k_raw.device, dtype=k_raw.dtype)
            v_out = torch.empty((batch, heads, seq, dim), device=k_raw.device, dtype=k_raw.dtype)
        rstd = torch.empty((batch * seq, heads), device=k_raw.device, dtype=torch.float32)
        stride_cb = cos_t.stride(0) if cos_t.ndim == 3 and cos_t.shape[0] > 1 else 0
        stride_cs = cos_t.stride(-2)
        half_d = dim // 2
        warps = 2 if half_d <= 128 else 4
        _keqv_norm_rope_bshd_fwd_kernel[(batch * seq,)](
            x4d,
            w1d,
            cos_t,
            sin_t,
            k_out,
            v_out,
            rstd,
            batch,
            seq,
            heads,
            x4d.stride(0),
            x4d.stride(1),
            x4d.stride(2),
            k_out.stride(0),
            k_out.stride(1),
            k_out.stride(2),
            v_out.stride(0),
            v_out.stride(1),
            v_out.stride(2),
            stride_cb,
            stride_cs,
            eps,
            HALF_D=half_d,
            num_warps=warps,
        )
        ctx.save_for_backward(x4d, w1d, cos_t, sin_t, rstd)
        ctx.shape = (batch, seq, heads, dim)
        ctx.weight_dtype = k_norm_weight.dtype
        return k_out, v_out

    @staticmethod
    def backward(ctx, dk: torch.Tensor | None, dv: torch.Tensor | None):
        x4d, w1d, cos_t, sin_t, rstd = ctx.saved_tensors
        batch, seq, heads, dim = ctx.shape
        has_dk = dk is not None
        has_dv = dv is not None
        need_dx = ctx.needs_input_grad[0] and (has_dk or has_dv)
        need_dw = ctx.needs_input_grad[1] and has_dk
        if not need_dx and not need_dw:
            dw_zero = torch.zeros_like(w1d) if ctx.needs_input_grad[1] else None
            return None, dw_zero, None, None, None, None

        dk4d = (dk if dk.stride(-1) == 1 else dk.contiguous()) if has_dk else x4d
        dv4d = (dv if dv.stride(-1) == 1 else dv.contiguous()) if has_dv else x4d
        total_toks = batch * seq
        grid_size = min(total_toks, 264) if need_dw else min(total_toks, 1056)
        dk_raw = torch.empty_like(x4d) if need_dx else x4d
        dw_partial = (
            torch.empty((grid_size, dim), device=x4d.device, dtype=torch.float32)
            if need_dw
            else w1d.new_empty(0, dtype=torch.float32)
        )
        stride_cb = cos_t.stride(0) if cos_t.ndim == 3 and cos_t.shape[0] > 1 else 0
        stride_cs = cos_t.stride(-2)
        half_d = dim // 2
        warps = 2 if half_d <= 128 else 4
        _keqv_norm_rope_bshd_bwd_kernel[(grid_size,)](
            x4d,
            w1d,
            cos_t,
            sin_t,
            dk4d,
            dv4d,
            rstd,
            dk_raw,
            dw_partial,
            seq,
            heads,
            total_toks,
            grid_size,
            x4d.stride(0),
            x4d.stride(1),
            x4d.stride(2),
            dk4d.stride(0),
            dk4d.stride(1),
            dk4d.stride(2),
            dv4d.stride(0),
            dv4d.stride(1),
            dv4d.stride(2),
            dk_raw.stride(0),
            dk_raw.stride(1),
            dk_raw.stride(2),
            stride_cb,
            stride_cs,
            HAS_DK=has_dk,
            HAS_DV=has_dv,
            COMPUTE_DX=need_dx,
            COMPUTE_DW=need_dw,
            HALF_D=half_d,
            num_warps=warps,
        )
        dw = (
            dw_partial.sum(dim=0).to(ctx.weight_dtype)
            if need_dw
            else (torch.zeros_like(w1d) if ctx.needs_input_grad[1] else None)
        )
        return dk_raw if need_dx else None, dw, None, None, None, None


class _WeightlessRMSNormBSHDFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v_raw: torch.Tensor, eps: float, bshd_view: bool) -> torch.Tensor:
        batch, seq, heads, dim = v_raw.shape
        x4d = v_raw.contiguous()
        if bshd_view:
            y = torch.empty((batch, seq, heads, dim), device=v_raw.device, dtype=v_raw.dtype).transpose(1, 2)
        else:
            y = torch.empty((batch, heads, seq, dim), device=v_raw.device, dtype=v_raw.dtype)
        rstd = torch.empty((batch * seq, heads), device=v_raw.device, dtype=torch.float32)
        warps = 2 if dim <= 256 else 4
        _weightless_rmsnorm_bshd_fwd_kernel[(batch * seq, heads)](
            x4d,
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
            eps,
            HEAD_DIM=dim,
            num_warps=warps,
        )
        ctx.save_for_backward(x4d, rstd)
        ctx.shape = (batch, seq, heads, dim)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x4d, rstd = ctx.saved_tensors
        batch, seq, heads, dim = ctx.shape
        if not ctx.needs_input_grad[0]:
            return None, None, None
        dy4d = dy if dy.stride(-1) == 1 else dy.contiguous()
        dx = torch.empty_like(x4d)
        warps = 2 if dim <= 256 else 4
        _weightless_rmsnorm_bshd_bwd_kernel[(batch * seq, heads)](
            x4d,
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
            HEAD_DIM=dim,
            num_warps=warps,
        )
        return dx, None, None


# ---------------------------------------------------------------------------
# Suite 2: Fused post-attn residual + 3-way pre-MLP / pre-MoE / router norm
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows"])
def _post_attn_residual_3way_norm_fwd_kernel(
    attn_ptr,
    res_ptr,
    w_post_ptr,
    w_pre1_ptr,
    w_pre2_ptr,
    w_rtr_ptr,
    res_mid_ptr,
    h_mlp_ptr,
    h_moe_ptr,
    h_rtr_ptr,
    rstd_post_ptr,
    rstd_mid_ptr,
    n_rows,
    stride_a,
    stride_res,
    stride_rm,
    stride_hm1,
    stride_hm2,
    stride_hr,
    scalar_root_size,
    eps,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    out_dtype = res_mid_ptr.dtype.element_ty

    a = tl.load(attn_ptr + row * stride_a + cols, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w_pre1 = tl.load(w_pre1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w_pre2 = tl.load(w_pre2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w_rtr = tl.load(w_rtr_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    rstd_post = tl.rsqrt(tl.sum(a * a, axis=0) / N + eps)
    tl.store(rstd_post_ptr + row, rstd_post)

    post_norm = ((a * rstd_post) * w_post).to(out_dtype).to(tl.float32)
    res_mid_out = (res.to(out_dtype).to(tl.float32) + post_norm).to(out_dtype)
    tl.store(res_mid_ptr + row * stride_rm + cols, res_mid_out, mask=mask)

    rm = res_mid_out.to(tl.float32)
    rstd_mid = tl.rsqrt(tl.sum(rm * rm, axis=0) / N + eps)
    tl.store(rstd_mid_ptr + row, rstd_mid)

    rn = rm * rstd_mid
    tl.store(h_mlp_ptr + row * stride_hm1 + cols, rn * w_pre1, mask=mask)
    tl.store(h_moe_ptr + row * stride_hm2 + cols, rn * w_pre2, mask=mask)

    rn_cast = rn.to(out_dtype).to(tl.float32)
    h_rtr_scaled = (rn_cast * w_rtr).to(out_dtype).to(tl.float32)
    tl.store(h_rtr_ptr + row * stride_hr + cols, h_rtr_scaled * scalar_root_size, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "num_ctas"])
def _post_attn_residual_3way_norm_bwd_kernel(
    attn_ptr,
    res_mid_ptr,
    w_post_ptr,
    w_pre1_ptr,
    w_pre2_ptr,
    w_rtr_ptr,
    d_res_skip_ptr,
    d_h_mlp_ptr,
    d_h_moe_ptr,
    d_h_rtr_ptr,
    rstd_post_ptr,
    rstd_mid_ptr,
    d_attn_ptr,
    d_res_ptr,
    dw_partial_ptr,
    n_rows,
    num_ctas,
    stride_a,
    stride_rm,
    stride_drs,
    stride_dhm1,
    stride_dhm2,
    stride_dhr,
    stride_da,
    stride_dres,
    scalar_root_size,
    HAS_DRS: tl.constexpr,
    HAS_MLP: tl.constexpr,
    HAS_MOE: tl.constexpr,
    HAS_RTR: tl.constexpr,
    WRITE_DA: tl.constexpr,
    WRITE_DRES: tl.constexpr,
    NEED_DW_POST: tl.constexpr,
    NEED_DW_PRE1: tl.constexpr,
    NEED_DW_PRE2: tl.constexpr,
    NEED_DW_RTR: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-pass persistent CTA-strided backward computing ``(d_attn, d_res)`` and all 4 ``dw`` partials."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32) if WRITE_DA else tl.zeros((BLOCK_N,), dtype=tl.float32)
    w_pre1 = tl.load(w_pre1_ptr + cols, mask=mask, other=0.0).to(tl.float32) if HAS_MLP else tl.zeros((BLOCK_N,), dtype=tl.float32)
    w_pre2 = tl.load(w_pre2_ptr + cols, mask=mask, other=0.0).to(tl.float32) if HAS_MOE else tl.zeros((BLOCK_N,), dtype=tl.float32)
    w_rtr = tl.load(w_rtr_ptr + cols, mask=mask, other=0.0).to(tl.float32) if HAS_RTR else tl.zeros((BLOCK_N,), dtype=tl.float32)

    acc_post = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_pre1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_pre2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_rtr = tl.zeros((BLOCK_N,), dtype=tl.float32)

    NEED_RN: tl.constexpr = HAS_MLP or HAS_MOE or HAS_RTR
    NEED_POST: tl.constexpr = WRITE_DA or NEED_DW_POST

    for row in range(pid, n_rows, num_ctas):
        d_rm = tl.zeros((BLOCK_N,), dtype=tl.float32)
        if HAS_DRS:
            d_rm += tl.load(d_res_skip_ptr + row * stride_drs + cols, mask=mask, other=0.0).to(tl.float32)

        if NEED_RN:
            rm = tl.load(res_mid_ptr + row * stride_rm + cols, mask=mask, other=0.0).to(tl.float32)
            rstd_mid = tl.load(rstd_mid_ptr + row)
            rn = rm * rstd_mid

            g_mid = tl.zeros((BLOCK_N,), dtype=tl.float32)
            if HAS_MLP:
                d_mlp = tl.load(d_h_mlp_ptr + row * stride_dhm1 + cols, mask=mask, other=0.0).to(tl.float32)
                g_mid += d_mlp * w_pre1
                if NEED_DW_PRE1:
                    acc_pre1 += d_mlp * rn
            if HAS_MOE:
                d_moe = tl.load(d_h_moe_ptr + row * stride_dhm2 + cols, mask=mask, other=0.0).to(tl.float32)
                g_mid += d_moe * w_pre2
                if NEED_DW_PRE2:
                    acc_pre2 += d_moe * rn
            if HAS_RTR:
                d_rtr = tl.load(d_h_rtr_ptr + row * stride_dhr + cols, mask=mask, other=0.0).to(tl.float32)
                g_mid += d_rtr * (w_rtr * scalar_root_size)
                if NEED_DW_RTR:
                    acc_rtr += d_rtr * (rn * scalar_root_size)

            dot_mid = tl.sum(g_mid * rn, axis=0) / N
            d_rm += (g_mid - rn * dot_mid) * rstd_mid

        if WRITE_DRES:
            tl.store(d_res_ptr + row * stride_dres + cols, d_rm, mask=mask)

        if NEED_POST:
            a = tl.load(attn_ptr + row * stride_a + cols, mask=mask, other=0.0).to(tl.float32)
            rstd_post = tl.load(rstd_post_ptr + row)
            xn = a * rstd_post
            if NEED_DW_POST:
                acc_post += d_rm * xn
            if WRITE_DA:
                g_post = d_rm * w_post
                dot_post = tl.sum(g_post * xn, axis=0) / N
                tl.store(d_attn_ptr + row * stride_da + cols, (g_post - xn * dot_post) * rstd_post, mask=mask)

    if NEED_DW_POST:
        tl.store(dw_partial_ptr + (0 * num_ctas + pid) * N + cols, acc_post, mask=mask)
    if NEED_DW_PRE1:
        tl.store(dw_partial_ptr + (1 * num_ctas + pid) * N + cols, acc_pre1, mask=mask)
    if NEED_DW_PRE2:
        tl.store(dw_partial_ptr + (2 * num_ctas + pid) * N + cols, acc_pre2, mask=mask)
    if NEED_DW_RTR:
        tl.store(dw_partial_ptr + (3 * num_ctas + pid) * N + cols, acc_rtr, mask=mask)


class _PostAttnResidual3WayNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        attn_out: torch.Tensor,
        residual: torch.Tensor,
        w_post_attn: torch.Tensor,
        w_pre1: torch.Tensor,
        w_pre2: torch.Tensor,
        w_router_scale: torch.Tensor,
        scalar_root_size: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        shape = attn_out.shape
        width = shape[-1]
        a2d = attn_out.contiguous().view(-1, width)
        res2d = residual.contiguous().view(-1, width)
        n_rows = a2d.shape[0]
        res_mid = torch.empty_like(a2d)
        h_mlp = torch.empty_like(a2d)
        h_moe = torch.empty_like(a2d)
        h_rtr = torch.empty_like(a2d)
        rstd_post = torch.empty((n_rows,), device=attn_out.device, dtype=torch.float32)
        rstd_mid = torch.empty((n_rows,), device=attn_out.device, dtype=torch.float32)
        block_n, warps = _norm_block(width)
        _post_attn_residual_3way_norm_fwd_kernel[(n_rows,)](
            a2d,
            res2d,
            w_post_attn,
            w_pre1,
            w_pre2,
            w_router_scale,
            res_mid,
            h_mlp,
            h_moe,
            h_rtr,
            rstd_post,
            rstd_mid,
            n_rows,
            a2d.stride(0),
            res2d.stride(0),
            res_mid.stride(0),
            h_mlp.stride(0),
            h_moe.stride(0),
            h_rtr.stride(0),
            float(scalar_root_size),
            float(eps),
            N=width,
            BLOCK_N=block_n,
            num_warps=warps,
        )
        ctx.save_for_backward(a2d, res_mid, w_post_attn, w_pre1, w_pre2, w_router_scale, rstd_post, rstd_mid)
        ctx.shape = shape
        ctx.scalar_root_size = float(scalar_root_size)
        return res_mid.view(shape), h_mlp.view(shape), h_moe.view(shape), h_rtr.view(shape)

    @staticmethod
    def backward(
        ctx,
        d_res_skip: torch.Tensor | None,
        d_h_mlp: torch.Tensor | None,
        d_h_moe: torch.Tensor | None,
        d_h_router: torch.Tensor | None,
    ):
        a2d, res_mid, w_post, w_pre1, w_pre2, w_rtr, rstd_post, rstd_mid = ctx.saved_tensors
        width = a2d.shape[-1]
        n_rows = a2d.shape[0]
        has_drs = d_res_skip is not None
        has_mlp = d_h_mlp is not None
        has_moe = d_h_moe is not None
        has_rtr = d_h_router is not None

        drs2d = d_res_skip.contiguous().view(-1, width) if has_drs else a2d
        dmlp2d = d_h_mlp.contiguous().view(-1, width) if has_mlp else a2d
        dmoe2d = d_h_moe.contiguous().view(-1, width) if has_moe else a2d
        drtr2d = d_h_router.contiguous().view(-1, width) if has_rtr else a2d

        need_da = ctx.needs_input_grad[0]
        need_dres = ctx.needs_input_grad[1]
        need_dw_post = ctx.needs_input_grad[2]
        need_dw_pre1 = ctx.needs_input_grad[3] and has_mlp
        need_dw_pre2 = ctx.needs_input_grad[4] and has_moe
        need_dw_rtr = ctx.needs_input_grad[5] and has_rtr
        any_dw = need_dw_post or need_dw_pre1 or need_dw_pre2 or need_dw_rtr

        dw_post = None
        dw_pre1 = torch.zeros_like(w_pre1) if (ctx.needs_input_grad[3] and not has_mlp) else None
        dw_pre2 = torch.zeros_like(w_pre2) if (ctx.needs_input_grad[4] and not has_moe) else None
        dw_rtr = torch.zeros_like(w_rtr) if (ctx.needs_input_grad[5] and not has_rtr) else None

        if not (need_da or need_dres or any_dw):
            return None, None, dw_post, dw_pre1, dw_pre2, dw_rtr, None, None

        d_attn = torch.empty_like(a2d) if need_da else a2d
        d_res = torch.empty_like(a2d) if need_dres else a2d
        block_n, warps = _norm_block(width)
        num_ctas = min(n_rows, 264)
        dw_partial = (
            torch.empty((4, num_ctas, width), device=a2d.device, dtype=torch.float32)
            if any_dw
            else a2d.new_empty(0, dtype=torch.float32)
        )

        _post_attn_residual_3way_norm_bwd_kernel[(num_ctas,)](
            a2d,
            res_mid,
            w_post,
            w_pre1,
            w_pre2,
            w_rtr,
            drs2d,
            dmlp2d,
            dmoe2d,
            drtr2d,
            rstd_post,
            rstd_mid,
            d_attn,
            d_res,
            dw_partial,
            n_rows,
            num_ctas,
            a2d.stride(0),
            res_mid.stride(0),
            drs2d.stride(0),
            dmlp2d.stride(0),
            dmoe2d.stride(0),
            drtr2d.stride(0),
            d_attn.stride(0),
            d_res.stride(0),
            ctx.scalar_root_size,
            HAS_DRS=has_drs,
            HAS_MLP=has_mlp,
            HAS_MOE=has_moe,
            HAS_RTR=has_rtr,
            WRITE_DA=need_da,
            WRITE_DRES=need_dres,
            NEED_DW_POST=need_dw_post,
            NEED_DW_PRE1=need_dw_pre1,
            NEED_DW_PRE2=need_dw_pre2,
            NEED_DW_RTR=need_dw_rtr,
            N=width,
            BLOCK_N=block_n,
            num_warps=warps,
        )

        if any_dw:
            if w_post.dtype == w_pre1.dtype == w_pre2.dtype == w_rtr.dtype:
                dw_sums = dw_partial.sum(dim=1).to(w_post.dtype)
                if need_dw_post:
                    dw_post = dw_sums[0]
                if need_dw_pre1:
                    dw_pre1 = dw_sums[1]
                if need_dw_pre2:
                    dw_pre2 = dw_sums[2]
                if need_dw_rtr:
                    dw_rtr = dw_sums[3]
            else:
                dw_sums = dw_partial.sum(dim=1)
                if need_dw_post:
                    dw_post = dw_sums[0].to(w_post.dtype)
                if need_dw_pre1:
                    dw_pre1 = dw_sums[1].to(w_pre1.dtype)
                if need_dw_pre2:
                    dw_pre2 = dw_sums[2].to(w_pre2.dtype)
                if need_dw_rtr:
                    dw_rtr = dw_sums[3].to(w_rtr.dtype)

        return (
            d_attn.view(ctx.shape) if need_da else None,
            d_res.view(ctx.shape) if need_dres else None,
            dw_post,
            dw_pre1,
            dw_pre2,
            dw_rtr,
            None,
            None,
        )


# ---------------------------------------------------------------------------
# Suite 3: Fused post-FFN dual norm + post-FFN norm + residual + layer_scalar
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows"])
def _post_ffn_dual_norm_residual_scalar_fwd_kernel(
    mlp_ptr,
    moe_ptr,
    res_mid_ptr,
    w1_ptr,
    w2_ptr,
    w_ffn_ptr,
    ls_ptr,
    out_ptr,
    rstd1_ptr,
    rstd2_ptr,
    rstd_post_ptr,
    n_rows,
    stride_m1,
    stride_m2,
    stride_rm,
    stride_o,
    eps,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    out_dtype = out_ptr.dtype.element_ty

    x1 = tl.load(mlp_ptr + row * stride_m1 + cols, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(moe_ptr + row * stride_m2 + cols, mask=mask, other=0.0).to(tl.float32)
    res_mid = tl.load(res_mid_ptr + row * stride_rm + cols, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w_ffn = tl.load(w_ffn_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    ls = tl.load(ls_ptr).to(tl.float32)

    rstd1 = tl.rsqrt(tl.sum(x1 * x1, axis=0) / N + eps)
    rstd2 = tl.rsqrt(tl.sum(x2 * x2, axis=0) / N + eps)
    tl.store(rstd1_ptr + row, rstd1)
    tl.store(rstd2_ptr + row, rstd2)

    h1 = ((x1 * rstd1) * w1).to(out_dtype).to(tl.float32)
    h2 = ((x2 * rstd2) * w2).to(out_dtype).to(tl.float32)
    s_out = (h1 + h2).to(out_dtype)
    s = s_out.to(tl.float32)

    rstd_post = tl.rsqrt(tl.sum(s * s, axis=0) / N + eps)
    tl.store(rstd_post_ptr + row, rstd_post)

    hp = ((s * rstd_post) * w_ffn).to(out_dtype).to(tl.float32)
    res_plus_hp = (res_mid.to(out_dtype).to(tl.float32) + hp).to(out_dtype).to(tl.float32)
    tl.store(out_ptr + row * stride_o + cols, res_plus_hp * ls, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "num_ctas"])
def _post_ffn_dual_norm_residual_scalar_bwd_kernel(
    mlp_ptr,
    moe_ptr,
    res_mid_ptr,
    w1_ptr,
    w2_ptr,
    w_ffn_ptr,
    ls_ptr,
    dout_ptr,
    rstd1_ptr,
    rstd2_ptr,
    rstd_post_ptr,
    d_mlp_ptr,
    d_moe_ptr,
    d_res_mid_ptr,
    dw_partial_ptr,
    dls_partial_ptr,
    n_rows,
    num_ctas,
    stride_m1,
    stride_m2,
    stride_rm,
    stride_do,
    stride_dm1,
    stride_dm2,
    stride_drm,
    WRITE_D1: tl.constexpr,
    WRITE_D2: tl.constexpr,
    WRITE_DRES: tl.constexpr,
    NEED_DW1: tl.constexpr,
    NEED_DW2: tl.constexpr,
    NEED_DW_FFN: tl.constexpr,
    NEED_DLS: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-pass persistent CTA-strided backward computing all dx and dw in registers."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    act_dtype = mlp_ptr.dtype.element_ty

    NEED_NORM: tl.constexpr = WRITE_D1 or WRITE_D2 or NEED_DW1 or NEED_DW2 or NEED_DW_FFN or NEED_DLS
    w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32) if NEED_NORM else tl.zeros((BLOCK_N,), dtype=tl.float32)
    w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32) if NEED_NORM else tl.zeros((BLOCK_N,), dtype=tl.float32)
    w_ffn = tl.load(w_ffn_ptr + cols, mask=mask, other=0.0).to(tl.float32) if NEED_NORM else tl.zeros((BLOCK_N,), dtype=tl.float32)
    ls = tl.load(ls_ptr).to(tl.float32)

    acc_w1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_w2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_wffn = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_ls = 0.0

    for row in range(pid, n_rows, num_ctas):
        dout = tl.load(dout_ptr + row * stride_do + cols, mask=mask, other=0.0).to(tl.float32)
        d_res_plus_hp = dout * ls

        if WRITE_DRES:
            tl.store(d_res_mid_ptr + row * stride_drm + cols, d_res_plus_hp, mask=mask)

        if NEED_NORM:
            x1 = tl.load(mlp_ptr + row * stride_m1 + cols, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(moe_ptr + row * stride_m2 + cols, mask=mask, other=0.0).to(tl.float32)
            rstd1 = tl.load(rstd1_ptr + row)
            rstd2 = tl.load(rstd2_ptr + row)
            rstd_post = tl.load(rstd_post_ptr + row)

            xn1 = x1 * rstd1
            xn2 = x2 * rstd2
            h1 = (xn1 * w1).to(act_dtype).to(tl.float32)
            h2 = (xn2 * w2).to(act_dtype).to(tl.float32)
            s = (h1 + h2).to(act_dtype).to(tl.float32)
            sn = s * rstd_post

            if NEED_DLS:
                res_mid = tl.load(res_mid_ptr + row * stride_rm + cols, mask=mask, other=0.0).to(tl.float32)
                hp = (sn * w_ffn).to(act_dtype).to(tl.float32)
                res_plus_hp = (res_mid.to(act_dtype).to(tl.float32) + hp).to(act_dtype).to(tl.float32)
                acc_ls += tl.sum(dout * res_plus_hp, axis=0)

            if NEED_DW_FFN:
                acc_wffn += d_res_plus_hp * sn

            if WRITE_D1 or WRITE_D2 or NEED_DW1 or NEED_DW2:
                g_post = d_res_plus_hp * w_ffn
                dot_post = tl.sum(g_post * sn, axis=0) / N
                d_s = (g_post - sn * dot_post) * rstd_post

                if NEED_DW1:
                    acc_w1 += d_s * xn1
                if NEED_DW2:
                    acc_w2 += d_s * xn2

                if WRITE_D1:
                    g1 = d_s * w1
                    dot1 = tl.sum(g1 * xn1, axis=0) / N
                    tl.store(d_mlp_ptr + row * stride_dm1 + cols, (g1 - xn1 * dot1) * rstd1, mask=mask)

                if WRITE_D2:
                    g2 = d_s * w2
                    dot2 = tl.sum(g2 * xn2, axis=0) / N
                    tl.store(d_moe_ptr + row * stride_dm2 + cols, (g2 - xn2 * dot2) * rstd2, mask=mask)

    if NEED_DW1:
        tl.store(dw_partial_ptr + (0 * num_ctas + pid) * N + cols, acc_w1, mask=mask)
    if NEED_DW2:
        tl.store(dw_partial_ptr + (1 * num_ctas + pid) * N + cols, acc_w2, mask=mask)
    if NEED_DW_FFN:
        tl.store(dw_partial_ptr + (2 * num_ctas + pid) * N + cols, acc_wffn, mask=mask)
    if NEED_DLS:
        tl.store(dls_partial_ptr + pid, acc_ls)


class _PostFFNDualNormResidualScalarFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        mlp_out: torch.Tensor,
        moe_out: torch.Tensor,
        residual_mid: torch.Tensor,
        w_post1: torch.Tensor,
        w_post2: torch.Tensor,
        w_post_ffn: torch.Tensor,
        layer_scalar: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        shape = mlp_out.shape
        width = shape[-1]
        m1_2d = mlp_out.contiguous().view(-1, width)
        m2_2d = moe_out.contiguous().view(-1, width)
        rm_2d = residual_mid.contiguous().view(-1, width)
        n_rows = m1_2d.shape[0]
        out = torch.empty_like(m1_2d)
        rstd1 = torch.empty((n_rows,), device=mlp_out.device, dtype=torch.float32)
        rstd2 = torch.empty((n_rows,), device=mlp_out.device, dtype=torch.float32)
        rstd_post = torch.empty((n_rows,), device=mlp_out.device, dtype=torch.float32)
        ls_tensor = layer_scalar.reshape(1)
        block_n, warps = _norm_block(width)
        _post_ffn_dual_norm_residual_scalar_fwd_kernel[(n_rows,)](
            m1_2d,
            m2_2d,
            rm_2d,
            w_post1,
            w_post2,
            w_post_ffn,
            ls_tensor,
            out,
            rstd1,
            rstd2,
            rstd_post,
            n_rows,
            m1_2d.stride(0),
            m2_2d.stride(0),
            rm_2d.stride(0),
            out.stride(0),
            float(eps),
            N=width,
            BLOCK_N=block_n,
            num_warps=warps,
        )
        if layer_scalar.requires_grad:
            ctx.save_for_backward(m1_2d, m2_2d, w_post1, w_post2, w_post_ffn, ls_tensor, rstd1, rstd2, rstd_post, rm_2d)
        else:
            ctx.save_for_backward(m1_2d, m2_2d, w_post1, w_post2, w_post_ffn, ls_tensor, rstd1, rstd2, rstd_post)
        ctx.shape = shape
        ctx.ls_shape = layer_scalar.shape
        ctx.ls_dtype = layer_scalar.dtype
        ctx.has_saved_rm = layer_scalar.requires_grad
        return out.view(shape)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        if ctx.has_saved_rm:
            m1_2d, m2_2d, w1, w2, w_ffn, ls_tensor, rstd1, rstd2, rstd_post, rm_2d = ctx.saved_tensors
        else:
            m1_2d, m2_2d, w1, w2, w_ffn, ls_tensor, rstd1, rstd2, rstd_post = ctx.saved_tensors
            rm_2d = m1_2d

        width = m1_2d.shape[-1]
        n_rows = m1_2d.shape[0]
        do2d = dout.contiguous().view(-1, width)

        need_d1 = ctx.needs_input_grad[0]
        need_d2 = ctx.needs_input_grad[1]
        need_dres = ctx.needs_input_grad[2]
        need_dw1 = ctx.needs_input_grad[3]
        need_dw2 = ctx.needs_input_grad[4]
        need_dw_ffn = ctx.needs_input_grad[5]
        need_dls = ctx.needs_input_grad[6]
        any_dw = need_dw1 or need_dw2 or need_dw_ffn

        if not (need_d1 or need_d2 or need_dres or any_dw or need_dls):
            return None, None, None, None, None, None, None, None

        d_mlp = torch.empty_like(m1_2d) if need_d1 else m1_2d
        d_moe = torch.empty_like(m2_2d) if need_d2 else m2_2d
        d_res = torch.empty_like(m1_2d) if need_dres else m1_2d
        block_n, warps = _norm_block(width)
        num_ctas = min(n_rows, 264)

        dw_partial = (
            torch.empty((3, num_ctas, width), device=m1_2d.device, dtype=torch.float32)
            if any_dw
            else m1_2d.new_empty(0, dtype=torch.float32)
        )
        dls_partial = (
            torch.empty((num_ctas,), device=m1_2d.device, dtype=torch.float32)
            if need_dls
            else m1_2d.new_empty(0, dtype=torch.float32)
        )

        _post_ffn_dual_norm_residual_scalar_bwd_kernel[(num_ctas,)](
            m1_2d,
            m2_2d,
            rm_2d,
            w1,
            w2,
            w_ffn,
            ls_tensor,
            do2d,
            rstd1,
            rstd2,
            rstd_post,
            d_mlp,
            d_moe,
            d_res,
            dw_partial,
            dls_partial,
            n_rows,
            num_ctas,
            m1_2d.stride(0),
            m2_2d.stride(0),
            rm_2d.stride(0),
            do2d.stride(0),
            d_mlp.stride(0),
            d_moe.stride(0),
            d_res.stride(0),
            WRITE_D1=need_d1,
            WRITE_D2=need_d2,
            WRITE_DRES=need_dres,
            NEED_DW1=need_dw1,
            NEED_DW2=need_dw2,
            NEED_DW_FFN=need_dw_ffn,
            NEED_DLS=need_dls,
            N=width,
            BLOCK_N=block_n,
            num_warps=warps,
        )

        dw1 = dw2 = dw_ffn = d_ls = None
        if any_dw:
            if w1.dtype == w2.dtype == w_ffn.dtype:
                dw_sums = dw_partial.sum(dim=1).to(w1.dtype)
                if need_dw1:
                    dw1 = dw_sums[0]
                if need_dw2:
                    dw2 = dw_sums[1]
                if need_dw_ffn:
                    dw_ffn = dw_sums[2]
            else:
                dw_sums = dw_partial.sum(dim=1)
                if need_dw1:
                    dw1 = dw_sums[0].to(w1.dtype)
                if need_dw2:
                    dw2 = dw_sums[1].to(w2.dtype)
                if need_dw_ffn:
                    dw_ffn = dw_sums[2].to(w_ffn.dtype)
        if need_dls:
            d_ls = dls_partial.sum().reshape(ctx.ls_shape).to(ctx.ls_dtype)

        return (
            d_mlp.view(ctx.shape) if need_d1 else None,
            d_moe.view(ctx.shape) if need_d2 else None,
            d_res.view(ctx.shape) if need_dres else None,
            dw1,
            dw2,
            dw_ffn,
            d_ls,
            None,
        )


# ---------------------------------------------------------------------------
# Suite 4: Fused Gemma 4 MoE Router (softmax + topk + renorm + per_expert_scale)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows"])
def _gemma4_router_topk_fwd_kernel(
    scores_ptr,
    scale_ptr,
    weights_ptr,
    indices_ptr,
    renorm_w_ptr,
    n_rows,
    stride_x,
    stride_w,
    stride_i,
    stride_rw,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    K: tl.constexpr,
):
    """Fused fp32 softmax -> exact tie-break top-K -> renorm -> per_expert_scale."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, E_PAD)
    mask = cols < E
    x = tl.load(scores_ptr + row * stride_x + cols, mask=mask, other=-float("inf")).to(tl.float32)
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    p = e / tl.sum(e, axis=0)

    p_masked = tl.where(mask, p, -1.0)
    ks = tl.arange(0, K)
    topk_p = tl.zeros((K,), dtype=tl.float32)
    topk_i = tl.zeros((K,), dtype=tl.int32)

    for k in tl.static_range(K):
        max_val = tl.max(p_masked, axis=0)
        is_max = p_masked == max_val
        chosen_idx = tl.min(tl.where(is_max, cols, E), axis=0)
        p_masked = tl.where(cols == chosen_idx, -1.0, p_masked)
        topk_p = tl.where(ks == k, max_val, topk_p)
        topk_i = tl.where(ks == k, chosen_idx, topk_i)

    w = topk_p / tl.sum(topk_p, axis=0)
    s = tl.load(scale_ptr + topk_i).to(tl.float32)
    out_w = w * s

    tl.store(weights_ptr + row * stride_w + ks, out_w)
    tl.store(indices_ptr + row * stride_i + ks, topk_i.to(tl.int64))
    tl.store(renorm_w_ptr + row * stride_rw + ks, w)


@triton.jit(do_not_specialize=["n_rows"])
def _gemma4_router_topk_bwd_kernel(
    renorm_w_ptr,
    indices_ptr,
    scale_ptr,
    dy_ptr,
    dx_ptr,
    dscale_partial_ptr,
    n_rows,
    stride_rw,
    stride_i,
    stride_dy,
    stride_dx,
    NEED_DX: tl.constexpr,
    NEED_DSCALE: tl.constexpr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    K: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    """Atomic-free deterministic backward for ``d_expert_scores`` and ``d_per_expert_scale``."""
    block_id = tl.program_id(0).to(tl.int64)
    row0 = block_id * BLOCK_ROWS
    cols = tl.arange(0, E_PAD)
    ks = tl.arange(0, K)
    mask_e = cols < E

    acc_scale = tl.zeros((E_PAD,), dtype=tl.float32)

    for r in range(BLOCK_ROWS):
        row = row0 + r
        if row < n_rows:
            dot_w = 0.0
            if NEED_DX:
                w_vec = tl.load(renorm_w_ptr + row * stride_rw + ks)
                dy_vec = tl.load(dy_ptr + row * stride_dy + ks).to(tl.float32)
                idx_vec = tl.load(indices_ptr + row * stride_i + ks)
                s_vec = tl.load(scale_ptr + idx_vec).to(tl.float32)
                dot_w = tl.sum(dy_vec * s_vec * w_vec, axis=0)

            dx_row = tl.zeros((E_PAD,), dtype=tl.float32)
            for k in tl.static_range(K):
                i_k = tl.load(indices_ptr + row * stride_i + k).to(tl.int32)
                w_k = tl.load(renorm_w_ptr + row * stride_rw + k)
                dy_k = tl.load(dy_ptr + row * stride_dy + k).to(tl.float32)
                if NEED_DX:
                    s_k = tl.load(scale_ptr + i_k).to(tl.float32)
                    dx_k = w_k * (dy_k * s_k - dot_w)
                    dx_row = tl.where(cols == i_k, dx_k, dx_row)
                if NEED_DSCALE:
                    acc_scale = tl.where(cols == i_k, acc_scale + dy_k * w_k, acc_scale)

            if NEED_DX:
                tl.store(dx_ptr + row * stride_dx + cols, dx_row, mask=mask_e)

    if NEED_DSCALE:
        tl.store(dscale_partial_ptr + block_id * E + cols, acc_scale, mask=mask_e)


class _Gemma4RouterTopKFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        expert_scores: torch.Tensor,
        per_expert_scale: torch.Tensor,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores_2d = expert_scores.contiguous()
        n_rows, num_experts = scores_2d.shape
        scale_1d = per_expert_scale.contiguous()
        top_k_weights = torch.empty((n_rows, top_k), device=expert_scores.device, dtype=torch.float32)
        top_k_index = torch.empty((n_rows, top_k), device=expert_scores.device, dtype=torch.int64)
        renorm_w = torch.empty((n_rows, top_k), device=expert_scores.device, dtype=torch.float32)
        e_pad = triton.next_power_of_2(num_experts)
        warps = 2 if e_pad <= 128 else 4
        _gemma4_router_topk_fwd_kernel[(n_rows,)](
            scores_2d,
            scale_1d,
            top_k_weights,
            top_k_index,
            renorm_w,
            n_rows,
            scores_2d.stride(0),
            top_k_weights.stride(0),
            top_k_index.stride(0),
            renorm_w.stride(0),
            E=num_experts,
            E_PAD=e_pad,
            K=top_k,
            num_warps=warps,
        )
        ctx.save_for_backward(renorm_w, top_k_index, scale_1d)
        ctx.scores_shape = scores_2d.shape
        ctx.scores_dtype = expert_scores.dtype
        ctx.scale_dtype = per_expert_scale.dtype
        ctx.top_k = top_k
        ctx.mark_non_differentiable(top_k_index)
        return top_k_weights, top_k_index

    @staticmethod
    def backward(ctx, d_top_k_weights: torch.Tensor | None, _d_top_k_index: torch.Tensor | None):
        renorm_w, top_k_index, scale_1d = ctx.saved_tensors
        n_rows, num_experts = ctx.scores_shape
        need_dx = ctx.needs_input_grad[0] and d_top_k_weights is not None
        need_dscale = ctx.needs_input_grad[1] and d_top_k_weights is not None
        if not need_dx and not need_dscale:
            return None, None, None

        dy = d_top_k_weights.contiguous()
        dx = (
            torch.empty((n_rows, num_experts), device=renorm_w.device, dtype=ctx.scores_dtype)
            if need_dx
            else renorm_w.new_empty(0, dtype=ctx.scores_dtype)
        )
        block_rows = _dw_block_rows(n_rows)
        n_blocks = triton.cdiv(n_rows, block_rows)
        dscale_partial = (
            torch.empty((n_blocks, num_experts), device=renorm_w.device, dtype=torch.float32)
            if need_dscale
            else renorm_w.new_empty(0, dtype=torch.float32)
        )
        e_pad = triton.next_power_of_2(num_experts)
        warps = 2 if e_pad <= 128 else 4
        _gemma4_router_topk_bwd_kernel[(n_blocks,)](
            renorm_w,
            top_k_index,
            scale_1d,
            dy,
            dx,
            dscale_partial,
            n_rows,
            renorm_w.stride(0),
            top_k_index.stride(0),
            dy.stride(0),
            dx.stride(0) if need_dx else 0,
            NEED_DX=need_dx,
            NEED_DSCALE=need_dscale,
            E=num_experts,
            E_PAD=e_pad,
            K=ctx.top_k,
            BLOCK_ROWS=block_rows,
            num_warps=warps,
        )
        dscale = dscale_partial.sum(dim=0).to(ctx.scale_dtype) if need_dscale else None
        return dx if need_dx else None, dscale, None


# ---------------------------------------------------------------------------
# Public API functions with CPU/fallback parity
# ---------------------------------------------------------------------------


def _eager_rmsnorm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        normed = normed * weight.float()
    return normed.type_as(x)


def _eager_rope_bshd(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    c = cos.unsqueeze(2) if cos.ndim == 3 else cos.unsqueeze(0).unsqueeze(2)
    s = sin.unsqueeze(2) if sin.ndim == 3 else sin.unsqueeze(0).unsqueeze(2)
    return (x * c) + (rot * s)


def fused_rmsnorm_rope_bshd(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
    bshd_view: bool = True,
) -> torch.Tensor:
    """Gemma 4 Q/K RMSNorm (no 1+w offset) + RoPE returning zero-copy BSHD-backed ``[B, H, S, D]`` view."""
    dim = x.shape[-1]
    half = dim // 2
    if (
        x.is_cuda
        and weight.is_cuda
        and cos.is_cuda
        and sin.is_cuda
        and dim % 2 == 0
        and dim <= _MAX_HEAD_DIM
        and half > 0
        and (half & (half - 1)) == 0
    ):
        return _RMSNormRoPEBSHDFunction.apply(x, weight, cos, sin, float(eps), bshd_view)
    y = _eager_rope_bshd(_eager_rmsnorm(x, weight, eps), cos, sin)
    return y.transpose(1, 2) if bshd_view else y.transpose(1, 2).contiguous()


def fused_keqv_norm_rope_bshd(
    k_raw: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
    bshd_view: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gemma 4 global-layer ``k_eq_v`` dual KV norm+RoPE reading ``k_raw`` once."""
    dim = k_raw.shape[-1]
    half = dim // 2
    if (
        k_raw.is_cuda
        and k_norm_weight.is_cuda
        and cos.is_cuda
        and sin.is_cuda
        and dim % 2 == 0
        and dim <= _MAX_HEAD_DIM
        and half > 0
        and (half & (half - 1)) == 0
    ):
        return _KEqVNormRoPEBSHDFunction.apply(k_raw, k_norm_weight, cos, sin, float(eps), bshd_view)
    k_out = _eager_rope_bshd(_eager_rmsnorm(k_raw, k_norm_weight, eps), cos, sin)
    v_out = _eager_rmsnorm(k_raw, None, eps)
    if bshd_view:
        return k_out.transpose(1, 2), v_out.transpose(1, 2)
    return k_out.transpose(1, 2).contiguous(), v_out.transpose(1, 2).contiguous()


def fused_weightless_rmsnorm_bshd(
    v_raw: torch.Tensor,
    eps: float = 1e-6,
    bshd_view: bool = True,
) -> torch.Tensor:
    """Gemma 4 sliding-layer weightless ``v_norm`` returning zero-copy BSHD-backed ``[B, H, S, D]`` view."""
    dim = v_raw.shape[-1]
    if v_raw.is_cuda and dim <= _MAX_HEAD_DIM and dim > 0 and (dim & (dim - 1)) == 0:
        return _WeightlessRMSNormBSHDFunction.apply(v_raw, float(eps), bshd_view)
    v_out = _eager_rmsnorm(v_raw, None, eps)
    return v_out.transpose(1, 2) if bshd_view else v_out.transpose(1, 2).contiguous()


def fused_post_attn_residual_3way_norm(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_pre1: torch.Tensor,
    w_pre2: torch.Tensor,
    w_router_scale: torch.Tensor,
    scalar_root_size: float,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused post-attn RMSNorm + residual + 3-way (pre-MLP, pre-MoE, router-norm*scale) boundary."""
    if (
        attn_out.is_cuda
        and residual.is_cuda
        and w_post_attn.is_cuda
        and w_pre1.is_cuda
        and w_pre2.is_cuda
        and w_router_scale.is_cuda
        and attn_out.shape[-1] <= _MAX_NORM_BLOCK
    ):
        return _PostAttnResidual3WayNormFunction.apply(
            attn_out,
            residual,
            w_post_attn,
            w_pre1,
            w_pre2,
            w_router_scale,
            float(scalar_root_size),
            float(eps),
        )
    residual_mid = residual + _eager_rmsnorm(attn_out, w_post_attn, eps)
    h_mlp = _eager_rmsnorm(residual_mid, w_pre1, eps)
    h_moe = _eager_rmsnorm(residual_mid, w_pre2, eps)
    h_router = _eager_rmsnorm(residual_mid, None, eps) * w_router_scale * scalar_root_size
    return residual_mid, h_mlp, h_moe, h_router


def fused_post_ffn_dual_norm_residual_scalar(
    mlp_out: torch.Tensor,
    moe_out: torch.Tensor,
    residual_mid: torch.Tensor,
    w_post1: torch.Tensor,
    w_post2: torch.Tensor,
    w_post_ffn: torch.Tensor,
    layer_scalar: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused post-MLP/MoE dual RMSNorm + sum + post-FFN RMSNorm + residual + ``layer_scalar``."""
    if not isinstance(layer_scalar, torch.Tensor):
        layer_scalar = torch.tensor([float(layer_scalar)], device=mlp_out.device, dtype=torch.float32)
    if (
        mlp_out.is_cuda
        and moe_out.is_cuda
        and residual_mid.is_cuda
        and w_post1.is_cuda
        and w_post2.is_cuda
        and w_post_ffn.is_cuda
        and layer_scalar.is_cuda
        and mlp_out.shape[-1] <= _MAX_NORM_BLOCK
    ):
        return _PostFFNDualNormResidualScalarFunction.apply(
            mlp_out,
            moe_out,
            residual_mid,
            w_post1,
            w_post2,
            w_post_ffn,
            layer_scalar,
            float(eps),
        )
    h1 = _eager_rmsnorm(mlp_out, w_post1, eps)
    h2 = _eager_rmsnorm(moe_out, w_post2, eps)
    hp = _eager_rmsnorm(h1 + h2, w_post_ffn, eps)
    return ((residual_mid + hp) * layer_scalar).to(mlp_out.dtype)


def fused_gemma4_router_topk(
    expert_scores: torch.Tensor,
    per_expert_scale: torch.Tensor,
    top_k: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Gemma 4 MoE router: fp32 softmax -> top_k -> renorm -> ``per_expert_scale``."""
    num_experts = expert_scores.shape[-1]
    if (
        expert_scores.is_cuda
        and per_expert_scale.is_cuda
        and expert_scores.ndim == 2
        and num_experts <= _MAX_ROUTER_EXPERTS
        and 0 < top_k <= num_experts
        and (top_k & (top_k - 1)) == 0
    ):
        return _Gemma4RouterTopKFunction.apply(expert_scores, per_expert_scale, int(top_k))
    probs = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(probs, k=top_k, dim=-1)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * per_expert_scale[top_k_index]
    return top_k_weights, top_k_index


def warm_gemma4_layer_fusions(
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    hidden_size: int = 2816,
    num_experts: int = 128,
    top_k: int = 8,
) -> None:
    """Pre-compile forward and backward Triton kernels for all 4 Gemma 4 layer fusion suites."""
    if device.type != "cuda":
        return
    # Suite 1: sliding (Q=16, KV=8, D=256) and global (Q=16, KV=2, D=512).
    # Warm all 4 BLOCK_ROWS specializations (8, 16, 32, 64) plus frozen-weight (BLOCK_ROWS=1) so no shape recompiles.
    for heads, dim in ((16, 256), (8, 256), (16, 512), (2, 512)):
        w = torch.ones((dim,), device=device, dtype=dtype, requires_grad=True)
        w_frozen = torch.ones((dim,), device=device, dtype=dtype, requires_grad=False)
        for target_rows in (64, 1025, 4097, 16385):
            seq = max(1, (target_rows + heads - 1) // heads)
            x = torch.zeros((1, seq, heads, dim), device=device, dtype=dtype, requires_grad=True)
            cos = torch.ones((1, seq, dim), device=device, dtype=dtype)
            sin = torch.zeros((1, seq, dim), device=device, dtype=dtype)
            fused_rmsnorm_rope_bshd(x, w, cos, sin, 1e-6, True).sum().backward()
            if target_rows == 64:
                fused_rmsnorm_rope_bshd(x, w_frozen, cos, sin, 1e-6, True).sum().backward()
            if dim == 512 and heads == 2:
                k_out, v_out = fused_keqv_norm_rope_bshd(x, w, cos, sin, 1e-6, True)
                (k_out.sum() + v_out.sum()).backward()
            elif dim == 256 and heads == 8 and target_rows == 64:
                fused_weightless_rmsnorm_bshd(x, 1e-6, True).sum().backward()

    # Suite 2
    a = torch.zeros((1, 4, hidden_size), device=device, dtype=dtype, requires_grad=True)
    r = torch.zeros((1, 4, hidden_size), device=device, dtype=dtype, requires_grad=True)
    wp = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=True)
    w1 = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=True)
    w2 = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=True)
    wr = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=True)
    rm, hm1, hm2, hr = fused_post_attn_residual_3way_norm(a, r, wp, w1, w2, wr, hidden_size**-0.5, 1e-6)
    (rm.sum() + hm1.sum() + hm2.sum() + hr.sum()).backward()

    # Suite 3 (both trainable and frozen layer_scalar)
    m1 = torch.zeros((1, 4, hidden_size), device=device, dtype=dtype, requires_grad=True)
    m2 = torch.zeros((1, 4, hidden_size), device=device, dtype=dtype, requires_grad=True)
    rm3 = torch.zeros((1, 4, hidden_size), device=device, dtype=dtype, requires_grad=True)
    ls = torch.ones((1,), device=device, dtype=torch.float32, requires_grad=True)
    fused_post_ffn_dual_norm_residual_scalar(m1, m2, rm3, wp, w1, w2, ls, 1e-6).sum().backward()
    ls_frozen = torch.ones((1,), device=device, dtype=torch.float32, requires_grad=False)
    fused_post_ffn_dual_norm_residual_scalar(m1, m2, rm3, wp, w1, w2, ls_frozen, 1e-6).sum().backward()

    # Suite 4: warm all 4 BLOCK_ROWS specializations for router backward.
    pes = torch.ones((num_experts,), device=device, dtype=dtype, requires_grad=True)
    for n_rows in (4, 1025, 4097, 16385):
        scores = torch.zeros((n_rows, num_experts), device=device, dtype=dtype, requires_grad=True)
        tw, _ = fused_gemma4_router_topk(scores, pes, top_k=top_k)
        tw.sum().backward()
