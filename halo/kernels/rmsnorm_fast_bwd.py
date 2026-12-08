"""Exact PyTorch ``F.rms_norm`` forward with persistent 1-pass Triton backward (fused dx + partial dw)."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.gemma4_cuda_ops import get_gemma4_cuda_ext

_PERSISTENT_CTAS = 264
_MAX_FAST_RMSNORM_ROWS = 16384


@functools.lru_cache(maxsize=8)
def _sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@triton.jit(do_not_specialize=["n_rows", "stride_x", "stride_dy", "stride_dx"])
def _rmsnorm_bwd_1pass_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    dx_ptr,
    partial_dw_ptr,
    n_rows,
    stride_x,
    stride_dy,
    stride_dx,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NEEDS_DX: tl.constexpr,
    NEEDS_DW: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    base_rows = n_rows // num_ctas
    extra_rows = n_rows % num_ctas
    r_start = pid * base_rows + tl.minimum(pid, extra_rows)
    r_end = r_start + base_rows + tl.where(pid < extra_rows, 1, 0)

    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if NEEDS_DW:
        acc_dw = tl.zeros((BLOCK_H,), dtype=tl.float32)

    for r in range(r_start, r_end):
        x = tl.load(x_ptr + r * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + r * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / H
        rstd = tl.rsqrt(mean_sq + eps)
        x_hat = x * rstd
        if NEEDS_DW:
            acc_dw += dy * x_hat
        if NEEDS_DX:
            m = dy * w
            c = tl.sum(m * x_hat, axis=0) / H
            dx = rstd * (m - x_hat * c)
            tl.store(dx_ptr + r * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    if NEEDS_DW:
        tl.store(partial_dw_ptr + pid * H + cols, acc_dw, mask=mask)


@triton.jit(do_not_specialize=["n_ctas"])
def _reduce_partial_dw_kernel(
    partial_ptr,
    dw_ptr,
    n_ctas,
    H: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = cols < H
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for r0 in range(0, n_ctas, BLOCK_R):
        rows = r0 + tl.arange(0, BLOCK_R)
        rmask = rows < n_ctas
        vals = tl.load(
            partial_ptr + rows[:, None] * H + cols[None, :],
            mask=rmask[:, None] & cmask[None, :],
            other=0.0,
        )
        acc += tl.sum(vals, axis=0)
    tl.store(dw_ptr + cols, acc.to(dw_ptr.dtype.element_ty), mask=cmask)


class _ExactFwdFastBwdRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        ctx.eps = float(eps)
        return F.rms_norm(x, (x.shape[-1],), weight, eps)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        needs_dx, needs_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (needs_dx or needs_dw):
            return None, None, None

        orig_shape = x.shape
        h_dim = orig_shape[-1]
        x2d = x.reshape(-1, h_dim)
        if x2d.stride(-1) != 1:
            x2d = x2d.contiguous()
        dy2d = grad_out.reshape(-1, h_dim)
        if dy2d.dtype != x.dtype or dy2d.stride(-1) != 1:
            dy2d = dy2d.to(dtype=x.dtype).contiguous()
        n_rows = x2d.shape[0]
        if n_rows == 0:
            dx = torch.empty_like(x) if needs_dx else None
            dw = torch.zeros_like(weight) if needs_dw else None
            return dx, dw, None

        if h_dim == 2816 and x2d.is_cuda and x2d.dtype == torch.bfloat16 and needs_dx:
            cuda_ext = get_gemma4_cuda_ext()
            if cuda_ext is not None and hasattr(cuda_ext, "rmsnorm_bwd_2816_exact"):
                x_c = x2d if x2d.is_contiguous() else x2d.contiguous()
                dy_c = dy2d if dy2d.is_contiguous() else dy2d.contiguous()
                w_c = weight if weight.is_contiguous() else weight.contiguous()
                dx2d = torch.empty((n_rows, h_dim), device=x_c.device, dtype=x_c.dtype)
                if needs_dw:
                    sm = _sm_count(x_c.device.index or 0)
                    eff_sm = sm - 24 if sm >= 64 else sm
                    n_ctas = 4 * eff_sm if n_rows >= 2048 else 2 * eff_sm
                    dw = torch.empty_like(w_c)
                    partial_dw = torch.empty((n_ctas, h_dim), device=x_c.device, dtype=torch.float32)
                else:
                    dw = w_c
                    partial_dw = torch.empty((1,), device=x_c.device, dtype=torch.float32)
                cuda_ext.rmsnorm_bwd_2816_exact(x_c, w_c, dy_c, dx2d, dw, partial_dw, ctx.eps, needs_dw)
                return dx2d.view(orig_shape), (dw if needs_dw else None), None

        block_h = max(128, triton.next_power_of_2(h_dim))
        n_ctas = min(_PERSISTENT_CTAS, n_rows)
        num_warps = 16 if block_h >= 2048 else (8 if block_h >= 1024 else 4)
        dx2d = torch.empty((n_rows, h_dim), device=x.device, dtype=x.dtype) if needs_dx else x2d
        partial_dw = (
            torch.empty((n_ctas, h_dim), device=x.device, dtype=torch.float32)
            if needs_dw
            else torch.empty((1,), device=x.device, dtype=torch.float32)
        )
        _rmsnorm_bwd_1pass_kernel[(n_ctas,)](
            x2d,
            weight,
            dy2d,
            dx2d,
            partial_dw,
            n_rows,
            x2d.stride(0),
            dy2d.stride(0),
            dx2d.stride(0) if needs_dx else 0,
            ctx.eps,
            H=h_dim,
            BLOCK_H=block_h,
            NEEDS_DX=needs_dx,
            NEEDS_DW=needs_dw,
            num_warps=num_warps,
        )
        dw = None
        if needs_dw:
            dw = torch.empty_like(weight)
            _reduce_partial_dw_kernel[(triton.cdiv(h_dim, 64),)](
                partial_dw,
                dw,
                n_ctas,
                H=h_dim,
                BLOCK_C=64,
                BLOCK_R=64,
                num_warps=4,
            )
        dx = dx2d.view(orig_shape) if needs_dx else None
        return dx, dw, None


def exact_fwd_fast_bwd_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """Bit-exact ``F.rms_norm`` forward with single-pass Triton backward (eliminates 2-pass GammaBetaBackward HBM reads)."""
    h_dim = x.shape[-1]
    n_rows = x.numel() // h_dim if h_dim > 0 else 0
    if not (
        weight is not None
        and x.is_cuda
        and weight.is_cuda
        and weight.is_contiguous()
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and 1024 <= h_dim <= 4096
        and 0 < n_rows <= _MAX_FAST_RMSNORM_ROWS
        and not torch.are_deterministic_algorithms_enabled()
    ):
        return F.rms_norm(x, (h_dim,), weight, eps)
    return _ExactFwdFastBwdRMSNorm.apply(x, weight, float(eps))


def warm_rmsnorm_fast_bwd(hidden_size: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
    """Pre-compile the 1-pass RMSNorm backward kernels at load time across all input-grad combinations."""
    if device.type != "cuda" or dtype != torch.bfloat16 or not (1024 <= hidden_size <= 4096):
        return
    if hidden_size == 2816:
        get_gemma4_cuda_ext()
    for req_x, req_w in ((True, True), (True, False), (False, True)):
        x = torch.zeros((16, hidden_size), device=device, dtype=dtype, requires_grad=req_x)
        w = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=req_w)
        y = exact_fwd_fast_bwd_rms_norm(x, w, 1e-6)
        y.backward(torch.zeros_like(y))
