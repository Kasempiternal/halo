"""Bit-exact Hopper/Blackwell PTX post-FFN and 3-way parallel pre-FFN RMSNorm fusions for Gemma 4."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_PERSISTENT_CTAS = 264
_MAX_PARALLEL_NORM_ROWS = 16384


@triton.jit
def _bf16_add_rn(a, b):
    return tl.inline_asm_elementwise(
        "add.rn.bf16 $0, $1, $2;",
        "=h,h,h",
        args=[a, b],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _bf16_mul_rn(a, b):
    return tl.inline_asm_elementwise(
        "mul.rn.bf16 $0, $1, $2;",
        "=h,h,h",
        args=[a, b],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=1,
    )


def _supports_sm90_ptx(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 9


@triton.jit(do_not_specialize=["n_rows", "stride_x", "stride_y", "root_size"])
def _router_scale_root_fwd_kernel(
    x_norm_ptr,
    scale_ptr,
    out_ptr,
    n_rows,
    stride_x,
    stride_y,
    root_size,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Bit-exact ``(x_norm * scale) * root_size`` matching PyTorch bf16-mul then fp32-scalar-mul."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    xn = tl.load(x_norm_ptr + row * stride_x + cols, mask=mask, other=0.0)
    sc = tl.load(scale_ptr + cols, mask=mask, other=0.0)
    t1 = _bf16_mul_rn(xn, sc)
    y = (t1.to(tl.float32) * root_size).to(tl.bfloat16)
    tl.store(out_ptr + row * stride_y + cols, y, mask=mask)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "stride_x",
        "stride_dy1",
        "stride_dy2",
        "stride_dy3",
        "stride_dx",
        "eps",
        "root_size",
    ]
)
def _parallel_pre_ffn_rmsnorm_bwd_kernel(
    x_ptr,
    w1_ptr,
    w2_ptr,
    w3_ptr,
    dy1_ptr,
    dy2_ptr,
    dy3_ptr,
    dx_ptr,
    partial_dw_ptr,
    n_rows,
    stride_x,
    stride_dy1,
    stride_dy2,
    stride_dy3,
    stride_dx,
    eps,
    root_size,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NEEDS_DX: tl.constexpr,
    NEEDS_DW1: tl.constexpr,
    NEEDS_DW2: tl.constexpr,
    NEEDS_DW3: tl.constexpr,
):
    """Single-pass 3-way RMSNorm backward sharing ``x``, ``rstd``, ``x_hat``, and linear Jacobian reduction."""
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    base_rows = n_rows // num_ctas
    extra_rows = n_rows % num_ctas
    r_start = pid * base_rows + tl.minimum(pid, extra_rows)
    r_end = r_start + base_rows + tl.where(pid < extra_rows, 1, 0)

    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(w3_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    if NEEDS_DW1:
        acc_dw1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if NEEDS_DW2:
        acc_dw2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if NEEDS_DW3:
        acc_dw3 = tl.zeros((BLOCK_H,), dtype=tl.float32)

    for r in range(r_start, r_end):
        x = tl.load(x_ptr + r * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy1 = tl.load(dy1_ptr + r * stride_dy1 + cols, mask=mask, other=0.0).to(tl.float32)
        dy2 = tl.load(dy2_ptr + r * stride_dy2 + cols, mask=mask, other=0.0).to(tl.float32)
        dy3 = tl.load(dy3_ptr + r * stride_dy3 + cols, mask=mask, other=0.0).to(tl.float32)
        dy3_r = dy3 * root_size

        mean_sq = tl.sum(x * x, axis=0) / H
        rstd = tl.rsqrt(mean_sq + eps)
        x_hat = x * rstd

        if NEEDS_DW1:
            acc_dw1 += dy1 * x_hat
        if NEEDS_DW2:
            acc_dw2 += dy2 * x_hat
        if NEEDS_DW3:
            acc_dw3 += dy3_r * x_hat
        if NEEDS_DX:
            m = dy1 * w1 + dy2 * w2 + dy3_r * w3
            c = tl.sum(m * x_hat, axis=0) / H
            dx = rstd * (m - x_hat * c)
            tl.store(dx_ptr + r * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    slab = num_ctas * H
    if NEEDS_DW1:
        tl.store(partial_dw_ptr + pid * H + cols, acc_dw1, mask=mask)
    if NEEDS_DW2:
        tl.store(partial_dw_ptr + slab + pid * H + cols, acc_dw2, mask=mask)
    if NEEDS_DW3:
        tl.store(partial_dw_ptr + 2 * slab + pid * H + cols, acc_dw3, mask=mask)


@triton.jit(do_not_specialize=["n_ctas"])
def _reduce_3way_partial_dw_kernel(
    partial_ptr,
    dw1_ptr,
    dw2_ptr,
    dw3_ptr,
    n_ctas,
    H: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NEEDS_DW1: tl.constexpr,
    NEEDS_DW2: tl.constexpr,
    NEEDS_DW3: tl.constexpr,
):
    pid_c = tl.program_id(0)
    branch = tl.program_id(1)
    if (branch == 0 and not NEEDS_DW1) or (branch == 1 and not NEEDS_DW2) or (branch == 2 and not NEEDS_DW3):
        return
    cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = cols < H
    slab = branch.to(tl.int64) * n_ctas.to(tl.int64) * H
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for r0 in range(0, n_ctas, BLOCK_R):
        rows = r0 + tl.arange(0, BLOCK_R)
        rmask = rows < n_ctas
        vals = tl.load(
            partial_ptr + slab + rows[:, None].to(tl.int64) * H + cols[None, :],
            mask=rmask[:, None] & cmask[None, :],
            other=0.0,
        )
        acc += tl.sum(vals, axis=0)
    if branch == 0:
        tl.store(dw1_ptr + cols, acc.to(dw1_ptr.dtype.element_ty), mask=cmask)
    elif branch == 1:
        tl.store(dw2_ptr + cols, acc.to(dw2_ptr.dtype.element_ty), mask=cmask)
    else:
        tl.store(dw3_ptr + cols, acc.to(dw3_ptr.dtype.element_ty), mask=cmask)


class _ParallelPreFFNRMSNorms(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_mlp: torch.Tensor,
        w_moe: torch.Tensor,
        router_scale: torch.Tensor,
        eps: float,
        root_size: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_dim = x.shape[-1]
        x2d = x if (x.ndim == 2 and x.stride(-1) == 1) else x.reshape(-1, h_dim).contiguous()
        n_rows = x2d.shape[0]
        h_mlp = F.rms_norm(x2d, (h_dim,), w_mlp, eps)
        h_moe = F.rms_norm(x2d, (h_dim,), w_moe, eps)
        x_norm = F.rms_norm(x2d, (h_dim,), None, eps)
        h_router = torch.empty_like(x_norm)
        if n_rows > 0:
            block_h = max(128, triton.next_power_of_2(h_dim))
            num_warps = 8 if block_h >= 2048 else 4
            _router_scale_root_fwd_kernel[(n_rows,)](
                x_norm,
                router_scale,
                h_router,
                n_rows,
                x_norm.stride(0),
                h_router.stride(0),
                float(root_size),
                H=h_dim,
                BLOCK_H=block_h,
                num_warps=num_warps,
            )
        del x_norm
        ctx.save_for_backward(x2d, w_mlp, w_moe, router_scale)
        ctx.orig_shape = x.shape
        ctx.eps = float(eps)
        ctx.root_size = float(root_size)
        return h_mlp, h_moe, h_router

    @staticmethod
    def backward(ctx, grad_mlp: torch.Tensor | None, grad_moe: torch.Tensor | None, grad_router: torch.Tensor | None):
        x2d, w1, w2, w3 = ctx.saved_tensors
        need_dx, need_dw1, need_dw2, need_dw3 = ctx.needs_input_grad[:4]
        if not (need_dx or need_dw1 or need_dw2 or need_dw3):
            return None, None, None, None, None, None

        n_rows, h_dim = x2d.shape
        if n_rows == 0:
            return (
                torch.empty(ctx.orig_shape, device=x2d.device, dtype=x2d.dtype) if need_dx else None,
                torch.zeros_like(w1) if need_dw1 else None,
                torch.zeros_like(w2) if need_dw2 else None,
                torch.zeros_like(w3) if need_dw3 else None,
                None,
                None,
            )

        def _prep_dy(g: torch.Tensor | None) -> torch.Tensor:
            if g is None:
                return torch.zeros_like(x2d)
            g2d = g.reshape(n_rows, h_dim)
            return g2d if (g2d.dtype == x2d.dtype and g2d.stride(-1) == 1) else g2d.to(x2d.dtype).contiguous()

        dy1 = _prep_dy(grad_mlp)
        dy2 = _prep_dy(grad_moe)
        dy3 = _prep_dy(grad_router)

        block_h = max(128, triton.next_power_of_2(h_dim))
        n_ctas = min(_PERSISTENT_CTAS, n_rows)
        num_warps = 16 if block_h >= 2048 else 8
        dx2d = torch.empty((n_rows, h_dim), device=x2d.device, dtype=x2d.dtype) if need_dx else x2d
        any_dw = need_dw1 or need_dw2 or need_dw3
        partial_dw = (
            torch.empty((3, n_ctas, h_dim), device=x2d.device, dtype=torch.float32)
            if any_dw
            else torch.empty((1,), device=x2d.device, dtype=torch.float32)
        )
        _parallel_pre_ffn_rmsnorm_bwd_kernel[(n_ctas,)](
            x2d,
            w1,
            w2,
            w3,
            dy1,
            dy2,
            dy3,
            dx2d,
            partial_dw,
            n_rows,
            x2d.stride(0),
            dy1.stride(0),
            dy2.stride(0),
            dy3.stride(0),
            dx2d.stride(0) if need_dx else 0,
            ctx.eps,
            ctx.root_size,
            H=h_dim,
            BLOCK_H=block_h,
            NEEDS_DX=need_dx,
            NEEDS_DW1=need_dw1,
            NEEDS_DW2=need_dw2,
            NEEDS_DW3=need_dw3,
            num_warps=num_warps,
        )
        dw1 = torch.empty_like(w1) if need_dw1 else w1
        dw2 = torch.empty_like(w2) if need_dw2 else w2
        dw3 = torch.empty_like(w3) if need_dw3 else w3
        if any_dw:
            _reduce_3way_partial_dw_kernel[(triton.cdiv(h_dim, 64), 3)](
                partial_dw,
                dw1,
                dw2,
                dw3,
                n_ctas,
                H=h_dim,
                BLOCK_C=64,
                BLOCK_R=64,
                NEEDS_DW1=need_dw1,
                NEEDS_DW2=need_dw2,
                NEEDS_DW3=need_dw3,
                num_warps=4,
            )
        return (
            dx2d.view(ctx.orig_shape) if need_dx else None,
            dw1 if need_dw1 else None,
            dw2 if need_dw2 else None,
            dw3 if need_dw3 else None,
            None,
            None,
        )


def gemma4_parallel_pre_ffn_norms(
    x: torch.Tensor,
    w_mlp: torch.Tensor,
    w_moe: torch.Tensor,
    router_scale: torch.Tensor,
    eps: float,
    scalar_root_size: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact ``F.rms_norm`` forward + fused 3-way 1-pass backward for Gemma 4 pre-FFN and router norms."""
    h_dim = x.shape[-1]
    n_rows = x.numel() // h_dim if h_dim > 0 else 0
    if not (
        x.is_cuda
        and w_mlp.is_cuda
        and w_moe.is_cuda
        and router_scale.is_cuda
        and x.dtype == torch.bfloat16
        and w_mlp.dtype == torch.bfloat16
        and w_moe.dtype == torch.bfloat16
        and router_scale.dtype == torch.bfloat16
        and w_mlp.is_contiguous()
        and w_moe.is_contiguous()
        and router_scale.is_contiguous()
        and 1024 <= h_dim <= 4096
        and 0 < n_rows <= _MAX_PARALLEL_NORM_ROWS
        and _supports_sm90_ptx(x.device)
        and torch.is_grad_enabled()
        and not torch.are_deterministic_algorithms_enabled()
    ):
        x2d = x.reshape(-1, h_dim)
        h_mlp = F.rms_norm(x2d, (h_dim,), w_mlp, eps)
        h_moe = F.rms_norm(x2d, (h_dim,), w_moe, eps)
        h_router = F.rms_norm(x2d, (h_dim,), None, eps) * router_scale * scalar_root_size
        return h_mlp, h_moe, h_router
    return _ParallelPreFFNRMSNorms.apply(x, w_mlp, w_moe, router_scale, float(eps), float(scalar_root_size))


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "stride_x1",
        "stride_x2",
        "stride_dy",
        "stride_dx1",
        "stride_dx2",
        "eps",
    ]
)
def _dual_post_ffn_rmsnorm_add_bwd_kernel(
    x1_ptr,
    x2_ptr,
    w1_ptr,
    w2_ptr,
    dy_ptr,
    dx1_ptr,
    dx2_ptr,
    partial_dw_ptr,
    n_rows,
    stride_x1,
    stride_x2,
    stride_dy,
    stride_dx1,
    stride_dx2,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NEEDS_DX1: tl.constexpr,
    NEEDS_DX2: tl.constexpr,
    NEEDS_DW1: tl.constexpr,
    NEEDS_DW2: tl.constexpr,
):
    """Single-pass backward for ``rms_norm(x1, w1) + rms_norm(x2, w2)`` reading shared ``dy`` once per row."""
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    base_rows = n_rows // num_ctas
    extra_rows = n_rows % num_ctas
    r_start = pid * base_rows + tl.minimum(pid, extra_rows)
    r_end = r_start + base_rows + tl.where(pid < extra_rows, 1, 0)

    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    if NEEDS_DW1:
        acc_dw1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if NEEDS_DW2:
        acc_dw2 = tl.zeros((BLOCK_H,), dtype=tl.float32)

    for r in range(r_start, r_end):
        dy = tl.load(dy_ptr + r * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)

        x1 = tl.load(x1_ptr + r * stride_x1 + cols, mask=mask, other=0.0).to(tl.float32)
        rstd1 = tl.rsqrt(tl.sum(x1 * x1, axis=0) / H + eps)
        xh1 = x1 * rstd1
        if NEEDS_DW1:
            acc_dw1 += dy * xh1
        if NEEDS_DX1:
            m1 = dy * w1
            c1 = tl.sum(m1 * xh1, axis=0) / H
            dx1 = rstd1 * (m1 - xh1 * c1)
            tl.store(dx1_ptr + r * stride_dx1 + cols, dx1.to(dx1_ptr.dtype.element_ty), mask=mask)

        x2 = tl.load(x2_ptr + r * stride_x2 + cols, mask=mask, other=0.0).to(tl.float32)
        rstd2 = tl.rsqrt(tl.sum(x2 * x2, axis=0) / H + eps)
        xh2 = x2 * rstd2
        if NEEDS_DW2:
            acc_dw2 += dy * xh2
        if NEEDS_DX2:
            m2 = dy * w2
            c2 = tl.sum(m2 * xh2, axis=0) / H
            dx2 = rstd2 * (m2 - xh2 * c2)
            tl.store(dx2_ptr + r * stride_dx2 + cols, dx2.to(dx2_ptr.dtype.element_ty), mask=mask)

    slab = num_ctas * H
    if NEEDS_DW1:
        tl.store(partial_dw_ptr + pid * H + cols, acc_dw1, mask=mask)
    if NEEDS_DW2:
        tl.store(partial_dw_ptr + slab + pid * H + cols, acc_dw2, mask=mask)


class _DualPostFFNRMSNormAdd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x1: torch.Tensor,
        x2: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        h_dim = x1.shape[-1]
        y1 = F.rms_norm(x1, (h_dim,), w1, eps)
        y2 = F.rms_norm(x2, (h_dim,), w2, eps)
        ctx.save_for_backward(x1, x2, w1, w2)
        ctx.eps = float(eps)
        return y1 + y2

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x1, x2, w1, w2 = ctx.saved_tensors
        need_dx1, need_dx2, need_dw1, need_dw2 = ctx.needs_input_grad[:4]
        if not (need_dx1 or need_dx2 or need_dw1 or need_dw2):
            return None, None, None, None, None

        orig_shape = x1.shape
        h_dim = orig_shape[-1]
        x1_2d = x1.reshape(-1, h_dim)
        if x1_2d.stride(-1) != 1:
            x1_2d = x1_2d.contiguous()
        x2_2d = x2.reshape(-1, h_dim)
        if x2_2d.stride(-1) != 1:
            x2_2d = x2_2d.contiguous()
        dy_2d = grad_out.reshape(-1, h_dim)
        if dy_2d.dtype != x1.dtype or dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.to(dtype=x1.dtype).contiguous()
        n_rows = x1_2d.shape[0]
        if n_rows == 0:
            return (
                torch.empty(orig_shape, device=x1.device, dtype=x1.dtype) if need_dx1 else None,
                torch.empty(orig_shape, device=x2.device, dtype=x2.dtype) if need_dx2 else None,
                torch.zeros_like(w1) if need_dw1 else None,
                torch.zeros_like(w2) if need_dw2 else None,
                None,
            )

        block_h = max(128, triton.next_power_of_2(h_dim))
        n_ctas = min(_PERSISTENT_CTAS, n_rows)
        num_warps = 16 if block_h >= 2048 else 8
        dx1_2d = torch.empty((n_rows, h_dim), device=x1.device, dtype=x1.dtype) if need_dx1 else x1_2d
        dx2_2d = torch.empty((n_rows, h_dim), device=x2.device, dtype=x2.dtype) if need_dx2 else x2_2d
        any_dw = need_dw1 or need_dw2
        partial_dw = (
            torch.empty((2, n_ctas, h_dim), device=x1.device, dtype=torch.float32)
            if any_dw
            else torch.empty((1,), device=x1.device, dtype=torch.float32)
        )
        _dual_post_ffn_rmsnorm_add_bwd_kernel[(n_ctas,)](
            x1_2d,
            x2_2d,
            w1,
            w2,
            dy_2d,
            dx1_2d,
            dx2_2d,
            partial_dw,
            n_rows,
            x1_2d.stride(0),
            x2_2d.stride(0),
            dy_2d.stride(0),
            dx1_2d.stride(0) if need_dx1 else 0,
            dx2_2d.stride(0) if need_dx2 else 0,
            ctx.eps,
            H=h_dim,
            BLOCK_H=block_h,
            NEEDS_DX1=need_dx1,
            NEEDS_DX2=need_dx2,
            NEEDS_DW1=need_dw1,
            NEEDS_DW2=need_dw2,
            num_warps=num_warps,
        )
        dw1 = torch.empty_like(w1) if need_dw1 else w1
        dw2 = torch.empty_like(w2) if need_dw2 else w2
        if any_dw:
            _reduce_3way_partial_dw_kernel[(triton.cdiv(h_dim, 64), 2)](
                partial_dw,
                dw1,
                dw2,
                dw2,
                n_ctas,
                H=h_dim,
                BLOCK_C=64,
                BLOCK_R=64,
                NEEDS_DW1=need_dw1,
                NEEDS_DW2=need_dw2,
                NEEDS_DW3=False,
                num_warps=4,
            )
        return (
            dx1_2d.view(orig_shape) if need_dx1 else None,
            dx2_2d.view(orig_shape) if need_dx2 else None,
            dw1 if need_dw1 else None,
            dw2 if need_dw2 else None,
            None,
        )


def gemma4_dual_post_ffn_norms_add(
    mlp_out: torch.Tensor,
    moe_out: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Bit-exact ``rms_norm(mlp_out, w1) + rms_norm(moe_out, w2)`` forward with shared-``dy`` 1-pass Triton backward."""
    h_dim = mlp_out.shape[-1]
    n_rows = mlp_out.numel() // h_dim if h_dim > 0 else 0
    if not (
        mlp_out.is_cuda
        and moe_out.is_cuda
        and w1.is_cuda
        and w2.is_cuda
        and mlp_out.shape == moe_out.shape
        and mlp_out.dtype == moe_out.dtype == w1.dtype == w2.dtype == torch.bfloat16
        and w1.is_contiguous()
        and w2.is_contiguous()
        and 1024 <= h_dim <= 4096
        and 0 < n_rows <= _MAX_PARALLEL_NORM_ROWS
        and _supports_sm90_ptx(mlp_out.device)
        and torch.is_grad_enabled()
        and not torch.are_deterministic_algorithms_enabled()
    ):
        return F.rms_norm(mlp_out, (h_dim,), w1, eps) + F.rms_norm(moe_out, (h_dim,), w2, eps)
    return _DualPostFFNRMSNormAdd.apply(mlp_out, moe_out, w1, w2, float(eps))


def warm_gemma4_ptx_ops(hidden_size: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
    """Pre-compile Gemma 4 SM90+ PTX 3-way parallel pre-FFN and dual post-FFN RMSNorm kernels at load time."""
    if dtype != torch.bfloat16 or not _supports_sm90_ptx(device) or not (1024 <= hidden_size <= 4096):
        return
    x = torch.zeros((16, hidden_size), device=device, dtype=dtype, requires_grad=True)
    w1 = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=True)
    w2 = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=True)
    w3 = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=True)
    h1, h2, h3 = gemma4_parallel_pre_ffn_norms(x, w1, w2, w3, 1e-6, hidden_size**-0.5)
    torch.autograd.grad((h1 + h2 + h3).sum(), (x, w1, w2, w3))

    a = torch.zeros((16, hidden_size), device=device, dtype=dtype, requires_grad=True)
    b = torch.zeros((16, hidden_size), device=device, dtype=dtype, requires_grad=True)
    s = gemma4_dual_post_ffn_norms_add(a, b, w1, w2, 1e-6)
    torch.autograd.grad(s.sum(), (a, b, w1, w2))
