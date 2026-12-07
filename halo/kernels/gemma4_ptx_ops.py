"""Bit-exact Hopper/Blackwell PTX post-FFN and 3-way parallel pre-FFN RMSNorm fusions for Gemma 4."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_PERSISTENT_CTAS = 264
_MAX_PARALLEL_NORM_ROWS = 16384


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


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "stride_a",
        "stride_rm",
        "stride_grm",
        "stride_gm",
        "stride_ge",
        "stride_gr",
        "stride_da",
        "stride_dr",
        "eps",
        "root_size",
    ]
)
def _post_attn_parallel_pre_ffn_bwd_kernel(
    attn_ptr,
    res_mid_ptr,
    w_pa_ptr,
    w_mlp_ptr,
    w_moe_ptr,
    w_rtr_ptr,
    grm_ptr,
    gm_ptr,
    ge_ptr,
    gr_ptr,
    da_ptr,
    dr_ptr,
    partial_dw_ptr,
    n_rows,
    stride_a,
    stride_rm,
    stride_grm,
    stride_gm,
    stride_ge,
    stride_gr,
    stride_da,
    stride_dr,
    eps,
    root_size,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NEEDS_DA: tl.constexpr,
    NEEDS_DR: tl.constexpr,
    NEEDS_DWPA: tl.constexpr,
    NEEDS_DWM: tl.constexpr,
    NEEDS_DWE: tl.constexpr,
    NEEDS_DWR: tl.constexpr,
):
    """Persistent single-pass backward fusing 3-way pre-FFN norm bwd + residual split add + post-attn norm bwd."""
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    base_rows = n_rows // num_ctas
    extra = n_rows % num_ctas
    r_start = pid * base_rows + tl.minimum(pid, extra)
    r_end = r_start + base_rows + tl.where(pid < extra, 1, 0)

    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    w_pa = tl.load(w_pa_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w_m = tl.load(w_mlp_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w_e = tl.load(w_moe_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w_r = tl.load(w_rtr_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    if NEEDS_DWPA:
        acc_dwpa = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if NEEDS_DWM:
        acc_dwm = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if NEEDS_DWE:
        acc_dwe = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if NEEDS_DWR:
        acc_dwr = tl.zeros((BLOCK_H,), dtype=tl.float32)

    need_d_rm_pre = NEEDS_DA or NEEDS_DR or NEEDS_DWPA
    for r in range(r_start, r_end):
        rm = tl.load(res_mid_ptr + r * stride_rm + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        dy1 = tl.load(gm_ptr + r * stride_gm + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dy2 = tl.load(ge_ptr + r * stride_ge + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dy3 = tl.load(gr_ptr + r * stride_gr + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dy3_r = dy3 * root_size

        rstd_m = tl.rsqrt(tl.sum(rm * rm, axis=0) / H + eps)
        xh_m = rm * rstd_m
        if NEEDS_DWM:
            acc_dwm += dy1 * xh_m
        if NEEDS_DWE:
            acc_dwe += dy2 * xh_m
        if NEEDS_DWR:
            acc_dwr += dy3_r * xh_m

        if need_d_rm_pre:
            m_pre = dy1 * w_m + dy2 * w_e + dy3_r * w_r
            c_pre = tl.sum(m_pre * xh_m, axis=0) / H
            d_pre_bf = (rstd_m * (m_pre - xh_m * c_pre)).to(tl.bfloat16)
            grm = tl.load(grm_ptr + r * stride_grm + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            d_res_bf = (grm + d_pre_bf.to(tl.float32)).to(tl.bfloat16)
            if NEEDS_DR:
                tl.store(dr_ptr + r * stride_dr + cols, d_res_bf, mask=mask, cache_modifier=".cs")

            if NEEDS_DA or NEEDS_DWPA:
                d_res_f = d_res_bf.to(tl.float32)
                a = tl.load(attn_ptr + r * stride_a + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                rstd_a = tl.rsqrt(tl.sum(a * a, axis=0) / H + eps)
                xh_a = a * rstd_a
                if NEEDS_DWPA:
                    acc_dwpa += d_res_f * xh_a
                if NEEDS_DA:
                    m_pa = d_res_f * w_pa
                    c_pa = tl.sum(m_pa * xh_a, axis=0) / H
                    da = rstd_a * (m_pa - xh_a * c_pa)
                    tl.store(
                        da_ptr + r * stride_da + cols,
                        da.to(da_ptr.dtype.element_ty),
                        mask=mask,
                        cache_modifier=".cs",
                    )

    slab = num_ctas * H
    if NEEDS_DWPA:
        tl.store(partial_dw_ptr + pid * H + cols, acc_dwpa, mask=mask)
    if NEEDS_DWM:
        tl.store(partial_dw_ptr + slab + pid * H + cols, acc_dwm, mask=mask)
    if NEEDS_DWE:
        tl.store(partial_dw_ptr + 2 * slab + pid * H + cols, acc_dwe, mask=mask)
    if NEEDS_DWR:
        tl.store(partial_dw_ptr + 3 * slab + pid * H + cols, acc_dwr, mask=mask)


@triton.jit(do_not_specialize=["n_ctas"])
def _reduce_4way_partial_dw_kernel(
    partial_ptr,
    dw0_ptr,
    dw1_ptr,
    dw2_ptr,
    dw3_ptr,
    n_ctas,
    H: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NEEDS_DW0: tl.constexpr,
    NEEDS_DW1: tl.constexpr,
    NEEDS_DW2: tl.constexpr,
    NEEDS_DW3: tl.constexpr,
):
    pid_c = tl.program_id(0)
    branch = tl.program_id(1)
    if (
        (branch == 0 and not NEEDS_DW0)
        or (branch == 1 and not NEEDS_DW1)
        or (branch == 2 and not NEEDS_DW2)
        or (branch == 3 and not NEEDS_DW3)
    ):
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
        tl.store(dw0_ptr + cols, acc.to(dw0_ptr.dtype.element_ty), mask=cmask)
    elif branch == 1:
        tl.store(dw1_ptr + cols, acc.to(dw1_ptr.dtype.element_ty), mask=cmask)
    elif branch == 2:
        tl.store(dw2_ptr + cols, acc.to(dw2_ptr.dtype.element_ty), mask=cmask)
    else:
        tl.store(dw3_ptr + cols, acc.to(dw3_ptr.dtype.element_ty), mask=cmask)


class _PostAttnParallelPreFFN(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        attn_out: torch.Tensor,
        residual: torch.Tensor,
        w_pa: torch.Tensor,
        w_mlp: torch.Tensor,
        w_moe: torch.Tensor,
        router_scale: torch.Tensor,
        eps: float,
        root_size: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = residual.shape
        h_dim = orig_shape[-1]
        a2d = attn_out.reshape(-1, h_dim)
        if a2d.stride(-1) != 1:
            a2d = a2d.contiguous()
        r2d = residual.reshape(-1, h_dim)
        if r2d.stride(-1) != 1:
            r2d = r2d.contiguous()
        n_rows = r2d.shape[0]
        if n_rows > 0:
            res_mid_2d = r2d + F.rms_norm(a2d, (h_dim,), w_pa, eps)
            h_mlp = F.rms_norm(res_mid_2d, (h_dim,), w_mlp, eps)
            h_moe = F.rms_norm(res_mid_2d, (h_dim,), w_moe, eps)
            x_norm = F.rms_norm(res_mid_2d, (h_dim,), None, eps)
            h_router = torch.empty_like(x_norm)
            block_h = max(128, triton.next_power_of_2(h_dim))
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
                num_warps=8 if block_h >= 2048 else 4,
            )
            del x_norm
        else:
            res_mid_2d = torch.empty((0, h_dim), device=r2d.device, dtype=r2d.dtype)
            h_mlp = torch.empty((0, h_dim), device=r2d.device, dtype=r2d.dtype)
            h_moe = torch.empty((0, h_dim), device=r2d.device, dtype=r2d.dtype)
            h_router = torch.empty((0, h_dim), device=r2d.device, dtype=r2d.dtype)
        ctx.save_for_backward(a2d, res_mid_2d, w_pa, w_mlp, w_moe, router_scale)
        ctx.orig_shape = orig_shape
        ctx.eps = float(eps)
        ctx.root_size = float(root_size)
        return res_mid_2d.view(orig_shape), h_mlp, h_moe, h_router

    @staticmethod
    def backward(
        ctx,
        grad_res_mid: torch.Tensor | None,
        grad_mlp: torch.Tensor | None,
        grad_moe: torch.Tensor | None,
        grad_router: torch.Tensor | None,
    ):
        a2d, rm2d, w_pa, w_m, w_e, w_r = ctx.saved_tensors
        need_da, need_dr, need_dwpa, need_dwm, need_dwe, need_dwr = ctx.needs_input_grad[:6]
        if not (need_da or need_dr or need_dwpa or need_dwm or need_dwe or need_dwr):
            return None, None, None, None, None, None, None, None

        n_rows, h_dim = rm2d.shape
        if n_rows == 0:
            return (
                torch.empty(ctx.orig_shape, device=rm2d.device, dtype=rm2d.dtype) if need_da else None,
                torch.empty(ctx.orig_shape, device=rm2d.device, dtype=rm2d.dtype) if need_dr else None,
                torch.zeros_like(w_pa) if need_dwpa else None,
                torch.zeros_like(w_m) if need_dwm else None,
                torch.zeros_like(w_e) if need_dwe else None,
                torch.zeros_like(w_r) if need_dwr else None,
                None,
                None,
            )

        def _prep_dy(g: torch.Tensor | None) -> torch.Tensor:
            if g is None:
                return torch.zeros_like(rm2d)
            g2d = g.reshape(n_rows, h_dim)
            return g2d if (g2d.dtype == rm2d.dtype and g2d.stride(-1) == 1) else g2d.to(rm2d.dtype).contiguous()

        grm = _prep_dy(grad_res_mid)
        gm = _prep_dy(grad_mlp)
        ge = _prep_dy(grad_moe)
        gr = _prep_dy(grad_router)

        block_h = max(128, triton.next_power_of_2(h_dim))
        n_ctas = min(_PERSISTENT_CTAS, n_rows)
        num_warps = 16 if block_h >= 2048 else 8
        da2d = torch.empty((n_rows, h_dim), device=rm2d.device, dtype=rm2d.dtype) if need_da else rm2d
        dr2d = torch.empty((n_rows, h_dim), device=rm2d.device, dtype=rm2d.dtype) if need_dr else rm2d
        any_dw = need_dwpa or need_dwm or need_dwe or need_dwr
        partial_dw = (
            torch.empty((4, n_ctas, h_dim), device=rm2d.device, dtype=torch.float32)
            if any_dw
            else torch.empty((1,), device=rm2d.device, dtype=torch.float32)
        )
        _post_attn_parallel_pre_ffn_bwd_kernel[(n_ctas,)](
            a2d,
            rm2d,
            w_pa,
            w_m,
            w_e,
            w_r,
            grm,
            gm,
            ge,
            gr,
            da2d,
            dr2d,
            partial_dw,
            n_rows,
            a2d.stride(0),
            rm2d.stride(0),
            grm.stride(0),
            gm.stride(0),
            ge.stride(0),
            gr.stride(0),
            da2d.stride(0) if need_da else 0,
            dr2d.stride(0) if need_dr else 0,
            ctx.eps,
            ctx.root_size,
            H=h_dim,
            BLOCK_H=block_h,
            NEEDS_DA=need_da,
            NEEDS_DR=need_dr,
            NEEDS_DWPA=need_dwpa,
            NEEDS_DWM=need_dwm,
            NEEDS_DWE=need_dwe,
            NEEDS_DWR=need_dwr,
            num_warps=num_warps,
        )
        dw_pa = torch.empty_like(w_pa) if need_dwpa else w_pa
        dw_m = torch.empty_like(w_m) if need_dwm else w_m
        dw_e = torch.empty_like(w_e) if need_dwe else w_e
        dw_r = torch.empty_like(w_r) if need_dwr else w_r
        if any_dw:
            _reduce_4way_partial_dw_kernel[(triton.cdiv(h_dim, 64), 4)](
                partial_dw,
                dw_pa,
                dw_m,
                dw_e,
                dw_r,
                n_ctas,
                H=h_dim,
                BLOCK_C=64,
                BLOCK_R=64,
                NEEDS_DW0=need_dwpa,
                NEEDS_DW1=need_dwm,
                NEEDS_DW2=need_dwe,
                NEEDS_DW3=need_dwr,
                num_warps=4,
            )
        return (
            da2d.view(ctx.orig_shape) if need_da else None,
            dr2d.view(ctx.orig_shape) if need_dr else None,
            dw_pa if need_dwpa else None,
            dw_m if need_dwm else None,
            dw_e if need_dwe else None,
            dw_r if need_dwr else None,
            None,
            None,
        )


def gemma4_post_attn_parallel_pre_ffn(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_mlp: torch.Tensor,
    w_moe: torch.Tensor,
    router_scale: torch.Tensor,
    eps: float,
    scalar_root_size: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused post-attention RMSNorm + residual add + 3-way parallel pre-FFN and router norms (fwd + bwd)."""
    h_dim = residual.shape[-1]
    n_rows = residual.numel() // h_dim if h_dim > 0 else 0
    if not (
        attn_out.is_cuda
        and residual.is_cuda
        and w_post_attn.is_cuda
        and w_mlp.is_cuda
        and w_moe.is_cuda
        and router_scale.is_cuda
        and attn_out.shape == residual.shape
        and attn_out.dtype
        == residual.dtype
        == w_post_attn.dtype
        == w_mlp.dtype
        == w_moe.dtype
        == router_scale.dtype
        == torch.bfloat16
        and w_post_attn.is_contiguous()
        and w_mlp.is_contiguous()
        and w_moe.is_contiguous()
        and router_scale.is_contiguous()
        and 1024 <= h_dim <= 4096
        and 0 < n_rows <= _MAX_PARALLEL_NORM_ROWS
        and _supports_sm90_ptx(residual.device)
        and torch.is_grad_enabled()
        and not torch.are_deterministic_algorithms_enabled()
    ):
        res_mid = residual + F.rms_norm(attn_out, (h_dim,), w_post_attn, eps)
        x2d = res_mid.reshape(-1, h_dim)
        h_mlp = F.rms_norm(x2d, (h_dim,), w_mlp, eps)
        h_moe = F.rms_norm(x2d, (h_dim,), w_moe, eps)
        h_router = F.rms_norm(x2d, (h_dim,), None, eps) * router_scale * scalar_root_size
        return res_mid, h_mlp, h_moe, h_router
    return _PostAttnParallelPreFFN.apply(
        attn_out, residual, w_post_attn, w_mlp, w_moe, router_scale, float(eps), float(scalar_root_size)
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


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "stride_x1",
        "stride_x2",
        "stride_s",
        "stride_res",
        "stride_dy",
        "stride_dx1",
        "stride_dx2",
        "stride_dres",
        "eps",
    ]
)
def _post_ffn_residual_scale_bwd_kernel(
    x1_ptr,
    x2_ptr,
    ffn_sum_ptr,
    res_ptr,
    w1_ptr,
    w2_ptr,
    w_post_ptr,
    scalar_ptr,
    dy_ptr,
    dx1_ptr,
    dx2_ptr,
    dres_ptr,
    partial_dw_ptr,
    partial_ds_ptr,
    n_rows,
    stride_x1,
    stride_x2,
    stride_s,
    stride_res,
    stride_dy,
    stride_dx1,
    stride_dx2,
    stride_dres,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NEEDS_DX1: tl.constexpr,
    NEEDS_DX2: tl.constexpr,
    NEEDS_DRES: tl.constexpr,
    NEEDS_DW1: tl.constexpr,
    NEEDS_DW2: tl.constexpr,
    NEEDS_DWPOST: tl.constexpr,
    NEEDS_DSCALAR: tl.constexpr,
):
    """Single-pass persistent backward fusing layer_scalar mul + residual add + post_ffn_norm + dual post-FFN norms."""
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    base_rows = n_rows // num_ctas
    extra = n_rows % num_ctas
    r_start = pid * base_rows + tl.minimum(pid, extra)
    r_end = r_start + base_rows + tl.where(pid < extra, 1, 0)

    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    sc = tl.load(scalar_ptr).to(tl.float32)

    if NEEDS_DW1:
        acc_dw1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if NEEDS_DW2:
        acc_dw2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if NEEDS_DWPOST:
        acc_dwpost = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if NEEDS_DSCALAR:
        acc_ds = tl.zeros((), dtype=tl.float32)

    for r in range(r_start, r_end):
        dy_out = tl.load(dy_ptr + r * stride_dy + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        # Match PyTorch bf16 mul backward: d_pre = (dy_out * scalar).bf16
        dy_pre_bf16 = (dy_out * sc).to(tl.bfloat16)
        if NEEDS_DRES:
            tl.store(dres_ptr + r * stride_dres + cols, dy_pre_bf16, mask=mask, cache_modifier=".cs")

        # post_feedforward_layernorm backward (and recompute h_post for d_layer_scalar)
        w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0, cache_modifier=".ca").to(tl.float32)
        s = tl.load(ffn_sum_ptr + r * stride_s + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        rstd_p = tl.rsqrt(tl.sum(s * s, axis=0) / H + eps)
        xh_p = s * rstd_p
        if NEEDS_DSCALAR:
            res_v = tl.load(res_ptr + r * stride_res + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            h_post_bf16 = (xh_p * w_post).to(tl.bfloat16)
            pre_scale = (res_v + h_post_bf16.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            acc_ds += tl.sum(tl.where(mask, dy_out * pre_scale, 0.0), axis=0)
        dy_pre = dy_pre_bf16.to(tl.float32)
        if NEEDS_DWPOST:
            acc_dwpost += dy_pre * xh_p
        mp = dy_pre * w_post
        cp = tl.sum(mp * xh_p, axis=0) / H
        d_ffn = (rstd_p * (mp - xh_p * cp)).to(tl.bfloat16).to(tl.float32)

        # post_feedforward_layernorm_1 backward
        if NEEDS_DX1 or NEEDS_DW1:
            x1 = tl.load(x1_ptr + r * stride_x1 + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            rstd1 = tl.rsqrt(tl.sum(x1 * x1, axis=0) / H + eps)
            xh1 = x1 * rstd1
            if NEEDS_DW1:
                acc_dw1 += d_ffn * xh1
            if NEEDS_DX1:
                w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0, cache_modifier=".ca").to(tl.float32)
                m1 = d_ffn * w1
                c1 = tl.sum(m1 * xh1, axis=0) / H
                dx1 = rstd1 * (m1 - xh1 * c1)
                tl.store(
                    dx1_ptr + r * stride_dx1 + cols,
                    dx1.to(dx1_ptr.dtype.element_ty),
                    mask=mask,
                    cache_modifier=".cs",
                )

        # post_feedforward_layernorm_2 backward
        if NEEDS_DX2 or NEEDS_DW2:
            x2 = tl.load(x2_ptr + r * stride_x2 + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            rstd2 = tl.rsqrt(tl.sum(x2 * x2, axis=0) / H + eps)
            xh2 = x2 * rstd2
            if NEEDS_DW2:
                acc_dw2 += d_ffn * xh2
            if NEEDS_DX2:
                w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0, cache_modifier=".ca").to(tl.float32)
                m2 = d_ffn * w2
                c2 = tl.sum(m2 * xh2, axis=0) / H
                dx2 = rstd2 * (m2 - xh2 * c2)
                tl.store(
                    dx2_ptr + r * stride_dx2 + cols,
                    dx2.to(dx2_ptr.dtype.element_ty),
                    mask=mask,
                    cache_modifier=".cs",
                )

    slab = num_ctas * H
    if NEEDS_DW1:
        tl.store(partial_dw_ptr + pid * H + cols, acc_dw1, mask=mask)
    if NEEDS_DW2:
        tl.store(partial_dw_ptr + slab + pid * H + cols, acc_dw2, mask=mask)
    if NEEDS_DWPOST:
        tl.store(partial_dw_ptr + 2 * slab + pid * H + cols, acc_dwpost, mask=mask)
    if NEEDS_DSCALAR:
        tl.store(partial_ds_ptr + pid, acc_ds)


@triton.jit(do_not_specialize=["n_elem"])
def _fused_res_add_scale_bf16_kernel(
    res_ptr,
    hp_ptr,
    scalar_ptr,
    out_ptr,
    n_elem,
    BLOCK_N: tl.constexpr,
):
    """Bit-exact ``((res + hp).bf16 * scalar).bf16`` eliminating one full-tensor HBM pass per layer."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < n_elem
    sc = tl.load(scalar_ptr).to(tl.float32)
    r = tl.load(res_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    h = tl.load(hp_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    pre = (r + h).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + offs, (pre * sc).to(tl.bfloat16), mask=mask)


class _PostFFNResidualScale(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        mlp_out: torch.Tensor,
        moe_out: torch.Tensor,
        residual_mid: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w_post: torch.Tensor,
        layer_scalar: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        h_dim = mlp_out.shape[-1]
        ffn_sum = F.rms_norm(mlp_out, (h_dim,), w1, eps) + F.rms_norm(moe_out, (h_dim,), w2, eps)
        h_post = F.rms_norm(ffn_sum, (h_dim,), w_post, eps)
        if residual_mid.is_contiguous() and h_post.is_contiguous():
            out = torch.empty_like(h_post)
            n_elem = out.numel()
            _fused_res_add_scale_bf16_kernel[(triton.cdiv(n_elem, 1024),)](
                residual_mid,
                h_post,
                layer_scalar,
                out,
                n_elem,
                BLOCK_N=1024,
                num_warps=4,
            )
        else:
            out = (residual_mid + h_post) * layer_scalar
        ctx.save_for_backward(mlp_out, moe_out, ffn_sum, residual_mid, w1, w2, w_post, layer_scalar)
        ctx.eps = float(eps)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x1, x2, ffn_sum, res, w1, w2, w_post, scalar = ctx.saved_tensors
        need_dx1, need_dx2, need_dres, need_dw1, need_dw2, need_dwpost, need_dsc = ctx.needs_input_grad[:7]
        if not (need_dx1 or need_dx2 or need_dres or need_dw1 or need_dw2 or need_dwpost or need_dsc):
            return None, None, None, None, None, None, None, None

        orig_shape = x1.shape
        h_dim = orig_shape[-1]

        def _as_2d(t: torch.Tensor) -> torch.Tensor:
            t2 = t.reshape(-1, h_dim)
            return t2 if (t2.dtype == x1.dtype and t2.stride(-1) == 1) else t2.to(x1.dtype).contiguous()

        x1_2d = _as_2d(x1)
        x2_2d = _as_2d(x2)
        s_2d = _as_2d(ffn_sum)
        res_2d = _as_2d(res)
        dy_2d = _as_2d(grad_out)
        n_rows = x1_2d.shape[0]
        if n_rows == 0:
            return (
                torch.empty(orig_shape, device=x1.device, dtype=x1.dtype) if need_dx1 else None,
                torch.empty(orig_shape, device=x2.device, dtype=x2.dtype) if need_dx2 else None,
                torch.empty(orig_shape, device=res.device, dtype=res.dtype) if need_dres else None,
                torch.zeros_like(w1) if need_dw1 else None,
                torch.zeros_like(w2) if need_dw2 else None,
                torch.zeros_like(w_post) if need_dwpost else None,
                torch.zeros_like(scalar) if need_dsc else None,
                None,
            )

        block_h = max(128, triton.next_power_of_2(h_dim))
        n_ctas = min(_PERSISTENT_CTAS, n_rows)
        num_warps = 16 if block_h >= 2048 else 8
        dx1_2d = torch.empty((n_rows, h_dim), device=x1.device, dtype=x1.dtype) if need_dx1 else x1_2d
        dx2_2d = torch.empty((n_rows, h_dim), device=x2.device, dtype=x2.dtype) if need_dx2 else x2_2d
        dres_2d = torch.empty((n_rows, h_dim), device=res.device, dtype=res.dtype) if need_dres else res_2d
        any_dw = need_dw1 or need_dw2 or need_dwpost
        partial_dw = (
            torch.empty((3, n_ctas, h_dim), device=x1.device, dtype=torch.float32)
            if any_dw
            else torch.empty((1,), device=x1.device, dtype=torch.float32)
        )
        partial_ds = (
            torch.empty((n_ctas,), device=x1.device, dtype=torch.float32)
            if need_dsc
            else torch.empty((1,), device=x1.device, dtype=torch.float32)
        )
        _post_ffn_residual_scale_bwd_kernel[(n_ctas,)](
            x1_2d,
            x2_2d,
            s_2d,
            res_2d,
            w1,
            w2,
            w_post,
            scalar,
            dy_2d,
            dx1_2d,
            dx2_2d,
            dres_2d,
            partial_dw,
            partial_ds,
            n_rows,
            x1_2d.stride(0),
            x2_2d.stride(0),
            s_2d.stride(0),
            res_2d.stride(0),
            dy_2d.stride(0),
            dx1_2d.stride(0) if need_dx1 else 0,
            dx2_2d.stride(0) if need_dx2 else 0,
            dres_2d.stride(0) if need_dres else 0,
            ctx.eps,
            H=h_dim,
            BLOCK_H=block_h,
            NEEDS_DX1=need_dx1,
            NEEDS_DX2=need_dx2,
            NEEDS_DRES=need_dres,
            NEEDS_DW1=need_dw1,
            NEEDS_DW2=need_dw2,
            NEEDS_DWPOST=need_dwpost,
            NEEDS_DSCALAR=need_dsc,
            num_warps=num_warps,
        )
        dw1 = torch.empty_like(w1) if need_dw1 else w1
        dw2 = torch.empty_like(w2) if need_dw2 else w2
        dw_post = torch.empty_like(w_post) if need_dwpost else w_post
        if any_dw:
            _reduce_3way_partial_dw_kernel[(triton.cdiv(h_dim, 64), 3)](
                partial_dw,
                dw1,
                dw2,
                dw_post,
                n_ctas,
                H=h_dim,
                BLOCK_C=64,
                BLOCK_R=64,
                NEEDS_DW1=need_dw1,
                NEEDS_DW2=need_dw2,
                NEEDS_DW3=need_dwpost,
                num_warps=4,
            )
        d_scalar = partial_ds.sum().to(scalar.dtype).reshape_as(scalar) if need_dsc else None
        return (
            dx1_2d.view(orig_shape) if need_dx1 else None,
            dx2_2d.view(orig_shape) if need_dx2 else None,
            dres_2d.view(orig_shape) if need_dres else None,
            dw1 if need_dw1 else None,
            dw2 if need_dw2 else None,
            dw_post if need_dwpost else None,
            d_scalar,
            None,
        )


def gemma4_post_ffn_residual_scale(
    mlp_out: torch.Tensor,
    moe_out: torch.Tensor,
    residual_mid: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w_post: torch.Tensor,
    layer_scalar: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Bit-exact post-FFN dual+outer RMSNorm + residual + layer_scalar forward with 1-pass persistent backward."""
    h_dim = mlp_out.shape[-1]
    n_rows = mlp_out.numel() // h_dim if h_dim > 0 else 0
    if not (
        mlp_out.is_cuda
        and moe_out.is_cuda
        and residual_mid.is_cuda
        and w1.is_cuda
        and w2.is_cuda
        and w_post.is_cuda
        and layer_scalar.is_cuda
        and mlp_out.shape == moe_out.shape == residual_mid.shape
        and mlp_out.dtype == moe_out.dtype == residual_mid.dtype == w1.dtype == w2.dtype == w_post.dtype == layer_scalar.dtype == torch.bfloat16
        and w1.is_contiguous()
        and w2.is_contiguous()
        and w_post.is_contiguous()
        and layer_scalar.numel() == 1
        and 1024 <= h_dim <= 4096
        and 0 < n_rows <= _MAX_PARALLEL_NORM_ROWS
        and _supports_sm90_ptx(mlp_out.device)
        and torch.is_grad_enabled()
        and not torch.are_deterministic_algorithms_enabled()
    ):
        ffn_sum = F.rms_norm(mlp_out, (h_dim,), w1, eps) + F.rms_norm(moe_out, (h_dim,), w2, eps)
        return (residual_mid + F.rms_norm(ffn_sum, (h_dim,), w_post, eps)) * layer_scalar
    return _PostFFNResidualScale.apply(mlp_out, moe_out, residual_mid, w1, w2, w_post, layer_scalar, float(eps))


def warm_gemma4_ptx_ops(hidden_size: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
    """Pre-compile Gemma 4 SM90+ PTX 3-way parallel pre-FFN and post-FFN residual-scale RMSNorm kernels at load time."""
    if dtype != torch.bfloat16 or not _supports_sm90_ptx(device) or not (1024 <= hidden_size <= 4096):
        return
    for w_grad in (True, False):
        x = torch.zeros((16, hidden_size), device=device, dtype=dtype, requires_grad=True)
        w1 = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=w_grad)
        w2 = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=w_grad)
        w3 = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=w_grad)
        sc = torch.ones((1,), device=device, dtype=dtype, requires_grad=w_grad)
        h1, h2, h3 = gemma4_parallel_pre_ffn_norms(x, w1, w2, w3, 1e-6, hidden_size**-0.5)
        inputs_pre = (x, w1, w2, w3) if w_grad else (x,)
        torch.autograd.grad((h1 + h2 + h3).sum(), inputs_pre)

        a = torch.zeros((16, hidden_size), device=device, dtype=dtype, requires_grad=True)
        b = torch.zeros((16, hidden_size), device=device, dtype=dtype, requires_grad=True)
        r = torch.zeros((16, hidden_size), device=device, dtype=dtype, requires_grad=True)
        rm, pm1, pm2, pm3 = gemma4_post_attn_parallel_pre_ffn(a, r, w1, w2, w3, w1, 1e-6, hidden_size**-0.5)
        inputs_pa = (a, r, w1, w2, w3) if w_grad else (a, r)
        torch.autograd.grad((rm + pm1 + pm2 + pm3).sum(), inputs_pa)

        s = gemma4_dual_post_ffn_norms_add(a, b, w1, w2, 1e-6)
        inputs_post = (a, b, w1, w2) if w_grad else (a, b)
        torch.autograd.grad(s.sum(), inputs_post)

        y = gemma4_post_ffn_residual_scale(a, b, r, w1, w2, w3, sc, 1e-6)
        inputs_full = (a, b, r, w1, w2, w3, sc) if w_grad else (a, b, r)
        torch.autograd.grad(y.sum(), inputs_full)
