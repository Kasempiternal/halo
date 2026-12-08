"""SonicMoE-style activation-minimal grouped-GEMM MoE block: eliminates saving ``sorted_tokens``, ``act_out``, and
``expert_out`` across forward->backward, recomputes ``act_out`` once in a fused kernel that emits weighted
activations, token/GLU grads, and deterministic fp32 router-weight grads, and optionally folds DP grad scaling."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.fused_glu import (
    GELU_SQRT_2_OVER_PI,
    GELU_TANH_COEFF,
    GluCombine,
    clamped_glu_terms,
    gelu_tanh_terms,
    glu_forward,
    glu_kernel_args,
)
from halo.kernels.gemma4_cuda_ops import get_gemma4_cuda_ext
from halo.kernels.moe_permute import gather_reduce_rows
from halo.kernels.moe_quack_grouped import (
    can_use_quack_sonic_gated,
    compute_expert_desc_permute,
    quack_grouped_mm,
    quack_grouped_mm_dgated,
    quack_grouped_mm_gated,
)


@triton.jit(do_not_specialize=["n_rows", "inv_grad_divisor", "weight_grad"])
def _fused_glu_weighted_bwd_kernel(
    gate_up_ptr,
    d_act_raw_ptr,
    weights_ptr,
    d_gate_up_ptr,
    act_weighted_ptr,
    grad_weights_ptr,
    n_rows,
    width,
    stride_gu,
    stride_da,
    stride_dgu,
    stride_aw,
    inv_grad_divisor,
    weight_grad,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """In one pass over ``[gate | up]`` and unweighted ``d_act_raw = grad_out_sorted @ W_down^T``:
    recompute ``act_out``, accumulate ``grad_weights[row] = <d_act_raw, act_out>``, emit
    ``act_weighted = (w * inv_grad_divisor) * act_out`` for ``dW_down``, and emit ``d_gate_up`` scaled by ``w``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    w = tl.load(weights_ptr + row).to(tl.float32)
    w_act = w * inv_grad_divisor
    gu_row = gate_up_ptr + row * stride_gu
    da_row = d_act_raw_ptr + row * stride_da
    dgu_row = d_gate_up_ptr + row * stride_dgu
    aw_row = act_weighted_ptr + row * stride_aw
    dot_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for start in range(0, width, BLOCK_M):
        cols = start + tl.arange(0, BLOCK_M)
        mask = cols < width
        gate = tl.load(gu_row + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(gu_row + width + cols, mask=mask, other=0.0).to(tl.float32)
        da_raw = tl.load(da_row + cols, mask=mask, other=0.0).to(tl.float32)
        dout = da_raw * w

        if ACTIVATION == 0:
            sig = tl.sigmoid(gate)
            activated = gate * sig
            act_out = activated * up
            dgate = dout * up * (sig * (1.0 + gate * (1.0 - sig)))
            dup = dout * activated
        elif ACTIVATION == 1:
            activated, tanh_inner = gelu_tanh_terms(gate)
            act_out = activated * up
            inner_grad = GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_TANH_COEFF * (gate * gate))
            activation_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
            dgate = dout * up * activation_grad
            dup = dout * activated
        else:
            activated, up_g, gate_a, s, glu = clamped_glu_terms(
                gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE
            )
            act_out = activated * up_g
            dglu = s + gate_a * alpha * s * (1.0 - s)
            up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
            gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
            dgate = dout * up_g * dglu * gate_in
            dup = dout * activated * up_in

        if weight_grad:
            dot_acc += da_raw * act_out

        tl.store(aw_row + cols, act_out * w_act, mask=mask)
        tl.store(dgu_row + cols, dgate, mask=mask)
        tl.store(dgu_row + width + cols, dup, mask=mask)

    if weight_grad:
        tl.store(grad_weights_ptr + row, tl.sum(dot_acc, axis=0))


def _block_m_for_width(width: int) -> tuple[int, int]:
    block_m = min(1024, max(16, triton.next_power_of_2(width)))
    num_warps = 8 if block_m >= 512 else 4
    return block_m, num_warps


class FusedGroupedMoEFunction(torch.autograd.Function):
    """Forward & backward for permute -> grouped_mm(gate_up) -> GluCombine -> grouped_mm(down) -> weighted_unpermute.

    Saves only ``(tokens, gate_up, gate_up_proj, down_proj, sorted_weights, sorted_token_idx, inv_map, offs)``,
    avoiding saving ``sorted_tokens``, ``act_out``, and ``expert_out``.
    """

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        offs: torch.Tensor,
        combine: GluCombine,
        inv_grad_divisor: float,
    ) -> torch.Tensor:
        offs_i32 = offs if offs.dtype == torch.int32 else offs.to(torch.int32)
        cu_seqlens = F.pad(offs_i32, (1, 0)) if offs_i32.is_cuda else offs_i32
        sorted_weights = sorted_weights.contiguous()
        sorted_token_idx = sorted_token_idx.contiguous()
        n_sorted = sorted_token_idx.shape[0]
        width = down_proj.shape[1]
        interleaved = bool(getattr(gate_up_proj, "_halo_gate_up_interleaved", False))
        use_sonic = False

        if n_sorted == 0:
            gate_up = tokens.new_empty((0, 2 * width))
            out = torch.zeros((tokens.shape[0], tokens.shape[1]), device=tokens.device, dtype=tokens.dtype)
        else:
            sorted_tokens = tokens.index_select(0, sorted_token_idx)
            use_sonic = (
                interleaved
                and combine.activation == 1
                and can_use_quack_sonic_gated(sorted_tokens, gate_up_proj)
                and down_proj.is_cuda
                and down_proj.dtype == torch.bfloat16
                and width % 16 == 0
                and down_proj.shape[2] % 16 == 0
            )
            if use_sonic:
                gate_up_out, act_out = quack_grouped_mm_gated(
                    sorted_tokens,
                    gate_up_proj,
                    offs_i32,
                    cu_seqlens=cu_seqlens,
                    store_preact=any(ctx.needs_input_grad[:4]),
                )
                gate_up = gate_up_out if gate_up_out is not None else tokens.new_empty(0)
                del sorted_tokens
            else:
                gate_up = quack_grouped_mm(sorted_tokens, gate_up_proj, offs_i32, cu_seqlens=cu_seqlens)
                del sorted_tokens
                if interleaved:
                    act_out = glu_forward(gate_up[..., ::2].contiguous(), gate_up[..., 1::2].contiguous(), combine)
                else:
                    act_out = glu_forward(gate_up[:, :width], gate_up[:, width:], combine)
            expert_out = quack_grouped_mm(act_out, down_proj, offs_i32, cu_seqlens=cu_seqlens)
            del act_out
            out = gather_reduce_rows(expert_out, inv_map, sorted_weights)
            del expert_out

        ctx.save_for_backward(
            tokens, gate_up, gate_up_proj, down_proj, sorted_weights, sorted_token_idx, inv_map, offs_i32, cu_seqlens
        )
        ctx.combine = combine
        ctx.inv_grad_divisor = float(inv_grad_divisor)
        ctx.out_dtype = tokens.dtype
        ctx.interleaved = interleaved
        ctx.use_sonic = use_sonic
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        tokens, gate_up, gate_up_proj, down_proj, sorted_weights, sorted_token_idx, inv_map, offs, cu_seqlens = (
            ctx.saved_tensors
        )
        need_tokens, need_gu_w, need_down_w, need_w = ctx.needs_input_grad[:4]
        n_sorted = sorted_token_idx.shape[0]
        width = down_proj.shape[1]

        if n_sorted == 0:
            grad_tokens = torch.zeros_like(tokens) if need_tokens else None
            grad_gu_w = torch.zeros_like(gate_up_proj) if need_gu_w else None
            grad_down_w = torch.zeros_like(down_proj) if need_down_w else None
            grad_w = torch.zeros_like(sorted_weights) if need_w else None
            return grad_tokens, grad_gu_w, grad_down_w, grad_w, None, None, None, None, None

        if any(s == 0 for s in grad_out.stride()) or grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        if grad_out.dtype != ctx.out_dtype:
            grad_out = grad_out.to(ctx.out_dtype)

        grad_out_sorted = grad_out.index_select(0, sorted_token_idx)
        if ctx.use_sonic and down_proj.is_cuda and not torch.are_deterministic_algorithms_enabled():
            d_gate_up, act_weighted, grad_weights_fp32 = quack_grouped_mm_dgated(
                grad_out_sorted,
                down_proj,
                gate_up,
                sorted_weights,
                offs,
                cu_seqlens=cu_seqlens,
                need_weight_grad=need_w,
                n_valid_ptr=offs[-1:],
            )
            wgrad_dn_alpha = ctx.inv_grad_divisor
        else:
            d_act_raw = quack_grouped_mm(grad_out_sorted, down_proj.transpose(-2, -1), offs, cu_seqlens=cu_seqlens)
            gate_up_cat = (
                torch.cat((gate_up[..., ::2], gate_up[..., 1::2]), dim=-1).contiguous()
                if ctx.interleaved
                else gate_up
            )
            d_gate_up_cat = torch.empty_like(gate_up_cat)
            act_weighted = torch.empty((n_sorted, width), device=gate_up.device, dtype=gate_up.dtype)
            grad_weights_fp32 = torch.empty(
                n_sorted if need_w else 0, device=gate_up.device, dtype=torch.float32
            )
            block_m, num_warps = _block_m_for_width(width)
            _fused_glu_weighted_bwd_kernel[(n_sorted,)](
                gate_up_cat,
                d_act_raw,
                sorted_weights,
                d_gate_up_cat,
                act_weighted,
                grad_weights_fp32,
                n_sorted,
                width,
                gate_up_cat.stride(0),
                d_act_raw.stride(0),
                d_gate_up_cat.stride(0),
                act_weighted.stride(0),
                ctx.inv_grad_divisor,
                int(need_w),
                **glu_kernel_args(ctx.combine),
                BLOCK_M=block_m,
                num_warps=num_warps,
            )
            del d_act_raw
            if ctx.interleaved:
                d_gate_up = torch.empty_like(gate_up)
                d_gate_up[..., ::2] = d_gate_up_cat[:, :width]
                d_gate_up[..., 1::2] = d_gate_up_cat[:, width:]
                del gate_up_cat, d_gate_up_cat
            else:
                d_gate_up = d_gate_up_cat
            wgrad_dn_alpha = 1.0

        if need_tokens:
            grad_sorted_tokens = quack_grouped_mm(
                d_gate_up, gate_up_proj.transpose(-2, -1), offs, cu_seqlens=cu_seqlens
            )
            grad_tokens = gather_reduce_rows(grad_sorted_tokens, inv_map)
            del grad_sorted_tokens
        else:
            grad_tokens = None

        wgrad_perm = compute_expert_desc_permute(cu_seqlens) if (need_down_w or need_gu_w) else None
        grad_down_w = (
            quack_grouped_mm(
                act_weighted,
                grad_out_sorted,
                offs,
                transpose_a=True,
                cu_seqlens=cu_seqlens,
                alpha=wgrad_dn_alpha,
                batch_idx_permute=wgrad_perm,
            )
            if need_down_w
            else None
        )
        del act_weighted, grad_out_sorted

        if need_gu_w:
            sorted_tokens = tokens.index_select(0, sorted_token_idx)
            grad_gu_w = quack_grouped_mm(
                sorted_tokens,
                d_gate_up,
                offs,
                transpose_a=True,
                cu_seqlens=cu_seqlens,
                alpha=ctx.inv_grad_divisor,
                batch_idx_permute=wgrad_perm,
            )
            del sorted_tokens
        else:
            grad_gu_w = None
        del d_gate_up

        grad_w = grad_weights_fp32.to(sorted_weights.dtype) if need_w else None
        return grad_tokens, grad_gu_w, grad_down_w, grad_w, None, None, None, None, None


@triton.jit(do_not_specialize=["n_cap", "in_stride", "out_stride", "grid_size"])
def _gather_rows_bounded_kernel(
    src_ptr,
    idx_ptr,
    n_valid_ptr,
    out_ptr,
    n_cap,
    in_stride,
    out_stride,
    grid_size,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    """Persistent CTA-strided gather ``out[r] = src[idx[r]]`` only for ``r < min(*n_valid_ptr, n_cap)``."""
    pid = tl.program_id(0).to(tl.int64)
    step = grid_size.to(tl.int64)
    limit = tl.minimum(tl.load(n_valid_ptr).to(tl.int64), n_cap.to(tl.int64))
    if ALIGNED:
        in_stride = tl.multiple_of(in_stride, 8)
        out_stride = tl.multiple_of(out_stride, 8)
    row = pid
    if BLOCK_H >= HIDDEN:
        cols = tl.arange(0, BLOCK_H)
        mask = cols < HIDDEN
        while row < limit:
            src_row = tl.load(idx_ptr + row).to(tl.int64)
            vals = tl.load(src_ptr + src_row * in_stride + cols, mask=mask, other=0.0)
            tl.store(out_ptr + row * out_stride + cols, vals, mask=mask)
            row += step
    else:
        while row < limit:
            src_row = tl.load(idx_ptr + row).to(tl.int64)
            s_base = src_ptr + src_row * in_stride
            o_base = out_ptr + row * out_stride
            for start in range(0, HIDDEN, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                mask = cols < HIDDEN
                vals = tl.load(s_base + cols, mask=mask, other=0.0)
                tl.store(o_base + cols, vals, mask=mask)
            row += step


@triton.jit(do_not_specialize=["n_cap"])
def glu_fwd_bounded_kernel(
    gate_up_ptr,
    n_valid_ptr,
    out_ptr,
    n_cap,
    width,
    stride_gu,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    n_valid = tl.load(n_valid_ptr).to(tl.int64)
    if row0 >= n_valid:
        return
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_valid) & (row < n_cap)
        base = gate_up_ptr + row * stride_gu
        gate = tl.load(base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        up = tl.load(base + width + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if ACTIVATION == 0:
            out = gate * tl.sigmoid(gate) * up
        elif ACTIVATION == 1:
            activated, _ = gelu_tanh_terms(gate)
            out = activated * up
        else:
            activated, up_g, _, _, _ = clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            out = activated * up_g
        tl.store(out_ptr + row * width + cols, out, mask=mask, cache_modifier=".cs")


_GLU_BWD_PERSISTENT_CTAS = 1056


@triton.jit
def _mufu_tanh_f32(x):
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;",
        "=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


def glu_bwd_bounded_launch_config(n_cap: int, width: int, device: torch.device | None = None) -> tuple[int, int, int, bool]:
    """Return ``(grid_ctas, block_m, num_warps, use_mufu_tanh)`` for persistent streaming GLU backward."""
    block_m = min(1024, max(16, triton.next_power_of_2(width)))
    num_warps = 4 if block_m <= 1024 else 8
    use_mufu = bool(device is not None and device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 9)
    return max(1, min(n_cap, _GLU_BWD_PERSISTENT_CTAS)), block_m, num_warps, use_mufu


@triton.jit(do_not_specialize=["n_cap", "inv_grad_divisor", "weight_grad"])
def fused_glu_weighted_bwd_bounded_kernel(
    gate_up_ptr,
    d_act_raw_ptr,
    weights_ptr,
    n_valid_ptr,
    d_gate_up_ptr,
    act_weighted_ptr,
    grad_weights_ptr,
    n_cap,
    width,
    stride_gu,
    stride_da,
    stride_dgu,
    stride_aw,
    inv_grad_divisor,
    weight_grad,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    USE_MUFU_TANH: tl.constexpr = False,
    PAD_ZERO_TAIL: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    step = tl.num_programs(0).to(tl.int64)
    cap = n_cap.to(tl.int64)
    n_valid = tl.minimum(tl.load(n_valid_ptr).to(tl.int64), cap)

    row = pid
    while row < n_valid:
        w = tl.load(weights_ptr + row, eviction_policy="evict_first").to(tl.float32)
        w_act = w * inv_grad_divisor
        gu_row = gate_up_ptr + row * stride_gu
        da_row = d_act_raw_ptr + row * stride_da
        dgu_row = d_gate_up_ptr + row * stride_dgu
        aw_row = act_weighted_ptr + row * stride_aw
        dot_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for start in range(0, width, BLOCK_M):
            cols = start + tl.arange(0, BLOCK_M)
            mask = cols < width
            gate = tl.load(gu_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            up = tl.load(gu_row + width + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            da_raw = tl.load(da_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dout = da_raw * w

            if ACTIVATION == 0:
                sig = tl.sigmoid(gate)
                activated = gate * sig
                act_out = activated * up
                dgate = dout * up * (sig * (1.0 + gate * (1.0 - sig)))
                dup = dout * activated
            elif ACTIVATION == 1:
                if USE_MUFU_TANH:
                    g2 = gate * gate
                    tanh_inner = _mufu_tanh_f32(GELU_SQRT_2_OVER_PI * (gate + GELU_TANH_COEFF * gate * g2))
                    activated = 0.5 * gate * (1.0 + tanh_inner)
                else:
                    activated, tanh_inner = gelu_tanh_terms(gate)
                act_out = activated * up
                inner_grad = GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_TANH_COEFF * (gate * gate))
                activation_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
                dgate = dout * up * activation_grad
                dup = dout * activated
            else:
                activated, up_g, gate_a, s, glu = clamped_glu_terms(
                    gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE
                )
                act_out = activated * up_g
                dglu = s + gate_a * alpha * s * (1.0 - s)
                up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
                gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
                dgate = dout * up_g * dglu * gate_in
                dup = dout * activated * up_in

            if weight_grad:
                dot_acc += da_raw * act_out

            tl.store(aw_row + cols, act_out * w_act, mask=mask, cache_modifier=".cs")
            tl.store(dgu_row + cols, dgate, mask=mask, cache_modifier=".cs")
            tl.store(dgu_row + width + cols, dup, mask=mask, cache_modifier=".cs")

        if weight_grad:
            tl.store(grad_weights_ptr + row, tl.sum(dot_acc, axis=0), cache_modifier=".cs")
        row += step

    if weight_grad:
        zrow = n_valid + pid
        while zrow < cap:
            tl.store(grad_weights_ptr + zrow, 0.0, cache_modifier=".cs")
            zrow += step
        if PAD_ZERO_TAIL and pid == 0:
            tl.store(grad_weights_ptr + cap, 0.0, cache_modifier=".cs")


@triton.jit(do_not_specialize=["n_cap", "n_half", "in0_stride", "in1_stride", "out_stride", "grid_size"])
def _gather_rows_bounded_split_kernel(
    src0_ptr,
    src1_ptr,
    idx_ptr,
    n_valid_ptr,
    out_ptr,
    n_cap,
    n_half,
    in0_stride,
    in1_stride,
    out_stride,
    grid_size,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    """Persistent CTA-strided gather from split ``(src0, src1)`` halves without concatenating ``[2*n_half, H]``."""
    pid = tl.program_id(0).to(tl.int64)
    step = grid_size.to(tl.int64)
    limit = tl.minimum(tl.load(n_valid_ptr).to(tl.int64), n_cap.to(tl.int64))
    half = n_half.to(tl.int64)
    if ALIGNED:
        in0_stride = tl.multiple_of(in0_stride, 8)
        in1_stride = tl.multiple_of(in1_stride, 8)
        out_stride = tl.multiple_of(out_stride, 8)
    row = pid
    if BLOCK_H >= HIDDEN:
        cols = tl.arange(0, BLOCK_H)
        mask = cols < HIDDEN
        while row < limit:
            src_row = tl.load(idx_ptr + row).to(tl.int64)
            if src_row < half:
                vals = tl.load(src0_ptr + src_row * in0_stride + cols, mask=mask, other=0.0)
            else:
                vals = tl.load(src1_ptr + (src_row - half) * in1_stride + cols, mask=mask, other=0.0)
            tl.store(out_ptr + row * out_stride + cols, vals, mask=mask)
            row += step
    else:
        while row < limit:
            src_row = tl.load(idx_ptr + row).to(tl.int64)
            o_base = out_ptr + row * out_stride
            if src_row < half:
                s_base = src0_ptr + src_row * in0_stride
                for start in range(0, HIDDEN, BLOCK_H):
                    cols = start + tl.arange(0, BLOCK_H)
                    mask = cols < HIDDEN
                    vals = tl.load(s_base + cols, mask=mask, other=0.0)
                    tl.store(o_base + cols, vals, mask=mask)
            else:
                s_base = src1_ptr + (src_row - half) * in1_stride
                for start in range(0, HIDDEN, BLOCK_H):
                    cols = start + tl.arange(0, BLOCK_H)
                    mask = cols < HIDDEN
                    vals = tl.load(s_base + cols, mask=mask, other=0.0)
                    tl.store(o_base + cols, vals, mask=mask)
            row += step


@triton.jit(do_not_specialize=["n_cap", "in_stride", "out_stride", "grid_r"])
def _gather_rows_bounded_2d_cs_kernel(
    src_ptr,
    idx_ptr,
    n_valid_ptr,
    out_ptr,
    n_cap,
    in_stride,
    out_stride,
    grid_r,
    BLOCK_H: tl.constexpr,
):
    """2D-tiled exact-width L2-streaming gather (no masked lanes when ``HIDDEN % 256 == 0``)."""
    pid_r = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    step = grid_r.to(tl.int64)
    limit = tl.minimum(tl.load(n_valid_ptr).to(tl.int64), n_cap.to(tl.int64))
    in_stride = tl.multiple_of(in_stride, 8)
    out_stride = tl.multiple_of(out_stride, 8)
    cols = pid_c * BLOCK_H + tl.arange(0, BLOCK_H)
    row = pid_r
    while row < limit:
        src_row = tl.load(idx_ptr + row).to(tl.int64)
        vals = tl.load(src_ptr + src_row * in_stride + cols, cache_modifier=".ca")
        tl.store(out_ptr + row * out_stride + cols, vals, cache_modifier=".cs")
        row += step


@triton.jit(do_not_specialize=["n_cap", "n_half", "in0_stride", "in1_stride", "out_stride", "grid_r"])
def _gather_rows_bounded_split_2d_cs_kernel(
    src0_ptr,
    src1_ptr,
    idx_ptr,
    n_valid_ptr,
    out_ptr,
    n_cap,
    n_half,
    in0_stride,
    in1_stride,
    out_stride,
    grid_r,
    BLOCK_H: tl.constexpr,
):
    """2D-tiled exact-width L2-streaming split gather from ``(src0, src1)`` halves."""
    pid_r = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    step = grid_r.to(tl.int64)
    limit = tl.minimum(tl.load(n_valid_ptr).to(tl.int64), n_cap.to(tl.int64))
    half = n_half.to(tl.int64)
    in0_stride = tl.multiple_of(in0_stride, 8)
    in1_stride = tl.multiple_of(in1_stride, 8)
    out_stride = tl.multiple_of(out_stride, 8)
    cols = pid_c * BLOCK_H + tl.arange(0, BLOCK_H)
    row = pid_r
    while row < limit:
        src_row = tl.load(idx_ptr + row).to(tl.int64)
        if src_row < half:
            vals = tl.load(src0_ptr + src_row * in0_stride + cols, cache_modifier=".ca")
        else:
            vals = tl.load(src1_ptr + (src_row - half) * in1_stride + cols, cache_modifier=".ca")
        tl.store(out_ptr + row * out_stride + cols, vals, cache_modifier=".cs")
        row += step


def gather_rows_bounded(src: torch.Tensor, idx: torch.Tensor, n_valid_ptr: torch.Tensor) -> torch.Tensor:
    n_cap = idx.shape[0]
    hidden = src.shape[1]
    out = torch.empty((n_cap, hidden), device=src.device, dtype=src.dtype)
    if n_cap == 0:
        return out
    if not src.is_cuda:
        n_v = int(n_valid_ptr.item())
        if n_v > 0:
            out[:n_v].copy_(src.index_select(0, idx[:n_v]))
        return out
    src_c = src if src.stride(-1) == 1 else src.contiguous()
    aligned = (src_c.stride(0) % 8 == 0) and (out.stride(0) % 8 == 0)
    if (
        aligned
        and hidden == 2816
        and src_c.dtype == torch.bfloat16
        and (src_c.data_ptr() & 15) == 0
        and (out.data_ptr() & 15) == 0
        and idx.dtype in (torch.int32, torch.int64)
        and n_valid_ptr.dtype in (torch.int32, torch.int64)
        and env_flag("HALO_CUDA_MOE_GATHER", True)
    ):
        cuda_ext = get_gemma4_cuda_ext()
        if cuda_ext is not None and hasattr(cuda_ext, "gather_rows_bounded_2816_cuda"):
            idx_c = idx if idx.is_contiguous() else idx.contiguous()
            cuda_ext.gather_rows_bounded_2816_cuda(src_c, idx_c, n_valid_ptr, out)
            return out
    if aligned and hidden >= 1024 and hidden % 256 == 0:
        if n_cap > 32768:
            grid_r, num_warps = min(n_cap, 1056), 2
        else:
            grid_r, num_warps = min(n_cap, 528), 4
        _gather_rows_bounded_2d_cs_kernel[(grid_r, hidden // 256)](
            src_c,
            idx,
            n_valid_ptr,
            out,
            n_cap,
            src_c.stride(0),
            out.stride(0),
            grid_r,
            BLOCK_H=256,
            num_warps=num_warps,
        )
        return out
    block_h = min(4096, max(128, triton.next_power_of_2(hidden)))
    num_warps = 8 if block_h >= 2048 else 4
    grid_size = min(n_cap, 528)
    _gather_rows_bounded_kernel[(grid_size,)](
        src_c,
        idx,
        n_valid_ptr,
        out,
        n_cap,
        src_c.stride(0),
        out.stride(0),
        grid_size,
        HIDDEN=hidden,
        BLOCK_H=block_h,
        ALIGNED=aligned,
        num_warps=num_warps,
    )
    return out


def gather_rows_bounded_split(
    src0: torch.Tensor,
    src1: torch.Tensor,
    idx: torch.Tensor,
    n_valid_ptr: torch.Tensor,
) -> torch.Tensor:
    """Gather rows ``idx[:*n_valid_ptr]`` directly from split ``(src0, src1)`` halves of ``[2*n_half, H]``."""
    n_cap = idx.shape[0]
    n_half = src0.shape[0]
    hidden = src0.shape[1]
    out = torch.empty((n_cap, hidden), device=src0.device, dtype=src0.dtype)
    if n_cap == 0:
        return out
    if not src0.is_cuda:
        n_v = min(int(n_valid_ptr.item()), n_cap)
        if n_v > 0:
            full = torch.cat((src0, src1), dim=0)
            out[:n_v].copy_(full.index_select(0, idx[:n_v]))
        return out
    src0_c = src0 if src0.stride(-1) == 1 else src0.contiguous()
    src1_c = src1 if src1.stride(-1) == 1 else src1.contiguous()
    aligned = (src0_c.stride(0) % 8 == 0) and (src1_c.stride(0) % 8 == 0) and (out.stride(0) % 8 == 0)
    if (
        aligned
        and hidden == 2816
        and src0_c.dtype == torch.bfloat16
        and src1_c.dtype == torch.bfloat16
        and (src0_c.data_ptr() & 15) == 0
        and (src1_c.data_ptr() & 15) == 0
        and (out.data_ptr() & 15) == 0
        and idx.dtype in (torch.int32, torch.int64)
        and n_valid_ptr.dtype in (torch.int32, torch.int64)
        and env_flag("HALO_CUDA_MOE_GATHER", True)
    ):
        cuda_ext = get_gemma4_cuda_ext()
        if cuda_ext is not None and hasattr(cuda_ext, "gather_rows_bounded_split_2816_cuda"):
            idx_c = idx if idx.is_contiguous() else idx.contiguous()
            cuda_ext.gather_rows_bounded_split_2816_cuda(src0_c, src1_c, idx_c, n_valid_ptr, out)
            return out
    if aligned and hidden >= 1024 and hidden % 256 == 0:
        if n_cap > 32768:
            grid_r, num_warps = min(n_cap, 1056), 2
        else:
            grid_r, num_warps = min(n_cap, 528), 4
        _gather_rows_bounded_split_2d_cs_kernel[(grid_r, hidden // 256)](
            src0_c,
            src1_c,
            idx,
            n_valid_ptr,
            out,
            n_cap,
            n_half,
            src0_c.stride(0),
            src1_c.stride(0),
            out.stride(0),
            grid_r,
            BLOCK_H=256,
            num_warps=num_warps,
        )
        return out
    block_h = min(4096, max(128, triton.next_power_of_2(hidden)))
    num_warps = 8 if block_h >= 2048 else 4
    grid_size = min(n_cap, 528)
    _gather_rows_bounded_split_kernel[(grid_size,)](
        src0_c,
        src1_c,
        idx,
        n_valid_ptr,
        out,
        n_cap,
        n_half,
        src0_c.stride(0),
        src1_c.stride(0),
        out.stride(0),
        grid_size,
        HIDDEN=hidden,
        BLOCK_H=block_h,
        ALIGNED=aligned,
        num_warps=num_warps,
    )
    return out


_COMPACT_CAP_THRESHOLD = 196608


class FusedGroupedMoEStaticCapFunction(torch.autograd.Function):
    """Zero-sync static-capacity SonicMoE block computing ``grad_tokens`` before ``dW`` for DualPipe overlap."""

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        offs: torch.Tensor,
        combine: GluCombine,
        inv_grad_divisor: float,
        after_dx_cb: Callable[[torch.Tensor, torch.Tensor | None], None] | None = None,
    ) -> torch.Tensor:
        offs_i32 = offs if offs.dtype == torch.int32 else offs.to(torch.int32)
        cu_seqlens = F.pad(offs_i32, (1, 0)) if offs_i32.is_cuda else offs_i32
        n_valid_ptr = offs_i32[-1:]
        sorted_weights = sorted_weights.contiguous()
        sorted_token_idx = sorted_token_idx.contiguous()
        n_orig_cap = sorted_token_idx.shape[0]
        width = down_proj.shape[1]
        compact = (
            n_orig_cap >= _COMPACT_CAP_THRESHOLD
            and tokens.is_cuda
            and not torch.cuda.is_current_stream_capturing()
        )
        if compact:
            n_rows_buf = int(n_valid_ptr.item())
            sorted_token_idx = sorted_token_idx[:n_rows_buf].contiguous()
            sorted_weights_buf = sorted_weights[:n_rows_buf].contiguous()
        else:
            n_rows_buf = n_orig_cap
            sorted_weights_buf = sorted_weights

        interleaved = bool(getattr(gate_up_proj, "_halo_gate_up_interleaved", False))
        use_sonic = False

        if n_rows_buf == 0:
            gate_up = tokens.new_empty((0, 2 * width))
            out = torch.zeros((tokens.shape[0], tokens.shape[1]), device=tokens.device, dtype=tokens.dtype)
        else:
            sorted_tokens = (
                tokens.index_select(0, sorted_token_idx)
                if compact
                else gather_rows_bounded(tokens, sorted_token_idx, n_valid_ptr)
            )
            expected_valid = n_rows_buf if compact else (n_rows_buf // 2)
            use_sonic = (
                interleaved
                and combine.activation == 1
                and can_use_quack_sonic_gated(sorted_tokens, gate_up_proj)
                and down_proj.is_cuda
                and down_proj.dtype == torch.bfloat16
                and width % 16 == 0
                and down_proj.shape[2] % 16 == 0
            )
            if use_sonic:
                gate_up_out, act_out = quack_grouped_mm_gated(
                    sorted_tokens,
                    gate_up_proj,
                    offs_i32,
                    cu_seqlens=cu_seqlens,
                    store_preact=any(ctx.needs_input_grad[:4]),
                    expected_tokens=expected_valid,
                )
                gate_up = gate_up_out if gate_up_out is not None else tokens.new_empty(0)
                del sorted_tokens
            else:
                gate_up = quack_grouped_mm(
                    sorted_tokens, gate_up_proj, offs_i32, cu_seqlens=cu_seqlens, expected_tokens=expected_valid
                )
                del sorted_tokens
                act_out = torch.empty((n_rows_buf, width), device=gate_up.device, dtype=gate_up.dtype)
                if gate_up.is_cuda:
                    gu_in = (
                        torch.cat((gate_up[..., ::2], gate_up[..., 1::2]), dim=-1).contiguous()
                        if interleaved
                        else gate_up
                    )
                    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
                    grid = (triton.cdiv(n_rows_buf, rows), triton.cdiv(width, block_m))
                    glu_fwd_bounded_kernel[grid](
                        gu_in,
                        n_valid_ptr,
                        act_out,
                        n_rows_buf,
                        width,
                        gu_in.stride(0),
                        **glu_kernel_args(combine),
                        BLOCK_M=block_m,
                        ROWS=rows,
                    )
                else:
                    n_v = int(n_valid_ptr.item())
                    if n_v > 0:
                        if interleaved:
                            act_out[:n_v].copy_(
                                combine(gate_up[:n_v, ::2].contiguous(), gate_up[:n_v, 1::2].contiguous())
                            )
                        else:
                            act_out[:n_v].copy_(combine(gate_up[:n_v, :width], gate_up[:n_v, width:]))
            expert_out = quack_grouped_mm(
                act_out, down_proj, offs_i32, cu_seqlens=cu_seqlens, expected_tokens=expected_valid
            )
            del act_out
            out = gather_reduce_rows(expert_out, inv_map, sorted_weights_buf)
            del expert_out

        ctx.save_for_backward(
            tokens, gate_up, gate_up_proj, down_proj, sorted_weights_buf, sorted_token_idx, inv_map, offs_i32, cu_seqlens
        )
        ctx.combine = combine
        ctx.inv_grad_divisor = float(inv_grad_divisor)
        ctx.out_dtype = tokens.dtype
        ctx.after_dx_cb = after_dx_cb
        ctx.n_orig_cap = n_orig_cap
        ctx.compact = compact
        ctx.interleaved = interleaved
        ctx.use_sonic = use_sonic
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        tokens, gate_up, gate_up_proj, down_proj, sorted_weights, sorted_token_idx, inv_map, offs, cu_seqlens = (
            ctx.saved_tensors
        )
        need_tokens, need_gu_w, need_down_w, need_w = ctx.needs_input_grad[:4]
        n_cap = sorted_token_idx.shape[0]
        n_orig_cap = ctx.n_orig_cap
        width = down_proj.shape[1]
        n_valid_ptr = offs[-1:]

        if n_cap == 0:
            grad_tokens = torch.zeros_like(tokens) if need_tokens else None
            grad_gu_w = torch.zeros_like(gate_up_proj) if need_gu_w else None
            grad_down_w = torch.zeros_like(down_proj) if need_down_w else None
            grad_w = (
                torch.zeros((n_orig_cap,), device=sorted_weights.device, dtype=sorted_weights.dtype)
                if need_w
                else None
            )
            return grad_tokens, grad_gu_w, grad_down_w, grad_w, None, None, None, None, None, None

        if any(s == 0 for s in grad_out.stride()) or grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        if grad_out.dtype != ctx.out_dtype:
            grad_out = grad_out.to(ctx.out_dtype)

        grad_out_sorted = (
            grad_out.index_select(0, sorted_token_idx)
            if ctx.compact
            else gather_rows_bounded(grad_out, sorted_token_idx, n_valid_ptr)
        )
        expected_valid = n_cap if ctx.compact else (n_cap // 2)
        if ctx.use_sonic and down_proj.is_cuda and not torch.are_deterministic_algorithms_enabled():
            d_gate_up, act_weighted, grad_weights_fp32 = quack_grouped_mm_dgated(
                grad_out_sorted,
                down_proj,
                gate_up,
                sorted_weights,
                offs,
                cu_seqlens=cu_seqlens,
                need_weight_grad=need_w,
                expected_tokens=expected_valid,
                n_valid_ptr=n_valid_ptr,
            )
            wgrad_dn_alpha = ctx.inv_grad_divisor
        else:
            d_act_raw = quack_grouped_mm(
                grad_out_sorted,
                down_proj.transpose(-2, -1),
                offs,
                cu_seqlens=cu_seqlens,
                expected_tokens=expected_valid,
            )
            gate_up_cat = (
                torch.cat((gate_up[..., ::2], gate_up[..., 1::2]), dim=-1).contiguous()
                if ctx.interleaved
                else gate_up
            )
            d_gate_up_cat = torch.empty_like(gate_up_cat)
            act_weighted = torch.empty((n_cap, width), device=gate_up.device, dtype=gate_up.dtype)
            grad_weights_fp32 = torch.empty(n_cap if need_w else 0, device=gate_up.device, dtype=torch.float32)
            glu_grid, block_m, num_warps, use_mufu = glu_bwd_bounded_launch_config(n_cap, width, gate_up.device)
            fused_glu_weighted_bwd_bounded_kernel[(glu_grid,)](
                gate_up_cat,
                d_act_raw,
                sorted_weights,
                n_valid_ptr,
                d_gate_up_cat,
                act_weighted,
                grad_weights_fp32,
                n_cap,
                width,
                gate_up_cat.stride(0),
                d_act_raw.stride(0),
                d_gate_up_cat.stride(0),
                act_weighted.stride(0),
                ctx.inv_grad_divisor,
                int(need_w),
                **glu_kernel_args(ctx.combine),
                BLOCK_M=block_m,
                USE_MUFU_TANH=use_mufu,
                num_warps=num_warps,
            )
            del d_act_raw
            if ctx.interleaved:
                d_gate_up = torch.empty_like(gate_up)
                d_gate_up[..., ::2] = d_gate_up_cat[:, :width]
                d_gate_up[..., 1::2] = d_gate_up_cat[:, width:]
                del gate_up_cat, d_gate_up_cat
            else:
                d_gate_up = d_gate_up_cat
            wgrad_dn_alpha = 1.0

        if need_tokens:
            grad_sorted_tokens = quack_grouped_mm(
                d_gate_up,
                gate_up_proj.transpose(-2, -1),
                offs,
                cu_seqlens=cu_seqlens,
                expected_tokens=expected_valid,
            )
            grad_tokens = gather_reduce_rows(grad_sorted_tokens, inv_map)
            del grad_sorted_tokens
        else:
            grad_tokens = None

        if need_w:
            assert grad_weights_fp32 is not None
            if n_cap == n_orig_cap:
                grad_w = grad_weights_fp32.to(sorted_weights.dtype)
            else:
                grad_w = torch.zeros((n_orig_cap,), device=sorted_weights.device, dtype=sorted_weights.dtype)
                grad_w[:n_cap].copy_(grad_weights_fp32.to(sorted_weights.dtype))
        else:
            grad_w = None
        if ctx.after_dx_cb is not None and grad_tokens is not None:
            ctx.after_dx_cb(grad_tokens, grad_w)

        wgrad_perm = compute_expert_desc_permute(cu_seqlens) if (need_down_w or need_gu_w) else None
        grad_down_w = (
            quack_grouped_mm(
                act_weighted,
                grad_out_sorted,
                offs,
                transpose_a=True,
                cu_seqlens=cu_seqlens,
                alpha=wgrad_dn_alpha,
                expected_tokens=expected_valid,
                batch_idx_permute=wgrad_perm,
            )
            if need_down_w
            else None
        )
        del act_weighted, grad_out_sorted

        if need_gu_w:
            sorted_tokens = (
                tokens.index_select(0, sorted_token_idx)
                if ctx.compact
                else gather_rows_bounded(tokens, sorted_token_idx, n_valid_ptr)
            )
            grad_gu_w = quack_grouped_mm(
                sorted_tokens,
                d_gate_up,
                offs,
                transpose_a=True,
                cu_seqlens=cu_seqlens,
                alpha=ctx.inv_grad_divisor,
                expected_tokens=expected_valid,
                batch_idx_permute=wgrad_perm,
            )
            del sorted_tokens
        else:
            grad_gu_w = None
        del d_gate_up

        return grad_tokens, grad_gu_w, grad_down_w, grad_w, None, None, None, None, None, None


def warm_fused_grouped_moe_kernels(
    width: int, combine: GluCombine, device: torch.device, dtype: torch.dtype, hidden: int = 0
) -> None:
    """Compile the fused GLU+weighted backward and bounded static-cap kernels ahead of the first EP dispatch."""
    if device.type != "cuda":
        return
    n_rows = 16
    gate_up = torch.zeros((n_rows, 2 * width), device=device, dtype=dtype)
    d_act_raw = torch.zeros((n_rows, width), device=device, dtype=dtype)
    weights = torch.ones(n_rows, device=device, dtype=torch.float32)
    d_gate_up = torch.empty_like(gate_up)
    act_weighted = torch.empty((n_rows, width), device=device, dtype=dtype)
    grad_weights = torch.empty(n_rows, device=device, dtype=torch.float32)
    n_valid = torch.tensor([n_rows], device=device, dtype=torch.int32)
    block_m, num_warps = _block_m_for_width(width)
    _fused_glu_weighted_bwd_kernel[(n_rows,)](
        gate_up,
        d_act_raw,
        weights,
        d_gate_up,
        act_weighted,
        grad_weights,
        n_rows,
        width,
        gate_up.stride(0),
        d_act_raw.stride(0),
        d_gate_up.stride(0),
        act_weighted.stride(0),
        1.0,
        1,
        **glu_kernel_args(combine),
        BLOCK_M=block_m,
        num_warps=num_warps,
    )
    glu_grid_w, glu_bm_w, glu_nw_w, glu_mufu_w = glu_bwd_bounded_launch_config(n_rows, width, device)
    fused_glu_weighted_bwd_bounded_kernel[(glu_grid_w,)](
        gate_up,
        d_act_raw,
        weights,
        n_valid,
        d_gate_up,
        act_weighted,
        grad_weights,
        n_rows,
        width,
        gate_up.stride(0),
        d_act_raw.stride(0),
        d_gate_up.stride(0),
        act_weighted.stride(0),
        1.0,
        1,
        **glu_kernel_args(combine),
        BLOCK_M=glu_bm_w,
        USE_MUFU_TANH=glu_mufu_w,
        num_warps=glu_nw_w,
    )
    glu_bm, glu_rows = (1024, 4) if width <= 1024 else (512, 8)
    glu_fwd_bounded_kernel[(triton.cdiv(n_rows, glu_rows), triton.cdiv(width, glu_bm))](
        gate_up,
        n_valid,
        act_weighted,
        n_rows,
        width,
        gate_up.stride(0),
        **glu_kernel_args(combine),
        BLOCK_M=glu_bm,
        ROWS=glu_rows,
    )
    if hidden > 0:
        src = torch.zeros((n_rows, hidden), device=device, dtype=dtype)
        idx = torch.zeros(n_rows, device=device, dtype=torch.long)
        gather_rows_bounded(src, idx, n_valid)
        gather_rows_bounded_split(src, src, idx, n_valid)
