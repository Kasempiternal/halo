"""SonicMoE-style activation-minimal grouped-GEMM MoE block: eliminates saving ``sorted_tokens``, ``act_out``, and
``expert_out`` across forward->backward, recomputes ``act_out`` once in a fused kernel that emits weighted
activations, token/GLU grads, and deterministic fp32 router-weight grads, and optionally folds DP grad scaling."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.fused_glu import (
    _GELU_SQRT_2_OVER_PI,
    _GELU_TANH_COEFF,
    GluCombine,
    _clamped_glu_terms,
    _gelu_tanh_terms,
    _glu_forward,
    _kernel_args,
)
from halo.kernels.moe_permute import gather_reduce_rows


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
            activated, tanh_inner = _gelu_tanh_terms(gate)
            act_out = activated * up
            inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
            activation_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
            dgate = dout * up * activation_grad
            dup = dout * activated
        else:
            activated, up_g, gate_a, s, glu = _clamped_glu_terms(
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
        sorted_weights = sorted_weights.contiguous()
        sorted_token_idx = sorted_token_idx.contiguous()
        n_sorted = sorted_token_idx.shape[0]
        width = down_proj.shape[1]

        if n_sorted == 0:
            gate_up = tokens.new_empty((0, 2 * width))
            out = torch.zeros((tokens.shape[0], tokens.shape[1]), device=tokens.device, dtype=tokens.dtype)
        else:
            sorted_tokens = tokens.index_select(0, sorted_token_idx)
            gate_up = F.grouped_mm(sorted_tokens, gate_up_proj, offs=offs_i32)
            del sorted_tokens
            act_out = _glu_forward(gate_up[:, :width], gate_up[:, width:], combine)
            expert_out = F.grouped_mm(act_out, down_proj, offs=offs_i32)
            del act_out
            out = gather_reduce_rows(expert_out, inv_map, sorted_weights)
            del expert_out

        ctx.save_for_backward(
            tokens, gate_up, gate_up_proj, down_proj, sorted_weights, sorted_token_idx, inv_map, offs_i32
        )
        ctx.combine = combine
        ctx.inv_grad_divisor = float(inv_grad_divisor)
        ctx.out_dtype = tokens.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        tokens, gate_up, gate_up_proj, down_proj, sorted_weights, sorted_token_idx, inv_map, offs = ctx.saved_tensors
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
        d_act_raw = F.grouped_mm(grad_out_sorted, down_proj.transpose(-2, -1), offs=offs)

        d_gate_up = torch.empty_like(gate_up)
        act_weighted = torch.empty((n_sorted, width), device=gate_up.device, dtype=gate_up.dtype)
        grad_weights_fp32 = torch.empty(
            n_sorted if need_w else 0, device=gate_up.device, dtype=torch.float32
        )
        block_m, num_warps = _block_m_for_width(width)
        _fused_glu_weighted_bwd_kernel[(n_sorted,)](
            gate_up,
            d_act_raw,
            sorted_weights,
            d_gate_up,
            act_weighted,
            grad_weights_fp32,
            n_sorted,
            width,
            gate_up.stride(0),
            d_act_raw.stride(0),
            d_gate_up.stride(0),
            act_weighted.stride(0),
            ctx.inv_grad_divisor,
            int(need_w),
            **_kernel_args(ctx.combine),
            BLOCK_M=block_m,
            num_warps=num_warps,
        )
        del d_act_raw

        grad_down_w = (
            F.grouped_mm(act_weighted.transpose(-2, -1), grad_out_sorted, offs=offs) if need_down_w else None
        )
        del act_weighted, grad_out_sorted

        if need_tokens:
            grad_sorted_tokens = F.grouped_mm(d_gate_up, gate_up_proj.transpose(-2, -1), offs=offs)
            grad_tokens = gather_reduce_rows(grad_sorted_tokens, inv_map)
            del grad_sorted_tokens
        else:
            grad_tokens = None

        if need_gu_w:
            if ctx.inv_grad_divisor != 1.0:
                d_gate_up.mul_(ctx.inv_grad_divisor)
            sorted_tokens = tokens.index_select(0, sorted_token_idx)
            grad_gu_w = F.grouped_mm(sorted_tokens.transpose(-2, -1), d_gate_up, offs=offs)
            del sorted_tokens
        else:
            grad_gu_w = None
        del d_gate_up

        grad_w = grad_weights_fp32.to(sorted_weights.dtype) if need_w else None
        return grad_tokens, grad_gu_w, grad_down_w, grad_w, None, None, None, None, None


def warm_fused_grouped_moe_kernels(width: int, combine: GluCombine, device: torch.device, dtype: torch.dtype) -> None:
    """Compile the fused GLU+weighted backward kernel for ``width`` ahead of the first EP dispatch."""
    if device.type != "cuda":
        return
    n_rows = 16
    gate_up = torch.zeros((n_rows, 2 * width), device=device, dtype=dtype)
    d_act_raw = torch.zeros((n_rows, width), device=device, dtype=dtype)
    weights = torch.ones(n_rows, device=device, dtype=torch.float32)
    d_gate_up = torch.empty_like(gate_up)
    act_weighted = torch.empty((n_rows, width), device=device, dtype=dtype)
    grad_weights = torch.empty(n_rows, device=device, dtype=torch.float32)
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
        **_kernel_args(combine),
        BLOCK_M=block_m,
        num_warps=num_warps,
    )
