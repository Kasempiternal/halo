"""DualPipe 4-collective overlap for Gemma-4's parallel Dense MLP + EP=2 MoE block.

Hides dispatch/combine forward and backward collectives behind local Dense MLP GEMMs and MoE dW."""

from __future__ import annotations

import contextlib
import threading

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.distributed.expert_parallel.deepep.ep2_allgather import EP2SymmP2PBackend, EP2ZeroSyncBackend
from halo.env import env_flag
from halo.hardware import is_hopper_gpu
from halo.kernels.fused_glu import (
    GELU_SQRT_2_OVER_PI,
    GELU_TANH_COEFF,
    GluCombine,
    gelu_tanh_terms,
    glu_kernel_args,
)
from halo.kernels.grad_norm import register_precomputed_l2_norm_sq
from halo.kernels.moe_fused_grouped import (
    fused_glu_weighted_bwd_bounded_kernel,
    gather_rows_bounded,
    gather_rows_bounded_split,
    glu_bwd_bounded_launch_config,
    glu_fwd_bounded_kernel,
)
from halo.kernels.moe_permute import gather_reduce_rows
from halo.kernels.moe_quack_grouped import (
    can_use_quack_sonic_gated,
    compute_expert_desc_permute,
    quack_dense_linear_zero_memset,
    quack_dense_matmul_nn,
    quack_dense_wgrad_tn,
    quack_grouped_mm,
    quack_grouped_mm_dgated,
    quack_grouped_mm_gated,
    quack_grouped_mm_with_l2_sq,
)
from halo.kernels.moe_route_sort import sort_routing_static_cap_raw
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass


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


@triton.jit(do_not_specialize=["n_rows", "width", "stride_g", "stride_u", "stride_do"])
def _gelu_tanh_mul_bwd_recompute_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    act_out_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_g,
    stride_u,
    stride_do,
    BLOCK_M: tl.constexpr,
    USE_MUFU_TANH: tl.constexpr = False,
    WIDTH_DIV8: tl.constexpr = False,
):
    """Single-pass recompute of ``act = gelu_tanh(gate) * up`` plus ``(dgate, dup)`` for the Dense MLP branch."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    if WIDTH_DIV8:
        width = tl.multiple_of(width, 8)
        stride_g = tl.multiple_of(stride_g, 8)
        stride_u = tl.multiple_of(stride_u, 8)
        stride_do = tl.multiple_of(stride_do, 8)
    col0 = tl.program_id(1) * BLOCK_M
    cols = tl.max_contiguous(tl.multiple_of(col0 + tl.arange(0, BLOCK_M), 8), BLOCK_M)
    mask = cols < width
    g = tl.load(gate_ptr + row * stride_g + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    u = tl.load(up_ptr + row * stride_u + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    do = tl.load(dout_ptr + row * stride_do + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    if USE_MUFU_TANH:
        g2 = g * g
        tanh_inner = _mufu_tanh_f32(GELU_SQRT_2_OVER_PI * (g + GELU_TANH_COEFF * g * g2))
        activated = 0.5 * g * (1.0 + tanh_inner)
    else:
        activated, tanh_inner = gelu_tanh_terms(g)
    act = activated * u
    inner_grad = GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_TANH_COEFF * (g * g))
    act_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * g * (1.0 - tanh_inner * tanh_inner) * inner_grad
    dg = do * u * act_grad
    du = do * activated

    out_row = row * width + cols
    tl.store(act_out_ptr + out_row, act, mask=mask)
    tl.store(dgate_ptr + out_row, dg, mask=mask)
    tl.store(dup_ptr + out_row, du, mask=mask)


@triton.jit(do_not_specialize=["n_elem"])
def _gelu_tanh_mul_fwd_1d_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_elem,
    BLOCK_N: tl.constexpr,
):
    """Zero-flip 1D contiguous ``gelu_tanh(gate) * up`` eliminating 2D tail-masked CTAs."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs = tl.max_contiguous(tl.multiple_of(offs, 8), BLOCK_N)
    mask = offs < n_elem
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    activated, _ = gelu_tanh_terms(g)
    tl.store(out_ptr + offs, (activated * u).to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["n_elem"])
def _gelu_tanh_mul_bwd_recompute_1d_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    act_out_ptr,
    dgate_ptr,
    dup_ptr,
    n_elem,
    BLOCK_N: tl.constexpr,
):
    """Zero-flip 1D contiguous recompute of ``act`` and ``(dgate, dup)`` for contiguous Dense MLP tensors."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs = tl.max_contiguous(tl.multiple_of(offs, 8), BLOCK_N)
    mask = offs < n_elem
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    do = tl.load(dout_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    activated, tanh_inner = gelu_tanh_terms(g)
    act = activated * u
    inner_grad = GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_TANH_COEFF * (g * g))
    act_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * g * (1.0 - tanh_inner * tanh_inner) * inner_grad
    tl.store(act_out_ptr + offs, act.to(tl.bfloat16), mask=mask)
    tl.store(dgate_ptr + offs, (do * u * act_grad).to(tl.bfloat16), mask=mask)
    tl.store(dup_ptr + offs, (do * activated).to(tl.bfloat16), mask=mask)


def _gelu_tanh_mul_fwd(gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
    """Bit-exact (0-flip) 1D contiguous ``gelu_tanh(gate) * up`` for ``M > 2560`` on CUDA bf16 with 2D fallback."""
    if (
        gate.is_cuda
        and up.is_cuda
        and gate.dtype == torch.bfloat16
        and up.dtype == torch.bfloat16
        and gate.ndim == 2
        and gate.shape[0] > 2560
        and gate.is_contiguous()
        and up.is_contiguous()
        and combine.activation == 1
        and gate.numel() > 0
        and gate.numel() % 8 == 0
    ):
        n_elem = gate.numel()
        out = torch.empty_like(gate)
        block_n = 512
        _gelu_tanh_mul_fwd_1d_kernel[(triton.cdiv(n_elem, block_n),)](
            gate, up, out, n_elem, BLOCK_N=block_n, num_warps=4
        )
        return out
    return combine(gate, up)


def _gelu_tanh_mul_bwd_recompute(
    gate: torch.Tensor, up: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recompute ``act = gelu_tanh(gate) * up`` and compute ``(dgate, dup)`` in one kernel on CUDA."""
    n_rows, width = gate.shape
    if gate.is_cuda:
        g_c = gate if gate.stride(-1) == 1 else gate.contiguous()
        u_c = up if up.stride(-1) == 1 else up.contiguous()
        do_c = dout if dout.stride(-1) == 1 else dout.contiguous()
        act = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
        dgate = torch.empty_like(act)
        dup = torch.empty_like(act)
        n_elem = n_rows * width
        if (
            n_rows > 2560
            and gate.dtype == torch.bfloat16
            and g_c.is_contiguous()
            and u_c.is_contiguous()
            and do_c.is_contiguous()
            and n_elem > 0
            and n_elem % 8 == 0
        ):
            block_n = 256
            _gelu_tanh_mul_bwd_recompute_1d_kernel[(triton.cdiv(n_elem, block_n),)](
                g_c, u_c, do_c, act, dgate, dup, n_elem, BLOCK_N=block_n, num_warps=4
            )
            return act, dgate, dup
        block_m = 512
        grid = (n_rows, triton.cdiv(width, block_m))
        use_mufu = False
        width_div8 = width % 8 == 0 and g_c.stride(0) % 8 == 0 and u_c.stride(0) % 8 == 0 and do_c.stride(0) % 8 == 0
        _gelu_tanh_mul_bwd_recompute_kernel[grid](
            g_c,
            u_c,
            do_c,
            act,
            dgate,
            dup,
            n_rows,
            width,
            g_c.stride(0),
            u_c.stride(0),
            do_c.stride(0),
            BLOCK_M=block_m,
            USE_MUFU_TANH=use_mufu,
            WIDTH_DIV8=width_div8,
            num_warps=4,
        )
        return act, dgate, dup

    gf = gate.float()
    uf = up.float()
    dof = dout.float()
    c0 = float(GELU_SQRT_2_OVER_PI.value)
    c1 = float(GELU_TANH_COEFF.value)
    inner = c0 * (gf + c1 * gf * gf * gf)
    t = torch.tanh(inner)
    activated = 0.5 * gf * (1.0 + t)
    act = (activated * uf).to(gate.dtype)
    inner_grad = c0 * (1.0 + 3.0 * c1 * gf * gf)
    act_grad = 0.5 * (1.0 + t) + 0.5 * gf * (1.0 - t * t) * inner_grad
    dgate = (dof * uf * act_grad).to(gate.dtype)
    dup = (dof * activated).to(gate.dtype)
    return act, dgate, dup


def _grouped_mm_cpu_or_cuda(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    *,
    transpose_a: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    alpha: float = 1.0,
    expected_tokens: int | None = None,
    batch_idx_permute: torch.Tensor | None = None,
) -> torch.Tensor:
    """Hopper SM90 CuTe DSL / ``F.grouped_mm`` on CUDA; exact per-group matmul reference on CPU for unit testing."""
    if a.is_cuda:
        return quack_grouped_mm(
            a,
            b,
            offs,
            transpose_a=transpose_a,
            cu_seqlens=cu_seqlens,
            alpha=alpha,
            expected_tokens=expected_tokens,
            batch_idx_permute=batch_idx_permute,
        )
    n_groups = offs.shape[0]
    offs_list = [0, *offs.tolist()]
    if transpose_a:
        out = torch.zeros((n_groups, a.shape[1], b.shape[1]), device=a.device, dtype=a.dtype)
        for e in range(n_groups):
            s, t = offs_list[e], offs_list[e + 1]
            if t > s:
                out[e] = a[s:t].transpose(0, 1) @ b[s:t]
        if alpha != 1.0:
            out.mul_(alpha)
        return out
    out = torch.zeros((a.shape[0], b.shape[2]), device=a.device, dtype=a.dtype)
    for e in range(n_groups):
        s, t = offs_list[e], offs_list[e + 1]
        if t > s:
            out[s:t] = a[s:t] @ b[e]
    if alpha != 1.0:
        out.mul_(alpha)
    return out


_COMPACT_CAP_THRESHOLD = 196608
_SPLIT_COMBINE_TLS = threading.local()


@contextlib.contextmanager
def dualpipe_split_combine_context(enabled: bool = True):
    """Allow ``Gemma4DualPipeFFNFunction`` to return ``(mlp_out, moe_local, moe_peer)`` for fused post-FFN add."""
    prev = getattr(_SPLIT_COMBINE_TLS, "enabled", False)
    _SPLIT_COMBINE_TLS.enabled = bool(enabled)
    try:
        yield
    finally:
        _SPLIT_COMBINE_TLS.enabled = prev


class Gemma4DualPipeFFNFunction(torch.autograd.Function):
    """Fused DualPipe forward+backward overlapping Dense MLP and MoE dW with all 4 EP=2 collectives."""

    @staticmethod
    def forward(
        ctx,
        dense_in: torch.Tensor,
        moe_in: torch.Tensor,
        top_k_weights: torch.Tensor,
        mlp_gate_w: torch.Tensor,
        mlp_up_w: torch.Tensor,
        mlp_down_w: torch.Tensor,
        exp_gate_up_w: torch.Tensor,
        exp_down_w: torch.Tensor,
        top_k_index: torch.Tensor,
        backend: EP2ZeroSyncBackend | EP2SymmP2PBackend,
        experts_per_rank: int,
        combine: GluCombine,
        inv_grad_divisor: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out_dtype = moe_in.dtype
        # On M >= 1024 both dense_gate and dense_up have zero cuBLAS Stream-K memsets (cuBLAS on M <= 2560,
        # direct zero-memset SM90 CuTe GEMM on M > 2560), so dispatch starts immediately and overlaps the full
        # dense_gate + dense_up window. On M <= 2048 deferring dense_act hides GLU behind combine_forward_async.
        defer_dense_act = False
        if (
            dense_in.is_cuda
            and dense_in.shape[0] >= 1024
            and is_hopper_gpu()
            and env_flag("HALO_QUACK_GROUPED_MM", True)
        ):
            disp = backend.dispatch_forward_async(moe_in, top_k_index.long(), top_k_weights.float())
            dense_gate = quack_dense_linear_zero_memset(dense_in, mlp_gate_w)
            dense_up = quack_dense_linear_zero_memset(dense_in, mlp_up_w)
            defer_dense_act = dense_in.shape[0] <= 2048
        else:
            dense_gate = F.linear(dense_in, mlp_gate_w)
            disp = backend.dispatch_forward_async(moe_in, top_k_index.long(), top_k_weights.float())
            dense_up = quack_dense_linear_zero_memset(dense_in, mlp_up_w)
        dense_act = None if defer_dense_act else _gelu_tanh_mul_fwd(dense_gate, dense_up, combine)

        est_n_cap = 2 * moe_in.shape[0] * top_k_index.shape[1]
        use_split_dispatch = (
            hasattr(disp, "wait_split")
            and moe_in.is_cuda
            and est_n_cap > 0
            and est_n_cap <= 98304
            and env_flag("HALO_SAVE_SORTED_TOKENS", True)
        )
        if use_split_dispatch:
            recv_x0, recv_x1, local_idx, recv_w, ep_handle = disp.wait_split()
            recv_x = dense_in.new_empty(0)
            recv_x_shape = (2 * recv_x0.shape[0], recv_x0.shape[1])
        else:
            recv_x, local_idx, recv_w, ep_handle, _ = disp.wait() if hasattr(disp, "wait") else disp
            recv_x0 = recv_x1 = None
            recv_x_shape = recv_x.shape

        sorted_token_idx, sorted_weights, _sorted_exp, offs, inv_map, dest = sort_routing_static_cap_raw(
            local_idx, recv_w, experts_per_rank, need_expert_ids=False
        )
        offs_i32 = offs if offs.dtype == torch.int32 else offs.to(torch.int32)
        cu_seqlens = F.pad(offs_i32, (1, 0)) if offs_i32.is_cuda else offs_i32
        n_valid_ptr = offs_i32[-1:]
        n_cap = sorted_token_idx.shape[0]
        width = exp_down_w.shape[1]
        compact = (
            not use_split_dispatch
            and n_cap >= _COMPACT_CAP_THRESHOLD
            and recv_x.is_cuda
            and not torch.cuda.is_current_stream_capturing()
        )
        if compact:
            n_rows_buf = int(n_valid_ptr.item())
            sorted_token_idx = sorted_token_idx[:n_rows_buf].contiguous()
            sorted_weights_f32 = sorted_weights[:n_rows_buf].float().contiguous()
            sorted_weights_dtype = sorted_weights_f32.to(out_dtype).contiguous()
        else:
            n_rows_buf = n_cap
            sorted_weights_f32 = sorted_weights if (sorted_weights.dtype == torch.float32 and sorted_weights.is_contiguous()) else sorted_weights.float().contiguous()
            sorted_weights_dtype = sorted_weights_f32.to(out_dtype).contiguous()

        save_sorted = (
            use_split_dispatch
            or (
                (not compact)
                and n_rows_buf > 0
                and n_rows_buf <= 98304
                and recv_x.is_cuda
                and env_flag("HALO_SAVE_SORTED_TOKENS", True)
            )
        )
        saved_sorted_tokens = dense_in.new_empty(0)
        interleaved = bool(getattr(exp_gate_up_w, "_halo_gate_up_interleaved", False))
        use_sonic = False
        if n_rows_buf == 0:
            gate_up = dense_in.new_empty((0, 2 * width))
            moe_local_out = torch.zeros(recv_x_shape, device=dense_in.device, dtype=out_dtype)
        else:
            if use_split_dispatch:
                sorted_tokens = gather_rows_bounded_split(recv_x0, recv_x1, sorted_token_idx, n_valid_ptr)
                del recv_x0, recv_x1
            else:
                sorted_tokens = (
                    recv_x.index_select(0, sorted_token_idx)
                    if compact
                    else gather_rows_bounded(recv_x, sorted_token_idx, n_valid_ptr)
                )
            expected_valid = n_rows_buf if compact else (n_rows_buf // 2)
            use_sonic = (
                interleaved
                and combine.activation == 1
                and can_use_quack_sonic_gated(sorted_tokens, exp_gate_up_w)
                and exp_down_w.is_cuda
                and exp_down_w.dtype == torch.bfloat16
                and width % 16 == 0
                and exp_down_w.shape[2] % 16 == 0
            )
            if use_sonic:
                store_preact = (not compact) and any(ctx.needs_input_grad[i] for i in (1, 2, 6, 7))
                gate_up_out, act_out = quack_grouped_mm_gated(
                    sorted_tokens,
                    exp_gate_up_w,
                    offs_i32,
                    cu_seqlens=cu_seqlens,
                    store_preact=store_preact,
                    expected_tokens=expected_valid,
                )
                gate_up = gate_up_out if gate_up_out is not None else dense_in.new_empty(0)
                if save_sorted:
                    saved_sorted_tokens = sorted_tokens
                del sorted_tokens
            else:
                gate_up = _grouped_mm_cpu_or_cuda(
                    sorted_tokens,
                    exp_gate_up_w,
                    offs_i32,
                    cu_seqlens=cu_seqlens,
                    expected_tokens=expected_valid,
                )
                if save_sorted:
                    saved_sorted_tokens = sorted_tokens
                del sorted_tokens
                act_out = torch.empty((n_rows_buf, width), device=gate_up.device, dtype=gate_up.dtype)
                if gate_up.is_cuda:
                    gu_in = (
                        torch.cat((gate_up[..., ::2], gate_up[..., 1::2]), dim=-1).contiguous()
                        if interleaved
                        else gate_up
                    )
                    block_m = 1024 if width <= 1024 else 512
                    rows_per_cta = 4
                    glu_fwd_bounded_kernel[(triton.cdiv(n_rows_buf, rows_per_cta), triton.cdiv(width, block_m))](
                        gu_in,
                        n_valid_ptr,
                        act_out,
                        n_rows_buf,
                        width,
                        gu_in.stride(0),
                        **glu_kernel_args(combine),
                        BLOCK_M=block_m,
                        ROWS=rows_per_cta,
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
            expert_out = _grouped_mm_cpu_or_cuda(
                act_out,
                exp_down_w,
                offs_i32,
                cu_seqlens=cu_seqlens,
                expected_tokens=expected_valid,
            )
            del act_out
            moe_local_out = gather_reduce_rows(expert_out, inv_map, sorted_weights_dtype)
            del expert_out

        comb = backend.combine_forward_async(moe_local_out, ep_handle)
        if dense_act is None:
            dense_act = _gelu_tanh_mul_fwd(dense_gate, dense_up, combine)
        mlp_out = quack_dense_linear_zero_memset(dense_act, mlp_down_w)
        del dense_act
        use_split_combine = bool(getattr(_SPLIT_COMBINE_TLS, "enabled", False)) and hasattr(comb, "wait_split")
        if use_split_combine:
            moe_local, moe_peer = comb.wait_split()
        else:
            moe_out = comb.wait()

        ctx.save_for_backward(
            dense_in,
            dense_in.new_empty(0) if compact else dense_gate,
            dense_in.new_empty(0) if compact else dense_up,
            mlp_gate_w,
            mlp_up_w,
            mlp_down_w,
            dense_in.new_empty(0) if save_sorted else recv_x,
            saved_sorted_tokens,
            dense_in.new_empty(0) if compact else gate_up,
            exp_gate_up_w,
            exp_down_w,
            sorted_weights_f32 if use_sonic else sorted_weights_dtype,
            sorted_token_idx,
            inv_map,
            offs_i32,
            cu_seqlens,
            dest,
        )
        ctx.backend = backend
        ctx.ep_handle = ep_handle
        ctx.combine = combine
        ctx.inv_grad_divisor = float(inv_grad_divisor)
        ctx.out_dtype = out_dtype
        ctx.recv_x_shape = recv_x_shape
        ctx.recv_w_shape = recv_w.shape
        ctx.w_dtype = top_k_weights.dtype
        ctx.compact = compact
        ctx.save_sorted = save_sorted
        ctx.split_combine = use_split_combine
        ctx.interleaved = interleaved
        ctx.use_sonic = use_sonic
        if use_split_combine:
            return mlp_out, moe_local, moe_peer
        return mlp_out, moe_out

    @staticmethod
    def backward(
        ctx,
        grad_mlp_out: torch.Tensor,
        grad_moe_out: torch.Tensor,
        grad_moe_peer: torch.Tensor | None = None,
    ):
        (
            dense_in,
            dense_gate,
            dense_up,
            mlp_gate_w,
            mlp_up_w,
            mlp_down_w,
            recv_x,
            saved_sorted_tokens,
            gate_up,
            exp_gate_up_w,
            exp_down_w,
            sorted_weights,
            sorted_token_idx,
            inv_map,
            offs,
            cu_seqlens,
            dest,
        ) = ctx.saved_tensors
        need_dense_in, need_moe_in, need_w, need_mg, need_mu, need_md, need_egu, need_edn = ctx.needs_input_grad[:8]
        need_moe = need_moe_in or need_w or need_egu or need_edn
        backend = ctx.backend
        ep_handle = ctx.ep_handle
        n_cap = sorted_token_idx.shape[0]
        width = exp_down_w.shape[1]
        n_valid_ptr = offs[-1:]

        if need_moe:
            if grad_moe_out is None:
                grad_moe_out = grad_moe_peer
            if grad_moe_out.dtype != ctx.out_dtype:
                grad_moe_out = grad_moe_out.to(ctx.out_dtype)
        grad_mlp_c = grad_mlp_out if grad_mlp_out.dtype == dense_in.dtype else grad_mlp_out.to(dense_in.dtype)
        if ctx.compact:
            dense_gate = F.linear(dense_in, mlp_gate_w)
            dense_up = F.linear(dense_in, mlp_up_w)
        # On all non-compact M >= 1024, all 6 Dense MLP bwd GEMMs have zero memsets (cuBLAS NN + Quack TN on
        # M <= 2560, direct SM90 Quack on M > 2560), so combine_backward_async overlaps the full Dense MLP bwd window.
        early_cbwd = (
            need_moe
            and dense_in.is_cuda
            and not ctx.compact
            and dense_in.shape[0] >= 1024
            and is_hopper_gpu()
            and env_flag("HALO_QUACK_GROUPED_MM", True)
        )
        cbwd = backend.combine_backward_async(grad_moe_out.contiguous(), ep_handle) if early_cbwd else None
        d_dense_act = quack_dense_matmul_nn(grad_mlp_c, mlp_down_w)
        dense_act, d_dense_gate, d_dense_up = _gelu_tanh_mul_bwd_recompute(dense_gate, dense_up, d_dense_act)
        del d_dense_act
        if need_dense_in:
            if d_dense_gate.ndim == 2 and mlp_gate_w.ndim == 2:
                d_dense_in = quack_dense_matmul_nn(d_dense_gate, mlp_gate_w)
                quack_dense_matmul_nn(d_dense_up, mlp_up_w, out=d_dense_in, add_in_place=True)
            else:
                d_dense_in = torch.matmul(d_dense_gate, mlp_gate_w) + torch.matmul(d_dense_up, mlp_up_w)
        else:
            d_dense_in = None
        if need_moe and cbwd is None:
            cbwd = backend.combine_backward_async(grad_moe_out.contiguous(), ep_handle)
        d_mlp_down_w = quack_dense_wgrad_tn(grad_mlp_c, dense_act) if need_md else None
        del dense_act
        d_mlp_gate_w = quack_dense_wgrad_tn(d_dense_gate, dense_in) if need_mg else None
        del d_dense_gate
        d_mlp_up_w = quack_dense_wgrad_tn(d_dense_up, dense_in) if need_mu else None
        del d_dense_up

        if not need_moe:
            return (
                d_dense_in,
                None,
                None,
                d_mlp_gate_w,
                d_mlp_up_w,
                d_mlp_down_w,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        if n_cap == 0:
            cbwd.wait_split() if hasattr(cbwd, "wait_split") else cbwd.wait()
            d_moe_in = torch.zeros_like(dense_in) if need_moe_in else None
            d_top_k_w = (
                torch.zeros((dense_in.shape[0], ep_handle.topk), device=dense_in.device, dtype=ctx.w_dtype)
                if need_w
                else None
            )
            d_egu = torch.zeros_like(exp_gate_up_w) if need_egu else None
            d_edn = torch.zeros_like(exp_down_w) if need_edn else None
            return (
                d_dense_in,
                d_moe_in,
                d_top_k_w,
                d_mlp_gate_w,
                d_mlp_up_w,
                d_mlp_down_w,
                d_egu,
                d_edn,
                None,
                None,
                None,
                None,
                None,
            )

        if hasattr(cbwd, "wait_split"):
            grad_src0, grad_src1 = cbwd.wait_split()
            grad_out_sorted = gather_rows_bounded_split(grad_src0, grad_src1, sorted_token_idx, n_valid_ptr)
            del grad_src0, grad_src1
        else:
            grad_moe_full = cbwd.wait()
            grad_out_sorted = (
                grad_moe_full.index_select(0, sorted_token_idx)
                if ctx.compact
                else gather_rows_bounded(grad_moe_full, sorted_token_idx, n_valid_ptr)
            )
            del grad_moe_full
        expected_valid = n_cap if ctx.compact else (n_cap // 2)
        sorted_tokens_recomp = None
        if ctx.compact:
            sorted_tokens_recomp = recv_x.index_select(0, sorted_token_idx)
            gate_up = _grouped_mm_cpu_or_cuda(
                sorted_tokens_recomp,
                exp_gate_up_w,
                offs,
                cu_seqlens=cu_seqlens,
                expected_tokens=expected_valid,
            )

        if ctx.use_sonic and exp_down_w.is_cuda and not torch.are_deterministic_algorithms_enabled():
            d_gate_up, act_weighted, grad_recv_w_flat = quack_grouped_mm_dgated(
                grad_out_sorted,
                exp_down_w,
                gate_up,
                sorted_weights,
                offs,
                cu_seqlens=cu_seqlens,
                need_weight_grad=need_w,
                expected_tokens=expected_valid,
                n_valid_ptr=n_valid_ptr,
                dest_idx=dest,
            )
            if ctx.compact:
                del gate_up
            grad_recv_w = grad_recv_w_flat.view(ctx.recv_w_shape) if (need_w and grad_recv_w_flat is not None) else None
            wgrad_dn_alpha = ctx.inv_grad_divisor
        else:
            d_act_raw = _grouped_mm_cpu_or_cuda(
                grad_out_sorted,
                exp_down_w.transpose(-2, -1),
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
            grad_weights_fp32 = torch.empty(n_cap + 1 if need_w else 0, device=gate_up.device, dtype=torch.float32)

            if gate_up.is_cuda:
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
                    PAD_ZERO_TAIL=True,
                    num_warps=num_warps,
                )
            else:
                n_v = int(n_valid_ptr.item())
                d_gate_up_cat.zero_()
                act_weighted.zero_()
                if need_w:
                    grad_weights_fp32.zero_()
                if n_v > 0:
                    wf = sorted_weights[:n_v].float().unsqueeze(-1)
                    act_v, dg_v, du_v = _gelu_tanh_mul_bwd_recompute(
                        gate_up_cat[:n_v, :width],
                        gate_up_cat[:n_v, width:],
                        (d_act_raw[:n_v].float() * wf).to(gate_up.dtype),
                    )
                    act_weighted[:n_v] = (act_v.float() * (wf * ctx.inv_grad_divisor)).to(gate_up.dtype)
                    d_gate_up_cat[:n_v, :width] = dg_v
                    d_gate_up_cat[:n_v, width:] = du_v
                    if need_w:
                        grad_weights_fp32[:n_v] = (d_act_raw[:n_v].float() * act_v.float()).sum(dim=-1)
            del d_act_raw
            if ctx.interleaved:
                d_gate_up = torch.empty_like(gate_up)
                d_gate_up[..., ::2] = d_gate_up_cat[:, :width]
                d_gate_up[..., 1::2] = d_gate_up_cat[:, width:]
                del gate_up_cat, d_gate_up_cat
            else:
                d_gate_up = d_gate_up_cat
            if ctx.compact:
                del gate_up
            if need_w:
                dest_idx = dest if dest.is_cuda else dest.long()
                if ctx.compact:
                    dest_idx = dest_idx.clamp(max=n_cap)
                grad_recv_w = grad_weights_fp32.gather(0, dest_idx).view(ctx.recv_w_shape)
            else:
                grad_recv_w = None
            wgrad_dn_alpha = 1.0

        if need_moe_in:
            grad_sorted_tokens = _grouped_mm_cpu_or_cuda(
                d_gate_up,
                exp_gate_up_w.transpose(-2, -1),
                offs,
                cu_seqlens=cu_seqlens,
                expected_tokens=expected_valid,
            )
            grad_recv_x = gather_reduce_rows(grad_sorted_tokens, inv_map)
            del grad_sorted_tokens
        else:
            grad_recv_x = torch.zeros(ctx.recv_x_shape, device=dense_in.device, dtype=ctx.out_dtype)

        dbwd = backend.dispatch_backward_async(grad_recv_x, grad_recv_w, ep_handle) if (need_moe_in or need_w) else None
        wgrad_perm = compute_expert_desc_permute(cu_seqlens) if (need_edn or need_egu) else None

        if need_edn:
            if act_weighted.is_cuda:
                d_exp_down_w, sq_dn = quack_grouped_mm_with_l2_sq(
                    act_weighted,
                    grad_out_sorted,
                    offs,
                    cu_seqlens=cu_seqlens,
                    alpha=wgrad_dn_alpha,
                    expected_tokens=expected_valid,
                    batch_idx_permute=wgrad_perm,
                )
                if sq_dn is not None:
                    register_precomputed_l2_norm_sq(d_exp_down_w, sq_dn)
            else:
                d_exp_down_w = _grouped_mm_cpu_or_cuda(
                    act_weighted,
                    grad_out_sorted,
                    offs,
                    transpose_a=True,
                    cu_seqlens=cu_seqlens,
                    alpha=wgrad_dn_alpha,
                    expected_tokens=expected_valid,
                    batch_idx_permute=wgrad_perm,
                )
        else:
            d_exp_down_w = None
        del act_weighted, grad_out_sorted

        if need_egu:
            if ctx.save_sorted:
                sorted_tokens = saved_sorted_tokens
            elif sorted_tokens_recomp is not None:
                sorted_tokens = sorted_tokens_recomp
                sorted_tokens_recomp = None
            else:
                sorted_tokens = (
                    recv_x.index_select(0, sorted_token_idx)
                    if ctx.compact
                    else gather_rows_bounded(recv_x, sorted_token_idx, n_valid_ptr)
                )
            if sorted_tokens.is_cuda:
                d_exp_gu_w, sq_gu = quack_grouped_mm_with_l2_sq(
                    sorted_tokens,
                    d_gate_up,
                    offs,
                    cu_seqlens=cu_seqlens,
                    alpha=ctx.inv_grad_divisor,
                    expected_tokens=expected_valid,
                    batch_idx_permute=wgrad_perm,
                )
                if sq_gu is not None:
                    register_precomputed_l2_norm_sq(d_exp_gu_w, sq_gu)
            else:
                d_exp_gu_w = _grouped_mm_cpu_or_cuda(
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
            sorted_tokens_recomp = None
            d_exp_gu_w = None
        del d_gate_up

        if dbwd is not None:
            d_moe_in_raw, d_top_k_w_raw = dbwd.wait()
            d_moe_in = d_moe_in_raw.to(ctx.out_dtype) if need_moe_in else None
            d_top_k_w = d_top_k_w_raw.to(ctx.w_dtype) if (need_w and d_top_k_w_raw is not None) else None
        else:
            d_moe_in, d_top_k_w = None, None

        return (
            d_dense_in,
            d_moe_in,
            d_top_k_w,
            d_mlp_gate_w,
            d_mlp_up_w,
            d_mlp_down_w,
            d_exp_gu_w,
            d_exp_down_w,
            None,
            None,
            None,
            None,
            None,
        )


def can_use_gemma4_dualpipe(layer: nn.Module, dense_in: torch.Tensor, moe_in: torch.Tensor) -> bool:
    """Strict eligibility check for ``Gemma4DualPipeFFNFunction`` inside ``Gemma4TextDecoderLayer``."""
    if not env_flag("HALO_GEMMA4_DUALPIPE", True):
        return False
    if not (dense_in.is_cuda and moe_in.is_cuda and dense_in.dtype == moe_in.dtype):
        return False
    if active_recompute_scope() is not None or in_backward_pass():
        return False
    mlp = getattr(layer, "mlp", None)
    experts = getattr(layer, "experts", None)
    if mlp is None or experts is None:
        return False
    if not (
        type(getattr(mlp, "gate_proj", None)) is nn.Linear
        and type(getattr(mlp, "up_proj", None)) is nn.Linear
        and type(getattr(mlp, "down_proj", None)) is nn.Linear
    ):
        return False
    if mlp.gate_proj.bias is not None or mlp.up_proj.bias is not None or mlp.down_proj.bias is not None:
        return False
    if (
        mlp.gate_proj.weight.dtype != dense_in.dtype
        or mlp.up_proj.weight.dtype != dense_in.dtype
        or mlp.down_proj.weight.dtype != dense_in.dtype
    ):
        return False
    backend = getattr(getattr(experts, "dispatcher", None), "backend", None)
    if backend is None or not getattr(backend, "supports_zero_sync_static_cap", False):
        return False
    if getattr(experts, "expert_tp_size", 1) != 1 or getattr(experts, "_capture_routing", False):
        return False
    can_fused = getattr(experts, "_can_use_fused_grouped_moe", None)
    if can_fused is None or not can_fused(moe_in.device, moe_in.dtype):
        return False
    combine = getattr(experts, "_fused_glu_mul", None)
    if not (isinstance(combine, GluCombine) and combine.activation == 1):
        return False
    if getattr(experts, "_gate_up_interleaved", False) and hasattr(experts, "gate_up_proj"):
        experts.gate_up_proj._halo_gate_up_interleaved = True
    return True


def warm_gemma4_dualpipe_kernels(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """Pre-compile the Dense MLP 2D and 1D GLU forward and recompute backward kernels ahead of the first DualPipe step."""
    if device.type != "cuda":
        return
    combine = GluCombine.gelu_tanh()
    g = torch.zeros((16, width), device=device, dtype=dtype)
    _gelu_tanh_mul_fwd(g, g, combine)
    _gelu_tanh_mul_bwd_recompute(g, g, g)
    if dtype == torch.bfloat16 and width % 8 == 0:
        n_el = 16 * width
        o = torch.empty_like(g)
        _gelu_tanh_mul_fwd_1d_kernel[(triton.cdiv(n_el, 512),)](g, g, o, n_el, BLOCK_N=512, num_warps=4)
        _gelu_tanh_mul_bwd_recompute_1d_kernel[(triton.cdiv(n_el, 256),)](
            g, g, g, o, o, o, n_el, BLOCK_N=256, num_warps=4
        )
