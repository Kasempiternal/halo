"""Fused Triton kernels for Nemotron-H: grouped gated RMSNorm, single-pass vectorized ``relu2``, and fused
sigmoid-biased top-k routing (forward and backward) for MoE routers."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rms_norm_gated_fwd_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    eps,
    seq_len,
    group_size,
    num_groups,
    stride_xb,
    stride_xs,
    stride_gb,
    stride_gs,
    stride_yb,
    stride_ys,
    HAS_GATE: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    pid_bs = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_b = pid_bs // seq_len
    pid_s = pid_bs % seq_len

    offs = tl.arange(0, BLOCK_G)
    mask = offs < group_size
    col = pid_g * group_size + offs

    x = tl.load(x_ptr + pid_b * stride_xb + pid_s * stride_xs + col, mask=mask, other=0.0).to(tl.float32)
    if HAS_GATE:
        g = tl.load(g_ptr + pid_b * stride_gb + pid_s * stride_gs + col, mask=mask, other=0.0).to(tl.float32)
        u = x * (g * tl.sigmoid(g))
    else:
        u = x

    mean_sq = tl.sum(u * u, axis=0) / group_size
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + pid_bs * num_groups + pid_g, rstd)

    w = tl.load(w_ptr + col, mask=mask, other=0.0).to(tl.float32)
    y = (u * rstd) * w
    tl.store(y_ptr + pid_b * stride_yb + pid_s * stride_ys + col, y, mask=mask)


@triton.jit
def _rms_norm_gated_bwd_kernel(
    dy_ptr,
    x_ptr,
    g_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dg_ptr,
    dw_partial_ptr,
    total_rows,
    seq_len,
    group_size,
    num_groups,
    stride_dyb,
    stride_dys,
    stride_xb,
    stride_xs,
    stride_gb,
    stride_gs,
    stride_dxb,
    stride_dxs,
    stride_dgb,
    stride_dgs,
    stride_dw_blk,
    ROWS_PER_BLK: tl.constexpr,
    HAS_GATE: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Persistent row-block backward: accumulates dw in registers across ROWS_PER_BLK rows with zero atomics."""
    pid_blk = tl.program_id(0)
    pid_g = tl.program_id(1)

    offs = tl.arange(0, BLOCK_G)
    mask = offs < group_size
    col = pid_g * group_size + offs

    w = tl.load(w_ptr + col, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_G,), dtype=tl.float32)

    row_start = pid_blk * ROWS_PER_BLK
    row_end = tl.minimum(row_start + ROWS_PER_BLK, total_rows)

    for row in range(row_start, row_end):
        pid_b = row // seq_len
        pid_s = row % seq_len

        dy = tl.load(dy_ptr + pid_b * stride_dyb + pid_s * stride_dys + col, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + pid_b * stride_xb + pid_s * stride_xs + col, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row * num_groups + pid_g)

        if HAS_GATE:
            g = tl.load(g_ptr + pid_b * stride_gb + pid_s * stride_gs + col, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g)
            silu_g = g * sig
            u = x * silu_g
        else:
            sig = 0.0
            silu_g = 1.0
            u = x

        u_hat = u * rstd
        dw_acc += dy * u_hat

        du_hat = dy * w
        c = tl.sum(du_hat * u_hat, axis=0) / group_size
        du = rstd * (du_hat - u_hat * c)

        if HAS_GATE:
            dx = du * silu_g
            dg = du * x * (sig * (1.0 + g * (1.0 - sig)))
            tl.store(dg_ptr + pid_b * stride_dgb + pid_s * stride_dgs + col, dg, mask=mask)
        else:
            dx = du

        tl.store(dx_ptr + pid_b * stride_dxb + pid_s * stride_dxs + col, dx, mask=mask)

    tl.store(dw_partial_ptr + pid_blk * stride_dw_blk + col, dw_acc, mask=mask)


class _FusedRMSNormGatedFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        gate: torch.Tensor | None,
        group_size: int,
        eps: float,
        out_dtype: torch.dtype,
    ):
        orig_shape = x.shape
        hidden = orig_shape[-1]
        num_groups = hidden // group_size
        if x.ndim == 2:
            x3 = x.unsqueeze(0)
            g3 = gate.unsqueeze(0) if gate is not None else None
        else:
            x3 = x.reshape(-1, orig_shape[-2], hidden) if x.ndim > 3 else x
            g3 = (gate.reshape(-1, orig_shape[-2], hidden) if gate.ndim > 3 else gate) if gate is not None else None
        if x3.stride(-1) != 1:
            x3 = x3.contiguous()
        if g3 is not None and g3.stride(-1) != 1:
            g3 = g3.contiguous()

        batch, seq_len, _ = x3.shape
        total_rows = batch * seq_len
        y3 = torch.empty((batch, seq_len, hidden), device=x.device, dtype=out_dtype)
        rstd = torch.empty((total_rows, num_groups), device=x.device, dtype=torch.float32)

        w = weight.contiguous()
        BLOCK_G = triton.next_power_of_2(group_size)
        _rms_norm_gated_fwd_kernel[(total_rows, num_groups)](
            x3,
            g3 if g3 is not None else x3,
            w,
            y3,
            rstd,
            float(eps),
            seq_len,
            group_size,
            num_groups,
            x3.stride(0),
            x3.stride(1),
            g3.stride(0) if g3 is not None else 0,
            g3.stride(1) if g3 is not None else 0,
            y3.stride(0),
            y3.stride(1),
            HAS_GATE=g3 is not None,
            BLOCK_G=BLOCK_G,
            num_warps=4 if BLOCK_G <= 512 else 8,
        )
        ctx.group_size = group_size
        ctx.has_gate = g3 is not None
        ctx.orig_shape = orig_shape
        ctx.save_for_backward(x3, w, rstd, g3 if g3 is not None else torch.empty(0, device=x.device))
        return y3.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x3, w, rstd, g3_or_empty = ctx.saved_tensors
        g3 = g3_or_empty if ctx.has_gate else None
        batch, seq_len, hidden = x3.shape
        total_rows = batch * seq_len
        group_size = ctx.group_size
        num_groups = hidden // group_size

        dy3 = dy.reshape(batch, seq_len, hidden)
        if dy3.stride(-1) != 1:
            dy3 = dy3.contiguous()

        dx3 = torch.empty((batch, seq_len, hidden), device=x3.device, dtype=x3.dtype)
        dg3 = torch.empty((batch, seq_len, hidden), device=x3.device, dtype=g3.dtype) if g3 is not None else dx3

        ROWS_PER_BLK = 32
        num_blks = triton.cdiv(total_rows, ROWS_PER_BLK)
        dw_partial = torch.empty((num_blks, hidden), device=x3.device, dtype=torch.float32)

        BLOCK_G = triton.next_power_of_2(group_size)
        _rms_norm_gated_bwd_kernel[(num_blks, num_groups)](
            dy3,
            x3,
            g3 if g3 is not None else x3,
            w,
            rstd,
            dx3,
            dg3,
            dw_partial,
            total_rows,
            seq_len,
            group_size,
            num_groups,
            dy3.stride(0),
            dy3.stride(1),
            x3.stride(0),
            x3.stride(1),
            g3.stride(0) if g3 is not None else 0,
            g3.stride(1) if g3 is not None else 0,
            dx3.stride(0),
            dx3.stride(1),
            dg3.stride(0) if g3 is not None else 0,
            dg3.stride(1) if g3 is not None else 0,
            dw_partial.stride(0),
            ROWS_PER_BLK=ROWS_PER_BLK,
            HAS_GATE=g3 is not None,
            BLOCK_G=BLOCK_G,
            num_warps=4 if BLOCK_G <= 512 else 8,
        )
        dw = dw_partial.sum(dim=0).to(w.dtype)
        return dx3.view(ctx.orig_shape), dw, (dg3.view(ctx.orig_shape) if g3 is not None else None), None, None, None


def fused_rms_norm_gated(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None,
    group_size: int,
    eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Grouped gated RMSNorm matching ``NemotronHRMSNormGated`` (fp32 stats and gate silu, weight multiply)."""
    target_dtype = out_dtype if out_dtype is not None else torch.promote_types(hidden_states.dtype, weight.dtype)
    if not hidden_states.is_cuda:
        x = hidden_states.float()
        if gate is not None:
            x = x * torch.nn.functional.silu(gate.float())
        *prefix, last_dim = x.shape
        x_g = x.view(*prefix, last_dim // group_size, group_size)
        x_g = x_g * torch.rsqrt(x_g.pow(2).mean(-1, keepdim=True) + eps)
        return (x_g.view(*prefix, last_dim) * weight.float()).to(target_dtype)
    return _FusedRMSNormGatedFunction.apply(hidden_states, weight, gate, group_size, eps, target_dtype)


# ============================================================================================================
# Single-pass vectorized ReLU^2 activation for Nemotron-H MoE experts and shared MLPs
# ============================================================================================================


@triton.jit
def _relu2_fwd_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.maximum(x, 0.0)
    tl.store(y_ptr + offs, r * r, mask=mask)


@triton.jit
def _relu2_bwd_kernel(dy_ptr, x_ptr, dx_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dx = tl.where(x > 0.0, 2.0 * x * dy, 0.0)
    tl.store(dx_ptr + offs, dx, mask=mask)


class _FusedReLU2Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        x_contig = x.contiguous()
        y = torch.empty_like(x_contig)
        n = x_contig.numel()
        if n > 0:
            BLOCK = 1024
            _relu2_fwd_kernel[(triton.cdiv(n, BLOCK),)](x_contig, y, n, BLOCK=BLOCK, num_warps=4)
        ctx.save_for_backward(x_contig)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (x_contig,) = ctx.saved_tensors
        dy_contig = dy.contiguous()
        dx = torch.empty_like(x_contig)
        n = x_contig.numel()
        if n > 0:
            BLOCK = 1024
            _relu2_bwd_kernel[(triton.cdiv(n, BLOCK),)](dy_contig, x_contig, dx, n, BLOCK=BLOCK, num_warps=4)
        return dx


def fused_relu2(x: torch.Tensor) -> torch.Tensor:
    """Single-pass ``relu(x)^2`` keeping ``x.dtype`` (safe under autocast)."""
    if not x.is_cuda:
        return torch.relu(x).square()
    return _FusedReLU2Function.apply(x)


# ============================================================================================================
# Fused sigmoid + selection-bias + top-k + renormalization + scaling for single-group MoE routers (E <= 512)
# ============================================================================================================


@triton.jit(do_not_specialize=["n_tokens"])
def _sigmoid_biased_topk_fwd_kernel(
    logits_ptr,
    bias_ptr,
    idx_ptr,
    sig_out_ptr,
    w_ptr,
    n_tokens,
    stride_l,
    scaling,
    norm_eps,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORM_TOPK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_tokens:
        return
    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < NUM_EXPERTS
    logits = tl.load(logits_ptr + row * stride_l + offs_e, mask=mask_e, other=0.0).to(tl.float32)
    sig = tl.where(mask_e, tl.sigmoid(logits), 0.0)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
        sel = tl.where(mask_e, sig + bias, -float("inf"))
    else:
        sel = tl.where(mask_e, sig, -float("inf"))

    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < TOP_K
    picked_idx = tl.zeros((BLOCK_K,), dtype=tl.int64)
    picked_sig = tl.zeros((BLOCK_K,), dtype=tl.float32)
    sum_sig = 0.0
    for k in tl.static_range(TOP_K):
        max_idx = tl.argmax(sel, axis=0)
        is_picked = offs_e == max_idx
        s_val = tl.sum(tl.where(is_picked, sig, 0.0), axis=0)
        sel = tl.where(is_picked, -float("inf"), sel)
        picked_idx = tl.where(offs_k == k, max_idx.to(tl.int64), picked_idx)
        picked_sig = tl.where(offs_k == k, s_val, picked_sig)
        sum_sig += s_val

    inv_denom = scaling / (sum_sig + norm_eps) if NORM_TOPK else scaling
    tl.store(idx_ptr + row * TOP_K + offs_k, picked_idx, mask=mask_k)
    tl.store(sig_out_ptr + row * TOP_K + offs_k, picked_sig, mask=mask_k)
    tl.store(w_ptr + row * TOP_K + offs_k, picked_sig * inv_denom, mask=mask_k)


@triton.jit(do_not_specialize=["n_tokens"])
def _sigmoid_biased_topk_bwd_kernel(
    dw_ptr,
    idx_ptr,
    sig_ptr,
    dlogits_ptr,
    n_tokens,
    stride_dw,
    stride_dl,
    scaling,
    norm_eps,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NORM_TOPK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_tokens:
        return
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < TOP_K
    dw_vec = tl.load(dw_ptr + row * stride_dw + offs_k, mask=mask_k, other=0.0).to(tl.float32)
    u_vec = tl.load(sig_ptr + row * TOP_K + offs_k, mask=mask_k, other=0.0).to(tl.float32)
    denom = tl.sum(tl.where(mask_k, u_vec, 0.0), axis=0) + norm_eps
    dot_gu = tl.sum(tl.where(mask_k, dw_vec * u_vec, 0.0), axis=0)
    inv_denom = scaling / denom
    mean_gu = dot_gu / denom

    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < NUM_EXPERTS
    row_dz = tl.zeros((BLOCK_E,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        ik = tl.load(idx_ptr + row * TOP_K + k)
        uk = tl.load(sig_ptr + row * TOP_K + k).to(tl.float32)
        dwk = tl.load(dw_ptr + row * stride_dw + k).to(tl.float32)
        duk = inv_denom * (dwk - mean_gu) if NORM_TOPK else (scaling * dwk)
        dzk = duk * (uk * (1.0 - uk))
        row_dz = tl.where(offs_e == ik, dzk, row_dz)
    tl.store(dlogits_ptr + row * stride_dl + offs_e, row_dz, mask=mask_e)


class _FusedSigmoidBiasedTopKFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        norm_topk_prob: bool,
        scaling: float,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits_2d = logits.contiguous() if logits.stride(-1) != 1 else logits
        n_tokens, num_experts = logits_2d.shape
        device = logits_2d.device
        idx = torch.empty((n_tokens, top_k), device=device, dtype=torch.int64)
        sig_picked = torch.empty((n_tokens, top_k), device=device, dtype=torch.float32)
        weights = torch.empty((n_tokens, top_k), device=device, dtype=torch.float32)
        has_bias = bias is not None
        bias_c = bias.contiguous() if has_bias else logits_2d
        if n_tokens > 0:
            block_e = max(16, triton.next_power_of_2(num_experts))
            block_k = max(16, triton.next_power_of_2(top_k))
            _sigmoid_biased_topk_fwd_kernel[(n_tokens,)](
                logits_2d,
                bias_c,
                idx,
                sig_picked,
                weights,
                n_tokens,
                logits_2d.stride(0),
                float(scaling),
                float(norm_eps),
                NUM_EXPERTS=num_experts,
                TOP_K=top_k,
                BLOCK_E=block_e,
                BLOCK_K=block_k,
                HAS_BIAS=has_bias,
                NORM_TOPK=norm_topk_prob,
                num_warps=4 if block_e <= 512 else 8,
            )
        ctx.mark_non_differentiable(idx)
        ctx.num_experts = num_experts
        ctx.top_k = top_k
        ctx.norm_topk_prob = norm_topk_prob
        ctx.scaling = float(scaling)
        ctx.norm_eps = float(norm_eps)
        ctx.logits_dtype = logits.dtype
        ctx.save_for_backward(idx, sig_picked)
        return idx, weights

    @staticmethod
    def backward(ctx, _grad_idx, grad_weights: torch.Tensor):
        idx, sig_picked = ctx.saved_tensors
        n_tokens = idx.shape[0]
        num_experts = ctx.num_experts
        top_k = ctx.top_k
        dlogits = torch.empty((n_tokens, num_experts), device=idx.device, dtype=ctx.logits_dtype)
        if n_tokens > 0:
            dw = grad_weights if grad_weights.stride(-1) == 1 else grad_weights.contiguous()
            block_e = max(16, triton.next_power_of_2(num_experts))
            block_k = max(16, triton.next_power_of_2(top_k))
            _sigmoid_biased_topk_bwd_kernel[(n_tokens,)](
                dw,
                idx,
                sig_picked,
                dlogits,
                n_tokens,
                dw.stride(0),
                dlogits.stride(0),
                ctx.scaling,
                ctx.norm_eps,
                NUM_EXPERTS=num_experts,
                TOP_K=top_k,
                BLOCK_E=block_e,
                BLOCK_K=block_k,
                NORM_TOPK=ctx.norm_topk_prob,
                num_warps=4 if block_e <= 512 else 8,
            )
        return dlogits, None, None, None, None, None


def fused_sigmoid_biased_topk(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    top_k: int,
    norm_topk_prob: bool,
    scaling: float,
    norm_eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fp32 sigmoid + selection-only bias + top-k + optional renorm + scaling (``n_group == 1``)."""
    num_experts = logits.shape[-1]
    if not logits.is_cuda or num_experts > 512 or top_k > 16 or top_k > num_experts:
        scores = logits.float().sigmoid()
        sel = scores if bias is None else scores + bias.float()
        idx = torch.topk(sel, k=top_k, dim=-1, sorted=False)[1]
        weights = scores.gather(1, idx)
        if norm_topk_prob:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + norm_eps)
        return idx, weights * scaling
    return _FusedSigmoidBiasedTopKFunction.apply(logits, bias, top_k, norm_topk_prob, scaling, norm_eps)
