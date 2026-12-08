"""Bit-exact ATen forward + fused single-pass Triton backward for Gemma 4's 128-expert router."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_str
from halo.kernels.gemma4_cuda_ops import get_gemma4_cuda_ext

_ROUTER_BWD_CTAS = 132


@triton.jit(do_not_specialize=["n_rows"])
def _router_post_topk_renorm_scale_fwd_kernel(
    topk_p_ptr,
    topk_idx_ptr,
    scale_ptr,
    topk_w_ptr,
    inv_sum_ptr,
    n_rows,
    TOP_K: tl.constexpr,
):
    """Bit-exact single-launch renorm + per-expert scale + inv_sum after ATen ``torch.topk`` (5 -> 1 launch)."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    k_offs = tl.arange(0, TOP_K)
    p = tl.load(topk_p_ptr + row * TOP_K + k_offs)
    idx = tl.load(topk_idx_ptr + row * TOP_K + k_offs)
    sum_p = tl.sum(p, axis=0)
    inv_s = tl.div_rn(1.0, sum_p)
    sc = tl.load(scale_ptr + idx).to(tl.float32)
    w = tl.div_rn(p, sum_p) * sc
    tl.store(topk_w_ptr + row * TOP_K + k_offs, w)
    tl.store(inv_sum_ptr + row, inv_s)


@triton.jit(do_not_specialize=["n_rows", "stride_p", "stride_ds", "stride_gw"])
def _router_topk_renorm_scale_bwd_kernel(
    probs_ptr,
    scale_ptr,
    topk_idx_ptr,
    topk_p_ptr,
    inv_sum_ptr,
    grad_w_ptr,
    d_scores_ptr,
    partial_dscale_ptr,
    n_rows,
    stride_p,
    stride_ds,
    stride_gw,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    NEEDS_DSCORES: tl.constexpr,
    NEEDS_DSCALE: tl.constexpr,
):
    """Persistent single-pass backward for softmax + top-K renorm + per-expert scale (atomic-free partial dScale)."""
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    base_rows = n_rows // num_ctas
    extra = n_rows % num_ctas
    r_start = pid * base_rows + tl.minimum(pid, extra)
    r_end = r_start + base_rows + tl.where(pid < extra, 1, 0)

    e_offs = tl.arange(0, BLOCK_E)
    e_mask = e_offs < NUM_EXPERTS
    if NEEDS_DSCALE:
        acc_dscale = tl.zeros((BLOCK_E,), dtype=tl.float32)

    k_offs = tl.arange(0, TOP_K)
    for r in range(r_start, r_end):
        inv_s = tl.load(inv_sum_ptr + r)
        idx_vec = tl.load(topk_idx_ptr + r * TOP_K + k_offs).to(tl.int32)
        p_vec = tl.load(topk_p_ptr + r * TOP_K + k_offs)
        gw_vec = tl.load(grad_w_ptr + r * stride_gw + k_offs).to(tl.float32)
        norm_vec = p_vec * inv_s

        if NEEDS_DSCALE:
            dsc_k = gw_vec * norm_vec
            for k in tl.static_range(TOP_K):
                idx_k = tl.sum(tl.where(k_offs == k, idx_vec, 0), axis=0)
                val_k = tl.sum(tl.where(k_offs == k, dsc_k, 0.0), axis=0)
                acc_dscale = tl.where(e_offs == idx_k, acc_dscale + val_k, acc_dscale)

        if NEEDS_DSCORES:
            sc_vec = tl.load(scale_ptr + idx_vec).to(tl.float32)
            d_norm = gw_vec * sc_vec
            dot_norm = tl.sum(d_norm * norm_vec, axis=0)
            dp_k = (d_norm - dot_norm) * inv_s
            dp_e = tl.zeros((BLOCK_E,), dtype=tl.float32)
            for k in tl.static_range(TOP_K):
                idx_k = tl.sum(tl.where(k_offs == k, idx_vec, 0), axis=0)
                val_k = tl.sum(tl.where(k_offs == k, dp_k, 0.0), axis=0)
                dp_e = tl.where(e_offs == idx_k, val_k, dp_e)
            probs = tl.load(probs_ptr + r * stride_p + e_offs, mask=e_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            dot_sm = tl.sum(dp_e * probs, axis=0)
            ds = probs * (dp_e - dot_sm)
            tl.store(
                d_scores_ptr + r * stride_ds + e_offs,
                ds.to(d_scores_ptr.dtype.element_ty),
                mask=e_mask,
                cache_modifier=".cs",
            )

    if NEEDS_DSCALE:
        tl.store(partial_dscale_ptr + pid * NUM_EXPERTS + e_offs, acc_dscale, mask=e_mask)


class _FusedGemma4RouterTopKScale(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        expert_scores: torch.Tensor,
        per_expert_scale: torch.Tensor,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_rows, num_experts = expert_scores.shape
        sc_c = per_expert_scale if per_expert_scale.is_contiguous() else per_expert_scale.contiguous()
        router_mode = (env_str("HALO_GEMMA4_FUSED_ROUTER") or "1").strip().lower()
        cuda_ext = (
            get_gemma4_cuda_ext()
            if (
                router_mode != "aten"
                and num_experts == 128
                and top_k == 8
                and expert_scores.is_cuda
                and expert_scores.dtype == torch.bfloat16
                and sc_c.dtype == torch.bfloat16
            )
            else None
        )
        if cuda_ext is not None:
            scores_c = expert_scores if expert_scores.is_contiguous() else expert_scores.contiguous()
            probs_c = torch.empty((n_rows, num_experts), device=scores_c.device, dtype=torch.float32)
            topk_w = torch.empty((n_rows, top_k), device=scores_c.device, dtype=torch.float32)
            inv_sum = torch.empty((n_rows,), device=scores_c.device, dtype=torch.float32)
            if router_mode == "topk":
                cuda_ext.router_softmax_exact(scores_c, probs_c)
                topk_p, topk_idx = torch.topk(probs_c, k=top_k, dim=-1)
                topk_p_c = topk_p if topk_p.is_contiguous() else topk_p.contiguous()
                topk_idx_c = topk_idx if topk_idx.is_contiguous() else topk_idx.contiguous()
                cuda_ext.router_post_topk_exact(topk_p_c, topk_idx_c, sc_c, topk_w, inv_sum)
            else:
                topk_idx_c = torch.empty((n_rows, top_k), device=scores_c.device, dtype=torch.long)
                topk_p_c = torch.empty((n_rows, top_k), device=scores_c.device, dtype=torch.float32)
                cuda_ext.router_warp_top8_exact(scores_c, sc_c, probs_c, topk_idx_c, topk_p_c, topk_w, inv_sum)
                topk_idx = topk_idx_c
        else:
            probs = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
            probs_c = probs if probs.is_contiguous() else probs.contiguous()
            topk_p, topk_idx = torch.topk(probs_c, k=top_k, dim=-1)
            topk_p_c = topk_p if topk_p.is_contiguous() else topk_p.contiguous()
            topk_idx_c = topk_idx if topk_idx.is_contiguous() else topk_idx.contiguous()
            topk_w = torch.empty((n_rows, top_k), device=probs_c.device, dtype=torch.float32)
            inv_sum = torch.empty((n_rows,), device=probs_c.device, dtype=torch.float32)
            _router_post_topk_renorm_scale_fwd_kernel[(n_rows,)](
                topk_p_c,
                topk_idx_c,
                sc_c,
                topk_w,
                inv_sum,
                n_rows,
                TOP_K=top_k,
                num_warps=1,
            )
        ctx.save_for_backward(probs_c, sc_c, topk_idx_c, topk_p_c, inv_sum)
        ctx.scores_dtype = expert_scores.dtype
        ctx.scale_dtype = per_expert_scale.dtype
        ctx.num_experts = num_experts
        ctx.top_k = top_k
        ctx.use_cuda_bwd = cuda_ext is not None
        ctx.mark_non_differentiable(topk_idx)
        return topk_w, topk_idx

    @staticmethod
    def backward(ctx, grad_w: torch.Tensor | None, _grad_idx: torch.Tensor | None):
        probs_c, sc_c, topk_idx, topk_p, inv_sum = ctx.saved_tensors
        need_ds, need_dsc = ctx.needs_input_grad[:2]
        if grad_w is None or not (need_ds or need_dsc):
            return None, None, None
        n_rows = probs_c.shape[0]
        num_experts = ctx.num_experts
        top_k = ctx.top_k
        cuda_ext = (
            get_gemma4_cuda_ext()
            if (
                ctx.use_cuda_bwd
                and num_experts == 128
                and top_k == 8
                and probs_c.is_cuda
                and probs_c.dtype == torch.float32
                and ctx.scores_dtype == torch.bfloat16
                and ctx.scale_dtype == torch.bfloat16
                and sc_c.dtype == torch.bfloat16
            )
            else None
        )
        if cuda_ext is not None:
            gw_f32 = grad_w if (grad_w.dtype == torch.float32 and grad_w.is_contiguous()) else grad_w.float().contiguous()
            d_scores = torch.empty((n_rows, num_experts), device=probs_c.device, dtype=torch.bfloat16)
            d_scale = torch.empty((num_experts,), device=probs_c.device, dtype=torch.bfloat16)
            n_ctas = min(_ROUTER_BWD_CTAS, max(1, (n_rows + 7) // 8))
            partial_dsc = torch.empty((n_ctas, num_experts), device=probs_c.device, dtype=torch.float32)
            cuda_ext.router_topk_renorm_scale_bwd_exact(
                probs_c,
                sc_c,
                topk_idx,
                topk_p,
                inv_sum,
                gw_f32,
                d_scores,
                d_scale,
                partial_dsc,
            )
            return d_scores if need_ds else None, d_scale if need_dsc else None, None

        gw_c = grad_w if (grad_w.stride(-1) == 1) else grad_w.contiguous()

        d_scores = (
            torch.empty((n_rows, num_experts), device=probs_c.device, dtype=ctx.scores_dtype)
            if need_ds
            else probs_c.new_empty(1)
        )
        n_ctas = min(264, max(1, triton.cdiv(n_rows, 8)))
        partial_dsc = (
            torch.empty((n_ctas, num_experts), device=probs_c.device, dtype=torch.float32)
            if need_dsc
            else probs_c.new_empty(1)
        )
        block_e = max(16, triton.next_power_of_2(num_experts))
        _router_topk_renorm_scale_bwd_kernel[(n_ctas,)](
            probs_c,
            sc_c,
            topk_idx,
            topk_p,
            inv_sum,
            gw_c,
            d_scores,
            partial_dsc,
            n_rows,
            probs_c.stride(0),
            num_experts,
            gw_c.stride(0),
            NUM_EXPERTS=num_experts,
            TOP_K=top_k,
            BLOCK_E=block_e,
            NEEDS_DSCORES=need_ds,
            NEEDS_DSCALE=need_dsc,
            num_warps=1 if block_e <= 128 else 2,
        )
        d_scale = partial_dsc.sum(dim=0).to(ctx.scale_dtype) if need_dsc else None
        return d_scores if need_ds else None, d_scale, None


def can_use_fused_gemma4_router(
    expert_scores: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int
) -> bool:
    return (
        expert_scores.is_cuda
        and per_expert_scale.is_cuda
        and expert_scores.ndim == 2
        and expert_scores.shape[0] > 0
        and per_expert_scale.ndim == 1
        and expert_scores.shape[1] == per_expert_scale.shape[0]
        and 1 <= expert_scores.shape[1] <= 256
        and top_k >= 1
        and (top_k & (top_k - 1)) == 0
        and not torch.are_deterministic_algorithms_enabled()
    )


def gemma4_router_topk_scale(
    expert_scores: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32 softmax + fused Triton top-K renorm & per-expert scale (returns ``(top_k_weights, top_k_index)``)."""
    if can_use_fused_gemma4_router(expert_scores, per_expert_scale, top_k):
        return _FusedGemma4RouterTopKScale.apply(expert_scores, per_expert_scale, top_k)
    probs = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(probs, k=top_k, dim=-1)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * per_expert_scale[top_k_index]
    return top_k_weights, top_k_index


def warm_gemma4_router(num_experts: int, top_k: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
    """Pre-compile fused router topk-renorm-scale forward & backward kernels at load time."""
    if device.type != "cuda" or num_experts > 256 or (top_k & (top_k - 1)) != 0:
        return
    for sc_grad in (True, False):
        scores = torch.zeros((16, num_experts), device=device, dtype=dtype, requires_grad=True)
        sc = torch.ones((num_experts,), device=device, dtype=dtype, requires_grad=sc_grad)
        w, _idx = gemma4_router_topk_scale(scores, sc, top_k)
        inputs = (scores, sc) if sc_grad else (scores,)
        torch.autograd.grad(w.sum(), inputs)
