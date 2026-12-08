"""Bit-exact Hopper/Blackwell CUDA post-attn pre-FFN and post-FFN residual-scale RMSNorm fusions for Gemma 4."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

from halo.kernels.gemma4_cuda_ops import get_gemma4_cuda_ext

_MAX_PARALLEL_NORM_ROWS = 16384


@functools.lru_cache(maxsize=8)
def _sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def _supports_sm90_cuda(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 9


def _contig(t: torch.Tensor) -> torch.Tensor:
    return t if t.is_contiguous() else t.contiguous()


def _as_contig_2d(t: torch.Tensor, h_dim: int, dtype: torch.dtype) -> torch.Tensor:
    t2 = t.reshape(-1, h_dim)
    return t2 if (t2.dtype == dtype and t2.is_contiguous()) else t2.to(dtype).contiguous()


def _prep_grad_2d(g: torch.Tensor | None, ref_2d: torch.Tensor) -> torch.Tensor:
    if g is None:
        return torch.zeros_like(ref_2d)
    g2 = g.reshape(ref_2d.shape)
    return g2 if (g2.dtype == ref_2d.dtype and g2.is_contiguous()) else g2.to(ref_2d.dtype).contiguous()


def _can_use_2816_cuda(
    tensors: tuple[torch.Tensor, ...],
    same_shape_prefix: int,
    *,
    layer_scalar: torch.Tensor | None = None,
) -> bool:
    ref = tensors[0]
    h_dim = ref.shape[-1]
    n_rows = ref.numel() // h_dim if h_dim > 0 else 0
    if h_dim != 2816 or not (0 < n_rows <= _MAX_PARALLEL_NORM_ROWS):
        return False
    if not (torch.is_grad_enabled() and not torch.are_deterministic_algorithms_enabled()):
        return False
    if not (_supports_sm90_cuda(ref.device) and all(t.is_cuda and t.dtype == torch.bfloat16 for t in tensors)):
        return False
    if any(t.shape != ref.shape for t in tensors[1:same_shape_prefix]):
        return False
    if layer_scalar is not None and layer_scalar.numel() != 1:
        return False
    return get_gemma4_cuda_ext() is not None


def _run_post_ffn_bwd_cuda(
    x1: torch.Tensor,
    x2: torch.Tensor,
    ffn_sum: torch.Tensor,
    res: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w_post: torch.Tensor,
    scalar: torch.Tensor,
    grad_out: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, ...]:
    orig_shape = x1.shape
    h_dim = orig_shape[-1]
    x1_c, x2_c = _as_contig_2d(x1, h_dim, x1.dtype), _as_contig_2d(x2, h_dim, x1.dtype)
    s_c, res_c = _as_contig_2d(ffn_sum, h_dim, x1.dtype), _as_contig_2d(res, h_dim, x1.dtype)
    dy_c = _as_contig_2d(grad_out, h_dim, x1.dtype)
    w1_c, w2_c, wp_c, sc_c = _contig(w1), _contig(w2), _contig(w_post), _contig(scalar)
    n_rows = x1_c.shape[0]
    sm = _sm_count(x1_c.device.index or 0)
    n_ctas = 3 * sm if n_rows >= 2048 else min(2 * sm, n_rows)
    dx1_2d = torch.empty((n_rows, h_dim), device=x1_c.device, dtype=x1_c.dtype)
    dx2_2d = torch.empty((n_rows, h_dim), device=x1_c.device, dtype=x1_c.dtype)
    dres_2d = torch.empty((n_rows, h_dim), device=x1_c.device, dtype=x1_c.dtype)
    dw1, dw2, dw_post, d_scalar = (
        torch.empty_like(w1_c),
        torch.empty_like(w2_c),
        torch.empty_like(wp_c),
        torch.empty_like(sc_c),
    )
    partial_dw = torch.empty((3, n_ctas, h_dim), device=x1_c.device, dtype=torch.float32)
    partial_ds = torch.empty((n_ctas,), device=x1_c.device, dtype=torch.float32)
    cuda_ext = get_gemma4_cuda_ext()
    assert cuda_ext is not None
    cuda_ext.post_ffn_res_scale_bwd_exact(
        x1_c, x2_c, s_c, res_c, w1_c, w2_c, wp_c, sc_c, dy_c,
        dx1_2d, dx2_2d, dres_2d, dw1, dw2, dw_post, d_scalar, partial_dw, partial_ds, eps,
    )
    return dx1_2d.view(orig_shape), dx2_2d.view(orig_shape), dres_2d.view(orig_shape), dw1, dw2, dw_post, d_scalar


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
        a_c, r_c = _as_contig_2d(attn_out, h_dim, attn_out.dtype), _as_contig_2d(residual, h_dim, residual.dtype)
        wpa_c, wm_c, we_c, wr_c = _contig(w_pa), _contig(w_mlp), _contig(w_moe), _contig(router_scale)
        res_mid_2d, h_mlp, h_moe, h_router = (
            torch.empty_like(a_c),
            torch.empty_like(a_c),
            torch.empty_like(a_c),
            torch.empty_like(a_c),
        )
        if a_c.shape[0] > 0:
            cuda_ext = get_gemma4_cuda_ext()
            assert cuda_ext is not None
            cuda_ext.post_attn_pre_ffn_exact(
                a_c, r_c, wpa_c, wm_c, we_c, wr_c, res_mid_2d, h_mlp, h_moe, h_router, float(eps), float(root_size)
            )
        ctx.save_for_backward(a_c, res_mid_2d, wpa_c, wm_c, we_c, wr_c)
        ctx.orig_shape, ctx.eps, ctx.root_size = orig_shape, float(eps), float(root_size)
        return res_mid_2d.view(orig_shape), h_mlp, h_moe, h_router

    @staticmethod
    def backward(ctx, grad_res_mid, grad_mlp, grad_moe, grad_router):
        a_c, rm_c, wpa_c, wm_c, we_c, wr_c = ctx.saved_tensors
        need_da, need_dr, need_dwpa, need_dwm, need_dwe, need_dwr = ctx.needs_input_grad[:6]
        if not (need_da or need_dr or need_dwpa or need_dwm or need_dwe or need_dwr):
            return None, None, None, None, None, None, None, None
        n_rows, h_dim = rm_c.shape
        if n_rows == 0:
            return (
                torch.empty(ctx.orig_shape, device=rm_c.device, dtype=rm_c.dtype) if need_da else None,
                torch.empty(ctx.orig_shape, device=rm_c.device, dtype=rm_c.dtype) if need_dr else None,
                torch.zeros_like(wpa_c) if need_dwpa else None,
                torch.zeros_like(wm_c) if need_dwm else None,
                torch.zeros_like(we_c) if need_dwe else None,
                torch.zeros_like(wr_c) if need_dwr else None,
                None, None,
            )
        da2d = torch.empty((n_rows, h_dim), device=rm_c.device, dtype=rm_c.dtype)
        dr2d = torch.empty((n_rows, h_dim), device=rm_c.device, dtype=rm_c.dtype)
        dwpa, dwm, dwe, dwr = (
            torch.empty_like(wpa_c),
            torch.empty_like(wm_c),
            torch.empty_like(we_c),
            torch.empty_like(wr_c),
        )
        sm = _sm_count(rm_c.device.index or 0)
        eff_sm = sm - 24 if sm >= 64 else sm
        n_ctas = 3 * eff_sm
        partial_dw = torch.empty((4, n_ctas, h_dim), device=rm_c.device, dtype=torch.float32)
        cuda_ext = get_gemma4_cuda_ext()
        assert cuda_ext is not None
        cuda_ext.post_attn_pre_ffn_bwd_exact(
            a_c, rm_c, wpa_c, wm_c, we_c, wr_c,
            _prep_grad_2d(grad_res_mid, rm_c), _prep_grad_2d(grad_mlp, rm_c),
            _prep_grad_2d(grad_moe, rm_c), _prep_grad_2d(grad_router, rm_c),
            da2d, dr2d, dwpa, dwm, dwe, dwr, partial_dw, ctx.eps, ctx.root_size,
        )
        return (
            da2d.view(ctx.orig_shape) if need_da else None,
            dr2d.view(ctx.orig_shape) if need_dr else None,
            dwpa if need_dwpa else None,
            dwm if need_dwm else None,
            dwe if need_dwe else None,
            dwr if need_dwr else None,
            None, None,
        )


def gemma4_post_attn_parallel_pre_ffn(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    w_pa: torch.Tensor,
    w_mlp: torch.Tensor,
    w_moe: torch.Tensor,
    router_scale: torch.Tensor,
    eps: float,
    root_size: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact post-attn RMSNorm + residual + 3-way parallel pre-FFN norms with 1-launch CUDA backward."""
    if _can_use_2816_cuda((attn_out, residual, w_pa, w_mlp, w_moe, router_scale), 2):
        return _PostAttnParallelPreFFN.apply(
            attn_out, residual, w_pa, w_mlp, w_moe, router_scale, float(eps), float(root_size)
        )
    h_dim = residual.shape[-1]
    res_mid = residual + F.rms_norm(attn_out, (h_dim,), w_pa, eps)
    rm_flat = res_mid.reshape(-1, h_dim)
    return (
        res_mid,
        F.rms_norm(rm_flat, (h_dim,), w_mlp, eps),
        F.rms_norm(rm_flat, (h_dim,), w_moe, eps),
        F.rms_norm(rm_flat, (h_dim,), None, eps) * router_scale * root_size,
    )


def gemma4_parallel_pre_ffn_norms(
    residual_flat: torch.Tensor,
    w_mlp: torch.Tensor,
    w_moe: torch.Tensor,
    router_scale: torch.Tensor,
    eps: float,
    root_size: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 3-way parallel pre-FFN RMSNorm fallback (dense MLP, MoE, and scaled router input)."""
    h_dim = residual_flat.shape[-1]
    return (
        F.rms_norm(residual_flat, (h_dim,), w_mlp, eps),
        F.rms_norm(residual_flat, (h_dim,), w_moe, eps),
        F.rms_norm(residual_flat, (h_dim,), None, eps) * router_scale * root_size,
    )


def gemma4_dual_post_ffn_norms_add(
    mlp_out: torch.Tensor,
    moe_out: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Exact dual post-FFN RMSNorm sum fallback ``F.rms_norm(mlp_out, w1) + F.rms_norm(moe_out, w2)``."""
    h_dim = mlp_out.shape[-1]
    return F.rms_norm(mlp_out, (h_dim,), w1, eps) + F.rms_norm(moe_out, (h_dim,), w2, eps)


class _PostFFNResidualScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mlp_out, moe_out, residual_mid, w1, w2, w_post, layer_scalar, eps) -> torch.Tensor:
        h_dim = mlp_out.shape[-1]
        m1_c, m2_c = _as_contig_2d(mlp_out, h_dim, mlp_out.dtype), _as_contig_2d(moe_out, h_dim, moe_out.dtype)
        rm_c = _as_contig_2d(residual_mid, h_dim, residual_mid.dtype)
        ffn_sum_2d, out_2d = torch.empty_like(m1_c), torch.empty_like(m1_c)
        if m1_c.shape[0] > 0:
            cuda_ext = get_gemma4_cuda_ext()
            assert cuda_ext is not None
            cuda_ext.post_ffn_res_scale_exact(
                m1_c, m2_c, rm_c, _contig(w1), _contig(w2), _contig(w_post), _contig(layer_scalar),
                ffn_sum_2d, out_2d, float(eps),
            )
        ctx.save_for_backward(mlp_out, moe_out, ffn_sum_2d.view(mlp_out.shape), residual_mid, w1, w2, w_post, layer_scalar)
        ctx.eps = float(eps)
        return out_2d.view(residual_mid.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x1, x2, ffn_sum, res, w1, w2, w_post, scalar = ctx.saved_tensors
        needs = ctx.needs_input_grad[:7]
        if not any(needs):
            return (None,) * 8
        if x1.numel() == 0:
            z = (
                torch.empty_like(x1), torch.empty_like(x2), torch.empty_like(res),
                torch.zeros_like(w1), torch.zeros_like(w2), torch.zeros_like(w_post), torch.zeros_like(scalar),
            )
            return (*(t if n else None for t, n in zip(z, needs, strict=True)), None)
        grads = _run_post_ffn_bwd_cuda(x1, x2, ffn_sum, res, w1, w2, w_post, scalar, grad_out, ctx.eps)
        return (*(g if n else None for g, n in zip(grads, needs, strict=True)), None)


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
    """Bit-exact post-FFN dual+outer RMSNorm + residual + layer_scalar forward with 1-pass CUDA backward."""
    if _can_use_2816_cuda((mlp_out, moe_out, residual_mid, w1, w2, w_post, layer_scalar), 3, layer_scalar=layer_scalar):
        return _PostFFNResidualScale.apply(mlp_out, moe_out, residual_mid, w1, w2, w_post, layer_scalar, float(eps))
    h_dim = mlp_out.shape[-1]
    ffn_sum = F.rms_norm(mlp_out, (h_dim,), w1, eps) + F.rms_norm(moe_out, (h_dim,), w2, eps)
    return (residual_mid + F.rms_norm(ffn_sum, (h_dim,), w_post, eps)) * layer_scalar


class _PostFFNResidualScaleAdd(torch.autograd.Function):
    """Bit-exact post-FFN dual+outer RMSNorm fusing ``moe_local + moe_peer`` in registers (0 flips)."""

    @staticmethod
    def forward(ctx, mlp_out, moe_local, moe_peer, residual_mid, w1, w2, w_post, layer_scalar, eps) -> torch.Tensor:
        h_dim = mlp_out.shape[-1]
        m1_c = _as_contig_2d(mlp_out, h_dim, mlp_out.dtype)
        ml_c, mp_c = _as_contig_2d(moe_local, h_dim, moe_local.dtype), _as_contig_2d(moe_peer, h_dim, moe_peer.dtype)
        rm_c = _as_contig_2d(residual_mid, h_dim, residual_mid.dtype)
        moe_out_2d, ffn_sum_2d, out_2d = torch.empty_like(m1_c), torch.empty_like(m1_c), torch.empty_like(m1_c)
        if m1_c.shape[0] > 0:
            cuda_ext = get_gemma4_cuda_ext()
            assert cuda_ext is not None
            cuda_ext.post_ffn_res_scale_add_exact(
                m1_c, ml_c, mp_c, rm_c, _contig(w1), _contig(w2), _contig(w_post), _contig(layer_scalar),
                moe_out_2d, ffn_sum_2d, out_2d, float(eps),
            )
        ctx.save_for_backward(
            mlp_out, moe_out_2d.view(mlp_out.shape), ffn_sum_2d.view(mlp_out.shape),
            residual_mid, w1, w2, w_post, layer_scalar,
        )
        ctx.eps = float(eps)
        return out_2d.view(residual_mid.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dx1, need_dml, need_dmp, need_dres, need_dw1, need_dw2, need_dwpost, need_dsc = ctx.needs_input_grad[:8]
        if not (need_dx1 or need_dml or need_dmp or need_dres or need_dw1 or need_dw2 or need_dwpost or need_dsc):
            return (None,) * 9
        x1, x2, ffn_sum, res, w1, w2, w_post, scalar = ctx.saved_tensors
        if x1.numel() == 0:
            z_x2 = torch.empty_like(x2) if (need_dml or need_dmp) else None
            return (
                torch.empty_like(x1) if need_dx1 else None,
                z_x2 if need_dml else None,
                z_x2 if need_dmp else None,
                torch.empty_like(res) if need_dres else None,
                torch.zeros_like(w1) if need_dw1 else None,
                torch.zeros_like(w2) if need_dw2 else None,
                torch.zeros_like(w_post) if need_dwpost else None,
                torch.zeros_like(scalar) if need_dsc else None,
                None,
            )
        dx1, dx2, dres, dw1, dw2, dw_post, d_scalar = _run_post_ffn_bwd_cuda(
            x1, x2, ffn_sum, res, w1, w2, w_post, scalar, grad_out, ctx.eps
        )
        return (
            dx1 if need_dx1 else None,
            dx2 if need_dml else None,
            dx2 if need_dmp else None,
            dres if need_dres else None,
            dw1 if need_dw1 else None,
            dw2 if need_dw2 else None,
            dw_post if need_dwpost else None,
            d_scalar if need_dsc else None,
            None,
        )


def gemma4_post_ffn_residual_scale_add(
    mlp_out: torch.Tensor,
    moe_local: torch.Tensor,
    moe_peer: torch.Tensor,
    residual_mid: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w_post: torch.Tensor,
    layer_scalar: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Bit-exact post-FFN residual-scale fusing ``moe_local + moe_peer`` in registers (eliminates bf16 add kernel)."""
    if (
        _can_use_2816_cuda(
            (mlp_out, moe_local, moe_peer, residual_mid, w1, w2, w_post, layer_scalar), 4, layer_scalar=layer_scalar
        )
        and hasattr(get_gemma4_cuda_ext(), "post_ffn_res_scale_add_exact")
    ):
        return _PostFFNResidualScaleAdd.apply(
            mlp_out, moe_local, moe_peer, residual_mid, w1, w2, w_post, layer_scalar, float(eps)
        )
    h_dim = mlp_out.shape[-1]
    moe_out = moe_local + moe_peer
    ffn_sum = F.rms_norm(mlp_out, (h_dim,), w1, eps) + F.rms_norm(moe_out, (h_dim,), w2, eps)
    return (residual_mid + F.rms_norm(ffn_sum, (h_dim,), w_post, eps)) * layer_scalar


def warm_gemma4_ptx_ops(hidden_size: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
    """Pre-compile Gemma 4 SM90+ CUDA post-attn pre-FFN and post-FFN residual-scale kernels at load time."""
    if dtype != torch.bfloat16 or not _supports_sm90_cuda(device) or hidden_size != 2816:
        return
    get_gemma4_cuda_ext()
    for w_grad in (True, False):
        a = torch.zeros((16, hidden_size), device=device, dtype=dtype, requires_grad=True)
        b = torch.zeros((16, hidden_size), device=device, dtype=dtype, requires_grad=True)
        r = torch.zeros((16, hidden_size), device=device, dtype=dtype, requires_grad=True)
        w1 = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=w_grad)
        w2 = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=w_grad)
        w3 = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=w_grad)
        sc = torch.ones((1,), device=device, dtype=dtype, requires_grad=w_grad)
        rm, pm1, pm2, pm3 = gemma4_post_attn_parallel_pre_ffn(a, r, w1, w2, w3, w1, 1e-6, hidden_size**-0.5)
        torch.autograd.grad((rm + pm1 + pm2 + pm3).sum(), (a, r, w1, w2, w3) if w_grad else (a, r))
        y = gemma4_post_ffn_residual_scale(a, b, r, w1, w2, w3, sc, 1e-6)
        torch.autograd.grad(y.sum(), (a, b, r, w1, w2, w3, sc) if w_grad else (a, b, r))
