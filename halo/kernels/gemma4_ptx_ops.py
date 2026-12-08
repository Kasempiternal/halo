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


def _as_contig_2d(t: torch.Tensor, h_dim: int, dtype: torch.dtype) -> torch.Tensor:
    t2 = t.reshape(-1, h_dim)
    return t2 if (t2.dtype == dtype and t2.is_contiguous()) else t2.to(dtype).contiguous()


def _prep_grad_2d(g: torch.Tensor | None, ref_2d: torch.Tensor) -> torch.Tensor:
    if g is None:
        return torch.zeros_like(ref_2d)
    g2 = g.reshape(ref_2d.shape)
    return g2 if (g2.dtype == ref_2d.dtype and g2.is_contiguous()) else g2.to(ref_2d.dtype).contiguous()


def _run_post_ffn_bwd_cuda(
    cuda_ext,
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
    x1_c = _as_contig_2d(x1, h_dim, x1.dtype)
    x2_c = _as_contig_2d(x2, h_dim, x1.dtype)
    s_c = _as_contig_2d(ffn_sum, h_dim, x1.dtype)
    res_c = _as_contig_2d(res, h_dim, x1.dtype)
    dy_c = _as_contig_2d(grad_out, h_dim, x1.dtype)
    w1_c = w1 if w1.is_contiguous() else w1.contiguous()
    w2_c = w2 if w2.is_contiguous() else w2.contiguous()
    wp_c = w_post if w_post.is_contiguous() else w_post.contiguous()
    sc_c = scalar if scalar.is_contiguous() else scalar.contiguous()
    n_rows = x1_c.shape[0]
    sm = _sm_count(x1_c.device.index or 0)
    n_ctas = 3 * sm if n_rows >= 2048 else min(2 * sm, n_rows)
    dx1_2d = torch.empty((n_rows, h_dim), device=x1_c.device, dtype=x1_c.dtype)
    dx2_2d = torch.empty((n_rows, h_dim), device=x1_c.device, dtype=x1_c.dtype)
    dres_2d = torch.empty((n_rows, h_dim), device=x1_c.device, dtype=x1_c.dtype)
    dw1 = torch.empty_like(w1_c)
    dw2 = torch.empty_like(w2_c)
    dw_post = torch.empty_like(wp_c)
    d_scalar = torch.empty_like(sc_c)
    partial_dw = torch.empty((3, n_ctas, h_dim), device=x1_c.device, dtype=torch.float32)
    partial_ds = torch.empty((n_ctas,), device=x1_c.device, dtype=torch.float32)
    cuda_ext.post_ffn_res_scale_bwd_exact(
        x1_c,
        x2_c,
        s_c,
        res_c,
        w1_c,
        w2_c,
        wp_c,
        sc_c,
        dy_c,
        dx1_2d,
        dx2_2d,
        dres_2d,
        dw1,
        dw2,
        dw_post,
        d_scalar,
        partial_dw,
        partial_ds,
        eps,
    )
    return (
        dx1_2d.view(orig_shape),
        dx2_2d.view(orig_shape),
        dres_2d.view(orig_shape),
        dw1,
        dw2,
        dw_post,
        d_scalar,
    )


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
        a_c = _as_contig_2d(attn_out, h_dim, attn_out.dtype)
        r_c = _as_contig_2d(residual, h_dim, residual.dtype)
        wpa_c = w_pa if w_pa.is_contiguous() else w_pa.contiguous()
        wm_c = w_mlp if w_mlp.is_contiguous() else w_mlp.contiguous()
        we_c = w_moe if w_moe.is_contiguous() else w_moe.contiguous()
        wr_c = router_scale if router_scale.is_contiguous() else router_scale.contiguous()
        res_mid_2d = torch.empty_like(a_c)
        h_mlp = torch.empty_like(a_c)
        h_moe = torch.empty_like(a_c)
        h_router = torch.empty_like(a_c)
        if a_c.shape[0] > 0:
            cuda_ext = get_gemma4_cuda_ext()
            assert cuda_ext is not None
            cuda_ext.post_attn_pre_ffn_exact(
                a_c,
                r_c,
                wpa_c,
                wm_c,
                we_c,
                wr_c,
                res_mid_2d,
                h_mlp,
                h_moe,
                h_router,
                float(eps),
                float(root_size),
            )
        ctx.save_for_backward(a_c, res_mid_2d, wpa_c, wm_c, we_c, wr_c)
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
                None,
                None,
            )

        grm_c = _prep_grad_2d(grad_res_mid, rm_c)
        gm_c = _prep_grad_2d(grad_mlp, rm_c)
        ge_c = _prep_grad_2d(grad_moe, rm_c)
        gr_c = _prep_grad_2d(grad_router, rm_c)
        da2d = torch.empty((n_rows, h_dim), device=rm_c.device, dtype=rm_c.dtype)
        dr2d = torch.empty((n_rows, h_dim), device=rm_c.device, dtype=rm_c.dtype)
        dwpa = torch.empty_like(wpa_c)
        dwm = torch.empty_like(wm_c)
        dwe = torch.empty_like(we_c)
        dwr = torch.empty_like(wr_c)
        n_ctas = 3 * _sm_count(rm_c.device.index or 0)
        partial_dw = torch.empty((4, n_ctas, h_dim), device=rm_c.device, dtype=torch.float32)
        cuda_ext = get_gemma4_cuda_ext()
        assert cuda_ext is not None
        cuda_ext.post_attn_pre_ffn_bwd_exact(
            a_c,
            rm_c,
            wpa_c,
            wm_c,
            we_c,
            wr_c,
            grm_c,
            gm_c,
            ge_c,
            gr_c,
            da2d,
            dr2d,
            dwpa,
            dwm,
            dwe,
            dwr,
            partial_dw,
            ctx.eps,
            ctx.root_size,
        )
        return (
            da2d.view(ctx.orig_shape) if need_da else None,
            dr2d.view(ctx.orig_shape) if need_dr else None,
            dwpa if need_dwpa else None,
            dwm if need_dwm else None,
            dwe if need_dwe else None,
            dwr if need_dwr else None,
            None,
            None,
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
    h_dim = residual.shape[-1]
    n_rows = residual.numel() // h_dim if h_dim > 0 else 0
    if (
        h_dim == 2816
        and 0 < n_rows <= _MAX_PARALLEL_NORM_ROWS
        and attn_out.is_cuda
        and residual.is_cuda
        and w_pa.is_cuda
        and w_mlp.is_cuda
        and w_moe.is_cuda
        and router_scale.is_cuda
        and attn_out.shape == residual.shape
        and (
            attn_out.dtype
            == residual.dtype
            == w_pa.dtype
            == w_mlp.dtype
            == w_moe.dtype
            == router_scale.dtype
            == torch.bfloat16
        )
        and _supports_sm90_cuda(residual.device)
        and torch.is_grad_enabled()
        and not torch.are_deterministic_algorithms_enabled()
        and get_gemma4_cuda_ext() is not None
    ):
        return _PostAttnParallelPreFFN.apply(
            attn_out, residual, w_pa, w_mlp, w_moe, router_scale, float(eps), float(root_size)
        )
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
        m1_c = _as_contig_2d(mlp_out, h_dim, mlp_out.dtype)
        m2_c = _as_contig_2d(moe_out, h_dim, moe_out.dtype)
        rm_c = _as_contig_2d(residual_mid, h_dim, residual_mid.dtype)
        w1_c = w1 if w1.is_contiguous() else w1.contiguous()
        w2_c = w2 if w2.is_contiguous() else w2.contiguous()
        wp_c = w_post if w_post.is_contiguous() else w_post.contiguous()
        sc_c = layer_scalar if layer_scalar.is_contiguous() else layer_scalar.contiguous()
        ffn_sum_2d = torch.empty_like(m1_c)
        out_2d = torch.empty_like(m1_c)
        if m1_c.shape[0] > 0:
            cuda_ext = get_gemma4_cuda_ext()
            assert cuda_ext is not None
            cuda_ext.post_ffn_res_scale_exact(
                m1_c, m2_c, rm_c, w1_c, w2_c, wp_c, sc_c, ffn_sum_2d, out_2d, float(eps)
            )
        ffn_sum = ffn_sum_2d.view(mlp_out.shape)
        ctx.save_for_backward(mlp_out, moe_out, ffn_sum, residual_mid, w1, w2, w_post, layer_scalar)
        ctx.eps = float(eps)
        return out_2d.view(residual_mid.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x1, x2, ffn_sum, res, w1, w2, w_post, scalar = ctx.saved_tensors
        need_dx1, need_dx2, need_dres, need_dw1, need_dw2, need_dwpost, need_dsc = ctx.needs_input_grad[:7]
        if not (need_dx1 or need_dx2 or need_dres or need_dw1 or need_dw2 or need_dwpost or need_dsc):
            return None, None, None, None, None, None, None, None
        if x1.numel() == 0:
            return (
                torch.empty_like(x1) if need_dx1 else None,
                torch.empty_like(x2) if need_dx2 else None,
                torch.empty_like(res) if need_dres else None,
                torch.zeros_like(w1) if need_dw1 else None,
                torch.zeros_like(w2) if need_dw2 else None,
                torch.zeros_like(w_post) if need_dwpost else None,
                torch.zeros_like(scalar) if need_dsc else None,
                None,
            )
        cuda_ext = get_gemma4_cuda_ext()
        assert cuda_ext is not None
        dx1, dx2, dres, dw1, dw2, dw_post, d_scalar = _run_post_ffn_bwd_cuda(
            cuda_ext, x1, x2, ffn_sum, res, w1, w2, w_post, scalar, grad_out, ctx.eps
        )
        return (
            dx1 if need_dx1 else None,
            dx2 if need_dx2 else None,
            dres if need_dres else None,
            dw1 if need_dw1 else None,
            dw2 if need_dw2 else None,
            dw_post if need_dwpost else None,
            d_scalar if need_dsc else None,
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
    """Bit-exact post-FFN dual+outer RMSNorm + residual + layer_scalar forward with 1-pass CUDA backward."""
    h_dim = mlp_out.shape[-1]
    n_rows = mlp_out.numel() // h_dim if h_dim > 0 else 0
    if (
        h_dim == 2816
        and 0 < n_rows <= _MAX_PARALLEL_NORM_ROWS
        and mlp_out.is_cuda
        and moe_out.is_cuda
        and residual_mid.is_cuda
        and w1.is_cuda
        and w2.is_cuda
        and w_post.is_cuda
        and layer_scalar.is_cuda
        and mlp_out.shape == moe_out.shape == residual_mid.shape
        and (
            mlp_out.dtype
            == moe_out.dtype
            == residual_mid.dtype
            == w1.dtype
            == w2.dtype
            == w_post.dtype
            == layer_scalar.dtype
            == torch.bfloat16
        )
        and layer_scalar.numel() == 1
        and _supports_sm90_cuda(mlp_out.device)
        and torch.is_grad_enabled()
        and not torch.are_deterministic_algorithms_enabled()
        and get_gemma4_cuda_ext() is not None
    ):
        return _PostFFNResidualScale.apply(mlp_out, moe_out, residual_mid, w1, w2, w_post, layer_scalar, float(eps))
    ffn_sum = F.rms_norm(mlp_out, (h_dim,), w1, eps) + F.rms_norm(moe_out, (h_dim,), w2, eps)
    return (residual_mid + F.rms_norm(ffn_sum, (h_dim,), w_post, eps)) * layer_scalar


class _PostFFNResidualScaleAdd(torch.autograd.Function):
    """Bit-exact post-FFN dual+outer RMSNorm fusing ``moe_local + moe_peer`` in registers (0 flips)."""

    @staticmethod
    def forward(
        ctx,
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
        h_dim = mlp_out.shape[-1]
        m1_c = _as_contig_2d(mlp_out, h_dim, mlp_out.dtype)
        ml_c = _as_contig_2d(moe_local, h_dim, moe_local.dtype)
        mp_c = _as_contig_2d(moe_peer, h_dim, moe_peer.dtype)
        rm_c = _as_contig_2d(residual_mid, h_dim, residual_mid.dtype)
        w1_c = w1 if w1.is_contiguous() else w1.contiguous()
        w2_c = w2 if w2.is_contiguous() else w2.contiguous()
        wp_c = w_post if w_post.is_contiguous() else w_post.contiguous()
        sc_c = layer_scalar if layer_scalar.is_contiguous() else layer_scalar.contiguous()
        moe_out_2d = torch.empty_like(m1_c)
        ffn_sum_2d = torch.empty_like(m1_c)
        out_2d = torch.empty_like(m1_c)
        if m1_c.shape[0] > 0:
            cuda_ext = get_gemma4_cuda_ext()
            assert cuda_ext is not None
            cuda_ext.post_ffn_res_scale_add_exact(
                m1_c, ml_c, mp_c, rm_c, w1_c, w2_c, wp_c, sc_c, moe_out_2d, ffn_sum_2d, out_2d, float(eps)
            )
        moe_out = moe_out_2d.view(mlp_out.shape)
        ffn_sum = ffn_sum_2d.view(mlp_out.shape)
        ctx.save_for_backward(mlp_out, moe_out, ffn_sum, residual_mid, w1, w2, w_post, layer_scalar)
        ctx.eps = float(eps)
        return out_2d.view(residual_mid.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dx1, need_dml, need_dmp, need_dres, need_dw1, need_dw2, need_dwpost, need_dsc = ctx.needs_input_grad[:8]
        need_dx2 = need_dml or need_dmp
        if not (need_dx1 or need_dx2 or need_dres or need_dw1 or need_dw2 or need_dwpost or need_dsc):
            return None, None, None, None, None, None, None, None, None
        x1, x2, ffn_sum, res, w1, w2, w_post, scalar = ctx.saved_tensors
        if x1.numel() == 0:
            z_x2 = torch.empty_like(x2) if need_dx2 else None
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
        cuda_ext = get_gemma4_cuda_ext()
        assert cuda_ext is not None
        dx1, dx2, dres, dw1, dw2, dw_post, d_scalar = _run_post_ffn_bwd_cuda(
            cuda_ext, x1, x2, ffn_sum, res, w1, w2, w_post, scalar, grad_out, ctx.eps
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
    h_dim = mlp_out.shape[-1]
    n_rows = mlp_out.numel() // h_dim if h_dim > 0 else 0
    if (
        h_dim == 2816
        and 0 < n_rows <= _MAX_PARALLEL_NORM_ROWS
        and mlp_out.is_cuda
        and moe_local.is_cuda
        and moe_peer.is_cuda
        and residual_mid.is_cuda
        and w1.is_cuda
        and w2.is_cuda
        and w_post.is_cuda
        and layer_scalar.is_cuda
        and mlp_out.shape == moe_local.shape == moe_peer.shape == residual_mid.shape
        and (
            mlp_out.dtype
            == moe_local.dtype
            == moe_peer.dtype
            == residual_mid.dtype
            == w1.dtype
            == w2.dtype
            == w_post.dtype
            == layer_scalar.dtype
            == torch.bfloat16
        )
        and layer_scalar.numel() == 1
        and _supports_sm90_cuda(mlp_out.device)
        and torch.is_grad_enabled()
        and not torch.are_deterministic_algorithms_enabled()
        and (cuda_ext := get_gemma4_cuda_ext()) is not None
        and hasattr(cuda_ext, "post_ffn_res_scale_add_exact")
    ):
        return _PostFFNResidualScaleAdd.apply(
            mlp_out, moe_local, moe_peer, residual_mid, w1, w2, w_post, layer_scalar, float(eps)
        )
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
        inputs_pa = (a, r, w1, w2, w3) if w_grad else (a, r)
        torch.autograd.grad((rm + pm1 + pm2 + pm3).sum(), inputs_pa)
        y = gemma4_post_ffn_residual_scale(a, b, r, w1, w2, w3, sc, 1e-6)
        inputs_full = (a, b, r, w1, w2, w3, sc) if w_grad else (a, b, r)
        torch.autograd.grad(y.sum(), inputs_full)
