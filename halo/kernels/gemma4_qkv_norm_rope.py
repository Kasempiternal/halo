"""Bit-exact SM90+ CUDA forward + single-pass cooperative backward QKV-Norm + RoPE + layout transform for Gemma 4."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

from halo.kernels.gemma4_cuda_ops import get_gemma4_cuda_ext


@functools.lru_cache(maxsize=8)
def _sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def _supports_sm90_cuda(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 9


def _can_use_cuda_qkv(h_q: int, h_kv: int, d: int, k_eq_v: bool) -> bool:
    return (d == 256 and h_q == 16 and h_kv == 8 and not k_eq_v) or (
        d == 512 and h_q == 16 and h_kv == 2 and k_eq_v
    )


def _is_vec8_aligned(t: torch.Tensor, *strides: int) -> bool:
    if (t.data_ptr() & 15) != 0:
        return False
    mask = 0
    for st in strides:
        mask |= st
    return (mask & 7) == 0


def _eager_qkv_norm_rope(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor | None,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    out_bshd: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    d = q_in.shape[-1]
    qn = F.rms_norm(q_in, (d,), qw, eps)
    kn = F.rms_norm(k_in, (d,), kw, eps)
    vn = F.rms_norm(k_in if v_in is None else v_in, (d,), None, eps)
    c, s = cos.unsqueeze(2), sin.unsqueeze(2)
    half = d // 2
    qo = (qn * c) + (torch.cat((-qn[..., half:], qn[..., :half]), dim=-1) * s)
    ko = (kn * c) + (torch.cat((-kn[..., half:], kn[..., :half]), dim=-1) * s)
    if not out_bshd:
        qo = qo.transpose(1, 2).contiguous()
        ko = ko.transpose(1, 2).contiguous()
        vn = vn.transpose(1, 2).contiguous()
    return qo, ko, vn


class _FusedGemma4QKVNormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor | None,
        qw: torch.Tensor,
        kw: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        out_bshd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, s, h_q, d = q_in.shape
        h_kv = k_in.shape[2]
        k_eq_v = v_in is None
        q_c = q_in if (q_in.stride(-1) == 1 and _is_vec8_aligned(q_in, q_in.stride(0), q_in.stride(1), q_in.stride(2))) else q_in.contiguous()
        k_c = k_in if (k_in.stride(-1) == 1 and _is_vec8_aligned(k_in, k_in.stride(0), k_in.stride(1), k_in.stride(2))) else k_in.contiguous()
        v_c = k_c if k_eq_v else (
            v_in if (v_in.stride(-1) == 1 and _is_vec8_aligned(v_in, v_in.stride(0), v_in.stride(1), v_in.stride(2))) else v_in.contiguous()
        )
        qw_c = qw if qw.is_contiguous() else qw.contiguous()
        kw_c = kw if kw.is_contiguous() else kw.contiguous()
        cos_c = cos if (cos.stride(-1) == 1 and _is_vec8_aligned(cos, 0 if cos.shape[0] == 1 else cos.stride(0), cos.stride(1))) else cos.contiguous()
        sin_c = sin if (sin.stride(-1) == 1 and _is_vec8_aligned(sin, 0 if sin.shape[0] == 1 else sin.stride(0), sin.stride(1))) else sin.contiguous()

        q_shape = (b, s, h_q, d) if out_bshd else (b, h_q, s, d)
        kv_shape = (b, s, h_kv, d) if out_bshd else (b, h_kv, s, d)
        q_out = torch.empty(q_shape, device=q_c.device, dtype=torch.bfloat16)
        k_out = torch.empty(kv_shape, device=q_c.device, dtype=torch.bfloat16)
        v_out = torch.empty(kv_shape, device=q_c.device, dtype=torch.bfloat16)

        if b * s > 0:
            cuda_ext = get_gemma4_cuda_ext()
            assert cuda_ext is not None
            cs_b = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
            sin_b = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
            cuda_ext.qkv_norm_rope_fwd_exact(
                q_c, k_c, v_c, qw_c, kw_c, cos_c, sin_c, q_out, k_out, v_out,
                q_c.stride(0), q_c.stride(1), q_c.stride(2),
                k_c.stride(0), k_c.stride(1), k_c.stride(2),
                v_c.stride(0), v_c.stride(1), v_c.stride(2),
                cs_b, cos_c.stride(1), sin_b, sin_c.stride(1),
                b, s, h_q, h_kv, d, float(eps), out_bshd, k_eq_v,
            )

        ctx.save_for_backward(q_c, k_c, v_c if not k_eq_v else q_c.new_empty(0), qw_c, kw_c, cos_c, sin_c)
        ctx.meta = (k_eq_v, out_bshd, float(eps), b, s, h_q, h_kv, d)
        return q_out, k_out, v_out

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        q_c, k_c, v_saved, qw_c, kw_c, cos_c, sin_c = ctx.saved_tensors
        k_eq_v, out_bshd, eps, b, s, h_q, h_kv, d = ctx.meta
        need_dq, need_dk, need_dv_in, need_dqw, need_dkw = ctx.needs_input_grad[:5]
        need_dv = (not k_eq_v) and need_dv_in
        if not (need_dq or need_dk or need_dv or need_dqw or need_dkw):
            return None, None, None, None, None, None, None, None, None

        if b * s == 0:
            return (
                torch.empty_like(q_c) if need_dq else None,
                torch.empty_like(k_c) if need_dk else None,
                torch.empty_like(v_saved) if need_dv else None,
                torch.zeros_like(qw_c) if need_dqw else None,
                torch.zeros_like(kw_c) if need_dkw else None,
                None, None, None, None,
            )

        q_out_shape = (b, s, h_q, d) if out_bshd else (b, h_q, s, d)
        kv_out_shape = (b, s, h_kv, d) if out_bshd else (b, h_kv, s, d)

        def _prep(g: torch.Tensor | None, shape: tuple[int, ...]) -> tuple[torch.Tensor, tuple[int, int, int]]:
            if g is None:
                t = torch.zeros(shape, device=q_c.device, dtype=torch.bfloat16)
            elif g.dtype != torch.bfloat16 or g.stride(-1) != 1:
                t = g.to(torch.bfloat16).contiguous()
            else:
                st = (g.stride(0), g.stride(1), g.stride(2)) if out_bshd else (g.stride(0), g.stride(2), g.stride(1))
                t = g if _is_vec8_aligned(g, *st) else g.contiguous()
            st = (t.stride(0), t.stride(1), t.stride(2)) if out_bshd else (t.stride(0), t.stride(2), t.stride(1))
            return t, st

        gq, sgq = _prep(grad_q, q_out_shape)
        gk, sgk = _prep(grad_k, kv_out_shape)
        gv, sgv = _prep(grad_v, kv_out_shape)
        v_c = k_c if k_eq_v else v_saved

        dq_in = torch.empty((b, s, h_q, d), device=q_c.device, dtype=torch.bfloat16)
        dk_in = torch.empty((b, s, h_kv, d), device=q_c.device, dtype=torch.bfloat16)
        dv_in = k_c if k_eq_v else torch.empty((b, s, h_kv, d), device=q_c.device, dtype=torch.bfloat16)

        need_dw = need_dqw or need_dkw
        sm = _sm_count(q_c.device.index or 0)
        eff_sm = sm - 24 if sm >= 64 else sm
        base_ctas = 4 * eff_sm if d == 256 else 2 * eff_sm
        n_ctas = base_ctas if need_dw else min(base_ctas, b * s)
        if need_dw:
            dqw_t, dkw_t = torch.empty_like(qw_c), torch.empty_like(kw_c)
            pdqw_t = torch.empty((n_ctas, d), device=q_c.device, dtype=torch.float32)
            pdkw_t = torch.empty((n_ctas, d), device=q_c.device, dtype=torch.float32)
        else:
            dqw_t, dkw_t = qw_c, kw_c
            pdqw_t = torch.empty((n_ctas, 1), device=q_c.device, dtype=torch.float32)
            pdkw_t = pdqw_t

        cs_b = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
        sin_b = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
        cuda_ext = get_gemma4_cuda_ext()
        assert cuda_ext is not None
        cuda_ext.qkv_norm_rope_bwd_exact(
            gq, gk, gv, q_c, k_c, v_c, qw_c, kw_c, cos_c, sin_c,
            dq_in, dk_in, dv_in, dqw_t, dkw_t, pdqw_t, pdkw_t,
            sgq[0], sgq[1], sgq[2], sgk[0], sgk[1], sgk[2], sgv[0], sgv[1], sgv[2],
            q_c.stride(0), q_c.stride(1), q_c.stride(2),
            k_c.stride(0), k_c.stride(1), k_c.stride(2),
            v_c.stride(0), v_c.stride(1), v_c.stride(2),
            cs_b, cos_c.stride(1), sin_b, sin_c.stride(1),
            b, s, h_q, h_kv, d, eps, k_eq_v, need_dw,
        )
        return (
            dq_in if need_dq else None,
            dk_in if need_dk else None,
            dv_in if need_dv else None,
            dqw_t if need_dqw else None,
            dkw_t if need_dkw else None,
            None, None, None, None,
        )


def can_use_fused_qkv_norm_rope(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor | None,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    if not (
        q_in.is_cuda
        and k_in.is_cuda
        and q_in.ndim == 4
        and k_in.ndim == 4
        and q_in.dtype == k_in.dtype == qw.dtype == kw.dtype == cos.dtype == sin.dtype == torch.bfloat16
        and not cos.requires_grad
        and not sin.requires_grad
        and _supports_sm90_cuda(q_in.device)
        and not torch.are_deterministic_algorithms_enabled()
    ):
        return False
    b, s, h_q, d = q_in.shape
    h_kv = k_in.shape[2]
    if not _can_use_cuda_qkv(h_q, h_kv, d, v_in is None):
        return False
    if k_in.shape[0] != b or k_in.shape[1] != s or k_in.shape[3] != d:
        return False
    if v_in is not None and (not v_in.is_cuda or v_in.dtype != torch.bfloat16 or v_in.shape != k_in.shape):
        return False
    if qw.shape != (d,) or kw.shape != (d,):
        return False
    return (
        cos.ndim == 3
        and sin.ndim == 3
        and cos.shape[0] in (1, b)
        and sin.shape[0] in (1, b)
        and cos.shape[1] == s
        and sin.shape[1] == s
        and cos.shape[2] == d
        and sin.shape[2] == d
        and get_gemma4_cuda_ext() is not None
    )


def gemma4_qkv_norm_rope(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor | None,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    *,
    out_bshd: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact SM90+ CUDA forward + single-pass cooperative backward QKV RMSNorm + RoPE + layout transform."""
    if can_use_fused_qkv_norm_rope(q_in, k_in, v_in, qw, kw, cos, sin):
        return _FusedGemma4QKVNormRoPE.apply(q_in, k_in, v_in, qw, kw, cos, sin, float(eps), bool(out_bshd))
    return _eager_qkv_norm_rope(q_in, k_in, v_in, qw, kw, cos, sin, float(eps), bool(out_bshd))


def warm_gemma4_qkv_norm_rope(
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    specs: tuple[tuple[int, int, int, bool, bool], ...] = (
        (16, 8, 256, False, False),
        (16, 2, 512, True, False),
    ),
) -> None:
    """Pre-compile bit-exact SM90+ CUDA QKV-Norm+RoPE forward & backward kernels (full-train and LoRA)."""
    if dtype != torch.bfloat16 or not _supports_sm90_cuda(device) or get_gemma4_cuda_ext() is None:
        return
    for h_q, h_kv, d, k_eq_v, out_bshd in sorted(set(specs)):
        if not _can_use_cuda_qkv(h_q, h_kv, d, k_eq_v):
            continue
        cos = torch.ones((1, 8, d), device=device, dtype=dtype)
        sin = torch.zeros((1, 8, d), device=device, dtype=dtype)
        for w_grad in (True, False):
            q = torch.zeros((1, 8, h_q, d), device=device, dtype=dtype, requires_grad=True)
            k = torch.zeros((1, 8, h_kv, d), device=device, dtype=dtype, requires_grad=True)
            v = None if k_eq_v else torch.zeros((1, 8, h_kv, d), device=device, dtype=dtype, requires_grad=True)
            qw = torch.ones((d,), device=device, dtype=dtype, requires_grad=w_grad)
            kw = torch.ones((d,), device=device, dtype=dtype, requires_grad=w_grad)
            qo, ko, vo = gemma4_qkv_norm_rope(q, k, v, qw, kw, cos, sin, 1e-6, out_bshd=out_bshd)
            inputs = [q, k] + ([] if v is None else [v]) + ([qw, kw] if w_grad else [])
            torch.autograd.grad((qo.sum() + ko.sum() + vo.sum()), inputs)
