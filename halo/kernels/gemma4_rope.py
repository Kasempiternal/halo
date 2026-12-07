"""Fused Triton rotary position embedding for Gemma 4 (D=256 sliding and D=512 global heads)."""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl
from transformers.models.gemma4 import modeling_gemma4

from halo.env import env_flag

logger = logging.getLogger(__name__)

_PATCHED_ROPE_ATTR = "_halo_fused_gemma4_rope"


@triton.jit(
    do_not_specialize=[
        "stride_x_b",
        "stride_x_s",
        "stride_x_h",
        "stride_y_b",
        "stride_y_s",
        "stride_y_h",
        "stride_cs_b",
        "stride_cs_s",
        "stride_sin_b",
        "stride_sin_s",
    ]
)
def _gemma4_rope_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    y_ptr,
    stride_x_b,
    stride_x_s,
    stride_x_h,
    stride_y_b,
    stride_y_s,
    stride_y_h,
    stride_cs_b,
    stride_cs_s,
    stride_sin_b,
    stride_sin_s,
    S,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    IS_BACKWARD: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    head_block = tl.program_id(1)
    b = bs // S
    s = bs % S

    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF_D

    cs_off = b * stride_cs_b + s * stride_cs_s
    sin_off = b * stride_sin_b + s * stride_sin_s
    c1 = tl.load(cos_ptr + cs_off + offs, mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(cos_ptr + cs_off + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + sin_off + offs, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_ptr + sin_off + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)

    x_bs = b * stride_x_b + s * stride_x_s
    y_bs = b * stride_y_b + s * stride_y_s
    out_dtype = y_ptr.dtype.element_ty

    # Each block processes up to 4 heads to amortize cos/sin loads across GQA query/key heads.
    h0 = head_block * 4
    for dh in tl.static_range(4):
        h = h0 + dh
        h_valid = h < H
        m = mask & h_valid
        x_base = x_ptr + x_bs + h.to(tl.int64) * stride_x_h
        y_base = y_ptr + y_bs + h.to(tl.int64) * stride_y_h
        x1 = tl.load(x_base + offs, mask=m, other=0.0).to(tl.float32)
        x2 = tl.load(x_base + HALF_D + offs, mask=m, other=0.0).to(tl.float32)
        if IS_BACKWARD:
            p1 = (x1 * c1).to(out_dtype).to(tl.float32)
            q1 = (x2 * s2).to(out_dtype).to(tl.float32)
            y1 = (p1 + q1).to(out_dtype)
            p2 = (x2 * c2).to(out_dtype).to(tl.float32)
            q2 = -(x1 * s1).to(out_dtype).to(tl.float32)
            y2 = (p2 + q2).to(out_dtype)
        else:
            p1 = (x1 * c1).to(out_dtype).to(tl.float32)
            q1 = ((-x2) * s1).to(out_dtype).to(tl.float32)
            y1 = (p1 + q1).to(out_dtype)
            p2 = (x2 * c2).to(out_dtype).to(tl.float32)
            q2 = (x1 * s2).to(out_dtype).to(tl.float32)
            y2 = (p2 + q2).to(out_dtype)
        tl.store(y_base + offs, y1, mask=m)
        tl.store(y_base + HALF_D + offs, y2, mask=m)


def _eager_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> torch.Tensor:
    cos_u = cos.unsqueeze(unsqueeze_dim)
    sin_u = sin.unsqueeze(unsqueeze_dim)
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return (x * cos_u) + (rot * sin_u)


def _logical_strides(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int
) -> tuple[int, int, int, tuple[int, int, int], int, int, int, int] | None:
    if x.ndim != 4 or cos.ndim != 3 or sin.ndim != 3:
        return None
    if x.stride(-1) != 1 or cos.stride(-1) != 1 or sin.stride(-1) != 1:
        return None
    d = x.shape[-1]
    if d < 2 or d % 2 != 0:
        return None
    if unsqueeze_dim == 2:
        b, s, h, _ = x.shape
        sx_b, sx_s, sx_h = x.stride(0), x.stride(1), x.stride(2)
    elif unsqueeze_dim == 1:
        b, h, s, _ = x.shape
        sx_b, sx_h, sx_s = x.stride(0), x.stride(1), x.stride(2)
    else:
        return None
    if cos.shape[-1] != d or sin.shape[-1] != d or cos.shape[1] != s or sin.shape[1] != s:
        return None
    if cos.shape[0] not in (1, b) or sin.shape[0] not in (1, b):
        return None
    cs_b = 0 if cos.shape[0] == 1 else cos.stride(0)
    sin_b = 0 if sin.shape[0] == 1 else sin.stride(0)
    return b, s, h, (sx_b, sx_s, sx_h), cs_b, cos.stride(1), sin_b, sin.stride(1)


def _run_rope_kernel(
    tensor: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int,
    *,
    is_backward: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    geom = _logical_strides(tensor, cos, sin, unsqueeze_dim)
    if geom is None:
        tensor = tensor.contiguous()
        geom = _logical_strides(tensor, cos, sin, unsqueeze_dim)
        if geom is None:
            raise ValueError(f"Unsupported RoPE shapes: x={tensor.shape}, cos={cos.shape}, dim={unsqueeze_dim}")
    b, s, h, (sx_b, sx_s, sx_h), cs_b, cs_s, sin_b, sin_s = geom
    d = tensor.shape[-1]
    half_d = d // 2
    out = torch.empty(tensor.shape, device=tensor.device, dtype=out_dtype)
    if b == 0 or s == 0 or h == 0:
        return out
    if unsqueeze_dim == 2:
        sy_b, sy_s, sy_h = out.stride(0), out.stride(1), out.stride(2)
    else:
        sy_b, sy_h, sy_s = out.stride(0), out.stride(1), out.stride(2)
    block_half = max(16, triton.next_power_of_2(half_d))
    num_warps = 4 if half_d <= 128 else 8
    grid = (b * s, triton.cdiv(h, 4))
    _gemma4_rope_kernel[grid](
        tensor,
        cos,
        sin,
        out,
        sx_b,
        sx_s,
        sx_h,
        sy_b,
        sy_s,
        sy_h,
        cs_b,
        cs_s,
        sin_b,
        sin_s,
        s,
        H=h,
        HALF_D=half_d,
        BLOCK_HALF=block_half,
        IS_BACKWARD=is_backward,
        num_warps=num_warps,
    )
    return out


class _FusedGemma4RoPEFunction(torch.autograd.Function):
    """Exact fused forward & backward RoPE avoiding intermediate copies of ``x * cos`` and ``rotate_half``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> torch.Tensor:
        cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
        sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()
        out_dtype = torch.promote_types(x.dtype, cos_c.dtype)
        out = _run_rope_kernel(x, cos_c, sin_c, unsqueeze_dim, is_backward=False, out_dtype=out_dtype)
        ctx.save_for_backward(cos_c, sin_c)
        ctx.unsqueeze_dim = unsqueeze_dim
        ctx.in_dtype = x.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cos_c, sin_c = ctx.saved_tensors
        grad_x = _run_rope_kernel(
            grad_out,
            cos_c,
            sin_c,
            ctx.unsqueeze_dim,
            is_backward=True,
            out_dtype=ctx.in_dtype,
        )
        return grad_x, None, None, None


def fused_apply_rotary_pos_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> torch.Tensor:
    """Apply rotary position embeddings in one fused Triton pass when on CUDA and shapes match."""
    if not x.is_cuda or not cos.is_cuda or not sin.is_cuda or cos.requires_grad or sin.requires_grad or unsqueeze_dim not in (1, 2):
        return _eager_rope(x, cos, sin, unsqueeze_dim)
    x_c = x if x.stride(-1) == 1 else x.contiguous()
    cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
    sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()
    if _logical_strides(x_c, cos_c, sin_c, unsqueeze_dim) is None:
        return _eager_rope(x, cos, sin, unsqueeze_dim)
    return _FusedGemma4RoPEFunction.apply(x_c, cos_c, sin_c, unsqueeze_dim)


def warm_gemma4_rope_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Pre-compile fused RoPE kernels for sliding (D=256) and global (D=512) heads."""
    if device.type != "cuda" or not env_flag("HALO_FUSED_GEMMA4_ROPE", False):
        return
    for head_dim, heads in ((256, 16), (256, 8), (512, 16), (512, 2)):
        x = torch.zeros((1, 4, heads, head_dim), device=device, dtype=dtype, requires_grad=True)
        cos = torch.ones((1, 4, head_dim), device=device, dtype=dtype)
        sin = torch.zeros((1, 4, head_dim), device=device, dtype=dtype)
        out = fused_apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=2)
        torch.autograd.grad(out.sum(), x)


def patch_gemma4_rope() -> bool:
    """Replace ``modeling_gemma4.apply_rotary_pos_emb`` with the single-pass fused Triton kernel (idempotent)."""
    if not env_flag("HALO_FUSED_GEMMA4_ROPE", False):
        return False
    orig = getattr(modeling_gemma4, "apply_rotary_pos_emb", None)
    if orig is None:
        return False
    if getattr(orig, _PATCHED_ROPE_ATTR, False):
        return True

    def wrapped_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1) -> torch.Tensor:
        return fused_apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=unsqueeze_dim)

    setattr(wrapped_rope, _PATCHED_ROPE_ATTR, True)
    modeling_gemma4.apply_rotary_pos_emb = wrapped_rope
    return True
