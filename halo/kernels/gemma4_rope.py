"""Bit-exact Hopper/Blackwell PTX fused rotary position embedding for Gemma 4 (D=256 sliding and D=512 global heads)."""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl
from transformers.models.gemma4 import modeling_gemma4

from halo.env import env_flag

logger = logging.getLogger(__name__)

_PATCHED_ROPE_ATTR = "_halo_fused_gemma4_rope"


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


@triton.jit
def _bf16_add_rn(a, b):
    return tl.inline_asm_elementwise(
        "add.rn.bf16 $0, $1, $2;",
        "=h,h,h",
        args=[a, b],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _bf16_neg(a):
    return tl.inline_asm_elementwise(
        "xor.b16 $0, $1, 0x8000;",
        "=h,h",
        args=[a],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=1,
    )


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
        "S",
    ]
)
def _gemma4_rope_bf16_ptx_kernel(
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
    HEADS_PER_CTA: tl.constexpr,
    IS_BACKWARD: tl.constexpr,
):
    """Exact IEEE RTNE bf16 RoPE via SM90+ PTX ``mul.rn.bf16``/``add.rn.bf16`` (bit-identical to eager PyTorch)."""
    bs = tl.program_id(0).to(tl.int64)
    head_block = tl.program_id(1)
    b = bs // S
    s = bs % S

    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF_D

    cs_off = b * stride_cs_b + s * stride_cs_s
    sin_off = b * stride_sin_b + s * stride_sin_s
    c1 = tl.load(cos_ptr + cs_off + offs, mask=mask, other=0.0)
    c2 = tl.load(cos_ptr + cs_off + HALF_D + offs, mask=mask, other=0.0)
    s1 = tl.load(sin_ptr + sin_off + offs, mask=mask, other=0.0)
    s2 = tl.load(sin_ptr + sin_off + HALF_D + offs, mask=mask, other=0.0)

    x_bs = b * stride_x_b + s * stride_x_s
    y_bs = b * stride_y_b + s * stride_y_s

    # Process up to HEADS_PER_CTA heads per block to amortize cos/sin loads across GQA heads.
    h0 = head_block * HEADS_PER_CTA
    for dh in tl.static_range(HEADS_PER_CTA):
        h = h0 + dh
        m = mask & (h < H)
        x_base = x_ptr + x_bs + h.to(tl.int64) * stride_x_h
        y_base = y_ptr + y_bs + h.to(tl.int64) * stride_y_h
        x1 = tl.load(x_base + offs, mask=m, other=0.0)
        x2 = tl.load(x_base + HALF_D + offs, mask=m, other=0.0)
        if IS_BACKWARD:
            p1 = _bf16_mul_rn(x1, c1)
            q1 = _bf16_mul_rn(x2, s2)
            y1 = _bf16_add_rn(p1, q1)
            p2 = _bf16_mul_rn(x2, c2)
            q2 = _bf16_neg(_bf16_mul_rn(x1, s1))
            y2 = _bf16_add_rn(p2, q2)
        else:
            p1 = _bf16_mul_rn(x1, c1)
            q1 = _bf16_mul_rn(_bf16_neg(x2), s1)
            y1 = _bf16_add_rn(p1, q1)
            p2 = _bf16_mul_rn(x2, c2)
            q2 = _bf16_mul_rn(x1, s2)
            y2 = _bf16_add_rn(p2, q2)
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
    heads_per_cta = 4 if h >= 4 else (2 if h >= 2 else 1)
    num_warps = 4 if half_d <= 128 else 8
    grid = (b * s, triton.cdiv(h, heads_per_cta))
    _gemma4_rope_bf16_ptx_kernel[grid](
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
        HEADS_PER_CTA=heads_per_cta,
        IS_BACKWARD=is_backward,
        num_warps=num_warps,
    )
    return out


class _FusedGemma4RoPEFunction(torch.autograd.Function):
    """Bit-exact SM90+ PTX fused forward & backward RoPE eliminating ``CatArrayBatchedCopy`` and elementwise passes."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> torch.Tensor:
        cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
        sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()
        out = _run_rope_kernel(x, cos_c, sin_c, unsqueeze_dim, is_backward=False, out_dtype=torch.bfloat16)
        ctx.save_for_backward(cos_c, sin_c)
        ctx.unsqueeze_dim = unsqueeze_dim
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cos_c, sin_c = ctx.saved_tensors
        go = grad_out if grad_out.dtype == torch.bfloat16 else grad_out.to(torch.bfloat16)
        grad_x = _run_rope_kernel(
            go,
            cos_c,
            sin_c,
            ctx.unsqueeze_dim,
            is_backward=True,
            out_dtype=torch.bfloat16,
        )
        return grad_x, None, None, None


def _supports_ptx_bf16_rope(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 9


def fused_apply_rotary_pos_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> torch.Tensor:
    """Apply rotary position embeddings in one bit-exact SM90+ PTX pass on CUDA bf16, else fall back to eager."""
    if (
        not x.is_cuda
        or not cos.is_cuda
        or not sin.is_cuda
        or x.dtype != torch.bfloat16
        or cos.dtype != torch.bfloat16
        or sin.dtype != torch.bfloat16
        or cos.requires_grad
        or sin.requires_grad
        or unsqueeze_dim not in (1, 2)
        or not _supports_ptx_bf16_rope(x.device)
    ):
        return _eager_rope(x, cos, sin, unsqueeze_dim)
    x_c = x if x.stride(-1) == 1 else x.contiguous()
    cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
    sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()
    if _logical_strides(x_c, cos_c, sin_c, unsqueeze_dim) is None:
        return _eager_rope(x, cos, sin, unsqueeze_dim)
    return _FusedGemma4RoPEFunction.apply(x_c, cos_c, sin_c, unsqueeze_dim)


def warm_gemma4_rope_kernels(
    device: torch.device,
    dtype: torch.dtype,
    shapes: tuple[tuple[int, int], ...] = ((256, 16), (256, 8), (512, 16), (512, 2)),
) -> None:
    """Pre-compile bit-exact fused RoPE kernels at load time for all ``(head_dim, num_heads)`` pairs."""
    if (
        dtype != torch.bfloat16
        or not _supports_ptx_bf16_rope(device)
        or not env_flag("HALO_FUSED_GEMMA4_ROPE", True)
    ):
        return
    for head_dim, heads in sorted(set(shapes)):
        if head_dim < 2 or head_dim % 2 != 0 or heads < 1:
            continue
        x = torch.zeros((1, 4, heads, head_dim), device=device, dtype=dtype, requires_grad=True)
        cos = torch.ones((1, 4, head_dim), device=device, dtype=dtype)
        sin = torch.zeros((1, 4, head_dim), device=device, dtype=dtype)
        out = fused_apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=2)
        torch.autograd.grad(out.sum(), x)


def patch_gemma4_rope() -> bool:
    """Replace ``modeling_gemma4.apply_rotary_pos_emb`` with the bit-exact fused SM90+ PTX kernel (idempotent)."""
    if not env_flag("HALO_FUSED_GEMMA4_ROPE", True):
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
