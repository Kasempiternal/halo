"""Sync-free sparse in-place tied embedding + lm_head gradient accumulation (drops 1.48 GB zero-fill + dense add)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag

TiedEmbedWeightKey = tuple[int, tuple[int, ...], torch.dtype]
# Maps (data_ptr, shape, dtype) -> stashed lm_head grad_w for the active backward pass (fail-closed single-use slot).
_tied_embed_grad_slots: dict[TiedEmbedWeightKey, torch.Tensor | None] = {}
_BLOCK_H = 256


def tied_embed_weight_key(weight: torch.Tensor) -> TiedEmbedWeightKey:
    """Stable storage identity key for a tied unsharded embedding/lm_head weight during one active backward pass."""
    return (weight.data_ptr(), tuple(weight.shape), weight.dtype)


@triton.jit(do_not_specialize=["n_tokens", "embed_scale"])
def _sparse_embed_add_sorted_kernel(
    dw_ptr,
    sorted_ids_ptr,
    order_ptr,
    grad_out_ptr,
    n_tokens,
    embed_scale,
    PADDING_IDX: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Sync-free atomic-free sparse add into ``dw_ptr``: only the run head of each sorted token ID executes."""
    pos = tl.program_id(0).to(tl.int64)
    cblk = tl.program_id(1).to(tl.int64)
    n_tok = n_tokens.to(tl.int64)
    if pos >= n_tok:
        return
    tok_id = tl.load(sorted_ids_ptr + pos).to(tl.int64)
    prev_pos = tl.where(pos > 0, pos - 1, pos)
    prev_id = tl.load(sorted_ids_ptr + prev_pos).to(tl.int64)
    is_dup = (pos > 0) & (prev_id == tok_id)
    if is_dup:
        return
    if HAS_PADDING:
        is_pad = tok_id == PADDING_IDX
        if is_pad:
            return

    cols = cblk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    cur = pos
    while cur < n_tok:
        cur_id = tl.load(sorted_ids_ptr + cur).to(tl.int64)
        if cur_id != tok_id:
            cur = n_tok
        else:
            src_row = tl.load(order_ptr + cur).to(tl.int64)
            g = tl.load(grad_out_ptr + src_row * H + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_SCALE:
                g = (g * embed_scale).to(grad_out_ptr.dtype.element_ty).to(tl.float32)
            acc += g
            cur += 1

    g_rounded = acc.to(dw_ptr.dtype.element_ty).to(tl.float32)
    base = tl.load(dw_ptr + tok_id * H + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(dw_ptr + tok_id * H + cols, (base + g_rounded).to(dw_ptr.dtype.element_ty), mask=mask)


def is_tied_embed_weight_registered(weight: torch.Tensor) -> bool:
    """Return True when ``weight`` was registered by :func:`tied_scaled_embedding` in the current forward pass."""
    return tied_embed_weight_key(weight) in _tied_embed_grad_slots


def try_stash_tied_lm_head_grad(weight_key: TiedEmbedWeightKey, grad_w: torch.Tensor) -> bool:
    """Stash ``grad_w`` for in-place sparse merge by :func:`tied_scaled_embedding` backward.

    Fail-closed: returns False (leaving standard autograd accumulation intact) if the slot is absent or already filled.
    """
    if weight_key not in _tied_embed_grad_slots or _tied_embed_grad_slots[weight_key] is not None:
        return False
    _tied_embed_grad_slots[weight_key] = grad_w
    return True


def clear_tied_embed_grad_slots() -> None:
    """Drop any unconsumed stashed lm_head grads (e.g. after an aborted forward/backward)."""
    _tied_embed_grad_slots.clear()


class _TiedSparseGradEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input_ids: torch.Tensor,
        weight: torch.Tensor,
        padding_idx: int | None,
        embed_scale: float | None,
    ) -> torch.Tensor:
        out = F.embedding(input_ids, weight, padding_idx=padding_idx)
        if embed_scale is not None:
            out = out * embed_scale
        w_key = tied_embed_weight_key(weight)
        _tied_embed_grad_slots[w_key] = None
        ctx.save_for_backward(input_ids)
        ctx.w_key = w_key
        ctx.w_shape = weight.shape
        ctx.w_dtype = weight.dtype
        ctx.padding_idx = -1 if padding_idx is None else int(padding_idx)
        ctx.has_padding = padding_idx is not None
        ctx.embed_scale = 1.0 if embed_scale is None else float(embed_scale)
        ctx.has_scale = embed_scale is not None
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (input_ids,) = ctx.saved_tensors
        stashed_dw = _tied_embed_grad_slots.pop(ctx.w_key, None)
        if not ctx.needs_input_grad[1]:
            return None, None, None, None

        vocab_size, hidden = ctx.w_shape
        flat_ids = input_ids.reshape(-1)
        flat_g = grad_out.reshape(-1, hidden)
        if not flat_g.is_contiguous():
            flat_g = flat_g.contiguous()

        if (
            stashed_dw is not None
            and stashed_dw.is_cuda
            and stashed_dw.is_contiguous()
            and stashed_dw.shape == ctx.w_shape
            and stashed_dw.dtype == ctx.w_dtype
            and flat_ids.numel() > 0
        ):
            n_tokens = int(flat_ids.numel())
            order = torch.argsort(flat_ids)
            sorted_ids = flat_ids.index_select(0, order)
            _sparse_embed_add_sorted_kernel[(n_tokens, triton.cdiv(hidden, _BLOCK_H))](
                stashed_dw,
                sorted_ids,
                order,
                flat_g,
                n_tokens,
                ctx.embed_scale,
                PADDING_IDX=ctx.padding_idx,
                HAS_PADDING=ctx.has_padding,
                HAS_SCALE=ctx.has_scale,
                H=hidden,
                BLOCK_H=_BLOCK_H,
                num_warps=4,
            )
            return None, stashed_dw, None, None

        g_scaled = (flat_g * ctx.embed_scale).to(ctx.w_dtype) if ctx.has_scale else flat_g.to(ctx.w_dtype)
        grad_w = torch.ops.aten.embedding_dense_backward(
            g_scaled.view(*input_ids.shape, hidden),
            input_ids,
            vocab_size,
            ctx.padding_idx,
            False,
        )
        if stashed_dw is not None:
            grad_w = stashed_dw + grad_w
        return None, grad_w, None, None


def tied_scaled_embedding(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    *,
    padding_idx: int | None = None,
    embed_scale: float | None = None,
) -> torch.Tensor:
    """Bit-exact scaled embedding that merges its sparse backward directly into ``lm_head``'s ``dW`` buffer."""
    if (
        input_ids.is_cuda
        and weight.is_cuda
        and weight.requires_grad
        and weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and torch.is_grad_enabled()
        and not torch.are_deterministic_algorithms_enabled()
        and env_flag("HALO_SPARSE_TIED_EMBED_GRAD", True)
    ):
        return _TiedSparseGradEmbedding.apply(input_ids, weight, padding_idx, embed_scale)
    out = F.embedding(input_ids, weight, padding_idx=padding_idx)
    return out * embed_scale if embed_scale is not None else out


def warm_tied_embed_grad(hidden_size: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
    """Pre-compile the sync-free sparse tied embedding backward kernel at load time."""
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return
    dw = torch.zeros((32, hidden_size), device=device, dtype=dtype)
    ids = torch.arange(16, device=device, dtype=torch.long)
    g = torch.zeros((16, hidden_size), device=device, dtype=dtype)
    for has_pad in (True, False):
        _sparse_embed_add_sorted_kernel[(16, triton.cdiv(hidden_size, _BLOCK_H))](
            dw,
            ids,
            ids,
            g,
            16,
            float(hidden_size**0.5),
            PADDING_IDX=0 if has_pad else -1,
            HAS_PADDING=has_pad,
            HAS_SCALE=True,
            H=hidden_size,
            BLOCK_H=_BLOCK_H,
            num_warps=4,
        )
