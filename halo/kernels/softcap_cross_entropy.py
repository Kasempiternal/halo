"""Fused masked-token chunked linear cross-entropy with optional logit scaling and tanh softcapping. Compacts out
ignored tokens before projecting ``lm_head``, computes loss, token accuracy and in-place logit gradients in one Triton
pass per chunk, and skips the weight gradient when ``lm_head`` is frozen."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh as tl_tanh

from halo.kernels.fp32_matmul import mm_fp32
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# Cap each chunk's transient logits buffer at 1 GiB so wide vocabularies (202k+) fit on 80 GB GPUs at 32k seq.
_CHUNK_LOGITS_BUDGET_BYTES = 1024 * 1024 * 1024
_CE_BLOCK_SIZE = 4096


@triton.jit(do_not_specialize=["n_rows", "n_cols"])
def _softcap_ce_inplace_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    correct_ptr,
    n_rows,
    n_cols,
    stride_row,
    logit_scale,
    softcap,
    inv_softcap,
    inv_denom,
    HAS_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    target = tl.load(targets_ptr + row).to(tl.int64)
    row_ptr = logits_ptr + row * stride_row

    max_val = -float("inf")
    sum_exp = 0.0
    target_z = 0.0
    best_val = -float("inf")
    best_idx = tl.full((), -1, dtype=tl.int64)

    for off in range(0, n_cols, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        z = raw * logit_scale if HAS_SCALE else raw
        if HAS_SOFTCAP:
            z = tl_tanh(z * inv_softcap) * softcap
        z_masked = tl.where(mask, z, -float("inf"))

        block_max = tl.max(z_masked, axis=0)
        new_max = tl.maximum(max_val, block_max)
        sum_exp = sum_exp * tl.exp(max_val - new_max) + tl.sum(tl.where(mask, tl.exp(z_masked - new_max), 0.0), axis=0)
        max_val = new_max

        target_z += tl.sum(tl.where(mask & (cols == target), z, 0.0), axis=0)

        local_argmax = tl.argmax(z_masked, axis=0).to(tl.int64)
        is_better = block_max > best_val
        best_val = tl.where(is_better, block_max, best_val)
        best_idx = tl.where(is_better, off + local_argmax, best_idx)

    lse = max_val + tl.log(sum_exp)
    tl.store(loss_ptr + row, lse - target_z)
    tl.store(correct_ptr + row, (best_idx == target).to(tl.int32))

    for off in range(0, n_cols, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        scaled = raw * logit_scale if HAS_SCALE else raw
        if HAS_SOFTCAP:
            th = tl_tanh(scaled * inv_softcap)
            z = th * softcap
        else:
            th = 0.0
            z = scaled

        prob = tl.exp(z - lse)
        dz = tl.where(cols == target, prob - 1.0, prob) * inv_denom
        if HAS_SOFTCAP:
            dz = dz * (1.0 - th * th)
        if HAS_SCALE:
            dz = dz * logit_scale
        tl.store(row_ptr + cols, dz, mask=mask)


def _chunk_rows(n_valid: int, vocab_size: int, element_size: int) -> int:
    max_rows = max(128, _CHUNK_LOGITS_BUDGET_BYTES // max(1, vocab_size * max(1, element_size)))
    if max_rows >= 256:
        max_rows = (max_rows // 64) * 64
    return min(n_valid, max_rows)


def _eager_masked_softcap_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    logit_scale: float | None,
    softcap: float | None,
    num_items_in_batch: torch.Tensor | int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    h_shift = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
    t_shift = labels[:, 1:].reshape(-1)
    valid_mask = t_shift != LABEL_IGNORE_INDEX
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        zero = hidden.sum() * 0.0
        return zero.float(), hidden.new_zeros((), dtype=torch.float32)

    h_valid = h_shift[valid_mask]
    t_valid = t_shift[valid_mask]
    logits = F.linear(h_valid, weight)
    if logit_scale is not None:
        logits = logits * logit_scale
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    loss_sum = F.cross_entropy(logits.float(), t_valid, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")
    denom = float(num_items_in_batch) if num_items_in_batch is not None else float(n_valid)
    loss = loss_sum / max(denom, 1.0)
    with torch.no_grad():
        acc = (logits.argmax(dim=-1) == t_valid).float().mean()
    return loss, acc


class _FusedMaskedSoftcapCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        logit_scale: float | None,
        softcap: float | None,
        num_items_in_batch: torch.Tensor | int | None,
    ):
        h_shift = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
        t_shift = labels[:, 1:].reshape(-1)
        valid_idx = torch.nonzero(t_shift != LABEL_IGNORE_INDEX, as_tuple=False).squeeze(-1)
        n_valid = valid_idx.numel()

        if n_valid == 0:
            loss_zero = hidden.new_zeros((), dtype=torch.float32)
            acc_zero = hidden.new_zeros((), dtype=torch.float32)
            ctx.save_for_backward(valid_idx, hidden.new_empty(0), hidden.new_empty(0))
            ctx.h_shape = hidden.shape
            ctx.w_shape = weight.shape
            ctx.h_dtype = hidden.dtype
            ctx.w_dtype = weight.dtype
            ctx.has_dh = ctx.needs_input_grad[0]
            ctx.has_dw = ctx.needs_input_grad[1]
            ctx.mark_non_differentiable(acc_zero)
            return loss_zero, acc_zero

        h_valid = h_shift.index_select(0, valid_idx).contiguous()
        t_valid = t_shift.index_select(0, valid_idx).contiguous()

        denom = float(num_items_in_batch) if num_items_in_batch is not None else float(n_valid)
        inv_denom = 1.0 / max(denom, 1.0)

        needs_h = ctx.needs_input_grad[0]
        needs_w = ctx.needs_input_grad[1]
        dh_valid = torch.empty_like(h_valid) if needs_h else None
        dw = torch.zeros_like(weight, dtype=torch.float32) if needs_w else None

        has_scale = logit_scale is not None and logit_scale != 1.0
        has_softcap = softcap is not None and softcap > 0.0
        scale_val = float(logit_scale) if has_scale else 1.0
        cap_val = float(softcap) if has_softcap else 1.0
        inv_cap_val = 1.0 / cap_val

        vocab_size = weight.shape[0]
        chunk = _chunk_rows(n_valid, vocab_size, h_valid.element_size())
        loss_sum = hidden.new_zeros((), dtype=torch.float32)
        correct_sum = hidden.new_zeros((), dtype=torch.int64)

        for start in range(0, n_valid, chunk):
            end = min(start + chunk, n_valid)
            hc = h_valid[start:end]
            tc = t_valid[start:end]
            rows = end - start

            logits_c = torch.matmul(hc, weight.t())
            row_loss = torch.empty((rows,), device=hidden.device, dtype=torch.float32)
            row_correct = torch.empty((rows,), device=hidden.device, dtype=torch.int32)
            _softcap_ce_inplace_kernel[(rows,)](
                logits_c,
                tc,
                row_loss,
                row_correct,
                rows,
                vocab_size,
                logits_c.stride(0),
                scale_val,
                cap_val,
                inv_cap_val,
                inv_denom,
                HAS_SCALE=has_scale,
                HAS_SOFTCAP=has_softcap,
                BLOCK_SIZE=_CE_BLOCK_SIZE,
                num_warps=8,
            )
            loss_sum = loss_sum + row_loss.sum()
            correct_sum = correct_sum + row_correct.sum()

            if needs_h:
                torch.matmul(logits_c, weight, out=dh_valid[start:end])
            if needs_w:
                mm_fp32(logits_c.t(), hc, out=dw)

        loss = loss_sum * inv_denom
        acc = correct_sum.float() / float(n_valid)

        empty = hidden.new_empty(0)
        ctx.save_for_backward(valid_idx, dh_valid if needs_h else empty, dw if needs_w else empty)
        ctx.h_shape = hidden.shape
        ctx.w_shape = weight.shape
        ctx.h_dtype = hidden.dtype
        ctx.w_dtype = weight.dtype
        ctx.has_dh = needs_h
        ctx.has_dw = needs_w
        ctx.mark_non_differentiable(acc)
        return loss, acc

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        valid_idx, dh_valid, dw = ctx.saved_tensors
        grad_h = None
        grad_w = None
        if ctx.has_dh:
            batch, seq, hidden = ctx.h_shape
            grad_h = torch.zeros((batch, seq, hidden), device=valid_idx.device, dtype=ctx.h_dtype)
            if valid_idx.numel() > 0:
                scaled = dh_valid * grad_loss.to(dh_valid.dtype)
                shift_seq = seq - 1
                flat_idx = (valid_idx // shift_seq) * seq + (valid_idx % shift_seq)
                grad_h.view(-1, hidden).index_copy_(0, flat_idx, scaled)
        if ctx.has_dw:
            if valid_idx.numel() > 0:
                grad_w = (dw * grad_loss.float()).to(ctx.w_dtype)
            else:
                grad_w = torch.zeros(ctx.w_shape, device=valid_idx.device, dtype=ctx.w_dtype)
        return grad_h, grad_w, None, None, None, None


def fused_masked_softcap_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    logit_scale: float | None = None,
    softcap: float | None = None,
    num_items_in_batch: torch.Tensor | int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Next-token CE loss and token accuracy over non-ignored positions of ``hidden [B, S, H]`` against ``weight [V, H]``
    under ``softcap(logit_scale * (hidden @ weight.T))``, never materializing full ``[B, S, V]`` logits."""
    if not hidden.is_cuda or not weight.is_cuda:
        return _eager_masked_softcap_ce(hidden, weight, labels, logit_scale, softcap, num_items_in_batch)
    return _FusedMaskedSoftcapCE.apply(hidden, weight, labels, logit_scale, softcap, num_items_in_batch)


def warm_softcap_ce_kernel(
    device: torch.device,
    dtype: torch.dtype,
    *,
    has_scale: bool = True,
    has_softcap: bool = True,
) -> None:
    """Compile the softcapped CE Triton binary at load so no first-step compilation stalls a training launch."""
    if device.type != "cuda":
        return
    logits = torch.zeros((2, 64), device=device, dtype=dtype)
    targets = torch.zeros((2,), device=device, dtype=torch.long)
    row_loss = torch.empty((2,), device=device, dtype=torch.float32)
    row_correct = torch.empty((2,), device=device, dtype=torch.int32)
    _softcap_ce_inplace_kernel[(2,)](
        logits,
        targets,
        row_loss,
        row_correct,
        2,
        64,
        logits.stride(0),
        0.5 if has_scale else 1.0,
        20.0 if has_softcap else 1.0,
        0.05 if has_softcap else 1.0,
        0.5,
        HAS_SCALE=has_scale,
        HAS_SOFTCAP=has_softcap,
        BLOCK_SIZE=_CE_BLOCK_SIZE,
        num_warps=8,
    )
