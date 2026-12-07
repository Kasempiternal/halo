"""Fused masked-token chunked linear cross-entropy with optional logit scaling, tanh softcapping, and zero-copy
16-aligned vocab splitting so unaligned vocabularies (e.g. Inkling 2's 200058) stay on Hopper SM90 tensor cores."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh as tl_tanh

from halo.kernels.fp32_matmul import mm_fp32
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# Cap each chunk's transient logits buffer at 512 MiB so wide vocabularies (200k+) stay tight on 80 GB GPUs.
_CHUNK_LOGITS_BUDGET_BYTES = 512 * 1024 * 1024
_CE_BLOCK_SIZE = 4096
_ALIGN_COLS = 16


@triton.jit(do_not_specialize=["n_rows"])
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
    row_ptr = logits_ptr + row * stride_row.to(tl.int64)

    target_valid = (target >= 0) & (target < n_cols)
    target_i32 = tl.where(target_valid, target, -1).to(tl.int32)
    raw_t = tl.load(row_ptr + target, mask=target_valid, other=0.0).to(tl.float32)
    target_z = raw_t * logit_scale if HAS_SCALE else raw_t
    if HAS_SOFTCAP:
        target_z = tl_tanh(target_z * inv_softcap) * softcap

    max_val = -float("inf")
    sum_exp = 0.0
    best_val = -float("inf")
    best_idx = tl.full((), -1, dtype=tl.int64)
    n_full = (n_cols // BLOCK_SIZE) * BLOCK_SIZE
    lane = tl.arange(0, BLOCK_SIZE)

    for off in range(0, n_full, BLOCK_SIZE):
        raw = tl.load(row_ptr + off + lane).to(tl.float32)
        z = raw * logit_scale if HAS_SCALE else raw
        if HAS_SOFTCAP:
            z = tl_tanh(z * inv_softcap) * softcap

        block_max, local_argmax = tl.max(z, axis=0, return_indices=True)
        new_max = tl.maximum(max_val, block_max)
        sum_exp = sum_exp * tl.exp(max_val - new_max) + tl.sum(tl.exp(z - new_max), axis=0)
        max_val = new_max

        is_better = block_max > best_val
        best_val = tl.where(is_better, block_max, best_val)
        best_idx = tl.where(is_better, off + local_argmax.to(tl.int64), best_idx)

    if n_full < n_cols:
        cols = n_full + lane
        mask = cols < n_cols
        raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        z = raw * logit_scale if HAS_SCALE else raw
        if HAS_SOFTCAP:
            z = tl_tanh(z * inv_softcap) * softcap
        z_masked = tl.where(mask, z, -float("inf"))

        block_max, local_argmax = tl.max(z_masked, axis=0, return_indices=True)
        new_max = tl.maximum(max_val, block_max)
        sum_exp = sum_exp * tl.exp(max_val - new_max) + tl.sum(tl.where(mask, tl.exp(z_masked - new_max), 0.0), axis=0)
        max_val = new_max

        is_better = block_max > best_val
        best_val = tl.where(is_better, block_max, best_val)
        best_idx = tl.where(is_better, n_full + local_argmax.to(tl.int64), best_idx)

    lse = max_val + tl.log(sum_exp)
    tl.store(loss_ptr + row, lse - target_z)
    tl.store(correct_ptr + row, (best_idx == target).to(tl.int32))
    tl.debug_barrier()

    for off in range(0, n_full, BLOCK_SIZE):
        cols = off + lane
        raw = tl.load(row_ptr + cols).to(tl.float32)
        scaled = raw * logit_scale if HAS_SCALE else raw
        if HAS_SOFTCAP:
            th = tl_tanh(scaled * inv_softcap)
            z = th * softcap
        else:
            th = 0.0
            z = scaled

        prob = tl.exp(z - lse)
        dz = tl.where(cols == target_i32, prob - 1.0, prob) * inv_denom
        if HAS_SOFTCAP:
            dz = dz * (1.0 - th * th)
        if HAS_SCALE:
            dz = dz * logit_scale
        tl.store(row_ptr + cols, dz)

    if n_full < n_cols:
        cols = n_full + lane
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
        dz = tl.where(cols == target_i32, prob - 1.0, prob) * inv_denom
        if HAS_SOFTCAP:
            dz = dz * (1.0 - th * th)
        if HAS_SCALE:
            dz = dz * logit_scale
        tl.store(row_ptr + cols, dz, mask=mask)


def _chunk_rows(n_valid: int, stride_cols: int, element_size: int) -> int:
    max_rows = max(128, _CHUNK_LOGITS_BUDGET_BYTES // max(1, stride_cols * max(1, element_size)))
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
    logits = F.linear(h_valid, weight).float()
    if logit_scale is not None:
        logits = logits * logit_scale
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    loss_sum = F.cross_entropy(logits, t_valid, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")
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
        precomputed_valid_idx: torch.Tensor | None = None,
    ):
        h_shift = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
        t_shift = labels[:, 1:].reshape(-1)
        valid_idx = (
            precomputed_valid_idx
            if precomputed_valid_idx is not None
            else torch.nonzero(t_shift != LABEL_IGNORE_INDEX, as_tuple=False).squeeze(-1)
        )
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
        # Zero-copy 16-aligned vocab split keeps main GEMM on SM90 WGMMA (align16) and row strides 16-element aligned.
        split_tail = vocab_size >= _ALIGN_COLS and vocab_size % _ALIGN_COLS != 0 and h_valid.dtype == torch.bfloat16
        v_aligned = (vocab_size // _ALIGN_COLS) * _ALIGN_COLS if split_tail else vocab_size
        stride_cols = ((vocab_size + _ALIGN_COLS - 1) // _ALIGN_COLS) * _ALIGN_COLS if split_tail else vocab_size
        w_main = weight[:v_aligned] if split_tail else weight
        w_tail = weight[v_aligned:] if split_tail else None

        chunk = _chunk_rows(n_valid, stride_cols, h_valid.element_size())
        loss_sum = hidden.new_zeros((), dtype=torch.float32)
        correct_sum = hidden.new_zeros((), dtype=torch.int64)

        logits_buf = torch.empty((chunk, stride_cols), device=hidden.device, dtype=h_valid.dtype)
        loss_buf = torch.empty((chunk,), device=hidden.device, dtype=torch.float32)
        correct_buf = torch.empty((chunk,), device=hidden.device, dtype=torch.int32)

        for start in range(0, n_valid, chunk):
            end = min(start + chunk, n_valid)
            hc = h_valid[start:end]
            tc = t_valid[start:end]
            rows = end - start

            logits_c = logits_buf[:rows]
            row_loss = loss_buf[:rows]
            row_correct = correct_buf[:rows]
            if split_tail:
                torch.mm(hc, w_main.t(), out=logits_c[:, :v_aligned])
                torch.mm(hc, w_tail.t(), out=logits_c[:, v_aligned:vocab_size])
            else:
                torch.mm(hc, weight.t(), out=logits_c)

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
                dh_c = dh_valid[start:end]
                if split_tail:
                    torch.mm(logits_c[:, :v_aligned], w_main, out=dh_c)
                    dh_c.addmm_(logits_c[:, v_aligned:vocab_size], w_tail)
                else:
                    torch.mm(logits_c, weight, out=dh_c)
            if needs_w:
                mm_fp32(logits_c[:, :vocab_size].t(), hc, out=dw)

        del logits_buf, loss_buf, correct_buf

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
        return grad_h, grad_w, None, None, None, None, None


def fused_masked_softcap_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    logit_scale: float | None = None,
    softcap: float | None = None,
    num_items_in_batch: torch.Tensor | int | None = None,
    valid_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Next-token CE loss and token accuracy over non-ignored positions of ``hidden [B, S, H]`` against ``weight [V, H]``
    under ``softcap(logit_scale * (hidden @ weight.T))``, never materializing full ``[B, S, V]`` logits."""
    # Guard fp16 against in-place gradient underflow when inv_denom is small (e.g., 16k-32k tokens).
    if not hidden.is_cuda or not weight.is_cuda or hidden.dtype == torch.float16 or hidden.dtype != weight.dtype:
        return _eager_masked_softcap_ce(hidden, weight, labels, logit_scale, softcap, num_items_in_batch)
    return _FusedMaskedSoftcapCE.apply(hidden, weight, labels, logit_scale, softcap, num_items_in_batch, valid_idx)


def warm_softcap_ce_kernel(
    device: torch.device,
    dtype: torch.dtype,
    *,
    has_scale: bool = False,
    has_softcap: bool = True,
    vocab_size: int | None = None,
) -> None:
    """Compile the softcapped CE Triton binary at load so no first-step compilation stalls a training launch."""
    if device.type != "cuda" or dtype == torch.float16:
        return
    # Match Triton's divisibility-by-16 specialization key on both n_cols and stride_row without allocating [2, V].
    unaligned = vocab_size is not None and vocab_size % _ALIGN_COLS != 0
    warm_cols = 65 if unaligned else 64
    warm_stride = 80 if (unaligned and dtype == torch.bfloat16) else warm_cols
    logits = torch.zeros((2, warm_stride), device=device, dtype=dtype)
    targets = torch.zeros((2,), device=device, dtype=torch.long)
    row_loss = torch.empty((2,), device=device, dtype=torch.float32)
    row_correct = torch.empty((2,), device=device, dtype=torch.int32)
    _softcap_ce_inplace_kernel[(2,)](
        logits,
        targets,
        row_loss,
        row_correct,
        2,
        warm_cols,
        logits.stride(0),
        0.5 if has_scale else 1.0,
        30.0 if has_softcap else 1.0,
        1.0 / 30.0 if has_softcap else 1.0,
        0.5,
        HAS_SCALE=has_scale,
        HAS_SOFTCAP=has_softcap,
        BLOCK_SIZE=_CE_BLOCK_SIZE,
        num_warps=8,
    )
