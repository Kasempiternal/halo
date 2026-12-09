"""Fused compacted masked-token RMSNorm + softcapped linear cross-entropy for large vocabularies.

Compacts out ignored tokens before final RMSNorm and ``lm_head`` projection, dispatches SM90+ 128-bit streaming CUDA
or Triton in-place softcap CE with zero host syncs, and falls back to exact Cut Cross-Entropy under tight VRAM."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import log1p as tl_log1p
from triton.language.extra.libdevice import tanh as tl_tanh

from halo.env import env_flag, env_non_negative_int
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.softcap_ce_cuda import get_softcap_ce_cuda_ext

_DEFAULT_CE_BLOCK_SIZE = 4096
_DEFAULT_CE_NUM_WARPS = 8
_TIGHT_VRAM_BYTES = 12 * 1024 * 1024 * 1024
_SCALE_CAST_BLOCK_SIZE = 4096

_sm_count_cache: dict[int, int] = {}
_valid_idx_streams: dict[int, torch.cuda.Stream] = {}
_valid_idx_in_slots: dict[int, list] = {}
_valid_idx_out_slots: dict[int, list[list]] = {}
_early_lm_head_rs_hooks: dict[int, Callable[[torch.Tensor], bool]] = {}


def register_early_lm_head_rs_hook(weight_owner_id: int, callback: Callable[[torch.Tensor], bool]) -> None:
    """Register a sharding-agnostic early ``lm_head`` grad hook keyed by ``id(lm_head.weight)``."""
    _early_lm_head_rs_hooks[weight_owner_id] = callback


def unregister_early_lm_head_rs_hook(weight_owner_id: int) -> None:
    """Remove any registered early ``lm_head`` grad hook for ``weight_owner_id``."""
    _early_lm_head_rs_hooks.pop(weight_owner_id, None)


def clear_early_lm_head_rs_hooks() -> None:
    """Clear all registered early ``lm_head`` grad hooks."""
    _early_lm_head_rs_hooks.clear()


def _persistent_dw_grid(device: torch.device, numel: int, block_size: int = _SCALE_CAST_BLOCK_SIZE) -> int:
    """Persistent CTA grid (~4x SMs) so grad_loss==1.0 exits in ~2us instead of launching ~180k CTAs."""
    n_blocks = triton.cdiv(numel, block_size)
    if device.type != "cuda":
        return max(1, n_blocks)
    dev_idx = 0 if device.index is None else device.index
    n_sms = _sm_count_cache.get(dev_idx)
    if n_sms is None:
        n_sms = torch.cuda.get_device_properties(device).multi_processor_count
        _sm_count_cache[dev_idx] = n_sms
    return max(1, min(4 * n_sms, n_blocks))


def start_async_valid_idx_d2h(t_src: torch.Tensor) -> tuple[int, int, torch.cuda.Event] | None:
    """Kick off a tiny non-blocking D2H copy of labels on a side stream before backbone forward runs."""
    if not t_src.is_cuda or t_src.numel() == 0 or torch.cuda.is_current_stream_capturing():
        return None
    flat = t_src.reshape(-1)
    n = flat.numel()
    dev = flat.device
    dev_idx = 0 if dev.index is None else dev.index
    side = _valid_idx_streams.get(dev_idx)
    if side is None:
        side = torch.cuda.Stream(device=dev)
        _valid_idx_streams[dev_idx] = side
    slot = _valid_idx_in_slots.get(dev_idx)
    if slot is not None and slot[0] is not None:
        slot[0].synchronize()
        slot[0] = None
    if slot is None or slot[1].numel() < n or slot[1].dtype != flat.dtype:
        cap = max(2048, ((n + 1023) // 1024) * 1024)
        ready_ev = slot[2] if slot is not None else torch.cuda.Event()
        done_ev = slot[3] if slot is not None else torch.cuda.Event()
        slot = [None, torch.empty(cap, dtype=flat.dtype, pin_memory=True), ready_ev, done_ev]
        _valid_idx_in_slots[dev_idx] = slot
    ready_ev = slot[2]
    done_ev = slot[3]
    cur = torch.cuda.current_stream(dev)
    ready_ev.record(cur)
    with torch.cuda.stream(side):
        side.wait_event(ready_ev)
        slot[1][:n].copy_(flat, non_blocking=True)
        done_ev.record(side)
    flat.record_stream(side)
    slot[0] = done_ev
    return dev_idx, n, done_ev


def finish_async_valid_idx_d2h(
    pending: tuple[int, int, torch.cuda.Event],
    ignore_index: int,
    device: torch.device,
) -> torch.Tensor:
    """Wait on the side-stream label D2H (finished during backbone forward), build ``valid_idx`` on CPU, and H2D."""
    dev_idx, n, done_ev = pending
    done_ev.synchronize()
    slot = _valid_idx_in_slots[dev_idx]
    slot[0] = None
    idx_cpu = torch.nonzero(slot[1][:n] != ignore_index, as_tuple=False).squeeze(-1)
    n_valid = idx_cpu.numel()
    if n_valid == 0:
        return torch.empty((0,), device=device, dtype=torch.long)
    out_dev_idx = 0 if device.index is None else device.index
    out_pool = _valid_idx_out_slots.setdefault(out_dev_idx, [])
    chosen = None
    for i, entry in enumerate(out_pool):
        if entry[0] is None or entry[0].query():
            chosen = out_pool.pop(i)
            out_pool.append(chosen)
            break
    if chosen is None:
        if len(out_pool) < 4:
            cap = max(2048, ((n_valid + 1023) // 1024) * 1024)
            chosen = [None, torch.empty(cap, dtype=torch.long, pin_memory=True)]
            out_pool.append(chosen)
        else:
            chosen = out_pool.pop(0)
            chosen[0].synchronize()
            out_pool.append(chosen)
    if chosen[1].numel() < n_valid:
        if chosen[0] is not None:
            chosen[0].synchronize()
        cap = max(2048, ((n_valid + 1023) // 1024) * 1024)
        chosen[1] = torch.empty(cap, dtype=torch.long, pin_memory=True)
    chosen[1][:n_valid].copy_(idx_cpu)
    valid_dev = chosen[1][:n_valid].to(device=device, non_blocking=True)
    ev = chosen[0]
    if ev is None:
        ev = torch.cuda.Event()
        chosen[0] = ev
    ev.record(torch.cuda.current_stream(device))
    return valid_dev


def cancel_async_valid_idx_d2h(pending: tuple[int, int, torch.cuda.Event] | None) -> None:
    """Release an unconsumed async label D2H slot cleanly."""
    if pending is None:
        return
    dev_idx, _n, done_ev = pending
    done_ev.synchronize()
    slot = _valid_idx_in_slots.get(dev_idx)
    if slot is not None:
        slot[0] = None


@triton.jit
def _mufu_tanh_f32(x):
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;",
        "=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit(do_not_specialize=["n_valid", "seq_valid", "stride_xb", "stride_xs", "stride_xh", "stride_oh"])
def _compact_rmsnorm_fwd_kernel(
    x_ptr,
    norm_w_ptr,
    valid_idx_ptr,
    out_ptr,
    rstd_ptr,
    n_valid,
    seq_valid,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_oh,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    APPLY_NORM: tl.constexpr,
    HAS_NORM_W: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_valid:
        return

    idx = tl.load(valid_idx_ptr + row).to(tl.int64)
    b = idx // seq_valid
    s = idx % seq_valid
    x_row_ptr = x_ptr + b * stride_xb + s * stride_xs
    out_row_ptr = out_ptr + row * stride_oh

    if BLOCK_H >= H:
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        x = tl.load(x_row_ptr + cols * stride_xh, mask=mask, other=0.0).to(tl.float32)
        if APPLY_NORM:
            mean_sq = tl.sum(x * x, axis=0) / H
            rstd = tl.rsqrt(mean_sq + eps)
            tl.store(rstd_ptr + row, rstd)
            y = x * rstd
            if HAS_NORM_W:
                w = tl.load(norm_w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
                y = y * w
        else:
            y = x
        tl.store(out_row_ptr + cols, y.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        sum_sq = 0.0
        for off in range(0, H, BLOCK_H):
            cols = off + tl.arange(0, BLOCK_H)
            mask = cols < H
            x = tl.load(x_row_ptr + cols * stride_xh, mask=mask, other=0.0).to(tl.float32)
            if APPLY_NORM:
                sum_sq += tl.sum(x * x, axis=0)
            else:
                tl.store(out_row_ptr + cols, x.to(out_ptr.dtype.element_ty), mask=mask)
        if APPLY_NORM:
            rstd = tl.rsqrt(sum_sq / H + eps)
            tl.store(rstd_ptr + row, rstd)
            for off in range(0, H, BLOCK_H):
                cols = off + tl.arange(0, BLOCK_H)
                mask = cols < H
                x = tl.load(x_row_ptr + cols * stride_xh, mask=mask, other=0.0).to(tl.float32)
                y = x * rstd
                if HAS_NORM_W:
                    w = tl.load(norm_w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
                    y = y * w
                tl.store(out_row_ptr + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=[
        "n_valid",
        "seq_valid",
        "stride_xb",
        "stride_xs",
        "stride_xh",
        "stride_dy",
        "stride_ghb",
        "stride_ghs",
        "stride_ghh",
    ]
)
def _rmsnorm_bwd_scatter_kernel(
    x_ptr,
    norm_w_ptr,
    dy_ptr,
    rstd_ptr,
    valid_idx_ptr,
    grad_loss_ptr,
    gh_ptr,
    partial_dw_ptr,
    n_valid,
    seq_valid,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_dy,
    stride_ghb,
    stride_ghs,
    stride_ghh,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_NORM_W: tl.constexpr,
    NEEDS_H: tl.constexpr,
    NEEDS_NORM_W: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    g = tl.load(grad_loss_ptr).to(tl.float32)

    if BLOCK_H >= H:
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        if HAS_NORM_W:
            w = tl.load(norm_w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        acc_dw = tl.zeros((BLOCK_H,), dtype=tl.float32)

        for row in range(pid, n_valid, num_ctas):
            idx = tl.load(valid_idx_ptr + row).to(tl.int64)
            b = idx // seq_valid
            s = idx % seq_valid
            x = tl.load(x_ptr + b * stride_xb + s * stride_xs + cols * stride_xh, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
            if g != 1.0:
                dy = dy * g
            rstd = tl.load(rstd_ptr + row).to(tl.float32)
            x_hat = x * rstd
            if NEEDS_NORM_W:
                acc_dw += dy * x_hat
            if NEEDS_H:
                m = dy * w if HAS_NORM_W else dy
                c = tl.sum(m * x_hat, axis=0) / H
                dx = rstd * (m - x_hat * c)
                tl.store(
                    gh_ptr + b * stride_ghb + s * stride_ghs + cols * stride_ghh,
                    dx.to(gh_ptr.dtype.element_ty),
                    mask=mask,
                )

        if NEEDS_NORM_W:
            tl.store(partial_dw_ptr + pid * H + cols, acc_dw, mask=mask)
    else:
        for row in range(pid, n_valid, num_ctas):
            idx = tl.load(valid_idx_ptr + row).to(tl.int64)
            b = idx // seq_valid
            s = idx % seq_valid
            rstd = tl.load(rstd_ptr + row).to(tl.float32)
            c_acc = 0.0
            for off in range(0, H, BLOCK_H):
                cols = off + tl.arange(0, BLOCK_H)
                mask = cols < H
                x = tl.load(x_ptr + b * stride_xb + s * stride_xs + cols * stride_xh, mask=mask, other=0.0).to(
                    tl.float32
                )
                dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
                if g != 1.0:
                    dy = dy * g
                x_hat = x * rstd
                if NEEDS_NORM_W:
                    tl.atomic_add(partial_dw_ptr + cols, dy * x_hat, mask=mask)
                if NEEDS_H:
                    if HAS_NORM_W:
                        w = tl.load(norm_w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
                        m = dy * w
                    else:
                        m = dy
                    c_acc += tl.sum(m * x_hat, axis=0)
            if NEEDS_H:
                c = c_acc / H
                for off in range(0, H, BLOCK_H):
                    cols = off + tl.arange(0, BLOCK_H)
                    mask = cols < H
                    x = tl.load(x_ptr + b * stride_xb + s * stride_xs + cols * stride_xh, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
                    if g != 1.0:
                        dy = dy * g
                    x_hat = x * rstd
                    if HAS_NORM_W:
                        w = tl.load(norm_w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
                        m = dy * w
                    else:
                        m = dy
                    dx = rstd * (m - x_hat * c)
                    tl.store(
                        gh_ptr + b * stride_ghb + s * stride_ghs + cols * stride_ghh,
                        dx.to(gh_ptr.dtype.element_ty),
                        mask=mask,
                    )


@triton.jit(do_not_specialize=["n_valid", "seq_valid", "stride_dy", "stride_ghb", "stride_ghs", "stride_ghh"])
def _scale_scatter_dh_kernel(
    dy_ptr,
    valid_idx_ptr,
    grad_loss_ptr,
    gh_ptr,
    n_valid,
    seq_valid,
    stride_dy,
    stride_ghb,
    stride_ghs,
    stride_ghh,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_valid:
        return
    idx = tl.load(valid_idx_ptr + row).to(tl.int64)
    b = idx // seq_valid
    s = idx % seq_valid
    g = tl.load(grad_loss_ptr).to(tl.float32)

    for off in range(0, H, BLOCK_H):
        cols = off + tl.arange(0, BLOCK_H)
        mask = cols < H
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        if g != 1.0:
            dy = dy * g
        tl.store(
            gh_ptr + b * stride_ghb + s * stride_ghs + cols * stride_ghh,
            dy.to(gh_ptr.dtype.element_ty),
            mask=mask,
        )


@triton.jit(do_not_specialize=["numel"])
def _scale_dw_inplace_kernel(
    dw_ptr,
    grad_loss_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    g = tl.load(grad_loss_ptr).to(tl.float32)
    if g == 1.0:
        return
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64) * BLOCK_SIZE
    n = numel.to(tl.int64)
    cur = pid * BLOCK_SIZE
    while cur < n:
        idx = cur + tl.arange(0, BLOCK_SIZE)
        mask = idx < n
        vals = tl.load(dw_ptr + idx, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) * g
        tl.store(dw_ptr + idx, vals.to(dw_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")
        cur += stride


@triton.jit(do_not_specialize=["numel"])
def _scale_cast_dw_kernel(
    dw_ptr,
    out_ptr,
    grad_loss_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64) * BLOCK_SIZE
    g = tl.load(grad_loss_ptr).to(tl.float32)
    n = numel.to(tl.int64)
    cur = pid * BLOCK_SIZE
    while cur < n:
        idx = cur + tl.arange(0, BLOCK_SIZE)
        mask = idx < n
        vals = tl.load(dw_ptr + idx, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if g != 1.0:
            vals = vals * g
        tl.store(out_ptr + idx, vals.to(out_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")
        cur += stride


@triton.jit(do_not_specialize=["n_rows", "n_cols", "stride_row"])
def _softcap_ce_inplace_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    correct_ptr,
    inv_denom_ptr,
    n_rows,
    n_cols,
    stride_row,
    logit_scale,
    softcap,
    inv_softcap,
    inv_denom_scalar,
    HAS_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    HAS_INV_DENOM_PTR: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_MUFU_TANH: tl.constexpr = False,
    EXACT_MULT: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    target = tl.load(targets_ptr + row).to(tl.int64)
    row_ptr = logits_ptr + row * stride_row
    inv_denom = tl.load(inv_denom_ptr).to(tl.float32) if HAS_INV_DENOM_PTR else inv_denom_scalar
    eff_inv_cap = logit_scale * inv_softcap if HAS_SCALE else inv_softcap
    eff_inv_denom = inv_denom * logit_scale if HAS_SCALE else inv_denom

    valid_t = (target >= 0) & (target < n_cols)
    safe_t = tl.where(valid_t, target, 0)
    raw_t = tl.load(row_ptr + safe_t).to(tl.float32)
    if HAS_SOFTCAP:
        th_t = _mufu_tanh_f32(raw_t * eff_inv_cap) if USE_MUFU_TANH else tl_tanh(raw_t * eff_inv_cap)
        z_t = th_t * softcap
    else:
        z_t = raw_t * logit_scale if HAS_SCALE else raw_t
    target_z = tl.where(valid_t, z_t, 0.0)

    LOG2E: tl.constexpr = 1.4426950408889634
    max_val = -float("inf")
    sum_exp = 0.0
    sum_exp_others = 0.0
    best_val = -float("inf")
    best_idx = tl.full((), -1, dtype=tl.int64)
    offs_base = tl.arange(0, BLOCK_SIZE)

    for off in range(0, n_cols, BLOCK_SIZE):
        cols = off + offs_base
        if EXACT_MULT:
            raw = tl.load(row_ptr + cols, eviction_policy="evict_first").to(tl.float32)
        else:
            mask = cols < n_cols
            raw = tl.load(row_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if HAS_SOFTCAP:
            th = _mufu_tanh_f32(raw * eff_inv_cap) if USE_MUFU_TANH else tl_tanh(raw * eff_inv_cap)
            z = th * softcap
        else:
            z = raw * logit_scale if HAS_SCALE else raw
        if not EXACT_MULT:
            z = tl.where(cols < n_cols, z, -float("inf"))

        block_max = tl.max(z, axis=0)
        new_max = tl.maximum(max_val, block_max)
        rescale = tl.math.exp2((max_val - new_max) * LOG2E)

        exp_vals = tl.math.exp2((z - new_max) * LOG2E)
        if not EXACT_MULT:
            exp_vals = tl.where(cols < n_cols, exp_vals, 0.0)

        blk_sum = tl.sum(exp_vals, axis=0)
        sum_exp = sum_exp * rescale + blk_sum
        if (target >= off) & (target < off + BLOCK_SIZE):
            blk_others = tl.sum(tl.where(cols == target, 0.0, exp_vals), axis=0)
            sum_exp_others = sum_exp_others * rescale + blk_others
        else:
            sum_exp_others = sum_exp_others * rescale + blk_sum
        max_val = new_max

        if block_max > best_val:
            best_val = block_max
            best_idx = off + tl.argmax(z, axis=0).to(tl.int64)

    lse = max_val + tl.log(sum_exp)
    row_loss = tl.where(target_z == max_val, tl_log1p(sum_exp_others), lse - target_z)
    tl.store(loss_ptr + row, row_loss)
    tl.store(correct_ptr + row, (best_idx == target).to(tl.int32))

    inv_d = 1.0 / sum_exp
    target_grad = -sum_exp_others * inv_d

    for off in range(0, n_cols, BLOCK_SIZE):
        cols = off + offs_base
        if EXACT_MULT:
            raw = tl.load(row_ptr + cols, eviction_policy="evict_first").to(tl.float32)
        else:
            mask = cols < n_cols
            raw = tl.load(row_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if HAS_SOFTCAP:
            th = _mufu_tanh_f32(raw * eff_inv_cap) if USE_MUFU_TANH else tl_tanh(raw * eff_inv_cap)
            z = th * softcap
        else:
            th = 0.0
            z = raw * logit_scale if HAS_SCALE else raw

        prob = tl.math.exp2((z - max_val) * LOG2E) * inv_d
        dz = tl.where(cols == target, target_grad, prob) * eff_inv_denom
        if HAS_SOFTCAP:
            dz = dz * (1.0 - th * th)
        if EXACT_MULT:
            tl.store(row_ptr + cols, dz.to(row_ptr.dtype.element_ty), cache_modifier=".cs")
        else:
            tl.store(row_ptr + cols, dz.to(row_ptr.dtype.element_ty), mask=cols < n_cols, cache_modifier=".cs")


# ---------------------------------------------------------------------------
# Exact Softcap Cut Cross-Entropy fallback (zero [rows, V] HBM logits buffer)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_valid", "V", "H", "stride_hm", "stride_wn"])
def _cce_softcap_fwd_partial_kernel(
    h_ptr,
    w_ptr,
    targets_ptr,
    p_max_ptr,
    p_sum_exp_ptr,
    p_sum_others_ptr,
    p_target_z_ptr,
    p_best_val_ptr,
    p_best_idx_ptr,
    n_valid,
    V,
    H,
    stride_hm,
    stride_wn,
    logit_scale,
    softcap,
    inv_softcap,
    SPLIT_V: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_v = tl.program_id(1).to(tl.int64)

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < n_valid
    targets = tl.load(targets_ptr + m_offs, mask=m_mask, other=-1).to(tl.int64)

    cols_per_split = tl.cdiv(V, SPLIT_V)
    v_start = pid_v * cols_per_split
    v_end = tl.minimum(v_start + cols_per_split, V)

    max_val = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    sum_exp = tl.zeros((BLOCK_M,), dtype=tl.float32)
    sum_others = tl.zeros((BLOCK_M,), dtype=tl.float32)
    target_z = tl.zeros((BLOCK_M,), dtype=tl.float32)
    best_val = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    best_idx = tl.full((BLOCK_M,), -1, dtype=tl.int64)

    for n_start in range(v_start, v_end, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < v_end

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_start in range(0, H, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < H
            h_blk = tl.load(
                h_ptr + m_offs[:, None] * stride_hm + k_offs[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w_blk = tl.load(
                w_ptr + n_offs[:, None] * stride_wn + k_offs[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(h_blk, tl.trans(w_blk), acc)

        z = acc * logit_scale if HAS_SCALE else acc
        if HAS_SOFTCAP:
            z = tl_tanh(z * inv_softcap) * softcap
        z_masked = tl.where(n_mask[None, :], z, -float("inf"))

        tile_max = tl.max(z_masked, axis=1)
        new_max = tl.maximum(max_val, tile_max)
        rescale = tl.where(max_val == -float("inf"), 0.0, tl.exp(max_val - new_max))

        exp_vals = tl.where(n_mask[None, :], tl.exp(z_masked - new_max[:, None]), 0.0)
        is_target = n_offs[None, :] == targets[:, None]
        exp_others = tl.where(is_target, 0.0, exp_vals)

        sum_exp = sum_exp * rescale + tl.sum(exp_vals, axis=1)
        sum_others = sum_others * rescale + tl.sum(exp_others, axis=1)
        max_val = new_max

        target_z += tl.sum(tl.where(n_mask[None, :] & is_target, z, 0.0), axis=1)

        local_argmax = tl.argmax(z_masked, axis=1).to(tl.int64)
        is_better = tile_max > best_val
        best_val = tl.where(is_better, tile_max, best_val)
        best_idx = tl.where(is_better, n_start + local_argmax, best_idx)

    out_offs = pid_v * n_valid + m_offs
    tl.store(p_max_ptr + out_offs, max_val, mask=m_mask)
    tl.store(p_sum_exp_ptr + out_offs, sum_exp, mask=m_mask)
    tl.store(p_sum_others_ptr + out_offs, sum_others, mask=m_mask)
    tl.store(p_target_z_ptr + out_offs, target_z, mask=m_mask)
    tl.store(p_best_val_ptr + out_offs, best_val, mask=m_mask)
    tl.store(p_best_idx_ptr + out_offs, best_idx, mask=m_mask)


@triton.jit(do_not_specialize=["n_valid"])
def _cce_merge_fwd_kernel(
    p_max_ptr,
    p_sum_exp_ptr,
    p_sum_others_ptr,
    p_target_z_ptr,
    p_best_val_ptr,
    p_best_idx_ptr,
    targets_ptr,
    lse_ptr,
    target_grad_ptr,
    loss_ptr,
    correct_ptr,
    n_valid,
    SPLIT_V: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    mask = rows < n_valid

    global_max = tl.full((BLOCK_ROW,), -float("inf"), dtype=tl.float32)
    for s in range(SPLIT_V):
        offs = s * n_valid + rows
        m = tl.load(p_max_ptr + offs, mask=mask, other=-float("inf"))
        global_max = tl.maximum(global_max, m)

    total_exp = tl.zeros((BLOCK_ROW,), dtype=tl.float32)
    total_others = tl.zeros((BLOCK_ROW,), dtype=tl.float32)
    total_target_z = tl.zeros((BLOCK_ROW,), dtype=tl.float32)
    best_val = tl.full((BLOCK_ROW,), -float("inf"), dtype=tl.float32)
    best_idx = tl.full((BLOCK_ROW,), -1, dtype=tl.int64)

    for s in range(SPLIT_V):
        offs = s * n_valid + rows
        m = tl.load(p_max_ptr + offs, mask=mask, other=-float("inf"))
        se = tl.load(p_sum_exp_ptr + offs, mask=mask, other=0.0)
        so = tl.load(p_sum_others_ptr + offs, mask=mask, other=0.0)
        tz = tl.load(p_target_z_ptr + offs, mask=mask, other=0.0)
        bv = tl.load(p_best_val_ptr + offs, mask=mask, other=-float("inf"))
        bi = tl.load(p_best_idx_ptr + offs, mask=mask, other=-1).to(tl.int64)

        scale = tl.where(m == -float("inf"), 0.0, tl.exp(m - global_max))
        total_exp += se * scale
        total_others += so * scale
        total_target_z += tz

        is_better = bv > best_val
        best_val = tl.where(is_better, bv, best_val)
        best_idx = tl.where(is_better, bi, best_idx)

    lse = global_max + tl.log(total_exp)
    row_loss = tl.where(total_target_z == global_max, tl_log1p(total_others), lse - total_target_z)
    target_grad = -total_others / total_exp
    targets = tl.load(targets_ptr + rows, mask=mask, other=-1).to(tl.int64)

    tl.store(lse_ptr + rows, lse, mask=mask)
    tl.store(target_grad_ptr + rows, target_grad, mask=mask)
    tl.store(loss_ptr + rows, row_loss, mask=mask)
    tl.store(correct_ptr + rows, (best_idx == targets).to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["n_valid", "V", "H", "stride_hm", "stride_wn", "stride_dhm", "stride_dwn"])
def _cce_softcap_bwd_kernel(
    h_ptr,
    w_ptr,
    targets_ptr,
    lse_ptr,
    target_grad_ptr,
    inv_denom_ptr,
    grad_loss_ptr,
    dh_ptr,
    dw_ptr,
    n_valid,
    V,
    H,
    stride_hm,
    stride_wn,
    stride_dhm,
    stride_dwn,
    logit_scale,
    softcap,
    inv_softcap,
    inv_denom_scalar,
    HAS_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    HAS_INV_DENOM_PTR: tl.constexpr,
    APPLY_GRAD_LOSS: tl.constexpr,
    NEEDS_H: tl.constexpr,
    NEEDS_W: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < V

    inv_denom = tl.load(inv_denom_ptr).to(tl.float32) if HAS_INV_DENOM_PTR else inv_denom_scalar
    g = tl.load(grad_loss_ptr).to(tl.float32) if APPLY_GRAD_LOSS else 1.0
    grad_scale = inv_denom * g

    for m_start in range(0, n_valid, BLOCK_M):
        m_offs = m_start + tl.arange(0, BLOCK_M)
        m_mask = m_offs < n_valid

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_start in range(0, H, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < H
            h_blk = tl.load(
                h_ptr + m_offs[:, None] * stride_hm + k_offs[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w_blk = tl.load(
                w_ptr + n_offs[:, None] * stride_wn + k_offs[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(h_blk, tl.trans(w_blk), acc)

        scaled = acc * logit_scale if HAS_SCALE else acc
        if HAS_SOFTCAP:
            th = tl_tanh(scaled * inv_softcap)
            z = th * softcap
        else:
            th = 0.0
            z = scaled

        lse = tl.load(lse_ptr + m_offs, mask=m_mask, other=0.0)
        targets = tl.load(targets_ptr + m_offs, mask=m_mask, other=-1).to(tl.int64)
        tgrad = tl.load(target_grad_ptr + m_offs, mask=m_mask, other=0.0)

        prob = tl.exp(z - lse[:, None])
        is_target = n_offs[None, :] == targets[:, None]
        dz = tl.where(is_target, tgrad[:, None], prob) * grad_scale
        if HAS_SOFTCAP:
            dz = dz * (1.0 - th * th)
        if HAS_SCALE:
            dz = dz * logit_scale
        dz = tl.where(m_mask[:, None] & n_mask[None, :], dz, 0.0)
        dz_bf = dz.to(h_ptr.dtype.element_ty)
        dz_bf_t = tl.trans(dz_bf)

        for k_start in range(0, H, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < H

            if NEEDS_H:
                w_blk = tl.load(
                    w_ptr + n_offs[:, None] * stride_wn + k_offs[None, :],
                    mask=n_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                dh_k = tl.dot(dz_bf, w_blk)
                tl.atomic_add(
                    dh_ptr + m_offs[:, None] * stride_dhm + k_offs[None, :],
                    dh_k,
                    mask=m_mask[:, None] & k_mask[None, :],
                )

            if NEEDS_W:
                h_blk = tl.load(
                    h_ptr + m_offs[:, None] * stride_hm + k_offs[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                dw_k = tl.dot(dz_bf_t, h_blk)
                dw_tile_ptr = dw_ptr + n_offs[:, None] * stride_dwn + k_offs[None, :]
                if m_start > 0:
                    dw_k = dw_k + tl.load(dw_tile_ptr, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
                tl.store(dw_tile_ptr, dw_k, mask=n_mask[:, None] & k_mask[None, :])


def _resolve_layout(
    hidden: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return ``(hidden_3d, flat_targets, seq_valid)`` without copying ``hidden``."""
    if labels is None and shift_labels is None:
        raise ValueError("Either labels or shift_labels must be provided.")
    if labels is not None and shift_labels is not None:
        raise ValueError("Pass only one of labels or shift_labels, not both.")

    if hidden.dim() == 2:
        if shift_labels is None:
            raise ValueError("2D hidden [N, H] requires pre-shifted shift_labels.")
        h3 = hidden.unsqueeze(0)
        return h3, shift_labels.reshape(-1), h3.shape[1]

    if hidden.dim() != 3:
        raise ValueError(f"Expected 2D or 3D hidden tensor, got shape {tuple(hidden.shape)}.")

    seq_len = hidden.shape[1]
    if shift_labels is not None:
        return hidden, shift_labels.reshape(-1), seq_len

    if seq_len <= 1:
        return hidden, labels.new_empty((0,), dtype=torch.long), 0

    return hidden, labels[:, 1:].reshape(-1), seq_len - 1


def _resolve_denom(
    n_valid: int,
    num_items_in_batch: torch.Tensor | int | float | None,
    device: torch.device,
) -> tuple[torch.Tensor | None, float]:
    """Return ``(inv_denom_tensor_or_None, inv_denom_scalar)`` without triggering CUDA host syncs."""
    if isinstance(num_items_in_batch, torch.Tensor):
        if num_items_in_batch.is_cuda:
            inv_denom_t = torch.reciprocal(
                num_items_in_batch.detach().to(device=device, dtype=torch.float32).clamp(min=1.0)
            )
            return inv_denom_t.reshape(()), 1.0
        denom = max(float(num_items_in_batch.item()), 1.0)
        return None, 1.0 / denom
    if num_items_in_batch is not None:
        denom = max(float(num_items_in_batch), 1.0)
        return None, 1.0 / denom
    return None, 1.0 / max(float(n_valid), 1.0)


def _available_cuda_bytes(device: torch.device | None = None) -> int:
    """Conservative available VRAM: driver-free memory plus half of PyTorch's free cached segments."""
    free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
    cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
    return free_bytes + cached_free // 2


def _chunk_rows(
    n_valid: int,
    chunk_size: int | None,
    vocab_size: int,
    element_size: int,
    reserve_bytes: int = 0,
    avail_bytes: int | None = None,
) -> int:
    if chunk_size is not None and chunk_size > 0:
        return min(n_valid, int(chunk_size))
    env_chunk = env_non_negative_int("HALO_LM_HEAD_CHUNK_ROWS", 0)
    if env_chunk > 0:
        return min(n_valid, env_chunk)
    budget_bytes = 2 * 1024 * 1024 * 1024
    if torch.cuda.is_available():
        free_bytes = _available_cuda_bytes() if avail_bytes is None else avail_bytes
        avail = max(0, free_bytes - reserve_bytes)
        if avail < _TIGHT_VRAM_BYTES:
            budget_bytes = max(256 * 1024 * 1024, min(512 * 1024 * 1024, avail // 4))
        elif avail >= 20 * 1024 * 1024 * 1024:
            budget_bytes = 2 * 1024 * 1024 * 1024
        else:
            budget_bytes = 1536 * 1024 * 1024
    max_rows = max(128, budget_bytes // max(1, vocab_size * max(1, element_size)))
    if max_rows >= 256:
        max_rows = (max_rows // 256) * 256
    if n_valid <= max_rows:
        return n_valid
    num_chunks = (n_valid + max_rows - 1) // max_rows
    balanced = (((n_valid + num_chunks - 1) // num_chunks + 127) // 128) * 128
    return min(n_valid, max(128, min(max_rows, balanced)))


def _select_backend(
    backend: str, n_valid: int, vocab_size: int, element_size: int, avail_bytes: int | None = None
) -> str:
    if backend in ("chunked", "cce_exact"):
        return backend
    if backend != "auto":
        raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'chunked', or 'cce_exact'.")
    if torch.cuda.is_available():
        free_bytes = _available_cuda_bytes() if avail_bytes is None else avail_bytes
        min_chunk_bytes = min(n_valid, 512) * vocab_size * element_size
        if free_bytes < min_chunk_bytes + 512 * 1024 * 1024:
            return "cce_exact"
    return "chunked"


def _eager_masked_softcap_ce(
    hidden: torch.Tensor,
    norm_weight: torch.Tensor | None,
    weight: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    eps: float,
    logit_scale: float | None,
    softcap: float | None,
    ignore_index: int,
    num_items_in_batch: torch.Tensor | int | float | None,
    valid_idx: torch.Tensor | None,
    apply_norm: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    h3, t_flat, seq_valid = _resolve_layout(hidden, labels, shift_labels)
    if seq_valid == 0:
        return hidden.sum() * 0.0, hidden.new_zeros((), dtype=torch.float32)

    if valid_idx is None:
        valid_idx = torch.nonzero(t_flat != ignore_index, as_tuple=False).squeeze(-1)
    n_valid = valid_idx.numel()
    if n_valid == 0:
        zero = hidden.sum() * 0.0 + weight.sum() * 0.0
        if apply_norm and norm_weight is not None:
            zero = zero + norm_weight.sum() * 0.0
        return zero.float(), hidden.new_zeros((), dtype=torch.float32)

    b_idx = torch.div(valid_idx, seq_valid, rounding_mode="floor")
    s_idx = valid_idx - b_idx * seq_valid
    h_valid = h3[b_idx, s_idx, :]
    t_valid = t_flat.index_select(0, valid_idx)

    if apply_norm:
        h_f32 = h_valid.float()
        rstd = torch.rsqrt(h_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
        h_norm = h_f32 * rstd
        if norm_weight is not None:
            h_norm = h_norm * norm_weight.float()
        h_proj = h_norm.to(weight.dtype)
    else:
        h_proj = h_valid.to(weight.dtype)

    logits = F.linear(h_proj, weight).float()
    if logit_scale is not None and logit_scale != 1.0:
        logits = logits * float(logit_scale)
    if softcap is not None and softcap > 0.0:
        cap = float(softcap)
        logits = torch.tanh(logits / cap) * cap

    loss_sum = F.cross_entropy(logits, t_valid, ignore_index=ignore_index, reduction="sum")
    if isinstance(num_items_in_batch, torch.Tensor):
        denom = num_items_in_batch.detach().float().clamp(min=1.0)
    elif num_items_in_batch is not None:
        denom = max(float(num_items_in_batch), 1.0)
    else:
        denom = max(float(n_valid), 1.0)
    loss = loss_sum / denom
    with torch.no_grad():
        acc = (logits.argmax(dim=-1) == t_valid).float().mean()
    return loss, acc


class _FusedMaskedSoftcapCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        norm_weight: torch.Tensor | None,
        labels: torch.Tensor | None,
        shift_labels: torch.Tensor | None,
        valid_idx: torch.Tensor | None,
        num_items_in_batch: torch.Tensor | int | float | None,
        apply_norm: bool,
        eps: float,
        logit_scale: float | None,
        softcap: float | None,
        ignore_index: int,
        chunk_size: int | None,
        ce_block_size: int,
        ce_num_warps: int,
        backend: str,
        dw_accum_dtype: torch.dtype | None,
        weight_owner_id: int | None,
    ):
        h3, t_flat, seq_valid = _resolve_layout(hidden, labels, shift_labels)
        device = hidden.device
        needs_h = ctx.needs_input_grad[0]
        needs_w = ctx.needs_input_grad[1]
        needs_norm_w = apply_norm and norm_weight is not None and ctx.needs_input_grad[2]

        if seq_valid == 0:
            n_valid = 0
            valid_idx_t = hidden.new_empty((0,), dtype=torch.long)
        else:
            if valid_idx is None:
                valid_idx_t = torch.nonzero(t_flat != ignore_index, as_tuple=False).squeeze(-1)
            else:
                valid_idx_t = valid_idx.to(device=device, dtype=torch.long, non_blocking=True).reshape(-1)
            n_valid = valid_idx_t.numel()

        if n_valid == 0:
            loss_zero = hidden.new_zeros((), dtype=torch.float32)
            acc_zero = hidden.new_zeros((), dtype=torch.float32)
            empty = hidden.new_empty(0)
            ctx.save_for_backward(valid_idx_t, empty, empty, empty, empty, empty)
            ctx.h_shape = hidden.shape
            ctx.w_shape = weight.shape
            ctx.norm_w_shape = norm_weight.shape if norm_weight is not None else None
            ctx.h_dtype = hidden.dtype
            ctx.w_dtype = weight.dtype
            ctx.norm_w_dtype = norm_weight.dtype if norm_weight is not None else None
            ctx.needs_h = needs_h
            ctx.needs_w = needs_w
            ctx.needs_norm_w = needs_norm_w
            ctx.apply_norm = apply_norm
            ctx.has_norm_w = norm_weight is not None
            ctx.n_valid = 0
            ctx.seq_valid = seq_valid
            ctx.backend_used = "empty"
            ctx.weight_owner_id = weight_owner_id
            ctx.mark_non_differentiable(acc_zero)
            return loss_zero, acc_zero

        t_valid = t_flat.index_select(0, valid_idx_t).contiguous()
        inv_denom_t, inv_denom_scalar = _resolve_denom(n_valid, num_items_in_batch, device)
        has_inv_denom_ptr = inv_denom_t is not None

        H = h3.shape[-1]
        vocab_size = weight.shape[0]
        h_valid = torch.empty((n_valid, H), device=device, dtype=weight.dtype)
        rstd = torch.empty((n_valid,), device=device, dtype=torch.float32) if apply_norm else hidden.new_empty(0)

        block_h = min(8192, triton.next_power_of_2(H))
        norm_warps = 8 if block_h <= 4096 else 16
        has_norm_w = apply_norm and norm_weight is not None

        _compact_rmsnorm_fwd_kernel[(n_valid,)](
            h3,
            norm_weight if has_norm_w else h3,
            valid_idx_t,
            h_valid,
            rstd,
            n_valid,
            seq_valid,
            h3.stride(0),
            h3.stride(1),
            h3.stride(2),
            h_valid.stride(0),
            float(eps),
            H=H,
            BLOCK_H=block_h,
            APPLY_NORM=apply_norm,
            HAS_NORM_W=has_norm_w,
            num_warps=norm_warps,
        )

        has_scale = logit_scale is not None and logit_scale != 1.0
        has_softcap = softcap is not None and softcap > 0.0
        scale_val = float(logit_scale) if has_scale else 1.0
        cap_val = float(softcap) if has_softcap else 1.0
        inv_cap_val = 1.0 / cap_val

        avail_bytes = _available_cuda_bytes(device) if device.type == "cuda" else None
        chosen_backend = _select_backend(backend, n_valid, vocab_size, h_valid.element_size(), avail_bytes=avail_bytes)
        needs_dh_valid = needs_h or needs_norm_w
        empty = hidden.new_empty(0)

        if chosen_backend == "cce_exact":
            split_v = 16 if n_valid <= 1024 else 8 if n_valid <= 4096 else 4
            block_m, block_n, block_k = 64, 128, 64
            p_max = torch.empty((split_v, n_valid), device=device, dtype=torch.float32)
            p_sum_exp = torch.empty((split_v, n_valid), device=device, dtype=torch.float32)
            p_sum_others = torch.empty((split_v, n_valid), device=device, dtype=torch.float32)
            p_target_z = torch.empty((split_v, n_valid), device=device, dtype=torch.float32)
            p_best_val = torch.empty((split_v, n_valid), device=device, dtype=torch.float32)
            p_best_idx = torch.empty((split_v, n_valid), device=device, dtype=torch.int64)

            _cce_softcap_fwd_partial_kernel[(triton.cdiv(n_valid, block_m), split_v)](
                h_valid,
                weight,
                t_valid,
                p_max,
                p_sum_exp,
                p_sum_others,
                p_target_z,
                p_best_val,
                p_best_idx,
                n_valid,
                vocab_size,
                H,
                h_valid.stride(0),
                weight.stride(0),
                scale_val,
                cap_val,
                inv_cap_val,
                SPLIT_V=split_v,
                HAS_SCALE=has_scale,
                HAS_SOFTCAP=has_softcap,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=4,
                num_stages=3,
            )

            lse = torch.empty((n_valid,), device=device, dtype=torch.float32)
            target_grad = torch.empty((n_valid,), device=device, dtype=torch.float32)
            row_loss = torch.empty((n_valid,), device=device, dtype=torch.float32)
            row_correct = torch.empty((n_valid,), device=device, dtype=torch.int32)
            _cce_merge_fwd_kernel[(triton.cdiv(n_valid, 256),)](
                p_max,
                p_sum_exp,
                p_sum_others,
                p_target_z,
                p_best_val,
                p_best_idx,
                t_valid,
                lse,
                target_grad,
                row_loss,
                row_correct,
                n_valid,
                SPLIT_V=split_v,
                BLOCK_ROW=256,
                num_warps=4,
            )

            loss_sum = row_loss.sum()
            correct_sum = row_correct.sum()
            loss = loss_sum * inv_denom_t if has_inv_denom_ptr else loss_sum * inv_denom_scalar
            acc = correct_sum.float() / float(n_valid)

            ctx.save_for_backward(
                valid_idx_t,
                h_valid,
                weight,
                t_valid,
                lse,
                target_grad,
                rstd,
                h3 if apply_norm else empty,
                norm_weight if has_norm_w else empty,
                inv_denom_t if has_inv_denom_ptr else empty,
            )
            ctx.backend_used = "cce_exact"
            ctx.has_inv_denom_ptr = has_inv_denom_ptr
            ctx.inv_denom_scalar = inv_denom_scalar
            ctx.has_scale = has_scale
            ctx.has_softcap = has_softcap
            ctx.scale_val = scale_val
            ctx.cap_val = cap_val
            ctx.inv_cap_val = inv_cap_val
        else:
            accum_dtype = dw_accum_dtype if dw_accum_dtype is not None else weight.dtype
            dw_bytes = vocab_size * H * (4 if accum_dtype == torch.float32 else 2) if needs_w else 0
            chunk = _chunk_rows(
                n_valid,
                chunk_size,
                vocab_size,
                h_valid.element_size(),
                reserve_bytes=dw_bytes,
                avail_bytes=avail_bytes,
            )
            pad_mult = 128 if n_valid >= 2048 else 8
            align_pad = h_valid.is_cuda and (chunk % pad_mult == 0 or chunk >= n_valid)
            n_pad = ((n_valid + pad_mult - 1) // pad_mult) * pad_mult if align_pad else n_valid
            if n_pad > n_valid:
                h_padded = torch.zeros((n_pad, H), device=device, dtype=weight.dtype)
                h_padded[:n_valid].copy_(h_valid)
                h_proj_buf = h_padded
            else:
                h_proj_buf = h_valid
            dh_valid = torch.empty((n_pad, H), device=device, dtype=weight.dtype) if needs_dh_valid else None
            dw = None

            first_valid = min(chunk, n_valid)
            first_pad = ((first_valid + pad_mult - 1) // pad_mult) * pad_mult if align_pad else first_valid
            logits_buf = torch.empty((first_pad, vocab_size), device=device, dtype=weight.dtype)
            row_loss_buf = torch.empty((first_valid,), device=device, dtype=torch.float32)
            row_correct_buf = torch.empty((first_valid,), device=device, dtype=torch.int32)
            w_t = weight.t()

            loss_sum = hidden.new_zeros((), dtype=torch.float32)
            correct_sum = hidden.new_zeros((), dtype=torch.int64)
            inv_denom_arg = inv_denom_t if has_inv_denom_ptr else empty
            deterministic = torch.are_deterministic_algorithms_enabled()
            use_cuda_ce = env_flag("HALO_CUDA_SOFTCAP_CE", True) and not deterministic
            cuda_ext = get_softcap_ce_cuda_ext() if (device.type == "cuda" and use_cuda_ce) else None
            use_mufu_ce = (
                device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 9 and not deterministic
            )

            for start in range(0, n_valid, chunk):
                end_valid = min(start + chunk, n_valid)
                rows_valid = end_valid - start
                rows_pad = ((rows_valid + pad_mult - 1) // pad_mult) * pad_mult if align_pad else rows_valid
                end_pad = start + rows_pad
                hc = h_proj_buf[start:end_pad]
                tc = t_valid[start:end_valid]

                logits_c = logits_buf[:rows_pad]
                torch.mm(hc, w_t, out=logits_c)
                row_loss = row_loss_buf[:rows_valid]
                row_correct = row_correct_buf[:rows_valid]
                if (
                    cuda_ext is not None
                    and logits_c.dtype == torch.bfloat16
                    and logits_c.stride(1) == 1
                    and (logits_c.data_ptr() & 15) == 0
                    and (logits_c.stride(0) & 7) == 0
                ):
                    tc_i64 = tc if tc.dtype == torch.int64 and tc.is_contiguous() else tc.to(torch.int64).contiguous()
                    cuda_ext.softcap_ce_inplace_bf16_exact(
                        logits_c[:rows_valid],
                        tc_i64,
                        row_loss,
                        row_correct,
                        inv_denom_arg,
                        scale_val,
                        cap_val,
                        inv_cap_val,
                        inv_denom_scalar,
                        has_scale,
                        has_softcap,
                        has_inv_denom_ptr,
                    )
                else:
                    _softcap_ce_inplace_kernel[(rows_valid,)](
                        logits_c,
                        tc,
                        row_loss,
                        row_correct,
                        inv_denom_arg,
                        rows_valid,
                        vocab_size,
                        logits_c.stride(0),
                        scale_val,
                        cap_val,
                        inv_cap_val,
                        inv_denom_scalar,
                        HAS_SCALE=has_scale,
                        HAS_SOFTCAP=has_softcap,
                        HAS_INV_DENOM_PTR=has_inv_denom_ptr,
                        BLOCK_SIZE=ce_block_size,
                        USE_MUFU_TANH=use_mufu_ce,
                        EXACT_MULT=(vocab_size % ce_block_size == 0),
                        num_warps=ce_num_warps,
                    )
                if rows_pad > rows_valid:
                    logits_c[rows_valid:].zero_()
                loss_sum = loss_sum + row_loss.sum()
                correct_sum = correct_sum + row_correct.sum()

                if needs_dh_valid and dh_valid is not None:
                    torch.mm(logits_c, weight, out=dh_valid[start:end_pad])
                if needs_w:
                    if dw is None:
                        if accum_dtype == weight.dtype:
                            dw = torch.mm(logits_c.t(), hc)
                        else:
                            dw = torch.mm(logits_c.t(), hc, out_dtype=accum_dtype)
                    else:
                        if accum_dtype == weight.dtype:
                            torch.addmm(dw, logits_c.t(), hc, out=dw)
                        else:
                            torch.addmm(dw, logits_c.t(), hc, out_dtype=accum_dtype, out=dw)

            loss = loss_sum * inv_denom_t if has_inv_denom_ptr else loss_sum * inv_denom_scalar
            acc = correct_sum.float() / float(n_valid)
            dh_out = dh_valid[:n_valid] if needs_dh_valid and dh_valid is not None else empty

            ctx.save_for_backward(
                valid_idx_t,
                dh_out,
                dw if needs_w else empty,
                rstd,
                h3 if apply_norm else empty,
                norm_weight if has_norm_w else empty,
            )
            ctx.backend_used = "chunked"

        ctx.h_shape = hidden.shape
        ctx.h3_shape = h3.shape
        ctx.h3_strides = h3.stride()
        ctx.w_shape = weight.shape
        ctx.norm_w_shape = norm_weight.shape if norm_weight is not None else None
        ctx.h_dtype = hidden.dtype
        ctx.w_dtype = weight.dtype
        ctx.norm_w_dtype = norm_weight.dtype if norm_weight is not None else None
        ctx.needs_h = needs_h
        ctx.needs_w = needs_w
        ctx.needs_norm_w = needs_norm_w
        ctx.apply_norm = apply_norm
        ctx.has_norm_w = has_norm_w
        ctx.n_valid = n_valid
        ctx.seq_valid = seq_valid
        ctx.weight_owner_id = weight_owner_id
        ctx.mark_non_differentiable(acc)
        return loss, acc

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        grad_h = None
        grad_w = None
        grad_norm_w = None

        if ctx.n_valid == 0:
            device = ctx.saved_tensors[0].device
            if ctx.needs_h:
                grad_h = torch.zeros(ctx.h_shape, device=device, dtype=ctx.h_dtype)
            if ctx.needs_w:
                grad_w = torch.zeros(ctx.w_shape, device=device, dtype=ctx.w_dtype)
                if ctx.weight_owner_id is not None:
                    early_rs_hook = _early_lm_head_rs_hooks.get(ctx.weight_owner_id)
                    if early_rs_hook is not None and early_rs_hook(grad_w):
                        grad_w = None
            if ctx.needs_norm_w:
                grad_norm_w = torch.zeros(ctx.norm_w_shape, device=device, dtype=ctx.norm_w_dtype)
            return (grad_h, grad_w, grad_norm_w) + (None,) * 15

        n_valid = ctx.n_valid
        seq_valid = ctx.seq_valid
        H = ctx.w_shape[1]
        V = ctx.w_shape[0]
        block_h = min(8192, triton.next_power_of_2(H))

        if ctx.backend_used == "cce_exact":
            (
                valid_idx,
                h_valid,
                weight,
                t_valid,
                lse,
                target_grad,
                rstd,
                h3,
                norm_weight,
                inv_denom_t,
            ) = ctx.saved_tensors
            device = valid_idx.device
            needs_dh_valid = ctx.needs_h or ctx.needs_norm_w
            dh_valid = torch.zeros((n_valid, H), device=device, dtype=torch.float32) if needs_dh_valid else h_valid
            dw = torch.empty((V, H), device=device, dtype=torch.float32) if ctx.needs_w else weight

            block_m, block_n, block_k = 64, 128, 64
            _cce_softcap_bwd_kernel[(triton.cdiv(V, block_n),)](
                h_valid,
                weight,
                t_valid,
                lse,
                target_grad,
                inv_denom_t if ctx.has_inv_denom_ptr else lse,
                grad_loss,
                dh_valid,
                dw,
                n_valid,
                V,
                H,
                h_valid.stride(0),
                weight.stride(0),
                dh_valid.stride(0),
                dw.stride(0),
                ctx.scale_val,
                ctx.cap_val,
                ctx.inv_cap_val,
                ctx.inv_denom_scalar,
                HAS_SCALE=ctx.has_scale,
                HAS_SOFTCAP=ctx.has_softcap,
                HAS_INV_DENOM_PTR=ctx.has_inv_denom_ptr,
                APPLY_GRAD_LOSS=True,
                NEEDS_H=needs_dh_valid,
                NEEDS_W=ctx.needs_w,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=8,
                num_stages=2,
            )
            grad_loss_for_norm = torch.ones((), device=device, dtype=torch.float32)
        else:
            valid_idx, dh_valid, dw, rstd, h3, norm_weight = ctx.saved_tensors
            device = valid_idx.device
            grad_loss_for_norm = grad_loss

        if ctx.needs_w:
            numel = dw.numel()
            dw_grid = _persistent_dw_grid(device, numel, _SCALE_CAST_BLOCK_SIZE)
            if ctx.backend_used == "cce_exact":
                grad_w = torch.empty(ctx.w_shape, device=device, dtype=ctx.w_dtype)
                _scale_cast_dw_kernel[(dw_grid,)](
                    dw,
                    grad_w,
                    grad_loss_for_norm,
                    numel,
                    BLOCK_SIZE=_SCALE_CAST_BLOCK_SIZE,
                    num_warps=8,
                )
            elif dw.dtype == ctx.w_dtype:
                _scale_dw_inplace_kernel[(dw_grid,)](
                    dw,
                    grad_loss,
                    numel,
                    BLOCK_SIZE=_SCALE_CAST_BLOCK_SIZE,
                    num_warps=8,
                )
                grad_w = dw
            else:
                grad_w = torch.empty(ctx.w_shape, device=device, dtype=ctx.w_dtype)
                _scale_cast_dw_kernel[(dw_grid,)](
                    dw,
                    grad_w,
                    grad_loss,
                    numel,
                    BLOCK_SIZE=_SCALE_CAST_BLOCK_SIZE,
                    num_warps=8,
                )
            if ctx.weight_owner_id is not None and grad_w is not None:
                early_rs_hook = _early_lm_head_rs_hooks.get(ctx.weight_owner_id)
                if early_rs_hook is not None and early_rs_hook(grad_w):
                    grad_w = None

        if ctx.needs_h or ctx.needs_norm_w:
            if ctx.apply_norm:
                grad_h = (
                    torch.zeros(ctx.h_shape, device=device, dtype=ctx.h_dtype)
                    if ctx.needs_h
                    else torch.empty((1,), device=device, dtype=ctx.h_dtype)
                )
                gh3 = grad_h.view(ctx.h3_shape) if ctx.needs_h else grad_h
                gh_strides = gh3.stride() if ctx.needs_h else (0, 0, 0)

                if block_h >= H:
                    n_ctas = min(n_valid, 256)
                    partial_dw = (
                        torch.empty((n_ctas, H), device=device, dtype=torch.float32)
                        if ctx.needs_norm_w
                        else torch.empty((1,), device=device, dtype=torch.float32)
                    )
                else:
                    n_ctas = n_valid
                    partial_dw = (
                        torch.zeros((H,), device=device, dtype=torch.float32)
                        if ctx.needs_norm_w
                        else torch.empty((1,), device=device, dtype=torch.float32)
                    )

                _rmsnorm_bwd_scatter_kernel[(n_ctas,)](
                    h3,
                    norm_weight if ctx.has_norm_w else h3,
                    dh_valid,
                    rstd,
                    valid_idx,
                    grad_loss_for_norm,
                    gh3,
                    partial_dw,
                    n_valid,
                    seq_valid,
                    ctx.h3_strides[0],
                    ctx.h3_strides[1],
                    ctx.h3_strides[2],
                    dh_valid.stride(0),
                    gh_strides[0],
                    gh_strides[1],
                    gh_strides[2],
                    H=H,
                    BLOCK_H=block_h,
                    HAS_NORM_W=ctx.has_norm_w,
                    NEEDS_H=ctx.needs_h,
                    NEEDS_NORM_W=ctx.needs_norm_w,
                    num_warps=8 if block_h <= 4096 else 16,
                )
                if not ctx.needs_h:
                    grad_h = None
                if ctx.needs_norm_w:
                    grad_norm_w = (partial_dw.sum(dim=0) if block_h >= H else partial_dw).to(ctx.norm_w_dtype)
            elif ctx.needs_h:
                grad_h = torch.zeros(ctx.h_shape, device=device, dtype=ctx.h_dtype)
                gh3 = grad_h.view(ctx.h3_shape)
                _scale_scatter_dh_kernel[(n_valid,)](
                    dh_valid,
                    valid_idx,
                    grad_loss_for_norm,
                    gh3,
                    n_valid,
                    seq_valid,
                    dh_valid.stride(0),
                    gh3.stride(0),
                    gh3.stride(1),
                    gh3.stride(2),
                    H=H,
                    BLOCK_H=block_h,
                    num_warps=8 if block_h <= 4096 else 16,
                )

        return (grad_h, grad_w, grad_norm_w) + (None,) * 15


def fused_rmsnorm_masked_softcap_ce(
    hidden: torch.Tensor,
    norm_weight: torch.Tensor | None,
    weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    shift_labels: torch.Tensor | None = None,
    eps: float = 1e-5,
    logit_scale: float | None = None,
    softcap: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    num_items_in_batch: torch.Tensor | int | float | None = None,
    valid_idx: torch.Tensor | None = None,
    chunk_size: int | None = None,
    ce_block_size: int = _DEFAULT_CE_BLOCK_SIZE,
    ce_num_warps: int = _DEFAULT_CE_NUM_WARPS,
    backend: str = "auto",
    dw_accum_dtype: torch.dtype | None = None,
    weight_owner_id: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compacted standard RMSNorm (``x * rstd * norm_weight``) + softcapped linear CE over non-ignored tokens."""
    if not hidden.is_cuda or not weight.is_cuda:
        return _eager_masked_softcap_ce(
            hidden,
            norm_weight,
            weight,
            labels,
            shift_labels,
            eps,
            logit_scale,
            softcap,
            ignore_index,
            num_items_in_batch,
            valid_idx,
            apply_norm=True,
        )
    return _FusedMaskedSoftcapCE.apply(
        hidden,
        weight,
        norm_weight,
        labels,
        shift_labels,
        valid_idx,
        num_items_in_batch,
        True,
        eps,
        logit_scale,
        softcap,
        ignore_index,
        chunk_size,
        ce_block_size,
        ce_num_warps,
        backend,
        dw_accum_dtype,
        weight_owner_id,
    )


def fused_masked_softcap_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    shift_labels: torch.Tensor | None = None,
    logit_scale: float | None = None,
    softcap: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    num_items_in_batch: torch.Tensor | int | float | None = None,
    valid_idx: torch.Tensor | None = None,
    chunk_size: int | None = None,
    ce_block_size: int = _DEFAULT_CE_BLOCK_SIZE,
    ce_num_warps: int = _DEFAULT_CE_NUM_WARPS,
    backend: str = "auto",
    dw_accum_dtype: torch.dtype | None = None,
    weight_owner_id: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Next-token CE loss and token accuracy over non-ignored positions of ``hidden [B, S, H]`` against ``weight [V, H]``
    under ``softcap(logit_scale * (hidden @ weight.T))``, never materializing full ``[B, S, V]`` logits."""
    if not hidden.is_cuda or not weight.is_cuda:
        return _eager_masked_softcap_ce(
            hidden,
            None,
            weight,
            labels,
            shift_labels,
            1e-5,
            logit_scale,
            softcap,
            ignore_index,
            num_items_in_batch,
            valid_idx,
            apply_norm=False,
        )
    return _FusedMaskedSoftcapCE.apply(
        hidden,
        weight,
        None,
        labels,
        shift_labels,
        valid_idx,
        num_items_in_batch,
        False,
        1e-5,
        logit_scale,
        softcap,
        ignore_index,
        chunk_size,
        ce_block_size,
        ce_num_warps,
        backend,
        dw_accum_dtype,
        weight_owner_id,
    )


def warm_softcap_ce_kernel(
    device: torch.device,
    dtype: torch.dtype,
    *,
    hidden_size: int = 6656,
    has_scale: bool = True,
    has_softcap: bool = True,
) -> None:
    """Pre-compile the softcapped CE CUDA/Triton binaries at load so no first-step compilation stalls training."""
    if device.type != "cuda":
        return
    logit_scale = 0.5 if has_scale else None
    softcap = 20.0 if has_softcap else None
    if env_flag("HALO_CUDA_SOFTCAP_CE", True):
        get_softcap_ce_cuda_ext()
    h = torch.zeros((1, 4, hidden_size), device=device, dtype=dtype, requires_grad=True)
    nw = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=True)
    w = torch.zeros((64, hidden_size), device=device, dtype=dtype, requires_grad=True)
    labels = torch.tensor([[1, 2, 3, LABEL_IGNORE_INDEX]], device=device, dtype=torch.long)
    num_items = torch.tensor(2, device=device, dtype=torch.long)

    loss, _ = fused_rmsnorm_masked_softcap_ce(
        h, nw, w, labels, logit_scale=logit_scale, softcap=softcap, backend="chunked"
    )
    loss.backward()
    h.grad = nw.grad = w.grad = None

    loss2, _ = fused_rmsnorm_masked_softcap_ce(
        h, nw, w, labels, logit_scale=logit_scale, softcap=softcap, num_items_in_batch=num_items, backend="chunked"
    )
    (loss2 * 0.5).backward()
    h.grad = nw.grad = w.grad = None

    loss3, _ = fused_masked_softcap_ce(
        h, w, labels, logit_scale=logit_scale, softcap=softcap, num_items_in_batch=num_items, backend="chunked"
    )
    loss3.backward()
    h.grad = w.grad = None
