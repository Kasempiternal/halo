"""Persistent single-launch Triton multi-tensor squared L2 norm with contiguous CTA slices and fp32 accumulation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import triton
import triton.language as tl

_TABLE_SIZE = 1024
_HALVINGS = _TABLE_SIZE.bit_length() - 1
_BLOCK_SIZE = 4096
_MAX_STAGING_SLOTS = 16
_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float32})
_staging_pool: dict[int, list[list[Any]]] = {}
_max_ctas_cache: dict[int, int] = {}


def _max_ctas_for(device: torch.device) -> int:
    """4 persistent CTAs per SM to saturate HBM bandwidth across Hopper/Blackwell GPUs."""
    dev_idx = 0 if device.index is None else device.index
    cached = _max_ctas_cache.get(dev_idx)
    if cached is None:
        cached = max(64, 4 * torch.cuda.get_device_properties(device).multi_processor_count)
        _max_ctas_cache[dev_idx] = cached
    return cached


@triton.jit(do_not_specialize=["num_tensors", "total_blocks", "grid_size"])
def _multi_tensor_l2_sq_kernel(
    base_ptr,
    table_ptr,
    out_ptr,
    num_tensors,
    total_blocks,
    grid_size,
    TABLE_SIZE: tl.constexpr,
    HALVINGS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ALIGNED: tl.constexpr,
    ELEM_ALIGN: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    n_t = num_tensors.to(tl.int64)
    n_blk = total_blocks.to(tl.int64)
    g = grid_size.to(tl.int64)
    blks_per_cta = (n_blk + g - 1) // g
    cta_start = pid * blks_per_cta
    cta_end = tl.minimum(cta_start + blks_per_cta, n_blk)
    if cta_start >= cta_end:
        tl.store(out_ptr + pid, 0.0)
        return

    slot = tl.zeros((), dtype=tl.int64)
    for level in tl.static_range(HALVINGS):
        probe = tl.minimum(slot + (TABLE_SIZE >> (level + 1)), n_t - 1)
        slot = tl.where(tl.load(table_ptr + probe) <= cta_start, probe, slot)

    lane_offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    blk = cta_start
    while blk < cta_end:
        first_b = tl.load(table_ptr + slot)
        n_elem = tl.load(table_ptr + n_t + slot)
        t_off = tl.load(table_ptr + 2 * n_t + slot)
        if ALIGNED:
            t_off = tl.multiple_of(t_off, ELEM_ALIGN)
        t_blks = (n_elem + BLOCK_SIZE - 1) // BLOCK_SIZE
        end_b = tl.minimum(first_b + t_blks, cta_end)
        full_end_b = tl.minimum(first_b + (n_elem // BLOCK_SIZE), end_b)
        while blk < full_end_b:
            blk_ptr = base_ptr + (t_off + (blk - first_b) * BLOCK_SIZE)
            x = tl.load(blk_ptr + lane_offs, eviction_policy="evict_first").to(tl.float32)
            acc = tl.fma(x, x, acc)
            blk += 1
        if blk < end_b:
            blk_off = (blk - first_b) * BLOCK_SIZE
            rem = (n_elem - blk_off).to(tl.int32)
            blk_ptr = base_ptr + (t_off + blk_off)
            x = tl.load(blk_ptr + lane_offs, mask=lane_offs < rem, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            acc = tl.fma(x, x, acc)
            blk += 1
        slot += 1

    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def _acquire_staging_slot(device: torch.device) -> list[Any]:
    dev_idx = 0 if device.index is None else device.index
    pool = _staging_pool.setdefault(dev_idx, [])
    for idx, slot in enumerate(pool):
        if slot[0] is None or slot[0].query():
            pool.append(pool.pop(idx))
            return slot
    if len(pool) < _MAX_STAGING_SLOTS:
        slot = [None, torch.empty(3 * _TABLE_SIZE, dtype=torch.int64, pin_memory=True)]
        pool.append(slot)
        return slot
    oldest = pool.pop(0)
    oldest[0].synchronize()
    pool.append(oldest)
    return oldest


def _launch_chunk_l2_sq(chunk: Sequence[torch.Tensor], *, max_ctas: int | None = None) -> torch.Tensor | None:
    non_empty = [t for t in chunk if t.numel() > 0]
    if not non_empty:
        return torch.zeros((), device=chunk[0].device, dtype=torch.float32)
    base = non_empty[0]
    base_ptr = base.data_ptr()
    elem_size = base.element_size()
    elem_align = max(1, 16 // elem_size)
    first_blocks: list[int] = []
    numels: list[int] = []
    offsets: list[int] = []
    total_blocks = 0
    all_aligned = (base_ptr % 16) == 0
    for tensor in non_empty:
        n = tensor.numel()
        byte_off = tensor.data_ptr() - base_ptr
        if byte_off % elem_size != 0:
            return None
        if (byte_off % 16) != 0:
            all_aligned = False
        first_blocks.append(total_blocks)
        numels.append(n)
        offsets.append(byte_off // elem_size)
        total_blocks += (n + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    n_t = len(numels)
    device = base.device
    slot = _acquire_staging_slot(device)
    table_host = slot[1][: 3 * n_t].view(3, n_t)
    table_np = np.asarray(table_host)
    table_np[0] = first_blocks
    table_np[1] = numels
    table_np[2] = offsets
    table_dev = table_host.to(device, non_blocking=True)
    grid = min(max_ctas if max_ctas is not None else _max_ctas_for(device), total_blocks)
    partials = torch.empty((grid,), device=device, dtype=torch.float32)
    _multi_tensor_l2_sq_kernel[(grid,)](
        base,
        table_dev,
        partials,
        n_t,
        total_blocks,
        grid,
        TABLE_SIZE=_TABLE_SIZE,
        HALVINGS=_HALVINGS,
        BLOCK_SIZE=_BLOCK_SIZE,
        ALIGNED=all_aligned,
        ELEM_ALIGN=elem_align,
        num_warps=8,
    )
    ev = slot[0]
    if ev is None:
        ev = torch.cuda.Event()
        slot[0] = ev
    ev.record(torch.cuda.current_stream(device))
    return partials.sum()


def multi_tensor_l2_norm_sq(shards: Sequence[torch.Tensor], *, device: torch.device) -> torch.Tensor:
    """Sum of squared L2 norms across ``shards`` as a 0-dim fp32 tensor on ``device``.

    Contiguous CUDA bf16/fp32 tensors run in one persistent atomic-free Triton launch per dtype (chunked at 1024
    tensors); CPU, non-contiguous, misaligned, or other dtypes fall back to ``torch._foreach_norm``.
    """
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)

    acc: torch.Tensor | None = None
    grouped: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = defaultdict(list)
    fallback: list[torch.Tensor] = []
    for tensor in shards:
        if tensor.is_cuda and tensor.is_contiguous() and tensor.dtype in _SUPPORTED_DTYPES:
            grouped[(tensor.device, tensor.dtype)].append(tensor)
        else:
            fallback.append(tensor)

    for tensors in grouped.values():
        for start in range(0, len(tensors), _TABLE_SIZE):
            chunk = tensors[start : start + _TABLE_SIZE]
            chunk_sq = _launch_chunk_l2_sq(chunk)
            if chunk_sq is None:
                fallback.extend(chunk)
                continue
            chunk_sq = chunk_sq.to(device)
            acc = chunk_sq if acc is None else acc + chunk_sq

    if fallback:
        norms = torch._foreach_norm(fallback, dtype=torch.float32)
        fb_sq = torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device)
        acc = fb_sq if acc is None else acc + fb_sq

    return torch.zeros((), device=device, dtype=torch.float32) if acc is None else acc


def warm_grad_norm_kernels(device: torch.device) -> None:
    """Pre-compile the persistent multi-tensor L2 norm Triton kernel at load time."""
    if device.type != "cuda":
        return
    for dtype in (torch.bfloat16, torch.float32):
        t_aligned = torch.zeros((16,), device=device, dtype=dtype)
        multi_tensor_l2_norm_sq([t_aligned], device=device)
        t_unaligned = torch.zeros((17,), device=device, dtype=dtype)[1:]
        multi_tensor_l2_norm_sq([t_unaligned], device=device)
