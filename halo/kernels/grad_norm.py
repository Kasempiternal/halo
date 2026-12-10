"""Persistent single-launch Triton multi-tensor squared L2 norm with contiguous CTA slices and fp32 accumulation."""

from __future__ import annotations

import weakref
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import triton
import triton.language as tl

from halo.env import env_flag

_TABLE_SIZE = 1024
_HALVINGS = _TABLE_SIZE.bit_length() - 1
_BLOCK_SIZE = 4096
_MAX_STAGING_SLOTS = 16
_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float32})
_staging_pool: dict[int, list[list[Any]]] = {}
_max_ctas_cache: dict[int, int] = {}
_TensorKey = tuple[int, int, torch.dtype, int]
# Per CUDA device index: list of ({key: weakref(tensor)}, sq_tensor) computed on the active compute stream.
_precomputed_buckets: dict[int, list[tuple[dict[_TensorKey, weakref.ReferenceType[torch.Tensor]], torch.Tensor]]] = {}
_MAX_PLAN_CACHE_ENTRIES = 64


@dataclass
class _ChunkLaunchPlan:
    """Cached static layout for a homogeneous CUDA L2-norm chunk."""

    n_t: int
    first_blocks_np: np.ndarray
    numels_np: np.ndarray
    total_blocks: int
    grid: int
    elem_size: int
    elem_shift: int
    elem_align: int
    last_ptrs: tuple[int, ...] | None = None
    last_table_dev: torch.Tensor | None = None
    last_all_aligned: bool = False


@dataclass(frozen=True)
class _NormPlan:
    """Cached top-level grouping and chunk plans for ``multi_tensor_l2_norm_sq``."""

    n_shards: int
    numels_list: list[int]
    dtypes_list: list[torch.dtype]
    devices_list: list[torch.device]
    contig_list: list[bool]
    # Each entry: (indices_or_None, chunk_device, non_empty_indices_or_None, chunk_plan_or_None)
    chunks: tuple[tuple[tuple[int, ...] | None, torch.device, tuple[int, ...] | None, _ChunkLaunchPlan | None], ...]
    fallback_indices: tuple[int, ...]


_chunk_plan_cache: dict[tuple[int, torch.dtype, int, tuple[int, ...]], _ChunkLaunchPlan] = {}
_norm_plan_cache: dict[tuple[int, int], _NormPlan] = {}


def _entry_is_alive(refs: dict[_TensorKey, weakref.ReferenceType[torch.Tensor]]) -> bool:
    for key, ref in refs.items():
        tensor = ref()
        if tensor is None or tensor._version != key[3]:
            return False
    return bool(refs)


def _max_ctas_for(device: torch.device) -> int:
    """4 persistent CTAs per SM to saturate HBM bandwidth across Hopper/Blackwell GPUs."""
    dev_idx = 0 if device.index is None else device.index
    cached = _max_ctas_cache.get(dev_idx)
    if cached is None:
        cached = max(64, 4 * torch.cuda.get_device_properties(device).multi_processor_count)
        _max_ctas_cache[dev_idx] = cached
    return cached


def _tensor_key(t: torch.Tensor) -> tuple[int, int, torch.dtype, int]:
    return (t.data_ptr(), t.numel(), t.dtype, t._version)


def clear_precomputed_l2_norm_sq(device: torch.device | None = None) -> None:
    """Drop any unconsumed precomputed squared-norm entries."""
    if device is None:
        _precomputed_buckets.clear()
        return
    dev_idx = 0 if device.index is None else device.index
    _precomputed_buckets.pop(dev_idx, None)


def _evict_overlapping_ptrs(dev_idx: int, ptrs: set[int]) -> None:
    """Drop cached entries whose tracked data_ptr overlaps ``ptrs`` or whose tensor died/mutated."""
    entries = _precomputed_buckets.get(dev_idx)
    if not entries:
        return
    kept = [(refs, sq) for refs, sq in entries if _entry_is_alive(refs) and not any(k[0] in ptrs for k in refs)]
    if len(kept) != len(entries):
        if kept:
            _precomputed_buckets[dev_idx] = kept
        else:
            _precomputed_buckets.pop(dev_idx, None)


def invalidate_precomputed_l2_norm_sq(tensors: Sequence[torch.Tensor]) -> None:
    """Evict precomputed squared-norm entries covering any CUDA tensor in ``tensors`` (e.g. after in-place NCCL)."""
    if not _precomputed_buckets or not tensors:
        return
    ptrs_by_dev: dict[int, set[int]] = defaultdict(set)
    for t in tensors:
        if t.is_cuda and t.numel() > 0:
            dev_idx = 0 if t.device.index is None else t.device.index
            if dev_idx in _precomputed_buckets:
                ptrs_by_dev[dev_idx].add(t.data_ptr())
    for dev_idx, ptrs in ptrs_by_dev.items():
        _evict_overlapping_ptrs(dev_idx, ptrs)


def register_precomputed_l2_norm_sq(tensor: torch.Tensor, sq: torch.Tensor) -> None:
    """Register an externally computed fp32 squared L2 norm scalar for ``tensor`` (keyed by ptr/numel/dtype/version)."""
    if not (tensor.is_cuda and tensor.is_contiguous() and tensor.numel() > 0):
        return
    dev_idx = 0 if tensor.device.index is None else tensor.device.index
    key = _tensor_key(tensor)
    _evict_overlapping_ptrs(dev_idx, {key[0]})
    _precomputed_buckets.setdefault(dev_idx, []).append(({key: weakref.ref(tensor)}, sq))


def register_precomputed_l2_norm_sq_group(tensors: Sequence[torch.Tensor], sq: torch.Tensor) -> None:
    """Register a coalesced fp32 squared L2 norm scalar covering all ``tensors`` (reduces stack/sum dispatch overhead)."""
    if not tensors:
        return
    if any(not (t.is_cuda and t.is_contiguous() and t.numel() > 0) for t in tensors):
        return
    dev_idx = 0 if tensors[0].device.index is None else tensors[0].device.index
    if any((0 if t.device.index is None else t.device.index) != dev_idx for t in tensors):
        return
    refs = {_tensor_key(t): weakref.ref(t) for t in tensors}
    if len(refs) != len(tensors):
        return
    _evict_overlapping_ptrs(dev_idx, {k[0] for k in refs})
    _precomputed_buckets.setdefault(dev_idx, []).append((refs, sq))


def pop_precomputed_l2_norm_sq_map(device: torch.device) -> dict[int, torch.Tensor]:
    """Pop single-tensor precomputed squared-norm entries for ``device`` as ``{data_ptr: sq_tensor}``."""
    dev_idx = 0 if device.index is None else device.index
    entries = _precomputed_buckets.pop(dev_idx, None)
    if not entries:
        return {}
    out: dict[int, torch.Tensor] = {}
    for refs, sq in entries:
        if len(refs) == 1 and _entry_is_alive(refs):
            ptr = next(iter(refs))[0]
            out[ptr] = sq
    return out


def precompute_l2_norm_sq(shards: Sequence[torch.Tensor], *, device: torch.device) -> None:
    """Launch squared L2 norm of ``shards`` on the current CUDA stream (e.g. overlapped with async ReduceScatter)."""
    if not (device.type == "cuda" and torch.cuda.is_available() and shards):
        return
    valid = [t for t in shards if t.is_cuda and t.is_contiguous() and t.dtype in _SUPPORTED_DTYPES and t.numel() > 0]
    if not valid or len(valid) > _TABLE_SIZE:
        return
    dtype0 = valid[0].dtype
    if any(t.dtype != dtype0 or t.device != device for t in valid):
        return
    sq = _launch_chunk_l2_sq(valid, max_ctas=_max_ctas_for(device))
    if sq is None:
        return
    dev_idx = 0 if device.index is None else device.index
    refs = {_tensor_key(t): weakref.ref(t) for t in valid}
    _evict_overlapping_ptrs(dev_idx, {k[0] for k in refs})
    _precomputed_buckets.setdefault(dev_idx, []).append((refs, sq))


def precompute_missing_l2_norm_sq(shards: Sequence[torch.Tensor], *, device: torch.device) -> None:
    """Precompute squared L2 norms only for ``shards`` not already cached on ``device``, grouped by dtype."""
    if not (device.type == "cuda" and torch.cuda.is_available() and shards):
        return
    dev_idx = 0 if device.index is None else device.index
    cached_keys: set[_TensorKey] = set()
    for refs, _ in _precomputed_buckets.get(dev_idx, ()):
        if _entry_is_alive(refs):
            cached_keys.update(refs.keys())
    by_dtype: dict[torch.dtype, list[torch.Tensor]] = defaultdict(list)
    seen_keys: set[_TensorKey] = set()
    for t in shards:
        if not (t.is_cuda and t.is_contiguous() and t.dtype in _SUPPORTED_DTYPES and t.numel() > 0 and t.device == device):
            continue
        k = _tensor_key(t)
        if k in cached_keys or k in seen_keys:
            continue
        seen_keys.add(k)
        by_dtype[t.dtype].append(t)
    for group in by_dtype.values():
        for start in range(0, len(group), _TABLE_SIZE):
            precompute_l2_norm_sq(group[start : start + _TABLE_SIZE], device=device)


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
        slot = [None, torch.empty(3 * _TABLE_SIZE, dtype=torch.int64, pin_memory=device.type == "cuda")]
        pool.append(slot)
        return slot
    oldest = pool.pop(0)
    oldest[0].synchronize()
    pool.append(oldest)
    return oldest


def _get_or_build_chunk_plan(
    non_empty: Sequence[torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
    max_ctas_val: int,
    numels_tuple: tuple[int, ...] | None = None,
) -> _ChunkLaunchPlan:
    if numels_tuple is None:
        numels_tuple = tuple(t.numel() for t in non_empty)
    dev_idx = 0 if device.index is None else device.index
    key = (dev_idx, dtype, max_ctas_val, numels_tuple)
    plan = _chunk_plan_cache.get(key)
    if plan is not None:
        return plan

    n_t = len(numels_tuple)
    numels_np = np.asarray(numels_tuple, dtype=np.int64)
    blocks_per_t = (numels_np + (_BLOCK_SIZE - 1)) // _BLOCK_SIZE
    first_blocks_np = np.empty(n_t, dtype=np.int64)
    first_blocks_np[0] = 0
    if n_t > 1:
        np.cumsum(blocks_per_t[:-1], out=first_blocks_np[1:])
    total_blocks = int(first_blocks_np[-1] + blocks_per_t[-1])
    grid = min(max_ctas_val, total_blocks)
    elem_size = non_empty[0].element_size()
    plan = _ChunkLaunchPlan(
        n_t=n_t,
        first_blocks_np=first_blocks_np,
        numels_np=numels_np,
        total_blocks=total_blocks,
        grid=grid,
        elem_size=elem_size,
        elem_shift=elem_size.bit_length() - 1,
        elem_align=max(1, 16 // elem_size),
    )
    if len(_chunk_plan_cache) >= _MAX_PLAN_CACHE_ENTRIES:
        _chunk_plan_cache.clear()
    _chunk_plan_cache[key] = plan
    return plan


def _launch_chunk_l2_sq_with_plan(non_empty: Sequence[torch.Tensor], plan: _ChunkLaunchPlan) -> torch.Tensor | None:
    base = non_empty[0]
    device = base.device
    ptrs = [t.data_ptr() for t in non_empty]
    ptrs_tuple = tuple(ptrs)
    if plan.last_ptrs == ptrs_tuple and plan.last_table_dev is not None:
        partials = torch.empty((plan.grid,), device=device, dtype=torch.float32)
        _multi_tensor_l2_sq_kernel[(plan.grid,)](
            base,
            plan.last_table_dev,
            partials,
            plan.n_t,
            plan.total_blocks,
            plan.grid,
            TABLE_SIZE=_TABLE_SIZE,
            HALVINGS=_HALVINGS,
            BLOCK_SIZE=_BLOCK_SIZE,
            ALIGNED=plan.last_all_aligned,
            ELEM_ALIGN=plan.elem_align,
            num_warps=8,
        )
        return partials.sum()

    base_ptr = ptrs[0]
    ptrs_u64 = np.array(ptrs, dtype=np.uint64)
    byte_offs_i64 = (ptrs_u64 - np.uint64(base_ptr)).view(np.int64)
    if (byte_offs_i64 & (plan.elem_size - 1)).any():
        return None
    all_aligned = ((base_ptr & 15) == 0) and not bool((byte_offs_i64 & 15).any())
    offsets_np = byte_offs_i64 >> plan.elem_shift

    slot = _acquire_staging_slot(device)
    table_host = slot[1][: 3 * plan.n_t].view(3, plan.n_t)
    table_np = np.asarray(table_host)
    table_np[0] = plan.first_blocks_np
    table_np[1] = plan.numels_np
    table_np[2] = offsets_np
    table_dev = table_host.to(device, non_blocking=True)
    if not torch.cuda.is_current_stream_capturing():
        plan.last_ptrs = ptrs_tuple
        plan.last_table_dev = table_dev
        plan.last_all_aligned = all_aligned

    partials = torch.empty((plan.grid,), device=device, dtype=torch.float32)
    _multi_tensor_l2_sq_kernel[(plan.grid,)](
        base,
        table_dev,
        partials,
        plan.n_t,
        plan.total_blocks,
        plan.grid,
        TABLE_SIZE=_TABLE_SIZE,
        HALVINGS=_HALVINGS,
        BLOCK_SIZE=_BLOCK_SIZE,
        ALIGNED=all_aligned,
        ELEM_ALIGN=plan.elem_align,
        num_warps=8,
    )
    ev = slot[0]
    if ev is None:
        ev = torch.cuda.Event()
        slot[0] = ev
    ev.record(torch.cuda.current_stream(device))
    return partials.sum()


def _launch_chunk_l2_sq(chunk: Sequence[torch.Tensor], *, max_ctas: int | None = None) -> torch.Tensor | None:
    non_empty = [t for t in chunk if t.numel() > 0]
    if not non_empty:
        return torch.zeros((), device=chunk[0].device, dtype=torch.float32)
    if env_flag("HALO_FAST_GRAD_NORM", False):
        base = non_empty[0]
        device = base.device
        max_ctas_val = max_ctas if max_ctas is not None else _max_ctas_for(device)
        plan = _get_or_build_chunk_plan(non_empty, device, base.dtype, max_ctas_val)
        return _launch_chunk_l2_sq_with_plan(non_empty, plan)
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


def _run_norm_plan(shards: Sequence[torch.Tensor], plan: _NormPlan, *, device: torch.device) -> torch.Tensor:
    acc: torch.Tensor | None = None
    fallback: list[torch.Tensor] = [shards[i] for i in plan.fallback_indices] if plan.fallback_indices else []
    for chunk_indices, chunk_dev, ne_indices, chunk_plan in plan.chunks:
        if chunk_plan is None:
            chunk_sq = torch.zeros((), device=chunk_dev, dtype=torch.float32)
        else:
            if ne_indices is None:
                non_empty = shards if chunk_indices is None else [shards[i] for i in chunk_indices]
            else:
                non_empty = [shards[i] for i in ne_indices]
            chunk_sq = _launch_chunk_l2_sq_with_plan(non_empty, chunk_plan)
            if chunk_sq is None:
                chunk = shards if chunk_indices is None else [shards[i] for i in chunk_indices]
                fallback.extend(chunk)
                continue
        chunk_sq = chunk_sq.to(device)
        acc = chunk_sq if acc is None else acc + chunk_sq

    if fallback:
        norms = torch._foreach_norm(fallback, dtype=torch.float32)
        fb_sq = torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device)
        acc = fb_sq if acc is None else acc + fb_sq

    return torch.zeros((), device=device, dtype=torch.float32) if acc is None else acc


def _build_norm_plan(shards: Sequence[torch.Tensor]) -> _NormPlan:
    numels_list = [t.numel() for t in shards]
    dtypes_list = [t.dtype for t in shards]
    devices_list = [t.device for t in shards]
    contig_list = [t.is_contiguous() for t in shards]
    grouped_idx: dict[tuple[torch.device, torch.dtype], list[int]] = defaultdict(list)
    fallback_idx: list[int] = []
    for idx, (dev, dt, is_cont) in enumerate(zip(devices_list, dtypes_list, contig_list, strict=True)):
        if dev.type == "cuda" and is_cont and dt in _SUPPORTED_DTYPES:
            grouped_idx[(dev, dt)].append(idx)
        else:
            fallback_idx.append(idx)

    chunks_out: list[
        tuple[tuple[int, ...] | None, torch.device, tuple[int, ...] | None, _ChunkLaunchPlan | None]
    ] = []
    n_shards = len(shards)
    for (chunk_dev, chunk_dt), idxs in grouped_idx.items():
        max_ctas_val = _max_ctas_for(chunk_dev)
        for start in range(0, len(idxs), _TABLE_SIZE):
            c_idxs = idxs[start : start + _TABLE_SIZE]
            ne_idxs = [i for i in c_idxs if numels_list[i] > 0]
            if not ne_idxs:
                chunks_out.append((tuple(c_idxs), chunk_dev, (), None))
                continue
            all_direct = len(c_idxs) == n_shards and len(ne_idxs) == n_shards
            ne_tensors = shards if all_direct else [shards[i] for i in ne_idxs]
            ne_numels = tuple(numels_list[i] for i in ne_idxs)
            c_plan = _get_or_build_chunk_plan(ne_tensors, chunk_dev, chunk_dt, max_ctas_val, ne_numels)
            chunks_out.append(
                (
                    None if all_direct else tuple(c_idxs),
                    chunk_dev,
                    None if len(ne_idxs) == len(c_idxs) else tuple(ne_idxs),
                    c_plan,
                )
            )
    return _NormPlan(
        n_shards=n_shards,
        numels_list=numels_list,
        dtypes_list=dtypes_list,
        devices_list=devices_list,
        contig_list=contig_list,
        chunks=tuple(chunks_out),
        fallback_indices=tuple(fallback_idx),
    )


def multi_tensor_l2_norm_sq(shards: Sequence[torch.Tensor], *, device: torch.device) -> torch.Tensor:
    """Sum of squared L2 norms across ``shards`` as a 0-dim fp32 tensor on ``device``.

    Contiguous CUDA bf16/fp32 tensors run in one persistent atomic-free Triton launch per dtype (chunked at 1024
    tensors); CPU, non-contiguous, misaligned, or other dtypes fall back to ``torch._foreach_norm``.
    """
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)

    fast_mode = env_flag("HALO_FAST_GRAD_NORM", False)
    if fast_mode and device.type == "cuda" and not _precomputed_buckets:
        dev_idx = 0 if device.index is None else device.index
        cache_key = (dev_idx, len(shards))
        plan = _norm_plan_cache.get(cache_key)
        if (
            plan is not None
            and [t.numel() for t in shards] == plan.numels_list
            and [t.dtype for t in shards] == plan.dtypes_list
            and [t.device for t in shards] == plan.devices_list
            and [t.is_contiguous() for t in shards] == plan.contig_list
        ):
            return _run_norm_plan(shards, plan, device=device)
        plan = _build_norm_plan(shards)
        if len(_norm_plan_cache) >= _MAX_PLAN_CACHE_ENTRIES:
            _norm_plan_cache.clear()
        _norm_plan_cache[cache_key] = plan
        return _run_norm_plan(shards, plan, device=device)

    acc: torch.Tensor | None = None
    remaining: list[torch.Tensor] = list(shards)
    matched_precomputed = False
    if device.type == "cuda" and _precomputed_buckets:
        dev_idx = 0 if device.index is None else device.index
        cached = _precomputed_buckets.pop(dev_idx, None)
        if cached:
            shard_keys = {_tensor_key(t): i for i, t in enumerate(remaining) if t.is_cuda and t.numel() > 0}
            matched_indices: set[int] = set()
            matched_sqs: list[torch.Tensor] = []
            unmatched_cached: list[tuple[dict[_TensorKey, weakref.ReferenceType[torch.Tensor]], torch.Tensor]] = []
            for refs, sq in cached:
                if not _entry_is_alive(refs):
                    continue
                if refs.keys() <= shard_keys.keys():
                    idxs = [shard_keys[k] for k in refs]
                    if not (matched_indices & set(idxs)):
                        matched_sqs.append(sq.to(device))
                        matched_indices.update(idxs)
                        continue
                unmatched_cached.append((refs, sq))
            if unmatched_cached:
                _precomputed_buckets[dev_idx] = unmatched_cached
            if matched_sqs:
                matched_precomputed = True
                acc = matched_sqs[0] if len(matched_sqs) == 1 else torch.stack(matched_sqs).sum()
                remaining = [t for i, t in enumerate(remaining) if i not in matched_indices]

    if fast_mode and device.type == "cuda" and not matched_precomputed:
        dev_idx = 0 if device.index is None else device.index
        plan = _build_norm_plan(shards)
        if len(_norm_plan_cache) >= _MAX_PLAN_CACHE_ENTRIES:
            _norm_plan_cache.clear()
        _norm_plan_cache[(dev_idx, len(shards))] = plan
        return _run_norm_plan(shards, plan, device=device)

    grouped: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = defaultdict(list)
    fallback: list[torch.Tensor] = []
    for tensor in remaining:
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


_COPY_BLOCK_I32 = 4096
_COPY_MAX_SEGS = 1024
_COPY_HALVINGS = _COPY_MAX_SEGS.bit_length() - 1
_empty_i64_cache: dict[int, torch.Tensor] = {}


@dataclass(frozen=True)
class AlignedCopyPlan:
    """Cached GPU metadata for single-launch 16B-aligned multi-segment pack/unpack."""

    device: torch.device
    flat_is_dst: bool
    param_ptrs: torch.Tensor
    flat_offs: torch.Tensor
    n_i32s: torch.Tensor
    first_blk: torch.Tensor
    n_segs: int
    total_blks: int
    small_ptrs: torch.Tensor
    small_offs: torch.Tensor
    small_n16: torch.Tensor
    n_small: int
    zero_offs: torch.Tensor
    zero_n16: torch.Tensor
    n_zeros: int


@triton.jit(do_not_specialize=["n_segs", "total_blks", "grid_size", "n_small", "n_zeros"])
def _aligned16_flat_copy_kernel(
    flat_ptr,
    param_ptrs,
    flat_offs,
    n_i32s,
    first_blk,
    n_segs,
    total_blks,
    grid_size,
    small_ptrs,
    small_offs,
    small_n16,
    n_small,
    zero_offs,
    zero_n16,
    n_zeros,
    FLAT_IS_DST: tl.constexpr,
    BLOCK_I32: tl.constexpr,
    MAX_SEGS: tl.constexpr,
    HALVINGS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    flat_i64 = flat_ptr.to(tl.int64)
    if pid == 0:
        for s in range(n_small):
            p16 = tl.load(small_ptrs + s).to(tl.pointer_type(tl.uint16))
            f16 = (flat_i64 + tl.load(small_offs + s)).to(tl.pointer_type(tl.uint16))
            cnt = tl.load(small_n16 + s)
            for j in range(cnt):
                if FLAT_IS_DST:
                    tl.store(f16 + j, tl.load(p16 + j))
                else:
                    tl.store(p16 + j, tl.load(f16 + j))
        if FLAT_IS_DST:
            for z in range(n_zeros):
                z16 = (flat_i64 + tl.load(zero_offs + z)).to(tl.pointer_type(tl.uint16))
                cnt = tl.load(zero_n16 + z)
                for j in range(cnt):
                    tl.store(z16 + j, tl.zeros((), dtype=tl.uint16))

    ns = n_segs.to(tl.int64)
    nb = total_blks.to(tl.int64)
    g = grid_size.to(tl.int64)
    per = (nb + g - 1) // g
    b_start = pid * per
    b_end = tl.minimum(b_start + per, nb)
    if b_start >= b_end or ns <= 0:
        return
    slot = tl.zeros((), dtype=tl.int64)
    for lvl in tl.static_range(HALVINGS):
        probe = tl.minimum(slot + (MAX_SEGS >> (lvl + 1)), ns - 1)
        slot = tl.where(tl.load(first_blk + probe) <= b_start, probe, slot)
    offs = tl.arange(0, BLOCK_I32)
    b = b_start
    while b < b_end:
        fb = tl.load(first_blk + slot)
        ne = tl.load(n_i32s + slot)
        p4 = tl.multiple_of(tl.load(param_ptrs + slot).to(tl.pointer_type(tl.int32)), 4)
        f4 = tl.multiple_of((flat_i64 + tl.load(flat_offs + slot)).to(tl.pointer_type(tl.int32)), 4)
        sp = p4 if FLAT_IS_DST else f4
        dp = f4 if FLAT_IS_DST else p4
        s_blks = (ne + BLOCK_I32 - 1) // BLOCK_I32
        end_b = tl.minimum(fb + s_blks, b_end)
        full_b = tl.minimum(fb + (ne // BLOCK_I32), end_b)
        while b < full_b:
            base = (b - fb) * BLOCK_I32
            x = tl.load(sp + base + offs, eviction_policy="evict_first")
            tl.store(dp + base + offs, x, eviction_policy="evict_first")
            b += 1
        if b < end_b:
            base = (b - fb) * BLOCK_I32
            rem = (ne - base).to(tl.int32)
            m = offs < rem
            x = tl.load(sp + base + offs, mask=m, other=0, eviction_policy="evict_first")
            tl.store(dp + base + offs, x, mask=m, eviction_policy="evict_first")
            b += 1
        slot += 1


def _empty_i64(device: torch.device) -> torch.Tensor:
    dev_idx = 0 if device.index is None else device.index
    t = _empty_i64_cache.get(dev_idx)
    if t is None:
        t = torch.empty(0, device=device, dtype=torch.int64)
        _empty_i64_cache[dev_idx] = t
    return t


def build_aligned_copy_plan(
    segments: Sequence[tuple[int, int, int]],
    *,
    flat_is_dst: bool,
    device: torch.device,
    zeros: Sequence[tuple[int, int]] = (),
) -> AlignedCopyPlan | None:
    """Build GPU segment table for ``(param_ptr, flat_byte_off, n_bytes)`` copies with 16B alignment."""
    pp, fo, ni, fb = [], [], [], []
    sp, so, sn = [], [], []
    tot = 0
    for param_ptr, flat_off, n_bytes in segments:
        if n_bytes <= 0:
            continue
        if (n_bytes & 1) != 0 or (param_ptr & 1) != 0 or (flat_off & 1) != 0:
            return None
        if (param_ptr & 15) == 0 and (flat_off & 15) == 0:
            vec_bytes = n_bytes & ~15
            tail_bytes = n_bytes & 15
            if vec_bytes > 0:
                n_i32 = vec_bytes >> 2
                pp.append(param_ptr)
                fo.append(flat_off)
                ni.append(n_i32)
                fb.append(tot)
                tot += (n_i32 + _COPY_BLOCK_I32 - 1) // _COPY_BLOCK_I32
            if tail_bytes > 0:
                sp.append(param_ptr + vec_bytes)
                so.append(flat_off + vec_bytes)
                sn.append(tail_bytes >> 1)
        elif n_bytes <= 4096:
            sp.append(param_ptr)
            so.append(flat_off)
            sn.append(n_bytes >> 1)
        else:
            return None
    if len(pp) > _COPY_MAX_SEGS:
        return None
    zo, zn = [], []
    for z_off, z_bytes in zeros:
        if z_bytes <= 0:
            continue
        if (z_off & 1) != 0 or (z_bytes & 1) != 0:
            return None
        zo.append(z_off)
        zn.append(z_bytes >> 1)
    emp = _empty_i64(device)
    return AlignedCopyPlan(
        device=device,
        flat_is_dst=flat_is_dst,
        param_ptrs=torch.tensor(pp, device=device, dtype=torch.int64) if pp else emp,
        flat_offs=torch.tensor(fo, device=device, dtype=torch.int64) if fo else emp,
        n_i32s=torch.tensor(ni, device=device, dtype=torch.int64) if ni else emp,
        first_blk=torch.tensor(fb, device=device, dtype=torch.int64) if fb else emp,
        n_segs=len(pp),
        total_blks=tot,
        small_ptrs=torch.tensor(sp, device=device, dtype=torch.int64) if sp else emp,
        small_offs=torch.tensor(so, device=device, dtype=torch.int64) if so else emp,
        small_n16=torch.tensor(sn, device=device, dtype=torch.int64) if sn else emp,
        n_small=len(sp),
        zero_offs=torch.tensor(zo, device=device, dtype=torch.int64) if zo else emp,
        zero_n16=torch.tensor(zn, device=device, dtype=torch.int64) if zn else emp,
        n_zeros=len(zo),
    )


def launch_aligned_copy_plan(plan: AlignedCopyPlan, flat_buf: torch.Tensor, *, max_ctas: int | None = None) -> bool:
    """Launch cached 16B-aligned multi-segment pack/unpack against ``flat_buf`` on the active CUDA stream."""
    if (flat_buf.data_ptr() & 15) != 0:
        return False
    cap = max_ctas if max_ctas is not None else max(64, _max_ctas_for(plan.device) // 2)
    grid = max(1, min(cap, max(plan.total_blks, 1)))
    _aligned16_flat_copy_kernel[(grid,)](
        flat_buf,
        plan.param_ptrs,
        plan.flat_offs,
        plan.n_i32s,
        plan.first_blk,
        plan.n_segs,
        plan.total_blks,
        grid,
        plan.small_ptrs,
        plan.small_offs,
        plan.small_n16,
        plan.n_small,
        plan.zero_offs,
        plan.zero_n16,
        plan.n_zeros,
        FLAT_IS_DST=plan.flat_is_dst,
        BLOCK_I32=_COPY_BLOCK_I32,
        MAX_SEGS=_COPY_MAX_SEGS,
        HALVINGS=_COPY_HALVINGS,
        num_warps=8,
    )
    return True


def warm_grad_norm_kernels(device: torch.device) -> None:
    """Pre-compile the persistent multi-tensor L2 norm and aligned pack/unpack Triton kernels at load time."""
    if device.type != "cuda":
        return
    for dtype in (torch.bfloat16, torch.float32):
        t_aligned = torch.zeros((16,), device=device, dtype=dtype)
        multi_tensor_l2_norm_sq([t_aligned], device=device)
        t_unaligned = torch.zeros((17,), device=device, dtype=dtype)[1:]
        multi_tensor_l2_norm_sq([t_unaligned], device=device)
    buf_a = torch.zeros((32,), device=device, dtype=torch.bfloat16)
    buf_b = torch.zeros((32,), device=device, dtype=torch.bfloat16)
    for flat_is_dst in (True, False):
        plan = build_aligned_copy_plan(
            [(buf_a.data_ptr(), 0, 32)],
            flat_is_dst=flat_is_dst,
            device=device,
            zeros=[(32, 4)] if flat_is_dst else (),
        )
        if plan is not None:
            launch_aligned_copy_plan(plan, buf_b)
