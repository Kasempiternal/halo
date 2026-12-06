"""Persistent single-launch Triton multi-tensor squared L2 norm with vectorized loads and fp32 accumulation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import torch
import triton
import triton.language as tl

_TABLE_SIZE = 512
_HALVINGS = _TABLE_SIZE.bit_length() - 1
_BLOCK_SIZE = 4096
# 4 persistent CTAs per SM across 132 Hopper SMs to saturate HBM3 bandwidth.
_MAX_CTAS = 528
_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float32})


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
    step = grid_size.to(tl.int64)
    lane_offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    blk = pid
    while blk < n_blk:
        slot = tl.zeros((), dtype=tl.int64)
        for level in tl.static_range(HALVINGS):
            probe = tl.minimum(slot + (TABLE_SIZE >> (level + 1)), n_t - 1)
            slot = tl.where(tl.load(table_ptr + probe) <= blk, probe, slot)
        first_b = tl.load(table_ptr + slot)
        n_elem = tl.load(table_ptr + n_t + slot)
        t_off = tl.load(table_ptr + 2 * n_t + slot)
        blk_off = (blk - first_b) * BLOCK_SIZE
        if ALIGNED:
            t_off = tl.multiple_of(t_off, ELEM_ALIGN)
        # 64-bit block base pointer supports >8 GiB arena spans while 32-bit lane offsets keep 128-bit vector loads.
        blk_ptr = base_ptr + (t_off + blk_off)
        if blk_off + BLOCK_SIZE <= n_elem:
            x = tl.load(blk_ptr + lane_offs).to(tl.float32)
        else:
            rem = (n_elem - blk_off).to(tl.int32)
            x = tl.load(blk_ptr + lane_offs, mask=lane_offs < rem, other=0.0).to(tl.float32)
        acc = tl.fma(x, x, acc)
        blk += step

    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def _launch_chunk_l2_sq(chunk: Sequence[torch.Tensor]) -> torch.Tensor | None:
    base = chunk[0]
    base_ptr = base.data_ptr()
    elem_size = base.element_size()
    elem_align = max(1, 16 // elem_size)
    first_blocks: list[int] = []
    numels: list[int] = []
    offsets: list[int] = []
    total_blocks = 0
    all_aligned = (base_ptr % 16) == 0
    for tensor in chunk:
        n = tensor.numel()
        if n == 0:
            continue
        byte_off = tensor.data_ptr() - base_ptr
        if byte_off % elem_size != 0:
            return None
        if (byte_off % 16) != 0:
            all_aligned = False
        first_blocks.append(total_blocks)
        numels.append(n)
        offsets.append(byte_off // elem_size)
        total_blocks += (n + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    if total_blocks == 0:
        return torch.zeros((), device=base.device, dtype=torch.float32)
    n_t = len(numels)
    device = base.device
    table_host = torch.empty((3, n_t), dtype=torch.int64, pin_memory=device.type == "cuda")
    table_np = table_host.numpy()
    table_np[0] = first_blocks
    table_np[1] = numels
    table_np[2] = offsets
    table_dev = table_host.to(device, non_blocking=True) if device.type == "cuda" else table_host
    grid = min(_MAX_CTAS, total_blocks)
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
    return partials.sum()


def multi_tensor_l2_norm_sq(shards: Sequence[torch.Tensor], *, device: torch.device) -> torch.Tensor:
    """Sum of squared L2 norms across ``shards`` as a 0-dim fp32 tensor on ``device``.

    Contiguous CUDA bf16/fp32 tensors run in one persistent Triton launch per dtype (chunked at 512 tensors);
    CPU, non-contiguous, misaligned, or other dtypes fall back to ``torch._foreach_norm``.
    """
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)
    grouped: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = defaultdict(list)
    fallback: list[torch.Tensor] = []
    for tensor in shards:
        if tensor.is_cuda and tensor.is_contiguous() and tensor.dtype in _SUPPORTED_DTYPES:
            grouped[(tensor.device, tensor.dtype)].append(tensor)
        else:
            fallback.append(tensor)

    acc: torch.Tensor | None = None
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
