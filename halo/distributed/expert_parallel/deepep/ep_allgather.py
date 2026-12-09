"""Intranode packed NCCL AllGather/ReduceScatter backend for Expert Parallelism."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from halo.distributed.expert_parallel.deepep.backends import DeepEPBackend
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.distributed.expert_parallel.deepep.settings import EP_CAPACITY_DEDUP

# Per-group cache of (group_ref, forward_generation, n_max); holding group_ref prevents id() recycling.
_len_cache: dict[int, tuple[object, int, int]] = {}


def clear_ep_ag_len_cache() -> None:
    """Clear the per-forward token-length cache on EP teardown."""
    _len_cache.clear()


@dataclass(frozen=True)
class EPAllGatherHandle:
    """Sequence-length metadata carried from forward dispatch to combine and backward."""

    n_local: int
    n_max: int
    topk: int


def _pad_rows(tensor: torch.Tensor, target_rows: int, *, fill: float | int = 0) -> torch.Tensor:
    cur = tensor.shape[0]
    if cur == target_rows:
        return tensor if tensor.is_contiguous() else tensor.contiguous()
    if fill == 0:
        out = torch.zeros((target_rows, *tensor.shape[1:]), device=tensor.device, dtype=tensor.dtype)
    else:
        out = torch.full((target_rows, *tensor.shape[1:]), fill, device=tensor.device, dtype=tensor.dtype)
    if cur > 0:
        out[:cur].copy_(tensor)
    return out


@triton.jit(do_not_specialize=["n_local", "n_max", "x_stride", "pack_stride"])
def _pack_ep_bf16_kernel(
    x_ptr,
    idx_ptr,
    w_ptr,
    pack_ptr,
    n_local,
    n_max,
    x_stride,
    pack_stride,
    HIDDEN: tl.constexpr,
    TOPK: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Pack ``[x_bf16 (H) | idx_i32 (2*TOPK bf16) | w_f32 (2*TOPK bf16)]`` with padding rows zeroed / -1."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_max:
        return
    in_bounds = row < n_local
    p_row = pack_ptr + row * pack_stride
    x_row = x_ptr + row * x_stride
    for start in tl.static_range(0, HIDDEN, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < HIDDEN
        vals = tl.load(x_row + cols, mask=mask & in_bounds, other=0.0)
        tl.store(p_row + cols, vals, mask=mask)

    k = tl.arange(0, K_PAD)
    k_mask = k < TOPK
    idx_slot_ptr = (p_row + HIDDEN).to(tl.pointer_type(tl.int32))
    w_slot_ptr = (p_row + HIDDEN + 2 * TOPK).to(tl.pointer_type(tl.float32))
    idx_val = tl.load(idx_ptr + row * TOPK + k, mask=k_mask & in_bounds, other=-1).to(tl.int32)
    w_val = tl.load(w_ptr + row * TOPK + k, mask=k_mask & in_bounds, other=0.0).to(tl.float32)
    tl.store(idx_slot_ptr + k, idx_val, mask=k_mask)
    tl.store(w_slot_ptr + k, w_val, mask=k_mask)


@triton.jit(do_not_specialize=["n_rows", "pack_stride"])
def _unpack_ep_bf16_kernel(
    pack_ptr,
    recv_x_ptr,
    local_idx_ptr,
    recv_w_ptr,
    counts_ptr,
    n_rows,
    pack_stride,
    expert_start,
    expert_end,
    HIDDEN: tl.constexpr,
    TOPK: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Unpack contiguous ``recv_x``, localize expert indices, extract weights, and count local slots."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    p_row = pack_ptr + row * pack_stride
    x_row = recv_x_ptr + row * HIDDEN
    for start in tl.static_range(0, HIDDEN, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < HIDDEN
        vals = tl.load(p_row + cols, mask=mask)
        tl.store(x_row + cols, vals, mask=mask)

    k = tl.arange(0, K_PAD)
    k_mask = k < TOPK
    idx_slot_ptr = (p_row + HIDDEN).to(tl.pointer_type(tl.int32))
    w_slot_ptr = (p_row + HIDDEN + 2 * TOPK).to(tl.pointer_type(tl.float32))
    idx = tl.load(idx_slot_ptr + k, mask=k_mask, other=-1)
    w = tl.load(w_slot_ptr + k, mask=k_mask, other=0.0)
    is_local = k_mask & (idx >= expert_start) & (idx < expert_end)
    loc = tl.where(is_local, idx - expert_start, -1)
    tl.store(local_idx_ptr + row * TOPK + k, loc, mask=k_mask)
    tl.store(recv_w_ptr + row * TOPK + k, w, mask=k_mask)
    safe_loc = tl.where(is_local, loc, 0)
    tl.atomic_add(counts_ptr + safe_loc, 1, mask=is_local, sem="relaxed", scope="gpu")


def _pack_dispatch_bf16(x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor, n_max: int) -> torch.Tensor:
    n_local, hidden = x.shape
    topk = topk_idx.shape[1]
    send_pack = torch.empty((n_max, hidden + 4 * topk), device=x.device, dtype=x.dtype)
    if n_max == 0:
        return send_pack
    x_c = x if x.stride(-1) == 1 else x.contiguous()
    idx_c = topk_idx if topk_idx.is_contiguous() else topk_idx.contiguous()
    w_c = topk_weights if topk_weights.is_contiguous() else topk_weights.contiguous()
    _pack_ep_bf16_kernel[(n_max,)](
        x_c,
        idx_c,
        w_c,
        send_pack,
        n_local,
        n_max,
        x_c.stride(0),
        send_pack.stride(0),
        HIDDEN=hidden,
        TOPK=topk,
        K_PAD=triton.next_power_of_2(max(1, topk)),
        BLOCK_H=1024,
        num_warps=4,
    )
    return send_pack


def _unpack_dispatch_bf16(
    recv_pack: torch.Tensor,
    hidden: int,
    topk: int,
    expert_start: int,
    expert_end: int,
    experts_per_rank: int,
    idx_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows = recv_pack.shape[0]
    device = recv_pack.device
    recv_x = torch.empty((n_rows, hidden), device=device, dtype=recv_pack.dtype)
    local_idx = torch.empty((n_rows, topk), device=device, dtype=idx_dtype)
    recv_w = torch.empty((n_rows, topk), device=device, dtype=torch.float32)
    counts_gpu = torch.zeros((experts_per_rank,), device=device, dtype=torch.int32)
    if n_rows == 0:
        return recv_x, local_idx, recv_w, counts_gpu
    _unpack_ep_bf16_kernel[(n_rows,)](
        recv_pack,
        recv_x,
        local_idx,
        recv_w,
        counts_gpu,
        n_rows,
        recv_pack.stride(0),
        expert_start,
        expert_end,
        HIDDEN=hidden,
        TOPK=topk,
        K_PAD=triton.next_power_of_2(max(1, topk)),
        BLOCK_H=1024,
        num_warps=4,
    )
    return recv_x, local_idx, recv_w, counts_gpu


class EPAllGatherBackend(DeepEPBackend):
    """Dense intranode NCCL AllGather/ReduceScatter backend replacing scattered token-level DeepEP traffic."""

    def __init__(self, dispatcher, ep_config):
        super().__init__(dispatcher)
        self._group = ep_config.dispatch_ep_group
        self._world_size = dist.get_world_size(group=self._group)
        self._experts_per_rank = ep_config.experts_per_rank
        self._expert_start = ep_config.expert_start_idx
        self._expert_end = ep_config.expert_end_idx

    def ensure(self, num_tokens: int, num_topk: int, *, deterministic: bool) -> None:
        return

    def _resolve_n_max(self, n_local: int, device: torch.device) -> int:
        gen = capacity_scope.generation
        gid = id(self._group)
        if EP_CAPACITY_DEDUP and gen > 0:
            entry = _len_cache.get(gid)
            if entry is not None and entry[1] == gen:
                return entry[2]
        t = torch.tensor([n_local], device=device, dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self._group)
        n_max = int(t.item())
        if EP_CAPACITY_DEDUP and gen > 0:
            _len_cache[gid] = (self._group, gen, n_max)
        return n_max

    def dispatch_forward(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor):
        n_local, hidden = x.shape
        topk = topk_idx.shape[1]
        device = x.device
        n_max = self._resolve_n_max(n_local, device)
        handle = EPAllGatherHandle(n_local=n_local, n_max=n_max, topk=topk)
        if n_max == 0:
            return (
                x.new_empty((0, hidden)),
                topk_idx.new_empty((0, topk)),
                topk_weights.new_empty((0, topk), dtype=torch.float32),
                handle,
                (0,) * self._experts_per_rank,
            )

        total_rows = self._world_size * n_max
        if x.is_cuda and x.dtype == torch.bfloat16 and hidden % 2 == 0:
            send_pack = _pack_dispatch_bf16(x, topk_idx, topk_weights, n_max)
            recv_pack = torch.empty((total_rows, send_pack.shape[1]), device=device, dtype=x.dtype)
            dist.all_gather_into_tensor(recv_pack, send_pack, group=self._group)
            del send_pack
            recv_x, local_idx, recv_w, counts_gpu = _unpack_dispatch_bf16(
                recv_pack,
                hidden,
                topk,
                self._expert_start,
                self._expert_end,
                self._experts_per_rank,
                topk_idx.dtype,
            )
            del recv_pack
            return recv_x, local_idx, recv_w, handle, tuple(counts_gpu.tolist())

        x_send = _pad_rows(x, n_max)
        idx_send = _pad_rows(topk_idx.to(torch.int32), n_max, fill=-1)
        w_send = _pad_rows(topk_weights.to(torch.float32), n_max)
        recv_x = torch.empty((total_rows, hidden), device=device, dtype=x.dtype)
        recv_idx = torch.empty((total_rows, topk), device=device, dtype=torch.int32)
        recv_w = torch.empty((total_rows, topk), device=device, dtype=torch.float32)
        wx = dist.all_gather_into_tensor(recv_x, x_send, group=self._group, async_op=True)
        wi = dist.all_gather_into_tensor(recv_idx, idx_send, group=self._group, async_op=True)
        ww = dist.all_gather_into_tensor(recv_w, w_send, group=self._group, async_op=True)
        wx.wait()
        wi.wait()
        ww.wait()
        is_local = (recv_idx >= self._expert_start) & (recv_idx < self._expert_end)
        local_i32 = torch.where(is_local, recv_idx - self._expert_start, -1)
        valid = local_i32[is_local]
        counts_gpu = torch.bincount(valid, minlength=self._experts_per_rank)
        return recv_x, local_i32.to(topk_idx.dtype), recv_w, handle, tuple(counts_gpu.tolist())

    def combine_forward(self, x: torch.Tensor, topk_weights: torch.Tensor, handle: EPAllGatherHandle) -> torch.Tensor:
        if handle.n_max == 0:
            return x.new_empty((0, x.shape[-1]))
        src = x if x.is_contiguous() else x.contiguous()
        out_padded = torch.empty((handle.n_max, src.shape[-1]), device=src.device, dtype=src.dtype)
        dist.reduce_scatter_tensor(out_padded, src, op=dist.ReduceOp.SUM, group=self._group)
        return out_padded[: handle.n_local]

    def combine_backward(self, grad_combined_x: torch.Tensor, handle: EPAllGatherHandle) -> torch.Tensor:
        if handle.n_max == 0:
            return grad_combined_x.new_empty((0, grad_combined_x.shape[-1]))
        grad_send = _pad_rows(grad_combined_x, handle.n_max)
        grad_full = torch.empty(
            (self._world_size * handle.n_max, grad_send.shape[-1]),
            device=grad_send.device,
            dtype=grad_send.dtype,
        )
        dist.all_gather_into_tensor(grad_full, grad_send, group=self._group)
        return grad_full

    def dispatch_backward(
        self,
        grad_recv_x: torch.Tensor,
        grad_recv_topk_weights: torch.Tensor | None,
        handle: EPAllGatherHandle,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if handle.n_max == 0:
            gw = (
                grad_recv_topk_weights.new_empty((0, handle.topk))
                if grad_recv_topk_weights is not None
                else None
            )
            return grad_recv_x.new_empty((0, grad_recv_x.shape[-1])), gw
        gx_src = grad_recv_x if grad_recv_x.is_contiguous() else grad_recv_x.contiguous()
        gx_padded = torch.empty((handle.n_max, gx_src.shape[-1]), device=gx_src.device, dtype=gx_src.dtype)
        work_x = dist.reduce_scatter_tensor(gx_padded, gx_src, op=dist.ReduceOp.SUM, group=self._group, async_op=True)
        work_w = None
        gw_padded = None
        if grad_recv_topk_weights is not None:
            gw_src = grad_recv_topk_weights.to(torch.float32)
            gw_src = gw_src if gw_src.is_contiguous() else gw_src.contiguous()
            gw_padded = torch.empty((handle.n_max, handle.topk), device=gw_src.device, dtype=torch.float32)
            work_w = dist.reduce_scatter_tensor(
                gw_padded, gw_src, op=dist.ReduceOp.SUM, group=self._group, async_op=True
            )
        work_x.wait()
        grad_x = gx_padded[: handle.n_local]
        if work_w is None:
            return grad_x, None
        work_w.wait()
        return grad_x, gw_padded[: handle.n_local]

    def destroy(self, *, free_buffer: bool) -> None:
        return
