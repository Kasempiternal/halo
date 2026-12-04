"""Intranode EP=2 AllGather/ReduceScatter MoE backend replacing DeepEP when ep_size==2 on one NVLink domain."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.deepep.backends import DeepEPBackend
from halo.kernels.histogram import sync_free_bincount


@dataclass(frozen=True)
class EP2AllGatherHandle:
    """Routing and sequence-length metadata carried from forward dispatch to combine and backward."""

    n_local: int
    n0: int
    n1: int
    n_max: int
    equal_lens: bool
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


class EP2AllGatherBackend(DeepEPBackend):
    """Hardware NVLink AllGather/ReduceScatter EP=2 transport: zero IPC buffer, zero SM steal, zero host sync."""

    topk_idx_dtype = torch.long

    def __init__(self, dispatcher, ep_config):
        super().__init__(dispatcher)
        self._group = ep_config.dispatch_ep_group
        self._experts_per_rank = ep_config.experts_per_rank
        self._expert_start = ep_config.expert_start_idx
        self._expert_end = ep_config.expert_end_idx

    def ensure(self, num_tokens: int, num_topk: int, *, deterministic: bool) -> None:
        return

    def dispatch_forward(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor):
        n_local = x.shape[0]
        topk = topk_idx.shape[1]
        hidden = x.shape[1]
        device = x.device

        lens_in = torch.tensor([n_local], device=device, dtype=torch.int64)
        lens_out = torch.empty(2, device=device, dtype=torch.int64)
        dist.all_gather_into_tensor(lens_out, lens_in, group=self._group)
        n0, n1 = lens_out.tolist()
        n_max = max(n0, n1)
        equal_lens = n0 == n1
        handle = EP2AllGatherHandle(
            n_local=n_local,
            n0=n0,
            n1=n1,
            n_max=n_max,
            equal_lens=equal_lens,
            topk=topk,
        )

        if n_max == 0:
            return (
                x.new_empty((0, hidden)),
                topk_idx.new_empty((0, topk)),
                topk_weights.new_empty((0, topk), dtype=torch.float32),
                handle,
                (0,) * self._experts_per_rank,
            )

        x_send = _pad_rows(x, n_max)
        idx_i32 = _pad_rows(topk_idx.to(torch.int32), n_max, fill=-1)
        w_f32 = _pad_rows(topk_weights.to(torch.float32), n_max)

        recv_x = torch.empty((2 * n_max, hidden), device=device, dtype=x.dtype)
        recv_idx_i32 = torch.empty((2 * n_max, topk), device=device, dtype=torch.int32)
        recv_w = torch.empty((2 * n_max, topk), device=device, dtype=torch.float32)

        dist.all_gather_into_tensor(recv_x, x_send, group=self._group)
        dist.all_gather_into_tensor(recv_idx_i32, idx_i32, group=self._group)
        dist.all_gather_into_tensor(recv_w, w_f32, group=self._group)

        is_local = (recv_idx_i32 >= self._expert_start) & (recv_idx_i32 < self._expert_end)
        local_idx = torch.where(is_local, recv_idx_i32 - self._expert_start, -1)
        mapped = torch.where(is_local.reshape(-1), local_idx.reshape(-1), self._experts_per_rank)
        counts = sync_free_bincount(mapped, self._experts_per_rank + 1, dtype=torch.long)[: self._experts_per_rank]
        recv_counts = tuple(counts.tolist())
        return recv_x, local_idx.to(topk_idx.dtype), recv_w, handle, recv_counts

    def combine_forward(self, x: torch.Tensor, topk_weights: torch.Tensor, handle: EP2AllGatherHandle) -> torch.Tensor:
        if handle.n_max == 0:
            return x.new_empty((0, x.shape[-1]))
        src = x if x.is_contiguous() else x.contiguous()
        out_padded = torch.empty((handle.n_max, src.shape[-1]), device=src.device, dtype=src.dtype)
        dist.reduce_scatter_tensor(out_padded, src, op=dist.ReduceOp.SUM, group=self._group)
        return out_padded if handle.n_local == handle.n_max else out_padded[: handle.n_local]

    def combine_backward(self, grad_combined_x: torch.Tensor, handle: EP2AllGatherHandle) -> torch.Tensor:
        if handle.n_max == 0:
            return grad_combined_x.new_empty((0, grad_combined_x.shape[-1]))
        grad_send = _pad_rows(grad_combined_x, handle.n_max)
        grad_full = torch.empty((2 * handle.n_max, grad_send.shape[-1]), device=grad_send.device, dtype=grad_send.dtype)
        dist.all_gather_into_tensor(grad_full, grad_send, group=self._group)
        return grad_full

    def dispatch_backward(
        self, grad_recv_x: torch.Tensor, grad_recv_topk_weights: torch.Tensor | None, handle: EP2AllGatherHandle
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
        dist.reduce_scatter_tensor(gx_padded, gx_src, op=dist.ReduceOp.SUM, group=self._group)
        grad_x = gx_padded if handle.n_local == handle.n_max else gx_padded[: handle.n_local]

        grad_w = None
        if grad_recv_topk_weights is not None:
            gw_src = grad_recv_topk_weights.to(torch.float32)
            gw_src = gw_src if gw_src.is_contiguous() else gw_src.contiguous()
            gw_padded = torch.empty((handle.n_max, handle.topk), device=gw_src.device, dtype=torch.float32)
            dist.reduce_scatter_tensor(gw_padded, gw_src, op=dist.ReduceOp.SUM, group=self._group)
            grad_w = gw_padded if handle.n_local == handle.n_max else gw_padded[: handle.n_local]
        return grad_x, grad_w

    def destroy(self, *, free_buffer: bool) -> None:
        return
