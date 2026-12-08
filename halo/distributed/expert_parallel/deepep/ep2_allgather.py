"""Zero-sync EP=2 NVLink transport: packed NCCL AllGather/ReduceScatter and SymmetricMemory Copy-Engine P2P DMA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from halo.distributed.expert_parallel.deepep.backends import DeepEPBackend
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.distributed.expert_parallel.deepep.settings import EP_CAPACITY_DEDUP
from halo.env import env_flag
from halo.kernels.histogram import sync_free_bincount

try:
    import torch.distributed._symmetric_memory as _symm_mem
except Exception:
    _symm_mem = None

# Sentinel telling EPExpertComputeMixin to use zero-sync static-cap GPU counting sort instead of host recv_counts.
ZERO_SYNC_STATIC_CAP = None

# Per-(group_id, forward_generation) cache of (group, (n0, n1, n_max, equal_lens)).
_len_cache: dict[tuple[int, int], tuple[object, tuple[int, int, int, bool]]] = {}


def clear_ep2_len_cache() -> None:
    """Clear the per-forward EP=2 sequence-length cache (used on teardown or tests)."""
    _len_cache.clear()


@dataclass(frozen=True)
class EP2AllGatherHandle:
    """Routing and sequence-length metadata carried from forward dispatch to combine and backward."""

    n_local: int
    n0: int
    n1: int
    n_max: int
    equal_lens: bool
    topk: int
    packed: bool = True


EP2ZeroSyncHandle = EP2AllGatherHandle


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
def _pack_ep2_bf16_kernel(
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
    BLOCK_H: tl.constexpr,
):
    """Pack ``[x_bf16 (H) | idx_i32 (2*TOPK bf16 slots) | w_f32 (2*TOPK bf16 slots)]`` in one launch."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_max:
        return
    in_bounds = row < n_local
    p_row = pack_ptr + row * pack_stride
    x_row = x_ptr + row * x_stride
    for start in range(0, HIDDEN, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < HIDDEN
        vals = tl.load(x_row + cols, mask=mask & in_bounds, other=0.0)
        tl.store(p_row + cols, vals, mask=mask)

    k_offs = tl.arange(0, TOPK)
    idx_slot_ptr = (p_row + HIDDEN).to(tl.pointer_type(tl.int32))
    w_slot_ptr = (p_row + HIDDEN + 2 * TOPK).to(tl.pointer_type(tl.float32))
    if in_bounds:
        idx_val = tl.load(idx_ptr + row * TOPK + k_offs).to(tl.int32)
        w_val = tl.load(w_ptr + row * TOPK + k_offs).to(tl.float32)
    else:
        idx_val = tl.full((TOPK,), -1, dtype=tl.int32)
        w_val = tl.zeros((TOPK,), dtype=tl.float32)
    tl.store(idx_slot_ptr + k_offs, idx_val)
    tl.store(w_slot_ptr + k_offs, w_val)


@triton.jit(do_not_specialize=["n_rows", "pack_stride"])
def _unpack_ep2_routing_kernel(
    pack_ptr,
    local_idx_ptr,
    recv_w_ptr,
    n_rows,
    pack_stride,
    expert_start,
    expert_end,
    HIDDEN: tl.constexpr,
    TOPK: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Extract and localize ``(local_idx, recv_w)`` from packed all-gather rows without copying ``recv_x``."""
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    r = row0 + tl.arange(0, ROWS)[:, None]
    k = tl.arange(0, TOPK)[None, :]
    mask = r < n_rows
    base = pack_ptr + r * pack_stride + HIDDEN
    idx_ptr = base.to(tl.pointer_type(tl.int32)) + k
    w_ptr = (base + 2 * TOPK).to(tl.pointer_type(tl.float32)) + k
    idx = tl.load(idx_ptr, mask=mask, other=-1)
    w = tl.load(w_ptr, mask=mask, other=0.0)
    is_local = (idx >= expert_start) & (idx < expert_end)
    loc = tl.where(is_local, idx - expert_start, -1)
    out_off = r * TOPK + k
    tl.store(local_idx_ptr + out_off, loc, mask=mask)
    tl.store(recv_w_ptr + out_off, w, mask=mask)


@triton.jit(do_not_specialize=["n_half", "stride0", "stride1"])
def _unpack_ep2_routing_split_kernel(
    pack0_ptr,
    pack1_ptr,
    local_idx_ptr,
    recv_w_ptr,
    n_half,
    stride0,
    stride1,
    expert_start,
    expert_end,
    HIDDEN: tl.constexpr,
    TOPK: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Extract and localize ``(local_idx, recv_w)`` directly from split ``(rank0_pack, rank1_pack)`` halves."""
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    r = row0 + tl.arange(0, ROWS)[:, None]
    k = tl.arange(0, TOPK)[None, :]
    n_tot = n_half * 2
    mask = r < n_tot
    is_hi = r >= n_half
    r_loc = tl.where(is_hi, r - n_half, r)
    base0 = pack0_ptr + r_loc * stride0 + HIDDEN
    base1 = pack1_ptr + r_loc * stride1 + HIDDEN
    idx0 = tl.load(base0.to(tl.pointer_type(tl.int32)) + k, mask=mask & (~is_hi), other=-1)
    idx1 = tl.load(base1.to(tl.pointer_type(tl.int32)) + k, mask=mask & is_hi, other=-1)
    idx = tl.where(is_hi, idx1, idx0)
    w0 = tl.load((base0 + 2 * TOPK).to(tl.pointer_type(tl.float32)) + k, mask=mask & (~is_hi), other=0.0)
    w1 = tl.load((base1 + 2 * TOPK).to(tl.pointer_type(tl.float32)) + k, mask=mask & is_hi, other=0.0)
    w = tl.where(is_hi, w1, w0)
    is_local = (idx >= expert_start) & (idx < expert_end)
    loc = tl.where(is_local, idx - expert_start, -1)
    out_off = r * TOPK + k
    tl.store(local_idx_ptr + out_off, loc, mask=mask)
    tl.store(recv_w_ptr + out_off, w, mask=mask)


def pack_ep2_dispatch(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    n_max: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack ``(x, topk_idx, topk_weights)`` into ``out`` (or a fresh ``[n_max, H + 4*topk]`` bf16 buffer)."""
    n_local, hidden = x.shape
    topk = topk_idx.shape[1]
    packed_cols = hidden + 4 * topk
    send_pack = (
        out
        if out is not None
        else torch.empty((n_max, packed_cols), device=x.device, dtype=x.dtype)
    )
    if x.is_cuda and x.dtype == torch.bfloat16 and (topk & (topk - 1)) == 0:
        x_c = x if x.stride(-1) == 1 else x.contiguous()
        idx_c = topk_idx if topk_idx.is_contiguous() else topk_idx.contiguous()
        w_c = topk_weights if topk_weights.is_contiguous() else topk_weights.contiguous()
        _pack_ep2_bf16_kernel[(n_max,)](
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
            BLOCK_H=1024,
            num_warps=4,
        )
        return send_pack

    if n_local > 0:
        send_pack[:n_local, :hidden].copy_(x)
        send_pack[:n_local, hidden : hidden + 2 * topk].view(torch.int32).copy_(topk_idx.to(torch.int32))
        send_pack[:n_local, hidden + 2 * topk :].view(torch.float32).copy_(topk_weights.to(torch.float32))
    if n_local < n_max:
        send_pack[n_local:, :hidden].zero_()
        send_pack[n_local:, hidden : hidden + 2 * topk].view(torch.int32).fill_(-1)
        send_pack[n_local:, hidden + 2 * topk :].view(torch.float32).zero_()
    return send_pack


def unpack_ep2_routing(
    recv_pack: torch.Tensor,
    hidden: int,
    topk: int,
    expert_start: int,
    expert_end: int,
    *,
    idx_dtype: torch.dtype = torch.long,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack and localize ``(local_idx, recv_w)`` from ``recv_pack[2*n_max, H + 4*topk]``."""
    n_rows = recv_pack.shape[0]
    local_idx = torch.empty((n_rows, topk), device=recv_pack.device, dtype=idx_dtype)
    recv_w = torch.empty((n_rows, topk), device=recv_pack.device, dtype=torch.float32)
    if n_rows == 0:
        return local_idx, recv_w
    if recv_pack.is_cuda and recv_pack.dtype == torch.bfloat16 and (topk & (topk - 1)) == 0:
        rows_per_cta = 32
        _unpack_ep2_routing_kernel[(triton.cdiv(n_rows, rows_per_cta),)](
            recv_pack,
            local_idx,
            recv_w,
            n_rows,
            recv_pack.stride(0),
            expert_start,
            expert_end,
            HIDDEN=hidden,
            TOPK=topk,
            ROWS=rows_per_cta,
            num_warps=4,
        )
        return local_idx, recv_w

    idx_i32 = recv_pack[:, hidden : hidden + 2 * topk].view(torch.int32)
    is_local = (idx_i32 >= expert_start) & (idx_i32 < expert_end)
    local_idx.copy_(torch.where(is_local, idx_i32 - expert_start, -1).to(idx_dtype))
    recv_w.copy_(recv_pack[:, hidden + 2 * topk :].view(torch.float32))
    return local_idx, recv_w


def unpack_ep2_routing_split(
    pack0: torch.Tensor,
    pack1: torch.Tensor,
    hidden: int,
    topk: int,
    expert_start: int,
    expert_end: int,
    *,
    idx_dtype: torch.dtype = torch.long,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack ``(local_idx, recv_w)`` directly from split ``(rank0_pack, rank1_pack)`` without concatenating ``x``."""
    n_half = pack0.shape[0]
    n_rows = 2 * n_half
    local_idx = torch.empty((n_rows, topk), device=pack0.device, dtype=idx_dtype)
    recv_w = torch.empty((n_rows, topk), device=pack0.device, dtype=torch.float32)
    if n_half == 0:
        return local_idx, recv_w
    if pack0.is_cuda and pack0.dtype == torch.bfloat16 and (topk & (topk - 1)) == 0:
        rows_per_cta = 32
        _unpack_ep2_routing_split_kernel[(triton.cdiv(n_rows, rows_per_cta),)](
            pack0,
            pack1,
            local_idx,
            recv_w,
            n_half,
            pack0.stride(0),
            pack1.stride(0),
            expert_start,
            expert_end,
            HIDDEN=hidden,
            TOPK=topk,
            ROWS=rows_per_cta,
            num_warps=4,
        )
        return local_idx, recv_w
    merged = torch.cat([pack0, pack1], dim=0)
    return unpack_ep2_routing(merged, hidden, topk, expert_start, expert_end, idx_dtype=idx_dtype)


def warm_ep2_pack_kernels(hidden: int, topk: int, device: torch.device) -> None:
    """Pre-compile EP=2 pack/unpack routing kernels on CUDA before the first dispatch."""
    if device.type != "cuda" or hidden % 2 != 0 or (topk & (topk - 1)) != 0:
        return
    x = torch.zeros((16, hidden), device=device, dtype=torch.bfloat16)
    idx = torch.zeros((16, topk), device=device, dtype=torch.long)
    w = torch.ones((16, topk), device=device, dtype=torch.float32)
    packed = pack_ep2_dispatch(x, idx, w, 16)
    unpack_ep2_routing(packed, hidden, topk, 0, 64, idx_dtype=torch.long)
    unpack_ep2_routing_split(packed, packed, hidden, topk, 0, 64, idx_dtype=torch.long)


@dataclass
class EP2AsyncDispatch:
    """In-flight packed EP=2 dispatch collective waiting for ``wait()``."""

    work: Any
    recv_pack: torch.Tensor
    handle: EP2AllGatherHandle
    hidden: int
    topk: int
    idx_dtype: torch.dtype
    expert_start: int
    expert_end: int
    fallback_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any, Any] | None = None

    def wait(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, EP2AllGatherHandle, None]:
        if self.fallback_tensors is not None:
            recv_x, recv_idx_i32, recv_w, work_idx, work_w = self.fallback_tensors
            self.work.wait()
            work_idx.wait()
            work_w.wait()
            is_local = (recv_idx_i32 >= self.expert_start) & (recv_idx_i32 < self.expert_end)
            local_idx = torch.where(is_local, recv_idx_i32 - self.expert_start, -1).to(self.idx_dtype)
            return recv_x, local_idx, recv_w, self.handle, ZERO_SYNC_STATIC_CAP

        self.work.wait()
        recv_x = self.recv_pack[:, : self.hidden]
        local_idx, recv_w = unpack_ep2_routing(
            self.recv_pack,
            self.hidden,
            self.topk,
            self.expert_start,
            self.expert_end,
            idx_dtype=self.idx_dtype,
        )
        return recv_x, local_idx, recv_w, self.handle, ZERO_SYNC_STATIC_CAP


@dataclass
class EP2AsyncCombine:
    """In-flight EP=2 reduce-scatter combine waiting for ``wait()``."""

    work: Any
    out_padded: torch.Tensor
    n_local: int
    n_max: int

    def wait(self) -> torch.Tensor:
        if self.work is not None:
            self.work.wait()
        return self.out_padded if self.n_local == self.n_max else self.out_padded[: self.n_local]


@dataclass
class EP2AsyncCombineBackward:
    """In-flight EP=2 all-gather combine backward waiting for ``wait()``."""

    work: Any
    grad_full: torch.Tensor

    def wait(self) -> torch.Tensor:
        if self.work is not None:
            self.work.wait()
        return self.grad_full


@dataclass
class EP2AsyncDispatchBackward:
    """In-flight EP=2 reduce-scatter dispatch backward waiting for ``wait()``."""

    work_x: Any
    gx_padded: torch.Tensor
    work_w: Any | None
    gw_padded: torch.Tensor | None
    n_local: int
    n_max: int

    def wait(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.work_x is not None:
            self.work_x.wait()
        grad_x = self.gx_padded if self.n_local == self.n_max else self.gx_padded[: self.n_local]
        if self.gw_padded is None:
            return grad_x, None
        if self.work_w is not None:
            self.work_w.wait()
        grad_w = self.gw_padded if self.n_local == self.n_max else self.gw_padded[: self.n_local]
        return grad_x, grad_w


class EP2AllGatherBackend(DeepEPBackend):
    """Legacy synchronous NVLink AllGather/ReduceScatter EP=2 backend returning explicit host receive counts."""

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
        handle = EP2AllGatherHandle(
            n_local=n_local, n0=n0, n1=n1, n_max=n_max, equal_lens=(n0 == n1), topk=topk, packed=False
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
        return recv_x, local_idx.to(topk_idx.dtype), recv_w, handle, tuple(counts.tolist())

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
        grad_full = torch.empty(
            (2 * handle.n_max, grad_send.shape[-1]), device=grad_send.device, dtype=grad_send.dtype
        )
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


class EP2ZeroSyncBackend(DeepEPBackend):
    """Zero-sync packed NVLink AllGather/ReduceScatter EP=2 backend with async DualPipe hooks."""

    topk_idx_dtype = torch.long
    supports_zero_sync_static_cap = True

    def __init__(self, dispatcher, ep_config):
        super().__init__(dispatcher)
        self._group = ep_config.dispatch_ep_group
        self._experts_per_rank = ep_config.experts_per_rank
        self._expert_start = ep_config.expert_start_idx
        self._expert_end = ep_config.expert_end_idx
        self._captured_equal_len: int | None = None

    def set_captured_equal_len(self, n_local: int | None) -> None:
        """Pin pre-verified equal token count across EP=2 ranks for CUDA graph capture/replay."""
        self._captured_equal_len = n_local

    def ensure(self, num_tokens: int, num_topk: int, *, deterministic: bool) -> None:
        return

    def _resolve_lens(self, n_local: int, device: torch.device) -> tuple[int, int, int, bool]:
        if self._captured_equal_len is not None and self._captured_equal_len == n_local:
            return (n_local, n_local, n_local, True)
        gen = capacity_scope.generation
        use_cache = EP_CAPACITY_DEDUP and gen > 0
        key = (id(self._group), gen)
        if use_cache:
            cached = _len_cache.get(key)
            if cached is not None:
                return cached[1]
            if len(_len_cache) > 8:
                _len_cache.clear()
        lens_in = torch.tensor([n_local], device=device, dtype=torch.int64)
        lens_out = torch.empty(2, device=device, dtype=torch.int64)
        dist.all_gather_into_tensor(lens_out, lens_in, group=self._group)
        n0, n1 = lens_out.tolist()
        res = (int(n0), int(n1), max(int(n0), int(n1)), int(n0) == int(n1))
        if use_cache:
            _len_cache[key] = (self._group, res)
        return res

    def dispatch_forward_async(
        self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor
    ) -> EP2AsyncDispatch | tuple[torch.Tensor, torch.Tensor, torch.Tensor, EP2AllGatherHandle, None]:
        n_local, hidden = x.shape
        topk = topk_idx.shape[1]
        device = x.device
        n0, n1, n_max, equal_lens = self._resolve_lens(n_local, device)
        can_pack = x.dtype == torch.bfloat16 and (hidden % 2 == 0)
        handle = EP2AllGatherHandle(
            n_local=n_local, n0=n0, n1=n1, n_max=n_max, equal_lens=equal_lens, topk=topk, packed=can_pack
        )
        if n_max == 0:
            return (
                x.new_empty((0, hidden)),
                topk_idx.new_empty((0, topk)),
                topk_weights.new_empty((0, topk), dtype=torch.float32),
                handle,
                ZERO_SYNC_STATIC_CAP,
            )

        if can_pack:
            send_pack = pack_ep2_dispatch(x, topk_idx, topk_weights, n_max)
            recv_pack = torch.empty((2 * n_max, send_pack.shape[1]), device=device, dtype=x.dtype)
            work = dist.all_gather_into_tensor(recv_pack, send_pack, group=self._group, async_op=True)
            return EP2AsyncDispatch(
                work=work,
                recv_pack=recv_pack,
                handle=handle,
                hidden=hidden,
                topk=topk,
                idx_dtype=topk_idx.dtype,
                expert_start=self._expert_start,
                expert_end=self._expert_end,
            )

        x_send = _pad_rows(x, n_max)
        idx_i32 = _pad_rows(topk_idx.to(torch.int32), n_max, fill=-1)
        w_f32 = _pad_rows(topk_weights.to(torch.float32), n_max)
        recv_x = torch.empty((2 * n_max, hidden), device=device, dtype=x.dtype)
        recv_idx_i32 = torch.empty((2 * n_max, topk), device=device, dtype=torch.int32)
        recv_w = torch.empty((2 * n_max, topk), device=device, dtype=torch.float32)
        work_x = dist.all_gather_into_tensor(recv_x, x_send, group=self._group, async_op=True)
        work_idx = dist.all_gather_into_tensor(recv_idx_i32, idx_i32, group=self._group, async_op=True)
        work_w = dist.all_gather_into_tensor(recv_w, w_f32, group=self._group, async_op=True)
        return EP2AsyncDispatch(
            work=work_x,
            recv_pack=recv_x,
            handle=handle,
            hidden=hidden,
            topk=topk,
            idx_dtype=topk_idx.dtype,
            expert_start=self._expert_start,
            expert_end=self._expert_end,
            fallback_tensors=(recv_x, recv_idx_i32, recv_w, work_idx, work_w),
        )

    def dispatch_forward(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor):
        res = self.dispatch_forward_async(x, topk_idx, topk_weights)
        if isinstance(res, EP2AsyncDispatch):
            return res.wait()
        return res

    def combine_forward_async(self, x: torch.Tensor, handle: EP2AllGatherHandle) -> EP2AsyncCombine:
        if handle.n_max == 0:
            return EP2AsyncCombine(None, x.new_empty((0, x.shape[-1])), 0, 0)
        src = x if x.is_contiguous() else x.contiguous()
        out_padded = torch.empty((handle.n_max, src.shape[-1]), device=src.device, dtype=src.dtype)
        work = dist.reduce_scatter_tensor(out_padded, src, op=dist.ReduceOp.SUM, group=self._group, async_op=True)
        return EP2AsyncCombine(work=work, out_padded=out_padded, n_local=handle.n_local, n_max=handle.n_max)

    def combine_forward(self, x: torch.Tensor, topk_weights: torch.Tensor, handle: EP2AllGatherHandle) -> torch.Tensor:
        return self.combine_forward_async(x, handle).wait()

    def combine_backward_async(
        self, grad_combined_x: torch.Tensor, handle: EP2AllGatherHandle
    ) -> EP2AsyncCombineBackward:
        if handle.n_max == 0:
            return EP2AsyncCombineBackward(None, grad_combined_x.new_empty((0, grad_combined_x.shape[-1])))
        grad_send = _pad_rows(grad_combined_x, handle.n_max)
        grad_full = torch.empty(
            (2 * handle.n_max, grad_send.shape[-1]), device=grad_send.device, dtype=grad_send.dtype
        )
        work = dist.all_gather_into_tensor(grad_full, grad_send, group=self._group, async_op=True)
        return EP2AsyncCombineBackward(work=work, grad_full=grad_full)

    def combine_backward(self, grad_combined_x: torch.Tensor, handle: EP2AllGatherHandle) -> torch.Tensor:
        return self.combine_backward_async(grad_combined_x, handle).wait()

    def dispatch_backward_async(
        self,
        grad_recv_x: torch.Tensor,
        grad_recv_topk_weights: torch.Tensor | None,
        handle: EP2AllGatherHandle,
    ) -> EP2AsyncDispatchBackward:
        if handle.n_max == 0:
            gw = (
                grad_recv_topk_weights.new_empty((0, handle.topk))
                if grad_recv_topk_weights is not None
                else None
            )
            return EP2AsyncDispatchBackward(
                None, grad_recv_x.new_empty((0, grad_recv_x.shape[-1])), None, gw, 0, 0
            )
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
        return EP2AsyncDispatchBackward(
            work_x=work_x,
            gx_padded=gx_padded,
            work_w=work_w,
            gw_padded=gw_padded,
            n_local=handle.n_local,
            n_max=handle.n_max,
        )

    def dispatch_backward(
        self,
        grad_recv_x: torch.Tensor,
        grad_recv_topk_weights: torch.Tensor | None,
        handle: EP2AllGatherHandle,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.dispatch_backward_async(grad_recv_x, grad_recv_topk_weights, handle).wait()

    def destroy(self, *, free_buffer: bool) -> None:
        return


def _symm_mem_available() -> bool:
    return _symm_mem is not None and hasattr(_symm_mem, "empty") and hasattr(_symm_mem, "rendezvous")


class _SymmP2PArena:
    """Shared per-(group, hidden, topk) grow-only 2-slot ping-pong SymmetricMemory arena for EP=2."""

    def __init__(self, group, hidden: int, topk: int, device: torch.device):
        self.group = group
        self.rank = dist.get_rank(group=group)
        self.peer = 1 - self.rank
        self.hidden = hidden
        self.topk = topk
        self.packed_cols = hidden + 4 * topk
        self.device = device
        self.capacity = 0
        self.p2p_stream = torch.cuda.Stream(device=device, priority=-1)
        self.pack_bufs: list[torch.Tensor] = []
        self.pack_hdls: list[object] = []
        self.pack_peers: list[torch.Tensor] = []
        self.act_bufs: list[torch.Tensor] = []
        self.act_hdls: list[object] = []
        self.act_peers: list[torch.Tensor] = []
        self.w_bufs: list[torch.Tensor] = []
        self.w_hdls: list[object] = []
        self.w_peers: list[torch.Tensor] = []
        self._pack_slot = 0
        self._act_slot = 0

    def next_pack_slot(self) -> int:
        s = self._pack_slot
        self._pack_slot ^= 1
        return s

    def next_act_slot(self) -> int:
        s = self._act_slot
        self._act_slot ^= 1
        return s

    def ensure(self, n_local: int) -> None:
        if n_local <= self.capacity:
            return
        if self.capacity > 0:
            torch.cuda.synchronize(self.device)
        cap = max(1024, ((n_local + 1023) // 1024) * 1024)
        self.pack_bufs.clear()
        self.pack_hdls.clear()
        self.pack_peers.clear()
        self.act_bufs.clear()
        self.act_hdls.clear()
        self.act_peers.clear()
        self.w_bufs.clear()
        self.w_hdls.clear()
        self.w_peers.clear()
        for _ in range(2):
            pb = _symm_mem.empty((2 * cap, self.packed_cols), dtype=torch.bfloat16, device=self.device)
            ph = _symm_mem.rendezvous(pb, self.group)
            pp = ph.get_buffer(self.peer, (2 * cap, self.packed_cols), torch.bfloat16)
            self.pack_bufs.append(pb)
            self.pack_hdls.append(ph)
            self.pack_peers.append(pp)

            ab = _symm_mem.empty((2 * cap, self.hidden), dtype=torch.bfloat16, device=self.device)
            ah = _symm_mem.rendezvous(ab, self.group)
            ap = ah.get_buffer(self.peer, (2 * cap, self.hidden), torch.bfloat16)
            self.act_bufs.append(ab)
            self.act_hdls.append(ah)
            self.act_peers.append(ap)

            wb = _symm_mem.empty((2 * cap, self.topk), dtype=torch.float32, device=self.device)
            wh = _symm_mem.rendezvous(wb, self.group)
            wp = wh.get_buffer(self.peer, (2 * cap, self.topk), torch.float32)
            self.w_bufs.append(wb)
            self.w_hdls.append(wh)
            self.w_peers.append(wp)
        self.capacity = cap


_arenas: dict[tuple[int, int, int, int], _SymmP2PArena] = {}
_symm_failed_groups: set[int] = set()


def clear_symm_p2p_arenas() -> None:
    _arenas.clear()
    _symm_failed_groups.clear()


@dataclass
class SymmP2PAsyncDispatch:
    """In-flight SymmetricMemory P2P Copy-Engine dispatch handle."""

    arena: _SymmP2PArena
    slot: int
    n_local: int
    my_pack: torch.Tensor
    handle: EP2AllGatherHandle
    idx_dtype: torch.dtype
    expert_start: int
    expert_end: int
    done_event: torch.cuda.Event

    def wait(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, EP2AllGatherHandle, None]:
        cur = torch.cuda.current_stream(self.arena.device)
        cur.wait_event(self.done_event)
        cap = self.arena.capacity
        n = self.n_local
        pb = self.arena.pack_bufs[self.slot]
        r = self.arena.rank
        p = self.arena.peer
        recv_pack = torch.empty((2 * n, self.arena.packed_cols), device=self.arena.device, dtype=self.my_pack.dtype)
        recv_pack[r * n : (r + 1) * n].copy_(self.my_pack)
        recv_pack[p * n : (p + 1) * n].copy_(pb[p * cap : p * cap + n])
        recv_x = recv_pack[:, : self.arena.hidden]
        local_idx, recv_w = unpack_ep2_routing(
            recv_pack,
            self.arena.hidden,
            self.arena.topk,
            self.expert_start,
            self.expert_end,
            idx_dtype=self.idx_dtype,
        )
        return recv_x, local_idx, recv_w, self.handle, ZERO_SYNC_STATIC_CAP

    def wait_split(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, EP2AllGatherHandle]:
        """Return ``(rank0_x, rank1_x, local_idx, recv_w, handle)`` without copying peer packed rows into a merged buffer."""
        cur = torch.cuda.current_stream(self.arena.device)
        cur.wait_event(self.done_event)
        cap = self.arena.capacity
        n = self.n_local
        pb = self.arena.pack_bufs[self.slot]
        peer_pack = pb[self.arena.peer * cap : self.arena.peer * cap + n]
        if self.arena.rank == 0:
            pack0, pack1 = self.my_pack, peer_pack
        else:
            pack0, pack1 = peer_pack, self.my_pack
        local_idx, recv_w = unpack_ep2_routing_split(
            pack0,
            pack1,
            self.arena.hidden,
            self.arena.topk,
            self.expert_start,
            self.expert_end,
            idx_dtype=self.idx_dtype,
        )
        h = self.arena.hidden
        return pack0[:, :h], pack1[:, :h], local_idx, recv_w, self.handle


@dataclass
class SymmP2PAsyncCombine:
    """In-flight SymmetricMemory P2P combine (reduce-scatter SUM across 2 ranks)."""

    arena: _SymmP2PArena
    slot: int
    n_local: int
    my_local_half: torch.Tensor
    done_event: torch.cuda.Event

    def wait_split(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(my_local_half, peer_contrib)`` without launching the standalone bf16 add."""
        cur = torch.cuda.current_stream(self.arena.device)
        cur.wait_event(self.done_event)
        cap = self.arena.capacity
        peer_off = self.arena.peer * cap
        peer_contrib = self.arena.act_bufs[self.slot][peer_off : peer_off + self.n_local]
        return self.my_local_half, peer_contrib

    def wait(self) -> torch.Tensor:
        local_half, peer_contrib = self.wait_split()
        return local_half + peer_contrib


@dataclass
class SymmP2PAsyncCombineBackward:
    """In-flight SymmetricMemory P2P combine_backward (all-gather grad_out across 2 ranks)."""

    arena: _SymmP2PArena
    slot: int
    n_local: int
    my_grad: torch.Tensor
    done_event: torch.cuda.Event

    def wait(self) -> torch.Tensor:
        cur = torch.cuda.current_stream(self.arena.device)
        cur.wait_event(self.done_event)
        cap = self.arena.capacity
        n = self.n_local
        r = self.arena.rank
        p = self.arena.peer
        ab = self.arena.act_bufs[self.slot]
        out = torch.empty((2 * n, self.arena.hidden), device=self.arena.device, dtype=torch.bfloat16)
        out[r * n : (r + 1) * n].copy_(self.my_grad)
        out[p * n : (p + 1) * n].copy_(ab[p * cap : p * cap + n])
        return out

    def wait_split(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(rank0_half, rank1_half)`` directly without materializing a concatenated ``[2*n, H]`` copy."""
        cur = torch.cuda.current_stream(self.arena.device)
        cur.wait_event(self.done_event)
        cap = self.arena.capacity
        n = self.n_local
        peer_off = self.arena.peer * cap
        peer_grad = self.arena.act_bufs[self.slot][peer_off : peer_off + n]
        if self.arena.rank == 0:
            return self.my_grad, peer_grad
        return peer_grad, self.my_grad


@dataclass
class SymmP2PAsyncDispatchBackward:
    """In-flight SymmetricMemory P2P dispatch_backward (reduce-scatter gx + gw across 2 ranks)."""

    arena: _SymmP2PArena
    slot: int
    n_local: int
    my_gx_half: torch.Tensor
    my_gw_half: torch.Tensor | None
    done_event: torch.cuda.Event

    def wait(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        cur = torch.cuda.current_stream(self.arena.device)
        cur.wait_event(self.done_event)
        cap = self.arena.capacity
        peer_off = self.arena.peer * cap
        peer_gx = self.arena.act_bufs[self.slot][peer_off : peer_off + self.n_local]
        grad_x = self.my_gx_half + peer_gx
        if self.my_gw_half is None:
            return grad_x, None
        peer_gw = self.arena.w_bufs[self.slot][peer_off : peer_off + self.n_local]
        return grad_x, self.my_gw_half + peer_gw


class EP2SymmP2PBackend(DeepEPBackend):
    """Copy-Engine SymmetricMemory P2P backend for EP=2 with automatic fallback to ``EP2ZeroSyncBackend``."""

    topk_idx_dtype = torch.long
    supports_zero_sync_static_cap = True

    def __init__(self, dispatcher, ep_config):
        super().__init__(dispatcher)
        self._group = ep_config.dispatch_ep_group
        self._experts_per_rank = ep_config.experts_per_rank
        self._expert_start = ep_config.expert_start_idx
        self._expert_end = ep_config.expert_end_idx
        self._fallback = EP2ZeroSyncBackend(dispatcher, ep_config)

    def set_captured_equal_len(self, n_local: int | None) -> None:
        """Pin pre-verified equal token count across EP=2 ranks for CUDA graph capture/replay."""
        self._fallback.set_captured_equal_len(n_local)

    def reset_arena_slots(self, n_local: int, hidden: int, topk: int, device: torch.device) -> None:
        """Ensure arena exists and reset ping-pong slot cursors to 0 before CUDA graph capture."""
        arena = self._get_arena(n_local, hidden, topk, device)
        if arena is not None:
            arena._pack_slot = 0
            arena._act_slot = 0

    def ensure(self, num_tokens: int, num_topk: int, *, deterministic: bool) -> None:
        return

    def _get_arena(self, n_local: int, hidden: int, topk: int, device: torch.device) -> _SymmP2PArena | None:
        if not (device.type == "cuda" and _symm_mem_available()):
            return None
        gid = id(self._group)
        if gid in _symm_failed_groups:
            return None
        key = (gid, hidden, topk, device.index or 0)
        arena = _arenas.get(key)
        if arena is not None and n_local <= arena.capacity:
            return arena
        # Both ranks enter allocation/growth together (caller guarantees equal_lens); coordinate failure so peers agree.
        ok = 1
        try:
            if arena is None:
                arena = _SymmP2PArena(self._group, hidden, topk, device)
                _arenas[key] = arena
            arena.ensure(n_local)
        except Exception:
            ok = 0
        agree = torch.tensor([ok], device=device, dtype=torch.int32)
        dist.all_reduce(agree, op=dist.ReduceOp.MIN, group=self._group)
        if int(agree.item()) == 0:
            _symm_failed_groups.add(gid)
            _arenas.pop(key, None)
            return None
        return arena

    def dispatch_forward_async(
        self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor
    ) -> SymmP2PAsyncDispatch | EP2AsyncDispatch | tuple:
        n_local, hidden = x.shape
        topk = topk_idx.shape[1]
        device = x.device
        n0, n1, n_max, equal_lens = self._fallback._resolve_lens(n_local, device)
        if not (equal_lens and n_local > 0 and x.dtype == torch.bfloat16 and hidden % 2 == 0):
            return self._fallback.dispatch_forward_async(x, topk_idx, topk_weights)
        arena = self._get_arena(n_local, hidden, topk, device)
        if arena is None:
            return self._fallback.dispatch_forward_async(x, topk_idx, topk_weights)

        slot = arena.next_pack_slot()
        cap = arena.capacity
        my_off = arena.rank * cap
        my_pack = torch.empty((n_local, arena.packed_cols), device=device, dtype=torch.bfloat16)
        pack_ep2_dispatch(x, topk_idx, topk_weights, n_local, out=my_pack)
        cur = torch.cuda.current_stream(device)
        ready_ev = torch.cuda.Event()
        ready_ev.record(cur)
        done_ev = torch.cuda.Event()

        with torch.cuda.stream(arena.p2p_stream):
            arena.p2p_stream.wait_event(ready_ev)
            hdl = arena.pack_hdls[slot]
            if not env_flag("HALO_EP2_SINGLE_BARRIER", True):
                # Pre-copy barrier guarantees the peer's compute stream has finished reading pack_bufs[slot].
                hdl.barrier(channel=slot)
            arena.pack_peers[slot][my_off : my_off + n_local].copy_(my_pack)
            hdl.barrier(channel=slot)
            done_ev.record(arena.p2p_stream)
        my_pack.record_stream(arena.p2p_stream)

        handle = EP2AllGatherHandle(
            n_local=n_local, n0=n0, n1=n1, n_max=n_max, equal_lens=True, topk=topk, packed=True
        )
        return SymmP2PAsyncDispatch(
            arena=arena,
            slot=slot,
            n_local=n_local,
            my_pack=my_pack,
            handle=handle,
            idx_dtype=topk_idx.dtype,
            expert_start=self._expert_start,
            expert_end=self._expert_end,
            done_event=done_ev,
        )

    def dispatch_forward(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor):
        res = self.dispatch_forward_async(x, topk_idx, topk_weights)
        if isinstance(res, (SymmP2PAsyncDispatch, EP2AsyncDispatch)):
            return res.wait()
        return res

    def combine_forward_async(
        self, x: torch.Tensor, handle: EP2AllGatherHandle
    ) -> SymmP2PAsyncCombine | EP2AsyncCombine:
        if not (handle.equal_lens and handle.n_local > 0 and x.dtype == torch.bfloat16):
            return self._fallback.combine_forward_async(x, handle)
        arena = self._get_arena(handle.n_local, x.shape[-1], handle.topk, x.device)
        if arena is None:
            return self._fallback.combine_forward_async(x, handle)

        n = handle.n_local
        slot = arena.next_act_slot()
        cap = arena.capacity
        my_off = arena.rank * cap
        src = x if x.is_contiguous() else x.contiguous()
        my_half = src[arena.rank * n : (arena.rank + 1) * n]
        peer_half = src[arena.peer * n : (arena.peer + 1) * n]

        cur = torch.cuda.current_stream(x.device)
        ready_ev = torch.cuda.Event()
        ready_ev.record(cur)
        done_ev = torch.cuda.Event()
        with torch.cuda.stream(arena.p2p_stream):
            arena.p2p_stream.wait_event(ready_ev)
            hdl = arena.act_hdls[slot]
            if not env_flag("HALO_EP2_SINGLE_BARRIER", True):
                hdl.barrier(channel=slot)
            arena.act_peers[slot][my_off : my_off + n].copy_(peer_half)
            hdl.barrier(channel=slot)
            done_ev.record(arena.p2p_stream)
        src.record_stream(arena.p2p_stream)
        return SymmP2PAsyncCombine(arena=arena, slot=slot, n_local=n, my_local_half=my_half, done_event=done_ev)

    def combine_forward(self, x: torch.Tensor, topk_weights: torch.Tensor, handle: EP2AllGatherHandle) -> torch.Tensor:
        return self.combine_forward_async(x, handle).wait()

    def combine_backward_async(
        self, grad_combined_x: torch.Tensor, handle: EP2AllGatherHandle
    ) -> SymmP2PAsyncCombineBackward | EP2AsyncCombineBackward:
        if not (handle.equal_lens and handle.n_local > 0 and grad_combined_x.dtype == torch.bfloat16):
            return self._fallback.combine_backward_async(grad_combined_x, handle)
        arena = self._get_arena(handle.n_local, grad_combined_x.shape[-1], handle.topk, grad_combined_x.device)
        if arena is None:
            return self._fallback.combine_backward_async(grad_combined_x, handle)

        n = handle.n_local
        slot = arena.next_act_slot()
        cap = arena.capacity
        my_off = arena.rank * cap
        g_src = grad_combined_x if grad_combined_x.is_contiguous() else grad_combined_x.contiguous()

        cur = torch.cuda.current_stream(g_src.device)
        ready_ev = torch.cuda.Event()
        ready_ev.record(cur)
        done_ev = torch.cuda.Event()
        with torch.cuda.stream(arena.p2p_stream):
            arena.p2p_stream.wait_event(ready_ev)
            hdl = arena.act_hdls[slot]
            if not env_flag("HALO_EP2_SINGLE_BARRIER", True):
                hdl.barrier(channel=slot)
            arena.act_peers[slot][my_off : my_off + n].copy_(g_src)
            hdl.barrier(channel=slot)
            done_ev.record(arena.p2p_stream)
        g_src.record_stream(arena.p2p_stream)
        return SymmP2PAsyncCombineBackward(arena=arena, slot=slot, n_local=n, my_grad=g_src, done_event=done_ev)

    def combine_backward(self, grad_combined_x: torch.Tensor, handle: EP2AllGatherHandle) -> torch.Tensor:
        return self.combine_backward_async(grad_combined_x, handle).wait()

    def dispatch_backward_async(
        self,
        grad_recv_x: torch.Tensor,
        grad_recv_topk_weights: torch.Tensor | None,
        handle: EP2AllGatherHandle,
    ) -> SymmP2PAsyncDispatchBackward | EP2AsyncDispatchBackward:
        if not (handle.equal_lens and handle.n_local > 0 and grad_recv_x.dtype == torch.bfloat16):
            return self._fallback.dispatch_backward_async(grad_recv_x, grad_recv_topk_weights, handle)
        arena = self._get_arena(handle.n_local, grad_recv_x.shape[-1], handle.topk, grad_recv_x.device)
        if arena is None:
            return self._fallback.dispatch_backward_async(grad_recv_x, grad_recv_topk_weights, handle)

        n = handle.n_local
        slot = arena.next_act_slot()
        cap = arena.capacity
        my_off = arena.rank * cap
        gx_src = grad_recv_x if grad_recv_x.is_contiguous() else grad_recv_x.contiguous()
        my_gx = gx_src[arena.rank * n : (arena.rank + 1) * n]
        peer_gx = gx_src[arena.peer * n : (arena.peer + 1) * n]

        gw_src = None
        my_gw = None
        peer_gw = None
        if grad_recv_topk_weights is not None:
            gw_src = grad_recv_topk_weights.to(torch.float32)
            gw_src = gw_src if gw_src.is_contiguous() else gw_src.contiguous()
            my_gw = gw_src[arena.rank * n : (arena.rank + 1) * n]
            peer_gw = gw_src[arena.peer * n : (arena.peer + 1) * n]

        cur = torch.cuda.current_stream(gx_src.device)
        ready_ev = torch.cuda.Event()
        ready_ev.record(cur)
        done_ev = torch.cuda.Event()
        with torch.cuda.stream(arena.p2p_stream):
            arena.p2p_stream.wait_event(ready_ev)
            hdl_a = arena.act_hdls[slot]
            if not env_flag("HALO_EP2_SINGLE_BARRIER", True):
                hdl_a.barrier(channel=slot)
            arena.act_peers[slot][my_off : my_off + n].copy_(peer_gx)
            if peer_gw is not None:
                arena.w_peers[slot][my_off : my_off + n].copy_(peer_gw)
            hdl_a.barrier(channel=slot)
            done_ev.record(arena.p2p_stream)
        gx_src.record_stream(arena.p2p_stream)
        if gw_src is not None:
            gw_src.record_stream(arena.p2p_stream)
        return SymmP2PAsyncDispatchBackward(
            arena=arena, slot=slot, n_local=n, my_gx_half=my_gx, my_gw_half=my_gw, done_event=done_ev
        )

    def dispatch_backward(
        self,
        grad_recv_x: torch.Tensor,
        grad_recv_topk_weights: torch.Tensor | None,
        handle: EP2AllGatherHandle,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.dispatch_backward_async(grad_recv_x, grad_recv_topk_weights, handle).wait()

    def destroy(self, *, free_buffer: bool) -> None:
        return
