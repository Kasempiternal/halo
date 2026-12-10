"""Async bucketed AllReduce gradient sync for replicated non-expert parameters under 1D EP."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
import torch.nn as nn
from accelerate.state import GradientState

from halo.runtime.collectives import nccl_safe_broadcast

_LM_HEAD_PARTS = frozenset({"lm_head"})
_EMBED_PARTS = frozenset({"embed_tokens", "wte", "word_embeddings", "embed_in"})


def _is_lm_head_name(name: str) -> bool:
    return bool(_LM_HEAD_PARTS.intersection(name.split(".")))


def _is_embed_name(name: str) -> bool:
    return bool(_EMBED_PARTS.intersection(name.split(".")))


@dataclass
class _SyncBucket:
    params: list[torch.nn.Parameter]
    device: torch.device
    dtype: torch.dtype
    total_numel: int
    ready: dict[int, torch.Tensor] = field(default_factory=dict)
    launched: set[int] = field(default_factory=set)


@dataclass
class _PoolSlot:
    flat_buf: torch.Tensor
    fp32_buf: torch.Tensor | None
    in_use: bool = False


@dataclass
class _PendingBucketReduce:
    work: dist.Work | None
    slot: _PoolSlot | None
    flat_slice: torch.Tensor | None
    fp32_slice: torch.Tensor | None
    dst_grads: list[torch.Tensor]
    src_views: list[torch.Tensor]


class EPReplicatedGradSync:
    """Overlap async bucketed ``all_reduce(AVG)`` of replicated non-expert gradients behind backward compute.

    All non-expert parameters remain replicated with static ``data_ptr()`` storage; gradients are averaged in place
    via a small reusable flat-buffer pool on a dedicated CUDA comm stream (with zero-copy in-place reduction for
    single-tensor buckets such as ``lm_head`` and ``embed_tokens``).
    """

    def __init__(
        self,
        model: nn.Module,
        expert_param_ids: set[int],
        group: dist.ProcessGroup | None,
        fp32_reduce: bool = False,
        bucket_mb: float = 256.0,
        *,
        pool_size: int = 3,
    ) -> None:
        self.model = model
        self.expert_param_ids = set(expert_param_ids)
        self.group = group
        self.fp32_reduce = bool(fp32_reduce)
        self.bucket_bytes = max(1, int(bucket_mb * 1024 * 1024))
        self.pool_size = max(1, int(pool_size))
        self._sync_gradients_override: bool | None = None

        self.params: list[torch.nn.Parameter] = []
        self.buckets: list[_SyncBucket] = []
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._pending: list[_PendingBucketReduce] = []
        self._pools: dict[tuple[torch.device, torch.dtype], list[_PoolSlot]] = {}
        self._comm_streams: dict[int, torch.cuda.Stream] = {}

        self._build_buckets()
        self._broadcast_initial_weights()
        self._allocate_pools()
        self._register_hooks()

    def set_sync_gradients(self, enabled: bool) -> None:
        """Gate backward hooks: ``False`` skips sync during intermediate microbatches; ``True`` enables overlap."""
        self._sync_gradients_override = bool(enabled)

    def _should_sync(self) -> bool:
        if self._sync_gradients_override is not None:
            return self._sync_gradients_override
        return GradientState().sync_gradients

    def _build_buckets(self) -> None:
        ordered = [
            (name, p)
            for name, p in self.model.named_parameters()
            if p.requires_grad and id(p) not in self.expert_param_ids
        ]
        ordered.reverse()
        self.params = [p for _, p in ordered]

        lm_head_items: list[torch.nn.Parameter] = []
        middle_items: list[torch.nn.Parameter] = []
        embed_items: list[torch.nn.Parameter] = []
        for name, param in ordered:
            if _is_lm_head_name(name):
                lm_head_items.append(param)
            elif _is_embed_name(name):
                embed_items.append(param)
            else:
                middle_items.append(param)

        def _emit_grouped_single_buckets(params: list[torch.nn.Parameter]) -> None:
            by_key: dict[tuple[torch.device, torch.dtype], list[torch.nn.Parameter]] = defaultdict(list)
            for p in params:
                by_key[(p.device, p.dtype)].append(p)
            for (device, dtype), group_params in by_key.items():
                self.buckets.append(
                    _SyncBucket(
                        params=group_params,
                        device=device,
                        dtype=dtype,
                        total_numel=sum(p.numel() for p in group_params),
                    )
                )

        _emit_grouped_single_buckets(lm_head_items)

        open_params: dict[tuple[torch.device, torch.dtype], list[torch.nn.Parameter]] = {}
        open_bytes: dict[tuple[torch.device, torch.dtype], int] = {}
        for p in middle_items:
            key = (p.device, p.dtype)
            p_bytes = p.numel() * p.element_size()
            cur = open_params.get(key)
            if cur and open_bytes[key] + p_bytes > self.bucket_bytes:
                self.buckets.append(
                    _SyncBucket(
                        params=cur,
                        device=key[0],
                        dtype=key[1],
                        total_numel=sum(item.numel() for item in cur),
                    )
                )
                open_params[key] = []
                open_bytes[key] = 0
            open_params.setdefault(key, []).append(p)
            open_bytes[key] = open_bytes.get(key, 0) + p_bytes
            if open_bytes[key] >= self.bucket_bytes:
                finished = open_params.pop(key)
                open_bytes.pop(key, None)
                self.buckets.append(
                    _SyncBucket(
                        params=finished,
                        device=key[0],
                        dtype=key[1],
                        total_numel=sum(item.numel() for item in finished),
                    )
                )

        for (device, dtype), rem in open_params.items():
            if rem:
                self.buckets.append(
                    _SyncBucket(
                        params=rem,
                        device=device,
                        dtype=dtype,
                        total_numel=sum(item.numel() for item in rem),
                    )
                )

        _emit_grouped_single_buckets(embed_items)

    def _broadcast_initial_weights(self) -> None:
        if not self.params or not dist.is_initialized():
            return
        if dist.get_world_size(self.group) <= 1:
            return
        src_rank = dist.get_global_rank(self.group, 0) if self.group is not None else 0
        with torch.no_grad():
            for param in self.params:
                if not param.numel():
                    continue
                if param.data.is_contiguous():
                    nccl_safe_broadcast(param.data, src=src_rank, group=self.group)
                else:
                    buf = param.data.contiguous()
                    nccl_safe_broadcast(buf, src=src_rank, group=self.group)
                    param.data.copy_(buf)

    def _needs_pool(self, bucket: _SyncBucket) -> bool:
        if bucket.total_numel == 0:
            return False
        if len(bucket.params) > 1:
            return True
        if self.fp32_reduce and bucket.dtype != torch.float32:
            return True
        return not bucket.params[0].is_contiguous()

    def _allocate_pools(self) -> None:
        max_numel_by_key: dict[tuple[torch.device, torch.dtype], int] = {}
        count_by_key: dict[tuple[torch.device, torch.dtype], int] = defaultdict(int)
        for bucket in self.buckets:
            if not self._needs_pool(bucket):
                continue
            key = (bucket.device, bucket.dtype)
            count_by_key[key] += 1
            prev = max_numel_by_key.get(key, 0)
            if bucket.total_numel > prev:
                max_numel_by_key[key] = bucket.total_numel

        for key, max_numel in max_numel_by_key.items():
            device, dtype = key
            n_slots = min(self.pool_size, count_by_key[key])
            need_fp32 = self.fp32_reduce and dtype != torch.float32
            slots: list[_PoolSlot] = []
            for _ in range(n_slots):
                flat_buf = torch.empty(max_numel, dtype=dtype, device=device)
                fp32_buf = torch.empty(max_numel, dtype=torch.float32, device=device) if need_fp32 else None
                slots.append(_PoolSlot(flat_buf=flat_buf, fp32_buf=fp32_buf))
            self._pools[key] = slots

    def _register_hooks(self) -> None:
        for bucket in self.buckets:
            for idx, param in enumerate(bucket.params):
                def _make_hook(b: _SyncBucket, i: int):
                    def _hook(_p):
                        self._on_grad(b, i)
                    return _hook
                self._hooks.append(param.register_post_accumulate_grad_hook(_make_hook(bucket, idx)))

    def remove_hooks(self) -> None:
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()

    def _get_comm_stream(self, device: torch.device) -> torch.cuda.Stream | None:
        if device.type != "cuda" or not torch.cuda.is_available():
            return None
        dev_idx = 0 if device.index is None else device.index
        stream = self._comm_streams.get(dev_idx)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._comm_streams[dev_idx] = stream
        return stream

    def _acquire_pool_slot(self, device: torch.device, dtype: torch.dtype, needed_numel: int) -> _PoolSlot:
        key = (device, dtype)
        slots = self._pools.get(key)
        if not slots:
            need_fp32 = self.fp32_reduce and dtype != torch.float32
            slot = _PoolSlot(
                flat_buf=torch.empty(needed_numel, dtype=dtype, device=device),
                fp32_buf=torch.empty(needed_numel, dtype=torch.float32, device=device) if need_fp32 else None,
                in_use=True,
            )
            self._pools[key] = [slot]
            return slot

        for slot in slots:
            if not slot.in_use:
                if slot.flat_buf.numel() < needed_numel:
                    slot.flat_buf = torch.empty(needed_numel, dtype=dtype, device=device)
                    if slot.fp32_buf is not None:
                        slot.fp32_buf = torch.empty(needed_numel, dtype=torch.float32, device=device)
                slot.in_use = True
                return slot

        slot_set = {id(s) for s in slots}
        for pos, pending in enumerate(self._pending):
            if pending.slot is not None and id(pending.slot) in slot_set:
                self._pending.pop(pos)
                self._finish_pending(pending)
                if pending.slot.flat_buf.numel() < needed_numel:
                    pending.slot.flat_buf = torch.empty(needed_numel, dtype=dtype, device=device)
                    if pending.slot.fp32_buf is not None:
                        pending.slot.fp32_buf = torch.empty(needed_numel, dtype=torch.float32, device=device)
                pending.slot.in_use = True
                return pending.slot

        raise RuntimeError("EPReplicatedGradSync pool exhausted with no matching pending bucket")

    def _all_reduce_avg(self, tensor: torch.Tensor) -> dist.Work | None:
        if not dist.is_initialized() or dist.get_world_size(self.group) <= 1:
            return None
        return dist.all_reduce(tensor, op=dist.ReduceOp.AVG, group=self.group, async_op=True)

    def _on_grad(self, bucket: _SyncBucket, idx: int) -> None:
        if not self._should_sync():
            return
        param = bucket.params[idx]
        if param.grad is None:
            return
        if idx in bucket.ready:
            self._launch_bucket(bucket, sorted(bucket.ready))
        bucket.ready[idx] = param.grad
        if len(bucket.ready) == len(bucket.params):
            self._launch_bucket(bucket, list(range(len(bucket.params))))

    def _launch_bucket(self, bucket: _SyncBucket, indices: list[int]) -> None:
        ordered_grads: list[torch.Tensor] = []
        for idx in indices:
            grad = bucket.ready.pop(idx, None)
            bucket.launched.add(idx)
            if grad is not None and grad.numel() > 0:
                ordered_grads.append(grad)
        if not ordered_grads:
            return

        comm_stream = self._get_comm_stream(bucket.device)
        compute_stream = torch.cuda.current_stream(bucket.device) if comm_stream is not None else None

        can_zero_copy = (
            len(ordered_grads) == 1
            and ordered_grads[0].is_contiguous()
            and not (self.fp32_reduce and bucket.dtype != torch.float32)
        )
        if can_zero_copy:
            grad = ordered_grads[0]
            if comm_stream is not None and compute_stream is not None:
                comm_stream.wait_stream(compute_stream)
                grad.record_stream(comm_stream)
                with torch.cuda.stream(comm_stream):
                    work = self._all_reduce_avg(grad)
            else:
                work = self._all_reduce_avg(grad)
            self._pending.append(
                _PendingBucketReduce(
                    work=work,
                    slot=None,
                    flat_slice=None,
                    fp32_slice=None,
                    dst_grads=[],
                    src_views=[],
                )
            )
            return

        total_numel = sum(g.numel() for g in ordered_grads)
        slot = self._acquire_pool_slot(bucket.device, bucket.dtype, total_numel)
        flat_slice = slot.flat_buf[:total_numel]
        dst_views: list[torch.Tensor] = []
        offset = 0
        for g in ordered_grads:
            n = g.numel()
            dst_views.append(flat_slice[offset : offset + n].view(g.shape))
            offset += n

        fp32_slice = slot.fp32_buf[:total_numel] if slot.fp32_buf is not None else None
        if comm_stream is not None and compute_stream is not None:
            comm_stream.wait_stream(compute_stream)
            for g in ordered_grads:
                g.record_stream(comm_stream)
            with torch.cuda.stream(comm_stream):
                torch._foreach_copy_(dst_views, ordered_grads)
                if fp32_slice is not None:
                    fp32_slice.copy_(flat_slice)
                    reduce_buf = fp32_slice
                else:
                    reduce_buf = flat_slice
                work = self._all_reduce_avg(reduce_buf)
        else:
            torch._foreach_copy_(dst_views, ordered_grads)
            if fp32_slice is not None:
                fp32_slice.copy_(flat_slice)
                reduce_buf = fp32_slice
            else:
                reduce_buf = flat_slice
            work = self._all_reduce_avg(reduce_buf)

        self._pending.append(
            _PendingBucketReduce(
                work=work,
                slot=slot,
                flat_slice=flat_slice,
                fp32_slice=fp32_slice,
                dst_grads=ordered_grads,
                src_views=dst_views,
            )
        )

    def _finish_pending(self, pending: _PendingBucketReduce) -> None:
        if pending.work is not None:
            pending.work.wait()
        if pending.fp32_slice is not None and pending.flat_slice is not None:
            pending.flat_slice.copy_(pending.fp32_slice)
        if pending.dst_grads:
            if len(pending.dst_grads) == 1:
                pending.dst_grads[0].copy_(pending.src_views[0])
            else:
                torch._foreach_copy_(pending.dst_grads, pending.src_views)
        if pending.slot is not None:
            pending.slot.in_use = False

    def flush(self) -> None:
        """Launch any partial buckets or accumulated gradients not yet submitted during backward."""
        for bucket in self.buckets:
            for idx, param in enumerate(bucket.params):
                if idx not in bucket.launched and idx not in bucket.ready and param.grad is not None:
                    bucket.ready[idx] = param.grad
            if bucket.ready:
                self._launch_bucket(bucket, sorted(bucket.ready))

    def finish_step(self) -> None:
        """Flush any remaining grads, wait all async AllReduces, unpack into ``p.grad``, and reset step state."""
        if self._should_sync():
            self.flush()
        while self._pending:
            self._finish_pending(self._pending.pop(0))
        for bucket in self.buckets:
            bucket.ready.clear()
            bucket.launched.clear()
