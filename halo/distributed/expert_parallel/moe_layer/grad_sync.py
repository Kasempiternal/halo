"""Gradient sync for EP MoE layers: post-accumulate hooks on the FSDP-ignored router and replicated params. Expert
grads take no hook; their divide and cross-replica sum run once per optimizer step in the trainer's post-backward
sweep, which every rank enters."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.distributed as dist
from accelerate.state import GradientState

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.grad_reduce import reduce_grad

# Keep up to two coalesced layer all-reduces in flight so NCCL overlaps with intervening Mamba/Attention backward
# while bounding transient fp32 buffer memory (~80 MB per in-flight bucket on 30B-class models).
_MAX_INFLIGHT_REDUCES = 2


class _PendingReduce(NamedTuple):
    params: list[torch.nn.Parameter]
    flat: torch.Tensor
    buf: torch.Tensor
    work: dist.Work
    divisor: int


def should_sync_gradients() -> bool:
    """True on the final accumulation step; also True when GradientState is uninitialized (no Accelerator)."""
    return GradientState().sync_gradients


def build_dp_average_grad_hook(ep_config: EPConfig) -> Callable[[torch.Tensor], None]:
    """Router-param hook: ``all_reduce(SUM)`` over the DP-scope group (under PP this stage's rank block),
    divided by its size ``stage_world_size``."""
    divisor, group, fp32 = ep_config.stage_world_size, ep_config.dp_scope_group, ep_config.fp32_grad_reduce

    def router_grad_hook(param):
        if param.grad is not None and should_sync_gradients():
            reduce_grad(param.grad, op=dist.ReduceOp.SUM, divisor=divisor, group=group, fp32=fp32)

    return router_grad_hook


def _finish_pending_reduce(pending: _PendingReduce) -> None:
    pending.work.wait()
    pending.buf.div_(pending.divisor)
    if pending.buf is not pending.flat:
        pending.flat.copy_(pending.buf)
    if len(pending.params) == 1:
        grad = pending.params[0].grad
        if grad is not None and pending.flat.data_ptr() != grad.data_ptr():
            grad.copy_(pending.flat.view_as(grad))
        return
    offset = 0
    for param in pending.params:
        grad = param.grad
        n = param.numel()
        if grad is not None:
            grad.copy_(pending.flat[offset : offset + n].view_as(grad))
        offset += n


class _LayerGradCoalescer:
    """Coalesce one EP layer's same-dtype replicated gradients in deterministic parameter order and overlap their
    ``all_reduce`` asynchronously behind subsequent backward compute, draining before ``backward()`` returns."""

    def __init__(self, params: list[torch.nn.Parameter], divisor: int, group, fp32: bool):
        self.params = params
        self.divisor = divisor
        self.group = group
        self.fp32 = fp32
        self._ready: dict[int, torch.Tensor] = {}
        self._callback_armed = False

    def _launch(self, indices: list[int], inflight: list[_PendingReduce]) -> None:
        ordered_params = [self.params[i] for i in indices]
        ordered_grads = [self._ready.pop(i) for i in indices]
        if len(ordered_grads) == 1 and ordered_grads[0].is_contiguous():
            flat = ordered_grads[0].view(-1)
        else:
            flat = torch.cat([g.reshape(-1) for g in ordered_grads])
        buf = flat.float() if self.fp32 and flat.dtype != torch.float32 else flat
        work = dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=self.group, async_op=True)
        inflight.append(_PendingReduce(ordered_params, flat, buf, work, self.divisor))
        while len(inflight) > _MAX_INFLIGHT_REDUCES:
            _finish_pending_reduce(inflight.pop(0))

    def on_grad(self, idx: int, inflight: list[_PendingReduce]) -> None:
        param = self.params[idx]
        if param.grad is None or not should_sync_gradients():
            return
        # If the same parameter fires twice (e.g., nested reentrant backward), drain first to keep order exact.
        if idx in self._ready:
            self.flush_remaining(inflight)
        self._ready[idx] = param.grad
        if not self._callback_armed:
            try:
                torch.autograd.Variable._execution_engine.queue_callback(lambda: _drain_layer_and_inflight(self, inflight))
                self._callback_armed = True
            except RuntimeError:
                # Invoked outside an active autograd backward pass (e.g., synthetic unit test): run synchronously.
                self._ready.pop(idx, None)
                reduce_grad(param.grad, op=dist.ReduceOp.SUM, divisor=self.divisor, group=self.group, fp32=self.fp32)
                return
        if len(self._ready) == len(self.params):
            self._launch(list(range(len(self.params))), inflight)

    def flush_remaining(self, inflight: list[_PendingReduce]) -> None:
        if self._ready:
            self._launch(sorted(self._ready), inflight)


def _drain_layer_and_inflight(coalescer: _LayerGradCoalescer, inflight: list[_PendingReduce]) -> None:
    coalescer._callback_armed = False
    coalescer.flush_remaining(inflight)
    while inflight:
        _finish_pending_reduce(inflight.pop(0))


# Shared per-process FIFO of in-flight coalesced layer all-reduces; drained before every backward() returns.
_inflight_router_reduces: list[_PendingReduce] = []


class EPGradSyncMixin:
    """The layer's grad-sync hooks, mixed into :class:`EPMoELayerBase`."""

    ep_config: EPConfig
    _grad_sync_hooks: list

    def reattach_dp_average_grad_hooks(self) -> int:
        """Hook the trainable router/replicated params again for PEFT ``modules_to_save``, which trains a copy the
        construction hooks never saw; returns how many."""
        return self._hook_dp_averaged_params()

    def synced_trainable_param_ids(self) -> set:
        """Ids of the trainable params this layer keeps DP/EP-consistent: all under the FSDP-sharded or deferred sweep,
        else the experts and adapters (the sweep's divide), router and replicated submodules (the router hook)."""
        trainable = {id(p) for p in self.parameters() if p.requires_grad}
        if not self.ep_config.uses_backward_grad_hooks:
            return trainable
        ids = {id(p) for _n, p in self.expert_named_params() if p.requires_grad}
        ids |= {id(p) for _n, p in self._dp_averaged_named_params() if p.requires_grad}
        return ids

    def _install_gradient_sync_hooks(self) -> None:
        self._hook_dp_averaged_params()

    def _hook_dp_averaged_params(self) -> int:
        # FSDP reduce-scatters fully replicated experts (ep_group_size==1, not pure ETP), and the deferred
        # sweep owns every cross-replica topology and PP rank block: a hook would double-sync or race it.
        if not (self.ep_config.uses_backward_grad_hooks and self.ep_config.has_grad_sync_peers):
            return 0
        trainable = [param for _, param in self._dp_averaged_named_params() if param.requires_grad]
        if not trainable:
            return 0
        divisor = self.ep_config.stage_world_size
        group = self.ep_config.dp_scope_group
        fp32 = self.ep_config.fp32_grad_reduce
        # Group this layer's replicated params by dtype in deterministic declaration order so all ranks coalesce
        # identically regardless of autograd branch completion order.
        by_dtype: dict[torch.dtype, list[torch.nn.Parameter]] = defaultdict(list)
        for param in trainable:
            by_dtype[param.dtype].append(param)
        for params in by_dtype.values():
            coalescer = _LayerGradCoalescer(params, divisor, group, fp32)
            for idx, param in enumerate(params):
                def _make_hook(c: _LayerGradCoalescer, i: int):
                    def _hook(_p):
                        c.on_grad(i, _inflight_router_reduces)
                    return _hook
                self._grad_sync_hooks.append(param.register_post_accumulate_grad_hook(_make_hook(coalescer, idx)))
        return len(trainable)

    def _dp_averaged_named_params(self) -> list:
        """What the router hook DP-averages: the live router, ``modules_to_save`` copy included, and replicas."""
        router = self._live_router_module()
        router_params = list(router.named_parameters()) if router is not None else []
        return router_params + self.replicated_named_params()
