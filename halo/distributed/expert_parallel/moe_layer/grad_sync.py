"""Gradient sync for EP MoE layers: post-accumulate hooks on the FSDP-ignored router and replicated params. Expert
grads take no hook; their divide and cross-replica sum run once per optimizer step in the trainer's post-backward
sweep, which every rank enters."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import NamedTuple
import weakref

import torch
import torch.distributed as dist
from accelerate.state import GradientState

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.grad_reduce import reduce_grad
from halo.env import env_flag

# Keep up to two coalesced layer all-reduces in flight so NCCL overlaps with intervening Mamba/Attention backward
# while bounding transient fp32 buffer memory (~80 MB per in-flight bucket on 30B-class models).
_MAX_INFLIGHT_REDUCES = 2
_MAX_INFLIGHT_REDUCES_FIXED = 4


def _max_inflight_reduces() -> int:
    return _MAX_INFLIGHT_REDUCES_FIXED if env_flag("HALO_FIX_EP_COALESCER", False) else _MAX_INFLIGHT_REDUCES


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
    if pending.divisor > 0 and (pending.divisor & (pending.divisor - 1)) == 0:
        pending.buf.mul_(1.0 / pending.divisor)
    else:
        pending.buf.div_(pending.divisor)
    if pending.buf is not pending.flat:
        pending.flat.copy_(pending.buf)
    if len(pending.params) == 1:
        grad = pending.params[0].grad
        if grad is not None and pending.flat.data_ptr() != grad.data_ptr():
            grad.copy_(pending.flat.view_as(grad))
        return
    dst_grads: list[torch.Tensor] = []
    src_views: list[torch.Tensor] = []
    offset = 0
    for param in pending.params:
        grad = param.grad
        n = param.numel()
        if grad is not None:
            dst_grads.append(grad)
            src_views.append(pending.flat[offset : offset + n].view_as(grad))
        offset += n
    if len(dst_grads) == 1:
        dst_grads[0].copy_(src_views[0])
    elif dst_grads:
        torch._foreach_copy_(dst_grads, src_views)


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
        _all_coalescers.append(weakref.ref(self))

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
        max_inflight = _max_inflight_reduces()
        while len(inflight) > max_inflight:
            _finish_pending_reduce(inflight.pop(0))

    def on_grad(self, idx: int, inflight: list[_PendingReduce]) -> None:
        param = self.params[idx]
        if param.grad is None or not should_sync_gradients():
            return
        # If the same parameter fires twice (e.g., nested reentrant backward), drain first to keep order exact.
        if idx in self._ready:
            self.flush_remaining(inflight)
        self._ready[idx] = param.grad
        if env_flag("HALO_FIX_EP_COALESCER", False):
            # Under reentrant checkpointing, queue_callback attaches to each layer's nested GraphTask and drains
            # per layer; instead launch full buckets asynchronously and flush/wait once via drain_all_ep_router_reduces().
            if torch._C._current_graph_task_id() == -1:
                self._ready.pop(idx, None)
                reduce_grad(param.grad, op=dist.ReduceOp.SUM, divisor=self.divisor, group=self.group, fp32=self.fp32)
                return
            if len(self._ready) == len(self.params):
                self._launch(list(range(len(self.params))), inflight)
            return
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


# Shared per-process FIFO of in-flight coalesced layer all-reduces and live coalescers in creation order.
_inflight_router_reduces: list[_PendingReduce] = []
_all_coalescers: list[weakref.ref[_LayerGradCoalescer]] = []


def drain_all_ep_router_reduces() -> None:
    """Flush every partially-filled coalescer and wait all in-flight EP router/replicated all-reduces once per step."""
    live_refs: list[weakref.ref[_LayerGradCoalescer]] = []
    for ref in _all_coalescers:
        coalescer = ref()
        if coalescer is not None:
            live_refs.append(ref)
            coalescer.flush_remaining(_inflight_router_reduces)
    _all_coalescers[:] = live_refs
    while _inflight_router_reduces:
        _finish_pending_reduce(_inflight_router_reduces.pop(0))


def detach_ep_layer_grad_hooks(model: torch.nn.Module) -> int:
    """Detach all EP layer DP-average grad hooks and disable re-attaching (e.g. for EPReplicatedGradSync)."""
    detached = 0
    for module in model.modules():
        if isinstance(module, EPGradSyncMixin):
            detached += len(module._grad_sync_hooks)
            module._clear_dp_average_grad_hooks()
            module._grad_sync_bucket_peers = ()
            module._dp_average_hooks_disabled = True
    return detached


class EPGradSyncMixin:
    """The layer's grad-sync hooks, mixed into :class:`EPMoELayerBase`."""

    ep_config: EPConfig
    _grad_sync_hooks: list

    def _clear_dp_average_grad_hooks(self) -> None:
        """Remove every post-accumulate grad hook currently registered on this layer."""
        for handle in self._grad_sync_hooks:
            handle.remove()
        self._grad_sync_hooks.clear()

    def reattach_dp_average_grad_hooks(self) -> int:
        """Remove existing hooks and re-hook trainable router/replicated params idempotently (e.g., for PEFT
        ``modules_to_save``, which trains a copy the construction hooks never saw); returns how many."""
        if getattr(self, "_dp_average_hooks_disabled", False):
            return 0
        peers = getattr(self, "_grad_sync_bucket_peers", ())
        if peers:
            # Detach the whole multi-layer bucket so no peer waits in a coalescer whose parameter was re-hooked.
            for peer in peers:
                peer._grad_sync_bucket_peers = ()
                peer._clear_dp_average_grad_hooks()
                if peer is not self:
                    peer._hook_dp_averaged_params()
        else:
            self._clear_dp_average_grad_hooks()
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
        if getattr(self, "_dp_average_hooks_disabled", False):
            return 0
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


def coalesce_ep_layer_grad_hooks(model: torch.nn.Module, layers_per_bucket: int = 5) -> int:
    """Re-bucket consecutive same-group EP layers' replicated post-accumulate grad hooks into multi-layer
    ``_LayerGradCoalescer`` buckets, amortizing NCCL all-reduce latency across ``layers_per_bucket`` layers while
    keeping per-layer init hooks intact for standalone unit tests. Returns the number of multi-layer buckets built."""
    if layers_per_bucket <= 1:
        return 0
    eligible = [
        module
        for module in model.modules()
        if isinstance(module, EPGradSyncMixin)
        and module.ep_config.uses_backward_grad_hooks
        and module.ep_config.has_grad_sync_peers
    ]
    if len(eligible) <= 1:
        return 0

    runs: list[list[EPGradSyncMixin]] = []
    prev_key = None
    for layer in eligible:
        cfg = layer.ep_config
        key = (cfg.stage_world_size, id(cfg.dp_scope_group), cfg.fp32_grad_reduce)
        if runs and key == prev_key:
            runs[-1].append(layer)
        else:
            runs.append([layer])
            prev_key = key

    buckets_built = 0
    for run in runs:
        for start in range(0, len(run), layers_per_bucket):
            chunk = run[start : start + layers_per_bucket]
            if len(chunk) <= 1:
                continue
            by_dtype: dict[torch.dtype, list[tuple[EPGradSyncMixin, torch.nn.Parameter]]] = defaultdict(list)
            for layer in chunk:
                for _, param in layer._dp_averaged_named_params():
                    if param.requires_grad:
                        by_dtype[param.dtype].append((layer, param))
            if not by_dtype:
                continue
            peers = tuple(chunk)
            for layer in chunk:
                layer._clear_dp_average_grad_hooks()
                layer._grad_sync_bucket_peers = peers
            cfg = chunk[0].ep_config
            divisor, group, fp32 = cfg.stage_world_size, cfg.dp_scope_group, cfg.fp32_grad_reduce
            for owned_params in by_dtype.values():
                params = [param for _, param in owned_params]
                coalescer = _LayerGradCoalescer(params, divisor, group, fp32)
                for idx, (owner, param) in enumerate(owned_params):
                    def _make_hook(c: _LayerGradCoalescer, i: int):
                        def _hook(_p):
                            c.on_grad(i, _inflight_router_reduces)
                        return _hook
                    owner._grad_sync_hooks.append(param.register_post_accumulate_grad_hook(_make_hook(coalescer, idx)))
            buckets_built += 1
    return buckets_built
