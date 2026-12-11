"""FSDP2 ZeRO-2 per-unit CUDA graph runner for Gemma 4 with async FSDP2 overlap."""

from __future__ import annotations

import gc
import logging
import traceback
import weakref
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState

from halo.distributed.expert_parallel.deepep.ep2_allgather import EP2SymmP2PBackend
from halo.env import env_flag, env_non_negative_int
from halo.kernels.grad_norm import (
    clear_precomputed_l2_norm_sq,
    pop_precomputed_l2_norm_sq_map,
    register_precomputed_l2_norm_sq,
    register_precomputed_l2_norm_sq_group,
)
from halo.kernels.tied_embed_grad import trigger_deferred_tied_lm_head_unshard
from halo.models.attention.sdpa_flex_sliding import STATIC_SLIDING_CAUSAL_ATTR
from halo.models.families.gemma4_cudagraph import register_gemma4_cudagraph_runner_factory
from halo.models.moe.balancing import BALANCING_BIASES_ATTR

logger = logging.getLogger(__name__)

_MIN_CAPTURE_FREE_BYTES = 4 * 1024**3


def _noop() -> None:
    return None


def _is_fsdp_hook(hook: Any) -> bool:
    mod = getattr(hook, "__module__", "") or ""
    return mod.startswith("torch.distributed.fsdp") or mod == "halo.distributed.fsdp"


def _has_non_fsdp_hooks(layer: nn.Module) -> bool:
    for attr in (
        "_forward_pre_hooks",
        "_forward_hooks",
        "_backward_pre_hooks",
        "_backward_hooks",
    ):
        hooks = getattr(layer, attr, None)
        if hooks and any(not _is_fsdp_hook(fn) for fn in hooks.values()):
            return True
    return False


def _unit_has_existing_grads(group: Any, expert_params: tuple[nn.Parameter, ...]) -> bool:
    if any(p.grad is not None for p in expert_params):
        return True
    for fp in group.fsdp_params:
        if fp.unsharded_accumulated_grad is not None:
            return True
        up = getattr(fp, "_unsharded_param", None)
        if up is not None and up.grad is not None:
            return True
    return False


@dataclass
class _CapturedUnit:
    layers: tuple[nn.Module, ...]
    layer_types: tuple[str, ...]
    group: Any
    trainable_fsdp_params: tuple[Any, ...]
    expert_params: tuple[nn.Parameter, ...]
    prescaled_ep_layers: tuple[nn.Module, ...]
    first_dense_ptr: int
    fwd_graph: torch.cuda.CUDAGraph
    bwd_graph: torch.cuda.CUDAGraph
    static_x: torch.Tensor
    static_out: torch.Tensor
    static_gout: torch.Tensor
    static_dx: torch.Tensor
    static_dense_grads: tuple[torch.Tensor, ...]
    static_expert_grads: tuple[torch.Tensor, ...]
    static_expert_l2_sq: tuple[torch.Tensor | None, ...]
    static_expert_l2_sq_sum: torch.Tensor | None = None
    dense_unsharded_params: tuple[nn.Parameter, ...] = ()


class _UnitGraphAutogradFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, unit: _CapturedUnit, bwd_state: dict[str, Any]) -> torch.Tensor:
        if hidden_states.data_ptr() != unit.static_x.data_ptr():
            unit.static_x.detach().copy_(hidden_states.detach())
        for ep_layer in unit.prescaled_ep_layers:
            ep_layer._prescaled_step_used = True
        unit.fwd_graph.replay()
        ctx.unit = unit
        ctx.bwd_state = bwd_state
        return unit.static_out.detach()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        unit: _CapturedUnit = ctx.unit
        bwd_state: dict[str, Any] = ctx.bwd_state
        if not bwd_state["queued"]:
            bwd_state["queued"] = True
            torch.autograd.Variable._execution_engine.queue_callback(bwd_state["finalize"])
        if grad_out.data_ptr() != unit.static_gout.data_ptr():
            unit.static_gout.copy_(grad_out)
        unit.bwd_graph.replay()
        for fp, gt in zip(unit.trainable_fsdp_params, unit.static_dense_grads, strict=True):
            up = fp._unsharded_param
            if up.grad is None:
                up.grad = gt
            elif up.grad.data_ptr() != gt.data_ptr():
                up.grad.add_(gt)
        static_l2_sum = getattr(unit, "static_expert_l2_sq_sum", None)
        if static_l2_sum is not None and unit.expert_params and all(p.grad is None for p in unit.expert_params):
            for p, gt in zip(unit.expert_params, unit.static_expert_grads, strict=True):
                p.grad = gt
            register_precomputed_l2_norm_sq_group(unit.static_expert_grads, static_l2_sum)
        else:
            static_l2 = getattr(unit, "static_expert_l2_sq", None)
            for idx_p, (p, gt) in enumerate(zip(unit.expert_params, unit.static_expert_grads, strict=True)):
                sq = static_l2[idx_p] if static_l2 is not None and idx_p < len(static_l2) else None
                if p.grad is None:
                    p.grad = gt
                    if sq is not None:
                        register_precomputed_l2_norm_sq(gt, sq)
                elif p.grad.data_ptr() != gt.data_ptr():
                    p.grad.add_(gt)
        unit.group.post_backward()
        return unit.static_dx.detach(), None, None


class _Gemma4UnitGraphRunner:
    """Captures and replays per-FSDP2-unit forward/backward CUDA graphs with async FSDP2 overlap."""

    def __init__(self, model: nn.Module):
        self.model = model
        self._warmed_keys: set[tuple] = set()
        self._failed_keys: set[tuple] = set()
        self._active_key: tuple | None = None
        self._active_sliding_mask: torch.Tensor | None = None
        self._in_flight_out: weakref.ReferenceType[torch.Tensor] | None = None
        self._units: list[_CapturedUnit] = []
        self._all_grad_params: tuple[nn.Parameter, ...] = ()
        self._all_trainable_fps: tuple[Any, ...] = ()
        self._static_pos_emb: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._pinned_free_fns: list[tuple[Any, Any]] = []
        self._ep_backends: list[EP2SymmP2PBackend] = []
        self._ep_group: Any = None
        self._consensus_pg: Any = None
        self._consensus_pg_checked: bool = False
        self._pool: Any = None
        self._param_dtype: torch.dtype | None = None

    def _get_consensus_pg(self) -> Any:
        if self._ep_group is not None:
            return self._ep_group
        if not self._consensus_pg_checked:
            self._consensus_pg_checked = True
            for layer in getattr(self.model, "layers", ()):
                backend = getattr(getattr(getattr(layer, "experts", None), "dispatcher", None), "backend", None)
                if backend is not None and hasattr(backend, "_group"):
                    self._consensus_pg = backend._group
                    break
        return self._consensus_pg if self._consensus_pg is not None else dist.group.WORLD

    def invalidate(self) -> None:
        """Restore FSDP2 free hooks, release pinned graphs/mempool, and unpin EP2 equal-len state."""
        clear_precomputed_l2_norm_sq()
        for u in self._units:
            pre = getattr(u.group, "_halo_copy_in_state", None)
            if pre is not None:
                u.group._halo_copy_in_state = None
                u.group.device_handle.current_stream().wait_event(pre[2])
            if getattr(u.group, "_all_gather_result", None) is not None:
                u.group.wait_for_unshard()
            if getattr(u.group, "is_unsharded", False) and getattr(u.group, "_training_state", None) == TrainingState.FORWARD:
                with u.group.use_training_state(TrainingState.IDLE):
                    u.group.reshard()
        for backend in self._ep_backends:
            backend.set_captured_equal_len(None)
        self._ep_backends.clear()
        self._ep_group = None
        for fp, orig_free in self._pinned_free_fns:
            fp.free_unsharded_param = orig_free
            if (
                hasattr(fp, "_unsharded_param")
                and getattr(fp, "sharded_state", None) is not None
                and "SHARDED" in str(fp.sharded_state)
                and "UNSHARDED" not in str(fp.sharded_state)
            ):
                orig_free()
        self._pinned_free_fns.clear()
        for u in self._units:
            for p, gt in zip(u.expert_params, u.static_expert_grads, strict=True):
                if p.grad is not None and p.grad.data_ptr() == gt.data_ptr():
                    p.grad = gt.detach().clone()
            for fp, gt in zip(u.trainable_fsdp_params, u.static_dense_grads, strict=True):
                up = getattr(fp, "_unsharded_param", None)
                if up is not None and up.grad is not None and up.grad.data_ptr() == gt.data_ptr():
                    up.grad = gt.detach().clone()
        self._units.clear()
        self._all_grad_params = ()
        self._all_trainable_fps = ()
        self._static_pos_emb.clear()
        self._pool = None
        self._active_key = None
        self._active_sliding_mask = None
        self._in_flight_out = None
        self._param_dtype = None

    def _discover_units(
        self, layers: list[nn.Module]
    ) -> tuple[list[tuple[Any, list[nn.Module]]], list[EP2SymmP2PBackend], Any] | None:
        units: list[tuple[Any, list[nn.Module]]] = []
        seen_groups: dict[int, int] = {}
        ep_backends: list[EP2SymmP2PBackend] = []
        seen_backends: set[int] = set()
        ep_group = None

        for layer in layers:
            if getattr(layer, "gradient_checkpointing", False):
                return None
            if not isinstance(layer, FSDPModule):
                return None
            if _has_non_fsdp_hooks(layer):
                return None
            state = layer._get_fsdp_state()
            group = state._fsdp_param_group
            if (
                group is None
                or group._reshard_after_forward
                or not group.reduce_grads
                or not group.reshard_after_backward
            ):
                return None
            for name, sub in layer.named_modules():
                if name and isinstance(sub, FSDPModule):
                    return None
                if name and _has_non_fsdp_hooks(sub):
                    return None
            gid = id(group)
            if units and id(units[-1][0]) == gid:
                units[-1][1].append(layer)
            else:
                if gid in seen_groups:
                    return None
                seen_groups[gid] = len(units)
                units.append((group, [layer]))

            experts = getattr(layer, "experts", None)
            if experts is not None and getattr(experts, BALANCING_BIASES_ATTR, None) is not None:
                return None
            dispatcher = getattr(experts, "dispatcher", None)
            backend = getattr(dispatcher, "backend", None)
            if dispatcher is not None and not isinstance(backend, EP2SymmP2PBackend):
                return None
            if backend is not None:
                if not isinstance(backend, EP2SymmP2PBackend):
                    return None
                if id(backend) not in seen_backends:
                    seen_backends.add(id(backend))
                    ep_backends.append(backend)
                if ep_group is None:
                    ep_group = backend._group
                elif backend._group is not ep_group:
                    return None

        return (units, ep_backends, ep_group) if units else None

    def _check_rank_agreement(self, n_local: int, local_ok: bool, ep_group: Any, device: torch.device) -> bool:
        if not dist.is_initialized():
            return local_ok
        pg = ep_group if ep_group is not None else dist.group.WORLD
        buf = torch.tensor([n_local, -n_local, 0 if local_ok else 1], device=device, dtype=torch.int64)
        dist.all_reduce(buf, op=dist.ReduceOp.MAX, group=pg)
        vals = buf.tolist()
        return vals[0] == -vals[1] and vals[2] == 0

    def _capture(
        self,
        key: tuple,
        hidden_states: torch.Tensor,
        position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
        causal_mask_mapping: dict[str, torch.Tensor | None],
        position_ids: torch.Tensor | None,
        layer_types: list[str],
        discovered: tuple[list[tuple[Any, list[nn.Module]]], list[EP2SymmP2PBackend], Any],
        kwargs: dict[str, Any],
    ) -> bool:
        unit_specs, ep_backends, ep_group = discovered
        dev = hidden_states.device
        batch, seq_len, hidden_dim = hidden_states.shape
        n_local = batch * seq_len

        free_bytes = torch.cuda.mem_get_info(dev)[0]
        local_ok = free_bytes >= _MIN_CAPTURE_FREE_BYTES
        if not self._check_rank_agreement(n_local, local_ok, ep_group, dev):
            self._failed_keys.add(key)
            return False

        self.invalidate()
        try:
            gc.collect()
            torch.cuda.synchronize(dev)
            if dist.is_initialized():
                dist.barrier(group=ep_group if ep_group is not None else dist.group.WORLD)

            mp_policy = unit_specs[0][0].mp_policy
            param_dtype = mp_policy.param_dtype or hidden_states.dtype
            self._param_dtype = param_dtype
            self._ep_backends = list(ep_backends)
            self._ep_group = ep_group

            unit_meta: list[
                tuple[Any, tuple[nn.Module, ...], tuple[str, ...], tuple[Any, ...], tuple[nn.Parameter, ...]]
            ] = []
            layer_cursor = 0
            for group, u_layers in unit_specs:
                u_types = tuple(layer_types[layer_cursor : layer_cursor + len(u_layers)])
                layer_cursor += len(u_layers)
                for fp in group.fsdp_params:
                    orig_free = fp.free_unsharded_param
                    self._pinned_free_fns.append((fp, orig_free))
                    fp.free_unsharded_param = _noop
                group._training_state = TrainingState.FORWARD
                group.unshard()
                group.wait_for_unshard()

                trainable_fps = tuple(fp for fp in group.fsdp_params if fp.sharded_param.requires_grad)
                dense_unsharded = tuple(fp._unsharded_param for fp in trainable_fps)
                dense_ids = {id(p) for p in dense_unsharded}
                expert_params = tuple(
                    p for layer in u_layers for p in layer.parameters() if p.requires_grad and id(p) not in dense_ids
                )
                total_trainable = sum(1 for layer in u_layers for p in layer.parameters() if p.requires_grad)
                if len(dense_unsharded) + len(expert_params) != total_trainable:
                    raise RuntimeError("FSDP2 unit parameter accounting mismatch for CUDA graph capture")
                unit_meta.append((group, tuple(u_layers), u_types, trainable_fps, expert_params))

            topk = int(getattr(self.model.config, "top_k_experts", 8))
            for backend in ep_backends:
                backend.set_captured_equal_len(n_local)
                backend.reset_arena_slots(n_local, hidden_dim, topk, dev)

            static_pos_emb: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
                lt: (cos.detach().clone(), sin.detach().clone()) for lt, (cos, sin) in position_embeddings.items()
            }
            self._static_pos_emb = static_pos_emb
            pool = torch.cuda.graph_pool_handle()
            self._pool = pool
            cap_stream = torch.cuda.Stream(device=dev)

            with torch.cuda.stream(cap_stream):
                _z = torch.zeros((16, 16), device=dev, dtype=param_dtype)
                _ = torch.mm(_z, _z)
                del _z
            torch.cuda.synchronize(dev)

            fwd_records: list[tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]] = []
            for _group, u_layers, u_types, _trainable_fps, _expert_params in unit_meta:
                static_x = hidden_states.detach().to(param_dtype).clone().requires_grad_(True)
                unit_shared_kv: dict[str, Any] = {}
                fwd_g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(fwd_g, pool=pool, stream=cap_stream):
                    h = static_x
                    for layer, lt in zip(u_layers, u_types, strict=True):
                        h = layer.forward(
                            h,
                            None,
                            shared_kv_states=unit_shared_kv,
                            position_embeddings=static_pos_emb[lt],
                            attention_mask=causal_mask_mapping[lt],
                            position_ids=position_ids,
                            cache=None,
                            **kwargs,
                        )
                unit_shared_kv.clear()
                fwd_records.append((fwd_g, static_x, h))

            captured_units: list[_CapturedUnit | None] = [None] * len(unit_meta)
            for idx in range(len(unit_meta) - 1, -1, -1):
                group, u_layers, u_types, trainable_fps, expert_params = unit_meta[idx]
                fwd_g, static_x, h_out = fwd_records[idx]
                dense_unsharded = tuple(fp._unsharded_param for fp in trainable_fps)
                all_params = dense_unsharded + expert_params
                static_gout = torch.empty_like(h_out)
                bwd_g = torch.cuda.CUDAGraph()
                n_dense = len(dense_unsharded)
                clear_precomputed_l2_norm_sq(dev)
                with torch.cuda.graph(bwd_g, pool=pool, stream=cap_stream):
                    grads = torch.autograd.grad(h_out, (static_x, *all_params), static_gout, only_inputs=True)
                    l2_map = pop_precomputed_l2_norm_sq_map(dev)
                    cap_exp_grads = grads[1 + n_dense :]
                    cap_exp_l2 = tuple(l2_map.get(g.data_ptr()) for g in cap_exp_grads)
                    if len(cap_exp_l2) > 1 and all(sq is not None for sq in cap_exp_l2):
                        static_exp_l2_sum: torch.Tensor | None = torch.stack(
                            [sq for sq in cap_exp_l2 if sq is not None]
                        ).sum()
                    else:
                        static_exp_l2_sum = None
                static_exp_grads = tuple(g.detach() for g in cap_exp_grads)
                static_exp_l2 = cap_exp_l2
                prescaled_eps = tuple(
                    layer.experts
                    for layer in u_layers
                    if getattr(getattr(layer, "experts", None), "_prescaled_step_used", False)
                )
                captured_units[idx] = _CapturedUnit(
                    layers=u_layers,
                    layer_types=u_types,
                    group=group,
                    trainable_fsdp_params=trainable_fps,
                    expert_params=expert_params,
                    prescaled_ep_layers=prescaled_eps,
                    first_dense_ptr=dense_unsharded[0].data_ptr() if dense_unsharded else 0,
                    fwd_graph=fwd_g,
                    bwd_graph=bwd_g,
                    static_x=static_x,
                    static_out=h_out.detach(),
                    static_gout=static_gout,
                    static_dx=grads[0].detach(),
                    static_dense_grads=tuple(g.detach() for g in grads[1 : 1 + n_dense]),
                    static_expert_grads=static_exp_grads,
                    static_expert_l2_sq=static_exp_l2,
                    static_expert_l2_sq_sum=static_exp_l2_sum,
                    dense_unsharded_params=dense_unsharded,
                )
                fwd_records[idx] = (fwd_g, static_x, h_out.detach())
                del grads, h_out

            for group, *_ in unit_meta:
                group.reshard()
                group._training_state = TrainingState.IDLE
            for backend in ep_backends:
                backend.reset_arena_slots(n_local, hidden_dim, topk, dev)

            self._units = [u for u in captured_units if u is not None]
            self._all_grad_params = tuple(
                p for u in self._units for p in (*u.expert_params, *u.dense_unsharded_params)
            )
            self._all_trainable_fps = tuple(fp for u in self._units for fp in u.trainable_fsdp_params)
            self._active_key = key
            self._active_sliding_mask = causal_mask_mapping.get("sliding_attention")
            gc.collect()
            torch.cuda.synchronize(dev)
            if dist.is_initialized():
                dist.barrier(group=ep_group if ep_group is not None else dist.group.WORLD)
            if not dist.is_initialized() or dist.get_rank() == 0:
                logger.info(
                    "Captured %d FSDP2 ZeRO-2 Gemma 4 CUDA graph units for shape=(%d, %d)",
                    len(self._units),
                    batch,
                    seq_len,
                )
            return True
        except Exception as exc:
            if not dist.is_initialized() or dist.get_rank() == 0:
                logger.warning(
                    "FSDP2 Gemma 4 CUDA graph capture failed (%s); falling back to eager\n%s",
                    exc,
                    traceback.format_exc(limit=8),
                )
            self.invalidate()
            self._failed_keys.add(key)
            return False

    def cached_position_embeddings(
        self,
        batch: int,
        seq_len: int,
        dtype: torch.dtype,
        sliding_mask: torch.Tensor | None,
        num_layers: int,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]] | None:
        """Return static captured ``(cos, sin)`` when the active graph matches, skipping per-step rotary recompute."""
        key = (batch, seq_len, dtype, sliding_mask is not None, num_layers)
        if (
            self._active_key == key
            and self._units
            and sliding_mask is self._active_sliding_mask
            and self._static_pos_emb
            and self.model.training
            and torch.is_grad_enabled()
            and not torch.are_deterministic_algorithms_enabled()
        ):
            return self._static_pos_emb
        return None

    def prefetch_first_unit(
        self,
        batch: int,
        seq_len: int,
        sliding_mask: torch.Tensor | None,
        num_layers: int,
    ) -> None:
        """Queue Unit 0 async FSDP2 AllGather ahead of ``embed_tokens`` so it overlaps root unpack."""
        if not (
            self._units
            and self._active_key is not None
            and self._active_key[0] == batch
            and self._active_key[1] == seq_len
            and self._active_key[3] == (sliding_mask is not None)
            and self._active_key[4] == num_layers
            and sliding_mask is self._active_sliding_mask
            and self.model.training
            and torch.is_grad_enabled()
            and not torch.are_deterministic_algorithms_enabled()
            and (self._in_flight_out is None or self._in_flight_out() is None)
        ):
            return
        u0 = self._units[0]
        if (
            not u0.group.is_unsharded
            and u0.group._all_gather_result is None
            and u0.group.reduce_grads
            and u0.group.reshard_after_backward
            and not _unit_has_existing_grads(u0.group, u0.expert_params)
        ):
            u0.group._training_state = TrainingState.FORWARD
            u0.group.unshard(async_op=False)

    def _replay(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        clear_precomputed_l2_norm_sq(hidden_states.device)
        units = self._units
        if position_embeddings is not self._static_pos_emb:
            for lt, (cos, sin) in position_embeddings.items():
                sc, ss = self._static_pos_emb[lt]
                if sc.data_ptr() != cos.data_ptr():
                    sc.copy_(cos.detach())
                if ss.data_ptr() != sin.data_ptr():
                    ss.copy_(sin.detach())

        if self._param_dtype is not None and hidden_states.dtype != self._param_dtype:
            hidden_states = hidden_states.to(self._param_dtype)

        def _finalize_units() -> None:
            self._in_flight_out = None
            for u in reversed(units):
                u.group.finalize_backward()
                u.group._training_state = TrainingState.IDLE

        bwd_state: dict[str, Any] = {"queued": False, "finalize": _finalize_units}
        n_units = len(units)
        h = hidden_states
        for idx, unit in enumerate(units):
            if idx == 0:
                unit.group._training_state = TrainingState.FORWARD
                if not unit.group.is_unsharded and unit.group._all_gather_result is None:
                    unit.group.unshard()
            unit.group.wait_for_unshard()
            if (
                unit.trainable_fsdp_params
                and unit.trainable_fsdp_params[0]._unsharded_param.data_ptr() != unit.first_dense_ptr
            ):
                raise RuntimeError("FSDP2 unsharded parameter storage pointer drifted during CUDA graph replay")
            # Under CUDA_DEVICE_MAX_CONNECTIONS=1, queue next unit's AllGather (deferred split-out,
            # 0 HoL blocker) before unit's CUDA graph so AG co-issues with unit.fwd_graph.replay(),
            # and queue idx+2's copy-in AFTER replay enqueue so it never collides on HBM with unit's split-out.
            if idx + 1 < n_units:
                nxt = units[idx + 1]
                nxt.group._training_state = TrainingState.FORWARD
                nxt.group.unshard(async_op=False)
            else:
                trigger_deferred_tied_lm_head_unshard()
            h = _UnitGraphAutogradFn.apply(h, unit, bwd_state)
            if idx + 2 < n_units:
                prep_fn = getattr(units[idx + 2].group, "_halo_prepare_copy_in", None)
                if prep_fn is not None:
                    prep_fn()
            unit.group._training_state = TrainingState.IDLE
        self._in_flight_out = weakref.ref(h)
        return h

    def maybe_run_layers(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
        causal_mask_mapping: dict[str, torch.Tensor | None],
        position_ids: torch.Tensor | None,
        per_layer_inputs: torch.Tensor | None,
        cache: Any,
        kwargs: dict[str, Any],
        *,
        position_ids_was_none: bool = True,
    ) -> torch.Tensor | None:
        """Run all decoder layers via FSDP2 ZeRO-2 CUDA graphs if eligible, else return ``None`` for eager fallback."""
        model = self.model
        n_layers = min(len(model.layers), model.config.num_hidden_layers)
        sliding_mask = causal_mask_mapping.get("sliding_attention")
        full_mask = causal_mask_mapping.get("full_attention")
        max_tokens = env_non_negative_int("HALO_FSDP_CUDAGRAPH_MAX_TOKENS", 8192)
        if not (
            env_flag("HALO_FSDP_CUDAGRAPH", True)
            and model.training
            and torch.is_grad_enabled()
            and hidden_states.is_cuda
            and not torch.are_deterministic_algorithms_enabled()
        ):
            if self._active_key is not None:
                self.invalidate()
            return None

        local_eligible = (
            hidden_states.requires_grad
            and position_ids_was_none
            and cache is None
            and per_layer_inputs is None
            and not getattr(model, "hidden_size_per_layer_input", 0)
            and getattr(model, "first_kv_shared_layer_idx", n_layers) >= n_layers
            and not getattr(model, "gradient_checkpointing", False)
            and not kwargs.get("output_hidden_states", False)
            and not kwargs.get("output_attentions", False)
            and n_layers > 0
            and n_layers % 2 == 0
            and full_mask is None
            and (sliding_mask is None or bool(getattr(sliding_mask, STATIC_SLIDING_CAUSAL_ATTR, False)))
            and hidden_states.shape[0] * hidden_states.shape[1] <= max_tokens
        )

        # A second forward while a prior graphed forward has not run backward (DPO/SMPO/GRPO/distillation)
        # would overwrite the live static graph pool; decline replay cleanly without invalidating the live graph.
        in_flight = self._in_flight_out is not None and self._in_flight_out() is not None
        if in_flight and not dist.is_initialized():
            return None

        batch, seq_len = hidden_states.shape[0], hidden_states.shape[1]
        has_sliding = sliding_mask is not None
        key = (batch, seq_len, hidden_states.dtype, has_sliding, n_layers)
        local_active_match = (
            local_eligible
            and not in_flight
            and self._active_key == key
            and bool(self._units)
            and sliding_mask is self._active_sliding_mask
        )
        local_can_replay = (
            local_active_match
            and all(u.group.reduce_grads and u.group.reshard_after_backward for u in self._units)
            and not any(p.grad is not None for p in self._all_grad_params)
            and not any(fp.unsharded_accumulated_grad is not None for fp in self._all_trainable_fps)
        )
        if local_active_match and not local_can_replay:
            self._failed_keys.add(key)

        local_ready_capture = local_eligible and not in_flight and (key in self._warmed_keys) and (key not in self._failed_keys)

        if dist.is_initialized():
            pg = self._get_consensus_pg()
            vec = torch.tensor(
                [
                    0 if local_eligible else 1,
                    1 if in_flight else 0,
                    0 if local_can_replay else 1,
                    0 if local_ready_capture else 1,
                    batch,
                    -batch,
                    seq_len,
                    -seq_len,
                    1 if has_sliding else 0,
                    0 if has_sliding else 1,
                ],
                device=hidden_states.device,
                dtype=torch.int64,
            )
            dist.all_reduce(vec, op=dist.ReduceOp.MAX, group=pg)
            vals = vec.tolist()
            if vals[1] != 0:
                return None
            ranks_match = vals[0] == 0 and vals[4] == -vals[5] and vals[6] == -vals[7] and (vals[8] + vals[9] <= 1)
            if not ranks_match:
                if self._active_key is not None:
                    self.invalidate()
                return None
            if vals[2] == 0:
                return self._replay(hidden_states, position_embeddings)
            if self._active_key is not None:
                self.invalidate()
            if vals[3] != 0:
                if key not in self._failed_keys:
                    self._warmed_keys.add(key)
                return None
        else:
            if not local_eligible:
                if self._active_key is not None:
                    self.invalidate()
                return None
            if local_active_match:
                if local_can_replay:
                    return self._replay(hidden_states, position_embeddings)
                self.invalidate()
                self._failed_keys.add(key)
                return None
            if self._active_key is not None:
                self.invalidate()
            if key in self._failed_keys:
                return None
            if key not in self._warmed_keys:
                self._warmed_keys.add(key)
                return None

        layers = list(model.layers[: model.config.num_hidden_layers])
        discovered = self._discover_units(layers)
        local_cap_ok = discovered is not None and not any(
            _unit_has_existing_grads(
                group,
                tuple(p for layer in u_layers for p in layer.parameters() if p.requires_grad),
            )
            for group, u_layers in discovered[0]
        )
        cap_pg = discovered[2] if discovered is not None else self._get_consensus_pg()
        if not self._check_rank_agreement(batch * seq_len, local_cap_ok, cap_pg, hidden_states.device):
            self._failed_keys.add(key)
            return None

        assert discovered is not None
        if self._capture(
            key,
            hidden_states,
            position_embeddings,
            causal_mask_mapping,
            position_ids,
            list(model.config.layer_types[: model.config.num_hidden_layers]),
            discovered,
            kwargs,
        ):
            return self._replay(hidden_states, position_embeddings)
        return None


def register_gemma4_cudagraph_runner() -> None:
    """Register the FSDP2 ZeRO-2 Gemma 4 CUDA graph runner factory with the model-layer hook."""
    register_gemma4_cudagraph_runner_factory(_Gemma4UnitGraphRunner)
