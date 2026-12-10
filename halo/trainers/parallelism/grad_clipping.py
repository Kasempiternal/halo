"""Gradient clipping: the ``clip_grad_norm_`` each parallel mode installs, the true global L2 norm they reduce across
EP/TP/FSDP/PP shards, and the primitives every clip path shares."""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor

from halo.distributed.expert_parallel.moe_layer.grad_sync import drain_all_ep_router_reduces
from halo.distributed.mesh import MeshDim, dp_group, mesh_dim_names, tp_group
from halo.env import env_flag
from halo.hardware import current_device
from halo.kernels.grad_norm import multi_tensor_l2_norm_sq
from halo.trainers.parallelism.ep_layers import require_ep_config


def _weakref_or_identity(obj):
    try:
        return weakref.ref(obj)
    except TypeError:
        return lambda: obj


def require_l2(norm_type, path: str) -> None:
    """Every distributed clip sums squared L2 shard norms across ranks, so any other norm would come back silently
    wrong."""
    if norm_type != 2:
        raise ValueError(
            f"{path} gradient clipping sums squared L2 norms across shards and supports norm_type=2 only, "
            f"got {norm_type}."
        )


def trainable_clip_params(parameters) -> list[nn.Parameter]:
    """``parameters`` may be a module or a one-shot iterable. Returns empty rather than short-circuit: the distributed
    clips issue collectives, so the caller answers with a zero norm."""
    if hasattr(parameters, "parameters"):
        parameters = parameters.parameters()
    return [p for p in parameters if p.requires_grad]


def is_clipping_enabled(max_norm) -> bool:
    """``max_grad_norm <= 0`` or unset disables clipping (HF's convention), where scaling by ``0 / norm`` would zero
    every gradient. transformers' infinite threshold at ``<= 0`` clips nothing either, so it skips the pass."""
    return bool(max_norm) and 0 < max_norm < math.inf


def local_grad_shards(params) -> list[torch.Tensor]:
    """``_foreach`` ops refuse DTensors and plain tensors together."""
    return [g.to_local() if isinstance(g, DTensor) else g for g in (p.grad for p in params) if g is not None]


def local_grad_norm_sq(shards: list[torch.Tensor], *, device) -> torch.Tensor:
    """This rank's summed squared L2 norms, 0-dim on ``device``, accumulated in fp32 rather than the shard's bf16. An
    empty list returns a zero, since every caller reduces the result across ranks."""
    return multi_tensor_l2_norm_sq(shards, device=device)


def _same_process_group_ranks(group_a, group_b) -> bool:
    """True when ``group_a`` and ``group_b`` span the exact same set of global ranks (so SUM all-reduces merge)."""
    if group_a is group_b:
        return True
    if not dist.is_initialized():
        return False
    try:
        ranks_a = dist.get_process_group_ranks(group_a) if group_a is not None else list(range(dist.get_world_size()))
        ranks_b = dist.get_process_group_ranks(group_b) if group_b is not None else list(range(dist.get_world_size()))
    except (RuntimeError, ValueError, TypeError):
        return False
    return sorted(ranks_a) == sorted(ranks_b)


def clip_coefficient(max_norm: float | torch.Tensor, total_norm: torch.Tensor) -> torch.Tensor:
    """``min(1, max_norm / total_norm)``, device-resident. ``nan_to_num`` before the clamp leaves gradients untouched
    on a NaN norm; the epsilon guards an all-zero step, as torch's own clip does."""
    return torch.nan_to_num(max_norm / (total_norm + 1e-6), nan=1.0).clamp(max=1.0)


def scale_shards_to_max_norm_(
    shards: list[torch.Tensor], max_norm: float | torch.Tensor, total_norm: torch.Tensor
) -> None:
    """Scale unconditionally, so no path pays a host sync to decide whether to clip; ``max_norm`` is taken as given for
    the same reason."""
    if shards:
        torch._foreach_mul_(shards, clip_coefficient(max_norm, total_norm))


def pp_clip_grad_norm(parameters, max_norm, norm_type=2) -> torch.Tensor:
    """For a stage whose every parameter is a DTensor, each sharded across exactly one stage's DP group, so the world
    sum of local squared norms is the global one."""
    require_l2(norm_type, "Pipeline-parallel")
    shards = local_grad_shards(trainable_clip_params(parameters))
    local = local_grad_norm_sq(shards, device=current_device())
    dist.all_reduce(local, op=dist.ReduceOp.SUM)
    total_norm = local.sqrt()
    if is_clipping_enabled(max_norm):
        scale_shards_to_max_norm_(shards, max_norm, total_norm)
    return total_norm


class GradientClippingMixin:
    def _install_ep_clip(self) -> None:
        """A model without EP layers here skipped EP patching and its experts would drift apart silently, so it raises
        at install, as does a missing EP config."""
        if not self._ep_layers():
            raise RuntimeError(
                "EP gradient clipping is being installed on a model with no EP-patched layers, so expert "
                "gradient synchronization will not work and experts on different ranks would silently "
                "diverge. Load the model with EP patching (via load_distributed_model), or drop "
                "expert_parallel_size for a dense model."
            )
        require_ep_config(self._ep_config)

        def sync(params: list) -> None:
            # Before the norm, so the clip runs on fully-synced grads and matches on every rank.
            replicated_sync = getattr(self, "_ep_replicated_sync", None)
            if replicated_sync is not None:
                replicated_sync.finish_step()
            elif env_flag("HALO_FIX_EP_COALESCER", True):
                drain_all_ep_router_reduces()
            self._run_deferred_grad_sweep()
            # EP+TP: TP-average replicated grads first, else norms / the shared expert drift across the TP axis.
            if self.parallelism_config.is_tp_mode:
                self._sync_tp_replicated_grads(self._non_expert_params(params))

        self.accelerator.clip_grad_norm_ = self._global_norm_clip("Expert-parallel", sync, defer_to_optimizer=True)

    def _install_tp_clip(self) -> None:
        """TP mixes DTensor params with plain replicated ones, which accelerate's ``torch._foreach_norm`` refuses
        together. Replicated grads are TP-averaged first, else the weights and the norm diverge across the TP group."""
        self.accelerator.clip_grad_norm_ = self._global_norm_clip(
            "Tensor-parallel", self._sync_tp_replicated_grads, defer_to_optimizer=False
        )

    def _install_qlora_clip(self) -> None:
        """Run the QLoRA DP average, a post-backward sweep, ahead of the norm, so every rank clips by the
        same coefficient instead of its own local one."""
        base_clip = self.accelerator.clip_grad_norm_

        def qlora_clip_grad_norm_(parameters, max_norm, norm_type=2):
            self._sync_qlora_grads()
            return base_clip(parameters, max_norm, norm_type)

        self.accelerator.clip_grad_norm_ = qlora_clip_grad_norm_

    def _global_norm_clip(self, path: str, sync: Callable[[list], None], *, defer_to_optimizer: bool):
        """A ``clip_grad_norm_`` that runs ``sync``, then clips to the global L2 norm; with ``defer_to_optimizer`` the
        coefficient goes to :meth:`_grad_scale_deferring_optimizer` instead of a pass over the grads."""

        def clip_grad_norm_(parameters, max_norm, norm_type=2) -> torch.Tensor:
            require_l2(norm_type, path)
            params = trainable_clip_params(parameters)
            # Structural, never grad-presence: the sync and the norm issue collectives.
            if not params:
                return torch.tensor(0.0, device=current_device())
            sync(params)
            global_norm = self._compute_global_grad_norm(params)
            # Device-resident: reading the norm back stalls the launch queue.
            if not is_clipping_enabled(max_norm):
                return global_norm
            deferred = self._grad_scale_deferring_optimizer(params) if defer_to_optimizer else None
            if deferred is not None:
                deferred.defer_grad_scale(clip_coefficient(float(max_norm), global_norm))
            else:
                scale_shards_to_max_norm_(local_grad_shards(params), float(max_norm), global_norm)
            return global_norm

        return clip_grad_norm_

    def _grad_scale_deferring_optimizer(self, params: list):
        """Only an optimizer exposing ``defer_grad_scale`` (AdamWBF16) whose parameters with gradients are exactly the
        clipped ones qualifies; any other set would leave a clipped parameter unclipped or scale one the clip did not
        select."""
        optimizer = getattr(self, "optimizer", None)
        optimizer = getattr(optimizer, "optimizer", optimizer)  # accelerate's AcceleratedOptimizer wrapper
        if optimizer is None or not hasattr(optimizer, "defer_grad_scale"):
            return None
        if env_flag("HALO_FAST_GRAD_NORM_CACHE", True):
            first_p = params[0] if params else None
            last_p = params[-1] if params else None
            total_opt_params = sum(len(group["params"]) for group in optimizer.param_groups)
            cache_key = (id(optimizer), len(params), len(optimizer.param_groups), total_opt_params)
            cached = getattr(self, "_grad_scale_opt_match_cache", None)
            if cached is not None and cached[0] == cache_key and cached[1]() is optimizer and cached[2] is first_p and cached[3] is last_p:
                if cached[4]:
                    return optimizer
            else:
                all_clipped = {id(p) for p in params}
                all_stepped = {id(p) for group in optimizer.param_groups for p in group["params"]}
                exact_structural = all_clipped == all_stepped
                self._grad_scale_opt_match_cache = (
                    cache_key,
                    _weakref_or_identity(optimizer),
                    first_p,
                    last_p,
                    exact_structural,
                )
                if exact_structural:
                    return optimizer
        clipped = {id(p) for p in params if p.grad is not None}
        stepped = {id(p) for group in optimizer.param_groups for p in group["params"] if p.grad is not None}
        return optimizer if clipped == stepped else None

    def _compute_global_grad_norm(self, params: list[nn.Parameter]) -> torch.Tensor:
        """COLLECTIVE. Each bucket reduces over the group that tiles its shards once. Every reduce is gated on config,
        never on which grads exist; under PP each is stage-scoped and the chain sum adds the disjoint stages."""
        device = current_device()
        norm_sq = {
            name: local_grad_norm_sq(shards, device=device)
            for name, shards in self._bucket_grad_shards(params).items()
        }
        # Account for a power-of-two expert gradient divisor deferred to AdamWBF16.step() this optimizer step.
        deferred_div = getattr(self, "_deferred_expert_divisor", None)
        state = getattr(self, "state", None)
        if deferred_div is not None and state is not None and deferred_div[0] is state and deferred_div[1] == state.global_step:
            inv_d = 1.0 / deferred_div[2]
            norm_sq["expert"] = norm_sq["expert"] * (inv_d * inv_d)

        total_norm_sq = norm_sq["other"]
        fsdp_group = None
        has_fsdp_full = False
        if self._device_mesh is not None:
            total_norm_sq = total_norm_sq + self._reduce_shard_norm_buckets(
                norm_sq["tp1d"], norm_sq["tp2d"], norm_sq["dp"]
            )
        elif self._fsdp_wrapped:
            has_fsdp_full = True
            top_model = self._top_level_model()
            expert_ids = self._get_sharded_expert_param_ids()
            cached_group = getattr(self, "_cached_fsdp_norm_group", None)
            if cached_group is not None and cached_group[0] is top_model and cached_group[1] is expert_ids:
                fsdp_group = cached_group[2]
            else:
                # Off the first non-expert DTensor *parameter*, which exists in identical order on every rank
                # (unlike the first non-None grad); without one, the stage group, never a cross-stage reduce.
                sharded = next(
                    (p for p in top_model.parameters() if id(p) not in expert_ids and isinstance(p, DTensor)),
                    None,
                )
                fsdp_group = self._pp_stage_group if sharded is None else self._fsdp_shard_group(sharded.device_mesh)
                self._cached_fsdp_norm_group = (top_model, expert_ids, fsdp_group)

        # The EP config holds the expert groups; a dense TP run has none and no expert bucket.
        ep_cfg = self._ep_config
        can_merge_fsdp_ep = (
            has_fsdp_full
            and ep_cfg is not None
            and not (ep_cfg.expert_tp_size > 1 and ep_cfg.expert_tp_group is not None)
            and ep_cfg.dispatch_ep_group is not None
        )
        if can_merge_fsdp_ep:
            cached_merge = getattr(self, "_cached_same_fsdp_ep_group", None)
            if cached_merge is not None and cached_merge[0] is fsdp_group and cached_merge[1] is ep_cfg.dispatch_ep_group:
                can_merge_fsdp_ep = cached_merge[2]
            else:
                can_merge_fsdp_ep = _same_process_group_ranks(fsdp_group, ep_cfg.dispatch_ep_group)
                self._cached_same_fsdp_ep_group = (fsdp_group, ep_cfg.dispatch_ep_group, can_merge_fsdp_ep)

        if can_merge_fsdp_ep:
            # FSDP shard group and EP dispatch group tile the same ranks: one SUM all-reduce instead of two.
            merged = norm_sq["fsdp_full"] + norm_sq["expert"]
            dist.all_reduce(merged, op=dist.ReduceOp.SUM, group=fsdp_group)
            total_norm_sq = total_norm_sq + merged
        else:
            if has_fsdp_full:
                dist.all_reduce(norm_sq["fsdp_full"], op=dist.ReduceOp.SUM, group=fsdp_group)
                total_norm_sq = total_norm_sq + norm_sq["fsdp_full"]
            if ep_cfg is not None:
                expert_norm_sq = norm_sq["expert"]
                if ep_cfg.expert_tp_size > 1 and ep_cfg.expert_tp_group is not None:
                    dist.all_reduce(expert_norm_sq, op=dist.ReduceOp.SUM, group=ep_cfg.expert_tp_group)
                if ep_cfg.dispatch_ep_group is not None:
                    dist.all_reduce(expert_norm_sq, op=dist.ReduceOp.SUM, group=ep_cfg.dispatch_ep_group)
                total_norm_sq = total_norm_sq + expert_norm_sq

        if self._pp_chain_group is not None:
            dist.all_reduce(total_norm_sq, op=dist.ReduceOp.SUM, group=self._pp_chain_group)
        return total_norm_sq.sqrt()

    def _bucket_grad_shards(self, params: list[nn.Parameter]) -> dict[str, list[torch.Tensor]]:
        """Every bucket is declared so an empty one still joins its reduce: ``expert`` (EP/ETP-distributed shards),
        ``fsdp_full`` (EP-only / EP+CP FSDP2, no device mesh), the TP buckets, ``other`` (replicated)."""
        bucket_names = ("expert", "fsdp_full", "tp1d", "tp2d", "dp", "other")
        if env_flag("HALO_FAST_GRAD_NORM_CACHE", True):
            top_model = self._top_level_model() if hasattr(self, "_top_level_model") else self
            fsdp_wrapped = bool(getattr(self, "_fsdp_wrapped", False))
            cache_key = (id(top_model), len(params), fsdp_wrapped)
            first_p = params[0] if params else None
            last_p = params[-1] if params else None
            cached = getattr(self, "_grad_norm_bucket_cache", None)
            if (
                cached is not None
                and cached[0] == cache_key
                and cached[1]() is top_model
                and cached[2] is first_p
                and cached[3] is last_p
            ):
                plan = cached[4]
            else:
                expert_ids = self._get_sharded_expert_param_ids()
                tp_sharded_plain_ids = self._tp_sharded_plain_param_ids()
                plan = {name: ([], []) for name in bucket_names}
                for param in params:
                    ref = param.grad if param.grad is not None else param
                    is_dtensor = isinstance(ref, DTensor)
                    tp_disjoint = id(param) in tp_sharded_plain_ids
                    if id(param) in expert_ids:
                        bucket = "expert"
                    elif is_dtensor and self._device_mesh is None:
                        bucket = "fsdp_full"
                    elif is_dtensor or tp_disjoint:
                        bucket = self._sharded_grad_bucket(ref, tp_disjoint)
                    else:
                        bucket = "other"
                    plan[bucket][1 if is_dtensor else 0].append(param)
                self._grad_norm_bucket_cache = (cache_key, _weakref_or_identity(top_model), first_p, last_p, plan)
            shards: dict[str, list[torch.Tensor]] = {}
            for name, (plain_params, dtensor_params) in plan.items():
                bucket_shards = [p.grad for p in plain_params if p.grad is not None]
                if dtensor_params:
                    bucket_shards.extend(p.grad._local_tensor for p in dtensor_params if p.grad is not None)
                shards[name] = bucket_shards
            return shards

        expert_ids = self._get_sharded_expert_param_ids()
        # Plain tensors the TP plan sharded by hand (GptOss sinks): disjoint slices, not replicas.
        tp_sharded_plain_ids = self._tp_sharded_plain_param_ids()
        shards = {name: [] for name in bucket_names}
        for param in params:
            grad = param.grad
            if grad is None:
                continue
            is_dtensor = isinstance(grad, DTensor)
            tp_disjoint = id(param) in tp_sharded_plain_ids
            if id(param) in expert_ids:
                bucket = "expert"
            elif is_dtensor and self._device_mesh is None:
                bucket = "fsdp_full"
            elif is_dtensor or tp_disjoint:
                bucket = self._sharded_grad_bucket(grad, tp_disjoint)
            else:
                bucket = "other"
            shards[bucket].append(grad._local_tensor if is_dtensor else grad)
        return shards

    @staticmethod
    def _sharded_grad_bucket(grad: torch.Tensor, tp_disjoint: bool) -> str:
        """``"tp1d"`` (1D ``tp`` mesh, or a plain TP-disjoint slice under pure TP), ``"tp2d"`` (2D ``(dp, tp)`` mesh,
        or a hand-sliced sink FSDP-sharded over ``dp``), ``"dp"`` (a 1D ``dp`` shard replicated across TP);
        ``tp_disjoint`` separates the last two."""
        dims = mesh_dim_names(getattr(grad, "device_mesh", None))
        if MeshDim.TP in dims:
            return "tp2d" if len(dims) > 1 else "tp1d"
        if tp_disjoint:
            return "tp2d" if dims else "tp1d"
        return "dp"

    def _reduce_shard_norm_buckets(
        self, tp1d_sq: torch.Tensor, tp2d_sq: torch.Tensor, dp_sq: torch.Tensor
    ) -> torch.Tensor:
        """COLLECTIVE. Each bucket summed over the ranks that tile it, and their total: ``tp1d`` over TP, ``dp`` over
        DP, ``tp2d`` over the ``(dp, tp)`` plane, which is the pipeline stage since other stages hold other layers."""
        if (group := tp_group(self._device_mesh)) is not None:
            dist.all_reduce(tp1d_sq, op=dist.ReduceOp.SUM, group=group)
        if (group := dp_group(self._device_mesh)) is not None:
            dist.all_reduce(tp2d_sq, op=dist.ReduceOp.SUM, group=self._pp_stage_group)
            dist.all_reduce(dp_sq, op=dist.ReduceOp.SUM, group=group)
        return tp1d_sq + tp2d_sq + dp_sq

    @staticmethod
    def _fsdp_shard_group(mesh) -> dist.ProcessGroup:
        """The DP group of a 1D full-shard mesh, the ``dp_shard`` sub-group of a 2D HSDP mesh. Any other shape raises
        rather than fall back to the world group, which under PP spans every stage."""
        if mesh.ndim == 1:
            return mesh.get_group()
        dim_names = mesh_dim_names(mesh)
        if MeshDim.DP_SHARD in dim_names:
            return mesh[MeshDim.DP_SHARD].get_group()
        raise RuntimeError(
            f"Cannot pick an FSDP shard group from a {mesh.ndim}D mesh with dims {dim_names}: "
            f"expected a 1D full-shard mesh or a 2D HSDP mesh carrying {MeshDim.DP_SHARD!r}."
        )

    def _has_mixed_mesh_grads(self, model) -> bool:
        """Always ``False``: HF would send mixed DTensor/plain gradients to its own per-mesh norm, bypassing the
        EP/TP/QLoRA clips that carry the global norm and the grad sweeps."""
        return False
