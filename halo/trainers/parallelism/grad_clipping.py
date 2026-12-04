"""Gradient clipping: the ``clip_grad_norm_`` each parallel mode installs, the true global L2 norm they reduce across
EP/TP/FSDP/PP shards, and the primitives every clip path shares."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import triton
import triton.language as tl
from torch.distributed.tensor import DTensor

from halo.distributed.mesh import MeshDim, dp_group, mesh_dim_names, tp_group
from halo.env import env_flag
from halo.hardware import current_device
from halo.trainers.parallelism.ep_layers import require_ep_config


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


_NORM_BLOCK_SIZE = 1024
_NORM_BLOCKS_PER_PROGRAM = 16
_NORM_MAX_TENSORS = 256
_NORM_HALVINGS = 8  # log2(256)
_NORM_MAX_STAGING_SLOTS = 16
_NORM_STAGING_POOL: dict[int, list[list[Any]]] = {}


@triton.jit(do_not_specialize=["num_tensors"])
def _multi_tensor_norm_sq_kernel(
    base_ptr,
    table_ptr,
    out_sq_ptr,
    num_tensors,
    BLOCK_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    HALVINGS: tl.constexpr,
):
    """Sum squared L2 norms of up to 256 contiguous CUDA bf16 shards into a scalar fp32 accumulator.
    Table rows (int64, stride ``num_tensors``): row 0 = first_program, row 1 = numel, row 2 = elem_offset."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(HALVINGS):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(table_ptr + probe) <= pid, probe, tensor)
    n_elements = tl.load(table_ptr + num_tensors + tensor)
    elem_off = tl.load(table_ptr + 2 * num_tensors + tensor)
    data_ptr = base_ptr + elem_off
    first_block = (pid - tl.load(table_ptr + tensor)) * BLOCKS_PER_PROGRAM
    end_block = tl.minimum(first_block + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for block in range(first_block, end_block):
        offs = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(data_ptr + offs, mask=offs < n_elements, other=0.0).to(tl.float32)
        acc += x * x
    tl.atomic_add(out_sq_ptr, tl.sum(acc, axis=0))


def _acquire_norm_staging_slot(device: torch.device) -> list[Any]:
    dev_idx = 0 if device.index is None else device.index
    pool = _NORM_STAGING_POOL.setdefault(dev_idx, [])
    for idx, slot in enumerate(pool):
        if slot[0] is None or slot[0].query():
            pool.append(pool.pop(idx))
            return slot
    if len(pool) < _NORM_MAX_STAGING_SLOTS:
        slot = [None, torch.empty(3 * _NORM_MAX_TENSORS, dtype=torch.int64, pin_memory=True)]
        pool.append(slot)
        return slot
    oldest = pool.pop(0)
    oldest[0].synchronize()
    pool.append(oldest)
    return oldest


def _triton_bf16_norm_sq(shards: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    out_sq = torch.zeros((), device=device, dtype=torch.float32)
    per_program = _NORM_BLOCK_SIZE * _NORM_BLOCKS_PER_PROGRAM
    stream = torch.cuda.current_stream(device)
    for start in range(0, len(shards), _NORM_MAX_TENSORS):
        batch = shards[start : start + _NORM_MAX_TENSORS]
        n = len(batch)
        base = batch[0]
        base_ptr = base.data_ptr()
        elem_size = base.element_size()
        slot = _acquire_norm_staging_slot(device)
        host_tbl = slot[1][: 3 * n].view(3, n)
        tbl_np = np.asarray(host_tbl)
        num_programs = 0
        for idx, s in enumerate(batch):
            ne = s.numel()
            tbl_np[0, idx] = num_programs
            tbl_np[1, idx] = ne
            tbl_np[2, idx] = (s.data_ptr() - base_ptr) // elem_size
            num_programs += (ne + per_program - 1) // per_program
        dev_tbl = host_tbl.to(device, non_blocking=True)
        _multi_tensor_norm_sq_kernel[(num_programs,)](
            base,
            dev_tbl,
            out_sq,
            n,
            BLOCK_SIZE=_NORM_BLOCK_SIZE,
            BLOCKS_PER_PROGRAM=_NORM_BLOCKS_PER_PROGRAM,
            TABLE_SIZE=_NORM_MAX_TENSORS,
            HALVINGS=_NORM_HALVINGS,
            num_warps=4,
        )
        ev = slot[0]
        if ev is None:
            ev = torch.cuda.Event()
            slot[0] = ev
        ev.record(stream)
    return out_sq


def local_grad_norm_sq(shards: list[torch.Tensor], *, device) -> torch.Tensor:
    """This rank's summed squared L2 norms, 0-dim on ``device``, accumulated in fp32 rather than the shard's bf16. An
    empty list returns a zero, since every caller reduces the result across ranks."""
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)
    if (
        isinstance(device, torch.device)
        and device.type == "cuda"
        and torch.cuda.is_available()
        and not torch.are_deterministic_algorithms_enabled()
        and env_flag("HALO_TRITON_GRAD_NORM", True)
    ):
        bf16_fast: list[torch.Tensor] = []
        rest: list[torch.Tensor] = []
        for s in shards:
            if s.is_cuda and s.device == device and s.dtype == torch.bfloat16 and s.is_contiguous() and s.numel() > 0:
                bf16_fast.append(s)
            elif s.numel() > 0:
                rest.append(s)
        if bf16_fast:
            total = _triton_bf16_norm_sq(bf16_fast, device)
            if rest:
                norms = torch._foreach_norm(rest, dtype=torch.float32)
                total = total + torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device)
            return total
    norms = torch._foreach_norm(shards, dtype=torch.float32)
    return torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device)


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
        cache = getattr(self, "_defer_opt_param_cache", None)
        if cache is not None and cache[0] is optimizer and len(cache[1]) == len(params):
            cached_params, stepped_only = cache[1], cache[2]
            if all(a is b for a, b in zip(cached_params, params, strict=True)) and not any(
                p.grad is not None for p in stepped_only
            ):
                return optimizer
        stepped_list = [p for group in optimizer.param_groups for p in group["params"]]
        if len(stepped_list) == len(params) and all(a is b for a, b in zip(stepped_list, params, strict=True)):
            self._defer_opt_param_cache = (optimizer, tuple(params), ())
            return optimizer
        clipped_ids = {id(p) for p in params}
        stepped_ids = {id(p) for p in stepped_list}
        if (
            stepped_ids.issuperset(clipped_ids)
            and len(stepped_ids) == len(stepped_list)
            and len(clipped_ids) == len(params)
        ):
            stepped_only = tuple(p for p in stepped_list if id(p) not in clipped_ids)
            if len(params) == len(stepped_list) - len(stepped_only):
                self._defer_opt_param_cache = (optimizer, tuple(params), stepped_only)
                if not any(p.grad is not None for p in stepped_only):
                    return optimizer
                return None
        clipped = {id(p) for p in params if p.grad is not None}
        stepped = {id(p) for p in stepped_list if p.grad is not None}
        return optimizer if clipped == stepped else None

    def _compute_global_grad_norm(self, params: list[nn.Parameter]) -> torch.Tensor:
        """COLLECTIVE. Each bucket reduces over the group that tiles its shards once. Every reduce is gated on config,
        never on which grads exist; under PP each is stage-scoped and the chain sum adds the disjoint stages."""
        device = current_device()
        norm_sq = {
            name: local_grad_norm_sq(shards, device=device)
            for name, shards in self._bucket_grad_shards(params).items()
        }
        total_norm_sq = norm_sq["other"]
        ep_cfg = self._ep_config
        ep_reduced = False
        if self._device_mesh is not None:
            total_norm_sq = total_norm_sq + self._reduce_shard_norm_buckets(
                norm_sq["tp1d"], norm_sq["tp2d"], norm_sq["dp"]
            )
        elif self._fsdp_wrapped:
            # Off the first non-expert DTensor *parameter*, which exists in identical order on every rank
            # (unlike the first non-None grad); without one, the stage group, never a cross-stage reduce.
            top = self._top_level_model()
            expert_ids = self._get_sharded_expert_param_ids()
            cached = getattr(self, "_fsdp_shard_group_cache", None)
            if cached is not None and cached[0] is top and cached[1] is expert_ids:
                group = cached[2]
            else:
                sharded = next(
                    (p for p in top.parameters() if id(p) not in expert_ids and isinstance(p, DTensor)),
                    None,
                )
                group = self._pp_stage_group if sharded is None else self._fsdp_shard_group(sharded.device_mesh)
                self._fsdp_shard_group_cache = (top, expert_ids, group)
            if (
                ep_cfg is not None
                and ep_cfg.expert_tp_size <= 1
                and ep_cfg.dispatch_ep_group is not None
                and ep_cfg.dispatch_ep_group == group
            ):
                pair = torch.stack((norm_sq["fsdp_full"], norm_sq["expert"]))
                dist.all_reduce(pair, op=dist.ReduceOp.SUM, group=group)
                total_norm_sq = total_norm_sq + pair.sum()
                ep_reduced = True
            else:
                dist.all_reduce(norm_sq["fsdp_full"], op=dist.ReduceOp.SUM, group=group)
                total_norm_sq = total_norm_sq + norm_sq["fsdp_full"]

        # The EP config holds the expert groups; a dense TP run has none and no expert bucket.
        if ep_cfg is not None and not ep_reduced:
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
        expert_ids = self._get_sharded_expert_param_ids()
        # Plain tensors the TP plan sharded by hand (GptOss sinks): disjoint slices, not replicas.
        tp_sharded_plain_ids = self._tp_sharded_plain_param_ids()
        entry = getattr(self, "_grad_bucket_cache_entry", None)
        if (
            entry is not None
            and entry[0] is expert_ids
            and entry[1] is tp_sharded_plain_ids
            and entry[2] is self._device_mesh
        ):
            bucket_cache = entry[3]
        else:
            bucket_cache = {}
            self._grad_bucket_cache_entry = (expert_ids, tp_sharded_plain_ids, self._device_mesh, bucket_cache)
        shards: dict[str, list[torch.Tensor]] = {
            name: [] for name in ("expert", "fsdp_full", "tp1d", "tp2d", "dp", "other")
        }
        no_mesh = self._device_mesh is None
        for param in params:
            grad = param.grad
            if grad is None:
                continue
            pid = id(param)
            is_dtensor = isinstance(grad, DTensor)
            bucket = bucket_cache.get(pid)
            if bucket is None:
                tp_disjoint = pid in tp_sharded_plain_ids
                if pid in expert_ids:
                    bucket = "expert"
                elif is_dtensor and no_mesh:
                    bucket = "fsdp_full"
                elif is_dtensor or tp_disjoint:
                    bucket = self._sharded_grad_bucket(grad, tp_disjoint)
                else:
                    bucket = "other"
                bucket_cache[pid] = bucket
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
