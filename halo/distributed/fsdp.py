"""FSDP2 (``fully_shard``) data-parallel gradient sync for every torchrun mode, plus sharding-state helpers. A
multi-layer unit's hooks and :func:`complete_fsdp2_post_backward` drive FSDP2 internals of the installed torch."""

import functools
import logging
from collections.abc import Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
    AllGatherResult,
    _div_if_needed,
    _get_gradient_divide_factors,
    foreach_reduce_scatter_copy_in,
)
from torch.distributed.fsdp._fully_shard._fsdp_common import (
    DDPMeshInfo,
    FSDPMeshInfo,
    TrainingState,
    _cast_fp_tensor,
    _get_dim0_padded_size,
    _to_dtype_if_needed,
    compiled_autograd_enabled,
    is_bw,
)
from torch.distributed.fsdp._fully_shard._fsdp_param import ShardedState
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup, ReduceScatterState
from torch.distributed.fsdp._fully_shard._fsdp_state import disable_if_config_true
from torch.distributed.tensor import DTensor
from torch.distributed.utils import _apply_to_tensors
from transformers.modeling_utils import PreTrainedModel

from halo.distributed.mesh import MeshDim, build_dp_mesh, mesh_dim_names
from halo.env import env_flag, env_non_negative_int, env_str
from halo.kernels.grad_norm import (
    AlignedCopyPlan,
    build_aligned_copy_plan,
    clear_precomputed_l2_norm_sq,
    launch_aligned_copy_plan,
    precompute_missing_l2_norm_sq,
)
from halo.kernels.tied_embed_grad import (
    TiedEmbedWeightKey,
    clear_tied_embed_grad_slots,
    pop_tied_embed_weight_slot,
    register_sharded_tied_embed_hooks,
    register_tied_embed_weight_slot,
    sharded_embed_gather_kernel,
    sharded_embed_merge_kernel,
    sparse_embed_add_sorted,
    tied_embed_weight_key,
)
from halo.models.families.gemma4_cudagraph import invalidate_gemma4_cudagraphs

try:
    import torch.distributed._symmetric_memory as _symm_mem
except Exception:
    _symm_mem = None
from halo.models.introspection.loops import module_calls
from halo.models.introspection.modality import config_declares_multimodality
from halo.models.introspection.module_tree import (
    DECODER_LAYER_LIST_ATTRS,
    backbone_with_layers,
    decoder_layers,
    input_embedding_backbone,
    media_module_names,
)
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR, fp32_pinned_names
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.mtp.head import find_mtp_head
from halo.runtime.collectives import nccl_safe_broadcast
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Decoder layers per FSDP2 shard group under ZeRO-2; a group all-gathers and reduce-scatters once for all of them.
# ZeRO-2 keeps every layer gathered from forward to backward anyway; under ZeRO-3 FSDP2 holds the running group and its
# prefetch, so units would multiply the gathered window ZeRO-3 exists to bound.
LAYERS_PER_UNIT = 2
_MAX_ZERO2_UNIT_LAYERS = 10
_DEFAULT_ZERO2_UNIT_MB = 512


class IdentityParamSet:
    """id()-based membership: FSDP2's ``param not in ignored_params`` falls back to tensor ``__eq__``
    on a hash collision, which raises across shapes (EP's fused 3D experts vs 2D weights)."""

    def __init__(self, params=()):
        self._ids = {id(p) for p in params}

    def __contains__(self, item):
        return id(item) in self._ids

    def __bool__(self):
        return bool(self._ids)


def mixed_precision_policy(
    compute_dtype: torch.dtype, *, fp32_reduce: bool, cast_forward_inputs: bool
) -> MixedPrecisionPolicy:
    """FSDP2 policy computing in ``compute_dtype``, reducing in fp32 under ``fp32_reduce`` (a bf16 sum loses ~10^4x
    precision). ``fully_shard`` requires a non-None policy, so an fp32 run gets a no-op all-fp32 one."""
    return MixedPrecisionPolicy(
        param_dtype=compute_dtype,
        reduce_dtype=torch.float32 if fp32_reduce else compute_dtype,
        cast_forward_inputs=cast_forward_inputs,
    )


def _should_cast_forward_inputs(model: nn.Module) -> bool:
    """False when a layer class declares :data:`FP32_INTERLAYER_RESIDUAL_ATTR`: an fp32 tensor crosses its boundary,
    which one process keeps fp32. A bf16 cast would round it at every boundary, and under non-reentrant GC would save
    bf16 where the recompute keeps fp32, which torch rejects."""
    return not any(getattr(type(module), FP32_INTERLAYER_RESIDUAL_ATTR, False) for module in model.modules())


def _reject_unreachable_decoder_layers(model: nn.Module) -> None:
    """Raise when a generative decoder exposes no decoder-layer list, since the whole model would be one shard group,
    all-gathered for the entire forward. Layer-less shapes this wrap serves (a SentenceTransformer, a classification
    backbone, a PP stage) do not generate."""
    inner = base_transformers_model(model)
    if not (isinstance(inner, PreTrainedModel) and inner.can_generate()):
        return
    raise RuntimeError(
        f"FSDP2 found no decoder-layer list on {type(inner).__name__}: none of "
        f"{DECODER_LAYER_LIST_ATTRS} is reachable from it, so the whole model would be wrapped as one "
        f"shard group and all-gathered for the entire forward instead of per layer. Add this family's "
        f"spelling to DECODER_LAYER_LIST_ATTRS, which every layer-list consumer reads."
    )


def _warn_fp32_pins_cast_by_policy(model: nn.Module, mp_policy: MixedPrecisionPolicy) -> None:
    """Warn when the policy will compute fp32-pinned params in low precision: ``MixedPrecisionPolicy`` casts a whole
    group with no per-parameter dtype, where a single-GPU run keeps fp32."""
    if mp_policy.param_dtype in (None, torch.float32):
        return
    pinned = fp32_pinned_names(model)
    cast_params = [name for name, p in model.named_parameters() if p.dtype == torch.float32 and name in pinned]
    if not cast_params or not is_global_main_process():
        return
    pinned_modules = sorted({name.rsplit(".", 1)[0] for name in cast_params})
    logger.warning(
        f"  FSDP2 mixed precision (param_dtype={mp_policy.param_dtype}) will cast "
        f"{len(cast_params)} fp32-pinned parameter(s) — transformers "
        f"_keep_in_fp32_modules(_strict) on {type(model).__name__} — to {mp_policy.param_dtype} "
        f"for forward/backward compute (storage and optimizer state stay fp32; a single-GPU run "
        f"computes these in fp32). Affected modules: {pinned_modules[:20]}"
        f"{' …' if len(pinned_modules) > 20 else ''}"
    )


def _tied_parameters(model: nn.Module) -> "IdentityParamSet":
    """Parameters reachable under more than one name (``tie_word_embeddings``): ``fully_shard``
    rebinds a shared parameter only within one call, so a tie straddling two calls splits in two."""
    seen: set[int] = set()
    tied = []
    for _name, param in model.named_parameters(remove_duplicate=False):
        if id(param) in seen:
            tied.append(param)
        seen.add(id(param))
    return IdentityParamSet(tied)


def _uniform_dtype_split(layer: nn.Module, left_out: "IdentityParamSet") -> list[nn.Module]:
    """Submodules of ``layer`` needing their own ``fully_shard`` group, innermost first, so every group's trainable
    params share one dtype (FSDP2 asserts it; an ``fp32_router`` breaks it). The layer keeps the dtype needing fewest
    extra groups; ``left_out`` holds params no group takes. Raises where one module directly owns two dtypes."""

    def trainable(module: nn.Module, *, recurse: bool) -> list[nn.Parameter]:
        return [p for p in module.parameters(recurse=recurse) if p.requires_grad and p not in left_out]

    def own_dtype(module: nn.Module) -> torch.dtype | None:
        dtypes = {p.dtype for p in trainable(module, recurse=False)}
        if len(dtypes) > 1:
            raise RuntimeError(
                f"FSDP2 needs one dtype per shard group, but {type(module).__name__} (in "
                f"{type(layer).__name__}) directly owns trainable parameters of dtypes "
                f"{sorted(map(str, dtypes))}, which no split into submodule groups can separate. Store "
                f"that module's trainable parameters in one dtype."
            )
        return next(iter(dtypes), None)

    def smallest_holder(module: nn.Module) -> nn.Module:
        while not trainable(module, recurse=False):
            holders = [child for child in module.children() if trainable(child, recurse=True)]
            if len(holders) != 1:
                break
            module = holders[0]
        return module

    def split_below(module: nn.Module, group_dtype: torch.dtype) -> list[nn.Module]:
        split = []
        for child in module.children():
            dtypes = {p.dtype for p in trainable(child, recurse=True)}
            if dtypes <= {group_dtype}:
                continue
            if len(dtypes) == 1:
                split.append(smallest_holder(child))
                continue
            own = own_dtype(child)
            if own is not None and own != group_dtype:
                split += [*split_below(child, own), child]
            else:
                split += split_below(child, group_dtype)
        return split

    dtypes = {p.dtype for p in trainable(layer, recurse=True)}
    if len(dtypes) < 2:
        return []
    own = own_dtype(layer)
    candidates = [own] if own is not None else sorted(dtypes, key=str)
    return min((split_below(layer, dtype) for dtype in candidates), key=len)


def _unshard_with_layer(layer: nn.Module, split: list[nn.Module]) -> None:
    """Unshard the ``split`` groups whenever ``layer`` runs forward, since a family can read a submodule's parameters
    without calling it (``F.linear(x, self.gate.weight)``), skipping its own pre-hook. The root post-backward callback
    still reduces their gradients."""

    def _pre_forward(_module: nn.Module, _args: tuple) -> None:
        for module in split:
            module.unshard()

    layer.register_forward_pre_hook(_pre_forward)


def _layer_units(
    layers: Sequence[nn.Module],
    splits: list[list[nn.Module]],
    left_out: list["IdentityParamSet"],
    layers_per_unit: int,
    calls: Sequence[int] | None = None,
) -> list[list[int]]:
    """Indices of consecutive decoder layers, up to ``layers_per_unit`` per unit. A layer whose trainable dtype
    (outside ``splits`` and ``left_out``) differs from its unit's opens the next, since FSDP2 asserts one per group, and
    so does a layer called a different number of times per forward (``calls``, a looped model's loop bound): the unit's
    hooks gather at its first layer and reduce after its last, which a layer called alone between them would skip."""
    units: list[list[int]] = []
    unit_dtypes: set[torch.dtype] = set()
    for index, layer in enumerate(layers):
        in_split = IdentityParamSet(p for module in splits[index] for p in module.parameters())
        dtypes = {
            p.dtype for p in layer.parameters() if p.requires_grad and p not in left_out[index] and p not in in_split
        }
        same_calls = calls is None or not units or calls[units[-1][0]] == calls[index]
        if units and len(units[-1]) < layers_per_unit and len(unit_dtypes | dtypes) <= 1 and same_calls:
            units[-1].append(index)
            unit_dtypes |= dtypes
        else:
            units.append([index])
            unit_dtypes = dtypes
    return units


def _effective_zero2_layers_per_unit(
    trunk: Sequence[nn.Module],
    splits: list[list[nn.Module]],
    left_out: list["IdentityParamSet"],
    has_ignored: bool,
) -> int:
    """Expand ZeRO-2 unit size up to ``HALO_FSDP_UNIT_MB`` on EP-sharded MoE models whose non-expert layers are small."""
    unit_mb = env_non_negative_int("HALO_FSDP_UNIT_MB", _DEFAULT_ZERO2_UNIT_MB)
    if not (has_ignored and unit_mb > 0 and len(trunk) >= 6):
        return LAYERS_PER_UNIT
    sample_bytes = 0
    for idx, layer in enumerate(trunk):
        in_split = IdentityParamSet(p for module in splits[idx] for p in module.parameters())
        layer_bytes = sum(
            p.numel() * p.element_size()
            for p in layer.parameters()
            if p.requires_grad and p not in left_out[idx] and p not in in_split
        )
        if layer_bytes > 0:
            sample_bytes = layer_bytes
            break
    if sample_bytes <= 0:
        return LAYERS_PER_UNIT
    budget_bytes = unit_mb * 1024 * 1024
    return max(LAYERS_PER_UNIT, min(_MAX_ZERO2_UNIT_LAYERS, budget_bytes // sample_bytes))


def layers_per_shard_group(reshard_after_forward: bool) -> int:
    return 1 if reshard_after_forward else LAYERS_PER_UNIT


def _install_unit_hooks(unit: list[nn.Module]) -> None:
    """Replace torch's forward hooks on a multi-layer ``fully_shard`` group so its layers train as in groups of their
    own, per-layer GC included. The first layer's pre-forward and the last's post-forward bracket the forward, and each
    later layer casts its inputs as its own group would. transformers checkpoints a layer's ``forward``, inside these
    hooks; a decoder loop checkpointing the layer's ``__call__`` (Bailing/Ling remote code) runs them in the recompute.
    There torch would start the group at whichever module runs first, in a reentrant recompute its last layer, whose
    post-backward would reduce and reshard the group before the layers below ran backward. So the first layer's
    recompute registers the backward hooks a reentrant forward under ``no_grad`` could not, and each later layer
    re-gathers what a reshard after forward freed."""
    state = unit[0]._get_fsdp_state()
    group = state._fsdp_param_group
    if group is None:
        return
    # One handle covers torch's pre- and post-forward hooks on every module of the group.
    state._pre_forward_hook_handle.remove()
    first, last = unit[0], unit[-1]
    policy = state._mp_policy
    cast = (
        functools.partial(_cast_fp_tensor, policy.param_dtype)
        if policy.cast_forward_inputs and policy.param_dtype
        else None
    )

    @disable_if_config_true
    def first_pre_forward(module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        args, kwargs = state._pre_forward(module, args, kwargs)
        if is_bw() and group._training_state == TrainingState.PRE_BACKWARD:
            # PRE_BACKWARD here means a reentrant checkpoint around this layer alone, whose forward registered nothing.
            # A non-reentrant recompute builds a graph that never runs backward, so the hook is inert there.
            args, kwargs = group._register_post_backward_hook(args, kwargs)
        return args, kwargs

    @disable_if_config_true
    def first_post_forward(module: nn.Module, args: tuple, output):
        return state._post_forward(module, args, output) if is_bw() else output

    @disable_if_config_true
    def later_pre_forward(module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        # FSDP2's pre-forward casts unless the group is in PRE_BACKWARD, as in a non-reentrant recompute.
        if cast is not None and state._training_state != TrainingState.PRE_BACKWARD:
            args, kwargs = _apply_to_tensors(cast, args), _apply_to_tensors(cast, kwargs)
        if is_bw() and not group.is_unsharded:
            group.unshard()
            group.wait_for_unshard()
        return args, kwargs

    @disable_if_config_true
    def last_post_forward(module: nn.Module, args: tuple, output):
        return output if is_bw() else state._post_forward(module, args, output)

    first.register_forward_pre_hook(first_pre_forward, prepend=True, with_kwargs=True)
    first.register_forward_hook(first_post_forward)
    for layer in unit[1:]:
        layer.register_forward_pre_hook(later_pre_forward, prepend=True, with_kwargs=True)
    last.register_forward_hook(last_post_forward)


_TEXT_ONLY_INPUT_KEYS = frozenset(
    {
        "input_ids",
        "attention_mask",
        "labels",
        "shift_labels",
        "position_ids",
        "token_type_ids",
        "cu_seq_lens_q",
        "cu_seq_lens_k",
        "max_length_q",
        "max_length_k",
        "num_items_in_batch",
    }
)
_modality_state: dict[str, object] | None = None
_modality_buffers: dict[int, list] = {}


def begin_fsdp2_step_modality_check(inputs, *, is_fsdp: bool, is_last_in_window: bool) -> None:
    """Async overlap a 32-byte global check for non-text inputs and rank-uniform ``input_ids`` token count."""
    global _modality_state
    if not is_fsdp or not dist.is_initialized() or not env_flag("HALO_FSDP_SKIP_TEXT_GRAD_AGREE", True):
        _modality_state = None
        return
    prev_mm = bool(_modality_state and _modality_state.get("window_has_mm", False))
    local_text_only = isinstance(inputs, dict) and all(
        key in _TEXT_ONLY_INPUT_KEYS or value is None for key, value in inputs.items()
    )
    local_has_mm = 0 if local_text_only else 1
    if dist.get_backend() == "nccl" and torch.cuda.is_available():
        in_ids = inputs.get("input_ids") if isinstance(inputs, dict) else None
        in_embeds = inputs.get("inputs_embeds") if isinstance(inputs, dict) else None
        world_sz = dist.get_world_size()
        rank_i = dist.get_rank()
        if (
            world_sz == 2
            and local_text_only
            and in_embeds is None
            and isinstance(in_ids, torch.Tensor)
            and in_ids.is_cuda
            and in_ids.numel() > 0
        ):
            n_embed = int(in_ids.numel())
            embed_not_ok = 0
        else:
            n_embed = 0
            embed_not_ok = 1
        dev_idx = torch.cuda.current_device()
        bufs = _modality_buffers.get(dev_idx)
        if bufs is None:
            dev = torch.device("cuda", dev_idx)
            d2h_stream = torch.cuda.Stream(device=dev, priority=-1)
            with torch.cuda.stream(d2h_stream):
                dev_buf = torch.zeros(4, dtype=torch.int64, device=dev)
            bufs = [
                dev_buf,
                torch.zeros(4, dtype=torch.int64, pin_memory=True),
                torch.zeros(4, dtype=torch.int64, pin_memory=True),
                d2h_stream,
                torch.cuda.Event(),
                False,
            ]
            _modality_buffers[dev_idx] = bufs
        dev_buf, src_pin, host_pin, d2h_stream, d2h_ev, pending_d2h = bufs
        if pending_d2h:
            d2h_ev.synchronize()
            bufs[5] = False
        src_pin[0] = local_has_mm
        src_pin[1] = n_embed if rank_i == 0 else 0
        src_pin[2] = n_embed if rank_i == 1 else 0
        src_pin[3] = embed_not_ok
        with torch.cuda.stream(d2h_stream):
            dev_buf.copy_(src_pin, non_blocking=True)
            dist.all_reduce(dev_buf, op=dist.ReduceOp.MAX)
            host_pin.copy_(dev_buf, non_blocking=True)
            d2h_ev.record(d2h_stream)
        bufs[5] = True
        _modality_state = {
            "d2h_ev": d2h_ev,
            "host_pin": host_pin,
            "resolved": None,
            "resolved_embed_lens": None,
            "window_has_mm": prev_mm,
            "is_last_in_window": is_last_in_window,
            "bufs": bufs,
            "packed4": True,
        }
        return
    cpu_buf = torch.tensor([local_has_mm], dtype=torch.uint8)
    dist.all_reduce(cpu_buf, op=dist.ReduceOp.MAX)
    _modality_state = {
        "d2h_ev": None,
        "host_pin": cpu_buf,
        "resolved": int(cpu_buf[0].item()),
        "resolved_embed_lens": None,
        "window_has_mm": prev_mm,
        "is_last_in_window": is_last_in_window,
        "packed4": False,
    }


def _sync_modality_state(state: dict[str, object]) -> None:
    if state["resolved"] is not None:
        return
    d2h_ev = state["d2h_ev"]
    if d2h_ev is not None:
        d2h_ev.synchronize()
        if state.get("bufs") is not None:
            state["bufs"][5] = False
    host_pin = state["host_pin"]
    if state.get("packed4"):
        vals = host_pin.tolist()
        has_mm = int(vals[0])
        n0, n1, not_ok = int(vals[1]), int(vals[2]), int(vals[3])
        state["resolved"] = has_mm
        state["resolved_embed_lens"] = (n0, n1) if (has_mm == 0 and not_ok == 0 and n0 > 0 and n1 > 0) else None
    else:
        state["resolved"] = int(host_pin[0].item())
        state["resolved_embed_lens"] = None


def end_fsdp2_step_modality_check() -> None:
    """Resolve and advance/reset window modality state at end of ``training_step``."""
    global _modality_state
    state = _modality_state
    if state is None:
        return
    if state["is_last_in_window"]:
        _modality_state = None
        return
    _sync_modality_state(state)
    if state["resolved"]:
        state["window_has_mm"] = True


def _resolved_step_text_only() -> bool:
    state = _modality_state
    if state is None:
        return False
    if state["window_has_mm"]:
        return False
    _sync_modality_state(state)
    if state["resolved"]:
        state["window_has_mm"] = True
        return False
    return True


def _resolved_step_sharded_embed_lens() -> tuple[int, int] | None:
    """Return agreed ``(n0, n1)`` token counts across world_size=2 ranks on a text-only embedding step."""
    state = _modality_state
    if state is None or state["window_has_mm"]:
        return None
    _sync_modality_state(state)
    if state["resolved"]:
        state["window_has_mm"] = True
        return None
    return state.get("resolved_embed_lens")


def _agree_unsharded_grad_presence(group: FSDPParamGroup) -> None:
    """COLLECTIVE over the group's reduce: a rank whose batch holds no image reaches no tower parameter, so its
    reduce-scatter would take a smaller list than its peers' and fault or hang. Zero-filled where another rank holds a
    gradient; what no rank reached keeps ``grad is None``, so a text-only run never writes its tower."""
    num_params = len(group.fsdp_params)
    cached_trainable = getattr(group, "_halo_trainable_fsdp_params", None)
    if cached_trainable is not None and cached_trainable[0] == num_params:
        trainable = cached_trainable[1]
    else:
        trainable = [fsdp_param for fsdp_param in group.fsdp_params if fsdp_param.sharded_param.requires_grad]
        group._halo_trainable_fsdp_params = (num_params, trainable)
    if not trainable:
        return
    text_only_step = _resolved_step_text_only()
    if text_only_step and getattr(group, "_halo_text_only_verified", None) == len(trainable):
        return
    local = []
    for fsdp_param in trainable:
        unsharded = getattr(fsdp_param, "_unsharded_param", None)
        local.append(
            unsharded is not None and (unsharded.grad is not None or fsdp_param.unsharded_accumulated_grad is not None)
        )
    n_trainable = len(local)
    flags = torch.tensor(local + [not x for x in local], dtype=torch.uint8, device=group.device)
    # MAX along the shard dim, then along the replicate dim, is the MAX over every rank of an HSDP mesh.
    if isinstance(group.mesh_info, FSDPMeshInfo):
        dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=group._reduce_scatter_process_group)
    if isinstance(group.mesh_info, DDPMeshInfo):
        dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=group._all_reduce_process_group)
    flags_list = flags.tolist()
    anywhere_list = flags_list[:n_trainable]
    missing_anywhere_list = flags_list[n_trainable:]
    mismatch_anywhere = any(
        anywhere and missing_anywhere
        for anywhere, missing_anywhere in zip(anywhere_list, missing_anywhere_list, strict=True)
    )
    for fsdp_param, here, anywhere in zip(trainable, local, anywhere_list, strict=True):
        if anywhere and not here:
            fsdp_param.unsharded_param.grad = torch.zeros_like(fsdp_param.unsharded_param)
    # The reduce takes one dtype, and an earlier microstep moved its parameters' gradients to the reduce dtype.
    if any(fsdp_param.unsharded_accumulated_grad is not None for fsdp_param in trainable):
        for fsdp_param in trainable:
            fsdp_param.accumulate_unsharded_grad_if_needed()
            fsdp_param.to_accumulated_grad_if_needed()
    if text_only_step and not mismatch_anywhere:
        group._halo_text_only_verified = n_trainable


def _agree_grad_presence_before_reducing(module: nn.Module) -> None:
    """On a composite's embedding and root groups, the ones holding what only an image row reaches."""
    group = module._get_fsdp_state()._fsdp_param_group if isinstance(module, FSDPModule) else None
    if group is None:
        return
    post_backward = group.post_backward

    def agreeing_post_backward(*unused) -> None:
        # Both flags are rank-uniform, so every rank enters together: a backward leaves a group resharded or, held
        # gathered, still gathered everywhere, and an accumulating one reduces nothing yet.
        if group.reduce_grads and group.is_unsharded and not getattr(group, "_halo_early_rs_done", False):
            _agree_unsharded_grad_presence(group)
        post_backward(*unused)

    group.post_backward = agreeing_post_backward


def apply_fsdp2_per_layer(
    model: nn.Module,
    dp_mesh: DeviceMesh,
    mp_policy: MixedPrecisionPolicy,
    reshard_after_forward: bool,
    ignored_params: "IdentityParamSet",
    *,
    layers_per_unit: int | None = None,
) -> int:
    """Apply FSDP2 per unit of consecutive decoder layers, then to the backbone and the root; returns the group count.
    A layer mixing trainable dtypes first gets nested groups. An MTP head is a unit of its own on either placement: it
    runs past every trunk layer from the backbone's forward hook, and in a shared group a reshard frees the weights its
    backward reads before the gradient reaches the hidden state that would re-gather them."""
    _warn_fp32_pins_cast_by_policy(model, mp_policy)
    underlying_model = backbone_with_layers(model) or model

    # Shard the module whose forward consumes ``embed_tokens``: a group on a nested backbone unshards
    # it after the composite parent above has already embedded the ids.
    embed_backbone = input_embedding_backbone(model) or underlying_model

    # A tied weight spans two `_shard` calls; reserve it for the root call or fully_shard silently
    # severs the tie, leaving each half with half the gradient.
    root_reserved = _tied_parameters(model) if model is not embed_backbone else IdentityParamSet()

    def _left_out(modules: tuple[nn.Module, ...], reserved: "IdentityParamSet") -> "IdentityParamSet":
        return IdentityParamSet(
            p for module in modules for p in module.parameters() if p in ignored_params or p in reserved
        )

    def _shard(*modules: nn.Module, reserved: "IdentityParamSet") -> None:
        scoped = _left_out(modules, reserved)
        fully_shard(
            modules[0] if len(modules) == 1 else list(modules),
            mesh=dp_mesh,
            mp_policy=mp_policy,
            reshard_after_forward=reshard_after_forward,
            **({"ignored_params": scoped} if scoped else {}),
        )

    layers = decoder_layers(underlying_model)
    if layers is None:
        _reject_unreachable_decoder_layers(model)

    sharded = 0
    split_off: list[str] = []
    if layers is not None:
        head = find_mtp_head(model)
        trunk = [layer for layer in layers if layer is not head]
        layers = trunk if head is None else [*trunk, head]
        left_out = [_left_out((layer,), root_reserved) for layer in layers]
        splits = [_uniform_dtype_split(layer, scoped) for layer, scoped in zip(layers, left_out, strict=True)]
        if layers_per_unit is not None:
            per_unit = layers_per_unit
        elif reshard_after_forward:
            per_unit = 1
        else:
            per_unit = _effective_zero2_layers_per_unit(trunk, splits, left_out, bool(ignored_params))
        layer_calls = module_calls(model)
        units = _layer_units(trunk, splits, left_out, per_unit, [layer_calls.get(id(layer), 1) for layer in trunk])
        if head is not None:
            units.append([len(trunk)])
        unit_heads: list[nn.Module] = []
        for unit in units:
            unit_layers = [layers[index] for index in unit]
            for index in unit:
                split_off += [type(module).__name__ for module in splits[index]]
                for module in splits[index]:
                    _shard(module, reserved=root_reserved)
            _shard(*unit_layers, reserved=root_reserved)
            unit_heads.append(unit_layers[0])
            if len(unit_layers) > 1:
                _install_unit_hooks(unit_layers)
            for index in unit:
                if splits[index]:
                    _unshard_with_layer(layers[index], splits[index])
            sharded += 1 + sum(len(splits[index]) for index in unit)
        media_sharded: list[nn.Module] = []
        if config_declares_multimodality(getattr(model, "config", None)) and env_flag(
            "HALO_FSDP_SHARD_MEDIA_TOWERS", True
        ):
            backbone_submodules = {id(m) for m in embed_backbone.modules()}
            for m_name in media_module_names(model):
                media_mod = model.get_submodule(m_name)
                if (
                    media_mod is embed_backbone
                    or media_mod is model
                    or isinstance(media_mod, FSDPModule)
                    or id(media_mod) not in backbone_submodules
                ):
                    continue
                m_left_out = _left_out((media_mod,), root_reserved)
                has_trainable = any(p.requires_grad and p not in m_left_out for p in media_mod.parameters())
                if not has_trainable:
                    continue
                m_splits = _uniform_dtype_split(media_mod, m_left_out)
                for sub_mod in m_splits:
                    _shard(sub_mod, reserved=root_reserved)
                    media_sharded.append(sub_mod)
                    sharded += 1
                _shard(media_mod, reserved=root_reserved)
                media_sharded.append(media_mod)
                sharded += 1
            if media_sharded:

                def _unshard_media_if_multimodal(_module: nn.Module, _args: tuple) -> None:
                    if _resolved_step_text_only():
                        return
                    for m in media_sharded:
                        if isinstance(m, FSDPModule):
                            m.unshard()

                embed_backbone.register_forward_pre_hook(_unshard_media_if_multimodal)

        _shard(embed_backbone, reserved=root_reserved)
        sharded += 1
        prefetch_k = 1 if per_unit >= 4 else 2
        for idx, prev_head in enumerate(unit_heads[:-1]):
            if isinstance(prev_head, FSDPModule):
                ahead = [m for m in unit_heads[idx + 1 : idx + 1 + prefetch_k] if isinstance(m, FSDPModule)]
                if ahead:
                    prev_head.set_modules_to_forward_prefetch(ahead)
        if unit_heads and isinstance(embed_backbone, FSDPModule):
            ahead = [m for m in unit_heads[:prefetch_k] if isinstance(m, FSDPModule)]
            if ahead:
                embed_backbone.set_modules_to_forward_prefetch(ahead)
        if split_off and is_global_main_process():
            logger.info(
                f"    - {len(split_off)} submodule(s) sharded as their own group for a uniform trainable "
                f"dtype per group: {sorted(set(split_off))}"
            )
    else:
        media_sharded = []

    # With no reachable layer list the root is sharded anyway, or nothing would sync its gradients.
    if model is not embed_backbone or layers is None:
        _shard(model, reserved=IdentityParamSet())
        sharded += 1
        if layers is not None and isinstance(model, FSDPModule):
            root_ahead: list[FSDPModule] = []
            if isinstance(embed_backbone, FSDPModule):
                root_ahead.append(embed_backbone)
            if unit_heads and isinstance(unit_heads[0], FSDPModule):
                root_ahead.append(unit_heads[0])
            if root_ahead:
                model.set_modules_to_forward_prefetch(root_ahead)

    _install_fast_fsdp2_collectives(model)
    if config_declares_multimodality(getattr(model, "config", None)):
        for module in {embed_backbone, model, *media_sharded}:
            _agree_grad_presence_before_reducing(module)
    return sharded


def _apply_fsdp2(
    model: nn.Module,
    dp_mesh: DeviceMesh,
    *,
    compute_dtype: torch.dtype,
    fp32_reduce: bool,
    topology: str,
    ignored_params: list[nn.Parameter] | None = None,
    reshard_after_forward: bool = False,
) -> None:
    mp_policy = mixed_precision_policy(
        compute_dtype,
        fp32_reduce=fp32_reduce,
        cast_forward_inputs=_should_cast_forward_inputs(model),
    )
    label = "FULL_SHARD" if reshard_after_forward else "SHARD_GRAD_OP"

    if is_global_main_process():
        logger.info(f"  Applying FSDP2 for data parallelism ({label}, {topology}):")
        logger.info(f"    - DP group size: {dp_mesh.size()}")
        logger.info(f"    - Mixed precision: {mp_policy.param_dtype}")
        logger.info(f"    - reshard_after_forward: {reshard_after_forward}")
        logger.info(f"    - Decoder layers per shard group: {layers_per_shard_group(reshard_after_forward)}")
        if not mp_policy.cast_forward_inputs:
            logger.info("    - cast_forward_inputs: False (model maintains an fp32 inter-layer residual)")
        if ignored_params:
            logger.info(f"    - Ignored params: {len(ignored_params)} (EP-module params and frozen dtype exclusions)")

    sharded = apply_fsdp2_per_layer(
        model,
        dp_mesh,
        mp_policy,
        reshard_after_forward,
        IdentityParamSet(ignored_params or ()),
    )

    if is_global_main_process():
        logger.info(f"  ✓ FSDP2 ({label}) applied for data parallelism ({sharded} shard groups)")


def _require_single_device_params(model: nn.Module) -> None:
    """Raise unless every param is on one device. The check is rank-local and the mesh construction after it
    collective, so one rank skipping instead would hang the others."""
    devices = {p.device for p in model.parameters()}
    if len(devices) > 1:
        raise RuntimeError(
            f"FSDP2 requires single-device modules, but this rank's model has parameters on "
            f"{sorted(str(d) for d in devices)}. This comes from device_map='auto'/offload; use "
            f"device_map=None under torchrun and let FSDP place the shards."
        )


def _broadcast_from_first_coordinate(tensor: torch.Tensor, mesh: DeviceMesh, dims: list[int]) -> None:
    """COLLECTIVE over ``mesh``'s groups along ``dims``, in order: ``tensor`` takes each group's first copy."""
    wire = tensor if tensor.is_contiguous() else tensor.contiguous()
    for dim in dims:
        group = mesh.get_group(dim)
        nccl_safe_broadcast(wire, src=dist.get_global_rank(group, 0), group=group)
    if wire is not tensor:
        tensor.copy_(wire)


def _start_replicas_identical(model: nn.Module, dp_mesh: DeviceMesh, replicated: IdentityParamSet) -> int:
    """COLLECTIVE over ``dp_mesh``: every parameter more than one DP rank holds a copy of takes the first copy; returns
    how many this rank broadcast. FSDP2, unlike DDP, broadcasts no module state and those copies only average
    gradients, so a tensor drawn per rank (a LoRA adapter, a new head row) stays different all run."""
    broadcast = 0
    with torch.no_grad():
        for param in model.parameters():
            data = param.data
            if isinstance(data, DTensor) and data.device_mesh == dp_mesh:
                tensor = to_local(data)
                dims = [dim for dim, placement in enumerate(data.placements) if placement.is_replicate()]
            elif param in replicated:
                tensor, dims = data, list(range(dp_mesh.ndim))
            else:
                continue
            # A group shares its shard index, so an empty shard (dim 0 narrower than the shard group) is empty on each.
            if dims and tensor.numel():
                _broadcast_from_first_coordinate(tensor, dp_mesh, dims)
                broadcast += 1
    return broadcast


_NCCL_CTA_POLICY_ATTRS = {
    "zero": "NCCL_CTA_POLICY_ZERO",
    "2": "NCCL_CTA_POLICY_ZERO",
    "efficiency": "NCCL_CTA_POLICY_EFFICIENCY",
    "1": "NCCL_CTA_POLICY_EFFICIENCY",
}


def _maybe_build_cta_policy_dp_group(dp_size: int, dp_group: dist.ProcessGroup | None) -> dist.ProcessGroup | None:
    """Optionally create a DP NCCL ProcessGroup with ``cta_policy`` (e.g. ``NCCL_CTA_POLICY_ZERO`` for 0-SM CE)."""
    if dp_group is not None or not torch.cuda.is_available() or not dist.is_initialized():
        return dp_group
    raw = (env_str("HALO_FSDP_NCCL_CTA_POLICY") or "").strip().lower()
    attr_name = _NCCL_CTA_POLICY_ATTRS.get(raw)
    if attr_name is None:
        return dp_group
    if dist.get_backend() != "nccl" or dist.get_world_size() != dp_size:
        return dp_group
    pgn = getattr(dist, "ProcessGroupNCCL", None)
    policy_val = getattr(pgn, attr_name, None) if pgn is not None else None
    if policy_val is None:
        if is_global_main_process():
            logger.warning(
                "HALO_FSDP_NCCL_CTA_POLICY=%r requested but ProcessGroupNCCL.%s is unavailable", raw, attr_name
            )
        return dp_group
    try:
        opts = pgn.Options()
        cfg = getattr(opts, "config", None)
        if cfg is None or not hasattr(cfg, "cta_policy"):
            if is_global_main_process():
                logger.warning(
                    "HALO_FSDP_NCCL_CTA_POLICY=%r requested but Options.config.cta_policy is unavailable", raw
                )
            return dp_group
        cfg.cta_policy = policy_val
        ce_group = dist.new_group(ranks=list(range(dp_size)), backend="nccl", pg_options=opts)
        if is_global_main_process():
            logger.info("  FSDP2 DP process group configured with ProcessGroupNCCL.%s", attr_name)
        return ce_group
    except Exception as exc:
        if is_global_main_process():
            logger.warning(
                "Failed to apply HALO_FSDP_NCCL_CTA_POLICY=%r (%s); falling back to default DP group", raw, exc
            )
        return dp_group


def apply_fsdp2_for_dp(
    model: nn.Module,
    dp_size: int,
    *,
    compute_dtype: torch.dtype,
    fp32_reduce: bool,
    ignored_params: list[nn.Parameter] | None = None,
    dp_group: dist.ProcessGroup | None = None,
    reshard_after_forward: bool = False,
    dp_replicate_size: int = 1,
    ignored_params_replicated: bool = False,
) -> bool:
    """Wrap ``model`` per unit of decoder layers for data-parallel grad sync in place; returns whether it ran.
    ``ignored_params`` (EP modules, frozen params of a dtype no trainable one shares) stay out;
    ``ignored_params_replicated`` declares each a whole copy on every DP rank. ``dp_replicate_size > 1`` shards within
    a domain, replicates across (HSDP)."""
    if dp_size <= 1:
        if is_global_main_process():
            logger.info("  Single GPU — skipping FSDP2")
        return False

    _require_single_device_params(model)

    if dp_replicate_size == 1:
        dp_group = _maybe_build_cta_policy_dp_group(dp_size, dp_group)
    dp_mesh = build_dp_mesh(dp_size, dp_replicate_size=dp_replicate_size, dp_group=dp_group)
    _apply_fsdp2(
        model,
        dp_mesh,
        compute_dtype=compute_dtype,
        fp32_reduce=fp32_reduce,
        topology=(
            f"HSDP {dp_replicate_size}×{dp_size // dp_replicate_size} (replicate×shard)"
            if dp_replicate_size > 1
            else "1D full-shard"
        ),
        ignored_params=ignored_params,
        reshard_after_forward=reshard_after_forward,
    )
    replicated = IdentityParamSet((ignored_params or ()) if ignored_params_replicated else ())
    broadcast = _start_replicas_identical(model, dp_mesh, replicated)
    if broadcast and is_global_main_process():
        logger.info(f"  ✓ {broadcast} replicated parameters start from their first copy")
    return True


def apply_fsdp2_for_tp(
    model: nn.Module,
    device_mesh: DeviceMesh,
    *,
    compute_dtype: torch.dtype,
    fp32_reduce: bool,
    dp_size: int,
    ignored_params: list[nn.Parameter] | None = None,
    reshard_after_forward: bool = False,
) -> bool:
    """Wrap the DP dimension of a TP run over ``device_mesh``, the one its params are sharded on; returns whether it
    ran. ``dp_size`` is the caller's ``data_parallel_size``, never ``world // tp_size``. ``ignored_params`` are EP
    modules, which sync themselves."""
    if dp_size <= 1:
        logger.info("  DP=1 under TP: no FSDP2 wrap (DTensor and EP sync carry the gradients)")
        return False

    _require_single_device_params(model)

    if MeshDim.DP not in mesh_dim_names(device_mesh):
        raise RuntimeError(
            f"TP+DP (dp_size={dp_size}) requires a device mesh with a {MeshDim.DP!r} dimension, but the "
            f"model's mesh has {mesh_dim_names(device_mesh)}. Rebuild the mesh via "
            f"build_dp_tp_mesh — training without DP grad sync silently diverges."
        )

    _apply_fsdp2(
        model,
        device_mesh[MeshDim.DP],
        compute_dtype=compute_dtype,
        fp32_reduce=fp32_reduce,
        topology=f"DP×TP {dp_size}×{device_mesh[MeshDim.TP].size()}",
        ignored_params=ignored_params,
        reshard_after_forward=reshard_after_forward,
    )
    return True


def fsdp2_modules(model: nn.Module) -> list[FSDPModule]:
    """Every ``fully_shard``-wrapped module under ``model``, as a list so the per-window toggle can cache it."""
    return [module for module in model.modules() if isinstance(module, FSDPModule)]


_ALIGNED_COPY_DTYPES = frozenset({torch.bfloat16, torch.float32})


def _is_simple_dim0_sharded(fp) -> bool:
    return (
        fp.fsdp_placement.dim == 0
        and not fp.offload_to_cpu
        and not fp.is_dtensor
        and fp.sharded_state == ShardedState.SHARDED
        and not hasattr(fp._sharded_local_tensor, "fsdp_pre_all_gather")
        and not hasattr(fp._sharded_local_tensor, "fsdp_post_all_gather")
    )


def _can_zero_copy_single_param_ag(group: FSDPParamGroup) -> bool:
    if (
        len(group.fsdp_params) != 1
        or not isinstance(group.mesh_info, FSDPMeshInfo)
        or compiled_autograd_enabled()
        or group._all_gather_process_group.size() <= 1
    ):
        return False
    fp = group.fsdp_params[0]
    world_size = group._all_gather_process_group.size()
    if not _is_simple_dim0_sharded(fp) or fp._orig_size[0] % world_size != 0:
        return False
    sharded_data = fp._sharded_param_data
    return (
        sharded_data.dtype == (fp.param_dtype or fp.orig_dtype)
        and sharded_data.is_contiguous()
        and sharded_data.numel() * world_size == fp._orig_size.numel()
    )


def _group_event(obj: object, attr: str) -> torch.cuda.Event:
    """Return a persistent reusable CUDA event cached on ``obj`` to avoid per-step cudaEventCreate/Destroy."""
    ev = getattr(obj, attr, None)
    if ev is None:
        ev = torch.cuda.Event()
        setattr(obj, attr, ev)
    return ev


def _can_aligned_multi_param_ag(group: FSDPParamGroup, async_op: bool) -> bool:
    if (
        async_op
        or len(group.fsdp_params) <= 1
        or not isinstance(group.mesh_info, FSDPMeshInfo)
        or compiled_autograd_enabled()
        or group._all_gather_process_group.size() <= 1
    ):
        return False
    fps = group.fsdp_params
    fp0 = fps[0]
    fp_last = fps[-1]
    if group.is_sharded:
        fast_key = (len(fps), fp0._sharded_param_data.data_ptr(), fp_last._sharded_param_data.data_ptr())
        if getattr(group, "_halo_aligned_ag_ok_key", None) == fast_key:
            return True
    dtype0 = fp0.param_dtype or fp0.orig_dtype
    if dtype0 not in _ALIGNED_COPY_DTYPES:
        return False
    ok = all(
        _is_simple_dim0_sharded(fp)
        and (fp.param_dtype or fp.orig_dtype) == dtype0
        and fp._sharded_param_data.dtype == dtype0
        and fp._sharded_param_data.is_contiguous()
        and fp._sharded_param_data.numel() == fp.padded_sharded_param_size.numel()
        for fp in fps
    )
    if ok and group.is_sharded:
        group._halo_aligned_ag_ok_key = (
            len(fps),
            fp0._sharded_param_data.data_ptr(),
            fp_last._sharded_param_data.data_ptr(),
        )
    return ok


def _has_live_pinned_ag_outputs(group: FSDPParamGroup) -> bool:
    return all(
        len(fp.all_gather_outputs) == 1 and fp.all_gather_outputs[0].untyped_storage().size() > 0
        for fp in group.fsdp_params
    )


def _aligned_slot_elems(raw_numel: int, elem_size: int) -> int:
    align_elems = max(1, 16 // elem_size)
    return ((raw_numel + align_elems - 1) // align_elems) * align_elems


def _get_or_build_copy_in_plan(
    group: FSDPParamGroup,
) -> (
    tuple[
        AlignedCopyPlan,
        torch.dtype,
        tuple[int, ...],
        tuple[int, ...],
        int,
        list[list[torch.dtype]],
        list[list[int]],
        list[int],
    ]
    | None
):
    fps = group.fsdp_params
    dtype = fps[0]._sharded_param_data.dtype
    elem_size = fps[0]._sharded_param_data.element_size()
    cached = getattr(group, "_halo_copy_in_plan", None)
    if cached is not None:
        c_dtype, c_ptrs, c_res = cached
        if (
            c_dtype == dtype
            and len(c_ptrs) == len(fps)
            and all(
                fp._sharded_param_data.data_ptr() == ptr and fp._sharded_param_data.numel() == n
                for fp, (ptr, n) in zip(fps, c_ptrs, strict=True)
            )
        ):
            return c_res
    key_ptrs = tuple((fp._sharded_param_data.data_ptr(), fp._sharded_param_data.numel()) for fp in fps)
    raw_splits = tuple(fp._sharded_param_data.numel() for fp in fps)
    al_splits = tuple(_aligned_slot_elems(n, elem_size) for n in raw_splits)
    segs: list[tuple[int, int, int]] = []
    zeros: list[tuple[int, int]] = []
    off = 0
    for fp, n_raw, n_al in zip(fps, raw_splits, al_splits, strict=True):
        segs.append((fp._sharded_param_data.data_ptr(), off * elem_size, n_raw * elem_size))
        if n_al > n_raw:
            zeros.append(((off + n_raw) * elem_size, (n_al - n_raw) * elem_size))
        off += n_al
    plan = build_aligned_copy_plan(segs, flat_is_dst=True, device=group.device, zeros=zeros)
    if plan is None:
        return None
    ag_dtypes = [[dtype] for _ in raw_splits]
    ag_numels = [[n] for n in raw_splits]
    ag_splits = list(raw_splits)
    res = (plan, dtype, raw_splits, al_splits, off, ag_dtypes, ag_numels, ag_splits)
    group._halo_copy_in_plan = (dtype, key_ptrs, res)
    return res


def _get_or_build_split_out_plan(
    group: FSDPParamGroup,
    world_size: int,
    raw_splits: tuple[int, ...],
    al_splits: tuple[int, ...],
    in_numel_al: int,
) -> AlignedCopyPlan | None:
    fps = group.fsdp_params
    elem_size = fps[0].all_gather_outputs[0].element_size()
    key = (world_size, in_numel_al, tuple(fp.all_gather_outputs[0].data_ptr() for fp in fps))
    cached = getattr(group, "_halo_split_out_plan", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    segs: list[tuple[int, int, int]] = []
    for r in range(world_size):
        off = r * in_numel_al
        for fp, n_raw, n_al in zip(fps, raw_splits, al_splits, strict=True):
            segs.append(
                (fp.all_gather_outputs[0].data_ptr() + r * n_raw * elem_size, off * elem_size, n_raw * elem_size)
            )
            off += n_al
    plan = build_aligned_copy_plan(segs, flat_is_dst=False, device=group.device)
    if plan is None:
        return None
    group._halo_split_out_plan = (key, plan)
    return plan


def _get_or_build_chunk_cat_plan(
    group: FSDPParamGroup,
    unsharded_grads: list[torch.Tensor],
    world_size: int,
) -> tuple[AlignedCopyPlan, tuple[int, ...], int] | None:
    dtype = unsharded_grads[0].dtype
    if dtype not in _ALIGNED_COPY_DTYPES:
        return None
    elem_size = unsharded_grads[0].element_size()
    key = (world_size, dtype, tuple((g.data_ptr(), g.shape) for g in unsharded_grads))
    cached = getattr(group, "_halo_chunk_cat_plan", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    al_splits_list: list[int] = []
    chunk_meta: list[tuple[int, int, int]] = []
    for g in unsharded_grads:
        if not g.is_contiguous() or g.ndim < 1:
            return None
        d0 = g.size(0)
        if d0 <= 0 or g.numel() <= 0 or g.numel() % d0 != 0:
            return None
        c0 = (d0 + world_size - 1) // world_size
        row_el = g.numel() // d0
        al_splits_list.append(_aligned_slot_elems(c0 * row_el, elem_size))
        chunk_meta.append((d0, c0, row_el))
    al_splits = tuple(al_splits_list)
    shard_numel_al = sum(al_splits)
    segs: list[tuple[int, int, int]] = []
    zeros: list[tuple[int, int]] = []
    for r in range(world_size):
        off = r * shard_numel_al
        for g, (d0, c0, row_el), n_al in zip(unsharded_grads, chunk_meta, al_splits, strict=True):
            r0 = min(r * c0, d0)
            r1 = min((r + 1) * c0, d0)
            actual = (r1 - r0) * row_el
            if actual > 0:
                segs.append((g.data_ptr() + r0 * row_el * elem_size, off * elem_size, actual * elem_size))
            if actual < n_al:
                zeros.append(((off + actual) * elem_size, (n_al - actual) * elem_size))
            off += n_al
    plan = build_aligned_copy_plan(segs, flat_is_dst=True, device=group.device, zeros=zeros)
    if plan is None:
        return None
    res = (plan, al_splits, shard_numel_al)
    group._halo_chunk_cat_plan = (key, res)
    return res


def _release_prev_ag_state(group: FSDPParamGroup) -> None:
    if (prev_ag := group.comm_ctx.all_gather_state) is not None:
        if prev_ag.event is not None:
            group._wait_all_gather_streams_on_event(prev_ag.event)
        group.comm_ctx.all_gather_state = None


@torch.no_grad()
def prepare_fsdp2_copy_in(group: FSDPParamGroup) -> bool:
    """Pre-launch single-kernel 16B-aligned AllGather copy-in on copy_in_stream without blocking ag_stream."""
    if (
        group.device.type != "cuda"
        or group.is_unsharded
        or group._all_gather_result is not None
        or getattr(group, "_halo_copy_in_state", None) is not None
        or not _can_aligned_multi_param_ag(group, async_op=False)
    ):
        return False
    pg = group._all_gather_process_group
    world_size, rank = pg.size(), pg.rank()
    copy_in_stream = group.comm_ctx.all_gather_copy_in_stream
    with group.device_handle.stream(copy_in_stream):
        plan_bundle = _get_or_build_copy_in_plan(group)
        if plan_bundle is None:
            return False
        plan, dtype, raw_splits, al_splits, in_numel_al, ag_dtypes, ag_numels, ag_splits = plan_bundle
        ag_out = group._all_gather_comm.allocate((in_numel_al * world_size,), dtype=dtype, device=group.device)
        ag_in = ag_out.narrow(0, in_numel_al * rank, in_numel_al)
        if not launch_aligned_copy_plan(plan, ag_in):
            return False
        ci_ev = _group_event(group, "_halo_ci_ev")
        ci_ev.record(copy_in_stream)
    ag_out.record_stream(copy_in_stream)
    group._halo_copy_in_state = (
        ag_out,
        ag_in,
        ci_ev,
        dtype,
        raw_splits,
        al_splits,
        in_numel_al,
        ag_dtypes,
        ag_numels,
        ag_splits,
    )
    return True


def _queue_async_split_out(group: FSDPParamGroup) -> bool:
    """Queue 1-launch 16B-aligned split-out on ag_stream for an already-queued pinned group (prefetch-only)."""
    if (
        getattr(group, "_halo_ag_mode", None) != "deferred_split"
        or not torch.is_grad_enabled()
        or group._reshard_after_forward
        or not _has_live_pinned_ag_outputs(group)
    ):
        return False
    ag_res = group._all_gather_result
    meta = getattr(group, "_halo_ag_meta", None)
    if ag_res is None or meta is None:
        return False
    world_size, raw_splits, al_splits, in_numel_al = meta
    ag_stream = group.comm_ctx.all_gather_stream
    with torch.no_grad():
        last_bwd_ev = getattr(group, "_halo_last_bwd_event", None)
        if last_bwd_ev is not None:
            ag_stream.wait_event(last_bwd_ev)
            group._halo_last_bwd_event = None
        else:
            ag_stream.wait_stream(group.device_handle.current_stream())
        with group.device_handle.stream(ag_stream):
            sp_plan = _get_or_build_split_out_plan(group, world_size, raw_splits, al_splits, in_numel_al)
            if sp_plan is None or not launch_aligned_copy_plan(sp_plan, ag_res.all_gather_output):
                return False
            copy_out_ev = _group_event(group, "_halo_split_ev")
            copy_out_ev.record(ag_stream)
        ag_res.all_gather_output.record_stream(ag_stream)
        group._halo_ag_mode = "async_copy_out"
        group._all_gather_result = AllGatherResult(
            ag_res.all_gather_output,
            copy_out_ev,
            None,
            ag_res.param_all_gather_input_dtypes,
            ag_res.param_all_gather_input_numels,
            ag_res.all_gather_input_split_sizes,
        )
    return True


def _scatter_reduce_output_to_sharded_grads(
    fsdp_params: list,
    shard_offsets_or_sizes: Sequence[int],
    reduce_output: torch.Tensor,
) -> None:
    flat_grad_offset = 0
    for shard_step, fsdp_param in zip(shard_offsets_or_sizes, fsdp_params, strict=True):
        new_sharded_grad = torch.as_strided(
            reduce_output,
            size=fsdp_param.sharded_size,
            stride=fsdp_param.contiguous_sharded_stride,
            storage_offset=flat_grad_offset,
        )
        if fsdp_param.sharded_param.grad is not None:
            if not isinstance(fsdp_param.sharded_param.grad, DTensor):
                raise AssertionError(
                    f"Expected fsdp_param.sharded_param.grad to be DTensor, got {type(fsdp_param.sharded_param.grad)}"
                )
            fsdp_param.sharded_param.grad._local_tensor += new_sharded_grad
        else:
            fsdp_param.sharded_param.grad = fsdp_param.to_sharded_dtensor(new_sharded_grad)
        if not compiled_autograd_enabled():
            for hook in (getattr(fsdp_param.sharded_param, "_post_accumulate_grad_hooks", {}) or {}).values():
                hook(fsdp_param.sharded_param)
        flat_grad_offset += shard_step


def _install_fast_collectives_on_group(group: FSDPParamGroup) -> None:
    """Attach zero-copy 1-param AG/RS, HoL-free 16B-aligned Triton pack/unpack, and record_stream RS release on CUDA."""
    if group.device.type != "cuda" or getattr(group, "_halo_fast_collectives_installed", False):
        return
    orig_unshard = group.unshard
    orig_wait = group.wait_for_unshard
    orig_post_backward = group.post_backward

    def fast_unshard(async_op: bool = False) -> None:
        if group._all_gather_result is not None or group.is_unsharded:
            return
        if not group.unshard_in_backward and group._training_state == TrainingState.PRE_BACKWARD:
            return
        if group._reshard_after_forward_event is not None:
            group._wait_all_gather_streams_on_event(group._reshard_after_forward_event)
            group._reshard_after_forward_event = None
        grad_enabled = torch.is_grad_enabled()

        if _can_zero_copy_single_param_ag(group):
            with torch.no_grad():
                fp = group.fsdp_params[0]
                pg = group._all_gather_process_group
                world_size = pg.size()
                sharded_data = fp._sharded_param_data
                target_dtype = fp.param_dtype or fp.orig_dtype
                cur_stream = group.device_handle.current_stream()
                _, ag_stream = group.comm_ctx.get_all_gather_streams(async_op, group._training_state)
                _release_prev_ag_state(group)
                had_storage = bool(fp.all_gather_outputs) and fp.all_gather_outputs[0].untyped_storage().size() > 0
                fp.init_all_gather_outputs([sharded_data.numel()], [target_dtype], world_size, group.device, False)
                fp.alloc_all_gather_outputs()
                out_buf = fp.all_gather_outputs[0]
                if ag_stream is not cur_stream:
                    last_bwd_ev = getattr(group, "_halo_last_bwd_event", None)
                    if had_storage and grad_enabled and last_bwd_ev is not None:
                        ag_stream.wait_event(last_bwd_ev)
                        group._halo_last_bwd_event = None
                    else:
                        ag_stream.wait_stream(cur_stream)
                    out_buf.record_stream(ag_stream)
                    sharded_data.record_stream(ag_stream)
                with group.device_handle.stream(ag_stream):
                    work = group._all_gather_comm(
                        output_tensor=out_buf, input_tensor=sharded_data, group=pg, async_op=async_op
                    )
                    ev = _group_event(group, "_halo_ag_ev")
                    ev.record(ag_stream)
                group._halo_ag_mode = "zero_copy"
                group._all_gather_result = AllGatherResult(
                    out_buf, ev, work, [[target_dtype]], [[sharded_data.numel()]], [sharded_data.numel()]
                )
            return

        pre = getattr(group, "_halo_copy_in_state", None)
        if (pre is not None and not async_op) or _can_aligned_multi_param_ag(group, async_op):
            with torch.no_grad():
                pg = group._all_gather_process_group
                world_size, rank = pg.size(), pg.rank()
                copy_in_stream, ag_stream = group.comm_ctx.get_all_gather_streams(False, group._training_state)
                _release_prev_ag_state(group)
                group._halo_copy_in_state = None
                if pre is not None:
                    (
                        ag_out,
                        ag_in,
                        ci_ev,
                        dtype,
                        raw_splits,
                        al_splits,
                        in_numel_al,
                        ag_dtypes,
                        ag_numels,
                        ag_splits,
                    ) = pre
                    ag_stream.wait_event(ci_ev)
                else:
                    launched = False
                    with group.device_handle.stream(copy_in_stream):
                        plan_bundle = _get_or_build_copy_in_plan(group)
                        if plan_bundle is not None:
                            plan, dtype, raw_splits, al_splits, in_numel_al, ag_dtypes, ag_numels, ag_splits = (
                                plan_bundle
                            )
                            ag_out = group._all_gather_comm.allocate(
                                (in_numel_al * world_size,), dtype=dtype, device=group.device
                            )
                            ag_in = ag_out.narrow(0, in_numel_al * rank, in_numel_al)
                            launched = launch_aligned_copy_plan(plan, ag_in)
                    if not launched:
                        group._halo_ag_mode = None
                        orig_unshard(async_op=async_op)
                        return
                    ag_stream.wait_stream(copy_in_stream)
                # Leave split-out deferred until wait_for_unshard so under CUDA_DEVICE_MAX_CONNECTIONS=1
                # no dependent kernel on ag_stream head-of-line blocks the running compute CUDA graph.
                ag_out.record_stream(ag_stream)
                with group.device_handle.stream(ag_stream):
                    work = group._all_gather_comm(output_tensor=ag_out, input_tensor=ag_in, group=pg, async_op=False)
                    ag_ev = _group_event(group, "_halo_ag_ev")
                    ag_ev.record(ag_stream)
                group._halo_ag_mode = "deferred_split"
                group._halo_ag_meta = (world_size, raw_splits, al_splits, in_numel_al)
                group._all_gather_result = AllGatherResult(
                    ag_out,
                    ag_ev,
                    work,
                    ag_dtypes,
                    ag_numels,
                    ag_splits,
                )
            return

        group._halo_copy_in_state = None
        group._halo_ag_mode = None
        orig_unshard(async_op=async_op)

    @torch.no_grad()
    def fast_wait_for_unshard() -> None:
        mode = getattr(group, "_halo_ag_mode", None)
        if mode not in ("zero_copy", "async_copy_out", "deferred_split"):
            orig_wait()
            return
        group._halo_ag_mode = None
        ag_res = group._all_gather_result
        if not ag_res:
            return
        if group._training_state == TrainingState.FORWARD:
            _release_prev_ag_state(group)
        cur_stream = group.device_handle.current_stream()
        if ag_res.all_gather_event is not None:
            cur_stream.wait_event(ag_res.all_gather_event)
        if isinstance(ag_res.all_gather_work, dist.distributed_c10d.Work):
            ag_res.all_gather_work.wait()
        if mode == "deferred_split":
            world_size, raw_splits, al_splits, in_numel_al = group._halo_ag_meta
            group._halo_ag_meta = None
            dtype = ag_res.all_gather_output.dtype
            if not _has_live_pinned_ag_outputs(group):
                for n_raw, fp in zip(raw_splits, group.fsdp_params, strict=True):
                    fp.init_all_gather_outputs([n_raw], [dtype], world_size, group.device, False)
                    fp.alloc_all_gather_outputs()
            sp_plan = _get_or_build_split_out_plan(group, world_size, raw_splits, al_splits, in_numel_al)
            if sp_plan is None or not launch_aligned_copy_plan(sp_plan, ag_res.all_gather_output):
                ag_out_2d = ag_res.all_gather_output.view(world_size, in_numel_al)
                off = 0
                for fp, n_raw, n_al in zip(group.fsdp_params, raw_splits, al_splits, strict=True):
                    fp.all_gather_outputs[0].view(world_size, n_raw).copy_(ag_out_2d[:, off : off + n_raw])
                    off += n_al
            ag_res.all_gather_output.record_stream(cur_stream)
        else:
            group._halo_ag_meta = None
        if compiled_autograd_enabled() or not getattr(group, "_halo_unsharded_inited", False):
            for fp in group.fsdp_params:
                fp.init_unsharded_param()
            if not compiled_autograd_enabled():
                group._halo_unsharded_inited = True
        group._to_unsharded()
        group._all_gather_result = None

    @torch.no_grad()
    def fast_post_backward(*_unused) -> None:
        if getattr(group, "_halo_early_rs_done", False):
            group._halo_early_rs_done = False
            group._halo_defer_ag = False
            group._halo_defer_triggered = False
            group._halo_tied_embed_pending = False
            group._training_state = TrainingState.POST_BACKWARD
            if group.reshard_after_backward:
                group.reshard()
            return
        can_fast_rs = (
            isinstance(group.mesh_info, FSDPMeshInfo)
            and not isinstance(group.mesh_info, DDPMeshInfo)
            and group._all_reduce_hook is None
            and not compiled_autograd_enabled()
            and group._reduce_scatter_process_group.size() > 1
            and all(
                fp.fsdp_placement.dim == 0 and not fp.offload_to_cpu and not fp.is_dtensor for fp in group.fsdp_params
            )
        )
        if not can_fast_rs:
            orig_post_backward(*_unused)
            group.comm_ctx._halo_post_reduce_event = group._post_reduce_event
            group._halo_last_bwd_event = group.device_handle.current_stream().record_event()
            return

        group._training_state = TrainingState.POST_BACKWARD
        for fp in group.fsdp_params:
            fp.accumulate_unsharded_grad_if_needed()
        if not group.reduce_grads:
            if group.reshard_after_backward:
                group.reshard()
            for fp in group.fsdp_params:
                fp.to_accumulated_grad_if_needed()
            return
        fsdp_params_with_grad = []
        unsharded_grads: list[torch.Tensor] = []
        for fp in group.fsdp_params:
            if not hasattr(fp, "_unsharded_param"):
                continue
            if fp.unsharded_accumulated_grad is not None:
                fsdp_params_with_grad.append(fp)
                unsharded_grads.append(fp.unsharded_accumulated_grad_data)
                fp.unsharded_accumulated_grad = None
            elif fp.unsharded_param.grad is not None:
                fsdp_params_with_grad.append(fp)
                unsharded_grads.append(fp.unsharded_grad_data)
                fp.unsharded_param.grad = None
        if group.reshard_after_backward:
            group.reshard()
        if not fsdp_params_with_grad:
            return
        grad_dtypes = {g.dtype for g in unsharded_grads}
        if len(grad_dtypes) != 1:
            raise AssertionError(f"FSDP reduce-scatter expects uniform gradient dtype but got {grad_dtypes}")

        # Release previous reduce_scatter_input via record_stream instead of stalling compute stream for ~1ms.
        prev_rs = group.comm_ctx.reduce_scatter_state
        if prev_rs is not None:
            if prev_rs.reduce_scatter_input is not None:
                prev_rs.reduce_scatter_input.record_stream(group.comm_ctx.reduce_scatter_stream)
            group.comm_ctx.reduce_scatter_state = None
        group._wait_for_post_backward()

        pg = group._reduce_scatter_process_group
        world_size = pg.size()
        rs_stream = group.comm_ctx.reduce_scatter_stream
        cur_stream = group.device_handle.current_stream()
        grad_dtype = unsharded_grads[0].dtype
        reduce_dtype = group._reduce_dtype or grad_dtype
        prediv, postdiv, rs_op, _ar_op = _get_gradient_divide_factors(
            pg,
            None,
            reduce_dtype,
            group.device.type,
            group.gradient_divide_factor,
            group.force_sum_reduction_for_comms,
        )

        rs_stream.wait_stream(cur_stream)
        for g in unsharded_grads:
            g.record_stream(rs_stream)

        single_zero_copy = (
            len(fsdp_params_with_grad) == 1
            and unsharded_grads[0].ndim >= 1
            and not unsharded_grads[0].requires_grad
            and unsharded_grads[0].is_contiguous()
            and unsharded_grads[0].size(0) % world_size == 0
            and grad_dtype == reduce_dtype
        )
        with group.device_handle.stream(rs_stream):
            cc_bundle = (
                _get_or_build_chunk_cat_plan(group, unsharded_grads, world_size)
                if (not single_zero_copy and grad_dtype == reduce_dtype)
                else None
            )
            rs_in = None
            if single_zero_copy:
                rs_in = unsharded_grads[0].view(-1)
                rs_out_numel = rs_in.numel() // world_size
                shard_steps: Sequence[int] = (rs_out_numel,)
            elif cc_bundle is not None:
                cc_plan, al_splits, rs_out_numel = cc_bundle
                cand = group._reduce_scatter_comm.allocate(
                    (rs_out_numel * world_size,), dtype=reduce_dtype, device=group.device
                )
                if launch_aligned_copy_plan(cc_plan, cand):
                    rs_in = cand
                    shard_steps = al_splits
            if rs_in is None:
                padded_sizes = tuple(_get_dim0_padded_size(g.size(), world_size) for g in unsharded_grads)
                rs_in_numel = sum(s.numel() for s in padded_sizes)
                rs_out_numel = rs_in_numel // world_size
                rs_in = group._reduce_scatter_comm.allocate((rs_in_numel,), dtype=reduce_dtype, device=group.device)
                foreach_reduce_scatter_copy_in(unsharded_grads, rs_in, world_size)
                shard_steps = tuple(s.numel() // world_size for s in padded_sizes)
            unsharded_grads.clear()
            reduce_output = group._reduce_scatter_comm.allocate(
                (rs_out_numel,), dtype=reduce_dtype, device=group.device
            )
            _div_if_needed(rs_in, prediv)
            group._reduce_scatter_comm(output_tensor=reduce_output, input_tensor=rs_in, group=pg, op=rs_op)
            rs_ev = _group_event(group, "_halo_rs_ev")
            rs_ev.record(rs_stream)
            _div_if_needed(reduce_output, postdiv)
            reduce_output = _to_dtype_if_needed(reduce_output, group._orig_dtype)
            reduce_output.record_stream(cur_stream)
            _scatter_reduce_output_to_sharded_grads(fsdp_params_with_grad, shard_steps, reduce_output)
            post_ev = _group_event(group, "_halo_post_ev")
            post_ev.record(rs_stream)
            group._post_reduce_event = post_ev
        group.comm_ctx.reduce_scatter_state = ReduceScatterState(rs_in, rs_ev)
        group.comm_ctx._halo_post_reduce_event = post_ev
        bwd_ev = _group_event(group, "_halo_bwd_ev")
        bwd_ev.record(cur_stream)
        group._halo_last_bwd_event = bwd_ev

    group.unshard = fast_unshard
    group.wait_for_unshard = fast_wait_for_unshard
    group.post_backward = fast_post_backward
    group._halo_prepare_copy_in = lambda g=group: prepare_fsdp2_copy_in(g)
    group._halo_fast_collectives_installed = True


_SYMM_EMBED_MAX_TOKENS = 16384
_symm_embed_arenas: dict[tuple[int, int, int, torch.dtype], "_SymmTiedEmbedArena"] = {}
_symm_embed_disabled: bool = False
_active_deferred_root: dict[int, FSDPParamGroup] = {}
_tied_embed_hooks_registered: bool = False


class _SymmTiedEmbedArena:
    """Lazy NVLink P2P ``SymmetricMemory`` scratch arena for world_size=2 sharded tied embedding fwd/bwd."""

    def __init__(self, pg: dist.ProcessGroup, device: torch.device, hidden: int, dtype: torch.dtype, cap: int):
        self.pg = pg
        self.device = device
        self.rank = pg.rank()
        self.peer = 1 - self.rank
        self.hidden = hidden
        self.dtype = dtype
        self.p2p_stream = torch.cuda.Stream(device=device, priority=-1)
        self.ev0 = torch.cuda.Event()
        self.ev_ids = torch.cuda.Event()
        self.ev1 = torch.cuda.Event()
        self.ev_rows = torch.cuda.Event()
        self.ev_bwd0 = torch.cuda.Event()
        self.ev_bwd_p2p = torch.cuda.Event()
        self.cap = 0
        self.ids_sym = None
        self.ids_hdl = None
        self.ids_peer = None
        self.rows_sym = None
        self.rows_hdl = None
        self.rows_peer = None
        self.ensure_capacity(cap)

    def ensure_capacity(self, n_tok: int) -> None:
        if n_tok <= self.cap:
            return
        if self.cap > 0:
            self.p2p_stream.synchronize()
        new_cap = max(6144, ((n_tok + 2047) // 2048) * 2048)
        ids_sym = _symm_mem.empty((2, new_cap), dtype=torch.int64, device=self.device)
        ids_hdl = _symm_mem.rendezvous(ids_sym, self.pg)
        ids_peer = ids_hdl.get_buffer(self.peer, (2, new_cap), torch.int64)
        rows_sym = _symm_mem.empty((2, new_cap, self.hidden), dtype=self.dtype, device=self.device)
        rows_hdl = _symm_mem.rendezvous(rows_sym, self.pg)
        rows_peer = rows_hdl.get_buffer(self.peer, (2, new_cap, self.hidden), self.dtype)
        self.cap = new_cap
        self.ids_sym = ids_sym
        self.ids_hdl = ids_hdl
        self.ids_peer = ids_peer
        self.rows_sym = rows_sym
        self.rows_hdl = rows_hdl
        self.rows_peer = rows_peer


def _get_symm_embed_arena(
    pg: dist.ProcessGroup, device: torch.device, hidden: int, dtype: torch.dtype, n_tok: int
) -> _SymmTiedEmbedArena | None:
    global _symm_embed_disabled
    if _symm_embed_disabled or _symm_mem is None or pg.size() != 2:
        return None
    dev_idx = 0 if device.index is None else device.index
    key = (id(pg), dev_idx, hidden, dtype)
    arena = _symm_embed_arenas.get(key)
    try:
        if arena is None:
            arena = _SymmTiedEmbedArena(pg, device, hidden, dtype, n_tok)
            _symm_embed_arenas[key] = arena
        else:
            arena.ensure_capacity(n_tok)
    except Exception as exc:
        logger.warning("SymmetricMemory tied embedding unavailable (%s); falling back to standard root AG", exc)
        _symm_embed_disabled = True
        return None
    return arena


def _has_user_module_hooks(module: nn.Module) -> bool:
    for attr in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"):
        hooks = getattr(module, attr, None)
        if hooks:
            for fn in hooks.values():
                mod = getattr(fn, "__module__", "") or ""
                if not (mod.startswith("torch.distributed.fsdp") or mod == "halo.distributed.fsdp"):
                    return True
    return False


def _can_sharded_tied_embed_group(group: FSDPParamGroup) -> bool:
    if _symm_embed_disabled or _symm_mem is None or len(group.fsdp_params) != 1:
        return False
    if not isinstance(group.mesh_info, FSDPMeshInfo) or isinstance(group.mesh_info, DDPMeshInfo):
        return False
    pg = group._all_gather_process_group
    if pg.size() != 2 or compiled_autograd_enabled() or group.device.type != "cuda":
        return False
    fp = group.fsdp_params[0]
    if not fp.sharded_param.requires_grad or fp.fsdp_placement.dim != 0 or fp.offload_to_cpu or fp.is_dtensor:
        return False
    if len(fp._orig_size) != 2 or len(fp.sharded_size) != 2 or fp._orig_size[0] % 2 != 0:
        return False
    sharded_data = fp._sharded_param_data
    target_dtype = fp.param_dtype or fp.orig_dtype
    if (
        sharded_data.dtype != target_dtype
        or target_dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or not sharded_data.is_contiguous()
        or sharded_data.numel() * 2 != fp._orig_size.numel()
    ):
        return False
    tied_mods = getattr(group, "_halo_tied_mods", None)
    if tied_mods is None:
        return False
    embed_mod, lm_head = tied_mods
    return not (_has_user_module_hooks(embed_mod) or _has_user_module_hooks(lm_head))


def _clear_deferred_tied_root_state(group: FSDPParamGroup) -> None:
    early = getattr(group, "_halo_early_rs_state", None)
    if early is not None:
        group._halo_early_rs_state = None
        group.device_handle.current_stream().wait_event(early[1])
    group._halo_defer_ag = False
    group._halo_defer_triggered = False
    group._halo_tied_embed_pending = False
    group._halo_early_rs_done = False
    group._halo_expected_embed_lens = None
    dev_idx = 0 if group.device.index is None else group.device.index
    if _active_deferred_root.get(dev_idx) is group:
        _active_deferred_root.pop(dev_idx, None)


def _trigger_deferred_root_unshard_for_group(group: FSDPParamGroup) -> None:
    if not getattr(group, "_halo_defer_ag", False) or getattr(group, "_halo_defer_triggered", False):
        return
    if group.is_unsharded or group._all_gather_result is not None:
        group._halo_defer_triggered = True
        return
    group._halo_defer_triggered = True
    with group.use_training_state(TrainingState.FORWARD):
        group.unshard(async_op=False)


def _ensure_deferred_root_unsharded_for_group(group: FSDPParamGroup) -> None:
    if not getattr(group, "_halo_defer_ag", False):
        return
    if not group.is_unsharded:
        if group._all_gather_result is None:
            _trigger_deferred_root_unshard_for_group(group)
        with group.use_training_state(TrainingState.FORWARD):
            group.wait_for_unshard()
    group._halo_defer_ag = False
    group._halo_defer_triggered = False
    if getattr(group, "_halo_tied_embed_pending", False) and group.fsdp_params:
        unsharded = getattr(group.fsdp_params[0], "_unsharded_param", None)
        if unsharded is not None:
            register_tied_embed_weight_slot(tied_embed_weight_key(unsharded))


def _trigger_active_deferred_root_unshard() -> None:
    if not _active_deferred_root or not torch.cuda.is_available():
        return
    group = _active_deferred_root.get(torch.cuda.current_device())
    if group is not None:
        _trigger_deferred_root_unshard_for_group(group)


def _ensure_active_deferred_root_unsharded() -> None:
    if not _active_deferred_root or not torch.cuda.is_available():
        return
    group = _active_deferred_root.get(torch.cuda.current_device())
    if group is not None:
        _ensure_deferred_root_unsharded_for_group(group)


def _try_early_tied_lm_head_rs(weight_key: TiedEmbedWeightKey, grad_w: torch.Tensor) -> bool:
    if (
        not _active_deferred_root
        or not grad_w.is_cuda
        or not env_flag("HALO_EARLY_TIED_LM_HEAD_RS", True)
        or torch.are_deterministic_algorithms_enabled()
        or compiled_autograd_enabled()
    ):
        return False
    dev_idx = 0 if grad_w.device.index is None else grad_w.device.index
    group = _active_deferred_root.get(dev_idx)
    if (
        group is None
        or not getattr(group, "_halo_tied_embed_pending", False)
        or getattr(group, "_halo_early_rs_state", None) is not None
        or not group.reduce_grads
        or len(group.fsdp_params) != 1
        or isinstance(group.mesh_info, DDPMeshInfo)
        or not isinstance(group.mesh_info, FSDPMeshInfo)
        or group._all_reduce_hook is not None
    ):
        return False
    fp = group.fsdp_params[0]
    unsharded = getattr(fp, "_unsharded_param", None)
    if (
        unsharded is None
        or tied_embed_weight_key(unsharded) != weight_key
        or fp.unsharded_accumulated_grad is not None
        or unsharded.grad is not None
    ):
        return False
    pg = group._reduce_scatter_process_group
    world_size = pg.size()
    if (
        world_size != 2
        or grad_w.ndim != 2
        or not grad_w.is_contiguous()
        or grad_w.requires_grad
        or grad_w.size(0) % world_size != 0
    ):
        return False
    grad_dtype = grad_w.dtype
    reduce_dtype = group._reduce_dtype or grad_dtype
    if grad_dtype != reduce_dtype or reduce_dtype != group._orig_dtype:
        return False
    prediv, postdiv, rs_op, _ar_op = _get_gradient_divide_factors(
        pg, None, reduce_dtype, group.device.type, group.gradient_divide_factor, group.force_sum_reduction_for_comms
    )
    if rs_op not in (dist.ReduceOp.AVG, dist.ReduceOp.SUM):
        return False
    eff_div = (float(prediv) if prediv is not None else 1.0) * (float(postdiv) if postdiv is not None else 1.0)
    if rs_op == dist.ReduceOp.AVG:
        eff_div *= float(world_size)

    rs_stream = group.comm_ctx.reduce_scatter_stream
    cur_stream = group.device_handle.current_stream()
    rs_in = grad_w.view(-1)
    rs_out_numel = rs_in.numel() // world_size
    # Allocate reduce_output on cur_stream so zero_grad() after AdamWBF16 cannot recycle it via rs_stream
    # while clip_grad_norm_/AdamWBF16 are still reading fp.sharded_param.grad on cur_stream.
    with torch.no_grad():
        reduce_output = group._reduce_scatter_comm.allocate((rs_out_numel,), dtype=reduce_dtype, device=group.device)
    rs_stream.wait_stream(cur_stream)
    grad_w.record_stream(rs_stream)
    reduce_output.record_stream(rs_stream)
    with torch.no_grad(), group.device_handle.stream(rs_stream):
        _div_if_needed(rs_in, prediv)
        group._reduce_scatter_comm(output_tensor=reduce_output, input_tensor=rs_in, group=pg, op=rs_op)
        _div_if_needed(reduce_output, postdiv)
        early_rs_ev = _group_event(group, "_halo_early_rs_ev")
        early_rs_ev.record(rs_stream)
    group._halo_early_rs_state = (reduce_output, early_rs_ev, eff_div)
    return True


class _ShardedTiedEmbedAutogradFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input_ids: torch.Tensor,
        grad_anchor: torch.Tensor,
        group: FSDPParamGroup,
        arena: _SymmTiedEmbedArena,
        n_peer: int,
        padding_idx: int | None,
        embed_scale: float | None,
    ) -> torch.Tensor:
        fp = group.fsdp_params[0]
        half_v, hidden = int(fp.sharded_size[0]), int(fp.sharded_size[1])
        w_shard = fp._sharded_param_data.view(half_v, hidden)
        row_lo = arena.rank * half_v
        row_hi = row_lo + half_v
        flat_ids = input_ids.reshape(-1)
        if not flat_ids.is_contiguous():
            flat_ids = flat_ids.contiguous()
        n_my = int(flat_ids.numel())
        n_max = max(n_my, n_peer)
        dev = w_shard.device
        out = torch.empty((n_my, hidden), device=dev, dtype=w_shard.dtype)
        send_slot = arena.rows_sym[arena.rank, :n_peer]

        cur = torch.cuda.current_stream(dev)
        arena.ev0.record(cur)
        with torch.cuda.stream(arena.p2p_stream):
            arena.p2p_stream.wait_event(arena.ev0)
            arena.ids_hdl.barrier(channel=0)
            arena.ids_peer[arena.rank, :n_my].copy_(flat_ids)
            arena.ids_hdl.barrier(channel=0)
            arena.ev_ids.record(arena.p2p_stream)
        flat_ids.record_stream(arena.p2p_stream)
        cur.wait_event(arena.ev_ids)

        peer_ids = arena.ids_sym[arena.peer, :n_peer]
        scale_f = 1.0 if embed_scale is None else float(embed_scale)
        has_scale = embed_scale is not None
        sharded_embed_gather_kernel[(n_max, 2)](
            w_shard,
            flat_ids,
            peer_ids,
            out,
            send_slot,
            n_my,
            n_peer,
            row_lo,
            row_hi,
            scale_f,
            HAS_SCALE=has_scale,
            H=hidden,
            BLOCK_H=1024,
            num_warps=4,
        )
        arena.ev1.record(cur)
        with torch.cuda.stream(arena.p2p_stream):
            arena.p2p_stream.wait_event(arena.ev1)
            arena.rows_hdl.barrier(channel=0)
            arena.rows_peer[arena.rank, :n_peer].copy_(send_slot)
            arena.rows_hdl.barrier(channel=0)
            arena.ev_rows.record(arena.p2p_stream)
        cur.wait_event(arena.ev_rows)

        sharded_embed_merge_kernel[(n_my,)](
            out,
            arena.rows_sym[arena.peer, :n_my],
            flat_ids,
            n_my,
            row_lo,
            row_hi,
            H=hidden,
            BLOCK_H=1024,
            num_warps=4,
        )
        group._halo_tied_embed_pending = True
        ctx.save_for_backward(input_ids)
        ctx.group = group
        ctx.arena = arena
        ctx.n_peer = n_peer
        ctx.row_lo = row_lo
        ctx.row_hi = row_hi
        ctx.vocab_size = half_v * 2
        ctx.hidden = hidden
        ctx.w_dtype = w_shard.dtype
        ctx.padding_idx = -1 if padding_idx is None else int(padding_idx)
        ctx.has_padding = padding_idx is not None
        ctx.embed_scale = scale_f
        ctx.has_scale = has_scale
        return out.view(*input_ids.shape, hidden)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (input_ids,) = ctx.saved_tensors
        group: FSDPParamGroup = ctx.group
        arena: _SymmTiedEmbedArena = ctx.arena
        group._halo_tied_embed_pending = False
        fp = group.fsdp_params[0]
        if not fp.sharded_param.requires_grad or grad_out is None:
            return None, None, None, None, None, None, None

        hidden = ctx.hidden
        flat_ids = input_ids.reshape(-1)
        if not flat_ids.is_contiguous():
            flat_ids = flat_ids.contiguous()
        flat_g = grad_out.reshape(-1, hidden)
        if flat_g.dtype != ctx.w_dtype or not flat_g.is_contiguous():
            flat_g = flat_g.to(ctx.w_dtype).contiguous()
        n_my = int(flat_ids.numel())
        n_peer = ctx.n_peer

        early = getattr(group, "_halo_early_rs_state", None)
        group._halo_early_rs_state = None
        if early is not None:
            reduce_output, early_rs_ev, eff_div = early
            cur = torch.cuda.current_stream(flat_g.device)
            arena.ev_bwd0.record(cur)
            with torch.cuda.stream(arena.p2p_stream):
                arena.p2p_stream.wait_event(arena.ev_bwd0)
                arena.ids_hdl.barrier(channel=1)
                arena.ids_peer[arena.rank, :n_my].copy_(flat_ids)
                arena.rows_peer[arena.rank, :n_my].copy_(flat_g)
                arena.ids_hdl.barrier(channel=1)
                arena.ev_bwd_p2p.record(arena.p2p_stream)
            flat_ids.record_stream(arena.p2p_stream)
            flat_g.record_stream(arena.p2p_stream)
            cur.wait_event(early_rs_ev)
            cur.wait_event(arena.ev_bwd_p2p)

            all_ids = torch.cat((flat_ids, arena.ids_sym[arena.peer, :n_peer]), dim=0)
            all_g = torch.cat((flat_g, arena.rows_sym[arena.peer, :n_peer]), dim=0)
            in_mine = (all_ids >= ctx.row_lo) & (all_ids < ctx.row_hi)
            if ctx.has_padding:
                in_mine = in_mine & (all_ids != ctx.padding_idx)
            loc_ids = torch.where(in_mine, all_ids - ctx.row_lo, -1)
            order = torch.argsort(loc_ids)
            sorted_loc = loc_ids.index_select(0, order)
            shard_grad_2d = reduce_output.view(fp.sharded_size)
            sparse_embed_add_sorted(
                shard_grad_2d,
                sorted_loc,
                order,
                all_g,
                padding_idx=-1,
                has_padding=True,
                embed_scale=ctx.embed_scale,
                has_scale=ctx.has_scale,
                inv_div=1.0 / eff_div,
            )
            _scatter_reduce_output_to_sharded_grads([fp], (reduce_output.numel(),), reduce_output)
            group._halo_early_rs_done = True
            return None, None, None, None, None, None, None

        # Fallback path (e.g. grad-accum microbatch 0 or HALO_EARLY_TIED_LM_HEAD_RS=0):
        # accumulate onto fp._unsharded_param.grad so standard FSDP2 post_backward reduces it.
        _ensure_deferred_root_unsharded_for_group(group)
        unsharded = fp._unsharded_param
        w_key = tied_embed_weight_key(unsharded)
        stashed_dw = pop_tied_embed_weight_slot(w_key)
        if (
            stashed_dw is not None
            and stashed_dw.is_cuda
            and stashed_dw.is_contiguous()
            and stashed_dw.shape == unsharded.shape
            and stashed_dw.dtype == unsharded.dtype
            and n_my > 0
        ):
            order = torch.argsort(flat_ids)
            sorted_ids = flat_ids.index_select(0, order)
            sparse_embed_add_sorted(
                stashed_dw,
                sorted_ids,
                order,
                flat_g,
                padding_idx=ctx.padding_idx,
                has_padding=ctx.has_padding,
                embed_scale=ctx.embed_scale,
                has_scale=ctx.has_scale,
            )
            grad_w = stashed_dw
        else:
            g_scaled = (flat_g * ctx.embed_scale).to(ctx.w_dtype) if ctx.has_scale else flat_g
            grad_w = torch.ops.aten.embedding_dense_backward(
                g_scaled.view(*input_ids.shape, hidden),
                input_ids,
                ctx.vocab_size,
                ctx.padding_idx,
                False,
            )
            if stashed_dw is not None:
                grad_w = stashed_dw + grad_w
        if unsharded.grad is None:
            unsharded.grad = grad_w
        else:
            unsharded.grad.add_(grad_w)
        return None, None, None, None, None, None, None


def _sharded_tied_embed_forward_hook(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    padding_idx: int | None,
    embed_scale: float | None,
) -> torch.Tensor | None:
    if not _active_deferred_root or not input_ids.is_cuda or not weight.is_cuda:
        return None
    dev_idx = 0 if input_ids.device.index is None else input_ids.device.index
    group = _active_deferred_root.get(dev_idx)
    if group is None or not getattr(group, "_halo_defer_ag", False):
        return None
    fp = group.fsdp_params[0]
    lens = getattr(group, "_halo_expected_embed_lens", None)
    pg = group._all_gather_process_group
    rank = pg.rank()
    n_expected = lens[rank] if lens is not None else -1
    n_peer = lens[1 - rank] if lens is not None else -1
    if (
        group.is_unsharded
        or weight is not fp.sharded_param
        or getattr(group, "_halo_tied_embed_pending", False)
        or lens is None
        or int(input_ids.numel()) != n_expected
    ):
        _ensure_deferred_root_unsharded_for_group(group)
        return None
    w_shard = fp._sharded_param_data
    hidden = int(fp.sharded_size[1])
    arena = _get_symm_embed_arena(pg, w_shard.device, hidden, w_shard.dtype, max(n_expected, n_peer))
    if arena is None:
        _ensure_deferred_root_unsharded_for_group(group)
        return None
    anchor = getattr(group, "_halo_embed_grad_anchor", None)
    if anchor is None or anchor.device != w_shard.device or anchor.dtype != w_shard.dtype:
        anchor = torch.empty(0, device=w_shard.device, dtype=w_shard.dtype, requires_grad=True)
        group._halo_embed_grad_anchor = anchor
    return _ShardedTiedEmbedAutogradFn.apply(input_ids, anchor, group, arena, n_peer, padding_idx, embed_scale)


def _install_deferred_tied_root_embed(
    model: nn.Module, root_group: FSDPParamGroup, embed_mod: nn.Module, lm_head: nn.Module
) -> None:
    global _tied_embed_hooks_registered
    if getattr(root_group, "_halo_tied_embed_installed", False):
        return
    root_group._halo_tied_mods = (embed_mod, lm_head)
    root_group._halo_tied_embed_installed = True
    if not _tied_embed_hooks_registered:
        register_sharded_tied_embed_hooks(
            fwd_hook=_sharded_tied_embed_forward_hook,
            early_rs_hook=_try_early_tied_lm_head_rs,
            trigger_unshard_hook=_trigger_active_deferred_root_unshard,
            ensure_unsharded_hook=_ensure_active_deferred_root_unsharded,
        )
        _tied_embed_hooks_registered = True

    root_state = model._get_fsdp_state()
    orig_pre_forward = root_group.pre_forward
    orig_post_forward = root_group.post_forward

    def deferred_pre_forward(module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        root_state._halo_root_prefetched = False
        can_defer = (
            env_flag("HALO_SHARDED_TIED_EMBED_FWD", True)
            and module.training
            and torch.is_grad_enabled()
            and not torch.are_deterministic_algorithms_enabled()
            and not is_bw()
            and root_group._training_state != TrainingState.PRE_BACKWARD
            and not root_group.is_unsharded
            and root_group._all_gather_result is None
            and _can_sharded_tied_embed_group(root_group)
        )
        if can_defer:
            lens = _resolved_step_sharded_embed_lens()
            if lens is not None and 0 < max(lens) <= _SYMM_EMBED_MAX_TOKENS:
                dev_idx = 0 if root_group.device.index is None else root_group.device.index
                root_group._training_state = TrainingState.FORWARD
                root_group._halo_defer_ag = True
                root_group._halo_defer_triggered = False
                root_group._halo_tied_embed_pending = False
                root_group._halo_early_rs_state = None
                root_group._halo_early_rs_done = False
                root_group._halo_expected_embed_lens = lens
                _active_deferred_root[dev_idx] = root_group
                return _fast_register_post_backward_hook(root_group, args, kwargs)
        root_group._halo_defer_ag = False
        root_group._halo_defer_triggered = False
        root_group._halo_tied_embed_pending = False
        return orig_pre_forward(module, args, kwargs)

    def deferred_post_forward(module: nn.Module, inp, output):
        if getattr(root_group, "_halo_defer_ag", False) and not root_group.is_unsharded:
            root_group._halo_defer_ag = False
            root_group._halo_defer_triggered = False
        return orig_post_forward(module, inp, output)

    def _lm_head_pre_forward(_mod: nn.Module, _args: tuple) -> None:
        _ensure_deferred_root_unsharded_for_group(root_group)

    root_group.pre_forward = deferred_pre_forward
    root_group.post_forward = deferred_post_forward
    lm_head.register_forward_pre_hook(_lm_head_pre_forward, prepend=True)


def _fast_register_post_backward_hook(group: FSDPParamGroup, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """Skip double pytree ``tree_flatten`` when flat kwargs carry no tensor requiring grad (e.g. token IDs/labels)."""
    if not args and isinstance(kwargs, dict):
        flat_no_grad = True
        for v in kwargs.values():
            if isinstance(v, torch.Tensor):
                if v.requires_grad:
                    flat_no_grad = False
                    break
            elif v is not None and not isinstance(v, (int, float, bool, str)):
                flat_no_grad = False
                break
        if flat_no_grad:
            return args, kwargs
    return group._register_post_backward_hook(args, kwargs)


def _classify_flat_kwargs(
    args: tuple, kwargs: dict, device: torch.device, cast_dtype: torch.dtype | None
) -> tuple[bool, bool, bool]:
    """Single-pass check returning ``(all_on_device, needs_fp_cast, any_requires_grad)``; fail-closed on nested inputs."""
    if args or not isinstance(kwargs, dict):
        return False, True, True
    all_on_device = True
    needs_fp_cast = False
    any_requires_grad = False
    for v in kwargs.values():
        if isinstance(v, torch.Tensor):
            if v.device != device:
                all_on_device = False
            if cast_dtype is not None and v.is_floating_point() and v.dtype != cast_dtype:
                needs_fp_cast = True
            if v.requires_grad:
                any_requires_grad = True
        elif v is not None and not isinstance(v, (int, float, bool, str)):
            return False, True, True
    return all_on_device, needs_fp_cast, any_requires_grad


def _install_fast_pre_forward_on_module(module: nn.Module) -> None:
    """Install a fail-closed steady-state fast ``FSDPState._pre_forward`` bypassing redundant pytree/record_function."""
    if not isinstance(module, FSDPModule) or not env_flag("HALO_FAST_FSDP_PRE_FORWARD", True):
        return
    state = module._get_fsdp_state()
    if (
        getattr(state, "_halo_fast_pre_forward_installed", False)
        or len(getattr(state, "_modules", ())) != 1
        or getattr(state, "_pre_forward_hook_handle", None) is None
    ):
        return
    orig_pre_forward = state._pre_forward
    orig_root_pre_forward = state._root_pre_forward

    @disable_if_config_true
    def fast_pre_forward(mod: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        # Fail closed on first-step lazy init, eval/no_grad, activation-checkpoint recompute, profiler, or compile.
        if (
            state._is_root is None
            or not mod.training
            or not torch.is_grad_enabled()
            or is_bw()
            or state._training_state == TrainingState.PRE_BACKWARD
            or compiled_autograd_enabled()
            or torch.autograd._profiler_enabled()
        ):
            state._halo_root_prefetched = False
            return orig_pre_forward(mod, args, kwargs)

        state._halo_root_prefetched = False
        policy = state._mp_policy
        cast_dtype = policy.param_dtype if (policy.cast_forward_inputs and policy.param_dtype) else None
        all_on_device, needs_fp_cast, any_requires_grad = _classify_flat_kwargs(
            args, kwargs, state._device, cast_dtype
        )
        if not all_on_device:
            return orig_pre_forward(mod, args, kwargs)

        state._training_state = TrainingState.FORWARD
        if state._state_ctx.iter_forward_root is None:
            state._state_ctx.iter_forward_root = state
            post_ev = state._state_ctx.post_optim_event
            if post_ev is not None:
                if getattr(state, "_halo_post_optim_waited", None) is not post_ev:
                    state._comm_ctx.all_gather_copy_in_stream.wait_event(post_ev)
                    state._comm_ctx.all_gather_stream.wait_event(post_ev)
                state._state_ctx.post_optim_event = None
                state._halo_post_optim_waited = None
            else:
                cur_stream = state._device_handle.current_stream()
                state._comm_ctx.all_gather_copy_in_stream.wait_stream(cur_stream)
                state._comm_ctx.all_gather_stream.wait_stream(cur_stream)
                state._halo_post_optim_waited = None

        if needs_fp_cast and cast_dtype is not None:
            cast_fn = functools.partial(_cast_fp_tensor, cast_dtype)
            args = _apply_to_tensors(cast_fn, args)
            kwargs = _apply_to_tensors(cast_fn, kwargs)

        group = state._fsdp_param_group
        if group is not None:
            if getattr(group, "_halo_tied_embed_installed", False):
                args, kwargs = group.pre_forward(mod, args, kwargs)
            else:
                group._training_state = TrainingState.FORWARD
                if not group.is_unsharded and group._all_gather_result is None:
                    group.unshard(group.unshard_async_op)
                if group._all_gather_result is not None:
                    group.wait_for_unshard()
                if any_requires_grad:
                    args, kwargs = group._register_post_backward_hook(args, kwargs)

        for fsdp_state in state._states_to_forward_prefetch:
            target_group = fsdp_state._fsdp_param_group
            if target_group is not None and not target_group.is_unsharded and target_group._all_gather_result is None:
                prev_ts = target_group._training_state
                target_group._training_state = TrainingState.FORWARD
                try:
                    target_group.unshard(target_group.unshard_async_op)
                finally:
                    target_group._training_state = prev_ts
        return args, kwargs

    state._pre_forward_hook_handle.remove()
    state._pre_forward_hook_handle = module.register_forward_pre_hook(fast_pre_forward, prepend=True, with_kwargs=True)
    state._pre_forward = fast_pre_forward
    state._halo_orig_root_pre_forward = orig_root_pre_forward
    state._halo_fast_pre_forward_installed = True


def _install_fast_fsdp2_collectives(model: nn.Module) -> None:
    if not torch.cuda.is_available():
        return
    for group in fsdp2_param_groups(model):
        _install_fast_collectives_on_group(group)
    embed_backbone = input_embedding_backbone(model)
    if embed_backbone is not None and embed_backbone is not model and isinstance(embed_backbone, FSDPModule):
        _install_fast_pre_forward_on_module(embed_backbone)
    if isinstance(model, FSDPModule):
        root_group = model._get_fsdp_state()._fsdp_param_group
        lm_head = getattr(model, "lm_head", None)
        embed_mod = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        if (
            root_group is not None
            and len(root_group.fsdp_params) == 1
            and lm_head is not None
            and embed_mod is not None
            and getattr(embed_mod, "weight", None) is getattr(lm_head, "weight", None)
            and getattr(embed_mod, "weight", None) is root_group.fsdp_params[0].sharded_param
        ):
            _install_deferred_tied_root_embed(model, root_group, embed_mod, lm_head)
        _install_fast_pre_forward_on_module(model)


def _direct_forward_unshard(group: FSDPParamGroup) -> None:
    """Direct forward unshard bypassing ``record_function`` and generator ``use_training_state``."""
    prev_ts = group._training_state
    group._training_state = TrainingState.FORWARD
    try:
        group.unshard(group.unshard_async_op)
    finally:
        group._training_state = prev_ts


def prefetch_fsdp2_root(model: nn.Module) -> bool:
    """Queue root FSDP2 group and its forward-prefetch chain ahead of start-of-step host overhead, HoL-free."""
    if not (torch.cuda.is_available() and isinstance(model, FSDPModule)):
        return False
    state = model._get_fsdp_state()
    if getattr(state, "_halo_root_prefetched", False):
        return False
    if not getattr(state, "_is_root", False):
        return False
    if getattr(state._state_ctx, "iter_forward_root", None) is not None:
        return False
    root_group = state._fsdp_param_group
    if (
        root_group is None
        or root_group._training_state != TrainingState.IDLE
        or root_group.is_unsharded
        or root_group._all_gather_result is not None
        or not root_group.fsdp_params
        or root_group.device.type != "cuda"
    ):
        return False
    comm_ctx = root_group.comm_ctx
    cur = torch.cuda.current_stream(root_group.device)
    if (post_ev := state._state_ctx.post_optim_event) is not None:
        comm_ctx.all_gather_copy_in_stream.wait_event(post_ev)
        comm_ctx.all_gather_stream.wait_event(post_ev)
        state._halo_post_optim_waited = post_ev
    else:
        optim_ev = _group_event(state, "_halo_optim_ev")
        optim_ev.record(cur)
        comm_ctx.all_gather_copy_in_stream.wait_event(optim_ev)
        comm_ctx.all_gather_stream.wait_event(optim_ev)
        state._state_ctx.post_optim_event = optim_ev
        state._halo_post_optim_waited = optim_ev

    # 1. Queue Root zero-copy AllGather on ag_stream unless sharded tied embedding will defer it behind final layers.
    skip_root_ag = (
        env_flag("HALO_SHARDED_TIED_EMBED_FWD", True)
        and torch.is_grad_enabled()
        and not torch.are_deterministic_algorithms_enabled()
        and getattr(root_group, "_halo_tied_mods", None) is not None
        and _can_sharded_tied_embed_group(root_group)
    )
    if not skip_root_ag:
        prev_ts = root_group._training_state
        root_group._training_state = TrainingState.FORWARD
        try:
            root_group.unshard(async_op=False)
        finally:
            root_group._training_state = prev_ts

    ahead_states = [
        s
        for s in getattr(state, "_states_to_forward_prefetch", ())
        if (g := getattr(s, "_fsdp_param_group", None)) is not None
        and g.device.type == "cuda"
        and g._training_state == TrainingState.IDLE
        and not g.is_unsharded
        and g._all_gather_result is None
        and g.fsdp_params
    ]
    # 2. Overlap Unit 0's 1-launch copy-in (copy_in_stream) behind Root AG BEFORE queuing
    #    embed_backbone AG on ag_stream (prevents HoL blocking under CUDA_DEVICE_MAX_CONNECTIONS=1).
    for ahead_state in ahead_states:
        ahead_group = ahead_state._fsdp_param_group
        if len(ahead_group.fsdp_params) > 1:
            prepare_fsdp2_copy_in(ahead_group)
    # 3. Queue embed_backbone AG + Unit 0 AG (deferred split-out so Unit 1 copy-in overlaps Unit 0 AG!).
    multi_ahead: list[tuple[object, FSDPParamGroup]] = []
    for ahead_state in ahead_states:
        ahead_group = ahead_state._fsdp_param_group
        _direct_forward_unshard(ahead_group)
        if len(ahead_group.fsdp_params) > 1:
            multi_ahead.append((ahead_state, ahead_group))
    # 4. Overlap Unit 1's 1-launch copy-in (copy_in_stream) behind Unit 0 AG, then unpack Unit 0 on ag_stream
    #    while CPU runs logging/dataloader/BatchRecorder. Leave Unit 1 AG for Unit 0 launch unless opted in,
    #    so begin_fsdp2_step_modality_check's 32B AllReduce never queues behind Unit 1's multi-hundred-MB AG.
    prefetch_unit1_ag = env_flag("HALO_FSDP_PREFETCH_UNIT1_AG", False)
    for ahead_state, ahead_group in multi_ahead:
        next_unit_group = None
        for next_state in getattr(ahead_state, "_states_to_forward_prefetch", ()):
            next_group = getattr(next_state, "_fsdp_param_group", None)
            if (
                next_group is not None
                and next_group.device.type == "cuda"
                and next_group._training_state == TrainingState.IDLE
                and not next_group.is_unsharded
                and next_group._all_gather_result is None
                and len(next_group.fsdp_params) > 1
            ):
                prepare_fsdp2_copy_in(next_group)
                next_unit_group = next_group
                break
        _queue_async_split_out(ahead_group)
        if prefetch_unit1_ag and next_unit_group is not None:
            _direct_forward_unshard(next_unit_group)
    if getattr(state, "_halo_fast_pre_forward_installed", False) or getattr(
        root_group, "_halo_tied_embed_installed", False
    ):
        state._halo_root_prefetched = True
    return True


def _discard_copy_in_state(group: FSDPParamGroup) -> None:
    pre = getattr(group, "_halo_copy_in_state", None)
    if pre is not None:
        group._halo_copy_in_state = None
        group.device_handle.current_stream().wait_event(pre[2])


def cancel_fsdp2_root_prefetch(model: nn.Module) -> None:
    """Cleanly reshard speculatively prefetched root and forward-prefetch groups (e.g. empty batch or early stop)."""
    if not isinstance(model, FSDPModule):
        return
    state = model._get_fsdp_state()
    state._halo_root_prefetched = False
    state._halo_post_optim_waited = None
    groups = [state._fsdp_param_group]
    for ahead_state in getattr(state, "_states_to_forward_prefetch", ()):
        groups.append(getattr(ahead_state, "_fsdp_param_group", None))
        for next_state in getattr(ahead_state, "_states_to_forward_prefetch", ()):
            groups.append(getattr(next_state, "_fsdp_param_group", None))
    for group in groups:
        if group is None:
            continue
        _clear_deferred_tied_root_state(group)
        _discard_copy_in_state(group)
        if group._all_gather_result is not None:
            group.wait_for_unshard()
        if group.is_unsharded:
            with group.use_training_state(TrainingState.IDLE):
                group.reshard()
    if hasattr(state, "_state_ctx"):
        state._state_ctx.post_optim_event = None


def reshard_fsdp2_modules(model: nn.Module) -> None:
    """Re-register every FSDP2 module's sharded DTensor params before a state-dict API call (per-rank). An eval forward
    leaves the transient unsharded params registered: ``get_optimizer_state_dict`` maps params by identity
    (``KeyError: 0``) and ``set_model_state_dict`` would write into buffers the next unshard discards."""
    invalidate_gemma4_cudagraphs(model)
    clear_precomputed_l2_norm_sq()
    clear_tied_embed_grad_slots()
    for group in fsdp2_param_groups(model):
        _clear_deferred_tied_root_state(group)
        _discard_copy_in_state(group)
        if group._all_gather_result is not None:
            group.wait_for_unshard()
        group._training_state = TrainingState.IDLE
        group._halo_last_bwd_event = None
        group._halo_unsharded_inited = False
        group._halo_aligned_ag_ok_key = None
    if isinstance(model, FSDPModule):
        state = model._get_fsdp_state()
        state._halo_root_prefetched = False
        state._halo_post_optim_waited = None
        if hasattr(state, "_state_ctx"):
            state._state_ctx.post_optim_event = None
    for module in fsdp2_modules(model):
        module.reshard()


def install_root_rs_grad_norm_overlap(
    model: nn.Module,
    expert_params: Sequence[nn.Parameter],
    ready_dense_params: Sequence[nn.Parameter] = (),
) -> bool:
    """Overlap uncached expert and non-root dense L2 grad-norms on the compute stream with root FSDP2 ReduceScatter."""
    if not (torch.cuda.is_available() and env_flag("HALO_OVERLAP_RS_GRAD_NORM", True)):
        return False
    if torch.are_deterministic_algorithms_enabled():
        return False
    if not isinstance(model, FSDPModule):
        return False
    root_group = model._get_fsdp_state()._fsdp_param_group
    if root_group is None:
        return False
    embed_backbone = input_embedding_backbone(model)
    backbone_group = (
        embed_backbone._get_fsdp_state()._fsdp_param_group
        if embed_backbone is not None and embed_backbone is not model and isinstance(embed_backbone, FSDPModule)
        else None
    )
    if backbone_group is root_group:
        backbone_group = None
    root_param_ids = {id(fp.sharded_param) for fp in root_group.fsdp_params}
    tracked_experts = tuple(p for p in expert_params if p is not None and p.requires_grad)
    expert_id_set = {id(p) for p in tracked_experts}
    tracked_dense = tuple(
        p
        for p in ready_dense_params
        if p is not None and p.requires_grad and id(p) not in root_param_ids and id(p) not in expert_id_set
    )
    if (not tracked_experts and not tracked_dense) or getattr(root_group, "_halo_rs_grad_norm_hooked", False):
        return False
    orig_post_backward = root_group.post_backward

    def _post_backward_with_expert_l2(*unused) -> None:
        should_overlap = (
            root_group.reduce_grads and root_group.is_unsharded and not torch.are_deterministic_algorithms_enabled()
        )
        # Flush small embed_backbone (e.g. final_norm 5.6KB) before Root's 4.6ms ReduceScatter
        # so it never tacks an exposed ReduceScatter onto the tail after Root completes.
        if (
            should_overlap
            and backbone_group is not None
            and backbone_group.reduce_grads
            and backbone_group.is_unsharded
            and backbone_group._training_state != TrainingState.POST_BACKWARD
        ):
            backbone_group.post_backward()
        prev_post_ev = getattr(root_group.comm_ctx, "_halo_post_reduce_event", None)
        if prev_post_ev is None:
            prev_rs = getattr(root_group.comm_ctx, "reduce_scatter_state", None)
            prev_post_ev = prev_rs.event if prev_rs is not None else None
        early_rs_done = getattr(root_group, "_halo_early_rs_done", False)
        orig_post_backward(*unused)
        if not should_overlap:
            return
        rs_state = getattr(root_group.comm_ctx, "reduce_scatter_state", None)
        if rs_state is None and not early_rs_done:
            return
        if early_rs_done:
            root_ready: list[torch.Tensor] = []
            for fp in root_group.fsdp_params:
                g = fp.sharded_param.grad
                if g is None:
                    continue
                local = g._local_tensor if isinstance(g, DTensor) else g
                if local.is_cuda:
                    root_ready.append(local)
            if root_ready:
                precompute_missing_l2_norm_sq(root_ready, device=root_ready[0].device)
        if prev_post_ev is not None:
            # Wait for Unit 0 and embed_backbone post-reduce writes on reduce_scatter_stream
            # before reading their sharded grads on the compute stream behind Root RS.
            root_group.device_handle.current_stream().wait_event(prev_post_ev)
        pending: list[torch.Tensor] = []
        if tracked_experts:
            exp_grads = [p.grad for p in tracked_experts if p.grad is not None and p.grad.is_cuda]
            if len(exp_grads) == len(tracked_experts):
                pending.extend(exp_grads)
        for p in tracked_dense:
            g = p.grad
            if g is None:
                continue
            local = g._local_tensor if isinstance(g, DTensor) else g
            if local.is_cuda:
                pending.append(local)
        if pending:
            precompute_missing_l2_norm_sq(pending, device=pending[0].device)

    root_group.post_backward = _post_backward_with_expert_l2
    root_group._halo_rs_grad_norm_hooked = True
    return True


def fsdp2_param_groups(model: nn.Module) -> list[FSDPParamGroup]:
    """Each ``fully_shard`` module's parameter group, once each (a multi-layer unit's layers share one)."""
    groups = (module._get_fsdp_state()._fsdp_param_group for module in fsdp2_modules(model))
    return list({id(group): group for group in groups if group is not None}.values())


def _holds_unsharded_grad(group: FSDPParamGroup) -> bool:
    """Whether a parameter of ``group`` holds a gradient FSDP2 has not reduce-scattered onto its shard: autograd's
    on the unsharded parameter, or the accumulator a ``set_requires_gradient_sync(False)`` microstep keeps."""
    for fsdp_param in group.fsdp_params:
        unsharded = getattr(fsdp_param, "_unsharded_param", None)
        if unsharded is not None and (unsharded.grad is not None or fsdp_param.unsharded_accumulated_grad is not None):
            return True
    return False


def has_pending_fsdp2_post_backward(groups: list[FSDPParamGroup]) -> bool:
    """Whether any FSDP2 group still holds an unsharded parameter or unreduced gradient."""
    return any(group.is_unsharded or _holds_unsharded_grad(group) for group in groups)


def finish_and_verify_fsdp2_post_backward(groups: list[FSDPParamGroup]) -> int:
    """Single-pass post-backward completion and verification over ``groups``."""
    if not has_pending_fsdp2_post_backward(groups):
        return 0
    reduced = complete_fsdp2_post_backward(groups)
    reject_unfinished_fsdp2_backward(groups)
    return reduced


def complete_fsdp2_post_backward(groups: list[FSDPParamGroup]) -> int:
    """COLLECTIVE where a group reduces: run FSDP2's post-backward on every group a finished backward left gathered or
    holding an unsharded gradient, then make the current stream wait on the reductions; returns how many
    reduce-scattered. Which groups reduce follows rank-local gradient state, so every rank must run each layer equally
    often per backward. A one-module group whose hooks run inside a reentrant checkpoint (a nested group inside a
    checkpointed layer, or a module whose call the checkpoint wraps) and which runs K>1 times in one backward gets
    FSDP2's post-backward hook in only one recompute. The others find it PRE_BACKWARD, re-gather it and accumulate into
    the unsharded gradient, and the root's final callback skips it as POST_BACKWARD: K-1 contributions never reach the
    sharded gradient, and the gathered params outlive the optimizer step. transformers' ``GradientCheckpointingLayer``
    checkpoints ``forward``, inside its own group's hooks, so each of its forwards is hooked. A multi-layer unit's group
    is finished by the callback's later visit. Since ``post_backward`` is idempotent and honours the window flags, this
    is a no-op wherever every forward was hooked."""
    pending = [group for group in groups if group.is_unsharded or _holds_unsharded_grad(group)]
    busy = [
        f"{group!r}: {group._training_state.name}" for group in pending if group._training_state != TrainingState.IDLE
    ]
    if busy:
        raise RuntimeError(
            f"complete_fsdp2_post_backward ran while FSDP2 groups were mid-pass ({busy[:4]}): it finishes a "
            f"backward whose root final callback has already run, never one in flight."
        )
    reducing = [group for group in pending if group.reduce_grads and _holds_unsharded_grad(group)]
    for group in pending:
        with group.use_training_state(TrainingState.IDLE):
            group.post_backward()
    # The root final callback's tail: each group's reduce and HSDP all-reduce, then the last reduce-scatter,
    # whose input buffer stays referenced until the stream has consumed it.
    for group in pending:
        group.finalize_backward()
    for comm_ctx in {id(group.comm_ctx): group.comm_ctx for group in pending}.values():
        reduce_scatter = comm_ctx.reduce_scatter_state
        if reduce_scatter is None:
            continue
        if reduce_scatter.event is not None:
            comm_ctx.device_handle.current_stream().wait_event(reduce_scatter.event)
        comm_ctx.reduce_scatter_state = None
    return len(reducing)


def reject_unfinished_fsdp2_backward(groups: list[FSDPParamGroup]) -> None:
    """Raise if a group's post-backward is undone after :func:`complete_fsdp2_post_backward`: an unreduced gradient is
    missing from what the clip and optimizer read, and a group left gathered feeds the next forward params the step
    never reached. Rank-local, so a leftover on some ranks raises there while peers wait in the next collective."""
    unreduced = [repr(group) for group in groups if group.reduce_grads and _holds_unsharded_grad(group)]
    gathered = [repr(group) for group in groups if group.reshard_after_backward and group.is_unsharded]
    if not unreduced and not gathered:
        return
    raise RuntimeError(
        f"FSDP2 post-backward left undone after complete_fsdp2_post_backward: {len(unreduced)} group(s) still "
        f"hold an unreduced gradient {unreduced[:4]} and {len(gathered)} armed to reshard are still gathered "
        f"{gathered[:4]}. Training on would step sharded gradients missing those contributions. Either a "
        f"backward ran outside the trainer's training_step, or the FSDP2 internals the completion drives "
        f"(FSDPParamGroup.post_backward and the unsharded gradients it reduces) changed in torch "
        f"{torch.__version__}."
    )
