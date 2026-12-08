"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from liger_kernel.ops import fused_linear_cross_entropy as _liger_flce_ops
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils

from halo.env import env_flag
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.kernels.masked_softcap_ce import fused_masked_softcap_ce
from halo.kernels.tied_embed_grad import ensure_tied_lm_head_unsharded
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    if skip_logits and transform.vocab_size is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy cannot reproduce the head of {type(model).__name__} "
            f"({transform}): the fused loss contracts the hidden states with lm_head.weight directly, "
            f"so a vocabulary cut would be dropped. Set fused_linear_cross_entropy: false "
            f"in liger_kernel_config."
        )
    return skip_logits, transform


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


# Bound FLCE's transient logits buffer to 2 GiB (4096 rows at V=262k bf16) instead of Liger's default
# ``chunk_mem_const=1``, which splits large-vocab heads into ~64 tiny GEMMs and re-streams ``lm_head.weight`` 64x.
_FLCE_CHUNK_BUDGET_BYTES = 2 * 1024 * 1024 * 1024
_FLCE_TIGHT_VRAM_THRESHOLD_BYTES = 6 * 1024 * 1024 * 1024
_FLCE_MIN_TIGHT_BUDGET_BYTES = 256 * 1024 * 1024
_FLCE_MAX_FUSED_SIZE = 32768
_SYNC_FREE_FLCE_ATTR = "_halo_sync_free_flce_backward"
_valid_idx_streams: dict[int, torch.cuda.Stream] = {}
_valid_idx_in_slots: dict[int, list] = {}
_valid_idx_out_slots: dict[int, list[list]] = {}
_cache_name_cache: dict[tuple[type, object], str] = {}


def _cached_cache_name(backbone: nn.Module) -> str:
    """Resolve ``backbone.forward``'s cache kwarg once per (class, function) instead of calling inspect.signature per step."""
    fwd = backbone.forward
    key = (type(backbone), getattr(fwd, "__func__", fwd))
    name = _cache_name_cache.get(key)
    if name is None:
        name = resolve_cache_name(fwd)
        _cache_name_cache[key] = name
    return name


def _start_async_valid_idx_d2h(t_src: torch.Tensor) -> tuple[int, int, torch.cuda.Event] | None:
    """Kick off a tiny non-blocking D2H copy of labels on a side stream before backbone forward runs."""
    if not t_src.is_cuda or t_src.numel() == 0 or torch.cuda.is_current_stream_capturing():
        return None
    flat = t_src.reshape(-1)
    n = flat.numel()
    dev = flat.device
    dev_idx = 0 if dev.index is None else dev.index
    side = _valid_idx_streams.get(dev_idx)
    if side is None:
        side = torch.cuda.Stream(device=dev)
        _valid_idx_streams[dev_idx] = side
    slot = _valid_idx_in_slots.get(dev_idx)
    if slot is not None and slot[0] is not None:
        slot[0].synchronize()
        slot[0] = None
    if slot is None or slot[1].numel() < n or slot[1].dtype != flat.dtype:
        cap = max(2048, ((n + 1023) // 1024) * 1024)
        ready_ev = slot[2] if slot is not None else torch.cuda.Event()
        done_ev = slot[3] if slot is not None else torch.cuda.Event()
        slot = [None, torch.empty(cap, dtype=flat.dtype, pin_memory=True), ready_ev, done_ev]
        _valid_idx_in_slots[dev_idx] = slot
    ready_ev = slot[2]
    done_ev = slot[3]
    cur = torch.cuda.current_stream(dev)
    ready_ev.record(cur)
    with torch.cuda.stream(side):
        side.wait_event(ready_ev)
        slot[1][:n].copy_(flat, non_blocking=True)
        done_ev.record(side)
    flat.record_stream(side)
    slot[0] = done_ev
    return dev_idx, n, done_ev


def _finish_async_valid_idx_d2h(
    pending: tuple[int, int, torch.cuda.Event],
    ignore_index: int,
    device: torch.device,
) -> torch.Tensor:
    """Wait on the side-stream label D2H (already finished during backbone forward), compute valid_idx on CPU, and H2D."""
    dev_idx, n, done_ev = pending
    done_ev.synchronize()
    slot = _valid_idx_in_slots[dev_idx]
    slot[0] = None
    idx_cpu = torch.nonzero(slot[1][:n] != ignore_index, as_tuple=False).squeeze(-1)
    n_valid = idx_cpu.numel()
    if n_valid == 0:
        return torch.empty((0,), device=device, dtype=torch.long)
    out_dev_idx = 0 if device.index is None else device.index
    out_pool = _valid_idx_out_slots.setdefault(out_dev_idx, [])
    chosen = None
    for i, entry in enumerate(out_pool):
        if entry[0] is None or entry[0].query():
            chosen = out_pool.pop(i)
            out_pool.append(chosen)
            break
    if chosen is None:
        if len(out_pool) < 4:
            cap = max(2048, ((n_valid + 1023) // 1024) * 1024)
            chosen = [None, torch.empty(cap, dtype=torch.long, pin_memory=True)]
            out_pool.append(chosen)
        else:
            chosen = out_pool.pop(0)
            chosen[0].synchronize()
            out_pool.append(chosen)
    if chosen[1].numel() < n_valid:
        if chosen[0] is not None:
            chosen[0].synchronize()
        cap = max(2048, ((n_valid + 1023) // 1024) * 1024)
        chosen[1] = torch.empty(cap, dtype=torch.long, pin_memory=True)
    chosen[1][:n_valid].copy_(idx_cpu)
    valid_dev = chosen[1][:n_valid].to(device=device, non_blocking=True)
    ev = chosen[0]
    if ev is None:
        ev = torch.cuda.Event()
        chosen[0] = ev
    ev.record(torch.cuda.current_stream(device))
    return valid_dev


@triton.jit
def _element_mul_if_not_one_kernel(
    x_ptr,
    x_stride,
    grad_output_ptr,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """Scale rows of ``x_ptr`` in-place by scalar ``*grad_output_ptr`` unless that scalar equals 1.0."""
    grad_output = tl.load(grad_output_ptr)
    if grad_output == 1.0:
        return
    program_id = tl.program_id(0).to(tl.int64)
    row_ptr = x_ptr + program_id * x_stride
    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        block = tl.load(row_ptr + offsets, mask=mask)
        tl.store(row_ptr + offsets, block * grad_output, mask=mask)


def _install_sync_free_flce_backward() -> None:
    """Replace upstream Liger's host-syncing ``torch.equal(grad_output, 1.0)`` check with an on-device guard."""
    if not env_flag("HALO_SYNC_FREE_FLCE_BWD", True):
        return
    orig = _liger_flce_ops.fused_linear_cross_entropy_backward
    if getattr(orig, _SYNC_FREE_FLCE_ATTR, False):
        return

    @functools.wraps(orig)
    def sync_free_flce_backward(grad_output, grad_input, grad_weight, grad_bias):
        if grad_input is None or not grad_input.is_cuda or grad_output.numel() != 1:
            return orig(grad_output, grad_input, grad_weight, grad_bias)
        _bt, hidden = grad_input.shape
        block_size = min(_FLCE_MAX_FUSED_SIZE, triton.next_power_of_2(hidden))
        _element_mul_if_not_one_kernel[(grad_input.shape[0],)](
            grad_input,
            grad_input.stride(-2),
            grad_output,
            hidden,
            BLOCK_SIZE=block_size,
            num_warps=32,
        )
        if grad_weight is not None:
            _element_mul_if_not_one_kernel[(grad_weight.shape[0],)](
                grad_weight,
                grad_weight.stride(-2),
                grad_output,
                grad_weight.shape[1],
                BLOCK_SIZE=block_size,
                num_warps=32,
            )
        if grad_bias is not None:
            _element_mul_if_not_one_kernel[(grad_bias.shape[0],)](
                grad_bias,
                grad_bias.stride(-1),
                grad_output,
                1,
                BLOCK_SIZE=1,
                num_warps=1,
            )
        return grad_input, grad_weight, grad_bias

    setattr(sync_free_flce_backward, _SYNC_FREE_FLCE_ATTR, True)
    _liger_flce_ops.fused_linear_cross_entropy_backward = sync_free_flce_backward


def _flce_chunk_mem_const(
    num_tokens: int,
    hidden_size: int,
    vocab_size: int,
    element_size: int,
    budget_bytes: int = _FLCE_CHUNK_BUDGET_BYTES,
) -> int:
    """``chunk_mem_const`` for ``liger_fused_linear_cross_entropy`` targeting up to ``budget_bytes`` of
    transient logits, eliminating small-chunk weight re-streaming on wide vocabularies."""
    target_rows = max(256, budget_bytes // max(1, vocab_size * max(1, element_size)))
    eff_rows = min(max(1, num_tokens), target_rows)
    desired_chunks = max(1, math.ceil(num_tokens / eff_rows))
    return max(1, math.ceil(vocab_size / max(1, hidden_size * desired_chunks)))


def _cuda_flce_chunk_budget_bytes(device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return _FLCE_CHUNK_BUDGET_BYTES
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes >= _FLCE_TIGHT_VRAM_THRESHOLD_BYTES:
        return _FLCE_CHUNK_BUDGET_BYTES
    return max(_FLCE_MIN_TIGHT_BUDGET_BYTES, min(_FLCE_CHUNK_BUDGET_BYTES, free_bytes // 3))


def _fused_causal_lm_loss(
    model: nn.Module,
    transform,
    hidden_states: torch.Tensor,
    labels,
    shift_labels,
    kwargs: dict,
    *,
    valid_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, the logit scale folded onto them."""
    if getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if (
        fused_hidden_states.is_cuda
        and model.lm_head.weight.is_cuda
        and env_flag("HALO_MASKED_SOFTCAP_CE", True)
        and not kwargs.get("label_smoothing", 0.0)
        and kwargs.get("reduction", "mean") == "mean"
        and kwargs.get("z_loss_weight", 0.0) == 0.0
        and kwargs.get("lse_square_scale", 0.0) == 0.0
    ):
        loss, token_accuracy = fused_masked_softcap_ce(
            fused_hidden_states,
            model.lm_head.weight,
            labels=labels,
            shift_labels=shift_labels,
            logit_scale=transform.logit_scale,
            softcap=transform.softcap,
            ignore_index=kwargs.get("ignore_index", LABEL_IGNORE_INDEX),
            num_items_in_batch=kwargs.get("num_items_in_batch"),
            valid_idx=valid_idx,
        )
        return loss, token_accuracy
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    vocab_size, hidden_size = model.lm_head.weight.shape
    num_tokens = fused_hidden_states.numel() // hidden_size
    if fused_hidden_states.is_cuda and env_flag("HALO_SYNC_FREE_FLCE_BWD", True):
        _install_sync_free_flce_backward()
    loss_kwargs = dict(kwargs)
    loss_kwargs.setdefault(
        "chunk_mem_const",
        _flce_chunk_mem_const(
            num_tokens,
            hidden_size,
            vocab_size,
            fused_hidden_states.element_size(),
            budget_bytes=_cuda_flce_chunk_budget_bytes(fused_hidden_states.device),
        ),
    )
    result = LigerForCausalLMLoss(
        hidden_states=fused_hidden_states,
        lm_head_weight=model.lm_head.weight,
        labels=labels,
        shift_labels=shift_labels,
        # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
        hidden_size=hidden_size,
        final_logit_softcapping=transform.softcap,
        **loss_kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def build_lce_forward(router_aux_loss_in_head: bool = False, fp32_logits: bool = False) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform. A logit scale folds onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``), bit-exact in bf16 for power-of-two scales, and a softcap passes through to
    ``LigerForCausalLMLoss``; a vocabulary cut is refused. ``router_aux_loss_in_head`` refuses ``output_router_logits``,
    since nothing would add that term to the objective. ``fp32_logits`` casts the logits of a forward that returns them,
    as the family's own head does. The backbone takes and returns the cache under the name its forward declares, since
    remote code keeps the legacy one."""

    @takes_legacy_cache_names
    def lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        pending_valid_idx = None
        if (
            skip_logits
            and env_flag("HALO_MASKED_SOFTCAP_CE", True)
            and env_flag("HALO_ASYNC_MASKED_CE_IDX", True)
            and isinstance(logits_to_keep, int)
            and logits_to_keep == 0
            and not kwargs.get("label_smoothing", 0.0)
            and kwargs.get("reduction", "mean") == "mean"
            and kwargs.get("z_loss_weight", 0.0) == 0.0
            and kwargs.get("lse_square_scale", 0.0) == 0.0
        ):
            t_src = (
                shift_labels
                if shift_labels is not None
                else (labels[:, 1:] if labels is not None and labels.ndim == 2 and labels.shape[1] > 1 else None)
            )
            if t_src is not None:
                pending_valid_idx = _start_async_valid_idx_d2h(t_src)

        cache_name = _cached_cache_name(self.model)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **kwargs,
        )

        seq_source = input_ids if input_ids is not None else inputs_embeds
        if seq_source is None or outputs.last_hidden_state.shape[1] == seq_source.shape[1]:
            slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        else:
            kept_hidden_states = outputs.last_hidden_state
        logits = loss = token_accuracy = None
        ensure_tied_lm_head_unsharded()
        if skip_logits:
            precomputed_valid_idx = None
            if pending_valid_idx is not None:
                shape_matches = kept_hidden_states.dim() == 3 and (
                    (
                        shift_labels is not None
                        and shift_labels.numel() == kept_hidden_states.shape[0] * kept_hidden_states.shape[1]
                    )
                    or (labels is not None and kept_hidden_states.shape[:2] == labels.shape[:2])
                )
                if shape_matches and kept_hidden_states.is_cuda:
                    precomputed_valid_idx = _finish_async_valid_idx_d2h(
                        pending_valid_idx,
                        kwargs.get("ignore_index", LABEL_IGNORE_INDEX),
                        kept_hidden_states.device,
                    )
                else:
                    pending_valid_idx[2].synchronize()
                    _valid_idx_in_slots[pending_valid_idx[0]][0] = None
            loss, token_accuracy = _fused_causal_lm_loss(
                self,
                transform,
                kept_hidden_states,
                labels,
                shift_labels,
                kwargs,
                valid_idx=precomputed_valid_idx,
            )
        else:
            logits = transform.project(self.lm_head, kept_hidden_states)
            if fp32_logits:
                logits = logits.float()
            if labels is not None or shift_labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **kwargs
                )

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    return lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored), through Liger's fused linear cross-entropy: a loop over row chunks,
    each a head GEMM and a Triton cross-entropy kernel that writes the gradients in the forward, so no ``[N, V]`` logits
    plane exists. A logit scale needs a bias-free head; the softcap runs in the cross-entropy kernel. ``frozen_head``
    leaves the head out of the graph, as Liger keys the weight gradient on the weight's ``requires_grad``."""
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    if fused_hidden.is_cuda:
        _install_sync_free_flce_backward()
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
        chunk_mem_const=_flce_chunk_mem_const(
            fused_hidden.shape[0],
            weight.shape[1],
            weight.shape[0],
            fused_hidden.element_size(),
            budget_bytes=_cuda_flce_chunk_budget_bytes(fused_hidden.device),
        ),
    )
    return result.loss, result.predicted_tokens


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score
