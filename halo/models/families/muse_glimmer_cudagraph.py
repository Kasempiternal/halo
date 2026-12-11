"""1-GPU static-shape 2-graph (forward + checkpointed backward) CUDA Graph capture for Muse Glimmer text backbones.

Preserves honest gradient checkpointing (both ``use_reentrant=False`` and ``use_reentrant=True``), ``ga=2`` grad
accumulation, ``set_to_none=True``, ``eval()``/``no_grad()``, multi-forward safety, hook safety, and OOM fallback."""

from __future__ import annotations

import functools
import gc
import logging
import os
import warnings
import weakref
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass

import torch
import torch.nn as nn

from halo.env import env_flag

logger = logging.getLogger(__name__)

_CG_STATE_ATTR = "_halo_muse_glimmer_cg_state"
_UNPACKED_ARANGE_ATTR = "_halo_unpacked_arange"
_MAX_CG_TOKENS = 16384
_MIN_CG_HEADROOM_BYTES = 4 * 1024 * 1024 * 1024
_HARMLESS_CG_KWARGS: dict[str, tuple[object, ...]] = {
    "return_dict": (True, None),
    "output_attentions": (False, None),
    "output_hidden_states": (False, None),
    "cache_position": (None,),
    "skip_logits": (True, False, None),
    "return_token_accuracy": (True, False, None),
    "use_token_scaling": (False, None),
    "mm_encoder_outputs": (None,),
}


def muse_glimmer_cuda_graph_enabled() -> bool:
    return env_flag("HALO_MUSE_GLIMMER_CUDA_GRAPH", True) and not torch.are_deterministic_algorithms_enabled()


def _has_disallowed_module_hooks(module: nn.Module | None, *, allow_embed_input_grad_hook: bool = False) -> bool:
    if module is None:
        return False
    if module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks:
        return True
    if not module._forward_hooks:
        return False
    if not allow_embed_input_grad_hook:
        return True
    return any(
        getattr(hook, "__name__", "") not in {"make_inputs_require_grad", "make_inputs_require_grads"}
        for hook in module._forward_hooks.values()
    )


def _param_has_hooks(param: nn.Parameter) -> bool:
    return bool(getattr(param, "_backward_hooks", None) or getattr(param, "_post_accumulate_grad_hooks", None))


def _collect_peft_modules(lm: nn.Module) -> tuple[nn.Module, ...]:
    return tuple(
        sub
        for sub in lm.modules()
        if hasattr(sub, "merged") and isinstance(getattr(sub, "disable_adapters", None), bool)
    )


def _peft_state_snapshot(peft_modules: tuple[nn.Module, ...]) -> tuple[tuple[bool, tuple, bool], ...]:
    snap: list[tuple[bool, tuple, bool]] = []
    for m in peft_modules:
        active = getattr(m, "active_adapters", ())
        if callable(active):
            active = active()
        snap.append((bool(getattr(m, "disable_adapters", False)), tuple(active or ()), bool(getattr(m, "merged", False))))
    return tuple(snap)


def _language_model(model: nn.Module) -> nn.Module | None:
    inner = getattr(model, "model", None)
    if inner is None:
        return None
    return getattr(inner, "language_model", inner)


def _uses_non_reentrant_checkpoint(fn: object, _seen: set[int] | None = None) -> bool:
    """True when a gradient-checkpointing callable (including ``__wrapped__`` wrappers) binds ``use_reentrant=False``."""
    if fn is None:
        return False
    seen = set() if _seen is None else _seen
    if id(fn) in seen:
        return False
    seen.add(id(fn))
    if isinstance(fn, functools.partial):
        if fn.keywords and fn.keywords.get("use_reentrant") is False:
            return True
        return _uses_non_reentrant_checkpoint(fn.func, seen)
    wrapped = getattr(fn, "__wrapped__", None)
    if wrapped is not None:
        return _uses_non_reentrant_checkpoint(wrapped, seen)
    return False


def _backbone_is_graph_safe(model: nn.Module) -> tuple[bool, list[nn.Parameter], bool]:
    """Verify single-GPU, plain-parameter, hook-free Muse Glimmer text backbone.

    Returns ``(safe, trainable_params, has_dropout)``. When ``has_dropout`` is ``True`` (e.g. LoRA dropout), capture
    is permitted only when every checkpointed module uses ``use_reentrant=False`` so PyTorch's native Philox RNG
    offset preservation keeps ``preserve_rng_state=True`` bit-exact across CUDA Graph replays.
    """
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        return False, [], False
    lm = _language_model(model)
    if lm is None or not hasattr(lm, "layers"):
        return False, [], False
    if _has_disallowed_module_hooks(model.model) or _has_disallowed_module_hooks(lm):
        return False, [], False
    cfg = getattr(lm, "config", None)
    if float(getattr(cfg, "attention_dropout", 0.0) or 0.0) > 0.0:
        return False, [], False

    allowed_embed_mods: set[nn.Module] = set()
    embed_tokens = getattr(lm, "embed_tokens", None)
    if isinstance(embed_tokens, nn.Module):
        allowed_embed_mods.add(embed_tokens)
    get_in_emb = getattr(model, "get_input_embeddings", None)
    if callable(get_in_emb):
        with suppress(Exception):
            emb = get_in_emb()
            if isinstance(emb, nn.Module):
                allowed_embed_mods.add(emb)

    has_dropout = False
    has_reentrant_gc = False
    for sub in lm.modules():
        if _has_disallowed_module_hooks(sub, allow_embed_input_grad_hook=(sub in allowed_embed_mods)):
            return False, [], False
        if isinstance(sub, nn.Dropout) and float(getattr(sub, "p", 0.0)) > 0.0:
            has_dropout = True
        if getattr(sub, "gradient_checkpointing", False):
            gc_fn = getattr(sub, "_gradient_checkpointing_func", None)
            if not _uses_non_reentrant_checkpoint(gc_fn):
                has_reentrant_gc = True

    if has_dropout and has_reentrant_gc:
        return False, [], False

    trainable: list[nn.Parameter] = []
    for p in lm.parameters():
        if not p.requires_grad:
            continue
        if type(p) is not nn.Parameter or not p.is_cuda or _param_has_hooks(p):
            return False, [], False
        trainable.append(p)
    if not trainable:
        return False, [], False
    return True, trainable, has_dropout


@contextmanager
def _checkpoint_preserve_rng_false(lm: nn.Module):
    """Temporarily pass ``preserve_rng_state=False`` on checkpoints during capture (zero-dropout verified)."""
    saved: list[tuple[nn.Module, object]] = []
    try:
        for module in lm.modules():
            fn = getattr(module, "_gradient_checkpointing_func", None)
            if fn is None:
                continue
            saved.append((module, fn))

            def _make_no_rng(inner_fn):
                def _wrapped(function, *args, **kwargs):
                    kwargs["preserve_rng_state"] = False
                    return inner_fn(function, *args, **kwargs)

                return _wrapped

            module._gradient_checkpointing_func = _make_no_rng(fn)
        yield
    finally:
        for module, fn in saved:
            module._gradient_checkpointing_func = fn


class _PendingToken:
    """Lifetime sentinel held on autograd ``ctx`` to release ``pending_backward`` if ``.backward()`` is skipped."""

    __slots__ = ("__weakref__",)


def _clear_pending_backward(entry: _CapturedBackbone) -> None:
    entry.pending_backward = False


@dataclass
class _CapturedBackbone:
    key: tuple
    device: torch.device
    pool: object
    fwd_graph: torch.cuda.CUDAGraph
    bwd_graph: torch.cuda.CUDAGraph
    s_input_ids: torch.Tensor
    s_position_ids: torch.Tensor | None
    s_hidden: torch.Tensor
    s_d_hidden: torch.Tensor
    lm: nn.Module
    trainable: list[nn.Parameter]
    param_ptrs: tuple[int, ...]
    s_grads: list[torch.Tensor]
    out_grads: list[torch.Tensor]
    peft_modules: tuple[nn.Module, ...] = ()
    peft_state: tuple[tuple[bool, tuple, bool], ...] = ()
    pending_backward: bool = False

    def ptrs_match(self) -> bool:
        if not all(
            p.requires_grad and p.data_ptr() == ptr and not _param_has_hooks(p)
            for p, ptr in zip(self.trainable, self.param_ptrs, strict=True)
        ):
            return False
        if sum(1 for p in self.lm.parameters() if p.requires_grad) != len(self.trainable):
            return False
        return _peft_state_snapshot(self.peft_modules) == self.peft_state


class _CGState:
    __slots__ = ("warmed_keys", "failed_keys", "entry", "capture_stream")

    def __init__(self) -> None:
        self.warmed_keys: set[tuple] = set()
        self.failed_keys: set[tuple] = set()
        self.entry: _CapturedBackbone | None = None
        self.capture_stream: torch.cuda.Stream | None = None

    def release(self) -> None:
        if self.entry is not None:
            self.entry = None


class _GraphedBackboneFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        anchor: torch.Tensor,
        entry: _CapturedBackbone,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        del anchor
        entry.s_input_ids.copy_(input_ids)
        if entry.s_position_ids is not None and position_ids is not None:
            entry.s_position_ids.copy_(position_ids)
        entry.pending_backward = True
        try:
            entry.fwd_graph.replay()
        except Exception:
            entry.pending_backward = False
            raise
        token = _PendingToken()
        ctx.entry = entry
        ctx._pending_token = token
        ctx._pending_finalizer = weakref.finalize(token, _clear_pending_backward, entry)
        return entry.s_hidden.detach().clone()

    @staticmethod
    def backward(ctx, grad_hidden: torch.Tensor):
        entry: _CapturedBackbone = ctx.entry
        try:
            entry.s_d_hidden.copy_(grad_hidden)
            entry.bwd_graph.replay()

            all_none = all(p.grad is None for p in entry.trainable)
            if all_none:
                torch._foreach_copy_(entry.out_grads, entry.s_grads)
                for p, og in zip(entry.trainable, entry.out_grads, strict=True):
                    p.grad = og
            else:
                existing_dst: list[torch.Tensor] = []
                existing_src: list[torch.Tensor] = []
                for p, sg, og in zip(entry.trainable, entry.s_grads, entry.out_grads, strict=True):
                    if p.grad is None:
                        og.copy_(sg)
                        p.grad = og
                    else:
                        existing_dst.append(p.grad)
                        existing_src.append(sg)
                if existing_dst:
                    torch._foreach_add_(existing_dst, existing_src)
        finally:
            entry.pending_backward = False
            finalizer = getattr(ctx, "_pending_finalizer", None)
            if finalizer is not None:
                finalizer.detach()
        return None, None, None, None


def release_muse_glimmer_cuda_graph(model: nn.Module) -> None:
    state: _CGState | None = getattr(model, _CG_STATE_ATTR, None)
    if state is not None:
        state.release()


def _allocator_aware_free_bytes(device: torch.device) -> int:
    """Driver-free CUDA memory plus PyTorch's cached unallocated blocks (without undercounting reserved pool)."""
    free_cuda, _total_cuda = torch.cuda.mem_get_info(device)
    cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
    return free_cuda + cached_free


def _is_harmless_cg_kwargs(kwargs: dict) -> bool:
    for k, v in kwargs.items():
        allowed = _HARMLESS_CG_KWARGS.get(k)
        if allowed is None or isinstance(v, torch.Tensor) or v not in allowed:
            return False
    return True


def maybe_run_graphed_muse_glimmer_backbone(
    model: nn.Module,
    backbone_call,
    *,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    pixel_values: torch.Tensor | None,
    image_grid_thw: torch.Tensor | None,
    pixel_values_videos: torch.Tensor | None,
    video_grid_thw: torch.Tensor | None,
    mm_encoder_outputs,
    cache,
    use_cache: bool | None,
    defer_norm: bool,
    all_ones_mask: bool | None,
    kwargs: dict,
) -> torch.Tensor | None:
    """Return graphed ``hidden_states`` on eligible 1-GPU unpadded unpacked text steps, else ``None`` (eager)."""
    if (
        not muse_glimmer_cuda_graph_enabled()
        or not model.training
        or not torch.is_grad_enabled()
        or input_ids is None
        or not input_ids.is_cuda
        or input_ids.ndim != 2
        or input_ids.numel() <= 0
        or input_ids.numel() > _MAX_CG_TOKENS
        or (attention_mask is not None and attention_mask.ndim != 2)
        or inputs_embeds is not None
        or pixel_values is not None
        or image_grid_thw is not None
        or pixel_values_videos is not None
        or video_grid_thw is not None
        or bool(mm_encoder_outputs)
        or cache is not None
        or bool(use_cache)
        or not _is_harmless_cg_kwargs(kwargs)
        or torch.cuda.is_current_stream_capturing()
    ):
        if not model.training:
            release_muse_glimmer_cuda_graph(model)
        return None

    # Only capture unpadded dense batches (all-ones mask verified outside capture -> zero D2H sync inside graph).
    if attention_mask is not None:
        is_all_ones = all_ones_mask if all_ones_mask is not None else bool(attention_mask.bool().all().item())
        if not is_all_ones:
            return None

    # Reject packed document restarts (keep eager varlen FA3 path for packed sequences).
    if (
        position_ids is not None
        and position_ids.shape[-1] > 1
        and not getattr(position_ids, _UNPACKED_ARANGE_ATTR, False)
        and bool((position_ids[:, 1:] <= position_ids[:, :-1]).any())
    ):
        return None

    state: _CGState | None = getattr(model, _CG_STATE_ATTR, None)
    if state is None:
        state = _CGState()
        setattr(model, _CG_STATE_ATTR, state)

    autocast_enabled = torch.is_autocast_enabled("cuda")
    autocast_dtype = torch.get_autocast_dtype("cuda") if autocast_enabled else None
    key = (
        tuple(input_ids.shape),
        position_ids is not None,
        tuple(position_ids.shape) if position_ids is not None else (),
        bool(defer_norm),
        autocast_enabled,
        autocast_dtype,
    )
    if key in state.failed_keys:
        return None

    entry = state.entry
    if entry is not None and entry.pending_backward:
        return None
    if entry is not None and entry.key == key and entry.ptrs_match():
        return _GraphedBackboneFn.apply(entry.trainable[0], entry, input_ids, position_ids)

    # Step 1 warmup: run eager once per shape so Triton/cuBLAS/FA3 caches are populated before capture.
    if key not in state.warmed_keys:
        state.warmed_keys.add(key)
        return None

    safe, trainable, has_dropout = _backbone_is_graph_safe(model)
    if not safe:
        state.release()
        state.failed_keys.add(key)
        return None

    state.release()
    lm = _language_model(model)
    assert lm is not None
    device = input_ids.device

    if _allocator_aware_free_bytes(device) < _MIN_CG_HEADROOM_BYTES:
        logger.warning(
            "Muse Glimmer CUDA Graph capture skipped for %s (tight VRAM headroom); falling back to eager.",
            key,
        )
        state.failed_keys.add(key)
        return None

    if state.capture_stream is None:
        state.capture_stream = torch.cuda.Stream(device=device)

    torch.cuda.synchronize(device)
    prev_grads = [p.grad for p in trainable]
    s_input_ids: torch.Tensor | None = None
    s_position_ids: torch.Tensor | None = None
    s_grads: list[torch.Tensor] = []
    out_grads: list[torch.Tensor] = []
    pool = None
    fwd_graph = None
    bwd_graph = None

    try:
        s_input_ids = input_ids.detach().clone()
        s_position_ids = position_ids.detach().clone() if position_ids is not None else None
        if s_position_ids is not None:
            setattr(s_position_ids, _UNPACKED_ARANGE_ATTR, True)

        s_grads = [torch.zeros_like(p) for p in trainable]
        out_grads = [torch.zeros_like(p) for p in trainable]
        pool = torch.cuda.graph_pool_handle()
        fwd_graph = torch.cuda.CUDAGraph()
        bwd_graph = torch.cuda.CUDAGraph()

        # Clear any dead cyclic autograd graphs from Step 0 before warming AccumulateGrad on capture_stream.
        gc.collect()
        # Warm up AccumulateGrad nodes & cuBLAS handles on capture_stream before entering capture.
        # Keep preserve_rng_state=True when dropout is present (verified bit-exact with use_reentrant=False).
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            with (
                torch.cuda.stream(state.capture_stream),
                nullcontext() if has_dropout else _checkpoint_preserve_rng_false(lm),
            ):
                for p, sg in zip(trainable, s_grads, strict=True):
                    p.grad = sg
                w_out = backbone_call(input_ids=s_input_ids, attention_mask=None, position_ids=s_position_ids)
                w_h = w_out.last_hidden_state
                w_dh = torch.zeros_like(w_h)
                w_h.backward(w_dh)
                del w_out, w_h, w_dh
        torch.cuda.synchronize(device)
        if any("AccumulateGrad node's stream does not match" in str(w.message) for w in caught):
            logger.warning(
                "Muse Glimmer CUDA Graph capture skipped for %s (live default-stream AccumulateGrad); falling back to eager.",
                key,
            )
            state.failed_keys.add(key)
            return None

        with (
            torch.cuda.stream(state.capture_stream),
            nullcontext() if has_dropout else _checkpoint_preserve_rng_false(lm),
        ):
            for p, sg in zip(trainable, s_grads, strict=True):
                p.grad = sg
            with torch.cuda.graph(fwd_graph, pool=pool, stream=state.capture_stream):
                s_out = backbone_call(input_ids=s_input_ids, attention_mask=None, position_ids=s_position_ids)
                s_hidden = s_out.last_hidden_state
            s_d_hidden = torch.zeros_like(s_hidden)
            with torch.cuda.graph(bwd_graph, pool=pool, stream=state.capture_stream):
                torch._foreach_zero_(s_grads)
                s_hidden.backward(s_d_hidden)
            s_hidden = s_hidden.detach()
        torch.cuda.synchronize(device)
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        logger.warning("Muse Glimmer CUDA Graph capture skipped for %s (%s); falling back to eager.", key, exc)
        state.failed_keys.add(key)
        s_input_ids = None
        s_position_ids = None
        s_grads.clear()
        out_grads.clear()
        pool = None
        fwd_graph = None
        bwd_graph = None
        torch.cuda.empty_cache()
        return None
    finally:
        for p, pg in zip(trainable, prev_grads, strict=True):
            p.grad = pg

    peft_modules = _collect_peft_modules(lm)
    entry = _CapturedBackbone(
        key=key,
        device=device,
        pool=pool,
        fwd_graph=fwd_graph,
        bwd_graph=bwd_graph,
        s_input_ids=s_input_ids,
        s_position_ids=s_position_ids,
        s_hidden=s_hidden,
        s_d_hidden=s_d_hidden,
        lm=lm,
        trainable=trainable,
        param_ptrs=tuple(p.data_ptr() for p in trainable),
        s_grads=s_grads,
        out_grads=out_grads,
        peft_modules=peft_modules,
        peft_state=_peft_state_snapshot(peft_modules),
    )
    state.entry = entry
    logger.info(
        "Captured Muse Glimmer 2-graph backbone CUDA Graph for shape=%s (defer_norm=%s, dropout=%s, %d trainable params).",
        tuple(input_ids.shape),
        defer_norm,
        has_dropout,
        len(trainable),
    )
    return _GraphedBackboneFn.apply(entry.trainable[0], entry, input_ids, position_ids)
