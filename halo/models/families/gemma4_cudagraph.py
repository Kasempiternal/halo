"""Static causal sliding-window mask cache and sharding-agnostic CUDA graph runner hook for Gemma 4."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

from halo.models.attention.sdpa_flex_sliding import (
    BLOCK_MASKS_ATTR,
    BLOCK_MASKS_SHARED_ATTR,
    FLEX_TILE,
    SDPA_FLEX_SLIDING,
    SLIDING_DOCUMENTS_ATTR,
    STATIC_SLIDING_CAUSAL_ATTR,
    flex_call,
    interval_block_mask,
)

_RUNNER_ATTR = "_halo_gemma4_cudagraph_runner"
_runner_factory: Callable[[nn.Module], Any] | None = None
_static_sliding_mask_cache: dict[tuple[int, int, int, int], torch.Tensor] = {}
_mask_check_buffers: dict[int, list[Any]] = {}
_pending_mask_check: dict[
    int, tuple[weakref.ReferenceType[torch.Tensor], int, int, torch.cuda.Event, torch.Tensor]
] = {}


def clear_pending_attention_mask_check(device: torch.device | None = None) -> None:
    """Drop any unconsumed prefetched attention-mask check."""
    if device is None:
        _pending_mask_check.clear()
        return
    _pending_mask_check.pop(device.index or 0, None)


def prefetch_attention_mask_all_ones(attention_mask: torch.Tensor | None) -> None:
    """Overlap ``attention_mask.bool().all()`` D2H check with FSDP2 root AllGather on a side stream."""
    if not (
        isinstance(attention_mask, torch.Tensor)
        and attention_mask.is_cuda
        and attention_mask.ndim == 2
        and not torch.cuda.is_current_stream_capturing()
    ):
        return
    dev_idx = attention_mask.device.index or 0
    bufs = _mask_check_buffers.get(dev_idx)
    if bufs is None:
        dev = attention_mask.device
        bufs = [
            torch.empty((), dtype=torch.bool, pin_memory=True),
            torch.cuda.Stream(device=dev),
            torch.cuda.Event(),
            torch.cuda.Event(),
        ]
        _mask_check_buffers[dev_idx] = bufs
    host_pin, d2h_stream, ready_ev, done_ev = bufs
    cur = torch.cuda.current_stream(attention_mask.device)
    dev_flag = attention_mask.bool().all()
    ready_ev.record(cur)
    d2h_stream.wait_event(ready_ev)
    with torch.cuda.stream(d2h_stream):
        host_pin.copy_(dev_flag, non_blocking=True)
        done_ev.record(d2h_stream)
    dev_flag.record_stream(d2h_stream)
    _pending_mask_check[dev_idx] = (
        weakref.ref(attention_mask),
        attention_mask.data_ptr(),
        attention_mask.numel(),
        done_ev,
        host_pin,
    )


def _attention_mask_is_all_ones(attention_mask: torch.Tensor) -> bool:
    dev_idx = attention_mask.device.index or 0
    pending = _pending_mask_check.pop(dev_idx, None)
    if (
        pending is not None
        and pending[0]() is attention_mask
        and pending[1] == attention_mask.data_ptr()
        and pending[2] == attention_mask.numel()
    ):
        pending[3].synchronize()
        return bool(pending[4].item())
    return bool(attention_mask.bool().all().item())


def get_static_causal_masks(
    model: nn.Module,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | dict | None,
    position_ids_was_none: bool,
    cache: Any,
) -> dict[str, torch.Tensor | None] | None:
    """Return cached zero-alloc causal/sliding masks for uniform unpadded sequences under ``sdpa_flex_sliding``."""
    if (
        cache is not None
        or not position_ids_was_none
        or not inputs_embeds.is_cuda
        or torch.are_deterministic_algorithms_enabled()
        or getattr(model.config, "_attn_implementation", None) != SDPA_FLEX_SLIDING
    ):
        if inputs_embeds.is_cuda:
            clear_pending_attention_mask_check(inputs_embeds.device)
        return None
    batch, seq_len = inputs_embeds.shape[0], inputs_embeds.shape[1]
    if attention_mask is not None and not (
        isinstance(attention_mask, torch.Tensor)
        and attention_mask.ndim == 2
        and attention_mask.shape == (batch, seq_len)
        and _attention_mask_is_all_ones(attention_mask)
    ):
        clear_pending_attention_mask_check(inputs_embeds.device)
        return None
    sliding_window = getattr(model.config, "sliding_window", None)
    if sliding_window is None:
        return {"full_attention": None, "sliding_attention": None}
    dev = inputs_embeds.device
    if seq_len <= sliding_window:
        key = (batch, seq_len, int(sliding_window), dev.index or 0)
        mask = _static_sliding_mask_cache.get(key)
        if mask is None:
            if len(_static_sliding_mask_cache) >= 8:
                _static_sliding_mask_cache.clear()
            mask = (
                torch.ones((1, 1, seq_len, seq_len), dtype=torch.bool, device=dev)
                .tril()
                .expand(batch, 1, seq_len, seq_len)
            )
            setattr(mask, STATIC_SLIDING_CAUSAL_ATTR, True)
            _static_sliding_mask_cache[key] = mask
        return {"full_attention": None, "sliding_attention": mask}
    if seq_len <= max(sliding_window, FLEX_TILE):
        return None
    key = (batch, seq_len, int(sliding_window), dev.index or 0)

    layers = getattr(model, "layers", ())
    sample_sliding = next(
        (
            layer.self_attn
            for layer in layers
            if getattr(layer, "self_attn", None) is not None
            and getattr(layer.self_attn, "sliding_window", None) == sliding_window
        ),
        None,
    )
    if sample_sliding is None or flex_call(sample_sliding) is None:
        return None

    sentinel = _static_sliding_mask_cache.get(key)
    if sentinel is None:
        if len(_static_sliding_mask_cache) >= 8:
            _static_sliding_mask_cache.clear()
        pos = torch.arange(seq_len, device=dev, dtype=torch.int32)
        bm = interval_block_mask(torch.clamp(pos - (int(sliding_window) - 1), min=0), pos, seq_len)
        cu_seqlens = torch.arange(0, (batch + 1) * seq_len, seq_len, device=dev, dtype=torch.int32)
        sentinel = torch.ones((1,), dtype=torch.bool, device=dev).expand(batch, 1, seq_len, seq_len)
        setattr(sentinel, BLOCK_MASKS_ATTR, [bm] * batch)
        setattr(sentinel, BLOCK_MASKS_SHARED_ATTR, True)
        setattr(sentinel, SLIDING_DOCUMENTS_ATTR, {int(sliding_window): (cu_seqlens, seq_len)})
        setattr(sentinel, STATIC_SLIDING_CAUSAL_ATTR, True)
        _static_sliding_mask_cache[key] = sentinel
    return {"full_attention": None, "sliding_attention": sentinel}


def register_gemma4_cudagraph_runner_factory(factory: Callable[[nn.Module], Any]) -> None:
    """Register the distributed CUDA graph runner factory invoked lazily by ``Gemma4TextModel.forward``."""
    global _runner_factory
    _runner_factory = factory


def get_gemma4_cudagraph_runner(model: nn.Module) -> Any | None:
    runner = getattr(model, _RUNNER_ATTR, None)
    if runner is None and _runner_factory is not None:
        runner = _runner_factory(model)
        setattr(model, _RUNNER_ATTR, runner)
    return runner


def invalidate_gemma4_cudagraphs(model: nn.Module) -> None:
    """Release any captured Gemma 4 FSDP2 CUDA graphs and restore unsharded param free hooks under ``model``."""
    for mod in model.modules():
        runner = getattr(mod, _RUNNER_ATTR, None)
        if runner is not None:
            runner.invalidate()
