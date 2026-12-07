"""Static causal sliding-window mask cache and sharding-agnostic CUDA graph runner hook for Gemma 4."""

from __future__ import annotations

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
        return None
    batch, seq_len = inputs_embeds.shape[0], inputs_embeds.shape[1]
    if attention_mask is not None and not (
        isinstance(attention_mask, torch.Tensor)
        and attention_mask.ndim == 2
        and attention_mask.shape == (batch, seq_len)
        and bool(attention_mask.bool().all().item())
    ):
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
