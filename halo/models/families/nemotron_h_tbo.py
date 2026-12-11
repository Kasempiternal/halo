"""Nemotron-H post-last-mixer tail-token pruning for packed varlen sequences.

Slices packed hidden states to ``rows.hidden_index`` immediately after the last sequence-mixing layer (e.g., L50 Mamba)
before trailing pointwise MoE/MLP layers (e.g., L51) and ``norm_f``, preserving full gradient checkpointing with
bit-exact outputs and gradients.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.moe.balancing import BALANCING_BIASES_ATTR

if TYPE_CHECKING:
    from halo.trainers.grpo.packed_forward import PackedRows

_MIXER_BLOCK_TYPES = frozenset({"mamba", "attention", "linear_attention", "full_attention"})
_POINTWISE_BLOCK_TYPES = frozenset({"moe", "mlp"})


def find_nemotron_last_mixer_idx(config, backbone: nn.Module | None = None) -> int | None:
    """Return the index of the last sequence-mixing layer (``mamba`` / ``attention``) if all subsequent layers are
    strictly token-pointwise (``moe`` / ``mlp``), else ``None``."""
    if config is None or not model_type_matches(config, "nemotron_h"):
        return None
    tcfg = text_config(config)
    block_types = getattr(tcfg, "layers_block_type", None)
    if not isinstance(block_types, (list, tuple)) or not block_types:
        return None

    last_mixer_idx: int | None = None
    for idx, btype in enumerate(block_types):
        if btype in _MIXER_BLOCK_TYPES:
            last_mixer_idx = idx
        elif btype not in _POINTWISE_BLOCK_TYPES:
            return None

    if last_mixer_idx is None or last_mixer_idx >= len(block_types) - 1:
        return None

    if backbone is not None:
        layers = getattr(backbone, "layers", None)
        if (
            layers is None
            or not hasattr(backbone, "embeddings")
            or not hasattr(backbone, "norm_f")
            or len(layers) != len(block_types)
        ):
            return None
        for idx in range(last_mixer_idx + 1, len(layers)):
            layer_btype = getattr(layers[idx], "block_type", None)
            if layer_btype is not None and layer_btype not in _POINTWISE_BLOCK_TYPES:
                return None

    return last_mixer_idx


def has_active_moe_balancing_or_replay(unwrapped_model: nn.Module) -> bool:
    """True when any router/EP layer counts expert load, captures routing, forces replay, or holds balancing biases."""
    for mod in unwrapped_model.modules():
        if (
            getattr(mod, "_capture_routing", False)
            or getattr(mod, "_forced_topk_indices", None) is not None
            or getattr(mod, BALANCING_BIASES_ATTR, None) is not None
            or getattr(mod, "expert_load_counter", None) is not None
        ):
            return True
    return False


def can_prune_nemotron_tail(unwrapped_model: nn.Module) -> int | None:
    """Return ``last_mixer_idx`` when ``unwrapped_model`` is an eligible ``nemotron_h`` model with no active MoE
    balancing or routing capture/replay, else ``None``."""
    config = getattr(unwrapped_model, "config", None)
    backbone = hidden_state_backbone(unwrapped_model)
    last_mixer_idx = find_nemotron_last_mixer_idx(config, backbone=backbone)
    if last_mixer_idx is None:
        return None
    if has_active_moe_balancing_or_replay(unwrapped_model):
        return None
    return last_mixer_idx


@functools.lru_cache(maxsize=1)
def _nemotron_mask_builders():
    try:
        import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling  # noqa: PLC0415

        return (
            getattr(nemotron_modeling, "create_causal_mask", None),
            getattr(nemotron_modeling, "create_recurrent_attention_mask", None),
        )
    except Exception:
        return None, None


def build_nemotron_causal_mask_mapping(
    backbone: nn.Module,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor | dict | None = None,
    cache: Any = None,
) -> dict[str, torch.Tensor | None]:
    """Mirror ``NemotronHModel.forward`` causal mask mapping construction."""
    if isinstance(attention_mask, dict):
        return attention_mask
    create_causal, create_recurrent = _nemotron_mask_builders()
    if create_causal is None or create_recurrent is None:
        return {"full_attention": None, "linear_attention": None}
    mask_kwargs = {
        "config": backbone.config,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "cache": cache,
        "position_ids": position_ids,
    }
    return {
        "full_attention": create_causal(**mask_kwargs),
        "linear_attention": create_recurrent(**mask_kwargs),
    }


def nemotron_packed_forward_pruned(
    backbone: nn.Module,
    rows: PackedRows,
    last_mixer_idx: int | None = None,
) -> torch.Tensor:
    """Run ``backbone`` over packed ``rows``, slicing ``hidden_states`` to ``rows.hidden_index`` right after
    ``last_mixer_idx`` so trailing pointwise MoE/MLP layers and ``norm_f`` process only scored tokens."""
    if last_mixer_idx is None:
        last_mixer_idx = find_nemotron_last_mixer_idx(getattr(backbone, "config", None), backbone=backbone)
    if last_mixer_idx is None:
        hidden = backbone(
            input_ids=rows.input_ids,
            attention_mask=None,
            position_ids=rows.position_ids,
            use_cache=False,
            **rows.kwargs,
        ).last_hidden_state
        return hidden[0, rows.hidden_index]

    hidden_states = backbone.embeddings(rows.input_ids)
    causal_mask_mapping = build_nemotron_causal_mask_mapping(
        backbone,
        hidden_states,
        rows.position_ids,
        attention_mask=None,
        cache=None,
    )

    layers = backbone.layers
    for idx in range(last_mixer_idx + 1):
        block = layers[idx]
        hidden_states = block(
            hidden_states,
            attention_mask=causal_mask_mapping.get(getattr(block, "block_type", None)),
            position_ids=rows.position_ids,
            cache=None,
            use_cache=False,
            **rows.kwargs,
        )

    hidden_states = hidden_states[:, rows.hidden_index, :]

    for idx in range(last_mixer_idx + 1, len(layers)):
        block = layers[idx]
        hidden_states = block(
            hidden_states,
            attention_mask=None,
            position_ids=None,
            cache=None,
            use_cache=False,
        )

    hidden_states = backbone.norm_f(hidden_states)
    return hidden_states[0]
