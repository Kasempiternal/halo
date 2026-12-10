"""Nemotron-H tail-token pruning, Balanced 4+4 Intranode Two-Batch Overlap (TBO), and piecewise CUDA Graphs.

- ``HALO_NEMOTRON_PRUNE_L51=1``: slices packed hidden states to ``rows.hidden_index`` right after the last
  sequence-mixing layer (e.g., L50 Mamba) before trailing pointwise MoE/MLP layers (e.g., L51) and ``norm_f``,
  preserving full 52/52 gradient checkpointing with bit-exact outputs and gradients.
- ``HALO_NEMOTRON_TBO=1``: balanced 4+4 microbatch partition + ping-pong DeepEP/compute overlap (forward & backward)
  with 100% honest 52/52 recompute (saving only layer input hidden states and DeepEP receive handles/tokens).
- ``HALO_NEMOTRON_CUDAGRAPH=1``: bucketed piecewise CUDA Graphs for dense Mamba-2 / Attention blocks inside TBO,
  sharing one ``graph_pool_handle()`` across all dense blocks with automatic eager fallback on any capture error.
"""

from __future__ import annotations

import functools
import itertools
import logging
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from accelerate.state import GradientState
from torch.distributed.fsdp import FSDPModule

from halo.distributed.expert_parallel.deepep.backends import (
    _ElasticBackend,
    _LegacyBackend,
    deep_ep,
)
from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.distributed.expert_parallel.deepep.ep_allgather import EPAllGatherBackend
from halo.distributed.expert_parallel.deepep.settings import DEEPEP_NUM_QPS
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.env import env_flag, env_str
from halo.kernels.fp8_sm90 import fp8_moe_ffn, refresh_nemotron_fp8_weight_cache
from halo.models.attention.selection import effective_attn_implementation, is_flash_attn_implementation
from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.segment_markers import SegmentMarkers, segment_markers_for
from halo.trainers.grpo.objective.offline_loss import offline_loss
from halo.trainers.grpo.packed_forward import PackedRows, build_packed_rows

logger = logging.getLogger(__name__)

_MIXER_BLOCK_TYPES = frozenset({"mamba", "attention", "linear_attention", "full_attention"})
_MAMBA_BLOCK_TYPES = frozenset({"mamba", "linear_attention"})
_ATTN_BLOCK_TYPES = frozenset({"attention", "full_attention"})
_POINTWISE_BLOCK_TYPES = frozenset({"moe", "mlp"})

DEFAULT_CUDAGRAPH_BUCKETS: tuple[int, ...] = (2048, 2560, 3072, 3584, 4096, 5120, 6144)
_MAX_CUDAGRAPH_DOCS = 16


# ============================================================================================================
# Task 1: Post-Last-Mixer Causal-Cone / Trailing MoE Dead-Token Pruning
# ============================================================================================================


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
    ``last_mixer_idx`` so trailing pointwise MoE/MLP layers and ``norm_f`` process only scored tokens.

    Preserves 100% of gradient checkpointing inside ``backbone.layers`` and returns ``[len(rows.hidden_index), H]``.
    """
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

    # Prune all non-scored prompt, terminal, and tail-padding tokens before trailing pointwise layers + norm_f.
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


# ============================================================================================================
# Task 2a: Exact Balanced Half Partitioner
# ============================================================================================================


def partition_balanced_halves(lengths: list[int]) -> tuple[list[int], list[int]]:
    """Partition ``lengths`` (even length ``B``) into two ``B // 2`` index lists minimizing ``|sum(mb0) - sum(mb1)|``.

    Uses exact exhaustive search over ``C(B - 1, B // 2 - 1)`` subsets (35 subsets for ``B=8``) for ``B <= 12``,
    fixing index ``0`` in ``mb0`` for deterministic tie-breaking, and falls back to balanced LPT for larger ``B``.
    """
    n = len(lengths)
    if n < 2 or n % 2 != 0:
        raise ValueError(f"partition_balanced_halves requires an even number >= 2 of lengths, got {n}")
    half = n // 2
    if n <= 12:
        total = sum(lengths)
        best_diff = total + 1
        best_mb0: tuple[int, ...] = tuple(range(half))
        for rest in itertools.combinations(range(1, n), half - 1):
            cand = (0, *rest)
            s0 = sum(lengths[i] for i in cand)
            diff = abs(total - 2 * s0)
            if diff < best_diff:
                best_diff = diff
                best_mb0 = cand
                if diff == 0:
                    break
        mb0_set = set(best_mb0)
        mb0 = list(best_mb0)
        mb1 = [i for i in range(n) if i not in mb0_set]
        return mb0, mb1

    order = sorted(range(n), key=lengths.__getitem__, reverse=True)
    mb0, mb1 = [], []
    s0 = s1 = 0
    for idx in order:
        if len(mb0) < half and (len(mb1) == half or s0 <= s1):
            mb0.append(idx)
            s0 += lengths[idx]
        else:
            mb1.append(idx)
            s1 += lengths[idx]
    mb0.sort()
    mb1.sort()
    return mb0, mb1


# ============================================================================================================
# Task 3: Piecewise Bucketed CUDA Graphs for Dense Blocks
# ============================================================================================================


def _is_plain_cuda_module(module: nn.Module) -> bool:
    for p in module.parameters():
        if not p.is_cuda or type(p.data) is not torch.Tensor:
            return False
    return True


def _has_post_accumulate_hooks(params: list[nn.Parameter]) -> bool:
    return any(bool(getattr(p, "_post_accumulate_grad_hooks", None)) for p in params)


@dataclass
class _GraphedBucket:
    bucket_t: int
    static_h: torch.Tensor
    static_pos: torch.Tensor
    static_seq_idx: torch.Tensor | None
    static_cu_seqlens: torch.Tensor | None
    fwd_graph: torch.cuda.CUDAGraph | None = None
    static_out: torch.Tensor | None = None
    bwd_graph: torch.cuda.CUDAGraph | None = None
    static_dh_out: torch.Tensor | None = None
    static_dh_in: torch.Tensor | None = None
    static_d_params: tuple[torch.Tensor | None, ...] = ()
    trainable_params: tuple[nn.Parameter, ...] = ()
    fwd_disabled: bool = False
    bwd_disabled: bool = False
    bwd_warmed_steps: int = 0


class GraphedDenseBlockRunner:
    """Bucketed piecewise CUDA Graph runner for one ``NemotronHBlock`` (``linear_attention`` or ``full_attention``).

    Shares a single ``graph_pool_handle()`` across all dense blocks so transient workspaces are reused across layers.
    Pads tokens ``T`` up to the smallest bucket in ``buckets`` using an isolated trailing document so ``[:T]`` outputs
    and parameter gradients are bit-exact, and falls back seamlessly to eager execution on any capture error.
    """

    def __init__(
        self,
        layer_idx: int,
        block: nn.Module,
        pool: tuple[int, int] | None,
        buckets: tuple[int, ...] = DEFAULT_CUDAGRAPH_BUCKETS,
        allow_bwd_graph_with_hooks: bool = False,
    ):
        self.layer_idx = layer_idx
        self.block = block
        self.block_type = getattr(block, "block_type", "")
        self.pool = pool
        self.buckets = buckets
        self.allow_bwd_graph_with_hooks = allow_bwd_graph_with_hooks
        self._bucket_map: dict[int, _GraphedBucket] = {}
        self._warned = False

    def _pick_bucket(self, num_tokens: int) -> int | None:
        for b in self.buckets:
            if num_tokens <= b:
                return b
        return None

    def _can_graph(self, h_in: torch.Tensor, attn_mask: torch.Tensor | None, rows: PackedRows) -> int | None:
        if attn_mask is not None or not h_in.is_cuda or h_in.shape[0] != 1:
            return None
        if not _is_plain_cuda_module(self.block):
            return None
        if self.block_type in _ATTN_BLOCK_TYPES:
            cu = rows.kwargs.get("cu_seq_lens_q")
            if cu is not None and cu.numel() + 1 > _MAX_CUDAGRAPH_DOCS:
                return None
        elif self.block_type not in _MAMBA_BLOCK_TYPES:
            return None
        return self._pick_bucket(h_in.shape[1])

    def _get_or_init_bucket(self, bucket_t: int, h_in: torch.Tensor, rows: PackedRows) -> _GraphedBucket:
        entry = self._bucket_map.get(bucket_t)
        if entry is not None:
            return entry
        device = h_in.device
        hidden_dim = h_in.shape[2]
        static_h = torch.empty((1, bucket_t, hidden_dim), device=device, dtype=h_in.dtype)
        static_pos = torch.empty((1, bucket_t), device=device, dtype=rows.position_ids.dtype)
        static_seq_idx = (
            torch.empty((1, bucket_t), device=device, dtype=torch.int32)
            if self.block_type in _MAMBA_BLOCK_TYPES
            else None
        )
        static_cu = (
            torch.empty((_MAX_CUDAGRAPH_DOCS,), device=device, dtype=torch.int32)
            if self.block_type in _ATTN_BLOCK_TYPES and "cu_seq_lens_q" in rows.kwargs
            else None
        )
        trainable = tuple(p for p in self.block.parameters() if p.requires_grad)
        entry = _GraphedBucket(
            bucket_t=bucket_t,
            static_h=static_h,
            static_pos=static_pos,
            static_seq_idx=static_seq_idx,
            static_cu_seqlens=static_cu,
            trainable_params=trainable,
        )
        self._bucket_map[bucket_t] = entry
        return entry

    def _fill_static_inputs(self, entry: _GraphedBucket, h_in: torch.Tensor, rows: PackedRows) -> dict[str, Any]:
        t = h_in.shape[1]
        b = entry.bucket_t
        entry.static_h[:, :t, :].copy_(h_in)
        if t < b:
            entry.static_h[:, t:, :].zero_()
        entry.static_pos[:, :t].copy_(rows.position_ids)
        if t < b:
            torch.arange(b - t, device=h_in.device, dtype=entry.static_pos.dtype, out=entry.static_pos[0, t:])

        call_kwargs: dict[str, Any] = {}
        if entry.static_seq_idx is not None:
            si = rows.kwargs.get("seq_idx")
            if si is not None:
                entry.static_seq_idx[:, :t].copy_(si)
                if t < b:
                    entry.static_seq_idx[:, t:].copy_(si[:, -1:].expand(1, b - t) + 1)
            else:
                entry.static_seq_idx[:, :t].zero_()
                if t < b:
                    entry.static_seq_idx[:, t:].fill_(1)
            call_kwargs["seq_idx"] = entry.static_seq_idx

        if entry.static_cu_seqlens is not None:
            cu = rows.kwargs["cu_seq_lens_q"]
            n_cu = cu.numel()
            entry.static_cu_seqlens[:n_cu].copy_(cu)
            entry.static_cu_seqlens[n_cu:].fill_(b)
            call_kwargs["cu_seq_lens_q"] = entry.static_cu_seqlens
            call_kwargs["cu_seq_lens_k"] = entry.static_cu_seqlens
            call_kwargs["max_length_q"] = b
            call_kwargs["max_length_k"] = b
        return call_kwargs

    def _eager_forward_no_grad(
        self, h_in: torch.Tensor, rows: PackedRows, attn_mask: torch.Tensor | None
    ) -> torch.Tensor:
        with torch.no_grad():
            return self.block(
                h_in,
                attention_mask=attn_mask,
                position_ids=rows.position_ids,
                cache=None,
                use_cache=False,
                **rows.kwargs,
            )

    def _eager_backward_recompute(
        self,
        h_in: torch.Tensor,
        dh_out: torch.Tensor,
        rows: PackedRows,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        h_leaf = h_in.detach().requires_grad_(True)
        out = self.block(
            h_leaf,
            attention_mask=attn_mask,
            position_ids=rows.position_ids,
            cache=None,
            use_cache=False,
            **rows.kwargs,
        )
        out.backward(dh_out)
        return h_leaf.grad.detach()

    def forward_no_grad(
        self, h_in: torch.Tensor, rows: PackedRows, attn_mask: torch.Tensor | None
    ) -> torch.Tensor:
        bucket_t = self._can_graph(h_in, attn_mask, rows)
        if bucket_t is None:
            return self._eager_forward_no_grad(h_in, rows, attn_mask)
        entry = self._get_or_init_bucket(bucket_t, h_in, rows)
        if entry.fwd_disabled:
            return self._eager_forward_no_grad(h_in, rows, attn_mask)

        t = h_in.shape[1]
        call_kwargs = self._fill_static_inputs(entry, h_in, rows)
        if entry.fwd_graph is None:
            try:
                cap_stream = torch.cuda.Stream(device=h_in.device)
                cap_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(cap_stream), torch.no_grad():
                    for _ in range(2):
                        _ = self.block(
                            entry.static_h,
                            attention_mask=None,
                            position_ids=entry.static_pos,
                            cache=None,
                            use_cache=False,
                            **call_kwargs,
                        )
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=self.pool):
                        entry.static_out = self.block(
                            entry.static_h,
                            attention_mask=None,
                            position_ids=entry.static_pos,
                            cache=None,
                            use_cache=False,
                            **call_kwargs,
                        )
                torch.cuda.current_stream().wait_stream(cap_stream)
                entry.fwd_graph = g
            except Exception as exc:
                entry.fwd_disabled = True
                if not self._warned:
                    self._warned = True
                    logger.warning(
                        f"GraphedDenseBlockRunner layer {self.layer_idx} ({self.block_type}) fwd capture "
                        f"falling back to eager: {type(exc).__name__}: {exc}"
                    )
                return self._eager_forward_no_grad(h_in, rows, attn_mask)

        entry.fwd_graph.replay()
        return entry.static_out[:, :t, :].clone()

    def backward_recompute(
        self,
        h_in: torch.Tensor,
        dh_out: torch.Tensor,
        rows: PackedRows,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        bucket_t = self._can_graph(h_in, attn_mask, rows)
        if bucket_t is None:
            return self._eager_backward_recompute(h_in, dh_out, rows, attn_mask)
        entry = self._get_or_init_bucket(bucket_t, h_in, rows)
        if entry.bwd_disabled or (
            not self.allow_bwd_graph_with_hooks and _has_post_accumulate_hooks(list(entry.trainable_params))
        ):
            return self._eager_backward_recompute(h_in, dh_out, rows, attn_mask)

        # Run step 0 eagerly so kernels warm up and p.grad tensors exist before capturing bwd_recompute graph.
        if entry.bwd_graph is None and entry.bwd_warmed_steps < 1:
            entry.bwd_warmed_steps += 1
            return self._eager_backward_recompute(h_in, dh_out, rows, attn_mask)

        t = h_in.shape[1]
        b = entry.bucket_t
        call_kwargs = self._fill_static_inputs(entry, h_in, rows)
        if entry.static_dh_out is None:
            entry.static_dh_out = torch.empty((1, b, h_in.shape[2]), device=h_in.device, dtype=dh_out.dtype)
        entry.static_dh_out[:, :t, :].copy_(dh_out)
        if t < b:
            entry.static_dh_out[:, t:, :].zero_()

        if entry.bwd_graph is None:
            try:
                cap_stream = torch.cuda.Stream(device=h_in.device)
                cap_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(cap_stream), torch.enable_grad():
                    for _ in range(2):
                        h_w = entry.static_h.detach().requires_grad_(True)
                        out_w = self.block(
                            h_w,
                            attention_mask=None,
                            position_ids=entry.static_pos,
                            cache=None,
                            use_cache=False,
                            **call_kwargs,
                        )
                        _ = torch.autograd.grad(
                            out_w,
                            [h_w, *entry.trainable_params],
                            entry.static_dh_out,
                            allow_unused=True,
                        )
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=self.pool):
                        h_g = entry.static_h.detach().requires_grad_(True)
                        out_g = self.block(
                            h_g,
                            attention_mask=None,
                            position_ids=entry.static_pos,
                            cache=None,
                            use_cache=False,
                            **call_kwargs,
                        )
                        grads = torch.autograd.grad(
                            out_g,
                            [h_g, *entry.trainable_params],
                            entry.static_dh_out,
                            allow_unused=True,
                        )
                        entry.static_dh_in = grads[0]
                        entry.static_d_params = grads[1:]
                torch.cuda.current_stream().wait_stream(cap_stream)
                entry.bwd_graph = g
            except Exception as exc:
                entry.bwd_disabled = True
                if not self._warned:
                    self._warned = True
                    logger.warning(
                        f"GraphedDenseBlockRunner layer {self.layer_idx} ({self.block_type}) bwd capture "
                        f"falling back to eager: {type(exc).__name__}: {exc}"
                    )
                return self._eager_backward_recompute(h_in, dh_out, rows, attn_mask)

        entry.bwd_graph.replay()
        add_targets: list[torch.Tensor] = []
        add_sources: list[torch.Tensor] = []
        for param, dgrad in zip(entry.trainable_params, entry.static_d_params, strict=True):
            if dgrad is None:
                continue
            if param.grad is None:
                param.grad = dgrad.clone()
            else:
                add_targets.append(param.grad)
                add_sources.append(dgrad)
        if add_targets:
            torch._foreach_add_(add_targets, add_sources)
        return entry.static_dh_in[:, :t, :].clone()


# ============================================================================================================
# Task 2b: Balanced 4+4 Intranode Two-Batch Overlap (TBO) Engine
# ============================================================================================================


@dataclass(frozen=True)
class NemotronSegment:
    """``dense_layers`` (Mamba/Attention blocks) followed by one ``EPNemotronHMoELayer`` block."""

    dense_layers: tuple[tuple[int, nn.Module], ...]
    moe_idx: int
    moe_block: nn.Module
    moe_layer: EPNemotronHMoELayer


@dataclass
class _MoESave:
    h_in: torch.Tensor
    recv_x: torch.Tensor
    recv_topk_idx: torch.Tensor | None
    recv_topk_weights: torch.Tensor | None
    handle: Any
    recv_counts: tuple[int, ...] | None
    combined: torch.Tensor | None = None


@dataclass
class _PendingEP:
    kind: str
    backend: Any
    evt: Any
    tensors_to_record: tuple[torch.Tensor | None, ...]
    keep_alive: tuple[Any, ...]
    extra: Any = None


def decompose_nemotron_segments(backbone: nn.Module) -> tuple[list[NemotronSegment], list[tuple[int, nn.Module]]]:
    """Decompose ``backbone.layers`` into ``[(dense_layers_s, moe_layer_s), ...]`` plus any trailing dense layers."""
    segments: list[NemotronSegment] = []
    dense_acc: list[tuple[int, nn.Module]] = []
    for idx, block in enumerate(backbone.layers):
        mixer = getattr(block, "mixer", None)
        if isinstance(mixer, EPNemotronHMoELayer):
            segments.append(NemotronSegment(tuple(dense_acc), idx, block, mixer))
            dense_acc = []
        else:
            dense_acc.append((idx, block))
    return segments, dense_acc


def _wait_ep_event(evt: Any) -> None:
    if evt is None:
        return
    if hasattr(evt, "current_stream_wait"):
        evt.current_stream_wait()
    elif getattr(evt, "event", None) is not None:
        evt.event.current_stream_wait()


def _record_on_current_stream(*tensors: torch.Tensor | None) -> None:
    stream = torch.cuda.current_stream()
    for t in tensors:
        if t is not None and t.is_cuda:
            t.record_stream(stream)


def _prep_dispatch_fwd(
    moe: EPNemotronHMoELayer,
    wire_in: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    slot: int = 0,
) -> tuple[Any, Any, torch.Tensor, torch.Tensor, torch.Tensor, Any, int]:
    backend = moe.dispatcher.backend
    wire_c = wire_in.contiguous()
    if moe.dispatcher._noop:
        return ("noop", backend, wire_c, topk_idx, topk_weights, None, slot)
    idx_dtype = torch.long if isinstance(backend, EPAllGatherBackend) else deep_ep().topk_idx_t
    topk_idx_c = topk_idx.contiguous().to(idx_dtype)
    topk_w_c = topk_weights.to(dtype=torch.float32).contiguous()
    if isinstance(backend, _ElasticBackend):
        # Pad BEFORE capturing prev_evt so comm_stream never reads unwritten padded bytes while compute_stream overlaps!
        wire_padded = backend._pad_wire_input(wire_c)
        prev_evt = backend.buffer_for_slot(slot).capture()
        return ("async_padded", backend, wire_padded, topk_idx_c, topk_w_c, prev_evt, slot)
    if isinstance(backend, _LegacyBackend):
        prev_evt = backend.buffer.capture()
        return ("async", backend, wire_c, topk_idx_c, topk_w_c, prev_evt, slot)
    return ("sync", backend, wire_c, topk_idx_c, topk_w_c, None, slot)


def _launch_dispatch_fwd(moe: EPNemotronHMoELayer, prepared: tuple) -> _PendingEP:
    mode, backend, x_wire, topk_idx_c, topk_w_c, prev_evt, slot = prepared
    if mode == "noop":
        return _PendingEP("noop", backend, None, (), (), extra=(x_wire, topk_idx_c, topk_w_c, None, None))
    if isinstance(backend, _ElasticBackend):
        recv_x, recv_idx, recv_w, handle, evt = backend.dispatch_async(
            x_wire,
            topk_idx_c,
            topk_w_c,
            slot=slot,
            do_cpu_sync=True,
            previous_event=prev_evt,
            async_with_compute_stream=True,
            allocate_on_comm_stream=True,
            already_padded=(mode == "async_padded"),
        )
        return _PendingEP(
            "elastic_disp_fwd",
            backend,
            evt,
            (recv_x, recv_idx, recv_w),
            (x_wire, topk_idx_c, topk_w_c, prev_evt),
            extra=handle,
        )
    if isinstance(backend, _LegacyBackend):
        n_rank, n_rdma, n_exp, in_rank, layout_evt = backend.buffer.get_dispatch_layout(
            topk_idx_c,
            moe.num_experts,
            previous_event=prev_evt,
            async_finish=True,
            allocate_on_comm_stream=True,
        )
        recv_x, recv_idx, recv_w, recv_counts, handle, evt = backend.buffer.dispatch(
            x_wire,
            topk_idx=topk_idx_c,
            topk_weights=topk_w_c,
            num_tokens_per_rank=n_rank,
            num_tokens_per_rdma_rank=n_rdma,
            is_token_in_rank=in_rank,
            num_tokens_per_expert=n_exp,
            previous_event=layout_evt,
            async_finish=True,
            allocate_on_comm_stream=True,
        )
        return _PendingEP(
            "legacy_disp_fwd",
            backend,
            evt,
            (recv_x, recv_idx, recv_w),
            (x_wire, topk_idx_c, topk_w_c, n_rank, n_rdma, n_exp, in_rank, prev_evt, layout_evt),
            extra=(handle, tuple(recv_counts)),
        )
    res = backend.dispatch_forward(x_wire, topk_idx_c, topk_w_c)
    return _PendingEP("sync", backend, None, (), (), extra=res)


def _finish_dispatch_fwd(
    pending: _PendingEP,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, Any, tuple[int, ...] | None]:
    if pending.kind in ("noop", "sync"):
        return pending.extra
    _wait_ep_event(pending.evt)
    recv_x, recv_idx, recv_w = pending.tensors_to_record
    _record_on_current_stream(recv_x, recv_idx, recv_w)
    pending.keep_alive = ()
    if pending.kind == "elastic_disp_fwd":
        handle = pending.extra
        recv_counts = tuple(handle.num_recv_tokens_per_expert_list)
        return recv_x, recv_idx, recv_w, handle, recv_counts
    handle, recv_counts = pending.extra
    return recv_x, recv_idx, recv_w, handle, recv_counts


def _launch_combine_fwd(
    moe: EPNemotronHMoELayer,
    expert_out: torch.Tensor,
    recv_topk_weights: torch.Tensor | None,
    handle: Any,
    *,
    slot: int = 0,
) -> _PendingEP:
    backend = moe.dispatcher.backend
    if moe.dispatcher._noop:
        return _PendingEP("noop", backend, None, (), (), extra=expert_out)
    out_c = expert_out.contiguous()
    w_c = recv_topk_weights.to(dtype=torch.float32).contiguous() if recv_topk_weights is not None else None
    if isinstance(backend, _ElasticBackend):
        prev_evt = backend.buffer_for_slot(slot).capture()
        combined_x, evt = backend.combine_async(
            out_c,
            w_c,
            handle,
            slot=slot,
            previous_event=prev_evt,
            async_with_compute_stream=True,
            allocate_on_comm_stream=True,
        )
        return _PendingEP("elastic_comb_fwd", backend, evt, (combined_x,), (out_c, w_c, prev_evt))
    if isinstance(backend, _LegacyBackend):
        prev_evt = backend.buffer.capture()
        combined_x, _, evt = backend.buffer.combine(
            out_c,
            handle=handle,
            topk_weights=w_c,
            previous_event=prev_evt,
            async_finish=True,
            allocate_on_comm_stream=True,
        )
        return _PendingEP("legacy_comb_fwd", backend, evt, (combined_x,), (out_c, w_c, prev_evt))
    return _PendingEP("sync", backend, None, (), (), extra=backend.combine_forward(out_c, w_c, handle))


def _finish_combine_fwd(pending: _PendingEP) -> torch.Tensor:
    if pending.kind in ("noop", "sync"):
        return pending.extra
    _wait_ep_event(pending.evt)
    (combined_x,) = pending.tensors_to_record
    _record_on_current_stream(combined_x)
    pending.keep_alive = ()
    return combined_x


def _launch_combine_bwd(
    moe: EPNemotronHMoELayer, grad_combined: torch.Tensor, handle: Any, *, slot: int = 0
) -> _PendingEP:
    backend = moe.dispatcher.backend
    if moe.dispatcher._noop:
        return _PendingEP("noop", backend, None, (), (), extra=grad_combined)
    gx_c = grad_combined.contiguous()
    if isinstance(backend, _ElasticBackend):
        prev_evt = backend.buffer_for_slot(slot).capture()
        grad_x, evt = backend.combine_backward_async(
            gx_c,
            handle,
            slot=slot,
            previous_event=prev_evt,
            async_with_compute_stream=True,
            allocate_on_comm_stream=True,
        )
        return _PendingEP("elastic_comb_bwd", backend, evt, (grad_x,), (gx_c, prev_evt))
    if isinstance(backend, _LegacyBackend):
        prev_evt = backend.buffer.capture()
        grad_x, _, _, _, _, evt = backend.buffer.dispatch(
            gx_c,
            handle=handle,
            previous_event=prev_evt,
            async_finish=True,
            allocate_on_comm_stream=True,
        )
        return _PendingEP("legacy_comb_bwd", backend, evt, (grad_x,), (gx_c, prev_evt))
    return _PendingEP("sync", backend, None, (), (), extra=backend.combine_backward(gx_c, handle))


def _finish_combine_bwd(pending: _PendingEP, target_dtype: torch.dtype) -> torch.Tensor:
    if pending.kind in ("noop", "sync"):
        out = pending.extra
    else:
        _wait_ep_event(pending.evt)
        (grad_x,) = pending.tensors_to_record
        _record_on_current_stream(grad_x)
        pending.keep_alive = ()
        out = grad_x
    return out.to(target_dtype) if out.dtype != target_dtype else out


def _launch_dispatch_bwd(
    moe: EPNemotronHMoELayer,
    grad_recv_x: torch.Tensor,
    grad_recv_w: torch.Tensor | None,
    handle: Any,
    *,
    slot: int = 0,
) -> _PendingEP:
    backend = moe.dispatcher.backend
    if moe.dispatcher._noop:
        return _PendingEP("noop", backend, None, (), (), extra=(grad_recv_x, grad_recv_w))
    gx_c = grad_recv_x.contiguous()
    gw_c = grad_recv_w.to(dtype=torch.float32).contiguous() if grad_recv_w is not None else None
    if isinstance(backend, _ElasticBackend):
        prev_evt = backend.buffer_for_slot(slot).capture()
        grad_x, grad_w, evt = backend.dispatch_backward_async(
            gx_c,
            gw_c,
            handle,
            slot=slot,
            previous_event=prev_evt,
            async_with_compute_stream=True,
            allocate_on_comm_stream=True,
        )
        return _PendingEP("elastic_disp_bwd", backend, evt, (grad_x, grad_w), (gx_c, gw_c, prev_evt))
    if isinstance(backend, _LegacyBackend):
        prev_evt = backend.buffer.capture()
        grad_x, grad_w, evt = backend.buffer.combine(
            gx_c,
            handle=handle,
            topk_weights=gw_c,
            previous_event=prev_evt,
            async_finish=True,
            allocate_on_comm_stream=True,
        )
        return _PendingEP("legacy_disp_bwd", backend, evt, (grad_x, grad_w), (gx_c, gw_c, prev_evt))
    return _PendingEP("sync", backend, None, (), (), extra=backend.dispatch_backward(gx_c, gw_c, handle))


def _finish_dispatch_bwd(pending: _PendingEP, target_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor | None]:
    if pending.kind in ("noop", "sync"):
        grad_x, grad_w = pending.extra
    else:
        _wait_ep_event(pending.evt)
        grad_x, grad_w = pending.tensors_to_record
        _record_on_current_stream(grad_x, grad_w)
        pending.keep_alive = ()
    if grad_x.dtype != target_dtype:
        grad_x = grad_x.to(target_dtype)
    return grad_x, grad_w


def _set_sync_gradients(trainer, flag: bool | None) -> None:
    if flag is not None:
        GradientState()._set_sync_gradients(flag)
        acc = getattr(trainer, "accelerator", None)
        if acc is not None and getattr(acc, "gradient_state", None) is not None:
            acc.gradient_state._set_sync_gradients(flag)
    rep_sync = getattr(trainer, "_ep_replicated_sync", None)
    if rep_sync is not None:
        if flag is None:
            rep_sync._sync_gradients_override = None
        elif callable(getattr(rep_sync, "set_sync_gradients", None)):
            rep_sync.set_sync_gradients(flag)


def _dense_layer_fwd_no_grad(
    layer_idx: int,
    block: nn.Module,
    h_in: torch.Tensor,
    rows: PackedRows,
    causal_mask_mapping: dict[str, torch.Tensor | None],
    runners: dict[int, GraphedDenseBlockRunner] | None,
) -> torch.Tensor:
    attn_mask = causal_mask_mapping.get(getattr(block, "block_type", None))
    if runners is not None and layer_idx in runners:
        return runners[layer_idx].forward_no_grad(h_in, rows, attn_mask)
    with torch.no_grad():
        return block(
            h_in,
            attention_mask=attn_mask,
            position_ids=rows.position_ids,
            cache=None,
            use_cache=False,
            **rows.kwargs,
        )


def _dense_layer_bwd_recompute(
    layer_idx: int,
    block: nn.Module,
    h_in: torch.Tensor,
    dh_out: torch.Tensor,
    rows: PackedRows,
    causal_mask_mapping: dict[str, torch.Tensor | None],
    runners: dict[int, GraphedDenseBlockRunner] | None,
) -> torch.Tensor:
    attn_mask = causal_mask_mapping.get(getattr(block, "block_type", None))
    if runners is not None and layer_idx in runners:
        return runners[layer_idx].backward_recompute(h_in, dh_out, rows, attn_mask)
    h_leaf = h_in.detach().requires_grad_(True)
    out = block(
        h_leaf,
        attention_mask=attn_mask,
        position_ids=rows.position_ids,
        cache=None,
        use_cache=False,
        **rows.kwargs,
    )
    out.backward(dh_out)
    return h_leaf.grad.detach()


def _moe_norm_route_no_grad(
    block: nn.Module,
    moe: EPNemotronHMoELayer,
    h_in: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        normed = block.norm(h_in.to(dtype=block.norm.weight.dtype))
        flat = normed.view(-1, normed.shape[-1])
        topk_idx, topk_w = moe._route_hidden_states(flat)
        wire_in = moe.fc1_latent_proj(flat) if moe._has_latent_proj else flat
    return normed, wire_in, topk_idx.long(), topk_w.float()


def _moe_shared_no_grad(moe: EPNemotronHMoELayer, normed: torch.Tensor) -> torch.Tensor | None:
    if getattr(moe, moe._shared_expert_attr, None) is None:
        return None
    with torch.no_grad():
        return moe._shared_expert_output(normed)


def _moe_compute_experts_tbo(
    moe: EPNemotronHMoELayer,
    recv_x: torch.Tensor,
    recv_idx: torch.Tensor | None,
    recv_w: torch.Tensor | None,
    recv_counts: tuple[int, ...] | None,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    if (
        env_flag("HALO_NEMOTRON_FP8_MOE", False)
        and not getattr(moe, "_halo_fp8_moe_patched", False)
        and moe._use_grouped_mm
        and recv_x.shape[0] > 0
        and moe._use_fused_relu2
        and not (moe._expert_adapters_enabled and bool(moe._expert_lora_attrs))
    ):
        sorted_tokens, offs, sorted_token_idx, sorted_weights, _sorted_expert_ids, inv_map = (
            moe._sort_tokens_for_grouped_mm(recv_x, recv_idx, recv_w, recv_counts=recv_counts)
        )
        with torch.amp.autocast("cuda", dtype=compute_dtype):
            expert_out = fp8_moe_ffn(sorted_tokens, moe.up_proj, moe.down_proj, offs)
        from halo.kernels.moe_permute import MoEWeightedUnpermute  # noqa: PLC0415

        padded_hidden = moe._wire_padded_hidden()
        stash_cb = moe.dispatcher.stash_zero_padded if padded_hidden else None
        return MoEWeightedUnpermute.apply(
            expert_out.to(compute_dtype).contiguous(),
            sorted_weights.to(compute_dtype),
            sorted_token_idx,
            inv_map,
            padded_hidden,
            stash_cb,
        )
    return moe._compute_experts(recv_x, recv_idx, recv_w, compute_dtype, recv_counts=recv_counts)


def _moe_routed_no_grad(
    moe: EPNemotronHMoELayer,
    recv_x: torch.Tensor,
    recv_idx: torch.Tensor | None,
    recv_w: torch.Tensor | None,
    recv_counts: tuple[int, ...] | None,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    with torch.no_grad():
        return _moe_compute_experts_tbo(moe, recv_x, recv_idx, recv_w, recv_counts, compute_dtype)


def _moe_routed_bwd(
    moe: EPNemotronHMoELayer,
    save: _MoESave,
    d_expert_out: torch.Tensor,
    compute_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    recv_x_leaf = save.recv_x.detach().requires_grad_(True)
    recv_w_leaf = save.recv_topk_weights.detach().requires_grad_(True) if save.recv_topk_weights is not None else None
    with torch.amp.autocast("cuda", dtype=compute_dtype):
        expert_out = _moe_compute_experts_tbo(
            moe,
            recv_x_leaf,
            save.recv_topk_idx,
            recv_w_leaf,
            save.recv_counts,
            compute_dtype,
        )
    expert_out.backward(d_expert_out)
    d_recv_x = recv_x_leaf.grad.detach() if recv_x_leaf.grad is not None else torch.zeros_like(save.recv_x)
    d_recv_w = (
        recv_w_leaf.grad.detach()
        if (recv_w_leaf is not None and recv_w_leaf.grad is not None)
        else (torch.zeros_like(save.recv_topk_weights) if save.recv_topk_weights is not None else None)
    )
    return d_recv_x, d_recv_w


def _moe_shared_bwd(
    block: nn.Module,
    moe: EPNemotronHMoELayer,
    h_in: torch.Tensor,
    dh_out: torch.Tensor,
) -> torch.Tensor | None:
    if getattr(moe, moe._shared_expert_attr, None) is None:
        return None
    with torch.no_grad():
        normed_val = block.norm(h_in.to(dtype=block.norm.weight.dtype))
    normed_leaf = normed_val.detach().requires_grad_(True)
    shared_out = moe._shared_expert_output(normed_leaf)
    shared_out.backward(dh_out)
    return normed_leaf.grad.detach()


def _moe_router_fc1_norm_bwd(
    block: nn.Module,
    moe: EPNemotronHMoELayer,
    h_in: torch.Tensor,
    dh_out: torch.Tensor,
    d_wire_in: torch.Tensor,
    d_topk_w: torch.Tensor | None,
    d_normed_shared: torch.Tensor | None,
) -> torch.Tensor:
    h_leaf = h_in.detach().requires_grad_(True)
    normed = block.norm(h_leaf.to(dtype=block.norm.weight.dtype))
    flat = normed.view(-1, normed.shape[-1])
    _topk_idx, topk_w = moe._route_hidden_states(flat)
    wire_in = moe.fc1_latent_proj(flat) if moe._has_latent_proj else flat

    tensors = [wire_in]
    grads = [d_wire_in]
    if d_topk_w is not None and topk_w.requires_grad:
        tensors.append(topk_w)
        grads.append(d_topk_w.to(topk_w.dtype))
    if d_normed_shared is not None:
        tensors.append(normed)
        grads.append(d_normed_shared.to(normed.dtype))
    torch.autograd.backward(tensors, grads)
    return dh_out + h_leaf.grad.detach()


def _head_and_loss_bwd(
    trainer,
    backbone: nn.Module,
    head,
    h_last: torch.Tensor,
    rows: PackedRows,
    targets: torch.Tensor,
    widths: list[int],
    logits_to_keep: int,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    group_sizes: torch.Tensor,
    normalizer: torch.Tensor,
    align_to: int,
    already_pruned: bool,
    loss_scale: float,
    tied_embed_param: nn.Parameter | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run ``norm_f`` + chunked head logprobs + DAPO loss backward on detached ``h_last``."""
    h_leaf = h_last.detach().requires_grad_(True)
    h_normed = backbone.norm_f(h_leaf)
    hidden = h_normed[0] if already_pruned else h_normed[0, rows.hidden_index]

    head_inputs = head.head_inputs(hidden)
    n_real = targets.size(0)
    if align_to > 1 and targets.dim() == 1 and n_real > 0:
        pad = (-n_real) % align_to
        if pad:
            head_inputs = tuple(torch.nn.functional.pad(x, (0, 0, 0, pad)) for x in head_inputs)
            targets = torch.nn.functional.pad(targets, (0, pad), value=0)

    logps, _ = head.logprobs(head_inputs, targets, trainer.temperature, False)
    if logps.size(0) != n_real:
        logps = logps[:n_real]

    from halo.trainers.grpo.logprob_scoring import _completion_window  # noqa: PLC0415

    logps_win = _completion_window(logps.split(widths), logits_to_keep)
    per_token_loss, sample_values = trainer._token_objective(
        logps_win, advantages, None, trainer._live_min_log_prob
    )
    trainer._record_sign_metrics(sample_values, advantages, completion_mask)
    loss_mb = offline_loss(
        per_token_loss,
        completion_mask,
        group_sizes,
        loss_type=trainer.loss_type,
        max_completion_length=trainer.max_completion_length,
        normalizer=normalizer,
    )
    scaled_loss = loss_mb * loss_scale
    tied_head_grad = None
    if tied_embed_param is not None and tied_embed_param.requires_grad:
        # Defer tied lm_head/embedding grad accumulation so post-accumulate hook fires once after embeddings backward.
        norm_f_params = [p for p in backbone.norm_f.parameters() if p.requires_grad]
        grads = torch.autograd.grad(scaled_loss, [h_leaf, tied_embed_param, *norm_f_params])
        dh_last = grads[0].detach()
        tied_head_grad = grads[1].detach()
        for p, g in zip(norm_f_params, grads[2:], strict=True):
            if p.grad is None:
                p.grad = g.clone()
            else:
                p.grad.add_(g)
    else:
        scaled_loss.backward()
        dh_last = h_leaf.grad.detach()
    return loss_mb.detach(), dh_last, tied_head_grad


def is_nemotron_tbo_eligible(trainer, model: nn.Module, inputs: dict[str, Any]) -> bool:
    """Return ``True`` when ``HALO_NEMOTRON_TBO=1`` and the run satisfies all TBO invariants."""
    if not env_flag("HALO_NEMOTRON_TBO", False):
        return False
    if not trainer.model.training:
        return False
    if trainer.parallelism_config.is_cp_mode or trainer._pp_runner is not None:
        return False
    if not getattr(trainer, "_packs_microbatches", False):
        return False
    if trainer.beta != 0.0 or trainer.loss_type != "dapo":
        return False
    if getattr(trainer, "_armed_completion_term", None) is not None:
        return False
    if getattr(trainer, "_armed_candidate_ids", None) is not None:
        return False
    if getattr(trainer, "_fsdp_wrapped", False) or getattr(trainer.args, "torch_compile", False):
        return False
    if not isinstance(inputs, dict) or "prompt_input_ids" not in inputs:
        return False
    bsz = inputs["prompt_input_ids"].size(0)
    if bsz < 2 or bsz % 2 != 0:
        return False
    unwrapped = trainer.accelerator.unwrap_model(model)
    if not model_type_matches(getattr(unwrapped, "config", None), "nemotron_h"):
        return False
    ep_cfg = getattr(trainer, "_ep_config", None)
    if ep_cfg is None or ep_cfg.ep_size <= 1 or ep_cfg.expert_tp_size != 1:
        return False
    for m in unwrapped.modules():
        if (
            getattr(m, "_capture_routing", False)
            or getattr(m, "_forced_topk_indices", None) is not None
            or getattr(m, BALANCING_BIASES_ATTR, None) is not None
            or getattr(m, "expert_load_counter", None) is not None
        ):
            return False
    return True


def _get_cudagraph_runners(trainer, backbone: nn.Module) -> dict[int, GraphedDenseBlockRunner] | None:
    if not env_flag("HALO_NEMOTRON_CUDAGRAPH", False):
        return None
    cached = getattr(trainer, "_nemotron_cg_runners", None)
    if cached is not None and cached[0] is backbone:
        return cached[1]
    pool = torch.cuda.graph_pool_handle() if torch.cuda.is_available() else None
    has_rep_sync = getattr(trainer, "_ep_replicated_sync", None) is not None
    runners: dict[int, GraphedDenseBlockRunner] = {}
    for idx, block in enumerate(backbone.layers):
        btype = getattr(block, "block_type", None)
        if btype in _MIXER_BLOCK_TYPES and _is_plain_cuda_module(block):
            runners[idx] = GraphedDenseBlockRunner(
                idx, block, pool, allow_bwd_graph_with_hooks=has_rep_sync
            )
    trainer._nemotron_cg_runners = (backbone, runners)
    return runners


def run_nemotron_tbo_step(
    trainer,
    model: nn.Module,
    inputs: dict[str, Any],
    normalizer: torch.Tensor,
) -> torch.Tensor:
    """Execute one full 4+4 Balanced TBO step (forward + backward + grad accumulation) on Nemotron-H."""
    from halo.trainers.grpo.logprob_scoring import (  # noqa: PLC0415
        dense_row_spans,
        host_row_spans,
        validate_row_spans,
    )

    unwrapped = trainer.accelerator.unwrap_model(model)
    backbone = trainer._resolved_hidden_backbone(unwrapped)
    head = trainer._head_projector(unwrapped)

    if env_flag("HALO_NEMOTRON_FP8_DENSE", False):
        refresh_nemotron_fp8_weight_cache(unwrapped)

    input_ids, attention_mask, logits_to_keep = trainer._joined_rows(inputs)
    completion_mask = inputs["completion_attention_mask"]
    advantages = inputs["advantage"]
    group_sizes = inputs["group_size"]

    stashed = getattr(trainer, "_stashed_cpu_row_spans", None)
    trainer._stashed_cpu_row_spans = None
    spans_ncomps = None
    if stashed is not None:
        pm_id, cm_id, table = stashed
        if id(inputs["prompt_attention_mask"]) == pm_id and id(completion_mask) == cm_id:
            validate_row_spans(table)
            spans_ncomps = host_row_spans(table)
    if spans_ncomps is None:
        spans_ncomps = dense_row_spans(attention_mask, logits_to_keep)
    spans, n_comps = spans_ncomps
    widths = [max(nc, 1) for nc in n_comps]
    lengths = [hi - lo for lo, hi in spans]

    mb0_idx, mb1_idx = partition_balanced_halves(lengths)

    markers = segment_markers_for(unwrapped.config)
    if not markers.cu_seq_lens and is_flash_attn_implementation(effective_attn_implementation(unwrapped.config)):
        markers = SegmentMarkers(seq_idx=markers.seq_idx, cu_seq_lens=True)
    align_to = trainer._effective_packed_token_align(unwrapped)

    rows0 = build_packed_rows(
        input_ids[mb0_idx],
        [spans[i] for i in mb0_idx],
        [widths[i] for i in mb0_idx],
        markers,
        align_to=align_to,
    )
    rows1 = build_packed_rows(
        input_ids[mb1_idx],
        [spans[i] for i in mb1_idx],
        [widths[i] for i in mb1_idx],
        markers,
        align_to=align_to,
    )

    completion_ids = trainer._scored_targets(input_ids[:, -logits_to_keep:], slice(None))
    targets0 = torch.cat([completion_ids[i, : widths[i]] for i in mb0_idx])
    targets1 = torch.cat([completion_ids[i, : widths[i]] for i in mb1_idx])
    widths0 = [widths[i] for i in mb0_idx]
    widths1 = [widths[i] for i in mb1_idx]

    last_mixer_idx = can_prune_nemotron_tail(unwrapped) if env_flag("HALO_NEMOTRON_PRUNE_L51", False) else None
    prune_before_idx = (last_mixer_idx + 1) if last_mixer_idx is not None else None

    segments, trailing_dense = decompose_nemotron_segments(backbone)
    if not segments:
        raise RuntimeError("run_nemotron_tbo_step found zero EPNemotronHMoELayer segments on NemotronHModel")

    # Warm & ensure DeepEP buffers for both microbatches upfront under one generation scope.
    bump_forward_generation()
    max_tokens = max(rows0.input_ids.size(1), rows1.input_ids.size(1))
    compute_dtype = next(
        (p.dtype for p in backbone.parameters() if p.dtype in (torch.bfloat16, torch.float16)),
        torch.bfloat16,
    )
    single_slot = env_flag("HALO_NEMOTRON_TBO_SINGLE_SLOT", True)
    slot1 = 0 if single_slot else 1
    for seg in segments:
        seg.moe_layer._warm_expert_kernels(
            rows0.input_ids.device, compute_dtype, seg.moe_layer.hidden_dim, seg.moe_layer.top_k
        )
        seg.moe_layer.dispatcher.ensure_slot(0, max_tokens, seg.moe_layer.top_k)
        if not single_slot and isinstance(seg.moe_layer.dispatcher.backend, _ElasticBackend):
            seg.moe_layer.dispatcher.ensure_slot(1, max_tokens, seg.moe_layer.top_k)

    runners = _get_cudagraph_runners(trainer, backbone)
    tbo_mode = (env_str("HALO_NEMOTRON_TBO_MODE", "overlap") or "overlap").strip().lower()
    use_overlap = tbo_mode != "sequential"
    ga_steps = max(1, int(getattr(trainer.args, "gradient_accumulation_steps", 1) or 1))
    loss_scale = 1.0 / ga_steps
    sync_at_end = bool(trainer.accelerator.sync_gradients)

    emb_weight = getattr(backbone.embeddings, "weight", None)
    tied_embed_param = emb_weight if (emb_weight is not None and head.weight.data_ptr() == emb_weight.data_ptr()) else None

    # Temporarily disable GradientCheckpointingLayer wrapper so our manual 52/52 recompute runs cleanly.
    prev_gc_flags = [getattr(layer, "gradient_checkpointing", False) for layer in backbone.layers]
    for layer in backbone.layers:
        if hasattr(layer, "gradient_checkpointing"):
            layer.gradient_checkpointing = False

    orig_sync = GradientState().sync_gradients
    rep_sync = getattr(trainer, "_ep_replicated_sync", None)
    orig_rep_override = getattr(rep_sync, "_sync_gradients_override", None) if rep_sync is not None else None
    try:
        with torch.no_grad():
            h0 = backbone.embeddings(rows0.input_ids)
            h1 = backbone.embeddings(rows1.input_ids)
            mask0 = build_nemotron_causal_mask_mapping(backbone, h0, rows0.position_ids)
            mask1 = build_nemotron_causal_mask_mapping(backbone, h1, rows1.position_ids)

        dense_saves0: dict[int, torch.Tensor] = {}
        dense_saves1: dict[int, torch.Tensor] = {}
        moe_saves0: list[_MoESave] = []
        moe_saves1: list[_MoESave] = []
        pre0: list[tuple[int, ...] | None] = [None]
        pre1: list[tuple[int, ...] | None] = [None]

        def _run_dense_prefix(
            seg_dense: tuple[tuple[int, nn.Module], ...],
            h: torch.Tensor,
            rows: PackedRows,
            mask_map: dict,
            saves: dict[int, torch.Tensor],
            pre_prune_holder: list[tuple[int, ...] | None],
        ) -> torch.Tensor:
            for idx, block in seg_dense:
                if prune_before_idx is not None and idx == prune_before_idx:
                    pre_prune_holder[0] = tuple(h.shape)
                    h = h[:, rows.hidden_index, :]
                saves[idx] = h.detach()
                h = _dense_layer_fwd_no_grad(idx, block, h, rows, mask_map, runners)
            return h

        def _maybe_prune_before_moe(
            moe_idx: int, h: torch.Tensor, rows: PackedRows, pre_prune_holder: list[tuple[int, ...] | None]
        ) -> torch.Tensor:
            if prune_before_idx is not None and moe_idx == prune_before_idx:
                pre_prune_holder[0] = tuple(h.shape)
                return h[:, rows.hidden_index, :]
            return h

        # ========================== FORWARD (52/52 no_grad, saves only layer inputs) ==========================
        if use_overlap:
            # Prologue for segment 0, mb0
            seg0 = segments[0]
            h0 = _run_dense_prefix(seg0.dense_layers, h0, rows0, mask0, dense_saves0, pre0)
            h0 = _maybe_prune_before_moe(seg0.moe_idx, h0, rows0, pre0)
            normed0, wire_in0, topk_idx0, topk_w0 = _moe_norm_route_no_grad(seg0.moe_block, seg0.moe_layer, h0)

            n_segs = len(segments)
            for s_idx, seg in enumerate(segments):
                moe = seg.moe_layer
                block = seg.moe_block

                # 1. Prep disp0 -> queue DensePrefix_s(mb1) + Router_s(mb1) + Shared_s(mb0) -> launch disp0
                prep_d0 = _prep_dispatch_fwd(moe, wire_in0, topk_idx0, topk_w0, slot=0)
                h1 = _run_dense_prefix(seg.dense_layers, h1, rows1, mask1, dense_saves1, pre1)
                h1 = _maybe_prune_before_moe(seg.moe_idx, h1, rows1, pre1)
                normed1, wire_in1, topk_idx1, topk_w1 = _moe_norm_route_no_grad(block, moe, h1)
                shared0 = _moe_shared_no_grad(moe, normed0)
                pend_d0 = _launch_dispatch_fwd(moe, prep_d0)

                # 2. Wait disp0 -> prep disp1 -> queue Routed_s(mb0) -> launch disp1
                recv_x0, r_idx0, r_w0, handle0, r_cnt0 = _finish_dispatch_fwd(pend_d0)
                prep_d1 = _prep_dispatch_fwd(moe, wire_in1, topk_idx1, topk_w1, slot=slot1)
                routed_in0 = _moe_routed_no_grad(moe, recv_x0, r_idx0, r_w0, r_cnt0, compute_dtype)
                pend_d1 = _launch_dispatch_fwd(moe, prep_d1)

                # 3. Wait disp1 -> launch comb0 -> queue Routed_s(mb1) + Shared_s(mb1)
                recv_x1, r_idx1, r_w1, handle1, r_cnt1 = _finish_dispatch_fwd(pend_d1)
                pend_c0 = _launch_combine_fwd(moe, routed_in0, r_w0, handle0, slot=0)
                routed_in1 = _moe_routed_no_grad(moe, recv_x1, r_idx1, r_w1, r_cnt1, compute_dtype)
                shared1 = _moe_shared_no_grad(moe, normed1)

                # 4. Wait comb0 -> launch comb1 -> finish mb0 MoE + next DensePrefix_{s+1}(mb0) + Router_{s+1}(mb0)
                comb0 = _finish_combine_fwd(pend_c0)
                pend_c1 = _launch_combine_fwd(moe, routed_in1, r_w1, handle1, slot=slot1)

                moe_saves0.append(
                    _MoESave(
                        h_in=h0.detach(),
                        recv_x=recv_x0.detach(),
                        recv_topk_idx=r_idx0.detach() if r_idx0 is not None else None,
                        recv_topk_weights=r_w0.detach() if r_w0 is not None else None,
                        handle=handle0,
                        recv_counts=r_cnt0,
                        combined=comb0.detach() if moe._has_latent_proj else None,
                    )
                )
                routed0 = moe.fc2_latent_proj(comb0) if moe._has_latent_proj else comb0
                h0 = h0 + routed0.view_as(h0) + (shared0 if shared0 is not None else 0)

                if s_idx + 1 < n_segs:
                    next_seg = segments[s_idx + 1]
                    h0 = _run_dense_prefix(next_seg.dense_layers, h0, rows0, mask0, dense_saves0, pre0)
                    h0 = _maybe_prune_before_moe(next_seg.moe_idx, h0, rows0, pre0)
                    normed0, wire_in0, topk_idx0, topk_w0 = _moe_norm_route_no_grad(
                        next_seg.moe_block, next_seg.moe_layer, h0
                    )

                comb1 = _finish_combine_fwd(pend_c1)
                moe_saves1.append(
                    _MoESave(
                        h_in=h1.detach(),
                        recv_x=recv_x1.detach(),
                        recv_topk_idx=r_idx1.detach() if r_idx1 is not None else None,
                        recv_topk_weights=r_w1.detach() if r_w1 is not None else None,
                        handle=handle1,
                        recv_counts=r_cnt1,
                        combined=comb1.detach() if moe._has_latent_proj else None,
                    )
                )
                routed1 = moe.fc2_latent_proj(comb1) if moe._has_latent_proj else comb1
                h1 = h1 + routed1.view_as(h1) + (shared1 if shared1 is not None else 0)
        else:
            # Sequential segment execution (parity & debug mode)
            for slot_id, h_mb, rows_mb, mask_mb, d_saves, m_saves, pre_holder in (
                (0, h0, rows0, mask0, dense_saves0, moe_saves0, pre0),
                (slot1, h1, rows1, mask1, dense_saves1, moe_saves1, pre1),
            ):
                cur_h = h_mb
                for seg in segments:
                    cur_h = _run_dense_prefix(seg.dense_layers, cur_h, rows_mb, mask_mb, d_saves, pre_holder)
                    cur_h = _maybe_prune_before_moe(seg.moe_idx, cur_h, rows_mb, pre_holder)
                    moe = seg.moe_layer
                    block = seg.moe_block
                    normed, wire_in, topk_idx, topk_w = _moe_norm_route_no_grad(block, moe, cur_h)
                    shared = _moe_shared_no_grad(moe, normed)
                    pend_d = _launch_dispatch_fwd(
                        moe, _prep_dispatch_fwd(moe, wire_in, topk_idx, topk_w, slot=slot_id)
                    )
                    recv_x, r_idx, r_w, handle, r_cnt = _finish_dispatch_fwd(pend_d)
                    routed_in = _moe_routed_no_grad(moe, recv_x, r_idx, r_w, r_cnt, compute_dtype)
                    comb = _finish_combine_fwd(_launch_combine_fwd(moe, routed_in, r_w, handle, slot=slot_id))
                    m_saves.append(
                        _MoESave(
                            h_in=cur_h.detach(),
                            recv_x=recv_x.detach(),
                            recv_topk_idx=r_idx.detach() if r_idx is not None else None,
                            recv_topk_weights=r_w.detach() if r_w is not None else None,
                            handle=handle,
                            recv_counts=r_cnt,
                            combined=comb.detach() if moe._has_latent_proj else None,
                        )
                    )
                    routed = moe.fc2_latent_proj(comb) if moe._has_latent_proj else comb
                    cur_h = cur_h + routed.view_as(cur_h) + (shared if shared is not None else 0)
                if rows_mb is rows0:
                    h0 = cur_h
                else:
                    h1 = cur_h

        for idx, block in trailing_dense:
            if prune_before_idx is not None and idx == prune_before_idx:
                pre0[0] = tuple(h0.shape)
                h0 = h0[:, rows0.hidden_index, :]
                pre1[0] = tuple(h1.shape)
                h1 = h1[:, rows1.hidden_index, :]
            dense_saves0[idx] = h0.detach()
            h0 = _dense_layer_fwd_no_grad(idx, block, h0, rows0, mask0, runners)
            dense_saves1[idx] = h1.detach()
            h1 = _dense_layer_fwd_no_grad(idx, block, h1, rows1, mask1, runners)

        h0_pre_prune_shape, h1_pre_prune_shape = pre0[0], pre1[0]
        already_pruned = prune_before_idx is not None

        # ========================== HEAD + LOSS FORWARD & BACKWARD ==========================
        _set_sync_gradients(trainer, False)
        loss0, dh0, tied_g0 = _head_and_loss_bwd(
            trainer,
            backbone,
            head,
            h0,
            rows0,
            targets0,
            widths0,
            logits_to_keep,
            advantages[mb0_idx],
            completion_mask[mb0_idx],
            group_sizes[mb0_idx],
            normalizer,
            align_to,
            already_pruned,
            loss_scale,
            tied_embed_param,
        )
        _set_sync_gradients(trainer, sync_at_end)
        loss1, dh1, tied_g1 = _head_and_loss_bwd(
            trainer,
            backbone,
            head,
            h1,
            rows1,
            targets1,
            widths1,
            logits_to_keep,
            advantages[mb1_idx],
            completion_mask[mb1_idx],
            group_sizes[mb1_idx],
            normalizer,
            align_to,
            already_pruned,
            loss_scale,
            tied_embed_param,
        )
        total_loss = (loss0 + loss1) * loss_scale

        # ========================== BACKWARD (52/52 full recompute) ==========================
        for idx, block in reversed(trailing_dense):
            _set_sync_gradients(trainer, False)
            dh0 = _dense_layer_bwd_recompute(idx, block, dense_saves0.pop(idx), dh0, rows0, mask0, runners)
            if prune_before_idx is not None and idx == prune_before_idx:
                dh0_full = dh0.new_zeros(h0_pre_prune_shape)
                dh0_full[:, rows0.hidden_index, :] = dh0
                dh0 = dh0_full
            _set_sync_gradients(trainer, sync_at_end)
            dh1 = _dense_layer_bwd_recompute(idx, block, dense_saves1.pop(idx), dh1, rows1, mask1, runners)
            if prune_before_idx is not None and idx == prune_before_idx:
                dh1_full = dh1.new_zeros(h1_pre_prune_shape)
                dh1_full[:, rows1.hidden_index, :] = dh1
                dh1 = dh1_full

        def _fc2_bwd_or_view(moe: EPNemotronHMoELayer, save: _MoESave, dh: torch.Tensor) -> torch.Tensor:
            flat_dh = dh.view(-1, dh.shape[-1])
            if not moe._has_latent_proj:
                return flat_dh
            comb_leaf = save.combined.detach().requires_grad_(True)
            moe.fc2_latent_proj(comb_leaf).backward(flat_dh)
            save.combined = None
            return comb_leaf.grad.detach()

        def _unprune_if_needed(
            moe_idx: int, dh: torch.Tensor, rows: PackedRows, pre_shape: tuple[int, ...] | None
        ) -> torch.Tensor:
            if prune_before_idx is not None and moe_idx == prune_before_idx:
                full = dh.new_zeros(pre_shape)
                full[:, rows.hidden_index, :] = dh
                return full
            return dh

        if use_overlap:
            n_segs = len(segments)
            last_s = n_segs - 1
            # Prologue: launch combine_bwd(last_s, mb0)
            last_seg = segments[last_s]
            _set_sync_gradients(trainer, False)
            d_comb0 = _fc2_bwd_or_view(last_seg.moe_layer, moe_saves0[last_s], dh0)
            pend_cb0 = _launch_combine_bwd(last_seg.moe_layer, d_comb0, moe_saves0[last_s].handle, slot=0)

            for s_idx in range(last_s, -1, -1):
                seg = segments[s_idx]
                moe = seg.moe_layer
                block = seg.moe_block
                save0 = moe_saves0[s_idx]
                save1 = moe_saves1[s_idx]

                # 1. Shared_bwd(s, mb0) + fc2_bwd(s, mb1) overlapped with combine_bwd(s, mb0)
                _set_sync_gradients(trainer, False)
                d_norm_sh0 = _moe_shared_bwd(block, moe, save0.h_in, dh0)
                _set_sync_gradients(trainer, sync_at_end)
                d_comb1 = _fc2_bwd_or_view(moe, save1, dh1)

                # 2. Wait cb0 -> launch cb1 -> Shared_bwd(s, mb1) + Routed_bwd(s, mb0)
                d_exp0 = _finish_combine_bwd(pend_cb0, compute_dtype)
                pend_cb1 = _launch_combine_bwd(moe, d_comb1, save1.handle, slot=slot1)
                _set_sync_gradients(trainer, sync_at_end)
                d_norm_sh1 = _moe_shared_bwd(block, moe, save1.h_in, dh1)
                _set_sync_gradients(trainer, False)
                d_rx0, d_rw0 = _moe_routed_bwd(moe, save0, d_exp0, compute_dtype)

                # 3. Wait cb1 -> launch db0 -> Routed_bwd(s, mb1)
                d_exp1 = _finish_combine_bwd(pend_cb1, compute_dtype)
                pend_db0 = _launch_dispatch_bwd(moe, d_rx0, d_rw0, save0.handle, slot=0)
                _set_sync_gradients(trainer, sync_at_end)
                d_rx1, d_rw1 = _moe_routed_bwd(moe, save1, d_exp1, compute_dtype)

                # 4. Wait db0 -> launch db1 -> Router+fc1+norm_bwd(s, mb0) + DensePrefix_bwd(s, mb0)
                d_wire0, d_tw0 = _finish_dispatch_bwd(pend_db0, block.norm.weight.dtype)
                pend_db1 = _launch_dispatch_bwd(moe, d_rx1, d_rw1, save1.handle, slot=slot1)
                _set_sync_gradients(trainer, False)
                dh0 = _moe_router_fc1_norm_bwd(block, moe, save0.h_in, dh0, d_wire0, d_tw0, d_norm_sh0)
                save0.h_in = save0.recv_x = save0.recv_topk_idx = save0.recv_topk_weights = None
                dh0 = _unprune_if_needed(seg.moe_idx, dh0, rows0, h0_pre_prune_shape)
                for d_idx, d_block in reversed(seg.dense_layers):
                    dh0 = _dense_layer_bwd_recompute(d_idx, d_block, dense_saves0.pop(d_idx), dh0, rows0, mask0, runners)

                # 5. Wait db1 -> immediately launch cb0(s-1) if s > 0 -> Router+fc1+norm_bwd(s, mb1) + DensePrefix_bwd(s, mb1)
                d_wire1, d_tw1 = _finish_dispatch_bwd(pend_db1, block.norm.weight.dtype)
                if s_idx > 0:
                    prev_seg = segments[s_idx - 1]
                    _set_sync_gradients(trainer, False)
                    prev_d_comb0 = _fc2_bwd_or_view(prev_seg.moe_layer, moe_saves0[s_idx - 1], dh0)
                    pend_cb0 = _launch_combine_bwd(
                        prev_seg.moe_layer, prev_d_comb0, moe_saves0[s_idx - 1].handle, slot=0
                    )
                _set_sync_gradients(trainer, sync_at_end)
                dh1 = _moe_router_fc1_norm_bwd(block, moe, save1.h_in, dh1, d_wire1, d_tw1, d_norm_sh1)
                save1.h_in = save1.recv_x = save1.recv_topk_idx = save1.recv_topk_weights = None
                dh1 = _unprune_if_needed(seg.moe_idx, dh1, rows1, h1_pre_prune_shape)
                for d_idx, d_block in reversed(seg.dense_layers):
                    dh1 = _dense_layer_bwd_recompute(d_idx, d_block, dense_saves1.pop(d_idx), dh1, rows1, mask1, runners)
        else:
            for mb_id, rows_mb, mask_mb, d_saves, m_saves, dh_mb, pre_shape, sync_flag in (
                (0, rows0, mask0, dense_saves0, moe_saves0, dh0, h0_pre_prune_shape, False),
                (1, rows1, mask1, dense_saves1, moe_saves1, dh1, h1_pre_prune_shape, sync_at_end),
            ):
                _set_sync_gradients(trainer, sync_flag)
                cur_dh = dh_mb
                for s_idx in range(len(segments) - 1, -1, -1):
                    seg = segments[s_idx]
                    moe = seg.moe_layer
                    block = seg.moe_block
                    save = m_saves[s_idx]
                    d_comb = _fc2_bwd_or_view(moe, save, cur_dh)
                    d_exp = _finish_combine_bwd(
                        _launch_combine_bwd(moe, d_comb, save.handle, slot=(0 if mb_id == 0 else slot1)), compute_dtype
                    )
                    d_norm_sh = _moe_shared_bwd(block, moe, save.h_in, cur_dh)
                    d_rx, d_rw = _moe_routed_bwd(moe, save, d_exp, compute_dtype)
                    d_wire, d_tw = _finish_dispatch_bwd(
                        _launch_dispatch_bwd(moe, d_rx, d_rw, save.handle, slot=(0 if mb_id == 0 else slot1)), block.norm.weight.dtype
                    )
                    cur_dh = _moe_router_fc1_norm_bwd(block, moe, save.h_in, cur_dh, d_wire, d_tw, d_norm_sh)
                    save.h_in = save.recv_x = save.recv_topk_idx = save.recv_topk_weights = None
                    cur_dh = _unprune_if_needed(seg.moe_idx, cur_dh, rows_mb, pre_shape)
                    for d_idx, d_block in reversed(seg.dense_layers):
                        cur_dh = _dense_layer_bwd_recompute(
                            d_idx, d_block, d_saves.pop(d_idx), cur_dh, rows_mb, mask_mb, runners
                        )
                if mb_id == 0:
                    dh0 = cur_dh
                else:
                    dh1 = cur_dh

        # Embeddings backward
        _set_sync_gradients(trainer, False)
        emb0 = backbone.embeddings(rows0.input_ids)
        emb0.backward(dh0)
        if tied_embed_param is not None and tied_embed_param.requires_grad:
            for tg in (tied_g0, tied_g1):
                if tg is not None:
                    if tied_embed_param.grad is None:
                        tied_embed_param.grad = tg.clone()
                    else:
                        tied_embed_param.grad.add_(tg)
        _set_sync_gradients(trainer, sync_at_end)
        emb1 = backbone.embeddings(rows1.input_ids)
        emb1.backward(dh1)

        return total_loss.detach()
    finally:
        _set_sync_gradients(trainer, orig_sync)
        if rep_sync is not None:
            rep_sync._sync_gradients_override = orig_rep_override
        for layer, was_gc in zip(backbone.layers, prev_gc_flags, strict=True):
            if hasattr(layer, "gradient_checkpointing"):
                layer.gradient_checkpointing = was_gc
