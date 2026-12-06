"""Inkling 2 and Inkling-2-Mini patched forwards: fused Triton attention residuals (zero-cat tuples & inside-ckpt
loop messages), exact fp32 message gates, direct BSHD causal short convolutions, compact rank-factorized Hopper
Triton attention, dropout-free shared LoRA, 16-aligned masked chunked softcap CE, and loop-aware selective GC."""

from __future__ import annotations

import functools
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from peft.tuners.lora.layer import Linear as LoraLinear
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from halo.kernels.inkling2 import (
    can_fuse_block_attn_res,
    fused_block_attn_res,
    fused_dynamic_short_conv,
    fused_head_norm_transpose,
    fused_lora_linear,
    fused_message_gate,
    fused_rms_norm,
    fused_shared_lora,
    fused_short_conv,
    sigmoid_gate,
    warm_inkling2_kernels,
)
from halo.kernels.inkling2_attention import inkling2_triton_relative_attention_compact
from halo.kernels.softcap_cross_entropy import fused_masked_softcap_ce, warm_softcap_ce_kernel
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import RecomputeScope, patch_layer_forward, scoped_checkpoint_func
from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
_PLAIN_CAUSAL_ATTR = "_inkling2_is_plain_causal"

_scoped_non_reentrant_ckpt = scoped_checkpoint_func(functools.partial(torch_checkpoint, use_reentrant=False))
_offload_streams: dict[torch.device, torch.cuda.Stream] = {}
logger = logging.getLogger(__name__)


def _is_plain_tensor(t: torch.Tensor) -> bool:
    """Plain Tensor (not DTensor or quantized subclass), without importing ``torch.distributed``."""
    return type(t.data) is torch.Tensor


def _is_zero_logits_to_keep(logits_to_keep: int | torch.Tensor) -> bool:
    return isinstance(logits_to_keep, int) and not isinstance(logits_to_keep, bool) and logits_to_keep == 0


def _get_offload_stream(device: torch.device) -> torch.cuda.Stream:
    stream = _offload_streams.get(device)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _offload_streams[device] = stream
    return stream


def _async_h2d(
    buf: torch.Tensor,
    device: torch.device,
    d2h_evt: torch.cuda.Event,
    compute_stream: torch.cuda.Stream,
    copy_stream: torch.cuda.Stream,
) -> tuple[torch.Tensor, torch.cuda.Event]:
    """Allocate destination on ``compute_stream`` to avoid caching-allocator pool splits across streams."""
    dst = torch.empty(buf.shape, dtype=buf.dtype, device=device)
    alloc_evt = torch.cuda.Event()
    alloc_evt.record(compute_stream)
    with torch.cuda.stream(copy_stream):
        copy_stream.wait_event(alloc_evt)
        copy_stream.wait_event(d2h_evt)
        dst.copy_(buf, non_blocking=True)
        h2d_evt = torch.cuda.Event()
        h2d_evt.record(copy_stream)
    dst.record_stream(copy_stream)
    return dst, h2d_evt


def _extract_nodrop_lora(module: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float] | None:
    """``(weight, lora_a, lora_b, scaling)`` for a frozen-base dropout-free single-adapter ``LoraLinear``."""
    if not isinstance(module, LoraLinear) or not x.is_cuda:
        return None
    if module.merged or module.disable_adapters or len(module.active_adapters) != 1:
        return None
    adapter = module.active_adapters[0]
    if adapter not in module.lora_A or adapter in module.lora_variant:
        return None
    base = module.get_base_layer()
    if type(base) is not nn.Linear or base.bias is not None or base.weight.requires_grad:
        return None
    dropout = module.lora_dropout[adapter]
    if isinstance(dropout, nn.Dropout) and module.training and float(dropout.p) != 0.0:
        return None
    if not isinstance(dropout, (nn.Dropout, nn.Identity)):
        return None
    la = module.lora_A[adapter].weight
    lb = module.lora_B[adapter].weight
    w = base.weight
    if not (w.is_cuda and la.is_cuda and lb.is_cuda):
        return None
    if w.dtype != x.dtype or la.dtype != x.dtype or lb.dtype != x.dtype:
        return None
    if not (_is_plain_tensor(w) and _is_plain_tensor(la) and _is_plain_tensor(lb)):
        return None
    return w, la, lb, float(module.scaling[adapter])


def _call_maybe_fused_lora(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    spec = _extract_nodrop_lora(module, x)
    if spec is not None:
        return fused_lora_linear(x, *spec)
    return module(x)


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Fused 2-pass Triton block attention residual on CUDA (K <= 4, Q <= 4), plain matmul fallback elsewhere."""
    if isinstance(block_states, tuple):
        blocks = block_states
    elif (
        partial_block_states.is_cuda
        and _is_plain_tensor(partial_block_states)
        and _is_plain_tensor(block_states)
        and _is_plain_tensor(self.query)
        and block_states.shape[-2] <= 4
    ):
        blocks = block_states.unbind(-2)
    else:
        blocks = None
    if blocks is not None:
        n_queries = 1 if self.query.ndim == 1 else self.query.shape[0]
        if (
            _is_plain_tensor(partial_block_states)
            and _is_plain_tensor(self.query)
            and all(_is_plain_tensor(b) for b in blocks)
            and can_fuse_block_attn_res(len(blocks), n_queries, partial_block_states, blocks)
        ):
            return fused_block_attn_res(blocks, partial_block_states, self.query, eps=self.norm.eps).unbind(0)
        if isinstance(block_states, tuple):
            block_states = (
                torch.stack(blocks, dim=-2)
                if blocks
                else partial_block_states.new_empty(*partial_block_states.shape[:-1], 0, partial_block_states.shape[-1])
            )

    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _can_fuse_message_gate(self, hidden_states: torch.Tensor, message: torch.Tensor) -> bool:
    if not (hidden_states.is_cuda and message.is_cuda):
        return False
    if hidden_states.dtype == torch.float64 or message.dtype == torch.float64:
        return False
    dp, fp, mp = self.down_proj, self.forget_gate_proj, self.message_gate_proj
    # Require bare nn.Linear (not PEFT-wrapped) with frozen weights and power-of-2 rank >= 16.
    if type(dp) is not nn.Linear or type(fp) is not nn.Linear or type(mp) is not nn.Linear:
        return False
    if dp.bias is not None or fp.bias is not None or mp.bias is not None:
        return False
    if dp.weight.requires_grad or fp.weight.requires_grad or mp.weight.requires_grad:
        return False
    if not (
        _is_plain_tensor(hidden_states)
        and _is_plain_tensor(message)
        and _is_plain_tensor(dp.weight)
        and _is_plain_tensor(fp.weight)
        and _is_plain_tensor(mp.weight)
    ):
        return False
    rank = dp.weight.shape[0]
    return rank >= 16 and (rank & (rank - 1)) == 0 and fp.weight.dtype == mp.weight.dtype


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``, fused in exact IEEE fp32 on CUDA when frozen."""
    if _can_fuse_message_gate(self, hidden_states, message):
        return fused_message_gate(
            hidden_states,
            message,
            self.down_proj.weight,
            self.forget_gate_proj.weight,
            self.message_gate_proj.weight,
            eps=self.norm.eps,
        )
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages over previous pass's block states: fused Triton on CUDA (K <= 4), matmuls elsewhere."""
    if isinstance(block_states, tuple):
        blocks = block_states
    elif (
        partial_block_states.is_cuda
        and _is_plain_tensor(partial_block_states)
        and _is_plain_tensor(block_states)
        and _is_plain_tensor(self.query)
        and block_states.shape[-2] <= 4
    ):
        blocks = block_states.unbind(-2)
    else:
        blocks = None
    if blocks is not None:
        q_layer = self.query[loop_layer_idx]
        if (
            _is_plain_tensor(partial_block_states)
            and _is_plain_tensor(self.query)
            and all(_is_plain_tensor(b) for b in blocks)
            and can_fuse_block_attn_res(len(blocks), q_layer.shape[0], partial_block_states, blocks)
        ):
            # [4, ..., H] -> [..., 4, H]
            out = fused_block_attn_res(blocks, partial_block_states, q_layer, eps=self.norm.eps)
            return out.movedim(0, -2)
        if isinstance(block_states, tuple):
            block_states = (
                torch.stack(blocks, dim=-2)
                if blocks
                else partial_block_states.new_empty(*partial_block_states.shape[:-1], 0, partial_block_states.shape[-1])
            )

    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _relative_distance_forward(upstream):
    """Zero-stride ``[q_len, q_len]`` stand-in for uncached forwards, avoiding dense int64 distance matrices."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, emits compact ``[batch, heads, q_len, rel_extent]`` logits."""

    def forward(self, hidden_states, relative_distance, position_ids):
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets per-call compact-logits and ``document_positions`` attributes on a decoder layer's submodules."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    if getattr(position_ids, _PLAIN_CAUSAL_ATTR, False):
        return False
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _validate_and_get_conv_positions(convolution, hidden_states: torch.Tensor) -> torch.Tensor | None:
    """Validate packed-document shape rules without GPU-CPU sync on plain causal rows."""
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2 or getattr(positions, _PLAIN_CAUSAL_ATTR, False):
        return None
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return None
    if hidden_states.shape[0] != 1 and _has_restart(positions):
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return positions


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2 or getattr(positions, _PLAIN_CAUSAL_ATTR, False):
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _can_fuse_short_conv(self, hidden_states: torch.Tensor, cache, kwargs: dict) -> bool:
    return (
        cache is None
        and kwargs.get("seq_idx") is None
        and hidden_states.is_cuda
        and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and _is_plain_tensor(hidden_states)
        and _is_plain_tensor(self.conv1d.weight)
        and self.conv_kernel_size <= 8
    )


def _short_convolution_forward(upstream):
    """Fused direct-BSHD Triton causal conv on CUDA (handling document restarts without ``nonzero`` sync), upstream on
    CPU or under a KV cache."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if _can_fuse_short_conv(self, hidden_states, cache, kwargs):
            positions = _validate_and_get_conv_positions(self, hidden_states)
            return fused_short_conv(hidden_states, self.conv1d.weight, self.conv1d.bias, conv_mask, positions)
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """Fused direct-BSHD Triton dynamic causal conv on CUDA (no pad/unfold/flip), upstream on CPU or under KV cache."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if (
            cache is None
            and kwargs.get("seq_idx") is None
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and _is_plain_tensor(hidden_states)
            and _is_plain_tensor(self.static_weight)
            and self.conv_kernel_size <= 8
            and (hidden_states.shape[-1] // self.num_heads) <= 256
        ):
            positions = _validate_and_get_conv_positions(self, hidden_states)
            dyn_w = self.weight_proj(dynamic_input)
            return fused_dynamic_short_conv(hidden_states, dyn_w, self.static_weight, conv_mask, positions)
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


def _apply_head_norm_fast(norm_mod: nn.Module, states: torch.Tensor, position_ids, *, transpose_bhsd: bool):
    """Dispatch frozen-scale head norms to ``fused_head_norm_transpose``."""
    scale = getattr(norm_mod, "scale", None)
    if scale is not None and (scale.requires_grad or not _is_plain_tensor(scale)):
        out = norm_mod(states, position_ids) if hasattr(norm_mod, "log_scale") or scale is not None else norm_mod(states)
        return out.transpose(1, 2).contiguous() if transpose_bhsd else out
    if hasattr(norm_mod, "log_scale"):
        return fused_head_norm_transpose(
            states,
            mode=2,
            scale=scale,
            position_ids=position_ids,
            threshold=norm_mod.l2_clip.threshold,
            log_alpha=norm_mod.log_scale.log_scaling_alpha,
            log_n_floor=norm_mod.log_scale.log_scaling_n_floor,
            transpose_bhsd=transpose_bhsd,
        )
    if scale is not None:
        return fused_head_norm_transpose(
            states, mode=1, scale=scale, threshold=norm_mod.threshold, transpose_bhsd=transpose_bhsd
        )
    if hasattr(norm_mod, "threshold"):
        return fused_head_norm_transpose(states, mode=0, threshold=norm_mod.threshold, transpose_bhsd=transpose_bhsd)
    return fused_head_norm_transpose(states, mode=3, eps=norm_mod.eps, transpose_bhsd=transpose_bhsd)


def _fast_attention_forward(
    attn: nn.Module,
    hidden_states: torch.Tensor,
    key_hidden_states: torch.Tensor,
    value_hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
) -> torch.Tensor:
    batch, seq_len, _ = hidden_states.shape
    shared_all = key_hidden_states is hidden_states and value_hidden_states is hidden_states
    q_spec = _extract_nodrop_lora(attn.q_proj.linear, hidden_states)
    r_spec = _extract_nodrop_lora(attn.relative_position_bias.linear, hidden_states)
    if shared_all and q_spec is not None and r_spec is not None:
        k_spec = _extract_nodrop_lora(attn.k_proj.linear, hidden_states)
        v_spec = _extract_nodrop_lora(attn.v_proj.linear, hidden_states)
        if k_spec is not None and v_spec is not None:
            q_raw, k_raw, v_raw, r_raw = fused_shared_lora(hidden_states, (q_spec, k_spec, v_spec, r_spec))
        else:
            q_raw, r_raw = fused_shared_lora(hidden_states, (q_spec, r_spec))
            k_raw = _call_maybe_fused_lora(attn.k_proj.linear, key_hidden_states)
            v_raw = _call_maybe_fused_lora(attn.v_proj.linear, value_hidden_states)
    elif q_spec is not None and r_spec is not None:
        q_raw, r_raw = fused_shared_lora(hidden_states, (q_spec, r_spec))
        k_raw = _call_maybe_fused_lora(attn.k_proj.linear, key_hidden_states)
        v_raw = _call_maybe_fused_lora(attn.v_proj.linear, value_hidden_states)
    else:
        q_raw = _call_maybe_fused_lora(attn.q_proj.linear, hidden_states)
        k_raw = _call_maybe_fused_lora(attn.k_proj.linear, key_hidden_states)
        v_raw = _call_maybe_fused_lora(attn.v_proj.linear, value_hidden_states)
        r_raw = _call_maybe_fused_lora(attn.relative_position_bias.linear, hidden_states)

    q = _apply_head_norm_fast(
        attn.q_proj.norm, q_raw.view(batch, seq_len, attn.num_heads, attn.head_dim), position_ids, transpose_bhsd=True
    )
    k_conv = attn.k_proj.sconv(k_raw, key_hidden_states, conv_mask=conv_mask)
    k = _apply_head_norm_fast(
        attn.k_proj.norm,
        k_conv.view(batch, seq_len, attn.num_key_value_heads, attn.head_dim),
        position_ids,
        transpose_bhsd=True,
    )
    v_conv = attn.v_proj.sconv(v_raw, value_hidden_states, conv_mask=conv_mask)
    v = _apply_head_norm_fast(
        attn.v_proj.norm,
        v_conv.view(batch, seq_len, attn.num_key_value_heads, attn.head_dim),
        position_ids,
        transpose_bhsd=True,
    )
    r_states = _apply_head_norm_fast(
        attn.relative_position_bias.norm,
        r_raw.view(batch, seq_len, attn.num_heads, -1),
        position_ids,
        transpose_bhsd=False,
    )
    sinks = attn.sink_proj(hidden_states)  # [B, S, Hq]
    attn_out = inkling2_triton_relative_attention_compact(
        q,
        k,
        v,
        r_states,
        attn.relative_position_bias.proj,
        sinks,
        attention_mask=attention_mask,
        position_ids=position_ids,
        scaling=attn.scaling,
        sliding_window=attn.sliding_window,
    )
    gate_raw = attn.o_proj.gate_proj(hidden_states)
    gated = sigmoid_gate(attn_out.view(batch, seq_len, -1), gate_raw)
    return _call_maybe_fused_lora(attn.o_proj.linear, gated)


def _can_use_fast_attention(attn: nn.Module, hidden_states: torch.Tensor, cache, kwargs: dict) -> bool:
    if (
        cache is not None
        or attn.config._attn_implementation != INKLING2_RELATIVE_FLEX
        or (attn.training and attn.attention_dropout)
        or kwargs.get("seq_idx") is not None
    ):
        return False
    if not (hidden_states.is_cuda and _is_plain_tensor(hidden_states)):
        return False
    if not _is_plain_tensor(attn.relative_position_bias.proj):
        return False
    return (
        hidden_states.dtype in (torch.bfloat16, torch.float16)
        and attn.head_dim in (64, 128)
        and attn.num_heads % attn.num_key_value_heads == 0
        and (attn.sliding_window is None or attn.sliding_window == attn.rel_extent)
        and attn.rel_extent >= 16
        and attn.relative_position_bias.proj.dtype == hidden_states.dtype
    )


def _attention_forward_wrapper(upstream, *, is_full: bool):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, hidden_states, *args, **kwargs):
        if is_full:
            if len(args) >= 4:
                key_h, val_h, attn_mask, _rel_dist = args[:4]
                conv_mask = args[4] if len(args) > 4 else kwargs.get("conv_mask")
                cache = args[5] if len(args) > 5 else kwargs.get("cache")
            else:
                key_h = args[0] if len(args) > 0 else kwargs.get("key_hidden_states")
                val_h = args[1] if len(args) > 1 else kwargs.get("value_hidden_states")
                attn_mask = args[2] if len(args) > 2 else kwargs.get("attention_mask")
                conv_mask = kwargs.get("conv_mask")
                cache = kwargs.get("cache")
        else:
            attn_mask = args[0] if len(args) > 0 else kwargs.get("attention_mask")
            conv_mask = args[2] if len(args) > 2 else kwargs.get("conv_mask")
            cache = args[3] if len(args) > 3 else kwargs.get("cache")
            key_h = args[4] if len(args) > 4 else kwargs.get("key_hidden_states")
            val_h = args[5] if len(args) > 5 else kwargs.get("value_hidden_states")
            if key_h is None:
                key_h = hidden_states
            if val_h is None:
                val_h = hidden_states
        pos = kwargs.get("position_ids")
        if (
            pos is not None
            and _can_use_fast_attention(self, hidden_states, cache, kwargs)
            and (attn_mask is None or attn_mask.dim() == 2)
        ):
            return _fast_attention_forward(self, hidden_states, key_h, val_h, attn_mask, conv_mask, pos), None
        return upstream(self, hidden_states, *args, **kwargs)

    return forward


# ---------------------------------------------------------------------------
# Fast Zero-Cat Loop Backbone + Inside-Ckpt Messages + Selective GC
# ---------------------------------------------------------------------------


def _run_short_conv_with_res(conv_mod: nn.Module, x: torch.Tensor, conv_mask, res_add, out_dtype: torch.dtype):
    if (
        x.is_cuda
        and _is_plain_tensor(x)
        and _is_plain_tensor(conv_mod.conv1d.weight)
        and conv_mod.conv_kernel_size <= 8
    ):
        positions = _validate_and_get_conv_positions(conv_mod, x)
        return fused_short_conv(
            x, conv_mod.conv1d.weight, conv_mod.conv1d.bias, conv_mask, positions, res_add=res_add, out_dtype=out_dtype
        )
    out = conv_mod(x, conv_mask=conv_mask)
    if res_add is None:
        return out.to(out_dtype)
    return (res_add.float() + out.float()).to(out_dtype)


def _run_attn_sublayer(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    blocks: tuple[torch.Tensor, ...],
    msg_mod: nn.Module | None,
    loop_layer_idx: int,
    prev_blocks: tuple[torch.Tensor, ...],
    prev_hidden: torch.Tensor | None,
    attn_mask: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    dtype = hidden_states.dtype
    block_residual = hidden_states
    is_full = layer.attention_type == "full_attention"
    has_msg = msg_mod is not None and prev_hidden is not None

    if has_msg:
        # Runs INSIDE checkpoint frame: keeps only (prev_blocks, prev_hidden) shared across all loop layers.
        q_layer = msg_mod.query[loop_layer_idx]
        if can_fuse_block_attn_res(len(prev_blocks), q_layer.shape[0], prev_hidden, prev_blocks):
            msgs = fused_block_attn_res(prev_blocks, prev_hidden, q_layer, eps=msg_mod.norm.eps)
            q_msg, k_msg, v_msg, mlp_msg = msgs.unbind(0)
        else:
            q_msg, k_msg, v_msg, mlp_msg = _message_attention_residual_forward(
                msg_mod, prev_blocks, prev_hidden, loop_layer_idx
            ).unbind(-2)
    else:
        q_msg = k_msg = v_msg = mlp_msg = None

    if is_full:
        if layer.attention_input is None:
            qh = kh = vh = hidden_states
        else:
            qh, kh, vh = _block_attention_residual_forward(layer.attention_input, blocks, hidden_states)
        if has_msg:
            qh = _message_gate_forward(layer.q_message_gate, qh, q_msg)
            kh = _message_gate_forward(layer.k_message_gate, kh, k_msg)
            vh = _message_gate_forward(layer.v_message_gate, vh, v_msg)
        q_ln = fused_rms_norm(qh, layer.q_input_layernorm.weight, layer.q_input_layernorm.variance_epsilon, out_dtype=dtype)
        k_ln = fused_rms_norm(kh, layer.k_input_layernorm.weight, layer.k_input_layernorm.variance_epsilon, out_dtype=dtype)
        v_ln = fused_rms_norm(vh, layer.v_input_layernorm.weight, layer.v_input_layernorm.variance_epsilon, out_dtype=dtype)
    else:
        h = (
            hidden_states
            if layer.attention_input is None
            else _block_attention_residual_forward(layer.attention_input, blocks, hidden_states)[0]
        )
        ln = layer.input_layernorm
        if has_msg:
            q_ln = fused_rms_norm(_message_gate_forward(layer.q_message_gate, h, q_msg), ln.weight, ln.variance_epsilon, out_dtype=dtype)
            k_ln = fused_rms_norm(_message_gate_forward(layer.k_message_gate, h, k_msg), ln.weight, ln.variance_epsilon, out_dtype=dtype)
            v_ln = fused_rms_norm(_message_gate_forward(layer.v_message_gate, h, v_msg), ln.weight, ln.variance_epsilon, out_dtype=dtype)
        else:
            q_ln = k_ln = v_ln = fused_rms_norm(h, ln.weight, ln.variance_epsilon, out_dtype=dtype)

    attn = layer.self_attn
    for conv in (attn.k_proj.sconv, attn.v_proj.sconv, layer.post_attention_convolution, layer.post_mlp_convolution):
        conv.document_positions = position_ids
    try:
        if _can_use_fast_attention(attn, q_ln, None, {}) and (attn_mask is None or attn_mask.dim() == 2):
            attn_out = _fast_attention_forward(attn, q_ln, k_ln, v_ln, attn_mask, conv_mask, position_ids)
        else:
            rel_dist = torch.zeros((), dtype=torch.long, device=q_ln.device).expand(q_ln.shape[1], q_ln.shape[1])
            attn.relative_position_bias.emits_compact_logits = attn.config._attn_implementation == INKLING2_RELATIVE_FLEX
            attn_out, _ = attn(
                hidden_states=q_ln,
                key_hidden_states=k_ln,
                value_hidden_states=v_ln,
                attention_mask=attn_mask,
                relative_distance=rel_dist,
                conv_mask=conv_mask,
                position_ids=position_ids,
            )
        if layer.is_block_boundary:
            residual = _run_short_conv_with_res(layer.post_attention_convolution, attn_out, conv_mask, None, dtype).float()
        else:
            residual = _run_short_conv_with_res(
                layer.post_attention_convolution, attn_out, conv_mask, block_residual, torch.float32
            )
    finally:
        for conv in (attn.k_proj.sconv, attn.v_proj.sconv, layer.post_attention_convolution, layer.post_mlp_convolution):
            conv.document_positions = None
    return residual, mlp_msg


def _run_mlp_sublayer(
    layer: nn.Module,
    residual: torch.Tensor,
    mlp_blocks: tuple[torch.Tensor, ...],
    mlp_msg: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    ckpt_mlp: bool = False,
) -> torch.Tensor:
    h = _block_attention_residual_forward(layer.mlp_input, mlp_blocks, residual)[0]
    if mlp_msg is not None:
        h = _message_gate_forward(layer.mlp_message_gate, h, mlp_msg)
    pln = layer.post_attention_layernorm
    mlp_in = fused_rms_norm(h, pln.weight, pln.variance_epsilon, out_dtype=out_dtype)
    mlp_out = _scoped_non_reentrant_ckpt(layer.mlp, mlp_in) if ckpt_mlp else layer.mlp(mlp_in)
    layer.post_mlp_convolution.document_positions = position_ids
    try:
        return _run_short_conv_with_res(layer.post_mlp_convolution, mlp_out, conv_mask, residual, out_dtype)
    finally:
        layer.post_mlp_convolution.document_positions = None


class _OffloadLayerCall(torch.autograd.Function):
    """Non-reentrant layer checkpoint offloading the boundary ``hidden_states`` to pinned CPU RAM on a dedicated copy
    stream with 1-call-ahead compute-stream backward H2D prefetch."""

    @staticmethod
    def forward(ctx, hidden_states, run_fn, state_box, prev_box, *extra_tensors):
        device = hidden_states.device
        compute_stream = torch.cuda.current_stream(device)
        copy_stream = _get_offload_stream(device)
        ready_evt = torch.cuda.Event()
        ready_evt.record(compute_stream)
        raw_buf = state_box.get("buf")
        if raw_buf is None or raw_buf.numel() < hidden_states.numel() or raw_buf.dtype != hidden_states.dtype:
            raw_buf = torch.empty(hidden_states.numel(), dtype=hidden_states.dtype, pin_memory=True)
            state_box["buf"] = raw_buf
        buf = raw_buf[: hidden_states.numel()].view(hidden_states.shape)
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(ready_evt)
            buf.copy_(hidden_states, non_blocking=True)
            d2h_evt = torch.cuda.Event()
            d2h_evt.record(copy_stream)
        hidden_states.record_stream(copy_stream)
        state_box["view"] = buf
        state_box["d2h_evt"] = d2h_evt
        state_box["prefetched"] = None

        scope = RecomputeScope()
        with torch.no_grad(), scope:
            out = run_fn(hidden_states, *extra_tensors)

        ctx.run_fn = run_fn
        ctx.scope = scope
        ctx.state_box = state_box
        ctx.prev_box = prev_box
        ctx.device = device
        ctx.h_requires_grad = hidden_states.requires_grad
        ctx.extra_requires_grad = tuple(t.requires_grad for t in extra_tensors)
        ctx.save_for_backward(*extra_tensors)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        device = ctx.device
        compute_stream = torch.cuda.current_stream(device)
        copy_stream = _get_offload_stream(device)
        box = ctx.state_box
        pref = box.pop("prefetched", None)
        if pref is not None:
            h_gpu, h2d_evt = pref
        else:
            h_gpu, h2d_evt = _async_h2d(box["view"], device, box["d2h_evt"], compute_stream, copy_stream)
        # Prefetch the preceding offloaded call while this call recomputes.
        prev = ctx.prev_box
        if prev is not None and prev.get("view") is not None and prev.get("prefetched") is None:
            prev["prefetched"] = _async_h2d(prev["view"], device, prev["d2h_evt"], compute_stream, copy_stream)
        compute_stream.wait_event(h2d_evt)
        box["view"] = None
        box["d2h_evt"] = None

        extra_saved = ctx.saved_tensors
        h_det = h_gpu.detach().requires_grad_(ctx.h_requires_grad)
        extra_det = tuple(t.detach().requires_grad_(rg) for t, rg in zip(extra_saved, ctx.extra_requires_grad, strict=True))
        with torch.enable_grad(), ctx.scope:
            out = ctx.run_fn(h_det, *extra_det)
            torch.autograd.backward(out, grad_out)
        gh = h_det.grad if h_det.requires_grad else None
        g_extra = tuple(t.grad if t.requires_grad else None for t in extra_det)
        return (gh, None, None, None, *g_extra)


def _plan_inkling2_selective_gc(
    text_model: nn.Module,
    call_specs: list[tuple[bool, bool]],
    tokens: int,
    device: torch.device,
) -> list[str]:
    """Greedy per-logical-call checkpoint plan returning one mode per call: ``'none'``, ``'attn_only'``,
    ``'moe_only'``, ``'full'``, or ``'offload'``. Never mutates ``layer.gradient_checkpointing``."""
    n_calls = len(call_specs)
    any_gc = any(getattr(layer, "gradient_checkpointing", False) for layer in text_model.layers)
    if not any_gc or not text_model.training or not torch.is_grad_enabled():
        return ["none"] * n_calls

    cfg = text_model.config
    h = int(cfg.hidden_size)
    hq = int(cfg.num_attention_heads)
    hkv = int(cfg.num_key_value_heads)
    d = int(cfg.head_dim)
    d_rel = int(cfg.d_rel)
    extent = int(cfg.rel_extent)
    top_k = int(cfg.num_experts_per_tok)
    inter = int(cfg.moe_intermediate_size)
    vocab = int(getattr(cfg, "unpadded_vocab_size", cfg.vocab_size))

    trainable_bytes = getattr(text_model, "_inkling2_trainable_bytes", None)
    if trainable_bytes is None:
        trainable_bytes = sum(p.numel() * p.element_size() for p in text_model.parameters() if p.requires_grad)
        text_model._inkling2_trainable_bytes = trainable_bytes
    missing_grad_bytes = sum(
        p.numel() * p.element_size() for p in text_model.parameters() if p.requires_grad and p.grad is None
    )
    opt_reserve = max(64 << 20, 2 * trainable_bytes + (64 << 20)) + missing_grad_bytes

    total_bytes = torch.cuda.get_device_properties(device).total_memory
    alloc_bytes = torch.cuda.memory_allocated(device)

    boundary_b = max(1, tokens * h * 2)
    # Saved per uncheckpointed MoE call: gate_up + expert_out + fp32 mlp_h + fp32 residual + mlp_in/out + sort meta.
    moe_b = max(1, int(tokens * (top_k * (2 * inter + h) * 2 + 12 * h + 1536) * 1.06))
    # Saved per uncheckpointed Attention+Conv+Gate+Norm call (compact rel_states, zero frozen sconv x save; loop passes
    # also keep 4 fp32 messages + 4 fp32 message-gate outputs = +36*h).
    attn_slide_b = max(1, int(tokens * (14 * h + 12 * hq * d + 8 * hkv * d + 4 * hq * d_rel) * 1.06))
    attn_loop_b = max(1, int(tokens * (50 * h + 12 * hq * d + 8 * hkv * d + 4 * hq * d_rel) * 1.06))
    attn_full_b = max(1, int(tokens * (24 * h + 12 * hq * d + 12 * hkv * d + 4 * hq * d_rel) * 1.06))
    attn_full_loop_b = max(1, int(tokens * (58 * h + 12 * hq * d + 12 * hkv * d + 4 * hq * d_rel) * 1.06))
    # Extra fp32 mlp_msg retained across the boundary when attention is checkpointed and MoE is uncheckpointed.
    msg_boundary_b = max(1, tokens * h * 4)

    # Reserve transient peak: head logits chunk (<=512 MiB) vs backward recompute (rb_chunk freed before mlp runs).
    rb_chunk = min(384 * 1024 * 1024, tokens * hq * extent * 2)
    head_transient = min(512 * 1024 * 1024, tokens * (((vocab + 15) // 16) * 16) * 2) + (128 << 20)
    bwd_transient = max(attn_full_loop_b + 2 * rb_chunk, attn_full_loop_b + moe_b) + boundary_b
    transient_b = max(head_transient, bwd_transient) + (384 << 20)
    safety_floor = 2_000_000_000

    # Extra shared block/message residual boundary tensors (~10 tensors of [T, H] bf16).
    shared_blocks_b = 10 * boundary_b
    budget = total_bytes - alloc_bytes - opt_reserve - n_calls * boundary_b - shared_blocks_b - transient_b - safety_floor

    if budget < 0:
        n_offload = min(n_calls, (-budget + boundary_b - 1) // boundary_b)
        return ["offload" if i < n_offload else "full" for i in range(n_calls)]

    # Start with all calls full-checkpointed; greedily uncheckpoint sublayers by ms saved per GiB.
    attn_ckpt = [True] * n_calls
    moe_ckpt = [True] * n_calls

    def _attn_cost(is_full: bool, has_msg: bool) -> int:
        if is_full:
            return attn_full_loop_b if has_msg else attn_full_b
        return attn_loop_b if has_msg else attn_slide_b

    # 1. Full-attention sublayers first (non-loop cheapest per ms, then loop), tail-first.
    for want_msg in (False, True):
        for i in range(n_calls - 1, -1, -1):
            is_full, has_msg = call_specs[i]
            if is_full and has_msg == want_msg:
                c = _attn_cost(True, has_msg)
                if budget >= c:
                    attn_ckpt[i] = False
                    budget -= c

    # 2. MoE sublayers next (grouped_mm + softcapped_silu), tail-first so backward frees them earliest.
    for i in range(n_calls - 1, -1, -1):
        _, has_msg = call_specs[i]
        c = moe_b + (msg_boundary_b if (has_msg and attn_ckpt[i]) else 0)
        if budget >= c:
            moe_ckpt[i] = False
            budget -= c

    # 3. Sliding-attention sublayers last (non-loop first since 2.3x smaller than loop), tail-first.
    for want_msg in (False, True):
        for i in range(n_calls - 1, -1, -1):
            is_full, has_msg = call_specs[i]
            if (not is_full) and has_msg == want_msg:
                c = _attn_cost(False, has_msg) - (msg_boundary_b if (has_msg and not moe_ckpt[i]) else 0)
                if budget >= c:
                    attn_ckpt[i] = False
                    budget -= c

    plan = []
    for ac, mc in zip(attn_ckpt, moe_ckpt, strict=True):
        if not ac and not mc:
            plan.append("none")
        elif ac and not mc:
            plan.append("attn_only")
        elif not ac and mc:
            plan.append("moe_only")
        else:
            plan.append("full")
    prev_tok = getattr(text_model, "_inkling2_last_logged_tokens", None)
    if prev_tok != tokens:
        text_model._inkling2_last_logged_tokens = tokens
        counts = {m: plan.count(m) for m in ("none", "attn_only", "moe_only", "full", "offload") if m in plan}
        logger.info(
            f"Inkling2 selective GC plan (tokens={tokens}, alloc={alloc_bytes / (1024**3):.2f} GiB): {counts}"
        )
    return plan


def _text_model_forward(upstream):
    """Zero-cat block-state loop backbone placing ``message_input`` inside each loop layer's checkpoint frame and
    applying logical-call-indexed selective GC on single-GPU CUDA BF16/FP16 runs."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ):
        if (
            cache is not None
            or use_cache
            or kwargs.get("output_hidden_states")
            or kwargs.get("output_attentions")
            or kwargs.get("output_router_logits")
            or kwargs.get("return_dict", True) is False
            or kwargs.get("seq_idx") is not None
            or (input_ids is None) ^ (inputs_embeds is not None)
            or any(hasattr(layer, "unshard") for layer in self.layers)
        ):
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        probe_tensor = inputs_embeds if inputs_embeds is not None else self.embed_tokens.weight
        if not (
            probe_tensor.is_cuda
            and probe_tensor.dtype in (torch.bfloat16, torch.float16)
            and _is_plain_tensor(probe_tensor)
        ):
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        # Verify max block stack depth fits the 4-block tuple kernel.
        cfg = self.config
        n_per_block = int(cfg.n_layers_per_attn_res_block)
        max_blocks = (cfg.num_hidden_layers + n_per_block - 1) // n_per_block
        if max_blocks > 4:
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        batch, seq_len, _ = inputs_embeds.shape
        dtype = inputs_embeds.dtype
        device = inputs_embeds.device

        if position_ids is None:
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
            setattr(position_ids, _PLAIN_CAUSAL_ATTR, True)

        if attention_mask is None:
            full_mask = sliding_mask = conv_mask = None
        elif isinstance(attention_mask, dict):
            full_mask = attention_mask.get("full_attention")
            sliding_mask = attention_mask.get("sliding_attention")
            conv_mask = attention_mask.get("linear_attention")
        else:
            mask_kwargs = {
                "config": cfg,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": None,
                "position_ids": position_ids,
            }
            full_mask = inkling2_loop_modeling.create_causal_mask(**mask_kwargs)
            sliding_mask = inkling2_loop_modeling.create_sliding_window_causal_mask(**mask_kwargs)
            conv_mask = inkling2_loop_modeling.create_recurrent_attention_mask(**mask_kwargs)
        mask_map = {"full_attention": full_mask, "sliding_attention": sliding_mask}

        loop_start = cfg.loop_layer_index_start
        loop_end = cfg.loop_layer_index_end
        num_passes = cfg.loop_num_passes

        call_specs: list[tuple[bool, bool]] = []
        for layer in self.layers[:loop_start]:
            call_specs.append((layer.attention_type == "full_attention", False))
        for pass_idx in range(num_passes):
            for layer in self.layers[loop_start:loop_end]:
                call_specs.append((layer.attention_type == "full_attention", pass_idx > 0))
        for layer in self.layers[loop_end:]:
            call_specs.append((layer.attention_type == "full_attention", False))

        plan = _plan_inkling2_selective_gc(self, call_specs, batch * seq_len, device)
        offload_boxes: list[dict] = getattr(self, "_inkling2_offload_boxes", None)
        if any(m == "offload" for m in plan) and (offload_boxes is None or len(offload_boxes) != len(plan)):
            offload_boxes = [{} for _ in range(len(plan))]
            self._inkling2_offload_boxes = offload_boxes
        prev_offload_box: dict | None = None
        call_idx = 0

        def _exec_layer(
            layer: nn.Module,
            h_in: torch.Tensor,
            cur_blocks: tuple[torch.Tensor, ...],
            prev_blocks: tuple[torch.Tensor, ...] = (),
            prev_hidden: torch.Tensor | None = None,
            loop_layer_idx: int = 0,
        ) -> torch.Tensor:
            nonlocal call_idx, prev_offload_box
            mode = plan[call_idx]
            my_idx = call_idx
            call_idx += 1
            amask = mask_map[layer.attention_type]
            nb = len(cur_blocks)
            npb = len(prev_blocks)
            msg_mod = self.message_input if prev_hidden is not None else None

            if mode == "none":
                residual, mlp_msg = _run_attn_sublayer(
                    layer, h_in, cur_blocks, msg_mod, loop_layer_idx, prev_blocks, prev_hidden, amask, conv_mask, position_ids
                )
                mlp_blocks = (*cur_blocks, h_in) if layer.is_block_boundary else cur_blocks
                return _run_mlp_sublayer(layer, residual, mlp_blocks, mlp_msg, conv_mask, position_ids, dtype)

            if mode == "moe_only":
                residual, mlp_msg = _run_attn_sublayer(
                    layer, h_in, cur_blocks, msg_mod, loop_layer_idx, prev_blocks, prev_hidden, amask, conv_mask, position_ids
                )
                mlp_blocks = (*cur_blocks, h_in) if layer.is_block_boundary else cur_blocks
                return _run_mlp_sublayer(
                    layer, residual, mlp_blocks, mlp_msg, conv_mask, position_ids, dtype, ckpt_mlp=True
                )

            if mode == "attn_only":
                if msg_mod is not None:
                    def _attn_fn_msg(hx, *rest):
                        cb = rest[:nb]
                        pb = rest[nb : nb + npb]
                        ph = rest[nb + npb]
                        return _run_attn_sublayer(
                            layer, hx, cb, msg_mod, loop_layer_idx, pb, ph, amask, conv_mask, position_ids
                        )

                    residual, mlp_msg = _scoped_non_reentrant_ckpt(_attn_fn_msg, h_in, *cur_blocks, *prev_blocks, prev_hidden)
                else:
                    def _attn_fn_plain(hx, *cb):
                        res, _ = _run_attn_sublayer(
                            layer, hx, cb, None, 0, (), None, amask, conv_mask, position_ids
                        )
                        return res

                    residual = _scoped_non_reentrant_ckpt(_attn_fn_plain, h_in, *cur_blocks)
                    mlp_msg = None
                mlp_blocks = (*cur_blocks, h_in) if layer.is_block_boundary else cur_blocks
                return _run_mlp_sublayer(layer, residual, mlp_blocks, mlp_msg, conv_mask, position_ids, dtype)

            def _full_fn(hx, *rest):
                cb = rest[:nb]
                if msg_mod is not None:
                    pb = rest[nb : nb + npb]
                    ph = rest[nb + npb]
                else:
                    pb, ph = (), None
                residual, mlp_msg = _run_attn_sublayer(
                    layer, hx, cb, msg_mod, loop_layer_idx, pb, ph, amask, conv_mask, position_ids
                )
                mlp_blocks = (*cb, hx) if layer.is_block_boundary else cb
                return _run_mlp_sublayer(layer, residual, mlp_blocks, mlp_msg, conv_mask, position_ids, dtype)

            extra = (*cur_blocks, *prev_blocks, prev_hidden) if msg_mod is not None else cur_blocks
            if mode == "offload":
                box = offload_boxes[my_idx]
                out = _OffloadLayerCall.apply(h_in, _full_fn, box, prev_offload_box, *extra)
                prev_offload_box = box
                return out
            return _scoped_non_reentrant_ckpt(_full_fn, h_in, *extra)

        hidden_states = inputs_embeds
        blocks: tuple[torch.Tensor, ...] = ()

        for layer in self.layers[:loop_start]:
            new_h = _exec_layer(layer, hidden_states, blocks)
            if layer.is_block_boundary:
                blocks = (*blocks, hidden_states)
            hidden_states = new_h

        pre_loop_h, pre_loop_blocks = hidden_states, blocks
        num_pre_blocks = len(pre_loop_blocks)

        for layer in self.layers[loop_start:loop_end]:
            new_h = _exec_layer(layer, hidden_states, blocks)
            if layer.is_block_boundary:
                blocks = (*blocks, hidden_states)
            hidden_states = new_h

        for _loop_idx in range(1, num_passes):
            prev_blocks = blocks[num_pre_blocks + 1 :]
            prev_hidden = hidden_states
            hidden_states, blocks = pre_loop_h, pre_loop_blocks
            for loop_layer_idx, layer in enumerate(self.layers[loop_start:loop_end]):
                new_h = _exec_layer(layer, hidden_states, blocks, prev_blocks, prev_hidden, loop_layer_idx)
                if layer.is_block_boundary:
                    blocks = (*blocks, hidden_states)
                hidden_states = new_h

        for layer in self.layers[loop_end:]:
            new_h = _exec_layer(layer, hidden_states, blocks)
            if layer.is_block_boundary:
                blocks = (*blocks, hidden_states)
            hidden_states = new_h

        final_h = _block_attention_residual_forward(self.final_input, blocks, hidden_states)[0]
        final_h = fused_rms_norm(final_h, self.norm.weight, self.norm.variance_epsilon, out_dtype=dtype)
        return inkling2_loop_modeling.MoeModelOutputWithPast(last_hidden_state=final_h, cache=None)

    return forward


def _can_use_fused_head_ce(self, labels, logits_to_keep, kwargs: dict) -> bool:
    return (
        self.training
        and labels is not None
        and _is_zero_logits_to_keep(logits_to_keep)
        and kwargs.get("return_dict", True) is not False
        and type(self.lm_head) is nn.Linear
        and self.lm_head.bias is None
        and self.lm_head.weight.is_cuda
        and self.lm_head.weight.dtype == torch.bfloat16
        and _is_plain_tensor(self.lm_head.weight)
    )


def _loop_for_conditional_generation_forward(upstream):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if not _can_use_fused_head_ce(self, labels, logits_to_keep, kwargs):
            return upstream(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        softcap = self.config.text_config.final_logit_softcapping
        loss, token_accuracy = fused_masked_softcap_ce(
            outputs.last_hidden_state,
            self.lm_head.weight,
            labels,
            logit_scale=None,
            softcap=softcap,
            num_items_in_batch=num_items_in_batch,
        )
        result = inkling2_loop_modeling.Inkling2LoopCausalLMOutputWithPast(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
            router_logits=outputs.router_logits,
        )
        result["token_accuracy"] = token_accuracy
        return result

    return forward


def _loop_for_causal_lm_forward(upstream):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ):
        if not _can_use_fused_head_ce(self, labels, logits_to_keep, kwargs):
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        softcap = self.config.final_logit_softcapping
        loss, token_accuracy = fused_masked_softcap_ce(
            outputs.last_hidden_state,
            self.lm_head.weight,
            labels,
            logit_scale=None,
            softcap=softcap,
            num_items_in_batch=num_items_in_batch,
        )
        result = inkling2_loop_modeling.Inkling2LoopCausalLMOutputWithPast(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )
        result["token_accuracy"] = token_accuracy
        return result

    return forward


def _warm_inkling2(model: nn.Module) -> None:
    config = getattr(model, "config", None)
    if config is None or not model_type_matches(config, "inkling2"):
        return
    param = next((p for p in model.parameters() if p.is_cuda and p.dtype in (torch.bfloat16, torch.float16)), None)
    if param is None:
        return
    text = text_config(config)
    warm_inkling2_kernels(
        param.device,
        param.dtype,
        hidden_size=int(text.hidden_size),
        num_heads=int(text.num_attention_heads),
        num_kv_heads=int(text.num_key_value_heads),
        head_dim=int(text.head_dim),
        d_rel=int(text.d_rel),
        conv_kernel_size=int(getattr(text, "conv_kernel_size", getattr(text, "sconv_kernel_size", 4))),
        gate_rank=getattr(text, "loop_gate_rank", None),
        num_experts=int(getattr(text, "n_routed_experts", getattr(text, "num_local_experts", 128))),
        top_k=int(text.num_experts_per_tok),
    )
    vocab = int(getattr(text, "unpadded_vocab_size", text.vocab_size))
    warm_softcap_ce_kernel(
        param.device,
        param.dtype,
        has_scale=False,
        has_softcap=bool(getattr(text, "final_logit_softcapping", None)),
        vocab_size=vocab,
    )


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
        "sliding_attention": cls("SlidingAttention").forward,
        "full_attention": cls("FullAttention").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    patch_layer_forward(
        cls("SlidingAttention"), _attention_forward_wrapper(upstream["sliding_attention"], is_full=False)
    )
    patch_layer_forward(cls("FullAttention"), _attention_forward_wrapper(upstream["full_attention"], is_full=True))
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    need_loop_extras = message_residual.forward is not _message_attention_residual_forward
    if need_loop_extras:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if need_loop_extras:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
        text_cls = inkling2_loop_modeling.Inkling2LoopTextModel
        patch_layer_forward(text_cls, _text_model_forward(text_cls.forward))
        fcg_cls = inkling2_loop_modeling.Inkling2LoopForConditionalGeneration
        patch_layer_forward(fcg_cls, _loop_for_conditional_generation_forward(fcg_cls.forward))
        clm_cls = inkling2_loop_modeling.Inkling2LoopForCausalLM
        patch_layer_forward(clm_cls, _loop_for_causal_lm_forward(clm_cls.forward))
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
    register_kernel_warmup(_warm_inkling2)
