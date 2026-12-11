"""Inkling 2 and Inkling-2-Mini patched forwards: fused Triton/CUDA attention residuals (zero-cat tuples & inside-ckpt
loop messages), exact fp32 message gates, direct BSHD causal short convolutions, compact rank-factorized Hopper
FA3/Triton attention, dropout-free shared LoRA, 16-aligned masked chunked softcap CE, and 1-GPU paired CUDA graphs."""

from __future__ import annotations

import functools
import gc
import logging
import math
import os
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from peft.tuners.lora.layer import Linear as LoraLinear
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from halo.env import env_flag
from halo.kernels.inkling2 import (
    can_fuse_block_attn_res,
    fused_block_attn_res,
    fused_block_attn_res_tuple,
    fused_dynamic_short_conv,
    fused_head_norm_transpose,
    fused_lora_linear,
    fused_message_gate,
    fused_message_gate_rms_norm,
    fused_rms_norm,
    fused_shared_lora_packed,
    fused_short_conv,
    sigmoid_gate,
    warm_inkling2_kernels,
)
from halo.kernels.inkling2_attention import (
    inkling2_triton_relative_attention_compact,
    warm_inkling2_triton_attention,
)
from halo.kernels.sm90_inkling2_fused import (
    begin_hoisted_message_pass,
    can_hoist_message_pass,
    run_zerom_message_gate_full_qkv,
    run_zerom_message_gate_qkv,
    run_zerom_message_gate_single,
)
from halo.kernels.softcap_cross_entropy import fused_masked_softcap_ce, warm_softcap_ce_kernel
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import (
    RecomputeScope,
    _declares_non_reentrant,
    patch_layer_forward,
    scoped_checkpoint_func,
)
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
_scoped_non_reentrant_ckpt_norng = scoped_checkpoint_func(
    functools.partial(torch_checkpoint, use_reentrant=False, preserve_rng_state=False)
)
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


def _extract_frozen_plain_linear(module: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """Base weight of a frozen, bias-free, hook-free bare ``nn.Linear`` matching ``x`` on CUDA."""
    if type(module) is not nn.Linear or module.bias is not None:
        return None
    if module._forward_hooks or module._forward_pre_hooks or module._backward_hooks:
        return None
    w = module.weight
    if w.requires_grad or not w.is_cuda or w.dtype != x.dtype or not _is_plain_tensor(w):
        return None
    return w


def _extract_fused_dynamic_sconv_weight(conv: nn.Module, dyn_x: torch.Tensor) -> torch.Tensor | None:
    """Frozen ``weight_proj.weight`` for a CUDA-fusable dynamic short convolution, else ``None``."""
    if (
        not hasattr(conv, "static_weight")
        or not hasattr(conv, "weight_proj")
        or conv._forward_hooks
        or conv._forward_pre_hooks
        or conv._backward_hooks
        or conv.conv_kernel_size > 8
        or not _is_plain_tensor(conv.static_weight)
        or (conv.static_weight.shape[-1] // conv.num_heads) > 256
    ):
        return None
    return _extract_frozen_plain_linear(conv.weight_proj, dyn_x)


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
            return fused_block_attn_res_tuple(blocks, partial_block_states, self.query, eps=self.norm.eps)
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
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``, fused in fp32 (``tf32x3``) on CUDA when frozen."""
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


def _message_gate_rms_norm_forward(
    gate_mod: nn.Module,
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    ln_mod: nn.Module,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fused ``RMSNorm(MessageGate(h, m))`` when both modules are frozen plain CUDA, dropping fp32 ``[T, H]`` save."""
    lw = ln_mod.weight
    if (
        _can_fuse_message_gate(gate_mod, hidden_states, message)
        and lw.is_cuda
        and not lw.requires_grad
        and _is_plain_tensor(lw)
    ):
        return fused_message_gate_rms_norm(
            hidden_states,
            message,
            gate_mod.down_proj.weight,
            gate_mod.forget_gate_proj.weight,
            gate_mod.message_gate_proj.weight,
            lw,
            eps=gate_mod.norm.eps,
            ln_eps=ln_mod.variance_epsilon,
            out_dtype=out_dtype,
        )
    return fused_rms_norm(
        _message_gate_forward(gate_mod, hidden_states, message), lw, ln_mod.variance_epsilon, out_dtype=out_dtype
    )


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


def _is_plain_causal_positions(position_ids: torch.Tensor, seq_len: int) -> bool:
    """Whether every row of ``position_ids`` equals ``[0, 1, ..., seq_len - 1]`` (single host sync, cached)."""
    cached = getattr(position_ids, _PLAIN_CAUSAL_ATTR, None)
    if cached is not None:
        return bool(cached)
    if position_ids.dim() != 2 or position_ids.shape[1] != seq_len:
        setattr(position_ids, _PLAIN_CAUSAL_ATTR, False)
        return False
    if seq_len == 0:
        is_plain = True
    else:
        expected = torch.arange(seq_len, device=position_ids.device, dtype=position_ids.dtype).unsqueeze(0)
        is_plain = bool(torch.equal(position_ids, expected.expand_as(position_ids)))
    setattr(position_ids, _PLAIN_CAUSAL_ATTR, is_plain)
    if is_plain:
        setattr(position_ids, _RESTARTS_ATTR, False)
    return is_plain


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
    k_spec = _extract_nodrop_lora(attn.k_proj.linear, key_hidden_states)
    v_spec = _extract_nodrop_lora(attn.v_proj.linear, value_hidden_states)
    sink_w = _extract_frozen_plain_linear(attn.sink_proj, hidden_states)
    gate_w = _extract_frozen_plain_linear(attn.o_proj.gate_proj, hidden_states)
    k_dyn_w = _extract_fused_dynamic_sconv_weight(attn.k_proj.sconv, key_hidden_states)
    v_dyn_w = _extract_fused_dynamic_sconv_weight(attn.v_proj.sconv, value_hidden_states)

    sinks: torch.Tensor | None = None
    gate_raw: torch.Tensor | None = None
    k_dyn: torch.Tensor | None = None
    v_dyn: torch.Tensor | None = None

    if shared_all and q_spec is not None and r_spec is not None and k_spec is not None and v_spec is not None:
        extras: list[torch.Tensor] = []
        tags: list[str] = []
        for tag, w_ex in (("sink", sink_w), ("gate", gate_w), ("k_dyn", k_dyn_w), ("v_dyn", v_dyn_w)):
            if w_ex is not None:
                extras.append(w_ex)
                tags.append(tag)
        packed = fused_shared_lora_packed(hidden_states, (q_spec, k_spec, v_spec, r_spec), tuple(extras))
        q_raw, k_raw, v_raw, r_raw = packed[:4]
        for tag, tensor in zip(tags, packed[4:], strict=True):
            if tag == "sink":
                sinks = tensor
            elif tag == "gate":
                gate_raw = tensor
            elif tag == "k_dyn":
                k_dyn = tensor
            else:
                v_dyn = tensor
    elif q_spec is not None and r_spec is not None:
        extras_q: list[torch.Tensor] = []
        tags_q: list[str] = []
        if sink_w is not None:
            extras_q.append(sink_w)
            tags_q.append("sink")
        if gate_w is not None:
            extras_q.append(gate_w)
            tags_q.append("gate")
        packed_q = fused_shared_lora_packed(hidden_states, (q_spec, r_spec), tuple(extras_q))
        q_raw, r_raw = packed_q[:2]
        for tag, tensor in zip(tags_q, packed_q[2:], strict=True):
            if tag == "sink":
                sinks = tensor
            else:
                gate_raw = tensor
        if k_spec is not None and k_dyn_w is not None:
            k_raw, k_dyn = fused_shared_lora_packed(key_hidden_states, (k_spec,), (k_dyn_w,))
        else:
            k_raw = _call_maybe_fused_lora(attn.k_proj.linear, key_hidden_states)
        if v_spec is not None and v_dyn_w is not None:
            v_raw, v_dyn = fused_shared_lora_packed(value_hidden_states, (v_spec,), (v_dyn_w,))
        else:
            v_raw = _call_maybe_fused_lora(attn.v_proj.linear, value_hidden_states)
    else:
        q_raw = _call_maybe_fused_lora(attn.q_proj.linear, hidden_states)
        k_raw = _call_maybe_fused_lora(attn.k_proj.linear, key_hidden_states)
        v_raw = _call_maybe_fused_lora(attn.v_proj.linear, value_hidden_states)
        r_raw = _call_maybe_fused_lora(attn.relative_position_bias.linear, hidden_states)

    q = _apply_head_norm_fast(
        attn.q_proj.norm, q_raw.view(batch, seq_len, attn.num_heads, attn.head_dim), position_ids, transpose_bhsd=True
    )
    if k_dyn is not None:
        k_pos = _validate_and_get_conv_positions(attn.k_proj.sconv, k_raw)
        k_conv = fused_dynamic_short_conv(k_raw, k_dyn, attn.k_proj.sconv.static_weight, conv_mask, k_pos)
    else:
        k_conv = attn.k_proj.sconv(k_raw, key_hidden_states, conv_mask=conv_mask)
    k = _apply_head_norm_fast(
        attn.k_proj.norm,
        k_conv.view(batch, seq_len, attn.num_key_value_heads, attn.head_dim),
        position_ids,
        transpose_bhsd=True,
    )
    if v_dyn is not None:
        v_pos = _validate_and_get_conv_positions(attn.v_proj.sconv, v_raw)
        v_conv = fused_dynamic_short_conv(v_raw, v_dyn, attn.v_proj.sconv.static_weight, conv_mask, v_pos)
    else:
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
    if sinks is None:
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
    if gate_raw is None:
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
# Fast Zero-Cat Loop Backbone + Hoisted/Inside-Ckpt Messages + Honest GC
# ---------------------------------------------------------------------------


def _precompute_normed_message_states(
    msg_mod: nn.Module,
    prev_blocks: tuple[torch.Tensor, ...],
    prev_hidden: torch.Tensor,
) -> torch.Tensor:
    """Pure-functional pass-level precompute of ``msg_mod.norm(cat([*prev_blocks, prev_hidden]))`` in fp32."""
    stacked = (
        torch.stack(tuple(t.float() for t in (*prev_blocks, prev_hidden)), dim=-2)
        if prev_blocks
        else prev_hidden.unsqueeze(-2).float()
    )
    return msg_mod.norm(stacked)


def _message_attention_from_normed(
    msg_mod: nn.Module,
    normed_prev: torch.Tensor,
    loop_layer_idx: int,
) -> tuple[torch.Tensor, ...]:
    """Per-layer message attention residual consuming immutable pass-precomputed ``normed_prev``."""
    hidden_size = normed_prev.shape[-1]
    queries = msg_mod.query[loop_layer_idx].float()
    weights = (normed_prev @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ normed_prev).unbind(-2)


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
    msg_pass: tuple | None = None,
    normed_prev: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    dtype = hidden_states.dtype
    block_residual = hidden_states
    is_full = layer.attention_type == "full_attention"
    has_msg = msg_mod is not None and (prev_hidden is not None or msg_pass is not None or normed_prev is not None)
    use_hoisted = msg_pass is not None and has_msg and dtype == torch.bfloat16

    if use_hoisted:
        q_msg = k_msg = v_msg = mlp_msg = None
    elif has_msg and normed_prev is not None:
        q_msg, k_msg, v_msg, mlp_msg = _message_attention_from_normed(msg_mod, normed_prev, loop_layer_idx)
    elif has_msg:
        # Runs INSIDE checkpoint frame: keeps only (prev_blocks, prev_hidden) shared across all loop layers.
        q_layer = msg_mod.query[loop_layer_idx]
        if can_fuse_block_attn_res(len(prev_blocks), q_layer.shape[0], prev_hidden, prev_blocks):
            q_msg, k_msg, v_msg, mlp_msg = fused_block_attn_res_tuple(
                prev_blocks, prev_hidden, q_layer, eps=msg_mod.norm.eps
            )
        else:
            q_msg, k_msg, v_msg, mlp_msg = _message_attention_residual_forward(
                msg_mod, prev_blocks, prev_hidden, loop_layer_idx
            ).unbind(-2)
    else:
        q_msg = k_msg = v_msg = mlp_msg = None

    g_base = loop_layer_idx * 4
    if is_full:
        if layer.attention_input is None:
            qh = kh = vh = hidden_states
        else:
            qh, kh, vh = _block_attention_residual_forward(layer.attention_input, blocks, hidden_states)
        if use_hoisted:
            ptok, pstate = msg_pass
            q_ln, k_ln, v_ln = run_zerom_message_gate_full_qkv(layer, qh, kh, vh, ptok, pstate, g_base)
        elif has_msg:
            q_ln = _message_gate_rms_norm_forward(layer.q_message_gate, qh, q_msg, layer.q_input_layernorm, dtype)
            k_ln = _message_gate_rms_norm_forward(layer.k_message_gate, kh, k_msg, layer.k_input_layernorm, dtype)
            v_ln = _message_gate_rms_norm_forward(layer.v_message_gate, vh, v_msg, layer.v_input_layernorm, dtype)
        else:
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
        if use_hoisted:
            ptok, pstate = msg_pass
            q_ln, k_ln, v_ln = run_zerom_message_gate_qkv(layer, h, ln, ptok, pstate, g_base)
        elif has_msg:
            q_ln = _message_gate_rms_norm_forward(layer.q_message_gate, h, q_msg, ln, dtype)
            k_ln = _message_gate_rms_norm_forward(layer.k_message_gate, h, k_msg, ln, dtype)
            v_ln = _message_gate_rms_norm_forward(layer.v_message_gate, h, v_msg, ln, dtype)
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
    preserve_rng_state: bool = True,
    msg_pass: tuple | None = None,
    loop_layer_idx: int = 0,
) -> torch.Tensor:
    h = _block_attention_residual_forward(layer.mlp_input, mlp_blocks, residual)[0]
    pln = layer.post_attention_layernorm
    if msg_pass is not None and out_dtype == torch.bfloat16:
        ptok, pstate = msg_pass
        mlp_in = run_zerom_message_gate_single(layer.mlp_message_gate, h, pln, ptok, pstate, loop_layer_idx * 4 + 3)
    elif mlp_msg is not None:
        mlp_in = _message_gate_rms_norm_forward(layer.mlp_message_gate, h, mlp_msg, pln, out_dtype)
    else:
        mlp_in = fused_rms_norm(h, pln.weight, pln.variance_epsilon, out_dtype=out_dtype)
    ckpt_fn = _scoped_non_reentrant_ckpt if preserve_rng_state else _scoped_non_reentrant_ckpt_norng
    mlp_out = ckpt_fn(layer.mlp, mlp_in) if ckpt_mlp else layer.mlp(mlp_in)
    layer.post_mlp_convolution.document_positions = position_ids
    try:
        return _run_short_conv_with_res(layer.post_mlp_convolution, mlp_out, conv_mask, residual, out_dtype)
    finally:
        layer.post_mlp_convolution.document_positions = None


class _OffloadLayerCall(torch.autograd.Function):
    """Non-reentrant layer checkpoint offloading the boundary ``hidden_states`` to pinned CPU RAM on a dedicated copy
    stream with 1-call-ahead compute-stream backward H2D prefetch."""

    @staticmethod
    def forward(ctx, hidden_states, grad_anchor, run_fn, state_box, prev_box, *extra_tensors):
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
        try:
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
        finally:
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
        return (gh, None, None, None, None, *g_extra)


_EMBED_INPUT_GRAD_HOOK_NAMES = frozenset({"make_inputs_require_grad", "make_inputs_require_grads"})


def inkling2_cuda_graph_enabled() -> bool:
    return env_flag("HALO_INKLING2_CUDA_GRAPH", True) and not torch.are_deterministic_algorithms_enabled()


def _has_disallowed_module_hooks(module: nn.Module | None, *, allow_embed_input_grad_hook: bool = False) -> bool:
    if module is None:
        return False
    if module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks:
        return True
    if not module._forward_hooks:
        return False
    if not allow_embed_input_grad_hook:
        return True
    return any(getattr(hook, "__name__", "") not in _EMBED_INPUT_GRAD_HOOK_NAMES for hook in module._forward_hooks.values())


def _param_has_hooks(param: nn.Parameter) -> bool:
    return bool(getattr(param, "_backward_hooks", None) or getattr(param, "_post_accumulate_grad_hooks", None))


def _collect_peft_modules(root: nn.Module) -> tuple[nn.Module, ...]:
    return tuple(
        sub
        for sub in root.modules()
        if hasattr(sub, "merged") and isinstance(getattr(sub, "disable_adapters", None), bool)
    )


def _peft_state_snapshot(peft_modules: tuple[nn.Module, ...]) -> tuple[tuple[bool, tuple, bool], ...]:
    snap: list[tuple[bool, tuple, bool]] = []
    for mod in peft_modules:
        aa_attr = getattr(mod, "active_adapters", ())
        aa = aa_attr() if callable(aa_attr) else aa_attr
        snap.append(
            (
                bool(getattr(mod, "disable_adapters", False)),
                tuple(aa) if aa is not None else (),
                bool(getattr(mod, "merged", False)),
            )
        )
    return tuple(snap)


def _cg_backbone_is_safe(text_model: nn.Module) -> tuple[bool, tuple[nn.Parameter, ...]]:
    """Verify 1-GPU, EP=1, hook-free, plain-parameter Inkling-2 text backbone eligible for paired CUDA Graph capture."""
    if not inkling2_cuda_graph_enabled() or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        return False, ()
    embed_mod = getattr(text_model, "embed_tokens", None)
    for layer in text_model.layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and int(getattr(mlp, "ep_size", 1)) != 1:
            return False, ()
    for sub in text_model.modules():
        if _has_disallowed_module_hooks(sub, allow_embed_input_grad_hook=(sub is embed_mod)):
            return False, ()
    trainable = tuple(p for p in text_model.parameters() if p.requires_grad)
    if not trainable:
        return False, ()
    first_dtype = trainable[0].dtype
    total_bytes = 0
    for p in trainable:
        if not p.is_cuda or not _is_plain_tensor(p) or p.dtype != first_dtype or _param_has_hooks(p):
            return False, ()
        total_bytes += p.numel() * p.element_size()
    if total_bytes > (256 << 20):
        return False, ()
    return True, trainable


def _release_cg_state(cg_state: dict | None) -> None:
    if cg_state is None or not cg_state["entries"]:
        return
    if any(entry.pending_backward for entry in cg_state["entries"].values()):
        return
    cg_state["entries"].clear()
    cg_state["pool"] = None
    cg_state["pool_tokens"] = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class _PendingToken:
    """Lifetime sentinel held on autograd ``ctx`` to clear ``pending_backward`` if ``.backward()`` is never called."""

    __slots__ = ("__weakref__",)


def _clear_pending_backward(entry: _CUDAGraphEntry) -> None:
    entry.pending_backward = False


class _CUDAGraphEntry:
    __slots__ = (
        "g_bwd",
        "g_fwd",
        "grad_slices",
        "key",
        "param_ptrs",
        "peft_modules",
        "peft_state",
        "pending_backward",
        "pool",
        "s_dh",
        "s_emb",
        "s_grad_flat",
        "s_grads",
        "s_ids",
        "s_out",
        "s_pos",
        "s_vk",
        "trainable",
    )

    def __init__(
        self,
        key,
        pool,
        g_fwd,
        g_bwd,
        s_ids,
        s_emb,
        s_vk,
        s_pos,
        s_out,
        s_dh,
        trainable,
        s_grad_flat,
        grad_slices,
        s_grads,
        peft_modules: tuple[nn.Module, ...] = (),
        peft_state: tuple[tuple[bool, tuple, bool], ...] = (),
    ):
        self.key = key
        self.pool = pool
        self.g_fwd = g_fwd
        self.g_bwd = g_bwd
        self.s_ids = s_ids
        self.s_emb = s_emb
        self.s_vk = s_vk
        self.s_pos = s_pos
        self.s_out = s_out
        self.s_dh = s_dh
        self.trainable = trainable
        self.param_ptrs = tuple(p.data_ptr() for p in trainable)
        self.s_grad_flat = s_grad_flat
        self.grad_slices = grad_slices
        self.s_grads = s_grads
        self.peft_modules = peft_modules
        self.peft_state = peft_state
        self.pending_backward = False

    def is_valid(self, text_model: nn.Module) -> bool:
        if not all(
            p.requires_grad and p.data_ptr() == ptr and not _param_has_hooks(p)
            for p, ptr in zip(self.trainable, self.param_ptrs, strict=True)
        ):
            return False
        if sum(1 for p in text_model.parameters() if p.requires_grad) != len(self.trainable):
            return False
        embed_mod = getattr(text_model, "embed_tokens", None)
        if any(
            _has_disallowed_module_hooks(sub, allow_embed_input_grad_hook=(sub is embed_mod))
            for sub in text_model.modules()
        ):
            return False
        return _peft_state_snapshot(self.peft_modules) == self.peft_state


class _GraphedBackboneFn(torch.autograd.Function):
    """Replay paired forward/backward CUDA graphs over the text backbone while leaving masked CE outside the graph.
    Returns a cloned output and copies gradients via a single flat clone so neither activations nor ``p.grad`` alias
    static graph buffers (safe under ``set_to_none=True/False``, ``ga > 1``, and multi-forward DPO/SimPO/KTO)."""

    @staticmethod
    def forward(ctx, entry: _CUDAGraphEntry, input_ids, inputs_embeds, valid_kv, position_ids, *trainable):
        del trainable
        if entry.s_ids is not None:
            entry.s_ids.copy_(input_ids)
        else:
            entry.s_emb.copy_(inputs_embeds)
        if entry.s_vk is not None and valid_kv is not None:
            entry.s_vk.copy_(valid_kv)
        if entry.s_pos is not None and position_ids is not None:
            entry.s_pos.copy_(position_ids)
        entry.pending_backward = True
        try:
            entry.g_fwd.replay()
        except Exception:
            entry.pending_backward = False
            raise
        token = _PendingToken()
        ctx.entry = entry
        ctx._pending_token = token
        ctx._pending_finalizer = weakref.finalize(token, _clear_pending_backward, entry)
        return entry.s_out.detach().clone()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        entry = ctx.entry
        try:
            entry.s_dh.copy_(grad_out)
            entry.g_bwd.replay()
            out_flat = entry.s_grad_flat.clone()
            grads = tuple(out_flat[s:e].view(shape) for s, e, shape in entry.grad_slices)
            return (None, None, None, None, None, *grads)
        finally:
            entry.pending_backward = False
            finalizer = getattr(ctx, "_pending_finalizer", None)
            if finalizer is not None:
                finalizer.detach()


def _layer_uses_fused_msg_ln(layer: nn.Module) -> bool:
    """Whether a loop layer's message gates and downstream input/post-attn layernorms are all frozen plain CUDA."""
    gate_attrs = ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate")
    if not all(hasattr(layer, a) for a in gate_attrs):
        return False
    for a in gate_attrs:
        gm = getattr(layer, a)
        dp, fp, mp = gm.down_proj, gm.forget_gate_proj, gm.message_gate_proj
        if type(dp) is not nn.Linear or type(fp) is not nn.Linear or type(mp) is not nn.Linear:
            return False
        if dp.bias is not None or fp.bias is not None or mp.bias is not None:
            return False
        if dp.weight.requires_grad or fp.weight.requires_grad or mp.weight.requires_grad:
            return False
        rank = dp.weight.shape[0]
        if rank < 16 or (rank & (rank - 1)) != 0 or fp.weight.dtype != mp.weight.dtype:
            return False
    lns = (
        (layer.q_input_layernorm, layer.k_input_layernorm, layer.v_input_layernorm, layer.post_attention_layernorm)
        if layer.attention_type == "full_attention"
        else (layer.input_layernorm, layer.post_attention_layernorm)
    )
    return all(ln.weight.is_cuda and not ln.weight.requires_grad and _is_plain_tensor(ln.weight) for ln in lns)


def _allocator_aware_free_vram(device: torch.device) -> tuple[int, int, int]:
    """Return ``(total_bytes, alloc_bytes, avail_bytes)`` respecting PyTorch's cache and external GPU pressure."""
    total_bytes = int(torch.cuda.get_device_properties(device).total_memory)
    alloc_bytes = int(torch.cuda.memory_allocated(device))
    avail_bytes = max(0, total_bytes - alloc_bytes)
    if getattr(device, "type", None) == "cuda":
        try:
            free_cuda = int(torch.cuda.mem_get_info(device)[0])
            reserved_bytes = int(torch.cuda.memory_reserved(device))
            avail_bytes = min(avail_bytes, free_cuda + max(0, reserved_bytes - alloc_bytes))
        except RuntimeError:
            pass
    return total_bytes, alloc_bytes, avail_bytes


def _plan_inkling2_gc(
    text_model: nn.Module,
    call_gc_flags: list[bool],
    tokens: int,
    device: torch.device,
    dtype: torch.dtype | None = None,
) -> list[str]:
    """Honest per-logical-call checkpoint plan returning ``'full'`` (or ``'offload'`` on top of full layer recompute
    under extreme OOM) for every logical call whose layer has ``gradient_checkpointing == True``, and ``'none'`` only
    when ``gradient_checkpointing`` is off, in ``eval()``, or under ``no_grad()``."""
    n_calls = len(call_gc_flags)
    if not any(call_gc_flags) or not text_model.training or not torch.is_grad_enabled():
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

    total_bytes, alloc_bytes, avail_bytes = _allocator_aware_free_vram(device)

    emb_mod = getattr(text_model, "embed_tokens", None)
    run_dtype = dtype if dtype is not None else (emb_mod.weight.dtype if emb_mod is not None else torch.bfloat16)
    adjoint_moe = bool(text_model.layers) and all(
        callable(getattr(getattr(layer, "mlp", None), "_can_use_adjoint_down_unpermute", None))
        and layer.mlp._can_use_adjoint_down_unpermute(device, run_dtype)
        for layer in text_model.layers
    )
    ls = getattr(cfg, "loop_layer_index_start", None)
    le = getattr(cfg, "loop_layer_index_end", None)
    loop_layers = text_model.layers[ls:le] if (ls is not None and le is not None) else ()
    fused_msg_ln = bool(loop_layers) and all(_layer_uses_fused_msg_ln(layer) for layer in loop_layers)
    moe_expert_b = top_k * (2 * inter if adjoint_moe else (2 * inter + h)) * 2
    moe_loop_h = 8 if fused_msg_ln else 12
    attn_full_loop_h = 42 if fused_msg_ln else 54

    boundary_b = max(1, tokens * h * 2)
    moe_loop_b = max(1, int(tokens * (moe_expert_b + moe_loop_h * h + 1536) * 0.96))
    attn_full_loop_b = max(1, int(tokens * (attn_full_loop_h * h + 12 * hq * d + 12 * hkv * d + 4 * hq * d_rel) * 0.96))
    rb_chunk = min(384 * 1024 * 1024, tokens * hq * extent * 2)
    head_transient = min(512 * 1024 * 1024, tokens * (((vocab + 15) // 16) * 16) * 2) + (128 << 20)
    bwd_transient = max(attn_full_loop_b + 2 * rb_chunk, attn_full_loop_b + moe_loop_b) + boundary_b
    transient_b = max(head_transient, bwd_transient) + (384 << 20)
    safety_floor = 2_000_000_000

    n_ckpt = sum(1 for flag in call_gc_flags if flag)
    num_hoist_passes = max(0, int(getattr(cfg, "loop_num_passes", 1)) - 1)
    hoisted_msg_b = ((num_hoist_passes + 1) * 7 * boundary_b) if (num_hoist_passes > 0 and fused_msg_ln) else 0
    shared_blocks_b = 10 * boundary_b + hoisted_msg_b
    budget = avail_bytes - opt_reserve - n_ckpt * boundary_b - shared_blocks_b - transient_b - safety_floor

    if budget < 0:
        need_offload = min(n_ckpt, (-budget + boundary_b - 1) // boundary_b)
        plan: list[str] = []
        offloaded = 0
        for flag in call_gc_flags:
            if not flag:
                plan.append("none")
            elif offloaded < need_offload:
                plan.append("offload")
                offloaded += 1
            else:
                plan.append("full")
        return plan
    return ["full" if flag else "none" for flag in call_gc_flags]


def _run_loop_backbone_body(
    text_model: nn.Module,
    cur_ids: torch.Tensor | None,
    cur_embeds: torch.Tensor | None,
    cur_vk: torch.Tensor | None,
    cur_pos: torch.Tensor | None,
    *,
    attention_mask: torch.Tensor | dict | None,
    dict_masks: bool,
    use_fast_masks: bool,
    plan: list[str],
    offload_boxes: list[dict] | None,
    grad_anchor: torch.Tensor | None,
    ckpt_fn,
    emb_hooks,
    has_peft_req_grad_hook: bool,
    seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
    fresh_pos_view: bool = False,
    pos_plain_causal: bool = False,
    pos_no_restart: bool = False,
    detach_emb: bool = False,
) -> torch.Tensor:
    """Execute the Inkling-2-Mini looped text backbone honoring per-call honest full GC and pass-hoisted message
    precomputation (SM90 zero-``m`` CUDA path on bf16 CUDA, pure-functional immutable ``normed_prev`` otherwise)."""
    cfg = text_model.config
    loop_start = cfg.loop_layer_index_start
    loop_end = cfg.loop_layer_index_end
    num_passes = cfg.loop_num_passes

    if cur_embeds is None:
        can_bypass_embed_hooks = not emb_hooks or (has_peft_req_grad_hook and _declares_non_reentrant(ckpt_fn))
        if not text_model.embed_tokens.weight.requires_grad and can_bypass_embed_hooks:
            if type(text_model.embed_tokens) is nn.Embedding:
                emb = F.embedding(cur_ids, text_model.embed_tokens.weight, text_model.embed_tokens.padding_idx)
            else:
                emb = type(text_model.embed_tokens).forward(text_model.embed_tokens, cur_ids)
        else:
            emb = text_model.embed_tokens(cur_ids)
    else:
        emb = cur_embeds.detach() if detach_emb else cur_embeds
    if cur_pos is None:
        pos = torch.arange(seq_len, device=device).unsqueeze(0)
        setattr(pos, _PLAIN_CAUSAL_ATTR, True)
        setattr(pos, _RESTARTS_ATTR, False)
    elif fresh_pos_view:
        # Fresh Python wrapper prevents reusing warmup's cached _inkling2_triton_first_key across replays.
        pos = cur_pos.view_as(cur_pos)
        if pos_plain_causal:
            setattr(pos, _PLAIN_CAUSAL_ATTR, True)
            setattr(pos, _RESTARTS_ATTR, False)
        elif pos_no_restart:
            setattr(pos, _RESTARTS_ATTR, False)
    else:
        pos = cur_pos
    if dict_masks:
        full_m = attention_mask.get("full_attention")
        slide_m = attention_mask.get("sliding_attention")
        conv_m = attention_mask.get("linear_attention")
    elif use_fast_masks or (attention_mask is None and cfg._attn_implementation == INKLING2_RELATIVE_FLEX):
        full_m = cur_vk
        slide_m = cur_vk
        conv_m = cur_vk
    else:
        mask_kwargs = {
            "config": cfg,
            "inputs_embeds": emb,
            "attention_mask": attention_mask,
            "cache": None,
            "position_ids": pos,
        }
        full_m = inkling2_loop_modeling.create_causal_mask(**mask_kwargs)
        slide_m = inkling2_loop_modeling.create_sliding_window_causal_mask(**mask_kwargs)
        conv_m = inkling2_loop_modeling.create_recurrent_attention_mask(**mask_kwargs)
    mask_map = {"full_attention": full_m, "sliding_attention": slide_m}
    prev_offload_box: dict | None = None
    call_idx = 0

    def _exec_layer(
        layer: nn.Module,
        h_in: torch.Tensor,
        cur_blocks: tuple[torch.Tensor, ...],
        prev_blocks: tuple[torch.Tensor, ...] = (),
        prev_hidden: torch.Tensor | None = None,
        loop_layer_idx: int = 0,
        msg_pass: tuple | None = None,
        normed_prev: torch.Tensor | None = None,
    ) -> torch.Tensor:
        nonlocal call_idx, prev_offload_box
        mode = plan[call_idx]
        my_idx = call_idx
        call_idx += 1
        amask = mask_map[layer.attention_type]
        nb = len(cur_blocks)
        npb = len(prev_blocks)
        has_pass_msg = prev_hidden is not None or msg_pass is not None or normed_prev is not None
        msg_mod = text_model.message_input if has_pass_msg else None
        use_zerom = msg_pass is not None and h_in.dtype == torch.bfloat16 and dtype == torch.bfloat16
        use_normed_prev = (not use_zerom) and (normed_prev is not None)

        if mode == "none":
            residual, mlp_msg = _run_attn_sublayer(
                layer,
                h_in,
                cur_blocks,
                msg_mod,
                loop_layer_idx,
                prev_blocks,
                prev_hidden,
                amask,
                conv_m,
                pos,
                msg_pass=msg_pass if use_zerom else None,
                normed_prev=normed_prev if use_normed_prev else None,
            )
            mlp_blocks = (*cur_blocks, h_in) if layer.is_block_boundary else cur_blocks
            return _run_mlp_sublayer(
                layer,
                residual,
                mlp_blocks,
                mlp_msg,
                conv_m,
                pos,
                dtype,
                msg_pass=msg_pass if use_zerom else None,
                loop_layer_idx=loop_layer_idx,
            )

        # Honest full-layer checkpoint: pass only read-only pass-level tensor args (ptok or normed_prev) explicitly so
        # forward & recompute stay pure and autograd runs pass finalization strictly after all 12 core layers finish.
        pass_state = msg_pass[1] if use_zerom else None

        def _full_fn(hx, *rest):
            cb = rest[:nb]
            if use_zerom:
                cur_msg_pass = (rest[nb], pass_state)
                cur_normed_prev = None
                pb, ph = (), None
            elif use_normed_prev:
                cur_msg_pass = None
                cur_normed_prev = rest[nb]
                pb, ph = (), None
            elif msg_mod is not None:
                cur_msg_pass = None
                cur_normed_prev = None
                pb = rest[nb : nb + npb]
                ph = rest[nb + npb]
            else:
                cur_msg_pass = None
                cur_normed_prev = None
                pb, ph = (), None
            residual, mlp_msg = _run_attn_sublayer(
                layer,
                hx,
                cb,
                msg_mod,
                loop_layer_idx,
                pb,
                ph,
                amask,
                conv_m,
                pos,
                msg_pass=cur_msg_pass,
                normed_prev=cur_normed_prev,
            )
            mlp_blocks = (*cb, hx) if layer.is_block_boundary else cb
            return _run_mlp_sublayer(
                layer,
                residual,
                mlp_blocks,
                mlp_msg,
                conv_m,
                pos,
                dtype,
                msg_pass=cur_msg_pass,
                loop_layer_idx=loop_layer_idx,
            )

        if use_zerom:
            extra = (*cur_blocks, msg_pass[0])
        elif use_normed_prev:
            extra = (*cur_blocks, normed_prev)
        elif msg_mod is not None:
            extra = (*cur_blocks, *prev_blocks, prev_hidden)
        else:
            extra = cur_blocks
        if mode == "offload":
            box = offload_boxes[my_idx]
            out = _OffloadLayerCall.apply(h_in, grad_anchor, _full_fn, box, prev_offload_box, *extra)
            prev_offload_box = box
            return out
        return ckpt_fn(_full_fn, h_in, *extra)

    hidden_states = emb
    blocks: tuple[torch.Tensor, ...] = ()

    for layer in text_model.layers[:loop_start]:
        new_h = _exec_layer(layer, hidden_states, blocks)
        if layer.is_block_boundary:
            blocks = (*blocks, hidden_states)
        hidden_states = new_h

    pre_loop_h, pre_loop_blocks = hidden_states, blocks
    num_pre_blocks = len(pre_loop_blocks)

    for layer in text_model.layers[loop_start:loop_end]:
        new_h = _exec_layer(layer, hidden_states, blocks)
        if layer.is_block_boundary:
            blocks = (*blocks, hidden_states)
        hidden_states = new_h

    core_layers = text_model.layers[loop_start:loop_end]
    n_core = len(core_layers)
    for _loop_idx in range(1, num_passes):
        prev_blocks = blocks[num_pre_blocks + 1 :]
        prev_hidden = hidden_states
        hidden_states, blocks = pre_loop_h, pre_loop_blocks
        pass_modes = plan[call_idx : call_idx + n_core]
        no_offload = all(m != "offload" for m in pass_modes)
        hoist_grad_ok = (not torch.is_grad_enabled()) or any(t.requires_grad for t in (*prev_blocks, prev_hidden))
        msg_pass = (
            begin_hoisted_message_pass(text_model.message_input, core_layers, prev_blocks, prev_hidden)
            if (
                dtype == torch.bfloat16
                and no_offload
                and hoist_grad_ok
                and can_hoist_message_pass(text_model.message_input, core_layers, prev_blocks, prev_hidden)
            )
            else None
        )
        normed_prev = (
            _precompute_normed_message_states(text_model.message_input, prev_blocks, prev_hidden)
            if (
                msg_pass is None
                and no_offload
                and not can_fuse_block_attn_res(
                    len(prev_blocks), text_model.message_input.query.shape[1], prev_hidden, prev_blocks
                )
            )
            else None
        )
        for loop_layer_idx, layer in enumerate(core_layers):
            new_h = _exec_layer(
                layer,
                hidden_states,
                blocks,
                prev_blocks,
                prev_hidden,
                loop_layer_idx,
                msg_pass=msg_pass,
                normed_prev=normed_prev,
            )
            if layer.is_block_boundary:
                blocks = (*blocks, hidden_states)
            hidden_states = new_h

    for layer in text_model.layers[loop_end:]:
        new_h = _exec_layer(layer, hidden_states, blocks)
        if layer.is_block_boundary:
            blocks = (*blocks, hidden_states)
        hidden_states = new_h

    out_h = _block_attention_residual_forward(text_model.final_input, blocks, hidden_states)[0]
    return fused_rms_norm(out_h, text_model.norm.weight, text_model.norm.variance_epsilon, out_dtype=dtype)


def _text_model_forward(upstream):
    """Zero-cat block-state loop backbone placing ``message_input`` inside each loop layer's checkpoint frame and
    honoring per-layer ``gradient_checkpointing`` with paired 1-GPU CUDA Graph capture."""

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
        cg_state = getattr(self, "_inkling2_cg_state", None)
        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        if not self.training and cg_state is not None and cg_state["entries"] and not capturing:
            _release_cg_state(cg_state)

        if (
            cache is not None
            or use_cache
            or kwargs.get("output_hidden_states")
            or kwargs.get("output_attentions")
            or kwargs.get("output_router_logits")
            or kwargs.get("return_dict", True) is False
            or kwargs.get("seq_idx") is not None
            or (input_ids is None) ^ (inputs_embeds is not None)
            or getattr(self.config, "is_varloop", False)
            or getattr(getattr(self.config, "loop_config", None), "is_varloop", False)
            or any(hasattr(layer, "unshard") or _has_disallowed_module_hooks(layer) for layer in self.layers)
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

        has_custom_pos = position_ids is not None
        if inputs_embeds is not None:
            batch, seq_len, _ = inputs_embeds.shape
            dtype = inputs_embeds.dtype
            device = inputs_embeds.device
        else:
            batch, seq_len = input_ids.shape
            dtype = self.embed_tokens.weight.dtype
            device = self.embed_tokens.weight.device

        # Single fast-path mask reduction avoids 3x create_*_mask host .all()/.any() syncs and 48x int8 casts.
        use_fast_masks = (
            attention_mask is not None
            and not isinstance(attention_mask, dict)
            and attention_mask.dim() == 2
            and cfg._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        dict_masks = isinstance(attention_mask, dict)
        if attention_mask is None:
            valid_kv_2d = None
        elif use_fast_masks:
            if bool(attention_mask.bool().all().item()):
                valid_kv_2d = None
            elif attention_mask.dtype == torch.int8:
                valid_kv_2d = attention_mask.contiguous()
            else:
                valid_kv_2d = attention_mask.bool().to(torch.int8).contiguous()
        else:
            valid_kv_2d = None

        layer_gc_key = tuple(bool(getattr(layer, "gradient_checkpointing", False)) for layer in self.layers)
        emb_hooks = getattr(self.embed_tokens, "_forward_hooks", None)
        has_peft_req_grad_hook = bool(emb_hooks) and any(
            getattr(hk, "__name__", "") in _EMBED_INPUT_GRAD_HOOK_NAMES for hk in emb_hooks.values()
        )
        cg_use_embeds = (
            inputs_embeds is not None
            and input_ids is None
            and (
                not inputs_embeds.requires_grad
                or (
                    not self.embed_tokens.weight.requires_grad
                    and inputs_embeds.grad_fn is None
                    and has_peft_req_grad_hook
                )
            )
        )
        detach_peft_embeds = (
            inputs_embeds is not None
            and input_ids is None
            and inputs_embeds.requires_grad
            and not self.embed_tokens.weight.requires_grad
            and inputs_embeds.grad_fn is None
            and has_peft_req_grad_hook
        )
        cg_input_ok = (inputs_embeds is None and input_ids is not None) or cg_use_embeds
        empty_dict_masks = dict_masks and all(
            attention_mask.get(k) is None for k in ("full_attention", "sliding_attention", "linear_attention")
        )
        cg_mask_ok = empty_dict_masks or (not dict_masks and (attention_mask is None or use_fast_masks))
        cg_pos_ok = True
        cg_pos_plain = False
        cg_pos_no_restart = False
        if has_custom_pos:
            if not position_ids.is_cuda or position_ids.dim() != 2:
                cg_pos_ok = False
            elif _is_plain_causal_positions(position_ids, seq_len):
                cg_pos_plain = True
                cg_pos_no_restart = True
            elif batch != 1 or position_ids.shape[0] != 1:
                if _has_restart(position_ids):
                    cg_pos_ok = False
                else:
                    cg_pos_no_restart = True
        tokens = batch * seq_len
        pos_shape = tuple(position_ids.shape) if has_custom_pos else None
        autocast_enabled = torch.is_autocast_enabled("cuda")
        autocast_dtype = torch.get_autocast_dtype("cuda") if autocast_enabled else None
        cg_key = (
            batch,
            seq_len,
            cg_use_embeds,
            valid_kv_2d is not None,
            pos_shape,
            cg_pos_plain,
            cg_pos_no_restart,
            dtype,
            device,
            layer_gc_key,
            autocast_enabled,
            autocast_dtype,
        )
        any_pending = cg_state is not None and any(e.pending_backward for e in cg_state["entries"].values())
        cg_allowed = inkling2_cuda_graph_enabled() and int(os.environ.get("WORLD_SIZE", "1")) == 1
        # Fast-path CUDAGraph replay before planning GC (skipped whenever a prior forward's backward is still pending).
        if (
            cg_allowed
            and cg_state is not None
            and not any_pending
            and self.training
            and torch.is_grad_enabled()
            and cg_input_ok
            and cg_mask_ok
            and cg_pos_ok
            and not capturing
        ):
            entries: dict = cg_state["entries"]
            hit: _CUDAGraphEntry | None = entries.get(cg_key)
            if hit is not None and hit.is_valid(self):
                if len(entries) > 1:
                    entries.pop(cg_key)
                    entries[cg_key] = hit
                final_h = _GraphedBackboneFn.apply(
                    hit, input_ids, inputs_embeds, valid_kv_2d, position_ids, *hit.trainable
                )
                return inkling2_loop_modeling.MoeModelOutputWithPast(last_hidden_state=final_h, cache=None)
            if hit is not None:
                entries.pop(cg_key, None)
                if not entries:
                    cg_state["pool"] = None
                    cg_state["pool_tokens"] = None
                torch.cuda.empty_cache()

        loop_start = cfg.loop_layer_index_start
        loop_end = cfg.loop_layer_index_end
        num_passes = cfg.loop_num_passes

        call_gc_flags: list[bool] = []
        for layer in self.layers[:loop_start]:
            call_gc_flags.append(bool(getattr(layer, "gradient_checkpointing", False)))
        for _pass_idx in range(num_passes):
            for layer in self.layers[loop_start:loop_end]:
                call_gc_flags.append(bool(getattr(layer, "gradient_checkpointing", False)))
        for layer in self.layers[loop_end:]:
            call_gc_flags.append(bool(getattr(layer, "gradient_checkpointing", False)))

        plan = _plan_inkling2_gc(self, call_gc_flags, tokens, device, dtype=dtype)
        offload_boxes: list[dict] = getattr(self, "_inkling2_offload_boxes", None)
        if any(m == "offload" for m in plan) and (offload_boxes is None or len(offload_boxes) != len(plan)):
            offload_boxes = [{} for _ in range(len(plan))]
            self._inkling2_offload_boxes = offload_boxes

        grad_anchor: torch.Tensor | None = None
        if any(m == "offload" for m in plan) and torch.is_grad_enabled():
            grad_anchor = next((p for p in self.parameters() if p.requires_grad), None)

        has_dropout = getattr(self, "_inkling2_has_dropout", None)
        if has_dropout is None:
            has_dropout = float(getattr(cfg, "attention_dropout", 0.0) or 0.0) > 0.0 or any(
                isinstance(m, nn.Dropout) and m.p > 0.0 for m in self.modules()
            )
            self._inkling2_has_dropout = has_dropout
        preserve_rng = bool(has_dropout)
        ckpt_fn = _scoped_non_reentrant_ckpt if preserve_rng else _scoped_non_reentrant_ckpt_norng

        def _run_backbone_body(
            cur_ids: torch.Tensor | None,
            cur_embeds: torch.Tensor | None,
            cur_vk: torch.Tensor | None,
            cur_pos: torch.Tensor | None,
            *,
            fresh_pos_view: bool = False,
            pos_plain_causal: bool = False,
            pos_no_restart: bool = False,
            detach_emb: bool = False,
        ) -> torch.Tensor:
            return _run_loop_backbone_body(
                self,
                cur_ids,
                cur_embeds,
                cur_vk,
                cur_pos,
                attention_mask=attention_mask,
                dict_masks=dict_masks,
                use_fast_masks=use_fast_masks,
                plan=plan,
                offload_boxes=offload_boxes,
                grad_anchor=grad_anchor,
                ckpt_fn=ckpt_fn,
                emb_hooks=emb_hooks,
                has_peft_req_grad_hook=has_peft_req_grad_hook,
                seq_len=seq_len,
                dtype=dtype,
                device=device,
                fresh_pos_view=fresh_pos_view,
                pos_plain_causal=pos_plain_causal,
                pos_no_restart=pos_no_restart,
                detach_emb=detach_emb,
            )

        # Paired fwd/bwd CUDA graph capture on static-shape single-GPU LoRA runs (handles both input_ids and frozen
        # VLM inputs_embeds, incl. PEFT's enable_input_require_grads hook on frozen embed_tokens).
        total_mem, _alloc_mem, avail_mem = _allocator_aware_free_vram(device)
        cg_max_tokens = 16384 if (total_mem - avail_mem) <= int(total_mem * 0.55) else 8192
        cg_ckpt_ok = all(m != "offload" for m in plan)
        cg_eligible = (
            cg_allowed
            and not any_pending
            and self.training
            and torch.is_grad_enabled()
            and cg_input_ok
            and cg_mask_ok
            and cg_pos_ok
            and tokens <= cg_max_tokens
            and cg_ckpt_ok
            and not capturing
        )
        if cg_eligible:
            if cg_state is None:
                cg_state = {"counts": {}, "disabled": set(), "entries": {}, "pool": None, "pool_tokens": None}
                self._inkling2_cg_state = cg_state
            entries = cg_state["entries"]
            if entries and cg_state["pool_tokens"] != tokens:
                # Release pinned graph pool when switching total token count (e.g. across sweep shapes).
                _release_cg_state(cg_state)
            if cg_key not in cg_state["disabled"] and cg_key not in entries:
                seen = cg_state["counts"].get(cg_key, 0)
                cg_state["counts"][cg_key] = seen + 1
                if seen >= 1:
                    safe, trainable = _cg_backbone_is_safe(self)
                    if safe:
                        if len(entries) >= 2:
                            entries.pop(next(iter(entries)), None)
                        orig_grads = [p.grad for p in trainable]
                        h_cap = g_fwd = g_bwd = s_grad_flat = s_grads = None
                        s_ids = s_emb = s_vk = s_pos = s_dh = None
                        captured_entry: _CUDAGraphEntry | None = None
                        try:
                            # Collect lingering step-1 AccumulateGrad nodes and return default-stream blocks before capture.
                            gc.collect()
                            torch.cuda.synchronize(device)
                            torch.cuda.empty_cache()
                            total_elems = sum(p.numel() for p in trainable)
                            s_grad_flat = torch.zeros((total_elems,), device=device, dtype=trainable[0].dtype)
                            grad_slices: list[tuple[int, int, torch.Size]] = []
                            s_grads_list: list[torch.Tensor] = []
                            cursor = 0
                            for p in trainable:
                                ne = p.numel()
                                grad_slices.append((cursor, cursor + ne, p.shape))
                                s_grads_list.append(s_grad_flat[cursor : cursor + ne].view(p.shape))
                                cursor += ne
                            s_grads = tuple(s_grads_list)
                            s_ids = None if cg_use_embeds else input_ids.detach().clone()
                            s_emb = inputs_embeds.detach().clone() if cg_use_embeds else None
                            s_vk = valid_kv_2d.detach().clone() if valid_kv_2d is not None else None
                            s_pos = position_ids.detach().clone() if has_custom_pos else None
                            s_dh = torch.zeros((batch, seq_len, cfg.hidden_size), device=device, dtype=dtype)

                            cur_stream = torch.cuda.current_stream(device)
                            cap_stream = torch.cuda.Stream(device=device)
                            cap_stream.wait_stream(cur_stream)
                            with torch.cuda.stream(cap_stream):
                                for p, sg in zip(trainable, s_grads, strict=True):
                                    p.grad = sg
                                s_grad_flat.zero_()
                                hw = _run_backbone_body(
                                    s_ids,
                                    s_emb,
                                    s_vk,
                                    s_pos,
                                    fresh_pos_view=has_custom_pos,
                                    pos_plain_causal=cg_pos_plain,
                                    pos_no_restart=cg_pos_no_restart,
                                    detach_emb=cg_use_embeds,
                                )
                                hw.backward(s_dh)
                                del hw
                            cur_stream.wait_stream(cap_stream)
                            torch.cuda.synchronize(device)
                            torch.cuda.empty_cache()

                            pool = cg_state["pool"]
                            if pool is None:
                                pool = torch.cuda.graph_pool_handle()
                                cg_state["pool"] = pool
                                cg_state["pool_tokens"] = tokens
                            g_fwd = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g_fwd, pool=pool, stream=cap_stream):
                                h_cap = _run_backbone_body(
                                    s_ids,
                                    s_emb,
                                    s_vk,
                                    s_pos,
                                    fresh_pos_view=has_custom_pos,
                                    pos_plain_causal=cg_pos_plain,
                                    pos_no_restart=cg_pos_no_restart,
                                    detach_emb=cg_use_embeds,
                                )
                            for p, sg in zip(trainable, s_grads, strict=True):
                                p.grad = sg
                            g_bwd = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g_bwd, pool=pool, stream=cap_stream):
                                s_grad_flat.zero_()
                                h_cap.backward(s_dh)
                            s_out = h_cap.detach()
                            h_cap = None
                            torch.cuda.synchronize(device)
                            peft_modules = _collect_peft_modules(self)
                            captured_entry = _CUDAGraphEntry(
                                cg_key,
                                pool,
                                g_fwd,
                                g_bwd,
                                s_ids,
                                s_emb,
                                s_vk,
                                s_pos,
                                s_out,
                                s_dh,
                                trainable,
                                s_grad_flat,
                                tuple(grad_slices),
                                s_grads,
                                peft_modules=peft_modules,
                                peft_state=_peft_state_snapshot(peft_modules),
                            )
                            entries[cg_key] = captured_entry
                            logger.info(
                                f"Inkling2 CUDAGraph captured ({batch}x{seq_len}, embeds={cg_use_embeds}, "
                                f"pad={valid_kv_2d is not None}, plain_pos={cg_pos_plain}, slots={len(entries)}, "
                                f"res={torch.cuda.memory_reserved(device) / (1024**3):.2f} GiB)"
                            )
                        except (torch.OutOfMemoryError, RuntimeError) as exc:
                            del h_cap, g_fwd, g_bwd, s_grad_flat, s_grads, s_ids, s_emb, s_vk, s_pos, s_dh
                            entries.clear()
                            cg_state["pool"] = None
                            cg_state["pool_tokens"] = None
                            cg_state["disabled"].add(cg_key)
                            torch.cuda.empty_cache()
                            logger.info(
                                f"Inkling2 CUDAGraph fallback to eager for {batch}x{seq_len}: "
                                f"{type(exc).__name__}: {exc}"
                            )
                        finally:
                            for p, og in zip(trainable, orig_grads, strict=True):
                                p.grad = og
                        if captured_entry is not None:
                            final_h = _GraphedBackboneFn.apply(
                                captured_entry, input_ids, inputs_embeds, valid_kv_2d, position_ids, *trainable
                            )
                            return inkling2_loop_modeling.MoeModelOutputWithPast(last_hidden_state=final_h, cache=None)
                    else:
                        cg_state["disabled"].add(cg_key)
        else:
            if cg_state is not None and cg_state["entries"] and not capturing and not any_pending:
                _release_cg_state(cg_state)
            if (
                self.training
                and torch.is_grad_enabled()
                and tokens <= cg_max_tokens
                and not getattr(self, "_inkling2_cg_skip_logged", False)
            ):
                self._inkling2_cg_skip_logged = True
                logger.info(
                    f"Inkling2 CUDAGraph skipped ({batch}x{seq_len}): in_ok={cg_input_ok} "
                    f"(emb={inputs_embeds is not None}, rg={getattr(inputs_embeds, 'requires_grad', False)}, "
                    f"gf={getattr(inputs_embeds, 'grad_fn', None) is not None}, "
                    f"hk={bool(emb_hooks)}), "
                    f"mask_ok={cg_mask_ok} (dict={dict_masks}), pos_ok={cg_pos_ok}, ckpt_ok={cg_ckpt_ok}"
                )

        final_h = _run_backbone_body(
            input_ids,
            inputs_embeds,
            valid_kv_2d,
            position_ids,
            detach_emb=detach_peft_embeds,
        )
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
        # Hoist nonzero sync before the backbone runs (empty GPU queue) so forward -> backward stays overlapped.
        valid_idx = (
            torch.nonzero(labels[:, 1:].reshape(-1) != -100, as_tuple=False).squeeze(-1)
            if labels.is_cuda and labels.ndim >= 2 and labels.shape[1] > 1
            else None
        )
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
            valid_idx=valid_idx,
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
        valid_idx = (
            torch.nonzero(labels[:, 1:].reshape(-1) != -100, as_tuple=False).squeeze(-1)
            if labels.is_cuda and labels.ndim >= 2 and labels.shape[1] > 1
            else None
        )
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
            valid_idx=valid_idx,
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
    head_dim = int(text.head_dim)
    warm_inkling2_triton_attention(
        param.device,
        param.dtype,
        num_heads=int(text.num_attention_heads),
        num_kv_heads=int(text.num_key_value_heads),
        head_dim=head_dim,
        d_rel=int(text.d_rel),
        extent=int(getattr(text, "rel_extent", 1024)),
        scaling=head_dim**-0.5,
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
