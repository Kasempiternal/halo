"""Fused CUDA forwards and load-time kernel warm-ups for Muse Glimmer: centered/scaled RMSNorm, post-norm residual
and pre-norm fusion, paired QK-norm/RoPE, direct Flash Attention dispatch, streaming sigmoid/SwiGLU, shared-input
Full-FT/LoRA linears, sync-free text/mask prep, and fused RMSNorm + softcapped causal-LM cross-entropy."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
import transformers.models.muse_glimmer.modeling_muse_glimmer as muse_glimmer_modeling
from peft.tuners.lora.layer import Linear as LoraLinear
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.integrations import flash_attention as _flash_attention_mod
from transformers.integrations.flash_attention import flash_attention_forward as _upstream_flash_attention_forward

from halo.env import env_flag
from halo.kernels.fused_glu import fused_glu_enabled, is_silu_activation
from halo.kernels.grad_norm import warm_grad_norm_kernels
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_glimmer import (
    centered_rms_norm,
    centered_rms_norm_residual_add,
    centered_rms_norm_residual_pre_norm,
    fused_lora_linear,
    fused_shared_linear_2,
    fused_shared_linear_4,
    fused_shared_lora_2,
    fused_shared_lora_3,
    fused_shared_lora_3_plus_linear,
    fused_shared_lora_4,
    fused_swiglu,
    qk_norm_scale_rope_pair,
    scaled_rms_norm,
    sigmoid_gate,
    warm_muse_glimmer_kernels,
    weightless_rms_norm,
)
from halo.kernels.softcap_cross_entropy import (
    cancel_async_valid_idx_d2h,
    finish_async_valid_idx_d2h,
    fused_masked_softcap_ce,
    fused_rmsnorm_masked_softcap_ce,
    start_async_valid_idx_d2h,
    warm_softcap_ce_kernel,
)
from halo.models.attention.backend_setup import consume_attention_mask_all_ones
from halo.models.attention.selection import is_flash_attn_implementation
from halo.models.families.muse_glimmer_cudagraph import maybe_run_graphed_muse_glimmer_backbone
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# Captured before apply_muse_glimmer_patches replaces them.
UPSTREAM_RMSNORM_FORWARD = muse_glimmer_modeling.MuseGlimmerRMSNorm.forward
UPSTREAM_CENTERED_RMSNORM_FORWARD = muse_glimmer_modeling.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_MLP_FORWARD = muse_glimmer_modeling.MuseGlimmerTextMLP.forward
UPSTREAM_ATTENTION_FORWARD = muse_glimmer_modeling.MuseGlimmerTextAttention.forward
UPSTREAM_DECODER_LAYER_FORWARD = muse_glimmer_modeling.MuseGlimmerTextDecoderLayer.forward
UPSTREAM_TEXT_MODEL_FORWARD = muse_glimmer_modeling.MuseGlimmerTextModel.forward
UPSTREAM_MODEL_FORWARD = muse_glimmer_modeling.MuseGlimmerModel.forward
UPSTREAM_FOR_CONDITIONAL_GEN_FORWARD = muse_glimmer_modeling.MuseGlimmerForConditionalGeneration.forward

_UNPACKED_ARANGE_ATTR = "_halo_unpacked_arange"
_VARLEN_OR_PAGED_KEYS = (
    "cu_seq_lens_q",
    "cu_seq_lens_k",
    "max_length_q",
    "max_length_k",
    "block_table",
    "k_cache",
    "v_cache",
)
_pos_ids_cache: dict[tuple[int, int], torch.Tensor] = {}
_flash_dispatch_cache: dict[str, tuple | None] = {}


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    """Plain Tensor (not a DTensor or quantized subclass), without importing ``torch.distributed``."""
    return type(tensor.data) is torch.Tensor


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    )


def _extract_plain_linear_weight(module: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """Plain CUDA biasless ``nn.Linear`` weight matching ``x.dtype`` with no hooks attached."""
    if type(module) is not nn.Linear or module.bias is not None or not x.is_cuda or _has_hooks(module):
        return None
    w = module.weight
    if not (_is_plain_tensor(w) and w.is_cuda and w.dtype == x.dtype):
        return None
    return w


def _extract_single_lora(
    module: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float] | None:
    """``(weight, lora_a, lora_b, scaling, dropout_p)`` when ``module`` is an eligible frozen-base single-adapter
    ``LoraLinear``, else ``None``."""
    if not isinstance(module, LoraLinear) or not x.is_cuda or _has_hooks(module):
        return None
    if module.merged or module.disable_adapters or len(module.active_adapters) != 1:
        return None
    adapter = module.active_adapters[0]
    if adapter not in module.lora_A or adapter in module.lora_variant:
        return None
    base = module.get_base_layer()
    if type(base) is not nn.Linear or base.bias is not None or base.weight.requires_grad or _has_hooks(base):
        return None
    dropout = module.lora_dropout[adapter]
    if not isinstance(dropout, (nn.Dropout, nn.Identity)):
        return None
    dropout_p = float(getattr(dropout, "p", 0.0)) if (module.training and isinstance(dropout, nn.Dropout)) else 0.0
    if dropout_p >= 1.0:
        return None
    lora_a = module.lora_A[adapter]
    lora_b = module.lora_B[adapter]
    if lora_a.bias is not None or lora_b.bias is not None or _has_hooks(lora_a) or _has_hooks(lora_b):
        return None
    weight, wa, wb = base.weight, lora_a.weight, lora_b.weight
    if not (_is_plain_tensor(weight) and _is_plain_tensor(wa) and _is_plain_tensor(wb)):
        return None
    if weight.dtype != x.dtype or wa.dtype != x.dtype or wb.dtype != x.dtype:
        return None
    return weight, wa, wb, float(module.scaling[adapter]), dropout_p


def _call_linear(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    extracted = _extract_single_lora(module, x)
    if extracted is not None:
        return fused_lora_linear(x, *extracted)
    return module(x)


def _rms_norm_eps(module: nn.Module) -> float:
    eps = getattr(module, "variance_epsilon", None)
    return float(module.eps if eps is None else eps)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if hidden_states.is_cuda and _is_plain_tensor(hidden_states):
        if not self.with_scale:
            return weightless_rms_norm(hidden_states, _rms_norm_eps(self))
        if _is_plain_tensor(self.weight) and self.weight.is_cuda:
            return scaled_rms_norm(hidden_states, self.weight, _rms_norm_eps(self))
    return UPSTREAM_RMSNORM_FORWARD(self, hidden_states)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if x.is_cuda and _is_plain_tensor(x) and _is_plain_tensor(self.weight):
        return centered_rms_norm(x, self.weight, self.eps)
    return UPSTREAM_CENTERED_RMSNORM_FORWARD(self, x)


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda or not fused_glu_enabled():
        return UPSTREAM_MLP_FORWARD(self, x)
    use_silu = getattr(self, "_muse_fused_silu", None)
    if use_silu is None:
        use_silu = is_silu_activation(self.act_fn)
        self._muse_fused_silu = use_silu
    if not use_silu:
        return UPSTREAM_MLP_FORWARD(self, x)
    g_spec = _extract_single_lora(self.gate_proj, x)
    u_spec = _extract_single_lora(self.up_proj, x)
    if g_spec is not None and u_spec is not None and g_spec[4] == u_spec[4]:
        gate, up = fused_shared_lora_2(x, *g_spec[:4], *u_spec[:4], g_spec[4])
    elif g_spec is None and u_spec is None:
        wg = _extract_plain_linear_weight(self.gate_proj, x)
        wu = _extract_plain_linear_weight(self.up_proj, x)
        if wg is not None and wu is not None:
            gate, up = fused_shared_linear_2(x, wg, wu)
        else:
            gate = self.gate_proj(x)
            up = self.up_proj(x)
    else:
        gate = fused_lora_linear(x, *g_spec) if g_spec is not None else self.gate_proj(x)
        up = fused_lora_linear(x, *u_spec) if u_spec is not None else self.up_proj(x)
    mid = fused_swiglu(gate, up)
    del gate, up
    return _call_linear(self.down_proj, mid)


def _get_direct_flash_dispatch(impl: str) -> tuple | None:
    """Resolve and cache ``(flash_fn, process_flash_kwargs_fn)`` when ``impl`` maps to upstream flash attention."""
    if not is_flash_attn_implementation(impl):
        return None
    registered = muse_glimmer_modeling.ALL_ATTENTION_FUNCTIONS.get(impl)
    if (
        registered is not _upstream_flash_attention_forward
        and getattr(registered, "__wrapped__", None) is not _upstream_flash_attention_forward
    ):
        return None
    cached = _flash_dispatch_cache.get(impl)
    if cached is not None or impl in _flash_dispatch_cache:
        return cached
    try:
        (flash_fn, *_rest), (process_flash_kwargs_fn, _paged) = flash_utils.lazy_import_flash_attention(impl)
        res = (flash_fn, process_flash_kwargs_fn) if flash_fn is not None else None
    except Exception:
        res = None
    _flash_dispatch_cache[impl] = res
    return res


def _can_use_direct_flash(
    self,
    q_dtype: torch.dtype,
    batch_size: int,
    seq_len: int,
    attention_mask: torch.Tensor | None,
    cache,
    kwargs: dict,
) -> tuple | None:
    if (
        attention_mask is not None
        or cache is not None
        or seq_len <= 0
        or q_dtype not in (torch.bfloat16, torch.float16)
        or kwargs.get("output_attentions", False)
    ):
        return None
    for key in _VARLEN_OR_PAGED_KEYS:
        if kwargs.get(key) is not None:
            return None
    pos_ids = kwargs.get("position_ids")
    if (
        batch_size == 1
        and seq_len > 1
        and pos_ids is not None
        and not getattr(pos_ids, _UNPACKED_ARANGE_ATTR, False)
        and flash_utils._is_packed_sequence(pos_ids, batch_size)
    ):
        return None
    return _get_direct_flash_dispatch(str(self.config._attn_implementation))


def _attention_forward(upstream):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        cache=None,
        **kwargs,
    ):
        if not hidden_states.is_cuda or getattr(self.qk_norm, "with_scale", True):
            return upstream(
                self,
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )

        input_shape = hidden_states.shape[:-1]
        batch_size, seq_len = hidden_states.shape[0], hidden_states.shape[1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        q_spec = _extract_single_lora(self.q_proj, hidden_states)
        k_spec = _extract_single_lora(self.k_proj, hidden_states)
        v_spec = _extract_single_lora(self.v_proj, hidden_states)
        g_spec = _extract_single_lora(self.gate_proj, hidden_states)
        gate: torch.Tensor | None = None

        if (
            q_spec is not None
            and k_spec is not None
            and v_spec is not None
            and g_spec is not None
            and q_spec[4] == k_spec[4] == v_spec[4] == g_spec[4]
        ):
            q_lin, k_lin, v_lin, gate = fused_shared_lora_4(
                hidden_states, *q_spec[:4], *k_spec[:4], *v_spec[:4], *g_spec[:4], q_spec[4]
            )
            q_raw = q_lin.view(hidden_shape)
            k_raw = k_lin.view(hidden_shape)
            v_bshd = v_lin.view(hidden_shape)
        elif (
            q_spec is not None
            and k_spec is not None
            and v_spec is not None
            and q_spec[4] == k_spec[4] == v_spec[4]
        ):
            wg = _extract_plain_linear_weight(self.gate_proj, hidden_states) if g_spec is None else None
            if wg is not None and not wg.requires_grad:
                q_lin, k_lin, v_lin, gate = fused_shared_lora_3_plus_linear(
                    hidden_states, *q_spec[:4], *k_spec[:4], *v_spec[:4], wg, q_spec[4]
                )
            else:
                q_lin, k_lin, v_lin = fused_shared_lora_3(
                    hidden_states, *q_spec[:4], *k_spec[:4], *v_spec[:4], q_spec[4]
                )
            q_raw = q_lin.view(hidden_shape)
            k_raw = k_lin.view(hidden_shape)
            v_bshd = v_lin.view(hidden_shape)
        elif q_spec is None and k_spec is None and v_spec is None and g_spec is None:
            wq = _extract_plain_linear_weight(self.q_proj, hidden_states)
            wk = _extract_plain_linear_weight(self.k_proj, hidden_states)
            wv = _extract_plain_linear_weight(self.v_proj, hidden_states)
            wg = _extract_plain_linear_weight(self.gate_proj, hidden_states)
            if wq is not None and wk is not None and wv is not None and wg is not None:
                q_lin, k_lin, v_lin, gate = fused_shared_linear_4(hidden_states, wq, wk, wv, wg)
                q_raw = q_lin.view(hidden_shape)
                k_raw = k_lin.view(hidden_shape)
                v_bshd = v_lin.view(hidden_shape)
            else:
                q_raw = self.q_proj(hidden_states).view(hidden_shape)
                k_raw = self.k_proj(hidden_states).view(hidden_shape)
                v_bshd = self.v_proj(hidden_states).view(hidden_shape)
        else:
            q_raw = (
                fused_lora_linear(hidden_states, *q_spec) if q_spec is not None else self.q_proj(hidden_states)
            ).view(hidden_shape)
            k_raw = (
                fused_lora_linear(hidden_states, *k_spec) if k_spec is not None else self.k_proj(hidden_states)
            ).view(hidden_shape)
            v_bshd = (
                fused_lora_linear(hidden_states, *v_spec) if v_spec is not None else self.v_proj(hidden_states)
            ).view(hidden_shape)

        cos, sin = position_embeddings if position_embeddings is not None else (None, None)
        eps = _rms_norm_eps(self.qk_norm)
        direct_flash = _can_use_direct_flash(self, q_raw.dtype, batch_size, seq_len, attention_mask, cache, kwargs)

        if direct_flash is not None:
            flash_fn, process_flash_kwargs_fn = direct_flash
            query_bshd, key_bshd = qk_norm_scale_rope_pair(
                q_raw, k_raw, cos, sin, eps, float(self.qk_scale_factor), return_bshd=True
            )
            is_causal_arg = kwargs.get("is_causal")
            flash_kwargs = process_flash_kwargs_fn(
                query_length=seq_len,
                key_length=seq_len,
                is_causal=self.is_causal if is_causal_arg is None else is_causal_arg,
                dropout=self.attention_dropout if self.training else 0.0,
                softmax_scale=self.scaling,
                sliding_window=self.sliding_window,
                use_top_left_mask=_flash_attention_mod._use_top_left_mask,
                softcap=None,
                deterministic=kwargs.get("deterministic"),
            )
            attn_output = flash_fn(query_bshd, key_bshd, v_bshd, **flash_kwargs)
            if isinstance(attn_output, tuple):
                attn_output = attn_output[0]
            attn_weights = None
        else:
            bshd_layout = "flash" in str(self.config._attn_implementation)
            query_states, key_states = qk_norm_scale_rope_pair(
                q_raw, k_raw, cos, sin, eps, float(self.qk_scale_factor), bshd_layout=bshd_layout
            )
            value_states = v_bshd.transpose(1, 2)
            if cache is not None:
                key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

            attention_interface = muse_glimmer_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, muse_glimmer_modeling.eager_attention_forward
            )
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=self.attention_dropout if self.training else 0.0,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )

        attn_output = attn_output.reshape(*input_shape, -1)
        if gate is None:
            gate = _call_linear(self.gate_proj, hidden_states)
        attn_output = sigmoid_gate(attn_output, gate)
        attn_output = _call_linear(self.o_proj, attn_output)
        return attn_output, attn_weights

    return forward


def _can_fuse_centered_post_norm(norm: nn.Module, x: torch.Tensor, residual: torch.Tensor) -> bool:
    return (
        isinstance(norm, muse_glimmer_modeling.MuseGlimmerTextCenteredRMSNorm)
        and x.is_cuda
        and residual.is_cuda
        and _is_plain_tensor(x)
        and _is_plain_tensor(residual)
        and _is_plain_tensor(norm.weight)
    )


def _decoder_layer_forward(upstream):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        **kwargs,
    ) -> torch.Tensor:
        if not hidden_states.is_cuda:
            return upstream(
                self,
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        if _can_fuse_centered_post_norm(
            self.post_attention_layernorm, hidden_states, residual
        ) and _can_fuse_centered_post_norm(self.pre_feedforward_layernorm, hidden_states, residual):
            residual, hidden_states = centered_rms_norm_residual_pre_norm(
                hidden_states,
                residual,
                self.post_attention_layernorm.weight,
                self.pre_feedforward_layernorm.weight,
                self.post_attention_layernorm.eps,
                self.pre_feedforward_layernorm.eps,
            )
        else:
            if _can_fuse_centered_post_norm(self.post_attention_layernorm, hidden_states, residual):
                hidden_states = centered_rms_norm_residual_add(
                    hidden_states, residual, self.post_attention_layernorm.weight, self.post_attention_layernorm.eps
                )
            else:
                hidden_states = residual + self.post_attention_layernorm(hidden_states)
            residual = hidden_states
            hidden_states = self.pre_feedforward_layernorm(hidden_states)

        hidden_states = self.mlp(hidden_states)
        if _can_fuse_centered_post_norm(self.post_feedforward_layernorm, hidden_states, residual):
            hidden_states = centered_rms_norm_residual_add(
                hidden_states, residual, self.post_feedforward_layernorm.weight, self.post_feedforward_layernorm.eps
            )
        else:
            hidden_states = residual + self.post_feedforward_layernorm(hidden_states)
        return hidden_states

    return forward


def _get_cached_unpacked_position_ids(seq_len: int, device: torch.device) -> torch.Tensor:
    dev_idx = (0 if device.index is None else device.index) if device.type == "cuda" else -1
    key = (seq_len, dev_idx)
    pos = _pos_ids_cache.get(key)
    if pos is None or pos.device != device:
        if len(_pos_ids_cache) >= 16:
            _pos_ids_cache.clear()
        pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
        setattr(pos, _UNPACKED_ARANGE_ATTR, True)
        _pos_ids_cache[key] = pos
    return pos


def _text_model_forward(upstream):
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
        defer_norm = bool(getattr(self, "_muse_defer_final_norm", False))
        # Fall back to upstream whenever outputs need capture hooks (output_hidden_states / output_attentions)
        # or on non-CUDA / cache-enabled calls.
        src = inputs_embeds if inputs_embeds is not None else input_ids
        if (
            src is None
            or not src.is_cuda
            or cache is not None
            or use_cache
            or kwargs.get("output_hidden_states", False)
            or getattr(self.config, "output_hidden_states", False)
            or kwargs.get("output_attentions", False)
            or getattr(self.config, "output_attentions", False)
            or kwargs.get("return_dict", True) is False
        ):
            if defer_norm:
                self._muse_defer_final_norm = False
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

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        seq_len = inputs_embeds.shape[1]
        if position_ids is None:
            position_ids = _get_cached_unpacked_position_ids(seq_len, inputs_embeds.device)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            impl = str(getattr(self.config, "_attn_implementation", ""))
            if is_flash_attn_implementation(impl) and (
                attention_mask is None
                or (
                    isinstance(attention_mask, torch.Tensor)
                    and attention_mask.ndim == 2
                    and attention_mask.shape == (inputs_embeds.shape[0], seq_len)
                    and consume_attention_mask_all_ones(attention_mask)
                )
            ):
                causal_mask_mapping = {"full_attention": None, "sliding_attention": None}
            else:
                mask_kwargs = {
                    "config": self.config,
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "cache": cache,
                    "position_ids": position_ids,
                }
                causal_mask_mapping = {
                    "full_attention": muse_glimmer_modeling.create_causal_mask(**mask_kwargs),
                    "sliding_attention": muse_glimmer_modeling.create_sliding_window_causal_mask(**mask_kwargs),
                }

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        layer_types = self.config.layer_types
        layer_rope_theta = self.config.layer_rope_theta
        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[layer_types[i]],
                position_embeddings=position_embeddings if layer_rope_theta[i] else None,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        if not defer_norm:
            hidden_states = self.norm(hidden_states)

        return muse_glimmer_modeling.BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache,
        )

    return forward


def _model_forward(upstream):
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
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_encoder_outputs: dict | None = None,
        **kwargs,
    ):
        # Replace upstream's boolean-mask ``llm_input_ids[multimodal_mask] = 0`` (which triggers a GPU->CPU
        # nonzero sync right before Layer 0) with a bit-exact sync-free ``torch.where`` on CUDA text batches.
        if (
            inputs_embeds is None
            and input_ids is not None
            and input_ids.is_cuda
            and pixel_values is None
            and pixel_values_videos is None
            and not mm_encoder_outputs
        ):
            multimodal_mask = (input_ids == self.config.image_token_id) | (input_ids == self.config.video_token_id)
            llm_input_ids = torch.where(multimodal_mask, 0, input_ids)
            inputs_embeds = self.get_input_embeddings()(llm_input_ids)
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                pixel_values=None,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=None,
                video_grid_thw=video_grid_thw,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )
        return upstream(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

    return forward


_UNIFORM_VARLEN_KEYS = frozenset({"cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"})


def _is_uniform_unpacked_cu_seqlens(batch_size: int, seq_len: int, kwargs: dict) -> bool:
    """True when ``cu_seq_lens_{q,k}`` and ``max_length_{q,k}`` describe ``batch_size`` full unpadded rows of ``seq_len``."""
    if batch_size <= 0 or seq_len <= 0:
        return False
    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    max_q = kwargs.get("max_length_q")
    max_k = kwargs.get("max_length_k")
    if cu_q is None and cu_k is None and max_q is None and max_k is None:
        return False
    if (
        not isinstance(cu_q, torch.Tensor)
        or not isinstance(cu_k, torch.Tensor)
        or cu_q.ndim != 1
        or cu_k.ndim != 1
        or cu_q.shape != (batch_size + 1,)
        or cu_k.shape != (batch_size + 1,)
        or max_q != seq_len
        or max_k != seq_len
    ):
        return False
    expected = torch.arange(0, (batch_size + 1) * seq_len, seq_len, device=cu_q.device, dtype=cu_q.dtype)
    return bool(torch.equal(cu_q, expected) and torch.equal(cu_k, expected))


def _can_use_fused_head_ce(
    model: nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    logits_to_keep: int | torch.Tensor,
    kwargs: dict,
) -> bool:
    if (
        not model.training
        or labels is None
        or not hidden_states.is_cuda
        or logits_to_keep != 0
        or kwargs.get("return_dict", True) is False
    ):
        return False
    head = model.lm_head
    return (
        type(head) is nn.Linear
        and head.bias is None
        and _is_plain_tensor(head.weight)
        and head.weight.is_cuda
        and head.weight.dtype == hidden_states.dtype
    )


def _backbone_keeps_norm_unsharded(backbone: nn.Module) -> bool:
    """True when ``backbone`` is non-FSDP or FSDP2 ZeRO-2 (``reshard_after_forward=False``)."""
    get_state = getattr(backbone, "_get_fsdp_state", None)
    if get_state is None:
        return True
    group = getattr(get_state(), "_fsdp_param_group", None)
    if group is None:
        return True
    return not getattr(group, "_reshard_after_forward", True)


def _for_conditional_generation_forward(upstream):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ):
        if (
            not self.training
            or labels is None
            or logits_to_keep != 0
            or kwargs.get("return_dict", True) is False
            or type(self.lm_head) is not nn.Linear
            or self.lm_head.bias is not None
            or not self.lm_head.weight.is_cuda
            or not _is_plain_tensor(self.lm_head.weight)
            or not env_flag("HALO_MASKED_SOFTCAP_CE", True)
        ):
            return upstream(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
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
        pending_valid_idx = None
        if labels.ndim == 2 and labels.shape[1] > 1 and labels.is_cuda:
            pending_valid_idx = start_async_valid_idx_d2h(labels[:, 1:])

        lang = getattr(self.model, "language_model", None)
        lang_norm = getattr(lang, "norm", None) if lang is not None else None
        defer_norm = (
            lang is not None
            and isinstance(lang_norm, muse_glimmer_modeling.MuseGlimmerRMSNorm)
            and getattr(lang_norm, "with_scale", False)
            and not _has_hooks(lang_norm)
            and not kwargs.get("output_hidden_states", False)
            and not kwargs.get("output_attentions", False)
            and cache is None
            and not use_cache
            and _backbone_keeps_norm_unsharded(self.model)
        )
        eff_attn_mask = attention_mask
        all_ones_mask: bool | None = None
        if (
            attention_mask is not None
            and isinstance(attention_mask, torch.Tensor)
            and attention_mask.ndim == 2
            and lang is not None
            and is_flash_attn_implementation(str(getattr(lang.config, "_attn_implementation", "")))
        ):
            all_ones_mask = consume_attention_mask_all_ones(attention_mask)
            if all_ones_mask:
                eff_attn_mask = None

        eff_kwargs = kwargs
        if (
            eff_attn_mask is None
            and input_ids is not None
            and input_ids.ndim == 2
            and (
                position_ids is None
                or position_ids.shape[-1] <= 1
                or getattr(position_ids, _UNPACKED_ARANGE_ATTR, False)
                or not bool((position_ids[:, 1:] <= position_ids[:, :-1]).any())
            )
            and _is_uniform_unpacked_cu_seqlens(input_ids.shape[0], input_ids.shape[1], kwargs)
            and not any(kwargs.get(k) is not None for k in _VARLEN_OR_PAGED_KEYS if k not in _UNIFORM_VARLEN_KEYS)
        ):
            eff_kwargs = {k: v for k, v in kwargs.items() if k not in _UNIFORM_VARLEN_KEYS}

        cg_extra_kwargs = {k: v for k, v in eff_kwargs.items() if k != "mm_encoder_outputs"}

        def _cg_backbone_call(**call_kwargs):
            if defer_norm and lang is not None:
                lang._muse_defer_final_norm = True
            return self.model(
                pixel_values=None,
                image_grid_thw=None,
                pixel_values_videos=None,
                video_grid_thw=None,
                mm_encoder_outputs=None,
                cache=None,
                inputs_embeds=None,
                use_cache=False,
                **call_kwargs,
                **cg_extra_kwargs,
            )

        try:
            graphed_hidden = maybe_run_graphed_muse_glimmer_backbone(
                self,
                _cg_backbone_call,
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=eff_attn_mask,
                position_ids=position_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                mm_encoder_outputs=eff_kwargs.get("mm_encoder_outputs"),
                cache=cache,
                use_cache=use_cache,
                defer_norm=defer_norm,
                all_ones_mask=all_ones_mask,
                kwargs=eff_kwargs,
            )
            if graphed_hidden is not None:
                outputs = muse_glimmer_modeling.MuseGlimmerModelOutputWithPast(last_hidden_state=graphed_hidden)
                norm_was_deferred = defer_norm
            else:
                if defer_norm and lang is not None:
                    lang._muse_defer_final_norm = True
                outputs = self.model(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    pixel_values_videos=pixel_values_videos,
                    video_grid_thw=video_grid_thw,
                    attention_mask=eff_attn_mask,
                    position_ids=position_ids,
                    cache=cache,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    **eff_kwargs,
                )
                norm_was_deferred = bool(defer_norm and getattr(lang, "_muse_defer_final_norm", False))
        except Exception:
            cancel_async_valid_idx_d2h(pending_valid_idx)
            raise
        finally:
            if defer_norm and lang is not None:
                lang._muse_defer_final_norm = False

        hidden_states = outputs.last_hidden_state
        if not _can_use_fused_head_ce(self, hidden_states, labels, logits_to_keep, kwargs):
            cancel_async_valid_idx_d2h(pending_valid_idx)
            if norm_was_deferred and lang_norm is not None:
                hidden_states = lang_norm(hidden_states)
            logits = self.lm_head(hidden_states)
            cfg = self.config.text_config
            logits = logits * cfg.output_multiplier
            logits = torch.tanh(logits / cfg.final_logit_softcapping) * cfg.final_logit_softcapping
            loss = self.loss_function(
                logits,
                labels,
                cfg.vocab_size,
                **({"num_items_in_batch": num_items_in_batch} if num_items_in_batch is not None else {}),
                **kwargs,
            )
            return muse_glimmer_modeling.MuseGlimmerCausalLMOutputWithPast(
                loss=loss,
                logits=logits,
                cache=outputs.cache,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                image_outputs=outputs.image_outputs,
                video_outputs=outputs.video_outputs,
            )

        precomputed_valid_idx = None
        if pending_valid_idx is not None:
            if hidden_states.ndim == 3 and hidden_states.shape[:2] == labels.shape[:2]:
                precomputed_valid_idx = finish_async_valid_idx_d2h(
                    pending_valid_idx, LABEL_IGNORE_INDEX, hidden_states.device
                )
            else:
                cancel_async_valid_idx_d2h(pending_valid_idx)

        cfg = self.config.text_config
        head_owner_id = id(self.lm_head)
        if (
            norm_was_deferred
            and lang_norm is not None
            and _is_plain_tensor(lang_norm.weight)
            and lang_norm.weight.is_cuda
            and lang_norm.weight.shape == (hidden_states.shape[-1],)
        ):
            loss, token_accuracy = fused_rmsnorm_masked_softcap_ce(
                hidden_states,
                lang_norm.weight,
                self.lm_head.weight,
                labels,
                eps=_rms_norm_eps(lang_norm),
                logit_scale=cfg.output_multiplier,
                softcap=cfg.final_logit_softcapping,
                num_items_in_batch=num_items_in_batch,
                valid_idx=precomputed_valid_idx,
                weight_owner_id=head_owner_id,
            )
        else:
            if norm_was_deferred and lang_norm is not None:
                hidden_states = lang_norm(hidden_states)
            loss, token_accuracy = fused_masked_softcap_ce(
                hidden_states,
                self.lm_head.weight,
                labels,
                logit_scale=cfg.output_multiplier,
                softcap=cfg.final_logit_softcapping,
                num_items_in_batch=num_items_in_batch,
                valid_idx=precomputed_valid_idx,
                weight_owner_id=head_owner_id,
            )
        result = muse_glimmer_modeling.MuseGlimmerCausalLMOutputWithPast(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
        )
        result["token_accuracy"] = token_accuracy
        return result

    return forward


def _warm_muse_glimmer(model: nn.Module) -> None:
    config = getattr(model, "config", None)
    if config is None or not model_type_matches(config, "muse_glimmer"):
        return
    param = next((p for p in model.parameters() if p.is_cuda and p.is_floating_point()), None)
    if param is None:
        return
    text = text_config(config)
    hidden_size = getattr(text, "hidden_size", None)
    head_dim = getattr(text, "head_dim", None)
    if hidden_size is None or head_dim is None:
        return
    warm_muse_glimmer_kernels(param.device, param.dtype, int(hidden_size), int(head_dim))
    warm_softcap_ce_kernel(
        param.device,
        param.dtype,
        hidden_size=int(hidden_size),
        has_scale=getattr(text, "output_multiplier", None) not in (None, 1.0),
        has_softcap=bool(getattr(text, "final_logit_softcapping", None)),
    )
    warm_grad_norm_kernels(param.device)


def apply_muse_glimmer_patches() -> None:
    """Install Muse Glimmer's fused CUDA forwards and load-time kernel warm-ups. Idempotent."""
    rms = muse_glimmer_modeling.MuseGlimmerRMSNorm
    centered = muse_glimmer_modeling.MuseGlimmerTextCenteredRMSNorm
    mlp = muse_glimmer_modeling.MuseGlimmerTextMLP
    attn = muse_glimmer_modeling.MuseGlimmerTextAttention
    layer = muse_glimmer_modeling.MuseGlimmerTextDecoderLayer
    text_model = muse_glimmer_modeling.MuseGlimmerTextModel
    vlm_model = muse_glimmer_modeling.MuseGlimmerModel
    causal = muse_glimmer_modeling.MuseGlimmerForConditionalGeneration

    if centered.forward is _centered_rms_norm_forward:
        return

    verify_upstream_parameters(rms.forward, ("self", "hidden_states"), "_rms_norm_forward")
    verify_upstream_parameters(centered.forward, ("self", "x"), "_centered_rms_norm_forward")
    verify_upstream_parameters(mlp.forward, ("self", "x"), "_mlp_forward")

    patch_layer_forward(rms, _rms_norm_forward)
    patch_layer_forward(centered, _centered_rms_norm_forward)
    patch_layer_forward(mlp, _mlp_forward)
    patch_layer_forward(attn, _attention_forward(UPSTREAM_ATTENTION_FORWARD))
    patch_layer_forward(layer, _decoder_layer_forward(UPSTREAM_DECODER_LAYER_FORWARD))
    patch_layer_forward(text_model, _text_model_forward(UPSTREAM_TEXT_MODEL_FORWARD))
    patch_layer_forward(vlm_model, _model_forward(UPSTREAM_MODEL_FORWARD))
    patch_layer_forward(causal, _for_conditional_generation_forward(UPSTREAM_FOR_CONDITIONAL_GEN_FORWARD))
    register_kernel_warmup(_warm_muse_glimmer)
