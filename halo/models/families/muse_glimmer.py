"""Fused CUDA forwards and load-time kernel warm-ups for Muse Glimmer: centered RMSNorm, post-norm residual add,
QK-norm with query scale and RoPE, sigmoid attention gating, fused SwiGLU, epilogue-fused LoRA linears, and masked
chunked softcapped causal-LM cross-entropy."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
import transformers.models.muse_glimmer.modeling_muse_glimmer as muse_glimmer_modeling
from peft.tuners.lora.layer import Linear as LoraLinear

from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, is_silu_activation
from halo.kernels.muse_glimmer import (
    centered_rms_norm,
    centered_rms_norm_residual_add,
    centered_rms_norm_residual_pre_norm,
    fused_lora_linear,
    qk_norm_scale_rope,
    sigmoid_gate,
    warm_muse_glimmer_kernels,
    weightless_rms_norm,
)
from halo.kernels.softcap_cross_entropy import fused_masked_softcap_ce, warm_softcap_ce_kernel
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
UPSTREAM_FOR_CONDITIONAL_GEN_FORWARD = muse_glimmer_modeling.MuseGlimmerForConditionalGeneration.forward

_SILU_COMBINE = GluCombine.silu()


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    """Plain Tensor (not a DTensor or quantized subclass), without importing ``torch.distributed``."""
    return type(tensor.data) is torch.Tensor


def _extract_single_lora(
    module: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float] | None:
    """``(weight, lora_a, lora_b, scaling, dropout_p)`` when ``module`` is an eligible frozen-base single-adapter
    ``LoraLinear``, else ``None``."""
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
    if not isinstance(dropout, (nn.Dropout, nn.Identity)):
        return None
    dropout_p = float(getattr(dropout, "p", 0.0)) if (module.training and isinstance(dropout, nn.Dropout)) else 0.0
    if dropout_p >= 1.0:
        return None
    lora_a = module.lora_A[adapter]
    lora_b = module.lora_B[adapter]
    if lora_a.bias is not None or lora_b.bias is not None:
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
    if not self.with_scale and hidden_states.is_cuda and _is_plain_tensor(hidden_states):
        return weightless_rms_norm(hidden_states, _rms_norm_eps(self))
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
    gate = _call_linear(self.gate_proj, x)
    up = _call_linear(self.up_proj, x)
    return _call_linear(self.down_proj, _SILU_COMBINE(gate, up))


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
        hidden_shape = (*input_shape, -1, self.head_dim)

        q_raw = _call_linear(self.q_proj, hidden_states).view(hidden_shape)
        k_raw = _call_linear(self.k_proj, hidden_states).view(hidden_shape)
        value_states = _call_linear(self.v_proj, hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings if position_embeddings is not None else (None, None)
        eps = _rms_norm_eps(self.qk_norm)
        bshd_layout = "flash" in str(self.config._attn_implementation)
        query_states = qk_norm_scale_rope(q_raw, cos, sin, eps, float(self.qk_scale_factor), bshd_layout=bshd_layout)
        key_states = qk_norm_scale_rope(k_raw, cos, sin, eps, 1.0, bshd_layout=bshd_layout)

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
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        if not _can_use_fused_head_ce(self, hidden_states, labels, logits_to_keep, kwargs):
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

        cfg = self.config.text_config
        loss, token_accuracy = fused_masked_softcap_ce(
            hidden_states,
            self.lm_head.weight,
            labels,
            logit_scale=cfg.output_multiplier,
            softcap=cfg.final_logit_softcapping,
            num_items_in_batch=num_items_in_batch,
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
    intermediate_size = getattr(text, "intermediate_size", None)
    if hidden_size is None or head_dim is None:
        return
    warm_muse_glimmer_kernels(param.device, param.dtype, int(hidden_size), int(head_dim))
    warm_softcap_ce_kernel(
        param.device,
        param.dtype,
        has_scale=getattr(text, "output_multiplier", None) not in (None, 1.0),
        has_softcap=bool(getattr(text, "final_logit_softcapping", None)),
    )
    if intermediate_size is not None and fused_glu_enabled():
        g = torch.zeros((2, int(intermediate_size)), device=param.device, dtype=param.dtype, requires_grad=True)
        u = torch.zeros((2, int(intermediate_size)), device=param.device, dtype=param.dtype, requires_grad=True)
        _SILU_COMBINE(g, u).sum().backward()


def apply_muse_glimmer_patches() -> None:
    """Install Muse Glimmer's fused CUDA forwards and load-time kernel warm-ups. Idempotent."""
    rms = muse_glimmer_modeling.MuseGlimmerRMSNorm
    centered = muse_glimmer_modeling.MuseGlimmerTextCenteredRMSNorm
    mlp = muse_glimmer_modeling.MuseGlimmerTextMLP
    attn = muse_glimmer_modeling.MuseGlimmerTextAttention
    layer = muse_glimmer_modeling.MuseGlimmerTextDecoderLayer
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
    patch_layer_forward(causal, _for_conditional_generation_forward(UPSTREAM_FOR_CONDITIONAL_GEN_FORWARD))
    register_kernel_warmup(_warm_muse_glimmer)
