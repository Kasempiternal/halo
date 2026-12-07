"""Gemma 4 family patches: fused BSHD attention norm+RoPE, fused decoder layer boundaries, fused top-K router,
DualPipe Dense-MLP + EP=2 MoE 4-collective overlap, and load-time Triton kernel warm-up."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable

import torch
import torch.nn as nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gemma4 import modeling_gemma4

from halo.env import env_flag
from halo.kernels.gemma4_fusions import (
    fused_gemma4_router_topk,
    fused_keqv_norm_rope_bshd,
    fused_post_attn_residual_3way_norm,
    fused_post_ffn_dual_norm_residual_scalar,
    fused_rmsnorm_rope_bshd,
    fused_weightless_rmsnorm_bshd,
    warm_gemma4_layer_fusions,
)
from halo.kernels.gemma4_rope import patch_gemma4_rope, warm_gemma4_rope_kernels
from halo.kernels.masked_softcap_ce import warm_gemma4_masked_softcap_ce
from halo.kernels.rmsnorm_fast_bwd import warm_rmsnorm_fast_bwd
from halo.models.families.gemma4_cudagraph import get_gemma4_cudagraph_runner, get_static_causal_masks
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import get_config_field, text_config
from halo.models.kernel_warmups import register_kernel_warmup

logger = logging.getLogger(__name__)

_PATCHED_ATTN_ATTR = "_halo_gemma4_fused_attn"
_PATCHED_LAYER_ATTR = "_halo_gemma4_fused_layer"
_PATCHED_ROUTER_ATTR = "_halo_gemma4_fused_router"
_PATCHED_MODEL_ATTR = "_halo_gemma4_cudagraph_model"
_PATCHED_COMPOSITE_MODEL_ATTR = "_halo_gemma4_composite_model"


def _has_hooks(*modules: nn.Module | None) -> bool:
    return any(mod is not None and (mod._forward_hooks or mod._forward_pre_hooks) for mod in modules)


def _can_use_fused_attn_norm_rope(attn: nn.Module, hidden_states: torch.Tensor) -> bool:
    if not (hidden_states.is_cuda and env_flag("HALO_GEMMA4_FUSED_ATTN_NORM_ROPE", False)):
        return False
    q_norm = getattr(attn, "q_norm", None)
    if q_norm is None or getattr(q_norm, "weight", None) is None or _has_hooks(q_norm):
        return False
    if getattr(attn, "is_kv_shared_layer", False):
        return True
    k_norm = getattr(attn, "k_norm", None)
    v_norm = getattr(attn, "v_norm", None)
    if (
        k_norm is None
        or v_norm is None
        or getattr(k_norm, "weight", None) is None
        or getattr(v_norm, "weight", None) is not None
        or _has_hooks(k_norm, v_norm)
    ):
        return False
    return not (getattr(attn, "v_proj", None) is None and k_norm.eps != v_norm.eps)


def _can_use_fused_decoder_layer(layer: nn.Module, hidden_states: torch.Tensor) -> bool:
    if not (
        hidden_states.is_cuda
        and env_flag("HALO_GEMMA4_FUSED_LAYER", False)
        and getattr(layer, "enable_moe_block", False)
        and not getattr(layer, "hidden_size_per_layer_input", 0)
    ):
        return False
    router = getattr(layer, "router", None)
    if router is None or getattr(router, "norm", None) is None or getattr(router, "proj", None) is None:
        return False
    norms = (
        layer.post_attention_layernorm,
        layer.pre_feedforward_layernorm,
        layer.pre_feedforward_layernorm_2,
        router.norm,
        layer.post_feedforward_layernorm_1,
        layer.post_feedforward_layernorm_2,
        layer.post_feedforward_layernorm,
    )
    if _has_hooks(*norms, router):
        return False
    eps = layer.post_attention_layernorm.eps
    if any(n.eps != eps for n in norms):
        return False
    if getattr(router.norm, "weight", None) is not None:
        return False
    return not any(getattr(n, "weight", None) is None for n in norms if n is not router.norm)


def _patch_gemma4_attention() -> bool:
    attn_cls = getattr(modeling_gemma4, "Gemma4TextAttention", None)
    if attn_cls is None:
        return False
    if getattr(attn_cls.forward, _PATCHED_ATTN_ATTR, False):
        return True
    orig_forward = attn_cls.forward
    eager_attn = modeling_gemma4.eager_attention_forward

    @functools.wraps(orig_forward)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        shared_kv_states,
        cache=None,
        **kwargs,
    ):
        if not _can_use_fused_attn_norm_rope(self, hidden_states):
            return orig_forward(
                self,
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                shared_kv_states=shared_kv_states,
                cache=cache,
                **kwargs,
            )

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = position_embeddings

        query_raw = self.q_proj(hidden_states).view(hidden_shape)
        query_states = fused_rmsnorm_rope_bshd(
            query_raw, self.q_norm.weight, cos, sin, eps=self.q_norm.eps, bshd_view=True
        )

        if self.is_kv_shared_layer:
            key_states, value_states = shared_kv_states[self.layer_type]
        else:
            key_raw = self.k_proj(hidden_states).view(hidden_shape)
            if self.v_proj is None:
                key_states, value_states = fused_keqv_norm_rope_bshd(
                    key_raw, self.k_norm.weight, cos, sin, eps=self.k_norm.eps, bshd_view=True
                )
            else:
                key_states = fused_rmsnorm_rope_bshd(
                    key_raw, self.k_norm.weight, cos, sin, eps=self.k_norm.eps, bshd_view=True
                )
                value_raw = self.v_proj(hidden_states).view(hidden_shape)
                value_states = fused_weightless_rmsnorm_bshd(value_raw, eps=self.v_norm.eps, bshd_view=True)

            if cache is not None:
                key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        if self.store_full_length_kv:
            shared_kv_states[self.layer_type] = key_states, value_states

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attn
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
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    setattr(forward, _PATCHED_ATTN_ATTR, True)
    patch_layer_forward(attn_cls, forward)
    return True


def _patch_gemma4_router() -> bool:
    router_cls = getattr(modeling_gemma4, "Gemma4TextRouter", None)
    if router_cls is None:
        return False
    if getattr(router_cls.forward, _PATCHED_ROUTER_ATTR, False):
        return True
    orig_forward = router_cls.forward

    @functools.wraps(orig_forward)
    def forward(self, hidden_states: torch.Tensor):
        if not (hidden_states.is_cuda and env_flag("HALO_GEMMA4_FUSED_ROUTER", False)):
            return orig_forward(self, hidden_states)
        h = self.norm(hidden_states)
        h = h * self.scale * self.scalar_root_size
        expert_scores = self.proj(h)
        lead_shape = expert_scores.shape[:-1]
        scores_2d = expert_scores if expert_scores.ndim == 2 else expert_scores.reshape(-1, expert_scores.shape[-1])
        top_k_weights, top_k_index = fused_gemma4_router_topk(
            scores_2d, self.per_expert_scale, top_k=self.config.top_k_experts
        )
        if expert_scores.ndim != 2:
            top_k = self.config.top_k_experts
            top_k_weights = top_k_weights.reshape(*lead_shape, top_k)
            top_k_index = top_k_index.reshape(*lead_shape, top_k)
        return None, top_k_weights, top_k_index

    setattr(forward, _PATCHED_ROUTER_ATTR, True)
    patch_layer_forward(router_cls, forward)
    return True


def _patch_gemma4_decoder_layer() -> bool:
    layer_cls = getattr(modeling_gemma4, "Gemma4TextDecoderLayer", None)
    if layer_cls is None:
        return False
    if getattr(layer_cls.forward, _PATCHED_LAYER_ATTR, False):
        return True
    orig_forward = layer_cls.forward

    @functools.wraps(orig_forward)
    def forward(
        self,
        hidden_states: torch.Tensor,
        per_layer_input: torch.Tensor | None = None,
        shared_kv_states=None,
        position_embeddings: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        **kwargs,
    ) -> torch.Tensor:
        if not _can_use_fused_decoder_layer(self, hidden_states):
            run_dualpipe = getattr(getattr(self, "experts", None), "run_dualpipe_ffn", None)
            if (
                run_dualpipe is not None
                and hidden_states.is_cuda
                and env_flag("HALO_GEMMA4_DUALPIPE", True)
                and getattr(self, "enable_moe_block", False)
                and not getattr(self, "hidden_size_per_layer_input", 0)
            ):
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
                attn_out, _ = self.self_attn(
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    shared_kv_states=shared_kv_states,
                    position_ids=position_ids,
                    cache=cache,
                    **kwargs,
                )
                hidden_states = self.post_attention_layernorm(attn_out)
                residual_mid = residual + hidden_states

                bs_shape = residual_mid.shape
                hidden_dim = bs_shape[-1]
                h_mlp = self.pre_feedforward_layernorm(residual_mid)
                residual_flat = residual_mid.reshape(-1, hidden_dim)
                _, top_k_weights, top_k_index = self.router(residual_flat)
                h_moe_flat = self.pre_feedforward_layernorm_2(residual_flat)
                dualpipe_out = run_dualpipe(
                    self, h_mlp.reshape(-1, hidden_dim), h_moe_flat, top_k_weights, top_k_index
                )
                if dualpipe_out is not None:
                    mlp_out = dualpipe_out[0].reshape(bs_shape)
                    moe_out = dualpipe_out[1].reshape(bs_shape)
                else:
                    mlp_out = self.mlp(h_mlp)
                    moe_out = self.experts(h_moe_flat, top_k_index, top_k_weights).reshape(bs_shape)

                hidden_states_1 = self.post_feedforward_layernorm_1(mlp_out)
                hidden_states_2 = self.post_feedforward_layernorm_2(moe_out)
                hidden_states = self.post_feedforward_layernorm(hidden_states_1 + hidden_states_2)
                hidden_states = residual_mid + hidden_states
                return hidden_states * self.layer_scalar
            return orig_forward(
                self,
                hidden_states=hidden_states,
                per_layer_input=per_layer_input,
                shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_out, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            shared_kv_states=shared_kv_states,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )

        residual_mid, h_mlp, h_moe, h_router = fused_post_attn_residual_3way_norm(
            attn_out,
            residual,
            self.post_attention_layernorm.weight,
            self.pre_feedforward_layernorm.weight,
            self.pre_feedforward_layernorm_2.weight,
            self.router.scale,
            self.router.scalar_root_size,
            eps=self.post_attention_layernorm.eps,
        )

        bs_shape = residual_mid.shape
        hidden_dim = bs_shape[-1]
        expert_scores = self.router.proj(h_router.reshape(-1, hidden_dim))
        if env_flag("HALO_GEMMA4_FUSED_ROUTER", False):
            top_k_weights, top_k_index = fused_gemma4_router_topk(
                expert_scores, self.router.per_expert_scale, top_k=self.router.config.top_k_experts
            )
        else:
            router_probs = nn.functional.softmax(expert_scores, dim=-1, dtype=torch.float32)
            top_k_weights, top_k_index = torch.topk(router_probs, k=self.router.config.top_k_experts, dim=-1)
            top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
            top_k_weights = top_k_weights * self.router.per_expert_scale[top_k_index]

        h_mlp_flat = h_mlp.reshape(-1, hidden_dim)
        h_moe_flat = h_moe.reshape(-1, hidden_dim)
        run_dualpipe = getattr(self.experts, "run_dualpipe_ffn", None)
        dualpipe_out = (
            run_dualpipe(self, h_mlp_flat, h_moe_flat, top_k_weights, top_k_index)
            if run_dualpipe is not None
            else None
        )
        if dualpipe_out is not None:
            mlp_out = dualpipe_out[0].reshape(bs_shape)
            moe_out = dualpipe_out[1].reshape(bs_shape)
        else:
            mlp_out = self.mlp(h_mlp)
            moe_out = self.experts(h_moe_flat, top_k_index, top_k_weights).reshape(bs_shape)

        return fused_post_ffn_dual_norm_residual_scalar(
            mlp_out,
            moe_out,
            residual_mid,
            self.post_feedforward_layernorm_1.weight,
            self.post_feedforward_layernorm_2.weight,
            self.post_feedforward_layernorm.weight,
            self.layer_scalar,
            eps=self.post_feedforward_layernorm.eps,
        )

    setattr(forward, _PATCHED_LAYER_ATTR, True)
    patch_layer_forward(layer_cls, forward)
    return True


def warm_gemma4_kernels(model: nn.Module) -> None:
    """Rank-local load-time warmup for Gemma 4 layer fusions and masked softcap CE."""
    layer_cls = getattr(modeling_gemma4, "Gemma4TextDecoderLayer", None)
    if layer_cls is None:
        return
    sample_layer = next((m for m in model.modules() if isinstance(m, layer_cls)), None)
    if sample_layer is None:
        return
    param = next((p for p in sample_layer.parameters() if p.is_cuda), None)
    if param is None:
        return
    device = param.device
    dtype = param.dtype if param.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    cfg = text_config(getattr(model, "config", sample_layer.config))
    hidden_size = getattr(cfg, "hidden_size", sample_layer.hidden_size)
    num_experts = getattr(cfg, "num_experts", 128)
    top_k = getattr(cfg, "top_k_experts", 8)
    softcap = get_config_field(getattr(model, "config", cfg), "final_logit_softcapping")

    with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        if (
            env_flag("HALO_GEMMA4_FUSED_LAYER", False)
            or env_flag("HALO_GEMMA4_FUSED_ATTN_NORM_ROPE", False)
            or env_flag("HALO_GEMMA4_FUSED_ROUTER", False)
        ):
            warm_gemma4_layer_fusions(
                device=device,
                dtype=dtype,
                hidden_size=hidden_size,
                num_experts=num_experts,
                top_k=top_k,
            )
        if env_flag("HALO_FUSED_GEMMA4_ROPE", False):
            warm_gemma4_rope_kernels(device=device, dtype=dtype)
        if env_flag("HALO_MASKED_SOFTCAP_CE", True):
            warm_gemma4_masked_softcap_ce(
                device=device,
                dtype=dtype,
                hidden_size=hidden_size,
                softcap=softcap,
            )
        if env_flag("HALO_FAST_RMSNORM_BWD", True):
            warm_rmsnorm_fast_bwd(hidden_size, device, dtype)


def _patch_gemma4_text_model() -> bool:
    model_cls = getattr(modeling_gemma4, "Gemma4TextModel", None)
    if model_cls is None:
        return False
    if getattr(model_cls.forward, _PATCHED_MODEL_ATTR, False):
        return True
    orig_forward = model_cls.forward
    create_causal_mask = modeling_gemma4.create_causal_mask
    create_sliding_window_causal_mask = modeling_gemma4.create_sliding_window_causal_mask
    kv_sharing_dict = modeling_gemma4.KVSharingDict
    output_cls = modeling_gemma4.Gemma4TextModelOutputWithPast

    @functools.wraps(orig_forward)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        per_layer_inputs: torch.Tensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ):
        if (
            use_cache
            or cache is not None
            or kwargs.get("past_key_values") is not None
            or per_layer_inputs is not None
            or self.hidden_size_per_layer_input
            or (isinstance(logits_to_keep, int) and logits_to_keep != 0)
            or torch.is_tensor(logits_to_keep)
            or kwargs.get("output_hidden_states", False)
            or kwargs.get("output_attentions", False)
            or kwargs.get("return_shared_kv_states", False)
        ):
            runner = getattr(self, "_halo_gemma4_cudagraph_runner", None)
            if runner is not None:
                runner.invalidate()
            return orig_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                per_layer_inputs=per_layer_inputs,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if input_ids is not None:
            inputs_embeds = self.embed_tokens(input_ids)

        position_ids_was_none = position_ids is None
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)

        if isinstance(attention_mask, dict):
            causal_mask_mapping = attention_mask
        else:
            causal_mask_mapping = get_static_causal_masks(
                self, inputs_embeds, attention_mask, position_ids_was_none, cache
            )
            if causal_mask_mapping is None:
                mask_kwargs = {
                    "config": self.config,
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "cache": cache,
                    "position_ids": position_ids,
                }
                causal_mask_mapping = {
                    "full_attention": create_causal_mask(**mask_kwargs),
                    "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
                }

        hidden_states = inputs_embeds
        position_embeddings = {
            layer_type: self.rotary_emb(hidden_states, position_ids, layer_type)
            for layer_type in self.unique_layer_types
        }
        shared_kv_states = kwargs.pop("shared_kv_states", None)
        if not isinstance(shared_kv_states, kv_sharing_dict):
            shared_kv_states = kv_sharing_dict(shared_kv_states)

        runner = get_gemma4_cudagraph_runner(self)
        graphed_out = (
            runner.maybe_run_layers(
                hidden_states,
                position_embeddings,
                causal_mask_mapping,
                position_ids,
                per_layer_inputs,
                cache,
                kwargs,
            )
            if runner is not None
            else None
        )
        if graphed_out is not None:
            hidden_states = graphed_out
        else:
            for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
                if i == self.first_kv_shared_layer_idx:
                    hidden_states, per_layer_inputs, position_embeddings, causal_mask_mapping = (
                        self._maybe_slice_kv_shared_inputs(
                            hidden_states,
                            per_layer_inputs,
                            position_embeddings,
                            causal_mask_mapping,
                            logits_to_keep,
                            cache=cache,
                            **kwargs,
                        )
                    )
                hidden_states = decoder_layer(
                    hidden_states,
                    None,
                    shared_kv_states=shared_kv_states,
                    position_embeddings=position_embeddings[self.config.layer_types[i]],
                    attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                    position_ids=position_ids,
                    cache=cache,
                    **kwargs,
                )

        hidden_states = self.norm(hidden_states)
        return output_cls(last_hidden_state=hidden_states, cache=cache, shared_kv_states=None)

    setattr(forward, _PATCHED_MODEL_ATTR, True)
    model_cls.forward = forward
    return True


def _patch_gemma4_composite_model() -> bool:
    """Fast text-only path in ``Gemma4Model.forward``: bypasses multimodal scans and per-step dense mask allocs."""
    comp_cls = getattr(modeling_gemma4, "Gemma4Model", None)
    if comp_cls is None:
        return False
    if getattr(comp_cls.forward, _PATCHED_COMPOSITE_MODEL_ATTR, False):
        return True
    orig_forward = comp_cls.forward
    output_cls = modeling_gemma4.Gemma4ModelOutputWithPast

    @functools.wraps(orig_forward)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        input_features: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        mm_token_type_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        image_position_ids: torch.LongTensor | None = None,
        video_position_ids: torch.LongTensor | None = None,
        num_frames_per_video: torch.LongTensor | None = None,
        per_layer_inputs: torch.Tensor | None = None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        text_only = (
            pixel_values is None
            and pixel_values_videos is None
            and input_features is None
            and mm_token_type_ids is None
            and not mm_encoder_outputs
            and per_layer_inputs is None
            and cache is None
            and not use_cache
            and kwargs.get("past_key_values") is None
            and not self.config.get_text_config().hidden_size_per_layer_input
            and not isinstance(attention_mask, dict)
            and (input_ids is not None) ^ (inputs_embeds is not None)
        )
        if not text_only:
            return orig_forward(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                input_features=input_features,
                attention_mask=attention_mask,
                input_features_mask=input_features_mask,
                position_ids=position_ids,
                cache=cache,
                mm_token_type_ids=mm_token_type_ids,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                image_position_ids=image_position_ids,
                video_position_ids=video_position_ids,
                num_frames_per_video=num_frames_per_video,
                per_layer_inputs=per_layer_inputs,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        position_ids_was_none = position_ids is None
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)

        static_masks = get_static_causal_masks(
            self.language_model, inputs_embeds, attention_mask, position_ids_was_none, cache
        )
        if static_masks is None:
            return orig_forward(
                self,
                input_ids=None,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                **kwargs,
            )

        lm_kwargs = dict(kwargs)
        lm_kwargs.pop("return_dict", None)
        outputs = self.language_model(
            per_layer_inputs=None,
            attention_mask=static_masks,
            position_ids=position_ids,
            cache=None,
            inputs_embeds=inputs_embeds,
            use_cache=False,
            return_dict=True,
            **lm_kwargs,
        )
        return output_cls(**outputs, image_outputs=None, audio_outputs=None)

    setattr(forward, _PATCHED_COMPOSITE_MODEL_ATTR, True)
    comp_cls.forward = forward
    return True


def apply_gemma4_patches() -> None:
    """Install Gemma 4 bit-exact fused RoPE, optional layer fusions, CUDAGraphs, and warmup."""
    patch_gemma4_rope()
    _patch_gemma4_attention()
    _patch_gemma4_router()
    _patch_gemma4_decoder_layer()
    _patch_gemma4_text_model()
    _patch_gemma4_composite_model()
    register_kernel_warmup(warm_gemma4_kernels)
