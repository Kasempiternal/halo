"""Gemma 4 family patches: DualPipe Dense-MLP + EP=2 MoE overlap, FSDP2 CUDA graph hooks, static masks, and warmup."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn
from transformers.models.gemma4 import modeling_gemma4

from halo.env import env_flag
from halo.kernels.gemma4_ptx_ops import (
    gemma4_dual_post_ffn_norms_add,
    gemma4_parallel_pre_ffn_norms,
    warm_gemma4_ptx_ops,
)
from halo.kernels.gemma4_rope import patch_gemma4_rope, warm_gemma4_rope_kernels
from halo.kernels.grad_norm import warm_grad_norm_kernels
from halo.kernels.masked_softcap_ce import warm_gemma4_masked_softcap_ce
from halo.kernels.moe_permute import atomic_free_index_1d
from halo.kernels.rmsnorm_fast_bwd import warm_rmsnorm_fast_bwd
from halo.models.attention.layout import attention_calls
from halo.models.attention.sdpa_flex_sliding import warm_exact_fwd_fa3_bwd_kernels
from halo.models.families.gemma4_cudagraph import get_gemma4_cudagraph_runner, get_static_causal_masks
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import get_config_field, text_config
from halo.models.kernel_warmups import register_kernel_warmup

logger = logging.getLogger(__name__)

_PATCHED_LAYER_ATTR = "_halo_gemma4_fused_layer"
_PATCHED_MODEL_ATTR = "_halo_gemma4_cudagraph_model"
_PATCHED_COMPOSITE_MODEL_ATTR = "_halo_gemma4_composite_model"


def _module_has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    )


def _norm_eps(module: nn.Module) -> float | None:
    eps = getattr(module, "variance_epsilon", None)
    if eps is None:
        eps = getattr(module, "eps", None)
    return float(eps) if eps is not None else None


def _can_use_parallel_pre_ffn_norms(layer: nn.Module, residual_flat: torch.Tensor) -> tuple[bool, float]:
    if not (
        env_flag("HALO_GEMMA4_PTX_FUSIONS", True)
        and residual_flat.is_cuda
        and residual_flat.dtype == torch.bfloat16
        and torch.is_grad_enabled()
        and not torch.are_deterministic_algorithms_enabled()
        and 1024 <= residual_flat.shape[-1] <= 4096
        and 0 < residual_flat.shape[0] <= 16384
    ):
        return False, 0.0
    ln1 = getattr(layer, "pre_feedforward_layernorm", None)
    ln2 = getattr(layer, "pre_feedforward_layernorm_2", None)
    router = getattr(layer, "router", None)
    if ln1 is None or ln2 is None or router is None:
        return False, 0.0
    if type(router).__name__ != "Gemma4TextRouter":
        return False, 0.0
    r_norm = getattr(router, "norm", None)
    if r_norm is None or getattr(r_norm, "with_scale", True):
        return False, 0.0
    if not getattr(ln1, "with_scale", True) or not getattr(ln2, "with_scale", True):
        return False, 0.0
    if _module_has_hooks(ln1) or _module_has_hooks(ln2) or _module_has_hooks(router) or _module_has_hooks(r_norm):
        return False, 0.0
    w1 = getattr(ln1, "weight", None)
    w2 = getattr(ln2, "weight", None)
    r_scale = getattr(router, "scale", None)
    if w1 is None or w2 is None or r_scale is None:
        return False, 0.0
    if not (w1.dtype == w2.dtype == r_scale.dtype == torch.bfloat16):
        return False, 0.0
    eps1, eps2, eps3 = _norm_eps(ln1), _norm_eps(ln2), _norm_eps(r_norm)
    if eps1 is None or eps1 != eps2 or eps1 != eps3:
        return False, 0.0
    return True, eps1


def _can_use_dual_post_ffn_norms(layer: nn.Module, mlp_out: torch.Tensor, moe_out: torch.Tensor) -> tuple[bool, float]:
    if not (
        env_flag("HALO_GEMMA4_PTX_FUSIONS", True)
        and mlp_out.is_cuda
        and moe_out.is_cuda
        and mlp_out.dtype == moe_out.dtype == torch.bfloat16
        and mlp_out.shape == moe_out.shape
        and torch.is_grad_enabled()
        and not torch.are_deterministic_algorithms_enabled()
        and 1024 <= mlp_out.shape[-1] <= 4096
        and 0 < mlp_out.numel() // mlp_out.shape[-1] <= 16384
    ):
        return False, 0.0
    ln1 = getattr(layer, "post_feedforward_layernorm_1", None)
    ln2 = getattr(layer, "post_feedforward_layernorm_2", None)
    if ln1 is None or ln2 is None:
        return False, 0.0
    if not getattr(ln1, "with_scale", True) or not getattr(ln2, "with_scale", True):
        return False, 0.0
    if _module_has_hooks(ln1) or _module_has_hooks(ln2):
        return False, 0.0
    w1, w2 = getattr(ln1, "weight", None), getattr(ln2, "weight", None)
    if w1 is None or w2 is None or w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        return False, 0.0
    eps1, eps2 = _norm_eps(ln1), _norm_eps(ln2)
    if eps1 is None or eps1 != eps2:
        return False, 0.0
    return True, eps1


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
            residual_flat = residual_mid.reshape(-1, hidden_dim)
            use_parallel_norms, norm_eps = _can_use_parallel_pre_ffn_norms(self, residual_flat)
            if use_parallel_norms:
                h_mlp_flat, h_moe_flat, h_router_in = gemma4_parallel_pre_ffn_norms(
                    residual_flat,
                    self.pre_feedforward_layernorm.weight,
                    self.pre_feedforward_layernorm_2.weight,
                    self.router.scale,
                    norm_eps,
                    self.router.scalar_root_size,
                )
                expert_scores = self.router.proj(h_router_in)
                router_probabilities = nn.functional.softmax(expert_scores, dim=-1, dtype=torch.float32)
                top_k_weights, top_k_index = torch.topk(
                    router_probabilities,
                    k=self.router.config.top_k_experts,
                    dim=-1,
                )
                top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
                if env_flag("HALO_GEMMA4_ATOMIC_FREE_ROUTER", True):
                    top_k_weights = top_k_weights * atomic_free_index_1d(self.router.per_expert_scale, top_k_index)
                else:
                    top_k_weights = top_k_weights * self.router.per_expert_scale[top_k_index]
                dualpipe_out = run_dualpipe(self, h_mlp_flat, h_moe_flat, top_k_weights, top_k_index)
                if dualpipe_out is not None:
                    mlp_out = dualpipe_out[0].reshape(bs_shape)
                    moe_out = dualpipe_out[1].reshape(bs_shape)
                else:
                    mlp_out = self.mlp(h_mlp_flat.reshape(bs_shape))
                    moe_out = self.experts(h_moe_flat, top_k_index, top_k_weights).reshape(bs_shape)
            else:
                h_mlp = self.pre_feedforward_layernorm(residual_mid)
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

            use_dual_post, post_eps = _can_use_dual_post_ffn_norms(self, mlp_out, moe_out)
            if use_dual_post:
                ffn_sum = gemma4_dual_post_ffn_norms_add(
                    mlp_out,
                    moe_out,
                    self.post_feedforward_layernorm_1.weight,
                    self.post_feedforward_layernorm_2.weight,
                    post_eps,
                )
            else:
                hidden_states_1 = self.post_feedforward_layernorm_1(mlp_out)
                hidden_states_2 = self.post_feedforward_layernorm_2(moe_out)
                ffn_sum = hidden_states_1 + hidden_states_2
            hidden_states = self.post_feedforward_layernorm(ffn_sum)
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

    setattr(forward, _PATCHED_LAYER_ATTR, True)
    patch_layer_forward(layer_cls, forward)
    return True


def warm_gemma4_kernels(model: nn.Module) -> None:
    """Rank-local load-time warmup for Gemma 4 RoPE, masked softcap CE, RMSNorm bwd, and grad norm."""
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
    softcap = get_config_field(getattr(model, "config", cfg), "final_logit_softcapping")
    attn_calls = attention_calls(model)

    with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        if env_flag("HALO_FUSED_GEMMA4_ROPE", True):
            rope_shapes = {
                (call.head_dim, h_cnt)
                for call in attn_calls
                for h_cnt in (call.heads, call.kv_heads)
                if call.head_dim > 0 and h_cnt > 0
            }
            warm_gemma4_rope_kernels(
                device=device,
                dtype=dtype,
                shapes=tuple(sorted(rope_shapes)) if rope_shapes else ((256, 16), (256, 8), (512, 16), (512, 2)),
            )
        if env_flag("HALO_MASKED_SOFTCAP_CE", True):
            warm_gemma4_masked_softcap_ce(
                device=device,
                dtype=dtype,
                hidden_size=hidden_size,
                softcap=softcap,
            )
        if env_flag("HALO_FAST_RMSNORM_BWD", True):
            warm_rmsnorm_fast_bwd(int(hidden_size), device, dtype)
        if env_flag("HALO_GEMMA4_PTX_FUSIONS", True):
            warm_gemma4_ptx_ops(int(hidden_size), device, dtype)
        if env_flag("HALO_TRITON_GRAD_NORM", True):
            warm_grad_norm_kernels(device)
        warm_exact_fwd_fa3_bwd_kernels(model, dtype=dtype, device=device)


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
                position_ids_was_none=position_ids_was_none,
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
    patch_layer_forward(model_cls, forward)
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
            position_ids=None if position_ids_was_none else position_ids,
            cache=None,
            inputs_embeds=inputs_embeds,
            use_cache=False,
            return_dict=True,
            **lm_kwargs,
        )
        return output_cls(**outputs, image_outputs=None, audio_outputs=None)

    setattr(forward, _PATCHED_COMPOSITE_MODEL_ATTR, True)
    patch_layer_forward(comp_cls, forward)
    return True


def apply_gemma4_patches() -> None:
    """Install Gemma 4 RoPE, DualPipe decoder layer, static masks, FSDP2 CUDAGraph hooks, and warmup."""
    patch_gemma4_rope()
    _patch_gemma4_decoder_layer()
    _patch_gemma4_text_model()
    _patch_gemma4_composite_model()
    register_kernel_warmup(warm_gemma4_kernels)
