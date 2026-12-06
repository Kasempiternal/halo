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
from halo.kernels.masked_softcap_ce import warm_gemma4_masked_softcap_ce
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import get_config_field, text_config
from halo.models.kernel_warmups import register_kernel_warmup

logger = logging.getLogger(__name__)

_PATCHED_ATTN_ATTR = "_halo_gemma4_fused_attn"
_PATCHED_LAYER_ATTR = "_halo_gemma4_fused_layer"
_PATCHED_ROUTER_ATTR = "_halo_gemma4_fused_router"


def _has_hooks(*modules: nn.Module | None) -> bool:
    return any(mod is not None and (mod._forward_hooks or mod._forward_pre_hooks) for mod in modules)


def _can_use_fused_attn_norm_rope(attn: nn.Module, hidden_states: torch.Tensor) -> bool:
    if not (hidden_states.is_cuda and env_flag("HALO_GEMMA4_FUSED_ATTN_NORM_ROPE", True)):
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
        and env_flag("HALO_GEMMA4_FUSED_LAYER", True)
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
        if not (hidden_states.is_cuda and env_flag("HALO_GEMMA4_FUSED_ROUTER", True)):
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
        if env_flag("HALO_GEMMA4_FUSED_ROUTER", True):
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
        if env_flag("HALO_GEMMA4_FUSED_LAYER", True) or env_flag("HALO_GEMMA4_FUSED_ATTN_NORM_ROPE", True):
            warm_gemma4_layer_fusions(
                device=device,
                dtype=dtype,
                hidden_size=hidden_size,
                num_experts=num_experts,
                top_k=top_k,
            )
        if env_flag("HALO_MASKED_SOFTCAP_CE", True):
            warm_gemma4_masked_softcap_ce(
                device=device,
                dtype=dtype,
                hidden_size=hidden_size,
                softcap=softcap,
            )


def apply_gemma4_patches() -> None:
    """Install Gemma 4 fused attention norm+RoPE, fused decoder layer boundaries, fused router, and warmup."""
    _patch_gemma4_attention()
    _patch_gemma4_router()
    _patch_gemma4_decoder_layer()
    register_kernel_warmup(warm_gemma4_kernels)
