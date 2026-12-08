"""Gemma 4 family patches: DualPipe Dense-MLP + EP=2 MoE overlap, FSDP2 CUDA graph hooks, static masks, and warmup."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn
from transformers.models.gemma4 import modeling_gemma4

from halo.env import env_flag
from halo.kernels.gemma4_cuda_ops import get_gemma4_cuda_ext
from halo.kernels.gemma4_d512_attn import (
    D512_HEAD_DIM,
    can_use_gemma4_d512_sm90,
    gemma4_d512_causal_attention,
    warm_gemma4_d512_sm90_kernels,
)
from halo.kernels.gemma4_ptx_ops import (
    gemma4_dual_post_ffn_norms_add,
    gemma4_parallel_pre_ffn_norms,
    gemma4_post_attn_parallel_pre_ffn,
    gemma4_post_ffn_residual_scale,
    gemma4_post_ffn_residual_scale_add,
    warm_gemma4_ptx_ops,
)
from halo.kernels.gemma4_qkv_norm_rope import (
    can_use_fused_qkv_norm_rope,
    gemma4_qkv_norm_rope,
    warm_gemma4_qkv_norm_rope,
)
from halo.kernels.gemma4_rope import patch_gemma4_rope, warm_gemma4_rope_kernels
from halo.kernels.gemma4_router import (
    can_use_fused_gemma4_router,
    gemma4_router_topk_scale,
    warm_gemma4_router,
)
from halo.kernels.grad_norm import warm_grad_norm_kernels
from halo.kernels.masked_softcap_ce import warm_gemma4_masked_softcap_ce
from halo.kernels.moe_permute import atomic_free_index_1d
from halo.kernels.moe_quack_grouped import (
    quack_dense_linear_autograd,
    quack_fused_qkv_linear,
    warm_quack_attention_dense_kernels,
)
from halo.kernels.rmsnorm_fast_bwd import warm_rmsnorm_fast_bwd
from halo.kernels.tied_embed_grad import (
    tied_scaled_embedding,
    trigger_deferred_tied_lm_head_unshard,
    warm_tied_embed_grad,
)
from halo.models.attention.layout import attention_calls
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING, warm_exact_fwd_fa3_bwd_kernels
from halo.models.families.gemma4_cudagraph import get_gemma4_cudagraph_runner, get_static_causal_masks
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import get_config_field, text_config
from halo.models.kernel_warmups import register_kernel_warmup

logger = logging.getLogger(__name__)

_PATCHED_LAYER_ATTR = "_halo_gemma4_fused_layer"
_PATCHED_ATTN_ATTR = "_halo_gemma4_fused_attn"
_PATCHED_EMBED_ATTR = "_halo_gemma4_tied_embed_patched"
_PATCHED_MODEL_ATTR = "_halo_gemma4_cudagraph_model"
_PATCHED_COMPOSITE_MODEL_ATTR = "_halo_gemma4_composite_model"


def _patch_gemma4_scaled_embedding() -> bool:
    """Patch ``Gemma4TextScaledWordEmbedding.forward`` so tied ``embed_tokens`` sparse-adds into ``lm_head`` dW."""
    emb_cls = getattr(modeling_gemma4, "Gemma4TextScaledWordEmbedding", None)
    if emb_cls is None:
        return False
    if getattr(emb_cls.forward, _PATCHED_EMBED_ATTR, False):
        return True
    orig_forward = emb_cls.forward

    @functools.wraps(orig_forward)
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if (
            input_ids.is_cuda
            and self.weight.is_cuda
            and hasattr(self, "scalar_embed_scale")
            and not _module_has_hooks(self)
        ):
            raw_scale = self.scalar_embed_scale
            scale_key = (
                (raw_scale.data_ptr(), raw_scale._version, self.weight.dtype)
                if isinstance(raw_scale, torch.Tensor)
                else (raw_scale, self.weight.dtype)
            )
            cached = getattr(self, "_halo_embed_scale_cache", None)
            if cached is not None and cached[0] == scale_key:
                scale_val = cached[1]
            else:
                scale_val = float(torch.tensor(float(raw_scale), dtype=self.weight.dtype).item())
                self._halo_embed_scale_cache = (scale_key, scale_val)
            return tied_scaled_embedding(
                input_ids,
                self.weight,
                padding_idx=self.padding_idx,
                embed_scale=scale_val,
            )
        return orig_forward(self, input_ids)

    setattr(forward, _PATCHED_EMBED_ATTR, True)
    patch_layer_forward(emb_cls, forward)
    return True


def _module_has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    )


def _is_plain_bf16_linear(module: nn.Module | None) -> bool:
    return (
        module is not None
        and type(module) is nn.Linear
        and module.bias is None
        and module.weight.is_cuda
        and module.weight.dtype == torch.bfloat16
        and not _module_has_hooks(module)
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


def _can_use_post_attn_parallel_pre_ffn(
    layer: nn.Module, attn_out: torch.Tensor, residual: torch.Tensor
) -> tuple[bool, float]:
    if not (
        attn_out.is_cuda
        and residual.is_cuda
        and attn_out.shape == residual.shape
        and attn_out.dtype == residual.dtype == torch.bfloat16
    ):
        return False, 0.0
    ok_pre, eps_pre = _can_use_parallel_pre_ffn_norms(layer, residual.reshape(-1, residual.shape[-1]))
    if not ok_pre:
        return False, 0.0
    ln_pa = getattr(layer, "post_attention_layernorm", None)
    if ln_pa is None or not getattr(ln_pa, "with_scale", True) or _module_has_hooks(ln_pa):
        return False, 0.0
    w_pa = getattr(ln_pa, "weight", None)
    if w_pa is None or not w_pa.is_cuda or w_pa.dtype != torch.bfloat16 or not w_pa.is_contiguous():
        return False, 0.0
    eps_pa = _norm_eps(ln_pa)
    if eps_pa is None or eps_pa != eps_pre:
        return False, 0.0
    return True, eps_pre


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


def _can_use_post_ffn_residual_scale(
    layer: nn.Module, mlp_out: torch.Tensor, moe_out: torch.Tensor, residual_mid: torch.Tensor
) -> tuple[bool, float]:
    ok_dual, eps_dual = _can_use_dual_post_ffn_norms(layer, mlp_out, moe_out)
    if not ok_dual or not (
        residual_mid.is_cuda
        and residual_mid.dtype == torch.bfloat16
        and residual_mid.shape == mlp_out.shape
    ):
        return False, 0.0
    ln_post = getattr(layer, "post_feedforward_layernorm", None)
    scalar = getattr(layer, "layer_scalar", None)
    if ln_post is None or scalar is None:
        return False, 0.0
    if not getattr(ln_post, "with_scale", True) or _module_has_hooks(ln_post):
        return False, 0.0
    w_post = getattr(ln_post, "weight", None)
    if (
        w_post is None
        or not w_post.is_cuda
        or w_post.dtype != torch.bfloat16
        or not scalar.is_cuda
        or scalar.dtype != torch.bfloat16
        or scalar.numel() != 1
    ):
        return False, 0.0
    eps_post = _norm_eps(ln_post)
    if eps_post is None or eps_post != eps_dual:
        return False, 0.0
    return True, eps_dual


def _can_use_post_ffn_residual_scale_add(layer: nn.Module, residual_mid: torch.Tensor) -> tuple[bool, float]:
    """Whether layer can consume split ``(moe_local, moe_peer)`` directly via ``gemma4_post_ffn_residual_scale_add``."""
    if residual_mid.shape[-1] != 2816:
        return False, 0.0
    ok_post, eps_post = _can_use_post_ffn_residual_scale(layer, residual_mid, residual_mid, residual_mid)
    if not ok_post:
        return False, 0.0
    cuda_ext = get_gemma4_cuda_ext()
    if cuda_ext is None or not hasattr(cuda_ext, "post_ffn_res_scale_add_exact"):
        return False, 0.0
    return True, eps_post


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
            use_fused_pa_pre, norm_eps = _can_use_post_attn_parallel_pre_ffn(self, attn_out, residual)
            if use_fused_pa_pre:
                bs_shape = residual.shape
                residual_mid, h_mlp_flat, h_moe_flat, h_router_in = gemma4_post_attn_parallel_pre_ffn(
                    attn_out,
                    residual,
                    self.post_attention_layernorm.weight,
                    self.pre_feedforward_layernorm.weight,
                    self.pre_feedforward_layernorm_2.weight,
                    self.router.scale,
                    norm_eps,
                    self.router.scalar_root_size,
                )
                use_parallel_norms = True
            else:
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
            moe_peer = None
            use_split_post, post_eps_split = _can_use_post_ffn_residual_scale_add(self, residual_mid)
            if use_parallel_norms:
                expert_scores = self.router.proj(h_router_in)
                if env_flag("HALO_GEMMA4_FUSED_ROUTER", True) and can_use_fused_gemma4_router(
                    expert_scores, self.router.per_expert_scale, self.router.config.top_k_experts
                ):
                    top_k_weights, top_k_index = gemma4_router_topk_scale(
                        expert_scores, self.router.per_expert_scale, self.router.config.top_k_experts
                    )
                else:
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
                dualpipe_out = run_dualpipe(
                    self, h_mlp_flat, h_moe_flat, top_k_weights, top_k_index, split_combine=use_split_post
                )
                if dualpipe_out is not None:
                    mlp_out = dualpipe_out[0].reshape(bs_shape)
                    moe_out = dualpipe_out[1].reshape(bs_shape)
                    moe_peer = dualpipe_out[2].reshape(bs_shape) if len(dualpipe_out) == 3 else None
                else:
                    mlp_out = self.mlp(h_mlp_flat.reshape(bs_shape))
                    moe_out = self.experts(h_moe_flat, top_k_index, top_k_weights).reshape(bs_shape)
            else:
                h_mlp = self.pre_feedforward_layernorm(residual_mid)
                _, top_k_weights, top_k_index = self.router(residual_flat)
                h_moe_flat = self.pre_feedforward_layernorm_2(residual_flat)
                dualpipe_out = run_dualpipe(
                    self,
                    h_mlp.reshape(-1, hidden_dim),
                    h_moe_flat,
                    top_k_weights,
                    top_k_index,
                    split_combine=use_split_post,
                )
                if dualpipe_out is not None:
                    mlp_out = dualpipe_out[0].reshape(bs_shape)
                    moe_out = dualpipe_out[1].reshape(bs_shape)
                    moe_peer = dualpipe_out[2].reshape(bs_shape) if len(dualpipe_out) == 3 else None
                else:
                    mlp_out = self.mlp(h_mlp)
                    moe_out = self.experts(h_moe_flat, top_k_index, top_k_weights).reshape(bs_shape)

            if moe_peer is not None:
                return gemma4_post_ffn_residual_scale_add(
                    mlp_out,
                    moe_out,
                    moe_peer,
                    residual_mid,
                    self.post_feedforward_layernorm_1.weight,
                    self.post_feedforward_layernorm_2.weight,
                    self.post_feedforward_layernorm.weight,
                    self.layer_scalar,
                    post_eps_split,
                )
            use_full_post, post_eps = _can_use_post_ffn_residual_scale(self, mlp_out, moe_out, residual_mid)
            if use_full_post:
                return gemma4_post_ffn_residual_scale(
                    mlp_out,
                    moe_out,
                    residual_mid,
                    self.post_feedforward_layernorm_1.weight,
                    self.post_feedforward_layernorm_2.weight,
                    self.post_feedforward_layernorm.weight,
                    self.layer_scalar,
                    post_eps,
                )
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


def _patch_gemma4_attention() -> bool:
    """Fuse Q/K/V RMSNorm + bit-exact SM90 PTX RoPE + layout transform inside ``Gemma4TextAttention.forward``."""
    attn_cls = getattr(modeling_gemma4, "Gemma4TextAttention", None)
    if attn_cls is None:
        return False
    if getattr(attn_cls.forward, _PATCHED_ATTN_ATTR, False):
        return True
    orig_forward = attn_cls.forward
    all_attn_fns = modeling_gemma4.ALL_ATTENTION_FUNCTIONS
    eager_attn_fn = modeling_gemma4.eager_attention_forward

    @functools.wraps(orig_forward)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: torch.Tensor,
        attention_mask: torch.Tensor | None,
        shared_kv_states,
        cache=None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if (
            env_flag("HALO_FUSED_QKV_NORM_ROPE", True)
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and cache is None
            and not self.is_kv_shared_layer
            and not (self.store_full_length_kv and getattr(self.config, "num_kv_shared_layers", 0) > 0)
            and not kwargs.get("output_attentions", False)
            and getattr(self.q_norm, "with_scale", True)
            and getattr(self.k_norm, "with_scale", True)
            and not getattr(self.v_norm, "with_scale", True)
            and not (_module_has_hooks(self.q_norm) or _module_has_hooks(self.k_norm) or _module_has_hooks(self.v_norm))
        ):
            eps_q, eps_k, eps_v = _norm_eps(self.q_norm), _norm_eps(self.k_norm), _norm_eps(self.v_norm)
            if eps_q is not None and eps_q == eps_k == eps_v:
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, self.head_dim)
                cos, sin = position_embeddings
                use_quack_qkv = (
                    _is_plain_bf16_linear(self.q_proj)
                    and _is_plain_bf16_linear(self.k_proj)
                    and (self.v_proj is None or _is_plain_bf16_linear(self.v_proj))
                )
                if use_quack_qkv:
                    q_lin, k_lin, v_lin = quack_fused_qkv_linear(
                        hidden_states,
                        self.q_proj.weight,
                        self.k_proj.weight,
                        self.v_proj.weight if self.v_proj is not None else None,
                    )
                    q_raw = q_lin.view(hidden_shape)
                    k_raw = k_lin.view(hidden_shape)
                    v_raw = v_lin.view(hidden_shape) if v_lin is not None else None
                else:
                    q_raw = self.q_proj(hidden_states).view(hidden_shape)
                    k_raw = self.k_proj(hidden_states).view(hidden_shape)
                    v_raw = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else None
                if can_use_fused_qkv_norm_rope(q_raw, k_raw, v_raw, self.q_norm.weight, self.k_norm.weight, cos, sin):
                    use_bshd = bool(self.sliding_window)
                    query_out, key_out, value_out = gemma4_qkv_norm_rope(
                        q_raw,
                        k_raw,
                        v_raw,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        cos,
                        sin,
                        eps_q,
                        out_bshd=use_bshd,
                    )
                    if use_bshd:
                        query_states = query_out.transpose(1, 2)
                        key_states = key_out.transpose(1, 2)
                        value_states = value_out.transpose(1, 2)
                    else:
                        query_states, key_states, value_states = query_out, key_out, value_out
                    if (
                        not use_bshd
                        and self.sliding_window is None
                        and attention_mask is None
                        and getattr(self, "is_causal", False)
                        and kwargs.get("is_causal") in (None, True)
                        and not (self.attention_dropout if self.training else 0.0)
                        and not kwargs.get("output_attentions", False)
                        and all(kwargs.get(name) is None for name in ("s_aux", "softcap", "position_bias"))
                        and self.config._attn_implementation == SDPA_FLEX_SLIDING
                        and can_use_gemma4_d512_sm90(query_states, key_states, value_states, is_causal=True)
                    ):
                        attn_output = gemma4_d512_causal_attention(
                            query_states, key_states, value_states, self.scaling
                        )
                        attn_weights = None
                    else:
                        attention_interface = all_attn_fns.get_interface(
                            self.config._attn_implementation, eager_attn_fn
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
                    if _is_plain_bf16_linear(self.o_proj) and attn_output.dtype == torch.bfloat16:
                        attn_output = quack_dense_linear_autograd(attn_output, self.o_proj.weight)
                    else:
                        attn_output = self.o_proj(attn_output)
                    return attn_output, attn_weights

        return orig_forward(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            shared_kv_states=shared_kv_states,
            cache=cache,
            **kwargs,
        )

    setattr(forward, _PATCHED_ATTN_ATTR, True)
    patch_layer_forward(attn_cls, forward)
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
        if env_flag("HALO_FUSED_QKV_NORM_ROPE", True):
            qkv_specs = []
            for call in attn_calls:
                if call.head_dim in (128, 256, 512) and call.heads > 0 and call.kv_heads > 0:
                    k_eq_v = bool(getattr(cfg, "attention_k_eq_v", False) and not call.window)
                    qkv_specs.append((call.heads, call.kv_heads, call.head_dim, k_eq_v, False))
                    if call.window:
                        qkv_specs.append((call.heads, call.kv_heads, call.head_dim, k_eq_v, True))
            if qkv_specs:
                warm_gemma4_qkv_norm_rope(device=device, dtype=dtype, specs=tuple(sorted(set(qkv_specs))))
        if env_flag("HALO_GEMMA4_FUSED_ROUTER", True):
            num_exp = int(getattr(cfg, "num_experts", 0) or 0)
            top_k = int(getattr(cfg, "top_k_experts", 0) or 0)
            if num_exp > 0 and top_k > 0:
                warm_gemma4_router(num_exp, top_k, device=device, dtype=dtype)
        if env_flag("HALO_SPARSE_TIED_EMBED_GRAD", True):
            warm_tied_embed_grad(hidden_size=hidden_size, device=device, dtype=dtype)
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
        if env_flag("HALO_QUACK_GROUPED_MM", True):
            warm_quack_attention_dense_kernels(device, dtype)
        warm_exact_fwd_fa3_bwd_kernels(model, dtype=dtype, device=device)
        d512_geoms = tuple(
            sorted(
                {
                    (call.heads, call.kv_heads)
                    for call in attn_calls
                    if call.head_dim == D512_HEAD_DIM and call.v_head_dim == D512_HEAD_DIM and call.softcap is None
                }
            )
        )
        if d512_geoms:
            warm_gemma4_d512_sm90_kernels(device=device, dtype=dtype, head_configs=d512_geoms)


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

        position_ids_was_none = position_ids is None
        ref_tensor = input_ids if input_ids is not None else inputs_embeds
        if isinstance(attention_mask, dict):
            causal_mask_mapping = attention_mask
        else:
            # Evaluate static unpadded mask eligibility ahead of embed_tokens so any small D2H check
            # never stalls behind FSDP2 root AllGather + unpack on the default stream.
            causal_mask_mapping = get_static_causal_masks(
                self, ref_tensor, attention_mask, position_ids_was_none, cache
            )

        if input_ids is not None:
            inputs_embeds = self.embed_tokens(input_ids)

        if causal_mask_mapping is None:
            if position_ids is None:
                position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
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
        runner = get_gemma4_cudagraph_runner(self)
        cached_pos_fn = getattr(runner, "cached_position_embeddings", None)
        cached_pos_emb = (
            cached_pos_fn(
                hidden_states.shape[0],
                hidden_states.shape[1],
                hidden_states.dtype,
                causal_mask_mapping.get("sliding_attention"),
                self.config.num_hidden_layers,
            )
            if (
                cached_pos_fn is not None
                and position_ids_was_none
                and cache is None
                and per_layer_inputs is None
                and not _module_has_hooks(self.rotary_emb)
            )
            else None
        )
        if cached_pos_emb is not None and all(lt in cached_pos_emb for lt in self.unique_layer_types):
            position_embeddings = cached_pos_emb
        else:
            if position_ids is None:
                position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
            position_embeddings = {
                layer_type: self.rotary_emb(hidden_states, position_ids, layer_type)
                for layer_type in self.unique_layer_types
            }
        shared_kv_states = kwargs.pop("shared_kv_states", None)
        if not isinstance(shared_kv_states, kv_sharing_dict):
            shared_kv_states = kv_sharing_dict(shared_kv_states)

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
            if position_ids is None:
                position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
            n_eager_layers = self.config.num_hidden_layers
            root_unshard_trigger_idx = max(0, n_eager_layers - 6)
            for i, decoder_layer in enumerate(self.layers[:n_eager_layers]):
                if i == root_unshard_trigger_idx:
                    trigger_deferred_tied_lm_head_unshard()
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

        position_ids_was_none = position_ids is None
        ref_tensor = input_ids if input_ids is not None else inputs_embeds
        static_masks = get_static_causal_masks(
            self.language_model, ref_tensor, attention_mask, position_ids_was_none, cache
        )
        if static_masks is not None and position_ids_was_none:
            runner = get_gemma4_cudagraph_runner(self.language_model)
            prefetch_fn = getattr(runner, "prefetch_first_unit", None)
            if prefetch_fn is not None:
                prefetch_fn(
                    ref_tensor.shape[0],
                    ref_tensor.shape[1],
                    static_masks.get("sliding_attention"),
                    self.language_model.config.num_hidden_layers,
                )
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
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
    """Install Gemma 4 RoPE, fused QKV-Norm+RoPE, DualPipe decoder layer, static masks, FSDP2 CUDAGraph hooks, and warmup."""
    patch_gemma4_rope()
    _patch_gemma4_scaled_embedding()
    _patch_gemma4_attention()
    _patch_gemma4_decoder_layer()
    _patch_gemma4_text_model()
    _patch_gemma4_composite_model()
    register_kernel_warmup(warm_gemma4_kernels)
