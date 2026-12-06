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
    fused_shared_lora_2,
    fused_shared_lora_3,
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
_OFFLOAD_STREAMS: dict[torch.device, torch.cuda.Stream] = {}


def _get_offload_stream(device: torch.device) -> torch.cuda.Stream:
    stream = _OFFLOAD_STREAMS.get(device)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _OFFLOAD_STREAMS[device] = stream
    return stream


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
    g_spec = _extract_single_lora(self.gate_proj, x)
    u_spec = _extract_single_lora(self.up_proj, x)
    if g_spec is not None and u_spec is not None and g_spec[4] == u_spec[4]:
        gate, up = fused_shared_lora_2(x, *g_spec[:4], *u_spec[:4], g_spec[4])
    else:
        gate = fused_lora_linear(x, *g_spec) if g_spec is not None else self.gate_proj(x)
        up = fused_lora_linear(x, *u_spec) if u_spec is not None else self.up_proj(x)
    mid = _SILU_COMBINE(gate, up)
    del gate, up
    return _call_linear(self.down_proj, mid)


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

        q_spec = _extract_single_lora(self.q_proj, hidden_states)
        k_spec = _extract_single_lora(self.k_proj, hidden_states)
        v_spec = _extract_single_lora(self.v_proj, hidden_states)
        if (
            q_spec is not None
            and k_spec is not None
            and v_spec is not None
            and q_spec[4] == k_spec[4] == v_spec[4]
        ):
            q_lin, k_lin, v_lin = fused_shared_lora_3(hidden_states, *q_spec[:4], *k_spec[:4], *v_spec[:4], q_spec[4])
            q_raw = q_lin.view(hidden_shape)
            k_raw = k_lin.view(hidden_shape)
            value_states = v_lin.view(hidden_shape).transpose(1, 2)
        else:
            q_raw = (
                fused_lora_linear(hidden_states, *q_spec) if q_spec is not None else self.q_proj(hidden_states)
            ).view(hidden_shape)
            k_raw = (
                fused_lora_linear(hidden_states, *k_spec) if k_spec is not None else self.k_proj(hidden_states)
            ).view(hidden_shape)
            value_states = (
                (fused_lora_linear(hidden_states, *v_spec) if v_spec is not None else self.v_proj(hidden_states))
                .view(hidden_shape)
                .transpose(1, 2)
            )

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


def _decoder_layer_body(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    attention_mask: torch.Tensor | None,
    position_ids: torch.LongTensor | None,
    cache,
    kwargs: dict,
) -> torch.Tensor:
    residual = hidden_states
    if (
        getattr(layer, "_muse_ckpt_attn_only", False)
        and cache is None
        and layer.training
        and torch.is_grad_enabled()
        and hidden_states.requires_grad
    ):

        def _attn_sublayer(h: torch.Tensor) -> torch.Tensor:
            h_norm = layer.input_layernorm(h)
            attn_out, _ = layer.self_attn(
                hidden_states=h_norm,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
            return attn_out

        hidden_states = layer._gradient_checkpointing_func(_attn_sublayer, hidden_states)
    else:
        hidden_states = layer.input_layernorm(hidden_states)
        hidden_states, _ = layer.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
    if _can_fuse_centered_post_norm(
        layer.post_attention_layernorm, hidden_states, residual
    ) and _can_fuse_centered_post_norm(layer.pre_feedforward_layernorm, hidden_states, residual):
        residual, hidden_states = centered_rms_norm_residual_pre_norm(
            hidden_states,
            residual,
            layer.post_attention_layernorm.weight,
            layer.pre_feedforward_layernorm.weight,
            layer.post_attention_layernorm.eps,
            layer.pre_feedforward_layernorm.eps,
        )
    else:
        if _can_fuse_centered_post_norm(layer.post_attention_layernorm, hidden_states, residual):
            hidden_states = centered_rms_norm_residual_add(
                hidden_states, residual, layer.post_attention_layernorm.weight, layer.post_attention_layernorm.eps
            )
        else:
            hidden_states = residual + layer.post_attention_layernorm(hidden_states)
        residual = hidden_states
        hidden_states = layer.pre_feedforward_layernorm(hidden_states)

    hidden_states = layer.mlp(hidden_states)
    if _can_fuse_centered_post_norm(layer.post_feedforward_layernorm, hidden_states, residual):
        hidden_states = centered_rms_norm_residual_add(
            hidden_states, residual, layer.post_feedforward_layernorm.weight, layer.post_feedforward_layernorm.eps
        )
    else:
        hidden_states = residual + layer.post_feedforward_layernorm(hidden_states)
    return hidden_states


class _CpuOffloadCheckpoint(torch.autograd.Function):
    """Bit-exact activation checkpoint holding layer boundary inputs in reusable pinned RAM with async copy-stream
    D2H overlap and 1-layer-ahead backward H2D prefetch."""

    @staticmethod
    def forward(ctx, h_gpu: torch.Tensor, layer: nn.Module, pos_emb, attn_mask, pos_ids, cache, kwargs: dict):
        ctx.layer = layer
        ctx.pos_emb = pos_emb
        ctx.attn_mask = attn_mask
        ctx.pos_ids = pos_ids
        ctx.cache = cache
        ctx.kwargs = kwargs
        device = h_gpu.device
        ctx.device = device
        ctx.autocast_enabled = torch.is_autocast_enabled("cuda")
        ctx.autocast_dtype = torch.get_autocast_dtype("cuda")
        ctx.rng_cpu = torch.get_rng_state()
        ctx.rng_cuda = torch.cuda.get_rng_state(device)
        ctx._prefetched = None

        pool = getattr(layer, "_muse_offload_pool", None)
        buf = pool.pop() if pool else None
        if buf is None or buf.shape != h_gpu.shape or buf.dtype != h_gpu.dtype:
            buf = torch.empty(h_gpu.shape, dtype=h_gpu.dtype, pin_memory=True)

        compute_stream = torch.cuda.current_stream(device)
        copy_stream = _get_offload_stream(device)
        fwd_evt = torch.cuda.Event()
        fwd_evt.record(compute_stream)
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(fwd_evt)
            buf.copy_(h_gpu, non_blocking=True)
            d2h_evt = torch.cuda.Event()
            d2h_evt.record(copy_stream)
        h_gpu.record_stream(copy_stream)

        ctx.h_cpu = buf
        ctx.d2h_evt = d2h_evt

        # Link to the previous offloaded layer's context so backward can prefetch it while this layer recomputes.
        chain = getattr(layer, "_muse_offload_chain", None)
        if chain is not None:
            ctx._prev_offload_ctx = chain[0]
            chain[0] = ctx
        else:
            ctx._prev_offload_ctx = None

        with torch.no_grad():
            return _decoder_layer_body(layer, h_gpu, pos_emb, attn_mask, pos_ids, cache, kwargs)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        device = ctx.device
        compute_stream = torch.cuda.current_stream(device)
        copy_stream = _get_offload_stream(device)

        buf = ctx.h_cpu
        ctx.h_cpu = None
        prefetched = ctx._prefetched
        ctx._prefetched = None
        if prefetched is not None:
            h_gpu, h2d_evt = prefetched
            compute_stream.wait_event(h2d_evt)
        else:
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(ctx.d2h_evt)
                h_gpu = buf.to(device, non_blocking=True)
                h2d_evt = torch.cuda.Event()
                h2d_evt.record(copy_stream)
            h_gpu.record_stream(compute_stream)
            compute_stream.wait_event(h2d_evt)
        h_gpu = h_gpu.detach().requires_grad_(True)

        if buf is not None and getattr(ctx.layer, "_muse_offload_ckpt", False):
            pool = getattr(ctx.layer, "_muse_offload_pool", None)
            if pool is None:
                ctx.layer._muse_offload_pool = [buf]
            else:
                pool.append(buf)
        del buf

        # Prefetch the preceding offloaded layer's input over PCIe while this layer runs recompute + backward.
        prev_ctx = ctx._prev_offload_ctx
        ctx._prev_offload_ctx = None
        if prev_ctx is not None and prev_ctx.h_cpu is not None and prev_ctx._prefetched is None:
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(prev_ctx.d2h_evt)
                prev_h = prev_ctx.h_cpu.to(device, non_blocking=True)
                prev_evt = torch.cuda.Event()
                prev_evt.record(copy_stream)
            prev_h.record_stream(compute_stream)
            prev_ctx._prefetched = (prev_h, prev_evt)

        cur_cpu = torch.get_rng_state()
        cur_cuda = torch.cuda.get_rng_state(device)
        try:
            torch.set_rng_state(ctx.rng_cpu)
            torch.cuda.set_rng_state(ctx.rng_cuda, device)
            with torch.enable_grad(), torch.amp.autocast("cuda", enabled=ctx.autocast_enabled, dtype=ctx.autocast_dtype):
                out = _decoder_layer_body(
                    ctx.layer, h_gpu, ctx.pos_emb, ctx.attn_mask, ctx.pos_ids, ctx.cache, ctx.kwargs
                )
            torch.autograd.backward(out, grad_out)
        finally:
            torch.set_rng_state(cur_cpu)
            torch.cuda.set_rng_state(cur_cuda, device)
        return h_gpu.grad, None, None, None, None, None, None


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

        if (
            getattr(self, "_muse_offload_ckpt", False)
            and cache is None
            and self.training
            and torch.is_grad_enabled()
            and hidden_states.requires_grad
        ):
            return _CpuOffloadCheckpoint.apply(
                hidden_states, self, position_embeddings, attention_mask, position_ids, cache, kwargs
            )
        return _decoder_layer_body(
            self, hidden_states, position_embeddings, attention_mask, position_ids, cache, kwargs
        )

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


def _plan_selective_checkpointing(model: nn.Module, tokens: int, device: torch.device) -> None:
    """Trade VRAM freed by fused softcapped CE for MLP-first / full-layer uncheckpointing on non-sharded CUDA runs,
    keeping strict headroom so large sequences and ``batch=max`` probes stay fully checkpointed."""
    lang = getattr(getattr(model, "model", None), "language_model", None)
    layers = getattr(lang, "layers", None)
    if not layers or not isinstance(layers, nn.ModuleList):
        return
    first = layers[0]
    if getattr(first, "_gradient_checkpointing_func", None) is None or getattr(first, "_is_fsdp_managed_module", False):
        return
    if not _is_plain_tensor(first.input_layernorm.weight):
        return
    orig_gc = getattr(model, "_muse_orig_gc", None)
    if orig_gc is None:
        orig_gc = bool(first.gradient_checkpointing)
        model._muse_orig_gc = orig_gc
    if not orig_gc:
        return

    param_bytes = getattr(model, "_muse_param_bytes", None)
    if param_bytes is None:
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.is_cuda)
        model._muse_param_bytes = param_bytes

    # Reset async-offload prefetch chain at the start of every forward pass so contexts never leak across steps.
    offload_chain: list = [None]
    for layer in layers:
        layer._muse_offload_chain = offload_chain

    step_count = getattr(model, "_muse_gc_steps", 0)
    alloc_bytes = torch.cuda.memory_allocated(device)
    opt_allocated = alloc_bytes > param_bytes + (1 << 30)
    plan_key = (tokens, opt_allocated)
    if step_count >= 3 and getattr(model, "_muse_gc_plan_key", None) == plan_key:
        return
    model._muse_gc_steps = step_count + 1
    model._muse_gc_plan_key = plan_key

    total_bytes = torch.cuda.get_device_properties(device).total_memory
    trainable_bytes = getattr(model, "_muse_trainable_bytes", None)
    if trainable_bytes is None:
        trainable_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.is_cuda and p.requires_grad)
        model._muse_trainable_bytes = trainable_bytes
    # AdamWBF16 holds 2x bf16 moments + 1x bf16 grad = 3x trainable_bytes (plus ~256 MiB workspace).
    opt_reserve = 0 if opt_allocated else max(1 << 30, 3 * trainable_bytes + (256 << 20))
    cfg = model.config.text_config
    h = int(cfg.hidden_size)
    inter = int(cfg.intermediate_size)
    hq_d = int(cfg.num_attention_heads) * int(cfg.head_dim)
    hk_d = int(cfg.num_key_value_heads) * int(cfg.head_dim)
    n_layers = len(layers)

    boundary_bytes = max(1, tokens * h * 2)
    # Shared-input Gate+Up and Q+K+V LoRA share one dropout buffer/mask instead of 2x / 3x:
    # MLP saves ~200 KB/tok (9*h + 7*inter), Attention saves ~115 KB/tok (9*h + 13*hq_d + 6*hk_d).
    mlp_layer_bytes = max(1, int(tokens * (9 * h + 7 * inter) * 1.08))
    attn_layer_bytes = max(1, int(tokens * (9 * h + 13 * hq_d + 6 * hk_d) * 1.08))
    # Peak transient scratch during one full checkpointed layer's backward recompute (+ 1 prefetched boundary).
    transient_bytes = (1 << 30) + mlp_layer_bytes + attn_layer_bytes + boundary_bytes
    safety_floor = 2_400_000_000
    budget = total_bytes - alloc_bytes - opt_reserve - n_layers * boundary_bytes - transient_bytes - safety_floor

    if budget < 0:
        # Full GPU checkpointing would exceed device memory: offload only the earliest boundary inputs to pinned RAM.
        n_offload = min(n_layers, (-budget + boundary_bytes - 1) // boundary_bytes)
        for idx, layer in enumerate(layers):
            offload = idx < n_offload
            layer.gradient_checkpointing = not offload
            layer._muse_ckpt_attn_only = False
            layer._muse_offload_ckpt = offload
            if not offload and hasattr(layer, "_muse_offload_pool"):
                layer._muse_offload_pool.clear()
        return

    n_mlp = min(n_layers, budget // mlp_layer_bytes) if budget >= 2 * mlp_layer_bytes else 0
    rem_budget = max(0, budget - n_mlp * mlp_layer_bytes)
    n_full = min(n_mlp, rem_budget // attn_layer_bytes) if n_mlp == n_layers else 0

    for idx, layer in enumerate(layers):
        from_end = n_layers - 1 - idx
        layer._muse_offload_ckpt = False
        if hasattr(layer, "_muse_offload_pool"):
            layer._muse_offload_pool.clear()
        if from_end < n_full:
            layer.gradient_checkpointing = False
            layer._muse_ckpt_attn_only = False
        elif from_end < n_mlp:
            layer.gradient_checkpointing = False
            layer._muse_ckpt_attn_only = True
        else:
            layer.gradient_checkpointing = True
            layer._muse_ckpt_attn_only = False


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
        if torch.is_grad_enabled():
            tokens = int(labels.numel())
            _plan_selective_checkpointing(self, tokens, self.lm_head.weight.device)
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
