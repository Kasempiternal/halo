"""EP layer for Gemma-4 routed experts (the router is in the parent decoder layer)."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
from transformers.models.gemma4 import modeling_gemma4

from halo.distributed.expert_parallel.families.gemma4_cudagraph import register_gemma4_cudagraph_runner
from halo.distributed.expert_parallel.families.gemma4_dualpipe import (
    Gemma4DualPipeFFNFunction,
    can_use_gemma4_dualpipe,
    dualpipe_split_combine_context,
    warm_gemma4_dualpipe_kernels,
)
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.env import env_flag
from halo.kernels.moe_permute import atomic_free_index_1d
from halo.kernels.moe_quack_grouped import warm_quack_grouped_mm_kernels
from halo.models.families.gemma4 import apply_gemma4_patches
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import text_config
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.moe.family_specs import GEMMA4

_PATCHED_ROUTER_ATTR = "_halo_atomic_free_scale_gather"


def _has_hooks(*modules: nn.Module | None) -> bool:
    return any(mod is not None and (mod._forward_hooks or mod._forward_pre_hooks) for mod in modules)


def patch_gemma4_router_scale_gather() -> bool:
    """Replace ``self.per_expert_scale[top_k_index]`` in ``Gemma4TextRouter.forward`` with atomic-free gather.
    Idempotent; eliminates ``index_add_`` atomic serialization on the 128-element scale vector."""
    if not env_flag("HALO_GEMMA4_ATOMIC_FREE_ROUTER", True):
        return False
    router_cls = getattr(modeling_gemma4, "Gemma4TextRouter", None)
    if router_cls is None:
        return False
    if getattr(router_cls.forward, _PATCHED_ROUTER_ATTR, False):
        return True
    orig_forward = router_cls.forward

    @functools.wraps(orig_forward)
    def forward(self, hidden_states: torch.Tensor):
        hidden_states = self.norm(hidden_states)
        hidden_states = hidden_states * self.scale * self.scalar_root_size

        expert_scores = self.proj(hidden_states)
        router_probabilities = nn.functional.softmax(expert_scores, dim=-1, dtype=torch.float32)

        top_k_weights, top_k_index = torch.topk(
            router_probabilities,
            k=self.config.top_k_experts,
            dim=-1,
        )
        top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)
        top_k_weights = top_k_weights * atomic_free_index_1d(self.per_expert_scale, top_k_index)
        return router_probabilities, top_k_weights, top_k_index

    setattr(forward, _PATCHED_ROUTER_ATTR, True)
    patch_layer_forward(router_cls, forward)
    return True


def warm_gemma4_ep_kernels(model: nn.Module) -> None:
    """Rank-local load-time warmup for Gemma 4 DualPipe MLP backward and SM90 CuTe DSL grouped GEMMs."""
    layer_cls = getattr(modeling_gemma4, "Gemma4TextDecoderLayer", None)
    if layer_cls is None:
        return
    sample_layer = next((m for m in model.modules() if isinstance(m, layer_cls)), None)
    if sample_layer is None:
        return
    param = next((p for p in sample_layer.parameters() if p.is_cuda), None)
    if param is None:
        return
    dtype = param.dtype if param.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    cfg = text_config(getattr(model, "config", sample_layer.config))
    if env_flag("HALO_GEMMA4_DUALPIPE", True):
        intermediate_size = getattr(cfg, "intermediate_size", sample_layer.mlp.intermediate_size)
        warm_gemma4_dualpipe_kernels(intermediate_size, param.device, dtype)
    experts = getattr(sample_layer, "experts", None)
    down_proj = getattr(experts, "down_proj", None)
    if isinstance(down_proj, torch.Tensor) and down_proj.ndim == 3:
        num_experts, width, hidden = down_proj.shape
        warm_quack_grouped_mm_kernels(num_experts, hidden, width, param.device, dtype)


class EPGemma4MoELayer(EPMoELayerBase):
    """EP layer for ``Gemma4TextExperts``. Gemma4 inlines MoE compute in its decoder layer, so only the experts are
    replaced; the sibling router stays FSDP-managed and bf16 (fp32 would reach DeepEP's bf16-only combine)."""

    HF_MODULE_NAMES = ("Gemma4TextExperts",)
    FAMILY = GEMMA4

    # The router is a sibling module in the decoder layer, so only expert grad-sync hooks register.
    _ROUTER_ATTR = None

    @classmethod
    def _find_experts_container(cls, layer: nn.Module) -> nn.Module:
        """The wrapped module is itself the expert container."""
        return layer

    def _adopt_routing(self, original_layer: nn.Module) -> None:
        """No-op: the sibling ``Gemma4TextRouter`` passes the routing decision in already made."""
        patch_gemma4_router_scale_gather()
        apply_gemma4_patches()
        register_gemma4_cudagraph_runner()
        register_kernel_warmup(warm_gemma4_ep_kernels)

    def run_dualpipe_ffn(
        self,
        layer: nn.Module,
        h_mlp_flat: torch.Tensor,
        h_moe_flat: torch.Tensor,
        top_k_weights: torch.Tensor,
        top_k_index: torch.Tensor,
        *,
        split_combine: bool = False,
    ) -> tuple[torch.Tensor, ...] | None:
        """Run 4-collective DualPipe overlap for Dense MLP + EP=2 MoE when eligible; else return ``None``."""
        if not can_use_gemma4_dualpipe(layer, h_mlp_flat, h_moe_flat):
            return None
        if _has_hooks(layer.mlp, layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj, self):
            return None
        hidden_dim = h_moe_flat.shape[-1]
        self._warm_expert_kernels(h_moe_flat.device, h_moe_flat.dtype, hidden_dim, top_k_index.shape[1])
        self._record_expert_load(top_k_index)
        h_moe_flat = self._rank_uniform_dispatch_input(h_moe_flat, top_k_weights)
        divisor = max(1, getattr(self, "_expert_grad_prescaled_divisor", 1))
        if (
            divisor > 1
            and torch.is_grad_enabled()
            and (self.gate_up_proj.requires_grad or self.down_proj.requires_grad)
        ):
            self._prescaled_step_used = True
            inv_grad_divisor = 1.0 / divisor
        else:
            inv_grad_divisor = 1.0
        with dualpipe_split_combine_context(split_combine):
            return Gemma4DualPipeFFNFunction.apply(
                h_mlp_flat,
                h_moe_flat,
                top_k_weights,
                layer.mlp.gate_proj.weight,
                layer.mlp.up_proj.weight,
                layer.mlp.down_proj.weight,
                self.gate_up_proj,
                self.down_proj,
                top_k_index,
                self.dispatcher.backend,
                self.experts_per_rank,
                self._fused_glu_mul,
                inv_grad_divisor,
            )

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Match ``Gemma4TextExperts.forward``: tokens are already flat ``[B*S, H]``."""
        return self._dispatch_compute_combine(
            hidden_states, top_k_index.long(), top_k_weights.float(), hidden_states.dtype
        )
