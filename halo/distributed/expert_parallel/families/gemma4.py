"""EP layer for Gemma-4 routed experts (the router is in the parent decoder layer)."""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers.models.gemma4 import modeling_gemma4

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.env import env_flag
from halo.kernels.gemma4_rope import patch_gemma4_rope
from halo.kernels.moe_permute import atomic_free_index_1d
from halo.models.moe.family_specs import GEMMA4

_PATCHED_ROUTER_ATTR = "_halo_atomic_free_scale_gather"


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
    router_cls.forward = forward
    return True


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
        patch_gemma4_rope()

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
