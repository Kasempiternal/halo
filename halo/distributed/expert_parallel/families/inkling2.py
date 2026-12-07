"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_glu import GluCombine
from halo.kernels.inkling2 import fused_linear_sigmoid_biased_topk, fused_sigmoid_biased_topk
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP


class EPInkling2MoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), self.gate.weight.float())

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """Latch the packed Triton ``softcapped_silu`` combine matching ``Inkling2SoftcappedSwiGLU(gate, up)``."""
        self.act_fn = experts.act_fn
        gate_cap = getattr(getattr(experts.act_fn, "gate_softcap", None), "softcap", None)
        up_cap = getattr(getattr(experts.act_fn, "up_softcap", None), "softcap", None)
        if isinstance(gate_cap, (int, float)) and isinstance(up_cap, (int, float)) and gate_cap > 0 and up_cap > 0:
            self._fused_glu_mul = GluCombine.softcapped_silu(float(gate_cap), float(up_cap))
        else:
            self._fused_glu_mul = experts.act_fn.forward

    def _route_hidden_states(self, flat: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        """Use fused tf32x3 fwd + exact IEEE sparse top-k bwd when the router weight is frozen and plain CUDA."""
        w = getattr(self.gate, "weight", None)
        if (
            flat.is_cuda
            and w is not None
            and w.is_cuda
            and not w.requires_grad
            and getattr(self.gate, "bias", None) is None
            and not hasattr(self.gate, "lora_A")
            and type(flat.data) is torch.Tensor
            and type(w.data) is torch.Tensor
            and w.dtype in (torch.float32, torch.bfloat16)
            and self.n_group == 1
            and self.norm_topk_prob
            and self._forced_topk_indices is None
            and w.shape[0] <= 256
            and self.top_k <= 16
            and self._transient_balancing_bias(flat) is None
        ):
            target = self._native_balancing_target()
            if target is not None or not self._native_balancing_attr or self._native_slot_absence_is_legal():
                bias = getattr(*target) if target is not None else None
                if bias is None or (bias.is_cuda and type(bias.data) is torch.Tensor):
                    return fused_linear_sigmoid_biased_topk(
                        flat, w, bias, self.top_k, self.routed_scaling_factor, self._TOPK_WEIGHT_NORM_EPS
                    )
        return super()._route_hidden_states(flat, **kwargs)

    def route_tokens_to_experts(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-kernel register sigmoid + selection-only bias + top-k + unbiased renorm on CUDA (E <= 256)."""
        if (
            router_logits.is_cuda
            and self.n_group == 1
            and self.norm_topk_prob
            and self._forced_topk_indices is None
            and router_logits.shape[-1] <= 256
            and self.top_k <= 16
            and self._transient_balancing_bias(router_logits) is None
        ):
            target = self._native_balancing_target()
            if target is not None or not self._native_balancing_attr or self._native_slot_absence_is_legal():
                bias = getattr(*target) if target is not None else None
                return fused_sigmoid_biased_topk(
                    router_logits, bias, self.top_k, self.routed_scaling_factor, self._TOPK_WEIGHT_NORM_EPS
                )
        return super().route_tokens_to_experts(router_logits)


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP
