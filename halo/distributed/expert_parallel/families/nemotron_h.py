"""EP layer for Nemotron-H MoE: gateless experts with fused relu2 and shared-expert dispatch overlap."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import env_flag
from halo.kernels.nemotron_h import fast_bf16_to_fp32_linear, fused_relu2, fused_sigmoid_biased_topk
from halo.models.moe.family_specs import NEMOTRON_H


class EPNemotronHMoELayer(EPGroupLimitedMoELayerBase):
    """EP layer for ``NemotronHMoE``. Routing reads the hidden state, while ``fc1_latent_proj`` and
    ``fc2_latent_proj`` stay replicated around the dispatch, so the wire and the experts run at the latent's width. The
    expert-TP sums sit inside that span: the FFN stays linear over its intermediate axis, whose relu2 is elementwise."""

    HF_MODULE_NAMES = ("NemotronHMoE",)
    FAMILY = NEMOTRON_H

    # The router's module never runs here, and the modeling has no aux loss to lose: the bias is the one balancing.
    SEVERS_AUX_LOSS = True
    # Nemotron-H carries a wide shared expert (3712 on Lightning) that overlaps cleanly with DeepEP compute/combine.
    _PREFER_SHARED_OVERLAP = True
    _ACCEPTS_BEFORE_COMBINE = True

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The latent; the router's input width is the hidden state's, which never reaches the wire."""
        return experts.up_proj.shape[2]

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        self.fc1_latent_proj = original_layer.fc1_latent_proj
        self.fc2_latent_proj = original_layer.fc2_latent_proj
        self._has_latent_proj = not (
            isinstance(self.fc1_latent_proj, nn.Identity) and isinstance(self.fc2_latent_proj, nn.Identity)
        )
        self._use_fused_relu2 = type(self.act_fn).__name__ == "ReLUSquaredActivation"

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        start, end = self._local_expert_range(weights_already_sharded)
        up = experts.up_proj.data[start:end]  # [E, M, L]
        down = experts.down_proj.data[start:end]  # [E, L, M]
        if self.expert_tp_size > 1:
            up, down = self._etp_narrow(up, 1), self._etp_narrow(down, 2)
        self.up_proj = nn.Parameter(up.transpose(1, 2).contiguous())
        self.down_proj = nn.Parameter(down.transpose(1, 2).contiguous())

    def _expert_activation(self, tokens: torch.Tensor) -> torch.Tensor:
        """Single-pass Triton relu2 on CUDA; autocast-off eager fallback on CPU or custom activations."""
        if tokens.is_cuda and self._use_fused_relu2:
            return fused_relu2(tokens)
        with torch.amp.autocast("cuda", enabled=False):
            return self.act_fn(tokens)

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        return proj(self._expert_activation(proj(x, "up_proj")), "down_proj")

    def _glu_combine_name(self) -> str:
        return "none (gateless)"

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self._expert_activation(gate_up)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32 from the router's bf16 weight, as ``NemotronHTopkRouter`` computes them."""
        if (
            env_flag("HALO_FAST_ROUTER_TC", False)
            and flat.is_cuda
            and flat.dtype == torch.bfloat16
            and self.gate.weight.dtype == torch.bfloat16
        ):
            return fast_bf16_to_fp32_linear(flat, self.gate.weight)
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(flat.float(), self.gate.weight.float())

    def route_tokens_to_experts(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-launch fused sigmoid + selection-bias + top-k + renorm for plain single-group routing."""
        if (
            router_logits.is_cuda
            and router_logits.ndim == 2
            and self.n_group == 1
            and self._forced_topk_indices is None
            and self.num_experts <= 512
            and self.top_k <= min(16, self.num_experts)
        ):
            target = self._native_balancing_target()
            if target is None and self._native_balancing_attr and not self._native_slot_absence_is_legal():
                return super().route_tokens_to_experts(router_logits)
            native_bias = getattr(*target) if target is not None else None
            transient_bias = self._transient_balancing_bias(router_logits)
            if native_bias is not None and transient_bias is not None:
                bias = native_bias.float() + transient_bias.float()
            else:
                bias = native_bias if native_bias is not None else transient_bias
            return fused_sigmoid_biased_topk(
                router_logits,
                bias,
                self.top_k,
                self.norm_topk_prob,
                self.routed_scaling_factor,
                self._TOPK_WEIGHT_NORM_EPS,
            )
        return super().route_tokens_to_experts(router_logits)

    def _dispatch_compute_combine(
        self,
        flat: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        input_dtype: torch.dtype,
        *,
        _before_combine: Callable[[], None] | None = None,
    ) -> torch.Tensor:
        if not self._has_latent_proj:
            return super()._dispatch_compute_combine(
                flat, experts, weights, input_dtype, _before_combine=_before_combine
            )
        routed = super()._dispatch_compute_combine(
            self.fc1_latent_proj(flat), experts, weights, input_dtype, _before_combine=_before_combine
        )
        return self.fc2_latent_proj(routed)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )
