"""EP layer for Nemotron-H MoE: gateless experts with fused relu2 and shared-expert dispatch overlap."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import env_flag
from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute, scale_unpermute_bwd_only
from halo.kernels.moe_route_sort import replay_route_sort, sort_routing_by_expert
from halo.kernels.nemotron_h import (
    fast_bf16_to_fp32_linear,
    fused_relu2,
    fused_sigmoid_biased_topk,
    relu2_bwd_and_gate_grad,
)
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.family_specs import NEMOTRON_H


class _SkipRecomputeRoutedMoEFFN(torch.autograd.Function):
    """During GC recompute, ReplayCombineFunction returns Pass-1 ``slot['combined']`` without reading ``output``; skip
    ``relu2_fwd``, ``down_proj`` forward grouped GEMM, and ``MoEWeightedUnpermute.forward`` while computing exact grads."""

    @staticmethod
    def forward(
        ctx,
        sorted_tokens: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        sorted_weights_bf16: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        offs: torch.Tensor,
        n_recv: int,
    ) -> torch.Tensor:
        offs_i32 = offs if offs.dtype == torch.int32 else offs.to(torch.int32)
        if sorted_tokens.shape[0] == 0:
            ctx.empty = True
            ctx.save_for_backward(sorted_tokens, up_proj, down_proj, sorted_weights_bf16)
            return sorted_tokens.new_empty((n_recv, down_proj.shape[2]))
        ctx.empty = False
        z_up = F.grouped_mm(sorted_tokens, up_proj, offs=offs_i32)
        ctx.save_for_backward(sorted_tokens, up_proj, down_proj, z_up, sorted_weights_bf16, sorted_token_idx, offs_i32)
        return sorted_tokens.new_empty((n_recv, down_proj.shape[2]))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.empty:
            sorted_tokens, up_proj, down_proj, sorted_weights_bf16 = ctx.saved_tensors
            return (
                torch.zeros_like(sorted_tokens) if ctx.needs_input_grad[0] else None,
                torch.zeros_like(up_proj) if ctx.needs_input_grad[1] else None,
                torch.zeros_like(down_proj) if ctx.needs_input_grad[2] else None,
                torch.zeros_like(sorted_weights_bf16) if ctx.needs_input_grad[3] else None,
                None,
                None,
                None,
            )
        sorted_tokens, up_proj, down_proj, z_up, sorted_weights_bf16, sorted_token_idx, offs_i32 = ctx.saved_tensors
        grad_expert = scale_unpermute_bwd_only(grad_out, sorted_weights_bf16, sorted_token_idx)
        d_act, _ = grouped_mm_grads(
            z_up,
            down_proj,
            grad_expert,
            offs_i32,
            True,
            False,
        )
        dz_up, grad_weights = relu2_bwd_and_gate_grad(
            d_act,
            z_up,
            sorted_weights_bf16 if ctx.needs_input_grad[3] else None,
        )
        d_down = None
        if ctx.needs_input_grad[2]:
            with torch.no_grad():
                act_out = fused_relu2(z_up.detach(), inplace=True)
            _, d_down = grouped_mm_grads(
                act_out,
                down_proj,
                grad_expert,
                offs_i32,
                False,
                True,
            )
        d_sorted_tokens, d_up = grouped_mm_grads(
            sorted_tokens,
            up_proj,
            dz_up,
            offs_i32,
            bool(ctx.needs_input_grad[0]),
            bool(ctx.needs_input_grad[1]),
        )
        dw_out = grad_weights.to(sorted_weights_bf16.dtype) if (grad_weights is not None and ctx.needs_input_grad[3]) else None
        return d_sorted_tokens, d_up, d_down, dw_out, None, None, None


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
    _RECOMPUTE_OUTPUT_UNUSED = True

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
            return fused_relu2(tokens, inplace=True)
        with torch.amp.autocast("cuda", enabled=False):
            return self.act_fn(tokens)

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        return proj(self._expert_activation(proj(x, "up_proj")), "down_proj")

    def _glu_combine_name(self) -> str:
        return "none (gateless)"

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self._expert_activation(gate_up)

    def _warm_expert_gemm(self, device: torch.device, dtype: torch.dtype, hidden: int) -> None:
        super()._warm_expert_gemm(device, dtype, hidden)
        if device.type == "cuda" and dtype == torch.bfloat16 and self._use_fused_relu2 and not self._expert_lora_attrs:
            inter = self._expert_intermediate_width()
            z_d = torch.zeros((16, inter), device=device, dtype=dtype)
            w_d = torch.ones((16,), device=device, dtype=dtype)
            relu2_bwd_and_gate_grad(z_d, z_d, w_d)
            scale_unpermute_bwd_only(
                torch.zeros((16, hidden), device=device, dtype=dtype),
                w_d,
                torch.zeros((16,), device=device, dtype=torch.long),
            )

    def _compute_experts_grouped(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        scope = active_recompute_scope()
        if (
            scope is not None
            and scope.grad_enabled
            and self.ep_size > 1
            and tokens.is_cuda
            and output_dtype == torch.bfloat16
            and self._use_fused_relu2
            and not (self._expert_adapters_enabled and self._expert_lora_attrs)
            and self._lowp is None
            and self.up_proj.dtype == torch.bfloat16
            and self.down_proj.dtype == torch.bfloat16
            and env_flag("HALO_GC_SKIP_DEAD_TERMINAL", True)
        ):
            r_slot = scope.slot(self, "route_sort")
            padded_hidden = self._wire_padded_hidden()
            stash_cb = self.dispatcher.stash_zero_padded if padded_hidden else None
            if not scope.is_recompute:
                counts = self._require_recv_counts(recv_counts)
                sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
                    experts, weights, self.experts_per_rank, counts
                )
                dest = getattr(inv_map, "_halo_sort_dest", None)
                if dest is not None:
                    r_slot.update(
                        sorted_token_idx=sorted_token_idx,
                        sorted_weights=sorted_weights.detach(),
                        offs=offs,
                        inv_map=inv_map,
                        dest=dest,
                    )
                sorted_tokens = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map, padded_hidden, stash_cb)
                with torch.amp.autocast("cuda", dtype=output_dtype):
                    expert_out = self._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, output_dtype)
                return MoEWeightedUnpermute.apply(
                    expert_out.to(output_dtype).contiguous(),
                    sorted_weights.to(output_dtype),
                    sorted_token_idx,
                    inv_map,
                    padded_hidden,
                    stash_cb,
                )
            if "dest" in r_slot:
                sorted_token_idx = r_slot["sorted_token_idx"]
                offs = r_slot["offs"]
                inv_map = r_slot["inv_map"]
                sorted_weights = replay_route_sort(weights, r_slot["sorted_weights"], r_slot["dest"])
                sorted_tokens = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map, padded_hidden, stash_cb)
                return _SkipRecomputeRoutedMoEFFN.apply(
                    sorted_tokens,
                    self.up_proj,
                    self.down_proj,
                    sorted_weights.to(output_dtype),
                    sorted_token_idx,
                    offs,
                    tokens.shape[0],
                )
        return super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32 from the router's bf16 weight, as ``NemotronHTopkRouter`` computes them."""
        if (
            env_flag("HALO_FAST_ROUTER_TC", True)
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
        _before_dispatch: Callable[[], None] | None = None,
        _before_combine: Callable[[], None] | None = None,
    ) -> torch.Tensor:
        if not self._has_latent_proj:
            return super()._dispatch_compute_combine(
                flat,
                experts,
                weights,
                input_dtype,
                _before_dispatch=_before_dispatch,
                _before_combine=_before_combine,
            )
        routed = super()._dispatch_compute_combine(
            self.fc1_latent_proj(flat),
            experts,
            weights,
            input_dtype,
            _before_dispatch=_before_dispatch,
            _before_combine=_before_combine,
        )
        return self.fc2_latent_proj(routed)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )
