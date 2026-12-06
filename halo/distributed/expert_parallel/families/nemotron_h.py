"""EP layer for Nemotron-H MoE: gateless experts with fused relu2, shared-expert dispatch overlap, and
rank-synchronized memory-budgeted selective gradient checkpointing."""

from __future__ import annotations

import weakref
from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope, ep_dispatch_capacity
from halo.distributed.expert_parallel.deepep.settings import EP_CAPACITY_DEDUP
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.nemotron_h import fused_relu2, fused_sigmoid_biased_topk
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.moe.family_specs import NEMOTRON_H

# Calibrated per-token marginal saved activation bytes per Nemotron-H block kind (includes ~20% EP imbalance cushion).
_MOE_BYTES_PER_TOKEN = 105_000
_ATTN_BYTES_PER_TOKEN = 26_000
_MAMBA_BYTES_PER_TOKEN = 68_000
_TRANSIENT_BYTES_PER_TOKEN = 530_000
_TRANSIENT_BASE_BYTES = 3 << 30
_HBM_BUDGET_FRACTION = 0.84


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


def plan_nemotron_selective_checkpointing(
    block_kinds: list[str],
    tokens: int,
    static_bytes: int,
    total_hbm_bytes: int,
) -> frozenset[int]:
    """Return block indices to keep UNCHECKPOINTED under a conservative HBM budget.

    Prioritizes MoE blocks first (largest recompute savings after Triton Mamba-2 SSD), then Attention (tiny activation
    footprint), then Mamba-2, preferring later layers within each group so backward frees saved tensors earliest.
    """
    if tokens <= 0 or total_hbm_bytes <= 0:
        return frozenset()
    ceiling = int(_HBM_BUDGET_FRACTION * total_hbm_bytes)
    transient = _TRANSIENT_BASE_BYTES + tokens * _TRANSIENT_BYTES_PER_TOKEN
    headroom = ceiling - static_bytes - transient
    if headroom <= 0:
        return frozenset()

    costs = {
        "moe": tokens * _MOE_BYTES_PER_TOKEN,
        "attention": tokens * _ATTN_BYTES_PER_TOKEN,
        "mamba": tokens * _MAMBA_BYTES_PER_TOKEN,
    }
    uncheckpointed: set[int] = set()
    used = 0
    for kind in ("moe", "attention", "mamba"):
        cost = costs[kind]
        for idx in range(len(block_kinds) - 1, -1, -1):
            if block_kinds[idx] != kind:
                continue
            if used + cost <= headroom:
                uncheckpointed.add(idx)
                used += cost
    return frozenset(uncheckpointed)


def _block_kind(block: nn.Module) -> str:
    mixer = getattr(block, "mixer", None)
    if isinstance(mixer, EPMoELayerBase):
        return "moe"
    btype = getattr(block, "block_type", "")
    if btype in ("full_attention", "attention"):
        return "attention"
    if btype in ("linear_attention", "mamba"):
        return "mamba"
    return "other"


def _extract_tokens(args: tuple, kwargs: dict) -> int:
    for key in ("input_ids", "inputs_embeds"):
        t = kwargs.get(key)
        if isinstance(t, torch.Tensor) and t.ndim >= 2:
            return int(t.shape[0] * t.shape[1])
    if args and isinstance(args[0], torch.Tensor) and args[0].ndim >= 2:
        return int(args[0].shape[0] * args[0].shape[1])
    return 0


def _is_nemotron_block(module: nn.Module) -> bool:
    """Match both plain ``NemotronHBlock`` and FSDP2-wrapped ``FSDPNemotronHBlock`` subclasses."""
    return any(cls.__name__ == "NemotronHBlock" for cls in type(module).__mro__)


def _local_param_bytes(param: nn.Parameter) -> int:
    """Local GPU shard bytes for both plain tensors and FSDP2 ``DTensor`` parameters."""
    local = getattr(param, "_local_tensor", param)
    return local.numel() * local.element_size()


def _selective_gc_pre_hook(module: nn.Module, args: tuple, kwargs: dict) -> None:
    if in_backward_pass():
        return
    # Respect model.gradient_checkpointing_disable() even when all blocks were previously left uncheckpointed.
    if getattr(module, "gradient_checkpointing", True) is False:
        cached_prev = getattr(module, "_nemotron_gc_cache", None)
        if cached_prev is not None:
            for b in cached_prev[0]:
                b.gradient_checkpointing = False
            module._nemotron_gc_cache = None
        module._nemotron_last_ckpt_flags = None
        return

    # Cache checkpointed blocks, kinds, and uniform MoE top_k once GC is enabled to avoid walking 1,500+ submodules.
    cached_gc: tuple[list[nn.Module], list[str], int] | None = getattr(module, "_nemotron_gc_cache", None)
    if cached_gc is None:
        blocks = [m for m in module.modules() if _is_nemotron_block(m)]
        if not blocks:
            return
        gc_blocks = [b for b in blocks if getattr(b, "gradient_checkpointing", False)]
        if not gc_blocks:
            return
        kinds = [_block_kind(b) for b in gc_blocks]
        top_ks = {
            int(b.mixer.top_k)
            for b in gc_blocks
            if isinstance(getattr(b, "mixer", None), EPMoELayerBase) and hasattr(b.mixer, "top_k")
        }
        moe_top_k = next(iter(top_ks)) if len(top_ks) == 1 else 0
        cached_gc = (gc_blocks, kinds, moe_top_k)
        module._nemotron_gc_cache = cached_gc
        module._nemotron_last_ckpt_flags = None
    else:
        gc_blocks, kinds, moe_top_k = cached_gc
        last_flags: list[bool] | None = getattr(module, "_nemotron_last_ckpt_flags", None)
        if last_flags is not None and any(
            was_on and not getattr(b, "gradient_checkpointing", False)
            for b, was_on in zip(gc_blocks, last_flags, strict=True)
        ):
            module._nemotron_gc_cache = None
            module._nemotron_last_ckpt_flags = None
            return

    if not (module.training and torch.is_grad_enabled()):
        for b in gc_blocks:
            b.gradient_checkpointing = True
        module._nemotron_last_ckpt_flags = [True] * len(gc_blocks)
        return

    # Skip if activation offloading is active on any checkpointed block.
    for b in gc_blocks:
        fn = getattr(b, "_gradient_checkpointing_func", None)
        if fn is not None and "offload" in repr(fn).lower():
            return

    tokens = _extract_tokens(args, kwargs)
    param = next((p for b in gc_blocks for p in b.parameters() if p.is_cuda), None)
    if param is None or tokens <= 0:
        for b in gc_blocks:
            b.gradient_checkpointing = True
        module._nemotron_last_ckpt_flags = [True] * len(gc_blocks)
        return

    device = param.device
    total_hbm = torch.cuda.get_device_properties(device).total_memory
    alloc_bytes = torch.cuda.memory_allocated(device)

    # Estimate static GPU memory (weights + live or step-1 optimizer states + gradients) using local FSDP2 shard sizes.
    param_bytes: tuple[int, int, int] | None = getattr(module, "_nemotron_param_bytes", None)
    if param_bytes is None:
        root_ref = getattr(module, "_nemotron_root_ref", None)
        root = root_ref() if callable(root_ref) else None
        param_owner = root if root is not None else module
        weight_bytes = 0
        trainable_bytes = 0
        fp32_grad_floor = 0
        for p in param_owner.parameters():
            if not p.is_cuda:
                continue
            nbytes = _local_param_bytes(p)
            weight_bytes += nbytes
            if p.requires_grad:
                trainable_bytes += nbytes
                # FSDP2 fp32 reduce-scatter holds an fp32 grad shard for sharded DTensors; fp32 params already count 4B.
                local = getattr(p, "_local_tensor", p)
                fp32_grad_floor += 4 * local.numel() if hasattr(p, "_local_tensor") else nbytes
        param_bytes = (weight_bytes, trainable_bytes, fp32_grad_floor)
        module._nemotron_param_bytes = param_bytes
    weight_bytes, trainable_bytes, grad_floor = param_bytes
    has_grad = any(p.grad is not None for b in gc_blocks for p in b.parameters())
    if alloc_bytes > weight_bytes + int(1.5 * trainable_bytes):
        static_bytes = alloc_bytes if has_grad else alloc_bytes + grad_floor
    else:
        static_bytes = max(alloc_bytes, weight_bytes) + 2 * trainable_bytes + (0 if has_grad else grad_floor)
    module._nemotron_last_static_bytes = static_bytes

    # Rank-uniform decision over this stage's DP scope (avoids cross-stage PP deadlocks); under single-group EP also
    # pre-seed DeepEP's capacity scope to avoid a duplicate blocking MAX all-reduce on the first MoE layer.
    ep_config: EPConfig | None = getattr(module, "_nemotron_ep_config", None)
    group = ep_config.dp_scope_group if ep_config is not None else None
    if dist.is_initialized() and dist.get_world_size(group=group) > 1:
        stats = torch.tensor([tokens, static_bytes], device=device, dtype=torch.int64)
        dist.all_reduce(stats, op=dist.ReduceOp.MAX, group=group)
        tokens, static_bytes = int(stats[0].item()), int(stats[1].item())
        if (
            EP_CAPACITY_DEDUP
            and ep_config is not None
            and ep_config.num_ep_groups == 1
            and ep_config.expert_tp_size == 1
            and ep_config.dispatch_ep_group is not None
            and moe_top_k > 0
        ):
            capacity_scope.store(
                ep_config.dispatch_ep_group,
                id(ep_config.dispatch_ep_group),
                moe_top_k,
                ep_dispatch_capacity(tokens),
            )

    unckpt = plan_nemotron_selective_checkpointing(kinds, tokens, static_bytes, total_hbm)
    flags = [idx not in unckpt for idx in range(len(gc_blocks))]
    for b, flag in zip(gc_blocks, flags, strict=True):
        b.gradient_checkpointing = flag
    module._nemotron_last_ckpt_flags = flags


def register_nemotron_selective_checkpointing(model: nn.Module, *, ep_config: EPConfig | None = None) -> None:
    """Install the rank-synchronized selective-GC pre-hook on a Nemotron-H EP backbone. Idempotent.

    Hooks the layer-bearing backbone rather than the outer CausalLM wrapper so both standard forwards and hidden-state
    trainers that enter the backbone directly (chunked GRPO / distillation) fire the planner."""
    if not any(isinstance(m, EPNemotronHMoELayer) for m in model.modules()):
        return
    target = backbone_with_layers(model) or model
    target._nemotron_root_ref = weakref.ref(model)
    if ep_config is not None:
        target._nemotron_ep_config = ep_config
    if _selective_gc_pre_hook in target._forward_pre_hooks.values():
        return
    target.register_forward_pre_hook(_selective_gc_pre_hook, with_kwargs=True)
