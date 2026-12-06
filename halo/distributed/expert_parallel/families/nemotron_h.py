"""EP layer for Nemotron-H MoE: gateless experts with fused relu2, shared-expert dispatch overlap, and
rank-synchronized memory-budgeted selective gradient checkpointing."""

from __future__ import annotations

import weakref
from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.nemotron_h import fused_relu2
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
    # Nemotron-H carries a wide shared expert (3712 on Lightning) that overlaps cleanly with DeepEP dispatch.
    _PREFER_SHARED_OVERLAP = True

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

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        if not self._has_latent_proj:
            return super()._dispatch_compute_combine(flat, experts, weights, input_dtype)
        routed = super()._dispatch_compute_combine(self.fc1_latent_proj(flat), experts, weights, input_dtype)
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
    # Cache checkpointed blocks and their kinds once GC is enabled so we avoid walking 1,500+ submodules every step.
    cached_gc: tuple[list[nn.Module], list[str]] | None = getattr(module, "_nemotron_gc_cache", None)
    if cached_gc is None:
        blocks = [m for m in module.modules() if _is_nemotron_block(m)]
        if not blocks:
            return
        gc_blocks = [b for b in blocks if getattr(b, "gradient_checkpointing", False)]
        if not gc_blocks:
            return
        kinds = [_block_kind(b) for b in gc_blocks]
        cached_gc = (gc_blocks, kinds)
        module._nemotron_gc_cache = cached_gc
    else:
        gc_blocks, kinds = cached_gc

    if not (module.training and torch.is_grad_enabled()):
        for b in gc_blocks:
            b.gradient_checkpointing = True
        return

    # Skip if activation offloading is active on any checkpointed block.
    for b in gc_blocks:
        fn = getattr(b, "_gradient_checkpointing_func", None)
        if fn is not None and "offload" in repr(fn).lower():
            return

    tokens = _extract_tokens(args, kwargs)
    param = next((p for p in gc_blocks[0].parameters() if p.is_cuda), None)
    if param is None or tokens <= 0:
        for b in gc_blocks:
            b.gradient_checkpointing = True
        return

    device = param.device
    total_hbm = torch.cuda.get_device_properties(device).total_memory
    alloc_bytes = torch.cuda.memory_allocated(device)

    # Estimate static GPU memory (weights + live or step-1 optimizer states + gradients) using local FSDP2 shard sizes.
    param_bytes: tuple[int, int] | None = getattr(module, "_nemotron_param_bytes", None)
    if param_bytes is None:
        root_ref = getattr(module, "_nemotron_root_ref", None)
        root = root_ref() if callable(root_ref) else None
        param_owner = root if root is not None else module
        weight_bytes = sum(_local_param_bytes(p) for p in param_owner.parameters() if p.is_cuda)
        trainable_bytes = sum(_local_param_bytes(p) for p in param_owner.parameters() if p.is_cuda and p.requires_grad)
        param_bytes = (weight_bytes, trainable_bytes)
        module._nemotron_param_bytes = param_bytes
    weight_bytes, trainable_bytes = param_bytes
    has_grad = any(p.grad is not None for p in gc_blocks[0].parameters())
    if alloc_bytes > weight_bytes + int(1.5 * trainable_bytes):
        static_bytes = alloc_bytes if has_grad else alloc_bytes + trainable_bytes
    else:
        static_bytes = max(alloc_bytes, weight_bytes) + (2 if has_grad else 3) * trainable_bytes
    module._nemotron_last_static_bytes = static_bytes

    # Rank-uniform decision across all EP/DP ranks so every rank checkpoints the exact same layers.
    if dist.is_initialized() and dist.get_world_size() > 1:
        stats = torch.tensor([tokens, static_bytes], device=device, dtype=torch.int64)
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        tokens, static_bytes = int(stats[0].item()), int(stats[1].item())

    unckpt = plan_nemotron_selective_checkpointing(kinds, tokens, static_bytes, total_hbm)
    for idx, b in enumerate(gc_blocks):
        b.gradient_checkpointing = idx not in unckpt


def register_nemotron_selective_checkpointing(model: nn.Module) -> None:
    """Install the rank-synchronized selective-GC pre-hook on a Nemotron-H EP backbone. Idempotent.

    Hooks the layer-bearing backbone rather than the outer CausalLM wrapper so both standard forwards and hidden-state
    trainers that enter the backbone directly (chunked GRPO / distillation) fire the planner."""
    if not any(isinstance(m, EPNemotronHMoELayer) for m in model.modules()):
        return
    target = backbone_with_layers(model) or model
    target._nemotron_root_ref = weakref.ref(model)
    if _selective_gc_pre_hook in target._forward_pre_hooks.values():
        return
    target.register_forward_pre_hook(_selective_gc_pre_hook, with_kwargs=True)
