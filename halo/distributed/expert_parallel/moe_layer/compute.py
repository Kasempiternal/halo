"""Expert compute for EP MoE layers: GLU combine, per-expert loop and grouped-GEMM paths, weights, kernel warm-up."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import ACT2FN

from halo.distributed.expert_parallel.config import EPConfig
from halo.kernels.expert_gemm import expert_gemm
from halo.kernels.fused_glu import (
    _SOFTCAPPED_SILU,
    GluCombine,
    _glu_forward,
    fused_glu_enabled,
    glu_backward_adjoint,
    resolve_fused_glu_mul,
)
from halo.kernels.grouped_mm import GROUPED_MM_SMALL_TILE_DIM, grouped_mm_grads
from halo.kernels.lowp.deepgemm import warm_fp8_wgrad
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, frozen_bank_dgrad, frozen_bank_forward
from halo.kernels.lowp.sm90_lowp_grouped_mm import (
    sm90_lowp_grouped_mm_glu_bwd_adjoint,
    sm90_lowp_grouped_mm_glu_fwd,
    supports_sm90_lowp_grouped_mm,
)
from halo.kernels.lowp.spec import LowpSpec
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute, gather_reduce_rows, warm_permute_kernels
from halo.kernels.moe_route_sort import RECEIVE_COUNTS_DISAGREE, sort_routing_by_expert, warm_route_sort_kernels
from halo.models.moe.expert_layout import ExpertLayoutKind
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Tokens the expert-kernel warmup runs. The kernels do not specialize on their row count
# (``do_not_specialize``), so one count compiles the binary every dispatch size runs.
_WARMUP_TOKENS = 16
# Process-level CUDA warmup signatures so homogeneous layers warm Triton/grouped_mm binaries once per shape.
_warmed_cuda_expert_shapes: set[tuple] = set()


class _FusedGluDownWeightedUnpermute(torch.autograd.Function):
    """Fused ``GLU(gate_up) -> frozen down_proj grouped_mm -> weighted unpermute`` using the inner-product adjoint
    identity ``<dOut[r], W2 @ G> == <W2^T @ dOut[r], G>`` so ``expert_out`` (``[M, H]``) is never saved for backward."""

    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        sorted_weights: torch.Tensor,
        down_proj: torch.Tensor | None,
        offs: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        combine: GluCombine,
        output_dtype: torch.dtype,
        bank: FrozenExpertBank | None,
        precomputed_act: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gu2d = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
        width = gu2d.shape[-1] // 2
        offs_i32 = offs.to(torch.int32)
        w_out = sorted_weights.to(output_dtype).contiguous()
        idx_c = sorted_token_idx.contiguous()
        act = precomputed_act if precomputed_act is not None else _glu_forward(gu2d[:, :width], gu2d[:, width:], combine)
        if bank is not None:
            expert_out = frozen_bank_forward(act.to(output_dtype), bank, offs=offs_i32)
        else:
            expert_out = F.grouped_mm(act.to(output_dtype), down_proj, offs=offs_i32)
        del act
        out = gather_reduce_rows(expert_out.to(output_dtype).contiguous(), inv_map, w_out)
        del expert_out
        ctx.save_for_backward(gu2d, w_out, None if bank is not None else down_proj, offs_i32, idx_c)
        ctx.combine = combine
        ctx.bank = bank
        ctx.w_dtype = sorted_weights.dtype
        ctx.output_dtype = output_dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gu2d, w_out, down_proj, offs_i32, idx_c = ctx.saved_tensors
        need_gu = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        if not (need_gu or need_w):
            return None, None, None, None, None, None, None, None, None, None
        n_rows = gu2d.shape[0]
        width = gu2d.shape[-1] // 2
        if n_rows == 0:
            d_gu = torch.empty_like(gu2d) if need_gu else None
            dw = torch.empty((0,), device=gu2d.device, dtype=ctx.w_dtype) if need_w else None
            return d_gu, dw, None, None, None, None, None, None, None, None
        g_out = grad_out.to(ctx.output_dtype)
        if g_out.stride(-1) != 1:
            g_out = g_out.contiguous()
        fused_res = None
        if ctx.bank is not None and ctx.combine.activation == _SOFTCAPPED_SILU:
            fused_res = sm90_lowp_grouped_mm_glu_bwd_adjoint(
                g_out,
                ctx.bank,
                offs=offs_i32,
                gate_up=gu2d,
                weights=w_out,
                write_dgu=need_gu,
                write_dw=need_w,
                gc=float(ctx.combine.alpha),
                uc=float(ctx.combine.limit),
                gather_idx=idx_c,
            )
        if fused_res is not None:
            d_gu, dw = fused_res
        else:
            if ctx.bank is not None:
                u_grad = frozen_bank_dgrad(g_out, ctx.bank, offs=offs_i32, gather_idx=idx_c)
            else:
                d_unweighted = g_out.index_select(0, idx_c)
                u_grad, _ = grouped_mm_grads(None, down_proj, d_unweighted, offs_i32, needs_a=True, needs_b=False)
                del d_unweighted
            d_gu = torch.empty(gu2d.shape, device=gu2d.device, dtype=gu2d.dtype) if need_gu else None
            dw = torch.empty((n_rows,), device=gu2d.device, dtype=torch.float32) if need_w else None
            glu_backward_adjoint(
                gu2d[:, :width],
                gu2d[:, width:],
                u_grad,
                w_out,
                d_gu[:, :width] if need_gu else None,
                d_gu[:, width:] if need_gu else None,
                dw,
                ctx.combine,
            )
        return (
            d_gu,
            dw.to(ctx.w_dtype) if need_w else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _FusedGatherFrozenBankGroupedMM(torch.autograd.Function):
    """Fuses ``tokens[sorted_token_idx]`` gather into SM90 frozen grouped GEMM forward (reading L2-resident
    unpermuted ``tokens`` directly) with atomic-free ``gather_reduce_rows`` backward."""

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        offs: torch.Tensor,
        bank: FrozenExpertBank,
    ) -> torch.Tensor:
        offs_i32 = offs.to(torch.int32)
        out = frozen_bank_forward(tokens, bank, offs=offs_i32, gather_idx=sorted_token_idx)
        ctx.bank = bank
        ctx.save_for_backward(offs_i32, inv_map)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        offs_i32, inv_map = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        grad_sorted = frozen_bank_dgrad(grad_output, ctx.bank, offs=offs_i32)
        return gather_reduce_rows(grad_sorted, inv_map), None, None, None, None


class _FusedGatherFrozenBankGateUpGlu(torch.autograd.Function):
    """Fused SM90 frozen gate_up grouped GEMM + softcapped SiLU GLU forward (``act`` non-differentiable)."""

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        offs: torch.Tensor,
        bank: FrozenExpertBank,
        gc: float,
        uc: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        offs_i32 = offs.to(torch.int32)
        res = sm90_lowp_grouped_mm_glu_fwd(tokens, bank, offs=offs_i32, gc=gc, uc=uc, gather_idx=sorted_token_idx)
        assert res is not None
        gate_up, act = res
        ctx.mark_non_differentiable(act)
        ctx.bank = bank
        ctx.save_for_backward(offs_i32, inv_map)
        return gate_up, act

    @staticmethod
    def backward(ctx, grad_gu: torch.Tensor, _grad_act: torch.Tensor | None):
        offs_i32, inv_map = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None
        grad_sorted = frozen_bank_dgrad(grad_gu, ctx.bank, offs=offs_i32)
        return gather_reduce_rows(grad_sorted, inv_map), None, None, None, None, None, None


class EPExpertComputeMixin:
    """Expert compute, mixed into :class:`EPMoELayerBase`, whose construction builds the state annotated here."""

    ep_config: EPConfig
    ep_size: int
    experts_per_rank: int
    expert_start: int
    expert_end: int
    expert_tp_size: int
    expert_tp_rank: int
    fp32_experts: bool
    act_fn: Callable[[torch.Tensor], torch.Tensor]
    _use_grouped_mm: bool
    _expert_kernels_warmed: bool
    _lowp: LowpSpec | None
    _lowp_weight_cacheable: bool
    _expert_lora_attrs: frozenset[str]
    _expert_adapters_enabled: bool
    expert_lora_scaling: float
    expert_lora_dropout: nn.Module

    # Fused GLU-combine kernel, derived from the resolved activation by ``_resolve_activation``; None = eager.
    _fused_glu_mul: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None

    def set_lowp_compute(self, lowp: LowpSpec, *, weight_cacheable: bool) -> bool:
        """Set this layer's expert-compute precision from ``lowp``; return whether it applies, False on the
        per-expert loop, where the grouped kernels and their fake-quant never run."""
        self._lowp, self._lowp_weight_cacheable = lowp, weight_cacheable
        return self._use_grouped_mm

    def frozen_expert_banks(self) -> tuple[FrozenExpertBank, ...]:
        """The frozen quantized banks this layer computes its experts from: none where its experts are parameters."""
        return ()

    def _resolve_activation(self, source: nn.Module, *, original_layer: nn.Module) -> None:
        """Set ``act_fn`` from ``source``, else by name off ``original_layer`` or its config, and latch the fused combine
        that activation has. Naming none raises, since a default would train another non-linearity."""
        act_fn = getattr(source, "act_fn", None)
        if act_fn is None:
            hidden_act = getattr(original_layer, "hidden_act", None)
            if hidden_act is None:
                hidden_act = getattr(getattr(original_layer, "config", None), "hidden_act", None)
            if hidden_act is None:
                raise AttributeError(
                    f"{type(self).__name__}: neither {type(source).__name__}.act_fn nor a hidden_act on "
                    f"{type(original_layer).__name__} or its config names the expert activation."
                )
            act_fn = ACT2FN[hidden_act]
        self.act_fn = act_fn
        self._fused_glu_mul = resolve_fused_glu_mul(act_fn)

    def _init_fused_glu_params(self, experts: nn.Module, weights_already_sharded: bool = False):
        """Store this rank's fused-GLU experts in matmul convention ``[E, K, N]``: ``gate_up_proj`` + ``down_proj``, or
        gate and up apart under ETP, where sharding fused halves misaligns them, or on a ``SEPARATE_GLU`` family."""
        self._require_fused_experts(experts)
        start, end = self._local_expert_range(weights_already_sharded)
        gate_up = experts.gate_up_proj.data[start:end]  # [E, 2M, H], dim 1 = [gate(M) | up(M)]
        down = experts.down_proj.data[start:end]  # [E, H, M]
        if self.expert_tp_size > 1 or self.FAMILY.expert_layout.kind is ExpertLayoutKind.SEPARATE_GLU:
            self._store_separate_glu_params(*gate_up.chunk(2, dim=1), down)
        else:
            self.gate_up_proj = nn.Parameter(gate_up.transpose(1, 2).contiguous())
            self.down_proj = nn.Parameter(down.transpose(1, 2).contiguous())

    def _local_expert_range(self, weights_already_sharded: bool) -> tuple[int, int]:
        """This rank's ``[start, end)`` in the HF expert container: all of it once the lazy loader sliced it."""
        return (0, self.experts_per_rank) if weights_already_sharded else (self.expert_start, self.expert_end)

    @staticmethod
    def _require_fused_experts(experts: nn.Module) -> nn.Module:
        """Raise rather than register no expert weight and train an empty expert set."""
        missing = [name for name in ("gate_up_proj", "down_proj") if not hasattr(experts, name)]
        if missing:
            raise AttributeError(
                f"Expected fused-GLU experts carrying gate_up_proj and down_proj, but "
                f"{type(experts).__name__} carries no {missing} — the family renamed its expert "
                f"tensors upstream."
            )
        return experts

    def _store_separate_glu_params(self, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> None:
        """Store this rank's ``F.linear``-convention ``gate``/``up`` ``[E, M, H]`` and ``down`` ``[E, H, M]`` as
        matmul-convention ``gate_proj``/``up_proj``/``down_proj``, ETP-sharded."""
        self.gate_proj = nn.Parameter(self._etp_narrow(gate, 1).transpose(1, 2).contiguous())
        self.up_proj = nn.Parameter(self._etp_narrow(up, 1).transpose(1, 2).contiguous())
        self.down_proj = nn.Parameter(self._etp_narrow(down, 2).transpose(1, 2).contiguous())

    def _etp_narrow(self, tensor: torch.Tensor, dim: int) -> torch.Tensor:
        """A view of this ETP rank's contiguous slice of ``tensor`` along the expert-intermediate axis ``dim``."""
        shard = self._etp_shard_size(tensor.shape[dim])
        return tensor.narrow(dim, self.expert_tp_rank * shard, shard)

    def _etp_shard_size(self, intermediate: int) -> int:
        """Per-rank size of an ETP-sharded expert intermediate dim; raises when ``expert_tp_size`` does not
        divide it, which would drop the top units of every expert."""
        if intermediate % self.expert_tp_size != 0:
            raise ValueError(
                f"Expert TP requires the expert intermediate size ({intermediate}) to be divisible by "
                f"expert_tensor_parallel_size ({self.expert_tp_size}); got remainder "
                f"{intermediate % self.expert_tp_size}. Reduce expert_tensor_parallel_size."
            )
        return intermediate // self.expert_tp_size

    def _upcast_experts_to_fp32(self) -> None:
        """Upcast the expert weights and adapters under ``fp32_experts``, keeping each ``requires_grad`` (the
        LoRA-frozen base stays frozen); skipped where FSDP2 manages the experts and casts them to bf16."""
        if not self.fp32_experts:
            return
        if self.ep_config.experts_fsdp_managed:
            logger.warning(
                f"{type(self).__name__}: fp32_experts has NO effect with fsdp_shard_ep1_experts at "
                f"ep_group_size==1 — FSDP2 manages the replicated experts and its bf16 param_dtype "
                f"policy casts them for compute, so the upcast would only mix fp32 experts into a bf16 "
                f"fully_shard group. Skipping; for fp32 master weights set fp32_non_ep_params: true "
                f"AND fsdp_shard_ep1_experts: false (the managed-experts combination is refused at "
                f"config time)."
            )
            return
        for name, param in self.expert_named_params():
            setattr(self, name, nn.Parameter(param.data.float(), requires_grad=param.requires_grad))
        if is_global_main_process():
            logger.info(f"{type(self).__name__}: FP32 experts (compute stays BF16)")

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        """Launch this layer's expert kernels, forward and backward, before its first dispatch: a kernel's first launch
        compiles (Triton) and loads (CUDA lazy loading) it, and inside the span either stalls every peer in DeepEP's
        barrier. The grouped path warms at every ``ep_size``: its GEMM tile and ``index_select`` kernel follow the
        receive, and a rank first needing one later still holds up the expert-TP reduce or FSDP's next collective."""
        grouped, dispatched = self._use_grouped_mm, self.ep_size > 1
        if self._expert_kernels_warmed or not (grouped or dispatched):
            return
        self._expert_kernels_warmed = True
        width = 2 * self._expert_intermediate_width()
        dedup_key = None
        if device.type == "cuda" and type(self)._warm_expert_gemm is EPExpertComputeMixin._warm_expert_gemm:
            frozen_fmts = tuple(sorted((getattr(self, "_frozen_formats", None) or {}).items()))
            trainable_names = tuple(sorted(name for name, p in self.expert_named_params() if p.requires_grad))
            adapter_names = tuple(sorted(getattr(self, "_expert_lora_attrs", ())))
            glu_mul = getattr(self, "_fused_glu_mul", None)
            glu_key = glu_mul if isinstance(glu_mul, GluCombine) else type(glu_mul).__name__
            dedup_key = (
                type(self),
                device,
                dtype,
                hidden,
                width,
                top_k,
                self.experts_per_rank,
                grouped,
                dispatched,
                frozen_fmts,
                trainable_names,
                adapter_names,
                self._expert_adapters_enabled,
                getattr(self, "down_proj_bias", None) is not None,
                getattr(self, "gate_up_proj_bias", None) is not None,
                self._lowp,
                glu_key,
            )
            if dedup_key in _warmed_cuda_expert_shapes:
                return
        # Zeros, not a draw: the recompute restores the RNG to region entry and this latched warmup does not
        # rerun, so a draw would shift expert-LoRA dropout's sample. Grad on and inference mode off, since a
        # first forward under either still has to compile the backward kernels.
        with torch.inference_mode(False):
            # Identity saved-tensor hooks: under a non-reentrant checkpoint the backward below would unpack a
            # packed tensor, run the recompute mid-forward and replay a dispatch the original pass has not made.
            with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
                if grouped:
                    self._warm_expert_gemm(device, dtype, hidden)
                    warm_route_sort_kernels(top_k, self.experts_per_rank, device)
                    warm_permute_kernels(_WARMUP_TOKENS, hidden, top_k, device, dtype)
                    if self._can_use_adjoint_down_unpermute(device, dtype):
                        w_half = width // 2
                        g_z = torch.zeros((_WARMUP_TOKENS, width), device=device, dtype=dtype)
                        u_z = torch.zeros((_WARMUP_TOKENS, w_half), device=device, dtype=dtype)
                        wt_z = torch.zeros((_WARMUP_TOKENS,), device=device, dtype=dtype)
                        dgu_z = torch.empty_like(g_z)
                        dw_z = torch.empty((_WARMUP_TOKENS,), device=device, dtype=torch.float32)
                        glu_backward_adjoint(
                            g_z[:, :w_half], g_z[:, w_half:], u_z, wt_z, dgu_z[:, :w_half], dgu_z[:, w_half:], dw_z, self._fused_glu_mul
                        )
                if dispatched:
                    gate_up = torch.zeros((_WARMUP_TOKENS, width), device=device, dtype=dtype, requires_grad=True)
                    torch.autograd.grad(self._warm_expert_activation(gate_up).sum(), gate_up)
            if dispatched:
                with torch.no_grad():
                    self._warm_expert_activation(torch.zeros((_WARMUP_TOKENS, width), device=device, dtype=dtype))
        if dedup_key is not None:
            _warmed_cuda_expert_shapes.add(dedup_key)

    def _expert_intermediate_width(self) -> int:
        """This rank's expert FFN width ``M``: ``down_proj`` is ``[E, M, H]`` on every layout, ETP included."""
        return self.down_proj.shape[1]

    def _warm_expert_gemm(self, device: torch.device, dtype: torch.dtype, hidden: int) -> None:
        """Run :meth:`_grouped_expert_ffn`, forward and backward, over zero tokens at one row per local expert and at
        one past :data:`GROUPED_MM_SMALL_TILE_DIM`: torch's bf16 grouped GEMM picks its tile by mean rows per group,
        which change with every receive. The backward also covers the expert-bias gather, whose one-hot GEMM cuBLAS
        picks by receive length. The RNG is restored, since expert-LoRA dropout draws; adapters run even if the first
        forward has them off, as training does. Under the native fp8 backward each trainable bank's weight gradient
        also has a kernel for long groups, which these few rows per expert never reach."""
        experts, adapters_enabled = self.experts_per_rank, self._expert_adapters_enabled
        self._expert_adapters_enabled = True
        try:
            trainable = [param for _, param in self.expert_named_params() if param.requires_grad]
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                for rows_per_expert in (1, GROUPED_MM_SMALL_TILE_DIM + 1):
                    rows = experts * rows_per_expert
                    tokens = torch.zeros((rows, hidden), device=device, dtype=dtype, requires_grad=True)
                    offs = torch.arange(1, experts + 1, device=device, dtype=torch.int32) * rows_per_expert
                    expert_ids = torch.arange(rows, device=device) // rows_per_expert
                    with torch.amp.autocast("cuda", dtype=dtype):
                        out = self._grouped_expert_ffn(tokens, offs, expert_ids, dtype)
                    torch.autograd.grad(out.sum(), [tokens, *trainable], allow_unused=True)
            if self._lowp is not None and self._lowp.native and self._lowp.backward_precision == "fp8":
                for _, bank in self._base_expert_named_params():
                    if bank.ndim == 3 and bank.requires_grad:  # [E, K, N]; a bias has no GEMM of its own
                        warm_fp8_wgrad(*bank.shape, dtype, device)
        finally:
            self._expert_adapters_enabled = adapters_enabled

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """The expert activation over a synthetic ``[T, 2M]``, in the operand layout the compute path hands
        it: Triton specializes a launch on its row strides."""
        if self._stores_fused_glu:
            return self._glu_combine_packed(gate_up)
        gate, up = gate_up.chunk(2, dim=-1)
        return self._glu_combine(gate.contiguous(), up.contiguous())

    def _compute_experts(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """Grouped GEMM when enabled and non-empty, else the per-expert loop. ``experts``/``weights`` are
        ``[T, top_k]`` local ids and gate weights; ``recv_counts`` counts per local expert, None at ``ep_size`` 1."""
        if self._use_grouped_mm and tokens.shape[0] > 0:
            return self._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        return self._compute_experts_loop(tokens, experts, weights, output_dtype, recv_counts=recv_counts)

    def _can_use_adjoint_down_unpermute(self, device: torch.device, output_dtype: torch.dtype) -> bool:
        """Whether ``down_proj`` is frozen, unadapted, bias-free, and paired with a packed Triton ``GluCombine``."""
        if (
            device.type != "cuda"
            or not self._stores_fused_glu
            or not fused_glu_enabled()
            or not isinstance(getattr(self, "_fused_glu_mul", None), GluCombine)
            or self._lowp is not None
            or type(self)._glu_ffn is not EPExpertComputeMixin._glu_ffn
            or (self._expert_adapters_enabled and "down_proj" in getattr(self, "_expert_lora_attrs", ()))
            or getattr(self, "down_proj_bias", None) is not None
        ):
            return False
        if getattr(self, "has_frozen_banks", False):
            return "down_proj" in getattr(self, "_frozen_formats", {})
        dp = getattr(self, "down_proj", None)
        return (
            dp is not None
            and not dp.requires_grad
            and type(dp.data) is torch.Tensor
            and dp.dtype == output_dtype
            and dp.device == device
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
        """Sort -> :meth:`_grouped_expert_ffn` under autocast -> weighted unpermute. ``F.grouped_mm`` does not autocast,
        so the FFN casts its weights to ``output_dtype``."""
        is_bank = getattr(self, "has_frozen_banks", False)
        if (
            is_bank
            and not self._expert_adapters_enabled
            and self._can_use_adjoint_down_unpermute(tokens.device, output_dtype)
            and (tokens.requires_grad or weights.requires_grad)
        ):
            counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
            sorted_token_idx, sorted_weights, _sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
                experts, weights, self.experts_per_rank, counts
            )
            tok_c = tokens.to(output_dtype)
            gu_bank = self.build_frozen_bank("gate_up_proj")
            offs_i32 = offs.to(torch.int32)
            with torch.amp.autocast("cuda", dtype=output_dtype):
                pre_act = None
                if supports_sm90_lowp_grouped_mm(tok_c, gu_bank, offs_i32):
                    if (
                        self._fused_glu_mul is not None
                        and self._fused_glu_mul.activation == _SOFTCAPPED_SILU
                        and (gu_bank.out_features % 256) == 0
                        and sorted_token_idx.shape[0] <= 65536
                        and os.environ.get("HALO_SM90_FUSE_GLU_FWD", "0") == "1"
                        and os.environ.get("HALO_SM90_LOWP_SBF16", "1") != "0"
                    ):
                        gate_up, pre_act = _FusedGatherFrozenBankGateUpGlu.apply(
                            tok_c,
                            sorted_token_idx,
                            inv_map,
                            offs_i32,
                            gu_bank,
                            float(self._fused_glu_mul.alpha),
                            float(self._fused_glu_mul.limit),
                        )
                    else:
                        gate_up = _FusedGatherFrozenBankGroupedMM.apply(
                            tok_c, sorted_token_idx, inv_map, offs_i32, gu_bank
                        )
                else:
                    sorted_tokens = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
                    gate_up = self._expert_proj(sorted_tokens, "gate_up_proj", offs, output_dtype)
                return _FusedGluDownWeightedUnpermute.apply(
                    gate_up,
                    sorted_weights,
                    None,
                    offs,
                    sorted_token_idx,
                    inv_map,
                    self._fused_glu_mul,
                    output_dtype,
                    self.build_frozen_bank("down_proj"),
                    pre_act,
                )

        sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map = (
            self._sort_tokens_for_grouped_mm(tokens, experts, weights, recv_counts=recv_counts)
        )

        if self._can_use_adjoint_down_unpermute(tokens.device, output_dtype) and (
            sorted_tokens.requires_grad or sorted_weights.requires_grad
        ):
            with torch.amp.autocast("cuda", dtype=output_dtype):
                gate_up = self._expert_proj(sorted_tokens, "gate_up_proj", offs, output_dtype)
                return _FusedGluDownWeightedUnpermute.apply(
                    gate_up,
                    sorted_weights,
                    None if is_bank else self.down_proj,
                    offs,
                    sorted_token_idx,
                    inv_map,
                    self._fused_glu_mul,
                    output_dtype,
                    self.build_frozen_bank("down_proj") if is_bank else None,
                )

        with torch.amp.autocast("cuda", dtype=output_dtype):
            expert_out = self._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, output_dtype)

        return MoEWeightedUnpermute.apply(
            expert_out.to(output_dtype).contiguous(), sorted_weights.to(output_dtype), sorted_token_idx, inv_map
        )

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """The expert FFN over tokens sorted by expert; ``offs`` are their int32 group ends."""
        return self._glu_ffn(sorted_tokens, lambda x, attr: self._expert_proj(x, attr, offs, output_dtype))

    def _require_recv_counts(self, recv_counts: tuple[int, ...] | None) -> tuple[int, ...]:
        """``recv_counts`` when it holds one count per local expert; at ``ep_size > 1`` it sizes the index reads."""
        if recv_counts is None or len(recv_counts) != self.experts_per_rank:
            raise RuntimeError(
                f"{type(self).__name__}: the expert compute at ep_size={self.ep_size} needs the dispatch's "
                f"per-local-expert receive counts ({self.experts_per_rank} of them), got {recv_counts!r}."
            )
        return recv_counts

    def _sort_tokens_for_grouped_mm(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        *,
        recv_counts: tuple[int, ...] | None,
    ):
        """``(sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map)`` over the valid local
        assignments; DeepEP's -1 padding is dropped (it would misalign the groups). At ``ep_size > 1`` the host-side
        counts size the sort, so it reads nothing back from the device."""
        counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
        sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
            experts, weights, self.experts_per_rank, counts
        )
        # Atomic-free in both directions: the bf16 ``index_add_`` of the default gather backward and the
        # scatter-back is a CAS-loop atomic, ~1.5 ms per call on the gpt-oss-20b ep8 shape.
        sorted_tokens = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
        return sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map

    def _expert_proj(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        """Grouped-GEMM expert projection ``x @ W[weight_attr]``, plus the LoRA delta where it is adapted."""
        out = self._expert_base_proj(x, weight_attr, offs, out_dtype)
        if self._expert_adapters_enabled and weight_attr in self._expert_lora_attrs:
            # Adapters stay bf16 under lowp: block-scaling along rank r is unrepresentable (r < block size).
            lora_a = getattr(self, f"{weight_attr}_lora_A").to(out_dtype)
            lora_b = getattr(self, f"{weight_attr}_lora_B").to(out_dtype)
            hidden = self._grouped_mm(self.expert_lora_dropout(x), lora_a, offs=offs, lowp=False)
            out = out + self.expert_lora_scaling * self._grouped_mm(hidden, lora_b, offs=offs, lowp=False)
        return out

    def _expert_base_proj(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        """``x @ W[weight_attr]`` over the base weight alone; a layer whose base is no parameter overrides it."""
        return self._grouped_mm(x, getattr(self, weight_attr).to(out_dtype), offs=offs)

    def _grouped_mm(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        *,
        offs: torch.Tensor | None = None,
        lowp: bool = True,
    ) -> torch.Tensor:
        """Grouped GEMM at this layer's quantization format; ``lowp=False`` keeps bf16 (the LoRA adapters).
        Expert biases go through ``MoEExpertBiasGather``, never a fused bias."""
        return expert_gemm(
            mat_a,
            mat_b,
            offs=offs,
            lowp=self._lowp if lowp else None,
            weight_cacheable=self._lowp_weight_cacheable,
        )

    def _compute_experts_loop(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """The per-expert loop: :meth:`_expert_forward` per expert, outputs weighted and accumulated."""
        if tokens.shape[0] == 0:
            return torch.zeros((0, tokens.shape[-1]), device=tokens.device, dtype=output_dtype)

        counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
        output = torch.zeros(tokens.shape, device=tokens.device, dtype=output_dtype)

        with torch.amp.autocast("cuda", dtype=output_dtype, enabled=self.fp32_experts):
            for local_idx in range(self.experts_per_rank):
                slots = (experts == local_idx).t()
                if counts is None:
                    top_k_pos, token_idx = torch.where(slots)
                else:
                    # Sized off the host count, where torch.where would read the size back per expert. A
                    # wrong count would drop slots or pad with -1, which indexes the last row.
                    torch._assert_async(slots.sum() == counts[local_idx], RECEIVE_COUNTS_DISAGREE)
                    top_k_pos, token_idx = torch.nonzero_static(slots, size=counts[local_idx]).unbind(1)
                if token_idx.numel() == 0:
                    continue
                expert_weights = weights[token_idx, top_k_pos]
                out = self._expert_forward(local_idx, tokens.index_select(0, token_idx))
                expert_output = out.to(output_dtype) * expert_weights.unsqueeze(-1).to(output_dtype)
                output.index_add_(0, token_idx, expert_output)

        return output

    def _expert_forward(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        return self._glu_ffn(x, lambda t, attr: self._expert_proj_single(idx, t, attr))

    @property
    def _stores_fused_glu(self) -> bool:
        """Whether the GLU halves are stored fused as ``gate_up_proj``, not apart (Qwen3, Bailing, any ETP run)."""
        return hasattr(self, "gate_up_proj")

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        """The GLU FFN through ``proj(x, weight_attr)`` on either stored layout, for the loop and grouped paths."""
        if self._stores_fused_glu:
            return proj(self._glu_combine_packed(proj(x, "gate_up_proj")), "down_proj")
        return proj(self._glu_combine(proj(x, "gate_proj"), proj(x, "up_proj")), "down_proj")

    def _expert_proj_single(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        out = self._expert_base_proj_single(idx, x, weight_attr)
        if self._expert_adapters_enabled and weight_attr in self._expert_lora_attrs:
            lora_a = getattr(self, f"{weight_attr}_lora_A")[idx]
            lora_b = getattr(self, f"{weight_attr}_lora_B")[idx]
            out = out + self.expert_lora_scaling * (self.expert_lora_dropout(x) @ lora_a @ lora_b)
        return out

    def _expert_base_proj_single(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        """One expert's ``x @ W[weight_attr][idx]`` over the base weight alone (the per-expert loop)."""
        return x @ getattr(self, weight_attr)[idx]

    def _glu_combine(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """``act_fn(gate) * up`` through the latched fused kernel where one exists; a family with its own combine
        latches it in ``_fused_glu_mul``."""
        if self._fused_glu_mul is not None:
            return self._fused_glu_mul(gate, up)
        return self.act_fn(gate) * up

    def _glu_combine_packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        """:meth:`_glu_combine` over a fused ``[gate | up]`` output, in place for a :class:`GluCombine` latch."""
        if isinstance(self._fused_glu_mul, GluCombine):
            return self._fused_glu_mul.packed(gate_up)
        gate, up = gate_up.chunk(2, dim=-1)
        return self._glu_combine(gate, up)

    def _glu_combine_name(self) -> str:
        """The combine this layer runs, read off the latch; ``eager`` under ``HALO_FUSED_GLU=0``."""
        combine = self._fused_glu_mul
        if combine is None or not fused_glu_enabled():
            return "eager"
        if isinstance(combine, GluCombine):
            return combine.name
        combine = getattr(combine, "func", combine)
        return getattr(combine, "__name__", type(combine).__name__)
