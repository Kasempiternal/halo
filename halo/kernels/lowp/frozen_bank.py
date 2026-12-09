"""Frozen expert weights kept in a release's block-scaled format (NVFP4 or MXFP8) and dequantized to bf16 per GEMM.

A bank holds one projection for this rank's experts in ``F.linear`` convention (``[E, N, K]``, blocks along ``K``).
The grouped GEMM dequantizes it for the call and again in backward instead of saving the bf16 weight, and gives the
weight no gradient: a bank is the frozen base under LoRA."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.lowp.dequant_triton import FUSED_DEQUANT_BLOCK, dequantize_bank_triton, supports_fused_dequant
from halo.kernels.lowp.quantization import FORMAT_BLOCK_SIZE, BlockScaledTensor, dequantize
from halo.kernels.lowp.sm90_lowp_grouped_mm import (
    is_sm90_prepacked,
    prepack_sm90_bank,
    sm90_lowp_grouped_mm,
    supports_sm90_lowp_grouped_mm,
    unpack_sm90_bank_slice,
    warm_sm90_lowp_grouped_mm,
)
from halo.kernels.lowp.spec import QuantFormat
from halo.log import warn_once

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from halo.models.moe.family_specs import FrozenExpertSlot

# ``dequantize`` holds int64 nibble indices and fp32 elements, ~15x its bf16 output, so it runs a few experts at a time.
_DEQUANT_EXPERT_CHUNK = 4

# (format, K) of the CUDA banks already reported on the eager path.
_eager_cuda_banks_warned: set[tuple[QuantFormat, int]] = set()


@dataclass(frozen=True)
class FrozenExpertBank:
    """``data``: ``[E, N, K/2]`` uint8 nibbles (NVFP4) or ``[E, N, K]`` e4m3 (MXFP8); ``scales``: one per block along
    ``K``; ``global_scale``: NVFP4's fp32 scale per expert, ``[E]``, or per expert and row group, ``[E, G]``, which
    splits each expert's ``N`` rows into ``G`` equal groups in order (a fused gate/up's two halves)."""

    quant_format: QuantFormat
    data: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.quant_format not in ("nvfp4", "mxfp8"):
            raise ValueError(f"frozen expert banks hold nvfp4 or mxfp8, got {self.quant_format!r}")
        expected_scales = (*self.data.shape[:-1], self.in_features // FORMAT_BLOCK_SIZE[self.quant_format])
        actual_global = None if self.global_scale is None else tuple(self.global_scale.shape)
        if self.quant_format == "mxfp8":
            global_ok, expected_global = actual_global is None, "none"
        else:
            global_ok = (
                actual_global is not None
                and actual_global[:1] == (self.num_experts,)
                and (
                    len(actual_global) == 1
                    or (len(actual_global) == 2 and actual_global[1] > 0 and self.out_features % actual_global[1] == 0)
                )
            )
            expected_global = f"[{self.num_experts}] or [{self.num_experts}, G] with G dividing {self.out_features}"
        if tuple(self.scales.shape) != expected_scales or not global_ok:
            raise ValueError(
                f"{self.quant_format} bank of data {list(self.data.shape)} needs scales {list(expected_scales)} and "
                f"global scale {expected_global}, got {list(self.scales.shape)} and {actual_global}"
            )

    @property
    def num_experts(self) -> int:
        return self.data.shape[0]

    @property
    def out_features(self) -> int:
        return self.data.shape[1]

    @property
    def in_features(self) -> int:
        return self.data.shape[2] * (2 if self.quant_format == "nvfp4" else 1)

    def dequantize_linear(self, start: int = 0, end: int | None = None) -> torch.Tensor:
        """Experts ``[start, end)`` as bf16 ``[E, N, K]``."""
        end = self.num_experts if end is None else end
        if is_sm90_prepacked(self):
            raw_data, raw_scales = unpack_sm90_bank_slice(self, start, end)
            raw_gs = None if self.global_scale is None else self.global_scale[start:end]
            return FrozenExpertBank(self.quant_format, raw_data, raw_scales, raw_gs).dequantize_linear()
        # One fused kernel on CUDA, bit-identical to the eager path below.
        if supports_fused_dequant(self.data, self.in_features):
            with torch.profiler.record_function(f"frozen_bank.dequantize_fused[{self.quant_format}]"):
                global_scale = None if self.global_scale is None else self.global_scale[start:end]
                return dequantize_bank_triton(
                    self.data[start:end], self.scales[start:end], global_scale, self.quant_format
                )
        if self.data.is_cuda:
            warn_once(
                logger,
                _eager_cuda_banks_warned,
                (self.quant_format, self.in_features),
                "A CUDA %s frozen expert bank of K=%d dequantizes on the eager path: the fused kernel takes K a "
                "multiple of %d.",
                self.quant_format,
                self.in_features,
                FUSED_DEQUANT_BLOCK,
            )
        packed = self.quant_format == "nvfp4"
        out = torch.empty(
            (end - start, self.out_features, self.in_features), dtype=torch.bfloat16, device=self.data.device
        )
        with torch.profiler.record_function(f"frozen_bank.dequantize[{self.quant_format}]"):
            for lo in range(start, end, _DEQUANT_EXPERT_CHUNK):
                hi = min(lo + _DEQUANT_EXPERT_CHUNK, end)
                chunk = BlockScaledTensor(
                    data=self.data[lo:hi],
                    scales=self.scales[lo:hi],
                    block_size=FORMAT_BLOCK_SIZE[self.quant_format],
                    axis=-1,
                    packed=packed,
                    pow2_scale=not packed,
                    global_scale=None if self.global_scale is None else self._row_global_scale(lo, hi),
                )
                out[lo - start : hi - start] = dequantize(chunk)
        return out

    def _row_global_scale(self, start: int, end: int) -> torch.Tensor:
        """Experts ``[start, end)``'s global scale per output row, ``[E, N, 1]``, as the eager dequant broadcasts it."""
        scale = self.global_scale[start:end].reshape(end - start, -1, 1)
        return scale.repeat_interleave(self.out_features // scale.shape[1], dim=1)


def warm_fused_dequant_kernels(banks: Iterable[FrozenExpertBank]) -> None:
    """Launch the fused dequant on one expert of each format and ``K`` among ``banks``, as a kernel's first launch
    compiles it. On Hopper (SM90) with supported banks, also warm the fused TMA+WGMMA grouped GEMM extension."""
    warmed = set()
    sm90_ready: bool | None = None
    for bank in banks:
        if (
            bank.data.is_cuda
            and bank.num_experts <= 256
            and bank.out_features % 128 == 0
            and bank.in_features % 128 == 0
            and (bank.quant_format == "mxfp8" or (bank.global_scale is not None and bank.global_scale.ndim == 1))
        ):
            if sm90_ready is None:
                sm90_ready = warm_sm90_lowp_grouped_mm(bank.data.device)
            if sm90_ready and prepack_sm90_bank(bank):
                continue
        variant = (bank.quant_format, bank.in_features)
        if variant not in warmed and supports_fused_dequant(bank.data, bank.in_features):
            warmed.add(variant)
            bank.dequantize_linear(0, 1)


def build_frozen_banks(
    experts: nn.Module, slots: Sequence[FrozenExpertSlot], start: int, end: int, *, already_sharded: bool
) -> dict[str, FrozenExpertBank]:
    """Experts ``[start, end)`` of the container the load filled per ``slots``, one bank per projection keyed by its
    weight name; ``already_sharded`` when the container holds only this rank's experts. An NVFP4 bank's global scale
    is the stored one, divided by the slot's denominator where the release stores one."""
    rows = slice(None) if already_sharded else slice(start, end)
    banks = {}
    for slot in slots:
        data, scales = experts._buffers[slot.weight], experts._buffers[slot.scale]
        global_scale = None
        if data.dtype == torch.uint8:
            global_scale = experts._buffers[slot.global_scale][rows].float()
            if slot.global_denominator is not None:
                global_scale = global_scale / experts._buffers[slot.global_denominator].float()
            global_scale = global_scale.contiguous()
        quant_format = "nvfp4" if data.dtype == torch.uint8 else "mxfp8"
        banks[slot.weight] = FrozenExpertBank(
            quant_format, data[rows].contiguous(), scales[rows].contiguous(), global_scale
        )
    return banks


def frozen_bank_forward(
    mat_a: torch.Tensor,
    bank: FrozenExpertBank,
    *,
    offs: torch.Tensor | None,
    gather_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Forward grouped GEMM ``mat_a @ bank^T`` (or ``mat_a[gather_idx] @ bank^T`` without materializing gathered rows)."""
    offs_i32 = None if offs is None else offs.to(torch.int32)
    if supports_sm90_lowp_grouped_mm(mat_a, bank, offs_i32):
        out = sm90_lowp_grouped_mm(mat_a, bank, offs=offs_i32, is_dgrad=False, gather_idx=gather_idx)
        if out is not None:
            return out
    x = mat_a if gather_idx is None else mat_a.index_select(0, gather_idx)
    return F.grouped_mm(x, bank.dequantize_linear().to(x.dtype).transpose(1, 2), offs=offs_i32)


def frozen_bank_dgrad(
    grad_output: torch.Tensor,
    bank: FrozenExpertBank,
    *,
    offs: torch.Tensor | None,
    gather_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Input gradient ``grad_output @ bank`` (or ``grad_output[gather_idx] @ bank``) for a frozen expert bank."""
    offs_i32 = None if offs is None else offs.to(torch.int32)
    if supports_sm90_lowp_grouped_mm(grad_output, bank, offs_i32):
        out = sm90_lowp_grouped_mm(grad_output, bank, offs=offs_i32, is_dgrad=True, gather_idx=gather_idx)
        if out is not None:
            return out
    dy = grad_output if gather_idx is None else grad_output.index_select(0, gather_idx)
    weight = bank.dequantize_linear().to(dy.dtype).transpose(1, 2)
    grad_a, _ = grouped_mm_grads(None, weight, dy, offs_i32, needs_a=True, needs_b=False)
    return grad_a


class _FrozenBankGroupedMM(Function):
    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, offs: torch.Tensor | None, bank: FrozenExpertBank) -> torch.Tensor:
        offs_i32 = None if offs is None else offs.to(torch.int32)
        ctx.bank = bank
        ctx.save_for_backward(offs_i32)
        return frozen_bank_forward(mat_a, bank, offs=offs_i32)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (offs,) = ctx.saved_tensors
        grad_a = frozen_bank_dgrad(grad_output, ctx.bank, offs=offs) if ctx.needs_input_grad[0] else None
        return grad_a, None, None


def frozen_bank_grouped_mm(mat_a: torch.Tensor, bank: FrozenExpertBank, *, offs: torch.Tensor | None) -> torch.Tensor:
    """``[total_tokens, K]`` activations stacked by expert times the bank's ``[E, K, N]`` weights."""
    return _FrozenBankGroupedMM.apply(mat_a, offs, bank)
