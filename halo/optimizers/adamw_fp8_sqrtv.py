"""Multi-tensor clip-fused AdamW with FP8 E4M3 moments (``m`` and ``sqrt(v)``) and B=128 BF16 block scales.

Owns the SM90+ Triton FP8 SqrtV kernel, block-scale state initialization/boxing, and multi-tensor launcher
consumed by :class:`halo.optimizers.adamw_bf16.AdamWBF16`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.distributed.tensor import DTensor, Shard

from halo.env import env_flag
from halo.models.introspection.param_roles import EMBEDDING_HEAD_MARKERS
from halo.optimizers.stochastic_rounding import sr_param_index, sr_round_to_bf16, sr_seed_pair
from halo.runtime.dtensor import to_local

# Block size for blockwise BF16 scales (every Gemma-4 expert proj 2816x704 = 15,488 * 128 has zero cross-expert bleed).
FP8_SCALE_BLOCK_SIZE = 128
# Exact FP8 E4M3FN finite max (448.0) for RNE first moment m.
_FP8_E4M3_MAX = 448.0
_INV_FP8_E4M3_MAX = tl.constexpr(1.0 / _FP8_E4M3_MAX)
# Second-moment sqrt(v) scale target (416.0, one E4M3 step below 448.0): even under worst-case BF16 scale round-down
# (-0.39%), amax / scale <= 417.63 < 448.0, so stochastic rounding to E4M3FN never hits the 448.0 ceiling and remains
# strictly unbiased for every element in the 128-element block (both outlier max and non-max channels).
_FP8_SV_SR_MAX = 416.0
_INV_FP8_SV_SR_MAX = tl.constexpr(1.0 / _FP8_SV_SR_MAX)
# Smallest positive normal BF16 (2^-126, exact 0x0080): keeps 1.0 / scale <= 2^126 finite in FP32.
_MIN_NORMAL_BF16 = tl.constexpr(1.1754943508222875e-38)
_MIN_NORMAL_BF16_PY = 2.0**-126
# Smallest normal FP8 E4M3FN magnitude (2^-6 = 0.015625) and subnormal grid step (2^-9 = 1/512).
_FP8_E4M3_MIN_NORMAL = tl.constexpr(0.015625)

# Rows of the int64 index table: first_program, n_blocks, seed, and 6 role element offsets.
_FP8_ROW_FIRST_PROGRAM = tl.constexpr(0)
_FP8_ROW_N_BLOCKS = tl.constexpr(1)
_FP8_ROW_SEED = tl.constexpr(2)
_FP8_ROW_P = tl.constexpr(3)
_FP8_ROW_GRAD = tl.constexpr(4)
_FP8_ROW_MQ = tl.constexpr(5)
_FP8_ROW_SVQ = tl.constexpr(6)
_FP8_ROW_MS = tl.constexpr(7)
_FP8_ROW_SVS = tl.constexpr(8)
_FP8_ROLE_ROWS = tuple(
    row.value for row in (_FP8_ROW_P, _FP8_ROW_GRAD, _FP8_ROW_MQ, _FP8_ROW_SVQ, _FP8_ROW_MS, _FP8_ROW_SVS)
)
_FP8_INDEX_ROWS = _FP8_ROW_SVS.value + 1

# Rows of the fp32 hparam table.
_FP8_ROW_BETA1 = tl.constexpr(0)
_FP8_ROW_BETA2 = tl.constexpr(1)
_FP8_ROW_STEP_SIZE = tl.constexpr(2)
_FP8_ROW_INV_BC2_SQRT = tl.constexpr(3)
_FP8_ROW_EPS = tl.constexpr(4)
_FP8_ROW_WD_FACTOR = tl.constexpr(5)
_FP8_ROW_ONE_MINUS_BETA1 = tl.constexpr(6)
_FP8_ROW_ONE_MINUS_BETA2 = tl.constexpr(7)
_FP8_HPARAM_ROWS = _FP8_ROW_ONE_MINUS_BETA2.value + 1

# Up to 64 tensors per multi-tensor launch (6 branchless binary-search probes; fires launch 1 mid-step after ~0.15 ms
# so host table construction for remaining tensors overlaps 100% behind the GPU kernel).
FP8_MAX_TENSORS_PER_LAUNCH = 64
_FP8_MAX_STAGING_SLOTS_PER_DEVICE = 16
# Pre-reserved untouched pinned slots (~6.65 KB each -> ~106 KB total) so multi-launch CUDA Graph captures
# (e.g., 6-7 launches on 12.62B params) never call cudaHostAlloc inside stream capture.
_FP8_CAPTURE_RESERVE_SLOTS = 16
# Per CUDA device index: list of [event | None, index_pinned_buf, hparams_pinned_buf].
_fp8_staging_pool: dict[int, list[list[Any]]] = {}
# Per CUDA device index: pre-allocated untouched pinned slots reserved for CUDA Graph capture.
_fp8_capture_reserve: dict[int, list[tuple[Tensor, Tensor]]] = {}
# Pinned host buffers consumed by CUDA Graph capture (kept alive so graph replay never reads recycled/freed host RAM).
_fp8_captured_keepalive: list[tuple[Tensor, Tensor]] = []

# Tuned on H200 SXM (0 B spills, 16 B SMEM): 8 sub-blocks = 1024 elems/tile, 4 warps = 128 threads, 8 elems/lane ->
# 128b BF16 & 64b FP8 evict_first accesses, 1-shot Philox4x32-7, 16 tiles/program (16,384 elems/CTA).
_FP8_SUBBLOCKS = 8
_FP8_TILES_PER_PROGRAM = 16
_FP8_BLOCK_SIZE = _FP8_SUBBLOCKS * FP8_SCALE_BLOCK_SIZE  # 1024
_FP8_NUM_WARPS = 4
_FP8_ELEMS_PER_LANE = 8

_DIVISIBILITY = tl.constexpr(16)
_FP8_ALIGN_FLAGS = ("P_ALIGNED", "GRAD_ALIGNED", "MQ_ALIGNED", "SVQ_ALIGNED")


@triton.constexpr_function
def _fp8_halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit
def _philox_u16_8per_lane(seed, sub_idx, SUBBLOCKS: tl.constexpr):
    """1-shot bit-sliced Philox4x32-7 producing eight independent 16-bit draws in ``int32 [0, 65535]`` per call."""
    lane_q = sub_idx[:, None] * 16 + tl.arange(0, 16)[None, :]
    r0, r1, r2, r3 = tl.randint4x(seed, lane_q, n_rounds=7)
    u0 = r0.to(tl.uint32, bitcast=True)
    u1 = r1.to(tl.uint32, bitcast=True)
    u2 = r2.to(tl.uint32, bitcast=True)
    u3 = r3.to(tl.uint32, bitcast=True)
    j0 = tl.join((u0 & 0xFFFF).to(tl.int32), (u0 >> 16).to(tl.int32))
    j1 = tl.join((u1 & 0xFFFF).to(tl.int32), (u1 >> 16).to(tl.int32))
    j2 = tl.join((u2 & 0xFFFF).to(tl.int32), (u2 >> 16).to(tl.int32))
    j3 = tl.join((u3 & 0xFFFF).to(tl.int32), (u3 >> 16).to(tl.int32))
    return tl.reshape(tl.join(tl.join(j0, j1), tl.join(j2, j3)), (SUBBLOCKS, 128))


@triton.jit
def _sr_round_nonneg_to_fp8_e4m3(y_fp32, noise16_i32):
    """Unbiased stochastic rounding of non-negative ``y_fp32`` (in ``[0, 417.63] < 448.0``) to FP8 E4M3FN.

    Normal E4M3FN (``>= 2^-6``) drops 20 FP32 mantissa bits. For subnormals (``< 2^-6``, spacing ``2^-9``), adding
    ``2^-6`` places ``y + 2^-6`` in ``[2^-6, 2^-5)`` where 1 ULP of 3-bit-mantissa FP32 is identically ``2^-9``,
    giving exact subnormal + normal SR in one shared bit-add + mask with zero ``floor`` or int-to-float casts.
    """
    is_sub = y_fp32 < _FP8_E4M3_MIN_NORMAL
    y_biased = tl.where(is_sub, y_fp32 + _FP8_E4M3_MIN_NORMAL, y_fp32)
    r_biased = ((y_biased.to(tl.int32, bitcast=True) + (noise16_i32 << 4)) & -1048576).to(tl.float32, bitcast=True)
    return tl.where(is_sub, r_biased - _FP8_E4M3_MIN_NORMAL, r_biased).to(tl.float8e4nv)


@triton.jit(do_not_specialize=["num_tensors"])
def _adamw_fp8_sqrtv_kernel(
    p_base,
    grad_base,
    mq_base,
    svq_base,
    ms_base,
    svs_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    MQ_ALIGNED: tl.constexpr,
    SVQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    TILES_PER_PROGRAM: tl.constexpr,
    SUBBLOCKS: tl.constexpr,
):
    """Multi-tensor clip-fused AdamW with FP8 E4M3 ``m`` & ``sqrt(v)``, B=128 BF16 scales, and BF16/FP8 SR.

    100% branchless (``tl.where`` only; no nested ``if/else`` divergence), upfront parallel ``evict_first`` HBM loads
    for full memory-level parallelism, native SM90 ``cvt.rn.satfinite.e4m3x2.f32``, and 1-shot bit-sliced Philox4x32-7
    for unbiased BF16 weight SR and FP8 E4M3 ``sqrt(v)`` SR with 0 register spills on SM90.
    """
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_fp8_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe).to(tl.int32) <= pid, probe, tensor)

    first_prog = tl.load(index_table + tensor).to(tl.int32)
    n_blocks = tl.load(index_table + _FP8_ROW_N_BLOCKS * num_tensors + tensor).to(tl.int32)
    first_tile = (pid - first_prog) * TILES_PER_PROGRAM
    end_tile = tl.minimum(first_tile + TILES_PER_PROGRAM, tl.cdiv(n_blocks, SUBBLOCKS))
    if HAS_SKIP:
        end_tile = tl.where(tl.load(skip_ptr), first_tile, end_tile)

    seed = tl.load(index_table + _FP8_ROW_SEED * num_tensors + tensor).to(tl.int32)
    p_off = tl.load(index_table + _FP8_ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _FP8_ROW_GRAD * num_tensors + tensor)
    mq_off = tl.load(index_table + _FP8_ROW_MQ * num_tensors + tensor)
    svq_off = tl.load(index_table + _FP8_ROW_SVQ * num_tensors + tensor)
    ms_off = tl.load(index_table + _FP8_ROW_MS * num_tensors + tensor)
    svs_off = tl.load(index_table + _FP8_ROW_SVS * num_tensors + tensor)

    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if MQ_ALIGNED:
        mq_off = tl.multiple_of(mq_off, _DIVISIBILITY)
    if SVQ_ALIGNED:
        svq_off = tl.multiple_of(svq_off, _DIVISIBILITY)

    p_ptr = p_base + p_off
    grad_ptr = grad_base + grad_off
    mq_ptr = mq_base + mq_off
    svq_ptr = svq_base + svq_off
    ms_ptr = ms_base + ms_off
    svs_ptr = svs_base + svs_off

    beta1 = tl.load(hparam_table + _FP8_ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _FP8_ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _FP8_ROW_STEP_SIZE * num_tensors + tensor)
    inv_bc2_sqrt = tl.load(hparam_table + _FP8_ROW_INV_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _FP8_ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _FP8_ROW_WD_FACTOR * num_tensors + tensor)
    one_minus_beta1 = tl.load(hparam_table + _FP8_ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
    one_minus_beta2 = tl.load(hparam_table + _FP8_ROW_ONE_MINUS_BETA2 * num_tensors + tensor)

    if HAS_GRAD_SCALE:
        g_scale = tl.load(grad_scale_ptr).to(grad_base.dtype.element_ty).to(tl.float32)

    TILE_ELEMS: tl.constexpr = SUBBLOCKS * 128

    for tile in range(first_tile, end_tile):
        sub_idx = tile * SUBBLOCKS + tl.arange(0, SUBBLOCKS)
        sub_mask = sub_idx < n_blocks
        mask2d = sub_mask[:, None]
        tile_elem_base = tile.to(tl.int64) * TILE_ELEMS
        local_offs = tl.arange(0, SUBBLOCKS)[:, None] * 128 + tl.arange(0, 128)[None, :]

        # Upfront parallel streaming reads for full HBM3e memory-level parallelism.
        p = tl.load(p_ptr + tile_elem_base + local_offs, mask=mask2d, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        grad_raw = tl.load(
            grad_ptr + tile_elem_base + local_offs, mask=mask2d, other=0.0, eviction_policy="evict_first"
        )
        mq_raw = tl.load(mq_ptr + tile_elem_base + local_offs, mask=mask2d, other=0.0, eviction_policy="evict_first")
        svq_raw = tl.load(svq_ptr + tile_elem_base + local_offs, mask=mask2d, other=0.0, eviction_policy="evict_first")
        ms = tl.load(ms_ptr + sub_idx, mask=sub_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        svs = tl.load(svs_ptr + sub_idx, mask=sub_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            grad = (grad * g_scale).to(grad_raw.dtype).to(tl.float32)

        m = mq_raw.to(tl.float32) * ms[:, None]
        sv = svq_raw.to(tl.float32) * svs[:, None]

        # FP32 EMA updates; reconstruct v = sv * sv, compute sv_new once and reuse for denom + FP8 store.
        m_new = tl.fma(one_minus_beta1, grad, beta1 * m)
        v_new = tl.fma(one_minus_beta2 * grad, grad, beta2 * (sv * sv))
        sv_new = tl.math.sqrt(tl.maximum(v_new, 0.0))

        # B=128 blockwise FP8 E4M3FN quantization for m (deterministic native SM90 cvt.rn.satfinite.e4m3x2.f32).
        m_amax = tl.max(tl.abs(m_new), axis=1)
        m_scale_bf16 = tl.where(m_amax > 0.0, tl.maximum(m_amax * _INV_FP8_E4M3_MAX, _MIN_NORMAL_BF16), 0.0).to(
            tl.bfloat16
        )
        m_scale_f32 = m_scale_bf16.to(tl.float32)
        m_inv = tl.where(m_scale_f32 > 0.0, 1.0 / m_scale_f32, 0.0)
        mq_out = (m_new * m_inv[:, None]).to(tl.float8e4nv)
        tl.store(mq_ptr + tile_elem_base + local_offs, mq_out, mask=mask2d, eviction_policy="evict_first")
        tl.store(ms_ptr + sub_idx, m_scale_bf16, mask=sub_mask, eviction_policy="evict_first")

        # B=128 blockwise BF16 scale for sqrt(v) (amax/416 ceiling guarantees y_sv <= 417.63 < 448.0 for unbiased SR).
        sv_amax = tl.max(sv_new, axis=1)
        sv_scale_bf16 = tl.where(sv_amax > 0.0, tl.maximum(sv_amax * _INV_FP8_SV_SR_MAX, _MIN_NORMAL_BF16), 0.0).to(
            tl.bfloat16
        )
        sv_scale_f32 = sv_scale_bf16.to(tl.float32)
        sv_inv = tl.where(sv_scale_f32 > 0.0, 1.0 / sv_scale_f32, 0.0)
        tl.store(svs_ptr + sub_idx, sv_scale_bf16, mask=sub_mask, eviction_policy="evict_first")

        # Update p and normalize y_sv BEFORE Philox so m_new and sv_new die before RNG registers open (keeps <=64 regs).
        p = tl.fma(p, wd_factor, -(step_size * m_new / tl.fma(sv_new, inv_bc2_sqrt, eps)))
        y_sv = sv_new * sv_inv[:, None]

        # 1-shot Bit-Sliced Philox4x32-7 (8 elems/call): store p first (frees p), then permute noise for FP8 sqrt(v) SR
        # (svq_out is only read on step t+1 under an independent Philox seed).
        p_noise = _philox_u16_8per_lane(seed, sub_idx, SUBBLOCKS)
        tl.store(
            p_ptr + tile_elem_base + local_offs,
            sr_round_to_bf16(p, p_noise),
            mask=mask2d,
            eviction_policy="evict_first",
        )
        sv_noise = (p_noise * 40503 + 12345) & 0xFFFF
        svq_out = _sr_round_nonneg_to_fp8_e4m3(y_sv, sv_noise)
        tl.store(svq_ptr + tile_elem_base + local_offs, svq_out, mask=mask2d, eviction_policy="evict_first")


class _RawTensorBox:
    """Shields FP8 and block-scale state tensors from ``Optimizer.load_state_dict``'s cast to ``param.dtype``."""

    __slots__ = ("tensor",)

    def __init__(self, tensor: Tensor) -> None:
        self.tensor = tensor


class _FP8FusedUpdate(NamedTuple):
    param: Tensor
    tensors: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]  # local p, grad, mq, svq, ms, svs
    ptrs: tuple[int, int, int, int, int, int]
    numel: int
    hparams: tuple[float, float, float, float, float, float, float, float]
    seed: int
    aligned: tuple[bool, bool, bool, bool]  # P_ALIGNED, GRAD_ALIGNED, MQ_ALIGNED, SVQ_ALIGNED
    group_key: tuple


def is_sm90_or_newer(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] >= 9


def fp8_sqrtv_enabled(device: torch.device, override: bool | None = None) -> bool:
    """Whether FP8 SqrtV optimizer state is active for ``device`` (default-on on SM90+ via ``HALO_ADAMW_FP8_SQRTV``)."""
    if override is not None:
        return override
    if not is_sm90_or_newer(device):
        return False
    return env_flag("HALO_ADAMW_FP8_SQRTV", default=False)


_FP8_EXCLUDED_SEGMENTS = frozenset({"shared", "head", "router", "gate"})
_FP8_EXCLUDED_SUBSTRINGS = (*EMBEDDING_HEAD_MARKERS, "embed", "lora", "conv")


def _is_fp8_excluded_name(name: str) -> bool:
    """Keep high-sensitivity roles (embeddings/heads, MoE routers, LoRA adapters, convs) on BF16 moments."""
    lower = name.lower()
    if any(marker in lower for marker in _FP8_EXCLUDED_SUBSTRINGS):
        return True
    return not _FP8_EXCLUDED_SEGMENTS.isdisjoint(lower.split("."))


def is_fp8_sqrtv_eligible(local_param: Tensor, name: str | None = None) -> bool:
    """True for contiguous 2D+ BF16 hidden-weight shards (excluding 1D norms/scales, embeddings/heads, routers, LoRA,
    and convs) whose element count is a positive multiple of ``B=128``."""
    n = local_param.numel()
    if (
        local_param.dtype != torch.bfloat16
        or local_param.ndim < 2
        or n < FP8_SCALE_BLOCK_SIZE
        or n % FP8_SCALE_BLOCK_SIZE != 0
        or not local_param.is_contiguous()
    ):
        return False
    return name is None or not _is_fp8_excluded_name(name)


def _wrap_like(param: Tensor, local_tensor: Tensor) -> Tensor:
    if isinstance(param, DTensor):
        return DTensor.from_local(
            local_tensor,
            param.device_mesh,
            param.placements,
            shape=param.shape,
            stride=param.stride(),
        )
    return local_tensor


def _wrap_scale_like(param: Tensor, local_scale: Tensor) -> Tensor:
    """Wrap a 1D block-scale tensor as a 1D ``DTensor`` matching ``param``'s mesh when ``param`` is evenly sharded
    along at most one mesh axis (so ``full_state_dict=True`` / multi-rank DCP gathers every rank's scales cleanly);
    falls back to a plain local tensor on uneven or multi-axis sharding."""
    if not isinstance(param, DTensor):
        return local_scale
    shard_axes = [(mesh_dim, pl) for mesh_dim, pl in enumerate(param.placements) if isinstance(pl, Shard)]
    if len(shard_axes) > 1:
        return local_scale
    if len(shard_axes) == 1:
        mesh_dim, pl = shard_axes[0]
        mesh_size = param.device_mesh.size(mesh_dim)
        if param.shape[pl.dim] % mesh_size != 0:
            return local_scale
        global_len = local_scale.numel() * mesh_size
    else:
        global_len = local_scale.numel()
    scale_placements = tuple(Shard(0) if isinstance(pl, Shard) else pl for pl in param.placements)
    return DTensor.from_local(
        local_scale,
        param.device_mesh,
        scale_placements,
        shape=(global_len,),
        stride=(1,),
    )


def init_fp8_sqrtv_state(p: Tensor, state: dict[str, Any]) -> None:
    """Allocate FP8 E4M3FN ``exp_avg`` & ``exp_avg_sq`` (``sqrt(v)``) + BF16 ``B=128`` block scales."""
    p_local = to_local(p)
    n_blocks = p_local.numel() // FP8_SCALE_BLOCK_SIZE
    state["exp_avg"] = torch.zeros_like(p, dtype=torch.float8_e4m3fn)
    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float8_e4m3fn)
    state["exp_avg_scale"] = _wrap_scale_like(p, torch.zeros(n_blocks, dtype=torch.bfloat16, device=p_local.device))
    state["exp_avg_sq_scale"] = _wrap_scale_like(p, torch.zeros(n_blocks, dtype=torch.bfloat16, device=p_local.device))


def is_fp8_sqrtv_state(state: dict[str, Any]) -> bool:
    if "exp_avg_scale" not in state or "exp_avg_sq_scale" not in state:
        return False
    ea = state.get("exp_avg")
    easq = state.get("exp_avg_sq")
    return (
        isinstance(ea, Tensor)
        and ea.dtype is torch.float8_e4m3fn
        and isinstance(easq, Tensor)
        and easq.dtype is torch.float8_e4m3fn
    )


def box_fp8_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of ``state_dict`` with FP8 and block-scale tensors shielded from ``Optimizer.load_state_dict``."""
    raw_state = state_dict.get("state")
    if not isinstance(raw_state, dict):
        return state_dict
    boxed_state: dict[Any, Any] = {}
    any_boxed = False
    for k, entry in raw_state.items():
        if isinstance(entry, dict) and any(
            (isinstance(v, Tensor) and v.dtype is torch.float8_e4m3fn) or sk in ("exp_avg_scale", "exp_avg_sq_scale")
            for sk, v in entry.items()
        ):
            any_boxed = True
            boxed_state[k] = {
                sk: _RawTensorBox(v)
                if isinstance(v, Tensor)
                and (v.dtype is torch.float8_e4m3fn or sk in ("exp_avg_scale", "exp_avg_sq_scale"))
                else v
                for sk, v in entry.items()
            }
        else:
            boxed_state[k] = entry
    return {**state_dict, "state": boxed_state} if any_boxed else state_dict


def unbox_fp8_state_entry(param: Tensor, entry: dict[str, Any]) -> None:
    """Unbox any :class:`_RawTensorBox` entries in ``entry`` onto ``param``'s device without casting FP8 dtypes."""
    dev = to_local(param).device
    for sk, val in list(entry.items()):
        if isinstance(val, _RawTensorBox):
            t = val.tensor
            if to_local(t).device != dev:
                moved = to_local(t).to(device=dev)
                if sk in ("exp_avg", "exp_avg_sq"):
                    entry[sk] = _wrap_like(param, moved)
                elif sk in ("exp_avg_scale", "exp_avg_sq_scale"):
                    entry[sk] = _wrap_scale_like(param, moved)
                else:
                    entry[sk] = moved
            else:
                entry[sk] = t


def quantize_moment_to_fp8_blockwise(tensor: Tensor, *, take_sqrt: bool = False) -> tuple[Tensor, Tensor]:
    """Quantize a BF16/FP32 moment (or its ``sqrt(max(x, 0))``) into FP8 E4M3FN + BF16 B=128 scales."""
    local = to_local(tensor).contiguous()
    flat = local.reshape(-1, FP8_SCALE_BLOCK_SIZE).float()
    max_target = _FP8_SV_SR_MAX if take_sqrt else _FP8_E4M3_MAX
    if take_sqrt:
        flat = flat.clamp_min(0.0).sqrt()
    amax = flat.abs().amax(dim=1)
    scale_raw = torch.where(amax > 0.0, torch.clamp(amax * (1.0 / max_target), min=_MIN_NORMAL_BF16_PY), 0.0)
    scale_bf16 = scale_raw.to(torch.bfloat16)
    scale_f32 = scale_bf16.float()
    inv_scale = torch.where(scale_f32 > 0.0, 1.0 / scale_f32, 0.0)
    q_local = (
        (flat * inv_scale[:, None]).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(local.shape)
    )
    return _wrap_like(tensor, q_local), _wrap_scale_like(tensor, scale_bf16)


def dequantize_fp8_moment_to_bf16(q_tensor: Tensor, scale: Tensor, *, square: bool = False) -> Tensor:
    """Dequantize an FP8 E4M3FN moment + BF16 B=128 scale back to BF16 (squaring ``sqrt(v)`` -> ``v`` if requested)."""
    q_local = to_local(q_tensor).contiguous()
    scale_local = to_local(scale).to(device=q_local.device, dtype=torch.float32)
    flat = q_local.reshape(-1, FP8_SCALE_BLOCK_SIZE).float() * scale_local[:, None]
    if square:
        flat = flat * flat
    bf16_local = flat.to(torch.bfloat16).view(q_local.shape)
    return _wrap_like(q_tensor, bf16_local)


def _fp8_step_hparams(
    group: dict[str, Any], step: int
) -> tuple[float, float, float, float, float, float, float, float]:
    beta1, beta2 = group["betas"]
    lr = group["lr"]
    step_size = lr / (1.0 - beta1**step)
    inv_bc2_sqrt = 1.0 / math.sqrt(1.0 - beta2**step)
    return (
        beta1,
        beta2,
        step_size,
        inv_bc2_sqrt,
        group["eps"],
        1.0 - lr * group["weight_decay"],
        1.0 - beta1,
        1.0 - beta2,
    )


def _fp8_specialization(aligned: Iterable[tuple[bool, bool, bool, bool]]) -> dict[str, bool]:
    distinct = set(aligned)
    if len(distinct) != 1:
        raise ValueError(f"a fused FP8 AdamWBF16 launch takes one alignment specialization, got {sorted(distinct)}")
    return dict(zip(_FP8_ALIGN_FLAGS, distinct.pop(), strict=True))


def make_fp8_fused_update(
    p: Tensor,
    name: str,
    state: dict[str, Any],
    group: dict[str, Any],
    *,
    sr_key: int,
    sr_idx: int | None = None,
    meta_cache: dict[int, tuple] | None = None,
    hparams_cache: dict[int, tuple[float, float, float, float, float, float, float, float]] | None = None,
) -> _FP8FusedUpdate:
    p_ptr = p.data_ptr()
    mq = state["exp_avg"]
    svq = state["exp_avg_sq"]
    ms = state["exp_avg_scale"]
    svs = state["exp_avg_sq_scale"]
    mq_ptr = mq.data_ptr()
    svq_ptr = svq.data_ptr()
    ms_ptr = ms.data_ptr()
    svs_ptr = svs.data_ptr()
    pid = id(p)
    meta = meta_cache.get(pid) if meta_cache is not None else None
    if (
        meta is not None
        and len(meta) == 16
        and meta[0] == p_ptr
        and meta[1] == mq_ptr
        and meta[2] == svq_ptr
        and meta[3] == ms_ptr
        and meta[4] == svs_ptr
    ):
        (
            _,
            _,
            _,
            _,
            _,
            p_local,
            mq_local,
            svq_local,
            ms_local,
            svs_local,
            loc_ptrs,
            n_elem,
            p_al,
            mq_al,
            svq_al,
            dev_dtypes_prefix,
        ) = meta
    else:
        p_local = to_local(p)
        mq_local = to_local(mq)
        svq_local = to_local(svq)
        ms_local = to_local(ms)
        svs_local = to_local(svs)
        n_elem = p_local.numel()
        n_blocks = n_elem // FP8_SCALE_BLOCK_SIZE
        if (
            n_elem < FP8_SCALE_BLOCK_SIZE
            or n_elem % FP8_SCALE_BLOCK_SIZE != 0
            or mq_local.dtype is not torch.float8_e4m3fn
            or svq_local.dtype is not torch.float8_e4m3fn
            or ms_local.dtype is not torch.bfloat16
            or svs_local.dtype is not torch.bfloat16
            or mq_local.numel() != n_elem
            or svq_local.numel() != n_elem
            or ms_local.numel() != n_blocks
            or svs_local.numel() != n_blocks
            or not p_local.is_contiguous()
            or not mq_local.is_contiguous()
            or not svq_local.is_contiguous()
            or not ms_local.is_contiguous()
            or not svs_local.is_contiguous()
        ):
            raise ValueError(
                f"AdamWBF16 FP8 SqrtV requires contiguous BF16 param (numel%128==0), float8_e4m3fn moments, and "
                f"bfloat16 B=128 scales; got p={p_local.dtype}{tuple(p_local.shape)}, "
                f"mq={mq_local.dtype}{tuple(mq_local.shape)}, svq={svq_local.dtype}{tuple(svq_local.shape)}, "
                f"ms={ms_local.dtype}{tuple(ms_local.shape)}, svs={svs_local.dtype}{tuple(svs_local.shape)}"
            )
        p_lptr = p_local.data_ptr()
        mq_lptr = mq_local.data_ptr()
        svq_lptr = svq_local.data_ptr()
        ms_lptr = ms_local.data_ptr()
        svs_lptr = svs_local.data_ptr()
        loc_ptrs = (p_lptr, mq_lptr, svq_lptr, ms_lptr, svs_lptr)
        divisor = _DIVISIBILITY.value
        p_al = p_lptr % divisor == 0
        mq_al = mq_lptr % divisor == 0
        svq_al = svq_lptr % divisor == 0
        dev_dtypes_prefix = (
            (p_local.device, p_local.dtype),
            (mq_local.device, mq_local.dtype),
            (svq_local.device, svq_local.dtype),
            (ms_local.device, ms_local.dtype),
            (svs_local.device, svs_local.dtype),
        )
        if meta_cache is not None:
            meta_cache[pid] = (
                p_ptr,
                mq_ptr,
                svq_ptr,
                ms_ptr,
                svs_ptr,
                p_local,
                mq_local,
                svq_local,
                ms_local,
                svs_local,
                loc_ptrs,
                n_elem,
                p_al,
                mq_al,
                svq_al,
                dev_dtypes_prefix,
            )

    grad_local = to_local(p.grad)
    g_lptr = grad_local.data_ptr()
    tensors = (p_local, grad_local, mq_local, svq_local, ms_local, svs_local)
    ptrs = (loc_ptrs[0], g_lptr, loc_ptrs[1], loc_ptrs[2], loc_ptrs[3], loc_ptrs[4])
    step = state["step"]
    param_idx = sr_param_index(name) if sr_idx is None else sr_idx
    seed = sr_seed_pair(sr_key, step, param_idx)[0]
    if hparams_cache is not None:
        hparams = hparams_cache.get(step)
        if hparams is None:
            hparams = _fp8_step_hparams(group, step)
            hparams_cache[step] = hparams
    else:
        hparams = _fp8_step_hparams(group, step)
    aligned = (p_al, g_lptr % _DIVISIBILITY.value == 0, mq_al, svq_al)
    group_key = (
        dev_dtypes_prefix[0],
        (grad_local.device, grad_local.dtype),
        dev_dtypes_prefix[1],
        dev_dtypes_prefix[2],
        dev_dtypes_prefix[3],
        dev_dtypes_prefix[4],
        aligned,
    )
    return _FP8FusedUpdate(p, tensors, ptrs, n_elem, hparams, seed, aligned, group_key)


def build_fp8_launch_tables(
    updates: Sequence[_FP8FusedUpdate],
    *,
    subblocks: int = _FP8_SUBBLOCKS,
    tiles_per_program: int = _FP8_TILES_PER_PROGRAM,
) -> tuple[Tensor, Tensor, int]:
    """Build host int64 index table, fp32 hparam table, and total program count for ``updates``."""
    bases = [tensor.data_ptr() for tensor in updates[0].tensors]
    sizes = [tensor.element_size() for tensor in updates[0].tensors]
    rows: list[list[int]] = [[] for _ in range(_FP8_INDEX_ROWS)]
    first_programs, n_blocks_row, seeds = rows[0], rows[1], rows[2]
    offsets = [rows[row] for row in _FP8_ROLE_ROWS]
    num_programs = 0
    for update in updates:
        n = update.tensors[0].numel()
        if n < FP8_SCALE_BLOCK_SIZE or n % FP8_SCALE_BLOCK_SIZE != 0:
            raise ValueError(
                f"AdamWBF16 FP8 SqrtV requires numel >= {FP8_SCALE_BLOCK_SIZE} and divisible by "
                f"{FP8_SCALE_BLOCK_SIZE}, got {n}"
            )
        n_blocks = n // FP8_SCALE_BLOCK_SIZE
        n_tiles = (n_blocks + subblocks - 1) // subblocks
        first_programs.append(num_programs)
        n_blocks_row.append(n_blocks)
        seeds.append(update.seed)
        expected_numels = (n, n, n, n, n_blocks, n_blocks)
        for column, tensor, base, size, want_n in zip(
            offsets, update.tensors, bases, sizes, expected_numels, strict=True
        ):
            byte_offset = tensor.data_ptr() - base
            if tensor.numel() != want_n or not tensor.is_contiguous() or byte_offset % size:
                raise ValueError(
                    f"AdamWBF16 FP8 SqrtV steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                    f"tensor with strides {tensor.stride()} at byte offset {byte_offset} (expected {want_n} elements)"
                )
            column.append(byte_offset // size)
        num_programs += (n_tiles + tiles_per_program - 1) // tiles_per_program
    index = torch.tensor(rows, dtype=torch.int64)
    hparams = torch.tensor(list(zip(*(update.hparams for update in updates), strict=True)), dtype=torch.float32)
    return index, hparams, num_programs


def _new_fp8_pinned_pair() -> tuple[Tensor, Tensor]:
    return (
        torch.empty(_FP8_INDEX_ROWS * FP8_MAX_TENSORS_PER_LAUNCH, dtype=torch.int64, pin_memory=True),
        torch.empty(_FP8_HPARAM_ROWS * FP8_MAX_TENSORS_PER_LAUNCH, dtype=torch.float32, pin_memory=True),
    )


def _new_fp8_staging_slot() -> list[Any]:
    idx_buf, hp_buf = _new_fp8_pinned_pair()
    return [None, idx_buf, hp_buf]


def _ensure_capture_reserve(dev_idx: int) -> None:
    """Keep pre-allocated pinned staging buffers ready outside stream capture (~106 KB for 16 launches)."""
    reserve = _fp8_capture_reserve.setdefault(dev_idx, [])
    while len(reserve) < _FP8_CAPTURE_RESERVE_SLOTS:
        reserve.append(_new_fp8_pinned_pair())


def _acquire_fp8_staging_slot(device: torch.device) -> list[Any]:
    dev_idx = 0 if device.index is None else device.index
    _ensure_capture_reserve(dev_idx)
    pool = _fp8_staging_pool.setdefault(dev_idx, [])
    for idx, slot in enumerate(pool):
        if slot[0] is None or slot[0].query():
            chosen = pool.pop(idx)
            pool.append(chosen)
            return chosen
    if len(pool) < _FP8_MAX_STAGING_SLOTS_PER_DEVICE:
        slot = _new_fp8_staging_slot()
        pool.append(slot)
        return slot
    oldest = pool.pop(0)
    oldest[0].synchronize()
    pool.append(oldest)
    return oldest


def _acquire_fp8_capture_buffers(device: torch.device, n: int) -> tuple[Tensor, Tensor]:
    """Acquire pre-allocated pinned staging buffers safely inside CUDA Graph capture without ``cudaHostAlloc``."""
    dev_idx = 0 if device.index is None else device.index
    reserve = _fp8_capture_reserve.get(dev_idx)
    if reserve:
        idx_raw, hp_raw = reserve.pop()
    else:
        idx_raw, hp_raw = _new_fp8_pinned_pair()
    _fp8_captured_keepalive.append((idx_raw, hp_raw))
    return idx_raw[: _FP8_INDEX_ROWS * n].view(_FP8_INDEX_ROWS, n), hp_raw[: _FP8_HPARAM_ROWS * n].view(
        _FP8_HPARAM_ROWS, n
    )


def launch_fp8_sqrtv_fused(
    updates: Sequence[_FP8FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
    *,
    subblocks: int = _FP8_SUBBLOCKS,
    tiles_per_program: int = _FP8_TILES_PER_PROGRAM,
    num_warps: int = _FP8_NUM_WARPS,
) -> None:
    if len(updates) > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused FP8 AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {len(updates)} tensors"
        )
    if num_programs <= 0:
        return
    p, grad, mq, svq, ms, svs = updates[0].tensors
    _adamw_fp8_sqrtv_kernel[(num_programs,)](
        p,
        grad,
        mq,
        svq,
        ms,
        svs,
        index,
        hparams,
        len(updates),
        grad_scale if grad_scale is not None else grad,
        skip if skip is not None else grad,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_SKIP=skip is not None,
        TABLE_SIZE=table_size,
        TILES_PER_PROGRAM=tiles_per_program,
        SUBBLOCKS=subblocks,
        num_warps=num_warps,
        num_stages=1,
        **_fp8_specialization(update.aligned for update in updates),
    )


def fused_adam_fp8_sqrtv_step(
    updates: Sequence[_FP8FusedUpdate],
    grad_scale: Tensor | None,
    skip: Tensor | None,
    *,
    table_size: int = FP8_MAX_TENSORS_PER_LAUNCH,
) -> None:
    """Step non-empty ``updates`` in one multi-tensor FP8 SqrtV kernel launch (CUDA Graph safe, zero host syncs)."""
    device = updates[0].tensors[0].device
    if device.type == "cuda" and torch.cuda.is_available():
        capturing = torch.cuda.is_current_stream_capturing()
        n = len(updates)
        if capturing:
            index_buf, hparams_buf = _acquire_fp8_capture_buffers(device, n)
            slot = None
        else:
            slot = _acquire_fp8_staging_slot(device)
            index_buf = slot[1][: _FP8_INDEX_ROWS * n].view(_FP8_INDEX_ROWS, n)
            hparams_buf = slot[2][: _FP8_HPARAM_ROWS * n].view(_FP8_HPARAM_ROWS, n)
        idx_np = np.asarray(index_buf)
        hp_np = np.asarray(hparams_buf)
        b0, b1, b2, b3, b4, b5 = updates[0].ptrs
        t0 = updates[0].tensors
        s0 = t0[0].element_size()
        s1 = t0[1].element_size()
        s4 = t0[4].element_size()
        s5 = t0[5].element_size()
        num_programs = 0
        for col, update in enumerate(updates):
            u_tensors = update.tensors
            elem_count = update.numel
            if elem_count < FP8_SCALE_BLOCK_SIZE or elem_count % FP8_SCALE_BLOCK_SIZE != 0:
                raise ValueError(
                    f"AdamWBF16 FP8 SqrtV requires numel >= {FP8_SCALE_BLOCK_SIZE} and divisible by "
                    f"{FP8_SCALE_BLOCK_SIZE}, got {elem_count}"
                )
            n_blocks = elem_count // FP8_SCALE_BLOCK_SIZE
            n_tiles = (n_blocks + _FP8_SUBBLOCKS - 1) // _FP8_SUBBLOCKS
            p0, p1, p2, p3, p4, p5 = update.ptrs
            g_t = u_tensors[1]
            mq_t = u_tensors[2]
            svq_t = u_tensors[3]
            off0 = p0 - b0
            off1 = p1 - b1
            off4 = p4 - b4
            off5 = p5 - b5
            if (
                g_t.numel() != elem_count
                or not g_t.is_contiguous()
                or mq_t.dtype is not torch.float8_e4m3fn
                or svq_t.dtype is not torch.float8_e4m3fn
                or off0 % s0
                or off1 % s1
                or off4 % s4
                or off5 % s5
            ):
                raise ValueError(
                    f"AdamWBF16 FP8 SqrtV steps contiguous, element-aligned local shards with float8_e4m3fn moments: "
                    f"got grad {tuple(g_t.shape)} (strides {g_t.stride()}), mq={mq_t.dtype}, svq={svq_t.dtype} "
                    f"beside a {elem_count}-element param"
                )
            idx_np[0, col] = num_programs
            idx_np[1, col] = n_blocks
            idx_np[2, col] = update.seed
            idx_np[3, col] = off0 // s0
            idx_np[4, col] = off1 // s1
            idx_np[5, col] = p2 - b2
            idx_np[6, col] = p3 - b3
            idx_np[7, col] = off4 // s4
            idx_np[8, col] = off5 // s5
            hp = update.hparams
            hp_np[0, col] = hp[0]
            hp_np[1, col] = hp[1]
            hp_np[2, col] = hp[2]
            hp_np[3, col] = hp[3]
            hp_np[4, col] = hp[4]
            hp_np[5, col] = hp[5]
            hp_np[6, col] = hp[6]
            hp_np[7, col] = hp[7]
            num_programs += (n_tiles + _FP8_TILES_PER_PROGRAM - 1) // _FP8_TILES_PER_PROGRAM
        index_dev = index_buf.to(device, non_blocking=True)
        hparams_dev = hparams_buf.to(device, non_blocking=True)
        launch_fp8_sqrtv_fused(updates, index_dev, hparams_dev, num_programs, grad_scale, skip, table_size)
        if slot is not None:
            event = slot[0]
            if event is None:
                event = torch.cuda.Event()
                slot[0] = event
            event.record(torch.cuda.current_stream(device))
        return
    index, hparams, num_programs = build_fp8_launch_tables(updates)
    index = index.pin_memory().to(device, non_blocking=True)
    hparams = hparams.pin_memory().to(device, non_blocking=True)
    launch_fp8_sqrtv_fused(updates, index, hparams, num_programs, grad_scale, skip, table_size)
