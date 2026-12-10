"""Hopper SM90 FP8 linear and MoE grouped GEMM kernels with version-counter weight caching.

Provides:
- RowWise FP8 quantization (``quant_rowwise_fp8``) for ``torch._scaled_mm`` / ``torch._scaled_grouped_mm``.
- BlockWise 1x128 activation quantization (``quant_blockwise_1x128_fp8``) emitting column-major ``scale_a``
  with strides ``(1, M)`` required by ``F.scaled_mm(..., BlockWise1x128, BlockWise128x128)``.
- BlockWise 128x128 weight quantization (``quant_blockwise_128x128_fp8``) with version-counter caching so weights
  quantize once per optimizer step (even under 52/52 gradient checkpointing) and reuse persistent buffers for CUDA graphs.
- ``FP8LinearFunction`` / ``patch_nemotron_fp8_dense`` (gated by ``HALO_NEMOTRON_FP8_DENSE``), patching only Mamba
  ``in_proj``/``out_proj`` and MoE ``shared_experts.{up_proj,down_proj}``.
- ``fp8_moe_ffn`` / ``patch_nemotron_fp8_moe`` (gated by ``HALO_NEMOTRON_FP8_MOE``), running ``torch._scaled_grouped_mm``
  RowWise on forward (with fused ``relu2 + fp8_quant``) and dgrad, and BF16 ``grouped_mm_grads`` on wgrad.
"""

from __future__ import annotations

import functools
import logging
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag, env_str
from halo.kernels.grouped_mm import grouped_mm, grouped_mm_grads
from halo.kernels.nemotron_h import fused_relu2

logger = logging.getLogger(__name__)

_FP8_DTYPE = torch.float8_e4m3fn
_E4M3_MAX = 448.0
_SCALE_MIN = 1e-12
_TL_E4M3_MAX = tl.constexpr(448.0)
_TL_SCALE_MIN = tl.constexpr(1e-12)


def _is_plain_cuda(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda and type(tensor.data) is torch.Tensor


def _sm90_or_newer(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    major, _minor = torch.cuda.get_device_capability(device)
    return major >= 9


def _has_blockwise_scaled_mm() -> bool:
    scaling_type = getattr(F, "ScalingType", None)
    return (
        hasattr(F, "scaled_mm")
        and scaling_type is not None
        and hasattr(scaling_type, "BlockWise1x128")
        and hasattr(scaling_type, "BlockWise128x128")
    )


# ============================================================================================================
# Persistent Version-Keyed Weight Cache (quantizes once per optimizer step; CUDA-graph stable buffer pointers)
# ============================================================================================================


class _PersistentWeightEntry:
    __slots__ = ("ref", "version", "payload")

    def __init__(self, weight: torch.Tensor, version: int, payload: tuple[torch.Tensor, ...]):
        self.ref = weakref.ref(weight)
        self.version = version
        self.payload = payload


# Keyed by (id(weight), role) -> _PersistentWeightEntry
_WEIGHT_CACHE: dict[tuple[int, str], _PersistentWeightEntry] = {}


def _cache_get(weight: torch.Tensor, role: str) -> tuple[torch.Tensor, ...] | None:
    if not weight.is_leaf or type(weight.data) is not torch.Tensor:
        return None
    key = (id(weight), role)
    entry = _WEIGHT_CACHE.get(key)
    if entry is None or entry.ref() is not weight or entry.version != weight._version:
        return None
    return entry.payload


def _cache_put_inplace(weight: torch.Tensor, role: str, fresh: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    if not weight.is_leaf or type(weight.data) is not torch.Tensor:
        return fresh
    key = (id(weight), role)
    entry = _WEIGHT_CACHE.get(key)
    if (
        entry is not None
        and entry.ref() is weight
        and len(entry.payload) == len(fresh)
        and all(
            old.shape == new.shape and old.dtype == new.dtype and old.device == new.device
            for old, new in zip(entry.payload, fresh, strict=True)
        )
    ):
        for old, new in zip(entry.payload, fresh, strict=True):
            old.copy_(new)
        entry.version = weight._version
        return entry.payload

    def _evict(_ref, k=key):
        _WEIGHT_CACHE.pop(k, None)

    new_entry = _PersistentWeightEntry(weight, weight._version, fresh)
    new_entry.ref = weakref.ref(weight, _evict)
    _WEIGHT_CACHE[key] = new_entry
    return fresh


# ============================================================================================================
# Triton FP8 Quantization Kernels
# ============================================================================================================


@triton.jit(do_not_specialize=["M_rows"])
def _quant_rowwise_fp8_1pass_kernel(
    x_ptr,
    y_ptr,
    s_ptr,
    M_rows,
    K_cols,
    stride_xm,
    stride_xk,
    stride_ym,
    BLOCK_K: tl.constexpr,
):
    """Single-pass rowwise FP8 quantization when ``K_cols <= BLOCK_K`` (halves HBM traffic)."""
    row = tl.program_id(0).to(tl.int64)
    if row >= M_rows:
        return
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K_cols
    v = tl.load(x_ptr + row * stride_xm + offs * stride_xk, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(v), axis=0)
    scale = tl.maximum(amax / _TL_E4M3_MAX, _TL_SCALE_MIN)
    inv_scale = 1.0 / scale
    q = tl.clamp(v * inv_scale, -_TL_E4M3_MAX, _TL_E4M3_MAX).to(tl.float8e4nv)
    tl.store(y_ptr + row * stride_ym + offs, q, mask=mask)
    tl.store(s_ptr + row, scale)


@triton.jit(do_not_specialize=["M_rows"])
def _quant_rowwise_fp8_kernel(
    x_ptr,
    y_ptr,
    s_ptr,
    M_rows,
    K_cols,
    stride_xm,
    stride_xk,
    stride_ym,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= M_rows:
        return
    amax = 0.0
    for k0 in range(0, K_cols, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K_cols
        v = tl.load(x_ptr + row * stride_xm + offs * stride_xk, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    scale = tl.maximum(amax / _TL_E4M3_MAX, _TL_SCALE_MIN)
    inv_scale = 1.0 / scale
    tl.store(s_ptr + row, scale)
    for k0 in range(0, K_cols, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K_cols
        v = tl.load(x_ptr + row * stride_xm + offs * stride_xk, mask=mask, other=0.0).to(tl.float32)
        q = tl.clamp(v * inv_scale, -_TL_E4M3_MAX, _TL_E4M3_MAX).to(tl.float8e4nv)
        tl.store(y_ptr + row * stride_ym + offs, q, mask=mask)


@triton.jit(do_not_specialize=["M_rows"])
def _quant_blockwise_1x128_fp8_kernel(
    x_ptr,
    y_ptr,
    s_buf_ptr,
    M_rows,
    K_cols,
    K_pad,
    stride_xm,
    stride_xk,
    BLOCK_M: tl.constexpr,
):
    """Quantize [M, K] into [M, K_pad] FP8 and col-major scale buffer [K_pad//128, M]."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_kb = tl.program_id(1).to(tl.int64)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rk = pid_kb * 128 + tl.arange(0, 128)
    row_mask = rm < M_rows
    in_mask = row_mask[:, None] & (rk[None, :] < K_cols)
    out_mask = row_mask[:, None] & (rk[None, :] < K_pad)

    v = tl.load(
        x_ptr + rm[:, None] * stride_xm + rk[None, :] * stride_xk,
        mask=in_mask,
        other=0.0,
    ).to(tl.float32)
    amax = tl.max(tl.abs(v), axis=1)
    scale = tl.maximum(amax / _TL_E4M3_MAX, _TL_SCALE_MIN)
    inv_scale = 1.0 / scale
    q = tl.clamp(v * inv_scale[:, None], -_TL_E4M3_MAX, _TL_E4M3_MAX).to(tl.float8e4nv)

    tl.store(y_ptr + rm[:, None] * K_pad + rk[None, :], q, mask=out_mask)
    tl.store(s_buf_ptr + pid_kb * M_rows + rm, scale, mask=row_mask)


@triton.jit
def _quant_blockwise_128x128_fp8_kernel(
    w_ptr,
    y_ptr,
    s_ptr,
    N_rows,
    K_cols,
    N_pad,
    K_pad,
    stride_wn,
    stride_wk,
    num_kb,
    SUB_M: tl.constexpr,
):
    """Quantize [N, K] into [N_pad, K_pad] FP8 and [N_pad//128, K_pad//128] float32 block scales."""
    pid_nb = tl.program_id(0).to(tl.int64)
    pid_kb = tl.program_id(1).to(tl.int64)
    rk = pid_kb * 128 + tl.arange(0, 128)
    k_in = rk < K_cols
    k_out = rk < K_pad

    amax = 0.0
    for m0 in tl.static_range(0, 128, SUB_M):
        rm = pid_nb * 128 + m0 + tl.arange(0, SUB_M)
        in_mask = (rm[:, None] < N_rows) & k_in[None, :]
        v = tl.load(
            w_ptr + rm[:, None] * stride_wn + rk[None, :] * stride_wk,
            mask=in_mask,
            other=0.0,
        ).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.max(tl.abs(v), axis=1), axis=0))

    scale = tl.maximum(amax / _TL_E4M3_MAX, _TL_SCALE_MIN)
    inv_scale = 1.0 / scale
    tl.store(s_ptr + pid_nb * num_kb + pid_kb, scale)

    for m0 in tl.static_range(0, 128, SUB_M):
        rm = pid_nb * 128 + m0 + tl.arange(0, SUB_M)
        in_mask = (rm[:, None] < N_rows) & k_in[None, :]
        out_mask = (rm[:, None] < N_pad) & k_out[None, :]
        v = tl.load(
            w_ptr + rm[:, None] * stride_wn + rk[None, :] * stride_wk,
            mask=in_mask,
            other=0.0,
        ).to(tl.float32)
        q = tl.clamp(v * inv_scale, -_TL_E4M3_MAX, _TL_E4M3_MAX).to(tl.float8e4nv)
        tl.store(y_ptr + rm[:, None] * K_pad + rk[None, :], q, mask=out_mask)


@triton.jit(do_not_specialize=["M_rows"])
def _relu2_quant_rowwise_fp8_fwd_kernel(
    z_ptr,
    hq_ptr,
    sh_ptr,
    h_bf16_ptr,
    M_rows,
    I_cols,
    stride_zm,
    SAVE_BF16: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """Single-pass fused ``relu(z)^2`` + rowwise FP8 quantization when ``I_cols <= BLOCK_I``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= M_rows:
        return
    offs = tl.arange(0, BLOCK_I)
    mask = offs < I_cols
    z = tl.load(z_ptr + row * stride_zm + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.maximum(z, 0.0)
    h = r * r
    if SAVE_BF16:
        tl.store(h_bf16_ptr + row * I_cols + offs, h, mask=mask)
    amax = tl.max(tl.abs(h), axis=0)
    scale = tl.maximum(amax / _TL_E4M3_MAX, _TL_SCALE_MIN)
    inv_scale = 1.0 / scale
    q = tl.clamp(h * inv_scale, -_TL_E4M3_MAX, _TL_E4M3_MAX).to(tl.float8e4nv)
    tl.store(hq_ptr + row * I_cols + offs, q, mask=mask)
    tl.store(sh_ptr + row, scale)


@triton.jit(do_not_specialize=["M_rows"])
def _relu2_bwd_quant_rowwise_fp8_kernel(
    z_ptr,
    dh_ptr,
    dz_bf16_ptr,
    dzq_ptr,
    sdz_ptr,
    M_rows,
    I_cols,
    stride_zm,
    stride_dhm,
    SAVE_BF16: tl.constexpr,
    SAVE_FP8: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """Single-pass fused ``d_relu2(z, dh)`` + rowwise FP8 quantization when ``I_cols <= BLOCK_I``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= M_rows:
        return
    offs = tl.arange(0, BLOCK_I)
    mask = offs < I_cols
    z = tl.load(z_ptr + row * stride_zm + offs, mask=mask, other=0.0).to(tl.float32)
    dh = tl.load(dh_ptr + row * stride_dhm + offs, mask=mask, other=0.0).to(tl.float32)
    dz = tl.where(z > 0.0, 2.0 * z * dh, 0.0)
    if SAVE_BF16:
        tl.store(dz_bf16_ptr + row * I_cols + offs, dz, mask=mask)
    if SAVE_FP8:
        amax = tl.max(tl.abs(dz), axis=0)
        scale = tl.maximum(amax / _TL_E4M3_MAX, _TL_SCALE_MIN)
        inv_scale = 1.0 / scale
        q = tl.clamp(dz * inv_scale, -_TL_E4M3_MAX, _TL_E4M3_MAX).to(tl.float8e4nv)
        tl.store(dzq_ptr + row * I_cols + offs, q, mask=mask)
        tl.store(sdz_ptr + row, scale)


def quant_rowwise_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D tensor ``[M, K]`` row-wise to ``(float8_e4m3fn [M, K], float32 [M, 1])``."""
    if x.ndim != 2:
        raise ValueError(f"quant_rowwise_fp8 expects 2D tensor, got shape {tuple(x.shape)}")
    m, k = x.shape
    if not x.is_cuda:
        amax = x.float().abs().amax(dim=-1, keepdim=True)
        scale = (amax / _E4M3_MAX).clamp(min=_SCALE_MIN)
        q = (x.float() / scale).clamp(-_E4M3_MAX, _E4M3_MAX).to(_FP8_DTYPE)
        return q, scale
    y = torch.empty((m, k), device=x.device, dtype=_FP8_DTYPE)
    s = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    if m > 0 and k > 0:
        if k <= 4096:
            block_k = max(64, triton.next_power_of_2(k))
            _quant_rowwise_fp8_1pass_kernel[(m,)](
                x,
                y,
                s,
                m,
                k,
                x.stride(0),
                x.stride(1),
                y.stride(0),
                BLOCK_K=block_k,
                num_warps=4 if block_k <= 1024 else 8,
            )
        else:
            block_k = 2048
            _quant_rowwise_fp8_kernel[(m,)](
                x,
                y,
                s,
                m,
                k,
                x.stride(0),
                x.stride(1),
                y.stride(0),
                BLOCK_K=block_k,
                num_warps=8,
            )
    elif m > 0:
        s.fill_(_SCALE_MIN)
    return y, s


def quant_blockwise_1x128_fp8(x: torch.Tensor, *, pad_k_to_128: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D tensor ``[M, K]`` in ``1x128`` blocks along K, returning ``(q [M, K_pad], scale_a [M, K_pad//128])``
    where ``scale_a`` is column-major with strides ``(1, M)`` required by ``F.scaled_mm``."""
    if x.ndim != 2:
        raise ValueError(f"quant_blockwise_1x128_fp8 expects 2D tensor, got shape {tuple(x.shape)}")
    m, k = x.shape
    k_pad = ((k + 127) // 128) * 128 if pad_k_to_128 else k
    if k_pad % 128 != 0:
        raise ValueError(f"K={k_pad} must be divisible by 128 when pad_k_to_128=False")
    num_kb = k_pad // 128
    if not x.is_cuda:
        x_pad = F.pad(x.float(), (0, k_pad - k)) if k_pad != k else x.float()
        blk = x_pad.view(m, num_kb, 128)
        scale = (blk.abs().amax(dim=-1) / _E4M3_MAX).clamp(min=_SCALE_MIN)
        q = (blk / scale.unsqueeze(-1)).clamp(-_E4M3_MAX, _E4M3_MAX).to(_FP8_DTYPE).view(m, k_pad)
        return q, scale.t().contiguous().t()
    y = torch.empty((m, k_pad), device=x.device, dtype=_FP8_DTYPE)
    s_buf = torch.empty((num_kb, m), device=x.device, dtype=torch.float32)
    if m > 0 and k_pad > 0:
        block_m = 32
        grid = (triton.cdiv(m, block_m), num_kb)
        _quant_blockwise_1x128_fp8_kernel[grid](
            x,
            y,
            s_buf,
            m,
            k,
            k_pad,
            x.stride(0),
            x.stride(1),
            BLOCK_M=block_m,
            num_warps=4,
        )
    return y, s_buf.t()


def quant_blockwise_128x128_fp8(
    w: torch.Tensor,
    *,
    pad_m_to_128: bool = True,
    pad_k_to_128: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D tensor ``[N, K]`` in ``128x128`` blocks, returning ``(wq [N_pad, K_pad], sw [N_pad//128, K_pad//128])``."""
    if w.ndim != 2:
        raise ValueError(f"quant_blockwise_128x128_fp8 expects 2D tensor, got shape {tuple(w.shape)}")
    n, k = w.shape
    n_pad = ((n + 127) // 128) * 128 if pad_m_to_128 else n
    k_pad = ((k + 127) // 128) * 128 if pad_k_to_128 else k
    if n_pad % 128 != 0 or k_pad % 128 != 0:
        raise ValueError(f"Weight shape {(n_pad, k_pad)} must be divisible by 128")
    num_nb = n_pad // 128
    num_kb = k_pad // 128
    if not w.is_cuda:
        w_pad = F.pad(w.float(), (0, k_pad - k, 0, n_pad - n))
        blk = w_pad.view(num_nb, 128, num_kb, 128)
        sw = (blk.abs().amax(dim=(1, 3)) / _E4M3_MAX).clamp(min=_SCALE_MIN)
        wq = (blk / sw[:, None, :, None]).clamp(-_E4M3_MAX, _E4M3_MAX).to(_FP8_DTYPE).view(n_pad, k_pad)
        return wq, sw
    wq = torch.empty((n_pad, k_pad), device=w.device, dtype=_FP8_DTYPE)
    sw = torch.empty((num_nb, num_kb), device=w.device, dtype=torch.float32)
    if num_nb > 0 and num_kb > 0:
        _quant_blockwise_128x128_fp8_kernel[(num_nb, num_kb)](
            w,
            wq,
            sw,
            n,
            k,
            n_pad,
            k_pad,
            w.stride(0),
            w.stride(1),
            num_kb,
            SUB_M=32,
            num_warps=4,
        )
    return wq, sw


def _get_dense_weight_blockwise(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cached ``(wq [N_pad, K_pad], sw_t [K_pad//128, N_pad//128], wq_t [K_pad, N_pad], sw_col [N_pad//128, K_pad//128])``."""
    cached = _cache_get(w, "dense_bw")
    if cached is not None:
        return cached  # type: ignore[return-value]
    with torch.no_grad():
        wq, sw = quant_blockwise_128x128_fp8(w)
        sw_t = sw.t()
        wq_t = wq.t().contiguous()
        sw_col = sw.t().contiguous().t()
    return _cache_put_inplace(w, "dense_bw", (wq, sw_t, wq_t, sw_col))  # type: ignore[return-value]


def _get_dense_weight_rowwise(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cached ``(wq_fwd [N, K], sw_fwd [N, 1], wq_bwd [K, N], sw_bwd [K, 1])``."""
    cached = _cache_get(w, "dense_rw")
    if cached is not None:
        return cached  # type: ignore[return-value]
    with torch.no_grad():
        wq_fwd, sw_fwd = quant_rowwise_fp8(w)
        wq_bwd, sw_bwd = quant_rowwise_fp8(w.t())
    return _cache_put_inplace(w, "dense_rw", (wq_fwd, sw_fwd, wq_bwd, sw_bwd))  # type: ignore[return-value]


def _fp8_dense_mm_blockwise_fwd(x2d: torch.Tensor, w: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    n, k = w.shape
    wq, sw_t, _wq_t, _sw_col = _get_dense_weight_blockwise(w)
    xq, sa_col = quant_blockwise_1x128_fp8(x2d, pad_k_to_128=True)
    y = F.scaled_mm(
        xq,
        wq.t(),
        scale_a=sa_col,
        scale_recipe_a=F.ScalingType.BlockWise1x128,
        scale_b=sw_t,
        scale_recipe_b=F.ScalingType.BlockWise128x128,
        output_dtype=out_dtype,
        use_fast_accum=True,
    )
    return y[:, :n] if y.shape[1] != n else y


def _fp8_dense_mm_blockwise_dgrad(dy2d: torch.Tensor, w: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    _n, k = w.shape
    _wq, _sw_t, wq_t, sw_col = _get_dense_weight_blockwise(w)
    dyq, sdy_col = quant_blockwise_1x128_fp8(dy2d, pad_k_to_128=True)
    dx = F.scaled_mm(
        dyq,
        wq_t.t(),
        scale_a=sdy_col,
        scale_recipe_a=F.ScalingType.BlockWise1x128,
        scale_b=sw_col,
        scale_recipe_b=F.ScalingType.BlockWise128x128,
        output_dtype=out_dtype,
        use_fast_accum=True,
    )
    return dx[:, :k] if dx.shape[1] != k else dx


def _fp8_dense_mm_rowwise_fwd(x2d: torch.Tensor, w: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    wq_fwd, sw_fwd, _wq_bwd, _sw_bwd = _get_dense_weight_rowwise(w)
    xq, sx = quant_rowwise_fp8(x2d)
    return torch._scaled_mm(
        xq,
        wq_fwd.t(),
        scale_a=sx,
        scale_b=sw_fwd.t(),
        out_dtype=out_dtype,
        use_fast_accum=True,
    )


def _fp8_dense_mm_rowwise_dgrad(dy2d: torch.Tensor, w: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    _wq_fwd, _sw_fwd, wq_bwd, sw_bwd = _get_dense_weight_rowwise(w)
    dyq, sdy = quant_rowwise_fp8(dy2d)
    return torch._scaled_mm(
        dyq,
        wq_bwd.t(),
        scale_a=sdy,
        scale_b=sw_bwd.t(),
        out_dtype=out_dtype,
        use_fast_accum=True,
    )


class FP8LinearFunction(torch.autograd.Function):
    """Hopper SM90 FP8 linear ``x @ w.T + bias`` supporting ``blockwise`` (1x128 x 128x128) and ``rowwise``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        recipe: str,
    ) -> torch.Tensor:
        orig_shape = x.shape
        k = orig_shape[-1]
        x2d = x.reshape(-1, k)
        m = x2d.shape[0]
        n = weight.shape[0]
        out_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16

        if m == 0:
            ctx.save_for_backward(x, weight)
            ctx.has_bias = bias is not None
            ctx.recipe = recipe
            return torch.empty((*orig_shape[:-1], n), device=x.device, dtype=out_dtype)

        if recipe == "blockwise":
            y2d = _fp8_dense_mm_blockwise_fwd(x2d, weight, out_dtype)
        else:
            y2d = _fp8_dense_mm_rowwise_fwd(x2d, weight, out_dtype)

        if bias is not None:
            y2d = y2d + bias.to(out_dtype)

        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.recipe = recipe
        return y2d.view(*orig_shape[:-1], n)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight = ctx.saved_tensors
        orig_shape = x.shape
        k = orig_shape[-1]
        n = weight.shape[0]
        x2d = x.reshape(-1, k)
        dy2d = grad_output.reshape(-1, n)
        m = x2d.shape[0]

        grad_x = grad_w = grad_bias = None
        if ctx.needs_input_grad[0]:
            if m == 0:
                grad_x = torch.zeros_like(x)
            else:
                dx_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
                if ctx.recipe == "blockwise":
                    dx2d = _fp8_dense_mm_blockwise_dgrad(dy2d, weight, dx_dtype)
                else:
                    dx2d = _fp8_dense_mm_rowwise_dgrad(dy2d, weight, dx_dtype)
                grad_x = dx2d.to(x.dtype).view(orig_shape)

        if ctx.needs_input_grad[1]:
            if m == 0:
                grad_w = torch.zeros_like(weight)
            elif env_flag("HALO_FP8_WGRAD", False) and (m % 16 == 0) and (n % 16 == 0) and (k % 16 == 0):
                mm_dtype = weight.dtype if weight.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
                dyt_q, s_dyt = quant_rowwise_fp8(dy2d.t())
                xt_q, s_xt = quant_rowwise_fp8(x2d.t())
                grad_w = torch._scaled_mm(
                    dyt_q,
                    xt_q.t(),
                    scale_a=s_dyt,
                    scale_b=s_xt.t(),
                    out_dtype=mm_dtype,
                    use_fast_accum=True,
                ).to(weight.dtype)
            else:
                compute_dtype = x2d.dtype if x2d.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
                grad_w = torch.matmul(dy2d.to(compute_dtype).t(), x2d.to(compute_dtype)).to(weight.dtype)

        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_bias = dy2d.sum(dim=0).to(ctx.bias_dtype)

        return grad_x, grad_w, grad_bias, None


def _resolve_dense_recipe(recipe: str | None) -> str:
    chosen = (recipe or env_str("HALO_FP8_DENSE_RECIPE", "rowwise") or "rowwise").strip().lower()
    if chosen == "blockwise" and not _has_blockwise_scaled_mm():
        return "rowwise"
    return "blockwise" if chosen == "blockwise" else "rowwise"


def fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    recipe: str | None = None,
) -> torch.Tensor:
    """Drop-in SM90 FP8 ``F.linear`` with automatic BF16 fallback on unsupported shapes/devices."""
    n, k = weight.shape
    m = x.numel() // k if k > 0 else 0
    if (
        not _is_plain_cuda(x)
        or not _is_plain_cuda(weight)
        or not _sm90_or_newer(x.device)
        or k % 16 != 0
        or n % 16 != 0
        or (0 < m < 16)
    ):
        return F.linear(x, weight, bias)
    resolved = _resolve_dense_recipe(recipe)
    return FP8LinearFunction.apply(x, weight, bias, resolved)


def _is_target_nemotron_dense_linear(name: str, mod: nn.Module, parent: nn.Module | None) -> bool:
    if type(mod) is not nn.Linear or parent is None:
        return False
    parent_name = type(parent).__name__
    if "Mamba" in parent_name and name.endswith(".in_proj"):
        return True
    if env_flag("HALO_NEMOTRON_FP8_DENSE_ALL", False):
        if "Mamba" in parent_name and name.endswith(".out_proj"):
            return True
        if ("shared_experts." in name or ".shared_experts" in name) and name.endswith((".up_proj", ".down_proj")):
            return True
    return False


def patch_nemotron_fp8_dense(model: nn.Module, *, recipe: str | None = None) -> int:
    """When ``HALO_NEMOTRON_FP8_DENSE=1``, patch ONLY Mamba ``in_proj``/``out_proj`` and MoE
    ``shared_experts.{up_proj,down_proj}`` (excluding routers, norms, attention, embeddings, ``lm_head``)."""
    if not env_flag("HALO_NEMOTRON_FP8_DENSE", False):
        return 0
    modules = dict(model.named_modules())
    patched = 0
    resolved = _resolve_dense_recipe(recipe)
    for name, mod in modules.items():
        if getattr(mod, "_halo_fp8_patched", False):
            continue
        parent_path = name.rpartition(".")[0]
        parent = modules.get(parent_path) if parent_path else None
        if not _is_target_nemotron_dense_linear(name, mod, parent):
            continue
        orig_forward = mod.forward

        @functools.wraps(orig_forward)
        def _fp8_forward(x: torch.Tensor, _m=mod, _orig=orig_forward, _r=resolved) -> torch.Tensor:
            if not _m.training or not _is_plain_cuda(x) or not _is_plain_cuda(_m.weight):
                return _orig(x)
            return fp8_linear(x, _m.weight, _m.bias, recipe=_r)

        mod._halo_fp8_orig_forward = orig_forward
        mod._halo_fp8_patched = True
        mod._halo_fp8_recipe = resolved
        mod.forward = _fp8_forward
        patched += 1
    return patched


def refresh_nemotron_fp8_weight_cache(model: nn.Module) -> None:
    """Re-quantize stale cached weights into their persistent buffers outside any CUDA Graph capture/replay."""
    for mod in model.modules():
        if getattr(mod, "_halo_fp8_patched", False) and _is_plain_cuda(mod.weight):
            recipe = getattr(mod, "_halo_fp8_recipe", "blockwise")
            if recipe == "blockwise":
                _get_dense_weight_blockwise(mod.weight)
            else:
                _get_dense_weight_rowwise(mod.weight)


# ============================================================================================================
# Hopper SM90 RowWise FP8 MoE Grouped FFN (torch._scaled_grouped_mm + BF16 wgrad)
# ============================================================================================================


def _quant_experts_rowwise_pair(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cached ``(w_fwd_nt_q [E, N, K], s_fwd [E, N], w_bwd_q [E, K, N], s_bwd [E, K])`` for ``w [E, K, N]``."""
    cached = _cache_get(w, "moe_rw")
    if cached is not None:
        return cached  # type: ignore[return-value]
    E, K, N = w.shape
    with torch.no_grad():
        w_fwd_nt = w.transpose(-2, -1).contiguous()  # [E, N, K]
        q_fwd_flat, s_fwd_flat = quant_rowwise_fp8(w_fwd_nt.reshape(E * N, K))
        w_fwd_q = q_fwd_flat.view(E, N, K)
        s_fwd = s_fwd_flat.view(E, N)

        w_bwd = w.contiguous()  # [E, K, N]
        q_bwd_flat, s_bwd_flat = quant_rowwise_fp8(w_bwd.reshape(E * K, N))
        w_bwd_q = q_bwd_flat.view(E, K, N)
        s_bwd = s_bwd_flat.view(E, K)
    return _cache_put_inplace(w, "moe_rw", (w_fwd_q, s_fwd, w_bwd_q, s_bwd))  # type: ignore[return-value]


def _fused_relu2_quant_rowwise(z: torch.Tensor, *, save_bf16: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    m, i_dim = z.shape
    if not z.is_cuda or i_dim > 4096 or m == 0:
        h = fused_relu2(z)
        hq, sh = quant_rowwise_fp8(h)
        return hq, sh.squeeze(-1), (h if save_bf16 else None)
    hq = torch.empty((m, i_dim), device=z.device, dtype=_FP8_DTYPE)
    sh = torch.empty((m,), device=z.device, dtype=torch.float32)
    h_bf16 = torch.empty((m, i_dim), device=z.device, dtype=z.dtype) if save_bf16 else hq
    block_i = max(64, triton.next_power_of_2(i_dim))
    _relu2_quant_rowwise_fp8_fwd_kernel[(m,)](
        z,
        hq,
        sh,
        h_bf16,
        m,
        i_dim,
        z.stride(0),
        SAVE_BF16=save_bf16,
        BLOCK_I=block_i,
        num_warps=4 if block_i <= 1024 else 8,
    )
    return hq, sh, (h_bf16 if save_bf16 else None)


def _fused_relu2_bwd_quant_rowwise(
    z: torch.Tensor,
    dh: torch.Tensor,
    *,
    save_bf16: bool,
    save_fp8: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    m, i_dim = z.shape
    if not z.is_cuda or i_dim > 4096 or m == 0:
        dz = torch.where(z > 0, 2.0 * z.float() * dh.float(), 0.0).to(z.dtype)
        dzq, sdz = quant_rowwise_fp8(dz) if save_fp8 else (None, None)
        return (dz if save_bf16 else None), dzq, (sdz.squeeze(-1) if sdz is not None else None)
    dz_bf16 = torch.empty((m, i_dim), device=z.device, dtype=z.dtype) if save_bf16 else z
    dzq = torch.empty((m, i_dim), device=z.device, dtype=_FP8_DTYPE) if save_fp8 else z
    sdz = torch.empty((m,), device=z.device, dtype=torch.float32) if save_fp8 else z
    block_i = max(64, triton.next_power_of_2(i_dim))
    _relu2_bwd_quant_rowwise_fp8_kernel[(m,)](
        z,
        dh,
        dz_bf16,
        dzq,
        sdz,
        m,
        i_dim,
        z.stride(0),
        dh.stride(0),
        SAVE_BF16=save_bf16,
        SAVE_FP8=save_fp8,
        BLOCK_I=block_i,
        num_warps=4 if block_i <= 1024 else 8,
    )
    return (dz_bf16 if save_bf16 else None), (dzq if save_fp8 else None), (sdz if save_fp8 else None)


class FP8MoEFFNFunction(torch.autograd.Function):
    """RowWise ``torch._scaled_grouped_mm`` MoE FFN with fused ``relu2 + fp8_quant`` and BF16 ``grouped_mm_grads`` wgrad."""

    @staticmethod
    def forward(
        ctx,
        sorted_tokens: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        offs_i32 = offs.to(torch.int32)
        m_tot, h_dim = sorted_tokens.shape
        out_dtype = sorted_tokens.dtype if sorted_tokens.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16

        if m_tot == 0:
            ctx.save_for_backward(sorted_tokens, sorted_tokens, sorted_tokens, w_up, w_down, offs_i32)
            return torch.zeros((0, w_down.shape[2]), device=sorted_tokens.device, dtype=out_dtype)

        w_up_fwd_q, s_up_fwd, _w_up_bwd_q, _s_up_bwd = _quant_experts_rowwise_pair(w_up)
        w_dn_fwd_q, s_dn_fwd, _w_dn_bwd_q, _s_dn_bwd = _quant_experts_rowwise_pair(w_down)

        xq, sx = quant_rowwise_fp8(sorted_tokens)
        z = torch._scaled_grouped_mm(
            xq,
            w_up_fwd_q.transpose(-2, -1),
            scale_a=sx.squeeze(-1),
            scale_b=s_up_fwd,
            offs=offs_i32,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
        hq, sh, h_bf16 = _fused_relu2_quant_rowwise(z, save_bf16=ctx.needs_input_grad[2])
        out = torch._scaled_grouped_mm(
            hq,
            w_dn_fwd_q.transpose(-2, -1),
            scale_a=sh,
            scale_b=s_dn_fwd,
            offs=offs_i32,
            out_dtype=out_dtype,
            use_fast_accum=True,
        )
        ctx.save_for_backward(sorted_tokens, z, h_bf16 if h_bf16 is not None else z.new_empty(0), w_up, w_down, offs_i32)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        sorted_tokens, z, h_bf16, w_up, w_down, offs_i32 = ctx.saved_tensors
        m_tot = sorted_tokens.shape[0]
        needs_x, needs_w_up, needs_w_down = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]

        if m_tot == 0:
            return (
                torch.zeros_like(sorted_tokens) if needs_x else None,
                torch.zeros_like(w_up) if needs_w_up else None,
                torch.zeros_like(w_down) if needs_w_down else None,
                None,
            )

        if any(s == 0 for s in grad_output.stride()):
            grad_output = grad_output.contiguous()

        compute_dtype = sorted_tokens.dtype if sorted_tokens.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        grad_out_c = grad_output.to(compute_dtype)

        # 1. dgrad through w_down: dh = grad_output @ w_down^T
        _dn_fwd_q, _s_dn_fwd, w_dn_bwd_q, s_dn_bwd = _quant_experts_rowwise_pair(w_down)
        go_q, go_s = quant_rowwise_fp8(grad_out_c)
        dh = torch._scaled_grouped_mm(
            go_q,
            w_dn_bwd_q.transpose(-2, -1),
            scale_a=go_s.squeeze(-1),
            scale_b=s_dn_bwd,
            offs=offs_i32,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )

        # 2. wgrad through w_down (BF16 grouped_mm / quack)
        grad_w_down = None
        if needs_w_down:
            _, grad_w_down = grouped_mm_grads(
                h_bf16.to(compute_dtype), w_down.to(compute_dtype), grad_out_c, offs_i32, needs_a=False, needs_b=True
            )
            if grad_w_down is not None and grad_w_down.dtype != w_down.dtype:
                grad_w_down = grad_w_down.to(w_down.dtype)

        # 3. Fused relu2 backward + optional FP8 quant of dz
        dz_bf16, dz_q, dz_s = _fused_relu2_bwd_quant_rowwise(
            z, dh, save_bf16=needs_w_up, save_fp8=needs_x
        )

        # 4. dgrad through w_up: dx = dz @ w_up^T
        grad_x = None
        if needs_x:
            _up_fwd_q, _s_up_fwd, w_up_bwd_q, s_up_bwd = _quant_experts_rowwise_pair(w_up)
            grad_x = torch._scaled_grouped_mm(
                dz_q,
                w_up_bwd_q.transpose(-2, -1),
                scale_a=dz_s,
                scale_b=s_up_bwd,
                offs=offs_i32,
                out_dtype=compute_dtype,
                use_fast_accum=True,
            ).to(sorted_tokens.dtype)

        # 5. wgrad through w_up (BF16 grouped_mm / quack)
        grad_w_up = None
        if needs_w_up:
            _, grad_w_up = grouped_mm_grads(
                sorted_tokens.to(compute_dtype), w_up.to(compute_dtype), dz_bf16.to(compute_dtype), offs_i32, needs_a=False, needs_b=True
            )
            if grad_w_up is not None and grad_w_up.dtype != w_up.dtype:
                grad_w_up = grad_w_up.to(w_up.dtype)

        return grad_x, grad_w_up, grad_w_down, None


def fp8_moe_ffn(
    sorted_tokens: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """When ``HALO_NEMOTRON_FP8_MOE=1`` on Hopper SM90+, run RowWise ``torch._scaled_grouped_mm`` on forward
    (with fused ``relu2 + fp8_quant``) and dgrad, and BF16 ``grouped_mm_grads`` on wgrad."""
    h_dim, i_dim = w_up.shape[1], w_up.shape[2]
    if (
        not env_flag("HALO_NEMOTRON_FP8_MOE", False)
        or not hasattr(torch, "_scaled_grouped_mm")
        or not _is_plain_cuda(sorted_tokens)
        or not _is_plain_cuda(w_up)
        or not _is_plain_cuda(w_down)
        or not _sm90_or_newer(sorted_tokens.device)
        or h_dim % 16 != 0
        or i_dim % 16 != 0
    ):
        offs_i32 = offs.to(torch.int32)
        dtype = sorted_tokens.dtype if sorted_tokens.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        up = grouped_mm(sorted_tokens.to(dtype), w_up.to(dtype), offs=offs_i32)
        return grouped_mm(fused_relu2(up), w_down.to(dtype), offs=offs_i32)
    return FP8MoEFFNFunction.apply(sorted_tokens, w_up, w_down, offs)


def patch_nemotron_fp8_moe(model: nn.Module) -> int:
    """When ``HALO_NEMOTRON_FP8_MOE=1``, patch ``EPNemotronHMoELayer._grouped_expert_ffn`` instances to use
    ``fp8_moe_ffn`` when eligible (CUDA, no expert LoRA, ReLUSquaredActivation)."""
    if not env_flag("HALO_NEMOTRON_FP8_MOE", False):
        return 0
    patched = 0
    for mod in model.modules():
        if type(mod).__name__ != "EPNemotronHMoELayer" or getattr(mod, "_halo_fp8_moe_patched", False):
            continue
        orig_ffn = mod._grouped_expert_ffn

        @functools.wraps(orig_ffn)
        def _fp8_ffn(
            sorted_tokens: torch.Tensor,
            offs: torch.Tensor,
            sorted_expert_ids: torch.Tensor,
            output_dtype: torch.dtype,
            _m=mod,
            _orig=orig_ffn,
        ) -> torch.Tensor:
            if (
                not _m.training
                or not _m._use_fused_relu2
                or (_m._expert_adapters_enabled and bool(_m._expert_lora_attrs))
                or not _is_plain_cuda(sorted_tokens)
                or not _is_plain_cuda(_m.up_proj)
                or not _is_plain_cuda(_m.down_proj)
            ):
                return _orig(sorted_tokens, offs, sorted_expert_ids, output_dtype)
            return fp8_moe_ffn(sorted_tokens, _m.up_proj, _m.down_proj, offs)

        mod._halo_fp8_orig_ffn = orig_ffn
        mod._halo_fp8_moe_patched = True
        mod._grouped_expert_ffn = _fp8_ffn
        patched += 1
    return patched
