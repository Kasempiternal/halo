"""Compacted masked-token fused Gemma4RMSNorm + softcap cross-entropy for large vocabularies.

Provides chunked GEMM + in-place softcap CE (compacting out ``label == -100`` rows before projection)
and an exact softcap Cut Cross-Entropy fallback with zero ``[rows, V]`` HBM logits materialization."""

from __future__ import annotations

import functools
import importlib
import logging
import math
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import expm1 as tl_expm1
from triton.language.extra.libdevice import log1p as tl_log1p
from triton.language.extra.libdevice import tanh as tl_tanh

from halo.env import env_flag, env_non_negative_int
from halo.hardware import is_hopper_gpu
from halo.kernels.gemma4_cuda_ops import get_gemma4_cuda_ext
from halo.kernels.tied_embed_grad import (
    is_tied_embed_weight_registered,
    tied_embed_weight_key,
    try_stash_tied_lm_head_grad,
)

logger = logging.getLogger(__name__)

LABEL_IGNORE_INDEX = -100

# Tuned defaults for Hopper H100/H200 (V=262144, H=2816); updated dynamically by tuning or explicit args.
_DEFAULT_CHUNK_ROWS = 4096
_DEFAULT_CE_BLOCK_SIZE = 4096
_DEFAULT_CE_NUM_WARPS = 8
_TIGHT_VRAM_BYTES = 8 * 1024 * 1024 * 1024
_SCALE_CAST_BLOCK_SIZE = 4096
_LN2 = tl.constexpr(math.log(2.0))
_LOG2E = tl.constexpr(1.4426950408889634)
_QUACK_SOFTCAP_MAX_CAP = 35.0
_sm_count_cache: dict[int, int] = {}


def _persistent_dw_grid(device: torch.device, numel: int, block_size: int = _SCALE_CAST_BLOCK_SIZE) -> int:
    """Persistent CTA grid (~4x SMs) so grad_loss==1.0 exits in ~2us instead of launching ~180k CTAs."""
    n_blocks = triton.cdiv(numel, block_size)
    if device.type != "cuda":
        return max(1, n_blocks)
    dev_idx = 0 if device.index is None else device.index
    n_sms = _sm_count_cache.get(dev_idx)
    if n_sms is None:
        n_sms = torch.cuda.get_device_properties(device).multi_processor_count
        _sm_count_cache[dev_idx] = n_sms
    return max(1, min(4 * n_sms, n_blocks))


@triton.jit
def _mufu_tanh_f32(x):
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;",
        "=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit(do_not_specialize=["n_valid", "seq_valid", "stride_xb", "stride_xs", "stride_xh", "stride_oh"])
def _compact_rmsnorm_fwd_kernel(
    x_ptr,
    norm_w_ptr,
    valid_idx_ptr,
    out_ptr,
    rstd_ptr,
    n_valid,
    seq_valid,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_oh,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    APPLY_NORM: tl.constexpr,
    HAS_NORM_W: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_valid:
        return

    idx = tl.load(valid_idx_ptr + row).to(tl.int64)
    b = idx // seq_valid
    s = idx % seq_valid
    x_row_ptr = x_ptr + b * stride_xb + s * stride_xs
    out_row_ptr = out_ptr + row * stride_oh

    if BLOCK_H >= H:
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        x = tl.load(x_row_ptr + cols * stride_xh, mask=mask, other=0.0).to(tl.float32)
        if APPLY_NORM:
            mean_sq = tl.sum(x * x, axis=0) / H
            rstd = tl.rsqrt(mean_sq + eps)
            tl.store(rstd_ptr + row, rstd)
            y = x * rstd
            if HAS_NORM_W:
                w = tl.load(norm_w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
                y = y * w
        else:
            y = x
        tl.store(out_row_ptr + cols, y.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        sum_sq = 0.0
        for off in range(0, H, BLOCK_H):
            cols = off + tl.arange(0, BLOCK_H)
            mask = cols < H
            x = tl.load(x_row_ptr + cols * stride_xh, mask=mask, other=0.0).to(tl.float32)
            if APPLY_NORM:
                sum_sq += tl.sum(x * x, axis=0)
            else:
                tl.store(out_row_ptr + cols, x.to(out_ptr.dtype.element_ty), mask=mask)
        if APPLY_NORM:
            rstd = tl.rsqrt(sum_sq / H + eps)
            tl.store(rstd_ptr + row, rstd)
            for off in range(0, H, BLOCK_H):
                cols = off + tl.arange(0, BLOCK_H)
                mask = cols < H
                x = tl.load(x_row_ptr + cols * stride_xh, mask=mask, other=0.0).to(tl.float32)
                y = x * rstd
                if HAS_NORM_W:
                    w = tl.load(norm_w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
                    y = y * w
                tl.store(out_row_ptr + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=[
        "n_valid",
        "seq_valid",
        "stride_xb",
        "stride_xs",
        "stride_xh",
        "stride_dy",
        "stride_ghb",
        "stride_ghs",
        "stride_ghh",
    ]
)
def _rmsnorm_bwd_scatter_kernel(
    x_ptr,
    norm_w_ptr,
    dy_ptr,
    rstd_ptr,
    valid_idx_ptr,
    grad_loss_ptr,
    gh_ptr,
    partial_dw_ptr,
    n_valid,
    seq_valid,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_dy,
    stride_ghb,
    stride_ghs,
    stride_ghh,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_NORM_W: tl.constexpr,
    NEEDS_H: tl.constexpr,
    NEEDS_NORM_W: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    g = tl.load(grad_loss_ptr).to(tl.float32)

    if BLOCK_H >= H:
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        if HAS_NORM_W:
            w = tl.load(norm_w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        acc_dw = tl.zeros((BLOCK_H,), dtype=tl.float32)

        for row in range(pid, n_valid, num_ctas):
            idx = tl.load(valid_idx_ptr + row).to(tl.int64)
            b = idx // seq_valid
            s = idx % seq_valid
            x = tl.load(x_ptr + b * stride_xb + s * stride_xs + cols * stride_xh, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
            if g != 1.0:
                dy = dy * g
            rstd = tl.load(rstd_ptr + row).to(tl.float32)
            x_hat = x * rstd
            if NEEDS_NORM_W:
                acc_dw += dy * x_hat
            if NEEDS_H:
                m = dy * w if HAS_NORM_W else dy
                c = tl.sum(m * x_hat, axis=0) / H
                dx = rstd * (m - x_hat * c)
                tl.store(
                    gh_ptr + b * stride_ghb + s * stride_ghs + cols * stride_ghh,
                    dx.to(gh_ptr.dtype.element_ty),
                    mask=mask,
                )

        if NEEDS_NORM_W:
            tl.store(partial_dw_ptr + pid * H + cols, acc_dw, mask=mask)
    else:
        for row in range(pid, n_valid, num_ctas):
            idx = tl.load(valid_idx_ptr + row).to(tl.int64)
            b = idx // seq_valid
            s = idx % seq_valid
            rstd = tl.load(rstd_ptr + row).to(tl.float32)
            c_acc = 0.0
            for off in range(0, H, BLOCK_H):
                cols = off + tl.arange(0, BLOCK_H)
                mask = cols < H
                x = tl.load(x_ptr + b * stride_xb + s * stride_xs + cols * stride_xh, mask=mask, other=0.0).to(
                    tl.float32
                )
                dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
                if g != 1.0:
                    dy = dy * g
                x_hat = x * rstd
                if NEEDS_NORM_W:
                    tl.atomic_add(partial_dw_ptr + cols, dy * x_hat, mask=mask)
                if NEEDS_H:
                    if HAS_NORM_W:
                        w = tl.load(norm_w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
                        m = dy * w
                    else:
                        m = dy
                    c_acc += tl.sum(m * x_hat, axis=0)
            if NEEDS_H:
                c = c_acc / H
                for off in range(0, H, BLOCK_H):
                    cols = off + tl.arange(0, BLOCK_H)
                    mask = cols < H
                    x = tl.load(x_ptr + b * stride_xb + s * stride_xs + cols * stride_xh, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
                    if g != 1.0:
                        dy = dy * g
                    x_hat = x * rstd
                    if HAS_NORM_W:
                        w = tl.load(norm_w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
                        m = dy * w
                    else:
                        m = dy
                    dx = rstd * (m - x_hat * c)
                    tl.store(
                        gh_ptr + b * stride_ghb + s * stride_ghs + cols * stride_ghh,
                        dx.to(gh_ptr.dtype.element_ty),
                        mask=mask,
                    )


@triton.jit(do_not_specialize=["n_valid", "seq_valid", "stride_dy", "stride_ghb", "stride_ghs", "stride_ghh"])
def _scale_scatter_dh_kernel(
    dy_ptr,
    valid_idx_ptr,
    grad_loss_ptr,
    gh_ptr,
    n_valid,
    seq_valid,
    stride_dy,
    stride_ghb,
    stride_ghs,
    stride_ghh,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_valid:
        return
    idx = tl.load(valid_idx_ptr + row).to(tl.int64)
    b = idx // seq_valid
    s = idx % seq_valid
    g = tl.load(grad_loss_ptr).to(tl.float32)

    for off in range(0, H, BLOCK_H):
        cols = off + tl.arange(0, BLOCK_H)
        mask = cols < H
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        if g != 1.0:
            dy = dy * g
        tl.store(
            gh_ptr + b * stride_ghb + s * stride_ghs + cols * stride_ghh,
            dy.to(gh_ptr.dtype.element_ty),
            mask=mask,
        )


@triton.jit(do_not_specialize=["numel"])
def _scale_dw_inplace_kernel(
    dw_ptr,
    grad_loss_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    g = tl.load(grad_loss_ptr).to(tl.float32)
    if g == 1.0:
        return
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64) * BLOCK_SIZE
    n = numel.to(tl.int64)
    cur = pid * BLOCK_SIZE
    while cur < n:
        idx = cur + tl.arange(0, BLOCK_SIZE)
        mask = idx < n
        vals = tl.load(dw_ptr + idx, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) * g
        tl.store(dw_ptr + idx, vals.to(dw_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")
        cur += stride


@triton.jit(do_not_specialize=["numel"])
def _scale_cast_dw_kernel(
    dw_ptr,
    out_ptr,
    grad_loss_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64) * BLOCK_SIZE
    g = tl.load(grad_loss_ptr).to(tl.float32)
    n = numel.to(tl.int64)
    cur = pid * BLOCK_SIZE
    while cur < n:
        idx = cur + tl.arange(0, BLOCK_SIZE)
        mask = idx < n
        vals = tl.load(dw_ptr + idx, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if g != 1.0:
            vals = vals * g
        tl.store(out_ptr + idx, vals.to(out_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")
        cur += stride


# ---------------------------------------------------------------------------
# Variant 1b: Hopper SM90 Softcapped QuACK Scaled-Exp Linear Cross-Entropy
# Eliminates BF16 logit quantization + standalone CE pass via WGMMA epilogue.
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["M", "T", "D", "V", "stride_xm", "ignore_index", "cap", "inv_cap", "inv_denom_scalar"])
def _softcap_lce_glue_row_kernel(
    kk_ptr,
    raw_max_ptr,
    sum_exp_ptr,
    x_ptr,
    target_ptr,
    ay_ptr,
    e_ptr,
    loss_ptr,
    correct_ptr,
    kr_ptr,
    v_ptr,
    xs_ptr,
    inv_denom_ptr,
    M,
    T,
    D,
    V,
    stride_xm,
    ignore_index,
    cap,
    inv_cap,
    inv_denom_scalar,
    TILE_N1: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    HAS_INV_DENOM_PTR: tl.constexpr,
    WRITE_E_FIX: tl.constexpr,
    WRITE_XS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    offs_t = tl.arange(0, BLOCK_T)
    mt = offs_t < T
    se = tl.load(sum_exp_ptr + i * T + offs_t, mask=mt, other=0.0)
    k = tl.load(kk_ptr + i * T + offs_t, mask=mt, other=-float("inf"))
    k_r = tl.max(tl.where(mt, k, -float("inf")), 0)
    se_total = tl.sum(tl.where(mt, se * tl.exp2(k - k_r), 0.0), 0)
    lse = k_r * _LN2 + tl.log(se_total)

    y = tl.load(target_ptr + i).to(tl.int64)
    valid = (y != ignore_index) & (y >= 0) & (y < V)
    ay = tl.load(ay_ptr + i, mask=valid, other=0.0)
    if HAS_SOFTCAP:
        ty = _mufu_tanh_f32(ay * inv_cap)
        zy = ty * cap
        sech2_y = 1.0 - ty * ty
    else:
        zy = ay
        sech2_y = 1.0

    amax = tl.load(raw_max_ptr + i * T + offs_t, mask=mt, other=-float("inf"))
    global_amax = tl.max(tl.where(mt, amax, -float("inf")), 0)
    global_zmax = _mufu_tanh_f32(global_amax * inv_cap) * cap if HAS_SOFTCAP else global_amax
    # Match lowest-index argmax tie-breaking for all-equal rows (e.g. zero-initialized weights).
    all_eq = (global_zmax == zy) & (se_total >= (V.to(tl.float32) - 0.5) * tl.exp2(zy * _LOG2E - k_r))
    is_best = tl.where(all_eq, y == 0, (zy >= global_zmax) & (ay >= global_amax))
    tl.store(correct_ptr + i, tl.where(valid & is_best, 1, 0).to(tl.int32))
    tl.store(loss_ptr + i, tl.where(valid, lse - zy, 0.0))
    tl.store(kr_ptr + i, k_r)

    if WRITE_E_FIX:
        ky = tl.load(kk_ptr + i * T + (y // TILE_N1), mask=valid, other=0.0)
        fix = tl_expm1(zy - lse) * sech2_y * tl.exp(lse - ky * _LN2)
        tl.store(e_ptr + i * V + y, fix.to(tl.bfloat16), mask=valid)

    inv_denom = tl.load(inv_denom_ptr).to(tl.float32) if HAS_INV_DENOM_PTR else inv_denom_scalar
    v = tl.where(valid, tl.exp(k_r * _LN2 - lse) * inv_denom, 0.0)
    tl.store(v_ptr + i, v)
    if WRITE_XS:
        offs_d = tl.arange(0, BLOCK_D)
        for d0 in range(0, D, BLOCK_D):
            md = d0 + offs_d < D
            xv = tl.load(x_ptr + i * stride_xm + d0 + offs_d, mask=md, other=0.0).to(tl.float32)
            tl.store(xs_ptr + i * D + d0 + offs_d, (xv * v).to(tl.bfloat16), mask=md)


@functools.lru_cache(maxsize=1)
def _load_quack_ce_runtime() -> dict[str, Any] | None:
    """Lazily import SM90 QuACK + CuTe-DSL building blocks once."""
    if not is_hopper_gpu():
        return None
    try:
        cutlass_mod = importlib.import_module("cutlass")
        cute = importlib.import_module("cutlass.cute")
        epi_frontend = importlib.import_module("quack.epilogue.frontend")
        epi_library = importlib.import_module("quack.epilogue.library")
        epi_math = importlib.import_module("quack.epilogue.math")
        epi_ops = importlib.import_module("quack.epilogue.ops")
        epi_scaled = importlib.import_module("quack.epilogue.scaled_exp")
        quack_lce = importlib.import_module("quack.linear_cross_entropy")
        op_host = importlib.import_module("quack.operand_transform.host")
    except Exception as exc:
        logger.debug("quack scaled-exp CE unavailable: %s", exc)
        return None

    class _RawGroupedColStatsOut(epi_ops.GroupedColStatsOut):
        """Writes raw per-(row, group) prepass stat directly (before stat_value) for exact argmax."""

        def config_key(self):
            return ("raw", self.stats_op.cache_key())

        @cute.jit
        def end_loop_finish(self, gemm, param, staged, tile_coord_mnkl, varlen_manager):
            state, tidx = staged
            s_stats, num_epi_threads = state
            rows, groups, warps_n = getattr(gemm, self.stats_op._stats_shape_attr())
            combine = self.stats_op._combine_op()
            batch_idx = tile_coord_mnkl[3]
            limit_m = min(varlen_manager.len_m(batch_idx) - tile_coord_mnkl[0] * rows, rows)
            if cutlass_mod.const_expr(cute.rank(param) == 3):
                m_out = param[batch_idx, None, None]
            elif cutlass_mod.const_expr(varlen_manager.varlen_m):
                m_out = cute.domain_offset((varlen_manager.params.cu_seqlens_m[batch_idx],), param)
            else:
                m_out = param
            limit_g = m_out.shape[1]
            row0 = tile_coord_mnkl[0] * rows
            g0 = tile_coord_mnkl[1] * groups
            total_slots = cutlass_mod.const_expr(rows * groups)
            for i0 in cutlass_mod.range(0, total_slots, num_epi_threads, unroll_full=True):
                i = i0 + tidx
                if i < total_slots:
                    r = i // groups
                    g = i % groups
                    if r < limit_m and g0 + g < limit_g:
                        stat = s_stats[r, g, 0]
                        for w in cutlass_mod.range_constexpr(1, warps_n):
                            stat = combine(stat, s_stats[r, g, w])
                        m_out[row0 + r, g0 + g] = stat

    return {
        "cutlass": cutlass_mod,
        "cute": cute,
        "epi_frontend": epi_frontend,
        "epi_math": epi_math,
        "epi_ops": epi_ops,
        "epi_scaled": epi_scaled,
        "raw_stats_out_cls": _RawGroupedColStatsOut,
        "identity_epi": epi_library.identity_epi,
        "dx_scale": quack_lce._lce_dx_scale,
        "dw_scale": quack_lce._lce_dw_scale,
        "vscale_epi": quack_lce._lce_vscale_epi,
        "glue_strip": quack_lce._lce_glue_strip,
        "transform_a_operand": op_host.transform_a_operand,
    }


@functools.lru_cache(maxsize=8)
def _load_quack_softcap_ce(cap_key: float | None) -> dict[str, Any] | None:
    """Build & cache the SM90 CuTe-DSL scaled-exp epilogue with k hoisted into prepass stat_value."""
    rt = _load_quack_ce_runtime()
    if rt is None:
        return None
    cutlass_mod = rt["cutlass"]
    cute = rt["cute"]
    epi_frontend = rt["epi_frontend"]
    epi_math = rt["epi_math"]
    epi_ops = rt["epi_ops"]
    epi_scaled = rt["epi_scaled"]
    raw_stats_out_cls = rt["raw_stats_out_cls"]

    float32_t = cutlass_mod.Float32
    const_expr = cutlass_mod.const_expr
    f2_t = epi_math.F2
    pexp2 = epi_math.pexp2
    log2e_const = float(epi_scaled.LOG2E)

    def ptanh(v):
        if isinstance(v, tuple):
            return f2_t(cute.math.tanh(v[0], fastmath=True), cute.math.tanh(v[1], fastmath=True))
        return cute.math.tanh(v, fastmath=True)

    def pfma(a, b, c):
        if isinstance(a, f2_t):
            return a.fma(b, c)
        return a * b + c

    def _max_prepass(acc):
        return {"max_log2": acc}

    target_op = epi_ops.ColVecLoad("target")
    if cap_key is not None:
        cap_f = float(cap_key)
        inv_cap_f = 1.0 / cap_f
        cap_log2e_f = cap_f * log2e_const

        class _SoftcapMaxLog2(epi_ops.GroupedColStatsBase):
            """Per-(row, tile_N) prepass max -> k = rne(tanh(max/cap)*cap*log2e) computed once per row."""

            combine = "max"

            def __init__(self, name: str):
                super().__init__(name)
                self.cap = cap_f
                self.inv_cap = inv_cap_f
                self.cap_log2e = cap_log2e_f

            def config_key(self):
                return (self.cap,)

            @cute.jit
            def begin(self, gemm, param, smem_tensor, ctx):
                group_cols = const_expr(self._group_cols(param))
                assert ctx.tile_N == group_cols, "_SoftcapMaxLog2 groups the whole tile_N"
                return (self.stats_begin(gemm, smem_tensor, ctx, group_cols),)

            @cute.jit
            def stat_value(self, total, group_cols):
                z_max_log2 = cute.math.tanh(total * float32_t(self.inv_cap), fastmath=True) * float32_t(self.cap_log2e)
                return cute.math.roundeven(z_max_log2)

        max_log2_op: Any = _SoftcapMaxLog2("max_log2")

        @epi_frontend.gemm_epilogue(
            ops={"max_log2": max_log2_op},
            prepass=_max_prepass,
            prepass_outs=("max_log2",),
            reduces={"sum_exp": epi_ops.ColVecReduce("sum_exp")},
            outs={"target_logit": epi_ops.ColVecSelect("target_logit", idx_op=target_op)},
            extra_ops=(
                max_log2_op.out("max_log2_out"),
                raw_stats_out_cls("raw_max_out", max_log2_op),
                target_op,
            ),
        )
        def _epi(acc, max_log2):
            t = ptanh(acc * float32_t(inv_cap_f))
            e = pexp2(pfma(t, float32_t(cap_log2e_f), -max_log2))
            sech2 = pfma(t, -t, float32_t(1.0))
            return {"D": e * sech2, "sum_exp": e, "target_logit": acc}
    else:
        max_log2_op = epi_scaled.MaxLog2("max_log2")

        @epi_frontend.gemm_epilogue(
            ops={"max_log2": max_log2_op},
            prepass=_max_prepass,
            prepass_outs=("max_log2",),
            reduces={"sum_exp": epi_ops.ColVecReduce("sum_exp")},
            outs={"target_logit": epi_ops.ColVecSelect("target_logit", idx_op=target_op)},
            extra_ops=(
                max_log2_op.out("max_log2_out"),
                raw_stats_out_cls("raw_max_out", max_log2_op),
                target_op,
            ),
        )
        def _epi(acc, max_log2):
            e = pexp2(pfma(acc, float32_t(log2e_const), -max_log2))
            return {"D": e, "sum_exp": e, "target_logit": acc}

    return {
        "epi": _epi,
        "identity_epi": rt["identity_epi"],
        "dx_scale": rt["dx_scale"],
        "dw_scale": rt["dw_scale"],
        "vscale_epi": rt["vscale_epi"],
        "glue_strip": rt["glue_strip"],
        "transform_a_operand": rt["transform_a_operand"],
    }


def _pick_quack_ce_tile_n1(vocab_size: int) -> int | None:
    env_tn = env_non_negative_int("HALO_QUACK_CE_TILE_N", 0)
    if env_tn in (64, 128, 192, 256) and vocab_size % env_tn == 0:
        return env_tn
    # Prefer Hopper Ping-Pong widths (<= 208) so two-phase softcap/exp2 epilogue hides behind WGMMA.
    for tile_n1 in (192, 128, 256, 64):
        if vocab_size % tile_n1 == 0:
            return tile_n1
    return None


def _can_use_quack_scaled_exp_ce(
    h_valid: torch.Tensor,
    weight: torch.Tensor,
    *,
    has_scale: bool,
    has_softcap: bool,
    cap_val: float,
    backend: str,
) -> dict[str, Any] | None:
    if (
        backend != "auto"
        or not env_flag("HALO_QUACK_SOFTCAP_CE", True)
        or not h_valid.is_cuda
        or not weight.is_cuda
        or h_valid.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or has_scale
        or (has_softcap and not (0.0 < cap_val <= _QUACK_SOFTCAP_MAX_CAP))
        or torch.are_deterministic_algorithms_enabled()
        or not is_hopper_gpu()
    ):
        return None
    vocab_size, hidden_size = weight.shape
    if (
        vocab_size % 128 != 0
        or hidden_size % 8 != 0
        or h_valid.stride(-1) != 1
        or weight.stride(-1) != 1
        or _pick_quack_ce_tile_n1(vocab_size) is None
    ):
        return None
    return _load_quack_softcap_ce(float(cap_val) if has_softcap else None)


def _run_quack_scaled_exp_ce(
    qops: dict[str, Any],
    h_valid: torch.Tensor,
    weight: torch.Tensor,
    t_valid: torch.Tensor,
    *,
    chunk: int,
    has_softcap: bool,
    cap_val: float,
    inv_cap_val: float,
    inv_denom_t: torch.Tensor | None,
    inv_denom_scalar: float,
    needs_dh_valid: bool,
    needs_w: bool,
    dw_accum_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run Hopper SM90 scaled-exp linear CE (softcapped or plain) with sparse target fix and TMA add_to_output."""
    device = h_valid.device
    n_valid, hidden_size = h_valid.shape
    vocab_size = weight.shape[0]
    tile_n1 = _pick_quack_ce_tile_n1(vocab_size)
    assert tile_n1 is not None
    # QuACK strip GEMMs require 128-row aligned chunks.
    chunk_q = max(128, ((chunk + 127) // 128) * 128)
    n_tiles = vocab_size // tile_n1
    rk = vocab_size // 64
    num_chunks = -(-n_valid // chunk_q)
    rem = n_valid - (num_chunks - 1) * chunk_q
    rem_pad = -(-rem // 128) * 128
    cs = chunk_q if num_chunks > 1 else rem_pad
    n_pad = (num_chunks - 1) * chunk_q + rem_pad

    if h_valid.stride(0) % 8 != 0:
        h_valid = h_valid.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    if t_valid.dtype not in (torch.int32, torch.int64) or not t_valid.is_contiguous():
        t_valid = t_valid.to(torch.int64).contiguous()

    # Single-chunk dW already accumulates in FP32 inside WGMMA registers; storing weight.dtype avoids FP32 HBM roundtrip.
    accum_dtype = dw_accum_dtype if (dw_accum_dtype is not None and num_chunks > 1) else weight.dtype
    loss_rows = torch.empty((n_pad,), device=device, dtype=torch.float32)
    correct_rows = torch.empty((n_pad,), device=device, dtype=torch.int32)
    dh_valid = torch.empty((n_pad, hidden_size), device=device, dtype=h_valid.dtype) if needs_dh_valid else None
    dw = torch.empty((vocab_size, hidden_size), device=device, dtype=accum_dtype) if needs_w else None

    e_buf = torch.empty((cs, vocab_size), device=device, dtype=h_valid.dtype)
    sum_exp = torch.empty((cs, n_tiles), device=device, dtype=torch.float32)
    raw_max = torch.empty((cs, n_tiles), device=device, dtype=torch.float32)
    kk = torch.empty((cs, n_tiles), device=device, dtype=torch.float32)
    ay = torch.empty((cs,), device=device, dtype=torch.float32)
    kr = torch.empty((cs,), device=device, dtype=torch.float32)
    v_row = torch.empty((cs,), device=device, dtype=torch.float32)
    need_strips = needs_dh_valid or needs_w
    strip = torch.empty((rk, cs), device=device, dtype=h_valid.dtype) if need_strips else None
    strip_last = (
        torch.empty((rk, rem_pad), device=device, dtype=h_valid.dtype)
        if (need_strips and num_chunks > 1 and rem_pad != chunk_q)
        else strip
    )
    xs = torch.empty((cs, hidden_size), device=device, dtype=h_valid.dtype) if needs_w else None

    x_last = None
    t_last = None
    if rem_pad != rem:
        x_last = torch.zeros((rem_pad, hidden_size), device=device, dtype=h_valid.dtype)
        x_last[:rem].copy_(h_valid[n_valid - rem :])
        t_last = torch.full((rem_pad,), LABEL_IGNORE_INDEX, device=device, dtype=t_valid.dtype)
        t_last[:rem].copy_(t_valid[n_valid - rem :])

    g1_pingpong = tile_n1 <= 208
    tile_n2 = 192 if hidden_size % 192 == 0 else 256
    # Avoid odd-N-tile cluster_N=2 OOB CTA waste on dW (e.g. H=2816, tile_N=256 -> 11 tiles); multicast xs along M instead.
    dw_n_tiles = (hidden_size + tile_n2 - 1) // tile_n2
    dw_cluster_m, dw_cluster_n = (2, 1) if (vocab_size % 256 == 0 and dw_n_tiles % 2 != 0) else (1, 2)
    has_inv_denom_ptr = inv_denom_t is not None
    inv_denom_arg = inv_denom_t if has_inv_denom_ptr else v_row
    epi_mod = qops["epi"]
    transform_a_operand = qops["transform_a_operand"]
    dx_scale = qops["dx_scale"]
    dw_scale = qops["dw_scale"]
    vscale_epi = qops["vscale_epi"]
    identity_epi = qops["identity_epi"]
    glue_strip = qops["glue_strip"]

    for i in range(num_chunks):
        start = i * chunk_q
        is_last = i == num_chunks - 1
        n_rows = rem_pad if is_last else chunk_q
        if is_last and x_last is not None:
            x_c, t_c = x_last, t_last
        else:
            x_c = h_valid[start : start + n_rows]
            t_c = t_valid[start : start + n_rows]
        m_e = e_buf[:n_rows]
        se_c = sum_exp[:n_rows]
        rm_c = raw_max[:n_rows]
        kk_c = kk[:n_rows]
        ay_c = ay[:n_rows]
        kr_c = kr[:n_rows]
        v_c = v_row[:n_rows]
        xs_c = xs[:n_rows] if needs_w and xs is not None else v_c
        epi_args: dict[str, Any] = {
            "max_log2": tile_n1,
            "sum_exp": se_c,
            "max_log2_out": kk_c,
            "raw_max_out": rm_c,
            "target": t_c,
            "target_logit": ay_c,
        }
        epi_mod.gemm(
            x_c,
            weight,
            m_e,
            epi_args=epi_args,
            tile_M=128,
            tile_N=tile_n1,
            cluster_M=2,
            cluster_N=1,
            pingpong=g1_pingpong,
        )
        _softcap_lce_glue_row_kernel[(n_rows,)](
            kk_c,
            rm_c,
            se_c,
            x_c,
            t_c,
            ay_c,
            m_e,
            loss_rows[start : start + n_rows],
            correct_rows[start : start + n_rows],
            kr_c,
            v_c,
            xs_c,
            inv_denom_arg,
            n_rows,
            n_tiles,
            hidden_size,
            vocab_size,
            x_c.stride(0),
            LABEL_IGNORE_INDEX,
            float(cap_val),
            float(inv_cap_val),
            inv_denom_scalar,
            TILE_N1=tile_n1,
            HAS_SOFTCAP=has_softcap,
            HAS_INV_DENOM_PTR=has_inv_denom_ptr,
            WRITE_E_FIX=need_strips,
            WRITE_XS=needs_w,
            BLOCK_T=triton.next_power_of_2(n_tiles),
            BLOCK_D=256,
            num_warps=4,
        )
        if need_strips:
            strip_c = strip_last if is_last else strip
            assert strip_c is not None
            glue_strip[(triton.cdiv(n_tiles, 64), triton.cdiv(n_rows, 64))](
                kk_c,
                kr_c,
                strip_c,
                n_rows,
                n_tiles,
                REP=tile_n1 // 64,
                BLOCK_M=64,
                BLOCK_T=64,
                num_warps=4,
            )
            if needs_dh_valid and dh_valid is not None:
                bundle_dx = transform_a_operand(dx_scale, m_e, {"u": strip_c}, 128, 64)
                vscale_epi.gemm(
                    bundle_dx,
                    weight.mT,
                    dh_valid[start : start + n_rows],
                    epi_args={"v": v_c.unsqueeze(0)},
                    transform_a=dx_scale,
                    tile_M=128,
                    tile_N=tile_n2,
                    tile_K=64,
                    cluster_M=2,
                    cluster_N=1,
                )
            if needs_w and dw is not None:
                bundle_dw = transform_a_operand(dw_scale, m_e.t(), {"u": strip_c}, 128, 64)
                identity_epi.gemm(
                    bundle_dw,
                    xs_c.mT,
                    dw,
                    epi_args={},
                    transform_a=dw_scale,
                    add_to_output=i > 0,
                    tile_M=128,
                    tile_N=tile_n2,
                    tile_K=64,
                    cluster_M=dw_cluster_m,
                    cluster_N=dw_cluster_n,
                )

    loss_sum = loss_rows[:n_valid].sum()
    correct_sum = correct_rows[:n_valid].sum()
    loss = loss_sum * inv_denom_t if has_inv_denom_ptr else loss_sum * inv_denom_scalar
    acc = correct_sum.float() / float(n_valid)
    dh_out = dh_valid[:n_valid] if needs_dh_valid and dh_valid is not None else None
    return loss, acc, dh_out, dw


@triton.jit(do_not_specialize=["n_rows", "n_cols", "stride_row"])
def _softcap_ce_inplace_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    correct_ptr,
    inv_denom_ptr,
    n_rows,
    n_cols,
    stride_row,
    logit_scale,
    softcap,
    inv_softcap,
    inv_denom_scalar,
    HAS_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    HAS_INV_DENOM_PTR: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_MUFU_TANH: tl.constexpr = False,
    EXACT_MULT: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    target = tl.load(targets_ptr + row).to(tl.int64)
    row_ptr = logits_ptr + row * stride_row
    inv_denom = tl.load(inv_denom_ptr).to(tl.float32) if HAS_INV_DENOM_PTR else inv_denom_scalar

    valid_t = (target >= 0) & (target < n_cols)
    safe_t = tl.where(valid_t, target, 0)
    raw_t = tl.load(row_ptr + safe_t).to(tl.float32)
    z_t = raw_t * logit_scale if HAS_SCALE else raw_t
    if HAS_SOFTCAP:
        th_t = _mufu_tanh_f32(z_t * inv_softcap) if USE_MUFU_TANH else tl_tanh(z_t * inv_softcap)
        z_t = th_t * softcap
    target_z = tl.where(valid_t, z_t, 0.0)

    LOG2E: tl.constexpr = 1.4426950408889634
    max_val = -float("inf")
    sum_exp = 0.0
    sum_exp_others = 0.0
    best_val = -float("inf")
    best_idx = tl.full((), -1, dtype=tl.int64)
    offs_base = tl.arange(0, BLOCK_SIZE)

    for off in range(0, n_cols, BLOCK_SIZE):
        cols = off + offs_base
        if EXACT_MULT:
            raw = tl.load(row_ptr + cols, eviction_policy="evict_first").to(tl.float32)
        else:
            mask = cols < n_cols
            raw = tl.load(row_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        z = raw * logit_scale if HAS_SCALE else raw
        if HAS_SOFTCAP:
            th = _mufu_tanh_f32(z * inv_softcap) if USE_MUFU_TANH else tl_tanh(z * inv_softcap)
            z = th * softcap
        if not EXACT_MULT:
            z = tl.where(cols < n_cols, z, -float("inf"))

        block_max = tl.max(z, axis=0)
        new_max = tl.maximum(max_val, block_max)
        rescale = tl.math.exp2((max_val - new_max) * LOG2E)

        exp_vals = tl.math.exp2((z - new_max) * LOG2E)
        if not EXACT_MULT:
            exp_vals = tl.where(cols < n_cols, exp_vals, 0.0)

        blk_sum = tl.sum(exp_vals, axis=0)
        sum_exp = sum_exp * rescale + blk_sum
        if (target >= off) & (target < off + BLOCK_SIZE):
            blk_others = tl.sum(tl.where(cols == target, 0.0, exp_vals), axis=0)
            sum_exp_others = sum_exp_others * rescale + blk_others
        else:
            sum_exp_others = sum_exp_others * rescale + blk_sum
        max_val = new_max

        if block_max > best_val:
            best_val = block_max
            best_idx = off + tl.argmax(z, axis=0).to(tl.int64)

    lse = max_val + tl.log(sum_exp)
    row_loss = tl.where(target_z == max_val, tl_log1p(sum_exp_others), lse - target_z)
    tl.store(loss_ptr + row, row_loss)
    tl.store(correct_ptr + row, (best_idx == target).to(tl.int32))

    inv_d = 1.0 / sum_exp
    target_grad = -sum_exp_others * inv_d

    for off in range(0, n_cols, BLOCK_SIZE):
        cols = off + offs_base
        if EXACT_MULT:
            raw = tl.load(row_ptr + cols, eviction_policy="evict_first").to(tl.float32)
        else:
            mask = cols < n_cols
            raw = tl.load(row_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        scaled = raw * logit_scale if HAS_SCALE else raw
        if HAS_SOFTCAP:
            th = _mufu_tanh_f32(scaled * inv_softcap) if USE_MUFU_TANH else tl_tanh(scaled * inv_softcap)
            z = th * softcap
        else:
            th = 0.0
            z = scaled

        prob = tl.math.exp2((z - max_val) * LOG2E) * inv_d
        dz = tl.where(cols == target, target_grad, prob) * inv_denom
        if HAS_SOFTCAP:
            dz = dz * (1.0 - th * th)
        if HAS_SCALE:
            dz = dz * logit_scale
        if EXACT_MULT:
            tl.store(row_ptr + cols, dz.to(row_ptr.dtype.element_ty), cache_modifier=".cs")
        else:
            tl.store(row_ptr + cols, dz.to(row_ptr.dtype.element_ty), mask=cols < n_cols, cache_modifier=".cs")


# ---------------------------------------------------------------------------
# Variant 2: Exact Softcap Cut Cross-Entropy (cce_exact, filter_eps=0)
# Zero [rows, V] HBM logits buffer: tiles Z = H @ W^T in SRAM/registers.
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_valid", "V", "H", "stride_hm", "stride_wn"])
def _cce_softcap_fwd_partial_kernel(
    h_ptr,
    w_ptr,
    targets_ptr,
    p_max_ptr,
    p_sum_exp_ptr,
    p_sum_others_ptr,
    p_target_z_ptr,
    p_best_val_ptr,
    p_best_idx_ptr,
    n_valid,
    V,
    H,
    stride_hm,
    stride_wn,
    logit_scale,
    softcap,
    inv_softcap,
    SPLIT_V: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_v = tl.program_id(1).to(tl.int64)

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < n_valid
    targets = tl.load(targets_ptr + m_offs, mask=m_mask, other=-1).to(tl.int64)

    cols_per_split = tl.cdiv(V, SPLIT_V)
    v_start = pid_v * cols_per_split
    v_end = tl.minimum(v_start + cols_per_split, V)

    max_val = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    sum_exp = tl.zeros((BLOCK_M,), dtype=tl.float32)
    sum_others = tl.zeros((BLOCK_M,), dtype=tl.float32)
    target_z = tl.zeros((BLOCK_M,), dtype=tl.float32)
    best_val = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    best_idx = tl.full((BLOCK_M,), -1, dtype=tl.int64)

    for n_start in range(v_start, v_end, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < v_end

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_start in range(0, H, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < H
            h_blk = tl.load(
                h_ptr + m_offs[:, None] * stride_hm + k_offs[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w_blk = tl.load(
                w_ptr + n_offs[:, None] * stride_wn + k_offs[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(h_blk, tl.trans(w_blk), acc)

        z = acc * logit_scale if HAS_SCALE else acc
        if HAS_SOFTCAP:
            z = tl_tanh(z * inv_softcap) * softcap
        z_masked = tl.where(n_mask[None, :], z, -float("inf"))

        tile_max = tl.max(z_masked, axis=1)
        new_max = tl.maximum(max_val, tile_max)
        rescale = tl.where(max_val == -float("inf"), 0.0, tl.exp(max_val - new_max))

        exp_vals = tl.where(n_mask[None, :], tl.exp(z_masked - new_max[:, None]), 0.0)
        is_target = n_offs[None, :] == targets[:, None]
        exp_others = tl.where(is_target, 0.0, exp_vals)

        sum_exp = sum_exp * rescale + tl.sum(exp_vals, axis=1)
        sum_others = sum_others * rescale + tl.sum(exp_others, axis=1)
        max_val = new_max

        target_z += tl.sum(tl.where(n_mask[None, :] & is_target, z, 0.0), axis=1)

        local_argmax = tl.argmax(z_masked, axis=1).to(tl.int64)
        is_better = tile_max > best_val
        best_val = tl.where(is_better, tile_max, best_val)
        best_idx = tl.where(is_better, n_start + local_argmax, best_idx)

    out_offs = pid_v * n_valid + m_offs
    tl.store(p_max_ptr + out_offs, max_val, mask=m_mask)
    tl.store(p_sum_exp_ptr + out_offs, sum_exp, mask=m_mask)
    tl.store(p_sum_others_ptr + out_offs, sum_others, mask=m_mask)
    tl.store(p_target_z_ptr + out_offs, target_z, mask=m_mask)
    tl.store(p_best_val_ptr + out_offs, best_val, mask=m_mask)
    tl.store(p_best_idx_ptr + out_offs, best_idx, mask=m_mask)


@triton.jit(do_not_specialize=["n_valid"])
def _cce_merge_fwd_kernel(
    p_max_ptr,
    p_sum_exp_ptr,
    p_sum_others_ptr,
    p_target_z_ptr,
    p_best_val_ptr,
    p_best_idx_ptr,
    targets_ptr,
    lse_ptr,
    target_grad_ptr,
    loss_ptr,
    correct_ptr,
    n_valid,
    SPLIT_V: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    mask = rows < n_valid

    global_max = tl.full((BLOCK_ROW,), -float("inf"), dtype=tl.float32)
    for s in range(SPLIT_V):
        offs = s * n_valid + rows
        m = tl.load(p_max_ptr + offs, mask=mask, other=-float("inf"))
        global_max = tl.maximum(global_max, m)

    total_exp = tl.zeros((BLOCK_ROW,), dtype=tl.float32)
    total_others = tl.zeros((BLOCK_ROW,), dtype=tl.float32)
    total_target_z = tl.zeros((BLOCK_ROW,), dtype=tl.float32)
    best_val = tl.full((BLOCK_ROW,), -float("inf"), dtype=tl.float32)
    best_idx = tl.full((BLOCK_ROW,), -1, dtype=tl.int64)

    for s in range(SPLIT_V):
        offs = s * n_valid + rows
        m = tl.load(p_max_ptr + offs, mask=mask, other=-float("inf"))
        se = tl.load(p_sum_exp_ptr + offs, mask=mask, other=0.0)
        so = tl.load(p_sum_others_ptr + offs, mask=mask, other=0.0)
        tz = tl.load(p_target_z_ptr + offs, mask=mask, other=0.0)
        bv = tl.load(p_best_val_ptr + offs, mask=mask, other=-float("inf"))
        bi = tl.load(p_best_idx_ptr + offs, mask=mask, other=-1).to(tl.int64)

        scale = tl.where(m == -float("inf"), 0.0, tl.exp(m - global_max))
        total_exp += se * scale
        total_others += so * scale
        total_target_z += tz

        is_better = bv > best_val
        best_val = tl.where(is_better, bv, best_val)
        best_idx = tl.where(is_better, bi, best_idx)

    lse = global_max + tl.log(total_exp)
    row_loss = tl.where(total_target_z == global_max, tl_log1p(total_others), lse - total_target_z)
    target_grad = -total_others / total_exp
    targets = tl.load(targets_ptr + rows, mask=mask, other=-1).to(tl.int64)

    tl.store(lse_ptr + rows, lse, mask=mask)
    tl.store(target_grad_ptr + rows, target_grad, mask=mask)
    tl.store(loss_ptr + rows, row_loss, mask=mask)
    tl.store(correct_ptr + rows, (best_idx == targets).to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["n_valid", "V", "H", "stride_hm", "stride_wn", "stride_dhm", "stride_dwn"])
def _cce_softcap_bwd_kernel(
    h_ptr,
    w_ptr,
    targets_ptr,
    lse_ptr,
    target_grad_ptr,
    inv_denom_ptr,
    grad_loss_ptr,
    dh_ptr,
    dw_ptr,
    n_valid,
    V,
    H,
    stride_hm,
    stride_wn,
    stride_dhm,
    stride_dwn,
    logit_scale,
    softcap,
    inv_softcap,
    inv_denom_scalar,
    HAS_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    HAS_INV_DENOM_PTR: tl.constexpr,
    APPLY_GRAD_LOSS: tl.constexpr,
    NEEDS_H: tl.constexpr,
    NEEDS_W: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < V

    inv_denom = tl.load(inv_denom_ptr).to(tl.float32) if HAS_INV_DENOM_PTR else inv_denom_scalar
    g = tl.load(grad_loss_ptr).to(tl.float32) if APPLY_GRAD_LOSS else 1.0
    grad_scale = inv_denom * g

    for m_start in range(0, n_valid, BLOCK_M):
        m_offs = m_start + tl.arange(0, BLOCK_M)
        m_mask = m_offs < n_valid

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_start in range(0, H, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < H
            h_blk = tl.load(
                h_ptr + m_offs[:, None] * stride_hm + k_offs[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w_blk = tl.load(
                w_ptr + n_offs[:, None] * stride_wn + k_offs[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(h_blk, tl.trans(w_blk), acc)

        scaled = acc * logit_scale if HAS_SCALE else acc
        if HAS_SOFTCAP:
            th = tl_tanh(scaled * inv_softcap)
            z = th * softcap
        else:
            th = 0.0
            z = scaled

        lse = tl.load(lse_ptr + m_offs, mask=m_mask, other=0.0)
        targets = tl.load(targets_ptr + m_offs, mask=m_mask, other=-1).to(tl.int64)
        tgrad = tl.load(target_grad_ptr + m_offs, mask=m_mask, other=0.0)

        prob = tl.exp(z - lse[:, None])
        is_target = n_offs[None, :] == targets[:, None]
        dz = tl.where(is_target, tgrad[:, None], prob) * grad_scale
        if HAS_SOFTCAP:
            dz = dz * (1.0 - th * th)
        if HAS_SCALE:
            dz = dz * logit_scale
        dz = tl.where(m_mask[:, None] & n_mask[None, :], dz, 0.0)
        dz_bf = dz.to(h_ptr.dtype.element_ty)
        dz_bf_t = tl.trans(dz_bf)

        for k_start in range(0, H, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < H

            if NEEDS_H:
                w_blk = tl.load(
                    w_ptr + n_offs[:, None] * stride_wn + k_offs[None, :],
                    mask=n_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                dh_k = tl.dot(dz_bf, w_blk)
                tl.atomic_add(
                    dh_ptr + m_offs[:, None] * stride_dhm + k_offs[None, :],
                    dh_k,
                    mask=m_mask[:, None] & k_mask[None, :],
                )

            if NEEDS_W:
                h_blk = tl.load(
                    h_ptr + m_offs[:, None] * stride_hm + k_offs[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                dw_k = tl.dot(dz_bf_t, h_blk)
                dw_tile_ptr = dw_ptr + n_offs[:, None] * stride_dwn + k_offs[None, :]
                if m_start > 0:
                    dw_k = dw_k + tl.load(dw_tile_ptr, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
                tl.store(dw_tile_ptr, dw_k, mask=n_mask[:, None] & k_mask[None, :])


# ---------------------------------------------------------------------------
# Helpers & Dispatcher
# ---------------------------------------------------------------------------


def _resolve_layout(
    hidden: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return ``(hidden_3d, flat_targets, seq_valid)`` without copying ``hidden``."""
    if labels is None and shift_labels is None:
        raise ValueError("Either labels or shift_labels must be provided.")
    if labels is not None and shift_labels is not None:
        raise ValueError("Pass only one of labels or shift_labels, not both.")

    if hidden.dim() == 2:
        if shift_labels is None:
            raise ValueError("2D hidden [N, H] requires pre-shifted shift_labels.")
        h3 = hidden.unsqueeze(0)
        t_flat = shift_labels.reshape(-1)
        return h3, t_flat, h3.shape[1]

    if hidden.dim() != 3:
        raise ValueError(f"Expected 2D or 3D hidden tensor, got shape {tuple(hidden.shape)}.")

    seq_len = hidden.shape[1]
    if shift_labels is not None:
        t_flat = shift_labels.reshape(-1)
        return hidden, t_flat, seq_len

    if seq_len <= 1:
        t_flat = labels.new_empty((0,), dtype=torch.long)
        return hidden, t_flat, 0

    t_flat = labels[:, 1:].reshape(-1)
    return hidden, t_flat, seq_len - 1


def _resolve_denom(
    n_valid: int,
    num_items_in_batch: torch.Tensor | int | float | None,
    device: torch.device,
) -> tuple[torch.Tensor | None, float]:
    """Return ``(inv_denom_tensor_or_None, inv_denom_scalar)`` without triggering CUDA host syncs."""
    if isinstance(num_items_in_batch, torch.Tensor):
        if num_items_in_batch.is_cuda:
            inv_denom_t = torch.reciprocal(
                num_items_in_batch.detach().to(device=device, dtype=torch.float32).clamp(min=1.0)
            )
            return inv_denom_t.reshape(()), 1.0
        denom = max(float(num_items_in_batch.item()), 1.0)
        return None, 1.0 / denom
    if num_items_in_batch is not None:
        denom = max(float(num_items_in_batch), 1.0)
        return None, 1.0 / denom
    return None, 1.0 / max(float(n_valid), 1.0)


def _available_cuda_bytes(device: torch.device | None = None) -> int:
    """Conservative available VRAM: driver-free memory plus half of PyTorch's free cached segments."""
    free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
    cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
    return free_bytes + cached_free // 2


def _chunk_rows(
    n_valid: int,
    chunk_size: int | None,
    vocab_size: int,
    element_size: int,
    reserve_bytes: int = 0,
    avail_bytes: int | None = None,
) -> int:
    if chunk_size is not None and chunk_size > 0:
        return min(n_valid, int(chunk_size))
    env_chunk = env_non_negative_int("HALO_LM_HEAD_CHUNK_ROWS", 0)
    if env_chunk > 0:
        return min(n_valid, env_chunk)
    budget_bytes = 2 * 1024 * 1024 * 1024
    if torch.cuda.is_available():
        free_bytes = _available_cuda_bytes() if avail_bytes is None else avail_bytes
        avail = max(0, free_bytes - reserve_bytes)
        if avail < _TIGHT_VRAM_BYTES:
            # Tight VRAM (e.g. long-context 16k): cap single reused logits buffer to <= 512 MiB (1024 rows @ 262k bf16).
            budget_bytes = max(256 * 1024 * 1024, min(512 * 1024 * 1024, avail // 4))
        elif avail >= 16 * 1024 * 1024 * 1024:
            # Plenty of VRAM headroom: cap at 2.0 GiB (4096 rows @ 262k bf16; balances 6144 -> 2x3072 full SM waves).
            budget_bytes = 2 * 1024 * 1024 * 1024
        else:
            # Moderate headroom (8..16 GiB): target 1.5 GiB (~3072 rows @ 262k bf16).
            budget_bytes = 1536 * 1024 * 1024
    max_rows = max(128, budget_bytes // max(1, vocab_size * max(1, element_size)))
    if max_rows >= 256:
        max_rows = (max_rows // 256) * 256
    if n_valid <= max_rows:
        return n_valid
    num_chunks = (n_valid + max_rows - 1) // max_rows
    balanced = (((n_valid + num_chunks - 1) // num_chunks + 127) // 128) * 128
    return min(n_valid, max(128, min(max_rows, balanced)))


def _select_backend(
    backend: str, n_valid: int, vocab_size: int, element_size: int, avail_bytes: int | None = None
) -> str:
    if backend in ("chunked", "cce_exact"):
        return backend
    if backend != "auto":
        raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'chunked', or 'cce_exact'.")
    if torch.cuda.is_available():
        free_bytes = _available_cuda_bytes() if avail_bytes is None else avail_bytes
        min_chunk_bytes = min(n_valid, 512) * vocab_size * element_size
        if free_bytes < min_chunk_bytes + 512 * 1024 * 1024:
            return "cce_exact"
    return "chunked"


def _eager_masked_softcap_ce(
    hidden: torch.Tensor,
    norm_weight: torch.Tensor | None,
    weight: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    eps: float,
    logit_scale: float | None,
    softcap: float | None,
    ignore_index: int,
    num_items_in_batch: torch.Tensor | int | None,
    valid_idx: torch.Tensor | None,
    apply_norm: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    h3, t_flat, seq_valid = _resolve_layout(hidden, labels, shift_labels)
    if seq_valid == 0:
        return hidden.sum() * 0.0, hidden.new_zeros((), dtype=torch.float32)

    if valid_idx is None:
        valid_idx = torch.nonzero(t_flat != ignore_index, as_tuple=False).squeeze(-1)
    n_valid = valid_idx.numel()
    if n_valid == 0:
        zero = hidden.sum() * 0.0 + weight.sum() * 0.0
        if apply_norm and norm_weight is not None:
            zero = zero + norm_weight.sum() * 0.0
        return zero.float(), hidden.new_zeros((), dtype=torch.float32)

    b_idx = torch.div(valid_idx, seq_valid, rounding_mode="floor")
    s_idx = valid_idx - b_idx * seq_valid
    h_valid = h3[b_idx, s_idx, :]
    t_valid = t_flat.index_select(0, valid_idx)

    if apply_norm:
        h_f32 = h_valid.float()
        rstd = torch.rsqrt(h_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
        h_norm = h_f32 * rstd
        if norm_weight is not None:
            h_norm = h_norm * norm_weight.float()
        h_proj = h_norm.to(weight.dtype)
    else:
        h_proj = h_valid.to(weight.dtype)

    logits = F.linear(h_proj, weight).float()
    if logit_scale is not None and logit_scale != 1.0:
        logits = logits * float(logit_scale)
    if softcap is not None and softcap > 0.0:
        cap = float(softcap)
        logits = torch.tanh(logits / cap) * cap

    loss_sum = F.cross_entropy(logits, t_valid, ignore_index=ignore_index, reduction="sum")
    if isinstance(num_items_in_batch, torch.Tensor):
        denom = num_items_in_batch.detach().float().clamp(min=1.0)
    elif num_items_in_batch is not None:
        denom = max(float(num_items_in_batch), 1.0)
    else:
        denom = max(float(n_valid), 1.0)
    loss = loss_sum / denom
    with torch.no_grad():
        acc = (logits.argmax(dim=-1) == t_valid).float().mean()
    return loss, acc


class _Gemma4MaskedSoftcapCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        norm_weight: torch.Tensor | None,
        labels: torch.Tensor | None,
        shift_labels: torch.Tensor | None,
        valid_idx: torch.Tensor | None,
        num_items_in_batch: torch.Tensor | int | float | None,
        apply_norm: bool,
        eps: float,
        logit_scale: float | None,
        softcap: float | None,
        ignore_index: int,
        chunk_size: int | None,
        ce_block_size: int,
        ce_num_warps: int,
        backend: str,
        dw_accum_dtype: torch.dtype | None,
    ):
        h3, t_flat, seq_valid = _resolve_layout(hidden, labels, shift_labels)
        device = hidden.device
        needs_h = ctx.needs_input_grad[0]
        needs_w = ctx.needs_input_grad[1]
        needs_norm_w = apply_norm and norm_weight is not None and ctx.needs_input_grad[2]

        if seq_valid == 0:
            n_valid = 0
            valid_idx_t = hidden.new_empty((0,), dtype=torch.long)
        else:
            if valid_idx is None:
                valid_idx_t = torch.nonzero(t_flat != ignore_index, as_tuple=False).squeeze(-1)
            else:
                valid_idx_t = valid_idx.to(device=device, dtype=torch.long, non_blocking=True).reshape(-1)
            n_valid = valid_idx_t.numel()

        if n_valid == 0:
            loss_zero = hidden.new_zeros((), dtype=torch.float32)
            acc_zero = hidden.new_zeros((), dtype=torch.float32)
            empty = hidden.new_empty(0)
            ctx.save_for_backward(valid_idx_t, empty, empty, empty, empty, empty)
            ctx.h_shape = hidden.shape
            ctx.w_shape = weight.shape
            ctx.norm_w_shape = norm_weight.shape if norm_weight is not None else None
            ctx.h_dtype = hidden.dtype
            ctx.w_dtype = weight.dtype
            ctx.norm_w_dtype = norm_weight.dtype if norm_weight is not None else None
            ctx.needs_h = needs_h
            ctx.needs_w = needs_w
            ctx.needs_norm_w = needs_norm_w
            ctx.apply_norm = apply_norm
            ctx.has_norm_w = norm_weight is not None
            ctx.n_valid = 0
            ctx.seq_valid = seq_valid
            ctx.backend_used = "empty"
            ctx.mark_non_differentiable(acc_zero)
            return loss_zero, acc_zero

        t_valid = t_flat.index_select(0, valid_idx_t).contiguous()
        inv_denom_t, inv_denom_scalar = _resolve_denom(n_valid, num_items_in_batch, device)
        has_inv_denom_ptr = inv_denom_t is not None

        H = h3.shape[-1]
        vocab_size = weight.shape[0]
        h_valid = torch.empty((n_valid, H), device=device, dtype=weight.dtype)
        rstd = torch.empty((n_valid,), device=device, dtype=torch.float32) if apply_norm else hidden.new_empty(0)

        block_h = min(8192, triton.next_power_of_2(H))
        norm_warps = 8 if block_h <= 4096 else 16
        has_norm_w = apply_norm and norm_weight is not None

        _compact_rmsnorm_fwd_kernel[(n_valid,)](
            h3,
            norm_weight if has_norm_w else h3,
            valid_idx_t,
            h_valid,
            rstd,
            n_valid,
            seq_valid,
            h3.stride(0),
            h3.stride(1),
            h3.stride(2),
            h_valid.stride(0),
            float(eps),
            H=H,
            BLOCK_H=block_h,
            APPLY_NORM=apply_norm,
            HAS_NORM_W=has_norm_w,
            num_warps=norm_warps,
        )

        has_scale = logit_scale is not None and logit_scale != 1.0
        has_softcap = softcap is not None and softcap > 0.0
        scale_val = float(logit_scale) if has_scale else 1.0
        cap_val = float(softcap) if has_softcap else 1.0
        inv_cap_val = 1.0 / cap_val

        avail_bytes = _available_cuda_bytes(device) if device.type == "cuda" else None
        chosen_backend = _select_backend(backend, n_valid, vocab_size, h_valid.element_size(), avail_bytes=avail_bytes)
        needs_dh_valid = needs_h or needs_norm_w
        empty = hidden.new_empty(0)

        if chosen_backend == "cce_exact":
            split_v = 16 if n_valid <= 1024 else 8 if n_valid <= 4096 else 4
            block_m, block_n, block_k = 64, 128, 64
            p_max = torch.empty((split_v, n_valid), device=device, dtype=torch.float32)
            p_sum_exp = torch.empty((split_v, n_valid), device=device, dtype=torch.float32)
            p_sum_others = torch.empty((split_v, n_valid), device=device, dtype=torch.float32)
            p_target_z = torch.empty((split_v, n_valid), device=device, dtype=torch.float32)
            p_best_val = torch.empty((split_v, n_valid), device=device, dtype=torch.float32)
            p_best_idx = torch.empty((split_v, n_valid), device=device, dtype=torch.int64)

            _cce_softcap_fwd_partial_kernel[(triton.cdiv(n_valid, block_m), split_v)](
                h_valid,
                weight,
                t_valid,
                p_max,
                p_sum_exp,
                p_sum_others,
                p_target_z,
                p_best_val,
                p_best_idx,
                n_valid,
                vocab_size,
                H,
                h_valid.stride(0),
                weight.stride(0),
                scale_val,
                cap_val,
                inv_cap_val,
                SPLIT_V=split_v,
                HAS_SCALE=has_scale,
                HAS_SOFTCAP=has_softcap,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=4,
                num_stages=3,
            )

            lse = torch.empty((n_valid,), device=device, dtype=torch.float32)
            target_grad = torch.empty((n_valid,), device=device, dtype=torch.float32)
            row_loss = torch.empty((n_valid,), device=device, dtype=torch.float32)
            row_correct = torch.empty((n_valid,), device=device, dtype=torch.int32)
            _cce_merge_fwd_kernel[(triton.cdiv(n_valid, 256),)](
                p_max,
                p_sum_exp,
                p_sum_others,
                p_target_z,
                p_best_val,
                p_best_idx,
                t_valid,
                lse,
                target_grad,
                row_loss,
                row_correct,
                n_valid,
                SPLIT_V=split_v,
                BLOCK_ROW=256,
                num_warps=4,
            )

            loss_sum = row_loss.sum()
            correct_sum = row_correct.sum()
            loss = loss_sum * inv_denom_t if has_inv_denom_ptr else loss_sum * inv_denom_scalar
            acc = correct_sum.float() / float(n_valid)

            ctx.save_for_backward(
                valid_idx_t,
                h_valid,
                weight,
                t_valid,
                lse,
                target_grad,
                rstd,
                h3 if apply_norm else empty,
                norm_weight if has_norm_w else empty,
                inv_denom_t if has_inv_denom_ptr else empty,
            )
            ctx.backend_used = "cce_exact"
            ctx.has_inv_denom_ptr = has_inv_denom_ptr
            ctx.inv_denom_scalar = inv_denom_scalar
            ctx.has_scale = has_scale
            ctx.has_softcap = has_softcap
            ctx.scale_val = scale_val
            ctx.cap_val = cap_val
            ctx.inv_cap_val = inv_cap_val
        else:
            accum_dtype = dw_accum_dtype if dw_accum_dtype is not None else weight.dtype
            dw_bytes = vocab_size * H * (4 if accum_dtype == torch.float32 else 2) if needs_w else 0
            chunk = _chunk_rows(
                n_valid,
                chunk_size,
                vocab_size,
                h_valid.element_size(),
                reserve_bytes=dw_bytes,
                avail_bytes=avail_bytes,
            )
            qops = _can_use_quack_scaled_exp_ce(
                h_valid,
                weight,
                has_scale=has_scale,
                has_softcap=has_softcap,
                cap_val=cap_val,
                backend=backend,
            )
            if qops is not None:
                loss, acc, dh_q, dw_q = _run_quack_scaled_exp_ce(
                    qops,
                    h_valid,
                    weight,
                    t_valid,
                    chunk=chunk,
                    has_softcap=has_softcap,
                    cap_val=cap_val,
                    inv_cap_val=inv_cap_val,
                    inv_denom_t=inv_denom_t,
                    inv_denom_scalar=inv_denom_scalar,
                    needs_dh_valid=needs_dh_valid,
                    needs_w=needs_w,
                    dw_accum_dtype=dw_accum_dtype,
                )
                ctx.save_for_backward(
                    valid_idx_t,
                    dh_q if needs_dh_valid and dh_q is not None else empty,
                    dw_q if needs_w and dw_q is not None else empty,
                    rstd,
                    h3 if apply_norm else empty,
                    norm_weight if has_norm_w else empty,
                )
                ctx.backend_used = "quack_scaled_exp"
            else:
                # Bucket M to multiples of 128 on large batches (n_valid >= 2048) so cuBLASLt caches plans across
                # variable-completion steps; keep tight align-8 on small batches (1024x1) to avoid wasted GEMM FLOPs.
                pad_mult = 128 if n_valid >= 2048 else 8
                align_pad = h_valid.is_cuda and (chunk % pad_mult == 0 or chunk >= n_valid)
                n_pad = ((n_valid + pad_mult - 1) // pad_mult) * pad_mult if align_pad else n_valid
                if n_pad > n_valid:
                    h_padded = torch.zeros((n_pad, H), device=device, dtype=weight.dtype)
                    h_padded[:n_valid].copy_(h_valid)
                    h_proj_buf = h_padded
                else:
                    h_proj_buf = h_valid
                dh_valid = torch.empty((n_pad, H), device=device, dtype=weight.dtype) if needs_dh_valid else None
                dw = None

                # Preallocate ONE logits chunk buffer reused across iterations so multi-chunk runs never
                # hold two [chunk, V] tensors live simultaneously during torch.matmul reassignment.
                first_valid = min(chunk, n_valid)
                first_pad = ((first_valid + pad_mult - 1) // pad_mult) * pad_mult if align_pad else first_valid
                logits_buf = torch.empty((first_pad, vocab_size), device=device, dtype=weight.dtype)
                row_loss_buf = torch.empty((first_valid,), device=device, dtype=torch.float32)
                row_correct_buf = torch.empty((first_valid,), device=device, dtype=torch.int32)
                w_t = weight.t()

                loss_sum = hidden.new_zeros((), dtype=torch.float32)
                correct_sum = hidden.new_zeros((), dtype=torch.int64)
                inv_denom_arg = inv_denom_t if has_inv_denom_ptr else empty

                for start in range(0, n_valid, chunk):
                    end_valid = min(start + chunk, n_valid)
                    rows_valid = end_valid - start
                    rows_pad = ((rows_valid + pad_mult - 1) // pad_mult) * pad_mult if align_pad else rows_valid
                    end_pad = start + rows_pad
                    hc = h_proj_buf[start:end_pad]
                    tc = t_valid[start:end_valid]

                    logits_c = logits_buf[:rows_pad]
                    torch.mm(hc, w_t, out=logits_c)
                    row_loss = row_loss_buf[:rows_valid]
                    row_correct = row_correct_buf[:rows_valid]
                    cuda_ext = (
                        get_gemma4_cuda_ext()
                        if (
                            device.type == "cuda"
                            and logits_c.dtype == torch.bfloat16
                            and logits_c.stride(1) == 1
                            and (logits_c.data_ptr() & 15) == 0
                            and (logits_c.stride(0) & 7) == 0
                            and env_flag("HALO_CUDA_SOFTCAP_CE", True)
                        )
                        else None
                    )
                    if cuda_ext is not None and hasattr(cuda_ext, "softcap_ce_inplace_bf16_exact"):
                        tc_i64 = (
                            tc if tc.dtype == torch.int64 and tc.is_contiguous() else tc.to(torch.int64).contiguous()
                        )
                        cuda_ext.softcap_ce_inplace_bf16_exact(
                            logits_c[:rows_valid],
                            tc_i64,
                            row_loss,
                            row_correct,
                            inv_denom_arg,
                            scale_val,
                            cap_val,
                            inv_cap_val,
                            inv_denom_scalar,
                            has_scale,
                            has_softcap,
                            has_inv_denom_ptr,
                        )
                    else:
                        use_mufu_ce = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 9
                        _softcap_ce_inplace_kernel[(rows_valid,)](
                            logits_c,
                            tc,
                            row_loss,
                            row_correct,
                            inv_denom_arg,
                            rows_valid,
                            vocab_size,
                            logits_c.stride(0),
                            scale_val,
                            cap_val,
                            inv_cap_val,
                            inv_denom_scalar,
                            HAS_SCALE=has_scale,
                            HAS_SOFTCAP=has_softcap,
                            HAS_INV_DENOM_PTR=has_inv_denom_ptr,
                            BLOCK_SIZE=ce_block_size,
                            USE_MUFU_TANH=use_mufu_ce,
                            EXACT_MULT=(vocab_size % ce_block_size == 0),
                            num_warps=ce_num_warps,
                        )
                    if rows_pad > rows_valid:
                        logits_c[rows_valid:].zero_()
                    loss_sum = loss_sum + row_loss.sum()
                    correct_sum = correct_sum + row_correct.sum()

                    if needs_dh_valid and dh_valid is not None:
                        torch.mm(logits_c, weight, out=dh_valid[start:end_pad])
                    if needs_w:
                        if dw is None:
                            if accum_dtype == weight.dtype:
                                dw = torch.mm(logits_c.t(), hc)
                            else:
                                dw = torch.mm(logits_c.t(), hc, out_dtype=accum_dtype)
                        else:
                            if accum_dtype == weight.dtype:
                                torch.addmm(dw, logits_c.t(), hc, out=dw)
                            else:
                                torch.addmm(dw, logits_c.t(), hc, out_dtype=accum_dtype, out=dw)

                loss = loss_sum * inv_denom_t if has_inv_denom_ptr else loss_sum * inv_denom_scalar
                acc = correct_sum.float() / float(n_valid)
                dh_out = dh_valid[:n_valid] if needs_dh_valid and dh_valid is not None else empty

                ctx.save_for_backward(
                    valid_idx_t,
                    dh_out,
                    dw if needs_w else empty,
                    rstd,
                    h3 if apply_norm else empty,
                    norm_weight if has_norm_w else empty,
                )
                ctx.backend_used = "chunked"

        ctx.h_shape = hidden.shape
        ctx.h3_shape = h3.shape
        ctx.h3_strides = h3.stride()
        ctx.w_shape = weight.shape
        ctx.norm_w_shape = norm_weight.shape if norm_weight is not None else None
        ctx.h_dtype = hidden.dtype
        ctx.w_dtype = weight.dtype
        ctx.norm_w_dtype = norm_weight.dtype if norm_weight is not None else None
        ctx.needs_h = needs_h
        ctx.needs_w = needs_w
        ctx.needs_norm_w = needs_norm_w
        ctx.apply_norm = apply_norm
        ctx.has_norm_w = has_norm_w
        ctx.n_valid = n_valid
        ctx.seq_valid = seq_valid
        ctx.tied_w_key = (
            tied_embed_weight_key(weight) if (needs_w and is_tied_embed_weight_registered(weight)) else None
        )
        ctx.mark_non_differentiable(acc)
        return loss, acc

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        grad_h = None
        grad_w = None
        grad_norm_w = None

        if ctx.n_valid == 0:
            device = ctx.saved_tensors[0].device
            if ctx.needs_h:
                grad_h = torch.zeros(ctx.h_shape, device=device, dtype=ctx.h_dtype)
            if ctx.needs_w:
                grad_w = torch.zeros(ctx.w_shape, device=device, dtype=ctx.w_dtype)
            if ctx.needs_norm_w:
                grad_norm_w = torch.zeros(ctx.norm_w_shape, device=device, dtype=ctx.norm_w_dtype)
            return (grad_h, grad_w, grad_norm_w) + (None,) * 14

        n_valid = ctx.n_valid
        seq_valid = ctx.seq_valid
        H = ctx.w_shape[1]
        V = ctx.w_shape[0]
        block_h = min(8192, triton.next_power_of_2(H))

        if ctx.backend_used == "cce_exact":
            (
                valid_idx,
                h_valid,
                weight,
                t_valid,
                lse,
                target_grad,
                rstd,
                h3,
                norm_weight,
                inv_denom_t,
            ) = ctx.saved_tensors
            device = valid_idx.device
            needs_dh_valid = ctx.needs_h or ctx.needs_norm_w
            dh_valid = torch.zeros((n_valid, H), device=device, dtype=torch.float32) if needs_dh_valid else h_valid
            dw = torch.empty((V, H), device=device, dtype=torch.float32) if ctx.needs_w else weight

            block_m, block_n, block_k = 64, 128, 64
            # When apply_norm=True, RMSNorm backward applies grad_loss to dy so apply grad_loss inside CCE
            # only for standalone mode (or always apply inside CCE and pass unit grad_loss to RMSNorm).
            # Applying grad_loss inside CCE lets dW write directly without a second pass.
            _cce_softcap_bwd_kernel[(triton.cdiv(V, block_n),)](
                h_valid,
                weight,
                t_valid,
                lse,
                target_grad,
                inv_denom_t if ctx.has_inv_denom_ptr else lse,
                grad_loss,
                dh_valid,
                dw,
                n_valid,
                V,
                H,
                h_valid.stride(0),
                weight.stride(0),
                dh_valid.stride(0),
                dw.stride(0),
                ctx.scale_val,
                ctx.cap_val,
                ctx.inv_cap_val,
                ctx.inv_denom_scalar,
                HAS_SCALE=ctx.has_scale,
                HAS_SOFTCAP=ctx.has_softcap,
                HAS_INV_DENOM_PTR=ctx.has_inv_denom_ptr,
                APPLY_GRAD_LOSS=True,
                NEEDS_H=needs_dh_valid,
                NEEDS_W=ctx.needs_w,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=8,
                num_stages=2,
            )
            unit_grad = torch.ones((), device=device, dtype=torch.float32)
            grad_loss_for_norm = unit_grad
        else:
            valid_idx, dh_valid, dw, rstd, h3, norm_weight = ctx.saved_tensors
            device = valid_idx.device
            grad_loss_for_norm = grad_loss

        if ctx.needs_w:
            numel = dw.numel()
            dw_grid = _persistent_dw_grid(device, numel, _SCALE_CAST_BLOCK_SIZE)
            if ctx.backend_used == "cce_exact":
                grad_w = torch.empty(ctx.w_shape, device=device, dtype=ctx.w_dtype)
                _scale_cast_dw_kernel[(dw_grid,)](
                    dw,
                    grad_w,
                    grad_loss_for_norm,
                    numel,
                    BLOCK_SIZE=_SCALE_CAST_BLOCK_SIZE,
                    num_warps=8,
                )
            elif dw.dtype == ctx.w_dtype:
                _scale_dw_inplace_kernel[(dw_grid,)](
                    dw,
                    grad_loss,
                    numel,
                    BLOCK_SIZE=_SCALE_CAST_BLOCK_SIZE,
                    num_warps=8,
                )
                grad_w = dw
            else:
                grad_w = torch.empty(ctx.w_shape, device=device, dtype=ctx.w_dtype)
                _scale_cast_dw_kernel[(dw_grid,)](
                    dw,
                    grad_w,
                    grad_loss,
                    numel,
                    BLOCK_SIZE=_SCALE_CAST_BLOCK_SIZE,
                    num_warps=8,
                )
            tied_w_key = getattr(ctx, "tied_w_key", None)
            if tied_w_key is not None and grad_w is not None and try_stash_tied_lm_head_grad(tied_w_key, grad_w):
                grad_w = None

        if ctx.needs_h or ctx.needs_norm_w:
            if ctx.apply_norm:
                grad_h = (
                    torch.zeros(ctx.h_shape, device=device, dtype=ctx.h_dtype)
                    if ctx.needs_h
                    else torch.empty((1,), device=device, dtype=ctx.h_dtype)
                )
                gh3 = grad_h.view(ctx.h3_shape) if ctx.needs_h else grad_h
                gh_strides = gh3.stride() if ctx.needs_h else (0, 0, 0)

                if block_h >= H:
                    n_ctas = min(n_valid, 256)
                    partial_dw = (
                        torch.empty((n_ctas, H), device=device, dtype=torch.float32)
                        if ctx.needs_norm_w
                        else torch.empty((1,), device=device, dtype=torch.float32)
                    )
                else:
                    n_ctas = n_valid
                    partial_dw = (
                        torch.zeros((H,), device=device, dtype=torch.float32)
                        if ctx.needs_norm_w
                        else torch.empty((1,), device=device, dtype=torch.float32)
                    )

                _rmsnorm_bwd_scatter_kernel[(n_ctas,)](
                    h3,
                    norm_weight if ctx.has_norm_w else h3,
                    dh_valid,
                    rstd,
                    valid_idx,
                    grad_loss_for_norm,
                    gh3,
                    partial_dw,
                    n_valid,
                    seq_valid,
                    ctx.h3_strides[0],
                    ctx.h3_strides[1],
                    ctx.h3_strides[2],
                    dh_valid.stride(0),
                    gh_strides[0],
                    gh_strides[1],
                    gh_strides[2],
                    H=H,
                    BLOCK_H=block_h,
                    HAS_NORM_W=ctx.has_norm_w,
                    NEEDS_H=ctx.needs_h,
                    NEEDS_NORM_W=ctx.needs_norm_w,
                    num_warps=8 if block_h <= 4096 else 16,
                )
                if not ctx.needs_h:
                    grad_h = None
                if ctx.needs_norm_w:
                    grad_norm_w = (partial_dw.sum(dim=0) if block_h >= H else partial_dw).to(ctx.norm_w_dtype)
            elif ctx.needs_h:
                grad_h = torch.zeros(ctx.h_shape, device=device, dtype=ctx.h_dtype)
                gh3 = grad_h.view(ctx.h3_shape)
                _scale_scatter_dh_kernel[(n_valid,)](
                    dh_valid,
                    valid_idx,
                    grad_loss_for_norm,
                    gh3,
                    n_valid,
                    seq_valid,
                    dh_valid.stride(0),
                    gh3.stride(0),
                    gh3.stride(1),
                    gh3.stride(2),
                    H=H,
                    BLOCK_H=block_h,
                    num_warps=8 if block_h <= 4096 else 16,
                )

        return (grad_h, grad_w, grad_norm_w) + (None,) * 14


def fused_rmsnorm_masked_softcap_ce(
    hidden: torch.Tensor,
    norm_weight: torch.Tensor | None,
    weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    shift_labels: torch.Tensor | None = None,
    eps: float = 1e-6,
    logit_scale: float | None = None,
    softcap: float | None = 30.0,
    ignore_index: int = LABEL_IGNORE_INDEX,
    num_items_in_batch: torch.Tensor | int | float | None = None,
    valid_idx: torch.Tensor | None = None,
    chunk_size: int | None = None,
    ce_block_size: int = _DEFAULT_CE_BLOCK_SIZE,
    ce_num_warps: int = _DEFAULT_CE_NUM_WARPS,
    backend: str = "auto",
    dw_accum_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compacted ``Gemma4RMSNorm`` + softcapped linear cross-entropy over non-ignored tokens."""
    if not hidden.is_cuda or not weight.is_cuda:
        return _eager_masked_softcap_ce(
            hidden,
            norm_weight,
            weight,
            labels,
            shift_labels,
            eps,
            logit_scale,
            softcap,
            ignore_index,
            num_items_in_batch,
            valid_idx,
            apply_norm=True,
        )
    return _Gemma4MaskedSoftcapCE.apply(
        hidden,
        weight,
        norm_weight,
        labels,
        shift_labels,
        valid_idx,
        num_items_in_batch,
        True,
        eps,
        logit_scale,
        softcap,
        ignore_index,
        chunk_size,
        ce_block_size,
        ce_num_warps,
        backend,
        dw_accum_dtype,
    )


def fused_masked_softcap_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    shift_labels: torch.Tensor | None = None,
    logit_scale: float | None = None,
    softcap: float | None = 30.0,
    ignore_index: int = LABEL_IGNORE_INDEX,
    num_items_in_batch: torch.Tensor | int | float | None = None,
    valid_idx: torch.Tensor | None = None,
    chunk_size: int | None = None,
    ce_block_size: int = _DEFAULT_CE_BLOCK_SIZE,
    ce_num_warps: int = _DEFAULT_CE_NUM_WARPS,
    backend: str = "auto",
    dw_accum_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compacted softcapped linear cross-entropy without final RMSNorm."""
    if not hidden.is_cuda or not weight.is_cuda:
        return _eager_masked_softcap_ce(
            hidden,
            None,
            weight,
            labels,
            shift_labels,
            1e-6,
            logit_scale,
            softcap,
            ignore_index,
            num_items_in_batch,
            valid_idx,
            apply_norm=False,
        )
    return _Gemma4MaskedSoftcapCE.apply(
        hidden,
        weight,
        None,
        labels,
        shift_labels,
        valid_idx,
        num_items_in_batch,
        False,
        1e-6,
        logit_scale,
        softcap,
        ignore_index,
        chunk_size,
        ce_block_size,
        ce_num_warps,
        backend,
        dw_accum_dtype,
    )


def warm_gemma4_masked_softcap_ce(
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    *,
    hidden_size: int = 2816,
    softcap: float | None = 30.0,
    logit_scale: float | None = None,
    ce_block_size: int = _DEFAULT_CE_BLOCK_SIZE,
    ce_num_warps: int = _DEFAULT_CE_NUM_WARPS,
) -> None:
    """Pre-compile Triton kernels so first training step avoids JIT latency."""
    if device.type != "cuda":
        return
    h = torch.zeros((1, 4, hidden_size), device=device, dtype=dtype, requires_grad=True)
    nw = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=True)
    w = torch.zeros((64, hidden_size), device=device, dtype=dtype, requires_grad=True)
    labels = torch.tensor([[1, 2, 3, -100]], device=device, dtype=torch.long)
    loss, _ = fused_rmsnorm_masked_softcap_ce(
        h,
        nw,
        w,
        labels,
        logit_scale=logit_scale,
        softcap=softcap,
        ce_block_size=ce_block_size,
        ce_num_warps=ce_num_warps,
        backend="chunked",
    )
    loss.backward()
    h.grad = None
    nw.grad = None
    w.grad = None
    num_items = torch.tensor(2, device=device, dtype=torch.long)
    loss2, _ = fused_rmsnorm_masked_softcap_ce(
        h,
        nw,
        w,
        labels,
        logit_scale=logit_scale,
        softcap=softcap,
        num_items_in_batch=num_items,
        ce_block_size=ce_block_size,
        ce_num_warps=ce_num_warps,
        backend="chunked",
    )
    (loss2 * 0.5).backward()
    h.grad = None
    w.grad = None
    loss3, _ = fused_masked_softcap_ce(
        h,
        w,
        labels,
        logit_scale=logit_scale,
        softcap=softcap,
        ce_block_size=ce_block_size,
        ce_num_warps=ce_num_warps,
        backend="chunked",
    )
    loss3.backward()
    h.grad = None
    w.grad = None
    loss4, _ = fused_masked_softcap_ce(
        h,
        w,
        labels,
        logit_scale=logit_scale,
        softcap=softcap,
        num_items_in_batch=num_items,
        ce_block_size=ce_block_size,
        ce_num_warps=ce_num_warps,
        backend="chunked",
    )
    (loss4 * 0.5).backward()
    if (
        dtype == torch.bfloat16
        and is_hopper_gpu()
        and env_flag("HALO_QUACK_SOFTCAP_CE", True)
        and hidden_size % 8 == 0
        and (logit_scale is None or logit_scale == 1.0)
        and (softcap is None or 0.0 < float(softcap) <= _QUACK_SOFTCAP_MAX_CAP)
    ):
        # Pre-compile SM90 QuACK scaled-exp CuTe-DSL kernels (1-chunk and multi-chunk TMA add_to_output).
        hq = torch.zeros((1, 257, hidden_size), device=device, dtype=dtype, requires_grad=True)
        wq = torch.zeros((256, hidden_size), device=device, dtype=dtype, requires_grad=True)
        lq = torch.arange(257, device=device, dtype=torch.long).remainder(256).unsqueeze(0)
        loss_q, _ = fused_masked_softcap_ce(
            hq,
            wq,
            lq,
            logit_scale=logit_scale,
            softcap=softcap,
            num_items_in_batch=num_items,
            chunk_size=128,
            backend="auto",
        )
        loss_q.backward()


__all__ = [
    "LABEL_IGNORE_INDEX",
    "fused_masked_softcap_ce",
    "fused_rmsnorm_masked_softcap_ce",
    "warm_gemma4_masked_softcap_ce",
]
