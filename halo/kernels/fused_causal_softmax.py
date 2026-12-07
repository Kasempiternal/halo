"""Fused Triton causal fp32 softmax for wide-head matmul global attention.

Eliminates per-layer ``tril()`` mask allocation, ``masked_fill``, ``cunn_SoftMax``, and fp32/bf16
round-trips while preserving exact ``bmm_fp32`` QK^T and bf16 PV GEMM numerics."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import exp as tl_exp

from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype
from halo.kernels.gemma4_cuda_ops import get_gemma4_cuda_ext


@triton.jit(do_not_specialize=["B", "H", "S"])
def _transpose_bhsd_to_bshd_kernel(
    in_ptr,
    out_ptr,
    B,
    H,
    S,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Bit-exact tiled ``[B, H, S, D] -> [B, S, H, D]`` layout transform."""
    bh = tl.program_id(0).to(tl.int64)
    sb = tl.program_id(1).to(tl.int64)
    b = bh // H
    h = bh % H
    s_offs = sb * BLOCK_S + tl.arange(0, BLOCK_S)
    d_offs = tl.arange(0, D)
    sm = s_offs < S
    in_off = (bh * S + s_offs[:, None]) * D + d_offs[None, :]
    out_off = ((b * S + s_offs[:, None]) * H + h) * D + d_offs[None, :]
    vals = tl.load(in_ptr + in_off, mask=sm[:, None], other=0.0, eviction_policy="evict_first")
    tl.store(out_ptr + out_off, vals, mask=sm[:, None], cache_modifier=".cs")


@triton.jit(do_not_specialize=["B", "H", "S"])
def _transpose_bshd_to_bhsd_kernel(
    in_ptr,
    out_ptr,
    B,
    H,
    S,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Bit-exact tiled ``[B, S, H, D] -> [B, H, S, D]`` layout transform."""
    bh = tl.program_id(0).to(tl.int64)
    sb = tl.program_id(1).to(tl.int64)
    b = bh // H
    h = bh % H
    s_offs = sb * BLOCK_S + tl.arange(0, BLOCK_S)
    d_offs = tl.arange(0, D)
    sm = s_offs < S
    in_off = ((b * S + s_offs[:, None]) * H + h) * D + d_offs[None, :]
    out_off = (bh * S + s_offs[:, None]) * D + d_offs[None, :]
    vals = tl.load(in_ptr + in_off, mask=sm[:, None], other=0.0, eviction_policy="evict_first")
    tl.store(out_ptr + out_off, vals, mask=sm[:, None], cache_modifier=".cs")


def transpose_bhsd_to_bshd(x: torch.Tensor) -> torch.Tensor:
    """Fast 0-flip ``[B, H, S, D] -> [B, S, H, D]`` contiguous transpose on CUDA for power-of-2 head dims."""
    if not (x.is_cuda and x.ndim == 4 and x.is_contiguous() and x.shape[3] in (64, 128, 256, 512) and x.numel() > 0):
        return x.transpose(1, 2).contiguous()
    b, h, s, d = x.shape
    out = torch.empty((b, s, h, d), device=x.device, dtype=x.dtype)
    block_s = 4 if d >= 512 else 8
    _transpose_bhsd_to_bshd_kernel[(b * h, triton.cdiv(s, block_s))](
        x, out, b, h, s, D=d, BLOCK_S=block_s, num_warps=4
    )
    return out


def transpose_bshd_to_bhsd(x: torch.Tensor) -> torch.Tensor:
    """Fast 0-flip ``[B, S, H, D] -> [B, H, S, D]`` contiguous transpose on CUDA for power-of-2 head dims."""
    if not (x.is_cuda and x.ndim == 4 and x.is_contiguous() and x.shape[3] in (64, 128, 256, 512) and x.numel() > 0):
        return x.transpose(1, 2).contiguous()
    b, s, h, d = x.shape
    out = torch.empty((b, h, s, d), device=x.device, dtype=x.dtype)
    block_s = 4 if d >= 512 else 8
    _transpose_bshd_to_bhsd_kernel[(b * h, triton.cdiv(s, block_s))](
        x, out, b, h, s, D=d, BLOCK_S=block_s, num_warps=4
    )
    return out


@triton.jit(do_not_specialize=["q_len", "kv_len", "stride_sr", "scale", "fill_val"])
def _causal_scale_mask_inplace_kernel(
    scores_ptr,
    q_len,
    kv_len,
    stride_sr,
    scale,
    fill_val,
    APPLY_SCALE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Bit-exact vectorized causal mask (+ optional scale) skipping the strictly causal lower triangle."""
    row_id = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    q_pos = row_id % q_len
    c0 = col_blk * BLOCK_C
    if (not APPLY_SCALE) and (c0 + BLOCK_C - 1 <= q_pos):
        return
    cols = c0 + tl.arange(0, BLOCK_C)
    in_bounds = cols < kv_len
    ptr = scores_ptr + row_id * stride_sr + cols
    if (not APPLY_SCALE) and (c0 > q_pos):
        tl.store(ptr, tl.full((BLOCK_C,), fill_val, dtype=scores_ptr.dtype.element_ty), mask=in_bounds)
        return
    vals = tl.load(ptr, mask=in_bounds, other=0.0)
    if APPLY_SCALE:
        vals = vals * scale
    vals = tl.where(cols > q_pos, fill_val, vals)
    tl.store(ptr, vals, mask=in_bounds)


@triton.jit(do_not_specialize=["q_len", "kv_len", "stride_sr", "stride_pr", "stride_p32r", "scale"])
def _causal_softmax_fwd_1pass_kernel(
    scores_ptr,
    probs_bf16_ptr,
    probs_fp32_ptr,
    q_len,
    kv_len,
    stride_sr,
    stride_pr,
    stride_p32r,
    scale,
    HAS_SCALE: tl.constexpr,
    SAVE_FP32: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-pass fp32 causal softmax for ``kv_len <= 4096``: reads ``scores`` once, writes bf16 (and optional fp32)."""
    row_id = tl.program_id(0).to(tl.int64)
    q_pos = row_id % q_len
    valid_len = q_pos + 1
    cols = tl.arange(0, BLOCK_N)
    in_kv = cols < kv_len
    m = cols < valid_len

    x = tl.load(scores_ptr + row_id * stride_sr + cols, mask=m, other=-float("inf"))
    if HAS_SCALE:
        x = x * scale
    x = tl.where(m, x, -float("inf"))
    row_max = tl.max(x, axis=0)
    e = tl.where(m, tl_exp(x - row_max), 0.0)
    p = tl.div_rn(e, tl.sum(e, axis=0))
    tl.store(probs_bf16_ptr + row_id * stride_pr + cols, p.to(probs_bf16_ptr.dtype.element_ty), mask=in_kv)
    if SAVE_FP32:
        tl.store(probs_fp32_ptr + row_id * stride_p32r + cols, p, mask=in_kv)


@triton.jit(do_not_specialize=["q_len", "kv_len", "stride_sr", "stride_pr", "stride_p32r", "scale"])
def _causal_softmax_fwd_tiled_kernel(
    scores_ptr,
    probs_bf16_ptr,
    probs_fp32_ptr,
    q_len,
    kv_len,
    stride_sr,
    stride_pr,
    stride_p32r,
    scale,
    HAS_SCALE: tl.constexpr,
    SAVE_FP32: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Tiled fp32 causal softmax fallback for ``kv_len > 4096``."""
    row_id = tl.program_id(0).to(tl.int64)
    q_pos = row_id % q_len
    valid_len = q_pos + 1
    s_base = scores_ptr + row_id * stride_sr
    p_base = probs_bf16_ptr + row_id * stride_pr
    if SAVE_FP32:
        p32_base = probs_fp32_ptr + row_id * stride_p32r

    row_max = -float("inf")
    for off in range(0, kv_len, BLOCK_N):
        if off < valid_len:
            cols = off + tl.arange(0, BLOCK_N)
            m = cols < valid_len
            x = tl.load(s_base + cols, mask=m, other=-float("inf"))
            if HAS_SCALE:
                x = x * scale
            x = tl.where(m, x, -float("inf"))
            row_max = tl.maximum(row_max, tl.max(x, axis=0))

    row_sum = 0.0
    for off in range(0, kv_len, BLOCK_N):
        if off < valid_len:
            cols = off + tl.arange(0, BLOCK_N)
            m = cols < valid_len
            x = tl.load(s_base + cols, mask=m, other=-float("inf"))
            if HAS_SCALE:
                x = x * scale
            e = tl.where(m, tl_exp(x - row_max), 0.0)
            row_sum += tl.sum(e, axis=0)

    inv_sum = tl.div_rn(1.0, row_sum)
    for off in range(0, kv_len, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        in_kv = cols < kv_len
        if off < valid_len:
            m = cols < valid_len
            x = tl.load(s_base + cols, mask=m, other=-float("inf"))
            if HAS_SCALE:
                x = x * scale
            p = tl.where(m, tl_exp(x - row_max) * inv_sum, 0.0)
        else:
            p = tl.zeros((BLOCK_N,), dtype=tl.float32)
        tl.store(p_base + cols, p.to(probs_bf16_ptr.dtype.element_ty), mask=in_kv)
        if SAVE_FP32:
            tl.store(p32_base + cols, p, mask=in_kv)


@triton.jit(do_not_specialize=["q_len", "kv_len", "stride_dpr", "stride_pr", "stride_dsr", "scale"])
def _causal_softmax_bwd_1pass_kernel(
    dp_ptr,
    p_ptr,
    ds_ptr,
    q_len,
    kv_len,
    stride_dpr,
    stride_pr,
    stride_dsr,
    scale,
    HAS_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-pass causal softmax backward for ``kv_len <= 4096``: writes scaled ``dS`` directly in compute dtype."""
    row_id = tl.program_id(0).to(tl.int64)
    q_pos = row_id % q_len
    valid_len = q_pos + 1
    cols = tl.arange(0, BLOCK_N)
    in_kv = cols < kv_len
    m = cols < valid_len

    dp = tl.load(dp_ptr + row_id * stride_dpr + cols, mask=m, other=0.0).to(tl.float32)
    p = tl.load(p_ptr + row_id * stride_pr + cols, mask=m, other=0.0).to(tl.float32)
    dot = tl.sum(dp * p, axis=0)
    ds = tl.where(m, p * (dp - dot), 0.0)
    if HAS_SCALE:
        ds = ds * scale
    tl.store(ds_ptr + row_id * stride_dsr + cols, ds.to(ds_ptr.dtype.element_ty), mask=in_kv)


@triton.jit(do_not_specialize=["q_len", "kv_len", "stride_dpr", "stride_pr", "stride_dsr", "scale"])
def _causal_softmax_bwd_tiled_kernel(
    dp_ptr,
    p_ptr,
    ds_ptr,
    q_len,
    kv_len,
    stride_dpr,
    stride_pr,
    stride_dsr,
    scale,
    HAS_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Tiled causal softmax backward fallback for ``kv_len > 4096``."""
    row_id = tl.program_id(0).to(tl.int64)
    q_pos = row_id % q_len
    valid_len = q_pos + 1
    dp_base = dp_ptr + row_id * stride_dpr
    p_base = p_ptr + row_id * stride_pr
    ds_base = ds_ptr + row_id * stride_dsr

    dot = 0.0
    for off in range(0, kv_len, BLOCK_N):
        if off < valid_len:
            cols = off + tl.arange(0, BLOCK_N)
            m = cols < valid_len
            dp = tl.load(dp_base + cols, mask=m, other=0.0).to(tl.float32)
            p = tl.load(p_base + cols, mask=m, other=0.0).to(tl.float32)
            dot += tl.sum(dp * p, axis=0)

    for off in range(0, kv_len, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        in_kv = cols < kv_len
        if off < valid_len:
            m = cols < valid_len
            dp = tl.load(dp_base + cols, mask=m, other=0.0).to(tl.float32)
            p = tl.load(p_base + cols, mask=m, other=0.0).to(tl.float32)
            ds = tl.where(m, p * (dp - dot), 0.0)
            if HAS_SCALE:
                ds = ds * scale
        else:
            ds = tl.zeros((BLOCK_N,), dtype=tl.float32)
        tl.store(ds_base + cols, ds.to(ds_ptr.dtype.element_ty), mask=in_kv)


@triton.jit(do_not_specialize=["q_len", "kv_len", "stride_pr", "stride_out"])
def _cast_probs_bf16_causal_kernel(
    p_fp32_ptr,
    probs_low_ptr,
    q_len,
    kv_len,
    stride_pr,
    stride_out,
    BLOCK_N: tl.constexpr,
):
    """Bit-exact causal cast of fp32 softmax probs to bf16/fp16, skipping all upper-triangle loads."""
    row_id = tl.program_id(0).to(tl.int64)
    q_pos = row_id % q_len
    valid_len = q_pos + 1
    p_row = p_fp32_ptr + row_id * stride_pr
    out_row = probs_low_ptr + row_id * stride_out
    out_dtype = probs_low_ptr.dtype.element_ty
    zeros = tl.zeros((BLOCK_N,), dtype=out_dtype)

    for off in range(0, kv_len, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        in_kv = cols < kv_len
        if off < valid_len:
            m = (cols < valid_len) & in_kv
            p = tl.load(p_row + cols, mask=m, other=0.0)
            tl.store(out_row + cols, p.to(out_dtype), mask=in_kv)
        else:
            tl.store(out_row + cols, zeros, mask=in_kv)


@triton.jit(do_not_specialize=["q_len", "kv_len", "stride_sr", "stride_pr", "stride_p32r", "scale"])
def _causal_softmax_2pass_exact_kernel(
    scores_ptr,
    probs_low_ptr,
    probs_fp32_ptr,
    q_len,
    kv_len,
    stride_sr,
    stride_pr,
    stride_p32r,
    scale,
    HAS_SCALE: tl.constexpr,
    SAVE_FP32: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Two-pass tiled IEEE-expf causal softmax fusing scale, mask, softmax, and bf16 cast without register spills."""
    row_id = tl.program_id(0).to(tl.int64)
    q_pos = row_id % q_len
    valid_len = q_pos + 1
    s_row = scores_ptr + row_id * stride_sr
    pl_row = probs_low_ptr + row_id * stride_pr
    if SAVE_FP32:
        pf_row = probs_fp32_ptr + row_id * stride_p32r

    m_i = -float("inf")
    l_i = 0.0
    for off in range(0, kv_len, BLOCK_N):
        if off < valid_len:
            cols = off + tl.arange(0, BLOCK_N)
            m = (cols < valid_len) & (cols < kv_len)
            x = tl.load(s_row + cols, mask=m, other=-float("inf"))
            if HAS_SCALE:
                x = x * scale
            x = tl.where(m, x, -float("inf"))
            blk_max = tl.max(x, axis=0)
            new_m = tl.maximum(m_i, blk_max)
            l_i = l_i * tl_exp(m_i - new_m) + tl.sum(tl.where(m, tl_exp(x - new_m), 0.0), axis=0)
            m_i = new_m

    inv_l = tl.div_rn(1.0, l_i)
    low_dtype = probs_low_ptr.dtype.element_ty
    zeros_l = tl.zeros((BLOCK_N,), dtype=low_dtype)
    zeros_f = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for off in range(0, kv_len, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        in_kv = cols < kv_len
        if off < valid_len:
            m = (cols < valid_len) & in_kv
            x = tl.load(s_row + cols, mask=m, other=-float("inf"))
            if HAS_SCALE:
                x = x * scale
            p = tl.where(m, tl_exp(x - m_i) * inv_l, 0.0)
            tl.store(pl_row + cols, p.to(low_dtype), mask=in_kv)
            if SAVE_FP32:
                tl.store(pf_row + cols, p, mask=in_kv)
        else:
            tl.store(pl_row + cols, zeros_l, mask=in_kv)
            if SAVE_FP32:
                tl.store(pf_row + cols, zeros_f, mask=in_kv)


_exact_triu_cache: dict[tuple[int, int, int], torch.Tensor] = {}


class _FusedCausalMatmulGlobalAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        scaling: float,
        save_fp32: bool,
        exact_fwd: bool,
    ) -> torch.Tensor:
        batch, heads, q_len, dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        key, value = key[:, :, :q_len], value[:, :, :q_len]
        kv_len = key.shape[-2]
        q_in, k_in, v_in = to_autocast_dtype(query, key, value)
        q = q_in.reshape(batch * kv_heads, group * q_len, dim)
        k = k_in.reshape(batch * kv_heads, kv_len, dim)
        v = v_in.reshape(batch * kv_heads, kv_len, dim)

        scores = bmm_fp32(q, k.transpose(1, 2))
        n_rows = batch * kv_heads * group * q_len
        cuda_sm_ext = (
            get_gemma4_cuda_ext()
            if (
                q.is_cuda
                and q.dtype == torch.bfloat16
                and scores.is_contiguous()
                and kv_len in (1024, 2048, 4096)
            )
            else None
        )
        if cuda_sm_ext is not None:
            probs_low = torch.empty((batch * kv_heads, group * q_len, kv_len), device=q.device, dtype=q.dtype)
            probs_fp32 = torch.empty_like(scores) if save_fp32 else scores.new_empty(0)
            cuda_sm_ext.causal_softmax_fwd_exact(
                scores, probs_low, probs_fp32, q_len, kv_len, float(scaling), scaling != 1.0, save_fp32
            )
            del scores
        elif exact_fwd or not q.is_cuda:
            if q.is_cuda and scores.is_contiguous():
                block_c = 1024 if kv_len >= 1024 else max(64, triton.next_power_of_2(kv_len))
                _causal_scale_mask_inplace_kernel[(n_rows, triton.cdiv(kv_len, block_c))](
                    scores,
                    q_len,
                    kv_len,
                    kv_len,
                    float(scaling),
                    float(torch.finfo(scores.dtype).min),
                    APPLY_SCALE=scaling != 1.0,
                    BLOCK_C=block_c,
                    num_warps=8 if block_c >= 1024 else 4,
                )
                s = scores.view(batch, kv_heads, group, q_len, kv_len)
            else:
                if scaling != 1.0:
                    scores.mul_(scaling)
                s = scores.view(batch, kv_heads, group, q_len, kv_len)
                dev_key = (q_len, kv_len, q.device.index if q.is_cuda else -1)
                not_allowed = _exact_triu_cache.get(dev_key)
                if not_allowed is None:
                    if len(_exact_triu_cache) >= 8:
                        _exact_triu_cache.clear()
                    not_allowed = torch.ones(q_len, kv_len, dtype=torch.bool, device=q.device).triu(diagonal=1)
                    _exact_triu_cache[dev_key] = not_allowed
                s.masked_fill_(not_allowed, torch.finfo(s.dtype).min)
            p_fp32 = torch.softmax(s, dim=-1)
            del scores, s
            if q.is_cuda and p_fp32.is_contiguous() and kv_len >= 1024:
                probs_low = torch.empty((batch * kv_heads, group * q_len, kv_len), device=q.device, dtype=q.dtype)
                block_n = min(1024, max(64, triton.next_power_of_2(kv_len)))
                _cast_probs_bf16_causal_kernel[(n_rows,)](
                    p_fp32,
                    probs_low,
                    q_len,
                    kv_len,
                    kv_len,
                    kv_len,
                    BLOCK_N=block_n,
                    num_warps=8 if block_n >= 1024 else 4,
                )
            else:
                probs_low = p_fp32.to(q.dtype).reshape(batch * kv_heads, group * q_len, kv_len)
            probs_fp32 = (
                p_fp32.reshape(batch * kv_heads, group * q_len, kv_len) if save_fp32 else probs_low.new_empty(0)
            )
            del p_fp32
        else:
            probs_low = torch.empty((batch * kv_heads, group * q_len, kv_len), device=q.device, dtype=q.dtype)
            probs_fp32 = torch.empty_like(scores) if save_fp32 else scores.new_empty(0)
            if kv_len <= 4096:
                block_n = max(16, triton.next_power_of_2(kv_len))
                warps = 4 if block_n <= 512 else (8 if block_n <= 2048 else 16)
                _causal_softmax_fwd_1pass_kernel[(n_rows,)](
                    scores,
                    probs_low,
                    probs_fp32,
                    q_len,
                    kv_len,
                    kv_len,
                    kv_len,
                    kv_len,
                    float(scaling),
                    HAS_SCALE=(scaling != 1.0),
                    SAVE_FP32=save_fp32,
                    BLOCK_N=block_n,
                    num_warps=warps,
                )
            else:
                _causal_softmax_2pass_exact_kernel[(n_rows,)](
                    scores,
                    probs_low,
                    probs_fp32,
                    q_len,
                    kv_len,
                    kv_len,
                    kv_len,
                    kv_len,
                    float(scaling),
                    HAS_SCALE=(scaling != 1.0),
                    SAVE_FP32=save_fp32,
                    BLOCK_N=1024,
                    num_warps=8,
                )
            del scores

        out = torch.bmm(probs_low, v)
        ctx.scaling = float(scaling)
        ctx.meta = (batch, heads, kv_heads, group, q_len, kv_len, dim)
        ctx.save_for_backward(q, k, v, probs_fp32 if save_fp32 else probs_low, probs_low)
        return transpose_bhsd_to_bshd(out.view(batch, heads, q_len, dim))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        batch, heads, kv_heads, group, q_len, kv_len, dim = ctx.meta
        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        q, k, v, probs_sm, probs_low = ctx.saved_tensors
        go_in = grad_out if grad_out.dtype == q.dtype else grad_out.to(q.dtype)
        go = transpose_bshd_to_bhsd(go_in).reshape(batch * kv_heads, group * q_len, dim)

        dv = torch.bmm(probs_low.transpose(1, 2), go) if need_v else None
        if not (need_q or need_k):
            return None, None, dv.view(batch, kv_heads, kv_len, dim) if dv is not None else None, None, None, None

        dp = torch.bmm(go, v.transpose(1, 2))
        ds = torch.empty_like(dp)
        n_rows = batch * kv_heads * group * q_len
        if q.is_cuda:
            cuda_sm_ext = (
                get_gemma4_cuda_ext()
                if (
                    q.dtype == torch.bfloat16
                    and probs_sm.dtype in (torch.float32, torch.bfloat16)
                    and dp.is_contiguous()
                    and probs_sm.is_contiguous()
                    and kv_len in (1024, 2048, 4096)
                )
                else None
            )
            if cuda_sm_ext is not None:
                if probs_sm.dtype == torch.float32:
                    cuda_sm_ext.causal_softmax_bwd_exact(
                        dp, probs_sm, ds, q_len, kv_len, ctx.scaling, ctx.scaling != 1.0
                    )
                else:
                    cuda_sm_ext.causal_softmax_bwd_bf16_exact(
                        dp, probs_sm, ds, q_len, kv_len, ctx.scaling, ctx.scaling != 1.0
                    )
            elif kv_len <= 4096:
                block_n = max(16, triton.next_power_of_2(kv_len))
                warps = 4 if block_n <= 512 else (8 if block_n <= 2048 else 16)
                _causal_softmax_bwd_1pass_kernel[(n_rows,)](
                    dp,
                    probs_sm,
                    ds,
                    q_len,
                    kv_len,
                    kv_len,
                    kv_len,
                    kv_len,
                    ctx.scaling,
                    HAS_SCALE=(ctx.scaling != 1.0),
                    BLOCK_N=block_n,
                    num_warps=warps,
                )
            else:
                _causal_softmax_bwd_tiled_kernel[(n_rows,)](
                    dp,
                    probs_sm,
                    ds,
                    q_len,
                    kv_len,
                    kv_len,
                    kv_len,
                    kv_len,
                    ctx.scaling,
                    HAS_SCALE=(ctx.scaling != 1.0),
                    BLOCK_N=2048,
                    num_warps=8,
                )
        else:
            p_f = probs_sm.float().view(batch, kv_heads, group, q_len, kv_len)
            dp_f = dp.float().view(batch, kv_heads, group, q_len, kv_len)
            allowed = torch.ones(q_len, kv_len, dtype=torch.bool, device=q.device).tril()
            dot = (dp_f * p_f).sum(dim=-1, keepdim=True)
            ds_f = torch.where(allowed, p_f * (dp_f - dot), 0.0)
            if ctx.scaling != 1.0:
                ds_f = ds_f * ctx.scaling
            ds.copy_(ds_f.to(q.dtype).reshape_as(ds))
        del dp

        dq = torch.bmm(ds, k) if need_q else None
        dk = torch.bmm(ds.transpose(1, 2), q) if need_k else None
        return (
            dq.view(batch, heads, q_len, dim) if dq is not None else None,
            dk.view(batch, kv_heads, kv_len, dim) if dk is not None else None,
            dv.view(batch, kv_heads, kv_len, dim) if dv is not None else None,
            None,
            None,
            None,
        )


def fused_causal_matmul_global_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaling: float,
    *,
    save_fp32: bool = True,
    exact_fwd: bool = False,
) -> torch.Tensor:
    """Causal wide-head matmul attention with fused fp32 Triton softmax; returns ``[B, S, H, D]``."""
    return _FusedCausalMatmulGlobalAttention.apply(query, key, value, float(scaling), bool(save_fp32), bool(exact_fwd))
