"""Fused Triton causal fp32 softmax for wide-head matmul global attention.

Eliminates per-layer ``tril()`` mask allocation, ``masked_fill``, ``cunn_SoftMax``, and fp32/bf16
round-trips while preserving exact ``bmm_fp32`` QK^T and bf16 PV GEMM numerics."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import exp as tl_exp

from halo.env import env_non_negative_int, env_str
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


@triton.jit(do_not_specialize=["S"])
def _q_bhsd_to_bhsg_kernel(
    in_ptr,
    out_ptr,
    G: tl.constexpr,
    S,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Bit-exact ``[B*Hkv, G, S, D] -> [B*Hkv, S, G, D]`` layout transform for chunked causal attention."""
    bg = tl.program_id(0).to(tl.int64)
    sb = tl.program_id(1).to(tl.int64)
    bh = bg // G
    g = bg % G
    s_offs = sb * BLOCK_S + tl.arange(0, BLOCK_S)
    d_offs = tl.arange(0, D)
    sm = s_offs < S
    in_off = (bg * S + s_offs[:, None]) * D + d_offs[None, :]
    out_off = ((bh * S + s_offs[:, None]) * G + g) * D + d_offs[None, :]
    vals = tl.load(in_ptr + in_off, mask=sm[:, None], other=0.0, eviction_policy="evict_first")
    tl.store(out_ptr + out_off, vals, mask=sm[:, None], cache_modifier=".cs")


@triton.jit(do_not_specialize=["S"])
def _dq_bhsg_to_bhsd_kernel(
    in_ptr,
    out_ptr,
    G: tl.constexpr,
    S,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Bit-exact ``[B*Hkv, S, G, D] -> [B*Hkv, G, S, D]`` layout transform."""
    bg = tl.program_id(0).to(tl.int64)
    sb = tl.program_id(1).to(tl.int64)
    bh = bg // G
    g = bg % G
    s_offs = sb * BLOCK_S + tl.arange(0, BLOCK_S)
    d_offs = tl.arange(0, D)
    sm = s_offs < S
    in_off = ((bh * S + s_offs[:, None]) * G + g) * D + d_offs[None, :]
    out_off = (bg * S + s_offs[:, None]) * D + d_offs[None, :]
    vals = tl.load(in_ptr + in_off, mask=sm[:, None], other=0.0, eviction_policy="evict_first")
    tl.store(out_ptr + out_off, vals, mask=sm[:, None], cache_modifier=".cs")


@triton.jit(do_not_specialize=["S"])
def _out_bhsg_to_bshd_kernel(
    in_ptr,
    out_ptr,
    HKV: tl.constexpr,
    G: tl.constexpr,
    S,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Bit-exact ``[B, Hkv, S, G, D] -> [B, S, Hkv, G, D]`` layout transform."""
    bhg = tl.program_id(0).to(tl.int64)
    sb = tl.program_id(1).to(tl.int64)
    g = bhg % G
    bh = bhg // G
    b = bh // HKV
    hkv = bh % HKV
    s_offs = sb * BLOCK_S + tl.arange(0, BLOCK_S)
    d_offs = tl.arange(0, D)
    sm = s_offs < S
    in_off = ((bh * S + s_offs[:, None]) * G + g) * D + d_offs[None, :]
    out_off = (((b * S + s_offs[:, None]) * HKV + hkv) * G + g) * D + d_offs[None, :]
    vals = tl.load(in_ptr + in_off, mask=sm[:, None], other=0.0, eviction_policy="evict_first")
    tl.store(out_ptr + out_off, vals, mask=sm[:, None], cache_modifier=".cs")


@triton.jit(do_not_specialize=["S"])
def _go_bshd_to_bhsg_kernel(
    in_ptr,
    out_ptr,
    HKV: tl.constexpr,
    G: tl.constexpr,
    S,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Bit-exact ``[B, S, Hkv, G, D] -> [B, Hkv, S, G, D]`` layout transform."""
    bhg = tl.program_id(0).to(tl.int64)
    sb = tl.program_id(1).to(tl.int64)
    g = bhg % G
    bh = bhg // G
    b = bh // HKV
    hkv = bh % HKV
    s_offs = sb * BLOCK_S + tl.arange(0, BLOCK_S)
    d_offs = tl.arange(0, D)
    sm = s_offs < S
    in_off = (((b * S + s_offs[:, None]) * HKV + hkv) * G + g) * D + d_offs[None, :]
    out_off = ((bh * S + s_offs[:, None]) * G + g) * D + d_offs[None, :]
    vals = tl.load(in_ptr + in_off, mask=sm[:, None], other=0.0, eviction_policy="evict_first")
    tl.store(out_ptr + out_off, vals, mask=sm[:, None], cache_modifier=".cs")


def _transpose_q_bhsd_to_bhsg(q: torch.Tensor, kv_heads: int, group: int) -> torch.Tensor:
    b, _, s, d = q.shape
    if q.is_cuda and q.is_contiguous() and d in (64, 128, 256, 512) and q.numel() > 0:
        out = torch.empty((b * kv_heads, s * group, d), device=q.device, dtype=q.dtype)
        bs = 4 if d >= 512 else 8
        _q_bhsd_to_bhsg_kernel[(b * kv_heads * group, triton.cdiv(s, bs))](
            q, out, G=group, S=s, D=d, BLOCK_S=bs, num_warps=4
        )
        return out
    return q.view(b * kv_heads, group, s, d).transpose(1, 2).contiguous().view(b * kv_heads, s * group, d)


def _transpose_dq_bhsg_to_bhsd(
    dq_sg: torch.Tensor, batch: int, kv_heads: int, group: int, seq: int, dim: int
) -> torch.Tensor:
    if dq_sg.is_cuda and dq_sg.is_contiguous() and dim in (64, 128, 256, 512) and dq_sg.numel() > 0:
        out = torch.empty((batch, kv_heads * group, seq, dim), device=dq_sg.device, dtype=dq_sg.dtype)
        bs = 4 if dim >= 512 else 8
        _dq_bhsg_to_bhsd_kernel[(batch * kv_heads * group, triton.cdiv(seq, bs))](
            dq_sg, out, G=group, S=seq, D=dim, BLOCK_S=bs, num_warps=4
        )
        return out
    return (
        dq_sg.view(batch * kv_heads, seq, group, dim)
        .transpose(1, 2)
        .contiguous()
        .view(batch, kv_heads * group, seq, dim)
    )


def _transpose_out_bhsg_to_bshd(
    out_sg: torch.Tensor, batch: int, kv_heads: int, group: int, seq: int, dim: int
) -> torch.Tensor:
    if out_sg.is_cuda and out_sg.is_contiguous() and dim in (64, 128, 256, 512) and out_sg.numel() > 0:
        out = torch.empty((batch, seq, kv_heads * group, dim), device=out_sg.device, dtype=out_sg.dtype)
        bs = 4 if dim >= 512 else 8
        _out_bhsg_to_bshd_kernel[(batch * kv_heads * group, triton.cdiv(seq, bs))](
            out_sg, out, HKV=kv_heads, G=group, S=seq, D=dim, BLOCK_S=bs, num_warps=4
        )
        return out
    return (
        out_sg.view(batch, kv_heads, seq, group, dim)
        .transpose(1, 2)
        .contiguous()
        .view(batch, seq, kv_heads * group, dim)
    )


def _transpose_go_bshd_to_bhsg(go_bshd: torch.Tensor, kv_heads: int, group: int) -> torch.Tensor:
    b, s, _, d = go_bshd.shape
    if go_bshd.is_cuda and go_bshd.is_contiguous() and d in (64, 128, 256, 512) and go_bshd.numel() > 0:
        out = torch.empty((b * kv_heads, s * group, d), device=go_bshd.device, dtype=go_bshd.dtype)
        bs = 4 if d >= 512 else 8
        _go_bshd_to_bhsg_kernel[(b * kv_heads * group, triton.cdiv(s, bs))](
            go_bshd, out, HKV=kv_heads, G=group, S=s, D=d, BLOCK_S=bs, num_warps=4
        )
        return out
    return (
        go_bshd.view(b, s, kv_heads, group, d)
        .transpose(1, 2)
        .contiguous()
        .view(b * kv_heads, s * group, d)
    )


@triton.jit(do_not_specialize=["total_rows"])
def _expand_kv_gqa2_kernel(
    k_ptr,
    v_ptr,
    ke_ptr,
    ve_ptr,
    total_rows,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Fused 2x GQA head expansion of contiguous ``[B, S, Hkv, D]`` K and V into ``[B, S, 2*Hkv, D]``."""
    rb = tl.program_id(0).to(tl.int64)
    is_v = tl.program_id(1)
    r_offs = rb * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = r_offs < total_rows
    d_offs = tl.arange(0, D)
    src_p = v_ptr if is_v == 1 else k_ptr
    dst_p = ve_ptr if is_v == 1 else ke_ptr
    vals = tl.load(src_p + r_offs[:, None] * D + d_offs[None, :], mask=rm[:, None], eviction_policy="evict_first")
    dst_base = dst_p + (r_offs[:, None] * 2) * D + d_offs[None, :]
    tl.store(dst_base, vals, mask=rm[:, None], cache_modifier=".cs")
    tl.store(dst_base + D, vals, mask=rm[:, None], cache_modifier=".cs")


@triton.jit(do_not_specialize=["total_rows"])
def _reduce_dkv_gqa2_kernel(
    dke_ptr,
    dve_ptr,
    dk_ptr,
    dv_ptr,
    total_rows,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Fused 2x GQA head reduction of contiguous ``[B, S, 2*Hkv, D]`` dK and dV into ``[B, S, Hkv, D]``."""
    rb = tl.program_id(0).to(tl.int64)
    is_v = tl.program_id(1)
    r_offs = rb * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = r_offs < total_rows
    d_offs = tl.arange(0, D)
    src_p = dve_ptr if is_v == 1 else dke_ptr
    dst_p = dv_ptr if is_v == 1 else dk_ptr
    src_base = src_p + (r_offs[:, None] * 2) * D + d_offs[None, :]
    v0 = tl.load(src_base, mask=rm[:, None], eviction_policy="evict_first").to(tl.float32)
    v1 = tl.load(src_base + D, mask=rm[:, None], eviction_policy="evict_first").to(tl.float32)
    tl.store(
        dst_p + r_offs[:, None] * D + d_offs[None, :],
        (v0 + v1).to(dst_p.dtype.element_ty),
        mask=rm[:, None],
        cache_modifier=".cs",
    )


def expand_kv_gqa2(k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand contiguous ``[B, S, Hkv, D]`` K, V by 2x along heads into contiguous ``[B, S, 2*Hkv, D]``."""
    b, s, hkv, d = k.shape
    if k.is_cuda and k.is_contiguous() and v.is_contiguous() and k.numel() > 0:
        kv_e = torch.empty((2, b, s, hkv * 2, d), device=k.device, dtype=k.dtype)
        ke, ve = kv_e[0], kv_e[1]
        if k.dtype == torch.bfloat16 and d == 256:
            cuda_ext = get_gemma4_cuda_ext()
            if cuda_ext is not None and hasattr(cuda_ext, "expand_kv_gqa2_cuda"):
                cuda_ext.expand_kv_gqa2_cuda(k, v, ke, ve)
                return ke, ve
        if d in (64, 128, 256, 512):
            rows = b * s * hkv
            br = 8 if d <= 256 else 4
            _expand_kv_gqa2_kernel[(triton.cdiv(rows, br), 2)](k, v, ke, ve, rows, D=d, BLOCK_R=br, num_warps=4)
            return ke, ve
    return k.repeat_interleave(2, dim=2).contiguous(), v.repeat_interleave(2, dim=2).contiguous()


def reduce_dkv_gqa2(dke: torch.Tensor, dve: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum adjacent head pairs of contiguous ``[B, S, 2*Hkv, D]`` dK, dV into contiguous ``[B, S, Hkv, D]``."""
    b, s, hq, d = dke.shape
    hkv = hq // 2
    if dke.is_cuda and dke.is_contiguous() and dve.is_contiguous() and dke.numel() > 0:
        dkv = torch.empty((2, b, s, hkv, d), device=dke.device, dtype=dke.dtype)
        dk, dv = dkv[0], dkv[1]
        if dke.dtype == torch.bfloat16 and d == 256:
            cuda_ext = get_gemma4_cuda_ext()
            if cuda_ext is not None and hasattr(cuda_ext, "reduce_dkv_gqa2_cuda"):
                cuda_ext.reduce_dkv_gqa2_cuda(dke, dve, dk, dv)
                return dk, dv
        if d in (64, 128, 256, 512):
            rows = b * s * hkv
            br = 8 if d <= 256 else 4
            _reduce_dkv_gqa2_kernel[(triton.cdiv(rows, br), 2)](dke, dve, dk, dv, rows, D=d, BLOCK_R=br, num_warps=4)
            return dk, dv
    dk = dke.view(b, s, hkv, 2, d).float().sum(dim=3).to(dke.dtype)
    dv = dve.view(b, s, hkv, 2, d).float().sum(dim=3).to(dve.dtype)
    return dk, dv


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


def _select_global_chunk_count(batch: int, q_len: int) -> int:
    """Choose block-triangular chunk count for Hopper wide-head causal global attention."""
    raw = env_str("HALO_GLOBAL_ATTN_CHUNKS")
    if raw is not None:
        override = env_non_negative_int("HALO_GLOBAL_ATTN_CHUNKS", 1)
        return max(1, override)
    if q_len == 4096:
        return 4
    if q_len == 2048:
        return 4 if batch >= 2 else 2
    if q_len == 1024 and batch >= 4:
        return 4
    return 1


class _ChunkedCausalMatmulGlobalAttention(torch.autograd.Function):
    """Exact 0-ULP-forward block-triangular chunked causal attention skipping upper-triangle GEMM/softmax blocks."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        scaling: float,
        n_chunks: int,
    ) -> torch.Tensor:
        batch, heads, q_len, dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        key, value = key[:, :, :q_len], value[:, :, :q_len]
        q_in, k_in, v_in = to_autocast_dtype(query, key, value)
        if not q_in.is_contiguous():
            q_in = q_in.contiguous()
        if not k_in.is_contiguous():
            k_in = k_in.contiguous()
        if not v_in.is_contiguous():
            v_in = v_in.contiguous()

        chunk_size = q_len // n_chunks
        q_sg = _transpose_q_bhsd_to_bhsg(q_in, kv_heads, group)
        k_r = k_in.reshape(batch * kv_heads, q_len, dim)
        v_r = v_in.reshape(batch * kv_heads, q_len, dim)
        out_sg = torch.empty_like(q_sg)
        cuda_sm_ext = get_gemma4_cuda_ext()
        apply_scale = scaling != 1.0
        p_chunks: list[torch.Tensor] = []

        for c in range(n_chunks):
            s0 = c * chunk_size
            s1 = (c + 1) * chunk_size
            qc = q_sg[:, s0 * group : s1 * group, :]
            kc = k_r[:, :s1, :]
            vc = v_r[:, :s1, :]
            sc_c = bmm_fp32(qc, kc.transpose(1, 2))
            pc = torch.empty((batch * kv_heads, chunk_size * group, s1), device=q_in.device, dtype=q_in.dtype)
            cuda_sm_ext.causal_softmax_chunk_fwd_exact(
                sc_c, pc, chunk_size, s0, s1, group, float(scaling), apply_scale
            )
            del sc_c
            torch.bmm(pc, vc, out=out_sg[:, s0 * group : s1 * group, :])
            p_chunks.append(pc)

        ctx.scaling = float(scaling)
        ctx.meta = (batch, heads, kv_heads, group, q_len, dim, n_chunks)
        ctx.in_dtypes = (query.dtype, key.dtype, value.dtype)
        ctx.save_for_backward(q_sg, k_r, v_r, *p_chunks)
        return _transpose_out_bhsg_to_bshd(out_sg, batch, kv_heads, group, q_len, dim)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        batch, heads, kv_heads, group, q_len, dim, n_chunks = ctx.meta
        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        if not (need_q or need_k or need_v):
            return None, None, None, None, None

        q_sg, k_r, v_r, *p_chunks = ctx.saved_tensors
        go_in = (
            grad_out
            if (grad_out.dtype == q_sg.dtype and grad_out.is_contiguous())
            else grad_out.to(q_sg.dtype).contiguous()
        )
        go_sg = _transpose_go_bshd_to_bhsg(go_in, kv_heads, group)
        chunk_size = q_len // n_chunks
        dq_sg = torch.empty_like(q_sg) if need_q else None
        dk = torch.empty_like(k_r) if need_k else None
        dv = torch.empty_like(v_r) if need_v else None
        cuda_sm_ext = get_gemma4_cuda_ext() if (need_q or need_k) else None
        apply_scale = ctx.scaling != 1.0

        for c in range(n_chunks - 1, -1, -1):
            s0 = c * chunk_size
            s1 = (c + 1) * chunk_size
            goc = go_sg[:, s0 * group : s1 * group, :]
            pc = p_chunks[c]
            if need_v:
                if c == n_chunks - 1:
                    torch.bmm(pc.transpose(1, 2), goc, out=dv)
                else:
                    torch.baddbmm(dv[:, :s1, :], pc.transpose(1, 2), goc, out=dv[:, :s1, :])
            if not (need_q or need_k):
                continue
            vc = v_r[:, :s1, :]
            dp = torch.bmm(goc, vc.transpose(1, 2))
            ds = torch.empty_like(dp)
            cuda_sm_ext.causal_softmax_chunk_bwd_bf16_exact(
                dp, pc, ds, chunk_size, s0, s1, group, ctx.scaling, apply_scale
            )
            del dp
            if need_q:
                kc = k_r[:, :s1, :]
                torch.bmm(ds, kc, out=dq_sg[:, s0 * group : s1 * group, :])
            if need_k:
                qc = q_sg[:, s0 * group : s1 * group, :]
                if c == n_chunks - 1:
                    torch.bmm(ds.transpose(1, 2), qc, out=dk)
                else:
                    torch.baddbmm(dk[:, :s1, :], ds.transpose(1, 2), qc, out=dk[:, :s1, :])
            del ds

        qd, kd, vd = ctx.in_dtypes
        dq_out = _transpose_dq_bhsg_to_bhsd(dq_sg, batch, kv_heads, group, q_len, dim) if need_q else None
        dk_out = dk.view(batch, kv_heads, q_len, dim) if need_k else None
        dv_out = dv.view(batch, kv_heads, q_len, dim) if need_v else None
        if dq_out is not None and dq_out.dtype != qd:
            dq_out = dq_out.to(qd)
        if dk_out is not None and dk_out.dtype != kd:
            dk_out = dk_out.to(kd)
        if dv_out is not None and dv_out.dtype != vd:
            dv_out = dv_out.to(vd)
        return dq_out, dk_out, dv_out, None, None


def warm_attention_layout_kernels(
    *, device: torch.device, dtype: torch.dtype, head_dims: tuple[int, ...] = (256, 512), group: int = 8, kv_heads: int = 2
) -> None:
    """Precompile Triton layout and GQA2 expand/reduce kernels outside CUDA graph capture."""
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return
    for d in head_dims:
        if d == 256:
            k = torch.zeros((1, 16, 8, 256), device=device, dtype=dtype)
            v = torch.zeros((1, 16, 8, 256), device=device, dtype=dtype)
            ke, ve = expand_kv_gqa2(k, v)
            reduce_dkv_gqa2(ke, ve)
        if d in (64, 128, 256, 512) and kv_heads > 0 and group > 0:
            q = torch.zeros((1, kv_heads * group, 16, d), device=device, dtype=dtype)
            q_sg = _transpose_q_bhsd_to_bhsg(q, kv_heads, group)
            _transpose_dq_bhsg_to_bhsd(q_sg, 1, kv_heads, group, 16, d)
            o_bshd = _transpose_out_bhsg_to_bshd(q_sg, 1, kv_heads, group, 16, d)
            _transpose_go_bshd_to_bhsg(o_bshd, kv_heads, group)


def fused_causal_matmul_global_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaling: float,
    *,
    save_fp32: bool = True,
    exact_fwd: bool = False,
) -> torch.Tensor:
    """Causal wide-head matmul attention with fused fp32 softmax; returns ``[B, S, H, D]``."""
    batch, heads, q_len, dim = query.shape
    kv_len = min(key.shape[-2], q_len)
    n_chunks = _select_global_chunk_count(batch, q_len)
    if (
        not exact_fwd
        and not save_fp32
        and n_chunks > 1
        and query.is_cuda
        and query.dtype == torch.bfloat16
        and q_len == kv_len
        and q_len <= 4096
        and q_len % (n_chunks * 8) == 0
        and heads % key.shape[1] == 0
        and dim in (64, 128, 256, 512)
    ):
        cuda_sm_ext = get_gemma4_cuda_ext()
        if (
            cuda_sm_ext is not None
            and hasattr(cuda_sm_ext, "causal_softmax_chunk_fwd_exact")
            and hasattr(cuda_sm_ext, "causal_softmax_chunk_bwd_bf16_exact")
        ):
            return _ChunkedCausalMatmulGlobalAttention.apply(query, key, value, float(scaling), n_chunks)
    return _FusedCausalMatmulGlobalAttention.apply(query, key, value, float(scaling), bool(save_fp32), bool(exact_fwd))
