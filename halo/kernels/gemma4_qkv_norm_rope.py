"""Bit-exact forward + fused SM90+ PTX single-pass backward QKV-Norm + RoPE + layout transform for Gemma 4."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import rsqrt as tl_rsqrt_ieee

from halo.kernels.gemma4_cuda_ops import get_gemma4_cuda_ext
from halo.kernels.gemma4_rope import _bf16_add_rn, _bf16_mul_rn, _bf16_neg

_MAX_QKV_BWD_CHUNKS = 256


def _can_use_cuda_qkv(h_q: int, h_kv: int, d: int, k_eq_v: bool) -> bool:
    return (d == 256 and h_q == 16 and h_kv == 8 and not k_eq_v) or (
        d == 512 and h_q == 16 and h_kv == 2 and k_eq_v
    )


def _is_vec8_aligned(t: torch.Tensor, *strides: int) -> bool:
    if (t.data_ptr() & 15) != 0:
        return False
    mask = 0
    for st in strides:
        mask |= st
    return (mask & 7) == 0


def _supports_sm90_qkv_ptx(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 9


@triton.jit(
    do_not_specialize=[
        "S",
        "stride_q_b",
        "stride_q_s",
        "stride_q_h",
        "stride_k_b",
        "stride_k_s",
        "stride_k_h",
        "stride_v_b",
        "stride_v_s",
        "stride_v_h",
        "stride_cs_b",
        "stride_cs_s",
        "stride_sin_b",
        "stride_sin_s",
        "eps",
    ]
)
def _fused_qkv_norm_rope_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    S,
    stride_q_b,
    stride_q_s,
    stride_q_h,
    stride_k_b,
    stride_k_s,
    stride_k_h,
    stride_v_b,
    stride_v_s,
    stride_v_h,
    stride_cs_b,
    stride_cs_s,
    stride_sin_b,
    stride_sin_s,
    eps,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    HALF_D: tl.constexpr,
    OUT_BSHD: tl.constexpr,
    K_EQ_V: tl.constexpr,
):
    """Single-launch Q/K/V IEEE-rsqrt RMSNorm + SM90 PTX RoPE + BSHD/BHSD layout write (zero intermediate HBM)."""
    bs = tl.program_id(0).to(tl.int64)
    h_all = tl.program_id(1).to(tl.int64)
    b = bs // S
    s = bs % S
    offs = tl.arange(0, HALF_D)
    d_full: tl.constexpr = 2 * HALF_D
    inv_d: tl.constexpr = 1.0 / d_full

    if h_all < H_Q:
        h = h_all
        in_base = q_ptr + b * stride_q_b + s * stride_q_s + h * stride_q_h
        x1 = tl.load(in_base + offs, eviction_policy="evict_first").to(tl.float32)
        x2 = tl.load(in_base + HALF_D + offs, eviction_policy="evict_first").to(tl.float32)
        mean_sq = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) * inv_d
        rstd = tl_rsqrt_ieee(mean_sq + eps)
        w1 = tl.load(qw_ptr + offs).to(tl.float32)
        w2 = tl.load(qw_ptr + HALF_D + offs).to(tl.float32)
        n1 = (x1 * rstd * w1).to(tl.bfloat16)
        n2 = (x2 * rstd * w2).to(tl.bfloat16)
        cs_off = b * stride_cs_b + s * stride_cs_s
        sin_off = b * stride_sin_b + s * stride_sin_s
        c1 = tl.load(cos_ptr + cs_off + offs)
        c2 = tl.load(cos_ptr + cs_off + HALF_D + offs)
        s1 = tl.load(sin_ptr + sin_off + offs)
        s2 = tl.load(sin_ptr + sin_off + HALF_D + offs)
        y1 = _bf16_add_rn(_bf16_mul_rn(n1, c1), _bf16_mul_rn(_bf16_neg(n2), s1))
        y2 = _bf16_add_rn(_bf16_mul_rn(n2, c2), _bf16_mul_rn(n1, s2))
        out_base = (
            q_out_ptr + (bs * H_Q + h) * d_full if OUT_BSHD else q_out_ptr + ((b * H_Q + h) * S + s) * d_full
        )
        tl.store(out_base + offs, y1)
        tl.store(out_base + HALF_D + offs, y2)
    elif h_all < H_Q + H_KV:
        h = h_all - H_Q
        in_base = k_ptr + b * stride_k_b + s * stride_k_s + h * stride_k_h
        x1 = tl.load(in_base + offs, eviction_policy="evict_first").to(tl.float32)
        x2 = tl.load(in_base + HALF_D + offs, eviction_policy="evict_first").to(tl.float32)
        mean_sq = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) * inv_d
        rstd = tl_rsqrt_ieee(mean_sq + eps)
        w1 = tl.load(kw_ptr + offs).to(tl.float32)
        w2 = tl.load(kw_ptr + HALF_D + offs).to(tl.float32)
        n1 = (x1 * rstd * w1).to(tl.bfloat16)
        n2 = (x2 * rstd * w2).to(tl.bfloat16)
        cs_off = b * stride_cs_b + s * stride_cs_s
        sin_off = b * stride_sin_b + s * stride_sin_s
        c1 = tl.load(cos_ptr + cs_off + offs)
        c2 = tl.load(cos_ptr + cs_off + HALF_D + offs)
        s1 = tl.load(sin_ptr + sin_off + offs)
        s2 = tl.load(sin_ptr + sin_off + HALF_D + offs)
        y1 = _bf16_add_rn(_bf16_mul_rn(n1, c1), _bf16_mul_rn(_bf16_neg(n2), s1))
        y2 = _bf16_add_rn(_bf16_mul_rn(n2, c2), _bf16_mul_rn(n1, s2))
        k_base = (
            k_out_ptr + (bs * H_KV + h) * d_full if OUT_BSHD else k_out_ptr + ((b * H_KV + h) * S + s) * d_full
        )
        tl.store(k_base + offs, y1)
        tl.store(k_base + HALF_D + offs, y2)
        if K_EQ_V:
            v1 = (x1 * rstd).to(tl.bfloat16)
            v2 = (x2 * rstd).to(tl.bfloat16)
            v_base = (
                v_out_ptr + (bs * H_KV + h) * d_full if OUT_BSHD else v_out_ptr + ((b * H_KV + h) * S + s) * d_full
            )
            tl.store(v_base + offs, v1)
            tl.store(v_base + HALF_D + offs, v2)
    else:
        h = h_all - H_Q - H_KV
        in_base = v_ptr + b * stride_v_b + s * stride_v_s + h * stride_v_h
        x1 = tl.load(in_base + offs, eviction_policy="evict_first").to(tl.float32)
        x2 = tl.load(in_base + HALF_D + offs, eviction_policy="evict_first").to(tl.float32)
        mean_sq = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) * inv_d
        rstd = tl_rsqrt_ieee(mean_sq + eps)
        v1 = (x1 * rstd).to(tl.bfloat16)
        v2 = (x2 * rstd).to(tl.bfloat16)
        v_base = (
            v_out_ptr + (bs * H_KV + h) * d_full if OUT_BSHD else v_out_ptr + ((b * H_KV + h) * S + s) * d_full
        )
        tl.store(v_base + offs, v1)
        tl.store(v_base + HALF_D + offs, v2)


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "stride_gq_b",
        "stride_gq_s",
        "stride_gq_h",
        "stride_gk_b",
        "stride_gk_s",
        "stride_gk_h",
        "stride_gv_b",
        "stride_gv_s",
        "stride_gv_h",
        "stride_q_b",
        "stride_q_s",
        "stride_q_h",
        "stride_k_b",
        "stride_k_s",
        "stride_k_h",
        "stride_v_b",
        "stride_v_s",
        "stride_v_h",
        "stride_cs_b",
        "stride_cs_s",
        "stride_sin_b",
        "stride_sin_s",
        "eps",
        "n_chunks",
    ]
)
def _fused_qkv_norm_rope_bwd_kernel(
    gq_ptr,
    gk_ptr,
    gv_ptr,
    q_in_ptr,
    k_in_ptr,
    v_in_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    dq_in_ptr,
    dk_in_ptr,
    dv_in_ptr,
    pdqw_ptr,
    pdkw_ptr,
    B,
    S,
    stride_gq_b,
    stride_gq_s,
    stride_gq_h,
    stride_gk_b,
    stride_gk_s,
    stride_gk_h,
    stride_gv_b,
    stride_gv_s,
    stride_gv_h,
    stride_q_b,
    stride_q_s,
    stride_q_h,
    stride_k_b,
    stride_k_s,
    stride_k_h,
    stride_v_b,
    stride_v_s,
    stride_v_h,
    stride_cs_b,
    stride_cs_s,
    stride_sin_b,
    stride_sin_s,
    eps,
    n_chunks,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    HALF_D: tl.constexpr,
    K_EQ_V: tl.constexpr,
    NEEDS_DQ: tl.constexpr,
    NEEDS_DK: tl.constexpr,
    NEEDS_DV: tl.constexpr,
    NEEDS_DQW: tl.constexpr,
    NEEDS_DKW: tl.constexpr,
):
    """Single-pass fused RoPE bwd + Q/K/V RMSNorm bwd (recomputing rstd in registers) + partial dW accumulation."""
    chunk_id = tl.program_id(0).to(tl.int64)
    h_all = tl.program_id(1).to(tl.int64)
    total_bs = B.to(tl.int64) * S.to(tl.int64)
    chunks = n_chunks.to(tl.int64)
    base_bs = total_bs // chunks
    extra_bs = total_bs % chunks
    bs_start = chunk_id * base_bs + tl.minimum(chunk_id, extra_bs)
    bs_end = bs_start + base_bs + tl.where(chunk_id < extra_bs, 1, 0)
    offs = tl.arange(0, HALF_D)
    inv_d = 1.0 / (2 * HALF_D)
    d_full = 2 * HALF_D

    if h_all < H_Q:
        if (not NEEDS_DQ) and (not NEEDS_DQW):
            return
        h = h_all
        w1 = tl.load(qw_ptr + offs).to(tl.float32)
        w2 = tl.load(qw_ptr + HALF_D + offs).to(tl.float32)
        if NEEDS_DQW:
            acc1 = tl.zeros((HALF_D,), dtype=tl.float32)
            acc2 = tl.zeros((HALF_D,), dtype=tl.float32)
        for bs in range(bs_start, bs_end):
            b = bs // S
            s = bs % S
            go_base = gq_ptr + b * stride_gq_b + s * stride_gq_s + h * stride_gq_h
            dy1 = tl.load(go_base + offs, eviction_policy="evict_first")
            dy2 = tl.load(go_base + HALF_D + offs, eviction_policy="evict_first")
            cs_off = b * stride_cs_b + s * stride_cs_s
            sin_off = b * stride_sin_b + s * stride_sin_s
            c1 = tl.load(cos_ptr + cs_off + offs)
            c2 = tl.load(cos_ptr + cs_off + HALF_D + offs)
            s1 = tl.load(sin_ptr + sin_off + offs)
            s2 = tl.load(sin_ptr + sin_off + HALF_D + offs)

            dn1 = _bf16_add_rn(_bf16_mul_rn(dy1, c1), _bf16_mul_rn(dy2, s2)).to(tl.float32)
            dn2 = _bf16_add_rn(_bf16_mul_rn(dy2, c2), _bf16_neg(_bf16_mul_rn(dy1, s1))).to(tl.float32)

            in_base = q_in_ptr + b * stride_q_b + s * stride_q_s + h * stride_q_h
            x1 = tl.load(in_base + offs, eviction_policy="evict_first").to(tl.float32)
            x2 = tl.load(in_base + HALF_D + offs, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.rsqrt((tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) * inv_d + eps)
            xh1 = x1 * rstd
            xh2 = x2 * rstd
            if NEEDS_DQW:
                acc1 += dn1 * xh1
                acc2 += dn2 * xh2
            if NEEDS_DQ:
                m1 = dn1 * w1
                m2 = dn2 * w2
                dot = (tl.sum(m1 * xh1, axis=0) + tl.sum(m2 * xh2, axis=0)) * inv_d
                dx1 = rstd * (m1 - xh1 * dot)
                dx2 = rstd * (m2 - xh2 * dot)
                dx_base = dq_in_ptr + (bs * H_Q + h) * d_full
                tl.store(dx_base + offs, dx1.to(tl.bfloat16), cache_modifier=".cs")
                tl.store(dx_base + HALF_D + offs, dx2.to(tl.bfloat16), cache_modifier=".cs")
        if NEEDS_DQW:
            p_base = pdqw_ptr + (chunk_id * H_Q + h) * d_full
            tl.store(p_base + offs, acc1)
            tl.store(p_base + HALF_D + offs, acc2)
    elif h_all < H_Q + H_KV:
        if (not NEEDS_DK) and (not NEEDS_DKW):
            return
        h = h_all - H_Q
        w1 = tl.load(kw_ptr + offs).to(tl.float32)
        w2 = tl.load(kw_ptr + HALF_D + offs).to(tl.float32)
        if NEEDS_DKW:
            acc1 = tl.zeros((HALF_D,), dtype=tl.float32)
            acc2 = tl.zeros((HALF_D,), dtype=tl.float32)
        for bs in range(bs_start, bs_end):
            b = bs // S
            s = bs % S
            go_base = gk_ptr + b * stride_gk_b + s * stride_gk_s + h * stride_gk_h
            dy1 = tl.load(go_base + offs, eviction_policy="evict_first")
            dy2 = tl.load(go_base + HALF_D + offs, eviction_policy="evict_first")
            cs_off = b * stride_cs_b + s * stride_cs_s
            sin_off = b * stride_sin_b + s * stride_sin_s
            c1 = tl.load(cos_ptr + cs_off + offs)
            c2 = tl.load(cos_ptr + cs_off + HALF_D + offs)
            s1 = tl.load(sin_ptr + sin_off + offs)
            s2 = tl.load(sin_ptr + sin_off + HALF_D + offs)

            dn1 = _bf16_add_rn(_bf16_mul_rn(dy1, c1), _bf16_mul_rn(dy2, s2)).to(tl.float32)
            dn2 = _bf16_add_rn(_bf16_mul_rn(dy2, c2), _bf16_neg(_bf16_mul_rn(dy1, s1))).to(tl.float32)

            in_base = k_in_ptr + b * stride_k_b + s * stride_k_s + h * stride_k_h
            x1 = tl.load(in_base + offs, eviction_policy="evict_first").to(tl.float32)
            x2 = tl.load(in_base + HALF_D + offs, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.rsqrt((tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) * inv_d + eps)
            xh1 = x1 * rstd
            xh2 = x2 * rstd
            if NEEDS_DKW:
                acc1 += dn1 * xh1
                acc2 += dn2 * xh2
            if NEEDS_DK:
                m1 = dn1 * w1
                m2 = dn2 * w2
                if K_EQ_V:
                    gv_base = gv_ptr + b * stride_gv_b + s * stride_gv_s + h * stride_gv_h
                    m1 = m1 + tl.load(gv_base + offs, eviction_policy="evict_first").to(tl.float32)
                    m2 = m2 + tl.load(gv_base + HALF_D + offs, eviction_policy="evict_first").to(tl.float32)
                dot = (tl.sum(m1 * xh1, axis=0) + tl.sum(m2 * xh2, axis=0)) * inv_d
                dx1 = rstd * (m1 - xh1 * dot)
                dx2 = rstd * (m2 - xh2 * dot)
                dx_base = dk_in_ptr + (bs * H_KV + h) * d_full
                tl.store(dx_base + offs, dx1.to(tl.bfloat16), cache_modifier=".cs")
                tl.store(dx_base + HALF_D + offs, dx2.to(tl.bfloat16), cache_modifier=".cs")
        if NEEDS_DKW:
            p_base = pdkw_ptr + (chunk_id * H_KV + h) * d_full
            tl.store(p_base + offs, acc1)
            tl.store(p_base + HALF_D + offs, acc2)
    else:
        if not NEEDS_DV:
            return
        h = h_all - H_Q - H_KV
        for bs in range(bs_start, bs_end):
            b = bs // S
            s = bs % S
            gv_base = gv_ptr + b * stride_gv_b + s * stride_gv_s + h * stride_gv_h
            dy1 = tl.load(gv_base + offs, eviction_policy="evict_first").to(tl.float32)
            dy2 = tl.load(gv_base + HALF_D + offs, eviction_policy="evict_first").to(tl.float32)
            in_base = v_in_ptr + b * stride_v_b + s * stride_v_s + h * stride_v_h
            x1 = tl.load(in_base + offs, eviction_policy="evict_first").to(tl.float32)
            x2 = tl.load(in_base + HALF_D + offs, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.rsqrt((tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) * inv_d + eps)
            xh1 = x1 * rstd
            xh2 = x2 * rstd
            dot = (tl.sum(dy1 * xh1, axis=0) + tl.sum(dy2 * xh2, axis=0)) * inv_d
            dx1 = rstd * (dy1 - xh1 * dot)
            dx2 = rstd * (dy2 - xh2 * dot)
            dx_base = dv_in_ptr + (bs * H_KV + h) * d_full
            tl.store(dx_base + offs, dx1.to(tl.bfloat16), cache_modifier=".cs")
            tl.store(dx_base + HALF_D + offs, dx2.to(tl.bfloat16), cache_modifier=".cs")


@triton.jit(do_not_specialize=["n_rows"])
def _reduce_partial_dw_1d_kernel(
    partial_ptr,
    out_ptr,
    n_rows,
    D: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_c = tl.program_id(0)
    cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = cols < D
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for r0 in range(0, n_rows, BLOCK_R):
        rows = r0 + tl.arange(0, BLOCK_R)
        rmask = rows < n_rows
        vals = tl.load(
            partial_ptr + rows[:, None].to(tl.int64) * D + cols[None, :],
            mask=rmask[:, None] & cmask[None, :],
            other=0.0,
        )
        acc += tl.sum(vals, axis=0)
    tl.store(out_ptr + cols, acc.to(out_ptr.dtype.element_ty), mask=cmask)


@triton.jit(do_not_specialize=["n_rows", "n_splits"])
def _reduce_partial_stage1_2d_kernel(
    partial_ptr,
    mid_ptr,
    n_rows,
    n_splits,
    D: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Stage-1 parallel 2D partial-dW reduction using ``(D // BLOCK_C) * n_splits`` CTAs."""
    pid_c = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    rows_per_split = (n_rows.to(tl.int64) + n_splits.to(tl.int64) - 1) // n_splits.to(tl.int64)
    r_start = pid_s * rows_per_split
    r_end = tl.minimum(r_start + rows_per_split, n_rows.to(tl.int64))
    cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = cols < D
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    r0 = r_start
    while r0 < r_end:
        rows = r0 + tl.arange(0, BLOCK_R)
        rmask = rows < r_end
        vals = tl.load(
            partial_ptr + rows[:, None] * D + cols[None, :],
            mask=rmask[:, None] & cmask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        acc += tl.sum(vals, axis=0)
        r0 += BLOCK_R
    tl.store(mid_ptr + pid_s * D + cols, acc, mask=cmask)


def _reduce_partial(partial: torch.Tensor, ref_w: torch.Tensor) -> torch.Tensor:
    n_rows, d = partial.shape
    out = torch.empty_like(ref_w)
    if n_rows > 128 and d >= 128:
        n_splits = min(16, triton.cdiv(n_rows, 64))
        mid = torch.empty((n_splits, d), device=partial.device, dtype=torch.float32)
        _reduce_partial_stage1_2d_kernel[(triton.cdiv(d, 32), n_splits)](
            partial, mid, n_rows, n_splits, D=d, BLOCK_C=32, BLOCK_R=64, num_warps=4
        )
        _reduce_partial_dw_1d_kernel[(triton.cdiv(d, 64),)](
            mid, out, n_splits, D=d, BLOCK_C=64, BLOCK_R=16, num_warps=4
        )
        return out
    _reduce_partial_dw_1d_kernel[(triton.cdiv(d, 64),)](
        partial, out, n_rows, D=d, BLOCK_C=64, BLOCK_R=64, num_warps=4
    )
    return out


class _FusedGemma4QKVNormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor | None,
        qw: torch.Tensor,
        kw: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        out_bshd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, s, h_q, d = q_in.shape
        h_kv = k_in.shape[2]
        k_eq_v = v_in is None
        q_c = q_in if q_in.stride(-1) == 1 else q_in.contiguous()
        k_c = k_in if k_in.stride(-1) == 1 else k_in.contiguous()
        v_c = k_c if k_eq_v else (v_in if v_in.stride(-1) == 1 else v_in.contiguous())
        qw_c = qw if qw.is_contiguous() else qw.contiguous()
        kw_c = kw if kw.is_contiguous() else kw.contiguous()
        cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
        sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()

        q_shape = (b, s, h_q, d) if out_bshd else (b, h_q, s, d)
        kv_shape = (b, s, h_kv, d) if out_bshd else (b, h_kv, s, d)
        q_out = torch.empty(q_shape, device=q_c.device, dtype=torch.bfloat16)
        k_out = torch.empty(kv_shape, device=q_c.device, dtype=torch.bfloat16)
        v_out = torch.empty(kv_shape, device=q_c.device, dtype=torch.bfloat16)

        cs_b = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
        sin_b = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
        n_heads_grid = h_q + h_kv if k_eq_v else h_q + 2 * h_kv
        half_d = d // 2
        if b * s > 0:
            cuda_ext = (
                get_gemma4_cuda_ext()
                if (
                    _can_use_cuda_qkv(h_q, h_kv, d, k_eq_v)
                    and _is_vec8_aligned(q_c, q_c.stride(0), q_c.stride(1), q_c.stride(2))
                    and _is_vec8_aligned(k_c, k_c.stride(0), k_c.stride(1), k_c.stride(2))
                    and _is_vec8_aligned(v_c, v_c.stride(0), v_c.stride(1), v_c.stride(2))
                    and _is_vec8_aligned(cos_c, cs_b, cos_c.stride(1))
                    and _is_vec8_aligned(sin_c, sin_b, sin_c.stride(1))
                )
                else None
            )
            if cuda_ext is not None and hasattr(cuda_ext, "qkv_norm_rope_fwd_exact"):
                cuda_ext.qkv_norm_rope_fwd_exact(
                    q_c,
                    k_c,
                    v_c,
                    qw_c,
                    kw_c,
                    cos_c,
                    sin_c,
                    q_out,
                    k_out,
                    v_out,
                    q_c.stride(0),
                    q_c.stride(1),
                    q_c.stride(2),
                    k_c.stride(0),
                    k_c.stride(1),
                    k_c.stride(2),
                    v_c.stride(0),
                    v_c.stride(1),
                    v_c.stride(2),
                    cs_b,
                    cos_c.stride(1),
                    sin_b,
                    sin_c.stride(1),
                    b,
                    s,
                    h_q,
                    h_kv,
                    d,
                    float(eps),
                    out_bshd,
                    k_eq_v,
                )
            else:
                _fused_qkv_norm_rope_fwd_kernel[(b * s, n_heads_grid)](
                    q_c,
                    k_c,
                    v_c,
                    qw_c,
                    kw_c,
                    cos_c,
                    sin_c,
                    q_out,
                    k_out,
                    v_out,
                    s,
                    q_c.stride(0),
                    q_c.stride(1),
                    q_c.stride(2),
                    k_c.stride(0),
                    k_c.stride(1),
                    k_c.stride(2),
                    v_c.stride(0),
                    v_c.stride(1),
                    v_c.stride(2),
                    cs_b,
                    cos_c.stride(1),
                    sin_b,
                    sin_c.stride(1),
                    float(eps),
                    H_Q=h_q,
                    H_KV=h_kv,
                    HALF_D=half_d,
                    OUT_BSHD=out_bshd,
                    K_EQ_V=k_eq_v,
                    num_warps=1 if half_d <= 128 else 4,
                )

        ctx.save_for_backward(q_c, k_c, v_c if not k_eq_v else q_c.new_empty(0), qw_c, kw_c, cos_c, sin_c)
        ctx.k_eq_v = k_eq_v
        ctx.out_bshd = out_bshd
        ctx.eps = float(eps)
        ctx.b = b
        ctx.s = s
        ctx.h_q = h_q
        ctx.h_kv = h_kv
        ctx.d = d
        return q_out, k_out, v_out

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        q_c, k_c, v_saved, qw_c, kw_c, cos_c, sin_c = ctx.saved_tensors
        k_eq_v = ctx.k_eq_v
        out_bshd = ctx.out_bshd
        b, s, h_q, h_kv, d = ctx.b, ctx.s, ctx.h_q, ctx.h_kv, ctx.d
        need_dq, need_dk, need_dv_in, need_dqw, need_dkw = ctx.needs_input_grad[:5]
        need_dv = (not k_eq_v) and need_dv_in
        if not (need_dq or need_dk or need_dv or need_dqw or need_dkw):
            return None, None, None, None, None, None, None, None, None

        if b * s == 0:
            return (
                torch.empty_like(q_c) if need_dq else None,
                torch.empty_like(k_c) if need_dk else None,
                torch.empty_like(v_saved) if need_dv else None,
                torch.zeros_like(qw_c) if need_dqw else None,
                torch.zeros_like(kw_c) if need_dkw else None,
                None,
                None,
                None,
                None,
            )

        q_out_shape = (b, s, h_q, d) if out_bshd else (b, h_q, s, d)
        kv_out_shape = (b, s, h_kv, d) if out_bshd else (b, h_kv, s, d)

        def _prep(g: torch.Tensor | None, shape: tuple[int, ...]) -> torch.Tensor:
            if g is None:
                return torch.zeros(shape, device=q_c.device, dtype=torch.bfloat16)
            if g.dtype != torch.bfloat16 or g.stride(-1) != 1:
                return g.to(torch.bfloat16).contiguous()
            return g

        gq = _prep(grad_q, q_out_shape)
        gk = _prep(grad_k, kv_out_shape)
        gv = _prep(grad_v, kv_out_shape)
        v_c = k_c if k_eq_v else v_saved

        if out_bshd:
            sgq = (gq.stride(0), gq.stride(1), gq.stride(2))
            sgk = (gk.stride(0), gk.stride(1), gk.stride(2))
            sgv = (gv.stride(0), gv.stride(1), gv.stride(2))
        else:
            sgq = (gq.stride(0), gq.stride(2), gq.stride(1))
            sgk = (gk.stride(0), gk.stride(2), gk.stride(1))
            sgv = (gv.stride(0), gv.stride(2), gv.stride(1))

        dq_in = torch.empty((b, s, h_q, d), device=q_c.device, dtype=torch.bfloat16) if need_dq else q_c
        dk_in = torch.empty((b, s, h_kv, d), device=q_c.device, dtype=torch.bfloat16) if need_dk else k_c
        dv_in = torch.empty((b, s, h_kv, d), device=q_c.device, dtype=torch.bfloat16) if need_dv else v_c

        cs_b = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
        sin_b = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
        total_bs = b * s

        if (
            _can_use_cuda_qkv(h_q, h_kv, d, k_eq_v)
            and need_dq
            and need_dk
            and (k_eq_v or need_dv)
            and (need_dqw == need_dkw)
            and _is_vec8_aligned(gq, sgq[0], sgq[1], sgq[2])
            and _is_vec8_aligned(gk, sgk[0], sgk[1], sgk[2])
            and _is_vec8_aligned(gv, sgv[0], sgv[1], sgv[2])
            and _is_vec8_aligned(q_c, q_c.stride(0), q_c.stride(1), q_c.stride(2))
            and _is_vec8_aligned(k_c, k_c.stride(0), k_c.stride(1), k_c.stride(2))
            and _is_vec8_aligned(v_c, v_c.stride(0), v_c.stride(1), v_c.stride(2))
            and _is_vec8_aligned(cos_c, cs_b, cos_c.stride(1))
            and _is_vec8_aligned(sin_c, sin_b, sin_c.stride(1))
        ):
            cuda_ext = get_gemma4_cuda_ext()
            if cuda_ext is not None and hasattr(cuda_ext, "qkv_norm_rope_bwd_exact"):
                need_dw = need_dqw
                base_ctas = 528 if d == 256 else 264
                n_ctas = base_ctas if need_dw else min(base_ctas, total_bs)
                if need_dw:
                    dqw_t = torch.empty_like(qw_c)
                    dkw_t = torch.empty_like(kw_c)
                    pdqw_t = torch.empty((n_ctas, d), device=q_c.device, dtype=torch.float32)
                    pdkw_t = torch.empty((n_ctas, d), device=q_c.device, dtype=torch.float32)
                else:
                    dqw_t = qw_c
                    dkw_t = kw_c
                    pdqw_t = torch.empty((n_ctas, 1), device=q_c.device, dtype=torch.float32)
                    pdkw_t = pdqw_t
                cuda_ext.qkv_norm_rope_bwd_exact(
                    gq,
                    gk,
                    gv,
                    q_c,
                    k_c,
                    v_c,
                    qw_c,
                    kw_c,
                    cos_c,
                    sin_c,
                    dq_in,
                    dk_in,
                    dv_in,
                    dqw_t,
                    dkw_t,
                    pdqw_t,
                    pdkw_t,
                    sgq[0],
                    sgq[1],
                    sgq[2],
                    sgk[0],
                    sgk[1],
                    sgk[2],
                    sgv[0],
                    sgv[1],
                    sgv[2],
                    q_c.stride(0),
                    q_c.stride(1),
                    q_c.stride(2),
                    k_c.stride(0),
                    k_c.stride(1),
                    k_c.stride(2),
                    v_c.stride(0),
                    v_c.stride(1),
                    v_c.stride(2),
                    cs_b,
                    cos_c.stride(1),
                    sin_b,
                    sin_c.stride(1),
                    b,
                    s,
                    h_q,
                    h_kv,
                    d,
                    ctx.eps,
                    k_eq_v,
                    need_dw,
                )
                return (
                    dq_in,
                    dk_in,
                    dv_in if need_dv else None,
                    dqw_t if need_dw else None,
                    dkw_t if need_dw else None,
                    None,
                    None,
                    None,
                    None,
                )

        n_heads_grid = h_q + h_kv if k_eq_v else h_q + 2 * h_kv
        if total_bs >= 4096 and d <= 256:
            target_chunks = 256
        elif total_bs >= 2048:
            target_chunks = 128
        else:
            target_chunks = 32
        n_chunks = min(_MAX_QKV_BWD_CHUNKS, max(1, min(total_bs, target_chunks)))
        pdqw = (
            torch.empty((n_chunks * h_q, d), device=q_c.device, dtype=torch.float32)
            if need_dqw
            else torch.empty((1,), device=q_c.device, dtype=torch.float32)
        )
        pdkw = (
            torch.empty((n_chunks * h_kv, d), device=q_c.device, dtype=torch.float32)
            if need_dkw
            else torch.empty((1,), device=q_c.device, dtype=torch.float32)
        )

        half_d = d // 2
        _fused_qkv_norm_rope_bwd_kernel[(n_chunks, n_heads_grid)](
            gq,
            gk,
            gv,
            q_c,
            k_c,
            v_c,
            qw_c,
            kw_c,
            cos_c,
            sin_c,
            dq_in,
            dk_in,
            dv_in,
            pdqw,
            pdkw,
            b,
            s,
            sgq[0],
            sgq[1],
            sgq[2],
            sgk[0],
            sgk[1],
            sgk[2],
            sgv[0],
            sgv[1],
            sgv[2],
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            cs_b,
            cos_c.stride(1),
            sin_b,
            sin_c.stride(1),
            ctx.eps,
            n_chunks,
            H_Q=h_q,
            H_KV=h_kv,
            HALF_D=half_d,
            K_EQ_V=k_eq_v,
            NEEDS_DQ=need_dq,
            NEEDS_DK=need_dk,
            NEEDS_DV=need_dv,
            NEEDS_DQW=need_dqw,
            NEEDS_DKW=need_dkw,
            num_warps=1 if half_d <= 128 else 4,
        )

        dqw = _reduce_partial(pdqw, qw_c) if need_dqw else None
        dkw = _reduce_partial(pdkw, kw_c) if need_dkw else None
        return (
            dq_in if need_dq else None,
            dk_in if need_dk else None,
            dv_in if need_dv else None,
            dqw,
            dkw,
            None,
            None,
            None,
            None,
        )


def can_use_fused_qkv_norm_rope(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor | None,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    if not (
        q_in.is_cuda
        and k_in.is_cuda
        and q_in.ndim == 4
        and k_in.ndim == 4
        and q_in.dtype == k_in.dtype == qw.dtype == kw.dtype == cos.dtype == sin.dtype == torch.bfloat16
        and not cos.requires_grad
        and not sin.requires_grad
        and _supports_sm90_qkv_ptx(q_in.device)
        and not torch.are_deterministic_algorithms_enabled()
    ):
        return False
    b, s, _hq, d = q_in.shape
    if d not in (128, 256, 512) or k_in.shape[0] != b or k_in.shape[1] != s or k_in.shape[3] != d:
        return False
    if v_in is not None and (not v_in.is_cuda or v_in.dtype != torch.bfloat16 or v_in.shape != k_in.shape):
        return False
    if qw.shape != (d,) or kw.shape != (d,):
        return False
    return (
        cos.ndim == 3
        and sin.ndim == 3
        and cos.shape[0] in (1, b)
        and sin.shape[0] in (1, b)
        and cos.shape[1] == s
        and sin.shape[1] == s
        and cos.shape[2] == d
        and sin.shape[2] == d
    )


def gemma4_qkv_norm_rope(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor | None,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    *,
    out_bshd: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact forward + fused SM90+ PTX single-pass backward QKV RMSNorm + RoPE + layout transform."""
    return _FusedGemma4QKVNormRoPE.apply(q_in, k_in, v_in, qw, kw, cos, sin, float(eps), bool(out_bshd))


def warm_gemma4_qkv_norm_rope(
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    specs: tuple[tuple[int, int, int, bool, bool], ...] = (
        (16, 8, 256, False, False),
        (16, 2, 512, True, False),
    ),
) -> None:
    """Pre-compile bit-exact QKV-Norm+RoPE forward & fused backward kernels (full-train and LoRA frozen-norm)."""
    if dtype != torch.bfloat16 or not _supports_sm90_qkv_ptx(device):
        return
    get_gemma4_cuda_ext()
    for h_q, h_kv, d, k_eq_v, out_bshd in sorted(set(specs)):
        if d not in (128, 256, 512):
            continue
        cos = torch.ones((1, 8, d), device=device, dtype=dtype)
        sin = torch.zeros((1, 8, d), device=device, dtype=dtype)
        for w_grad in (True, False):
            q = torch.zeros((1, 8, h_q, d), device=device, dtype=dtype, requires_grad=True)
            k = torch.zeros((1, 8, h_kv, d), device=device, dtype=dtype, requires_grad=True)
            v = None if k_eq_v else torch.zeros((1, 8, h_kv, d), device=device, dtype=dtype, requires_grad=True)
            qw = torch.ones((d,), device=device, dtype=dtype, requires_grad=w_grad)
            kw = torch.ones((d,), device=device, dtype=dtype, requires_grad=w_grad)
            qo, ko, vo = gemma4_qkv_norm_rope(q, k, v, qw, kw, cos, sin, 1e-6, out_bshd=out_bshd)
            inputs = [q, k] + ([] if v is None else [v]) + ([qw, kw] if w_grad else [])
            torch.autograd.grad((qo.sum() + ko.sum() + vo.sum()), inputs)
