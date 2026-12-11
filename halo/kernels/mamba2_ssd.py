"""Fused Triton Mamba-2 SSD chunk scan (forward + backward) with native ``seq_idx`` document isolation, zero-copy
strided inputs, and TensorCore contractions (IEEE fp32 for fp32 inputs, bf16/tf32 TensorCores with fp32 accumulation
for bf16/fp16 inputs)."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from halo.env import env_flag


@triton.jit
def _seg_cumsum_combine(val_l, seg_l, val_r, seg_r):
    same = seg_l == seg_r
    return tl.where(same, val_l + val_r, val_r), seg_r


@triton.jit
def _chunk_cumsum_fwd_kernel(
    dt_ptr,
    A_ptr,
    dt_bias_ptr,
    seq_idx_ptr,
    dt_out_ptr,
    dA_cs_ptr,
    seq_len,
    chunk_size,
    dt_min,
    dt_max,
    stride_dt_b,
    stride_dt_l,
    stride_dt_h,
    stride_si_b,
    stride_si_l,
    stride_do_b,
    stride_do_h,
    stride_do_c,
    stride_do_q,
    HAS_DT_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_BF16_DT: tl.constexpr,
    Q_PAD: tl.constexpr,
    FP32_DACS: tl.constexpr = False,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)

    offs_q = tl.arange(0, Q_PAD)
    t = pid_c * chunk_size + offs_q
    in_chunk = offs_q < chunk_size
    in_seq = in_chunk & (t < seq_len)

    dt_ptrs = dt_ptr + pid_b * stride_dt_b + t * stride_dt_l + pid_h * stride_dt_h
    dt_raw = tl.load(dt_ptrs, mask=in_seq, other=0.0)
    if HAS_DT_BIAS:
        bias = tl.load(dt_bias_ptr + pid_h)
        if IS_BF16_DT:
            dt_raw = (dt_raw.to(tl.bfloat16) + bias.to(tl.bfloat16)).to(tl.float32)
        else:
            dt_raw = dt_raw.to(tl.float32) + bias.to(tl.float32)
    else:
        dt_raw = dt_raw.to(tl.float32)

    dt_val = (
        tl.where(dt_raw > 20.0, dt_raw, tl.log(1.0 + tl.exp(tl.minimum(dt_raw, 20.0)))) if DT_SOFTPLUS else dt_raw
    )

    dt_val = tl.minimum(tl.maximum(dt_val, dt_min), dt_max)
    dt_val = tl.where(in_seq, dt_val, 0.0)

    if FP32_DACS:
        A_val = tl.load(A_ptr + pid_h).to(tl.float32)
        dA = A_val * dt_val
    else:
        A_val = tl.load(A_ptr + pid_h).to(tl.float64)
        dA = A_val * dt_val.to(tl.float64)

    if HAS_SEQ_IDX:
        t_clamped = tl.minimum(t, seq_len - 1)
        seg = tl.load(seq_idx_ptr + pid_b * stride_si_b + t_clamped * stride_si_l, mask=in_chunk, other=-1)
        dA_cs, _ = tl.associative_scan((dA, seg), axis=0, combine_fn=_seg_cumsum_combine)
    else:
        dA_cs = tl.cumsum(dA, axis=0)

    out_off = pid_b * stride_do_b + pid_h * stride_do_h + pid_c * stride_do_c + offs_q * stride_do_q
    tl.store(dt_out_ptr + out_off, dt_val, mask=in_chunk)
    tl.store(dA_cs_ptr + out_off, dA_cs, mask=in_chunk)


@triton.jit(do_not_specialize=["nchunks"])
def _chunk_state_fwd_kernel(
    x_ptr,
    B_ptr,
    dt_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    states_ptr,
    seq_len,
    nchunks,
    chunk_size,
    nheads,
    headdim,
    dstate,
    nheads_per_group,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_B_b,
    stride_B_l,
    stride_B_g,
    stride_B_n,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_si_b,
    stride_si_l,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    HAS_SEQ_IDX: tl.constexpr,
    USE_BF16_TC: tl.constexpr,
    DOT_PREC: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_bch = tl.program_id(0)
    pid_mn = tl.program_id(1)

    num_n = tl.cdiv(dstate, BN)
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n

    pid_h = pid_bch % nheads
    pid_bc = pid_bch // nheads
    pid_c = pid_bc % nchunks
    pid_b = pid_bc // nchunks
    pid_g = pid_h // nheads_per_group

    offs_p = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_p = offs_p < headdim
    mask_n = offs_n < dstate

    dt_base = pid_b * stride_dt_b + pid_h * stride_dt_h + pid_c * stride_dt_c
    dA_last = tl.load(dA_cs_ptr + dt_base + (chunk_size - 1) * stride_dt_q)

    if HAS_SEQ_IDX:
        t_end = tl.minimum((pid_c + 1) * chunk_size - 1, seq_len - 1)
        seq_end = tl.load(seq_idx_ptr + pid_b * stride_si_b + t_end * stride_si_l)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    x_base = pid_b * stride_x_b + pid_h * stride_x_h
    B_base = pid_b * stride_B_b + pid_g * stride_B_g

    for k_start in range(0, chunk_size, BK):
        offs_k = k_start + tl.arange(0, BK)
        t = pid_c * chunk_size + offs_k
        mask_k = (offs_k < chunk_size) & (t < seq_len)

        dt_k = tl.load(dt_ptr + dt_base + offs_k * stride_dt_q, mask=mask_k, other=0.0)
        dA_k = tl.load(dA_cs_ptr + dt_base + offs_k * stride_dt_q, mask=mask_k, other=0.0)
        scale = tl.exp(tl.minimum((dA_last - dA_k).to(tl.float32), 0.0)) * dt_k
        if HAS_SEQ_IDX:
            t_c = tl.minimum(t, seq_len - 1)
            seg_k = tl.load(seq_idx_ptr + pid_b * stride_si_b + t_c * stride_si_l, mask=mask_k, other=-1)
            scale = tl.where(mask_k & (seg_k == seq_end), scale, 0.0)
        else:
            scale = tl.where(mask_k, scale, 0.0)

        # Load x [BM, BK] (transposed from [BK, BM]) and B [BK, BN]
        x_ptrs = x_ptr + x_base + t[None, :] * stride_x_l + offs_p[:, None] * stride_x_p
        B_ptrs = B_ptr + B_base + t[:, None] * stride_B_l + offs_n[None, :] * stride_B_n
        x_tile = tl.load(x_ptrs, mask=mask_p[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        B_tile = tl.load(B_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)

        x_scaled = x_tile * scale[None, :]
        if USE_BF16_TC:
            acc = tl.dot(x_scaled.to(tl.bfloat16), B_tile.to(tl.bfloat16), acc=acc)
        else:
            acc = tl.dot(x_scaled, B_tile.to(tl.float32), acc=acc, input_precision=DOT_PREC)

    st_ptrs = (
        states_ptr
        + pid_b * stride_st_b
        + pid_c * stride_st_c
        + pid_h * stride_st_h
        + offs_p[:, None] * stride_st_p
        + offs_n[None, :] * stride_st_n
    )
    tl.store(st_ptrs, acc, mask=mask_p[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["nchunks"])
def _state_passing_fwd_kernel(
    states_ptr,
    dA_cs_ptr,
    init_states_ptr,
    seq_idx_ptr,
    out_states_ptr,
    final_states_ptr,
    seq_len,
    nchunks,
    chunk_size,
    dim_pn,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_d,
    stride_dA_b,
    stride_dA_h,
    stride_dA_c,
    stride_dA_q,
    stride_init_b,
    stride_init_h,
    stride_init_d,
    stride_si_b,
    stride_si_l,
    stride_out_b,
    stride_out_c,
    stride_out_h,
    stride_out_d,
    stride_fin_b,
    stride_fin_h,
    stride_fin_d,
    HAS_INIT: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    STORE_FINAL: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_d = tl.program_id(2)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < dim_pn

    if HAS_INIT:
        state = tl.load(
            init_states_ptr + pid_b * stride_init_b + pid_h * stride_init_h + offs_d * stride_init_d,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)
    else:
        state = tl.zeros((BLOCK_D,), dtype=tl.float32)

    dA_base = pid_b * stride_dA_b + pid_h * stride_dA_h + (chunk_size - 1) * stride_dA_q
    st_base = pid_b * stride_st_b + pid_h * stride_st_h + offs_d * stride_st_d
    out_base = pid_b * stride_out_b + pid_h * stride_out_h + offs_d * stride_out_d
    si_base = pid_b * stride_si_b

    prev_end_seq = 0
    for c in range(0, nchunks):
        if HAS_SEQ_IDX:
            t_start = c * chunk_size
            t_end = tl.minimum((c + 1) * chunk_size - 1, seq_len - 1)
            seq_start = tl.load(seq_idx_ptr + si_base + t_start * stride_si_l)
            seq_end = tl.load(seq_idx_ptr + si_base + t_end * stride_si_l)
            if c > 0:
                state = tl.where(seq_start == prev_end_seq, state, 0.0)
            prev_end_seq = seq_end
            same_doc = seq_start == seq_end
        else:
            same_doc = True

        # Load dstate_c BEFORE storing entering state S_c (in-place safe!)
        dstate_c = tl.load(states_ptr + st_base + c * stride_st_c, mask=mask_d, other=0.0).to(tl.float32)
        tl.store(out_states_ptr + out_base + c * stride_out_c, state, mask=mask_d)
        dA_last = tl.load(dA_cs_ptr + dA_base + c * stride_dA_c).to(tl.float32)
        alpha = tl.where(same_doc, tl.exp(dA_last), 0.0)
        state = alpha * state + dstate_c

    if STORE_FINAL:
        tl.store(
            final_states_ptr + pid_b * stride_fin_b + pid_h * stride_fin_h + offs_d * stride_fin_d,
            state,
            mask=mask_d,
        )


@triton.jit(do_not_specialize=["nchunks"])
def _bmm_chunk_fwd_kernel(
    C_ptr,
    B_ptr,
    CB_ptr,
    seq_len,
    nchunks,
    chunk_size,
    ngroups,
    dstate,
    stride_C_b,
    stride_C_l,
    stride_C_g,
    stride_C_n,
    stride_B_b,
    stride_B_l,
    stride_B_g,
    stride_B_n,
    stride_CB_b,
    stride_CB_c,
    stride_CB_g,
    stride_CB_m,
    stride_CB_n,
    USE_BF16_TC: tl.constexpr,
    DOT_PREC: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_bcg = tl.program_id(0)
    pid_mn = tl.program_id(1)

    num_n = tl.cdiv(chunk_size, BN)
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n

    # Strictly causal: skip tiles completely above the diagonal
    if pid_n * BN >= (pid_m + 1) * BM:
        return

    pid_g = pid_bcg % ngroups
    pid_bc = pid_bcg // ngroups
    pid_c = pid_bc % nchunks
    pid_b = pid_bc // nchunks

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    t_m = pid_c * chunk_size + offs_m
    t_n = pid_c * chunk_size + offs_n
    mask_m = (offs_m < chunk_size) & (t_m < seq_len)
    mask_n = (offs_n < chunk_size) & (t_n < seq_len)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    C_base = pid_b * stride_C_b + pid_g * stride_C_g
    B_base = pid_b * stride_B_b + pid_g * stride_B_g

    for k_start in range(0, dstate, BK):
        offs_k = k_start + tl.arange(0, BK)
        mask_k = offs_k < dstate
        C_tile = tl.load(
            C_ptr + C_base + t_m[:, None] * stride_C_l + offs_k[None, :] * stride_C_n,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        B_tile = tl.load(
            B_ptr + B_base + t_n[None, :] * stride_B_l + offs_k[:, None] * stride_B_n,
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        if USE_BF16_TC:
            acc = tl.dot(C_tile.to(tl.bfloat16), B_tile.to(tl.bfloat16), acc=acc)
        else:
            acc = tl.dot(C_tile.to(tl.float32), B_tile.to(tl.float32), acc=acc, input_precision=DOT_PREC)

    cb_ptrs = (
        CB_ptr
        + pid_b * stride_CB_b
        + pid_c * stride_CB_c
        + pid_g * stride_CB_g
        + offs_m[:, None] * stride_CB_m
        + offs_n[None, :] * stride_CB_n
    )
    tl.store(cb_ptrs, acc, mask=(offs_m[:, None] < chunk_size) & (offs_n[None, :] < chunk_size))


@triton.jit(do_not_specialize=["nchunks"])
def _chunk_scan_fwd_kernel(
    CB_ptr,
    x_ptr,
    dt_ptr,
    dA_cs_ptr,
    C_ptr,
    states_ptr,
    D_ptr,
    seq_idx_ptr,
    out_ptr,
    seq_len,
    nchunks,
    chunk_size,
    nheads,
    headdim,
    dstate,
    nheads_per_group,
    stride_CB_b,
    stride_CB_c,
    stride_CB_g,
    stride_CB_m,
    stride_CB_n,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_C_b,
    stride_C_l,
    stride_C_g,
    stride_C_n,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    stride_si_b,
    stride_si_l,
    stride_o_b,
    stride_o_l,
    stride_o_h,
    stride_o_p,
    HAS_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_BF16_TC: tl.constexpr,
    DOT_PREC: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BS: tl.constexpr,
):
    pid_bch = tl.program_id(0)
    pid_mn = tl.program_id(1)

    num_n = tl.cdiv(headdim, BN)
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n

    pid_h = pid_bch % nheads
    pid_bc = pid_bch // nheads
    pid_c = pid_bc % nchunks
    pid_b = pid_bc // nchunks
    pid_g = pid_h // nheads_per_group

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_p = pid_n * BN + tl.arange(0, BN)
    t_m = pid_c * chunk_size + offs_m
    mask_m = (offs_m < chunk_size) & (t_m < seq_len)
    mask_p = offs_p < headdim

    dt_base = pid_b * stride_dt_b + pid_h * stride_dt_h + pid_c * stride_dt_c
    dA_m = tl.load(dA_cs_ptr + dt_base + offs_m * stride_dt_q, mask=mask_m, other=0.0)

    if HAS_SEQ_IDX:
        t_m_c = tl.minimum(t_m, seq_len - 1)
        seg_m = tl.load(seq_idx_ptr + pid_b * stride_si_b + t_m_c * stride_si_l, mask=mask_m, other=-1)
        seq_start = tl.load(seq_idx_ptr + pid_b * stride_si_b + (pid_c * chunk_size) * stride_si_l)
        off_mask = mask_m & (seg_m == seq_start)
    else:
        off_mask = mask_m

    # 1. Off-diagonal term: exp(dA_m) * (C @ S_c^T)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    C_base = pid_b * stride_C_b + pid_g * stride_C_g
    st_base = pid_b * stride_st_b + pid_c * stride_st_c + pid_h * stride_st_h

    for k_start in range(0, dstate, BK):
        offs_k = k_start + tl.arange(0, BK)
        mask_k = offs_k < dstate
        C_tile = tl.load(
            C_ptr + C_base + t_m[:, None] * stride_C_l + offs_k[None, :] * stride_C_n,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        S_tile = tl.load(
            states_ptr + st_base + offs_p[None, :] * stride_st_p + offs_k[:, None] * stride_st_n,
            mask=mask_k[:, None] & mask_p[None, :],
            other=0.0,
        )
        if USE_BF16_TC:
            acc = tl.dot(C_tile.to(tl.bfloat16), S_tile.to(tl.bfloat16), acc=acc)
        else:
            acc = tl.dot(C_tile.to(tl.float32), S_tile.to(tl.float32), acc=acc, input_precision=DOT_PREC)

    scale_off = tl.where(off_mask, tl.exp(dA_m.to(tl.float32)), 0.0)
    acc = acc * scale_off[:, None]

    # 2. Intra-chunk diagonal term (strictly lower-triangular s < m; s == m handled in fp32 below)
    CB_base = pid_b * stride_CB_b + pid_c * stride_CB_c + pid_g * stride_CB_g
    x_base = pid_b * stride_x_b + pid_h * stride_x_h
    s_limit = tl.minimum((pid_m + 1) * BM, chunk_size)

    for s_start in range(0, s_limit, BS):
        offs_s = s_start + tl.arange(0, BS)
        t_s = pid_c * chunk_size + offs_s
        mask_s = (offs_s < chunk_size) & (t_s < seq_len)

        cb = tl.load(
            CB_ptr + CB_base + offs_m[:, None] * stride_CB_m + offs_s[None, :] * stride_CB_n,
            mask=mask_m[:, None] & mask_s[None, :],
            other=0.0,
        ).to(tl.float32)
        dA_s = tl.load(dA_cs_ptr + dt_base + offs_s * stride_dt_q, mask=mask_s, other=0.0)
        dt_s = tl.load(dt_ptr + dt_base + offs_s * stride_dt_q, mask=mask_s, other=0.0)

        causal = (offs_m[:, None] > offs_s[None, :]) & mask_m[:, None] & mask_s[None, :]
        if HAS_SEQ_IDX:
            t_s_c = tl.minimum(t_s, seq_len - 1)
            seg_s = tl.load(seq_idx_ptr + pid_b * stride_si_b + t_s_c * stride_si_l, mask=mask_s, other=-2)
            causal = causal & (seg_m[:, None] == seg_s[None, :])

        decay = tl.exp(tl.minimum((dA_m[:, None] - dA_s[None, :]).to(tl.float32), 0.0))
        m_tile = tl.where(causal, cb * decay * dt_s[None, :], 0.0)

        x_tile = tl.load(
            x_ptr + x_base + t_s[:, None] * stride_x_l + offs_p[None, :] * stride_x_p,
            mask=mask_s[:, None] & mask_p[None, :],
            other=0.0,
        )
        if USE_BF16_TC:
            acc = tl.dot(m_tile.to(tl.bfloat16), x_tile.to(tl.bfloat16), acc=acc)
        else:
            acc = tl.dot(m_tile, x_tile.to(tl.float32), acc=acc, input_precision=DOT_PREC)

    # 3. Exact fp32 s == m diagonal term + residual D * x
    cb_diag = tl.load(
        CB_ptr + CB_base + offs_m * (stride_CB_m + stride_CB_n),
        mask=mask_m,
        other=0.0,
    ).to(tl.float32)
    dt_m = tl.load(dt_ptr + dt_base + offs_m * stride_dt_q, mask=mask_m, other=0.0)
    diag_scale = cb_diag * dt_m
    if HAS_D:
        diag_scale = diag_scale + tl.load(D_ptr + pid_h).to(tl.float32)
    x_cur = tl.load(
        x_ptr + x_base + t_m[:, None] * stride_x_l + offs_p[None, :] * stride_x_p,
        mask=mask_m[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)
    acc = acc + diag_scale[:, None] * x_cur

    out_ptrs = (
        out_ptr + pid_b * stride_o_b + t_m[:, None] * stride_o_l + pid_h * stride_o_h + offs_p[None, :] * stride_o_p
    )
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_p[None, :])


# ============================================================================================================
# Backward kernels
# ============================================================================================================


@triton.jit(do_not_specialize=["nchunks"])
def _chunk_scan_bwd_dstates_kernel(
    dout_ptr,
    C_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    dstates_ptr,
    seq_len,
    nchunks,
    chunk_size,
    nheads,
    headdim,
    dstate,
    nheads_per_group,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_C_b,
    stride_C_l,
    stride_C_g,
    stride_C_n,
    stride_dA_b,
    stride_dA_h,
    stride_dA_c,
    stride_dA_q,
    stride_si_b,
    stride_si_l,
    stride_ds_b,
    stride_ds_c,
    stride_ds_h,
    stride_ds_p,
    stride_ds_n,
    HAS_SEQ_IDX: tl.constexpr,
    USE_BF16_TC: tl.constexpr,
    DOT_PREC: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_bch = tl.program_id(0)
    pid_mn = tl.program_id(1)

    num_n = tl.cdiv(dstate, BN)
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n

    pid_h = pid_bch % nheads
    pid_bc = pid_bch // nheads
    pid_c = pid_bc % nchunks
    pid_b = pid_bc // nchunks
    pid_g = pid_h // nheads_per_group

    offs_p = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_p = offs_p < headdim
    mask_n = offs_n < dstate

    dA_base = pid_b * stride_dA_b + pid_h * stride_dA_h + pid_c * stride_dA_c
    if HAS_SEQ_IDX:
        seq_start = tl.load(seq_idx_ptr + pid_b * stride_si_b + (pid_c * chunk_size) * stride_si_l)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    do_base = pid_b * stride_do_b + pid_h * stride_do_h
    C_base = pid_b * stride_C_b + pid_g * stride_C_g

    for k_start in range(0, chunk_size, BK):
        offs_k = k_start + tl.arange(0, BK)
        t = pid_c * chunk_size + offs_k
        mask_k = (offs_k < chunk_size) & (t < seq_len)

        dA_k = tl.load(dA_cs_ptr + dA_base + offs_k * stride_dA_q, mask=mask_k, other=0.0).to(tl.float32)
        scale = tl.exp(dA_k)
        if HAS_SEQ_IDX:
            t_c = tl.minimum(t, seq_len - 1)
            seg_k = tl.load(seq_idx_ptr + pid_b * stride_si_b + t_c * stride_si_l, mask=mask_k, other=-1)
            scale = tl.where(mask_k & (seg_k == seq_start), scale, 0.0)
        else:
            scale = tl.where(mask_k, scale, 0.0)

        do_tile = tl.load(
            dout_ptr + do_base + t[None, :] * stride_do_l + offs_p[:, None] * stride_do_p,
            mask=mask_p[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        C_tile = tl.load(
            C_ptr + C_base + t[:, None] * stride_C_l + offs_n[None, :] * stride_C_n,
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        do_scaled = do_tile * scale[None, :]
        if USE_BF16_TC:
            acc = tl.dot(do_scaled.to(tl.bfloat16), C_tile.to(tl.bfloat16), acc=acc)
        else:
            acc = tl.dot(do_scaled, C_tile.to(tl.float32), acc=acc, input_precision=DOT_PREC)

    ds_ptrs = (
        dstates_ptr
        + pid_b * stride_ds_b
        + pid_c * stride_ds_c
        + pid_h * stride_ds_h
        + offs_p[:, None] * stride_ds_p
        + offs_n[None, :] * stride_ds_n
    )
    tl.store(ds_ptrs, acc, mask=mask_p[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["nchunks"])
def _state_passing_bwd_kernel(
    states_ptr,
    dstates_in_ptr,
    dA_cs_ptr,
    dfinal_ptr,
    seq_idx_ptr,
    ddstates_out_ptr,
    ddA_cs_pass_ptr,
    dinit_ptr,
    seq_len,
    nchunks,
    chunk_size,
    dim_pn,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_d,
    stride_dA_b,
    stride_dA_h,
    stride_dA_c,
    stride_dA_q,
    stride_df_b,
    stride_df_h,
    stride_df_d,
    stride_si_b,
    stride_si_l,
    stride_dp_b,
    stride_dp_h,
    stride_dp_c,
    stride_dp_g,
    stride_di_b,
    stride_di_h,
    stride_di_d,
    HAS_DFINAL: tl.constexpr,
    HAS_INIT: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_d = tl.program_id(2)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < dim_pn

    if HAS_DFINAL:
        dstate = tl.load(
            dfinal_ptr + pid_b * stride_df_b + pid_h * stride_df_h + offs_d * stride_df_d,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)
    else:
        dstate = tl.zeros((BLOCK_D,), dtype=tl.float32)

    dA_base = pid_b * stride_dA_b + pid_h * stride_dA_h + (chunk_size - 1) * stride_dA_q
    st_base = pid_b * stride_st_b + pid_h * stride_st_h + offs_d * stride_st_d
    dp_base = pid_b * stride_dp_b + pid_h * stride_dp_h + pid_d * stride_dp_g
    si_base = pid_b * stride_si_b

    for rev in range(0, nchunks):
        c = nchunks - 1 - rev
        if HAS_SEQ_IDX:
            t_start = c * chunk_size
            t_end = tl.minimum((c + 1) * chunk_size - 1, seq_len - 1)
            seq_start = tl.load(seq_idx_ptr + si_base + t_start * stride_si_l)
            seq_end = tl.load(seq_idx_ptr + si_base + t_end * stride_si_l)
            same_doc = seq_start == seq_end
        else:
            same_doc = True

        # Store gradient w.r.t. dstates_c (before adding dS_from_out!)
        dS_from_out = tl.load(dstates_in_ptr + st_base + c * stride_st_c, mask=mask_d, other=0.0).to(tl.float32)
        tl.store(ddstates_out_ptr + st_base + c * stride_st_c, dstate, mask=mask_d)

        S_c = tl.load(states_ptr + st_base + c * stride_st_c, mask=mask_d, other=0.0).to(tl.float32)
        dA_last = tl.load(dA_cs_ptr + dA_base + c * stride_dA_c).to(tl.float32)
        alpha = tl.where(same_doc, tl.exp(dA_last), 0.0)

        ddA_partial = tl.sum(tl.where(mask_d, dstate * (alpha * S_c), 0.0), axis=0)
        tl.store(ddA_cs_pass_ptr + dp_base + c * stride_dp_c, ddA_partial)

        dS_in = alpha * dstate + dS_from_out
        if c > 0:
            if HAS_SEQ_IDX:
                prev_end_seq = tl.load(seq_idx_ptr + si_base + (c * chunk_size - 1) * stride_si_l)
                dstate = tl.where(seq_start == prev_end_seq, dS_in, 0.0)
            else:
                dstate = dS_in
        else:
            dstate = dS_in

    if HAS_INIT:
        tl.store(
            dinit_ptr + pid_b * stride_di_b + pid_h * stride_di_h + offs_d * stride_di_d,
            dstate,
            mask=mask_d,
        )


@triton.jit(do_not_specialize=["nchunks"])
def _chunk_scan_bwd_dx_ddt_ddAcs_kernel(
    dout_ptr,
    x_ptr,
    B_ptr,
    CB_ptr,
    dt_ptr,
    dA_cs_ptr,
    ddstates_ptr,
    D_ptr,
    seq_idx_ptr,
    dx_ptr,
    ddt_direct_ptr,
    ddA_cs_ptr,
    ddA_last_partial_ptr,
    dD_partial_ptr,
    seq_len,
    nchunks,
    chunk_size,
    nheads,
    headdim,
    dstate,
    nheads_per_group,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_B_b,
    stride_B_l,
    stride_B_g,
    stride_B_n,
    stride_CB_b,
    stride_CB_c,
    stride_CB_g,
    stride_CB_m,
    stride_CB_n,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_ds_b,
    stride_ds_c,
    stride_ds_h,
    stride_ds_p,
    stride_ds_n,
    stride_si_b,
    stride_si_l,
    stride_dx_b,
    stride_dx_l,
    stride_dx_h,
    stride_dx_p,
    stride_dl_b,
    stride_dl_h,
    stride_dl_c,
    stride_dD_b,
    stride_dD_c,
    stride_dD_h,
    HAS_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_BF16_TC: tl.constexpr,
    DOT_PREC: tl.constexpr,
    BS: tl.constexpr,
    BL: tl.constexpr,
    BK: tl.constexpr,
    P_PAD: tl.constexpr,
):
    """One program per (b, c, h, s-tile); P fits inside P_PAD so ddt_direct, ddA_cs, and dD need zero cross-P atomics."""
    pid_bch = tl.program_id(0)
    pid_s = tl.program_id(1)

    pid_h = pid_bch % nheads
    pid_bc = pid_bch // nheads
    pid_c = pid_bc % nchunks
    pid_b = pid_bc // nchunks
    pid_g = pid_h // nheads_per_group

    offs_s = pid_s * BS + tl.arange(0, BS)
    offs_p = tl.arange(0, P_PAD)
    t_s = pid_c * chunk_size + offs_s
    mask_s = (offs_s < chunk_size) & (t_s < seq_len)
    mask_p = offs_p < headdim

    dt_base = pid_b * stride_dt_b + pid_h * stride_dt_h + pid_c * stride_dt_c
    dA_s = tl.load(dA_cs_ptr + dt_base + offs_s * stride_dt_q, mask=mask_s, other=0.0)
    dt_s = tl.load(dt_ptr + dt_base + offs_s * stride_dt_q, mask=mask_s, other=0.0)
    dA_last = tl.load(dA_cs_ptr + dt_base + (chunk_size - 1) * stride_dt_q)

    if HAS_SEQ_IDX:
        t_s_c = tl.minimum(t_s, seq_len - 1)
        seg_s = tl.load(seq_idx_ptr + pid_b * stride_si_b + t_s_c * stride_si_l, mask=mask_s, other=-1)
        t_end = tl.minimum((pid_c + 1) * chunk_size - 1, seq_len - 1)
        seq_end = tl.load(seq_idx_ptr + pid_b * stride_si_b + t_end * stride_si_l)
        end_mask = mask_s & (seg_s == seq_end)
    else:
        end_mask = mask_s

    # 1. du_state[s, p] = exp(dA_last - dA_s) * 1[seg_s == seq_end] * (B[s] @ ddstates^T)
    du_state = tl.zeros((BS, P_PAD), dtype=tl.float32)
    B_base = pid_b * stride_B_b + pid_g * stride_B_g
    ds_base = pid_b * stride_ds_b + pid_c * stride_ds_c + pid_h * stride_ds_h

    for k_start in range(0, dstate, BK):
        offs_k = k_start + tl.arange(0, BK)
        mask_k = offs_k < dstate
        B_tile = tl.load(
            B_ptr + B_base + t_s[:, None] * stride_B_l + offs_k[None, :] * stride_B_n,
            mask=mask_s[:, None] & mask_k[None, :],
            other=0.0,
        )
        dd_tile = tl.load(
            ddstates_ptr + ds_base + offs_p[None, :] * stride_ds_p + offs_k[:, None] * stride_ds_n,
            mask=mask_k[:, None] & mask_p[None, :],
            other=0.0,
        )
        if USE_BF16_TC:
            du_state = tl.dot(B_tile.to(tl.bfloat16), dd_tile.to(tl.bfloat16), acc=du_state)
        else:
            du_state = tl.dot(B_tile.to(tl.float32), dd_tile.to(tl.float32), acc=du_state, input_precision=DOT_PREC)

    scale_st = tl.where(end_mask, tl.exp(tl.minimum((dA_last - dA_s).to(tl.float32), 0.0)), 0.0)
    du_state = du_state * scale_st[:, None]

    # 2. du_diag[s, p] = sum_{l > s} (CB[l, s] * exp(dA_l - dA_s) * mask[l, s]) * dout[l, p]
    du_diag = tl.zeros((BS, P_PAD), dtype=tl.float32)
    CB_base = pid_b * stride_CB_b + pid_c * stride_CB_c + pid_g * stride_CB_g
    do_base = pid_b * stride_do_b + pid_h * stride_do_h

    for l_start in range(pid_s * BS, chunk_size, BL):
        offs_l = l_start + tl.arange(0, BL)
        t_l = pid_c * chunk_size + offs_l
        mask_l = (offs_l < chunk_size) & (t_l < seq_len)

        # Load CB[l, s] transposed -> [BS, BL]
        cb_t = tl.load(
            CB_ptr + CB_base + offs_l[None, :] * stride_CB_m + offs_s[:, None] * stride_CB_n,
            mask=mask_s[:, None] & mask_l[None, :],
            other=0.0,
        ).to(tl.float32)
        dA_l = tl.load(dA_cs_ptr + dt_base + offs_l * stride_dt_q, mask=mask_l, other=0.0)

        causal = (offs_l[None, :] > offs_s[:, None]) & mask_s[:, None] & mask_l[None, :]
        if HAS_SEQ_IDX:
            t_l_c = tl.minimum(t_l, seq_len - 1)
            seg_l = tl.load(seq_idx_ptr + pid_b * stride_si_b + t_l_c * stride_si_l, mask=mask_l, other=-2)
            causal = causal & (seg_l[None, :] == seg_s[:, None])

        decay = tl.exp(tl.minimum((dA_l[None, :] - dA_s[:, None]).to(tl.float32), 0.0))
        m_t = tl.where(causal, cb_t * decay, 0.0)

        do_tile = tl.load(
            dout_ptr + do_base + t_l[:, None] * stride_do_l + offs_p[None, :] * stride_do_p,
            mask=mask_l[:, None] & mask_p[None, :],
            other=0.0,
        )
        if USE_BF16_TC:
            du_diag = tl.dot(m_t.to(tl.bfloat16), do_tile.to(tl.bfloat16), acc=du_diag)
        else:
            du_diag = tl.dot(m_t, do_tile.to(tl.float32), acc=du_diag, input_precision=DOT_PREC)

    # Load x[s, p], dout[s, p], and exact fp32 CB[s, s] diagonal (no out_ptr read needed!)
    cb_diag = tl.load(
        CB_ptr + CB_base + offs_s * (stride_CB_m + stride_CB_n),
        mask=mask_s,
        other=0.0,
    ).to(tl.float32)
    x_cur = tl.load(
        x_ptr + pid_b * stride_x_b + t_s[:, None] * stride_x_l + pid_h * stride_x_h + offs_p[None, :] * stride_x_p,
        mask=mask_s[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)
    do_cur = tl.load(
        dout_ptr + do_base + t_s[:, None] * stride_do_l + offs_p[None, :] * stride_do_p,
        mask=mask_s[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)

    du_total = du_diag + du_state + cb_diag[:, None] * do_cur
    dx = du_total * dt_s[:, None]
    if HAS_D:
        D_val = tl.load(D_ptr + pid_h).to(tl.float32)
        dx = dx + D_val * do_cur
        dD_tile = tl.sum(tl.where(mask_s[:, None] & mask_p[None, :], x_cur * do_cur, 0.0))
        tl.store(
            dD_partial_ptr + pid_b * stride_dD_b + pid_c * stride_dD_c + pid_h * stride_dD_h + pid_s,
            dD_tile,
        )

    dx_ptrs = (
        dx_ptr + pid_b * stride_dx_b + t_s[:, None] * stride_dx_l + pid_h * stride_dx_h + offs_p[None, :] * stride_dx_p
    )
    tl.store(dx_ptrs, dx, mask=mask_s[:, None] & mask_p[None, :])

    # ddt_direct[s] = sum_p x[s, p] * du_total[s, p]
    ddt_dir = tl.sum(tl.where(mask_p[None, :], x_cur * du_total, 0.0), axis=1)
    ddt_dir = tl.where(mask_s, ddt_dir, 0.0)
    tl.store(ddt_direct_ptr + dt_base + offs_s * stride_dt_q, ddt_dir, mask=offs_s < chunk_size)

    # Seed ddA_cs[s] with exact dstates -dA_cs[s] derivative (strictly s < Q-1); B4 and B5a add diag and off terms
    not_last = offs_s < (chunk_size - 1)
    ddA_st = dt_s * tl.sum(tl.where(mask_p[None, :], x_cur * du_state, 0.0), axis=1)
    ddA_st_masked = tl.where(mask_s & not_last, ddA_st, 0.0)
    tl.store(ddA_cs_ptr + dt_base + offs_s * stride_dt_q, -ddA_st_masked, mask=offs_s < chunk_size)

    # +dA_cs[Q-1] contribution from dstates for strictly s < Q-1 (stored per s-tile, zero atomics!)
    ddA_last_add = tl.sum(ddA_st_masked, axis=0)
    tl.store(
        ddA_last_partial_ptr + pid_b * stride_dl_b + pid_h * stride_dl_h + pid_c * stride_dl_c + pid_s,
        ddA_last_add,
    )


@triton.jit(do_not_specialize=["nchunks"])
def _chunk_scan_bwd_dCB_kernel(
    dout_ptr,
    x_ptr,
    CB_ptr,
    dt_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    dCB_ptr,
    ddA_row_ptr,
    ddA_col_ptr,
    seq_len,
    nchunks,
    chunk_size,
    ngroups,
    headdim,
    nheads_per_group,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_CB_b,
    stride_CB_c,
    stride_CB_g,
    stride_CB_m,
    stride_CB_n,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_si_b,
    stride_si_l,
    stride_dCB_b,
    stride_dCB_c,
    stride_dCB_g,
    stride_dCB_m,
    stride_dCB_n,
    stride_slot,
    HAS_SEQ_IDX: tl.constexpr,
    USE_BF16_TC: tl.constexpr,
    DOT_PREC: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BP: tl.constexpr,
):
    pid_bcg = tl.program_id(0)
    pid_mn = tl.program_id(1)

    num_n = tl.cdiv(chunk_size, BN)
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n

    pid_g = pid_bcg % ngroups
    pid_bc = pid_bcg // ngroups
    pid_c = pid_bc % nchunks
    pid_b = pid_bc // nchunks

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    h_start = pid_g * nheads_per_group

    # Strictly causal: skip upper-triangular dCB math while zeroing owned ddA_cs partial slots (no atomics/memset).
    if pid_n * BN >= (pid_m + 1) * BM:
        z_m = tl.zeros((BM,), dtype=tl.float32)
        z_n = tl.zeros((BN,), dtype=tl.float32)
        for h_off in range(0, nheads_per_group):
            h = h_start + h_off
            dt_base = pid_b * stride_dt_b + h * stride_dt_h + pid_c * stride_dt_c
            tl.store(
                ddA_row_ptr + pid_n * stride_slot + dt_base + offs_m * stride_dt_q,
                z_m,
                mask=offs_m < chunk_size,
            )
            tl.store(
                ddA_col_ptr + pid_m * stride_slot + dt_base + offs_n * stride_dt_q,
                z_n,
                mask=offs_n < chunk_size,
            )
        return

    t_m = pid_c * chunk_size + offs_m
    t_n = pid_c * chunk_size + offs_n
    mask_m = (offs_m < chunk_size) & (t_m < seq_len)
    mask_n = (offs_n < chunk_size) & (t_n < seq_len)

    causal = (offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]
    if HAS_SEQ_IDX:
        t_m_c = tl.minimum(t_m, seq_len - 1)
        t_n_c = tl.minimum(t_n, seq_len - 1)
        seg_m = tl.load(seq_idx_ptr + pid_b * stride_si_b + t_m_c * stride_si_l, mask=mask_m, other=-1)
        seg_n = tl.load(seq_idx_ptr + pid_b * stride_si_b + t_n_c * stride_si_l, mask=mask_n, other=-2)
        causal = causal & (seg_m[:, None] == seg_n[None, :])
    strict_causal = causal & (offs_m[:, None] > offs_n[None, :])

    cb_tile = tl.load(
        CB_ptr
        + pid_b * stride_CB_b
        + pid_c * stride_CB_c
        + pid_g * stride_CB_g
        + offs_m[:, None] * stride_CB_m
        + offs_n[None, :] * stride_CB_n,
        mask=mask_m[:, None] & mask_n[None, :],
        other=0.0,
    ).to(tl.float32)

    acc_cb = tl.zeros((BM, BN), dtype=tl.float32)

    for h_off in range(0, nheads_per_group):
        h = h_start + h_off
        dt_base = pid_b * stride_dt_b + h * stride_dt_h + pid_c * stride_dt_c
        dA_m = tl.load(dA_cs_ptr + dt_base + offs_m * stride_dt_q, mask=mask_m, other=0.0)
        dA_n = tl.load(dA_cs_ptr + dt_base + offs_n * stride_dt_q, mask=mask_n, other=0.0)
        dt_n = tl.load(dt_ptr + dt_base + offs_n * stride_dt_q, mask=mask_n, other=0.0)
        scale = tl.where(
            causal, tl.exp(tl.minimum((dA_m[:, None] - dA_n[None, :]).to(tl.float32), 0.0)) * dt_n[None, :], 0.0
        )

        dot_h = tl.zeros((BM, BN), dtype=tl.float32)
        do_base = pid_b * stride_do_b + h * stride_do_h
        x_base = pid_b * stride_x_b + h * stride_x_h
        for p_start in range(0, headdim, BP):
            offs_p = p_start + tl.arange(0, BP)
            mask_p = offs_p < headdim
            do_tile = tl.load(
                dout_ptr + do_base + t_m[:, None] * stride_do_l + offs_p[None, :] * stride_do_p,
                mask=mask_m[:, None] & mask_p[None, :],
                other=0.0,
            )
            x_tile = tl.load(
                x_ptr + x_base + t_n[None, :] * stride_x_l + offs_p[:, None] * stride_x_p,
                mask=mask_p[:, None] & mask_n[None, :],
                other=0.0,
            )
            if USE_BF16_TC:
                dot_h = tl.dot(do_tile.to(tl.bfloat16), x_tile.to(tl.bfloat16), acc=dot_h)
            else:
                dot_h = tl.dot(do_tile.to(tl.float32), x_tile.to(tl.float32), acc=dot_h, input_precision=DOT_PREC)
        dcb_h = dot_h * scale
        acc_cb = acc_cb + dcb_h

        # Zero-cancellation, atomic-free Y_diag derivative w.r.t. dA_cs: deterministic partial slots per tile.
        w_strict = tl.where(strict_causal, dcb_h * cb_tile, 0.0)
        tl.store(
            ddA_row_ptr + pid_n * stride_slot + dt_base + offs_m * stride_dt_q,
            tl.sum(w_strict, axis=1),
            mask=offs_m < chunk_size,
        )
        tl.store(
            ddA_col_ptr + pid_m * stride_slot + dt_base + offs_n * stride_dt_q,
            -tl.sum(w_strict, axis=0),
            mask=offs_n < chunk_size,
        )

    dcb_ptrs = (
        dCB_ptr
        + pid_b * stride_dCB_b
        + pid_c * stride_dCB_c
        + pid_g * stride_dCB_g
        + offs_m[:, None] * stride_dCB_m
        + offs_n[None, :] * stride_dCB_n
    )
    tl.store(dcb_ptrs, acc_cb, mask=(offs_m[:, None] < chunk_size) & (offs_n[None, :] < chunk_size))


@triton.jit(do_not_specialize=["nchunks"])
def _chunk_scan_bwd_dC_kernel(
    dCB_ptr,
    B_ptr,
    C_ptr,
    dout_ptr,
    states_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    dC_ptr,
    ddA_off_ptr,
    seq_len,
    nchunks,
    chunk_size,
    ngroups,
    headdim,
    dstate,
    nheads_per_group,
    stride_dCB_b,
    stride_dCB_c,
    stride_dCB_g,
    stride_dCB_m,
    stride_dCB_n,
    stride_B_b,
    stride_B_l,
    stride_B_g,
    stride_B_n,
    stride_C_b,
    stride_C_l,
    stride_C_g,
    stride_C_n,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    stride_dA_b,
    stride_dA_h,
    stride_dA_c,
    stride_dA_q,
    stride_si_b,
    stride_si_l,
    stride_dC_b,
    stride_dC_l,
    stride_dC_g,
    stride_dC_n,
    stride_slot,
    HAS_SEQ_IDX: tl.constexpr,
    USE_BF16_TC: tl.constexpr,
    DOT_PREC: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BS: tl.constexpr,
    BP: tl.constexpr,
):
    pid_bcg = tl.program_id(0)
    pid_mn = tl.program_id(1)

    num_n = tl.cdiv(dstate, BN)
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n

    pid_g = pid_bcg % ngroups
    pid_bc = pid_bcg // ngroups
    pid_c = pid_bc % nchunks
    pid_b = pid_bc // nchunks

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    t_m = pid_c * chunk_size + offs_m
    mask_m = (offs_m < chunk_size) & (t_m < seq_len)
    mask_n = offs_n < dstate

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    # 1. From CB = C @ B^T: sum_{s <= m} dCB[m, s] * B[s, n]
    dCB_base = pid_b * stride_dCB_b + pid_c * stride_dCB_c + pid_g * stride_dCB_g
    B_base = pid_b * stride_B_b + pid_g * stride_B_g
    s_limit = tl.minimum((pid_m + 1) * BM, chunk_size)

    for s_start in range(0, s_limit, BS):
        offs_s = s_start + tl.arange(0, BS)
        t_s = pid_c * chunk_size + offs_s
        mask_s = (offs_s < chunk_size) & (t_s < seq_len)
        dcb_tile = tl.load(
            dCB_ptr + dCB_base + offs_m[:, None] * stride_dCB_m + offs_s[None, :] * stride_dCB_n,
            mask=mask_m[:, None] & mask_s[None, :],
            other=0.0,
        ).to(tl.float32)
        dcb_tile = tl.where(offs_m[:, None] >= offs_s[None, :], dcb_tile, 0.0)
        B_tile = tl.load(
            B_ptr + B_base + t_s[:, None] * stride_B_l + offs_n[None, :] * stride_B_n,
            mask=mask_s[:, None] & mask_n[None, :],
            other=0.0,
        )
        if USE_BF16_TC:
            acc = tl.dot(dcb_tile.to(tl.bfloat16), B_tile.to(tl.bfloat16), acc=acc)
        else:
            acc = tl.dot(dcb_tile, B_tile.to(tl.float32), acc=acc, input_precision=DOT_PREC)

    # 2. From Y_off: sum_{h in g} exp(dA_m) * 1[seg_m == seq_start] * (dout[m, h] @ S_c[h]),
    #    plus exact ddA_off = sum_n C[m, g, n] * dC_off_h[m, n] (zero extra dot products!)
    if HAS_SEQ_IDX:
        t_m_c = tl.minimum(t_m, seq_len - 1)
        seg_m = tl.load(seq_idx_ptr + pid_b * stride_si_b + t_m_c * stride_si_l, mask=mask_m, other=-1)
        seq_start = tl.load(seq_idx_ptr + pid_b * stride_si_b + (pid_c * chunk_size) * stride_si_l)
        off_mask = mask_m & (seg_m == seq_start)
    else:
        off_mask = mask_m

    C_cur = tl.load(
        C_ptr + pid_b * stride_C_b + t_m[:, None] * stride_C_l + pid_g * stride_C_g + offs_n[None, :] * stride_C_n,
        mask=mask_m[:, None] & mask_n[None, :],
        other=0.0,
    ).to(tl.float32)

    h_start = pid_g * nheads_per_group
    for h_off in range(0, nheads_per_group):
        h = h_start + h_off
        dA_base = pid_b * stride_dA_b + h * stride_dA_h + pid_c * stride_dA_c
        dA_m = tl.load(dA_cs_ptr + dA_base + offs_m * stride_dA_q, mask=mask_m, other=0.0).to(tl.float32)
        scale_off = tl.where(off_mask, tl.exp(dA_m), 0.0)
        do_base = pid_b * stride_do_b + h * stride_do_h
        st_base = pid_b * stride_st_b + pid_c * stride_st_c + h * stride_st_h
        dC_off_h = tl.zeros((BM, BN), dtype=tl.float32)
        for p_start in range(0, headdim, BP):
            offs_p = p_start + tl.arange(0, BP)
            mask_p = offs_p < headdim
            do_tile = (
                tl.load(
                    dout_ptr + do_base + t_m[:, None] * stride_do_l + offs_p[None, :] * stride_do_p,
                    mask=mask_m[:, None] & mask_p[None, :],
                    other=0.0,
                ).to(tl.float32)
                * scale_off[:, None]
            )
            S_tile = tl.load(
                states_ptr + st_base + offs_p[:, None] * stride_st_p + offs_n[None, :] * stride_st_n,
                mask=mask_p[:, None] & mask_n[None, :],
                other=0.0,
            )
            if USE_BF16_TC:
                dC_off_h = tl.dot(do_tile.to(tl.bfloat16), S_tile.to(tl.bfloat16), acc=dC_off_h)
            else:
                dC_off_h = tl.dot(do_tile, S_tile.to(tl.float32), acc=dC_off_h, input_precision=DOT_PREC)
        acc = acc + dC_off_h
        ddA_off = tl.sum(tl.where(mask_m[:, None] & mask_n[None, :], C_cur * dC_off_h, 0.0), axis=1)
        tl.store(
            ddA_off_ptr + pid_n * stride_slot + dA_base + offs_m * stride_dA_q,
            ddA_off,
            mask=offs_m < chunk_size,
        )

    dC_ptrs = (
        dC_ptr + pid_b * stride_dC_b + t_m[:, None] * stride_dC_l + pid_g * stride_dC_g + offs_n[None, :] * stride_dC_n
    )
    tl.store(dC_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["nchunks"])
def _chunk_scan_bwd_dB_kernel(
    dCB_ptr,
    C_ptr,
    x_ptr,
    ddstates_ptr,
    dt_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    dB_ptr,
    seq_len,
    nchunks,
    chunk_size,
    ngroups,
    headdim,
    dstate,
    nheads_per_group,
    stride_dCB_b,
    stride_dCB_c,
    stride_dCB_g,
    stride_dCB_m,
    stride_dCB_n,
    stride_C_b,
    stride_C_l,
    stride_C_g,
    stride_C_n,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_ds_b,
    stride_ds_c,
    stride_ds_h,
    stride_ds_p,
    stride_ds_n,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_si_b,
    stride_si_l,
    stride_dB_b,
    stride_dB_l,
    stride_dB_g,
    stride_dB_n,
    HAS_SEQ_IDX: tl.constexpr,
    USE_BF16_TC: tl.constexpr,
    DOT_PREC: tl.constexpr,
    BS: tl.constexpr,
    BN: tl.constexpr,
    BL: tl.constexpr,
    BP: tl.constexpr,
):
    pid_bcg = tl.program_id(0)
    pid_mn = tl.program_id(1)

    num_n = tl.cdiv(dstate, BN)
    pid_s = pid_mn // num_n
    pid_n = pid_mn % num_n

    pid_g = pid_bcg % ngroups
    pid_bc = pid_bcg // ngroups
    pid_c = pid_bc % nchunks
    pid_b = pid_bc // nchunks

    offs_s = pid_s * BS + tl.arange(0, BS)
    offs_n = pid_n * BN + tl.arange(0, BN)
    t_s = pid_c * chunk_size + offs_s
    mask_s = (offs_s < chunk_size) & (t_s < seq_len)
    mask_n = offs_n < dstate

    acc = tl.zeros((BS, BN), dtype=tl.float32)

    # 1. From CB = C @ B^T: sum_{l >= s} dCB[l, s] * C[l, n]
    dCB_base = pid_b * stride_dCB_b + pid_c * stride_dCB_c + pid_g * stride_dCB_g
    C_base = pid_b * stride_C_b + pid_g * stride_C_g

    for l_start in range(pid_s * BS, chunk_size, BL):
        offs_l = l_start + tl.arange(0, BL)
        t_l = pid_c * chunk_size + offs_l
        mask_l = (offs_l < chunk_size) & (t_l < seq_len)
        dcb_t = tl.load(
            dCB_ptr + dCB_base + offs_l[None, :] * stride_dCB_m + offs_s[:, None] * stride_dCB_n,
            mask=mask_s[:, None] & mask_l[None, :],
            other=0.0,
        ).to(tl.float32)
        dcb_t = tl.where(offs_l[None, :] >= offs_s[:, None], dcb_t, 0.0)
        C_tile = tl.load(
            C_ptr + C_base + t_l[:, None] * stride_C_l + offs_n[None, :] * stride_C_n,
            mask=mask_l[:, None] & mask_n[None, :],
            other=0.0,
        )
        if USE_BF16_TC:
            acc = tl.dot(dcb_t.to(tl.bfloat16), C_tile.to(tl.bfloat16), acc=acc)
        else:
            acc = tl.dot(dcb_t, C_tile.to(tl.float32), acc=acc, input_precision=DOT_PREC)

    # 2. From dstates: sum_{h in g} exp(dA_last - dA_s) * dt_s * 1[seg_s == seq_end] * (x[s, h] @ ddstates[h])
    if HAS_SEQ_IDX:
        t_s_c = tl.minimum(t_s, seq_len - 1)
        seg_s = tl.load(seq_idx_ptr + pid_b * stride_si_b + t_s_c * stride_si_l, mask=mask_s, other=-1)
        t_end = tl.minimum((pid_c + 1) * chunk_size - 1, seq_len - 1)
        seq_end = tl.load(seq_idx_ptr + pid_b * stride_si_b + t_end * stride_si_l)
        end_mask = mask_s & (seg_s == seq_end)
    else:
        end_mask = mask_s

    h_start = pid_g * nheads_per_group
    for h_off in range(0, nheads_per_group):
        h = h_start + h_off
        dt_base = pid_b * stride_dt_b + h * stride_dt_h + pid_c * stride_dt_c
        dA_s = tl.load(dA_cs_ptr + dt_base + offs_s * stride_dt_q, mask=mask_s, other=0.0)
        dt_s = tl.load(dt_ptr + dt_base + offs_s * stride_dt_q, mask=mask_s, other=0.0)
        dA_last = tl.load(dA_cs_ptr + dt_base + (chunk_size - 1) * stride_dt_q)
        scale_st = tl.where(end_mask, tl.exp(tl.minimum((dA_last - dA_s).to(tl.float32), 0.0)) * dt_s, 0.0)

        x_base = pid_b * stride_x_b + h * stride_x_h
        ds_base = pid_b * stride_ds_b + pid_c * stride_ds_c + h * stride_ds_h
        for p_start in range(0, headdim, BP):
            offs_p = p_start + tl.arange(0, BP)
            mask_p = offs_p < headdim
            x_tile = (
                tl.load(
                    x_ptr + x_base + t_s[:, None] * stride_x_l + offs_p[None, :] * stride_x_p,
                    mask=mask_s[:, None] & mask_p[None, :],
                    other=0.0,
                ).to(tl.float32)
                * scale_st[:, None]
            )
            dd_tile = tl.load(
                ddstates_ptr + ds_base + offs_p[:, None] * stride_ds_p + offs_n[None, :] * stride_ds_n,
                mask=mask_p[:, None] & mask_n[None, :],
                other=0.0,
            )
            if USE_BF16_TC:
                acc = tl.dot(x_tile.to(tl.bfloat16), dd_tile.to(tl.bfloat16), acc=acc)
            else:
                acc = tl.dot(x_tile, dd_tile.to(tl.float32), acc=acc, input_precision=DOT_PREC)

    dB_ptrs = (
        dB_ptr + pid_b * stride_dB_b + t_s[:, None] * stride_dB_l + pid_g * stride_dB_g + offs_n[None, :] * stride_dB_n
    )
    tl.store(dB_ptrs, acc, mask=mask_s[:, None] & mask_n[None, :])


@triton.jit
def _chunk_cumsum_bwd_kernel(
    ddA_cs_ptr,
    ddA_last_extra_ptr,
    ddt_direct_ptr,
    dt_out_ptr,
    dt_in_ptr,
    A_ptr,
    dt_bias_ptr,
    seq_idx_ptr,
    ddt_in_ptr,
    dA_partial_ptr,
    ddt_bias_partial_ptr,
    seq_len,
    chunk_size,
    dt_min,
    dt_max,
    stride_do_b,
    stride_do_h,
    stride_do_c,
    stride_do_q,
    stride_de_b,
    stride_de_h,
    stride_de_c,
    stride_dt_b,
    stride_dt_l,
    stride_dt_h,
    stride_si_b,
    stride_si_l,
    stride_ddt_b,
    stride_ddt_l,
    stride_ddt_h,
    stride_dp_b,
    stride_dp_c,
    stride_dp_h,
    HAS_DT_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_BF16_DT: tl.constexpr,
    Q_PAD: tl.constexpr,
    FP32_DACS: tl.constexpr = False,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)

    offs_q = tl.arange(0, Q_PAD)
    t = pid_c * chunk_size + offs_q
    in_chunk = offs_q < chunk_size
    in_seq = in_chunk & (t < seq_len)

    do_off = pid_b * stride_do_b + pid_h * stride_do_h + pid_c * stride_do_c + offs_q * stride_do_q
    ddA_cs = tl.load(ddA_cs_ptr + do_off, mask=in_chunk, other=0.0)
    ddA_extra = tl.load(ddA_last_extra_ptr + pid_b * stride_de_b + pid_h * stride_de_h + pid_c * stride_de_c)
    ddA_cs = tl.where(offs_q == (chunk_size - 1), ddA_cs + ddA_extra, ddA_cs)
    ddt_dir = tl.load(ddt_direct_ptr + do_off, mask=in_chunk, other=0.0)
    dt_out = tl.load(dt_out_ptr + do_off, mask=in_chunk, other=0.0)

    if HAS_SEQ_IDX:
        t_c = tl.minimum(t, seq_len - 1)
        seg = tl.load(seq_idx_ptr + pid_b * stride_si_b + t_c * stride_si_l, mask=in_chunk, other=-1)
        ddA, _ = tl.associative_scan((ddA_cs, seg), axis=0, combine_fn=_seg_cumsum_combine, reverse=True)
    else:
        ddA = tl.cumsum(ddA_cs, axis=0, reverse=True)

    ddA = tl.where(in_seq, ddA, 0.0)
    dA_sum = tl.sum(ddA * dt_out, axis=0)
    tl.store(dA_partial_ptr + pid_b * stride_dp_b + pid_c * stride_dp_c + pid_h * stride_dp_h, dA_sum)

    A_val = tl.load(A_ptr + pid_h).to(tl.float32)
    ddt_o = ddt_dir + A_val * ddA

    dt_raw = tl.load(dt_in_ptr + pid_b * stride_dt_b + t * stride_dt_l + pid_h * stride_dt_h, mask=in_seq, other=0.0)
    if HAS_DT_BIAS:
        bias = tl.load(dt_bias_ptr + pid_h)
        if IS_BF16_DT:
            raw_f = (dt_raw.to(tl.bfloat16) + bias.to(tl.bfloat16)).to(tl.float32)
        else:
            raw_f = dt_raw.to(tl.float32) + bias.to(tl.float32)
    else:
        raw_f = dt_raw.to(tl.float32)

    if DT_SOFTPLUS:
        sp = tl.where(raw_f > 20.0, raw_f, tl.log(1.0 + tl.exp(tl.minimum(raw_f, 20.0))))
        d_sp = tl.sigmoid(raw_f)
    else:
        sp = raw_f
        d_sp = 1.0

    in_range = (sp >= dt_min) & (sp <= dt_max)
    ddt_raw = tl.where(in_seq & in_range, ddt_o * d_sp, 0.0)

    tl.store(ddt_in_ptr + pid_b * stride_ddt_b + t * stride_ddt_l + pid_h * stride_ddt_h, ddt_raw, mask=in_seq)
    if HAS_DT_BIAS:
        tl.store(
            ddt_bias_partial_ptr + pid_b * stride_dp_b + pid_c * stride_dp_c + pid_h * stride_dp_h,
            tl.sum(ddt_raw, axis=0),
        )


def _mamba2_ssd_fwd(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    return_final_states: bool,
    use_bf16_tc: bool,
    dot_prec: str,
):
    batch, seq_len, nheads, headdim = x.shape
    ngroups, dstate = B.shape[2], B.shape[3]
    nheads_per_group = nheads // ngroups
    nchunks = math.ceil(seq_len / chunk_size)
    device = x.device

    use_fp32_dacs = env_flag("HALO_MAMBA_FP32_DACS", True)
    state_dtype = torch.bfloat16 if use_bf16_tc else torch.float32
    cb_dtype = torch.bfloat16 if use_bf16_tc else torch.float32
    dacs_dtype = torch.float32 if use_fp32_dacs else torch.float64
    if batch == 0 or seq_len == 0:
        out = torch.empty((batch, seq_len, nheads, headdim), device=device, dtype=torch.float32)
        final_states = (
            (
                initial_states.float().clone()
                if initial_states is not None
                else torch.zeros((batch, nheads, headdim, dstate), device=device, dtype=torch.float32)
            )
            if return_final_states
            else None
        )
        dt_out = torch.empty((batch, nheads, 0, chunk_size), device=device, dtype=torch.float32)
        dA_cs = torch.empty((batch, nheads, 0, chunk_size), device=device, dtype=dacs_dtype)
        states = torch.empty((batch, nheads, 0, headdim, dstate), device=device, dtype=state_dtype)
        CB = torch.empty((batch, 0, ngroups, chunk_size, chunk_size), device=device, dtype=cb_dtype)
        return out, final_states, dt_out, dA_cs, states, CB

    dt_out = torch.empty((batch, nheads, nchunks, chunk_size), device=device, dtype=torch.float32)
    dA_cs = torch.empty((batch, nheads, nchunks, chunk_size), device=device, dtype=dacs_dtype)

    has_seq_idx = seq_idx is not None
    si = seq_idx if has_seq_idx else dt  # dummy non-None pointer when HAS_SEQ_IDX=False
    si_sb, si_sl = (seq_idx.stride(0), seq_idx.stride(1)) if has_seq_idx else (0, 0)

    Q_PAD = triton.next_power_of_2(chunk_size)
    _chunk_cumsum_fwd_kernel[(batch, nchunks, nheads)](
        dt,
        A,
        dt_bias if dt_bias is not None else A,
        si,
        dt_out,
        dA_cs,
        seq_len,
        chunk_size,
        float(dt_limit[0]),
        float(dt_limit[1]),
        dt.stride(0),
        dt.stride(1),
        dt.stride(2),
        si_sb,
        si_sl,
        dt_out.stride(0),
        dt_out.stride(1),
        dt_out.stride(2),
        dt_out.stride(3),
        HAS_DT_BIAS=dt_bias is not None,
        DT_SOFTPLUS=dt_softplus,
        HAS_SEQ_IDX=has_seq_idx,
        IS_BF16_DT=(dt.dtype == torch.bfloat16),
        Q_PAD=Q_PAD,
        FP32_DACS=use_fp32_dacs,
        num_warps=4,
    )

    state_dtype = torch.bfloat16 if use_bf16_tc else torch.float32
    # [B, H, C, P, N]: chunks of each head are contiguous in HBM for fast state passing
    dstates = torch.empty((batch, nheads, nchunks, headdim, dstate), device=device, dtype=state_dtype)
    BM_st, BN_st, BK_st = 64, 64, 64
    grid_st = (batch * nchunks * nheads, triton.cdiv(headdim, BM_st) * triton.cdiv(dstate, BN_st))
    _chunk_state_fwd_kernel[grid_st](
        x,
        B,
        dt_out,
        dA_cs,
        si,
        dstates,
        seq_len,
        nchunks,
        chunk_size,
        nheads,
        headdim,
        dstate,
        nheads_per_group,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        B.stride(3),
        dt_out.stride(0),
        dt_out.stride(1),
        dt_out.stride(2),
        dt_out.stride(3),
        si_sb,
        si_sl,
        dstates.stride(0),
        dstates.stride(2),
        dstates.stride(1),
        dstates.stride(3),
        dstates.stride(4),
        HAS_SEQ_IDX=has_seq_idx,
        USE_BF16_TC=use_bf16_tc,
        DOT_PREC=dot_prec,
        BM=BM_st,
        BN=BN_st,
        BK=BK_st,
        num_warps=4,
        num_stages=3,
    )

    # State passing out-of-place (avoids read+write cache-line stalls; dstates freed immediately)
    dim_pn = headdim * dstate
    states = torch.empty((batch, nheads, nchunks, headdim, dstate), device=device, dtype=state_dtype)
    dstates_flat = dstates.view(batch, nheads, nchunks, dim_pn)
    states_flat = states.view(batch, nheads, nchunks, dim_pn)
    init_flat = initial_states.contiguous().view(batch, nheads, dim_pn) if initial_states is not None else states_flat
    final_states = (
        torch.empty((batch, nheads, headdim, dstate), device=device, dtype=torch.float32)
        if return_final_states
        else None
    )
    fin_flat = final_states.view(batch, nheads, dim_pn) if return_final_states else states_flat
    BLOCK_D = 512 if use_fp32_dacs else 64
    nw_pass = 4 if use_fp32_dacs else 1
    _state_passing_fwd_kernel[(batch, nheads, triton.cdiv(dim_pn, BLOCK_D))](
        dstates_flat,
        dA_cs,
        init_flat,
        si,
        states_flat,
        fin_flat,
        seq_len,
        nchunks,
        chunk_size,
        dim_pn,
        dstates_flat.stride(0),
        dstates_flat.stride(2),
        dstates_flat.stride(1),
        dstates_flat.stride(3),
        dA_cs.stride(0),
        dA_cs.stride(1),
        dA_cs.stride(2),
        dA_cs.stride(3),
        init_flat.stride(0) if initial_states is not None else 0,
        init_flat.stride(1) if initial_states is not None else 0,
        init_flat.stride(2) if initial_states is not None else 0,
        si_sb,
        si_sl,
        states_flat.stride(0),
        states_flat.stride(2),
        states_flat.stride(1),
        states_flat.stride(3),
        fin_flat.stride(0) if return_final_states else 0,
        fin_flat.stride(1) if return_final_states else 0,
        fin_flat.stride(2) if return_final_states else 0,
        HAS_INIT=initial_states is not None,
        HAS_SEQ_IDX=has_seq_idx,
        STORE_FINAL=return_final_states,
        BLOCK_D=BLOCK_D,
        num_warps=nw_pass,
    )
    del dstates, dstates_flat

    # Group-level C @ B^T matrix of shape (B, C, G, Q, Q)
    cb_dtype = torch.bfloat16 if use_bf16_tc else torch.float32
    CB = torch.empty((batch, nchunks, ngroups, chunk_size, chunk_size), device=device, dtype=cb_dtype)
    BM_cb, BN_cb, BK_cb = 64, 64, 64
    grid_cb = (batch * nchunks * ngroups, triton.cdiv(chunk_size, BM_cb) * triton.cdiv(chunk_size, BN_cb))
    _bmm_chunk_fwd_kernel[grid_cb](
        C,
        B,
        CB,
        seq_len,
        nchunks,
        chunk_size,
        ngroups,
        dstate,
        C.stride(0),
        C.stride(1),
        C.stride(2),
        C.stride(3),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        B.stride(3),
        CB.stride(0),
        CB.stride(1),
        CB.stride(2),
        CB.stride(3),
        CB.stride(4),
        USE_BF16_TC=use_bf16_tc,
        DOT_PREC=dot_prec,
        BM=BM_cb,
        BN=BN_cb,
        BK=BK_cb,
        num_warps=4,
        num_stages=3,
    )

    out = torch.empty((batch, seq_len, nheads, headdim), device=device, dtype=torch.float32)
    BM_sc, BN_sc, BK_sc, BS_sc = 64, 64, 64, 64
    grid_sc = (batch * nchunks * nheads, triton.cdiv(chunk_size, BM_sc) * triton.cdiv(headdim, BN_sc))
    _chunk_scan_fwd_kernel[grid_sc](
        CB,
        x,
        dt_out,
        dA_cs,
        C,
        states,
        D if D is not None else A,
        si,
        out,
        seq_len,
        nchunks,
        chunk_size,
        nheads,
        headdim,
        dstate,
        nheads_per_group,
        CB.stride(0),
        CB.stride(1),
        CB.stride(2),
        CB.stride(3),
        CB.stride(4),
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        dt_out.stride(0),
        dt_out.stride(1),
        dt_out.stride(2),
        dt_out.stride(3),
        C.stride(0),
        C.stride(1),
        C.stride(2),
        C.stride(3),
        states.stride(0),
        states.stride(2),
        states.stride(1),
        states.stride(3),
        states.stride(4),
        si_sb,
        si_sl,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        HAS_D=D is not None,
        HAS_SEQ_IDX=has_seq_idx,
        USE_BF16_TC=use_bf16_tc,
        DOT_PREC=dot_prec,
        BM=BM_sc,
        BN=BN_sc,
        BK=BK_sc,
        BS=BS_sc,
        num_warps=4,
        num_stages=3,
    )

    return out, final_states, dt_out, dA_cs, states, CB


def _mamba2_ssd_bwd(
    dout: torch.Tensor,
    dfinal_states: torch.Tensor | None,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    dt_out: torch.Tensor,
    dA_cs: torch.Tensor,
    states: torch.Tensor,
    CB: torch.Tensor,
    chunk_size: int,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    has_initial_states: bool,
    use_bf16_tc: bool,
    dot_prec: str,
):
    batch, seq_len, nheads, headdim = x.shape
    ngroups, dstate = B.shape[2], B.shape[3]
    nheads_per_group = nheads // ngroups
    nchunks = math.ceil(seq_len / chunk_size)
    device = x.device
    if batch == 0 or seq_len == 0:
        dx = torch.empty_like(x)
        ddt = torch.empty_like(dt)
        dA = torch.zeros_like(A)
        dB = torch.empty_like(B)
        dC = torch.empty_like(C)
        dD = torch.zeros_like(D) if D is not None else None
        ddt_bias = torch.zeros_like(dt_bias) if dt_bias is not None else None
        dinit = (
            (
                dfinal_states.to(torch.float32).clone()
                if dfinal_states is not None
                else torch.zeros((batch, nheads, headdim, dstate), device=device, dtype=torch.float32)
            )
            if has_initial_states
            else None
        )
        return dx, ddt, dA, dB, dC, dD, ddt_bias, dinit

    has_seq_idx = seq_idx is not None
    si = seq_idx if has_seq_idx else dt
    si_sb, si_sl = (seq_idx.stride(0), seq_idx.stride(1)) if has_seq_idx else (0, 0)

    # Stage B1: off-diagonal state gradient of shape (B, H, C, P, N)
    dS_in = torch.empty((batch, nheads, nchunks, headdim, dstate), device=device, dtype=states.dtype)
    BM_st, BN_st, BK_st = 64, 64, 64
    grid_st = (batch * nchunks * nheads, triton.cdiv(headdim, BM_st) * triton.cdiv(dstate, BN_st))
    _chunk_scan_bwd_dstates_kernel[grid_st](
        dout,
        C,
        dA_cs,
        si,
        dS_in,
        seq_len,
        nchunks,
        chunk_size,
        nheads,
        headdim,
        dstate,
        nheads_per_group,
        dout.stride(0),
        dout.stride(1),
        dout.stride(2),
        dout.stride(3),
        C.stride(0),
        C.stride(1),
        C.stride(2),
        C.stride(3),
        dA_cs.stride(0),
        dA_cs.stride(1),
        dA_cs.stride(2),
        dA_cs.stride(3),
        si_sb,
        si_sl,
        dS_in.stride(0),
        dS_in.stride(2),
        dS_in.stride(1),
        dS_in.stride(3),
        dS_in.stride(4),
        HAS_SEQ_IDX=has_seq_idx,
        USE_BF16_TC=use_bf16_tc,
        DOT_PREC=dot_prec,
        BM=BM_st,
        BN=BN_st,
        BK=BK_st,
        num_warps=4,
        num_stages=3,
    )

    # B2. Reverse state passing out-of-place
    dim_pn = headdim * dstate
    use_fp32_dacs = env_flag("HALO_MAMBA_FP32_DACS", True)
    BLOCK_D = 512 if use_fp32_dacs else 64
    nw_pass = 4 if use_fp32_dacs else 1
    num_d_blocks = triton.cdiv(dim_pn, BLOCK_D)
    ddstates = torch.empty((batch, nheads, nchunks, headdim, dstate), device=device, dtype=states.dtype)
    states_flat = states.view(batch, nheads, nchunks, dim_pn)
    dS_in_flat = dS_in.view(batch, nheads, nchunks, dim_pn)
    ddstates_flat = ddstates.view(batch, nheads, nchunks, dim_pn)
    ddA_cs_pass_partial = torch.empty((batch, nheads, nchunks, num_d_blocks), device=device, dtype=torch.float32)
    has_dfinal = dfinal_states is not None
    dfin_flat = dfinal_states.contiguous().view(batch, nheads, dim_pn) if has_dfinal else states_flat
    dinit = (
        torch.empty((batch, nheads, headdim, dstate), device=device, dtype=torch.float32)
        if has_initial_states
        else None
    )
    dinit_flat = dinit.view(batch, nheads, dim_pn) if has_initial_states else states_flat

    _state_passing_bwd_kernel[(batch, nheads, num_d_blocks)](
        states_flat,
        dS_in_flat,
        dA_cs,
        dfin_flat,
        si,
        ddstates_flat,
        ddA_cs_pass_partial,
        dinit_flat,
        seq_len,
        nchunks,
        chunk_size,
        dim_pn,
        states_flat.stride(0),
        states_flat.stride(2),
        states_flat.stride(1),
        states_flat.stride(3),
        dA_cs.stride(0),
        dA_cs.stride(1),
        dA_cs.stride(2),
        dA_cs.stride(3),
        dfin_flat.stride(0) if has_dfinal else 0,
        dfin_flat.stride(1) if has_dfinal else 0,
        dfin_flat.stride(2) if has_dfinal else 0,
        si_sb,
        si_sl,
        ddA_cs_pass_partial.stride(0),
        ddA_cs_pass_partial.stride(1),
        ddA_cs_pass_partial.stride(2),
        ddA_cs_pass_partial.stride(3),
        dinit_flat.stride(0) if has_initial_states else 0,
        dinit_flat.stride(1) if has_initial_states else 0,
        dinit_flat.stride(2) if has_initial_states else 0,
        HAS_DFINAL=has_dfinal,
        HAS_INIT=has_initial_states,
        HAS_SEQ_IDX=has_seq_idx,
        BLOCK_D=BLOCK_D,
        num_warps=nw_pass,
    )
    del dS_in, dS_in_flat

    # B3. Fused dx, ddt_direct, ddA_cs, dD (zero atomics, zero memset!)
    P_PAD = triton.next_power_of_2(headdim)
    BS_x = 64 if P_PAD <= 64 else 32
    BL_x, BK_x = 64, 64
    num_s_tiles = triton.cdiv(chunk_size, BS_x)

    ddA_cs = torch.empty((batch, nheads, nchunks, chunk_size), device=device, dtype=torch.float32)
    ddA_last_partial = torch.empty((batch, nheads, nchunks, num_s_tiles), device=device, dtype=torch.float32)
    dx = torch.empty((batch, seq_len, nheads, headdim), device=device, dtype=x.dtype)
    ddt_direct = torch.empty((batch, nheads, nchunks, chunk_size), device=device, dtype=torch.float32)
    dD_partial = (
        torch.empty((batch, nchunks, nheads, num_s_tiles), device=device, dtype=torch.float32)
        if D is not None
        else ddA_last_partial
    )

    grid_x = (batch * nchunks * nheads, num_s_tiles)
    _chunk_scan_bwd_dx_ddt_ddAcs_kernel[grid_x](
        dout,
        x,
        B,
        CB,
        dt_out,
        dA_cs,
        ddstates,
        D if D is not None else A,
        si,
        dx,
        ddt_direct,
        ddA_cs,
        ddA_last_partial,
        dD_partial,
        seq_len,
        nchunks,
        chunk_size,
        nheads,
        headdim,
        dstate,
        nheads_per_group,
        dout.stride(0),
        dout.stride(1),
        dout.stride(2),
        dout.stride(3),
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        B.stride(3),
        CB.stride(0),
        CB.stride(1),
        CB.stride(2),
        CB.stride(3),
        CB.stride(4),
        dt_out.stride(0),
        dt_out.stride(1),
        dt_out.stride(2),
        dt_out.stride(3),
        ddstates.stride(0),
        ddstates.stride(2),
        ddstates.stride(1),
        ddstates.stride(3),
        ddstates.stride(4),
        si_sb,
        si_sl,
        dx.stride(0),
        dx.stride(1),
        dx.stride(2),
        dx.stride(3),
        ddA_last_partial.stride(0),
        ddA_last_partial.stride(1),
        ddA_last_partial.stride(2),
        dD_partial.stride(0) if D is not None else 0,
        dD_partial.stride(1) if D is not None else 0,
        dD_partial.stride(2) if D is not None else 0,
        HAS_D=D is not None,
        HAS_SEQ_IDX=has_seq_idx,
        USE_BF16_TC=use_bf16_tc,
        DOT_PREC=dot_prec,
        BS=BS_x,
        BL=BL_x,
        BK=BK_x,
        P_PAD=P_PAD,
        num_warps=4,
        num_stages=3,
    )
    dD = dD_partial.sum(dim=(0, 1, 3)).to(D.dtype) if D is not None else None
    ddA_last_extra = ddA_cs_pass_partial.sum(dim=-1) + ddA_last_partial.sum(dim=-1)

    # B4. dCB [B, C, G, Q, Q] + atomic-free deterministic Y_diag contribution to ddA_cs
    dCB = torch.empty((batch, nchunks, ngroups, chunk_size, chunk_size), device=device, dtype=CB.dtype)
    BM_cb, BN_cb, BP_cb = 64, 64, 64
    num_m_cb = triton.cdiv(chunk_size, BM_cb)
    num_n_cb = triton.cdiv(chunk_size, BN_cb)
    BM_bc, BN_bc, BS_bc, BP_bc = 64, 64, 64, 64
    num_n_dc = triton.cdiv(dstate, BN_bc)
    ddA_partials = torch.empty(
        (num_n_cb + num_m_cb + num_n_dc, batch, nheads, nchunks, chunk_size),
        device=device,
        dtype=torch.float32,
    )
    stride_ddA_slot = ddA_partials.stride(0)
    ddA_row_partials = ddA_partials[0]
    ddA_col_partials = ddA_partials[num_n_cb]
    ddA_off_partials = ddA_partials[num_n_cb + num_m_cb]

    grid_dcb = (batch * nchunks * ngroups, num_m_cb * num_n_cb)
    _chunk_scan_bwd_dCB_kernel[grid_dcb](
        dout,
        x,
        CB,
        dt_out,
        dA_cs,
        si,
        dCB,
        ddA_row_partials,
        ddA_col_partials,
        seq_len,
        nchunks,
        chunk_size,
        ngroups,
        headdim,
        nheads_per_group,
        dout.stride(0),
        dout.stride(1),
        dout.stride(2),
        dout.stride(3),
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        CB.stride(0),
        CB.stride(1),
        CB.stride(2),
        CB.stride(3),
        CB.stride(4),
        dt_out.stride(0),
        dt_out.stride(1),
        dt_out.stride(2),
        dt_out.stride(3),
        si_sb,
        si_sl,
        dCB.stride(0),
        dCB.stride(1),
        dCB.stride(2),
        dCB.stride(3),
        dCB.stride(4),
        stride_ddA_slot,
        HAS_SEQ_IDX=has_seq_idx,
        USE_BF16_TC=use_bf16_tc,
        DOT_PREC=dot_prec,
        BM=BM_cb,
        BN=BN_cb,
        BP=BP_cb,
        num_warps=4,
        num_stages=3,
    )

    # B5a. dC [B, L, G, N] + atomic-free deterministic Y_off contribution to ddA_cs
    dC = torch.empty((batch, seq_len, ngroups, dstate), device=device, dtype=C.dtype)
    grid_bc = (batch * nchunks * ngroups, triton.cdiv(chunk_size, BM_bc) * num_n_dc)
    _chunk_scan_bwd_dC_kernel[grid_bc](
        dCB,
        B,
        C,
        dout,
        states,
        dA_cs,
        si,
        dC,
        ddA_off_partials,
        seq_len,
        nchunks,
        chunk_size,
        ngroups,
        headdim,
        dstate,
        nheads_per_group,
        dCB.stride(0),
        dCB.stride(1),
        dCB.stride(2),
        dCB.stride(3),
        dCB.stride(4),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        B.stride(3),
        C.stride(0),
        C.stride(1),
        C.stride(2),
        C.stride(3),
        dout.stride(0),
        dout.stride(1),
        dout.stride(2),
        dout.stride(3),
        states.stride(0),
        states.stride(2),
        states.stride(1),
        states.stride(3),
        states.stride(4),
        dA_cs.stride(0),
        dA_cs.stride(1),
        dA_cs.stride(2),
        dA_cs.stride(3),
        si_sb,
        si_sl,
        dC.stride(0),
        dC.stride(1),
        dC.stride(2),
        dC.stride(3),
        stride_ddA_slot,
        HAS_SEQ_IDX=has_seq_idx,
        USE_BF16_TC=use_bf16_tc,
        DOT_PREC=dot_prec,
        BM=BM_bc,
        BN=BN_bc,
        BS=BS_bc,
        BP=BP_bc,
        num_warps=4,
        num_stages=3,
    )
    ddA_cs.add_(ddA_partials.sum(dim=0))
    del ddA_partials, ddA_row_partials, ddA_col_partials, ddA_off_partials

    # Stage B5b: gradient with respect to B of shape (B, L, G, N)
    dB = torch.empty((batch, seq_len, ngroups, dstate), device=device, dtype=B.dtype)
    _chunk_scan_bwd_dB_kernel[grid_bc](
        dCB,
        C,
        x,
        ddstates,
        dt_out,
        dA_cs,
        si,
        dB,
        seq_len,
        nchunks,
        chunk_size,
        ngroups,
        headdim,
        dstate,
        nheads_per_group,
        dCB.stride(0),
        dCB.stride(1),
        dCB.stride(2),
        dCB.stride(3),
        dCB.stride(4),
        C.stride(0),
        C.stride(1),
        C.stride(2),
        C.stride(3),
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        ddstates.stride(0),
        ddstates.stride(2),
        ddstates.stride(1),
        ddstates.stride(3),
        ddstates.stride(4),
        dt_out.stride(0),
        dt_out.stride(1),
        dt_out.stride(2),
        dt_out.stride(3),
        si_sb,
        si_sl,
        dB.stride(0),
        dB.stride(1),
        dB.stride(2),
        dB.stride(3),
        HAS_SEQ_IDX=has_seq_idx,
        USE_BF16_TC=use_bf16_tc,
        DOT_PREC=dot_prec,
        BS=BM_bc,
        BN=BN_bc,
        BL=BS_bc,
        BP=BP_bc,
        num_warps=4,
        num_stages=3,
    )

    # B6. Reverse cumsum for ddt, dA, ddt_bias
    ddt = torch.empty((batch, seq_len, nheads), device=device, dtype=dt.dtype)
    dA_partial = torch.empty((batch, nchunks, nheads), device=device, dtype=torch.float32)
    ddt_bias_partial = (
        torch.empty((batch, nchunks, nheads), device=device, dtype=torch.float32)
        if dt_bias is not None
        else dA_partial
    )
    Q_PAD = triton.next_power_of_2(chunk_size)
    _chunk_cumsum_bwd_kernel[(batch, nchunks, nheads)](
        ddA_cs,
        ddA_last_extra,
        ddt_direct,
        dt_out,
        dt,
        A,
        dt_bias if dt_bias is not None else A,
        si,
        ddt,
        dA_partial,
        ddt_bias_partial,
        seq_len,
        chunk_size,
        float(dt_limit[0]),
        float(dt_limit[1]),
        ddA_cs.stride(0),
        ddA_cs.stride(1),
        ddA_cs.stride(2),
        ddA_cs.stride(3),
        ddA_last_extra.stride(0),
        ddA_last_extra.stride(1),
        ddA_last_extra.stride(2),
        dt.stride(0),
        dt.stride(1),
        dt.stride(2),
        si_sb,
        si_sl,
        ddt.stride(0),
        ddt.stride(1),
        ddt.stride(2),
        dA_partial.stride(0),
        dA_partial.stride(1),
        dA_partial.stride(2),
        HAS_DT_BIAS=dt_bias is not None,
        DT_SOFTPLUS=dt_softplus,
        HAS_SEQ_IDX=has_seq_idx,
        IS_BF16_DT=(dt.dtype == torch.bfloat16),
        Q_PAD=Q_PAD,
        num_warps=4,
    )
    dA = dA_partial.sum(dim=(0, 1)).to(A.dtype)
    ddt_bias = ddt_bias_partial.sum(dim=(0, 1)).to(dt_bias.dtype) if dt_bias is not None else None
    return dx, ddt, dA, dB, dC, dD, ddt_bias, dinit


class _Mamba2SSDFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        initial_states: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        chunk_size: int,
        dt_softplus: bool,
        dt_limit: tuple[float, float],
        return_final_states: bool,
        use_bf16_tc: bool,
        dot_prec: str,
    ):
        out, final_states, dt_out, dA_cs, states, CB = _mamba2_ssd_fwd(
            x,
            dt,
            A,
            B,
            C,
            chunk_size,
            D,
            dt_bias,
            initial_states,
            seq_idx,
            dt_softplus,
            dt_limit,
            return_final_states,
            use_bf16_tc,
            dot_prec,
        )
        ctx.chunk_size = chunk_size
        ctx.dt_softplus = dt_softplus
        ctx.dt_limit = dt_limit
        ctx.return_final_states = return_final_states
        ctx.has_initial_states = initial_states is not None
        ctx.use_bf16_tc = use_bf16_tc
        ctx.dot_prec = dot_prec
        ctx.save_for_backward(
            x,
            dt,
            A,
            B,
            C,
            D if D is not None else torch.empty(0, device=x.device),
            dt_bias if dt_bias is not None else torch.empty(0, device=x.device),
            seq_idx if seq_idx is not None else torch.empty(0, device=x.device),
            dt_out,
            dA_cs,
            states,
            CB,
        )
        ctx.has_D = D is not None
        ctx.has_dt_bias = dt_bias is not None
        ctx.has_seq_idx = seq_idx is not None
        if return_final_states:
            return out, final_states
        return out

    @staticmethod
    def backward(ctx, *grad_outputs):
        dout = grad_outputs[0]
        dfinal_states = grad_outputs[1] if ctx.return_final_states else None
        x, dt, A, B, C, D_t, dt_bias_t, seq_idx_t, dt_out, dA_cs, states, CB = ctx.saved_tensors
        D = D_t if ctx.has_D else None
        dt_bias = dt_bias_t if ctx.has_dt_bias else None
        seq_idx = seq_idx_t if ctx.has_seq_idx else None

        dx, ddt, dA, dB, dC, dD, ddt_bias, dinit = _mamba2_ssd_bwd(
            dout,
            dfinal_states,
            x,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            seq_idx,
            dt_out,
            dA_cs,
            states,
            CB,
            ctx.chunk_size,
            ctx.dt_softplus,
            ctx.dt_limit,
            ctx.has_initial_states,
            ctx.use_bf16_tc,
            ctx.dot_prec,
        )
        return (
            dx,
            ddt,
            dA,
            dB,
            dC,
            dD,
            ddt_bias,
            dinit,
            None,  # seq_idx
            None,  # chunk_size
            None,  # dt_softplus
            None,  # dt_limit
            None,  # return_final_states
            None,  # use_bf16_tc
            None,  # dot_prec
        )


def mamba2_ssd_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    seq_idx: torch.Tensor | None = None,
    precision_mode: str = "auto",
):
    """Fused Triton Mamba-2 SSD chunk scan.

    ``precision_mode``:
      - ``"auto"``: BF16 TensorCores (with fp32 accumulators) for bf16; IEEE fp32 for fp16/fp32 (never truncates fp16).
      - ``"bf16"``: BF16 TensorCore contractions with fp32 accumulators.
      - ``"tf32"``: TF32 TensorCore contractions with fp32 accumulators.
      - ``"ieee"``: Exact IEEE fp32 contractions.
    """
    if precision_mode == "auto":
        if hidden_states.dtype == torch.bfloat16:
            use_bf16_tc, dot_prec = True, "ieee"
        else:
            use_bf16_tc, dot_prec = False, "ieee"
    elif precision_mode == "bf16":
        use_bf16_tc, dot_prec = True, "ieee"
    elif precision_mode == "tf32":
        use_bf16_tc, dot_prec = False, "tf32"
    elif precision_mode == "ieee":
        use_bf16_tc, dot_prec = False, "ieee"
    else:
        raise ValueError(f"Unknown precision_mode: {precision_mode!r}")

    return _Mamba2SSDFunction.apply(
        hidden_states,
        dt,
        A.float().contiguous(),
        B,
        C,
        D.contiguous() if D is not None else None,
        dt_bias.contiguous() if dt_bias is not None else None,
        initial_states,
        seq_idx,
        chunk_size,
        dt_softplus,
        dt_limit,
        return_final_states,
        use_bf16_tc,
        dot_prec,
    )
