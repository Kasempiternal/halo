"""Hopper Triton FlashAttention for Inkling 2 / Inkling-2-Mini: native GQA and batching, compact rank-factorized
relative position bias (saving ``rel_states`` instead of the full ``[B, H, Q, extent]`` bias), Q-chunking for 16k-32k,
fused query-conditioned sinks inside the softmax normalizer, packed-document and padding masks, and atomic-free
``d_bias`` backward stores."""

from __future__ import annotations

import os
import weakref

import torch
import triton
import triton.language as tl

from halo.kernels.sm90_inkling2_fa3 import get_fa3_ext, get_rp_core_padded, supports_sm90_fa3_rel_attn

_LOG2E = tl.constexpr(1.4426950408889634)
# Cap transient [B, q_chunk, H, extent] relative bias buffer at ~384 MiB (or L2-tuned below).
_REL_BIAS_BUDGET_BYTES = 384 * 1024 * 1024
_rp_rev_cache: dict[
    int, tuple[weakref.ref[torch.Tensor], int, int, tuple[int, ...], torch.dtype, torch.device, torch.Tensor]
] = {}


def _get_reversed_rel_proj(rp_c: torch.Tensor) -> torch.Tensor:
    """Cache ``rp_c.flip(-1).contiguous()`` for frozen weights (32 KiB) using a weakref guard against id/ptr reuse."""
    if rp_c.requires_grad:
        return rp_c.flip(-1).contiguous()
    key = id(rp_c)
    ptr = rp_c.data_ptr()
    ver = rp_c._version
    shape = tuple(rp_c.shape)
    entry = _rp_rev_cache.get(key)
    if (
        entry is not None
        and entry[0]() is rp_c
        and entry[1] == ptr
        and entry[2] == ver
        and entry[3] == shape
        and entry[4] == rp_c.dtype
        and entry[5] == rp_c.device
    ):
        return entry[6]
    rev = rp_c.flip(-1).contiguous()
    if len(_rp_rev_cache) > 256:
        _rp_rev_cache.clear()
    _rp_rev_cache[key] = (weakref.ref(rp_c), ptr, ver, shape, rp_c.dtype, rp_c.device, rev)
    return rev


@triton.jit(do_not_specialize=["q_start", "q_len", "batch"])
def _rb_skew_build_kernel(
    rs_ptr,
    rp_ptr,
    out_ptr,
    q_start,
    q_len,
    batch,
    srs_b,
    srs_q,
    srs_h,
    srp_r,
    so_b,
    so_h,
    so_q,
    NUM_HEADS: tl.constexpr,
    R: tl.constexpr,
    EXTENT: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
):
    """Build circular-skewed ``rb_skew[b, ql, h, slot] = sum_r rs[b, ql, h, r] * rp[r, (q - slot) & (EXTENT-1)]`` so
    every ``BLOCK_N`` attention tile reads contiguous 128-bit aligned slices at ``slot = (kv0 & (EXTENT-1)) + lane``."""
    first_ql = tl.program_id(0)
    if first_ql >= q_len:
        return
    s_blk = tl.program_id(1)
    r_blk = tl.program_id(2)

    q_mod = (q_start + first_ql) & (EXTENT - 1)
    slot = s_blk * BLOCK_S + tl.arange(0, BLOCK_S)
    rk = tl.arange(0, R)
    dist = (q_mod - slot) & (EXTENT - 1)
    rp_tile = tl.load(rp_ptr + rk[:, None] * srp_r + dist[None, :])

    n_reps = (q_len - 1 - first_ql) // EXTENT + 1
    total_rows = batch * n_reps * NUM_HEADS
    row_idx = r_blk * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    row_ok = row_idx < total_rows
    safe_row = tl.where(row_ok, row_idx, 0)
    h = safe_row % NUM_HEADS
    tmp = safe_row // NUM_HEADS
    rep = tmp % n_reps
    b = tmp // n_reps
    ql = first_ql + rep * EXTENT

    rs_off = b.to(tl.int64) * srs_b + ql.to(tl.int64) * srs_q + h.to(tl.int64) * srs_h
    rs_tile = tl.load(rs_ptr + rs_off[:, None] + rk[None, :], mask=row_ok[:, None], other=0.0)
    out_tile = tl.dot(rs_tile, rp_tile)
    out_off = b.to(tl.int64) * so_b + h.to(tl.int64) * so_h + ql.to(tl.int64) * so_q
    tl.store(out_ptr + out_off[:, None] + slot[None, :], out_tile.to(out_ptr.dtype.element_ty), mask=row_ok[:, None])


@triton.jit(do_not_specialize=["q_start", "q_len", "batch"])
def _drs_from_dbskew_kernel(
    db_ptr,
    rp_ptr,
    first_ptr,
    drs_ptr,
    q_start,
    q_len,
    batch,
    sdb_b,
    sdb_h,
    sdb_q,
    srp_r,
    sfb,
    sdrs_b,
    sdrs_q,
    sdrs_h,
    NUM_HEADS: tl.constexpr,
    R: tl.constexpr,
    EXTENT: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
    MASK_CAUSAL: tl.constexpr = False,
    MASK_FIRST_KEY: tl.constexpr = False,
):
    """Contract circular-skewed ``db_skew[b, ql, h, slot]`` against ``rp[r, (q - slot) & (EXTENT-1)]`` into ``drs``."""
    first_ql = tl.program_id(0)
    if first_ql >= q_len:
        return
    r_blk = tl.program_id(1)

    q_mod = (q_start + first_ql) & (EXTENT - 1)
    n_reps = (q_len - 1 - first_ql) // EXTENT + 1
    total_rows = batch * n_reps * NUM_HEADS
    row_idx = r_blk * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    row_ok = row_idx < total_rows
    safe_row = tl.where(row_ok, row_idx, 0)
    h = safe_row % NUM_HEADS
    tmp = safe_row // NUM_HEADS
    rep = tmp % n_reps
    b = tmp // n_reps
    ql = first_ql + rep * EXTENT
    q_abs = q_start + ql
    max_dist = (
        q_abs - tl.load(first_ptr + b.to(tl.int64) * sfb + q_abs, mask=row_ok, other=0).to(tl.int32)
        if MASK_FIRST_KEY
        else q_abs
    )

    db_off = b.to(tl.int64) * sdb_b + h.to(tl.int64) * sdb_h + ql.to(tl.int64) * sdb_q
    rk = tl.arange(0, R)
    acc = tl.zeros((BLOCK_ROW, R), dtype=tl.float32)
    for s0 in range(0, EXTENT, BLOCK_S):
        slot = s0 + tl.arange(0, BLOCK_S)
        dist = (q_mod - slot) & (EXTENT - 1)
        lmask = (
            row_ok[:, None] & (dist[None, :] <= max_dist[:, None])
            if (MASK_CAUSAL or MASK_FIRST_KEY)
            else row_ok[:, None]
        )
        db_tile = tl.load(db_ptr + db_off[:, None] + slot[None, :], mask=lmask, other=0.0)
        rp_t = tl.load(rp_ptr + rk[None, :] * srp_r + dist[:, None])
        acc = tl.dot(db_tile, rp_t, acc)
    drs_off = b.to(tl.int64) * sdrs_b + ql.to(tl.int64) * sdrs_q + h.to(tl.int64) * sdrs_h
    tl.store(drs_ptr + drs_off[:, None] + rk[None, :], acc.to(drs_ptr.dtype.element_ty), mask=row_ok[:, None])


@triton.jit(do_not_specialize=["seq_len", "q_start", "q_end"])
def _inkling2_attn_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rb_ptr,
    sink_ptr,
    first_ptr,
    valid_ptr,
    out_ptr,
    lse_ptr,
    seq_len,
    q_start,
    q_end,
    sqb,
    sqh,
    sqs,
    skb,
    skh,
    sks,
    svb,
    svh,
    svs,
    srb,
    srh,
    srq,
    ssb,
    ssh,
    sss,
    sfb,
    svmb,
    sob,
    sos,
    soh,
    slb,
    slh,
    qk_scale_log2,
    NUM_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EXTENT: tl.constexpr,
    WINDOW: tl.constexpr,
    IS_SLIDING: tl.constexpr,
    HAS_FIRST_KEY: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    REVERSED_RB: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SKEW_RB: tl.constexpr = False,
    LPT: tl.constexpr = False,
    SWIZZLE_GQA: tl.constexpr = False,
):
    if SWIZZLE_GQA:
        pid0 = tl.program_id(0)
        g = pid0 % GROUP_SIZE
        q_blk_raw = pid0 // GROUP_SIZE
        n_qblks = tl.num_programs(0) // GROUP_SIZE
        q_blk = (n_qblks - 1 - q_blk_raw) if LPT else q_blk_raw
        bhkv = tl.program_id(1).to(tl.int64)
        n_kv = NUM_HEADS // GROUP_SIZE
        b = bhkv // n_kv
        hkv = bhkv % n_kv
        hq = hkv * GROUP_SIZE + g
    else:
        q_blk_raw = tl.program_id(0)
        q_blk = (tl.num_programs(0) - 1 - q_blk_raw) if LPT else q_blk_raw
        bh = tl.program_id(1).to(tl.int64)
        b = bh // NUM_HEADS
        hq = bh % NUM_HEADS
        hkv = hq // GROUP_SIZE

    q0 = q_start + q_blk * BLOCK_M
    if q0 >= q_end:
        return
    qm = q0 + tl.arange(0, BLOCK_M)
    qm_local = qm - q_start
    q_valid = qm < q_end
    d = tl.arange(0, HEAD_DIM)

    q_base = q_ptr + b * sqb + hq * sqh
    k_base = k_ptr + b * skb + hkv * skh
    v_base = v_ptr + b * svb + hkv * svh
    rb_base = rb_ptr + b * srb + hq * srh

    q_tile = tl.load(q_base + qm[:, None].to(tl.int64) * sqs + d[None, :], mask=q_valid[:, None], other=0.0)
    first_q = (
        tl.load(first_ptr + b * sfb + qm, mask=q_valid, other=seq_len).to(tl.int32)
        if HAS_FIRST_KEY
        else tl.zeros((BLOCK_M,), dtype=tl.int32)
    )

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    lo = tl.maximum(0, q0 - (WINDOW - 1)) if IS_SLIDING else 0
    max_first_q = 0
    if HAS_FIRST_KEY:
        lo_doc = tl.min(first_q, axis=0)
        max_first_q = tl.max(first_q, axis=0)
        lo = tl.maximum(lo, (lo_doc // BLOCK_N) * BLOCK_N)
    hi = tl.minimum(seq_len, q0 + BLOCK_M)
    lane_n = tl.arange(0, BLOCK_N)

    # Phase A (full attention only): keys strictly before the relative-bias extent (q - kv >= EXTENT).
    if not IS_SLIDING:
        far_end = tl.maximum(lo, q0 - EXTENT + 1)
        far_full_end = (far_end // BLOCK_N) * BLOCK_N
        for kv0 in range(lo, far_full_end, BLOCK_N):
            kn = kv0 + lane_n
            k_t = tl.load(k_base + kn[None, :].to(tl.int64) * sks + d[:, None])
            qk = tl.dot(q_tile, k_t) * qk_scale_log2
            if (HAS_FIRST_KEY and kv0 < max_first_q) or HAS_PADDING:
                keep = tl.full((BLOCK_M, BLOCK_N), True, dtype=tl.int1)
                if HAS_FIRST_KEY:
                    keep = keep & (kn[None, :] >= first_q[:, None])
                if HAS_PADDING:
                    vk = tl.load(valid_ptr + b * svmb + kn) != 0
                    keep = keep & vk[None, :]
                qk = tl.where(keep, qk, -float("inf"))
                m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_ij))
                p = tl.where(keep, tl.math.exp2(qk - m_ij[:, None]), 0.0)
            else:
                m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_ij))
                p = tl.math.exp2(qk - m_ij[:, None])
            acc = acc * alpha[:, None]
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v_tile = tl.load(v_base + kn[:, None].to(tl.int64) * svs + d[None, :])
            acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
            m_i = m_ij
        near_lo = far_full_end
    else:
        near_lo = (lo // BLOCK_N) * BLOCK_N

    # Phase B: tiles overlapping the relative-bias extent [0, EXTENT) and/or causal diagonal.
    for kv0 in range(near_lo, hi, BLOCK_N):
        kn = kv0 + lane_n
        k_in = kn < seq_len
        kv_full = kv0 + BLOCK_N <= seq_len
        if kv_full:
            k_t = tl.load(k_base + kn[None, :].to(tl.int64) * sks + d[:, None])
        else:
            k_t = tl.load(k_base + kn[None, :].to(tl.int64) * sks + d[:, None], mask=k_in[None, :], other=0.0)
        qk = tl.dot(q_tile, k_t) * qk_scale_log2
        dist = qm[:, None] - kn[None, :]

        # Fast path for strictly interior tiles inside [0, EXTENT), causal, and same packed doc.
        interior = (
            ((not HAS_FIRST_KEY) or (kv0 >= max_first_q))
            and (not HAS_PADDING)
            and kv_full
            and (q0 + BLOCK_M <= q_end)
            and (kv0 + BLOCK_N - 1 <= q0)
            and ((q0 + BLOCK_M - 1) - kv0 < (tl.minimum(EXTENT, WINDOW) if IS_SLIDING else EXTENT))
        )
        if interior:
            if SKEW_RB:
                slot = (kv0 & (EXTENT - 1)) + lane_n
                rb = tl.load(
                    rb_base + qm_local[:, None].to(tl.int64) * srq + slot[None, :], eviction_policy="evict_first"
                ).to(tl.float32)
            else:
                idx_d = (EXTENT - 1) - dist if REVERSED_RB else dist
                rb = tl.load(
                    rb_base + qm_local[:, None].to(tl.int64) * srq + idx_d, eviction_policy="evict_first"
                ).to(tl.float32)
            qk = qk + rb * _LOG2E
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_ij))
            p = tl.math.exp2(qk - m_ij[:, None])
        else:
            in_ext = (dist >= 0) & (dist < EXTENT) & q_valid[:, None] & k_in[None, :]
            if SKEW_RB:
                slot = (kv0 & (EXTENT - 1)) + lane_n
                rb = tl.load(
                    rb_base + qm_local[:, None].to(tl.int64) * srq + slot[None, :],
                    mask=q_valid[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            else:
                raw_d = (EXTENT - 1) - dist if REVERSED_RB else dist
                safe_d = tl.where(in_ext, raw_d, 0)
                rb = tl.load(
                    rb_base + qm_local[:, None].to(tl.int64) * srq + safe_d,
                    mask=in_ext,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            qk = qk + tl.where(in_ext, rb * _LOG2E, 0.0)
            keep = (dist >= 0) & k_in[None, :] & q_valid[:, None]
            if IS_SLIDING:
                keep = keep & (dist < WINDOW)
            if HAS_FIRST_KEY:
                keep = keep & (kn[None, :] >= first_q[:, None])
            if HAS_PADDING:
                vk = tl.load(valid_ptr + b * svmb + kn, mask=k_in, other=0) != 0
                keep = keep & vk[None, :]
            qk = tl.where(keep, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_ij))
            p = tl.where(keep, tl.math.exp2(qk - m_ij[:, None]), 0.0)

        acc = acc * alpha[:, None]
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if kv_full:
            v_tile = tl.load(v_base + kn[:, None].to(tl.int64) * svs + d[None, :])
        else:
            v_tile = tl.load(v_base + kn[:, None].to(tl.int64) * svs + d[None, :], mask=k_in[:, None], other=0.0)
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
        m_i = m_ij

    # Fused query-conditioned sink column (logit = sink, value = 0): exact logaddexp(lse_real, sink).
    sink_i = tl.load(sink_ptr + b * ssb + hq * ssh + qm.to(tl.int64) * sss, mask=q_valid, other=0.0).to(tl.float32)
    s_log2 = sink_i * _LOG2E
    has_real = l_i > 0.0
    lse_real = tl.where(has_real, m_i + tl.math.log2(tl.where(has_real, l_i, 1.0)), -float("inf"))
    max_ls = tl.maximum(lse_real, s_log2)
    lse_total = max_ls + tl.math.log2(
        tl.where(has_real, tl.math.exp2(lse_real - max_ls), 0.0) + tl.math.exp2(s_log2 - max_ls)
    )
    out_scale = tl.where(has_real, tl.math.exp2(m_i - lse_total), 0.0)
    out_tile = acc * out_scale[:, None]

    tl.store(lse_ptr + b * slb + hq * slh + qm, lse_total, mask=q_valid)
    out_base = out_ptr + b * sob + hq * soh
    tl.store(out_base + qm[:, None].to(tl.int64) * sos + d[None, :], out_tile, mask=q_valid[:, None])


@triton.jit(do_not_specialize=["seq_len"])
def _inkling2_attn_bwd_prep_kernel(
    out_ptr,
    dout_ptr,
    lse_ptr,
    sink_ptr,
    delta_ptr,
    dsink_ptr,
    seq_len,
    sob,
    sos,
    soh,
    sdob,
    sdos,
    sdoh,
    slb,
    slh,
    ssb,
    ssh,
    sss,
    sddb,
    sddh,
    sdsb,
    sdsh,
    sdss,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WRITE_DSINK: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    q0 = tl.program_id(0) * BLOCK_M
    bh = tl.program_id(1).to(tl.int64)
    b = bh // NUM_HEADS
    hq = bh % NUM_HEADS
    qm = q0 + tl.arange(0, BLOCK_M)
    q_valid = qm < seq_len
    d = tl.arange(0, HEAD_DIM)
    o = tl.load(
        out_ptr + b * sob + hq * soh + qm[:, None].to(tl.int64) * sos + d[None, :], mask=q_valid[:, None], other=0.0
    ).to(tl.float32)
    do = tl.load(
        dout_ptr + b * sdob + hq * sdoh + qm[:, None].to(tl.int64) * sdos + d[None, :],
        mask=q_valid[:, None],
        other=0.0,
    ).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    tl.store(delta_ptr + b * sddb + hq * sddh + qm, delta, mask=q_valid)
    if WRITE_DSINK:
        lse = tl.load(lse_ptr + b * slb + hq * slh + qm, mask=q_valid, other=0.0)
        sink = tl.load(sink_ptr + b * ssb + hq * ssh + qm.to(tl.int64) * sss, mask=q_valid, other=0.0).to(tl.float32)
        p_sink = tl.math.exp2(sink * _LOG2E - lse)
        tl.store(dsink_ptr + b * sdsb + hq * sdsh + qm.to(tl.int64) * sdss, -p_sink * delta, mask=q_valid)


@triton.jit(do_not_specialize=["seq_len", "q_start", "q_end"])
def _inkling2_attn_bwd_dkv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rb_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    first_ptr,
    doc_end_ptr,
    valid_ptr,
    dk_ptr,
    dv_ptr,
    seq_len,
    q_start,
    q_end,
    sqb,
    sqh,
    sqs,
    skb,
    skh,
    sks,
    svb,
    svh,
    svs,
    srb,
    srh,
    srq,
    sdob,
    sdos,
    sdoh,
    slb,
    slh,
    sddb,
    sddh,
    sfb,
    sdeb,
    svmb,
    sdkb,
    sdkh,
    sdks,
    sdvb,
    sdvh,
    sdvs,
    scaling,
    qk_scale_log2,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EXTENT: tl.constexpr,
    WINDOW: tl.constexpr,
    IS_SLIDING: tl.constexpr,
    HAS_FIRST_KEY: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    REVERSED_RB: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SKEW_RB: tl.constexpr = False,
    HAS_DOC_END: tl.constexpr = False,
):
    kv0 = tl.program_id(0) * BLOCK_N
    bh_kv = tl.program_id(1).to(tl.int64)
    b = bh_kv // NUM_KV_HEADS
    hkv = bh_kv % NUM_KV_HEADS
    if kv0 >= q_end:
        return

    lo_q = tl.maximum(q_start, (kv0 // BLOCK_M) * BLOCK_M)
    hi_q = tl.minimum(q_end, kv0 + BLOCK_N + WINDOW - 1) if IS_SLIDING else q_end

    kn = kv0 + tl.arange(0, BLOCK_N)
    k_in = kn < seq_len
    d = tl.arange(0, HEAD_DIM)
    kv_full = kv0 + BLOCK_N <= seq_len
    min_doc_end = seq_len
    if HAS_DOC_END:
        de_k = tl.load(doc_end_ptr + b * sdeb + kn, mask=k_in, other=0).to(tl.int32)
        hi_q = tl.minimum(hi_q, tl.max(de_k, axis=0))
        min_doc_end = tl.min(tl.where(k_in, de_k, seq_len), axis=0)

    if lo_q >= hi_q:
        if not ACCUMULATE:
            zeros = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)
            tl.store(
                dk_ptr + b * sdkb + hkv * sdkh + kn[:, None].to(tl.int64) * sdks + d[None, :],
                zeros,
                mask=k_in[:, None],
            )
            tl.store(
                dv_ptr + b * sdvb + hkv * sdvh + kn[:, None].to(tl.int64) * sdvs + d[None, :],
                zeros,
                mask=k_in[:, None],
            )
        return

    k_base = k_ptr + b * skb + hkv * skh
    v_base = v_ptr + b * svb + hkv * svh
    if kv_full:
        k_tile = tl.load(k_base + kn[:, None].to(tl.int64) * sks + d[None, :])
        v_tile = tl.load(v_base + kn[:, None].to(tl.int64) * svs + d[None, :])
    else:
        k_tile = tl.load(k_base + kn[:, None].to(tl.int64) * sks + d[None, :], mask=k_in[:, None], other=0.0)
        v_tile = tl.load(v_base + kn[:, None].to(tl.int64) * svs + d[None, :], mask=k_in[:, None], other=0.0)
    k_t = tl.trans(k_tile)
    v_t = tl.trans(v_tile)
    vk = (
        tl.load(valid_ptr + b * svmb + kn, mask=k_in, other=0) != 0
        if HAS_PADDING
        else tl.full((BLOCK_N,), True, dtype=tl.int1)
    )

    dk = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)
    dv = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)
    lane_m = tl.arange(0, BLOCK_M)
    near_q_end = hi_q if IS_SLIDING else tl.minimum(hi_q, kv0 + BLOCK_N + EXTENT - 1)
    near_q_aligned = lo_q + tl.cdiv(tl.maximum(0, near_q_end - lo_q), BLOCK_M) * BLOCK_M
    near_q_aligned = tl.minimum(near_q_aligned, hi_q)

    for g in range(GROUP_SIZE):
        hq = hkv * GROUP_SIZE + g
        q_base = q_ptr + b * sqb + hq * sqh
        do_base = do_ptr + b * sdob + hq * sdoh
        rb_base = rb_ptr + b * srb + hq * srh
        lse_base = lse_ptr + b * slb + hq * slh
        delta_base = delta_ptr + b * sddb + hq * sddh

        # Near region: overlaps [0, EXTENT) relative bias and/or causal diagonal.
        for q0 in range(lo_q, near_q_end, BLOCK_M):
            qm = q0 + lane_m
            qm_local = qm - q_start
            q_in = (qm >= q_start) & (qm < q_end)
            q_full = (q0 >= q_start) and (q0 + BLOCK_M <= q_end)
            if q_full:
                q_tile = tl.load(q_base + qm[:, None].to(tl.int64) * sqs + d[None, :])
                do_tile = tl.load(do_base + qm[:, None].to(tl.int64) * sdos + d[None, :])
                lse_i = tl.load(lse_base + qm)
                del_i = tl.load(delta_base + qm)
            else:
                q_tile = tl.load(q_base + qm[:, None].to(tl.int64) * sqs + d[None, :], mask=q_in[:, None], other=0.0)
                do_tile = tl.load(do_base + qm[:, None].to(tl.int64) * sdos + d[None, :], mask=q_in[:, None], other=0.0)
                lse_i = tl.load(lse_base + qm, mask=q_in, other=0.0)
                del_i = tl.load(delta_base + qm, mask=q_in, other=0.0)
            qk = tl.dot(q_tile, k_t) * qk_scale_log2
            dist = qm[:, None] - kn[None, :]
            interior = (
                ((not HAS_FIRST_KEY) or (HAS_DOC_END and (q0 + BLOCK_M <= min_doc_end)))
                and (not HAS_PADDING)
                and q_full
                and kv_full
                and (kv0 + BLOCK_N - 1 <= q0)
                and ((q0 + BLOCK_M - 1) - kv0 < (tl.minimum(EXTENT, WINDOW) if IS_SLIDING else EXTENT))
            )
            if interior:
                if SKEW_RB:
                    slot = (kv0 & (EXTENT - 1)) + tl.arange(0, BLOCK_N)
                    rb = tl.load(
                        rb_base + qm_local[:, None].to(tl.int64) * srq + slot[None, :],
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                else:
                    idx_d = (EXTENT - 1) - dist if REVERSED_RB else dist
                    rb = tl.load(rb_base + qm_local[:, None].to(tl.int64) * srq + idx_d).to(tl.float32)
                p = tl.math.exp2(qk + rb * _LOG2E - lse_i[:, None])
            else:
                in_ext = (dist >= 0) & (dist < EXTENT) & q_in[:, None] & k_in[None, :]
                if SKEW_RB:
                    slot = (kv0 & (EXTENT - 1)) + tl.arange(0, BLOCK_N)
                    rb = tl.load(
                        rb_base + qm_local[:, None].to(tl.int64) * srq + slot[None, :],
                        mask=q_in[:, None],
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                else:
                    raw_d = (EXTENT - 1) - dist if REVERSED_RB else dist
                    safe_d = tl.where(in_ext, raw_d, 0)
                    rb = tl.load(
                        rb_base + qm_local[:, None].to(tl.int64) * srq + safe_d, mask=in_ext, other=0.0
                    ).to(tl.float32)
                qk = qk + tl.where(in_ext, rb * _LOG2E, 0.0)
                keep = (dist >= 0) & q_in[:, None] & k_in[None, :]
                if IS_SLIDING:
                    keep = keep & (dist < WINDOW)
                if HAS_FIRST_KEY:
                    fq = tl.load(first_ptr + b * sfb + qm, mask=q_in, other=seq_len).to(tl.int32)
                    keep = keep & (kn[None, :] >= fq[:, None])
                if HAS_PADDING:
                    keep = keep & vk[None, :]
                p = tl.math.exp2(tl.where(keep, qk - lse_i[:, None], -float("inf")))
            dv = tl.dot(tl.trans(p.to(do_tile.dtype)), do_tile, dv)
            dp = tl.dot(do_tile, v_t)
            ds = p * (dp - del_i[:, None])
            dk = tl.dot(tl.trans(ds.to(q_tile.dtype)), q_tile, dk)

        # Far region (full attention only): q - kv >= EXTENT for every pair, zero relative-bias traffic.
        if not IS_SLIDING:
            for q0 in range(near_q_aligned, hi_q, BLOCK_M):
                qm = q0 + lane_m
                q_in = (qm >= q_start) & (qm < q_end)
                q_full = (q0 >= q_start) and (q0 + BLOCK_M <= q_end)
                if q_full:
                    q_tile = tl.load(q_base + qm[:, None].to(tl.int64) * sqs + d[None, :])
                    do_tile = tl.load(do_base + qm[:, None].to(tl.int64) * sdos + d[None, :])
                    lse_i = tl.load(lse_base + qm)
                    del_i = tl.load(delta_base + qm)
                else:
                    q_tile = tl.load(q_base + qm[:, None].to(tl.int64) * sqs + d[None, :], mask=q_in[:, None], other=0.0)
                    do_tile = tl.load(
                        do_base + qm[:, None].to(tl.int64) * sdos + d[None, :], mask=q_in[:, None], other=0.0
                    )
                    lse_i = tl.load(lse_base + qm, mask=q_in, other=0.0)
                    del_i = tl.load(delta_base + qm, mask=q_in, other=0.0)
                qk = tl.dot(q_tile, k_t) * qk_scale_log2
                if (
                    ((not HAS_FIRST_KEY) or (HAS_DOC_END and (q0 + BLOCK_M <= min_doc_end)))
                    and (not HAS_PADDING)
                    and q_full
                    and kv_full
                ):
                    p = tl.math.exp2(qk - lse_i[:, None])
                else:
                    keep = q_in[:, None] & k_in[None, :]
                    if HAS_FIRST_KEY:
                        fq = tl.load(first_ptr + b * sfb + qm, mask=q_in, other=seq_len).to(tl.int32)
                        keep = keep & (kn[None, :] >= fq[:, None])
                    if HAS_PADDING:
                        keep = keep & vk[None, :]
                    p = tl.math.exp2(tl.where(keep, qk - lse_i[:, None], -float("inf")))
                dv = tl.dot(tl.trans(p.to(do_tile.dtype)), do_tile, dv)
                dp = tl.dot(do_tile, v_t)
                ds = p * (dp - del_i[:, None])
                dk = tl.dot(tl.trans(ds.to(q_tile.dtype)), q_tile, dk)

    dk = dk * scaling
    dk_off = dk_ptr + b * sdkb + hkv * sdkh + kn[:, None].to(tl.int64) * sdks + d[None, :]
    dv_off = dv_ptr + b * sdvb + hkv * sdvh + kn[:, None].to(tl.int64) * sdvs + d[None, :]
    if ACCUMULATE:
        dk = dk + tl.load(dk_off, mask=k_in[:, None], other=0.0).to(tl.float32)
        dv = dv + tl.load(dv_off, mask=k_in[:, None], other=0.0).to(tl.float32)
    if kv_full:
        tl.store(dk_off, dk)
        tl.store(dv_off, dv)
    else:
        tl.store(dk_off, dk, mask=k_in[:, None])
        tl.store(dv_off, dv, mask=k_in[:, None])


@triton.jit(do_not_specialize=["seq_len", "q_start", "q_end"])
def _inkling2_attn_bwd_dq_dbias_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rb_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    first_ptr,
    valid_ptr,
    dq_ptr,
    db_ptr,
    seq_len,
    q_start,
    q_end,
    sqb,
    sqh,
    sqs,
    skb,
    skh,
    sks,
    svb,
    svh,
    svs,
    srb,
    srh,
    srq,
    sdob,
    sdos,
    sdoh,
    slb,
    slh,
    sddb,
    sddh,
    sfb,
    svmb,
    sdqb,
    sdqh,
    sdqs,
    sdbb,
    sdbh,
    sdbq,
    scaling,
    qk_scale_log2,
    NUM_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EXTENT: tl.constexpr,
    WINDOW: tl.constexpr,
    IS_SLIDING: tl.constexpr,
    HAS_FIRST_KEY: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    WRITE_DBIAS: tl.constexpr,
    REVERSED_RB: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SKEW_RB: tl.constexpr = False,
    LPT: tl.constexpr = False,
    SWIZZLE_GQA: tl.constexpr = False,
):
    if SWIZZLE_GQA:
        pid0 = tl.program_id(0)
        g = pid0 % GROUP_SIZE
        q_blk_raw = pid0 // GROUP_SIZE
        n_qblks = tl.num_programs(0) // GROUP_SIZE
        q_blk = (n_qblks - 1 - q_blk_raw) if LPT else q_blk_raw
        bhkv = tl.program_id(1).to(tl.int64)
        n_kv = NUM_HEADS // GROUP_SIZE
        b = bhkv // n_kv
        hkv = bhkv % n_kv
        hq = hkv * GROUP_SIZE + g
    else:
        q_blk_raw = tl.program_id(0)
        q_blk = (tl.num_programs(0) - 1 - q_blk_raw) if LPT else q_blk_raw
        bh = tl.program_id(1).to(tl.int64)
        b = bh // NUM_HEADS
        hq = bh % NUM_HEADS
        hkv = hq // GROUP_SIZE

    q0 = q_start + q_blk * BLOCK_M
    if q0 >= q_end:
        return
    qm = q0 + tl.arange(0, BLOCK_M)
    qm_local = qm - q_start
    q_valid = qm < q_end
    q_full = q0 + BLOCK_M <= q_end
    d = tl.arange(0, HEAD_DIM)

    q_base = q_ptr + b * sqb + hq * sqh
    k_base = k_ptr + b * skb + hkv * skh
    v_base = v_ptr + b * svb + hkv * svh
    rb_base = rb_ptr + b * srb + hq * srh
    db_base = db_ptr + b * sdbb + hq * sdbh
    do_base = do_ptr + b * sdob + hq * sdoh

    if q_full:
        q_tile = tl.load(q_base + qm[:, None].to(tl.int64) * sqs + d[None, :])
        do_tile = tl.load(do_base + qm[:, None].to(tl.int64) * sdos + d[None, :])
        lse_i = tl.load(lse_ptr + b * slb + hq * slh + qm)
        del_i = tl.load(delta_ptr + b * sddb + hq * sddh + qm)
    else:
        q_tile = tl.load(q_base + qm[:, None].to(tl.int64) * sqs + d[None, :], mask=q_valid[:, None], other=0.0)
        do_tile = tl.load(do_base + qm[:, None].to(tl.int64) * sdos + d[None, :], mask=q_valid[:, None], other=0.0)
        lse_i = tl.load(lse_ptr + b * slb + hq * slh + qm, mask=q_valid, other=0.0)
        del_i = tl.load(delta_ptr + b * sddb + hq * sddh + qm, mask=q_valid, other=0.0)

    first_q = (
        tl.load(first_ptr + b * sfb + qm, mask=q_valid, other=seq_len).to(tl.int32)
        if HAS_FIRST_KEY
        else tl.zeros((BLOCK_M,), dtype=tl.int32)
    )
    dq = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    lo = tl.maximum(0, q0 - (WINDOW - 1)) if IS_SLIDING else 0
    max_first_q = 0
    if HAS_FIRST_KEY:
        lo_doc = tl.min(first_q, axis=0)
        max_first_q = tl.max(first_q, axis=0)
        # Callers either zero-fill unvisited db cells or mask dist <= q - first_q in _drs_from_dbskew_kernel.
        lo = tl.maximum(lo, (lo_doc // BLOCK_N) * BLOCK_N)
    hi = tl.minimum(seq_len, q0 + BLOCK_M)
    lane_n = tl.arange(0, BLOCK_N)

    if not IS_SLIDING:
        far_end = tl.maximum(lo, q0 - EXTENT + 1)
        far_full_end = (far_end // BLOCK_N) * BLOCK_N
        for kv0 in range(lo, far_full_end, BLOCK_N):
            kn = kv0 + lane_n
            k_tile = tl.load(k_base + kn[:, None].to(tl.int64) * sks + d[None, :])
            v_tile = tl.load(v_base + kn[:, None].to(tl.int64) * svs + d[None, :])
            qk = tl.dot(q_tile, tl.trans(k_tile)) * qk_scale_log2
            if ((not HAS_FIRST_KEY) or (kv0 >= max_first_q)) and (not HAS_PADDING) and q_full:
                p = tl.math.exp2(qk - lse_i[:, None])
            else:
                keep = q_valid[:, None]
                if HAS_FIRST_KEY:
                    keep = keep & (kn[None, :] >= first_q[:, None])
                if HAS_PADDING:
                    vk = tl.load(valid_ptr + b * svmb + kn) != 0
                    keep = keep & vk[None, :]
                p = tl.math.exp2(tl.where(keep, qk - lse_i[:, None], -float("inf")))
            dp = tl.dot(do_tile, tl.trans(v_tile))
            ds = p * (dp - del_i[:, None])
            dq = tl.dot(ds.to(k_tile.dtype), k_tile, dq)
        near_lo = far_full_end
    else:
        near_lo = (lo // BLOCK_N) * BLOCK_N

    for kv0 in range(near_lo, hi, BLOCK_N):
        kn = kv0 + lane_n
        k_in = kn < seq_len
        kv_full = kv0 + BLOCK_N <= seq_len
        if kv_full:
            k_tile = tl.load(k_base + kn[:, None].to(tl.int64) * sks + d[None, :])
            v_tile = tl.load(v_base + kn[:, None].to(tl.int64) * svs + d[None, :])
        else:
            k_tile = tl.load(k_base + kn[:, None].to(tl.int64) * sks + d[None, :], mask=k_in[:, None], other=0.0)
            v_tile = tl.load(v_base + kn[:, None].to(tl.int64) * svs + d[None, :], mask=k_in[:, None], other=0.0)
        qk = tl.dot(q_tile, tl.trans(k_tile)) * qk_scale_log2
        dist = qm[:, None] - kn[None, :]
        interior = (
            ((not HAS_FIRST_KEY) or (kv0 >= max_first_q))
            and (not HAS_PADDING)
            and q_full
            and kv_full
            and (kv0 + BLOCK_N - 1 <= q0)
            and ((q0 + BLOCK_M - 1) - kv0 < (tl.minimum(EXTENT, WINDOW) if IS_SLIDING else EXTENT))
        )
        if interior:
            if SKEW_RB:
                slot = (kv0 & (EXTENT - 1)) + lane_n
                rb = tl.load(
                    rb_base + qm_local[:, None].to(tl.int64) * srq + slot[None, :], eviction_policy="evict_first"
                ).to(tl.float32)
                p = tl.math.exp2(qk + rb * _LOG2E - lse_i[:, None])
                dp = tl.dot(do_tile, tl.trans(v_tile))
                ds = p * (dp - del_i[:, None])
                if WRITE_DBIAS:
                    tl.store(db_base + qm_local[:, None].to(tl.int64) * sdbq + slot[None, :], ds)
            else:
                idx_d = (EXTENT - 1) - dist if REVERSED_RB else dist
                rb = tl.load(
                    rb_base + qm_local[:, None].to(tl.int64) * srq + idx_d, eviction_policy="evict_first"
                ).to(tl.float32)
                p = tl.math.exp2(qk + rb * _LOG2E - lse_i[:, None])
                dp = tl.dot(do_tile, tl.trans(v_tile))
                ds = p * (dp - del_i[:, None])
                if WRITE_DBIAS:
                    tl.store(db_base + qm_local[:, None].to(tl.int64) * sdbq + idx_d, ds)
        else:
            in_ext = (dist >= 0) & (dist < EXTENT) & q_valid[:, None] & k_in[None, :]
            if SKEW_RB:
                slot = (kv0 & (EXTENT - 1)) + lane_n
                rb = tl.load(
                    rb_base + qm_local[:, None].to(tl.int64) * srq + slot[None, :],
                    mask=q_valid[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            else:
                raw_d = (EXTENT - 1) - dist if REVERSED_RB else dist
                safe_d = tl.where(in_ext, raw_d, 0)
                rb = tl.load(
                    rb_base + qm_local[:, None].to(tl.int64) * srq + safe_d,
                    mask=in_ext,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            qk = qk + tl.where(in_ext, rb * _LOG2E, 0.0)
            keep = (dist >= 0) & q_valid[:, None] & k_in[None, :]
            if IS_SLIDING:
                keep = keep & (dist < WINDOW)
            if HAS_FIRST_KEY:
                keep = keep & (kn[None, :] >= first_q[:, None])
            if HAS_PADDING:
                vk = tl.load(valid_ptr + b * svmb + kn, mask=k_in, other=0) != 0
                keep = keep & vk[None, :]
            p = tl.math.exp2(tl.where(keep, qk - lse_i[:, None], -float("inf")))
            dp = tl.dot(do_tile, tl.trans(v_tile))
            ds = tl.where(keep, p * (dp - del_i[:, None]), 0.0)
            if WRITE_DBIAS:
                if SKEW_RB:
                    slot = (kv0 & (EXTENT - 1)) + lane_n
                    tl.store(db_base + qm_local[:, None].to(tl.int64) * sdbq + slot[None, :], ds, mask=in_ext)
                else:
                    raw_d = (EXTENT - 1) - dist if REVERSED_RB else dist
                    safe_d = tl.where(in_ext, raw_d, 0)
                    tl.store(db_base + qm_local[:, None].to(tl.int64) * sdbq + safe_d, ds, mask=in_ext)
        dq = tl.dot(ds.to(k_tile.dtype), k_tile, dq)

    dq = dq * scaling
    dq_off = dq_ptr + b * sdqb + hq * sdqh + qm[:, None].to(tl.int64) * sdqs + d[None, :]
    if q_full:
        tl.store(dq_off, dq)
    else:
        tl.store(dq_off, dq, mask=q_valid[:, None])


def _q_chunk_len(batch: int, seq_len: int, num_heads: int, extent: int, elem_bytes: int) -> int:
    override = os.environ.get("HALO_INKLING2_ATTN_Q_CHUNK")
    if override:
        return min(seq_len, max(64, int(override)))
    per_pos = max(1, batch * num_heads * extent * elem_bytes)
    max_q = max(64, (_REL_BIAS_BUDGET_BYTES // per_pos // 64) * 64)
    return min(seq_len, max_q)


def _cached_first_key(
    position_ids: torch.Tensor | None, window: int | None, batch: int, seq_len: int, device: torch.device
) -> torch.Tensor | None:
    if position_ids is None or getattr(position_ids, "_inkling2_is_plain_causal", False):
        return None
    cache = getattr(position_ids, "_inkling2_triton_first_key", None)
    if cache is None:
        cache = {}
        position_ids._inkling2_triton_first_key = cache
    key = (window, batch, seq_len)
    cached = cache.get(key)
    if cached is not None:
        return cached
    index = torch.arange(seq_len, device=device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    first = first.contiguous()
    cache[key] = first
    return first


def _cached_doc_end(
    position_ids: torch.Tensor | None, batch: int, seq_len: int, device: torch.device
) -> torch.Tensor | None:
    """Exclusive document-end index ``doc_end[b, k]`` (first ``j > k`` with ``position_ids[b, j] == 0``, else ``S``)."""
    if position_ids is None or getattr(position_ids, "_inkling2_is_plain_causal", False):
        return None
    cache = getattr(position_ids, "_inkling2_triton_doc_end", None)
    if cache is None:
        cache = {}
        position_ids._inkling2_triton_doc_end = cache
    key = (batch, seq_len)
    cached = cache.get(key)
    if cached is not None:
        return cached
    index = torch.arange(seq_len, device=device, dtype=torch.int32)
    starts = torch.where(position_ids.expand(batch, -1) == 0, index, seq_len)
    next_start = starts.flip(-1).cummin(dim=-1).values.flip(-1)
    doc_end = torch.empty_like(next_start)
    if seq_len > 1:
        doc_end[:, :-1] = next_start[:, 1:]
    doc_end[:, -1] = seq_len
    doc_end = doc_end.contiguous()
    cache[key] = doc_end
    return doc_end


class _Inkling2RelativeAttnCompact(torch.autograd.Function):
    """FlashAttention over rank-factorized ``rel_states [B, S, H, d_rel] @ rel_proj [d_rel, extent]`` with fused
    query-conditioned sinks. Recomputes the transient relative-bias chunk inside backward so only ``rel_states``
    (3 MiB at 4k instead of 192 MiB) is retained across forward -> backward."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rel_states: torch.Tensor,
        rel_proj: torch.Tensor,
        sinks: torch.Tensor,
        first_key: torch.Tensor | None,
        doc_end: torch.Tensor | None,
        valid_kv: torch.Tensor | None,
        scaling: float,
        sliding_window: int | None,
    ):
        batch, num_heads, seq_len, head_dim = q.shape
        num_kv_heads = k.shape[1]
        group_size = num_heads // num_kv_heads
        extent = rel_proj.shape[1]
        q_c = q if q.is_contiguous() else q.contiguous()
        k_c = k if k.is_contiguous() else k.contiguous()
        v_c = v if v.is_contiguous() else v.contiguous()
        rs_c = rel_states if rel_states.is_contiguous() else rel_states.contiguous()
        rp_c = rel_proj if rel_proj.is_contiguous() else rel_proj.contiguous()
        # sinks arrives as [B, S, H] directly from sink_proj, or [B, H, S, 1] from attention interface.
        if sinks.ndim == 4:
            sinks_3d = sinks.squeeze(-1)  # [B, H, S]
            sinks_is_bsh = False
            ssb, ssh, sss = sinks_3d.stride(0), sinks_3d.stride(1), sinks_3d.stride(2)
        else:
            sinks_3d = sinks  # [B, S, H]
            sinks_is_bsh = True
            ssb, ssh, sss = sinks_3d.stride(0), sinks_3d.stride(2), sinks_3d.stride(1)

        is_sliding = sliding_window is not None
        win_val = int(sliding_window) if is_sliding else 1
        has_first = first_key is not None
        has_pad = valid_kv is not None
        fk_c = first_key.contiguous() if has_first else q_c
        vk_c = valid_kv.contiguous() if has_pad else q_c

        out = torch.empty((batch, seq_len, num_heads, head_dim), device=q.device, dtype=q.dtype)
        lse = torch.empty((batch, num_heads, seq_len), device=q.device, dtype=torch.float32)

        use_fa3 = False
        if supports_sm90_fa3_rel_attn(q_c, k_c, v_c, rs_c, rp_c, sinks):
            fa3_ext = get_fa3_ext()
            if fa3_ext is not None:
                rp_core = get_rp_core_padded(rp_c)
                fk_opt = fk_c if has_first else None
                vk_opt = vk_c if has_pad else None
                fa3_ext.fa3_fwd(
                    q_c, k_c, v_c, rs_c, rp_core, sinks_3d, fk_opt, vk_opt, out, lse,
                    float(scaling), extent, win_val, is_sliding,
                )
                use_fa3 = True
                ctx.save_for_backward(
                    q_c,
                    k_c,
                    v_c,
                    rs_c,
                    rp_core,
                    sinks_3d,
                    out,
                    lse,
                    fk_opt,
                    doc_end.contiguous() if doc_end is not None else None,
                    vk_opt,
                )
                ctx.sinks_shape = sinks.shape
                ctx.sinks_is_bsh = sinks_is_bsh
                ctx.sinks_strides = (ssb, ssh, sss)
                ctx.scaling = float(scaling)
                ctx.sliding_window = sliding_window
                ctx.q_chunk = seq_len
                ctx.use_fa3 = True
                ctx.extent = extent
                return out

        q_chunk = _q_chunk_len(batch, seq_len, num_heads, extent, rs_c.element_size())
        # Flat 1D backing keeps rb_view contiguous even when batch > 1 and ql < q_chunk (last tail chunk).
        rb_flat = torch.empty((batch * q_chunk * num_heads * extent,), device=q.device, dtype=rs_c.dtype)
        d_rel = rp_c.shape[0]
        use_skew = (
            extent >= 64
            and (extent & (extent - 1)) == 0
            and d_rel >= 16
            and (d_rel & (d_rel - 1)) == 0
            and not rp_c.requires_grad
        )
        rp_rev = None if use_skew else _get_reversed_rel_proj(rp_c)
        if use_skew:
            block_m = 64
            block_n = 128 if extent >= 128 else 64
            nw_fwd = 8
            n_stages_fwd = 2
            block_s = 128 if extent >= 128 else 64
        else:
            block_m, block_n, nw_fwd, n_stages_fwd = ((64, 32, 4, 2) if is_sliding else (64, 64, 8, 2))
            block_s = 64
        qk_scale_log2 = float(scaling) * 1.4426950408889634
        swizzle_fwd = group_size > 1

        for q0 in range(0, seq_len, q_chunk):
            q1 = min(seq_len, q0 + q_chunk)
            ql = q1 - q0
            if use_skew:
                # BHQE layout makes consecutive q rows of each head contiguous (2 KiB stride vs 48 KiB).
                rb_view = rb_flat[: batch * num_heads * ql * extent].view(batch, num_heads, ql, extent)
                srb, srh, srq = rb_view.stride(0), rb_view.stride(1), rb_view.stride(2)
            else:
                rb_view = rb_flat[: batch * ql * num_heads * extent].view(batch, ql, num_heads, extent)
                srb, srh, srq = rb_view.stride(0), rb_view.stride(2), rb_view.stride(1)
            rs_chunk = rs_c[:, q0:q1]
            if use_skew:
                n_reps_max = (ql + extent - 1) // extent
                brow = 32 if (batch * n_reps_max * num_heads) <= 64 else 64
                _rb_skew_build_kernel[
                    (min(ql, extent), extent // block_s, triton.cdiv(batch * n_reps_max * num_heads, brow))
                ](
                    rs_chunk,
                    rp_c,
                    rb_view,
                    q0,
                    ql,
                    batch,
                    rs_chunk.stride(0),
                    rs_chunk.stride(1),
                    rs_chunk.stride(2),
                    rp_c.stride(0),
                    srb,
                    srh,
                    srq,
                    NUM_HEADS=num_heads,
                    R=d_rel,
                    EXTENT=extent,
                    BLOCK_S=block_s,
                    BLOCK_ROW=brow,
                    num_warps=4,
                )
            else:
                torch.mm(rs_chunk.reshape(-1, d_rel), rp_rev, out=rb_view.view(-1, extent))
            n_qblks = triton.cdiv(ql, block_m)
            grid = (n_qblks * group_size, batch * num_kv_heads) if swizzle_fwd else (n_qblks, batch * num_heads)
            _inkling2_attn_fwd_kernel[grid](
                q_c,
                k_c,
                v_c,
                rb_view,
                sinks_3d,
                fk_c,
                vk_c,
                out,
                lse,
                seq_len,
                q0,
                q1,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                srb,
                srh,
                srq,
                ssb,
                ssh,
                sss,
                fk_c.stride(0) if has_first else 0,
                vk_c.stride(0) if has_pad else 0,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                lse.stride(0),
                lse.stride(1),
                qk_scale_log2,
                NUM_HEADS=num_heads,
                GROUP_SIZE=group_size,
                HEAD_DIM=head_dim,
                EXTENT=extent,
                WINDOW=win_val,
                IS_SLIDING=is_sliding,
                HAS_FIRST_KEY=has_first,
                HAS_PADDING=has_pad,
                REVERSED_RB=(not use_skew),
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                SKEW_RB=use_skew,
                LPT=use_skew,
                SWIZZLE_GQA=swizzle_fwd,
                num_warps=nw_fwd,
                num_stages=n_stages_fwd,
            )
        del rb_flat

        ctx.save_for_backward(
            q_c,
            k_c,
            v_c,
            rs_c,
            rp_c,
            sinks_3d,
            out,
            lse,
            fk_c if has_first else None,
            doc_end.contiguous() if doc_end is not None else None,
            vk_c if has_pad else None,
        )
        ctx.sinks_shape = sinks.shape
        ctx.sinks_is_bsh = sinks_is_bsh
        ctx.sinks_strides = (ssb, ssh, sss)
        ctx.scaling = float(scaling)
        ctx.sliding_window = sliding_window
        ctx.q_chunk = q_chunk
        ctx.use_fa3 = use_fa3
        ctx.extent = extent
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q_c, k_c, v_c, rs_c, rp_c, sinks_3d, out, lse, fk_c, de_c, vk_c = ctx.saved_tensors
        batch, num_heads, seq_len, head_dim = q_c.shape
        num_kv_heads = k_c.shape[1]
        group_size = num_heads // num_kv_heads
        d_rel, extent = (16, ctx.extent) if ctx.use_fa3 else rp_c.shape
        do_c = dout if dout.is_contiguous() else dout.contiguous()

        need_q, need_k, need_v, need_rs, need_rp, need_sink = ctx.needs_input_grad[:6]
        need_dbias = need_rs or need_rp
        has_first = fk_c is not None
        has_doc_end = de_c is not None
        has_pad = vk_c is not None
        is_sliding = ctx.sliding_window is not None
        win_val = int(ctx.sliding_window) if is_sliding else 1
        ssb, ssh, sss = ctx.sinks_strides
        qk_scale_log2 = ctx.scaling * 1.4426950408889634

        delta = torch.empty((batch, num_heads, seq_len), device=q_c.device, dtype=torch.float32)
        dsinks_3d = torch.empty_like(sinks_3d) if need_sink else sinks_3d
        if ctx.use_fa3:
            fa3_ext = get_fa3_ext()
            fa3_ext.fa3_bwd_prep(out, do_c, lse, sinks_3d, delta, dsinks_3d if need_sink else None, ctx.sinks_is_bsh)
            extent_fa3 = ctx.extent
            dk = torch.empty_like(k_c) if (need_k or need_v) else None
            dv = torch.empty_like(v_c) if (need_k or need_v) else None
            if need_k or need_v:
                fa3_ext.fa3_bwd_dkv(
                    q_c, k_c, v_c, do_c, rs_c, rp_c, lse, delta, fk_c, de_c, vk_c, dk, dv,
                    ctx.scaling, extent_fa3, win_val, is_sliding,
                )
            dq = torch.empty_like(q_c) if (need_q or need_rs) else None
            drs = torch.empty_like(rs_c) if need_rs else None
            if need_q or need_rs:
                fa3_ext.fa3_bwd_dq_drs(
                    q_c, k_c, v_c, do_c, rs_c, rp_c, lse, delta, fk_c, vk_c, dq, drs,
                    ctx.scaling, extent_fa3, win_val, is_sliding,
                )
            return (
                dq if need_q else None,
                dk if need_k else None,
                dv if need_v else None,
                drs,
                None,
                dsinks_3d.view(ctx.sinks_shape) if need_sink else None,
                None,
                None,
                None,
                None,
                None,
            )

        sdsb, sdsh, sdss = (
            (dsinks_3d.stride(0), dsinks_3d.stride(2), dsinks_3d.stride(1))
            if ctx.sinks_is_bsh
            else (dsinks_3d.stride(0), dsinks_3d.stride(1), dsinks_3d.stride(2))
        )
        _inkling2_attn_bwd_prep_kernel[(triton.cdiv(seq_len, 64), batch * num_heads)](
            out,
            do_c,
            lse,
            sinks_3d,
            delta,
            dsinks_3d,
            seq_len,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            do_c.stride(0),
            do_c.stride(1),
            do_c.stride(2),
            lse.stride(0),
            lse.stride(1),
            ssb,
            ssh,
            sss,
            delta.stride(0),
            delta.stride(1),
            sdsb,
            sdsh,
            sdss,
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            WRITE_DSINK=need_sink,
            BLOCK_M=64,
            num_warps=4,
        )

        q_chunk = ctx.q_chunk
        multi_chunk = q_chunk < seq_len
        dq = torch.empty_like(q_c) if (need_q or need_dbias) else None
        kv_alloc = torch.zeros if multi_chunk else torch.empty
        kv_acc_dtype = torch.float32 if multi_chunk else k_c.dtype
        dk = (
            kv_alloc((batch, num_kv_heads, seq_len, head_dim), device=q_c.device, dtype=kv_acc_dtype)
            if (need_k or need_v)
            else None
        )
        dv = (
            kv_alloc((batch, num_kv_heads, seq_len, head_dim), device=q_c.device, dtype=kv_acc_dtype)
            if (need_k or need_v)
            else None
        )
        drs = torch.empty_like(rs_c) if need_rs else None
        drp = torch.zeros((d_rel, extent), device=q_c.device, dtype=torch.float32) if need_rp else None

        use_skew = (
            extent >= 64
            and (extent & (extent - 1)) == 0
            and d_rel >= 16
            and (d_rel & (d_rel - 1)) == 0
            and not need_rp
        )
        # Flat 1D backing keeps chunk views contiguous even when batch > 1 and ql < q_chunk.
        rb_flat = torch.empty((batch * q_chunk * num_heads * extent,), device=q_c.device, dtype=rs_c.dtype)
        db_flat = torch.empty_like(rb_flat) if need_dbias else None
        rp_rev = None if use_skew else _get_reversed_rel_proj(rp_c)
        fk_arg = fk_c if has_first else q_c
        de_arg = de_c if has_doc_end else q_c
        vk_arg = vk_c if has_pad else q_c
        if use_skew and extent >= 128 and head_dim == 128:
            if is_sliding:
                bm_kv, bn_kv, nw_kv, ns_kv = (64, 64, 8, 2)
                bm_q, bn_q, nw_q, ns_q = 64, 128, 8, 2
            else:
                bm_kv, bn_kv, nw_kv, ns_kv = 64, 64, 8, 3
                bm_q, bn_q, nw_q, ns_q = (64, 128, 8, 2) if seq_len <= 2048 else (64, 64, 4, 2)
        else:
            bm_kv, bn_kv, nw_kv, ns_kv = 64, 64, 8, 2
            bm_q, bn_q, nw_q, ns_q = 64, 64, 8, 2
        block_s = 128 if extent >= 128 else 64
        swizzle_bwd = group_size > 1
        drs_tmp_flat = (
            torch.empty((batch * q_chunk * num_heads * d_rel,), device=q_c.device, dtype=rs_c.dtype)
            if (need_rs and not use_skew and batch > 1 and multi_chunk)
            else None
        )

        for q0 in range(0, seq_len, q_chunk):
            q1 = min(seq_len, q0 + q_chunk)
            ql = q1 - q0
            if use_skew:
                rb_view = rb_flat[: batch * num_heads * ql * extent].view(batch, num_heads, ql, extent)
                srb, srh, srq = rb_view.stride(0), rb_view.stride(1), rb_view.stride(2)
            else:
                rb_view = rb_flat[: batch * ql * num_heads * extent].view(batch, ql, num_heads, extent)
                srb, srh, srq = rb_view.stride(0), rb_view.stride(2), rb_view.stride(1)
            rs_chunk = rs_c[:, q0:q1]
            if use_skew:
                n_reps_max = (ql + extent - 1) // extent
                brow = 32 if (batch * n_reps_max * num_heads) <= 64 else 64
                _rb_skew_build_kernel[
                    (min(ql, extent), extent // block_s, triton.cdiv(batch * n_reps_max * num_heads, brow))
                ](
                    rs_chunk,
                    rp_c,
                    rb_view,
                    q0,
                    ql,
                    batch,
                    rs_chunk.stride(0),
                    rs_chunk.stride(1),
                    rs_chunk.stride(2),
                    rp_c.stride(0),
                    srb,
                    srh,
                    srq,
                    NUM_HEADS=num_heads,
                    R=d_rel,
                    EXTENT=extent,
                    BLOCK_S=block_s,
                    BLOCK_ROW=brow,
                    num_warps=4,
                )
            else:
                torch.mm(rs_chunk.reshape(-1, d_rel), rp_rev, out=rb_view.view(-1, extent))

            if need_k or need_v:
                grid_kv = (triton.cdiv(q1, bn_kv), batch * num_kv_heads)
                _inkling2_attn_bwd_dkv_kernel[grid_kv](
                    q_c,
                    k_c,
                    v_c,
                    rb_view,
                    do_c,
                    lse,
                    delta,
                    fk_arg,
                    de_arg,
                    vk_arg,
                    dk,
                    dv,
                    seq_len,
                    q0,
                    q1,
                    q_c.stride(0),
                    q_c.stride(1),
                    q_c.stride(2),
                    k_c.stride(0),
                    k_c.stride(1),
                    k_c.stride(2),
                    v_c.stride(0),
                    v_c.stride(1),
                    v_c.stride(2),
                    srb,
                    srh,
                    srq,
                    do_c.stride(0),
                    do_c.stride(1),
                    do_c.stride(2),
                    lse.stride(0),
                    lse.stride(1),
                    delta.stride(0),
                    delta.stride(1),
                    fk_arg.stride(0) if has_first else 0,
                    de_arg.stride(0) if has_doc_end else 0,
                    vk_arg.stride(0) if has_pad else 0,
                    dk.stride(0),
                    dk.stride(1),
                    dk.stride(2),
                    dv.stride(0),
                    dv.stride(1),
                    dv.stride(2),
                    ctx.scaling,
                    qk_scale_log2,
                    NUM_KV_HEADS=num_kv_heads,
                    GROUP_SIZE=group_size,
                    HEAD_DIM=head_dim,
                    EXTENT=extent,
                    WINDOW=win_val,
                    IS_SLIDING=is_sliding,
                    HAS_FIRST_KEY=has_first,
                    HAS_PADDING=has_pad,
                    ACCUMULATE=(q0 > 0),
                    REVERSED_RB=(not use_skew),
                    BLOCK_M=bm_kv,
                    BLOCK_N=bn_kv,
                    SKEW_RB=use_skew,
                    HAS_DOC_END=has_doc_end,
                    num_warps=nw_kv,
                    num_stages=ns_kv,
                )

            if need_q or need_dbias:
                if need_dbias:
                    if use_skew:
                        db_view = db_flat[: batch * num_heads * ql * extent].view(batch, num_heads, ql, extent)
                        sdbb, sdbh, sdbq = db_view.stride(0), db_view.stride(1), db_view.stride(2)
                    else:
                        db_view = db_flat[: batch * ql * num_heads * extent].view(batch, ql, num_heads, extent)
                        sdbb, sdbh, sdbq = db_view.stride(0), db_view.stride(2), db_view.stride(1)
                    skip_db_zero = use_skew and not (is_sliding and win_val < extent)
                    if skip_db_zero:
                        pass
                    elif has_first or has_pad or (is_sliding and win_val < extent):
                        db_view.zero_()
                    elif q0 < extent:
                        # Only rows q < extent have unvisited columns dist > q (kv < 0).
                        zero_rows = min(ql, extent - q0)
                        if use_skew:
                            db_view[:, :, :zero_rows].zero_()
                        else:
                            db_view[:, :zero_rows].zero_()
                else:
                    db_view = rb_view
                    sdbb, sdbh, sdbq = srb, srh, srq
                n_qblks_q = triton.cdiv(ql, bm_q)
                grid_q = (
                    (n_qblks_q * group_size, batch * num_kv_heads) if swizzle_bwd else (n_qblks_q, batch * num_heads)
                )
                _inkling2_attn_bwd_dq_dbias_kernel[grid_q](
                    q_c,
                    k_c,
                    v_c,
                    rb_view,
                    do_c,
                    lse,
                    delta,
                    fk_arg,
                    vk_arg,
                    dq,
                    db_view,
                    seq_len,
                    q0,
                    q1,
                    q_c.stride(0),
                    q_c.stride(1),
                    q_c.stride(2),
                    k_c.stride(0),
                    k_c.stride(1),
                    k_c.stride(2),
                    v_c.stride(0),
                    v_c.stride(1),
                    v_c.stride(2),
                    srb,
                    srh,
                    srq,
                    do_c.stride(0),
                    do_c.stride(1),
                    do_c.stride(2),
                    lse.stride(0),
                    lse.stride(1),
                    delta.stride(0),
                    delta.stride(1),
                    fk_arg.stride(0) if has_first else 0,
                    vk_arg.stride(0) if has_pad else 0,
                    dq.stride(0),
                    dq.stride(1),
                    dq.stride(2),
                    sdbb,
                    sdbh,
                    sdbq,
                    ctx.scaling,
                    qk_scale_log2,
                    NUM_HEADS=num_heads,
                    GROUP_SIZE=group_size,
                    HEAD_DIM=head_dim,
                    EXTENT=extent,
                    WINDOW=win_val,
                    IS_SLIDING=is_sliding,
                    HAS_FIRST_KEY=has_first,
                    HAS_PADDING=has_pad,
                    WRITE_DBIAS=need_dbias,
                    REVERSED_RB=(not use_skew),
                    BLOCK_M=bm_q,
                    BLOCK_N=bn_q,
                    SKEW_RB=use_skew,
                    LPT=use_skew,
                    SWIZZLE_GQA=swizzle_bwd,
                    num_warps=nw_q,
                    num_stages=ns_q,
                )
                if need_rs:
                    drs_slice = drs[:, q0:q1]
                    if use_skew:
                        n_reps_max = (ql + extent - 1) // extent
                        brow = 32 if (batch * n_reps_max * num_heads) <= 64 else 64
                        _drs_from_dbskew_kernel[
                            (min(ql, extent), triton.cdiv(batch * n_reps_max * num_heads, brow))
                        ](
                            db_view,
                            rp_c,
                            fk_arg,
                            drs_slice,
                            q0,
                            ql,
                            batch,
                            sdbb,
                            sdbh,
                            sdbq,
                            rp_c.stride(0),
                            fk_arg.stride(0) if has_first else 0,
                            drs_slice.stride(0),
                            drs_slice.stride(1),
                            drs_slice.stride(2),
                            NUM_HEADS=num_heads,
                            R=d_rel,
                            EXTENT=extent,
                            BLOCK_S=block_s,
                            BLOCK_ROW=brow,
                            MASK_CAUSAL=(q0 < extent and not (is_sliding and win_val < extent)),
                            MASK_FIRST_KEY=(has_first and not (is_sliding and win_val < extent)),
                            num_warps=4,
                        )
                    elif drs_tmp_flat is not None:
                        tmp_out = drs_tmp_flat[: batch * ql * num_heads * d_rel].view(batch, ql, num_heads, d_rel)
                        torch.mm(db_view.view(-1, extent), rp_rev.t(), out=tmp_out.view(-1, d_rel))
                        drs_slice.copy_(tmp_out)
                    else:
                        torch.mm(db_view.view(-1, extent), rp_rev.t(), out=drs_slice.view(-1, d_rel))
                if need_rp:
                    drp = drp + torch.mm(rs_chunk.reshape(-1, d_rel).float().t(), db_view.view(-1, extent).float()).flip(-1)

        del rb_flat, db_flat, drs_tmp_flat
        return (
            dq if need_q else None,
            dk.to(k_c.dtype) if need_k else None,
            dv.to(v_c.dtype) if need_v else None,
            drs,
            drp.to(rp_c.dtype) if need_rp else None,
            dsinks_3d.view(ctx.sinks_shape) if need_sink else None,
            None,
            None,
            None,
            None,
            None,
        )


def can_use_triton_relative_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    extent: int,
    sliding_window: int | None,
) -> bool:
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        return False
    if q.dtype not in (torch.bfloat16, torch.float16) or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    head_dim = q.shape[-1]
    if head_dim not in (64, 128) or q.shape[2] != k.shape[2]:
        return False
    if q.shape[1] % k.shape[1] != 0:
        return False
    if sliding_window is not None and sliding_window != extent:
        return False
    return extent >= 16


def inkling2_triton_relative_attention_compact(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj: torch.Tensor,
    sinks: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    scaling: float,
    sliding_window: int | None,
) -> torch.Tensor:
    """Rank-factorized Triton FlashAttention returning contiguous ``[B, S, H, D]``."""
    batch, _, seq_len, _ = q.shape
    first_key = _cached_first_key(position_ids, sliding_window, batch, seq_len, q.device)
    doc_end = _cached_doc_end(position_ids, batch, seq_len, q.device)
    if attention_mask is None:
        valid_kv = None
    elif attention_mask.dtype == torch.int8:
        valid_kv = attention_mask
    else:
        valid_kv = attention_mask.bool().to(torch.int8)
    return _Inkling2RelativeAttnCompact.apply(
        q, k, v, rel_states, rel_proj, sinks, first_key, doc_end, valid_kv, float(scaling), sliding_window
    )


class _Inkling2RelativeAttnPrecomputed(torch.autograd.Function):
    """Direct Triton FlashAttention when caller supplies precomputed ``position_bias [B, H, Q, extent]``."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_bias: torch.Tensor,
        sinks: torch.Tensor,
        first_key: torch.Tensor | None,
        doc_end: torch.Tensor | None,
        valid_kv: torch.Tensor | None,
        scaling: float,
        sliding_window: int | None,
    ):
        batch, num_heads, seq_len, head_dim = q.shape
        num_kv_heads = k.shape[1]
        group_size = num_heads // num_kv_heads
        extent = pos_bias.shape[-1]
        q_c = q if q.is_contiguous() else q.contiguous()
        k_c = k if k.is_contiguous() else k.contiguous()
        v_c = v if v.is_contiguous() else v.contiguous()
        rb_c = pos_bias if pos_bias.stride(-1) == 1 else pos_bias.contiguous()
        if sinks.ndim == 4:
            sinks_3d = sinks.squeeze(-1)  # [B, H, S]
            sinks_is_bsh = False
            ssb, ssh, sss = sinks_3d.stride(0), sinks_3d.stride(1), sinks_3d.stride(2)
        else:
            sinks_3d = sinks  # [B, S, H]
            sinks_is_bsh = True
            ssb, ssh, sss = sinks_3d.stride(0), sinks_3d.stride(2), sinks_3d.stride(1)
        is_sliding = sliding_window is not None
        win_val = int(sliding_window) if is_sliding else 1
        has_first = first_key is not None
        has_pad = valid_kv is not None
        fk_c = first_key.contiguous() if has_first else q_c
        vk_c = valid_kv.contiguous() if has_pad else q_c
        out = torch.empty((batch, seq_len, num_heads, head_dim), device=q.device, dtype=q.dtype)
        lse = torch.empty((batch, num_heads, seq_len), device=q.device, dtype=torch.float32)
        block_m, block_n, nw_fwd = (64, 32, 4) if is_sliding else (64, 64, 8)
        qk_scale_log2 = float(scaling) * 1.4426950408889634
        _inkling2_attn_fwd_kernel[(triton.cdiv(seq_len, block_m), batch * num_heads)](
            q_c,
            k_c,
            v_c,
            rb_c,
            sinks_3d,
            fk_c,
            vk_c,
            out,
            lse,
            seq_len,
            0,
            seq_len,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            rb_c.stride(0),
            rb_c.stride(1),
            rb_c.stride(2),
            ssb,
            ssh,
            sss,
            fk_c.stride(0) if has_first else 0,
            vk_c.stride(0) if has_pad else 0,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            lse.stride(0),
            lse.stride(1),
            qk_scale_log2,
            NUM_HEADS=num_heads,
            GROUP_SIZE=group_size,
            HEAD_DIM=head_dim,
            EXTENT=extent,
            WINDOW=win_val,
            IS_SLIDING=is_sliding,
            HAS_FIRST_KEY=has_first,
            HAS_PADDING=has_pad,
            REVERSED_RB=False,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=nw_fwd,
            num_stages=2,
        )
        ctx.save_for_backward(
            q_c,
            k_c,
            v_c,
            rb_c,
            sinks_3d,
            out,
            lse,
            fk_c if has_first else None,
            doc_end.contiguous() if doc_end is not None else None,
            vk_c if has_pad else None,
        )
        ctx.sinks_shape = sinks.shape
        ctx.sinks_is_bsh = sinks_is_bsh
        ctx.sinks_strides = (ssb, ssh, sss)
        ctx.scaling = float(scaling)
        ctx.sliding_window = sliding_window
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q_c, k_c, v_c, rb_c, sinks_3d, out, lse, fk_c, de_c, vk_c = ctx.saved_tensors
        batch, num_heads, seq_len, head_dim = q_c.shape
        num_kv_heads = k_c.shape[1]
        group_size = num_heads // num_kv_heads
        extent = rb_c.shape[-1]
        do_c = dout if dout.is_contiguous() else dout.contiguous()
        need_q, need_k, need_v, need_rb, need_sink = ctx.needs_input_grad[:5]
        has_first = fk_c is not None
        has_doc_end = de_c is not None
        has_pad = vk_c is not None
        is_sliding = ctx.sliding_window is not None
        win_val = int(ctx.sliding_window) if is_sliding else 1
        qk_scale_log2 = ctx.scaling * 1.4426950408889634

        delta = torch.empty((batch, num_heads, seq_len), device=q_c.device, dtype=torch.float32)
        dsinks_3d = torch.empty_like(sinks_3d) if need_sink else sinks_3d
        ssb, ssh, sss = ctx.sinks_strides
        sdsb, sdsh, sdss = (
            (dsinks_3d.stride(0), dsinks_3d.stride(2), dsinks_3d.stride(1))
            if ctx.sinks_is_bsh
            else (dsinks_3d.stride(0), dsinks_3d.stride(1), dsinks_3d.stride(2))
        )
        _inkling2_attn_bwd_prep_kernel[(triton.cdiv(seq_len, 64), batch * num_heads)](
            out,
            do_c,
            lse,
            sinks_3d,
            delta,
            dsinks_3d,
            seq_len,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            do_c.stride(0),
            do_c.stride(1),
            do_c.stride(2),
            lse.stride(0),
            lse.stride(1),
            ssb,
            ssh,
            sss,
            delta.stride(0),
            delta.stride(1),
            sdsb,
            sdsh,
            sdss,
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            WRITE_DSINK=need_sink,
            BLOCK_M=64,
            num_warps=4,
        )
        fk_arg = fk_c if has_first else q_c
        de_arg = de_c if has_doc_end else q_c
        vk_arg = vk_c if has_pad else q_c
        dk = torch.empty_like(k_c) if (need_k or need_v) else None
        dv = torch.empty_like(v_c) if (need_k or need_v) else None
        if need_k or need_v:
            _inkling2_attn_bwd_dkv_kernel[(triton.cdiv(seq_len, 64), batch * num_kv_heads)](
                q_c,
                k_c,
                v_c,
                rb_c,
                do_c,
                lse,
                delta,
                fk_arg,
                de_arg,
                vk_arg,
                dk,
                dv,
                seq_len,
                0,
                seq_len,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                rb_c.stride(0),
                rb_c.stride(1),
                rb_c.stride(2),
                do_c.stride(0),
                do_c.stride(1),
                do_c.stride(2),
                lse.stride(0),
                lse.stride(1),
                delta.stride(0),
                delta.stride(1),
                fk_arg.stride(0) if has_first else 0,
                de_arg.stride(0) if has_doc_end else 0,
                vk_arg.stride(0) if has_pad else 0,
                dk.stride(0),
                dk.stride(1),
                dk.stride(2),
                dv.stride(0),
                dv.stride(1),
                dv.stride(2),
                ctx.scaling,
                qk_scale_log2,
                NUM_KV_HEADS=num_kv_heads,
                GROUP_SIZE=group_size,
                HEAD_DIM=head_dim,
                EXTENT=extent,
                WINDOW=win_val,
                IS_SLIDING=is_sliding,
                HAS_FIRST_KEY=has_first,
                HAS_PADDING=has_pad,
                ACCUMULATE=False,
                REVERSED_RB=False,
                BLOCK_M=64,
                BLOCK_N=64,
                HAS_DOC_END=has_doc_end,
                num_warps=4,
                num_stages=2,
            )
        dq = torch.empty_like(q_c) if (need_q or need_rb) else None
        drb = torch.zeros((batch, num_heads, seq_len, extent), device=q_c.device, dtype=rb_c.dtype) if need_rb else rb_c
        if need_q or need_rb:
            _inkling2_attn_bwd_dq_dbias_kernel[(triton.cdiv(seq_len, 64), batch * num_heads)](
                q_c,
                k_c,
                v_c,
                rb_c,
                do_c,
                lse,
                delta,
                fk_arg,
                vk_arg,
                dq,
                drb,
                seq_len,
                0,
                seq_len,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                rb_c.stride(0),
                rb_c.stride(1),
                rb_c.stride(2),
                do_c.stride(0),
                do_c.stride(1),
                do_c.stride(2),
                lse.stride(0),
                lse.stride(1),
                delta.stride(0),
                delta.stride(1),
                fk_arg.stride(0) if has_first else 0,
                vk_arg.stride(0) if has_pad else 0,
                dq.stride(0),
                dq.stride(1),
                dq.stride(2),
                drb.stride(0),
                drb.stride(1),
                drb.stride(2),
                ctx.scaling,
                qk_scale_log2,
                NUM_HEADS=num_heads,
                GROUP_SIZE=group_size,
                HEAD_DIM=head_dim,
                EXTENT=extent,
                WINDOW=win_val,
                IS_SLIDING=is_sliding,
                HAS_FIRST_KEY=has_first,
                HAS_PADDING=has_pad,
                WRITE_DBIAS=need_rb,
                REVERSED_RB=False,
                BLOCK_M=64,
                BLOCK_N=64,
                num_warps=4,
                num_stages=2,
            )
        return (
            dq if need_q else None,
            dk if need_k else None,
            dv if need_v else None,
            drb if need_rb else None,
            dsinks_3d.view(ctx.sinks_shape) if need_sink else None,
            None,
            None,
            None,
            None,
            None,
        )


def inkling2_triton_relative_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pos_bias: torch.Tensor,
    sinks: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    scaling: float,
    sliding_window: int | None,
) -> torch.Tensor:
    """Triton FlashAttention over precomputed ``pos_bias [B, H, Q, extent]``, returning contiguous ``[B, S, H, D]``."""
    batch, _, seq_len, _ = q.shape
    first_key = _cached_first_key(position_ids, sliding_window, batch, seq_len, q.device)
    doc_end = _cached_doc_end(position_ids, batch, seq_len, q.device)
    valid_kv = attention_mask.bool().to(torch.int8) if attention_mask is not None else None
    return _Inkling2RelativeAttnPrecomputed.apply(
        q, k, v, pos_bias, sinks, first_key, doc_end, valid_kv, float(scaling), sliding_window
    )


def warm_inkling2_triton_attention(
    device: torch.device,
    dtype: torch.dtype,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    d_rel: int,
    extent: int,
    scaling: float,
) -> None:
    """Compile sliding and full Hopper Triton FlashAttention variants at load."""
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16) or head_dim not in (64, 128):
        return
    seq = 128
    q = torch.zeros((1, num_heads, seq, head_dim), device=device, dtype=dtype, requires_grad=True)
    k = torch.zeros((1, num_kv_heads, seq, head_dim), device=device, dtype=dtype, requires_grad=True)
    v = torch.zeros((1, num_kv_heads, seq, head_dim), device=device, dtype=dtype, requires_grad=True)
    rs = torch.zeros((1, seq, num_heads, d_rel), device=device, dtype=dtype, requires_grad=True)
    rp = torch.zeros((d_rel, extent), device=device, dtype=dtype)
    sinks = torch.zeros((1, seq, num_heads), device=device, dtype=dtype, requires_grad=True)
    for win in (extent, None):
        out = inkling2_triton_relative_attention_compact(
            q, k, v, rs, rp, sinks, attention_mask=None, position_ids=None, scaling=scaling, sliding_window=win
        )
        out.sum().backward()
        pos_doc = torch.arange(seq, device=device).unsqueeze(0)
        out2 = inkling2_triton_relative_attention_compact(
            q, k, v, rs, rp, sinks, attention_mask=None, position_ids=pos_doc, scaling=scaling, sliding_window=win
        )
        out2.sum().backward()
