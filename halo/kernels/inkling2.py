"""Fused 128-bit vectorized Triton kernels for Inkling 2 and Inkling-2-Mini: block/message attention residuals,
RMSNorm, static and dynamic causal short convolutions, exact fp32 message gates, fused head norm + transpose,
sigmoid output gating, dropout-free shared-input LoRA projections, and sigmoid biased top-k routing."""

from __future__ import annotations

import math
import os
import weakref

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh as tl_tanh

from halo.kernels.sm90_inkling2_fused import can_use_cuda_bar_2304
from halo.kernels.sm90_inkling2_fused import get_fused_ext as _get_ink2_fused_ext

_BAR_BLOCK_H = 256
_MAX_TUPLE_BLOCKS = 4
_packed_base_w_cache: dict[tuple[int, ...], tuple[tuple[weakref.ref[torch.Tensor], ...], tuple[int, ...], tuple[int, ...], torch.Tensor]] = {}


# ---------------------------------------------------------------------------
# 1. Block & Message Attention Residual (zero-cat, mixed-dtype, exact fp32)
# ---------------------------------------------------------------------------


@triton.jit
def _load_bar_row(
    k: tl.constexpr,
    row,
    cols,
    col_mask,
    b0_ptr,
    b1_ptr,
    b2_ptr,
    b3_ptr,
    p_ptr,
    sb0,
    sb1,
    sb2,
    sb3,
    sp,
    N_BLOCKS: tl.constexpr,
    FULL_TILE: tl.constexpr,
):
    if k == N_BLOCKS:
        ptr = p_ptr + row * sp + cols
    elif k == 0:
        ptr = b0_ptr + row * sb0 + cols
    elif k == 1:
        ptr = b1_ptr + row * sb1 + cols
    elif k == 2:
        ptr = b2_ptr + row * sb2 + cols
    else:
        ptr = b3_ptr + row * sb3 + cols
    if FULL_TILE:
        return tl.load(ptr).to(tl.float32)
    return tl.load(ptr, mask=col_mask, other=0.0).to(tl.float32)


@triton.jit
def _store_bar_row(
    k: tl.constexpr,
    row,
    cols,
    col_mask,
    val,
    db0_ptr,
    db1_ptr,
    db2_ptr,
    db3_ptr,
    dp_ptr,
    sdb0,
    sdb1,
    sdb2,
    sdb3,
    sdp,
    N_BLOCKS: tl.constexpr,
    FULL_TILE: tl.constexpr,
):
    if k == N_BLOCKS:
        ptr = dp_ptr + row * sdp + cols
    elif k == 0:
        ptr = db0_ptr + row * sdb0 + cols
    elif k == 1:
        ptr = db1_ptr + row * sdb1 + cols
    elif k == 2:
        ptr = db2_ptr + row * sdb2 + cols
    else:
        ptr = db3_ptr + row * sdb3 + cols
    if FULL_TILE:
        tl.store(ptr, val)
    else:
        tl.store(ptr, val, mask=col_mask)


@triton.jit
def _softmax5(l0, l1, l2, l3, l4, TOTAL_K: tl.constexpr):
    """Exact register-only softmax over TOTAL_K <= 5 scalars (zero shared/global traffic or extra bar.sync)."""
    ninf = -float("inf")
    a0 = l0
    a1 = l1 if TOTAL_K > 1 else ninf
    a2 = l2 if TOTAL_K > 2 else ninf
    a3 = l3 if TOTAL_K > 3 else ninf
    a4 = l4 if TOTAL_K > 4 else ninf
    m = tl.maximum(tl.maximum(tl.maximum(a0, a1), tl.maximum(a2, a3)), a4)
    e0 = tl.exp(a0 - m)
    e1 = tl.exp(a1 - m) if TOTAL_K > 1 else 0.0
    e2 = tl.exp(a2 - m) if TOTAL_K > 2 else 0.0
    e3 = tl.exp(a3 - m) if TOTAL_K > 3 else 0.0
    e4 = tl.exp(a4 - m) if TOTAL_K > 4 else 0.0
    inv = 1.0 / (e0 + e1 + e2 + e3 + e4)
    return e0 * inv, e1 * inv, e2 * inv, e3 * inv, e4 * inv


@triton.jit
def _store5(ptr, v0, v1, v2, v3, v4, TOTAL_K: tl.constexpr):
    tl.store(ptr, v0)
    if TOTAL_K > 1:
        tl.store(ptr + 1, v1)
    if TOTAL_K > 2:
        tl.store(ptr + 2, v2)
    if TOTAL_K > 3:
        tl.store(ptr + 3, v3)
    if TOTAL_K > 4:
        tl.store(ptr + 4, v4)


@triton.jit
def _load5(ptr, TOTAL_K: tl.constexpr):
    v0 = tl.load(ptr)
    v1 = tl.load(ptr + 1) if TOTAL_K > 1 else 0.0
    v2 = tl.load(ptr + 2) if TOTAL_K > 2 else 0.0
    v3 = tl.load(ptr + 3) if TOTAL_K > 3 else 0.0
    v4 = tl.load(ptr + 4) if TOTAL_K > 4 else 0.0
    return v0, v1, v2, v3, v4


@triton.jit
def _pick5(k: tl.constexpr, v0, v1, v2, v3, v4):
    if k == 0:
        return v0
    if k == 1:
        return v1
    if k == 2:
        return v2
    if k == 3:
        return v3
    return v4


@triton.jit(do_not_specialize=["n_rows"])
def _block_attn_res_fwd_kernel(
    b0_ptr,
    b1_ptr,
    b2_ptr,
    b3_ptr,
    p_ptr,
    q_ptr,
    out0_ptr,
    out1_ptr,
    out2_ptr,
    out3_ptr,
    rstd_ptr,
    w_ptr,
    n_rows,
    sb0,
    sb1,
    sb2,
    sb3,
    sp,
    sq,
    so_r,
    eps,
    inv_sqrt_h,
    H: tl.constexpr,
    N_BLOCKS: tl.constexpr,
    N_QUERIES: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    EXACT_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    TOTAL_K: tl.constexpr = N_BLOCKS + 1
    lane = tl.arange(0, BLOCK_H)
    rstd_row = rstd_ptr + row * TOTAL_K
    w_row = w_ptr + row * (N_QUERIES * TOTAL_K)

    # Pass 1: single load of each input vector to compute both rstd[k] and raw dot(x_k, query_q) in pure scalar
    # registers (zero cross-warp global store->load hazards, zero extra reduction barriers).
    r0, r1, r2, r3, r4 = 0.0, 0.0, 0.0, 0.0, 0.0
    l00, l01, l02, l03, l04 = 0.0, 0.0, 0.0, 0.0, 0.0
    l10, l11, l12, l13, l14 = 0.0, 0.0, 0.0, 0.0, 0.0
    l20, l21, l22, l23, l24 = 0.0, 0.0, 0.0, 0.0, 0.0
    l30, l31, l32, l33, l34 = 0.0, 0.0, 0.0, 0.0, 0.0

    n_full: tl.constexpr = (H // BLOCK_H) * BLOCK_H
    for k in tl.static_range(TOTAL_K):
        ss = tl.zeros((BLOCK_H,), dtype=tl.float32)
        d0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        d1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        d2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        d3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for off in range(0, n_full, BLOCK_H):
            cols = off + lane
            cmask = cols < H
            x = _load_bar_row(
                k, row, cols, cmask, b0_ptr, b1_ptr, b2_ptr, b3_ptr, p_ptr, sb0, sb1, sb2, sb3, sp, N_BLOCKS, True
            )
            ss += x * x
            d0 += x * tl.load(q_ptr + cols).to(tl.float32)
            if N_QUERIES >= 2:
                d1 += x * tl.load(q_ptr + sq + cols).to(tl.float32)
            if N_QUERIES >= 3:
                d2 += x * tl.load(q_ptr + 2 * sq + cols).to(tl.float32)
            if N_QUERIES >= 4:
                d3 += x * tl.load(q_ptr + 3 * sq + cols).to(tl.float32)
        if not EXACT_H:
            cols = n_full + lane
            cmask = cols < H
            x = _load_bar_row(
                k, row, cols, cmask, b0_ptr, b1_ptr, b2_ptr, b3_ptr, p_ptr, sb0, sb1, sb2, sb3, sp, N_BLOCKS, False
            )
            ss += x * x
            d0 += x * tl.load(q_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
            if N_QUERIES >= 2:
                d1 += x * tl.load(q_ptr + sq + cols, mask=cmask, other=0.0).to(tl.float32)
            if N_QUERIES >= 3:
                d2 += x * tl.load(q_ptr + 2 * sq + cols, mask=cmask, other=0.0).to(tl.float32)
            if N_QUERIES >= 4:
                d3 += x * tl.load(q_ptr + 3 * sq + cols, mask=cmask, other=0.0).to(tl.float32)
        rk = tl.rsqrt(tl.sum(ss, axis=0) / H + eps)
        sk = rk * inv_sqrt_h
        s0 = tl.sum(d0, axis=0) * sk
        s1 = tl.sum(d1, axis=0) * sk if N_QUERIES >= 2 else 0.0
        s2 = tl.sum(d2, axis=0) * sk if N_QUERIES >= 3 else 0.0
        s3 = tl.sum(d3, axis=0) * sk if N_QUERIES >= 4 else 0.0
        if k == 0:
            r0, l00, l10, l20, l30 = rk, s0, s1, s2, s3
        elif k == 1:
            r1, l01, l11, l21, l31 = rk, s0, s1, s2, s3
        elif k == 2:
            r2, l02, l12, l22, l32 = rk, s0, s1, s2, s3
        elif k == 3:
            r3, l03, l13, l23, l33 = rk, s0, s1, s2, s3
        else:
            r4, l04, l14, l24, l34 = rk, s0, s1, s2, s3

    _store5(rstd_row, r0, r1, r2, r3, r4, TOTAL_K)
    w00, w01, w02, w03, w04 = _softmax5(l00, l01, l02, l03, l04, TOTAL_K)
    _store5(w_row, w00, w01, w02, w03, w04, TOTAL_K)
    c00, c01, c02, c03, c04 = w00 * r0, w01 * r1, w02 * r2, w03 * r3, w04 * r4
    c10, c11, c12, c13, c14 = 0.0, 0.0, 0.0, 0.0, 0.0
    c20, c21, c22, c23, c24 = 0.0, 0.0, 0.0, 0.0, 0.0
    c30, c31, c32, c33, c34 = 0.0, 0.0, 0.0, 0.0, 0.0
    if N_QUERIES >= 2:
        w10, w11, w12, w13, w14 = _softmax5(l10, l11, l12, l13, l14, TOTAL_K)
        _store5(w_row + TOTAL_K, w10, w11, w12, w13, w14, TOTAL_K)
        c10, c11, c12, c13, c14 = w10 * r0, w11 * r1, w12 * r2, w13 * r3, w14 * r4
    if N_QUERIES >= 3:
        w20, w21, w22, w23, w24 = _softmax5(l20, l21, l22, l23, l24, TOTAL_K)
        _store5(w_row + 2 * TOTAL_K, w20, w21, w22, w23, w24, TOTAL_K)
        c20, c21, c22, c23, c24 = w20 * r0, w21 * r1, w22 * r2, w23 * r3, w24 * r4
    if N_QUERIES >= 4:
        w30, w31, w32, w33, w34 = _softmax5(l30, l31, l32, l33, l34, TOTAL_K)
        _store5(w_row + 3 * TOTAL_K, w30, w31, w32, w33, w34, TOTAL_K)
        c30, c31, c32, c33, c34 = w30 * r0, w31 * r1, w32 * r2, w33 * r3, w34 * r4

    # Pass 2: accumulate all Q outputs per hidden tile using fused (w[q, k] * rstd[k]) scalar weights.
    for off in range(0, n_full, BLOCK_H):
        cols = off + lane
        cmask = cols < H
        o0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        o1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        o2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        o3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in tl.static_range(TOTAL_K):
            x = _load_bar_row(
                k, row, cols, cmask, b0_ptr, b1_ptr, b2_ptr, b3_ptr, p_ptr, sb0, sb1, sb2, sb3, sp, N_BLOCKS, True
            )
            o0 += _pick5(k, c00, c01, c02, c03, c04) * x
            if N_QUERIES >= 2:
                o1 += _pick5(k, c10, c11, c12, c13, c14) * x
            if N_QUERIES >= 3:
                o2 += _pick5(k, c20, c21, c22, c23, c24) * x
            if N_QUERIES >= 4:
                o3 += _pick5(k, c30, c31, c32, c33, c34) * x
        tl.store(out0_ptr + row * so_r + cols, o0)
        if N_QUERIES >= 2:
            tl.store(out1_ptr + row * so_r + cols, o1)
        if N_QUERIES >= 3:
            tl.store(out2_ptr + row * so_r + cols, o2)
        if N_QUERIES >= 4:
            tl.store(out3_ptr + row * so_r + cols, o3)
    if not EXACT_H:
        cols = n_full + lane
        cmask = cols < H
        o0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        o1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        o2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        o3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in tl.static_range(TOTAL_K):
            x = _load_bar_row(
                k, row, cols, cmask, b0_ptr, b1_ptr, b2_ptr, b3_ptr, p_ptr, sb0, sb1, sb2, sb3, sp, N_BLOCKS, False
            )
            o0 += _pick5(k, c00, c01, c02, c03, c04) * x
            if N_QUERIES >= 2:
                o1 += _pick5(k, c10, c11, c12, c13, c14) * x
            if N_QUERIES >= 3:
                o2 += _pick5(k, c20, c21, c22, c23, c24) * x
            if N_QUERIES >= 4:
                o3 += _pick5(k, c30, c31, c32, c33, c34) * x
        tl.store(out0_ptr + row * so_r + cols, o0, mask=cmask)
        if N_QUERIES >= 2:
            tl.store(out1_ptr + row * so_r + cols, o1, mask=cmask)
        if N_QUERIES >= 3:
            tl.store(out2_ptr + row * so_r + cols, o2, mask=cmask)
        if N_QUERIES >= 4:
            tl.store(out3_ptr + row * so_r + cols, o3, mask=cmask)


@triton.jit(do_not_specialize=["n_rows"])
def _block_attn_res_bwd_kernel(
    b0_ptr,
    b1_ptr,
    b2_ptr,
    b3_ptr,
    p_ptr,
    q_ptr,
    do0_ptr,
    do1_ptr,
    do2_ptr,
    do3_ptr,
    rstd_ptr,
    w_ptr,
    db0_ptr,
    db1_ptr,
    db2_ptr,
    db3_ptr,
    dp_ptr,
    dlogit_ptr,
    n_rows,
    sb0,
    sb1,
    sb2,
    sb3,
    sp,
    sq,
    sdo_r,
    sdb0,
    sdb1,
    sdb2,
    sdb3,
    sdp,
    inv_sqrt_h,
    H: tl.constexpr,
    N_BLOCKS: tl.constexpr,
    N_QUERIES: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    EXACT_H: tl.constexpr,
    WRITE_DB0: tl.constexpr,
    WRITE_DB1: tl.constexpr,
    WRITE_DB2: tl.constexpr,
    WRITE_DB3: tl.constexpr,
    WRITE_DP: tl.constexpr,
    WRITE_DLOGIT: tl.constexpr,
    HAS_DO0: tl.constexpr = True,
    HAS_DO1: tl.constexpr = True,
    HAS_DO2: tl.constexpr = True,
    HAS_DO3: tl.constexpr = True,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    TOTAL_K: tl.constexpr = N_BLOCKS + 1
    lane = tl.arange(0, BLOCK_H)
    rstd_row = rstd_ptr + row * TOTAL_K
    w_row = w_ptr + row * (N_QUERIES * TOTAL_K)
    dl_row = dlogit_ptr + row * (N_QUERIES * TOTAL_K)

    # Pass 1: unscaled dot(x_k, dout_q) and dot(x_k, query_q) in pure scalar registers (zero scratch, zero bar.sync).
    r0, r1, r2, r3, r4 = _load5(rstd_row, TOTAL_K)
    w00, w01, w02, w03, w04 = _load5(w_row, TOTAL_K)
    w10, w11, w12, w13, w14 = 0.0, 0.0, 0.0, 0.0, 0.0
    w20, w21, w22, w23, w24 = 0.0, 0.0, 0.0, 0.0, 0.0
    w30, w31, w32, w33, w34 = 0.0, 0.0, 0.0, 0.0, 0.0
    if N_QUERIES >= 2:
        w10, w11, w12, w13, w14 = _load5(w_row + TOTAL_K, TOTAL_K)
    if N_QUERIES >= 3:
        w20, w21, w22, w23, w24 = _load5(w_row + 2 * TOTAL_K, TOTAL_K)
    if N_QUERIES >= 4:
        w30, w31, w32, w33, w34 = _load5(w_row + 3 * TOTAL_K, TOTAL_K)

    u00, u01, u02, u03, u04 = 0.0, 0.0, 0.0, 0.0, 0.0
    u10, u11, u12, u13, u14 = 0.0, 0.0, 0.0, 0.0, 0.0
    u20, u21, u22, u23, u24 = 0.0, 0.0, 0.0, 0.0, 0.0
    u30, u31, u32, u33, u34 = 0.0, 0.0, 0.0, 0.0, 0.0
    c00, c01, c02, c03, c04 = 0.0, 0.0, 0.0, 0.0, 0.0
    c10, c11, c12, c13, c14 = 0.0, 0.0, 0.0, 0.0, 0.0
    c20, c21, c22, c23, c24 = 0.0, 0.0, 0.0, 0.0, 0.0
    c30, c31, c32, c33, c34 = 0.0, 0.0, 0.0, 0.0, 0.0

    n_full: tl.constexpr = (H // BLOCK_H) * BLOCK_H
    for k in tl.static_range(TOTAL_K):
        u0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        u1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        u2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        u3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        c0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        c1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        c2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        c3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for off in range(0, n_full, BLOCK_H):
            cols = off + lane
            cmask = cols < H
            x = _load_bar_row(
                k, row, cols, cmask, b0_ptr, b1_ptr, b2_ptr, b3_ptr, p_ptr, sb0, sb1, sb2, sb3, sp, N_BLOCKS, True
            )
            if HAS_DO0:
                u0 += x * tl.load(do0_ptr + row * sdo_r + cols).to(tl.float32)
            c0 += x * tl.load(q_ptr + cols).to(tl.float32)
            if N_QUERIES >= 2:
                if HAS_DO1:
                    u1 += x * tl.load(do1_ptr + row * sdo_r + cols).to(tl.float32)
                c1 += x * tl.load(q_ptr + sq + cols).to(tl.float32)
            if N_QUERIES >= 3:
                if HAS_DO2:
                    u2 += x * tl.load(do2_ptr + row * sdo_r + cols).to(tl.float32)
                c2 += x * tl.load(q_ptr + 2 * sq + cols).to(tl.float32)
            if N_QUERIES >= 4:
                if HAS_DO3:
                    u3 += x * tl.load(do3_ptr + row * sdo_r + cols).to(tl.float32)
                c3 += x * tl.load(q_ptr + 3 * sq + cols).to(tl.float32)
        if not EXACT_H:
            cols = n_full + lane
            cmask = cols < H
            x = _load_bar_row(
                k, row, cols, cmask, b0_ptr, b1_ptr, b2_ptr, b3_ptr, p_ptr, sb0, sb1, sb2, sb3, sp, N_BLOCKS, False
            )
            if HAS_DO0:
                u0 += x * tl.load(do0_ptr + row * sdo_r + cols, mask=cmask, other=0.0).to(tl.float32)
            c0 += x * tl.load(q_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
            if N_QUERIES >= 2:
                if HAS_DO1:
                    u1 += x * tl.load(do1_ptr + row * sdo_r + cols, mask=cmask, other=0.0).to(tl.float32)
                c1 += x * tl.load(q_ptr + sq + cols, mask=cmask, other=0.0).to(tl.float32)
            if N_QUERIES >= 3:
                if HAS_DO2:
                    u2 += x * tl.load(do2_ptr + row * sdo_r + cols, mask=cmask, other=0.0).to(tl.float32)
                c2 += x * tl.load(q_ptr + 2 * sq + cols, mask=cmask, other=0.0).to(tl.float32)
            if N_QUERIES >= 4:
                if HAS_DO3:
                    u3 += x * tl.load(do3_ptr + row * sdo_r + cols, mask=cmask, other=0.0).to(tl.float32)
                c3 += x * tl.load(q_ptr + 3 * sq + cols, mask=cmask, other=0.0).to(tl.float32)
        su0, sc0 = tl.sum(u0, axis=0), tl.sum(c0, axis=0)
        su1 = tl.sum(u1, axis=0) if N_QUERIES >= 2 else 0.0
        sc1 = tl.sum(c1, axis=0) if N_QUERIES >= 2 else 0.0
        su2 = tl.sum(u2, axis=0) if N_QUERIES >= 3 else 0.0
        sc2 = tl.sum(c2, axis=0) if N_QUERIES >= 3 else 0.0
        su3 = tl.sum(u3, axis=0) if N_QUERIES >= 4 else 0.0
        sc3 = tl.sum(c3, axis=0) if N_QUERIES >= 4 else 0.0
        if k == 0:
            u00, c00, u10, c10, u20, c20, u30, c30 = su0, sc0, su1, sc1, su2, sc2, su3, sc3
        elif k == 1:
            u01, c01, u11, c11, u21, c21, u31, c31 = su0, sc0, su1, sc1, su2, sc2, su3, sc3
        elif k == 2:
            u02, c02, u12, c12, u22, c22, u32, c32 = su0, sc0, su1, sc1, su2, sc2, su3, sc3
        elif k == 3:
            u03, c03, u13, c13, u23, c23, u33, c33 = su0, sc0, su1, sc1, su2, sc2, su3, sc3
        else:
            u04, c04, u14, c14, u24, c24, u34, c34 = su0, sc0, su1, sc1, su2, sc2, su3, sc3

    # Softmax backward in pure scalars: dlogit[q, k] = w[q, k] * (dw[q, k] - sum_j w[q, j] * dw[q, j]) * inv_sqrt_h.
    dw00, dw01, dw02, dw03, dw04 = u00 * r0, u01 * r1, u02 * r2, u03 * r3, u04 * r4
    avg0 = w00 * dw00 + w01 * dw01 + w02 * dw02 + w03 * dw03 + w04 * dw04
    l00 = w00 * (dw00 - avg0) * inv_sqrt_h
    l01 = w01 * (dw01 - avg0) * inv_sqrt_h
    l02 = w02 * (dw02 - avg0) * inv_sqrt_h
    l03 = w03 * (dw03 - avg0) * inv_sqrt_h
    l04 = w04 * (dw04 - avg0) * inv_sqrt_h
    dt0 = w00 * u00 + l00 * c00
    dt1 = w01 * u01 + l01 * c01
    dt2 = w02 * u02 + l02 * c02
    dt3 = w03 * u03 + l03 * c03
    dt4 = w04 * u04 + l04 * c04
    if WRITE_DLOGIT:
        _store5(dl_row, l00, l01, l02, l03, l04, TOTAL_K)

    l10, l11, l12, l13, l14 = 0.0, 0.0, 0.0, 0.0, 0.0
    if N_QUERIES >= 2:
        dw10, dw11, dw12, dw13, dw14 = u10 * r0, u11 * r1, u12 * r2, u13 * r3, u14 * r4
        avg1 = w10 * dw10 + w11 * dw11 + w12 * dw12 + w13 * dw13 + w14 * dw14
        l10 = w10 * (dw10 - avg1) * inv_sqrt_h
        l11 = w11 * (dw11 - avg1) * inv_sqrt_h
        l12 = w12 * (dw12 - avg1) * inv_sqrt_h
        l13 = w13 * (dw13 - avg1) * inv_sqrt_h
        l14 = w14 * (dw14 - avg1) * inv_sqrt_h
        dt0 += w10 * u10 + l10 * c10
        dt1 += w11 * u11 + l11 * c11
        dt2 += w12 * u12 + l12 * c12
        dt3 += w13 * u13 + l13 * c13
        dt4 += w14 * u14 + l14 * c14
        if WRITE_DLOGIT:
            _store5(dl_row + TOTAL_K, l10, l11, l12, l13, l14, TOTAL_K)

    l20, l21, l22, l23, l24 = 0.0, 0.0, 0.0, 0.0, 0.0
    if N_QUERIES >= 3:
        dw20, dw21, dw22, dw23, dw24 = u20 * r0, u21 * r1, u22 * r2, u23 * r3, u24 * r4
        avg2 = w20 * dw20 + w21 * dw21 + w22 * dw22 + w23 * dw23 + w24 * dw24
        l20 = w20 * (dw20 - avg2) * inv_sqrt_h
        l21 = w21 * (dw21 - avg2) * inv_sqrt_h
        l22 = w22 * (dw22 - avg2) * inv_sqrt_h
        l23 = w23 * (dw23 - avg2) * inv_sqrt_h
        l24 = w24 * (dw24 - avg2) * inv_sqrt_h
        dt0 += w20 * u20 + l20 * c20
        dt1 += w21 * u21 + l21 * c21
        dt2 += w22 * u22 + l22 * c22
        dt3 += w23 * u23 + l23 * c23
        dt4 += w24 * u24 + l24 * c24
        if WRITE_DLOGIT:
            _store5(dl_row + 2 * TOTAL_K, l20, l21, l22, l23, l24, TOTAL_K)

    l30, l31, l32, l33, l34 = 0.0, 0.0, 0.0, 0.0, 0.0
    if N_QUERIES >= 4:
        dw30, dw31, dw32, dw33, dw34 = u30 * r0, u31 * r1, u32 * r2, u33 * r3, u34 * r4
        avg3 = w30 * dw30 + w31 * dw31 + w32 * dw32 + w33 * dw33 + w34 * dw34
        l30 = w30 * (dw30 - avg3) * inv_sqrt_h
        l31 = w31 * (dw31 - avg3) * inv_sqrt_h
        l32 = w32 * (dw32 - avg3) * inv_sqrt_h
        l33 = w33 * (dw33 - avg3) * inv_sqrt_h
        l34 = w34 * (dw34 - avg3) * inv_sqrt_h
        dt0 += w30 * u30 + l30 * c30
        dt1 += w31 * u31 + l31 * c31
        dt2 += w32 * u32 + l32 * c32
        dt3 += w33 * u33 + l33 * c33
        dt4 += w34 * u34 + l34 * c34
        if WRITE_DLOGIT:
            _store5(dl_row + 3 * TOTAL_K, l30, l31, l32, l33, l34, TOTAL_K)

    # Pass 2: unweighted RMSNorm backward for each k that needs a gradient.
    for k in tl.static_range(TOTAL_K):
        write_k = (
            (k == N_BLOCKS and WRITE_DP)
            or (k == 0 and N_BLOCKS > 0 and WRITE_DB0)
            or (k == 1 and N_BLOCKS > 1 and WRITE_DB1)
            or (k == 2 and N_BLOCKS > 2 and WRITE_DB2)
            or (k == 3 and N_BLOCKS > 3 and WRITE_DB3)
        )
        if write_k:
            rk = _pick5(k, r0, r1, r2, r3, r4)
            w0 = _pick5(k, w00, w01, w02, w03, w04)
            l0 = _pick5(k, l00, l01, l02, l03, l04)
            dot_k = _pick5(k, dt0, dt1, dt2, dt3, dt4)
            w1 = _pick5(k, w10, w11, w12, w13, w14)
            l1 = _pick5(k, l10, l11, l12, l13, l14)
            w2 = _pick5(k, w20, w21, w22, w23, w24)
            l2 = _pick5(k, l20, l21, l22, l23, l24)
            w3 = _pick5(k, w30, w31, w32, w33, w34)
            l3 = _pick5(k, l30, l31, l32, l33, l34)
            coeff = (rk * rk / H) * dot_k
            for off in range(0, n_full, BLOCK_H):
                cols = off + lane
                cmask = cols < H
                x = _load_bar_row(
                    k, row, cols, cmask, b0_ptr, b1_ptr, b2_ptr, b3_ptr, p_ptr, sb0, sb1, sb2, sb3, sp, N_BLOCKS, True
                )
                gk = l0 * tl.load(q_ptr + cols).to(tl.float32)
                if HAS_DO0:
                    gk += w0 * tl.load(do0_ptr + row * sdo_r + cols).to(tl.float32)
                if N_QUERIES >= 2:
                    gk += l1 * tl.load(q_ptr + sq + cols).to(tl.float32)
                    if HAS_DO1:
                        gk += w1 * tl.load(do1_ptr + row * sdo_r + cols).to(tl.float32)
                if N_QUERIES >= 3:
                    gk += l2 * tl.load(q_ptr + 2 * sq + cols).to(tl.float32)
                    if HAS_DO2:
                        gk += w2 * tl.load(do2_ptr + row * sdo_r + cols).to(tl.float32)
                if N_QUERIES >= 4:
                    gk += l3 * tl.load(q_ptr + 3 * sq + cols).to(tl.float32)
                    if HAS_DO3:
                        gk += w3 * tl.load(do3_ptr + row * sdo_r + cols).to(tl.float32)
                _store_bar_row(
                    k,
                    row,
                    cols,
                    cmask,
                    rk * (gk - coeff * x),
                    db0_ptr,
                    db1_ptr,
                    db2_ptr,
                    db3_ptr,
                    dp_ptr,
                    sdb0,
                    sdb1,
                    sdb2,
                    sdb3,
                    sdp,
                    N_BLOCKS,
                    True,
                )
            if not EXACT_H:
                cols = n_full + lane
                cmask = cols < H
                x = _load_bar_row(
                    k, row, cols, cmask, b0_ptr, b1_ptr, b2_ptr, b3_ptr, p_ptr, sb0, sb1, sb2, sb3, sp, N_BLOCKS, False
                )
                gk = l0 * tl.load(q_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
                if HAS_DO0:
                    gk += w0 * tl.load(do0_ptr + row * sdo_r + cols, mask=cmask, other=0.0).to(tl.float32)
                if N_QUERIES >= 2:
                    gk += l1 * tl.load(q_ptr + sq + cols, mask=cmask, other=0.0).to(tl.float32)
                    if HAS_DO1:
                        gk += w1 * tl.load(do1_ptr + row * sdo_r + cols, mask=cmask, other=0.0).to(tl.float32)
                if N_QUERIES >= 3:
                    gk += l2 * tl.load(q_ptr + 2 * sq + cols, mask=cmask, other=0.0).to(tl.float32)
                    if HAS_DO2:
                        gk += w2 * tl.load(do2_ptr + row * sdo_r + cols, mask=cmask, other=0.0).to(tl.float32)
                if N_QUERIES >= 4:
                    gk += l3 * tl.load(q_ptr + 3 * sq + cols, mask=cmask, other=0.0).to(tl.float32)
                    if HAS_DO3:
                        gk += w3 * tl.load(do3_ptr + row * sdo_r + cols, mask=cmask, other=0.0).to(tl.float32)
                _store_bar_row(
                    k,
                    row,
                    cols,
                    cmask,
                    rk * (gk - coeff * x),
                    db0_ptr,
                    db1_ptr,
                    db2_ptr,
                    db3_ptr,
                    dp_ptr,
                    sdb0,
                    sdb1,
                    sdb2,
                    sdb3,
                    sdp,
                    N_BLOCKS,
                    False,
                )


def _as_2d_rows(t: torch.Tensor, hidden: int) -> torch.Tensor:
    if t.stride(-1) != 1 or not t.is_contiguous():
        t = t.contiguous()
    return t.view(-1, hidden)


class _FusedBlockAttnRes(torch.autograd.Function):
    @staticmethod
    def forward(ctx, partial: torch.Tensor, query: torch.Tensor, eps: float, *blocks: torch.Tensor):
        orig_shape = partial.shape
        hidden = orig_shape[-1]
        n_blocks = len(blocks)
        q_orig_shape = query.shape
        q2d = query.float().contiguous().view(-1, hidden)
        n_queries = q2d.shape[0]
        p2d = _as_2d_rows(partial, hidden)
        n_rows = p2d.shape[0]
        b2d = tuple(_as_2d_rows(b, hidden) for b in blocks)
        dummy = b2d[0] if n_blocks > 0 else p2d
        b_pad = [b2d[i] if i < n_blocks else dummy for i in range(_MAX_TUPLE_BLOCKS)]

        total_k = n_blocks + 1
        k_pad = max(2, triton.next_power_of_2(total_k))
        out = torch.empty((n_queries, n_rows, hidden), device=partial.device, dtype=torch.float32)
        o_ptrs = [out[i] if i < n_queries else out[0] for i in range(4)]
        rstd = torch.empty((n_rows, total_k), device=partial.device, dtype=torch.float32)
        weights = torch.empty((n_rows, n_queries, total_k), device=partial.device, dtype=torch.float32)

        if n_rows > 0:
            _block_attn_res_fwd_kernel[(n_rows,)](
                b_pad[0],
                b_pad[1],
                b_pad[2],
                b_pad[3],
                p2d,
                q2d,
                o_ptrs[0],
                o_ptrs[1],
                o_ptrs[2],
                o_ptrs[3],
                rstd,
                weights,
                n_rows,
                b_pad[0].stride(0),
                b_pad[1].stride(0),
                b_pad[2].stride(0),
                b_pad[3].stride(0),
                p2d.stride(0),
                q2d.stride(0),
                out.stride(1),
                float(eps),
                hidden**-0.5,
                H=hidden,
                N_BLOCKS=n_blocks,
                N_QUERIES=n_queries,
                K_PAD=k_pad,
                BLOCK_H=_BAR_BLOCK_H,
                EXACT_H=(hidden % _BAR_BLOCK_H == 0),
                num_warps=4,
            )

        ctx.save_for_backward(p2d, q2d, rstd, weights, *b2d)
        ctx.orig_shape = orig_shape
        ctx.q_orig_shape = q_orig_shape
        ctx.q_dtype = query.dtype
        ctx.n_blocks = n_blocks
        ctx.n_queries = n_queries
        return out.view(n_queries, *orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        p2d, q2d, rstd, weights = saved[:4]
        b2d = saved[4:]
        n_blocks = ctx.n_blocks
        n_queries = ctx.n_queries
        orig_shape = ctx.orig_shape
        hidden = orig_shape[-1]
        n_rows = p2d.shape[0]
        total_k = n_blocks + 1
        k_pad = max(2, triton.next_power_of_2(total_k))

        need_p = ctx.needs_input_grad[0]
        need_q = ctx.needs_input_grad[1]
        need_b = [ctx.needs_input_grad[3 + i] for i in range(n_blocks)]

        grad_p = torch.empty_like(p2d) if need_p else None
        grad_b = [torch.empty_like(b2d[i]) if need_b[i] else None for i in range(n_blocks)]
        grad_q = None

        if n_rows > 0 and (need_p or need_q or any(need_b)):
            do = grad_out.float().contiguous().view(n_queries, n_rows, hidden)
            do_ptrs = [do[i] if i < n_queries else do[0] for i in range(4)]
            dummy_in = b2d[0] if n_blocks > 0 else p2d
            b_pad = [b2d[i] if i < n_blocks else dummy_in for i in range(_MAX_TUPLE_BLOCKS)]
            dummy_db = next((g for g in grad_b if g is not None), grad_p if grad_p is not None else p2d)
            db_pad = [grad_b[i] if (i < n_blocks and grad_b[i] is not None) else dummy_db for i in range(_MAX_TUPLE_BLOCKS)]
            dp_arg = grad_p if grad_p is not None else dummy_db

            dlogit = (
                torch.empty((n_rows, n_queries, total_k), device=p2d.device, dtype=torch.float32) if need_q else weights
            )
            _block_attn_res_bwd_kernel[(n_rows,)](
                b_pad[0],
                b_pad[1],
                b_pad[2],
                b_pad[3],
                p2d,
                q2d,
                do_ptrs[0],
                do_ptrs[1],
                do_ptrs[2],
                do_ptrs[3],
                rstd,
                weights,
                db_pad[0],
                db_pad[1],
                db_pad[2],
                db_pad[3],
                dp_arg,
                dlogit,
                n_rows,
                b_pad[0].stride(0),
                b_pad[1].stride(0),
                b_pad[2].stride(0),
                b_pad[3].stride(0),
                p2d.stride(0),
                q2d.stride(0),
                do.stride(1),
                db_pad[0].stride(0),
                db_pad[1].stride(0),
                db_pad[2].stride(0),
                db_pad[3].stride(0),
                dp_arg.stride(0),
                hidden**-0.5,
                H=hidden,
                N_BLOCKS=n_blocks,
                N_QUERIES=n_queries,
                K_PAD=k_pad,
                BLOCK_H=_BAR_BLOCK_H,
                EXACT_H=(hidden % _BAR_BLOCK_H == 0),
                WRITE_DB0=(n_blocks > 0 and need_b[0]),
                WRITE_DB1=(n_blocks > 1 and need_b[1]),
                WRITE_DB2=(n_blocks > 2 and need_b[2]),
                WRITE_DB3=(n_blocks > 3 and need_b[3]),
                WRITE_DP=need_p,
                WRITE_DLOGIT=need_q,
                num_warps=4,
            )
            if need_q:
                dq_acc = torch.zeros((n_queries, hidden), device=p2d.device, dtype=torch.float32)
                for k in range(total_k):
                    xk = p2d if k == n_blocks else b2d[k]
                    coeff = (dlogit[:, :, k] * rstd[:, k : k + 1]).t()  # [Q, T]
                    dq_acc = dq_acc + coeff @ xk.float()
                grad_q = dq_acc.view(ctx.q_orig_shape).to(ctx.q_dtype)
        elif need_q:
            grad_q = torch.zeros(ctx.q_orig_shape, device=p2d.device, dtype=ctx.q_dtype)

        return (
            grad_p.view(orig_shape) if grad_p is not None else None,
            grad_q,
            None,
            *(g.view(orig_shape) if g is not None else None for g in grad_b),
        )


class _FusedBlockAttnResTuple(torch.autograd.Function):
    """Multi-output variant writing independent ``[*orig_shape]`` fp32 tensors so saving one output (e.g.
    ``mlp_msg`` across an ``attn_only`` checkpoint) never pins sibling storages or triggers ``torch.stack`` in bwd."""

    @staticmethod
    def forward(ctx, partial: torch.Tensor, query: torch.Tensor, eps: float, *blocks: torch.Tensor):
        orig_shape = partial.shape
        hidden = orig_shape[-1]
        n_blocks = len(blocks)
        q_orig_shape = query.shape
        p2d = _as_2d_rows(partial, hidden)
        n_rows = p2d.shape[0]
        b2d = tuple(_as_2d_rows(b, hidden) for b in blocks)
        q_raw_2d = query.reshape(-1, hidden)
        if not q_raw_2d.is_contiguous():
            q_raw_2d = q_raw_2d.contiguous()
        xs_all = (*b2d, p2d)
        if hidden == 2304 and n_rows > 0 and can_use_cuda_bar_2304(xs_all, q_raw_2d):
            ext = _get_ink2_fused_ext()
            if ext is not None:
                outs, rstd, weights = ext.block_attn_res_fwd_2304(
                    list(xs_all), q_raw_2d, float(eps), hidden**-0.5
                )
                ctx.save_for_backward(p2d, q_raw_2d, rstd, weights, *b2d)
                ctx.orig_shape = orig_shape
                ctx.q_orig_shape = q_orig_shape
                ctx.q_dtype = query.dtype
                ctx.n_blocks = n_blocks
                ctx.n_queries = q_raw_2d.shape[0]
                ctx.used_cuda_bar = True
                return tuple(o.view(orig_shape) for o in outs)

        q2d = q_raw_2d.float()
        n_queries = q2d.shape[0]
        dummy = b2d[0] if n_blocks > 0 else p2d
        b_pad = [b2d[i] if i < n_blocks else dummy for i in range(_MAX_TUPLE_BLOCKS)]

        total_k = n_blocks + 1
        k_pad = max(2, triton.next_power_of_2(total_k))
        outs = [torch.empty((n_rows, hidden), device=partial.device, dtype=torch.float32) for _ in range(n_queries)]
        o_ptrs = [outs[i] if i < n_queries else outs[0] for i in range(4)]
        rstd = torch.empty((n_rows, total_k), device=partial.device, dtype=torch.float32)
        weights = torch.empty((n_rows, n_queries, total_k), device=partial.device, dtype=torch.float32)

        if n_rows > 0:
            _block_attn_res_fwd_kernel[(n_rows,)](
                b_pad[0],
                b_pad[1],
                b_pad[2],
                b_pad[3],
                p2d,
                q2d,
                o_ptrs[0],
                o_ptrs[1],
                o_ptrs[2],
                o_ptrs[3],
                rstd,
                weights,
                n_rows,
                b_pad[0].stride(0),
                b_pad[1].stride(0),
                b_pad[2].stride(0),
                b_pad[3].stride(0),
                p2d.stride(0),
                q2d.stride(0),
                outs[0].stride(0),
                float(eps),
                hidden**-0.5,
                H=hidden,
                N_BLOCKS=n_blocks,
                N_QUERIES=n_queries,
                K_PAD=k_pad,
                BLOCK_H=_BAR_BLOCK_H,
                EXACT_H=(hidden % _BAR_BLOCK_H == 0),
                num_warps=4,
            )

        ctx.save_for_backward(p2d, q2d, rstd, weights, *b2d)
        ctx.orig_shape = orig_shape
        ctx.q_orig_shape = q_orig_shape
        ctx.q_dtype = query.dtype
        ctx.n_blocks = n_blocks
        ctx.n_queries = n_queries
        ctx.used_cuda_bar = False
        return tuple(o.view(orig_shape) for o in outs)

    @staticmethod
    def backward(ctx, *grad_outs: torch.Tensor | None):
        saved = ctx.saved_tensors
        p2d, q2d, rstd, weights = saved[:4]
        b2d = saved[4:]
        n_blocks = ctx.n_blocks
        n_queries = ctx.n_queries
        orig_shape = ctx.orig_shape
        hidden = orig_shape[-1]
        n_rows = p2d.shape[0]
        total_k = n_blocks + 1
        k_pad = max(2, triton.next_power_of_2(total_k))

        need_p = ctx.needs_input_grad[0]
        need_q = ctx.needs_input_grad[1]
        need_b = [ctx.needs_input_grad[3 + i] for i in range(n_blocks)]

        grad_p = torch.empty_like(p2d) if need_p else None
        grad_b = [torch.empty_like(b2d[i]) if need_b[i] else None for i in range(n_blocks)]
        grad_q = None

        dos = [
            _as_2d_rows(g.float() if g.dtype != torch.float32 else g, hidden) if g is not None else None
            for g in grad_outs[:n_queries]
        ]
        any_do = any(d is not None for d in dos)
        if n_rows > 0 and any_do and (need_p or need_q or any(need_b)):
            if getattr(ctx, "used_cuda_bar", False) and not need_q:
                ext = _get_ink2_fused_ext()
                if ext is not None:
                    dos_c = [d if (d is None or (d.is_contiguous() and (d.data_ptr() & 15) == 0)) else d.contiguous() for d in dos]
                    ext.block_attn_res_bwd_2304(
                        [*b2d, p2d], q2d, dos_c, rstd, weights, [*grad_b, grad_p], hidden**-0.5
                    )
                    return (
                        grad_p.view(orig_shape) if grad_p is not None else None,
                        None,
                        None,
                        *(g.view(orig_shape) if g is not None else None for g in grad_b),
                    )
            first_do = next(d for d in dos if d is not None)
            do_ptrs = [dos[i] if (i < n_queries and dos[i] is not None) else first_do for i in range(4)]
            has_do = [i < n_queries and dos[i] is not None for i in range(4)]
            dummy_in = b2d[0] if n_blocks > 0 else p2d
            b_pad = [b2d[i] if i < n_blocks else dummy_in for i in range(_MAX_TUPLE_BLOCKS)]
            dummy_db = next((g for g in grad_b if g is not None), grad_p if grad_p is not None else p2d)
            db_pad = [
                grad_b[i] if (i < n_blocks and grad_b[i] is not None) else dummy_db for i in range(_MAX_TUPLE_BLOCKS)
            ]
            dp_arg = grad_p if grad_p is not None else dummy_db
            dlogit = (
                torch.empty((n_rows, n_queries, total_k), device=p2d.device, dtype=torch.float32) if need_q else weights
            )
            _block_attn_res_bwd_kernel[(n_rows,)](
                b_pad[0],
                b_pad[1],
                b_pad[2],
                b_pad[3],
                p2d,
                q2d,
                do_ptrs[0],
                do_ptrs[1],
                do_ptrs[2],
                do_ptrs[3],
                rstd,
                weights,
                db_pad[0],
                db_pad[1],
                db_pad[2],
                db_pad[3],
                dp_arg,
                dlogit,
                n_rows,
                b_pad[0].stride(0),
                b_pad[1].stride(0),
                b_pad[2].stride(0),
                b_pad[3].stride(0),
                p2d.stride(0),
                q2d.stride(0),
                first_do.stride(0),
                db_pad[0].stride(0),
                db_pad[1].stride(0),
                db_pad[2].stride(0),
                db_pad[3].stride(0),
                dp_arg.stride(0),
                hidden**-0.5,
                H=hidden,
                N_BLOCKS=n_blocks,
                N_QUERIES=n_queries,
                K_PAD=k_pad,
                BLOCK_H=_BAR_BLOCK_H,
                EXACT_H=(hidden % _BAR_BLOCK_H == 0),
                WRITE_DB0=(n_blocks > 0 and need_b[0]),
                WRITE_DB1=(n_blocks > 1 and need_b[1]),
                WRITE_DB2=(n_blocks > 2 and need_b[2]),
                WRITE_DB3=(n_blocks > 3 and need_b[3]),
                WRITE_DP=need_p,
                WRITE_DLOGIT=need_q,
                HAS_DO0=has_do[0],
                HAS_DO1=has_do[1],
                HAS_DO2=has_do[2],
                HAS_DO3=has_do[3],
                num_warps=4,
            )
            if need_q:
                dq_acc = torch.zeros((n_queries, hidden), device=p2d.device, dtype=torch.float32)
                for k in range(total_k):
                    xk = p2d if k == n_blocks else b2d[k]
                    coeff = (dlogit[:, :, k] * rstd[:, k : k + 1]).t()
                    dq_acc = dq_acc + coeff @ xk.float()
                grad_q = dq_acc.view(ctx.q_orig_shape).to(ctx.q_dtype)
        else:
            if grad_p is not None:
                grad_p.zero_()
            for g in grad_b:
                if g is not None:
                    g.zero_()
            if need_q:
                grad_q = torch.zeros(ctx.q_orig_shape, device=p2d.device, dtype=ctx.q_dtype)

        return (
            grad_p.view(orig_shape) if grad_p is not None else None,
            grad_q,
            None,
            *(g.view(orig_shape) if g is not None else None for g in grad_b),
        )


def fused_block_attn_res_tuple(
    blocks: tuple[torch.Tensor, ...],
    partial: torch.Tensor,
    query: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, ...]:
    """Return independent ``[*partial.shape]`` fp32 outputs (no ``unbind`` aliasing or backward ``torch.stack``)."""
    return _FusedBlockAttnResTuple.apply(partial, query, float(eps), *blocks)


def fused_block_attn_res(
    blocks: tuple[torch.Tensor, ...],
    partial: torch.Tensor,
    query: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused block/message attention residual over ``blocks`` (0..4 tensors of shape ``[..., H]``) plus ``partial``
    ``[..., H]`` with queries ``[Q, H]`` (or ``[H]`` for Q=1). Returns fp32 ``[Q, ..., H]``."""
    return _FusedBlockAttnRes.apply(partial, query, eps, *blocks)


def can_fuse_block_attn_res(n_blocks: int, n_queries: int, partial: torch.Tensor, blocks: tuple[torch.Tensor, ...]) -> bool:
    if not partial.is_cuda or n_blocks > _MAX_TUPLE_BLOCKS or n_queries not in (1, 2, 3, 4):
        return False
    if partial.dtype not in (torch.bfloat16, torch.float32, torch.float16):
        return False
    if n_blocks > 0:
        b_dtype = blocks[0].dtype
        if b_dtype not in (torch.bfloat16, torch.float32, torch.float16):
            return False
        if any(b.dtype != b_dtype or not b.is_cuda for b in blocks):
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Fused RMSNorm (fp32/bf16 input -> direct out_dtype write)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    sx,
    sy,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    EXACT_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    lane = tl.arange(0, BLOCK_H)
    ss = tl.zeros((BLOCK_H,), dtype=tl.float32)
    x_row = x_ptr + row * sx
    for off in range(0, H, BLOCK_H):
        cols = off + lane
        if EXACT_H or off + BLOCK_H <= H:
            x = tl.load(x_row + cols).to(tl.float32)
        else:
            x = tl.load(x_row + cols, mask=cols < H, other=0.0).to(tl.float32)
        ss += x * x
    rstd = tl.rsqrt(tl.sum(ss, axis=0) / H + eps)
    tl.store(rstd_ptr + row, rstd)
    y_row = y_ptr + row * sy
    for off in range(0, H, BLOCK_H):
        cols = off + lane
        if EXACT_H or off + BLOCK_H <= H:
            x = tl.load(x_row + cols).to(tl.float32)
            w = tl.load(w_ptr + cols).to(tl.float32)
            tl.store(y_row + cols, x * rstd * w)
        else:
            m = cols < H
            x = tl.load(x_row + cols, mask=m, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=m, other=0.0).to(tl.float32)
            tl.store(y_row + cols, x * rstd * w, mask=m)


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_bwd_dx_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    n_rows,
    sx,
    sdy,
    sdx,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    EXACT_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    lane = tl.arange(0, BLOCK_H)
    rstd = tl.load(rstd_ptr + row)
    x_row = x_ptr + row * sx
    dy_row = dy_ptr + row * sdy
    dot_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for off in range(0, H, BLOCK_H):
        cols = off + lane
        if EXACT_H or off + BLOCK_H <= H:
            x = tl.load(x_row + cols).to(tl.float32)
            w = tl.load(w_ptr + cols).to(tl.float32)
            dy = tl.load(dy_row + cols).to(tl.float32)
        else:
            m = cols < H
            x = tl.load(x_row + cols, mask=m, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=m, other=0.0).to(tl.float32)
            dy = tl.load(dy_row + cols, mask=m, other=0.0).to(tl.float32)
        dot_acc += dy * w * x
    coeff = (rstd * rstd / H) * tl.sum(dot_acc, axis=0)
    dx_row = dx_ptr + row * sdx
    for off in range(0, H, BLOCK_H):
        cols = off + lane
        if EXACT_H or off + BLOCK_H <= H:
            x = tl.load(x_row + cols).to(tl.float32)
            w = tl.load(w_ptr + cols).to(tl.float32)
            dy = tl.load(dy_row + cols).to(tl.float32)
            tl.store(dx_row + cols, rstd * (dy * w - coeff * x))
        else:
            m = cols < H
            x = tl.load(x_row + cols, mask=m, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=m, other=0.0).to(tl.float32)
            dy = tl.load(dy_row + cols, mask=m, other=0.0).to(tl.float32)
            tl.store(dx_row + cols, rstd * (dy * w - coeff * x), mask=m)


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype):
        shape = x.shape
        hidden = shape[-1]
        x2d = _as_2d_rows(x, hidden)
        w1d = weight.contiguous()
        n_rows = x2d.shape[0]
        y = torch.empty((n_rows, hidden), device=x.device, dtype=out_dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        if n_rows > 0:
            ext = (
                _get_ink2_fused_ext()
                if (
                    hidden == 2304
                    and n_rows >= 2048
                    and x2d.dtype in (torch.bfloat16, torch.float32)
                    and w1d.dtype in (torch.bfloat16, torch.float32)
                    and out_dtype in (torch.bfloat16, torch.float32)
                    and (x2d.data_ptr() & 15) == 0
                    and (x2d.stride(0) & 7) == 0
                    and (w1d.data_ptr() & 15) == 0
                    and os.environ.get("HALO_CUDA_RMS_FWD", "1") != "0"
                )
                else None
            )
            if ext is not None:
                ext.rms_norm_fwd_2304(x2d, w1d, y, rstd, float(eps))
            else:
                _rms_norm_fwd_kernel[(n_rows,)](
                    x2d,
                    w1d,
                    y,
                    rstd,
                    n_rows,
                    x2d.stride(0),
                    y.stride(0),
                    float(eps),
                    H=hidden,
                    BLOCK_H=_BAR_BLOCK_H,
                    EXACT_H=(hidden % _BAR_BLOCK_H == 0),
                    num_warps=4,
                )
        ctx.save_for_backward(x2d, w1d, rstd)
        ctx.shape = shape
        ctx.w_dtype = weight.dtype
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, w1d, rstd = ctx.saved_tensors
        hidden = ctx.shape[-1]
        n_rows = x2d.shape[0]
        dy2d = _as_2d_rows(dy, hidden)
        dx = None
        dw = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(x2d)
            if n_rows > 0:
                if (
                    hidden == 2304
                    and n_rows >= 2048
                    and x2d.is_cuda
                    and x2d.dtype in (torch.bfloat16, torch.float32)
                    and w1d.dtype in (torch.bfloat16, torch.float32)
                    and dy2d.dtype in (torch.bfloat16, torch.float32)
                    and rstd.dtype == torch.float32
                    and rstd.is_contiguous()
                    and x2d.stride(-1) == 1
                    and dy2d.stride(-1) == 1
                    and w1d.is_contiguous()
                    and (x2d.data_ptr() & 15) == 0
                    and (dy2d.data_ptr() & 15) == 0
                    and (dx.data_ptr() & 15) == 0
                    and (w1d.data_ptr() & 15) == 0
                    and (x2d.stride(0) * x2d.element_size() & 15) == 0
                    and (dy2d.stride(0) * dy2d.element_size() & 15) == 0
                    and os.environ.get("HALO_CUDA_RMS_BWD", "1") != "0"
                    and (ext := _get_ink2_fused_ext()) is not None
                ):
                    ext.rms_norm_bwd_dx_2304(x2d, w1d, dy2d, rstd, dx)
                else:
                    _rms_norm_bwd_dx_kernel[(n_rows,)](
                        x2d,
                        w1d,
                        dy2d,
                        rstd,
                        dx,
                        n_rows,
                        x2d.stride(0),
                        dy2d.stride(0),
                        dx.stride(0),
                        H=hidden,
                        BLOCK_H=_BAR_BLOCK_H,
                        EXACT_H=(hidden % _BAR_BLOCK_H == 0),
                        num_warps=4,
                    )
            dx = dx.view(ctx.shape)
        if ctx.needs_input_grad[1]:
            if n_rows > 0:
                dw = ((dy2d.float() * x2d.float()) * rstd[:, None]).sum(dim=0).to(ctx.w_dtype)
            else:
                dw = torch.zeros_like(w1d, dtype=ctx.w_dtype)
        return dx, dw, None, None


def fused_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Weighted RMSNorm ``(x * rsqrt(mean(x^2) + eps) * weight).to(out_dtype)`` in fp32 without intermediate casts."""
    target = x.dtype if out_dtype is None else out_dtype
    if not x.is_cuda or x.dtype == torch.float64 or weight.dtype == torch.float64:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
        return y.to(target)
    return _FusedRMSNorm.apply(x, weight, eps, target)


# ---------------------------------------------------------------------------
# 3. Fused Static & Dynamic Short Causal Convolution (direct [B, S, H])
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["seq_len"])
def _short_conv_fwd_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    mask_ptr,
    pos_ptr,
    res_add_ptr,
    out_ptr,
    seq_len,
    sxb,
    sxs,
    sw_c,
    sw_k,
    smb,
    spb,
    srb,
    srs,
    sob,
    sos,
    inv_scale,
    H: tl.constexpr,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    HAS_RES_ADD: tl.constexpr,
    ROUND_BF16_BEFORE_ADD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(2).to(tl.int64)
    t0 = tl.program_id(0).to(tl.int64) * BLOCK_T
    c0 = tl.program_id(1) * BLOCK_C
    cols = c0 + tl.arange(0, BLOCK_C)
    col_full = c0 + BLOCK_C <= H
    cmask = cols < H

    x_b = x_ptr + b * sxb
    o_b = out_ptr + b * sob
    bias = tl.zeros((BLOCK_C,), dtype=tl.float32)
    if HAS_BIAS:
        bias = (
            tl.load(bias_ptr + cols).to(tl.float32)
            if col_full
            else tl.load(bias_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
        )

    if K == 4:
        # Fast shift-register path: hoist the 4 tap weights once and read each x[t] only once per block.
        if col_full:
            w0 = tl.load(w_ptr + cols * sw_c + 3 * sw_k).to(tl.float32)
            w1 = tl.load(w_ptr + cols * sw_c + 2 * sw_k).to(tl.float32)
            w2 = tl.load(w_ptr + cols * sw_c + 1 * sw_k).to(tl.float32)
            w3 = tl.load(w_ptr + cols * sw_c + 0 * sw_k).to(tl.float32)
        else:
            w0 = tl.load(w_ptr + cols * sw_c + 3 * sw_k, mask=cmask, other=0.0).to(tl.float32)
            w1 = tl.load(w_ptr + cols * sw_c + 2 * sw_k, mask=cmask, other=0.0).to(tl.float32)
            w2 = tl.load(w_ptr + cols * sw_c + 1 * sw_k, mask=cmask, other=0.0).to(tl.float32)
            w3 = tl.load(w_ptr + cols * sw_c + 0 * sw_k, mask=cmask, other=0.0).to(tl.float32)

        zeros_c = tl.zeros((BLOCK_C,), dtype=tl.float32)
        cx3 = zeros_c
        if t0 >= 3:
            ok3 = True
            if HAS_MASK:
                ok3 = tl.load(mask_ptr + b * smb + (t0 - 3)) != 0
            if ok3:
                cx3 = (
                    tl.load(x_b + (t0 - 3) * sxs + cols).to(tl.float32)
                    if col_full
                    else tl.load(x_b + (t0 - 3) * sxs + cols, mask=cmask, other=0.0).to(tl.float32)
                )
        cx2 = zeros_c
        if t0 >= 2:
            ok2 = True
            if HAS_MASK:
                ok2 = tl.load(mask_ptr + b * smb + (t0 - 2)) != 0
            if ok2:
                cx2 = (
                    tl.load(x_b + (t0 - 2) * sxs + cols).to(tl.float32)
                    if col_full
                    else tl.load(x_b + (t0 - 2) * sxs + cols, mask=cmask, other=0.0).to(tl.float32)
                )
        cx1 = zeros_c
        if t0 >= 1:
            ok1 = True
            if HAS_MASK:
                ok1 = tl.load(mask_ptr + b * smb + (t0 - 1)) != 0
            if ok1:
                cx1 = (
                    tl.load(x_b + (t0 - 1) * sxs + cols).to(tl.float32)
                    if col_full
                    else tl.load(x_b + (t0 - 1) * sxs + cols, mask=cmask, other=0.0).to(tl.float32)
                )

        for dt in tl.static_range(BLOCK_T):
            t = t0 + dt
            if t < seq_len:
                if col_full:
                    x_cur = tl.load(x_b + t * sxs + cols).to(tl.float32)
                else:
                    x_cur = tl.load(x_b + t * sxs + cols, mask=cmask, other=0.0).to(tl.float32)
                if HAS_MASK:
                    keep_cur = tl.load(mask_ptr + b * smb + t) != 0
                    cx0 = tl.where(keep_cur, x_cur, zeros_c)
                else:
                    cx0 = x_cur
                if HAS_POS:
                    pos_t = tl.load(pos_ptr + b * spb + t).to(tl.int32)
                    acc = bias
                    if pos_t >= 0:
                        acc += w0 * cx0
                    if pos_t >= 1:
                        acc += w1 * cx1
                    if pos_t >= 2:
                        acc += w2 * cx2
                    if pos_t >= 3:
                        acc += w3 * cx3
                else:
                    acc = bias + w0 * cx0 + w1 * cx1 + w2 * cx2 + w3 * cx3
                y = (acc + x_cur) * inv_scale
                if HAS_RES_ADD:
                    if ROUND_BF16_BEFORE_ADD:
                        y = y.to(tl.bfloat16).to(tl.float32)
                    if col_full:
                        y = y + tl.load(res_add_ptr + b * srb + t * srs + cols).to(tl.float32)
                    else:
                        y = y + tl.load(res_add_ptr + b * srb + t * srs + cols, mask=cmask, other=0.0).to(tl.float32)
                if col_full:
                    tl.store(o_b + t * sos + cols, y)
                else:
                    tl.store(o_b + t * sos + cols, y, mask=cmask)
                cx3 = cx2
                cx2 = cx1
                cx1 = cx0
        return

    for dt in tl.static_range(BLOCK_T):
        t = t0 + dt
        if t < seq_len:
            if col_full:
                x_cur = tl.load(x_b + t * sxs + cols).to(tl.float32)
            else:
                x_cur = tl.load(x_b + t * sxs + cols, mask=cmask, other=0.0).to(tl.float32)
            pos_t = tl.load(pos_ptr + b * spb + t).to(tl.int32) if HAS_POS else t.to(tl.int32)
            acc = bias
            for lag in tl.static_range(K):
                # Upstream Conv1d weight[:, K - 1 - lag] multiplies x[t - lag].
                src_t = t - lag
                in_doc = (src_t >= 0) & (pos_t >= lag) if HAS_POS else src_t >= 0
                if in_doc:
                    keep = True
                    if HAS_MASK:
                        keep = tl.load(mask_ptr + b * smb + src_t) != 0
                    if keep:
                        if col_full:
                            wl = tl.load(w_ptr + cols * sw_c + (K - 1 - lag) * sw_k).to(tl.float32)
                            xs = x_cur if lag == 0 else tl.load(x_b + src_t * sxs + cols).to(tl.float32)
                        else:
                            wl = tl.load(w_ptr + cols * sw_c + (K - 1 - lag) * sw_k, mask=cmask, other=0.0).to(
                                tl.float32
                            )
                            xs = (
                                x_cur
                                if lag == 0
                                else tl.load(x_b + src_t * sxs + cols, mask=cmask, other=0.0).to(tl.float32)
                            )
                        acc += wl * xs
            y = (acc + x_cur) * inv_scale
            if HAS_RES_ADD:
                if ROUND_BF16_BEFORE_ADD:
                    y = y.to(tl.bfloat16).to(tl.float32)
                if col_full:
                    y = y + tl.load(res_add_ptr + b * srb + t * srs + cols).to(tl.float32)
                else:
                    y = y + tl.load(res_add_ptr + b * srb + t * srs + cols, mask=cmask, other=0.0).to(tl.float32)
            if col_full:
                tl.store(o_b + t * sos + cols, y)
            else:
                tl.store(o_b + t * sos + cols, y, mask=cmask)


@triton.jit(do_not_specialize=["seq_len"])
def _short_conv_bwd_dx_kernel(
    dy_ptr,
    w_ptr,
    mask_ptr,
    pos_ptr,
    dx_ptr,
    dres_ptr,
    seq_len,
    sdyb,
    sdys,
    sw_c,
    sw_k,
    smb,
    spb,
    sdxb,
    sdxs,
    sdresb,
    sdress,
    inv_scale,
    H: tl.constexpr,
    K: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    WRITE_DRES: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(2).to(tl.int64)
    t0 = tl.program_id(0).to(tl.int64) * BLOCK_T
    c0 = tl.program_id(1) * BLOCK_C
    cols = c0 + tl.arange(0, BLOCK_C)
    col_full = c0 + BLOCK_C <= H
    cmask = cols < H

    dy_b = dy_ptr + b * sdyb
    dx_b = dx_ptr + b * sdxb
    dres_b = dres_ptr + b * sdresb
    if K == 4:
        # Fast reverse shift-register path: hoist the 4 tap weights once and read each dy[t] once per block.
        if col_full:
            w0 = tl.load(w_ptr + cols * sw_c + 3 * sw_k).to(tl.float32)
            w1 = tl.load(w_ptr + cols * sw_c + 2 * sw_k).to(tl.float32)
            w2 = tl.load(w_ptr + cols * sw_c + 1 * sw_k).to(tl.float32)
            w3 = tl.load(w_ptr + cols * sw_c + 0 * sw_k).to(tl.float32)
        else:
            w0 = tl.load(w_ptr + cols * sw_c + 3 * sw_k, mask=cmask, other=0.0).to(tl.float32)
            w1 = tl.load(w_ptr + cols * sw_c + 2 * sw_k, mask=cmask, other=0.0).to(tl.float32)
            w2 = tl.load(w_ptr + cols * sw_c + 1 * sw_k, mask=cmask, other=0.0).to(tl.float32)
            w3 = tl.load(w_ptr + cols * sw_c + 0 * sw_k, mask=cmask, other=0.0).to(tl.float32)

        zeros_c = tl.zeros((BLOCK_C,), dtype=tl.float32)
        t_end = t0 + BLOCK_T
        gp3 = zeros_c
        pp3 = tl.full((), -1, dtype=tl.int32)
        if t_end + 2 < seq_len:
            gp3 = (
                tl.load(dy_b + (t_end + 2) * sdys + cols).to(tl.float32) * inv_scale
                if col_full
                else tl.load(dy_b + (t_end + 2) * sdys + cols, mask=cmask, other=0.0).to(tl.float32) * inv_scale
            )
            if HAS_POS:
                pp3 = tl.load(pos_ptr + b * spb + (t_end + 2)).to(tl.int32)
        gp2 = zeros_c
        pp2 = tl.full((), -1, dtype=tl.int32)
        if t_end + 1 < seq_len:
            gp2 = (
                tl.load(dy_b + (t_end + 1) * sdys + cols).to(tl.float32) * inv_scale
                if col_full
                else tl.load(dy_b + (t_end + 1) * sdys + cols, mask=cmask, other=0.0).to(tl.float32) * inv_scale
            )
            if HAS_POS:
                pp2 = tl.load(pos_ptr + b * spb + (t_end + 1)).to(tl.int32)
        gp1 = zeros_c
        pp1 = tl.full((), -1, dtype=tl.int32)
        if t_end < seq_len:
            gp1 = (
                tl.load(dy_b + t_end * sdys + cols).to(tl.float32) * inv_scale
                if col_full
                else tl.load(dy_b + t_end * sdys + cols, mask=cmask, other=0.0).to(tl.float32) * inv_scale
            )
            if HAS_POS:
                pp1 = tl.load(pos_ptr + b * spb + t_end).to(tl.int32)

        for rdt in tl.static_range(BLOCK_T):
            t = t0 + (BLOCK_T - 1 - rdt)
            if t < seq_len:
                if col_full:
                    dy_raw = tl.load(dy_b + t * sdys + cols)
                    if WRITE_DRES:
                        tl.store(dres_b + t * sdress + cols, dy_raw)
                    g_cur = dy_raw.to(tl.float32) * inv_scale
                else:
                    dy_raw = tl.load(dy_b + t * sdys + cols, mask=cmask, other=0.0)
                    if WRITE_DRES:
                        tl.store(dres_b + t * sdress + cols, dy_raw, mask=cmask)
                    g_cur = dy_raw.to(tl.float32) * inv_scale
                pt = tl.load(pos_ptr + b * spb + t).to(tl.int32) if HAS_POS else tl.full((), 4, dtype=tl.int32)
                acc = g_cur
                keep = True
                if HAS_MASK:
                    keep = tl.load(mask_ptr + b * smb + t) != 0
                if keep:
                    if HAS_POS:
                        if pt >= 0:
                            acc += w0 * g_cur
                        if pp1 >= 1:
                            acc += w1 * gp1
                        if pp2 >= 2:
                            acc += w2 * gp2
                        if pp3 >= 3:
                            acc += w3 * gp3
                    else:
                        acc += w0 * g_cur + w1 * gp1 + w2 * gp2 + w3 * gp3
                if col_full:
                    tl.store(dx_b + t * sdxs + cols, acc)
                else:
                    tl.store(dx_b + t * sdxs + cols, acc, mask=cmask)
                gp3 = gp2
                gp2 = gp1
                gp1 = g_cur
                pp3 = pp2
                pp2 = pp1
                pp1 = pt
        return

    for dt in tl.static_range(BLOCK_T):
        t = t0 + dt
        if t < seq_len:
            if col_full:
                dy_raw = tl.load(dy_b + t * sdys + cols)
                if WRITE_DRES:
                    tl.store(dres_b + t * sdress + cols, dy_raw)
                g_cur = dy_raw.to(tl.float32) * inv_scale
            else:
                dy_raw = tl.load(dy_b + t * sdys + cols, mask=cmask, other=0.0)
                if WRITE_DRES:
                    tl.store(dres_b + t * sdress + cols, dy_raw, mask=cmask)
                g_cur = dy_raw.to(tl.float32) * inv_scale
            acc = g_cur
            keep = True
            if HAS_MASK:
                keep = tl.load(mask_ptr + b * smb + t) != 0
            if keep:
                for lag in tl.static_range(K):
                    dst_t = t + lag
                    if dst_t < seq_len:
                        in_doc = True
                        if HAS_POS:
                            in_doc = tl.load(pos_ptr + b * spb + dst_t).to(tl.int32) >= lag
                        if in_doc:
                            if col_full:
                                wl = tl.load(w_ptr + cols * sw_c + (K - 1 - lag) * sw_k).to(tl.float32)
                                gd = (
                                    g_cur
                                    if lag == 0
                                    else tl.load(dy_b + dst_t * sdys + cols).to(tl.float32) * inv_scale
                                )
                            else:
                                wl = tl.load(w_ptr + cols * sw_c + (K - 1 - lag) * sw_k, mask=cmask, other=0.0).to(
                                    tl.float32
                                )
                                gd = (
                                    g_cur
                                    if lag == 0
                                    else tl.load(dy_b + dst_t * sdys + cols, mask=cmask, other=0.0).to(tl.float32)
                                    * inv_scale
                                )
                            acc += wl * gd
            if col_full:
                tl.store(dx_b + t * sdxs + cols, acc)
            else:
                tl.store(dx_b + t * sdxs + cols, acc, mask=cmask)


class _FusedShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        res_add: torch.Tensor | None,
        out_dtype: torch.dtype,
    ):
        batch, seq_len, hidden = x.shape
        x_c = x if x.stride(-1) == 1 else x.contiguous()
        w2d = weight.squeeze(1) if weight.ndim == 3 else weight
        w2d = w2d if w2d.is_contiguous() else w2d.contiguous()
        k_size = w2d.shape[1]
        inv_scale = 1.0 / math.sqrt(k_size + 1)

        has_mask = conv_mask is not None
        mask_c = conv_mask.contiguous() if has_mask else x_c
        has_pos = position_ids is not None
        pos_c = position_ids.contiguous() if has_pos else x_c
        spb = pos_c.stride(0) if (has_pos and pos_c.shape[0] > 1) else 0
        has_res = res_add is not None
        res_c = (res_add if res_add.is_contiguous() else res_add.contiguous()) if has_res else x_c
        has_bias = bias is not None
        bias_c = bias.contiguous() if has_bias else w2d

        out = torch.empty((batch, seq_len, hidden), device=x.device, dtype=out_dtype)
        used_cuda = False
        if (
            batch > 0
            and seq_len > 0
            and k_size == 4
            and (hidden & 7) == 0
            and x_c.is_cuda
            and x_c.dtype in (torch.bfloat16, torch.float32)
            and w2d.dtype in (torch.bfloat16, torch.float32)
            and out_dtype in (torch.bfloat16, torch.float32)
            and (x_c.data_ptr() & 15) == 0
            and (x_c.stride(1) & 7) == 0
            and (x_c.stride(0) & 7) == 0
            and (not has_bias or (bias_c.dtype in (torch.bfloat16, torch.float32) and (bias_c.data_ptr() & 15) == 0))
            and (not has_mask or mask_c.element_size() == 1)
            and (not has_pos or pos_c.dtype in (torch.int64, torch.int32))
            and (not has_res or (res_c.dtype in (torch.bfloat16, torch.float32) and (res_c.data_ptr() & 15) == 0))
            and (batch * seq_len <= 1024)
            and os.environ.get("HALO_CUDA_SHORT_CONV", "1") != "0"
        ):
            ext = _get_ink2_fused_ext()
            if ext is not None:
                ext.short_conv_k4_fwd(
                    x_c,
                    w2d,
                    bias_c if has_bias else None,
                    mask_c if has_mask else None,
                    pos_c if has_pos else None,
                    res_c if has_res else None,
                    out,
                    inv_scale,
                    bool(has_res and x.dtype == torch.bfloat16),
                    int(spb),
                )
                used_cuda = True
        block_t, block_c = (32, 256) if k_size == 4 else (16, 256)
        if batch > 0 and seq_len > 0 and not used_cuda:
            grid = (triton.cdiv(seq_len, block_t), triton.cdiv(hidden, block_c), batch)
            _short_conv_fwd_kernel[grid](
                x_c,
                w2d,
                bias_c,
                mask_c,
                pos_c,
                res_c,
                out,
                seq_len,
                x_c.stride(0),
                x_c.stride(1),
                w2d.stride(0),
                w2d.stride(1),
                mask_c.stride(0) if has_mask else 0,
                spb,
                res_c.stride(0) if has_res else 0,
                res_c.stride(1) if has_res else 0,
                out.stride(0),
                out.stride(1),
                inv_scale,
                H=hidden,
                K=k_size,
                HAS_BIAS=has_bias,
                HAS_MASK=has_mask,
                HAS_POS=has_pos,
                HAS_RES_ADD=has_res,
                ROUND_BF16_BEFORE_ADD=(has_res and x.dtype == torch.bfloat16),
                BLOCK_T=block_t,
                BLOCK_C=block_c,
                num_warps=4,
            )

        # Save x ONLY if weight needs a gradient (saves 100% of conv input memory under frozen LoRA!).
        need_w = ctx.needs_input_grad[1]
        ctx.save_for_backward(
            x_c if need_w else None,
            w2d,
            mask_c if has_mask else None,
            pos_c if has_pos else None,
        )
        ctx.w_shape = weight.shape
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = bias.dtype if bias is not None else None
        ctx.x_dtype = x.dtype
        ctx.res_dtype = res_add.dtype if res_add is not None else None
        ctx.inv_scale = inv_scale
        ctx.k_size = k_size
        ctx.has_bias = has_bias
        ctx.has_res = has_res
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, w2d, mask_c, pos_c = ctx.saved_tensors
        batch, seq_len, hidden = dy.shape
        dy_c = dy if dy.is_contiguous() else dy.contiguous()
        has_mask = mask_c is not None
        has_pos = pos_c is not None
        spb = pos_c.stride(0) if (has_pos and pos_c.shape[0] > 1) else 0

        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty((batch, seq_len, hidden), device=dy.device, dtype=ctx.x_dtype)
            fuse_dres = bool(ctx.has_res and ctx.needs_input_grad[5] and dy_c.dtype != ctx.res_dtype)
            dres_fused = (
                torch.empty((batch, seq_len, hidden), device=dy.device, dtype=ctx.res_dtype) if fuse_dres else None
            )
            block_t, block_c = (32, 256) if ctx.k_size == 4 else (16, 256)
            if batch > 0 and seq_len > 0:
                used_cuda_bwd = False
                if (
                    ctx.k_size == 4
                    and (hidden & 7) == 0
                    and dy_c.is_cuda
                    and dy_c.dtype in (torch.bfloat16, torch.float32)
                    and w2d.dtype in (torch.bfloat16, torch.float32)
                    and ctx.x_dtype in (torch.bfloat16, torch.float32)
                    and (dy_c.data_ptr() & 15) == 0
                    and (not has_mask or mask_c.element_size() == 1)
                    and (not has_pos or pos_c.dtype in (torch.int64, torch.int32))
                    and (not fuse_dres or ctx.res_dtype in (torch.bfloat16, torch.float32))
                    and (batch * seq_len <= 1024)
                    and os.environ.get("HALO_CUDA_SHORT_CONV", "1") != "0"
                ):
                    ext = _get_ink2_fused_ext()
                    if ext is not None:
                        ext.short_conv_k4_bwd_dx(
                            dy_c,
                            w2d,
                            mask_c if has_mask else None,
                            pos_c if has_pos else None,
                            dx,
                            dres_fused if fuse_dres else None,
                            ctx.inv_scale,
                            int(spb),
                        )
                        used_cuda_bwd = True
                if not used_cuda_bwd:
                    grid = (triton.cdiv(seq_len, block_t), triton.cdiv(hidden, block_c), batch)
                    _short_conv_bwd_dx_kernel[grid](
                        dy_c,
                        w2d,
                        mask_c if has_mask else dy_c,
                        pos_c if has_pos else dy_c,
                        dx,
                        dres_fused if fuse_dres else dx,
                        seq_len,
                        dy_c.stride(0),
                        dy_c.stride(1),
                        w2d.stride(0),
                        w2d.stride(1),
                        mask_c.stride(0) if has_mask else 0,
                        spb,
                        dx.stride(0),
                        dx.stride(1),
                        dres_fused.stride(0) if fuse_dres else 0,
                        dres_fused.stride(1) if fuse_dres else 0,
                        ctx.inv_scale,
                        H=hidden,
                        K=ctx.k_size,
                        HAS_MASK=has_mask,
                        HAS_POS=has_pos,
                        WRITE_DRES=fuse_dres,
                        BLOCK_T=block_t,
                        BLOCK_C=block_c,
                        num_warps=4,
                    )
        else:
            dres_fused = None

        dw = None
        if ctx.needs_input_grad[1]:
            g = dy_c.float() * ctx.inv_scale
            xf = x_c.float()
            if has_mask:
                xf = xf * mask_c[:, :, None].to(xf.dtype)
            dw_buf = torch.zeros((hidden, ctx.k_size), device=dy.device, dtype=torch.float32)
            for lag in range(ctx.k_size):
                if lag < seq_len:
                    gl = g[:, lag:]
                    xl = xf[:, : seq_len - lag]
                    if has_pos:
                        valid = (pos_c[:, lag:] >= lag).unsqueeze(-1)
                        dw_buf[:, ctx.k_size - 1 - lag] = (gl * xl * valid).sum(dim=(0, 1))
                    else:
                        dw_buf[:, ctx.k_size - 1 - lag] = (gl * xl).sum(dim=(0, 1))
            dw = dw_buf.view(ctx.w_shape).to(ctx.w_dtype)

        db = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            db = (dy_c.float().sum(dim=(0, 1)) * ctx.inv_scale).to(ctx.b_dtype)

        dres = None
        if ctx.has_res and ctx.needs_input_grad[5]:
            if dres_fused is not None:
                dres = dres_fused
            else:
                dres = dy_c if dy_c.dtype == ctx.res_dtype else dy_c.to(ctx.res_dtype)

        return dx, dw, db, None, None, dres, None


def fused_short_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    *,
    res_add: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Direct ``[B, S, H]`` depthwise causal short convolution with residual, ``1/sqrt(K+1)`` scaling, optional
    padding/document-start masking, and optional post-conv residual add."""
    target = x.dtype if out_dtype is None else out_dtype
    return _FusedShortConv.apply(x, weight, bias, conv_mask, position_ids, res_add, target)


@triton.jit(do_not_specialize=["seq_len"])
def _dyn_short_conv_fwd_kernel(
    x_ptr,
    dyn_ptr,
    sw_ptr,
    mask_ptr,
    pos_ptr,
    out_ptr,
    seq_len,
    sxb,
    sxs,
    sdb,
    sds,
    sdh,
    ssw_k,
    smb,
    spb,
    sob,
    sos,
    inv_scale,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    K: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t0 = tl.program_id(0).to(tl.int64) * BLOCK_T
    bh = tl.program_id(1).to(tl.int64)
    b = bh // NUM_HEADS
    h = bh % NUM_HEADS
    d = tl.arange(0, BLOCK_D)
    d_full: tl.constexpr = BLOCK_D == HEAD_DIM
    dmask = d < HEAD_DIM
    c_off = h * HEAD_DIM + d

    x_bh = x_ptr + b * sxb + c_off
    o_bh = out_ptr + b * sob + c_off
    dyn_bh = dyn_ptr + b * sdb + h * sdh

    for dt in tl.static_range(BLOCK_T):
        t = t0 + dt
        if t < seq_len:
            x_cur = (
                tl.load(x_bh + t * sxs).to(tl.float32)
                if d_full
                else tl.load(x_bh + t * sxs, mask=dmask, other=0.0).to(tl.float32)
            )
            pos_t = tl.load(pos_ptr + b * spb + t).to(tl.int32) if HAS_POS else t.to(tl.int32)
            acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for lag in tl.static_range(K):
                src_t = t - lag
                in_doc = (src_t >= 0) & (pos_t >= lag) if HAS_POS else src_t >= 0
                if in_doc:
                    keep = True
                    if HAS_MASK:
                        keep = tl.load(mask_ptr + b * smb + src_t) != 0
                    if keep:
                        dw_val = tl.load(dyn_bh + t * sds + lag).to(tl.float32)
                        if d_full:
                            sw_val = tl.load(sw_ptr + lag * ssw_k + c_off).to(tl.float32)
                            xs = x_cur if lag == 0 else tl.load(x_bh + src_t * sxs).to(tl.float32)
                        else:
                            sw_val = tl.load(sw_ptr + lag * ssw_k + c_off, mask=dmask, other=0.0).to(tl.float32)
                            xs = (
                                x_cur
                                if lag == 0
                                else tl.load(x_bh + src_t * sxs, mask=dmask, other=0.0).to(tl.float32)
                            )
                        acc += (sw_val + dw_val) * xs
            y = (acc + x_cur) * inv_scale
            if d_full:
                tl.store(o_bh + t * sos, y)
            else:
                tl.store(o_bh + t * sos, y, mask=dmask)


@triton.jit(do_not_specialize=["seq_len"])
def _dyn_short_conv_bwd_kernel(
    x_ptr,
    dyn_ptr,
    sw_ptr,
    dy_ptr,
    mask_ptr,
    pos_ptr,
    dx_ptr,
    ddyn_ptr,
    dsw_ptr,
    seq_len,
    sxb,
    sxs,
    sdb,
    sds,
    sdh,
    ssw_k,
    sdyb,
    sdys,
    smb,
    spb,
    sdxb,
    sdxs,
    sddb,
    sdds,
    sddh,
    inv_scale,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    K: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    WRITE_DX: tl.constexpr,
    WRITE_DDYN: tl.constexpr,
    WRITE_DSW: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t0 = tl.program_id(0).to(tl.int64) * BLOCK_T
    bh = tl.program_id(1).to(tl.int64)
    b = bh // NUM_HEADS
    h = bh % NUM_HEADS
    d = tl.arange(0, BLOCK_D)
    d_full: tl.constexpr = BLOCK_D == HEAD_DIM
    dmask = d < HEAD_DIM
    c_off = h * HEAD_DIM + d

    x_bh = x_ptr + b * sxb + c_off
    dy_bh = dy_ptr + b * sdyb + c_off
    dx_bh = dx_ptr + b * sdxb + c_off
    dyn_bh = dyn_ptr + b * sdb + h * sdh
    ddyn_bh = ddyn_ptr + b * sddb + h * sddh

    for dt in tl.static_range(BLOCK_T):
        t = t0 + dt
        if t < seq_len:
            g_cur = (
                tl.load(dy_bh + t * sdys).to(tl.float32) * inv_scale
                if d_full
                else tl.load(dy_bh + t * sdys, mask=dmask, other=0.0).to(tl.float32) * inv_scale
            )
            if WRITE_DDYN or WRITE_DSW:
                pos_t = tl.load(pos_ptr + b * spb + t).to(tl.int32) if HAS_POS else t.to(tl.int32)
                for lag in tl.static_range(K):
                    src_t = t - lag
                    in_doc = (src_t >= 0) & ((not HAS_POS) or (pos_t >= lag))
                    val_dyn = 0.0
                    if in_doc:
                        keep_s = True
                        if HAS_MASK:
                            keep_s = tl.load(mask_ptr + b * smb + src_t) != 0
                        if keep_s:
                            xs = (
                                tl.load(x_bh + src_t * sxs).to(tl.float32)
                                if d_full
                                else tl.load(x_bh + src_t * sxs, mask=dmask, other=0.0).to(tl.float32)
                            )
                            prod = g_cur * xs
                            if WRITE_DDYN:
                                val_dyn = tl.sum(prod, axis=0)
                            if WRITE_DSW:
                                if d_full:
                                    tl.atomic_add(dsw_ptr + lag * ssw_k + c_off, prod)
                                else:
                                    tl.atomic_add(dsw_ptr + lag * ssw_k + c_off, prod, mask=dmask)
                    if WRITE_DDYN:
                        tl.store(ddyn_bh + t * sdds + lag, val_dyn)
            if WRITE_DX:
                acc = g_cur
                keep_t = True
                if HAS_MASK:
                    keep_t = tl.load(mask_ptr + b * smb + t) != 0
                if keep_t:
                    for lag in tl.static_range(K):
                        dst_t = t + lag
                        if dst_t < seq_len:
                            in_doc_d = True
                            if HAS_POS:
                                in_doc_d = tl.load(pos_ptr + b * spb + dst_t).to(tl.int32) >= lag
                            if in_doc_d:
                                dw_val = tl.load(dyn_bh + dst_t * sds + lag).to(tl.float32)
                                if d_full:
                                    sw_val = tl.load(sw_ptr + lag * ssw_k + c_off).to(tl.float32)
                                    gd = (
                                        g_cur
                                        if lag == 0
                                        else tl.load(dy_bh + dst_t * sdys).to(tl.float32) * inv_scale
                                    )
                                else:
                                    sw_val = tl.load(sw_ptr + lag * ssw_k + c_off, mask=dmask, other=0.0).to(tl.float32)
                                    gd = (
                                        g_cur
                                        if lag == 0
                                        else tl.load(dy_bh + dst_t * sdys, mask=dmask, other=0.0).to(tl.float32)
                                        * inv_scale
                                    )
                                acc += (sw_val + dw_val) * gd
                if d_full:
                    tl.store(dx_bh + t * sdxs, acc)
                else:
                    tl.store(dx_bh + t * sdxs, acc, mask=dmask)


class _FusedDynamicShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        dynamic_weights: torch.Tensor,
        static_weight: torch.Tensor,
        conv_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None,
    ):
        batch, seq_len, hidden = x.shape
        k_size = static_weight.shape[0]
        num_heads = dynamic_weights.shape[-1] // k_size if dynamic_weights.ndim == 3 else dynamic_weights.shape[2]
        head_dim = hidden // num_heads
        block_d = triton.next_power_of_2(head_dim)
        inv_scale = 1.0 / math.sqrt(2 * k_size + 1)

        x_c = x if x.stride(-1) == 1 else x.contiguous()
        if dynamic_weights.ndim == 3 and dynamic_weights.stride(-1) == 1:
            dyn4 = dynamic_weights.view(batch, seq_len, num_heads, k_size)
        else:
            dyn4 = dynamic_weights.contiguous().view(batch, seq_len, num_heads, k_size)
        sw_c = static_weight if static_weight.is_contiguous() else static_weight.contiguous()
        has_mask = conv_mask is not None
        mask_c = conv_mask.contiguous() if has_mask else x_c
        has_pos = position_ids is not None
        pos_c = position_ids.contiguous() if has_pos else x_c
        spb = pos_c.stride(0) if (has_pos and pos_c.shape[0] > 1) else 0

        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        block_t = 16
        if batch > 0 and seq_len > 0:
            grid = (triton.cdiv(seq_len, block_t), batch * num_heads)
            _dyn_short_conv_fwd_kernel[grid](
                x_c,
                dyn4,
                sw_c,
                mask_c,
                pos_c,
                out,
                seq_len,
                x_c.stride(0),
                x_c.stride(1),
                dyn4.stride(0),
                dyn4.stride(1),
                dyn4.stride(2),
                sw_c.stride(0),
                mask_c.stride(0) if has_mask else 0,
                spb,
                out.stride(0),
                out.stride(1),
                inv_scale,
                NUM_HEADS=num_heads,
                HEAD_DIM=head_dim,
                K=k_size,
                HAS_MASK=has_mask,
                HAS_POS=has_pos,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                num_warps=4,
            )

        need_x_save = ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        ctx.save_for_backward(
            x_c if need_x_save else None,
            dyn4,
            sw_c,
            mask_c if has_mask else None,
            pos_c if has_pos else None,
        )
        ctx.dyn_shape = dynamic_weights.shape
        ctx.dyn_dtype = dynamic_weights.dtype
        ctx.sw_dtype = static_weight.dtype
        ctx.num_heads = num_heads
        ctx.head_dim = head_dim
        ctx.k_size = k_size
        ctx.inv_scale = inv_scale
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, dyn4, sw_c, mask_c, pos_c = ctx.saved_tensors
        batch, seq_len, _ = dy.shape
        dy_c = dy if dy.is_contiguous() else dy.contiguous()
        need_dx, need_ddyn, need_dsw = ctx.needs_input_grad[:3]
        has_mask = mask_c is not None
        has_pos = pos_c is not None
        spb = pos_c.stride(0) if (has_pos and pos_c.shape[0] > 1) else 0

        dx = torch.empty_like(dy_c) if need_dx else None
        ddyn = (
            torch.empty(dyn4.shape, device=dy.device, dtype=ctx.dyn_dtype)
            if need_ddyn
            else None
        )
        dsw = torch.zeros(sw_c.shape, device=dy.device, dtype=torch.float32) if need_dsw else None
        block_t = 16
        block_d = triton.next_power_of_2(ctx.head_dim)
        if batch > 0 and seq_len > 0 and (need_dx or need_ddyn or need_dsw):
            grid = (triton.cdiv(seq_len, block_t), batch * ctx.num_heads)
            _dyn_short_conv_bwd_kernel[grid](
                x_c if x_c is not None else dy_c,
                dyn4,
                sw_c,
                dy_c,
                mask_c if has_mask else dy_c,
                pos_c if has_pos else dy_c,
                dx if dx is not None else dy_c,
                ddyn if ddyn is not None else dyn4,
                dsw if dsw is not None else sw_c,
                seq_len,
                x_c.stride(0) if x_c is not None else 0,
                x_c.stride(1) if x_c is not None else 0,
                dyn4.stride(0),
                dyn4.stride(1),
                dyn4.stride(2),
                sw_c.stride(0),
                dy_c.stride(0),
                dy_c.stride(1),
                mask_c.stride(0) if has_mask else 0,
                spb,
                dx.stride(0) if dx is not None else 0,
                dx.stride(1) if dx is not None else 0,
                ddyn.stride(0) if ddyn is not None else 0,
                ddyn.stride(1) if ddyn is not None else 0,
                ddyn.stride(2) if ddyn is not None else 0,
                ctx.inv_scale,
                NUM_HEADS=ctx.num_heads,
                HEAD_DIM=ctx.head_dim,
                K=ctx.k_size,
                HAS_MASK=has_mask,
                HAS_POS=has_pos,
                WRITE_DX=need_dx,
                WRITE_DDYN=need_ddyn,
                WRITE_DSW=need_dsw,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                num_warps=4,
            )
        return (
            dx,
            ddyn.view(ctx.dyn_shape) if ddyn is not None else None,
            dsw.to(ctx.sw_dtype) if dsw is not None else None,
            None,
            None,
        )


def fused_dynamic_short_conv(
    x: torch.Tensor,
    dynamic_weights: torch.Tensor,
    static_weight: torch.Tensor,
    conv_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
) -> torch.Tensor:
    """Direct ``[B, S, H]`` dynamic causal short convolution without pad/unfold/flip intermediates."""
    return _FusedDynamicShortConv.apply(x, dynamic_weights, static_weight, conv_mask, position_ids)


# ---------------------------------------------------------------------------
# 4. Fused Exact FP32 MessageGate (replaces slow sm80_xmma_gemm_f32 + tanh)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows"])
def _dual_rms_norm_cat_fwd_kernel(
    h_ptr,
    m_ptr,
    out_ptr,
    rstd_h_ptr,
    rstd_m_ptr,
    n_rows,
    sh,
    sm,
    so,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    EXACT_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    lane = tl.arange(0, BLOCK_H)
    h_row = h_ptr + row * sh
    m_row = m_ptr + row * sm
    if BLOCK_H >= H:
        cols = lane
        if EXACT_H:
            hv = tl.load(h_row + cols).to(tl.float32)
            mv = tl.load(m_row + cols).to(tl.float32)
            rh = tl.rsqrt(tl.sum(hv * hv, axis=0) / H + eps)
            rm = tl.rsqrt(tl.sum(mv * mv, axis=0) / H + eps)
            tl.store(rstd_h_ptr + row, rh)
            tl.store(rstd_m_ptr + row, rm)
            o_row = out_ptr + row * so
            tl.store(o_row + cols, hv * rh)
            tl.store(o_row + H + cols, mv * rm)
        else:
            cm = cols < H
            hv = tl.load(h_row + cols, mask=cm, other=0.0).to(tl.float32)
            mv = tl.load(m_row + cols, mask=cm, other=0.0).to(tl.float32)
            rh = tl.rsqrt(tl.sum(hv * hv, axis=0) / H + eps)
            rm = tl.rsqrt(tl.sum(mv * mv, axis=0) / H + eps)
            tl.store(rstd_h_ptr + row, rh)
            tl.store(rstd_m_ptr + row, rm)
            o_row = out_ptr + row * so
            tl.store(o_row + cols, hv * rh, mask=cm)
            tl.store(o_row + H + cols, mv * rm, mask=cm)
        return
    ssh = tl.zeros((BLOCK_H,), dtype=tl.float32)
    ssm = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for off in range(0, H, BLOCK_H):
        cols = off + lane
        if EXACT_H or off + BLOCK_H <= H:
            hv = tl.load(h_row + cols).to(tl.float32)
            mv = tl.load(m_row + cols).to(tl.float32)
        else:
            cm = cols < H
            hv = tl.load(h_row + cols, mask=cm, other=0.0).to(tl.float32)
            mv = tl.load(m_row + cols, mask=cm, other=0.0).to(tl.float32)
        ssh += hv * hv
        ssm += mv * mv
    rh = tl.rsqrt(tl.sum(ssh, axis=0) / H + eps)
    rm = tl.rsqrt(tl.sum(ssm, axis=0) / H + eps)
    tl.store(rstd_h_ptr + row, rh)
    tl.store(rstd_m_ptr + row, rm)
    o_row = out_ptr + row * so
    for off in range(0, H, BLOCK_H):
        cols = off + lane
        if EXACT_H or off + BLOCK_H <= H:
            hv = tl.load(h_row + cols).to(tl.float32)
            mv = tl.load(m_row + cols).to(tl.float32)
            tl.store(o_row + cols, hv * rh)
            tl.store(o_row + H + cols, mv * rm)
        else:
            cm = cols < H
            hv = tl.load(h_row + cols, mask=cm, other=0.0).to(tl.float32)
            mv = tl.load(m_row + cols, mask=cm, other=0.0).to(tl.float32)
            tl.store(o_row + cols, hv * rh, mask=cm)
            tl.store(o_row + H + cols, mv * rm, mask=cm)


@triton.jit(do_not_specialize=["n_rows"])
def _dual_rms_norm_bwd_add_kernel(
    h_ptr,
    m_ptr,
    dhm_ptr,
    rstd_h_ptr,
    rstd_m_ptr,
    dh_ptr,
    dm_ptr,
    n_rows,
    sh,
    sm,
    sdhm,
    sdh,
    sdm,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    EXACT_H: tl.constexpr,
    WRITE_DH: tl.constexpr,
    WRITE_DM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    lane = tl.arange(0, BLOCK_H)
    dhm_row = dhm_ptr + row * sdhm
    if BLOCK_H >= H:
        cols = lane
        cm = cols < H
        if WRITE_DH:
            h_row = h_ptr + row * sh
            dh_row = dh_ptr + row * sdh
            rh = tl.load(rstd_h_ptr + row)
            if EXACT_H:
                hv = tl.load(h_row + cols).to(tl.float32)
                gv = tl.load(dhm_row + cols).to(tl.float32)
                cur = tl.load(dh_row + cols).to(tl.float32)
                ch = (rh * rh / H) * tl.sum(hv * gv, axis=0)
                tl.store(dh_row + cols, cur + rh * (gv - ch * hv))
            else:
                hv = tl.load(h_row + cols, mask=cm, other=0.0).to(tl.float32)
                gv = tl.load(dhm_row + cols, mask=cm, other=0.0).to(tl.float32)
                cur = tl.load(dh_row + cols, mask=cm, other=0.0).to(tl.float32)
                ch = (rh * rh / H) * tl.sum(hv * gv, axis=0)
                tl.store(dh_row + cols, cur + rh * (gv - ch * hv), mask=cm)
        if WRITE_DM:
            m_row = m_ptr + row * sm
            dm_row = dm_ptr + row * sdm
            rm = tl.load(rstd_m_ptr + row)
            if EXACT_H:
                mv = tl.load(m_row + cols).to(tl.float32)
                gv = tl.load(dhm_row + H + cols).to(tl.float32)
                cur = tl.load(dm_row + cols).to(tl.float32)
                cm_c = (rm * rm / H) * tl.sum(mv * gv, axis=0)
                tl.store(dm_row + cols, cur + rm * (gv - cm_c * mv))
            else:
                mv = tl.load(m_row + cols, mask=cm, other=0.0).to(tl.float32)
                gv = tl.load(dhm_row + H + cols, mask=cm, other=0.0).to(tl.float32)
                cur = tl.load(dm_row + cols, mask=cm, other=0.0).to(tl.float32)
                cm_c = (rm * rm / H) * tl.sum(mv * gv, axis=0)
                tl.store(dm_row + cols, cur + rm * (gv - cm_c * mv), mask=cm)
        return
    if WRITE_DH:
        h_row = h_ptr + row * sh
        dh_row = dh_ptr + row * sdh
        rh = tl.load(rstd_h_ptr + row)
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for off in range(0, H, BLOCK_H):
            cols = off + lane
            if EXACT_H or off + BLOCK_H <= H:
                hv = tl.load(h_row + cols).to(tl.float32)
                gv = tl.load(dhm_row + cols).to(tl.float32)
            else:
                cm = cols < H
                hv = tl.load(h_row + cols, mask=cm, other=0.0).to(tl.float32)
                gv = tl.load(dhm_row + cols, mask=cm, other=0.0).to(tl.float32)
            acc += hv * gv
        ch = (rh * rh / H) * tl.sum(acc, axis=0)
        for off in range(0, H, BLOCK_H):
            cols = off + lane
            if EXACT_H or off + BLOCK_H <= H:
                hv = tl.load(h_row + cols).to(tl.float32)
                gv = tl.load(dhm_row + cols).to(tl.float32)
                cur = tl.load(dh_row + cols).to(tl.float32)
                tl.store(dh_row + cols, cur + rh * (gv - ch * hv))
            else:
                cm = cols < H
                hv = tl.load(h_row + cols, mask=cm, other=0.0).to(tl.float32)
                gv = tl.load(dhm_row + cols, mask=cm, other=0.0).to(tl.float32)
                cur = tl.load(dh_row + cols, mask=cm, other=0.0).to(tl.float32)
                tl.store(dh_row + cols, cur + rh * (gv - ch * hv), mask=cm)
    if WRITE_DM:
        m_row = m_ptr + row * sm
        dm_row = dm_ptr + row * sdm
        rm = tl.load(rstd_m_ptr + row)
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for off in range(0, H, BLOCK_H):
            cols = off + lane
            if EXACT_H or off + BLOCK_H <= H:
                mv = tl.load(m_row + cols).to(tl.float32)
                gv = tl.load(dhm_row + H + cols).to(tl.float32)
            else:
                cm = cols < H
                mv = tl.load(m_row + cols, mask=cm, other=0.0).to(tl.float32)
                gv = tl.load(dhm_row + H + cols, mask=cm, other=0.0).to(tl.float32)
            acc += mv * gv
        cm_c = (rm * rm / H) * tl.sum(acc, axis=0)
        for off in range(0, H, BLOCK_H):
            cols = off + lane
            if EXACT_H or off + BLOCK_H <= H:
                mv = tl.load(m_row + cols).to(tl.float32)
                gv = tl.load(dhm_row + H + cols).to(tl.float32)
                cur = tl.load(dm_row + cols).to(tl.float32)
                tl.store(dm_row + cols, cur + rm * (gv - cm_c * mv))
            else:
                cm = cols < H
                mv = tl.load(m_row + cols, mask=cm, other=0.0).to(tl.float32)
                gv = tl.load(dhm_row + H + cols, mask=cm, other=0.0).to(tl.float32)
                cur = tl.load(dm_row + cols, mask=cm, other=0.0).to(tl.float32)
                tl.store(dm_row + cols, cur + rm * (gv - cm_c * mv), mask=cm)


@triton.jit(do_not_specialize=["n_rows"])
def _message_gate_mix_fwd_kernel(
    g_ptr,
    wf_ptr,
    wm_ptr,
    h_ptr,
    m_ptr,
    out_ptr,
    n_rows,
    sg,
    swf_n,
    swm_n,
    sh,
    sm,
    so,
    H: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_BF16_W: tl.constexpr,
):
    rm = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, RANK)
    m_mask = rm < n_rows
    n_mask = rn < H
    mn_mask = m_mask[:, None] & n_mask[None, :]

    if IS_BF16_W:
        g_tile = tl.load(g_ptr + rm[:, None] * sg + rk[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        wf_t = tl.load(wf_ptr + rn[None, :] * swf_n + rk[:, None], mask=n_mask[None, :], other=0.0).to(tl.bfloat16)
        wm_t = tl.load(wm_ptr + rn[None, :] * swm_n + rk[:, None], mask=n_mask[None, :], other=0.0).to(tl.bfloat16)
        pre_f = tl.dot(g_tile, wf_t, out_dtype=tl.float32)
        pre_m = tl.dot(g_tile, wm_t, out_dtype=tl.float32)
    else:
        g_tile = tl.load(g_ptr + rm[:, None] * sg + rk[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
        wf_t = tl.load(wf_ptr + rn[None, :] * swf_n + rk[:, None], mask=n_mask[None, :], other=0.0).to(tl.float32)
        wm_t = tl.load(wm_ptr + rn[None, :] * swm_n + rk[:, None], mask=n_mask[None, :], other=0.0).to(tl.float32)
        pre_f = tl.dot(g_tile, wf_t, input_precision="tf32x3")
        pre_m = tl.dot(g_tile, wm_t, input_precision="tf32x3")
    fg = tl_tanh(pre_f)
    mg = tl_tanh(pre_m)

    h_tile = tl.load(h_ptr + rm[:, None] * sh + rn[None, :], mask=mn_mask, other=0.0).to(tl.float32)
    m_tile = tl.load(m_ptr + rm[:, None] * sm + rn[None, :], mask=mn_mask, other=0.0).to(tl.float32)
    out = (1.0 - fg) * h_tile + mg * m_tile
    tl.store(out_ptr + rm[:, None] * so + rn[None, :], out, mask=mn_mask)


@triton.jit(do_not_specialize=["n_rows"])
def _message_gate_mix_bwd_kernel(
    g_ptr,
    wf_ptr,
    wm_ptr,
    h_ptr,
    m_ptr,
    dout_ptr,
    dh_ptr,
    dm_ptr,
    dg_ptr,
    n_rows,
    sg,
    swf_n,
    swm_n,
    sh,
    sm,
    sdo,
    sdh,
    sdm,
    sdg,
    H: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    WRITE_DH: tl.constexpr,
    WRITE_DM: tl.constexpr,
    WRITE_DG: tl.constexpr,
    IS_BF16_W: tl.constexpr,
):
    """Atomic-free deterministic M-tiled N-loop backward keeping ``g_tile`` and ``dg_acc`` in registers."""
    rm = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    rk = tl.arange(0, RANK)
    m_mask = rm < n_rows
    if IS_BF16_W:
        g_tile = tl.load(g_ptr + rm[:, None] * sg + rk[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
    else:
        g_tile = tl.load(g_ptr + rm[:, None] * sg + rk[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
    dg_acc = tl.zeros((BLOCK_M, RANK), dtype=tl.float32)

    for n0 in range(0, H, BLOCK_N):
        rn = n0 + tl.arange(0, BLOCK_N)
        n_mask = rn < H
        mn_mask = m_mask[:, None] & n_mask[None, :]
        if IS_BF16_W:
            wf = tl.load(wf_ptr + rn[:, None] * swf_n + rk[None, :], mask=n_mask[:, None], other=0.0).to(tl.bfloat16)
            wm = tl.load(wm_ptr + rn[:, None] * swm_n + rk[None, :], mask=n_mask[:, None], other=0.0).to(tl.bfloat16)
            fg = tl_tanh(tl.dot(g_tile, tl.trans(wf), out_dtype=tl.float32))
            mg = tl_tanh(tl.dot(g_tile, tl.trans(wm), out_dtype=tl.float32))
        else:
            wf = tl.load(wf_ptr + rn[:, None] * swf_n + rk[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
            wm = tl.load(wm_ptr + rn[:, None] * swm_n + rk[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
            fg = tl_tanh(tl.dot(g_tile, tl.trans(wf), input_precision="tf32x3"))
            mg = tl_tanh(tl.dot(g_tile, tl.trans(wm), input_precision="tf32x3"))
        do_tile = tl.load(dout_ptr + rm[:, None] * sdo + rn[None, :], mask=mn_mask, other=0.0).to(tl.float32)
        if WRITE_DH:
            tl.store(dh_ptr + rm[:, None] * sdh + rn[None, :], do_tile * (1.0 - fg), mask=mn_mask)
        if WRITE_DM:
            tl.store(dm_ptr + rm[:, None] * sdm + rn[None, :], do_tile * mg, mask=mn_mask)
        if WRITE_DG:
            h_tile = tl.load(h_ptr + rm[:, None] * sh + rn[None, :], mask=mn_mask, other=0.0).to(tl.float32)
            m_tile = tl.load(m_ptr + rm[:, None] * sm + rn[None, :], mask=mn_mask, other=0.0).to(tl.float32)
            dpf = tl.where(mn_mask, -do_tile * h_tile * (1.0 - fg * fg), 0.0)
            dpm = tl.where(mn_mask, do_tile * m_tile * (1.0 - mg * mg), 0.0)
            if IS_BF16_W:
                dg_acc = tl.dot(dpf.to(tl.bfloat16), wf, dg_acc, out_dtype=tl.float32)
                dg_acc = tl.dot(dpm.to(tl.bfloat16), wm, dg_acc, out_dtype=tl.float32)
            else:
                dg_acc = tl.dot(dpf, wf, dg_acc, input_precision="tf32x3")
                dg_acc = tl.dot(dpm, wm, dg_acc, input_precision="tf32x3")
    if WRITE_DG:
        tl.store(dg_ptr + rm[:, None] * sdg + rk[None, :], dg_acc, mask=m_mask[:, None])


@triton.jit(do_not_specialize=["n_rows"])
def _message_gate_mix_rmsnorm_fwd_kernel(
    g_ptr,
    wf_ptr,
    wm_ptr,
    h_ptr,
    m_ptr,
    lw_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    sg,
    swf_n,
    swm_n,
    sh,
    sm,
    so,
    ln_eps,
    H: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_BF16_W: tl.constexpr,
):
    """Two-pass fused ``RMSNorm((1 - tanh(g @ Wf.T)) * h + tanh(g @ Wm.T) * m, lw)`` emitting ``out_dtype`` directly
    and saving only ``rstd_out [T]`` fp32 (drops the ``[T, H]`` fp32 intermediate tensor)."""
    rm = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    rk = tl.arange(0, RANK)
    m_mask = rm < n_rows
    if IS_BF16_W:
        g_tile = tl.load(g_ptr + rm[:, None] * sg + rk[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
    else:
        g_tile = tl.load(g_ptr + rm[:, None] * sg + rk[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)

    sum_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for n0 in range(0, H, BLOCK_N):
        rn = n0 + tl.arange(0, BLOCK_N)
        n_mask = rn < H
        mn_mask = m_mask[:, None] & n_mask[None, :]
        if IS_BF16_W:
            wf_t = tl.load(wf_ptr + rn[None, :] * swf_n + rk[:, None], mask=n_mask[None, :], other=0.0).to(tl.bfloat16)
            wm_t = tl.load(wm_ptr + rn[None, :] * swm_n + rk[:, None], mask=n_mask[None, :], other=0.0).to(tl.bfloat16)
            fg = tl_tanh(tl.dot(g_tile, wf_t, out_dtype=tl.float32))
            mg = tl_tanh(tl.dot(g_tile, wm_t, out_dtype=tl.float32))
        else:
            wf_t = tl.load(wf_ptr + rn[None, :] * swf_n + rk[:, None], mask=n_mask[None, :], other=0.0).to(tl.float32)
            wm_t = tl.load(wm_ptr + rn[None, :] * swm_n + rk[:, None], mask=n_mask[None, :], other=0.0).to(tl.float32)
            fg = tl_tanh(tl.dot(g_tile, wf_t, input_precision="tf32x3"))
            mg = tl_tanh(tl.dot(g_tile, wm_t, input_precision="tf32x3"))
        h_tile = tl.load(h_ptr + rm[:, None] * sh + rn[None, :], mask=mn_mask, other=0.0).to(tl.float32)
        m_tile = tl.load(m_ptr + rm[:, None] * sm + rn[None, :], mask=mn_mask, other=0.0).to(tl.float32)
        val = tl.where(mn_mask, (1.0 - fg) * h_tile + mg * m_tile, 0.0)
        sum_sq += tl.sum(val * val, axis=1)

    rstd = tl.rsqrt(sum_sq * (1.0 / H) + ln_eps)
    tl.store(rstd_ptr + rm, rstd, mask=m_mask)

    for n0 in range(0, H, BLOCK_N):
        rn = n0 + tl.arange(0, BLOCK_N)
        n_mask = rn < H
        mn_mask = m_mask[:, None] & n_mask[None, :]
        if IS_BF16_W:
            wf_t = tl.load(wf_ptr + rn[None, :] * swf_n + rk[:, None], mask=n_mask[None, :], other=0.0).to(tl.bfloat16)
            wm_t = tl.load(wm_ptr + rn[None, :] * swm_n + rk[:, None], mask=n_mask[None, :], other=0.0).to(tl.bfloat16)
            fg = tl_tanh(tl.dot(g_tile, wf_t, out_dtype=tl.float32))
            mg = tl_tanh(tl.dot(g_tile, wm_t, out_dtype=tl.float32))
        else:
            wf_t = tl.load(wf_ptr + rn[None, :] * swf_n + rk[:, None], mask=n_mask[None, :], other=0.0).to(tl.float32)
            wm_t = tl.load(wm_ptr + rn[None, :] * swm_n + rk[:, None], mask=n_mask[None, :], other=0.0).to(tl.float32)
            fg = tl_tanh(tl.dot(g_tile, wf_t, input_precision="tf32x3"))
            mg = tl_tanh(tl.dot(g_tile, wm_t, input_precision="tf32x3"))
        h_tile = tl.load(h_ptr + rm[:, None] * sh + rn[None, :], mask=mn_mask, other=0.0).to(tl.float32)
        m_tile = tl.load(m_ptr + rm[:, None] * sm + rn[None, :], mask=mn_mask, other=0.0).to(tl.float32)
        lw = tl.load(lw_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)
        val = (1.0 - fg) * h_tile + mg * m_tile
        tl.store(out_ptr + rm[:, None] * so + rn[None, :], val * rstd[:, None] * lw[None, :], mask=mn_mask)


@triton.jit(do_not_specialize=["n_rows"])
def _message_gate_mix_rmsnorm_bwd_kernel(
    g_ptr,
    wf_ptr,
    wm_ptr,
    h_ptr,
    m_ptr,
    lw_ptr,
    rstd_ptr,
    dy_ptr,
    dh_ptr,
    dm_ptr,
    dg_ptr,
    n_rows,
    sg,
    swf_n,
    swm_n,
    sh,
    sm,
    sdy,
    sdh,
    sdm,
    sdg,
    H: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    WRITE_DH: tl.constexpr,
    WRITE_DM: tl.constexpr,
    WRITE_DG: tl.constexpr,
    IS_BF16_W: tl.constexpr,
):
    """Atomic-free two-pass backward fusing frozen ``RMSNorm`` dx into ``_message_gate_mix_bwd_kernel``."""
    rm = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    rk = tl.arange(0, RANK)
    m_mask = rm < n_rows
    if IS_BF16_W:
        g_tile = tl.load(g_ptr + rm[:, None] * sg + rk[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
    else:
        g_tile = tl.load(g_ptr + rm[:, None] * sg + rk[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)

    dot_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for n0 in range(0, H, BLOCK_N):
        rn = n0 + tl.arange(0, BLOCK_N)
        n_mask = rn < H
        mn_mask = m_mask[:, None] & n_mask[None, :]
        if IS_BF16_W:
            wf_t = tl.load(wf_ptr + rn[None, :] * swf_n + rk[:, None], mask=n_mask[None, :], other=0.0).to(tl.bfloat16)
            wm_t = tl.load(wm_ptr + rn[None, :] * swm_n + rk[:, None], mask=n_mask[None, :], other=0.0).to(tl.bfloat16)
            fg = tl_tanh(tl.dot(g_tile, wf_t, out_dtype=tl.float32))
            mg = tl_tanh(tl.dot(g_tile, wm_t, out_dtype=tl.float32))
        else:
            wf_t = tl.load(wf_ptr + rn[None, :] * swf_n + rk[:, None], mask=n_mask[None, :], other=0.0).to(tl.float32)
            wm_t = tl.load(wm_ptr + rn[None, :] * swm_n + rk[:, None], mask=n_mask[None, :], other=0.0).to(tl.float32)
            fg = tl_tanh(tl.dot(g_tile, wf_t, input_precision="tf32x3"))
            mg = tl_tanh(tl.dot(g_tile, wm_t, input_precision="tf32x3"))
        h_tile = tl.load(h_ptr + rm[:, None] * sh + rn[None, :], mask=mn_mask, other=0.0).to(tl.float32)
        m_tile = tl.load(m_ptr + rm[:, None] * sm + rn[None, :], mask=mn_mask, other=0.0).to(tl.float32)
        dy_tile = tl.load(dy_ptr + rm[:, None] * sdy + rn[None, :], mask=mn_mask, other=0.0).to(tl.float32)
        lw = tl.load(lw_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)
        val = (1.0 - fg) * h_tile + mg * m_tile
        dot_acc += tl.sum(tl.where(mn_mask, dy_tile * lw[None, :] * val, 0.0), axis=1)

    c_scale = dot_acc * (rstd * rstd * (1.0 / H))
    dg_acc = tl.zeros((BLOCK_M, RANK), dtype=tl.float32)
    for n0 in range(0, H, BLOCK_N):
        rn = n0 + tl.arange(0, BLOCK_N)
        n_mask = rn < H
        mn_mask = m_mask[:, None] & n_mask[None, :]
        if IS_BF16_W:
            wf = tl.load(wf_ptr + rn[:, None] * swf_n + rk[None, :], mask=n_mask[:, None], other=0.0).to(tl.bfloat16)
            wm = tl.load(wm_ptr + rn[:, None] * swm_n + rk[None, :], mask=n_mask[:, None], other=0.0).to(tl.bfloat16)
            fg = tl_tanh(tl.dot(g_tile, tl.trans(wf), out_dtype=tl.float32))
            mg = tl_tanh(tl.dot(g_tile, tl.trans(wm), out_dtype=tl.float32))
        else:
            wf = tl.load(wf_ptr + rn[:, None] * swf_n + rk[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
            wm = tl.load(wm_ptr + rn[:, None] * swm_n + rk[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
            fg = tl_tanh(tl.dot(g_tile, tl.trans(wf), input_precision="tf32x3"))
            mg = tl_tanh(tl.dot(g_tile, tl.trans(wm), input_precision="tf32x3"))
        h_tile = tl.load(h_ptr + rm[:, None] * sh + rn[None, :], mask=mn_mask, other=0.0).to(tl.float32)
        m_tile = tl.load(m_ptr + rm[:, None] * sm + rn[None, :], mask=mn_mask, other=0.0).to(tl.float32)
        dy_tile = tl.load(dy_ptr + rm[:, None] * sdy + rn[None, :], mask=mn_mask, other=0.0).to(tl.float32)
        lw = tl.load(lw_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)
        val = (1.0 - fg) * h_tile + mg * m_tile
        do_tile = rstd[:, None] * (dy_tile * lw[None, :] - val * c_scale[:, None])
        if WRITE_DH:
            tl.store(dh_ptr + rm[:, None] * sdh + rn[None, :], do_tile * (1.0 - fg), mask=mn_mask)
        if WRITE_DM:
            tl.store(dm_ptr + rm[:, None] * sdm + rn[None, :], do_tile * mg, mask=mn_mask)
        if WRITE_DG:
            dpf = tl.where(mn_mask, -do_tile * h_tile * (1.0 - fg * fg), 0.0)
            dpm = tl.where(mn_mask, do_tile * m_tile * (1.0 - mg * mg), 0.0)
            if IS_BF16_W:
                dg_acc = tl.dot(dpf.to(tl.bfloat16), wf, dg_acc, out_dtype=tl.float32)
                dg_acc = tl.dot(dpm.to(tl.bfloat16), wm, dg_acc, out_dtype=tl.float32)
            else:
                dg_acc = tl.dot(dpf, wf, dg_acc, input_precision="tf32x3")
                dg_acc = tl.dot(dpm, wm, dg_acc, input_precision="tf32x3")
    if WRITE_DG:
        tl.store(dg_ptr + rm[:, None] * sdg + rk[None, :], dg_acc, mask=m_mask[:, None])


class _FusedMessageGate(torch.autograd.Function):
    """Fused exact-fp32 message gate for frozen gate weights (saves only ``g [T, rank]``, zero ``[T, 2H]``/``fg``/``mg``
    intermediates)."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        m: torch.Tensor,
        w_down: torch.Tensor,
        w_forget: torch.Tensor,
        w_msg: torch.Tensor,
        eps: float,
    ):
        shape = h.shape
        hidden = shape[-1]
        rank = w_down.shape[0]
        h2d = _as_2d_rows(h, hidden)
        m2d = _as_2d_rows(m, hidden)
        n_rows = h2d.shape[0]
        hm_cat = torch.empty((n_rows, 2 * hidden), device=h.device, dtype=w_down.dtype)
        rstd_h = torch.empty((n_rows,), device=h.device, dtype=torch.float32)
        rstd_m = torch.empty((n_rows,), device=h.device, dtype=torch.float32)
        if n_rows > 0:
            _dual_rms_norm_cat_fwd_kernel[(n_rows,)](
                h2d,
                m2d,
                hm_cat,
                rstd_h,
                rstd_m,
                n_rows,
                h2d.stride(0),
                m2d.stride(0),
                hm_cat.stride(0),
                float(eps),
                H=hidden,
                BLOCK_H=_BAR_BLOCK_H,
                EXACT_H=(hidden % _BAR_BLOCK_H == 0),
                num_warps=4,
            )
        # Keep g at w_forget.dtype; _message_gate_mix_{fwd,bwd}_kernel widens g to fp32 on load (bitwise identical).
        g = F.linear(hm_cat, w_down).to(w_forget.dtype).contiguous()
        del hm_cat

        wf = w_forget.contiguous()
        wm = w_msg.contiguous()
        is_bf16_w = wf.dtype == torch.bfloat16 and wm.dtype == torch.bfloat16 and g.dtype == torch.bfloat16
        out = torch.empty((n_rows, hidden), device=h.device, dtype=torch.float32)
        block_m, block_n = 64, 64
        if n_rows > 0:
            grid = (triton.cdiv(n_rows, block_m), triton.cdiv(hidden, block_n))
            _message_gate_mix_fwd_kernel[grid](
                g,
                wf,
                wm,
                h2d,
                m2d,
                out,
                n_rows,
                g.stride(0),
                wf.stride(0),
                wm.stride(0),
                h2d.stride(0),
                m2d.stride(0),
                out.stride(0),
                H=hidden,
                RANK=rank,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                IS_BF16_W=is_bf16_w,
                num_warps=4,
            )
        ctx.save_for_backward(h2d, m2d, g, rstd_h, rstd_m, w_down, wf, wm)
        ctx.shape = shape
        ctx.h_dtype = h.dtype
        ctx.m_dtype = m.dtype
        ctx.rank = rank
        ctx.is_bf16_w = is_bf16_w
        return out.view(shape)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        h2d, m2d, g, rstd_h, rstd_m, w_down, wf, wm = ctx.saved_tensors
        hidden = ctx.shape[-1]
        n_rows = h2d.shape[0]
        need_h = ctx.needs_input_grad[0]
        need_m = ctx.needs_input_grad[1]
        need_g = need_h or need_m
        dh = torch.empty((n_rows, hidden), device=dout.device, dtype=ctx.h_dtype) if need_h else None
        dm = torch.empty((n_rows, hidden), device=dout.device, dtype=ctx.m_dtype) if need_m else None
        if n_rows > 0 and need_g:
            do2d = _as_2d_rows(dout, hidden)
            dg = torch.empty((n_rows, ctx.rank), device=dout.device, dtype=torch.float32)
            block_m = 16 if n_rows <= 2048 else 32
            block_n = 128 if hidden >= 128 else 64
            _message_gate_mix_bwd_kernel[(triton.cdiv(n_rows, block_m),)](
                g,
                wf,
                wm,
                h2d,
                m2d,
                do2d,
                dh if dh is not None else do2d,
                dm if dm is not None else do2d,
                dg,
                n_rows,
                g.stride(0),
                wf.stride(0),
                wm.stride(0),
                h2d.stride(0),
                m2d.stride(0),
                do2d.stride(0),
                dh.stride(0) if dh is not None else 0,
                dm.stride(0) if dm is not None else 0,
                dg.stride(0),
                H=hidden,
                RANK=ctx.rank,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                WRITE_DH=need_h,
                WRITE_DM=need_m,
                WRITE_DG=True,
                IS_BF16_W=ctx.is_bf16_w,
                num_warps=4,
            )
            dhm = torch.mm(dg.to(w_down.dtype), w_down)
            del dg
            _dual_rms_norm_bwd_add_kernel[(n_rows,)](
                h2d,
                m2d,
                dhm,
                rstd_h,
                rstd_m,
                dh if dh is not None else do2d,
                dm if dm is not None else do2d,
                n_rows,
                h2d.stride(0),
                m2d.stride(0),
                dhm.stride(0),
                dh.stride(0) if dh is not None else 0,
                dm.stride(0) if dm is not None else 0,
                H=hidden,
                BLOCK_H=_BAR_BLOCK_H,
                EXACT_H=(hidden % _BAR_BLOCK_H == 0),
                WRITE_DH=need_h,
                WRITE_DM=need_m,
                num_warps=4,
            )
        return (
            dh.view(ctx.shape) if dh is not None else None,
            dm.view(ctx.shape) if dm is not None else None,
            None,
            None,
            None,
            None,
        )


def fused_message_gate(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Atomic-free ``(1 - tanh(g @ W_f.T)) * h + tanh(g @ W_m.T) * m`` (native BF16 dot when weights are BF16)."""
    return _FusedMessageGate.apply(h, m, w_down, w_forget, w_msg, eps)


@triton.jit(do_not_specialize=["n_rows"])
def _tanh_mix_rmsnorm_fwd_1pass_kernel(
    h_ptr,
    m_ptr,
    fm_ptr,
    lw_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    sh,
    sm,
    sfm,
    so,
    eps,
    H: tl.constexpr,
    BH_PAD: tl.constexpr,
):
    """Single-pass full-row register ``RMSNorm((1 - tanh(f)) * h + tanh(m_g) * m)`` (zero second HBM pass)."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BH_PAD)
    mk = cols < H
    hv = tl.load(h_ptr + row * sh + cols, mask=mk, other=0.0).to(tl.float32)
    mv = tl.load(m_ptr + row * sm + cols, mask=mk, other=0.0).to(tl.float32)
    fm_row = fm_ptr + row * sfm
    fv = tl_tanh(tl.load(fm_row + cols, mask=mk, other=0.0).to(tl.float32))
    gv = tl_tanh(tl.load(fm_row + H + cols, mask=mk, other=0.0).to(tl.float32))
    y = (1.0 - fv) * hv + gv * mv
    ss = tl.sum(tl.where(mk, y * y, 0.0), axis=0)
    rstd = tl.rsqrt(ss / H + eps)
    tl.store(rstd_ptr + row, rstd)
    lw = tl.load(lw_ptr + cols, mask=mk, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * so + cols, y * rstd * lw, mask=mk)


@triton.jit(do_not_specialize=["n_rows"])
def _tanh_mix_rmsnorm_bwd_1pass_kernel(
    h_ptr,
    m_ptr,
    fm_ptr,
    lw_ptr,
    rstd_ptr,
    dy_ptr,
    dh_ptr,
    dm_ptr,
    dfm_ptr,
    n_rows,
    sh,
    sm,
    sfm,
    sdy,
    sdh,
    sdm,
    sdfm,
    H: tl.constexpr,
    BH_PAD: tl.constexpr,
    WRITE_DH: tl.constexpr,
    WRITE_DM: tl.constexpr,
):
    """Single-pass atomic-free backward for ``RMSNorm((1 - tanh(f)) * h + tanh(m_g) * m)``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BH_PAD)
    mk = cols < H
    hv = tl.load(h_ptr + row * sh + cols, mask=mk, other=0.0).to(tl.float32)
    mv = tl.load(m_ptr + row * sm + cols, mask=mk, other=0.0).to(tl.float32)
    fm_row = fm_ptr + row * sfm
    fv = tl_tanh(tl.load(fm_row + cols, mask=mk, other=0.0).to(tl.float32))
    gv = tl_tanh(tl.load(fm_row + H + cols, mask=mk, other=0.0).to(tl.float32))
    dy = tl.load(dy_ptr + row * sdy + cols, mask=mk, other=0.0).to(tl.float32)
    lw = tl.load(lw_ptr + cols, mask=mk, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    y = (1.0 - fv) * hv + gv * mv
    yn = y * rstd
    gw = dy * lw
    dot = tl.sum(tl.where(mk, gw * yn, 0.0), axis=0) / H
    dmix = (gw - yn * dot) * rstd
    if WRITE_DH:
        tl.store(dh_ptr + row * sdh + cols, dmix * (1.0 - fv), mask=mk)
    if WRITE_DM:
        tl.store(dm_ptr + row * sdm + cols, dmix * gv, mask=mk)
    dfm_row = dfm_ptr + row * sdfm
    tl.store(dfm_row + cols, (-dmix * hv) * (1.0 - fv * fv), mask=mk)
    tl.store(dfm_row + H + cols, (dmix * mv) * (1.0 - gv * gv), mask=mk)


class _FusedMessageGateRMSNorm(torch.autograd.Function):
    """Fuses frozen downstream ``RMSNorm`` into ``_FusedMessageGate`` so the fp32 ``[T, H]`` gate output is never
    saved (``-5.06 GiB`` at 6,144 tokens across 24 loop calls). For ``H <= 4096``, uses cached packed cuBLAS
    ``[W_f; W_m]`` + 1-pass full-row register Triton (3.4-4.8x faster than 2-pass tiled ``tl.dot``)."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        m: torch.Tensor,
        w_down: torch.Tensor,
        w_forget: torch.Tensor,
        w_msg: torch.Tensor,
        ln_weight: torch.Tensor,
        eps: float,
        ln_eps: float,
        out_dtype: torch.dtype,
    ):
        shape = h.shape
        hidden = shape[-1]
        rank = w_down.shape[0]
        h2d = _as_2d_rows(h, hidden)
        m2d = _as_2d_rows(m, hidden)
        n_rows = h2d.shape[0]
        hm_cat = torch.empty((n_rows, 2 * hidden), device=h.device, dtype=w_down.dtype)
        rstd_h = torch.empty((n_rows,), device=h.device, dtype=torch.float32)
        rstd_m = torch.empty((n_rows,), device=h.device, dtype=torch.float32)
        dual_bh = triton.next_power_of_2(hidden) if hidden <= 4096 else _BAR_BLOCK_H
        if n_rows > 0:
            _dual_rms_norm_cat_fwd_kernel[(n_rows,)](
                h2d,
                m2d,
                hm_cat,
                rstd_h,
                rstd_m,
                n_rows,
                h2d.stride(0),
                m2d.stride(0),
                hm_cat.stride(0),
                float(eps),
                H=hidden,
                BLOCK_H=dual_bh,
                EXACT_H=(hidden % dual_bh == 0),
                num_warps=4,
            )
        g = F.linear(hm_cat, w_down).to(w_forget.dtype).contiguous()
        del hm_cat
        wf = w_forget if w_forget.is_contiguous() else w_forget.contiguous()
        wm = w_msg if w_msg.is_contiguous() else w_msg.contiguous()
        lw = ln_weight if ln_weight.is_contiguous() else ln_weight.contiguous()
        use_1pass = hidden <= 4096 and wf.dtype == wm.dtype and wf.dtype in (torch.bfloat16, torch.float16, torch.float32)
        out = torch.empty((n_rows, hidden), device=h.device, dtype=out_dtype)
        rstd_out = torch.empty((n_rows,), device=h.device, dtype=torch.float32)
        w_fm = _get_packed_base_weights((wf, wm)) if use_1pass else None
        is_bf16_w = wf.dtype == torch.bfloat16 and wm.dtype == torch.bfloat16 and g.dtype == torch.bfloat16
        if n_rows > 0:
            if use_1pass:
                with torch.amp.autocast("cuda", enabled=False):
                    fm = torch.mm(g, w_fm.t())
                used_cuda_mix = False
                if (
                    hidden == 2304
                    and out_dtype == torch.bfloat16
                    and fm.dtype == torch.bfloat16
                    and lw.dtype == torch.bfloat16
                    and h2d.dtype in (torch.bfloat16, torch.float32)
                    and m2d.dtype in (torch.bfloat16, torch.float32)
                    and (h2d.data_ptr() & 15) == 0
                    and (m2d.data_ptr() & 15) == 0
                ):
                    ext = _get_ink2_fused_ext()
                    if ext is not None:
                        out, rstd_out = ext.tanh_mix_rmsnorm_fwd_2304(h2d, m2d, fm, lw, float(ln_eps))
                        used_cuda_mix = True
                if not used_cuda_mix:
                    bh_pad = max(64, triton.next_power_of_2(hidden))
                    _tanh_mix_rmsnorm_fwd_1pass_kernel[(n_rows,)](
                        h2d,
                        m2d,
                        fm,
                        lw,
                        out,
                        rstd_out,
                        n_rows,
                        h2d.stride(0),
                        m2d.stride(0),
                        fm.stride(0),
                        out.stride(0),
                        float(ln_eps),
                        H=hidden,
                        BH_PAD=bh_pad,
                        num_warps=4,
                    )
                del fm
            else:
                block_m = 16 if n_rows <= 2048 else 32
                block_n = 128 if hidden >= 128 else 64
                _message_gate_mix_rmsnorm_fwd_kernel[(triton.cdiv(n_rows, block_m),)](
                    g,
                    wf,
                    wm,
                    h2d,
                    m2d,
                    lw,
                    out,
                    rstd_out,
                    n_rows,
                    g.stride(0),
                    wf.stride(0),
                    wm.stride(0),
                    h2d.stride(0),
                    m2d.stride(0),
                    out.stride(0),
                    float(ln_eps),
                    H=hidden,
                    RANK=rank,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    IS_BF16_W=is_bf16_w,
                    num_warps=4,
                )
        ctx.save_for_backward(h2d, m2d, g, rstd_h, rstd_m, rstd_out, w_down, wf, wm, lw, w_fm)
        ctx.shape = shape
        ctx.h_dtype = h.dtype
        ctx.m_dtype = m.dtype
        ctx.rank = rank
        ctx.is_bf16_w = is_bf16_w
        ctx.use_1pass = use_1pass
        ctx.dual_bh = dual_bh
        return out.view(shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        h2d, m2d, g, rstd_h, rstd_m, rstd_out, w_down, wf, wm, lw, w_fm = ctx.saved_tensors
        hidden = ctx.shape[-1]
        n_rows = h2d.shape[0]
        need_h = ctx.needs_input_grad[0]
        need_m = ctx.needs_input_grad[1]
        dh = torch.empty((n_rows, hidden), device=dy.device, dtype=ctx.h_dtype) if need_h else None
        dm = torch.empty((n_rows, hidden), device=dy.device, dtype=ctx.m_dtype) if need_m else None
        if n_rows > 0 and (need_h or need_m):
            dy2d = _as_2d_rows(dy, hidden)
            if ctx.use_1pass:
                with torch.amp.autocast("cuda", enabled=False):
                    fm = torch.mm(g, w_fm.t())
                dfm = torch.empty((n_rows, 2 * hidden), device=dy.device, dtype=w_fm.dtype)
                used_cuda_mix = False
                if (
                    hidden == 2304
                    and dy2d.dtype == torch.bfloat16
                    and fm.dtype == torch.bfloat16
                    and lw.dtype == torch.bfloat16
                    and h2d.dtype in (torch.bfloat16, torch.float32)
                    and m2d.dtype in (torch.bfloat16, torch.float32)
                    and (h2d.data_ptr() & 15) == 0
                    and (m2d.data_ptr() & 15) == 0
                    and (dy2d.data_ptr() & 15) == 0
                ):
                    ext = _get_ink2_fused_ext()
                    if ext is not None:
                        ext.tanh_mix_rmsnorm_bwd_2304(h2d, m2d, fm, lw, rstd_out, dy2d, dh, dm, dfm)
                        used_cuda_mix = True
                if not used_cuda_mix:
                    bh_pad = max(64, triton.next_power_of_2(hidden))
                    _tanh_mix_rmsnorm_bwd_1pass_kernel[(n_rows,)](
                        h2d,
                        m2d,
                        fm,
                        lw,
                        rstd_out,
                        dy2d,
                        dh if dh is not None else dy2d,
                        dm if dm is not None else dy2d,
                        dfm,
                        n_rows,
                        h2d.stride(0),
                        m2d.stride(0),
                        fm.stride(0),
                        dy2d.stride(0),
                        dh.stride(0) if dh is not None else 0,
                        dm.stride(0) if dm is not None else 0,
                        dfm.stride(0),
                        H=hidden,
                        BH_PAD=bh_pad,
                        WRITE_DH=need_h,
                        WRITE_DM=need_m,
                        num_warps=4,
                    )
                del fm
                with torch.amp.autocast("cuda", enabled=False):
                    dg = torch.mm(dfm, w_fm)
                del dfm
            else:
                dg = torch.empty((n_rows, ctx.rank), device=dy.device, dtype=torch.float32)
                block_m = 16 if n_rows <= 2048 else 32
                block_n = 128 if hidden >= 128 else 64
                _message_gate_mix_rmsnorm_bwd_kernel[(triton.cdiv(n_rows, block_m),)](
                    g,
                    wf,
                    wm,
                    h2d,
                    m2d,
                    lw,
                    rstd_out,
                    dy2d,
                    dh if dh is not None else dy2d,
                    dm if dm is not None else dy2d,
                    dg,
                    n_rows,
                    g.stride(0),
                    wf.stride(0),
                    wm.stride(0),
                    h2d.stride(0),
                    m2d.stride(0),
                    dy2d.stride(0),
                    dh.stride(0) if dh is not None else 0,
                    dm.stride(0) if dm is not None else 0,
                    dg.stride(0),
                    H=hidden,
                    RANK=ctx.rank,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    WRITE_DH=need_h,
                    WRITE_DM=need_m,
                    WRITE_DG=True,
                    IS_BF16_W=ctx.is_bf16_w,
                    num_warps=4,
                )
            with torch.amp.autocast("cuda", enabled=False):
                dhm = torch.mm(dg.to(w_down.dtype), w_down)
            del dg
            dual_bh = ctx.dual_bh
            _dual_rms_norm_bwd_add_kernel[(n_rows,)](
                h2d,
                m2d,
                dhm,
                rstd_h,
                rstd_m,
                dh if dh is not None else dy2d,
                dm if dm is not None else dy2d,
                n_rows,
                h2d.stride(0),
                m2d.stride(0),
                dhm.stride(0),
                dh.stride(0) if dh is not None else 0,
                dm.stride(0) if dm is not None else 0,
                H=hidden,
                BLOCK_H=dual_bh,
                EXACT_H=(hidden % dual_bh == 0),
                WRITE_DH=need_h,
                WRITE_DM=need_m,
                num_warps=4,
            )
        return (
            dh.view(ctx.shape) if dh is not None else None,
            dm.view(ctx.shape) if dm is not None else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def fused_message_gate_rms_norm(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    ln_weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    ln_eps: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Atomic-free ``RMSNorm(MessageGate(h, m), ln_weight)`` avoiding the saved fp32 ``[T, H]`` tensor."""
    return _FusedMessageGateRMSNorm.apply(h, m, w_down, w_forget, w_msg, ln_weight, eps, ln_eps, out_dtype)


# ---------------------------------------------------------------------------
# 5. Fused Head Norm + Optional BSHD -> BHSD Transpose
#    mode: 0=L2Clip, 1=ScaledL2Clip, 2=LogScaledL2Clip, 3=UnweightedRMSNorm
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["batch_size", "seq_len"])
def _head_norm_fwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    y_ptr,
    stat_ptr,
    batch_size,
    seq_len,
    sxb,
    sxs,
    sxh,
    ss_h,
    spb,
    syb,
    syh,
    sys,
    threshold,
    log_alpha,
    inv_log_floor,
    eps,
    MODE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROUND_BF16_MID: tl.constexpr,
):
    s0 = tl.program_id(0).to(tl.int64) * BLOCK_S
    h = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)
    if s0 >= seq_len or b >= batch_size:
        return
    s = s0 + tl.arange(0, BLOCK_S)
    d = tl.arange(0, BLOCK_D)
    s_full = s0 + BLOCK_S <= seq_len
    d_full: tl.constexpr = BLOCK_D == HEAD_DIM
    smask = s < seq_len
    dmask = d < HEAD_DIM
    sdmask = smask[:, None] & dmask[None, :]
    x_off = x_ptr + b * sxb + s[:, None] * sxs + h * sxh + d[None, :]
    x = tl.load(x_off).to(tl.float32) if s_full and d_full else tl.load(x_off, mask=sdmask, other=0.0).to(tl.float32)

    stat_off = stat_ptr + (b * seq_len + s) * NUM_HEADS + h
    if MODE == 3:
        rstd = tl.rsqrt(tl.sum(x * x, axis=1) / HEAD_DIM + eps)
        if s_full:
            tl.store(stat_off, rstd)
        else:
            tl.store(stat_off, rstd, mask=smask)
        y = x * rstd[:, None]
    else:
        if MODE == 1 or MODE == 2:
            sc = (
                tl.load(scale_ptr + h * ss_h + d).to(tl.float32)
                if d_full
                else tl.load(scale_ptr + h * ss_h + d, mask=dmask, other=0.0).to(tl.float32)
            )
            u = x * sc[None, :]
        else:
            u = x
        norm = tl.sqrt(tl.sum(u * u, axis=1))
        if s_full:
            tl.store(stat_off, norm)
        else:
            tl.store(stat_off, norm, mask=smask)
        ratio = tl.minimum(threshold / (norm + 1e-6), 1.0)
        y = u * ratio[:, None]
        if MODE == 2:
            if ROUND_BF16_MID:
                y = y.to(tl.bfloat16).to(tl.float32)
            pos = (
                tl.load(pos_ptr + b * spb + s).to(tl.float32)
                if s_full
                else tl.load(pos_ptr + b * spb + s, mask=smask, other=0.0).to(tl.float32)
            )
            tau = 1.0 + log_alpha * tl.log(tl.maximum((pos + 1.0) * inv_log_floor, 1.0))
            y = y * tau[:, None]

    y_off = y_ptr + b * syb + h * syh + s[:, None] * sys + d[None, :]
    if s_full and d_full:
        tl.store(y_off, y)
    else:
        tl.store(y_off, y, mask=sdmask)


@triton.jit(do_not_specialize=["batch_size", "seq_len"])
def _head_norm_bwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    dy_ptr,
    stat_ptr,
    dx_ptr,
    batch_size,
    seq_len,
    sxb,
    sxs,
    sxh,
    ss_h,
    spb,
    sdyb,
    sdyh,
    sdys,
    sdxb,
    sdxs,
    sdxh,
    threshold,
    log_alpha,
    inv_log_floor,
    MODE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    s0 = tl.program_id(0).to(tl.int64) * BLOCK_S
    h = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)
    if s0 >= seq_len or b >= batch_size:
        return
    s = s0 + tl.arange(0, BLOCK_S)
    d = tl.arange(0, BLOCK_D)
    s_full = s0 + BLOCK_S <= seq_len
    d_full: tl.constexpr = BLOCK_D == HEAD_DIM
    smask = s < seq_len
    dmask = d < HEAD_DIM
    sdmask = smask[:, None] & dmask[None, :]
    x_off = x_ptr + b * sxb + s[:, None] * sxs + h * sxh + d[None, :]
    dy_off = dy_ptr + b * sdyb + h * sdyh + s[:, None] * sdys + d[None, :]
    stat_off = stat_ptr + (b * seq_len + s) * NUM_HEADS + h
    if s_full and d_full:
        x = tl.load(x_off).to(tl.float32)
        dy = tl.load(dy_off).to(tl.float32)
        stat = tl.load(stat_off)
    else:
        x = tl.load(x_off, mask=sdmask, other=0.0).to(tl.float32)
        dy = tl.load(dy_off, mask=sdmask, other=0.0).to(tl.float32)
        stat = tl.load(stat_off, mask=smask, other=1.0)

    if MODE == 3:
        xn = x * stat[:, None]
        dot = tl.sum(dy * xn, axis=1) / HEAD_DIM
        dx = (dy - xn * dot[:, None]) * stat[:, None]
    else:
        if MODE == 2:
            pos = (
                tl.load(pos_ptr + b * spb + s).to(tl.float32)
                if s_full
                else tl.load(pos_ptr + b * spb + s, mask=smask, other=0.0).to(tl.float32)
            )
            tau = 1.0 + log_alpha * tl.log(tl.maximum((pos + 1.0) * inv_log_floor, 1.0))
            dy = dy * tau[:, None]
        if MODE == 1 or MODE == 2:
            sc = (
                tl.load(scale_ptr + h * ss_h + d).to(tl.float32)
                if d_full
                else tl.load(scale_ptr + h * ss_h + d, mask=dmask, other=0.0).to(tl.float32)
            )
            u = x * sc[None, :]
        else:
            sc = tl.full((BLOCK_D,), 1.0, dtype=tl.float32)
            u = x
        denom = stat + 1e-6
        ratio = threshold / denom
        clipped = ratio < 1.0
        dot = tl.sum(dy * u, axis=1)
        safe_norm = tl.maximum(stat, 1e-12)
        du_clip = ratio[:, None] * dy - ((threshold / (denom * denom * safe_norm)) * dot)[:, None] * u
        du = tl.where(clipped[:, None], du_clip, dy)
        dx = du * sc[None, :] if (MODE == 1 or MODE == 2) else du

    dx_off = dx_ptr + b * sdxb + s[:, None] * sdxs + h * sdxh + d[None, :]
    if s_full and d_full:
        tl.store(dx_off, dx)
    else:
        tl.store(dx_off, dx, mask=sdmask)


class _FusedHeadNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        mode: int,
        threshold: float,
        log_alpha: float,
        log_n_floor: float,
        eps: float,
        transpose_bhsd: bool,
    ):
        batch, seq_len, num_heads, head_dim = x.shape
        x_c = x if x.stride(-1) == 1 else x.contiguous()
        sc_c = scale.contiguous() if scale is not None else x_c
        pos_c = position_ids.contiguous() if position_ids is not None else x_c
        spb = pos_c.stride(0) if (position_ids is not None and pos_c.shape[0] > 1) else 0
        out = (
            torch.empty((batch, num_heads, seq_len, head_dim), device=x.device, dtype=x.dtype)
            if transpose_bhsd
            else torch.empty((batch, seq_len, num_heads, head_dim), device=x.device, dtype=x.dtype)
        )
        stat = torch.empty((batch * seq_len, num_heads), device=x.device, dtype=torch.float32)
        syb = out.stride(0)
        syh = out.stride(1) if transpose_bhsd else out.stride(2)
        sys = out.stride(2) if transpose_bhsd else out.stride(1)
        block_d = triton.next_power_of_2(head_dim)
        block_s = 8 if block_d >= 128 else (16 if block_d >= 64 else 32)
        if batch > 0 and seq_len > 0:
            ext = (
                _get_ink2_fused_ext()
                if (
                    x_c.dtype == torch.bfloat16
                    and head_dim in (64, 128, 256)
                    and (x_c.data_ptr() & 15) == 0
                    and (x_c.stride(0) & 7) == 0
                    and (x_c.stride(1) & 7) == 0
                    and (x_c.stride(2) & 7) == 0
                    and (scale is None or (sc_c.dtype in (torch.bfloat16, torch.float32) and (sc_c.data_ptr() & 15) == 0 and (sc_c.stride(0) & 7) == 0))
                    and (position_ids is None or pos_c.dtype in (torch.int64, torch.int32))
                    and os.environ.get("HALO_CUDA_HEAD_NORM", "1") != "0"
                )
                else None
            )
            inv_log_floor = 1.0 / float(log_n_floor) if log_n_floor > 0 else 1.0
            if ext is not None:
                ext.head_norm_bf16_fwd(
                    x_c,
                    sc_c if scale is not None else None,
                    pos_c if position_ids is not None else None,
                    out,
                    stat,
                    spb,
                    syb,
                    syh,
                    sys,
                    float(threshold),
                    float(log_alpha),
                    inv_log_floor,
                    float(eps),
                    int(mode),
                )
            else:
                _head_norm_fwd_kernel[(triton.cdiv(seq_len, block_s), num_heads, batch)](
                    x_c,
                    sc_c,
                    pos_c,
                    out,
                    stat,
                    batch,
                    seq_len,
                    x_c.stride(0),
                    x_c.stride(1),
                    x_c.stride(2),
                    sc_c.stride(0) if scale is not None else 0,
                    spb,
                    syb,
                    syh,
                    sys,
                    float(threshold),
                    float(log_alpha),
                    inv_log_floor,
                    float(eps),
                    MODE=mode,
                    NUM_HEADS=num_heads,
                    HEAD_DIM=head_dim,
                    BLOCK_S=block_s,
                    BLOCK_D=block_d,
                    ROUND_BF16_MID=(x.dtype == torch.bfloat16),
                    num_warps=4 if block_d >= 64 else 2,
                )
        ctx.save_for_backward(x_c, scale, position_ids, stat)
        ctx.mode = mode
        ctx.threshold = float(threshold)
        ctx.log_alpha = float(log_alpha)
        ctx.inv_log_floor = 1.0 / float(log_n_floor) if log_n_floor > 0 else 1.0
        ctx.transpose_bhsd = transpose_bhsd
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, scale, position_ids, stat = ctx.saved_tensors
        batch, seq_len, num_heads, head_dim = x_c.shape
        dy_c = dy if dy.stride(-1) == 1 else dy.contiguous()
        dx = torch.empty((batch, seq_len, num_heads, head_dim), device=x_c.device, dtype=x_c.dtype)
        sdyb = dy_c.stride(0)
        sdyh = dy_c.stride(1) if ctx.transpose_bhsd else dy_c.stride(2)
        sdys = dy_c.stride(2) if ctx.transpose_bhsd else dy_c.stride(1)
        sc_c = scale.contiguous() if scale is not None else x_c
        pos_c = position_ids.contiguous() if position_ids is not None else x_c
        spb = pos_c.stride(0) if (position_ids is not None and pos_c.shape[0] > 1) else 0
        block_d = triton.next_power_of_2(head_dim)
        block_s = 8 if block_d >= 128 else (16 if block_d >= 64 else 32)
        if ctx.needs_input_grad[0] and batch > 0 and seq_len > 0:
            ext = (
                _get_ink2_fused_ext()
                if (
                    x_c.dtype == torch.bfloat16
                    and dy_c.dtype == torch.bfloat16
                    and head_dim in (64, 128, 256)
                    and (x_c.data_ptr() & 15) == 0
                    and (dy_c.data_ptr() & 15) == 0
                    and (x_c.stride(0) & 7) == 0
                    and (x_c.stride(1) & 7) == 0
                    and (x_c.stride(2) & 7) == 0
                    and (sdyb & 7) == 0
                    and (sdyh & 7) == 0
                    and (sdys & 7) == 0
                    and (scale is None or (sc_c.dtype in (torch.bfloat16, torch.float32) and (sc_c.data_ptr() & 15) == 0 and (sc_c.stride(0) & 7) == 0))
                    and (position_ids is None or pos_c.dtype in (torch.int64, torch.int32))
                    and os.environ.get("HALO_CUDA_HEAD_NORM", "1") != "0"
                )
                else None
            )
            if ext is not None:
                ext.head_norm_bf16_bwd(
                    x_c,
                    sc_c if scale is not None else None,
                    pos_c if position_ids is not None else None,
                    dy_c,
                    stat,
                    dx,
                    spb,
                    sdyb,
                    sdyh,
                    sdys,
                    ctx.threshold,
                    ctx.log_alpha,
                    ctx.inv_log_floor,
                    int(ctx.mode),
                )
            else:
                _head_norm_bwd_kernel[(triton.cdiv(seq_len, block_s), num_heads, batch)](
                    x_c,
                    sc_c,
                    pos_c,
                    dy_c,
                    stat,
                    dx,
                    batch,
                    seq_len,
                    x_c.stride(0),
                    x_c.stride(1),
                    x_c.stride(2),
                    sc_c.stride(0) if scale is not None else 0,
                    spb,
                    sdyb,
                    sdyh,
                    sdys,
                    dx.stride(0),
                    dx.stride(1),
                    dx.stride(2),
                    ctx.threshold,
                    ctx.log_alpha,
                    ctx.inv_log_floor,
                    MODE=ctx.mode,
                    NUM_HEADS=num_heads,
                    HEAD_DIM=head_dim,
                    BLOCK_S=block_s,
                    BLOCK_D=block_d,
                    num_warps=4 if block_d >= 64 else 2,
                )
        else:
            dx = None
        return dx, None, None, None, None, None, None, None, None


def fused_head_norm_transpose(
    x: torch.Tensor,
    *,
    mode: int,
    scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    threshold: float = 1.0,
    log_alpha: float = 0.0,
    log_n_floor: float = 1.0,
    eps: float = 1e-6,
    transpose_bhsd: bool = True,
) -> torch.Tensor:
    """Fused L2Clip (0), ScaledL2Clip (1), LogScaledL2Clip (2), or UnweightedRMSNorm (3) with optional contiguous
    ``[B, S, H, D] -> [B, H, S, D]`` transpose (frozen ``scale``)."""
    return _FusedHeadNorm.apply(
        x, scale, position_ids, mode, threshold, log_alpha, log_n_floor, eps, transpose_bhsd
    )


# ---------------------------------------------------------------------------
# 6. 128-bit Vectorized Sigmoid Gate & Dropout-Free Fused LoRA Linear
# ---------------------------------------------------------------------------


@triton.jit
def _sigmoid_gate_fwd_kernel(a_ptr, g_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK
    lane = tl.arange(0, BLOCK)
    if base + BLOCK <= n_elements:
        a = tl.load(a_ptr + base + lane).to(tl.float32)
        g = tl.load(g_ptr + base + lane).to(tl.float32)
        tl.store(y_ptr + base + lane, a * tl.sigmoid(g))
    else:
        mask = (base + lane) < n_elements
        a = tl.load(a_ptr + base + lane, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + base + lane, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + base + lane, a * tl.sigmoid(g), mask=mask)


@triton.jit
def _sigmoid_gate_bwd_kernel(a_ptr, g_ptr, dy_ptr, da_ptr, dg_ptr, n_elements, BLOCK: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK
    lane = tl.arange(0, BLOCK)
    if base + BLOCK <= n_elements:
        a = tl.load(a_ptr + base + lane).to(tl.float32)
        g = tl.load(g_ptr + base + lane).to(tl.float32)
        dy = tl.load(dy_ptr + base + lane).to(tl.float32)
        s = tl.sigmoid(g)
        tl.store(da_ptr + base + lane, dy * s)
        tl.store(dg_ptr + base + lane, dy * a * s * (1.0 - s))
    else:
        mask = (base + lane) < n_elements
        a = tl.load(a_ptr + base + lane, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + base + lane, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + base + lane, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(g)
        tl.store(da_ptr + base + lane, dy * s, mask=mask)
        tl.store(dg_ptr + base + lane, dy * a * s * (1.0 - s), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _sigmoid_gate_2d_fwd_kernel(
    a_ptr, g_ptr, y_ptr, n_rows, sa, sg, sy, COLS: tl.constexpr, BLOCK_C: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    c0 = tl.program_id(1) * BLOCK_C
    cols = c0 + tl.arange(0, BLOCK_C)
    if c0 + BLOCK_C <= COLS:
        a = tl.load(a_ptr + row * sa + cols).to(tl.float32)
        g = tl.load(g_ptr + row * sg + cols).to(tl.float32)
        tl.store(y_ptr + row * sy + cols, a * tl.sigmoid(g))
    else:
        mask = cols < COLS
        a = tl.load(a_ptr + row * sa + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + row * sg + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + row * sy + cols, a * tl.sigmoid(g), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _sigmoid_gate_2d_bwd_kernel(
    a_ptr, g_ptr, dy_ptr, da_ptr, dg_ptr, n_rows, sa, sg, sdy, sda, sdg, COLS: tl.constexpr, BLOCK_C: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    c0 = tl.program_id(1) * BLOCK_C
    cols = c0 + tl.arange(0, BLOCK_C)
    if c0 + BLOCK_C <= COLS:
        a = tl.load(a_ptr + row * sa + cols).to(tl.float32)
        g = tl.load(g_ptr + row * sg + cols).to(tl.float32)
        dy = tl.load(dy_ptr + row * sdy + cols).to(tl.float32)
        s = tl.sigmoid(g)
        tl.store(da_ptr + row * sda + cols, dy * s)
        tl.store(dg_ptr + row * sdg + cols, dy * a * s * (1.0 - s))
    else:
        mask = cols < COLS
        a = tl.load(a_ptr + row * sa + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + row * sg + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * sdy + cols, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(g)
        tl.store(da_ptr + row * sda + cols, dy * s, mask=mask)
        tl.store(dg_ptr + row * sdg + cols, dy * a * s * (1.0 - s), mask=mask)


def _as_row_strided_2d(t: torch.Tensor, cols: int) -> torch.Tensor | None:
    """Zero-copy ``[n_rows, cols]`` view when the last dim is contiguous and leading dims flatten uniformly."""
    if t.stride(-1) != 1:
        return None
    if t.ndim == 2:
        return t
    if t.ndim == 3 and (t.shape[0] <= 1 or t.stride(0) == t.shape[1] * t.stride(1)):
        return t.view(-1, cols)
    return None


class _FusedSigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, g: torch.Tensor):
        if a.is_contiguous() and g.is_contiguous():
            y = torch.empty_like(a)
            n = a.numel()
            if n > 0:
                _sigmoid_gate_fwd_kernel[(triton.cdiv(n, 1024),)](a, g, y, n, BLOCK=1024, num_warps=4)
            ctx.save_for_backward(a, g)
            ctx.strided_2d = False
            return y
        cols = a.shape[-1]
        a2d = _as_row_strided_2d(a, cols)
        g2d = _as_row_strided_2d(g, cols)
        if a2d is not None and g2d is not None:
            n_rows = a2d.shape[0]
            y = torch.empty(a.shape, device=a.device, dtype=a.dtype)
            y2d = y.view(n_rows, cols)
            if n_rows > 0 and cols > 0:
                ext = (
                    _get_ink2_fused_ext()
                    if (
                        cols == 2304
                        and n_rows >= 2048
                        and a2d.dtype == torch.bfloat16
                        and g2d.dtype == torch.bfloat16
                        and (a2d.data_ptr() & 15) == 0
                        and (g2d.data_ptr() & 15) == 0
                        and (a2d.stride(0) & 7) == 0
                        and (g2d.stride(0) & 7) == 0
                        and os.environ.get("HALO_CUDA_SIGMOID_GATE", "1") != "0"
                    )
                    else None
                )
                if ext is not None:
                    ext.sigmoid_gate_2304_bf16_fwd(a2d, g2d, y2d)
                else:
                    block_c = 1024 if cols >= 1024 else max(64, triton.next_power_of_2(cols))
                    _sigmoid_gate_2d_fwd_kernel[(n_rows, triton.cdiv(cols, block_c))](
                        a2d,
                        g2d,
                        y2d,
                        n_rows,
                        a2d.stride(0),
                        g2d.stride(0),
                        y2d.stride(0),
                        COLS=cols,
                        BLOCK_C=block_c,
                        num_warps=4,
                    )
            ctx.save_for_backward(a2d, g2d)
            ctx.strided_2d = True
            ctx.shape = a.shape
            return y
        a_c = a.contiguous()
        g_c = g.contiguous()
        y = torch.empty_like(a_c)
        n = a_c.numel()
        if n > 0:
            _sigmoid_gate_fwd_kernel[(triton.cdiv(n, 1024),)](a_c, g_c, y, n, BLOCK=1024, num_warps=4)
        ctx.save_for_backward(a_c, g_c)
        ctx.strided_2d = False
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        if ctx.strided_2d:
            a2d, g2d = ctx.saved_tensors
            n_rows, cols = a2d.shape
            dy2d = _as_row_strided_2d(dy, cols)
            if dy2d is None:
                dy2d = dy.contiguous().view(n_rows, cols)
            da = torch.empty((n_rows, cols), device=a2d.device, dtype=a2d.dtype)
            dg = torch.empty((n_rows, cols), device=g2d.device, dtype=g2d.dtype)
            if n_rows > 0 and cols > 0:
                ext = (
                    _get_ink2_fused_ext()
                    if (
                        cols == 2304
                        and a2d.dtype == torch.bfloat16
                        and g2d.dtype == torch.bfloat16
                        and dy2d.dtype == torch.bfloat16
                        and (a2d.data_ptr() & 15) == 0
                        and (g2d.data_ptr() & 15) == 0
                        and (dy2d.data_ptr() & 15) == 0
                        and (a2d.stride(0) & 7) == 0
                        and (g2d.stride(0) & 7) == 0
                        and (dy2d.stride(0) & 7) == 0
                        and os.environ.get("HALO_CUDA_SIGMOID_GATE", "1") != "0"
                    )
                    else None
                )
                if ext is not None:
                    ext.sigmoid_gate_2304_bf16_bwd(a2d, g2d, dy2d, da, dg)
                else:
                    block_c = 1024 if cols >= 1024 else max(64, triton.next_power_of_2(cols))
                    _sigmoid_gate_2d_bwd_kernel[(n_rows, triton.cdiv(cols, block_c))](
                        a2d,
                        g2d,
                        dy2d,
                        da,
                        dg,
                        n_rows,
                        a2d.stride(0),
                        g2d.stride(0),
                        dy2d.stride(0),
                        da.stride(0),
                        dg.stride(0),
                        COLS=cols,
                        BLOCK_C=block_c,
                        num_warps=4,
                    )
            return da.view(ctx.shape), dg.view(ctx.shape)
        a_c, g_c = ctx.saved_tensors
        dy_c = dy.contiguous()
        da = torch.empty_like(a_c)
        dg = torch.empty_like(g_c)
        n = a_c.numel()
        if n > 0:
            _sigmoid_gate_bwd_kernel[(triton.cdiv(n, 1024),)](a_c, g_c, dy_c, da, dg, n, BLOCK=1024, num_warps=4)
        return da, dg


def sigmoid_gate(a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """``(a.float() * sigmoid(g.float())).to(a.dtype)`` in one 128-bit vectorized Triton pass."""
    if not a.is_cuda:
        return (a.float() * torch.sigmoid(g.float())).to(a.dtype)
    return _FusedSigmoidGate.apply(a, g)


def _scaled_mm(a: torch.Tensor, b: torch.Tensor, scale: float) -> torch.Tensor:
    out = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=a.dtype)
    return out.addmm_(a, b, beta=0.0, alpha=scale)


_lora_side_streams: dict[int, torch.cuda.Stream] = {}


def _get_lora_side_stream(x2d: torch.Tensor) -> torch.cuda.Stream | None:
    max_t = int(os.environ.get("HALO_LORA_STREAM_MAX_T", "6144"))
    if not x2d.is_cuda or x2d.shape[0] == 0 or x2d.shape[0] > max_t:
        return None
    if os.environ.get("HALO_LORA_WGRAD_STREAM", "1") == "0":
        return None
    dev = x2d.get_device()
    side = _lora_side_streams.get(dev)
    if side is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        side = torch.cuda.Stream(device=dev)
        _lora_side_streams[dev] = side
    return side


class _FusedLoraLinearNoDrop(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor, scaling: float):
        shape = x.shape
        x2d = _as_2d_rows(x, shape[-1])
        side = _get_lora_side_stream(x2d)
        if side is not None:
            main = torch.cuda.current_stream(x2d.device)
            side.wait_stream(main)
            with torch.cuda.stream(side):
                h = torch.mm(x2d, lora_a.t())
            x2d.record_stream(side)
            lora_a.record_stream(side)
            out = torch.mm(x2d, weight.t())
            main.wait_stream(side)
            h.record_stream(main)
        else:
            out = torch.mm(x2d, weight.t())
            h = torch.mm(x2d, lora_a.t())
        out.addmm_(h, lora_b.t(), beta=1.0, alpha=scaling)
        ctx.save_for_backward(x2d, weight, lora_a, lora_b, h)
        ctx.shape = shape
        ctx.scaling = scaling
        return out.view(*shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, weight, lora_a, lora_b, h = ctx.saved_tensors
        s = ctx.scaling
        dy2d = _as_2d_rows(dy, weight.shape[0])
        need_x = ctx.needs_input_grad[0]
        need_a = ctx.needs_input_grad[2]
        need_b = ctx.needs_input_grad[3]
        dh = None
        dx = None
        da = None
        db = None
        side = _get_lora_side_stream(x2d) if (need_x and (need_a or need_b)) else None
        if side is not None:
            main = torch.cuda.current_stream(x2d.device)
            side.wait_stream(main)
            with torch.cuda.stream(side):
                dh = _scaled_mm(dy2d, lora_b, s)
                if need_a:
                    da = torch.mm(dh.t(), x2d)
                if need_b:
                    db = _scaled_mm(dy2d.t(), h, s)
            dy2d.record_stream(side)
            lora_b.record_stream(side)
            if need_a:
                x2d.record_stream(side)
            if need_b:
                h.record_stream(side)
            dx = torch.mm(dy2d, weight)
            main.wait_stream(side)
            dh.record_stream(main)
            dx.addmm_(dh, lora_a)
            dx = dx.view(ctx.shape)
            if da is not None:
                da.record_stream(main)
            if db is not None:
                db.record_stream(main)
        else:
            dh = _scaled_mm(dy2d, lora_b, s) if (need_x or need_a) else None
            if need_x:
                dx = torch.mm(dy2d, weight)
                dx.addmm_(dh, lora_a)
                dx = dx.view(ctx.shape)
            if need_a:
                da = torch.mm(dh.t(), x2d)
            if need_b:
                db = _scaled_mm(dy2d.t(), h, s)
        return dx, None, da, db, None


def fused_lora_linear(
    x: torch.Tensor, weight: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor, scaling: float
) -> torch.Tensor:
    """Dropout-free frozen-base LoRA linear ``x @ W.T + scaling * (x @ A.T) @ B.T`` folding scale into ``addmm_``."""
    return _FusedLoraLinearNoDrop.apply(x, weight, lora_a, lora_b, scaling)


class _FusedSharedLoraN(torch.autograd.Function):
    """Batches ``lora_A`` for ``N`` frozen-base dropout-free LoRA linears sharing one input ``x``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scalings: tuple[float, ...], *weights_ab: torch.Tensor):
        n = len(scalings)
        ws = weights_ab[:n]
        a_list = weights_ab[n : 2 * n]
        b_list = weights_ab[2 * n : 3 * n]
        shape = x.shape
        x2d = _as_2d_rows(x, shape[-1])
        ranks = tuple(a.shape[0] for a in a_list)
        side = _get_lora_side_stream(x2d) if (n > 0 and os.environ.get("HALO_LORA_PACKED_STREAM", "1") != "0") else None
        if side is not None:
            main = torch.cuda.current_stream(x2d.device)
            side.wait_stream(main)
            with torch.cuda.stream(side):
                a_cat = torch.cat(a_list, dim=0)
                h_cat = torch.mm(x2d, a_cat.t())
            x2d.record_stream(side)
            for a in a_list:
                a.record_stream(side)
            raw_outs = [torch.mm(x2d, w.t()) for w in ws]
            main.wait_stream(side)
            h_cat.record_stream(main)
            hs = h_cat.split(ranks, dim=1)
            outs = []
            for o, w, hi, b, s in zip(raw_outs, ws, hs, b_list, scalings, strict=True):
                o.addmm_(hi, b.t(), beta=1.0, alpha=s)
                outs.append(o.view(*shape[:-1], w.shape[0]))
        else:
            a_cat = torch.cat(a_list, dim=0)
            h_cat = torch.mm(x2d, a_cat.t())
            hs = h_cat.split(ranks, dim=1)
            outs = []
            for w, hi, b, s in zip(ws, hs, b_list, scalings, strict=True):
                o = torch.mm(x2d, w.t())
                o.addmm_(hi, b.t(), beta=1.0, alpha=s)
                outs.append(o.view(*shape[:-1], w.shape[0]))
        ctx.save_for_backward(x2d, h_cat, *ws, *a_list, *b_list)
        ctx.shape = shape
        ctx.scalings = scalings
        ctx.ranks = ranks
        return tuple(outs)

    @staticmethod
    def backward(ctx, *dys: torch.Tensor):
        n = len(ctx.scalings)
        saved = ctx.saved_tensors
        x2d, h_cat = saved[0], saved[1]
        ws = saved[2 : 2 + n]
        a_list = saved[2 + n : 2 + 2 * n]
        b_list = saved[2 + 2 * n : 2 + 3 * n]
        hs = h_cat.split(ctx.ranks, dim=1)
        need_x = ctx.needs_input_grad[0]
        dx: torch.Tensor | None = None
        da_list: list[torch.Tensor | None] = [None] * n
        db_list: list[torch.Tensor | None] = [None] * n
        active = [(i, _as_2d_rows(dys[i], ws[i].shape[0])) for i in range(n) if dys[i] is not None]
        side = _get_lora_side_stream(x2d) if (need_x and active and os.environ.get("HALO_LORA_PACKED_STREAM", "1") != "0") else None
        dh_x_list: list[torch.Tensor] = []
        a_x_list: list[torch.Tensor] = []
        dh_a_list: list[torch.Tensor] = []
        a_idx_list: list[int] = []
        a_rank_list: list[int] = []
        def _run_lora_bwd() -> tuple[torch.Tensor | None, torch.Tensor | None]:
            for i, dy2d in active:
                s = ctx.scalings[i]
                need_ai = ctx.needs_input_grad[2 + n + i]
                need_bi = ctx.needs_input_grad[2 + 2 * n + i]
                if need_x or need_ai:
                    dh = _scaled_mm(dy2d, b_list[i], s)
                    if need_x:
                        dh_x_list.append(dh)
                        a_x_list.append(a_list[i])
                    if need_ai:
                        dh_a_list.append(dh)
                        a_idx_list.append(i)
                        a_rank_list.append(ctx.ranks[i])
                if need_bi:
                    db_list[i] = _scaled_mm(dy2d.t(), hs[i], s)
            same_dh = len(dh_a_list) == len(dh_x_list) and all(a is b for a, b in zip(dh_a_list, dh_x_list, strict=True))
            dh_a_cat = torch.cat(dh_a_list, dim=1) if len(dh_a_list) > 1 else (dh_a_list[0] if dh_a_list else None)
            if dh_a_cat is not None:
                da_cat = torch.mm(dh_a_cat.t(), x2d)
                if len(dh_a_list) > 1:
                    for idx_i, chunk in zip(a_idx_list, da_cat.split(a_rank_list, dim=0), strict=True):
                        da_list[idx_i] = chunk
                else:
                    da_list[a_idx_list[0]] = da_cat
            if len(dh_x_list) > 1:
                return (dh_a_cat if same_dh else torch.cat(dh_x_list, dim=1)), torch.cat(a_x_list, dim=0)
            if len(dh_x_list) == 1:
                return dh_x_list[0], a_x_list[0]
            return None, None

        if side is not None:
            main = torch.cuda.current_stream(x2d.device)
            side.wait_stream(main)
            with torch.cuda.stream(side):
                dh_cat, a_cat = _run_lora_bwd()
            x2d.record_stream(side)
            h_cat.record_stream(side)
            for i, dy2d in active:
                dy2d.record_stream(side)
                a_list[i].record_stream(side)
                b_list[i].record_stream(side)
            for i, dy2d in active:
                if dx is None:
                    dx = torch.mm(dy2d, ws[i])
                else:
                    dx.addmm_(dy2d, ws[i])
            main.wait_stream(side)
            if dh_cat is not None and a_cat is not None and dx is not None:
                dh_cat.record_stream(main)
                a_cat.record_stream(main)
                dx.addmm_(dh_cat, a_cat)
            for t in da_list:
                if t is not None:
                    t.record_stream(main)
            for t in db_list:
                if t is not None:
                    t.record_stream(main)
        else:
            for i, dy2d in active:
                if need_x:
                    if dx is None:
                        dx = torch.mm(dy2d, ws[i])
                    else:
                        dx.addmm_(dy2d, ws[i])
            dh_cat, a_cat = _run_lora_bwd()
            if dh_cat is not None and a_cat is not None and dx is not None:
                dx.addmm_(dh_cat, a_cat)
        if need_x and dx is None:
            dx = torch.zeros_like(x2d)
        return (
            dx.view(ctx.shape) if dx is not None else None,
            None,
            *([None] * n),
            *da_list,
            *db_list,
        )


def _get_packed_base_weights(ws: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Lazily cache concatenated frozen base weights ``[sum(N_i), K]`` guarded by weakrefs, ptrs, and versions."""
    key = tuple(id(w) for w in ws)
    ptrs = tuple(w.data_ptr() for w in ws)
    vers = tuple(w._version for w in ws)
    entry = _packed_base_w_cache.get(key)
    if (
        entry is not None
        and entry[1] == ptrs
        and entry[2] == vers
        and all(ref() is w for ref, w in zip(entry[0], ws, strict=True))
    ):
        return entry[3]
    w_cat = torch.cat(ws, dim=0).contiguous()
    if len(_packed_base_w_cache) > 256:
        _packed_base_w_cache.clear()
    _packed_base_w_cache[key] = (tuple(weakref.ref(w) for w in ws), ptrs, vers, w_cat)
    return w_cat


class _FusedSharedLoraPacked(torch.autograd.Function):
    """Packs ``N_lora`` frozen-base dropout-free LoRA projections plus ``N_plain`` frozen plain linears sharing one
    input ``x`` into ONE base GEMM (fwd + bwd) and ONE batched ``lora_A`` GEMM."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_cat: torch.Tensor,
        out_dims: tuple[int, ...],
        scalings: tuple[float, ...],
        *ab_tensors: torch.Tensor,
    ):
        n_lora = len(scalings)
        a_list = ab_tensors[:n_lora]
        b_list = ab_tensors[n_lora : 2 * n_lora]
        shape = x.shape
        x2d = _as_2d_rows(x, shape[-1])
        side = (
            _get_lora_side_stream(x2d)
            if (n_lora > 0 and os.environ.get("HALO_LORA_PACKED_STREAM", "1") != "0")
            else None
        )
        if side is not None:
            main = torch.cuda.current_stream(x2d.device)
            side.wait_stream(main)
            with torch.cuda.stream(side):
                a_cat = torch.cat(a_list, dim=0)
                h_cat = torch.mm(x2d, a_cat.t())
            x2d.record_stream(side)
            for a in a_list:
                a.record_stream(side)
            y_cat = torch.mm(x2d, w_cat.t())
            outs_2d = y_cat.split(out_dims, dim=1)
            ranks = tuple(a.shape[0] for a in a_list)
            main.wait_stream(side)
            h_cat.record_stream(main)
            hs = h_cat.split(ranks, dim=1)
            for i in range(n_lora):
                outs_2d[i].addmm_(hs[i], b_list[i].t(), beta=1.0, alpha=scalings[i])
        else:
            y_cat = torch.mm(x2d, w_cat.t())
            outs_2d = y_cat.split(out_dims, dim=1)
            if n_lora > 0:
                a_cat = torch.cat(a_list, dim=0)
                h_cat = torch.mm(x2d, a_cat.t())
                ranks = tuple(a.shape[0] for a in a_list)
                hs = h_cat.split(ranks, dim=1)
                for i in range(n_lora):
                    outs_2d[i].addmm_(hs[i], b_list[i].t(), beta=1.0, alpha=scalings[i])
            else:
                h_cat = x2d.new_empty((0,))
                ranks = ()
        ctx.save_for_backward(x2d, w_cat, h_cat, *a_list, *b_list)
        ctx.shape = shape
        ctx.out_dims = out_dims
        ctx.scalings = scalings
        ctx.ranks = ranks
        return tuple(o.view(*shape[:-1], d) for o, d in zip(outs_2d, out_dims, strict=True))

    @staticmethod
    def backward(ctx, *dys: torch.Tensor):
        n_lora = len(ctx.scalings)
        saved = ctx.saved_tensors
        x2d, w_cat, h_cat = saved[0], saved[1], saved[2]
        a_list = saved[3 : 3 + n_lora]
        b_list = saved[3 + n_lora : 3 + 2 * n_lora]
        hs = h_cat.split(ctx.ranks, dim=1) if n_lora > 0 else ()
        need_x = ctx.needs_input_grad[0]
        n_rows = x2d.shape[0]
        dy2ds = [
            _as_2d_rows(dy, d) if dy is not None else x2d.new_zeros((n_rows, d))
            for dy, d in zip(dys, ctx.out_dims, strict=True)
        ]
        da_list: list[torch.Tensor | None] = [None] * n_lora
        db_list: list[torch.Tensor | None] = [None] * n_lora
        active_lora = [i for i in range(n_lora) if dys[i] is not None]
        def _run_packed_lora_bwd() -> tuple[torch.Tensor | None, torch.Tensor | None]:
            dh_x: list[torch.Tensor] = []
            a_x: list[torch.Tensor] = []
            dh_a: list[torch.Tensor] = []
            a_idx: list[int] = []
            a_rk: list[int] = []
            for i in active_lora:
                dy2d = dy2ds[i]
                s = ctx.scalings[i]
                need_ai = ctx.needs_input_grad[4 + i]
                need_bi = ctx.needs_input_grad[4 + n_lora + i]
                if need_x or need_ai:
                    dh = _scaled_mm(dy2d, b_list[i], s)
                    if need_x:
                        dh_x.append(dh)
                        a_x.append(a_list[i])
                    if need_ai:
                        dh_a.append(dh)
                        a_idx.append(i)
                        a_rk.append(ctx.ranks[i])
                if need_bi:
                    db_list[i] = _scaled_mm(dy2d.t(), hs[i], s)
            same_dh = len(dh_a) == len(dh_x) and all(a is b for a, b in zip(dh_a, dh_x, strict=True))
            dh_a_cat = torch.cat(dh_a, dim=1) if len(dh_a) > 1 else (dh_a[0] if dh_a else None)
            if dh_a_cat is not None:
                da_cat = torch.mm(dh_a_cat.t(), x2d)
                if len(dh_a) > 1:
                    for idx_i, chunk in zip(a_idx, da_cat.split(a_rk, dim=0), strict=True):
                        da_list[idx_i] = chunk
                else:
                    da_list[a_idx[0]] = da_cat
            if len(dh_x) > 1:
                return (dh_a_cat if same_dh else torch.cat(dh_x, dim=1)), torch.cat(a_x, dim=0)
            if len(dh_x) == 1:
                return dh_x[0], a_x[0]
            return None, None

        side = (
            _get_lora_side_stream(x2d)
            if (need_x and active_lora and os.environ.get("HALO_LORA_PACKED_STREAM", "1") != "0")
            else None
        )
        if side is not None:
            main = torch.cuda.current_stream(x2d.device)
            side.wait_stream(main)
            with torch.cuda.stream(side):
                dh_cat, a_cat = _run_packed_lora_bwd()
            x2d.record_stream(side)
            h_cat.record_stream(side)
            for i in active_lora:
                dy2ds[i].record_stream(side)
                a_list[i].record_stream(side)
                b_list[i].record_stream(side)
            dx = torch.mm(torch.cat(dy2ds, dim=1), w_cat)
            main.wait_stream(side)
            if dh_cat is not None and a_cat is not None:
                dh_cat.record_stream(main)
                a_cat.record_stream(main)
                dx.addmm_(dh_cat, a_cat)
            for t in da_list:
                if t is not None:
                    t.record_stream(main)
            for t in db_list:
                if t is not None:
                    t.record_stream(main)
        else:
            dx = torch.mm(torch.cat(dy2ds, dim=1), w_cat) if need_x else None
            dh_cat, a_cat = _run_packed_lora_bwd()
            if dh_cat is not None and a_cat is not None and dx is not None:
                dx.addmm_(dh_cat, a_cat)
        return (
            dx.view(ctx.shape) if dx is not None else None,
            None,
            None,
            None,
            *da_list,
            *db_list,
        )


def fused_shared_lora_packed(
    x: torch.Tensor,
    lora_specs: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float], ...],
    extra_weights: tuple[torch.Tensor, ...] = (),
) -> tuple[torch.Tensor, ...]:
    """Single packed base GEMM over ``lora_specs`` + ``extra_weights`` sharing ``x`` (caches concatenated weights)."""
    ws = tuple(sp[0] for sp in lora_specs) + extra_weights
    w_cat = _get_packed_base_weights(ws)
    out_dims = tuple(w.shape[0] for w in ws)
    a_list = tuple(sp[1] for sp in lora_specs)
    b_list = tuple(sp[2] for sp in lora_specs)
    scalings = tuple(sp[3] for sp in lora_specs)
    return _FusedSharedLoraPacked.apply(x, w_cat, out_dims, scalings, *a_list, *b_list)


def fused_shared_lora(
    x: torch.Tensor,
    specs: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float], ...],
) -> tuple[torch.Tensor, ...]:
    """``N`` frozen-base dropout-free LoRA projections sharing ``x``, batching ``lora_A`` into one GEMM."""
    ws = tuple(sp[0] for sp in specs)
    a_list = tuple(sp[1] for sp in specs)
    b_list = tuple(sp[2] for sp in specs)
    scalings = tuple(sp[3] for sp in specs)
    return _FusedSharedLoraN.apply(x, scalings, *ws, *a_list, *b_list)


# ---------------------------------------------------------------------------
# 7. Fused Sigmoid Biased Top-K Router (E <= 256, K <= 16)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows"])
def _sigmoid_biased_topk_fwd_kernel(
    logits_ptr,
    bias_ptr,
    indices_ptr,
    weights_ptr,
    scores_sel_ptr,
    sum_sel_ptr,
    n_rows,
    sl,
    route_scale,
    eps,
    HAS_BIAS: tl.constexpr,
    N_EXPERTS: tl.constexpr,
    E_PAD: tl.constexpr,
    TOP_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    e = tl.arange(0, E_PAD)
    emask = e < N_EXPERTS
    raw = tl.load(logits_ptr + row * sl + e, mask=emask, other=-float("inf")).to(tl.float32)
    scores = tl.where(emask, tl.sigmoid(raw), 0.0)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + e, mask=emask, other=0.0).to(tl.float32)
        sel = tl.where(emask, scores + bias, -float("inf"))
    else:
        sel = tl.where(emask, scores, -float("inf"))

    idx_row = indices_ptr + row * TOP_K
    sc_row = scores_sel_ptr + row * TOP_K
    K_PAD: tl.constexpr = 16 if TOP_K > 8 else (8 if TOP_K > 4 else (4 if TOP_K > 2 else 2))
    kk = tl.arange(0, K_PAD)
    kmask = kk < TOP_K
    idx_vec = tl.zeros((K_PAD,), dtype=tl.int64)
    sc_vec = tl.zeros((K_PAD,), dtype=tl.float32)
    sum_s = 0.0
    for k in tl.static_range(TOP_K):
        _, best_i = tl.max(sel, axis=0, return_indices=True)
        best_i64 = best_i.to(tl.int64)
        s_val = tl.sum(tl.where(e == best_i, scores, 0.0), axis=0)
        is_k = kk == k
        idx_vec = tl.where(is_k, best_i64, idx_vec)
        sc_vec = tl.where(is_k, s_val, sc_vec)
        sum_s += s_val
        sel = tl.where(e == best_i, -float("inf"), sel)
    tl.store(idx_row + kk, idx_vec, mask=kmask)
    tl.store(sc_row + kk, sc_vec, mask=kmask)
    tl.store(sum_sel_ptr + row, sum_s)
    inv_denom = route_scale / (sum_s + eps)
    tl.store(weights_ptr + row * TOP_K + kk, sc_vec * inv_denom, mask=kmask)


@triton.jit(do_not_specialize=["n_rows"])
def _sigmoid_biased_topk_bwd_kernel(
    dw_ptr,
    indices_ptr,
    scores_sel_ptr,
    sum_sel_ptr,
    dlogits_ptr,
    n_rows,
    sdl,
    route_scale,
    eps,
    TOP_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    denom = tl.load(sum_sel_ptr + row) + eps
    inv_denom = route_scale / denom
    idx_row = indices_ptr + row * TOP_K
    sc_row = scores_sel_ptr + row * TOP_K
    dw_row = dw_ptr + row * TOP_K
    dot = 0.0
    for k in tl.static_range(TOP_K):
        dot += tl.load(dw_row + k).to(tl.float32) * tl.load(sc_row + k)
    mean_term = dot / denom
    out_row = dlogits_ptr + row * sdl
    for k in tl.static_range(TOP_K):
        idx = tl.load(idx_row + k)
        s_val = tl.load(sc_row + k)
        ds = (tl.load(dw_row + k).to(tl.float32) - mean_term) * inv_denom
        tl.store(out_row + idx, ds * s_val * (1.0 - s_val))


class _FusedSigmoidBiasedTopK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, bias: torch.Tensor | None, top_k: int, route_scale: float, eps: float):
        n_rows, n_experts = logits.shape
        l2d = logits.float().contiguous()
        b1d = bias.float().contiguous() if bias is not None else l2d
        indices = torch.empty((n_rows, top_k), device=logits.device, dtype=torch.long)
        weights = torch.empty((n_rows, top_k), device=logits.device, dtype=torch.float32)
        scores_sel = torch.empty((n_rows, top_k), device=logits.device, dtype=torch.float32)
        sum_sel = torch.empty((n_rows,), device=logits.device, dtype=torch.float32)
        e_pad = triton.next_power_of_2(n_experts)
        if n_rows > 0:
            _sigmoid_biased_topk_fwd_kernel[(n_rows,)](
                l2d,
                b1d,
                indices,
                weights,
                scores_sel,
                sum_sel,
                n_rows,
                l2d.stride(0),
                float(route_scale),
                float(eps),
                HAS_BIAS=(bias is not None),
                N_EXPERTS=n_experts,
                E_PAD=e_pad,
                TOP_K=top_k,
                num_warps=2 if e_pad <= 128 else 4,
            )
        ctx.save_for_backward(indices, scores_sel, sum_sel)
        ctx.n_experts = n_experts
        ctx.logits_dtype = logits.dtype
        ctx.top_k = top_k
        ctx.route_scale = float(route_scale)
        ctx.eps = float(eps)
        ctx.mark_non_differentiable(indices)
        return indices, weights

    @staticmethod
    def backward(ctx, _d_idx, dw: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        indices, scores_sel, sum_sel = ctx.saved_tensors
        n_rows = indices.shape[0]
        dlogits = torch.zeros((n_rows, ctx.n_experts), device=dw.device, dtype=ctx.logits_dtype)
        if n_rows > 0:
            dw_c = dw.float().contiguous()
            _sigmoid_biased_topk_bwd_kernel[(n_rows,)](
                dw_c,
                indices,
                scores_sel,
                sum_sel,
                dlogits,
                n_rows,
                dlogits.stride(0),
                ctx.route_scale,
                ctx.eps,
                TOP_K=ctx.top_k,
                num_warps=1,
            )
        return dlogits, None, None, None, None


def fused_sigmoid_biased_topk(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    top_k: int,
    route_scale: float,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Register-only sigmoid + selection-only bias + top-k + unbiased renorm + ``route_scale`` for ``E <= 256``."""
    return _FusedSigmoidBiasedTopK.apply(logits, bias, top_k, route_scale, eps)


@triton.jit(do_not_specialize=["n_rows"])
def _router_fwd_tf32x3_splitk_kernel(
    x_ptr,
    w_ptr,
    part_ptr,
    n_rows,
    sx_m,
    sw_e,
    sp_k,
    sp_m,
    H: tl.constexpr,
    E: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    re = tl.arange(0, E)
    m_ok = rm < n_rows
    k_per = H // SPLIT_K
    k_start = pid_k * k_per
    acc = tl.zeros((BLOCK_M, E), dtype=tl.float32)
    for k_off in range(0, k_per, BLOCK_K):
        rk = k_start + k_off + tl.arange(0, BLOCK_K)
        x_t = tl.load(x_ptr + rm[:, None] * sx_m + rk[None, :], mask=m_ok[:, None], other=0.0).to(tl.float32)
        w_t = tl.load(w_ptr + re[None, :] * sw_e + rk[:, None]).to(tl.float32)
        acc = tl.dot(x_t, w_t, acc, input_precision="tf32x3")
    tl.store(part_ptr + pid_k.to(tl.int64) * sp_k + rm[:, None] * sp_m + re[None, :], acc, mask=m_ok[:, None])


_router_bf16x3_cache: dict[int, tuple[weakref.ref[torch.Tensor], int, int, tuple[int, ...], torch.device, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_router_bf16x3_slices(w_c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if w_c.requires_grad or w_c.dtype != torch.float32:
        return None
    key = id(w_c)
    ptr = w_c.data_ptr()
    ver = w_c._version
    shape = tuple(w_c.shape)
    entry = _router_bf16x3_cache.get(key)
    if entry is not None and entry[0]() is w_c and entry[1] == ptr and entry[2] == ver and entry[3] == shape and entry[4] == w_c.device:
        return entry[5], entry[6], entry[7]
    if torch.cuda.is_current_stream_capturing():
        return None
    w0 = w_c.to(torch.bfloat16).contiguous()
    r1 = w_c - w0.float()
    w1 = r1.to(torch.bfloat16).contiguous()
    w2 = (r1 - w1.float()).to(torch.bfloat16).contiguous()
    if len(_router_bf16x3_cache) > 128:
        _router_bf16x3_cache.clear()
    _router_bf16x3_cache[key] = (weakref.ref(w_c), ptr, ver, shape, w_c.device, w0, w1, w2)
    return w0, w1, w2


@triton.jit(do_not_specialize=["n_rows"])
def _router_fwd_bf16x3_splitk_kernel(
    x_ptr,
    w0_ptr,
    w1_ptr,
    w2_ptr,
    out_ptr,
    n_rows,
    sx_m,
    sw_e,
    so_k,
    so_m,
    H: tl.constexpr,
    E: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Exact 24-bit Ozaki bf16x3 router GEMM for exact bf16 inputs and decomposed fp32 frozen weights."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    re = tl.arange(0, E)
    m_ok = rm < n_rows
    k_per_split: tl.constexpr = H // SPLIT_K
    k_start = pid_k * k_per_split
    acc0 = tl.zeros((BLOCK_M, E), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, E), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, E), dtype=tl.float32)
    for k_off in range(0, k_per_split, BLOCK_K):
        rk = k_start + k_off + tl.arange(0, BLOCK_K)
        x_t = tl.load(x_ptr + rm[:, None] * sx_m + rk[None, :], mask=m_ok[:, None], other=0.0)
        w_idx = re[None, :] * sw_e + rk[:, None]
        acc0 = tl.dot(x_t, tl.load(w0_ptr + w_idx), acc0, out_dtype=tl.float32)
        acc1 = tl.dot(x_t, tl.load(w1_ptr + w_idx), acc1, out_dtype=tl.float32)
        acc2 = tl.dot(x_t, tl.load(w2_ptr + w_idx), acc2, out_dtype=tl.float32)
    res = acc0 + (acc1 + acc2)
    tl.store(out_ptr + pid_k * so_k + rm[:, None] * so_m + re[None, :], res, mask=m_ok[:, None])


@triton.jit(do_not_specialize=["n_rows"])
def _router_fwd_bf16_exact_splitk_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    n_rows,
    sx_m,
    sw_e,
    so_k,
    so_m,
    H: tl.constexpr,
    E: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Exact single-pass bf16xbf16->fp32 router GEMM (8b*8b=16b fits fp32 mantissa with zero truncation)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    re = tl.arange(0, E)
    m_ok = rm < n_rows
    k_per_split: tl.constexpr = H // SPLIT_K
    k_start = pid_k * k_per_split
    acc = tl.zeros((BLOCK_M, E), dtype=tl.float32)
    for k_off in range(0, k_per_split, BLOCK_K):
        rk = k_start + k_off + tl.arange(0, BLOCK_K)
        x_t = tl.load(x_ptr + rm[:, None] * sx_m + rk[None, :], mask=m_ok[:, None], other=0.0)
        w_t = tl.load(w_ptr + re[None, :] * sw_e + rk[:, None])
        acc = tl.dot(x_t, w_t, acc, out_dtype=tl.float32)
    tl.store(out_ptr + pid_k * so_k + rm[:, None] * so_m + re[None, :], acc, mask=m_ok[:, None])


@triton.jit(do_not_specialize=["n_rows"])
def _router_fwd_fp32xbf16_ozaki_splitk_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    n_rows,
    sx_m,
    sw_e,
    so_k,
    so_m,
    H: tl.constexpr,
    E: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Exact 24-bit Ozaki fp32(bf16x3) x bf16 -> fp32 router GEMM with in-register activation slicing."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    re = tl.arange(0, E)
    m_ok = rm < n_rows
    k_per_split: tl.constexpr = H // SPLIT_K
    k_start = pid_k * k_per_split
    acc0 = tl.zeros((BLOCK_M, E), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, E), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, E), dtype=tl.float32)
    for k_off in range(0, k_per_split, BLOCK_K):
        rk = k_start + k_off + tl.arange(0, BLOCK_K)
        xf = tl.load(x_ptr + rm[:, None] * sx_m + rk[None, :], mask=m_ok[:, None], other=0.0)
        x0 = xf.to(tl.bfloat16)
        r1 = xf - x0.to(tl.float32)
        x1 = r1.to(tl.bfloat16)
        x2 = (r1 - x1.to(tl.float32)).to(tl.bfloat16)
        w_t = tl.load(w_ptr + re[None, :] * sw_e + rk[:, None])
        acc0 = tl.dot(x0, w_t, acc0, out_dtype=tl.float32)
        acc1 = tl.dot(x1, w_t, acc1, out_dtype=tl.float32)
        acc2 = tl.dot(x2, w_t, acc2, out_dtype=tl.float32)
    res = acc0 + (acc1 + acc2)
    tl.store(out_ptr + pid_k * so_k + rm[:, None] * so_m + re[None, :], res, mask=m_ok[:, None])


@triton.jit(do_not_specialize=["n_rows"])
def _router_fwd_tf32x3_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    n_rows,
    sx_m,
    sw_e,
    so_m,
    H: tl.constexpr,
    E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    rm = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    re = tl.arange(0, E)
    m_ok = rm < n_rows
    acc = tl.zeros((BLOCK_M, E), dtype=tl.float32)
    for k0 in range(0, H, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        if IS_BF16:
            x_t = tl.load(x_ptr + rm[:, None] * sx_m + rk[None, :], mask=m_ok[:, None], other=0.0).to(tl.bfloat16)
            w_t = tl.load(w_ptr + re[None, :] * sw_e + rk[:, None]).to(tl.bfloat16)
            acc = tl.dot(x_t, w_t, acc, out_dtype=tl.float32)
        else:
            x_t = tl.load(x_ptr + rm[:, None] * sx_m + rk[None, :], mask=m_ok[:, None], other=0.0).to(tl.float32)
            w_t = tl.load(w_ptr + re[None, :] * sw_e + rk[:, None]).to(tl.float32)
            acc = tl.dot(x_t, w_t, acc, input_precision="tf32x3")
    tl.store(out_ptr + rm[:, None] * so_m + re[None, :], acc, mask=m_ok[:, None])


@triton.jit(do_not_specialize=["n_rows"])
def _sparse_topk_router_bwd_kernel(
    dw_ptr,
    idx_ptr,
    sc_ptr,
    sum_ptr,
    w_ptr,
    dflat_ptr,
    n_rows,
    sw_e,
    sdf_m,
    route_scale,
    eps,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Exact IEEE fp32 sparse gather-sum backward over the ``TOP_K`` nonzero router gradients (skips dense dlogits)."""
    row = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)
    if row >= n_rows:
        return
    rh = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    h_ok = rh < H
    denom = tl.load(sum_ptr + row) + eps
    inv_denom = route_scale / denom
    idx_base = idx_ptr + row * TOP_K
    sc_base = sc_ptr + row * TOP_K
    dw_base = dw_ptr + row * TOP_K
    dot = 0.0
    for k in tl.static_range(TOP_K):
        dot += tl.load(dw_base + k).to(tl.float32) * tl.load(sc_base + k)
    mean_term = dot / denom
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        e_id = tl.load(idx_base + k).to(tl.int64)
        s_val = tl.load(sc_base + k)
        ds = (tl.load(dw_base + k).to(tl.float32) - mean_term) * inv_denom
        dl = ds * s_val * (1.0 - s_val)
        w_vec = tl.load(w_ptr + e_id * sw_e + rh, mask=h_ok, other=0.0).to(tl.float32)
        acc += dl * w_vec
    tl.store(dflat_ptr + row * sdf_m + rh, acc.to(dflat_ptr.dtype.element_ty), mask=h_ok)


class _FusedLinearSigmoidBiasedTopK(torch.autograd.Function):
    """Fused frozen-weight fp32 router projection + sigmoid biased top-k with sparse exact IEEE fp32 backward."""

    @staticmethod
    def forward(
        ctx,
        flat: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        route_scale: float,
        eps: float,
    ):
        n_rows, hidden = flat.shape
        n_experts = weight.shape[0]
        x_c = flat if flat.is_contiguous() else flat.contiguous()
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        e_pad = triton.next_power_of_2(n_experts)
        if n_rows > 0 and n_experts == e_pad and n_experts >= 16 and hidden % 64 == 0:
            use_fast_router = os.environ.get("HALO_ROUTER_BF16X3", "1") != "0" and hidden % 256 == 0
            if use_fast_router and x_c.dtype == torch.bfloat16 and w_c.dtype == torch.bfloat16:
                block_m = 32 if n_rows <= 1024 else 64
                split_k = 4 if n_rows <= 2048 else (3 if (n_rows <= 6144 and hidden % 192 == 0) else 1)
                if split_k == 1:
                    logits = torch.empty((n_rows, n_experts), device=flat.device, dtype=torch.float32)
                    _router_fwd_bf16_exact_splitk_kernel[(triton.cdiv(n_rows, block_m), 1)](
                        x_c, w_c, logits, n_rows, x_c.stride(0), w_c.stride(0),
                        0, logits.stride(0), H=hidden, E=n_experts, SPLIT_K=1, BLOCK_M=block_m, BLOCK_K=64,
                        num_warps=4, num_stages=4,
                    )
                else:
                    part = torch.empty((split_k, n_rows, n_experts), device=flat.device, dtype=torch.float32)
                    _router_fwd_bf16_exact_splitk_kernel[(triton.cdiv(n_rows, block_m), split_k)](
                        x_c, w_c, part, n_rows, x_c.stride(0), w_c.stride(0),
                        part.stride(0), part.stride(1), H=hidden, E=n_experts, SPLIT_K=split_k,
                        BLOCK_M=block_m, BLOCK_K=64, num_warps=4, num_stages=4,
                    )
                    logits = part.sum(dim=0)
            elif use_fast_router and x_c.dtype == torch.float32 and w_c.dtype == torch.bfloat16:
                block_m = 32 if n_rows <= 1024 else 64
                split_k = 4 if n_rows <= 2048 else (3 if (n_rows <= 6144 and hidden % 192 == 0) else 2)
                part = torch.empty((split_k, n_rows, n_experts), device=flat.device, dtype=torch.float32)
                _router_fwd_fp32xbf16_ozaki_splitk_kernel[(triton.cdiv(n_rows, block_m), split_k)](
                    x_c, w_c, part, n_rows, x_c.stride(0), w_c.stride(0),
                    part.stride(0), part.stride(1), H=hidden, E=n_experts, SPLIT_K=split_k,
                    BLOCK_M=block_m, BLOCK_K=64, num_warps=4, num_stages=3,
                )
                logits = part.sum(dim=0)
            elif (
                use_fast_router
                and x_c.dtype == torch.bfloat16
                and (bf16_slices := _get_router_bf16x3_slices(w_c)) is not None
            ):
                w0, w1, w2 = bf16_slices
                block_m = 32 if n_rows <= 1024 else 64
                split_k = 4 if n_rows <= 2048 else (3 if (n_rows <= 6144 and hidden % 192 == 0) else 2)
                if split_k == 1:
                    logits = torch.empty((n_rows, n_experts), device=flat.device, dtype=torch.float32)
                    _router_fwd_bf16x3_splitk_kernel[(triton.cdiv(n_rows, block_m), 1)](
                        x_c, w0, w1, w2, logits, n_rows, x_c.stride(0), w0.stride(0),
                        0, logits.stride(0), H=hidden, E=n_experts, SPLIT_K=1, BLOCK_M=block_m, BLOCK_K=64,
                        num_warps=4, num_stages=3,
                    )
                else:
                    part = torch.empty((split_k, n_rows, n_experts), device=flat.device, dtype=torch.float32)
                    _router_fwd_bf16x3_splitk_kernel[(triton.cdiv(n_rows, block_m), split_k)](
                        x_c, w0, w1, w2, part, n_rows, x_c.stride(0), w0.stride(0),
                        part.stride(0), part.stride(1), H=hidden, E=n_experts, SPLIT_K=split_k,
                        BLOCK_M=block_m, BLOCK_K=64, num_warps=4, num_stages=3,
                    )
                    logits = part.sum(dim=0)
            else:
                # Keep tf32x3 on fp32xfp32 router projections to match upstream fp32 routing without top-k boundary flips.
                split_k = (
                    4
                    if (n_rows <= 2048 and hidden % 256 == 0)
                    else (3 if (n_rows <= 6144 and hidden % 192 == 0) else 1)
                )
                if split_k > 1:
                    block_m = 16 if n_rows <= 1024 else (32 if n_rows <= 4096 else 64)
                    part = torch.empty((split_k, n_rows, n_experts), device=flat.device, dtype=torch.float32)
                    _router_fwd_tf32x3_splitk_kernel[(triton.cdiv(n_rows, block_m), split_k)](
                        x_c,
                        w_c,
                        part,
                        n_rows,
                        x_c.stride(0),
                        w_c.stride(0),
                        part.stride(0),
                        part.stride(1),
                        H=hidden,
                        E=n_experts,
                        SPLIT_K=split_k,
                        BLOCK_M=block_m,
                        BLOCK_K=64,
                        num_warps=4,
                        num_stages=4,
                    )
                    logits = part.sum(dim=0)
                else:
                    logits = torch.empty((n_rows, n_experts), device=flat.device, dtype=torch.float32)
                    _router_fwd_tf32x3_kernel[(triton.cdiv(n_rows, 32),)](
                        x_c,
                        w_c,
                        logits,
                        n_rows,
                        x_c.stride(0),
                        w_c.stride(0),
                        logits.stride(0),
                        H=hidden,
                        E=n_experts,
                        BLOCK_M=32,
                        BLOCK_K=64,
                        IS_BF16=False,
                        num_warps=4,
                        num_stages=4,
                    )
        else:
            with torch.amp.autocast("cuda", enabled=False):
                logits = F.linear(x_c.float(), w_c.float())
        b1d = bias.float().contiguous() if bias is not None else logits
        indices = torch.empty((n_rows, top_k), device=flat.device, dtype=torch.long)
        weights = torch.empty((n_rows, top_k), device=flat.device, dtype=torch.float32)
        scores_sel = torch.empty((n_rows, top_k), device=flat.device, dtype=torch.float32)
        sum_sel = torch.empty((n_rows,), device=flat.device, dtype=torch.float32)
        if n_rows > 0:
            _sigmoid_biased_topk_fwd_kernel[(n_rows,)](
                logits,
                b1d,
                indices,
                weights,
                scores_sel,
                sum_sel,
                n_rows,
                logits.stride(0),
                float(route_scale),
                float(eps),
                HAS_BIAS=(bias is not None),
                N_EXPERTS=n_experts,
                E_PAD=e_pad,
                TOP_K=top_k,
                num_warps=2 if e_pad <= 128 else 4,
            )
        ctx.save_for_backward(indices, scores_sel, sum_sel, w_c)
        ctx.hidden = hidden
        ctx.in_dtype = flat.dtype
        ctx.top_k = top_k
        ctx.route_scale = float(route_scale)
        ctx.eps = float(eps)
        ctx.mark_non_differentiable(indices)
        return indices, weights

    @staticmethod
    def backward(ctx, _d_idx, dw: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        indices, scores_sel, sum_sel, w_c = ctx.saved_tensors
        n_rows = indices.shape[0]
        dflat = torch.empty((n_rows, ctx.hidden), device=dw.device, dtype=ctx.in_dtype)
        if n_rows > 0:
            dw_c = dw.float().contiguous()
            block_h = 256
            _sparse_topk_router_bwd_kernel[(n_rows, triton.cdiv(ctx.hidden, block_h))](
                dw_c,
                indices,
                scores_sel,
                sum_sel,
                w_c,
                dflat,
                n_rows,
                w_c.stride(0),
                dflat.stride(0),
                ctx.route_scale,
                ctx.eps,
                H=ctx.hidden,
                TOP_K=ctx.top_k,
                BLOCK_H=block_h,
                num_warps=2,
            )
        return dflat, None, None, None, None, None


def fused_linear_sigmoid_biased_topk(
    flat: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    top_k: int,
    route_scale: float,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused frozen-weight ``flat @ weight.T`` (``tf32x3``) + sigmoid biased top-k with exact IEEE sparse backward."""
    return _FusedLinearSigmoidBiasedTopK.apply(flat, weight, bias, top_k, route_scale, eps)


def warm_inkling2_kernels(
    device: torch.device,
    dtype: torch.dtype,
    hidden_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    d_rel: int,
    conv_kernel_size: int,
    gate_rank: int | None,
    num_experts: int,
    top_k: int,
) -> None:
    """Compile the Inkling 2 Triton binaries at load so no first-step launch compiles mid-training."""
    if device.type != "cuda" or dtype == torch.float64:
        return
    t = 4
    # Block / message attention residuals (bf16 & fp32 partial, K=1..4, Q in {1, 3, 4}).
    b_bf16 = [torch.zeros((1, t, hidden_size), device=device, dtype=dtype, requires_grad=True) for _ in range(4)]
    p_bf16 = torch.zeros((1, t, hidden_size), device=device, dtype=dtype, requires_grad=True)
    p_fp32 = torch.zeros((1, t, hidden_size), device=device, dtype=torch.float32, requires_grad=True)
    for k in (1, 2, 3, 4):
        for nq, part in ((1, p_bf16), (1, p_fp32), (3, p_bf16)):
            q = torch.zeros((nq, hidden_size), device=device, dtype=torch.float32)
            out = fused_block_attn_res(tuple(b_bf16[:k]), part, q)
            out.sum().backward()
    if gate_rank is not None:
        q4 = torch.zeros((4, hidden_size), device=device, dtype=torch.float32)
        fused_block_attn_res((b_bf16[0],), p_bf16, q4).sum().backward()

    # RMSNorm (fp32 -> bf16 and bf16 -> bf16).
    w_ln = torch.ones((hidden_size,), device=device, dtype=dtype)
    for x_in in (p_fp32, p_bf16):
        fused_rms_norm(x_in, w_ln, 1e-6, out_dtype=dtype).sum().backward()

    # Static short convolutions (hidden_size and num_kv_heads * head_dim).
    for width in dict.fromkeys((hidden_size, num_kv_heads * head_dim)):
        x = torch.zeros((1, t, width), device=device, dtype=dtype, requires_grad=True)
        w = torch.zeros((width, 1, conv_kernel_size), device=device, dtype=torch.float32)
        fused_short_conv(x, w, None, None, None).sum().backward()
        if width == hidden_size:
            res_bf = torch.zeros((1, t, width), device=device, dtype=dtype, requires_grad=True)
            res_fp = torch.zeros((1, t, width), device=device, dtype=torch.float32, requires_grad=True)
            fused_short_conv(x, w, None, None, None, res_add=res_bf, out_dtype=torch.float32).sum().backward()
            fused_short_conv(x, w, None, None, None, res_add=res_fp, out_dtype=dtype).sum().backward()

    # Dynamic short convolution (KV width).
    kv_w = num_kv_heads * head_dim
    x_kv = torch.zeros((1, t, kv_w), device=device, dtype=dtype, requires_grad=True)
    dyn_w = torch.zeros((1, t, num_kv_heads * conv_kernel_size), device=device, dtype=dtype, requires_grad=True)
    sw = torch.zeros((conv_kernel_size, kv_w), device=device, dtype=dtype)
    fused_dynamic_short_conv(x_kv, dyn_w, sw, None, None).sum().backward()

    # MessageGate + fused MessageGate-RMSNorm (warm both run dtype and fp32 weights, BLOCK_M=16 & 32).
    if gate_rank is not None:
        wd = torch.zeros((gate_rank, 2 * hidden_size), device=device, dtype=dtype)
        for t_mg in (t, 2050):
            h_g = torch.zeros((1, t_mg, hidden_size), device=device, dtype=torch.float32, requires_grad=True)
            m_g = torch.zeros((1, t_mg, hidden_size), device=device, dtype=torch.float32, requires_grad=True)
            for w_dt in dict.fromkeys((dtype, torch.float32)):
                wf = torch.zeros((hidden_size, gate_rank), device=device, dtype=w_dt)
                wm = torch.zeros((hidden_size, gate_rank), device=device, dtype=w_dt)
                fused_message_gate(h_g, m_g, wd, wf, wm).sum().backward()
                fused_message_gate_rms_norm(h_g, m_g, wd, wf, wm, w_ln, out_dtype=dtype).sum().backward()
            del h_g, m_g

    # Head norms (Q, K, V, rel_bias).
    pos = torch.arange(t, device=device).unsqueeze(0)
    xq = torch.zeros((1, t, num_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
    sq = torch.ones((num_heads, head_dim), device=device, dtype=dtype)
    fused_head_norm_transpose(xq, mode=1, scale=sq, threshold=22.6, transpose_bhsd=True).sum().backward()
    fused_head_norm_transpose(
        xq, mode=2, scale=sq, position_ids=pos, threshold=22.6, log_alpha=0.1, log_n_floor=8192.0, transpose_bhsd=True
    ).sum().backward()
    xk = torch.zeros((1, t, num_kv_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
    fused_head_norm_transpose(xk, mode=0, threshold=22.6, transpose_bhsd=True).sum().backward()
    fused_head_norm_transpose(xk, mode=3, eps=1e-6, transpose_bhsd=True).sum().backward()
    xr = torch.zeros((1, t, num_heads, d_rel), device=device, dtype=dtype, requires_grad=True)
    sr = torch.ones((num_heads, d_rel), device=device, dtype=dtype)
    fused_head_norm_transpose(xr, mode=1, scale=sr, threshold=8.0, transpose_bhsd=False).sum().backward()
    fused_head_norm_transpose(
        xr, mode=2, scale=sr, position_ids=pos, threshold=8.0, log_alpha=0.1, log_n_floor=8192.0, transpose_bhsd=False
    ).sum().backward()

    # Sigmoid output gate (contiguous 1D and row-strided 2D slice from packed attention base GEMM).
    a_g = torch.zeros((1, t, num_heads * head_dim), device=device, dtype=dtype, requires_grad=True)
    g_g = torch.zeros_like(a_g, requires_grad=True)
    sigmoid_gate(a_g, g_g).sum().backward()
    g_wide = torch.zeros((1, t, num_heads * head_dim + 64), device=device, dtype=dtype, requires_grad=True)
    sigmoid_gate(a_g, g_wide[:, :, : num_heads * head_dim]).sum().backward()

    # Sigmoid biased top-k router (standalone + frozen-weight sparse-backward).
    if num_experts <= 256 and top_k <= 16:
        rl = torch.zeros((t, num_experts), device=device, dtype=torch.float32, requires_grad=True)
        rb = torch.zeros((num_experts,), device=device, dtype=torch.float32)
        _, rw = fused_sigmoid_biased_topk(rl, rb, top_k, 8.0)
        rw.sum().backward()
        rx = torch.zeros((t, hidden_size), device=device, dtype=dtype, requires_grad=True)
        for w_dt in dict.fromkeys((dtype, torch.float32)):
            rw_mat = torch.zeros((num_experts, hidden_size), device=device, dtype=w_dt)
            _, rwf = fused_linear_sigmoid_biased_topk(rx, rw_mat, rb, top_k, 8.0)
            rwf.sum().backward()
