"""The ``sdpa_flex_sliding`` attention: masked causal layers on compiled FlexAttention, wide-head global layers on
matmul attention or, on packed rows past its budget, mem-efficient attention per document; the rest on ``sdpa``."""

from __future__ import annotations

import functools
import importlib
import inspect
import logging

import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag, env_non_negative_int, env_str
from halo.hardware import is_blackwell_gpu, is_hopper_gpu
from halo.kernels.flash_wide_head import WIDE_FLASH_HEAD_DIM, warm_wide_flash_kernels, wide_flash_attention
from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype
from halo.kernels.fused_causal_softmax import (
    expand_kv_gqa2,
    fused_causal_matmul_global_attention,
    reduce_dkv_gqa2,
    transpose_bhsd_to_bshd,
    warm_attention_layout_kernels,
)
from halo.log import warn_once
from halo.models.attention.gpt_oss_sinks import uses_gpt_oss_sinks
from halo.models.attention.layout import AttentionCall, attention_call, attention_calls, has_sliding_window_layers
from halo.models.attention.selection import (
    FLASH_MAX_HEAD_DIM,
    declared_model_class,
    effective_attn_implementation,
    flash_kernel,
    has_attention_logit_softcap,
    has_head_dim_beyond_flash,
)

logger = logging.getLogger(__name__)

SDPA_FLEX_SLIDING = "sdpa_flex_sliding"

# A call carrying any of these keeps SDPA.
_SDPA_ONLY_KWARGS = ("s_aux", "softcap", "position_bias")

# Saved for backward per score: the fp32 softmax output and the 16-bit weights.
_SAVED_BYTES_PER_SCORE = 6
# 16 heads at 4,096 tokens per row; past it a global layer moves to mem-efficient SDPA.
MATMUL_GLOBAL_BUDGET_BYTES = 2 * 2**30

# Tuned on Gemma 4's head_dim-256 sliding layers on SM100+. A length-dependent choice would be a guard the compiled
# kernel recompiles on.
_SM100_SLIDING_KERNEL_OPTIONS = {
    "BLOCK_M": 128,
    "BLOCK_N": 64,
    "BLOCK_M1": 32,
    "BLOCK_N1": 64,
    "BLOCK_M2": 64,
    "BLOCK_N2": 32,
    "num_warps": 8,
    "num_stages": 2,
}
_SM90_SLIDING_KERNEL_OPTIONS = {"USE_TMA": True}
_TUNED_HEAD_DIM = 256

# FlexAttention's block-sparsity tile.
FLEX_TILE = 128
_TILE = FLEX_TILE
# The narrowest query/key or value head Inductor's FlexAttention kernel takes (``tl.dot``'s minimum); a narrower
# one keeps SDPA, as a head wider than FLASH_MAX_HEAD_DIM does.
FLEX_MIN_HEAD_DIM = 16
# Query rows of a dense mask reduced to key runs per pass, to bound the temporaries.
_INTERVAL_ROWS = 256

# On the dense mask (empty for a mask SDPA serves), so every layer of a forward shares them and they are freed with it.
BLOCK_MASKS_ATTR = "_flex_sliding_block_masks"
BLOCK_MASKS_SHARED_ATTR = "_flex_sliding_block_masks_shared"
_DOCUMENTS_ATTR = "_flex_sliding_documents"
SLIDING_DOCUMENTS_ATTR = "_flex_sliding_window_documents"
STATIC_SLIDING_CAUSAL_ATTR = "_halo_static_sliding_causal"
_triu_mask_cache: dict[tuple[int, int, int], torch.Tensor] = {}
_eff_causal_bias_cache: dict[tuple[int, int, torch.dtype], torch.Tensor] = {}
# ``custom_mask_type`` of the mem-efficient kernel: causal from each document's first query and key.
_CAUSAL_FROM_TOP_LEFT = 1

# Every call has one shape family per attention signature (one padded row, a block mask, autocast off, all
# inputs requiring grad or none), so it compiles twice, a training and a forward-only graph, both at warm-up.
_compiled_flex = torch.compile(flex_attention, dynamic=True)

# The deterministic-algorithms mode the warm-up compiled under, ``None`` in a process that ran none.
_warmed_deterministic: bool | None = None

_warned_unwarmed_calls: set[tuple] = set()


def _pad_to_tile(length: int) -> int:
    return -length % FLEX_TILE


def key_intervals(allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Per query, the first and last key of a boolean ``[Q, K]`` mask as int32 ``[Q]`` tensors (an empty row gets
    ``first = K``, ``last = -1``), or ``None`` when some query's keys are not one contiguous run."""
    q_len, kv_len = allowed.shape
    first = torch.empty(q_len, dtype=torch.int32, device=allowed.device)
    last = torch.empty_like(first)
    contiguous = torch.ones((), dtype=torch.bool, device=allowed.device)
    for start in range(0, q_len, _INTERVAL_ROWS):
        rows = allowed[start : start + _INTERVAL_ROWS]
        count = rows.sum(dim=-1, dtype=torch.int32)
        lo = rows.view(torch.uint8).argmax(dim=-1)  # the first allowed key (0 for an empty row)
        runs = rows[:, 0].to(torch.int32) + (rows[:, 1:] & ~rows[:, :-1]).sum(dim=-1, dtype=torch.int32)
        contiguous &= (runs <= 1).all()
        empty = count == 0
        first[start : start + rows.shape[0]] = torch.where(empty, kv_len, lo)
        last[start : start + rows.shape[0]] = torch.where(empty, -1, lo + count - 1)
    if not contiguous.item():  # one host sync per mask, which every sliding layer of a forward shares
        return None
    return first, last


def interval_block_mask(first: torch.Tensor, last: torch.Tensor, kv_len: int) -> BlockMask:
    """Both sides padded to whole tiles. The mask function compares against the two ``[Q]`` bounds, as a ``[Q, K]``
    grid's flattened offset outgrows int32 past about 46k tokens."""
    q_len = first.shape[0]
    q_pad, kv_pad = q_len + _pad_to_tile(q_len), kv_len + _pad_to_tile(kv_len)
    first = torch.nn.functional.pad(first, (0, q_pad - q_len), value=kv_pad)
    last = torch.nn.functional.pad(last, (0, q_pad - q_len), value=-1)
    tile_first, tile_last = first.view(-1, FLEX_TILE), last.view(-1, FLEX_TILE)
    starts = torch.arange(0, kv_pad, FLEX_TILE, device=first.device, dtype=torch.int32)
    ends = starts + FLEX_TILE - 1
    full = (tile_first.amax(dim=1)[:, None] <= starts) & (tile_last.amin(dim=1)[:, None] >= ends)
    reached = (tile_first.amin(dim=1)[:, None] <= ends) & (tile_last.amax(dim=1)[:, None] >= starts)
    partial = reached & ~full

    def blocks(selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        counts = selected.sum(dim=-1, dtype=torch.int32)
        indices = torch.argsort(selected.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
        return counts[None, None], indices[None, None]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx >= first[q_idx]) & (kv_idx <= last[q_idx])

    return BlockMask.from_kv_blocks(
        *blocks(partial), *blocks(full), BLOCK_SIZE=FLEX_TILE, mask_mod=mask_mod, seq_lengths=(q_pad, kv_pad)
    )


def row_block_masks(attention_mask: torch.Tensor) -> list[BlockMask] | None:
    """``None`` when a row allows some query a non-contiguous set of keys, left to SDPA. Built once per mask."""
    masks = getattr(attention_mask, BLOCK_MASKS_ATTR, None)
    if masks is not None:
        return masks or None
    kv_len = attention_mask.shape[-1]
    bool_mask = attention_mask.to(torch.bool)
    shared = bool_mask.shape[0] > 1 and bool((bool_mask[1:] == bool_mask[:1]).all().item())
    masks = []
    if shared:
        intervals = key_intervals(bool_mask[0, 0])
        if intervals is not None:
            bm = interval_block_mask(*intervals, kv_len)
            masks = [bm] * bool_mask.shape[0]
    else:
        for row in bool_mask:
            intervals = key_intervals(row[0])
            if intervals is None:
                masks = []
                break
            masks.append(interval_block_mask(*intervals, kv_len))
    setattr(attention_mask, BLOCK_MASKS_ATTR, masks)
    setattr(attention_mask, BLOCK_MASKS_SHARED_ATTR, shared and bool(masks))
    return masks or None


def causal_documents(attention_mask: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    """``(cu_seqlens, max_len)`` when each query attends exactly its own document, from the document's first token up
    to itself; ``None`` for any other mask, which SDPA then serves. Built once per mask tensor."""
    if hasattr(attention_mask, _DOCUMENTS_ATTR):
        return getattr(attention_mask, _DOCUMENTS_ATTR)
    batch, _, seq, _ = attention_mask.shape
    positions = torch.arange(seq, dtype=torch.int32, device=attention_mask.device)
    causal = torch.ones((), dtype=torch.bool, device=attention_mask.device)
    starts, documents = [], None
    for row in attention_mask:
        intervals = key_intervals(row[0])
        if intervals is None:
            break
        first, last = intervals
        begins = first == positions
        document_start = torch.where(begins, positions, 0).cummax(dim=0).values
        causal &= ((last == positions) & (first == document_start)).all()
        starts.append(positions[begins] + len(starts) * seq)
    else:
        if causal.item():
            cu_seqlens = torch.cat([*starts, positions.new_tensor([batch * seq])])
            documents = cu_seqlens, int(cu_seqlens.diff().max())
    setattr(attention_mask, _DOCUMENTS_ATTR, documents)
    return documents


@functools.lru_cache(maxsize=4)
def _cached_flash_sliding_varlen_fn(preferred: str = "auto") -> tuple | None:
    """Resolve the requested Flash varlen kernel for sliding-window GQA on CUDA, or ``None`` if unavailable."""
    if preferred == "fa2":
        candidates: tuple[str, ...] = ("flash_attention_2",)
    elif preferred == "fa3":
        candidates = ("flash_attention_3",)
    else:
        candidates = ("flash_attention_3", "flash_attention_2") if is_hopper_gpu() else ("flash_attention_2",)
    for impl in candidates:
        try:
            fn = flash_kernel(impl, varlen=True)
            params = inspect.signature(fn).parameters
        except (ImportError, Exception):
            continue
        if "window_size" in params and "softmax_scale" in params:
            try:
                dense_fn = flash_kernel(impl, varlen=False)
                dense_params = inspect.signature(dense_fn).parameters
                if not ("window_size" in dense_params and "softmax_scale" in dense_params):
                    dense_fn = None
            except (ImportError, Exception):
                dense_fn = None
            return fn, dense_fn, "deterministic" in params
    return None


def _resolve_flash_sliding_varlen_fn(seq_len: int | None = None, total_tokens: int | None = None) -> tuple | None:
    raw = (env_str("HALO_FLASH_SLIDING") or "").strip().lower()
    if raw in ("fa2", "2"):
        return _cached_flash_sliding_varlen_fn("fa2")
    if raw in ("fa3", "3"):
        return _cached_flash_sliding_varlen_fn("fa3")
    if not raw:
        min_tokens = env_non_negative_int("HALO_FLASH_SLIDING_MIN_TOKENS", 2048)
        if is_hopper_gpu() and (
            (seq_len is not None and seq_len >= 8192)
            or (total_tokens is not None and total_tokens >= min_tokens)
        ):
            return _cached_flash_sliding_varlen_fn("fa3")
        return None
    if not env_flag("HALO_FLASH_SLIDING", False):
        return None
    return _cached_flash_sliding_varlen_fn("auto")


def sliding_causal_documents(attention_mask: torch.Tensor, sliding_window: int) -> tuple[torch.Tensor, int] | None:
    """``(cu_seqlens, max_len)`` when each query attends its own document clipped to ``sliding_window`` keys up to
    itself; ``None`` for any other mask. Built once per ``(attention_mask, sliding_window)``."""
    cache = getattr(attention_mask, SLIDING_DOCUMENTS_ATTR, None)
    if isinstance(cache, dict) and sliding_window in cache:
        return cache[sliding_window]
    batch, _, seq, _ = attention_mask.shape
    positions = torch.arange(seq, dtype=torch.int32, device=attention_mask.device)
    causal = torch.ones((), dtype=torch.bool, device=attention_mask.device)
    starts: list[torch.Tensor] = []
    documents: tuple[torch.Tensor, int] | None = None
    for row in attention_mask.to(torch.bool):
        intervals = key_intervals(row[0])
        if intervals is None:
            break
        first, last = intervals
        begins = first == positions
        document_start = torch.where(begins, positions, 0).cummax(dim=0).values
        expected_first = torch.maximum(document_start, positions - (sliding_window - 1))
        causal &= ((last == positions) & (first == expected_first)).all()
        starts.append(positions[begins] + len(starts) * seq)
    else:
        if causal.item():
            cu_seqlens = torch.cat([*starts, positions.new_tensor([batch * seq])])
            documents = cu_seqlens, int(cu_seqlens.diff().max())
    if not isinstance(cache, dict):
        cache = {}
        setattr(attention_mask, SLIDING_DOCUMENTS_ATTR, cache)
    cache[sliding_window] = documents
    return documents


def _flash_sliding_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    documents: tuple[torch.Tensor, int] | None,
    scaling: float,
    sliding_window: int,
    resolved: tuple,
) -> torch.Tensor:
    """Native-GQA FlashAttention sliding window (dense when uniform single-doc rows, else varlen); returns ``[B, S, H, D]``."""
    if len(resolved) == 3:
        fn, dense_fn, has_deterministic = resolved
    else:
        fn, has_deterministic = resolved
        dense_fn = None
    batch, heads, seq, dim = query.shape
    query, key, value = to_autocast_dtype(query, key, value)
    deterministic = torch.are_deterministic_algorithms_enabled()
    extra = {"deterministic": deterministic} if has_deterministic else {}
    is_uniform_dense = dense_fn is not None and (
        documents is None or (documents[0].numel() == batch + 1 and documents[1] == seq)
    )
    if is_uniform_dense:
        if (
            getattr(dense_fn, "__module__", "") == "flash_attn_interface"
            and is_hopper_gpu()
            and query.dtype == torch.bfloat16
            and heads == key.shape[1] * 2
            and dim == 256
            and seq <= 4096
            and not deterministic
            and torch.is_grad_enabled()
            and any(t.requires_grad for t in (query, key, value))
            and env_flag("HALO_FA3_MHA_BWD", True)
            and (fa3_fwd := _cached_fa3_forward_fn()) is not None
            and (fa3_bwd := _cached_fa3_backward_fn()) is not None
        ):
            return _FA3DenseMHABwdAttention.apply(
                query, key, value, float(scaling), sliding_window - 1, fa3_fwd, fa3_bwd
            )
        qd = query.transpose(1, 2).contiguous()
        kd = key.transpose(1, 2).contiguous()
        vd = value.transpose(1, 2).contiguous()
        with torch.autocast(query.device.type, enabled=False):
            out = dense_fn(
                qd,
                kd,
                vd,
                softmax_scale=scaling,
                causal=True,
                window_size=(sliding_window - 1, 0),
                **extra,
            )
        if isinstance(out, tuple):
            out = out[0]
        return out
    assert documents is not None
    cu_seqlens, max_len = documents
    q = query.transpose(1, 2).reshape(batch * seq, heads, dim).contiguous()
    k = key.transpose(1, 2).reshape(batch * seq, key.shape[1], dim).contiguous()
    v = value.transpose(1, 2).reshape(batch * seq, value.shape[1], dim).contiguous()
    with torch.autocast(query.device.type, enabled=False):
        out = fn(
            q,
            k,
            v,
            cu_seqlens,
            cu_seqlens,
            max_len,
            max_len,
            softmax_scale=scaling,
            causal=True,
            window_size=(sliding_window - 1, 0),
            **extra,
        )
    if isinstance(out, tuple):
        out = out[0]
    return out.view(batch, seq, heads, dim)


@functools.lru_cache(maxsize=1)
def _cached_fa3_forward_fn():
    """Return Hopper FA3 ``_flash_attn_forward`` custom op if available on SM90, else ``None``."""
    if not (torch.cuda.is_available() and is_hopper_gpu()):
        return None
    try:
        fai = importlib.import_module("flash_attn_interface")
        fn = getattr(fai, "_flash_attn_forward", None)
        return fn if fn is not None else None
    except (ImportError, RuntimeError, AttributeError):
        return None


@functools.lru_cache(maxsize=1)
def _cached_fa3_backward_fn():
    """Return Hopper FA3 ``_flash_attn_backward`` custom op if available on SM90, else ``None``."""
    if not (torch.cuda.is_available() and is_hopper_gpu()):
        return None
    try:
        fai = importlib.import_module("flash_attn_interface")
        fn = getattr(fai, "_flash_attn_backward", None)
        return fn if fn is not None else None
    except (ImportError, RuntimeError, AttributeError):
        return None


def _fa3_bwd_dispatch(
    go_t: torch.Tensor,
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    out_bshd: torch.Tensor,
    lse: torch.Tensor,
    scale: float,
    window_left: int,
    fa3_bwd,
    *,
    use_mha_bwd: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Hopper FA3 backward, expanding GQA2 K/V to MHA when faster to avoid fp32 atomic dK/dV epilogue."""
    if (
        use_mha_bwd
        and q_t.dtype == torch.bfloat16
        and q_t.shape[2] == k_t.shape[2] * 2
        and q_t.shape[3] == 256
        and q_t.shape[1] <= 4096
        and q_t.is_contiguous()
        and k_t.is_contiguous()
        and v_t.is_contiguous()
    ):
        ke, ve = expand_kv_gqa2(k_t, v_t)
        dq = torch.empty_like(q_t)
        dkv_e = torch.empty((2, *q_t.shape), device=q_t.device, dtype=q_t.dtype)
        dke, dve = dkv_e[0], dkv_e[1]
        fa3_bwd(
            go_t,
            q_t,
            ke,
            ve,
            out_bshd,
            lse,
            None,
            None,
            None,
            None,
            None,
            None,
            dq,
            dke,
            dve,
            scale,
            True,
            window_left,
            0,
            0.0,
            False,
            0,
        )
        dk, dv = reduce_dkv_gqa2(dke, dve)
        return dq, dk, dv
    dq = torch.empty_like(q_t)
    dk = torch.empty_like(k_t)
    dv = torch.empty_like(v_t)
    fa3_bwd(
        go_t,
        q_t,
        k_t,
        v_t,
        out_bshd,
        lse,
        None,
        None,
        None,
        None,
        None,
        None,
        dq,
        dk,
        dv,
        scale,
        True,
        window_left,
        0,
        0.0,
        False,
        0,
    )
    return dq, dk, dv


class _FA3DenseMHABwdAttention(torch.autograd.Function):
    """Exact FA3 dense forward paired with MHA-expanded FA3 backward to bypass GQA fp32 atomic dK/dV."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        scale: float,
        window_left: int,
        fa3_fwd,
        fa3_bwd,
    ) -> torch.Tensor:
        qd = query.transpose(1, 2).contiguous()
        kd = key.transpose(1, 2).contiguous()
        vd = value.transpose(1, 2).contiguous()
        with torch.autocast(query.device.type, enabled=False):
            out, softmax_lse, *_ = fa3_fwd(
                qd,
                kd,
                vd,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                scale,
                causal=True,
                window_size_left=window_left,
                window_size_right=0,
                attention_chunk=0,
                softcap=0.0,
                num_splits=1,
                pack_gqa=None,
                sm_margin=0,
            )
        ctx.save_for_backward(qd, kd, vd, out, softmax_lse)
        ctx.scale = float(scale)
        ctx.window_left = int(window_left)
        ctx.fa3_bwd = fa3_bwd
        ctx.in_dtypes = (query.dtype, key.dtype, value.dtype)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        qd, kd, vd, out, softmax_lse = ctx.saved_tensors
        go_t = (
            grad_out
            if (grad_out.dtype == qd.dtype and grad_out.is_contiguous())
            else grad_out.to(qd.dtype).contiguous()
        )
        dq, dk, dv = _fa3_bwd_dispatch(
            go_t,
            qd,
            kd,
            vd,
            out,
            softmax_lse,
            ctx.scale,
            ctx.window_left,
            ctx.fa3_bwd,
            use_mha_bwd=True,
        )
        qd_t, kd_t, vd_t = ctx.in_dtypes
        dq_out = dq.transpose(1, 2) if ctx.needs_input_grad[0] else None
        dk_out = dk.transpose(1, 2) if ctx.needs_input_grad[1] else None
        dv_out = dv.transpose(1, 2) if ctx.needs_input_grad[2] else None
        if dq_out is not None and dq_out.dtype != qd_t:
            dq_out = dq_out.to(qd_t)
        if dk_out is not None and dk_out.dtype != kd_t:
            dk_out = dk_out.to(kd_t)
        if dv_out is not None and dv_out.dtype != vd_t:
            dv_out = dv_out.to(vd_t)
        return dq_out, dk_out, dv_out, None, None, None, None


def _cached_eff_causal_bias(seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (seq_len, device.index if device.type == "cuda" else -1, dtype)
    bias = _eff_causal_bias_cache.get(key)
    if bias is None:
        if len(_eff_causal_bias_cache) >= 8:
            _eff_causal_bias_cache.clear()
        tril = torch.ones((1, 1, seq_len, seq_len), device=device, dtype=torch.bool).tril()
        bias = torch.zeros((1, 1, seq_len, seq_len), device=device, dtype=dtype).masked_fill(~tril, float("-inf"))
        _eff_causal_bias_cache[key] = bias
    return bias


class _ExactEffFwdFA3BwdAttention(torch.autograd.Function):
    """Bit-exact ATen mem-efficient causal forward paired with Hopper WGMMA FA3 backward."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        scale: float,
        fa3_bwd,
    ) -> torch.Tensor:
        q, k, v = to_autocast_dtype(query, key, value)
        batch, heads, seq_len, dim = q.shape
        group = heads // k.shape[1]
        use_native_causal = env_flag("HALO_EFF_ATTN_CAUSAL", True)
        bias = (
            None
            if use_native_causal
            else _cached_eff_causal_bias(seq_len, q.device, q.dtype).expand(batch, heads, seq_len, seq_len)
        )
        fast_bshd = (
            group == 2
            and q.is_cuda
            and q.dtype == torch.bfloat16
            and dim == 256
            and q.transpose(1, 2).is_contiguous()
            and k.transpose(1, 2).is_contiguous()
            and v.transpose(1, 2).is_contiguous()
        )
        if fast_bshd:
            ke, ve = expand_kv_gqa2(k.transpose(1, 2), v.transpose(1, 2))
            with torch.autocast(q.device.type, enabled=False):
                out, lse, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
                    q, ke.transpose(1, 2), ve.transpose(1, 2), bias, True, 0.0, use_native_causal, scale=scale
                )
            out_t = out.transpose(1, 2)
            out_bshd = out_t if out_t.is_contiguous() else transpose_bhsd_to_bshd(out)
        else:
            k_exp = k.repeat_interleave(group, dim=1) if group > 1 else k
            v_exp = v.repeat_interleave(group, dim=1) if group > 1 else v
            with torch.autocast(q.device.type, enabled=False):
                out, lse, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
                    q, k_exp, v_exp, bias, True, 0.0, use_native_causal, scale=scale
                )
            out_bshd = transpose_bhsd_to_bshd(out)
        ctx.save_for_backward(q, k, v, out_bshd, lse[:, :, :seq_len].contiguous())
        ctx.scale = float(scale)
        ctx.fa3_bwd = fa3_bwd
        ctx.in_dtypes = (query.dtype, key.dtype, value.dtype)
        return out_bshd

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, out_bshd, lse = ctx.saved_tensors
        q_t = q.transpose(1, 2) if q.stride(-1) == 1 else q.transpose(1, 2).contiguous()
        k_t = k.transpose(1, 2) if k.stride(-1) == 1 else k.transpose(1, 2).contiguous()
        v_t = v.transpose(1, 2) if v.stride(-1) == 1 else v.transpose(1, 2).contiguous()
        go_t = (
            grad_out
            if (grad_out.dtype == q.dtype and grad_out.is_contiguous())
            else grad_out.to(q.dtype).contiguous()
        )
        use_mha_bwd = (
            env_flag("HALO_FA3_MHA_BWD", True)
            and q_t.is_contiguous()
            and k_t.is_contiguous()
            and v_t.is_contiguous()
        )
        if use_mha_bwd and q_t.shape[2] == k_t.shape[2] * 2 and q_t.shape[3] == 256 and q_t.shape[1] <= 4096:
            dq, dk, dv = _fa3_bwd_dispatch(
                go_t,
                q_t,
                k_t,
                v_t,
                out_bshd,
                lse,
                ctx.scale,
                -1,
                ctx.fa3_bwd,
                use_mha_bwd=True,
            )
        else:
            dq_bhsd = torch.empty_like(q) if q.is_contiguous() else None
            dk_bhsd = torch.empty_like(k) if k.is_contiguous() else None
            dv_bhsd = torch.empty_like(v) if v.is_contiguous() else None
            dq = dq_bhsd.transpose(1, 2) if dq_bhsd is not None else torch.empty_like(q_t)
            dk = dk_bhsd.transpose(1, 2) if dk_bhsd is not None else torch.empty_like(k_t)
            dv = dv_bhsd.transpose(1, 2) if dv_bhsd is not None else torch.empty_like(v_t)
            ctx.fa3_bwd(
                go_t,
                q_t,
                k_t,
                v_t,
                out_bshd,
                lse,
                None,
                None,
                None,
                None,
                None,
                None,
                dq,
                dk,
                dv,
                ctx.scale,
                True,
                -1,
                0,
                0.0,
                False,
                0,
            )
        qd, kd, vd = ctx.in_dtypes
        dq_out = dq.transpose(1, 2) if ctx.needs_input_grad[0] else None
        dk_out = dk.transpose(1, 2) if ctx.needs_input_grad[1] else None
        dv_out = dv.transpose(1, 2) if ctx.needs_input_grad[2] else None
        if dq_out is not None and dq_out.dtype != qd:
            dq_out = dq_out.to(qd)
        if dk_out is not None and dk_out.dtype != kd:
            dk_out = dk_out.to(kd)
        if dv_out is not None and dv_out.dtype != vd:
            dv_out = dv_out.to(vd)
        return dq_out, dk_out, dv_out, None, None


class _CudnnFwdFA3BwdAttention(torch.autograd.Function):
    """cuDNN causal forward (31us on 1024x1, cos=1.00000000 vs EffAttn) paired with Hopper FA3 backward."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        scale: float,
        fa3_bwd,
    ) -> torch.Tensor:
        q, k, v = to_autocast_dtype(query, key, value)
        q_bshd = q.transpose(1, 2).contiguous()
        k_bshd = k.transpose(1, 2).contiguous()
        v_bshd = v.transpose(1, 2).contiguous()
        with torch.autocast(q.device.type, enabled=False):
            out, lse, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention(
                q_bshd.transpose(1, 2),
                k_bshd.transpose(1, 2),
                v_bshd.transpose(1, 2),
                None,
                True,
                0.0,
                True,
                False,
                scale=scale,
            )
        out_t = out.transpose(1, 2)
        out_bshd = out_t if out_t.is_contiguous() else out_t.contiguous()
        lse_3d = lse.squeeze(-1).contiguous()
        ctx.save_for_backward(q_bshd, k_bshd, v_bshd, out_bshd, lse_3d)
        ctx.scale = float(scale)
        ctx.fa3_bwd = fa3_bwd
        ctx.in_dtypes = (query.dtype, key.dtype, value.dtype)
        return out_bshd

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_bshd, k_bshd, v_bshd, out_bshd, lse_3d = ctx.saved_tensors
        go_t = (
            grad_out
            if (grad_out.dtype == q_bshd.dtype and grad_out.is_contiguous())
            else grad_out.to(q_bshd.dtype).contiguous()
        )
        dq, dk, dv = _fa3_bwd_dispatch(
            go_t,
            q_bshd,
            k_bshd,
            v_bshd,
            out_bshd,
            lse_3d,
            ctx.scale,
            -1,
            ctx.fa3_bwd,
            use_mha_bwd=env_flag("HALO_FA3_MHA_BWD", True),
        )
        qd, kd, vd = ctx.in_dtypes
        dq_out = dq.transpose(1, 2) if ctx.needs_input_grad[0] else None
        dk_out = dk.transpose(1, 2) if ctx.needs_input_grad[1] else None
        dv_out = dv.transpose(1, 2) if ctx.needs_input_grad[2] else None
        if dq_out is not None and dq_out.dtype != qd:
            dq_out = dq_out.to(qd)
        if dk_out is not None and dk_out.dtype != kd:
            dk_out = dk_out.to(kd)
        if dv_out is not None and dv_out.dtype != vd:
            dv_out = dv_out.to(vd)
        return dq_out, dk_out, dv_out, None, None


class _ExactFlexFwdFA3BwdAttention(torch.autograd.Function):
    """Bit-exact compiled FlexAttention forward paired with Hopper WGMMA FA3 sliding-window backward."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        block_mask: BlockMask,
        scale: float,
        sliding_window: int,
        kernel_options: dict | None,
        fa3_bwd,
    ) -> torch.Tensor:
        q, k, v = to_autocast_dtype(query, key, value)
        with torch.no_grad(), torch.autocast(q.device.type, enabled=False):
            out, lse = _compiled_flex(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                block_mask=block_mask,
                scale=scale,
                enable_gqa=q.shape[1] != k.shape[1],
                kernel_options=kernel_options,
                return_lse=True,
            )
        out_bshd = transpose_bhsd_to_bshd(out)
        ctx.save_for_backward(q, k, v, out_bshd, lse.contiguous())
        ctx.scale = float(scale)
        ctx.sliding_window = int(sliding_window)
        ctx.fa3_bwd = fa3_bwd
        ctx.in_dtypes = (query.dtype, key.dtype, value.dtype)
        return out_bshd

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, out_bshd, lse = ctx.saved_tensors
        q_t = q.transpose(1, 2) if q.stride(-1) == 1 else q.transpose(1, 2).contiguous()
        k_t = k.transpose(1, 2) if k.stride(-1) == 1 else k.transpose(1, 2).contiguous()
        v_t = v.transpose(1, 2) if v.stride(-1) == 1 else v.transpose(1, 2).contiguous()
        go_t = grad_out if (grad_out.dtype == q.dtype and grad_out.is_contiguous()) else grad_out.to(q.dtype).contiguous()
        dq_bhsd = torch.empty_like(q) if q.is_contiguous() else None
        dk_bhsd = torch.empty_like(k) if k.is_contiguous() else None
        dv_bhsd = torch.empty_like(v) if v.is_contiguous() else None
        dq = dq_bhsd.transpose(1, 2) if dq_bhsd is not None else torch.empty_like(q_t)
        dk = dk_bhsd.transpose(1, 2) if dk_bhsd is not None else torch.empty_like(k_t)
        dv = dv_bhsd.transpose(1, 2) if dv_bhsd is not None else torch.empty_like(v_t)
        ctx.fa3_bwd(
            go_t,
            q_t,
            k_t,
            v_t,
            out_bshd,
            lse,
            None,
            None,
            None,
            None,
            None,
            None,
            dq,
            dk,
            dv,
            ctx.scale,
            True,
            ctx.sliding_window - 1,
            0,
            0.0,
            False,
            0,
        )
        qd, kd, vd = ctx.in_dtypes
        return (
            dq.transpose(1, 2).to(qd) if ctx.needs_input_grad[0] else None,
            dk.transpose(1, 2).to(kd) if ctx.needs_input_grad[1] else None,
            dv.transpose(1, 2).to(vd) if ctx.needs_input_grad[2] else None,
            None,
            None,
            None,
            None,
            None,
        )


def _padded_rows(tensor: torch.Tensor) -> list[torch.Tensor]:
    """Each batch row of ``[B, H, S, D]`` as a contiguous ``[1, H, S', D]``, ``S'`` padded to whole tiles."""
    padding = _pad_to_tile(tensor.shape[-2])
    return [
        torch.nn.functional.pad(row, (0, 0, 0, padding)) if padding else row.contiguous() for row in tensor.split(1)
    ]


def _block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_masks: list[BlockMask],
    scaling: float | None,
    *,
    shared_mask: bool = False,
) -> torch.Tensor:
    """Returns ``[B, S, H, D]``."""
    q_len = query.shape[-2]
    # fp32 rotary output beside 16-bit values would otherwise be a graph the warm-up never compiled.
    query, key, value = to_autocast_dtype(query, key, value)
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value = (t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value))
    tuned = (
        query.dtype in (torch.bfloat16, torch.float16) and query.shape[-1] == _TUNED_HEAD_DIM and is_blackwell_gpu()
    )
    if tuned:
        kernel_options = _SM100_SLIDING_KERNEL_OPTIONS
    elif (
        query.dtype in (torch.bfloat16, torch.float16)
        and is_hopper_gpu()
        and env_flag("HALO_FLEX_TMA", True)
    ):
        kernel_options = _SM90_SLIDING_KERNEL_OPTIONS
    else:
        kernel_options = None
    if shared_mask and len(block_masks) == query.shape[0]:
        q_pad = _pad_to_tile(query.shape[-2])
        kv_pad = _pad_to_tile(key.shape[-2])
        q_in = torch.nn.functional.pad(query, (0, 0, 0, q_pad)) if q_pad else query.contiguous()
        k_in = torch.nn.functional.pad(key, (0, 0, 0, kv_pad)) if kv_pad else key.contiguous()
        v_in = torch.nn.functional.pad(value, (0, 0, 0, kv_pad)) if kv_pad else value.contiguous()
        with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
            out = _compiled_flex(
                q_in,
                k_in,
                v_in,
                block_mask=block_masks[0],
                scale=scaling,
                enable_gqa=query.shape[1] != key.shape[1],
                kernel_options=kernel_options,
            )
        return out[:, :, :q_len].transpose(1, 2).contiguous()
    rows = zip(_padded_rows(query), _padded_rows(key), _padded_rows(value), block_masks, strict=True)
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        out = torch.cat(
            [
                _compiled_flex(
                    q,
                    k,
                    v,
                    block_mask=block_mask,
                    scale=scaling,
                    enable_gqa=query.shape[1] != key.shape[1],
                    kernel_options=kernel_options,
                )
                for q, k, v, block_mask in rows
            ]
        )
    return out[:, :, :q_len].transpose(1, 2).contiguous()


class _Fp32ScoreMatmul(torch.autograd.Function):
    """In at least fp32 at 16-bit GEMM speed (upcast inputs would run an fp32 GEMM, ~18x slower at Gemma 4's shapes).
    :func:`bmm_fp32` has no derivative on that path, hence the explicit backward."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key_t: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(query, key_t)
        return bmm_fp32(query, key_t)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        query, key_t = ctx.saved_tensors
        grad = grad.to(query.dtype)
        grad_query = torch.bmm(grad, key_t.transpose(1, 2)) if ctx.needs_input_grad[0] else None
        grad_key_t = torch.bmm(query.transpose(1, 2), grad) if ctx.needs_input_grad[1] else None
        return grad_query, grad_key_t


def _matmul_global_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    is_causal: bool,
) -> torch.Tensor:
    """Two matmuls and a softmax over fp32 logits, as mem-efficient SDPA keeps them. Each KV group's query heads stack
    on the sequence axis, so no KV copy is made; masked scores take the dtype minimum, so no row softmaxes to NaN."""
    batch, heads, q_len, dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    causal = attention_mask is None and is_causal and q_len > 1
    if causal and query.is_cuda and query.dtype in (torch.bfloat16, torch.float16):
        sm_mode = (env_str("HALO_FUSED_GLOBAL_SOFTMAX") or "full").strip().lower()
        if sm_mode == "bwd":
            return fused_causal_matmul_global_attention(query, key, value, scaling, save_fp32=True, exact_fwd=True)
        if sm_mode == "full_fp32":
            return fused_causal_matmul_global_attention(query, key, value, scaling, save_fp32=True, exact_fwd=False)
        if sm_mode in ("1", "true", "yes", "on", "full"):
            save_fp32 = not (
                is_hopper_gpu()
                and query.dtype == torch.bfloat16
                and (q_len in (2048, 4096) or (q_len == 1024 and batch >= 4))
            )
            return fused_causal_matmul_global_attention(
                query, key, value, scaling, save_fp32=save_fp32, exact_fwd=False
            )
    if causal:
        key, value = key[:, :, :q_len], value[:, :, :q_len]
    kv_len = key.shape[-2]
    q = query.reshape(batch * kv_heads, group * q_len, dim)
    k = key.reshape(batch * kv_heads, kv_len, dim)
    q, k = to_autocast_dtype(q, k)  # bmm's out_dtype form falls through autocast
    scores = _Fp32ScoreMatmul.apply(q, k.transpose(1, 2))
    if scaling != 1.0:
        scores.mul_(scaling)
    scores = scores.view(batch, kv_heads, group, q_len, kv_len)
    if causal:
        dev_key = (q_len, kv_len, query.device.index if query.is_cuda else -1)
        not_allowed = _triu_mask_cache.get(dev_key)
        if not_allowed is None:
            if len(_triu_mask_cache) >= 8:
                _triu_mask_cache.clear()
            not_allowed = torch.ones(q_len, kv_len, dtype=torch.bool, device=query.device).triu(diagonal=1)
            _triu_mask_cache[dev_key] = not_allowed
        scores.masked_fill_(not_allowed, torch.finfo(scores.dtype).min)
    elif attention_mask is not None:
        allowed = (
            attention_mask[:, :, None]
            if attention_mask.shape[1] == 1
            else attention_mask.view(batch, kv_heads, group, q_len, kv_len)
        )
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    # Rebound, so the fp32 logits are freed before the 16-bit copy of the weights is made.
    scores = torch.softmax(scores, dim=-1)
    out = torch.matmul(scores.to(query.dtype).view(batch, kv_heads, group * q_len, kv_len), value)
    return out.view(batch, heads, q_len, dim).transpose(1, 2).contiguous()


class _VarlenCausalAttention(torch.autograd.Function):
    """The kernel SDPA runs these heads on, causal within each ``cu_seqlens`` document, over their own tiles."""

    @staticmethod
    def forward(ctx, query, key, value, cu_seqlens: torch.Tensor, max_len: int, scale: float) -> torch.Tensor:
        records_grad = any(ctx.needs_input_grad[:3])
        out, logsumexp, seed, offset, *_ = torch.ops.aten._efficient_attention_forward(
            query,
            key,
            value,
            None,
            cu_seqlens,
            cu_seqlens,
            max_len,
            max_len,
            0.0,
            _CAUSAL_FROM_TOP_LEFT,
            compute_log_sumexp=records_grad,
            scale=scale,
        )
        if records_grad:
            ctx.save_for_backward(query, key, value, out, logsumexp, cu_seqlens, seed, offset)
            ctx.max_len, ctx.scale = max_len, scale
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        query, key, value, out, logsumexp, cu_seqlens, seed, offset = ctx.saved_tensors
        grad_query, grad_key, grad_value, _ = torch.ops.aten._efficient_attention_backward(
            grad.contiguous(),
            query,
            key,
            value,
            None,
            out,
            cu_seqlens,
            cu_seqlens,
            ctx.max_len,
            ctx.max_len,
            logsumexp,
            0.0,
            seed,
            offset,
            _CAUSAL_FROM_TOP_LEFT,
            False,
            scale=ctx.scale,
        )
        return grad_query, grad_key, grad_value, None, None, None


def _varlen_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    documents: tuple[torch.Tensor, int],
    scaling: float,
) -> torch.Tensor:
    """The KV heads repeat per query group as SDPA repeats them. Returns ``[B, S, H, D]``."""
    batch, heads, seq, dim = query.shape
    query, key, value = to_autocast_dtype(query, key, value)

    def tokens(tensor: torch.Tensor) -> torch.Tensor:
        tokens_first, group = tensor.transpose(1, 2), heads // tensor.shape[1]
        if group > 1:
            tokens_first = tokens_first.repeat_interleave(group, dim=2)
        return tokens_first.reshape(1, batch * seq, heads, dim)

    with torch.autocast(query.device.type, enabled=False):
        out = _VarlenCausalAttention.apply(tokens(query), tokens(key), tokens(value), *documents, scaling)
    return out.view(batch, seq, heads, dim)


def _flex_widths(head_dim: int, v_head_dim: int) -> bool:
    return min(head_dim, v_head_dim) >= FLEX_MIN_HEAD_DIM and head_dim <= FLASH_MAX_HEAD_DIM


def _flex_runs(call: AttentionCall) -> bool:
    return _flex_widths(call.head_dim, call.v_head_dim) and call.softcap is None


def flex_call(module: torch.nn.Module) -> AttentionCall | None:
    call = attention_call(module)
    return call if call is not None and _flex_runs(call) else None


_flex_call = flex_call


def _flex_serves(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    window: int | None,
    scaling: float | None,
) -> bool:
    """Whether FlexAttention takes a masked call: more queries than the window and one tile (a single-tile row gives
    the block mask size-1 dims, which Dynamo specializes on), and the heads, widths and scaling of the call the warm-up
    compiles for the module, so no call compiles mid-run."""
    min_q = max(window or 0, FLEX_TILE)
    if not (
        attention_mask is not None
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and _flex_widths(query.shape[-1], value.shape[-1])
        and query.shape[-2] > min_q
    ):
        return False
    call = flex_call(module)
    expected = None if call is None else (call.heads, call.kv_heads, call.head_dim, call.v_head_dim, call.scaling)
    made = (query.shape[1], key.shape[1], query.shape[-1], value.shape[-1], scaling)
    if made == expected:
        return True
    warn_once(
        logger,
        _warned_unwarmed_calls,
        (type(module).__name__, made),
        "%s: a %s call (query / KV heads, query / value widths, scaling) %s is not the call the FlexAttention "
        "warm-up compiles for its module, %s, so it runs SDPA",
        SDPA_FLEX_SLIDING,
        type(module).__name__,
        made,
        expected,
    )
    return False


def _varlen_serves(query: torch.Tensor, key: torch.Tensor, attention_mask: torch.Tensor | None) -> bool:
    return (
        attention_mask is not None
        and query.shape[-2] == key.shape[-2]
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and query.shape[-1] > FLASH_MAX_HEAD_DIM
    )


def _wide_flash_min_seq() -> int:
    return env_non_negative_int("HALO_WIDE_FLASH_MIN_SEQ", 8192)


def _wide_flash_min_score_bytes() -> int:
    if env_str("HALO_WIDE_FLASH_MIN_SCORE_MB") is None and env_str("HALO_WIDE_FLASH_MIN_SEQ") is not None:
        return 0
    if env_str("HALO_WIDE_FLASH_MIN_SCORE_MB") is None and env_str("HALO_WIDE_FLASH_ATTN") is None:
        return MATMUL_GLOBAL_BUDGET_BYTES + 1
    return env_non_negative_int("HALO_WIDE_FLASH_MIN_SCORE_MB", 512) * 1024 * 1024


def flex_sliding_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Mem-efficient-only causal global calls within the budget on matmul attention, masked causal calls on
    FlexAttention, wide-head ones past the budget on Split-D Triton FlashAttention or mem-efficient attention per
    document, the rest on ``sdpa``."""
    boolean_mask = attention_mask is None or attention_mask.dtype == torch.bool
    eligible = (
        query.is_cuda
        and not dropout
        and not kwargs.get("output_attentions", False)
        and boolean_mask
        and getattr(module, "is_causal", False)
        and all(kwargs.get(name) is None for name in _SDPA_ONLY_KWARGS)
    )
    mem_efficient_only = (
        eligible
        and sliding_window is None
        and query.shape[-1] == value.shape[-1]
        # SDPA would run this head on its mem-efficient kernel alone.
        and (query.shape[-1] > FLASH_MAX_HEAD_DIM or not torch.backends.cuda.flash_sdp_enabled())
    )
    scale = query.shape[-1] ** -0.5 if scaling is None else scaling
    if (
        mem_efficient_only
        and env_flag("HALO_WIDE_FLASH_ATTN", True)
        and query.shape[-1] == WIDE_FLASH_HEAD_DIM
        and query.shape[-2] == key.shape[-2]
        and query.shape[-2] >= _wide_flash_min_seq()
        and query.shape[:-1].numel() * key.shape[-2] * _SAVED_BYTES_PER_SCORE >= _wide_flash_min_score_bytes()
        and query.dtype in (torch.bfloat16, torch.float16)
        and (is_causal is None or is_causal)
    ):
        documents: tuple[torch.Tensor, int] | None = None
        if attention_mask is None:
            batch, _, seq, _ = query.shape
            cu_seqlens = torch.arange(0, (batch + 1) * seq, seq, dtype=torch.int32, device=query.device)
            documents = (cu_seqlens, seq)
        elif _varlen_serves(query, key, attention_mask):
            documents = causal_documents(attention_mask)
        if documents is not None:
            return wide_flash_attention(query, key, value, documents, scale), None
    if (
        mem_efficient_only
        and query.shape[:-1].numel() * key.shape[-2] * _SAVED_BYTES_PER_SCORE <= MATMUL_GLOBAL_BUDGET_BYTES
    ):
        causal = module.is_causal if is_causal is None else is_causal
        return _matmul_global_attention(query, key, value, attention_mask, scale, causal), None
    if (
        eligible
        and (is_causal is None or is_causal)
        and sliding_window is not None
        and sliding_window > 0
        and (query.shape[-2] > sliding_window or bool(env_str("HALO_FLASH_SLIDING")) or is_hopper_gpu())
        and query.shape[-1] == value.shape[-1]
        and query.shape[-1] <= FLASH_MAX_HEAD_DIM
        and query.dtype in (torch.bfloat16, torch.float16)
        and query.shape[-2] == key.shape[-2]
    ):
        resolved = _resolve_flash_sliding_varlen_fn(query.shape[-2], query.shape[0] * query.shape[-2])
        if resolved is not None:
            dense_fn = resolved[1] if len(resolved) == 3 else None
            if attention_mask is None or bool(getattr(attention_mask, STATIC_SLIDING_CAUSAL_ATTR, False)):
                if dense_fn is not None:
                    return _flash_sliding_attention(query, key, value, None, scale, sliding_window, resolved), None
                batch, _, seq, _ = query.shape
                cu_seqlens = torch.arange(0, (batch + 1) * seq, seq, dtype=torch.int32, device=query.device)
                documents: tuple[torch.Tensor, int] | None = (cu_seqlens, seq)
            elif attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2]):
                documents = sliding_causal_documents(attention_mask, sliding_window)
            else:
                documents = None
            if documents is not None:
                return _flash_sliding_attention(query, key, value, documents, scale, sliding_window, resolved), None
    if eligible and _flex_serves(module, query, key, value, attention_mask, sliding_window, scaling):
        block_masks = row_block_masks(attention_mask)
        if block_masks is not None:
            shared_mask = bool(getattr(attention_mask, BLOCK_MASKS_SHARED_ATTR, False))
            if (
                shared_mask
                and bool(getattr(attention_mask, STATIC_SLIDING_CAUSAL_ATTR, False))
                and sliding_window is not None
                and sliding_window > 0
                and query.shape[-2] == key.shape[-2]
                and _pad_to_tile(query.shape[-2]) == 0
                and query.dtype in (torch.bfloat16, torch.float16)
                and query.shape[-1] == value.shape[-1] <= FLASH_MAX_HEAD_DIM
                and torch.is_grad_enabled()
                and any(t.requires_grad for t in (query, key, value))
                and not torch.are_deterministic_algorithms_enabled()
                and env_flag("HALO_EXACT_FWD_FA3_BWD", True)
                and (fa3_bwd := _cached_fa3_backward_fn()) is not None
            ):
                kopts = _SM90_SLIDING_KERNEL_OPTIONS if env_flag("HALO_FLEX_TMA", True) else None
                return (
                    _ExactFlexFwdFA3BwdAttention.apply(
                        query, key, value, block_masks[0], scale, sliding_window, kopts, fa3_bwd
                    ),
                    None,
                )
            return _block_sparse_attention(query, key, value, block_masks, scaling, shared_mask=shared_mask), None
    if (
        eligible
        and attention_mask is not None
        and bool(getattr(attention_mask, STATIC_SLIDING_CAUSAL_ATTR, False))
        and sliding_window is not None
        and query.shape[-2] <= sliding_window
        and query.shape[-2] == key.shape[-2]
        and (is_causal is None or is_causal)
        and query.dtype in (torch.bfloat16, torch.float16)
        and query.shape[-1] == value.shape[-1] <= FLASH_MAX_HEAD_DIM
        and torch.is_grad_enabled()
        and any(t.requires_grad for t in (query, key, value))
        and not torch.are_deterministic_algorithms_enabled()
        and env_flag("HALO_EXACT_FWD_FA3_BWD", True)
        and (fa3_bwd := _cached_fa3_backward_fn()) is not None
    ):
        if env_flag("HALO_CUDNN_SLIDING_1K", False):
            return _CudnnFwdFA3BwdAttention.apply(query, key, value, scale, fa3_bwd), None
        return _ExactEffFwdFA3BwdAttention.apply(query, key, value, scale, fa3_bwd), None
    if mem_efficient_only and _varlen_serves(query, key, attention_mask):
        documents = causal_documents(attention_mask)
        if documents is not None:
            return _varlen_causal_attention(query, key, value, documents, scale), None
    return ALL_ATTENTION_FUNCTIONS["sdpa"](
        module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
    )


def register_flex_sliding_attention() -> str:
    if SDPA_FLEX_SLIDING not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, flex_sliding_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, sdpa_mask)
        logger.info(
            f"Registered attention '{SDPA_FLEX_SLIDING}': masked causal layers (sliding windows, packed "
            "documents) on compiled block-sparse FlexAttention, mem-efficient-only global layers on matmul "
            "attention or, on packed rows past its budget, per-document mem-efficient attention, the rest on SDPA."
        )
    return SDPA_FLEX_SLIDING


def flex_sliding_enabled() -> bool:
    return env_flag("HALO_FLEX_SLIDING", True)


def resolve_flex_sliding_attn_implementation(model_config, attn_implementation: str) -> str:
    """Taken where the run resolved to ``sdpa`` on CUDA for a model with sliding-window layers or a head wider than
    flash runs. Plain SDPA stays for a model whose every call carries what these kernels are not given (GptOss's sinks,
    Gemma 2's softcap), a class transformers does not declare backend-compatible (Inkling, whose calls carry a dense
    relative bias) and remote code, whose attention need not dispatch through the registry."""
    if (
        attn_implementation != "sdpa"
        or not torch.cuda.is_available()
        or not flex_sliding_enabled()
        or uses_gpt_oss_sinks(model_config)
        or has_attention_logit_softcap(model_config)
    ):
        return attn_implementation
    model_class = declared_model_class(model_config)
    if (
        model_class is None
        or not model_class.is_backend_compatible()
        or not (has_sliding_window_layers(model_config) or has_head_dim_beyond_flash(model_config))
    ):
        return attn_implementation
    return register_flex_sliding_attention()


def flex_attention_calls(model: torch.nn.Module) -> set[AttentionCall]:
    """The call arguments the compiled kernel's guards key on."""
    return {call for call in attention_calls(model) if _flex_runs(call)}


def warm_flex_sliding_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the training and forward-only graphs of each masked call, so no rank compiles one mid-run, and record
    the deterministic mode they compiled under. Rank-local; the caller fences it."""
    global _warmed_deterministic
    if effective_attn_implementation(model.config) != SDPA_FLEX_SLIDING:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    wide_calls = [
        call
        for call in attention_calls(model)
        if call.head_dim == WIDE_FLASH_HEAD_DIM and call.v_head_dim == WIDE_FLASH_HEAD_DIM and call.softcap is None
    ]
    if wide_calls and env_flag("HALO_WIDE_FLASH_ATTN", True):
        warm_wide_flash_kernels(wide_calls, dtype=dtype, device=device)
    calls = flex_attention_calls(model)
    if not calls:  # no graph for a later mode to miss
        return
    for call in sorted(calls, key=str):
        span = max(call.window or 0, FLEX_TILE)
        seq = 2 * span + 3  # past the window and a tile, off the tile edge (the padded path)
        positions = torch.arange(seq, device=device)
        document = positions >= span  # two documents
        mask = (positions[None] <= positions[:, None]) & (document[None] == document[:, None])
        if call.window:
            mask &= positions[:, None] - positions[None] < call.window
        block_masks = row_block_masks(mask[None, None])
        q_shape, k_shape = (1, call.heads, seq, call.head_dim), (1, call.kv_heads, seq, call.head_dim)
        v_shape = (1, call.kv_heads, seq, call.v_head_dim)
        for records_grad in (True, False):
            q = torch.zeros(q_shape, device=device, dtype=dtype, requires_grad=records_grad)
            k = torch.zeros(k_shape, device=device, dtype=dtype, requires_grad=records_grad)
            v = torch.zeros(v_shape, device=device, dtype=dtype, requires_grad=records_grad)
            out = _block_sparse_attention(q, k, v, block_masks, call.scaling)
            if records_grad:
                out.sum().backward()
    _warmed_deterministic = torch.are_deterministic_algorithms_enabled()
    logger.info(
        f"Compiled the {SDPA_FLEX_SLIDING} FlexAttention kernels of {len(calls)} call(s) (training and forward-only)"
    )


def warm_exact_fwd_fa3_bwd_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device
) -> None:
    """Pre-compile the static-mask exact-forward + Hopper FA3-backward sliding kernels for Gemma 4."""
    if (
        effective_attn_implementation(model.config) != SDPA_FLEX_SLIDING
        or dtype not in (torch.bfloat16, torch.float16)
        or torch.are_deterministic_algorithms_enabled()
        or not env_flag("HALO_EXACT_FWD_FA3_BWD", True)
        or (fa3_bwd := _cached_fa3_backward_fn()) is None
    ):
        return
    kopts = _SM90_SLIDING_KERNEL_OPTIONS if env_flag("HALO_FLEX_TMA", True) else None
    for call in sorted(flex_attention_calls(model), key=str):
        if not (call.head_dim == call.v_head_dim <= FLASH_MAX_HEAD_DIM and call.window):
            continue
        w_seq = max(call.window, FLEX_TILE) * 2
        pos_w = torch.arange(w_seq, device=device, dtype=torch.int32)
        bm_w = interval_block_mask(torch.clamp(pos_w - (call.window - 1), min=0), pos_w, w_seq)
        w_scale = call.head_dim**-0.5 if call.scaling is None else float(call.scaling)
        for b_warm in (1, 2):
            qw = torch.zeros((b_warm, call.heads, w_seq, call.head_dim), device=device, dtype=dtype, requires_grad=True)
            kw = torch.zeros((b_warm, call.kv_heads, w_seq, call.head_dim), device=device, dtype=dtype, requires_grad=True)
            vw = torch.zeros((b_warm, call.kv_heads, w_seq, call.v_head_dim), device=device, dtype=dtype, requires_grad=True)
            ow = _ExactFlexFwdFA3BwdAttention.apply(qw, kw, vw, bm_w, w_scale, call.window, kopts, fa3_bwd)
            ow.sum().backward()
        qe = torch.zeros((1, call.heads, FLEX_TILE, call.head_dim), device=device, dtype=dtype, requires_grad=True)
        ke = torch.zeros((1, call.kv_heads, FLEX_TILE, call.head_dim), device=device, dtype=dtype, requires_grad=True)
        ve = torch.zeros((1, call.kv_heads, FLEX_TILE, call.v_head_dim), device=device, dtype=dtype, requires_grad=True)
        oe = _ExactEffFwdFA3BwdAttention.apply(qe, ke, ve, w_scale, fa3_bwd)
        oe.sum().backward()
        if env_flag("HALO_CUDNN_SLIDING_1K", False):
            oc = _CudnnFwdFA3BwdAttention.apply(qe, ke, ve, w_scale, fa3_bwd)
            oc.sum().backward()
        if is_hopper_gpu() and call.head_dim == 256 and call.heads == call.kv_heads * 2:
            warm_attention_layout_kernels(
                device=device, dtype=dtype, head_dims=(256,), group=2, kv_heads=call.kv_heads
            )
    if is_hopper_gpu():
        seen_wide: set[tuple[int, int]] = set()
        for call in attention_calls(model):
            if not (
                call.head_dim == WIDE_FLASH_HEAD_DIM
                and call.v_head_dim == WIDE_FLASH_HEAD_DIM
                and call.softcap is None
            ):
                continue
            geom = (call.heads, call.kv_heads)
            if geom in seen_wide:
                continue
            seen_wide.add(geom)
            w_scale = call.head_dim**-0.5 if call.scaling is None else float(call.scaling)
            group = call.heads // call.kv_heads
            warm_attention_layout_kernels(
                device=device,
                dtype=dtype,
                head_dims=(WIDE_FLASH_HEAD_DIM,),
                group=group,
                kv_heads=call.kv_heads,
            )
            qw = torch.zeros((1, call.heads, 1024, WIDE_FLASH_HEAD_DIM), device=device, dtype=dtype, requires_grad=True)
            kw = torch.zeros((1, call.kv_heads, 1024, WIDE_FLASH_HEAD_DIM), device=device, dtype=dtype, requires_grad=True)
            vw = torch.zeros((1, call.kv_heads, 1024, WIDE_FLASH_HEAD_DIM), device=device, dtype=dtype, requires_grad=True)
            ow = fused_causal_matmul_global_attention(qw, kw, vw, w_scale, save_fp32=True, exact_fwd=True)
            torch.autograd.grad(ow.sum(), (qw, kw, vw))


def reject_full_determinism_after_warmup(full_determinism: bool) -> None:
    """Call before ``Trainer.__init__`` turns it on. Dynamo guards on the mode, so each rank would recompile at its own
    first long masked call while its peers wait in the next collective."""
    if full_determinism and _warmed_deterministic is False:
        raise ValueError(
            f"full_determinism: true cannot run with the {SDPA_FLEX_SLIDING} attention this model was built with: "
            "its FlexAttention graphs were compiled at load without deterministic mode, which full_determinism "
            "turns on afterwards, so each rank would recompile them at its own first long masked call while its "
            "peers wait in the next collective (a DeepEP dispatch times out). Set HALO_FLEX_SLIDING=0 to build "
            "the model on plain SDPA, or drop full_determinism."
        )
