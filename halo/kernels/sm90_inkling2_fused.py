"""Lazy JIT loader, shape eligibility guards, and autograd wrappers for vectorized Inkling-2-Mini CUDA kernels:
softcapped SiLU GLU, 1-pass BlockAttnRes, dual/single RMSNorm, vectorized sigmoid gate (3072/2304/cols%8==0),
head norm (D in {16, 32, 64, 128, 256}), short conv, gather-reduce, and pass-hoisted zero-``m`` MessageGate.

Compiles strictly into ``TORCH_EXTENSIONS_DIR`` (or ``$TMPDIR``). All caches use lowercase module names."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import tempfile
import threading
import weakref
from pathlib import Path
from typing import Any

import torch
from torch.utils.cpp_extension import load as _load_cpp_extension

from halo.env import env_flag

logger = logging.getLogger(__name__)

_CU_PATH = Path(__file__).with_name("sm90_inkling2_fused.cu")
_HIDDEN = 2304
_ATTN_OUT = 3072
_RANK = 64
_HEAD_NORM_DIMS = (16, 32, 64, 128, 256)
_INV_SQRT_H = 1.0 / math.sqrt(_HIDDEN)
_DEFAULT_SAVE_FM_MAX_TOKENS = 6144


def _save_fm_enabled(n_rows: int) -> bool:
    return n_rows <= _DEFAULT_SAVE_FM_MAX_TOKENS


_load_lock = threading.Lock()
_ext: Any = None
_load_failed = False
_w_pack_cache: dict[tuple[int, ...], tuple[tuple[weakref.ref[torch.Tensor], ...], tuple[int, ...], torch.Tensor]] = {}


def get_fused_ext() -> Any:
    global _ext, _load_failed
    if _load_failed or not env_flag("HALO_SM90_INKLING2_FUSED", True) or torch.are_deterministic_algorithms_enabled():
        return None
    if _ext is not None:
        return _ext
    if not torch.cuda.is_available():
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    with _load_lock:
        if _ext is not None:
            return _ext
        if _load_failed:
            return None
        try:
            maj, min_ = torch.cuda.get_device_capability()
            if maj < 8:
                _load_failed = True
                return None
            src_hash = hashlib.sha256(_CU_PATH.read_bytes()).hexdigest()[:12]
            mod_name = f"halo_ink2_fused_sm{maj}{min_}_{src_hash}"
            ext_root = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(
                tempfile.gettempdir(), "halo_torch_ext"
            )
            build_dir = os.path.join(ext_root, mod_name)
            os.makedirs(build_dir, exist_ok=True)
            arch = f"{maj}.{min_}"
            prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
            prev_append = os.environ.pop("NVCC_APPEND_FLAGS", None)
            os.environ["TORCH_CUDA_ARCH_LIST"] = arch
            try:
                _ext = _load_cpp_extension(
                    name=mod_name,
                    sources=[str(_CU_PATH)],
                    extra_cuda_cflags=[
                        "-O3",
                        f"-gencode=arch=compute_{maj}{min_},code=[sm_{maj}{min_},compute_{maj}{min_}]",
                        "--use_fast_math",
                        "-std=c++17",
                    ],
                    build_directory=build_dir,
                    verbose=False,
                )
            finally:
                if prev_arch is None:
                    os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
                else:
                    os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch
                if prev_append is not None:
                    os.environ["NVCC_APPEND_FLAGS"] = prev_append
        except Exception as exc:
            _load_failed = True
            logger.warning("Inkling2 vectorized CUDA fused kernels unavailable; using Triton fallback: %s", exc)
            return None
        return _ext


def get_cached_concat(tensors: tuple[torch.Tensor, ...], *, slice_cols: slice | None = None) -> torch.Tensor:
    """Cache row-concatenated frozen weight slices (e.g. ``W_dm_all [48*64, 2304]`` or ``W_dh_qkv [192, 2304]``)."""
    key = (
        *(id(t) for t in tensors),
        -1 if slice_cols is None else (slice_cols.start or 0),
        -1 if slice_cols is None else (slice_cols.stop or 0),
    )
    entry = _w_pack_cache.get(key)
    if entry is not None:
        refs, ptrs, packed = entry
        if all(r() is t and t.data_ptr() == p for r, t, p in zip(refs, tensors, ptrs, strict=True)):
            return packed
    parts = [t[:, slice_cols] if slice_cols is not None else t for t in tensors]
    packed = torch.cat(parts, dim=0).contiguous()
    if len(_w_pack_cache) > 256:
        _w_pack_cache.clear()
    _w_pack_cache[key] = (tuple(weakref.ref(t) for t in tensors), tuple(t.data_ptr() for t in tensors), packed)
    return packed


def _cuda_fused_enabled() -> bool:
    return (
        not _load_failed
        and env_flag("HALO_SM90_INKLING2_FUSED", True)
        and not torch.are_deterministic_algorithms_enabled()
    )


def _aligned16(t: torch.Tensor) -> bool:
    return t.is_cuda and t.stride(-1) == 1 and (t.data_ptr() & 15) == 0


def _aligned16_2d(t: torch.Tensor) -> bool:
    return _aligned16(t) and (t.ndim < 2 or ((t.stride(0) * t.element_size()) & 15) == 0)


def can_use_cuda_bar_2304(xs: tuple[torch.Tensor, ...], query: torch.Tensor) -> bool:
    if not _cuda_fused_enabled() or not xs:
        return False
    k, q = len(xs), query.shape[0]
    if not (1 <= k <= 5 and 1 <= q <= 4):
        return False
    if xs[0].shape[-1] != _HIDDEN or query.shape[-1] != _HIDDEN:
        return False
    if query.requires_grad or query.dtype not in (torch.bfloat16, torch.float32) or not _aligned16_2d(query):
        return False
    return all(t.dtype in (torch.bfloat16, torch.float32) and _aligned16_2d(t) for t in xs)


def can_use_cuda_sigmoid_gate_bf16(
    a2d: torch.Tensor, g2d: torch.Tensor, dy2d: torch.Tensor | None = None
) -> bool:
    """Eligibility guard for vectorized BF16 sigmoid gate (exact 3072 ILP=2, exact 2304, and general cols % 8 == 0)."""
    if not _cuda_fused_enabled():
        return False
    if a2d.ndim != 2 or g2d.ndim != 2 or a2d.shape != g2d.shape:
        return False
    n_rows, cols = a2d.shape
    if n_rows <= 0 or cols <= 0 or (cols & 7) != 0:
        return False
    if a2d.dtype != torch.bfloat16 or g2d.dtype != torch.bfloat16:
        return False
    if not (_aligned16_2d(a2d) and _aligned16_2d(g2d)):
        return False
    return dy2d is None or (
        dy2d.ndim == 2 and dy2d.shape == a2d.shape and dy2d.dtype == torch.bfloat16 and _aligned16_2d(dy2d)
    )


def can_use_cuda_head_norm_bf16(
    x_c: torch.Tensor,
    scale: torch.Tensor | None = None,
    pos_c: torch.Tensor | None = None,
    dy_c: torch.Tensor | None = None,
    *,
    syb: int = 0,
    syh: int = 0,
    sys: int = 0,
    sdyb: int = 0,
    sdyh: int = 0,
    sdys: int = 0,
) -> bool:
    """Eligibility guard for warp-safe BF16 head norm across D in {16, 32, 64, 128, 256} (incl. Inkling-2 d_rel=16)."""
    if not _cuda_fused_enabled() or x_c.ndim != 4:
        return False
    batch, seq_len, num_heads, head_dim = x_c.shape
    if batch <= 0 or seq_len <= 0 or num_heads <= 0 or head_dim not in _HEAD_NORM_DIMS:
        return False
    if x_c.dtype != torch.bfloat16 or not _aligned16(x_c):
        return False
    if (x_c.stride(0) & 7) != 0 or (x_c.stride(1) & 7) != 0 or (x_c.stride(2) & 7) != 0:
        return False
    if (syb & 7) != 0 or (syh & 7) != 0 or (sys & 7) != 0:
        return False
    if scale is not None and (
        scale.dtype not in (torch.bfloat16, torch.float32)
        or not _aligned16(scale)
        or (scale.ndim >= 2 and (scale.stride(0) & 7) != 0)
    ):
        return False
    if pos_c is not None and (not pos_c.is_cuda or pos_c.dtype not in (torch.int64, torch.int32)):
        return False
    return dy_c is None or (
        dy_c.dtype == torch.bfloat16
        and _aligned16(dy_c)
        and (sdyb & 7) == 0
        and (sdyh & 7) == 0
        and (sdys & 7) == 0
    )


def can_use_cuda_rms_norm_2304(
    x2d: torch.Tensor,
    w1d: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    dy2d: torch.Tensor | None = None,
    rstd: torch.Tensor | None = None,
    dx: torch.Tensor | None = None,
) -> bool:
    """Eligibility guard for exact-2304 1-pass RMSNorm forward and backward (n_rows >= 2048 tuned on Hopper)."""
    if not _cuda_fused_enabled() or x2d.ndim != 2:
        return False
    n_rows, hidden = x2d.shape
    if hidden != _HIDDEN or n_rows < 2048:
        return False
    if (
        x2d.dtype not in (torch.bfloat16, torch.float32)
        or w1d.dtype not in (torch.bfloat16, torch.float32)
        or out_dtype not in (torch.bfloat16, torch.float32)
        or not _aligned16_2d(x2d)
        or not _aligned16(w1d)
    ):
        return False
    if dy2d is not None and (dy2d.dtype not in (torch.bfloat16, torch.float32) or not _aligned16_2d(dy2d)):
        return False
    if rstd is not None and (not rstd.is_cuda or rstd.dtype != torch.float32 or not rstd.is_contiguous()):
        return False
    return dx is None or (dx.dtype in (torch.bfloat16, torch.float32) and _aligned16_2d(dx))


def can_use_cuda_dual_rms_norm_2304(
    h2d: torch.Tensor,
    m2d: torch.Tensor,
    hm_cat: torch.Tensor,
    *,
    dh: torch.Tensor | None = None,
    dm: torch.Tensor | None = None,
) -> bool:
    """Eligibility guard for exact-2304 1-barrier DualRMSNorm cat forward and backward-add (zero 4096 padding)."""
    if not _cuda_fused_enabled() or h2d.ndim != 2 or m2d.ndim != 2 or hm_cat.ndim != 2:
        return False
    n_rows, hidden = h2d.shape
    if hidden != _HIDDEN or n_rows <= 0 or m2d.shape != (n_rows, _HIDDEN) or hm_cat.shape != (n_rows, 2 * _HIDDEN):
        return False
    for t in (h2d, m2d, hm_cat):
        if t.dtype not in (torch.bfloat16, torch.float32) or not _aligned16_2d(t):
            return False
    for opt in (dh, dm):
        if opt is not None and (
            opt.shape != (n_rows, _HIDDEN)
            or opt.dtype not in (torch.bfloat16, torch.float32)
            or not _aligned16_2d(opt)
        ):
            return False
    return True


def can_use_cuda_tanh_mix_rmsnorm_2304(
    h2d: torch.Tensor,
    m2d: torch.Tensor,
    fm: torch.Tensor,
    lw: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    dy2d: torch.Tensor | None = None,
    dh: torch.Tensor | None = None,
    dm: torch.Tensor | None = None,
) -> bool:
    """Eligibility guard for standalone exact-2304 tanh-mix + RMSNorm forward and backward."""
    if not _cuda_fused_enabled() or h2d.ndim != 2 or m2d.ndim != 2:
        return False
    n_rows, hidden = h2d.shape
    if hidden != _HIDDEN or n_rows <= 0 or m2d.shape != (n_rows, _HIDDEN) or fm.shape != (n_rows, 2 * _HIDDEN):
        return False
    if (
        out_dtype != torch.bfloat16
        or fm.dtype != torch.bfloat16
        or lw.dtype != torch.bfloat16
        or h2d.dtype not in (torch.bfloat16, torch.float32)
        or m2d.dtype not in (torch.bfloat16, torch.float32)
        or not _aligned16_2d(h2d)
        or not _aligned16_2d(m2d)
        or not _aligned16_2d(fm)
        or not _aligned16(lw)
    ):
        return False
    if dy2d is not None and (dy2d.dtype != torch.bfloat16 or not _aligned16_2d(dy2d)):
        return False
    for opt in (dh, dm):
        if opt is not None and (opt.dtype not in (torch.bfloat16, torch.float32) or not _aligned16_2d(opt)):
            return False
    return True


def can_use_cuda_short_conv_k4(
    x_c: torch.Tensor,
    w2d: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    bias_c: torch.Tensor | None = None,
    mask_c: torch.Tensor | None = None,
    pos_c: torch.Tensor | None = None,
    res_c: torch.Tensor | None = None,
) -> bool:
    """Eligibility guard for 128-bit 4-tap depthwise causal short conv (B*S <= 1024 tuned on Hopper, H % 8 == 0)."""
    if not _cuda_fused_enabled() or x_c.ndim != 3 or w2d.ndim != 2:
        return False
    batch, seq_len, hidden = x_c.shape
    if batch <= 0 or seq_len <= 0 or batch * seq_len > 1024 or w2d.shape[1] != 4 or (hidden & 7) != 0:
        return False
    if (
        x_c.dtype not in (torch.bfloat16, torch.float32)
        or w2d.dtype not in (torch.bfloat16, torch.float32)
        or out_dtype not in (torch.bfloat16, torch.float32)
        or not _aligned16(x_c)
        or (x_c.stride(0) & 7) != 0
        or (x_c.stride(1) & 7) != 0
    ):
        return False
    if bias_c is not None and (bias_c.dtype not in (torch.bfloat16, torch.float32) or not _aligned16(bias_c)):
        return False
    if mask_c is not None and (not mask_c.is_cuda or mask_c.element_size() != 1):
        return False
    if pos_c is not None and (not pos_c.is_cuda or pos_c.dtype not in (torch.int64, torch.int32)):
        return False
    return res_c is None or (
        res_c.dtype in (torch.bfloat16, torch.float32)
        and _aligned16(res_c)
        and (res_c.stride(0) & 7) == 0
        and (res_c.stride(1) & 7) == 0
    )


class _HoistedMsgPassState:
    """Ephemeral per-forward-pass container shared by ``_MessagePassBegin`` and the 48 zero-``m`` gates of one loop
    pass. Created fresh on every forward (never attached to module state) and cleared inside
    ``_MessagePassBegin.backward`` so CUDAGraph capture records exact deterministic overwrite->accum->finalize order."""

    __slots__ = (
        "c_all",
        "dc",
        "dpu",
        "du_acc",
        "ext",
        "gate_eps",
        "gram",
        "m_acc",
        "m_started",
        "n_gates",
        "n_rows",
        "pu",
        "q_all",
        "rstd_m_all",
        "rstd_u",
        "u_f32",
        "u_mix",
        "u_started",
        "w_dm_all",
    )

    def __init__(
        self,
        ext: Any,
        u_f32: torch.Tensor,
        u_mix: torch.Tensor,
        rstd_u: torch.Tensor,
        gram: torch.Tensor,
        c_all: torch.Tensor,
        rstd_m_all: torch.Tensor,
        pu: torch.Tensor,
        q_all: torch.Tensor,
        w_dm_all: torch.Tensor,
        gate_eps: float,
    ) -> None:
        self.ext = ext
        self.u_f32 = u_f32
        self.u_mix = u_mix
        self.rstd_u = rstd_u
        self.gram = gram
        self.c_all = c_all
        self.rstd_m_all = rstd_m_all
        self.pu = pu
        self.q_all = q_all
        self.w_dm_all = w_dm_all
        self.gate_eps = gate_eps
        self.n_rows = int(u_f32.shape[1])
        self.n_gates = int(c_all.shape[1])
        self.du_acc: torch.Tensor | None = None
        self.dpu: torch.Tensor | None = None
        self.dc: torch.Tensor | None = None
        self.m_acc: torch.Tensor | None = None
        self.u_started = False
        self.m_started = False

    def ensure_bwd_bufs(self) -> tuple[bool, bool]:
        if self.du_acc is None:
            k = self.u_f32.shape[0]
            t = self.n_rows
            g = self.n_gates
            r = self.pu.shape[3]
            self.du_acc = torch.empty_like(self.u_f32)
            self.dpu = torch.zeros((k, t, g, r), device=self.pu.device, dtype=torch.bfloat16)
            self.dc = torch.zeros((t, g, k), device=self.c_all.device, dtype=torch.float32)
            self.m_acc = torch.empty((t, k * k), device=self.gram.device, dtype=torch.float32)
        au = self.u_started
        am = self.m_started
        return au, am


class _MessagePassBegin(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_all: torch.Tensor,
        w_dm_all: torch.Tensor,
        msg_eps: float,
        gate_eps: float,
        state_box: list[_HoistedMsgPassState | None],
        *xs: torch.Tensor,
    ) -> torch.Tensor:
        ext = get_fused_ext()
        orig_shape = xs[0].shape
        xs2d = [x.reshape(-1, _HIDDEN) for x in xs]
        xs2d = [x if _aligned16(x) else x.contiguous() for x in xs2d]
        u_f32, u_bf16, rstd_u, gram = ext.hoist_msg_norm_gram_2304(xs2d, float(msg_eps))
        k, t, _ = u_f32.shape
        g_cnt = q_all.shape[0]
        with torch.amp.autocast("cuda", enabled=False):
            q_bf = q_all if q_all.dtype == torch.bfloat16 else q_all.to(torch.bfloat16)
            scores = torch.mm(u_bf16.view(k * t, _HIDDEN), q_bf.t()).float().view(k, t, g_cnt)
            pu = torch.mm(u_bf16.view(k * t, _HIDDEN), w_dm_all.t()).view(k, t, g_cnt, _RANK)
        u_mix = u_f32
        del u_bf16
        c_all, rstd_m_all = ext.msg_softmax_rstdm(scores, gram, _INV_SQRT_H, float(gate_eps))
        del scores
        state = _HoistedMsgPassState(ext, u_f32, u_mix, rstd_u, gram, c_all, rstd_m_all, pu, q_bf, w_dm_all, float(gate_eps))
        state_box[0] = state
        ctx.state = state
        ctx.orig_shape = orig_shape
        ctx.x_dtypes = tuple(x.dtype for x in xs)
        # 1-element dependency token ensures autograd runs backward strictly AFTER all 48 gates finish.
        return torch.empty((1,), device=xs[0].device, dtype=torch.float32)

    @staticmethod
    def backward(ctx, _grad_token: torch.Tensor):
        state: _HoistedMsgPassState = ctx.state
        need_xs = ctx.needs_input_grad[5:]
        k = state.u_f32.shape[0]
        t = state.n_rows
        if not any(need_xs) or not state.u_started or t == 0:
            dxs = [
                torch.zeros(ctx.orig_shape, device=state.u_f32.device, dtype=dt) if nd else None
                for nd, dt in zip(need_xs, ctx.x_dtypes, strict=True)
            ]
            state.du_acc = state.dpu = state.dc = state.m_acc = None
            return (None, None, None, None, None, *dxs)

        with torch.amp.autocast("cuda", enabled=False):
            du_g = torch.mm(state.dpu.view(k * t, state.n_gates * _RANK), state.w_dm_all).view(k, t, _HIDDEN)
            c = state.c_all
            dc = state.dc
            dscores = (c * (dc - (c * dc).sum(dim=-1, keepdim=True))) * _INV_SQRT_H
            du_q = torch.mm(dscores.permute(2, 0, 1).reshape(k * t, state.n_gates).to(state.q_all.dtype), state.q_all).view(
                k, t, _HIDDEN
            )
        dxs_2d: list[torch.Tensor | None] = [
            torch.empty((t, _HIDDEN), device=state.u_f32.device, dtype=dt) if nd else None
            for nd, dt in zip(need_xs, ctx.x_dtypes, strict=True)
        ]
        state.ext.hoist_msg_norm_gram_bwd_2304(
            state.u_f32, state.rstd_u, state.du_acc, du_g, du_q, state.m_acc, dxs_2d
        )
        # Drop transient backward buffers immediately after use.
        state.du_acc = state.dpu = state.dc = state.m_acc = None
        state.u_started = state.m_started = False
        return (
            None,
            None,
            None,
            None,
            None,
            *(dx.view(ctx.orig_shape) if dx is not None else None for dx in dxs_2d),
        )


class _ZeroMMessageGateSingle(torch.autograd.Function):
    """Single zero-``m`` fused ``RMSNorm(MessageGate(h, m_hoisted))`` (for full-attn q/k/v and mlp_message_gate)."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        pass_token: torch.Tensor,
        state: _HoistedMsgPassState,
        g_idx: int,
        w_dh: torch.Tensor,
        w_fm: torch.Tensor,
        lw: torch.Tensor,
        eps: float,
        ln_eps: float,
    ) -> torch.Tensor:
        ext = state.ext
        orig_shape = h.shape
        h2d = h.reshape(-1, _HIDDEN)
        if not _aligned16(h2d):
            h2d = h2d.contiguous()
        hn, rstd_h = ext.h_norm_bf16_2304(h2d, float(eps))
        with torch.amp.autocast("cuda", enabled=False):
            g_h = torch.mm(hn, w_dh.t())
        del hn
        g = ext.msg_combine_g(g_h, state.pu, state.c_all, state.rstd_m_all, g_idx)
        del g_h
        with torch.amp.autocast("cuda", enabled=False):
            fm = torch.mm(g, w_fm.t())
        out, rstd_out = ext.tanh_mix_rmsnorm_fwd_zerom_2304(
            h2d, state.u_mix, fm, lw, state.c_all, g_idx, float(ln_eps)
        )
        saved_fm = fm if _save_fm_enabled(h2d.shape[0]) else None
        del fm
        ctx.save_for_backward(h2d, g, rstd_h, rstd_out, w_dh, w_fm, lw, saved_fm)
        ctx.state = state
        ctx.g_idx = g_idx
        ctx.orig_shape = orig_shape
        ctx.h_dtype = h.dtype
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        h2d, g, rstd_h, rstd_out, w_dh, w_fm, lw, saved_fm = ctx.saved_tensors
        state: _HoistedMsgPassState = ctx.state
        ext = state.ext
        t = h2d.shape[0]
        g_idx = ctx.g_idx
        need_h = ctx.needs_input_grad[0]
        need_tok = ctx.needs_input_grad[1]
        if t == 0 or not (need_h or need_tok):
            dh = torch.empty(ctx.orig_shape, device=dy.device, dtype=ctx.h_dtype) if need_h else None
            return dh, None, None, None, None, None, None, None, None

        dy2d = dy.reshape(-1, _HIDDEN)
        if not _aligned16(dy2d):
            dy2d = dy2d.contiguous()
        dh = torch.empty((t, _HIDDEN), device=dy.device, dtype=ctx.h_dtype)
        dfm = torch.empty((t, 2 * _HIDDEN), device=dy.device, dtype=torch.bfloat16)
        if saved_fm is not None:
            fm = saved_fm
        else:
            with torch.amp.autocast("cuda", enabled=False):
                fm = torch.mm(g, w_fm.t())
        au, am = state.ensure_bwd_bufs()
        ext.tanh_mix_rmsnorm_bwd_zerom_2304(
            h2d, state.u_mix, fm, lw, rstd_out, dy2d, state.c_all,
            dh, dfm, state.du_acc, state.dc, g_idx, au, False,
        )
        state.u_started = True
        del fm, saved_fm
        with torch.amp.autocast("cuda", enabled=False):
            dg = torch.mm(dfm, w_fm)
        del dfm
        dg_h = torch.empty((t, _RANK), device=dy.device, dtype=torch.bfloat16)
        alpha_h = torch.empty((t,), device=dy.device, dtype=torch.float32)
        ext.msg_dg_split_r64(
            dg, g, state.pu, state.c_all, rstd_h, state.rstd_m_all, state.gram,
            dg_h, alpha_h, state.dpu, state.dc, state.m_acc, g_idx, am, False,
        )
        state.m_started = True
        del dg
        if need_h:
            with torch.amp.autocast("cuda", enabled=False):
                dh_g = torch.mm(dg_h, w_dh)
            del dg_h
            ext.add_dh_scaled_2304(dh, dh_g, h2d, alpha_h)
            del dh_g
        tok_grad = torch.zeros((1,), device=dy.device, dtype=torch.float32) if need_tok else None
        return (dh.view(ctx.orig_shape) if need_h else None), tok_grad, None, None, None, None, None, None, None


class _ZeroMMessageGateSharedQKV(torch.autograd.Function):
    """Fused 3-gate ``(q, k, v)`` zero-``m`` ``RMSNorm(MessageGate(h, m_hoisted))`` for sliding loop layers:
    computes ``h_norm`` ONCE, merges 3 ``W_dh`` GEMMs into ONE ``[T, 2304] @ [2304, 192]`` in fwd AND
    ONE ``[T, 192] @ [192, 2304]`` in bwd, eliminating 2 extra ``[T, 2304]`` fp32 ``CUDAFunctor_add`` merges."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        pass_token: torch.Tensor,
        state: _HoistedMsgPassState,
        g_base: int,
        w_dh_qkv: torch.Tensor,
        w_fm_q: torch.Tensor,
        w_fm_k: torch.Tensor,
        w_fm_v: torch.Tensor,
        lw: torch.Tensor,
        eps: float,
        ln_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ext = state.ext
        orig_shape = h.shape
        h2d = h.reshape(-1, _HIDDEN)
        if not _aligned16(h2d):
            h2d = h2d.contiguous()
        hn, rstd_h = ext.h_norm_bf16_2304(h2d, float(eps))
        with torch.amp.autocast("cuda", enabled=False):
            gh_all = torch.mm(hn, w_dh_qkv.t())  # [T, 192]
        del hn
        gq = ext.msg_combine_g(gh_all[:, 0:_RANK], state.pu, state.c_all, state.rstd_m_all, g_base)
        gk = ext.msg_combine_g(gh_all[:, _RANK : 2 * _RANK], state.pu, state.c_all, state.rstd_m_all, g_base + 1)
        gv = ext.msg_combine_g(gh_all[:, 2 * _RANK : 3 * _RANK], state.pu, state.c_all, state.rstd_m_all, g_base + 2)
        del gh_all
        with torch.amp.autocast("cuda", enabled=False):
            fm_q = torch.mm(gq, w_fm_q.t())
            fm_k = torch.mm(gk, w_fm_k.t())
            fm_v = torch.mm(gv, w_fm_v.t())
        oq, ok, ov, rq, rk, rv = ext.tanh_mix_rmsnorm_fwd_zerom_qkv_2304(
            h2d, h2d, h2d, state.u_mix, fm_q, fm_k, fm_v, lw, lw, lw, state.c_all, g_base, float(ln_eps), True
        )
        save_fm = _save_fm_enabled(h2d.shape[0])
        ctx.save_for_backward(
            h2d, gq, gk, gv, rstd_h, rq, rk, rv, w_dh_qkv, w_fm_q, w_fm_k, w_fm_v, lw,
            fm_q if save_fm else None,
            fm_k if save_fm else None,
            fm_v if save_fm else None,
        )
        del fm_q, fm_k, fm_v
        ctx.state = state
        ctx.g_base = g_base
        ctx.orig_shape = orig_shape
        ctx.h_dtype = h.dtype
        return oq.view(orig_shape), ok.view(orig_shape), ov.view(orig_shape)

    @staticmethod
    def backward(ctx, dy_q: torch.Tensor, dy_k: torch.Tensor, dy_v: torch.Tensor):
        h2d, gq, gk, gv, rstd_h, rq, rk, rv, w_dh_qkv, w_fm_q, w_fm_k, w_fm_v, lw, s_fm_q, s_fm_k, s_fm_v = ctx.saved_tensors
        state: _HoistedMsgPassState = ctx.state
        ext = state.ext
        t = h2d.shape[0]
        gb = ctx.g_base
        need_h = ctx.needs_input_grad[0]
        need_tok = ctx.needs_input_grad[1]
        if t == 0 or not (need_h or need_tok):
            dh = torch.empty(ctx.orig_shape, device=dy_q.device, dtype=ctx.h_dtype) if need_h else None
            return dh, None, None, None, None, None, None, None, None, None, None

        dh = torch.empty((t, _HIDDEN), device=h2d.device, dtype=ctx.h_dtype) if need_h else None
        dfm_q = torch.empty((t, 2 * _HIDDEN), device=h2d.device, dtype=torch.bfloat16)
        dfm_k = torch.empty((t, 2 * _HIDDEN), device=h2d.device, dtype=torch.bfloat16)
        dfm_v = torch.empty((t, 2 * _HIDDEN), device=h2d.device, dtype=torch.bfloat16)
        dg_h_all = torch.empty((t, 3 * _RANK), device=h2d.device, dtype=torch.bfloat16)
        alpha_h = torch.empty((t,), device=h2d.device, dtype=torch.float32)

        dyq = dy_q.reshape(-1, _HIDDEN)
        dyk = dy_k.reshape(-1, _HIDDEN)
        dyv = dy_v.reshape(-1, _HIDDEN)
        if not _aligned16(dyq):
            dyq = dyq.contiguous()
        if not _aligned16(dyk):
            dyk = dyk.contiguous()
        if not _aligned16(dyv):
            dyv = dyv.contiguous()
        if s_fm_q is not None:
            fm_q, fm_k, fm_v = s_fm_q, s_fm_k, s_fm_v
        else:
            with torch.amp.autocast("cuda", enabled=False):
                fm_q = torch.mm(gq, w_fm_q.t())
                fm_k = torch.mm(gk, w_fm_k.t())
                fm_v = torch.mm(gv, w_fm_v.t())
        au, am = state.ensure_bwd_bufs()
        ext.tanh_mix_rmsnorm_bwd_zerom_qkv_2304(
            h2d, h2d, h2d, state.u_mix, fm_q, fm_k, fm_v, lw, lw, lw, rq, rk, rv, dyq, dyk, dyv, state.c_all,
            dh, None, None, dfm_q, dfm_k, dfm_v, state.du_acc, state.dc, gb, au, True,
        )
        state.u_started = True
        del fm_q, fm_k, fm_v, s_fm_q, s_fm_k, s_fm_v

        for s, (dfm_s, g_s, w_fm_s) in enumerate(
            ((dfm_q, gq, w_fm_q), (dfm_k, gk, w_fm_k), (dfm_v, gv, w_fm_v))
        ):
            with torch.amp.autocast("cuda", enabled=False):
                dg = torch.mm(dfm_s, w_fm_s)
            ext.msg_dg_split_r64(
                dg, g_s, state.pu, state.c_all, rstd_h, state.rstd_m_all, state.gram,
                dg_h_all[:, s * _RANK : (s + 1) * _RANK], alpha_h, state.dpu, state.dc, state.m_acc,
                gb + s, am or (s > 0), s > 0,
            )
            state.m_started = True
            del dg
        del dfm_q, dfm_k, dfm_v
        if need_h:
            with torch.amp.autocast("cuda", enabled=False):
                dh_g = torch.mm(dg_h_all, w_dh_qkv)
            del dg_h_all
            ext.add_dh_scaled_2304(dh, dh_g, h2d, alpha_h)
            del dh_g
        tok_grad = torch.zeros((1,), device=h2d.device, dtype=torch.float32) if need_tok else None
        return (
            (dh.view(ctx.orig_shape) if need_h else None),
            tok_grad, None, None, None, None, None, None, None, None, None,
        )


def can_hoist_message_pass(
    msg_mod: Any,
    core_layers: Any,
    prev_blocks: tuple[torch.Tensor, ...],
    prev_hidden: torch.Tensor | None,
) -> bool:
    if _load_failed or not env_flag("HALO_SM90_INKLING2_FUSED", True) or torch.are_deterministic_algorithms_enabled():
        return False
    if msg_mod is None or prev_hidden is None or not prev_hidden.is_cuda:
        return False
    k = len(prev_blocks) + 1
    if not (1 <= k <= 4) or prev_hidden.shape[-1] != _HIDDEN:
        return False
    q = getattr(msg_mod, "query", None)
    if q is None or q.requires_grad or not q.is_cuda or q.ndim != 3 or q.shape[1] != 4 or q.shape[2] != _HIDDEN:
        return False
    if q.shape[0] != len(core_layers):
        return False
    if any(t.dtype not in (torch.bfloat16, torch.float32) or not t.is_cuda for t in (*prev_blocks, prev_hidden)):
        return False
    for layer in core_layers:
        for ln_attr in ("input_layernorm", "q_input_layernorm", "k_input_layernorm", "v_input_layernorm", "post_attention_layernorm"):
            ln = getattr(layer, ln_attr, None)
            if ln is not None and (ln.weight.requires_grad or ln.weight.dtype != torch.bfloat16 or not ln.weight.is_cuda):
                return False
        for attr in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
            gm = getattr(layer, attr, None)
            if gm is None:
                return False
            if getattr(gm.down_proj, "lora_A", None) is not None or getattr(gm.forget_gate_proj, "lora_A", None) is not None or getattr(gm.message_gate_proj, "lora_A", None) is not None:
                return False
            if gm.down_proj.bias is not None or gm.forget_gate_proj.bias is not None or gm.message_gate_proj.bias is not None:
                return False
            wd = gm.down_proj.weight
            wf = gm.forget_gate_proj.weight
            wm = gm.message_gate_proj.weight
            if (
                wd.requires_grad or wf.requires_grad or wm.requires_grad
                or wd.dtype != torch.bfloat16 or wf.dtype != torch.bfloat16 or wm.dtype != torch.bfloat16
                or wd.shape != (_RANK, 2 * _HIDDEN)
            ):
                return False
    return get_fused_ext() is not None


def begin_hoisted_message_pass(
    msg_mod: Any,
    core_layers: Any,
    prev_blocks: tuple[torch.Tensor, ...],
    prev_hidden: torch.Tensor,
) -> tuple[torch.Tensor, _HoistedMsgPassState]:
    w_downs = tuple(
        getattr(layer, attr).down_proj.weight
        for layer in core_layers
        for attr in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate")
    )
    w_dm_all = get_cached_concat(w_downs, slice_cols=slice(_HIDDEN, 2 * _HIDDEN))
    q_all = msg_mod.query.reshape(-1, _HIDDEN)
    if not q_all.is_contiguous():
        q_all = q_all.contiguous()
    gate_eps = float(core_layers[0].q_message_gate.norm.eps)
    box: list[_HoistedMsgPassState | None] = [None]
    tok = _MessagePassBegin.apply(
        q_all, w_dm_all, float(msg_mod.norm.eps), gate_eps, box, *prev_blocks, prev_hidden
    )
    state = box[0]
    assert state is not None
    return tok, state


def run_zerom_message_gate_single(
    gate_mod: Any,
    h: torch.Tensor,
    ln_mod: Any,
    pass_token: torch.Tensor,
    state: _HoistedMsgPassState,
    g_idx: int,
) -> torch.Tensor:
    w_dh = get_cached_concat((gate_mod.down_proj.weight,), slice_cols=slice(0, _HIDDEN))
    w_fm = get_cached_concat((gate_mod.forget_gate_proj.weight, gate_mod.message_gate_proj.weight))
    lw = ln_mod.weight if ln_mod.weight.is_contiguous() else ln_mod.weight.contiguous()
    return _ZeroMMessageGateSingle.apply(
        h, pass_token, state, g_idx, w_dh, w_fm, lw, float(gate_mod.norm.eps), float(ln_mod.variance_epsilon)
    )


def run_zerom_message_gate_qkv(
    layer: Any,
    h: torch.Tensor,
    ln_mod: Any,
    pass_token: torch.Tensor,
    state: _HoistedMsgPassState,
    g_base: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    qg, kg, vg = layer.q_message_gate, layer.k_message_gate, layer.v_message_gate
    w_dh_qkv = get_cached_concat(
        (qg.down_proj.weight, kg.down_proj.weight, vg.down_proj.weight), slice_cols=slice(0, _HIDDEN)
    )
    w_fm_q = get_cached_concat((qg.forget_gate_proj.weight, qg.message_gate_proj.weight))
    w_fm_k = get_cached_concat((kg.forget_gate_proj.weight, kg.message_gate_proj.weight))
    w_fm_v = get_cached_concat((vg.forget_gate_proj.weight, vg.message_gate_proj.weight))
    lw = ln_mod.weight if ln_mod.weight.is_contiguous() else ln_mod.weight.contiguous()
    return _ZeroMMessageGateSharedQKV.apply(
        h, pass_token, state, g_base, w_dh_qkv, w_fm_q, w_fm_k, w_fm_v, lw,
        float(qg.norm.eps), float(ln_mod.variance_epsilon),
    )


class _ZeroMMessageGateFullQKV(torch.autograd.Function):
    """Fused 3-gate ``(q, k, v)`` zero-``m`` gate for full-attention loop layers with distinct ``(qh, kh, vh)`` and
    distinct RMSNorm weights, still reading ``U_f32`` and reading/writing ``du_acc`` only ONCE across Q, K, and V."""

    @staticmethod
    def forward(
        ctx,
        qh: torch.Tensor,
        kh: torch.Tensor,
        vh: torch.Tensor,
        pass_token: torch.Tensor,
        state: _HoistedMsgPassState,
        g_base: int,
        w_dh_q: torch.Tensor,
        w_dh_k: torch.Tensor,
        w_dh_v: torch.Tensor,
        w_fm_q: torch.Tensor,
        w_fm_k: torch.Tensor,
        w_fm_v: torch.Tensor,
        lw_q: torch.Tensor,
        lw_k: torch.Tensor,
        lw_v: torch.Tensor,
        eps: float,
        ln_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ext = state.ext
        orig_shape = qh.shape
        hq = qh.reshape(-1, _HIDDEN)
        hk = kh.reshape(-1, _HIDDEN)
        hv = vh.reshape(-1, _HIDDEN)
        if not _aligned16(hq):
            hq = hq.contiguous()
        if not _aligned16(hk):
            hk = hk.contiguous()
        if not _aligned16(hv):
            hv = hv.contiguous()
        hnq, rhq = ext.h_norm_bf16_2304(hq, float(eps))
        hnk, rhk = ext.h_norm_bf16_2304(hk, float(eps))
        hnv, rhv = ext.h_norm_bf16_2304(hv, float(eps))
        with torch.amp.autocast("cuda", enabled=False):
            ghq = torch.mm(hnq, w_dh_q.t())
            ghk = torch.mm(hnk, w_dh_k.t())
            ghv = torch.mm(hnv, w_dh_v.t())
        del hnq, hnk, hnv
        gq = ext.msg_combine_g(ghq, state.pu, state.c_all, state.rstd_m_all, g_base)
        gk = ext.msg_combine_g(ghk, state.pu, state.c_all, state.rstd_m_all, g_base + 1)
        gv = ext.msg_combine_g(ghv, state.pu, state.c_all, state.rstd_m_all, g_base + 2)
        del ghq, ghk, ghv
        with torch.amp.autocast("cuda", enabled=False):
            fm_q = torch.mm(gq, w_fm_q.t())
            fm_k = torch.mm(gk, w_fm_k.t())
            fm_v = torch.mm(gv, w_fm_v.t())
        oq, ok, ov, rq, rk, rv = ext.tanh_mix_rmsnorm_fwd_zerom_qkv_2304(
            hq, hk, hv, state.u_mix, fm_q, fm_k, fm_v, lw_q, lw_k, lw_v, state.c_all, g_base, float(ln_eps), False
        )
        save_fm = _save_fm_enabled(hq.shape[0])
        ctx.save_for_backward(
            hq, hk, hv, gq, gk, gv, rhq, rhk, rhv, rq, rk, rv,
            w_dh_q, w_dh_k, w_dh_v, w_fm_q, w_fm_k, w_fm_v, lw_q, lw_k, lw_v,
            fm_q if save_fm else None,
            fm_k if save_fm else None,
            fm_v if save_fm else None,
        )
        del fm_q, fm_k, fm_v
        ctx.state = state
        ctx.g_base = g_base
        ctx.orig_shape = orig_shape
        ctx.dtypes = (qh.dtype, kh.dtype, vh.dtype)
        return oq.view(orig_shape), ok.view(orig_shape), ov.view(orig_shape)

    @staticmethod
    def backward(ctx, dy_q: torch.Tensor, dy_k: torch.Tensor, dy_v: torch.Tensor):
        (
            hq, hk, hv, gq, gk, gv, rhq, rhk, rhv, rq, rk, rv,
            w_dh_q, w_dh_k, w_dh_v, w_fm_q, w_fm_k, w_fm_v, lw_q, lw_k, lw_v,
            s_fm_q, s_fm_k, s_fm_v,
        ) = ctx.saved_tensors
        state: _HoistedMsgPassState = ctx.state
        ext = state.ext
        t = hq.shape[0]
        gb = ctx.g_base
        needs = ctx.needs_input_grad[:3]
        need_tok = ctx.needs_input_grad[3]
        none_tail = (None,) * 13
        if t == 0 or not (any(needs) or need_tok):
            dhs = tuple(torch.empty(ctx.orig_shape, device=hq.device, dtype=dt) if nd else None for nd, dt in zip(needs, ctx.dtypes, strict=True))
            return (*dhs, None, *none_tail)
        dhq = torch.empty((t, _HIDDEN), device=hq.device, dtype=ctx.dtypes[0]) if needs[0] else None
        dhk = torch.empty((t, _HIDDEN), device=hq.device, dtype=ctx.dtypes[1]) if needs[1] else None
        dhv = torch.empty((t, _HIDDEN), device=hq.device, dtype=ctx.dtypes[2]) if needs[2] else None
        dfm_q = torch.empty((t, 2 * _HIDDEN), device=hq.device, dtype=torch.bfloat16)
        dfm_k = torch.empty((t, 2 * _HIDDEN), device=hq.device, dtype=torch.bfloat16)
        dfm_v = torch.empty((t, 2 * _HIDDEN), device=hq.device, dtype=torch.bfloat16)
        dyq = dy_q.reshape(-1, _HIDDEN)
        dyk = dy_k.reshape(-1, _HIDDEN)
        dyv = dy_v.reshape(-1, _HIDDEN)
        if not _aligned16(dyq):
            dyq = dyq.contiguous()
        if not _aligned16(dyk):
            dyk = dyk.contiguous()
        if not _aligned16(dyv):
            dyv = dyv.contiguous()
        if s_fm_q is not None:
            fm_q, fm_k, fm_v = s_fm_q, s_fm_k, s_fm_v
        else:
            with torch.amp.autocast("cuda", enabled=False):
                fm_q = torch.mm(gq, w_fm_q.t())
                fm_k = torch.mm(gk, w_fm_k.t())
                fm_v = torch.mm(gv, w_fm_v.t())
        au, am = state.ensure_bwd_bufs()
        ext.tanh_mix_rmsnorm_bwd_zerom_qkv_2304(
            hq, hk, hv, state.u_mix, fm_q, fm_k, fm_v, lw_q, lw_k, lw_v, rq, rk, rv, dyq, dyk, dyv, state.c_all,
            dhq, dhk, dhv, dfm_q, dfm_k, dfm_v, state.du_acc, state.dc, gb, au, False,
        )
        state.u_started = True
        del fm_q, fm_k, fm_v, s_fm_q, s_fm_k, s_fm_v
        dg_h = torch.empty((t, _RANK), device=hq.device, dtype=torch.bfloat16)
        alpha_h = torch.empty((t,), device=hq.device, dtype=torch.float32)
        for s, (h_s, dh_s, rh_s, dfm_s, g_s, w_dh_s, w_fm_s) in enumerate(
            (
                (hq, dhq, rhq, dfm_q, gq, w_dh_q, w_fm_q),
                (hk, dhk, rhk, dfm_k, gk, w_dh_k, w_fm_k),
                (hv, dhv, rhv, dfm_v, gv, w_dh_v, w_fm_v),
            )
        ):
            with torch.amp.autocast("cuda", enabled=False):
                dg = torch.mm(dfm_s, w_fm_s)
            ext.msg_dg_split_r64(
                dg, g_s, state.pu, state.c_all, rh_s, state.rstd_m_all, state.gram,
                dg_h, alpha_h, state.dpu, state.dc, state.m_acc, gb + s, am or (s > 0), False,
            )
            state.m_started = True
            del dg
            if dh_s is not None:
                with torch.amp.autocast("cuda", enabled=False):
                    dh_g = torch.mm(dg_h, w_dh_s)
                ext.add_dh_scaled_2304(dh_s, dh_g, h_s, alpha_h)
                del dh_g
        del dfm_q, dfm_k, dfm_v, dg_h, alpha_h
        tok_grad = torch.zeros((1,), device=hq.device, dtype=torch.float32) if need_tok else None
        return (
            dhq.view(ctx.orig_shape) if dhq is not None else None,
            dhk.view(ctx.orig_shape) if dhk is not None else None,
            dhv.view(ctx.orig_shape) if dhv is not None else None,
            tok_grad,
            *none_tail,
        )


def run_zerom_message_gate_full_qkv(
    layer: Any,
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    pass_token: torch.Tensor,
    state: _HoistedMsgPassState,
    g_base: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    qg, kg, vg = layer.q_message_gate, layer.k_message_gate, layer.v_message_gate
    w_dh_q = get_cached_concat((qg.down_proj.weight,), slice_cols=slice(0, _HIDDEN))
    w_dh_k = get_cached_concat((kg.down_proj.weight,), slice_cols=slice(0, _HIDDEN))
    w_dh_v = get_cached_concat((vg.down_proj.weight,), slice_cols=slice(0, _HIDDEN))
    w_fm_q = get_cached_concat((qg.forget_gate_proj.weight, qg.message_gate_proj.weight))
    w_fm_k = get_cached_concat((kg.forget_gate_proj.weight, kg.message_gate_proj.weight))
    w_fm_v = get_cached_concat((vg.forget_gate_proj.weight, vg.message_gate_proj.weight))
    lw_q = layer.q_input_layernorm.weight.contiguous()
    lw_k = layer.k_input_layernorm.weight.contiguous()
    lw_v = layer.v_input_layernorm.weight.contiguous()
    return _ZeroMMessageGateFullQKV.apply(
        qh, kh, vh, pass_token, state, g_base,
        w_dh_q, w_dh_k, w_dh_v, w_fm_q, w_fm_k, w_fm_v, lw_q, lw_k, lw_v,
        float(qg.norm.eps), float(layer.q_input_layernorm.variance_epsilon),
    )
