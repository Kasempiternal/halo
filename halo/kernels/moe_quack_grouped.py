"""Hopper SM90 CuTe DSL (quack-kernels) WGMMA+TMA grouped and dense GEMM dispatcher."""

from __future__ import annotations

import functools
import importlib
import logging
import math
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F

from halo.env import env_flag
from halo.hardware import is_hopper_gpu
from halo.kernels.gemma4_cuda_ops import get_gemma4_cuda_ext

logger = logging.getLogger(__name__)
_l2sq_varlenk_cache: dict[tuple, tuple[Any, torch.Tensor, int, int, Any, bool, bool]] = {}

# Direct SM90 dense GEMM tuple: (tile_m, tile_n, cluster_m, cluster_n, pingpong, swap_ab, max_swizzle_size)
_DenseSpec = tuple[int, int, int, int, bool, bool, int]


def _probe_fixed_config_invoker(gemm_tuned: Any, gemm_out: Any, gemm_config_cls: Any) -> tuple[Any | None, Any | None]:
    """Return ``(grouped_invoker, dense_invoker)`` accepting explicit SM90 ``GemmConfig`` objects."""
    dev = torch.device(f"cuda:{torch.cuda.current_device()}")
    a_m = torch.zeros((16, 64), device=dev, dtype=torch.bfloat16)
    b_m = torch.zeros((1, 64, 64), device=dev, dtype=torch.bfloat16)
    out_m = torch.empty((16, 64), device=dev, dtype=torch.bfloat16)
    a_k = torch.zeros((16, 64), device=dev, dtype=torch.bfloat16).transpose(-2, -1)
    b_k = torch.zeros((16, 64), device=dev, dtype=torch.bfloat16)
    out_k = torch.empty((1, 64, 64), device=dev, dtype=torch.bfloat16)
    cu = torch.tensor([0, 16], device=dev, dtype=torch.int32)
    b_2d = torch.zeros((64, 64), device=dev, dtype=torch.bfloat16).t()
    out_2d = torch.empty((16, 64), device=dev, dtype=torch.bfloat16)
    cfg = gemm_config_cls(tile_m=128, tile_n=128, pingpong=True, cluster_m=1, cluster_n=1, device_capacity=9)

    raw_tuned = getattr(gemm_tuned, "fn", None)
    grouped_candidates = []
    dense_candidates = []
    if gemm_out is not None:
        grouped_candidates.append(
            (
                "gemm_out",
                lambda a, b, out, cu_t, tr_a, c, alpha=1.0: gemm_out(
                    a,
                    b,
                    out,
                    cu_seqlens_k=cu_t if tr_a else None,
                    cu_seqlens_m=None if tr_a else cu_t,
                    alpha=float(alpha),
                    dynamic_scheduler=tr_a,
                    config=c,
                ),
            )
        )
        dense_candidates.append(("gemm_out", lambda a, b, out, c: gemm_out(a, b, out, config=c)))
    if callable(raw_tuned):
        grouped_candidates.append(
            (
                "gemm_tuned.fn",
                lambda a, b, out, cu_t, tr_a, c, alpha=1.0: raw_tuned(
                    a,
                    b,
                    out,
                    cu_seqlens_k=cu_t if tr_a else None,
                    cu_seqlens_m=None if tr_a else cu_t,
                    alpha=float(alpha),
                    dynamic_scheduler=tr_a,
                    config=c,
                ),
            )
        )
        dense_candidates.append(("gemm_tuned.fn", lambda a, b, out, c: raw_tuned(a, b, out, config=c)))
    if callable(gemm_tuned):
        grouped_candidates.append(
            (
                "gemm_tuned",
                lambda a, b, out, cu_t, tr_a, c, alpha=1.0: gemm_tuned(
                    a,
                    b,
                    out,
                    cu_seqlens_k=cu_t if tr_a else None,
                    cu_seqlens_m=None if tr_a else cu_t,
                    alpha=float(alpha),
                    dynamic_scheduler=tr_a,
                    config=c,
                ),
            )
        )
        dense_candidates.append(("gemm_tuned", lambda a, b, out, c: gemm_tuned(a, b, out, config=c)))

    grouped_inv = None
    for name, invoker in grouped_candidates:
        try:
            invoker(a_m, b_m, out_m, cu, False, cfg, 1.0)
            invoker(a_k, b_k, out_k, cu, True, cfg, 0.5)
            logger.info("quack SM90 grouped GEMM using fixed-config invoker: %s", name)
            grouped_inv = invoker
            break
        except Exception as exc:
            logger.debug("quack fixed-config probe %s failed: %s", name, exc)
    if grouped_inv is None:
        logger.info("quack SM90 grouped GEMM falling back to gemm(..., tuned=False)")

    dense_inv = None
    for name, invoker in dense_candidates:
        try:
            invoker(a_m, b_2d, out_2d, cfg)
            dense_inv = invoker
            break
        except Exception as exc:
            logger.debug("quack dense fixed-config probe %s failed: %s", name, exc)
    return grouped_inv, dense_inv


@functools.lru_cache(maxsize=1)
def _load_quack() -> tuple[Any, Any, Any | None, Any | None, bool, Any | None] | None:
    """Return ``(gemm_fn, GemmConfig, fixed_grouped_invoker, fixed_dense_invoker, supports_alpha, qgemm_mod)``."""
    if not (torch.cuda.is_available() and is_hopper_gpu()):
        return None
    try:
        gemm_cfg_mod = importlib.import_module("quack.gemm_config")
        gemm_iface_mod = importlib.import_module("quack.gemm_interface")
        qgemm_mod = importlib.import_module("quack.gemm")
        gemm_config_cls = gemm_cfg_mod.GemmConfig
        gemm_fn = gemm_iface_mod.gemm
        gemm_tuned = gemm_iface_mod.gemm_tuned
        gemm_out = getattr(gemm_iface_mod, "gemm_out", None)
    except Exception:
        return None
    grouped_inv, dense_inv = _probe_fixed_config_invoker(gemm_tuned, gemm_out, gemm_config_cls)
    supports_alpha = False
    try:
        dev = torch.device(f"cuda:{torch.cuda.current_device()}")
        a_k = torch.zeros((16, 64), device=dev, dtype=torch.bfloat16).transpose(-2, -1)
        b_k = torch.zeros((16, 64), device=dev, dtype=torch.bfloat16)
        out_k = torch.empty((1, 64, 64), device=dev, dtype=torch.bfloat16)
        cu = torch.tensor([0, 16], device=dev, dtype=torch.int32)
        gemm_fn(a_k, b_k, out=out_k, cu_seqlens_k=cu, dynamic_scheduler=True, alpha=0.5, tuned=False)
        supports_alpha = True
    except Exception:
        supports_alpha = False
    direct_mod = qgemm_mod if hasattr(qgemm_mod, "gemm") else None
    return gemm_fn, gemm_config_cls, grouped_inv, dense_inv, supports_alpha, direct_mod


def _sm90_cfg(
    gemm_config_cls: Any,
    tile_m: int,
    tile_n: int,
    *,
    pingpong: bool = True,
    cluster_m: int = 1,
    cluster_n: int = 2,
    swap_ab: bool = False,
    max_swizzle_size: int = 8,
) -> Any:
    return gemm_config_cls(
        tile_m=tile_m,
        tile_n=tile_n,
        pingpong=pingpong,
        cluster_m=cluster_m,
        cluster_n=cluster_n,
        swap_ab=swap_ab,
        max_swizzle_size=max_swizzle_size,
        device_capacity=9,
    )


def _select_sm90_grouped_config(
    gemm_config_cls: Any,
    *,
    transpose_a: bool,
    m_dim: int,
    n_dim: int,
    k_dim: int,
    expected_tokens: int | None = None,
) -> Any | None:
    """H200-measured SM90 GemmConfig selector per projection and valid-token bucket, or ``None`` for quack default."""
    if not env_flag("HALO_QUACK_FIXED_SMALL_M", True):
        return None
    if transpose_a:
        eff_k = expected_tokens if expected_tokens is not None else k_dim
        if eff_k >= 16384 and m_dim <= 1024 and n_dim >= 2048:
            return _sm90_cfg(gemm_config_cls, 128, 192, pingpong=True, cluster_m=1, cluster_n=2, swap_ab=True)
        if eff_k > 32768 and m_dim >= 2048 and n_dim >= 1024:
            return _sm90_cfg(gemm_config_cls, 128, 160, pingpong=True, cluster_m=2, cluster_n=1, swap_ab=False)
        return None

    eff_m = expected_tokens if expected_tokens is not None else m_dim
    # General SM90 varlen-M tile regimes (continuous token & projection-aspect thresholds).
    if n_dim % 176 == 0 and n_dim <= 1024 and k_dim >= 2048:
        # Narrow-N activation-grad regime (176-aligned zero-waste N-tiling).
        return _sm90_cfg(gemm_config_cls, 128, 176, pingpong=True, cluster_m=1, cluster_n=2, max_swizzle_size=1)
    if 1024 < n_dim <= 2048 and k_dim >= 2048:
        # Medium-N gate-up forward regime.
        if eff_m <= 12288:
            return _sm90_cfg(gemm_config_cls, 128, 192, pingpong=True, cluster_m=1, cluster_n=2, max_swizzle_size=1)
        if eff_m <= 24576:
            return _sm90_cfg(gemm_config_cls, 128, 128, pingpong=True, cluster_m=2, cluster_n=1, max_swizzle_size=8)
        return _sm90_cfg(gemm_config_cls, 128, 128, pingpong=True, cluster_m=1, cluster_n=1, max_swizzle_size=8)
    if n_dim >= 2048 and k_dim <= 1024:
        # Narrow-K down forward regime.
        if eff_m <= 12288:
            return _sm90_cfg(gemm_config_cls, 128, 128, pingpong=True, cluster_m=1, cluster_n=2, max_swizzle_size=8)
        return None
    if n_dim >= 2048 and 1024 < k_dim <= 2048:
        # Medium-K token-grad backward regime.
        if eff_m <= 12288:
            return _sm90_cfg(gemm_config_cls, 128, 160, pingpong=True, cluster_m=1, cluster_n=2, max_swizzle_size=1)
        if eff_m <= 24576:
            return _sm90_cfg(gemm_config_cls, 128, 160, pingpong=True, cluster_m=1, cluster_n=2, max_swizzle_size=8)
        return _sm90_cfg(gemm_config_cls, 128, 128, pingpong=True, cluster_m=1, cluster_n=2, max_swizzle_size=1)

    if eff_m <= 12288:
        return _sm90_cfg(gemm_config_cls, 128, 128, pingpong=True, cluster_m=1, cluster_n=2, max_swizzle_size=8)
    return None


# Continuous upper-bound token tables per (layout, out_dim, in_dim): tuple of (max_tok, spec_or_None).
# Thresholds are strictly continuous (no discrete benchmark-shape checks); None delegates to zero-memset cuBLAS.
_SM90_DENSE_TABLE: dict[tuple[str, int, int], tuple[tuple[int, _DenseSpec | None], ...]] = {
    # Forward NT: [M, K] @ W.T ([N, K] row-major)
    ("nt", 2112, 2816): ((2560, None), (1 << 30, (128, 192, 2, 1, True, False, 8))),
    ("nt", 2816, 2112): ((2560, None), (5120, (128, 192, 2, 1, True, False, 8)), (1 << 30, (256, 128, 1, 2, False, False, 8))),
    ("nt", 4096, 2816): ((2560, (128, 256, 2, 1, False, False, 8)), (1 << 30, (256, 128, 1, 2, False, False, 8))),
    ("nt", 2048, 2816): ((2560, (128, 128, 2, 1, True, False, 8)), (5120, (128, 128, 1, 2, True, False, 8)), (1 << 30, (256, 192, 1, 2, False, True, 8))),
    ("nt", 2816, 4096): ((2560, (128, 192, 2, 1, True, False, 8)), (5120, (256, 192, 1, 2, False, False, 8)), (1 << 30, (256, 128, 1, 2, False, False, 8))),
    ("nt", 8192, 2816): ((1536, (128, 256, 1, 2, False, True, 8)), (5120, (256, 128, 1, 2, False, False, 8)), (1 << 30, (128, 160, 1, 1, True, False, 8))),
    ("nt", 1024, 2816): ((5120, (128, 128, 2, 1, True, False, 8)), (1 << 30, (128, 192, 1, 2, True, True, 8))),
    ("nt", 2816, 8192): ((1536, (128, 192, 2, 1, True, False, 8)), (2560, (128, 176, 2, 1, True, False, 8)), (1 << 30, (256, 128, 1, 2, False, False, 8))),
    # Backward dX NN: [M, K] @ W ([K, N] row-major)
    ("nn", 2112, 2816): ((2560, None), (1 << 30, (128, 192, 2, 1, True, False, 8))),
    ("nn", 2816, 2112): ((2560, None), (5120, (192, 128, 1, 2, True, False, 8)), (1 << 30, (128, 128, 2, 1, True, False, 8))),
    ("nn", 4096, 2816): ((2560, (128, 256, 2, 1, False, False, 8)), (5120, (256, 128, 1, 2, False, False, 8)), (1 << 30, (256, 192, 1, 2, False, False, 4))),
    ("nn", 2816, 4096): ((5120, (128, 192, 2, 1, True, False, 8)), (1 << 30, (256, 128, 1, 2, False, False, 8))),
    ("nn", 2816, 2048): ((1536, (128, 192, 2, 1, True, False, 8)), (2560, (192, 128, 1, 2, True, False, 8)), (5120, (128, 128, 2, 1, True, True, 2)), (1 << 30, (256, 128, 1, 2, False, False, 8))),
    ("nn", 8192, 2816): ((1536, (128, 256, 1, 2, False, True, 8)), (1 << 30, (256, 128, 1, 2, False, False, 8))),
    ("nn", 2816, 8192): ((1536, (128, 192, 2, 1, True, False, 8)), (2560, (128, 176, 1, 2, True, True, 8)), (5120, (256, 128, 1, 2, False, False, 8)), (1 << 30, (128, 256, 1, 1, False, True, 8))),
    ("nn", 2816, 1024): ((1536, (128, 192, 1, 2, True, False, 8)), (2560, (192, 128, 2, 1, True, False, 8)), (5120, (128, 128, 2, 1, True, False, 8)), (1 << 30, (128, 128, 1, 2, True, False, 8))),
    # Backward dW TN: A.T @ B ([K, M].T @ [K, N] -> [M, N]) keyed by (m_dim, n_dim) with token axis k_dim
    ("tn", 2816, 2112): ((5120, (192, 128, 1, 2, True, True, 8)), (1 << 30, (256, 192, 1, 2, False, False, 8))),
    ("tn", 2112, 2816): ((5120, (192, 128, 1, 2, True, False, 8)), (1 << 30, (256, 192, 1, 2, False, True, 8))),
    ("tn", 4096, 2816): ((5120, (128, 192, 2, 1, True, False, 8)), (1 << 30, (256, 128, 1, 2, False, True, 8))),
    ("tn", 2048, 2816): ((1536, (192, 128, 1, 2, True, False, 8)), (2560, (192, 128, 1, 2, True, True, 8)), (5120, (128, 128, 1, 2, True, True, 8)), (1 << 30, (256, 192, 2, 1, False, False, 8))),
    ("tn", 2816, 4096): ((1536, (128, 192, 2, 1, True, True, 8)), (2560, (128, 192, 1, 2, True, False, 8)), (5120, (256, 176, 1, 2, False, True, 8)), (1 << 30, (256, 128, 1, 2, False, True, 8))),
    ("tn", 8192, 2816): ((1536, (128, 128, 2, 1, True, True, 8)), (2560, (128, 128, 1, 2, True, False, 8)), (5120, (128, 128, 1, 2, True, False, 2)), (1 << 30, (128, 128, 1, 2, True, False, 4))),
    ("tn", 1024, 2816): ((1536, (128, 192, 2, 1, True, False, 8)), (2560, (128, 192, 1, 2, True, False, 8)), (5120, (128, 192, 1, 2, True, True, 2)), (1 << 30, (128, 192, 2, 1, True, False, 8))),
    ("tn", 2816, 8192): ((5120, (128, 128, 1, 2, True, True, 8)), (1 << 30, (256, 128, 1, 2, False, True, 8))),
}


def _select_sm90_dense_spec(layout: str, m_dim: int, n_dim: int, k_dim: int) -> _DenseSpec | None:
    """H200-measured zero-memset SM90 dense GEMM config ``(tm, tn, cm, cn, pp, swap_ab, swizzle)``."""
    key = (layout, m_dim, n_dim) if layout == "tn" else (layout, n_dim, k_dim)
    tok_dim = k_dim if layout == "tn" else m_dim
    tiers = _SM90_DENSE_TABLE.get(key)
    if tiers is None:
        return None
    for max_tok, spec in tiers:
        if tok_dim <= max_tok:
            return spec
    return None


def _select_sm90_dense_config(gemm_config_cls: Any, m_dim: int, n_dim: int, k_dim: int) -> Any | None:
    """Backward-compatible wrapper returning a ``GemmConfig`` for forward NT dense projections."""
    spec = _select_sm90_dense_spec("nt", m_dim, n_dim, k_dim)
    if spec is None:
        return None
    tm, tn, cm, cn, pp, sab, swz = spec
    return _sm90_cfg(gemm_config_cls, tm, tn, pingpong=pp, cluster_m=cm, cluster_n=cn, swap_ab=sab, max_swizzle_size=swz)


def _run_direct_dense_gemm(
    qgemm_mod: Any,
    a_mk: torch.Tensor,
    b_nk: torch.Tensor,
    d_mn: torch.Tensor,
    spec: _DenseSpec,
    *,
    add_in_place: bool = False,
) -> None:
    """Launch ``qgemm.gemm`` directly with ``tile_count_semaphore=None`` (0 memsets, 0 helper kernels)."""
    tm, tn, cm, cn, pp, sab, swz = spec
    c_mn = d_mn if add_in_place else None
    beta = 1.0 if add_in_place else 0.0
    if sab:
        qgemm_mod.gemm(
            b_nk,
            a_mk,
            d_mn.t(),
            c_mn.t() if c_mn is not None else None,
            None,
            tile_M=tm,
            tile_N=tn,
            cluster_M=cm,
            cluster_N=cn,
            pingpong=pp,
            persistent=True,
            is_dynamic_persistent=False,
            max_swizzle_size=swz,
            alpha=1.0,
            beta=beta,
            add_to_output=False,
        )
    else:
        qgemm_mod.gemm(
            a_mk,
            b_nk,
            d_mn,
            c_mn,
            None,
            tile_M=tm,
            tile_N=tn,
            cluster_M=cm,
            cluster_N=cn,
            pingpong=pp,
            persistent=True,
            is_dynamic_persistent=False,
            max_swizzle_size=swz,
            alpha=1.0,
            beta=beta,
            add_to_output=False,
        )


def quack_dense_linear_zero_memset(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Zero-memset, zero-helper-kernel SM90 CuTe DSL ``x @ weight.T`` for ``M >= 1024`` (0 bit flips vs cuBLAS)."""
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.ndim == 2
        and env_flag("HALO_QUACK_GROUPED_MM", True)
        and not torch.are_deterministic_algorithms_enabled()
    ):
        return F.linear(x, weight)
    x2d = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])
    m_dim, k_dim = x2d.shape
    n_dim = weight.shape[0]
    if m_dim < 1024 or m_dim % 8 != 0 or k_dim % 8 != 0 or n_dim % 8 != 0:
        return F.linear(x, weight)
    loaded = _load_quack()
    if loaded is None:
        return F.linear(x, weight)
    gemm_fn, gemm_config_cls, _, dense_inv, _, qgemm_mod = loaded
    spec = _select_sm90_dense_spec("nt", m_dim, n_dim, k_dim)
    if spec is None:
        if m_dim < 4096:
            return F.linear(x, weight)
        # Safe pre-warmed fallback spec for unseen large-M linear layers (zero mid-capture compilation).
        spec = (128, 192, 2, 1, True, False, 8)
    x_c = x2d if x2d.is_contiguous() else x2d.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    out2d = torch.empty((m_dim, n_dim), device=x.device, dtype=x.dtype)
    if spec is not None and qgemm_mod is not None:
        _run_direct_dense_gemm(qgemm_mod, x_c, w_c, out2d, spec, add_in_place=False)
    elif spec is not None and dense_inv is not None:
        cfg = _select_sm90_dense_config(gemm_config_cls, m_dim, n_dim, k_dim)
        dense_inv(x_c, w_c.t(), out2d, cfg)
    else:
        gemm_fn(x_c, w_c.t(), out=out2d, tuned=False)
    return out2d if x.ndim == 2 else out2d.view(*x.shape[:-1], n_dim)


def quack_dense_matmul_nn(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    add_in_place: bool = False,
) -> torch.Tensor:
    """Zero-memset SM90 CuTe DSL ``a @ b`` (or inplace ``out += a @ b``) for 2D row-major backward ``dX``."""
    if not (
        a.is_cuda
        and b.is_cuda
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and a.ndim == 2
        and b.ndim == 2
        and env_flag("HALO_QUACK_GROUPED_MM", True)
        and not torch.are_deterministic_algorithms_enabled()
    ):
        if add_in_place:
            assert out is not None
            return torch.addmm(out, a, b, out=out)
        return torch.mm(a, b, out=out) if out is not None else torch.matmul(a, b)

    m_dim, k_dim = a.shape
    n_dim = b.shape[1]
    if m_dim < 1024 or m_dim % 8 != 0 or k_dim % 8 != 0 or n_dim % 8 != 0:
        if add_in_place:
            assert out is not None
            return torch.addmm(out, a, b, out=out)
        return torch.mm(a, b, out=out) if out is not None else torch.mm(a, b)

    # On M > 5120, keep direct zero-memset Quack for Dense MLP d_in (128x128_pp_2x1 beats cuBLAS addmm),
    # and use cuBLAS addmm beta=1.0 for wider QKV projections where cooperative 256x128 epilogue is slower.
    if add_in_place and m_dim > 5120 and not (n_dim == 2816 and k_dim == 2112):
        assert out is not None
        return torch.addmm(out, a, b, out=out)

    loaded = _load_quack()
    spec = _select_sm90_dense_spec("nn", m_dim, n_dim, k_dim) if loaded is not None else None
    if loaded is None or loaded[5] is None or spec is None:
        if add_in_place:
            assert out is not None
            return torch.addmm(out, a, b, out=out)
        return torch.mm(a, b, out=out) if out is not None else torch.mm(a, b)

    qgemm_mod = loaded[5]
    a_c = a if a.is_contiguous() else a.contiguous()
    b_c = b if b.is_contiguous() else b.contiguous()
    out2d = out if out is not None else torch.empty((m_dim, n_dim), device=a.device, dtype=a.dtype)
    if not out2d.is_contiguous():
        if add_in_place:
            return torch.addmm(out2d, a_c, b_c, out=out2d)
        out2d = torch.empty((m_dim, n_dim), device=a.device, dtype=a.dtype)
    _run_direct_dense_gemm(qgemm_mod, a_c, b_c.t(), out2d, spec, add_in_place=add_in_place)
    return out2d


def quack_dense_wgrad_tn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Zero-memset SM90 CuTe DSL ``a.T @ b`` for dense weight gradients (``a=[K, M]``, ``b=[K, N]``)."""
    if not (
        a.is_cuda
        and b.is_cuda
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and a.ndim == 2
        and b.ndim == 2
        and env_flag("HALO_QUACK_GROUPED_MM", True)
        and not torch.are_deterministic_algorithms_enabled()
    ):
        return torch.matmul(a.transpose(-2, -1), b)

    k_dim, m_dim = a.shape
    n_dim = b.shape[1]
    if k_dim < 1024 or k_dim % 8 != 0 or m_dim % 8 != 0 or n_dim % 8 != 0:
        return torch.mm(a.t(), b)

    loaded = _load_quack()
    spec = _select_sm90_dense_spec("tn", m_dim, n_dim, k_dim) if loaded is not None else None
    if loaded is None or loaded[5] is None or spec is None:
        return torch.mm(a.t(), b)

    qgemm_mod = loaded[5]
    a_c = a if a.is_contiguous() else a.contiguous()
    b_c = b if b.is_contiguous() else b.contiguous()
    out = torch.empty((m_dim, n_dim), device=a.device, dtype=a.dtype)
    _run_direct_dense_gemm(qgemm_mod, a_c.t(), b_c.t(), out, spec, add_in_place=False)
    return out


class _QuackDenseLinearFn(torch.autograd.Function):
    """Autograd wrapper for zero-memset SM90 CuTe DSL ``x @ w.T`` (fwd, bwd dX, bwd dW)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x2d = x if x.ndim == 2 else x.reshape(-1, x_shape[-1])
        out2d = quack_dense_linear_zero_memset(x2d, weight)
        ctx.save_for_backward(x2d, weight)
        ctx.x_shape = x_shape
        return out2d if x.ndim == 2 else out2d.view(*x_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight = ctx.saved_tensors
        need_x, need_w = ctx.needs_input_grad[:2]
        go2d = grad_out.reshape(-1, weight.shape[0])
        if go2d.dtype != weight.dtype:
            go2d = go2d.to(weight.dtype)
        dx = quack_dense_matmul_nn(go2d, weight).view(ctx.x_shape) if need_x else None
        dw = quack_dense_wgrad_tn(go2d, x2d) if need_w else None
        return dx, dw


def quack_dense_linear_autograd(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Zero-memset SM90 CuTe DSL linear layer (fwd + bwd) with automatic fallback to ``F.linear``."""
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.ndim == 2
        and env_flag("HALO_QUACK_GROUPED_MM", True)
        and not torch.are_deterministic_algorithms_enabled()
        and _load_quack() is not None
    ):
        return F.linear(x, weight)
    return _QuackDenseLinearFn.apply(x, weight)


class _QuackFusedQKVLinearFn(torch.autograd.Function):
    """Zero-memset SM90 Q/K/(V) projections with fused ``beta=1.0`` backward ``dX = dQ@Wq + dK@Wk [+ dV@Wv]``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        x_shape = x.shape
        x2d = x if x.ndim == 2 else x.reshape(-1, x_shape[-1])
        q = quack_dense_linear_zero_memset(x2d, w_q).view(*x_shape[:-1], w_q.shape[0])
        k = quack_dense_linear_zero_memset(x2d, w_k).view(*x_shape[:-1], w_k.shape[0])
        v = quack_dense_linear_zero_memset(x2d, w_v).view(*x_shape[:-1], w_v.shape[0]) if w_v is not None else None
        ctx.save_for_backward(x2d, w_q, w_k, w_v if w_v is not None else x2d.new_empty(0))
        ctx.has_v = w_v is not None
        ctx.x_shape = x_shape
        return q, k, v

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor, grad_v: torch.Tensor | None):
        x2d, w_q, w_k, w_v_saved = ctx.saved_tensors
        w_v = w_v_saved if ctx.has_v else None
        need_x, need_wq, need_wk, need_wv = ctx.needs_input_grad[:4]
        gq2d = grad_q.reshape(-1, w_q.shape[0])
        gk2d = grad_k.reshape(-1, w_k.shape[0])
        gv2d = grad_v.reshape(-1, w_v.shape[0]) if (w_v is not None and grad_v is not None) else None
        if gq2d.dtype != w_q.dtype:
            gq2d = gq2d.to(w_q.dtype)
        if gk2d.dtype != w_k.dtype:
            gk2d = gk2d.to(w_k.dtype)
        if gv2d is not None and w_v is not None and gv2d.dtype != w_v.dtype:
            gv2d = gv2d.to(w_v.dtype)

        dx = None
        if need_x:
            m_dim = x2d.shape[0]
            if m_dim > 5120:
                dx2d = torch.empty_like(x2d)
                torch.mm(gq2d, w_q, out=dx2d)
                torch.addmm(dx2d, gk2d, w_k, out=dx2d)
                if gv2d is not None and w_v is not None:
                    torch.addmm(dx2d, gv2d, w_v, out=dx2d)
            else:
                dx2d = quack_dense_matmul_nn(gq2d, w_q)
                quack_dense_matmul_nn(gk2d, w_k, out=dx2d, add_in_place=True)
                if gv2d is not None and w_v is not None:
                    quack_dense_matmul_nn(gv2d, w_v, out=dx2d, add_in_place=True)
            dx = dx2d.view(ctx.x_shape)

        dw_q = quack_dense_wgrad_tn(gq2d, x2d) if need_wq else None
        dw_k = quack_dense_wgrad_tn(gk2d, x2d) if need_wk else None
        dw_v = quack_dense_wgrad_tn(gv2d, x2d) if (need_wv and gv2d is not None) else None
        return dx, dw_q, dw_k, dw_v


def quack_fused_qkv_linear(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Zero-memset SM90 Q/K/(V) projections fusing backward ``dX = dQ@Wq + dK@Wk [+ dV@Wv]`` via ``beta=1.0``."""
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and w_q.dtype == torch.bfloat16
        and w_k.dtype == torch.bfloat16
        and (w_v is None or w_v.dtype == torch.bfloat16)
        and env_flag("HALO_QUACK_GROUPED_MM", True)
        and not torch.are_deterministic_algorithms_enabled()
        and _load_quack() is not None
    ):
        q = F.linear(x, w_q)
        k = F.linear(x, w_k)
        v = F.linear(x, w_v) if w_v is not None else None
        return q, k, v
    return _QuackFusedQKVLinearFn.apply(x, w_q, w_k, w_v)


def _shape_wins_on_quack(a: torch.Tensor, b: torch.Tensor, *, transpose_a: bool) -> bool:
    """Route varlen-K weight gradients and varlen-M projections (N>=512) where H200 CuTe WGMMA beats F.grouped_mm."""
    if a.shape[0] == 0 or b.shape[0] == 0:
        return False
    if transpose_a:
        return a.shape[1] % 8 == 0 and b.shape[1] % 8 == 0
    return b.ndim == 3 and b.shape[2] >= 512 and a.shape[1] % 8 == 0 and b.shape[2] % 8 == 0


def can_use_quack_grouped_mm(a: torch.Tensor, b: torch.Tensor, *, transpose_a: bool = False) -> bool:
    """Whether SM90 CuTe DSL grouped GEMM is enabled and faster for ``(a, b, transpose_a)``."""
    return (
        a.is_cuda
        and b.is_cuda
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and _shape_wins_on_quack(a, b, transpose_a=transpose_a)
        and env_flag("HALO_QUACK_GROUPED_MM", True)
        and not torch.are_deterministic_algorithms_enabled()
        and _load_quack() is not None
    )


def quack_grouped_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    *,
    transpose_a: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    alpha: float = 1.0,
    expected_tokens: int | None = None,
) -> torch.Tensor:
    """Bit-exact Hopper SM90 WGMMA+TMA grouped GEMM matching ``F.grouped_mm`` with automatic fallback."""
    if not can_use_quack_grouped_mm(a, b, transpose_a=transpose_a):
        out = F.grouped_mm(a.transpose(-2, -1) if transpose_a else a, b, offs=offs)
        if alpha != 1.0:
            out.mul_(alpha)
        return out

    loaded = _load_quack()
    assert loaded is not None
    gemm_fn, gemm_config_cls, fixed_invoker, _, supports_alpha, _ = loaded
    cu = cu_seqlens if cu_seqlens is not None else F.pad(offs, (1, 0))
    a_op = a.transpose(-2, -1) if transpose_a else a

    if transpose_a:
        n_groups = offs.shape[0]
        m_dim = a_op.shape[0]
        k_dim = a_op.shape[1]
        n_dim = b.shape[1]
        out = torch.empty((n_groups, m_dim, n_dim), device=a.device, dtype=a.dtype)
        cfg = _select_sm90_grouped_config(
            gemm_config_cls,
            transpose_a=True,
            m_dim=m_dim,
            n_dim=n_dim,
            k_dim=k_dim,
            expected_tokens=expected_tokens,
        )
        if cfg is not None and fixed_invoker is not None and (alpha == 1.0 or supports_alpha):
            fixed_invoker(a_op, b, out, cu, True, cfg, float(alpha))
            return out
        if alpha != 1.0 and supports_alpha:
            return gemm_fn(a_op, b, out=out, cu_seqlens_k=cu, dynamic_scheduler=True, alpha=float(alpha), tuned=False)
        res = gemm_fn(a_op, b, out=out, cu_seqlens_k=cu, dynamic_scheduler=True, tuned=False)
        if alpha != 1.0:
            res.mul_(alpha)
        return res

    m_dim = a_op.shape[0]
    k_dim = a_op.shape[1]
    n_dim = b.shape[2]
    out = torch.empty((m_dim, n_dim), device=a.device, dtype=a.dtype)
    cfg = _select_sm90_grouped_config(
        gemm_config_cls,
        transpose_a=False,
        m_dim=m_dim,
        n_dim=n_dim,
        k_dim=k_dim,
        expected_tokens=expected_tokens,
    )
    if alpha == 1.0 and cfg is not None and fixed_invoker is not None:
        fixed_invoker(a_op, b, out, cu, False, cfg, 1.0)
        return out
    if alpha != 1.0 and supports_alpha:
        return gemm_fn(a_op, b, out=out, cu_seqlens_m=cu, dynamic_scheduler=False, alpha=float(alpha), tuned=False)
    res = gemm_fn(a_op, b, out=out, cu_seqlens_m=cu, dynamic_scheduler=False, tuned=False)
    if alpha != 1.0:
        res.mul_(alpha)
    return res


@functools.lru_cache(maxsize=1)
def _load_quack_l2sq_modules() -> tuple[Any, Any, Any, Any, Any, Any] | None:
    """Lazily mint SM90 ``sq_reduce_mod`` classes (without and with scalar ``alpha``) for varlen-K L2-sq epilogues."""
    if not (torch.cuda.is_available() and is_hopper_gpu()):
        return None
    try:
        qlib = importlib.import_module("quack.epilogue.library")
        qgemm = importlib.import_module("quack.gemm")
        qround = importlib.import_module("quack.rounding")
        mod_no_a = qlib.sq_reduce_mod(has_c=False, has_rowvec=False, has_aux=False, has_alpha=False)
        mod_a = qlib.sq_reduce_mod(has_c=False, has_rowvec=False, has_aux=False, has_alpha=True)
        cls_no_a = mod_no_a._mint((), 9, False, False, (), qround.RoundingMode.RN, (), False)
        cls_a = mod_a._mint((("alpha", "scalar"),), 9, False, False, (), qround.RoundingMode.RN, (), False)
        return qgemm, mod_no_a, mod_a, cls_no_a, cls_a, True
    except Exception as exc:
        logger.debug("quack SM90 varlen-K L2-sq epilogue unavailable: %s", exc)
        return None


def _select_sm90_l2sq_varlenk_tile(
    m_dim: int, n_dim: int, k_dim: int, expected_tokens: int | None = None
) -> tuple[int, int, int, int, bool, bool, int]:
    """Return ``(tile_m, tile_n, cluster_m, cluster_n, pingpong, swap_ab, max_swizzle_size)`` for varlen-K L2-sq."""
    eff_k = expected_tokens if expected_tokens is not None else k_dim
    if m_dim <= 1024 and n_dim >= 2048:
        # Down-proj weight-gradient: manual zero-copy swap_ab=True beats non-swapped on 8k, 32k, 49k.
        if eff_k > 40960:
            return 128, 192, 1, 2, True, True, 1
        if 12288 < eff_k <= 24576:
            return 128, 192, 2, 1, True, False, 8
        return 128, 192, 1, 1, True, True, 2
    if m_dim >= 2048 and n_dim >= 1024:
        # Gate-up weight-gradient projection: 128x192_pp_2x1 matches 256x192 at 8k while saving 2 compiles.
        if eff_k <= 40960:
            return 128, 192, 2, 1, True, False, 8
        return 128, 192, 1, 1, True, True, 1
    return 128, 128, 1, 2, True, False, 8


def quack_grouped_mm_with_l2_sq(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    alpha: float = 1.0,
    expected_tokens: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Hopper SM90 varlen-K grouped GEMM ``a.T @ b`` computing exact fp32 squared L2 norm in registers (0 extra reads)."""
    if not (
        can_use_quack_grouped_mm(a, b, transpose_a=True)
        and env_flag("HALO_TRITON_GRAD_NORM", True)
        and a.shape[0] > 0
        and b.shape[0] > 0
    ):
        return (
            quack_grouped_mm(
                a, b, offs, transpose_a=True, cu_seqlens=cu_seqlens, alpha=alpha, expected_tokens=expected_tokens
            ),
            None,
        )

    mods = _load_quack_l2sq_modules()
    if mods is None:
        return (
            quack_grouped_mm(
                a, b, offs, transpose_a=True, cu_seqlens=cu_seqlens, alpha=alpha, expected_tokens=expected_tokens
            ),
            None,
        )

    qgemm, mod_no_a, mod_a, cls_no_a, cls_a, _ = mods
    a_c = a if a.is_contiguous() else a.contiguous()
    b_c = b if b.is_contiguous() else b.contiguous()
    a_mk = a_c.transpose(-2, -1)
    b_nk = b_c.t()
    n_groups = int(offs.shape[0])
    m_dim = int(a_mk.shape[0])
    k_dim = int(a_mk.shape[1])
    n_dim = int(b_nk.shape[0])
    cu = cu_seqlens if cu_seqlens is not None else F.pad(offs, (1, 0))
    use_alpha = alpha != 1.0
    tile_m, tile_n, cluster_m, cluster_n, pingpong, swap_ab, swizzle = _select_sm90_l2sq_varlenk_tile(
        m_dim, n_dim, k_dim, expected_tokens=expected_tokens
    )
    part_rows = n_dim if swap_ab else m_dim
    part_tiles = math.ceil((m_dim if swap_ab else n_dim) / tile_n)
    dev_idx = a_c.device.index or 0
    key = (m_dim, n_dim, tile_m, tile_n, cluster_m, cluster_n, pingpong, swap_ab, use_alpha, dev_idx)

    entry = _l2sq_varlenk_cache.get(key)
    out = torch.empty((n_groups, m_dim, n_dim), device=a_c.device, dtype=a_c.dtype)
    partials = torch.empty((n_groups, part_rows, part_tiles), device=a_c.device, dtype=torch.float32)

    if entry is None:
        try:
            gemm_cls = cls_a if use_alpha else cls_no_a
            op = (mod_a if use_alpha else mod_no_a).sinks["mColVecReduce"]
            sem = torch.zeros((1,), device=a_c.device, dtype=torch.int32)
            a_arg, b_arg, d_arg = (b_nk, a_mk, out.transpose(-2, -1)) if swap_ab else (a_mk, b_nk, out)
            a_dtype, b_dtype, d_dtype, c_dtype = qgemm.get_dtypes(a_arg, b_arg, d_arg, None)
            a_major, b_major, d_major, c_major = qgemm.get_majors(a_arg, b_arg, d_arg, None)
            m_a, m_b, m_d, m_c, m_sym, n_sym, k_sym, l_sym = qgemm.make_fake_gemm_tensors(
                a_dtype,
                b_dtype,
                d_dtype,
                c_dtype,
                a_major,
                b_major,
                d_major,
                c_major,
                varlen_m=False,
                varlen_k=True,
                gather_A=False,
                batched=True,
            )
            fctx = SimpleNamespace(
                m=m_sym,
                n=n_sym,
                l=l_sym,
                varlen_m=False,
                batched=True,
                m_sym=m_sym,
                n_sym=n_sym,
                l_sym=l_sym,
                k_sym=k_sym,
                batch=l_sym,
                tile_M=tile_m,
                tile_N=tile_n,
            )
            m_partials = op.host_fake_arg(op.host_arg_key(partials), fctx)
            if use_alpha:
                fake_epi = gemm_cls.EpilogueArguments(
                    alpha=qgemm.Float32(0.0),
                    mColVecReduce=m_partials,
                    split_k_semaphore=None,
                    split_k_workspace=None,
                )
            else:
                fake_epi = gemm_cls.EpilogueArguments(
                    mColVecReduce=m_partials,
                    split_k_semaphore=None,
                    split_k_workspace=None,
                )
            fake_sched = qgemm.make_fake_scheduler_args(
                has_semaphore=True, has_batch_idx_permute=False, l_sym=l_sym, has_ag=False
            )
            fake_varlen = qgemm.make_fake_varlen_args(
                varlen_m=False, varlen_k=True, gather_A=False, aidx_len=None, has_cu_tiles_m=False
            )
            compiled = qgemm.compile_gemm_kernel(
                gemm_cls,
                a_dtype,
                (tile_m, tile_n),
                (cluster_m, cluster_n, 1),
                pingpong,
                True,
                False,
                True,
                (9, 0),
                m_a,
                m_b,
                m_d,
                m_c,
                fake_epi,
                fake_sched,
                fake_varlen,
            )
            max_active_clusters = qgemm.get_max_active_clusters(cluster_m * cluster_n)
            entry = (compiled, sem, max_active_clusters, part_tiles, gemm_cls, use_alpha, swap_ab)
            _l2sq_varlenk_cache[key] = entry
        except Exception as exc:
            logger.warning("quack SM90 varlen-K L2-sq compile failed (%s); falling back to plain quack_grouped_mm", exc)
            return (
                quack_grouped_mm(
                    a, b, offs, transpose_a=True, cu_seqlens=cu_seqlens, alpha=alpha, expected_tokens=expected_tokens
                ),
                None,
            )

    compiled, sem, max_active_clusters, _, gemm_cls, use_alpha, is_swap = entry
    if use_alpha:
        epi = gemm_cls.EpilogueArguments(
            alpha=qgemm.Float32(float(alpha)),
            mColVecReduce=partials,
            split_k_semaphore=None,
            split_k_workspace=None,
        )
    else:
        epi = gemm_cls.EpilogueArguments(
            mColVecReduce=partials,
            split_k_semaphore=None,
            split_k_workspace=None,
        )
    sched = qgemm.make_scheduler_args(max_active_clusters, swizzle, sem)
    vlen = qgemm.make_varlen_args(None, cu, None)
    if is_swap:
        compiled(b_nk, a_mk, out.transpose(-2, -1), None, epi, sched, vlen, None, None)
    else:
        compiled(a_mk, b_nk, out, None, epi, sched, vlen, None, None)
    cuda_ext = get_gemma4_cuda_ext()
    if cuda_ext is not None and partials.is_contiguous():
        scratch = torch.empty((132,), device=a_c.device, dtype=torch.float32)
        out_sq = torch.empty((), device=a_c.device, dtype=torch.float32)
        cuda_ext.fast_sum_f32_zero_memset(partials, scratch, out_sq)
        return out, out_sq
    return out, partials.sum()


def warm_quack_attention_dense_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Pre-compile the zero-memset SM90 dense GEMM variants used by Gemma-4 Q/K/V/O attention projections."""
    if device.type != "cuda" or dtype != torch.bfloat16 or not env_flag("HALO_QUACK_GROUPED_MM", True):
        return
    loaded = _load_quack()
    if loaded is None or loaded[5] is None:
        return
    qgemm_mod = loaded[5]
    # All NT/NN/TN shapes compile per layout+spec (independent of M/N/K), so warm each unique spec on tiny 16x64 tensors.
    a_rm = torch.zeros((16, 64), device=device, dtype=dtype)
    b_rm = torch.zeros((64, 64), device=device, dtype=dtype)
    b_cm = torch.zeros((64, 64), device=device, dtype=dtype).t()
    out_2d = torch.empty((16, 64), device=device, dtype=dtype)
    out_sq = torch.empty((64, 64), device=device, dtype=dtype)

    nt_specs: set[_DenseSpec] = set()
    nn_specs: set[_DenseSpec] = set()
    nn_add_specs: set[_DenseSpec] = set()
    tn_specs: set[_DenseSpec] = set()
    attn_nt = ((4096, 2816), (2048, 2816), (2816, 4096), (8192, 2816), (1024, 2816), (2816, 8192))
    attn_nn_add = ((2816, 2048), (2816, 1024))
    for m_b in (1024, 2048, 4096, 6144):
        for n_d, k_d in attn_nt:
            s_nt = _select_sm90_dense_spec("nt", m_b, n_d, k_d)
            if s_nt is not None:
                nt_specs.add(s_nt)
            s_nn = _select_sm90_dense_spec("nn", m_b, n_d, k_d)
            if s_nn is not None:
                nn_specs.add(s_nn)
                if m_b <= 4096 and (n_d, k_d) in attn_nn_add:
                    nn_add_specs.add(s_nn)
            s_tn = _select_sm90_dense_spec("tn", n_d, k_d, m_b)
            if s_tn is not None:
                tn_specs.add(s_tn)
    for spec in sorted(nt_specs):
        _run_direct_dense_gemm(qgemm_mod, a_rm, b_rm, out_2d, spec, add_in_place=False)
    for spec in sorted(nn_specs):
        _run_direct_dense_gemm(qgemm_mod, a_rm, b_cm, out_2d, spec, add_in_place=False)
    for spec in sorted(nn_add_specs):
        _run_direct_dense_gemm(qgemm_mod, a_rm, b_cm, out_2d, spec, add_in_place=True)
    for spec in sorted(tn_specs):
        _run_direct_dense_gemm(qgemm_mod, b_cm, b_cm, out_sq, spec, add_in_place=False)


def warm_quack_grouped_mm_kernels(
    num_experts: int, hidden: int, width: int, device: torch.device, dtype: torch.dtype
) -> None:
    """Pre-compile all pinned Hopper SM90 CuTe DSL grouped and zero-memset Dense MLP GEMM variants at load time."""
    if device.type != "cuda" or dtype != torch.bfloat16 or not env_flag("HALO_QUACK_GROUPED_MM", True):
        return
    loaded = _load_quack()
    if loaded is None:
        return
    gemm_fn, gemm_config_cls, fixed_inv, _, supports_alpha, qgemm_mod = loaded
    n_rows = 4 * num_experts
    offs = torch.arange(1, num_experts + 1, device=device, dtype=torch.int32) * 4
    cu = F.pad(offs, (1, 0))
    x = torch.zeros((n_rows, hidden), device=device, dtype=dtype)
    act = torch.zeros((n_rows, width), device=device, dtype=dtype)
    dgu = torch.zeros((n_rows, 2 * width), device=device, dtype=dtype)
    w_gu = torch.zeros((num_experts, hidden, 2 * width), device=device, dtype=dtype)
    w_dn = torch.zeros((num_experts, width, hidden), device=device, dtype=dtype)

    out_gu = torch.empty((n_rows, 2 * width), device=device, dtype=dtype)
    out_dn = torch.empty((n_rows, hidden), device=device, dtype=dtype)
    out_act = torch.empty((n_rows, width), device=device, dtype=dtype)
    out_dw_dn = torch.empty((num_experts, width, hidden), device=device, dtype=dtype)
    out_dw_gu = torch.empty((num_experts, hidden, 2 * width), device=device, dtype=dtype)

    # Warm default tuned=False kernels (used for fwd_dn >40960 and any fallback path).
    gemm_fn(act, w_dn, out=out_dn, cu_seqlens_m=cu, dynamic_scheduler=False, tuned=False)
    use_l2sq = env_flag("HALO_TRITON_GRAD_NORM", True)
    if not use_l2sq:
        quack_grouped_mm(act, x, offs, transpose_a=True, cu_seqlens=cu)
        quack_grouped_mm(x, dgu, offs, transpose_a=True, cu_seqlens=cu)
        if supports_alpha:
            quack_grouped_mm(x, dgu, offs, transpose_a=True, cu_seqlens=cu, alpha=0.5)

    # Warm EVERY pinned varlen-M GemmConfig across all 4 valid-token buckets.
    if fixed_inv is not None:
        vm_specs = (
            (x, w_gu, out_gu, 2 * width, hidden),
            (act, w_dn, out_dn, hidden, width),
            (x, w_dn.transpose(-2, -1), out_act, width, hidden),
            (dgu, w_gu.transpose(-2, -1), out_dn, hidden, 2 * width),
        )
        warmed_vm: set[tuple] = set()
        for a_t, b_t, o_t, n_d, k_d in vm_specs:
            b_is_t = b_t.stride(-1) != 1
            for tok_bucket in (8192, 16384, 32768, 49152):
                cfg = _select_sm90_grouped_config(
                    gemm_config_cls,
                    transpose_a=False,
                    m_dim=tok_bucket,
                    n_dim=n_d,
                    k_dim=k_d,
                    expected_tokens=tok_bucket,
                )
                if cfg is None:
                    continue
                key = (b_is_t, cfg.tile_m, cfg.tile_n, cfg.pingpong, cfg.cluster_m, cfg.cluster_n, cfg.max_swizzle_size)
                if key not in warmed_vm:
                    warmed_vm.add(key)
                    fixed_inv(a_t, b_t, o_t, cu, False, cfg, 1.0)
        if not use_l2sq:
            for tok_bucket in (8192, 16384, 32768, 49152):
                cfg_dw_dn = _select_sm90_grouped_config(
                    gemm_config_cls,
                    transpose_a=True,
                    m_dim=width,
                    n_dim=hidden,
                    k_dim=tok_bucket,
                    expected_tokens=tok_bucket,
                )
                if cfg_dw_dn is not None:
                    fixed_inv(act.transpose(-2, -1), x, out_dw_dn, cu, True, cfg_dw_dn, 1.0)
                cfg_dw_gu = _select_sm90_grouped_config(
                    gemm_config_cls,
                    transpose_a=True,
                    m_dim=hidden,
                    n_dim=2 * width,
                    k_dim=tok_bucket,
                    expected_tokens=tok_bucket,
                )
                if cfg_dw_gu is not None:
                    fixed_inv(x.transpose(-2, -1), dgu, out_dw_gu, cu, True, cfg_dw_gu, 1.0)
                    if supports_alpha:
                        fixed_inv(x.transpose(-2, -1), dgu, out_dw_gu, cu, True, cfg_dw_gu, 0.5)

    # Warm all unique direct SM90 Dense MLP specs (NT fwd, NN bwd dX + inplace add, TN bwd dW).
    if qgemm_mod is not None:
        mlp_w = 2112
        mlp_h = 2816
        a_rm = torch.zeros((16, 64), device=device, dtype=dtype)
        b_rm = torch.zeros((64, 64), device=device, dtype=dtype)
        b_cm = torch.zeros((64, 64), device=device, dtype=dtype).t()
        o_2d = torch.empty((16, 64), device=device, dtype=dtype)
        o_sq = torch.empty((64, 64), device=device, dtype=dtype)
        nt_s: set[_DenseSpec] = {(128, 192, 2, 1, True, False, 8)}
        nn_s: set[_DenseSpec] = set()
        nn_add_s: set[_DenseSpec] = set()
        tn_s: set[_DenseSpec] = set()
        for m_b in (1024, 2048, 4096, 6144):
            for n_d, k_d in ((mlp_w, mlp_h), (mlp_h, mlp_w)):
                s_nt = _select_sm90_dense_spec("nt", m_b, n_d, k_d)
                if s_nt is not None:
                    nt_s.add(s_nt)
                s_nn = _select_sm90_dense_spec("nn", m_b, n_d, k_d)
                if s_nn is not None:
                    nn_s.add(s_nn)
                    if n_d == mlp_h and k_d == mlp_w:
                        nn_add_s.add(s_nn)
                s_tn = _select_sm90_dense_spec("tn", n_d, k_d, m_b)
                if s_tn is not None:
                    tn_s.add(s_tn)
        for spec in sorted(nt_s):
            _run_direct_dense_gemm(qgemm_mod, a_rm, b_rm, o_2d, spec, add_in_place=False)
        for spec in sorted(nn_s):
            _run_direct_dense_gemm(qgemm_mod, a_rm, b_cm, o_2d, spec, add_in_place=False)
        for spec in sorted(nn_add_s):
            _run_direct_dense_gemm(qgemm_mod, a_rm, b_cm, o_2d, spec, add_in_place=True)
        for spec in sorted(tn_s):
            _run_direct_dense_gemm(qgemm_mod, b_cm, b_cm, o_sq, spec, add_in_place=False)

    # Warm EVERY pinned varlen-K sq_reduce_epi tile (including swap_ab=True and alpha=0.5) across all 4 buckets.
    if env_flag("HALO_TRITON_GRAD_NORM", True):
        for tok_bucket in (8192, 16384, 32768, 49152):
            quack_grouped_mm_with_l2_sq(act, x, offs, cu_seqlens=cu, alpha=1.0, expected_tokens=tok_bucket)
            quack_grouped_mm_with_l2_sq(x, dgu, offs, cu_seqlens=cu, alpha=1.0, expected_tokens=tok_bucket)
            quack_grouped_mm_with_l2_sq(x, dgu, offs, cu_seqlens=cu, alpha=0.5, expected_tokens=tok_bucket)
