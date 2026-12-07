"""Hopper SM90 CuTe DSL (quack-kernels) WGMMA+TMA grouped GEMM dispatcher for MoE expert projections."""

from __future__ import annotations

import functools
import importlib
import logging
from typing import Any

import torch
import torch.nn.functional as F

from halo.env import env_flag
from halo.hardware import is_hopper_gpu

logger = logging.getLogger(__name__)


def _probe_fixed_config_invoker(gemm_tuned: Any, gemm_out: Any, gemm_config_cls: Any) -> Any | None:
    """Return a callable ``(a, b, out, cu, transpose_a, cfg) -> None`` that runs a fixed SM90 GemmConfig, or ``None``."""
    dev = torch.device(f"cuda:{torch.cuda.current_device()}")
    a_m = torch.zeros((16, 64), device=dev, dtype=torch.bfloat16)
    b_m = torch.zeros((1, 64, 64), device=dev, dtype=torch.bfloat16)
    out_m = torch.empty((16, 64), device=dev, dtype=torch.bfloat16)
    a_k = torch.zeros((16, 64), device=dev, dtype=torch.bfloat16).transpose(-2, -1)
    b_k = torch.zeros((16, 64), device=dev, dtype=torch.bfloat16)
    out_k = torch.empty((1, 64, 64), device=dev, dtype=torch.bfloat16)
    cu = torch.tensor([0, 16], device=dev, dtype=torch.int32)
    cfg = gemm_config_cls(tile_m=128, tile_n=128, pingpong=True, cluster_m=1, cluster_n=1, device_capacity=9)

    candidates = []
    if gemm_out is not None:
        candidates.append(
            (
                "gemm_out",
                lambda a, b, out, cu_t, tr_a, c: gemm_out(
                    a,
                    b,
                    out,
                    cu_seqlens_k=cu_t if tr_a else None,
                    cu_seqlens_m=None if tr_a else cu_t,
                    dynamic_scheduler=tr_a,
                    config=c,
                ),
            )
        )
    raw_tuned = getattr(gemm_tuned, "fn", None)
    if callable(raw_tuned):
        candidates.append(
            (
                "gemm_tuned.fn",
                lambda a, b, out, cu_t, tr_a, c: raw_tuned(
                    a,
                    b,
                    out,
                    cu_seqlens_k=cu_t if tr_a else None,
                    cu_seqlens_m=None if tr_a else cu_t,
                    dynamic_scheduler=tr_a,
                    config=c,
                ),
            )
        )
    if callable(gemm_tuned):
        candidates.append(
            (
                "gemm_tuned",
                lambda a, b, out, cu_t, tr_a, c: gemm_tuned(
                    a,
                    b,
                    out,
                    cu_seqlens_k=cu_t if tr_a else None,
                    cu_seqlens_m=None if tr_a else cu_t,
                    dynamic_scheduler=tr_a,
                    config=c,
                ),
            )
        )

    for name, invoker in candidates:
        try:
            invoker(a_m, b_m, out_m, cu, False, cfg)
            invoker(a_k, b_k, out_k, cu, True, cfg)
            logger.info("quack SM90 grouped GEMM using fixed-config invoker: %s", name)
            return invoker
        except Exception as exc:
            logger.debug("quack fixed-config probe %s failed: %s", name, exc)
    logger.info("quack SM90 grouped GEMM falling back to gemm(..., tuned=False)")
    return None


@functools.lru_cache(maxsize=1)
def _load_quack() -> tuple[Any, Any, Any | None, bool] | None:
    """Return ``(gemm_fn, GemmConfig, fixed_cfg_invoker, supports_alpha)`` on SM90 Hopper, else ``None``."""
    if not (torch.cuda.is_available() and is_hopper_gpu()):
        return None
    try:
        gemm_cfg_mod = importlib.import_module("quack.gemm_config")
        gemm_iface_mod = importlib.import_module("quack.gemm_interface")
        gemm_config_cls = gemm_cfg_mod.GemmConfig
        gemm_fn = gemm_iface_mod.gemm
        gemm_tuned = gemm_iface_mod.gemm_tuned
        gemm_out = getattr(gemm_iface_mod, "gemm_out", None)
    except Exception:
        return None
    invoker = _probe_fixed_config_invoker(gemm_tuned, gemm_out, gemm_config_cls)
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
    return gemm_fn, gemm_config_cls, invoker, supports_alpha


def _sm90_small_m_config(gemm_config_cls: Any) -> Any:
    """H200-tuned Hopper SM90 GemmConfig (128x128 pingpong 1x2 cluster) beating autotune on small-M MoE shapes."""
    return gemm_config_cls(
        tile_m=128,
        tile_n=128,
        pingpong=True,
        cluster_m=1,
        cluster_n=2,
        swap_ab=False,
        max_swizzle_size=8,
        device_capacity=9,
    )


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
) -> torch.Tensor:
    """Bit-exact Hopper SM90 WGMMA+TMA grouped GEMM matching ``F.grouped_mm`` with automatic fallback."""
    if not can_use_quack_grouped_mm(a, b, transpose_a=transpose_a):
        out = F.grouped_mm(a.transpose(-2, -1) if transpose_a else a, b, offs=offs)
        if alpha != 1.0:
            out.mul_(alpha)
        return out

    loaded = _load_quack()
    assert loaded is not None
    gemm_fn, gemm_config_cls, fixed_invoker, supports_alpha = loaded
    cu = cu_seqlens if cu_seqlens is not None else F.pad(offs, (1, 0))
    a_op = a.transpose(-2, -1) if transpose_a else a

    if transpose_a:
        n_groups = offs.shape[0]
        m_dim = a_op.shape[0]
        n_dim = b.shape[1]
        out = torch.empty((n_groups, m_dim, n_dim), device=a.device, dtype=a.dtype)
        if alpha != 1.0 and supports_alpha:
            return gemm_fn(a_op, b, out=out, cu_seqlens_k=cu, dynamic_scheduler=True, alpha=float(alpha), tuned=False)
        res = gemm_fn(a_op, b, out=out, cu_seqlens_k=cu, dynamic_scheduler=True, tuned=False)
        if alpha != 1.0:
            res.mul_(alpha)
        return res

    m_dim = a_op.shape[0]
    n_dim = b.shape[2]
    out = torch.empty((m_dim, n_dim), device=a.device, dtype=a.dtype)
    if alpha == 1.0 and fixed_invoker is not None and m_dim <= 16384 and env_flag("HALO_QUACK_FIXED_SMALL_M", True):
        fixed_invoker(a_op, b, out, cu, False, _sm90_small_m_config(gemm_config_cls))
        return out
    if alpha != 1.0 and supports_alpha:
        return gemm_fn(a_op, b, out=out, cu_seqlens_m=cu, dynamic_scheduler=False, alpha=float(alpha), tuned=False)
    res = gemm_fn(a_op, b, out=out, cu_seqlens_m=cu, dynamic_scheduler=False, tuned=False)
    if alpha != 1.0:
        res.mul_(alpha)
    return res


def warm_quack_grouped_mm_kernels(
    num_experts: int, hidden: int, width: int, device: torch.device, dtype: torch.dtype
) -> None:
    """Pre-compile the Hopper SM90 CuTe DSL grouped GEMM variants at load time before timed steps."""
    if device.type != "cuda" or dtype != torch.bfloat16 or not env_flag("HALO_QUACK_GROUPED_MM", True):
        return
    loaded = _load_quack()
    if loaded is None:
        return
    gemm_fn, _, _, supports_alpha = loaded
    n_rows = 4 * num_experts
    offs = torch.arange(1, num_experts + 1, device=device, dtype=torch.int32) * 4
    cu = F.pad(offs, (1, 0))
    x = torch.zeros((n_rows, hidden), device=device, dtype=dtype)
    act = torch.zeros((n_rows, width), device=device, dtype=dtype)
    dgu = torch.zeros((n_rows, 2 * width), device=device, dtype=dtype)
    w_gu = torch.zeros((num_experts, hidden, 2 * width), device=device, dtype=dtype)
    w_dn = torch.zeros((num_experts, width, hidden), device=device, dtype=dtype)

    # Warm fixed small-M 128x128 pingpong 1x2 path + varlen-K tuned=False path
    quack_grouped_mm(x, w_gu, offs, cu_seqlens=cu)
    quack_grouped_mm(act, w_dn, offs, cu_seqlens=cu)
    quack_grouped_mm(x, w_dn.transpose(-2, -1), offs, cu_seqlens=cu)
    quack_grouped_mm(dgu, w_gu.transpose(-2, -1), offs, cu_seqlens=cu)
    quack_grouped_mm(act, x, offs, transpose_a=True, cu_seqlens=cu)
    quack_grouped_mm(x, dgu, offs, transpose_a=True, cu_seqlens=cu)
    if supports_alpha:
        quack_grouped_mm(x, dgu, offs, transpose_a=True, cu_seqlens=cu, alpha=0.5)
    # Warm large-M (>16384) varlen-M tuned=False path on tiny tensor to avoid mid-run JIT
    out_gu = torch.empty((n_rows, 2 * width), device=device, dtype=dtype)
    out_dn = torch.empty((n_rows, hidden), device=device, dtype=dtype)
    out_act = torch.empty((n_rows, width), device=device, dtype=dtype)
    gemm_fn(x, w_gu, out=out_gu, cu_seqlens_m=cu, dynamic_scheduler=False, tuned=False)
    gemm_fn(act, w_dn, out=out_dn, cu_seqlens_m=cu, dynamic_scheduler=False, tuned=False)
    gemm_fn(x, w_dn.transpose(-2, -1), out=out_act, cu_seqlens_m=cu, dynamic_scheduler=False, tuned=False)
    gemm_fn(dgu, w_gu.transpose(-2, -1), out=out_dn, cu_seqlens_m=cu, dynamic_scheduler=False, tuned=False)
