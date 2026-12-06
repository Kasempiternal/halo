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
    a_k = torch.zeros((64, 16), device=dev, dtype=torch.bfloat16)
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
def _load_quack() -> tuple[Any, Any, Any | None] | None:
    """Return ``(gemm_fn, GemmConfig, fixed_cfg_invoker)`` on SM90 Hopper, else ``None``."""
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
    return gemm_fn, gemm_config_cls, invoker


def _sm90_config(gemm_config_cls: Any, *, transpose_a: bool, m_dim: int, n_dim: int, k_dim: int) -> Any:
    """Return H200-tuned Hopper SM90 GemmConfig for MoE varlen-M and varlen-K shapes."""
    if transpose_a:
        if m_dim <= 1024 and n_dim >= 2048:
            return gemm_config_cls(
                tile_m=192,
                tile_n=128,
                pingpong=True,
                cluster_m=2,
                cluster_n=1,
                swap_ab=False,
                max_swizzle_size=8,
                device_capacity=9,
            )
        if m_dim >= 2048 and n_dim <= 1536:
            return gemm_config_cls(
                tile_m=128,
                tile_n=160,
                pingpong=True,
                cluster_m=1,
                cluster_n=2,
                swap_ab=True,
                max_swizzle_size=8,
                device_capacity=9,
            )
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
    if 1024 <= k_dim <= 1536 and n_dim >= 2048:
        return gemm_config_cls(
            tile_m=128,
            tile_n=160,
            pingpong=True,
            cluster_m=1,
            cluster_n=2,
            swap_ab=False,
            max_swizzle_size=8,
            device_capacity=9,
        )
    return gemm_config_cls(
        tile_m=128,
        tile_n=192,
        pingpong=True,
        cluster_m=1,
        cluster_n=2,
        swap_ab=False,
        max_swizzle_size=8,
        device_capacity=9,
    )


def _shape_wins_on_quack(a: torch.Tensor, b: torch.Tensor, *, transpose_a: bool) -> bool:
    """Route varlen-K weight gradients and wide-N varlen-M projections where H200 CuTe WGMMA beats F.grouped_mm."""
    if a.shape[0] == 0 or b.shape[0] == 0:
        return False
    if transpose_a:
        return a.shape[1] % 8 == 0 and b.shape[1] % 8 == 0
    return b.ndim == 3 and b.shape[2] >= 2048 and a.shape[1] % 8 == 0 and b.shape[2] % 8 == 0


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
) -> torch.Tensor:
    """Bit-exact Hopper SM90 WGMMA+TMA grouped GEMM matching ``F.grouped_mm`` with automatic fallback."""
    if not can_use_quack_grouped_mm(a, b, transpose_a=transpose_a):
        return F.grouped_mm(a.transpose(-2, -1) if transpose_a else a, b, offs=offs)

    loaded = _load_quack()
    assert loaded is not None
    gemm_fn, gemm_config_cls, fixed_invoker = loaded
    cu = cu_seqlens if cu_seqlens is not None else F.pad(offs, (1, 0))
    a_op = a.transpose(-2, -1) if transpose_a else a

    if transpose_a:
        n_groups = offs.shape[0]
        m_dim = a_op.shape[0]
        n_dim = b.shape[1]
        k_dim = a_op.shape[1]
        out = torch.empty((n_groups, m_dim, n_dim), device=a.device, dtype=a.dtype)
        if fixed_invoker is not None:
            cfg = _sm90_config(gemm_config_cls, transpose_a=True, m_dim=m_dim, n_dim=n_dim, k_dim=k_dim)
            fixed_invoker(a_op, b, out, cu, True, cfg)
            return out
        return gemm_fn(a_op, b, out=out, cu_seqlens_k=cu, dynamic_scheduler=True, tuned=False)

    m_dim = a_op.shape[0]
    k_dim = a_op.shape[1]
    n_dim = b.shape[2]
    out = torch.empty((m_dim, n_dim), device=a.device, dtype=a.dtype)
    if fixed_invoker is not None:
        cfg = _sm90_config(gemm_config_cls, transpose_a=False, m_dim=m_dim, n_dim=n_dim, k_dim=k_dim)
        fixed_invoker(a_op, b, out, cu, False, cfg)
        return out
    return gemm_fn(a_op, b, out=out, cu_seqlens_m=cu, dynamic_scheduler=False, tuned=False)


def warm_quack_grouped_mm_kernels(
    num_experts: int, hidden: int, width: int, device: torch.device, dtype: torch.dtype
) -> None:
    """Pre-compile the 4 Hopper SM90 CuTe DSL grouped GEMM variants at load time before timed steps."""
    if device.type != "cuda" or dtype != torch.bfloat16 or not env_flag("HALO_QUACK_GROUPED_MM", True):
        return
    if _load_quack() is None:
        return
    n_rows = 4 * num_experts
    offs = torch.arange(1, num_experts + 1, device=device, dtype=torch.int32) * 4
    cu = F.pad(offs, (1, 0))
    x = torch.zeros((n_rows, hidden), device=device, dtype=dtype)
    act = torch.zeros((n_rows, width), device=device, dtype=dtype)
    dgu = torch.zeros((n_rows, 2 * width), device=device, dtype=dtype)
    w_gu = torch.zeros((num_experts, hidden, 2 * width), device=device, dtype=dtype)
    w_dn = torch.zeros((num_experts, width, hidden), device=device, dtype=dtype)

    quack_grouped_mm(act, w_dn, offs, cu_seqlens=cu)
    quack_grouped_mm(dgu, w_gu.transpose(-2, -1), offs, cu_seqlens=cu)
    quack_grouped_mm(act, x, offs, transpose_a=True, cu_seqlens=cu)
    quack_grouped_mm(x, dgu, offs, transpose_a=True, cu_seqlens=cu)
