"""Hopper SM90 CuTe DSL (quack-kernels) WGMMA+TMA grouped GEMM dispatcher for MoE expert projections."""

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
_l2sq_varlenk_cache: dict[tuple, tuple[Any, torch.Tensor, int, int, Any, bool]] = {}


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
def _load_quack() -> tuple[Any, Any, Any | None, Any | None, bool] | None:
    """Return ``(gemm_fn, GemmConfig, fixed_grouped_invoker, fixed_dense_invoker, supports_alpha)`` on SM90 Hopper."""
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
    return gemm_fn, gemm_config_cls, grouped_inv, dense_inv, supports_alpha


def _sm90_cfg(
    gemm_config_cls: Any,
    tile_m: int,
    tile_n: int,
    *,
    pingpong: bool = True,
    cluster_m: int = 1,
    cluster_n: int = 2,
    swap_ab: bool = False,
) -> Any:
    return gemm_config_cls(
        tile_m=tile_m,
        tile_n=tile_n,
        pingpong=pingpong,
        cluster_m=cluster_m,
        cluster_n=cluster_n,
        swap_ab=swap_ab,
        max_swizzle_size=8,
        device_capacity=9,
    )


def _select_sm90_grouped_config(
    gemm_config_cls: Any,
    *,
    transpose_a: bool,
    m_dim: int,
    n_dim: int,
    k_dim: int,
) -> Any | None:
    """H200-measured SM90 GemmConfig selector per projection and token bucket, or ``None`` for quack default."""
    if not env_flag("HALO_QUACK_FIXED_SMALL_M", True):
        return None
    if transpose_a:
        if k_dim >= 16384 and m_dim <= 1024 and n_dim >= 2048:
            return _sm90_cfg(gemm_config_cls, 128, 192, pingpong=True, cluster_m=1, cluster_n=2, swap_ab=True)
        if k_dim > 32768 and m_dim >= 2048 and n_dim >= 1024:
            return _sm90_cfg(gemm_config_cls, 128, 160, pingpong=True, cluster_m=2, cluster_n=1, swap_ab=False)
        return None
    if m_dim <= 12288:
        return _sm90_cfg(gemm_config_cls, 128, 128, pingpong=True, cluster_m=1, cluster_n=2, swap_ab=False)
    if m_dim > 40960 and n_dim == 1408 and k_dim == 2816:
        return _sm90_cfg(gemm_config_cls, 128, 128, pingpong=True, cluster_m=1, cluster_n=1, swap_ab=False)
    if 24576 < m_dim <= 40960 and n_dim == 1408 and k_dim == 2816:
        return _sm90_cfg(gemm_config_cls, 128, 128, pingpong=True, cluster_m=2, cluster_n=1, swap_ab=False)
    return None


def _select_sm90_dense_config(gemm_config_cls: Any, m_dim: int, n_dim: int, k_dim: int) -> Any | None:
    """Zero-memset Hopper SM90 GemmConfig for DualPipe dense MLP projections (``M >= 4096``)."""
    if n_dim == 2112 and k_dim == 2816:
        if m_dim >= 5120:
            return _sm90_cfg(gemm_config_cls, 128, 208, pingpong=True, cluster_m=1, cluster_n=2, swap_ab=True)
        return _sm90_cfg(gemm_config_cls, 192, 128, pingpong=True, cluster_m=1, cluster_n=2, swap_ab=True)
    if n_dim == 2816 and k_dim == 2112:
        if m_dim >= 5120:
            return _sm90_cfg(gemm_config_cls, 128, 128, pingpong=True, cluster_m=2, cluster_n=1, swap_ab=False)
        return _sm90_cfg(gemm_config_cls, 256, 192, pingpong=False, cluster_m=1, cluster_n=2, swap_ab=True)
    return None


def quack_dense_linear_zero_memset(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Zero-memset SM90 CuTe DSL ``x @ weight.T`` for ``M >= 4096`` so cuBLAS workspace memsets never block EP2 P2P."""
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
    if m_dim < 4096 or k_dim % 8 != 0 or n_dim % 8 != 0:
        return F.linear(x, weight)
    loaded = _load_quack()
    if loaded is None:
        return F.linear(x, weight)
    gemm_fn, gemm_config_cls, _, dense_inv, _ = loaded
    x_c = x2d if x2d.is_contiguous() else x2d.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    w_t = w_c.t()
    out2d = torch.empty((m_dim, n_dim), device=x.device, dtype=x.dtype)
    cfg = _select_sm90_dense_config(gemm_config_cls, m_dim, n_dim, k_dim)
    if cfg is not None and dense_inv is not None:
        dense_inv(x_c, w_t, out2d, cfg)
    else:
        gemm_fn(x_c, w_t, out=out2d, tuned=False)
    return out2d if x.ndim == 2 else out2d.view(*x.shape[:-1], n_dim)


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
    gemm_fn, gemm_config_cls, fixed_invoker, _, supports_alpha = loaded
    cu = cu_seqlens if cu_seqlens is not None else F.pad(offs, (1, 0))
    a_op = a.transpose(-2, -1) if transpose_a else a

    if transpose_a:
        n_groups = offs.shape[0]
        m_dim = a_op.shape[0]
        k_dim = a_op.shape[1]
        n_dim = b.shape[1]
        out = torch.empty((n_groups, m_dim, n_dim), device=a.device, dtype=a.dtype)
        cfg = _select_sm90_grouped_config(gemm_config_cls, transpose_a=True, m_dim=m_dim, n_dim=n_dim, k_dim=k_dim)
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
    cfg = _select_sm90_grouped_config(gemm_config_cls, transpose_a=False, m_dim=m_dim, n_dim=n_dim, k_dim=k_dim)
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


def _select_sm90_l2sq_varlenk_tile(m_dim: int, n_dim: int, k_dim: int) -> tuple[int, int, int, int, bool]:
    if m_dim >= 2048 and n_dim >= 1024 and k_dim <= 12288:
        return 256, 192, 1, 2, False
    if (m_dim <= 1024 and n_dim >= 2048) or (m_dim >= 2048 and n_dim >= 1024):
        return 128, 192, 2, 1, True
    return 128, 128, 1, 2, True


def quack_grouped_mm_with_l2_sq(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    alpha: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Hopper SM90 varlen-K grouped GEMM ``a.T @ b`` computing exact fp32 squared L2 norm in registers (0 extra reads)."""
    if not (
        can_use_quack_grouped_mm(a, b, transpose_a=True)
        and env_flag("HALO_TRITON_GRAD_NORM", True)
        and a.shape[0] > 0
        and b.shape[0] > 0
    ):
        return quack_grouped_mm(a, b, offs, transpose_a=True, cu_seqlens=cu_seqlens, alpha=alpha), None

    mods = _load_quack_l2sq_modules()
    if mods is None:
        return quack_grouped_mm(a, b, offs, transpose_a=True, cu_seqlens=cu_seqlens, alpha=alpha), None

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
    tile_m, tile_n, cluster_m, cluster_n, pingpong = _select_sm90_l2sq_varlenk_tile(m_dim, n_dim, k_dim)
    n_tiles_n = math.ceil(n_dim / tile_n)
    dev_idx = a_c.device.index or 0
    key = (m_dim, n_dim, tile_m, tile_n, cluster_m, cluster_n, pingpong, use_alpha, dev_idx)

    entry = _l2sq_varlenk_cache.get(key)
    out = torch.empty((n_groups, m_dim, n_dim), device=a_c.device, dtype=a_c.dtype)
    partials = torch.empty((n_groups, m_dim, n_tiles_n), device=a_c.device, dtype=torch.float32)

    if entry is None:
        try:
            gemm_cls = cls_a if use_alpha else cls_no_a
            op = (mod_a if use_alpha else mod_no_a).sinks["mColVecReduce"]
            sem = torch.zeros((1,), device=a_c.device, dtype=torch.int32)
            a_dtype, b_dtype, d_dtype, c_dtype = qgemm.get_dtypes(a_mk, b_nk, out, None)
            a_major, b_major, d_major, c_major = qgemm.get_majors(a_mk, b_nk, out, None)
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
            entry = (compiled, sem, max_active_clusters, n_tiles_n, gemm_cls, use_alpha)
            _l2sq_varlenk_cache[key] = entry
        except Exception as exc:
            logger.warning("quack SM90 varlen-K L2-sq compile failed (%s); falling back to plain quack_grouped_mm", exc)
            return quack_grouped_mm(a, b, offs, transpose_a=True, cu_seqlens=cu_seqlens, alpha=alpha), None

    compiled, sem, max_active_clusters, _, gemm_cls, use_alpha = entry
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
    sched = qgemm.make_scheduler_args(max_active_clusters, 8, sem)
    vlen = qgemm.make_varlen_args(None, cu, None)
    compiled(a_mk, b_nk, out, None, epi, sched, vlen, None, None)
    cuda_ext = get_gemma4_cuda_ext()
    if cuda_ext is not None and partials.is_contiguous():
        scratch = torch.empty((132,), device=a_c.device, dtype=torch.float32)
        out_sq = torch.empty((), device=a_c.device, dtype=torch.float32)
        cuda_ext.fast_sum_f32_zero_memset(partials, scratch, out_sq)
        return out, out_sq
    return out, partials.sum()


def warm_quack_grouped_mm_kernels(
    num_experts: int, hidden: int, width: int, device: torch.device, dtype: torch.dtype
) -> None:
    """Pre-compile the Hopper SM90 CuTe DSL grouped and zero-memset dense GEMM variants at load time."""
    if device.type != "cuda" or dtype != torch.bfloat16 or not env_flag("HALO_QUACK_GROUPED_MM", True):
        return
    loaded = _load_quack()
    if loaded is None:
        return
    gemm_fn, gemm_config_cls, fixed_inv, dense_inv, supports_alpha = loaded
    n_rows = 4 * num_experts
    offs = torch.arange(1, num_experts + 1, device=device, dtype=torch.int32) * 4
    cu = F.pad(offs, (1, 0))
    x = torch.zeros((n_rows, hidden), device=device, dtype=dtype)
    act = torch.zeros((n_rows, width), device=device, dtype=dtype)
    dgu = torch.zeros((n_rows, 2 * width), device=device, dtype=dtype)
    w_gu = torch.zeros((num_experts, hidden, 2 * width), device=device, dtype=dtype)
    w_dn = torch.zeros((num_experts, width, hidden), device=device, dtype=dtype)

    quack_grouped_mm(x, w_gu, offs, cu_seqlens=cu)
    quack_grouped_mm(act, w_dn, offs, cu_seqlens=cu)
    quack_grouped_mm(x, w_dn.transpose(-2, -1), offs, cu_seqlens=cu)
    quack_grouped_mm(dgu, w_gu.transpose(-2, -1), offs, cu_seqlens=cu)
    quack_grouped_mm(act, x, offs, transpose_a=True, cu_seqlens=cu)
    quack_grouped_mm(x, dgu, offs, transpose_a=True, cu_seqlens=cu)
    if supports_alpha:
        quack_grouped_mm(x, dgu, offs, transpose_a=True, cu_seqlens=cu, alpha=0.5)

    out_gu = torch.empty((n_rows, 2 * width), device=device, dtype=dtype)
    out_dn = torch.empty((n_rows, hidden), device=device, dtype=dtype)
    out_act = torch.empty((n_rows, width), device=device, dtype=dtype)
    out_dw_dn = torch.empty((num_experts, width, hidden), device=device, dtype=dtype)
    out_dw_gu = torch.empty((num_experts, hidden, 2 * width), device=device, dtype=dtype)
    gemm_fn(x, w_gu, out=out_gu, cu_seqlens_m=cu, dynamic_scheduler=False, tuned=False)
    gemm_fn(act, w_dn, out=out_dn, cu_seqlens_m=cu, dynamic_scheduler=False, tuned=False)
    gemm_fn(x, w_dn.transpose(-2, -1), out=out_act, cu_seqlens_m=cu, dynamic_scheduler=False, tuned=False)
    gemm_fn(dgu, w_gu.transpose(-2, -1), out=out_dn, cu_seqlens_m=cu, dynamic_scheduler=False, tuned=False)

    if fixed_inv is not None:
        for m_bucket in (8192, 32768, 49152):
            cfg_gu = _select_sm90_grouped_config(
                gemm_config_cls, transpose_a=False, m_dim=m_bucket, n_dim=2 * width, k_dim=hidden
            )
            if cfg_gu is not None:
                fixed_inv(x, w_gu, out_gu, cu, False, cfg_gu, 1.0)
        cfg_dw_dn = _select_sm90_grouped_config(
            gemm_config_cls, transpose_a=True, m_dim=width, n_dim=hidden, k_dim=49152
        )
        if cfg_dw_dn is not None:
            fixed_inv(act.transpose(-2, -1), x, out_dw_dn, cu, True, cfg_dw_dn, 1.0)
        cfg_dw_gu = _select_sm90_grouped_config(
            gemm_config_cls, transpose_a=True, m_dim=hidden, n_dim=2 * width, k_dim=49152
        )
        if cfg_dw_gu is not None:
            fixed_inv(x.transpose(-2, -1), dgu, out_dw_gu, cu, True, cfg_dw_gu, 1.0)
            if supports_alpha:
                fixed_inv(x.transpose(-2, -1), dgu, out_dw_gu, cu, True, cfg_dw_gu, 0.5)

    if dense_inv is not None and hidden == 2816:
        mlp_w = 2112
        xd = torch.zeros((16, hidden), device=device, dtype=dtype)
        ad = torch.zeros((16, mlp_w), device=device, dtype=dtype)
        w_up_t = torch.zeros((mlp_w, hidden), device=device, dtype=dtype).t()
        w_dn_t = torch.zeros((hidden, mlp_w), device=device, dtype=dtype).t()
        od_up = torch.empty((16, mlp_w), device=device, dtype=dtype)
        od_dn = torch.empty((16, hidden), device=device, dtype=dtype)
        for m_bucket in (4096, 6144):
            c_up = _select_sm90_dense_config(gemm_config_cls, m_bucket, mlp_w, hidden)
            if c_up is not None:
                dense_inv(xd, w_up_t, od_up, c_up)
            c_dn = _select_sm90_dense_config(gemm_config_cls, m_bucket, hidden, mlp_w)
            if c_dn is not None:
                dense_inv(ad, w_dn_t, od_dn, c_dn)

    if env_flag("HALO_TRITON_GRAD_NORM", True):
        quack_grouped_mm_with_l2_sq(act, x, offs, cu_seqlens=cu, alpha=1.0)
        quack_grouped_mm_with_l2_sq(x, dgu, offs, cu_seqlens=cu, alpha=1.0)
        quack_grouped_mm_with_l2_sq(x, dgu, offs, cu_seqlens=cu, alpha=0.5)
        n_rows_hi = 16384
        offs_hi = torch.arange(1, num_experts + 1, device=device, dtype=torch.int32) * (n_rows_hi // num_experts)
        cu_hi = F.pad(offs_hi, (1, 0))
        x_hi = torch.zeros((n_rows_hi, hidden), device=device, dtype=dtype)
        dgu_hi = torch.zeros((n_rows_hi, 2 * width), device=device, dtype=dtype)
        quack_grouped_mm_with_l2_sq(x_hi, dgu_hi, offs_hi, cu_seqlens=cu_hi, alpha=1.0)
        quack_grouped_mm_with_l2_sq(x_hi, dgu_hi, offs_hi, cu_seqlens=cu_hi, alpha=0.5)
