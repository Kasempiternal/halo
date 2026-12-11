"""Lazy JIT loader & cache for Hopper (SM90a) FA3 relative-bias attention with on-the-fly Tensor-Core Toeplitz shear.

Compiles strictly into ``TORCH_EXTENSIONS_DIR`` (or ``$TMPDIR``). Handles ``HEAD_DIM=128, D_REL=16`` bf16 compact
relative attention with frozen ``rel_proj`` (eliminating ``_rb_skew_build``, ``_drs_from_dbskew``, ``rb_view``, and
``db_view``); falls back cleanly to Triton on non-Hopper GPUs, trainable ``rel_proj``, or unsupported shapes."""

from __future__ import annotations

import hashlib
import logging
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

_CU_PATH = Path(__file__).with_name("sm90_inkling2_fa3.cu")

_load_lock = threading.Lock()
_ext: Any = None
_load_failed = False
_hopper_cache: dict[int, bool] = {}
_rp_core_cache: dict[
    int, tuple[weakref.ref[torch.Tensor], int, int, tuple[int, ...], torch.dtype, torch.device, torch.Tensor]
] = {}


def is_hopper_device(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    idx = torch.cuda.current_device() if device is None or device.index is None else device.index
    cached = _hopper_cache.get(idx)
    if cached is not None:
        return cached
    ok = torch.cuda.get_device_capability(idx) == (9, 0)
    _hopper_cache[idx] = ok
    return ok


def get_fa3_ext() -> Any:
    global _ext, _load_failed
    if _load_failed or not env_flag("HALO_SM90_INKLING2_FA3", True) or torch.are_deterministic_algorithms_enabled():
        return None
    if _ext is not None:
        return _ext
    with _load_lock:
        if _ext is not None:
            return _ext
        if _load_failed:
            return None
        try:
            src_hash = hashlib.sha256(_CU_PATH.read_bytes()).hexdigest()[:12]
            mod_name = f"halo_sm90_ink2_fa3_{src_hash}"
            ext_root = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(
                tempfile.gettempdir(), "halo_torch_ext"
            )
            build_dir = os.path.join(ext_root, mod_name)
            os.makedirs(build_dir, exist_ok=True)
            prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
            prev_append = os.environ.pop("NVCC_APPEND_FLAGS", None)
            os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
            try:
                _ext = _load_cpp_extension(
                    name=mod_name,
                    sources=[str(_CU_PATH)],
                    extra_cuda_cflags=[
                        "-O3",
                        "-gencode=arch=compute_90a,code=sm_90a",
                        "--use_fast_math",
                        "-std=c++17",
                    ],
                    extra_ldflags=["-lcuda"],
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
            logger.warning("SM90a FA3 relative-bias attention unavailable; falling back to Triton: %s", exc)
            return None
        return _ext


def get_rp_core_padded(rp: torch.Tensor) -> torch.Tensor:
    """Zero-pad ``rp [16, extent]`` by 128 left + 128 right and pack into WGMMA core-matrix order
    ``[(extent + 256) // 8, 2, 8, 8]`` bf16 (40 KiB at extent=1024). Cached via weakref for frozen ``rp``."""
    if not rp.requires_grad:
        key = id(rp)
        ptr = rp.data_ptr()
        ver = rp._version
        shape = tuple(rp.shape)
        entry = _rp_core_cache.get(key)
        if (
            entry is not None
            and entry[0]() is rp
            and entry[1] == ptr
            and entry[2] == ver
            and entry[3] == shape
            and entry[4] == rp.dtype
            and entry[5] == rp.device
        ):
            return entry[6]
    extent = rp.shape[1]
    n_pad = extent + 256
    pad_t = torch.zeros((n_pad, 16), device=rp.device, dtype=torch.bfloat16)
    pad_t[128 : 128 + extent].copy_(rp.to(torch.bfloat16).t())
    # Pack [n_pad/8, 8_row, 2_k8, 8_k] -> [n_pad/8, 2_k8, 8_row, 8_k] contiguous (16B core atoms).
    core = pad_t.view(n_pad // 8, 8, 2, 8).transpose(1, 2).contiguous()
    if not rp.requires_grad:
        if len(_rp_core_cache) > 128:
            _rp_core_cache.clear()
        _rp_core_cache[id(rp)] = (weakref.ref(rp), rp.data_ptr(), rp._version, tuple(rp.shape), rp.dtype, rp.device, core)
    return core


def supports_sm90_fa3_rel_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rs: torch.Tensor,
    rp: torch.Tensor,
    sinks: torch.Tensor,
) -> bool:
    if _load_failed or not env_flag("HALO_SM90_INKLING2_FA3", True) or torch.are_deterministic_algorithms_enabled():
        return False
    if not (q.is_cuda and q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and v.dtype == torch.bfloat16):
        return False
    if rs.dtype != torch.bfloat16 or sinks.dtype != torch.bfloat16 or rp.requires_grad:
        return False
    if q.shape[0] <= 0 or q.shape[2] <= 0 or q.shape[-1] != 128 or rs.shape[-1] != 16 or rp.shape[0] != 16:
        return False
    if q.shape[1] % k.shape[1] != 0:
        return False
    if q.shape[2] == q.shape[1] and sinks.ndim == 3:
        return False
    extent = rp.shape[1]
    if extent < 64 or extent % 64 != 0:
        return False
    if (q.data_ptr() & 15) != 0 or (k.data_ptr() & 15) != 0 or (v.data_ptr() & 15) != 0:
        return False
    if _ext is None and torch.cuda.is_current_stream_capturing():
        return False
    return is_hopper_device(q.device)
