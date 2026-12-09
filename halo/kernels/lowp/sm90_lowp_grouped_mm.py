"""Lazy JIT loader & dispatcher for Hopper (SM90a) fused NVFP4 (W4A16) and MXFP8 (W8A16) grouped GEMMs.

Compiles strictly into ``TORCH_EXTENSIONS_DIR`` (or ``$TMPDIR``), never modifying ``site-packages``. Falls back
cleanly to ``dequantize_linear() + F.grouped_mm`` on non-Hopper GPUs, CPU, or if compilation is unavailable."""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch.utils.cpp_extension import load as _load_cpp_extension

if TYPE_CHECKING:
    from halo.kernels.lowp.frozen_bank import FrozenExpertBank

logger = logging.getLogger(__name__)

_CU_PATH = Path(__file__).with_name("sm90_lowp_grouped_mm.cu")
_MAX_EXPERTS = 256
_load_lock = threading.Lock()
_ext: Any = None
_load_failed = False


_hopper_cache: dict[int, bool] = {}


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


def _get_ext() -> Any:
    global _ext, _load_failed
    if _ext is not None:
        return _ext
    if _load_failed or os.environ.get("HALO_SM90_LOWP_GROUPED_MM", "1") == "0":
        return None
    with _load_lock:
        if _ext is not None:
            return _ext
        if _load_failed:
            return None
        try:
            src_hash = hashlib.sha256(_CU_PATH.read_bytes()).hexdigest()[:12]
            mod_name = f"halo_sm90_lowp_gmm_{src_hash}"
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
            logger.warning("SM90 fused NVFP4/MXFP8 grouped GEMM unavailable; falling back to dequant: %s", exc)
            return None
        return _ext


def supports_sm90_lowp_grouped_mm(
    mat: torch.Tensor, bank: FrozenExpertBank, offs: torch.Tensor | None
) -> bool:
    if _load_failed or os.environ.get("HALO_SM90_LOWP_GROUPED_MM", "1") == "0":
        return False
    if offs is None or not (mat.is_cuda and bank.data.is_cuda and bank.scales.is_cuda):
        return False
    if mat.dtype != torch.bfloat16 or mat.ndim != 2:
        return False
    if bank.quant_format not in ("nvfp4", "mxfp8"):
        return False
    if bank.num_experts <= 0 or bank.num_experts > _MAX_EXPERTS:
        return False
    if bank.out_features % 128 != 0 or bank.in_features % 128 != 0:
        return False
    if not (bank.data.is_contiguous() and bank.scales.is_contiguous()):
        return False
    if (bank.data.data_ptr() & 15) != 0:
        return False
    if bank.quant_format == "nvfp4":
        gs = bank.global_scale
        if gs is None or gs.ndim != 1 or gs.dtype != torch.float32 or not gs.is_contiguous():
            return False
    return is_hopper_device(mat.device)


def _select_cfg_id(
    m_tot: int, num_experts: int, out_dim: int, *, is_nvfp4: bool, is_dgrad: bool
) -> int:
    # Configs: 0=64x64x2cta, 1=128x64, 2=128x128, 3=128x192, 4=128x256.
    # Tuned for real skewed MoE routing (std ~ 0.45 * m_avg) so hot experts avoid spilling into an extra tile:
    #   m_avg=64  -> 128x128 (1.22x FWD / 1.09x DGRAD vs bf16, beats 128x64 by 16-18%)
    #   m_avg=128 -> 128x192 (1.19x FWD / 1.16x DGRAD vs bf16, beats 128x128 by 9-12%)
    #   m_avg=256 -> 128x256 FWD, 128x192 DGRAD
    #   m_avg>=384 -> 128x256 (avoids 3-tile split on 385..512-token experts)
    del out_dim, is_nvfp4
    m_avg = m_tot / max(1, num_experts)
    if m_avg <= 85.0:
        return 2
    if m_avg <= 170.0:
        return 3
    if m_avg <= 300.0:
        return 3 if is_dgrad else 4
    return 4


def sm90_lowp_grouped_mm(
    mat: torch.Tensor,
    bank: FrozenExpertBank,
    *,
    offs: torch.Tensor,
    is_dgrad: bool,
) -> torch.Tensor | None:
    """Run the fused SM90 TMA+WGMMA grouped GEMM, or return ``None`` if unavailable (caller falls back)."""
    ext = _get_ext()
    if ext is None:
        return None
    x_c = mat if (mat.is_contiguous() and (mat.data_ptr() & 15) == 0) else mat.contiguous()
    if (x_c.data_ptr() & 15) != 0:
        return None
    offs_i32 = offs if (offs.dtype == torch.int32 and offs.is_contiguous()) else offs.to(torch.int32).contiguous()
    is_nvfp4 = bank.quant_format == "nvfp4"
    out_dim = bank.in_features if is_dgrad else bank.out_features
    cfg_id = _select_cfg_id(x_c.shape[0], bank.num_experts, out_dim, is_nvfp4=is_nvfp4, is_dgrad=is_dgrad)
    if is_nvfp4:
        return ext.nvfp4_grouped_mm(
            x_c, bank.data, bank.scales.view(torch.uint8), bank.global_scale, offs_i32, is_dgrad, cfg_id
        )
    return ext.mxfp8_grouped_mm(x_c, bank.data.view(torch.uint8), bank.scales, offs_i32, is_dgrad, cfg_id)


def warm_sm90_lowp_grouped_mm(device: torch.device | None = None) -> bool:
    """Trigger JIT build/load of the SM90 grouped GEMM module once at model load (outside CUDAGraph capture)."""
    if os.environ.get("HALO_SM90_LOWP_GROUPED_MM", "1") == "0" or not is_hopper_device(device):
        return False
    return _get_ext() is not None
