"""Lazy JIT loader & dispatcher for Hopper (SM90a) unified RS-WGMMA NVFP4 (W4A16) and MXFP8 (W8A16) grouped GEMMs.

Compiles strictly into ``TORCH_EXTENSIONS_DIR`` (or ``$TMPDIR``), never modifying ``site-packages``. Prepacks
registered bank tensors in-place while preserving exact 3D ``[E, N, K/2|K]`` and ``[E, N, K/16|K/32]`` views and
providing a bijective inverse unpack for ``dequantize_linear`` fallbacks."""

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
_SM90_LAYOUT_TAG = "sm90_rs_v1"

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


def is_sm90_prepacked(bank: FrozenExpertBank) -> bool:
    return getattr(bank.data, "_halo_sm90_layout", None) == _SM90_LAYOUT_TAG


def _bank_shape_eligible(bank: FrozenExpertBank) -> bool:
    if not (bank.data.is_cuda and bank.scales.is_cuda):
        return False
    if bank.quant_format not in ("nvfp4", "mxfp8"):
        return False
    if bank.num_experts <= 0 or bank.num_experts > _MAX_EXPERTS:
        return False
    if bank.out_features % 128 != 0 or bank.in_features % 128 != 0:
        return False
    if not (bank.data.is_contiguous() and bank.scales.is_contiguous()):
        return False
    if (bank.data.data_ptr() & 15) != 0 or (bank.scales.data_ptr() & 15) != 0:
        return False
    if bank.quant_format == "nvfp4":
        gs = bank.global_scale
        if gs is None or gs.ndim != 1 or gs.dtype != torch.float32 or not gs.is_contiguous():
            return False
    return True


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


def prepack_sm90_bank(bank: FrozenExpertBank) -> bool:
    """In-place bijective repack of ``bank.data`` and ``bank.scales`` into ``sm90_rs_v1`` (exact 3D shapes kept)."""
    if is_sm90_prepacked(bank):
        return True
    if not _bank_shape_eligible(bank) or not is_hopper_device(bank.data.device):
        return False
    ext = _get_ext()
    if ext is None:
        return False
    is_nvfp4 = bank.quant_format == "nvfp4"
    w_u8 = bank.data if is_nvfp4 else bank.data.view(torch.uint8)
    s_u8 = bank.scales.view(torch.uint8) if is_nvfp4 else bank.scales
    w_pack, s_pack = ext.repack_bank(w_u8, s_u8, is_nvfp4, False)
    w_u8.copy_(w_pack)
    s_u8.copy_(s_pack)
    del w_pack, s_pack
    bank.data._halo_sm90_layout = _SM90_LAYOUT_TAG  # type: ignore[attr-defined]
    return True


def unpack_sm90_bank_slice(
    bank: FrozenExpertBank, start: int, end: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unpacked ``(data[start:end], scales[start:end])`` in original row-major release layout."""
    ext = _get_ext()
    if ext is None:
        raise RuntimeError("SM90 grouped GEMM extension unavailable to unpack a prepacked bank")
    is_nvfp4 = bank.quant_format == "nvfp4"
    w_sl = bank.data[start:end].contiguous()
    s_sl = bank.scales[start:end].contiguous()
    w_u8 = w_sl if is_nvfp4 else w_sl.view(torch.uint8)
    s_u8 = s_sl.view(torch.uint8) if is_nvfp4 else s_sl
    w_raw, s_raw = ext.repack_bank(w_u8, s_u8, is_nvfp4, True)
    return w_raw.view(bank.data.dtype), s_raw.view(bank.scales.dtype)


def supports_sm90_lowp_grouped_mm(
    mat: torch.Tensor, bank: FrozenExpertBank, offs: torch.Tensor | None
) -> bool:
    if _load_failed or os.environ.get("HALO_SM90_LOWP_GROUPED_MM", "1") == "0":
        return False
    if offs is None or not mat.is_cuda or mat.dtype != torch.bfloat16 or mat.ndim != 2:
        return False
    if not _bank_shape_eligible(bank) or not is_hopper_device(mat.device):
        return False
    if not is_sm90_prepacked(bank):
        if torch.cuda.is_current_stream_capturing():
            return False
        if not prepack_sm90_bank(bank):
            return False
    return True


def _select_tn_max(m_tot: int, num_experts: int, *, is_dgrad: bool) -> int:
    # Each launch uses 2-way pipelined native variable TN: {64,128} ST=8, {96,192} ST=6, or {128,256} ST=5.
    # DGRAD favors ST=6 (192) on medium/large skewed batches; FWD favors 256 past ~180 tokens/expert.
    m_avg = m_tot / max(1, num_experts)
    if m_avg <= 90.0:
        return 128
    if is_dgrad:
        return 192
    if m_avg <= 180.0:
        return 192
    return 256


def sm90_lowp_grouped_mm(
    mat: torch.Tensor,
    bank: FrozenExpertBank,
    *,
    offs: torch.Tensor,
    is_dgrad: bool,
    gather_idx: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Run the fused SM90 v7 RS-WGMMA grouped GEMM (materializing ``gather_idx`` via fast index_select for TMA 2D)."""
    ext = _get_ext()
    if ext is None:
        return None
    if gather_idx is not None:
        mat = mat.index_select(0, gather_idx)
    x_c = mat if (mat.is_contiguous() and (mat.data_ptr() & 15) == 0) else mat.contiguous()
    if (x_c.data_ptr() & 15) != 0:
        return None
    offs_i32 = offs if (offs.dtype == torch.int32 and offs.is_contiguous()) else offs.to(torch.int32).contiguous()
    tn_max = _select_tn_max(x_c.shape[0], bank.num_experts, is_dgrad=is_dgrad)
    if bank.quant_format == "nvfp4":
        return ext.nvfp4_grouped_mm_v7(
            x_c, None, bank.data, bank.scales.view(torch.uint8), bank.global_scale, offs_i32, is_dgrad, tn_max
        )
    return ext.mxfp8_grouped_mm_v7(x_c, None, bank.data.view(torch.uint8), bank.scales, offs_i32, is_dgrad, tn_max)


def warm_sm90_lowp_grouped_mm(device: torch.device | None = None) -> bool:
    """Trigger JIT build/load of the SM90 grouped GEMM module once at model load (outside CUDAGraph capture)."""
    if os.environ.get("HALO_SM90_LOWP_GROUPED_MM", "1") == "0" or not is_hopper_device(device):
        return False
    return _get_ext() is not None
