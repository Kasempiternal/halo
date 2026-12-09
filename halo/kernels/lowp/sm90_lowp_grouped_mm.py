"""Lazy JIT loader & dispatcher for Hopper (SM90a) v8 unified RS-WGMMA NVFP4 (W4A16) and MXFP8 (W8A16) grouped GEMMs.

Compiles strictly into ``TORCH_EXTENSIONS_DIR`` (or ``$TMPDIR``), never modifying ``site-packages``. Prepacks
registered bank tensors in-place while preserving exact 3D ``[E, N, K/2|K]`` and ``[E, N, K/16|K/32]`` views and
providing a bijective inverse unpack for ``dequantize_linear`` fallbacks."""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import threading
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch.utils.cpp_extension import load as _load_cpp_extension

if TYPE_CHECKING:
    from halo.kernels.lowp.frozen_bank import FrozenExpertBank

logger = logging.getLogger(__name__)

_CU_PATH = Path(__file__).with_name("sm90_lowp_grouped_mm.cu")
_MAX_EXPERTS = 256
_SM90_LAYOUT_TAG = "sm90_rs_v2"
_SBF16_MAX_M_TOT = 65536  # Keep ~9+ GiB headroom for 8k; disable side cache automatically at 16k/32k.

_load_lock = threading.Lock()
_ext: Any = None
_load_failed = False
_hopper_cache: dict[int, bool] = {}
_s_bf16_cache: dict[int, tuple[weakref.ref[torch.Tensor], tuple[int, ...], torch.device, torch.Tensor]] = {}
_w_fwd_cache: dict[tuple[int, int, bool], tuple[weakref.ref[torch.Tensor], tuple[int, ...], torch.device, torch.Tensor, torch.Tensor]] = {}
_WFWD_MAX_M_TOT = 49152  # Side-cache TM=256 contiguous gate/up FWD weights (set cap by env or caller).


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
    """In-place bijective repack of ``bank.data`` and ``bank.scales`` into ``sm90_rs_v2`` (exact 3D shapes kept)."""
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
    _s_bf16_cache.pop(bank.scales.data_ptr(), None)
    w_ptr = bank.data.data_ptr()
    for k in [k for k in _w_fwd_cache if k[0] == w_ptr]:
        _w_fwd_cache.pop(k, None)
    bank.data._halo_sm90_layout = _SM90_LAYOUT_TAG  # type: ignore[attr-defined]
    return True


def _get_nvfp4_scales_bf16(ext: Any, scales: torch.Tensor, m_tot: int) -> torch.Tensor | None:
    if os.environ.get("HALO_SM90_LOWP_SBF16", "1") == "0":
        return None
    if m_tot > _SBF16_MAX_M_TOT:
        if _s_bf16_cache and not torch.cuda.is_current_stream_capturing():
            _s_bf16_cache.clear()
        return None
    ptr = scales.data_ptr()
    shape = tuple(scales.shape)
    entry = _s_bf16_cache.get(ptr)
    if entry is not None:
        ref, c_shape, c_dev, s_bf16 = entry
        if ref() is scales and c_shape == shape and c_dev == scales.device:
            return s_bf16
    if torch.cuda.is_current_stream_capturing():
        return None
    s_bf16 = ext.expand_nvfp4_scales_bf16(scales.view(torch.uint8))
    _s_bf16_cache[ptr] = (weakref.ref(scales), shape, scales.device, s_bf16)
    return s_bf16


def _get_nvfp4_fwd_contig(
    ext: Any, data: torch.Tensor, s_bf16: torch.Tensor, tm: int, m_tot: int, *, glu_paired: bool = False
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if os.environ.get("HALO_SM90_LOWP_WFWD", "1") == "0" or tm != 256:
        return None
    limit = _WFWD_MAX_M_TOT if glu_paired else 16384
    if (data.shape[1] % tm) != 0 or m_tot > limit:
        if _w_fwd_cache and not torch.cuda.is_current_stream_capturing():
            _w_fwd_cache.clear()
        return None
    key = (data.data_ptr(), tm, glu_paired)
    shape = tuple(data.shape)
    entry = _w_fwd_cache.get(key)
    if entry is not None:
        ref, c_shape, c_dev, wf, sf = entry
        if ref() is data and c_shape == shape and c_dev == data.device:
            return wf, sf
    if torch.cuda.is_current_stream_capturing():
        return None
    wf, sf = ext.pack_nvfp4_fwd_contig_glu(data, s_bf16, tm) if glu_paired else ext.pack_nvfp4_fwd_contig(data, s_bf16, tm)
    _w_fwd_cache[key] = (weakref.ref(data), shape, data.device, wf, sf)
    return wf, sf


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


def _select_cfg(
    m_tot: int,
    num_experts: int,
    m_out: int,
    *,
    is_dgrad: bool,
    is_nvfp4: bool,
    k_in: int = 2304,
    wfwd_ok: bool = False,
) -> int:
    # Empirically optimal tile selection from H100 SXM5 skewed v9b grouped-GEMM sweep:
    # 0:(128,128), 2:(128,256), 3:(192,96), 4:(192,128), 5:(192,192), 6:(256,96), 7:(256,128)
    m_avg = m_tot / max(1, num_experts)
    can_192 = (m_out % 192) == 0
    can_256 = (m_out % 256) == 0
    if not is_nvfp4:
        return (4 if can_192 else 0) if m_avg <= 120.0 else 2
    if is_dgrad:
        if m_avg <= 90.0:
            if can_256:
                return 7
            return 4 if can_192 else 0
        if m_avg <= 170.0 and m_out >= 2304 and can_192:
            return 5
        return 2
    if m_avg <= 90.0:
        if can_256 and wfwd_ok:
            return 7
        return 4 if can_192 else 0
    if m_avg <= 170.0:
        if can_256 and wfwd_ok and k_in >= 2304:
            return 7
        return 5 if can_192 else 2
    if m_avg <= 220.0:
        return 5 if can_192 else 2
    if k_in < 2304:
        return 2
    return 5 if can_192 else 2


def _gather_bf16_rows(mat: torch.Tensor, gather_idx: torch.Tensor) -> torch.Tensor:
    if (
        mat.shape[1] == 2304
        and mat.dtype == torch.bfloat16
        and mat.is_contiguous()
        and (mat.data_ptr() & 15) == 0
        and gather_idx.dtype in (torch.int64, torch.int32)
        and os.environ.get("HALO_CUDA_GATHER_CS", "1") != "0"
    ):
        from halo.kernels.sm90_inkling2_fused import get_fused_ext  # noqa: PLC0415

        fext = get_fused_ext()
        if fext is not None:
            return fext.gather_2304_bf16_cs(mat, gather_idx.contiguous())
    return mat.index_select(0, gather_idx)


def sm90_lowp_grouped_mm(
    mat: torch.Tensor,
    bank: FrozenExpertBank,
    *,
    offs: torch.Tensor,
    is_dgrad: bool,
    gather_idx: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Run the fused SM90 v9 RS-WGMMA grouped GEMM."""
    ext = _get_ext()
    if ext is None:
        return None
    if gather_idx is not None:
        mat = _gather_bf16_rows(mat, gather_idx)
    x_c = mat if (mat.is_contiguous() and (mat.data_ptr() & 15) == 0) else mat.contiguous()
    if (x_c.data_ptr() & 15) != 0:
        return None
    offs_i32 = offs if (offs.dtype == torch.int32 and offs.is_contiguous()) else offs.to(torch.int32).contiguous()
    m_out = bank.in_features if is_dgrad else bank.out_features
    k_in = bank.out_features if is_dgrad else bank.in_features
    is_nvfp4 = bank.quant_format == "nvfp4"
    s_bf16 = _get_nvfp4_scales_bf16(ext, bank.scales, x_c.shape[0]) if is_nvfp4 else None
    wfwd_ok = (
        s_bf16 is not None
        and not is_dgrad
        and x_c.shape[0] <= _WFWD_MAX_M_TOT
        and os.environ.get("HALO_SM90_LOWP_WFWD", "1") != "0"
    )
    cfg = _select_cfg(
        x_c.shape[0], bank.num_experts, m_out, is_dgrad=is_dgrad, is_nvfp4=is_nvfp4, k_in=k_in, wfwd_ok=wfwd_ok
    )
    if is_nvfp4:
        if s_bf16 is not None:
            if not is_dgrad and cfg >= 6:
                wf_pair = _get_nvfp4_fwd_contig(ext, bank.data, s_bf16, 256, x_c.shape[0])
                if wf_pair is not None:
                    wf, sf = wf_pair
                    return ext.nvfp4_grouped_mm_v9(x_c, wf, sf, bank.global_scale, offs_i32, False, cfg, True, 1)
            m_avg = x_c.shape[0] / max(1, bank.num_experts)
            l2_flag = 8 if (is_dgrad and 90.0 < m_avg <= 170.0 and cfg in (2, 5)) else 0
            return ext.nvfp4_grouped_mm_v9(x_c, bank.data, s_bf16, bank.global_scale, offs_i32, is_dgrad, cfg, True, l2_flag)
        return ext.nvfp4_grouped_mm_v9(
            x_c, bank.data, bank.scales.view(torch.uint8), bank.global_scale, offs_i32, is_dgrad, cfg, False, 0
        )
    return ext.mxfp8_grouped_mm_v9(x_c, bank.data.view(torch.uint8), bank.scales, offs_i32, is_dgrad, cfg)


def sm90_lowp_grouped_mm_glu_fwd(
    mat: torch.Tensor,
    bank: FrozenExpertBank,
    *,
    offs: torch.Tensor,
    gc: float,
    uc: float,
    gather_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused gate_up forward + softcapped SiLU GLU epilogue (returns ``(gate_up, act)``)."""
    if os.environ.get("HALO_SM90_FUSE_GLU_FWD", "0") != "1":
        return None
    ext = _get_ext()
    if ext is None or (bank.out_features % 256) != 0:
        return None
    if not supports_sm90_lowp_grouped_mm(mat, bank, offs):
        return None
    if gather_idx is not None:
        mat = _gather_bf16_rows(mat, gather_idx)
    x_c = mat if (mat.is_contiguous() and (mat.data_ptr() & 15) == 0) else mat.contiguous()
    if (x_c.data_ptr() & 15) != 0:
        return None
    offs_i32 = offs if (offs.dtype == torch.int32 and offs.is_contiguous()) else offs.to(torch.int32).contiguous()
    m_avg = x_c.shape[0] / max(1, bank.num_experts)
    if bank.quant_format == "nvfp4":
        s_bf16 = _get_nvfp4_scales_bf16(ext, bank.scales, x_c.shape[0])
        if s_bf16 is None:
            return None
        if m_avg <= 170.0 or m_avg >= 320.0:
            wf_pair = _get_nvfp4_fwd_contig(ext, bank.data, s_bf16, 256, x_c.shape[0], glu_paired=True)
            if wf_pair is not None:
                wf, sf = wf_pair
                return ext.nvfp4_grouped_mm_glu_fwd(x_c, wf, sf, bank.global_scale, offs_i32, 7, True, gc, uc)
        cfg = 0 if m_avg <= 90.0 else 2
        return ext.nvfp4_grouped_mm_glu_fwd(x_c, bank.data, s_bf16, bank.global_scale, offs_i32, cfg, False, gc, uc)
    cfg = 0 if m_avg <= 90.0 else 2
    return ext.mxfp8_grouped_mm_glu_fwd(x_c, bank.data.view(torch.uint8), bank.scales, offs_i32, cfg, gc, uc)


def sm90_lowp_grouped_mm_glu_bwd_adjoint(
    grad_out: torch.Tensor,
    bank: FrozenExpertBank,
    *,
    offs: torch.Tensor,
    gate_up: torch.Tensor,
    weights: torch.Tensor,
    write_dgu: bool,
    write_dw: bool,
    gc: float,
    uc: float,
    gather_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None] | None:
    """Fused down_proj dgrad + softcapped SiLU GLU adjoint backward (eliminates ``u_grad`` round-trip)."""
    if os.environ.get("HALO_SM90_FUSE_GLU_BWD", "0") != "1":
        return None
    ext = _get_ext()
    if ext is None or (bank.in_features % 64) != 0:
        return None
    if gate_up.dtype != torch.bfloat16 or weights.dtype != torch.bfloat16:
        return None
    if not (gate_up.is_contiguous() and (gate_up.data_ptr() & 15) == 0 and (bank.in_features & 7) == 0):
        return None
    if not supports_sm90_lowp_grouped_mm(grad_out, bank, offs):
        return None
    if gather_idx is not None:
        grad_out = _gather_bf16_rows(grad_out, gather_idx)
    x_c = grad_out if (grad_out.is_contiguous() and (grad_out.data_ptr() & 15) == 0) else grad_out.contiguous()
    if (x_c.data_ptr() & 15) != 0:
        return None
    offs_i32 = offs if (offs.dtype == torch.int32 and offs.is_contiguous()) else offs.to(torch.int32).contiguous()
    w_c = weights if weights.is_contiguous() else weights.contiguous()
    m_avg = x_c.shape[0] / max(1, bank.num_experts)
    can_192 = (bank.in_features % 192) == 0
    can_256 = (bank.in_features % 256) == 0
    if bank.quant_format == "nvfp4":
        s_bf16 = _get_nvfp4_scales_bf16(ext, bank.scales, x_c.shape[0])
        if s_bf16 is None:
            return None
        if m_avg <= 170.0 and can_256:
            cfg = 7
        elif m_avg <= 90.0:
            cfg = 4 if can_192 else 0
        else:
            cfg = 2
        return ext.nvfp4_grouped_mm_glu_bwd(
            x_c, bank.data, s_bf16, bank.global_scale, offs_i32, gate_up, w_c, cfg, write_dgu, write_dw, gc, uc
        )
    cfg = (4 if can_192 else 0) if m_avg <= 90.0 else 2
    return ext.mxfp8_grouped_mm_glu_bwd(
        x_c, bank.data.view(torch.uint8), bank.scales, offs_i32, gate_up, w_c, cfg, write_dgu, write_dw, gc, uc
    )


def warm_sm90_lowp_grouped_mm(device: torch.device | None = None) -> bool:
    """Trigger JIT build/load of the SM90 grouped GEMM module once at model load (outside CUDAGraph capture)."""
    if os.environ.get("HALO_SM90_LOWP_GROUPED_MM", "1") == "0" or not is_hopper_device(device):
        return False
    return _get_ext() is not None
