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

from halo.env import env_flag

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
_w_fwd_cache: dict[
    tuple[int, int, bool], tuple[weakref.ref[torch.Tensor], tuple[int, ...], torch.device, torch.Tensor, torch.Tensor, int]
] = {}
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


def _get_ext(*, ignore_env: bool = False) -> Any:
    global _ext, _load_failed
    if not ignore_env and (
        not env_flag("HALO_SM90_LOWP_GROUPED_MM", True) or torch.are_deterministic_algorithms_enabled()
    ):
        return None
    if _ext is not None:
        return _ext
    if _load_failed:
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


def _evict_fwd_contig(m_tot: int) -> None:
    if not _w_fwd_cache or torch.cuda.is_current_stream_capturing():
        return
    stale = [k for k, v in _w_fwd_cache.items() if m_tot > v[5] or v[0]() is None]
    if stale:
        for k in stale:
            _w_fwd_cache.pop(k, None)
        torch.cuda.empty_cache()


def _get_fwd_contig(
    ext: Any, data: torch.Tensor, scales: torch.Tensor, tm: int, m_tot: int, *, is_nvfp4: bool, max_m_tot: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if tm not in (192, 256):
        return None
    if (data.shape[1] % tm) != 0 or m_tot > max_m_tot:
        return None
    key = (data.data_ptr(), tm, is_nvfp4)
    shape = tuple(data.shape)
    entry = _w_fwd_cache.get(key)
    if entry is not None:
        ref, c_shape, c_dev, wf, sf, _ = entry
        if ref() is data and c_shape == shape and c_dev == data.device:
            return wf, sf
    if torch.cuda.is_current_stream_capturing():
        return None
    # Replace any different tile size for this same bank before allocating the new packed layout.
    old_keys = [k for k in _w_fwd_cache if k[0] == data.data_ptr() and k != key]
    for k in old_keys:
        _w_fwd_cache.pop(k, None)
    wf, sf = (
        ext.pack_nvfp4_fwd_contig(data, scales, tm)
        if is_nvfp4
        else ext.pack_mxfp8_fwd_contig(data.view(torch.uint8), scales, tm)
    )
    _w_fwd_cache[key] = (weakref.ref(data), shape, data.device, wf, sf, max_m_tot)
    return wf, sf


def _pack_sm90_tensors_torch(
    w_raw: torch.Tensor, s_raw: torch.Tensor, quant_format: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch bit-exact reference matching ``repack_{nvfp4,mxfp8}_kernel<IS_UNPACK=false>``."""
    e_dim, n_dim = int(w_raw.shape[0]), int(w_raw.shape[1])
    nb = n_dim // 64
    if quant_format == "nvfp4":
        k_dim = int(w_raw.shape[2]) * 2
        kb = k_dim // 64
        w_v = w_raw.contiguous().view(e_dim, nb, 4, 2, 8, kb, 4, 2, 4).permute(0, 1, 5, 2, 6, 4, 8, 3, 7).to(torch.int32)
        b0 = w_v[..., 0, 0]
        b2 = w_v[..., 0, 1]
        b1 = w_v[..., 1, 0]
        b3 = w_v[..., 1, 1]

        def _pack4(n0: torch.Tensor, n2: torch.Tensor, n1: torch.Tensor, n3: torch.Tensor) -> torch.Tensor:
            return (
                (n0 & 7)
                | ((n2 & 7) << 3)
                | ((n1 & 7) << 6)
                | ((n3 & 7) << 9)
                | ((n2 >> 3) << 12)
                | ((n0 >> 3) << 13)
                | ((n3 >> 3) << 14)
                | ((n1 >> 3) << 15)
            )

        lo = _pack4(b0 & 0xF, b2 & 0xF, b1 & 0xF, b3 & 0xF)
        hi = _pack4((b0 >> 4) & 0xF, (b2 >> 4) & 0xF, (b1 >> 4) & 0xF, (b3 >> 4) & 0xF)
        packed_u32 = (lo | (hi << 16)).contiguous()
        w_pack = packed_u32.view(torch.uint8).reshape(w_raw.shape)
        s_u8 = s_raw.view(torch.uint8).contiguous()
        s_pack = (
            s_u8.view(e_dim, nb, 4, 2, 8, kb, 4)
            .permute(0, 1, 5, 2, 4, 6, 3)
            .contiguous()
            .view(s_raw.dtype)
            .reshape(s_raw.shape)
        )
        return w_pack, s_pack

    k_dim = int(w_raw.shape[2])
    kb = k_dim // 64
    w_u8 = w_raw.view(torch.uint8).contiguous()
    w_pack = (
        w_u8.view(e_dim, nb, 4, 2, 8, kb, 4, 2, 4, 2)
        .permute(0, 1, 5, 2, 6, 4, 8, 7, 3, 9)
        .contiguous()
        .view(w_raw.dtype)
        .reshape(w_raw.shape)
    )
    s_u8 = s_raw.view(torch.uint8).contiguous()
    s_pack = (
        s_u8.view(e_dim, nb, 4, 2, 8, kb, 2)
        .permute(0, 1, 5, 2, 4, 6, 3)
        .contiguous()
        .view(s_raw.dtype)
        .reshape(s_raw.shape)
    )
    return w_pack, s_pack


def _unpack_sm90_tensors_torch(
    w_pack: torch.Tensor, s_pack: torch.Tensor, quant_format: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch bit-exact inverse of ``repack_{nvfp4,mxfp8}_kernel`` (works on CPU & non-Hopper GPUs)."""
    e_dim, n_dim = int(w_pack.shape[0]), int(w_pack.shape[1])
    nb = n_dim // 64
    if quant_format == "nvfp4":
        k_dim = int(w_pack.shape[2]) * 2
        kb = k_dim // 64
        p = w_pack.contiguous().view(torch.int32).view(e_dim, nb, kb, 4, 4, 8, 4)
        lo = p & 0xFFFF
        hi = (p >> 16) & 0xFFFF

        def _unpack4(half: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            n0 = (half & 7) | (((half >> 13) & 1) << 3)
            n2 = ((half >> 3) & 7) | (((half >> 12) & 1) << 3)
            n1 = ((half >> 6) & 7) | (((half >> 15) & 1) << 3)
            n3 = ((half >> 9) & 7) | (((half >> 14) & 1) << 3)
            return n0, n2, n1, n3

        l0, l2, l1, l3 = _unpack4(lo)
        h0, h2, h1, h3 = _unpack4(hi)
        b0 = (l0 | (h0 << 4)).to(torch.uint8)
        b2 = (l2 | (h2 << 4)).to(torch.uint8)
        b1 = (l1 | (h1 << 4)).to(torch.uint8)
        b3 = (l3 | (h3 << 4)).to(torch.uint8)
        row0 = torch.stack((b0, b2), dim=-2)
        row8 = torch.stack((b1, b3), dim=-2)
        w_raw = (
            torch.stack((row0, row8), dim=5)
            .permute(0, 1, 3, 5, 6, 2, 4, 7, 8)
            .contiguous()
            .reshape(w_pack.shape)
        )
        s_u8 = s_pack.view(torch.uint8).contiguous()
        s_raw = (
            s_u8.view(e_dim, nb, kb, 4, 8, 4, 2)
            .permute(0, 1, 3, 6, 4, 2, 5)
            .contiguous()
            .view(s_pack.dtype)
            .reshape(s_pack.shape)
        )
        return w_raw, s_raw

    k_dim = int(w_pack.shape[2])
    kb = k_dim // 64
    w_u8 = w_pack.view(torch.uint8).contiguous()
    w_raw = (
        w_u8.view(e_dim, nb, kb, 4, 4, 8, 4, 2, 2, 2)
        .permute(0, 1, 3, 8, 5, 2, 4, 7, 6, 9)
        .contiguous()
        .view(w_pack.dtype)
        .reshape(w_pack.shape)
    )
    s_u8 = s_pack.view(torch.uint8).contiguous()
    s_raw = (
        s_u8.view(e_dim, nb, kb, 4, 8, 2, 2)
        .permute(0, 1, 3, 6, 4, 2, 5)
        .contiguous()
        .view(s_pack.dtype)
        .reshape(s_pack.shape)
    )
    return w_raw, s_raw


def unpack_sm90_bank_in_place(bank: FrozenExpertBank) -> None:
    """Restore a prepacked ``FrozenExpertBank`` back to original row-major release layout in place."""
    w_raw, s_raw = unpack_sm90_bank_slice(bank, 0, bank.num_experts)
    bank.data.copy_(w_raw)
    bank.scales.copy_(s_raw)
    _s_bf16_cache.pop(bank.scales.data_ptr(), None)
    w_ptr = bank.data.data_ptr()
    for k in [k for k in _w_fwd_cache if k[0] == w_ptr]:
        _w_fwd_cache.pop(k, None)
    if hasattr(bank.data, "_halo_sm90_layout"):
        delattr(bank.data, "_halo_sm90_layout")


def unpack_sm90_bank_slice(
    bank: FrozenExpertBank, start: int, end: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unpacked ``(data[start:end], scales[start:end])`` in original row-major release layout."""
    is_nvfp4 = bank.quant_format == "nvfp4"
    w_sl = bank.data[start:end].contiguous()
    s_sl = bank.scales[start:end].contiguous()
    if w_sl.is_cuda and is_hopper_device(w_sl.device):
        ext = _get_ext(ignore_env=True)
        if ext is not None:
            w_u8 = w_sl if is_nvfp4 else w_sl.view(torch.uint8)
            s_u8 = s_sl.view(torch.uint8) if is_nvfp4 else s_sl
            w_raw, s_raw = ext.repack_bank(w_u8, s_u8, is_nvfp4, True)
            return w_raw.view(bank.data.dtype), s_raw.view(bank.scales.dtype)
    return _unpack_sm90_tensors_torch(w_sl, s_sl, bank.quant_format)


def supports_sm90_lowp_grouped_mm(
    mat: torch.Tensor, bank: FrozenExpertBank, offs: torch.Tensor | None
) -> bool:
    if _load_failed or not env_flag("HALO_SM90_LOWP_GROUPED_MM", True) or torch.are_deterministic_algorithms_enabled():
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
        if is_dgrad:
            if m_avg <= 90.0:
                if can_256:
                    return 7
                return 4 if can_192 else 0
            return 2
        if m_avg <= 90.0:
            if can_256 and wfwd_ok:
                return 7
            return 4 if can_192 else 0
        if m_avg <= 170.0 and can_192:
            return 5
        return 2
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
    if m_avg <= 450.0:
        return 5 if can_192 else 2
    return 5 if (can_192 and m_out < 2304) else 2


def _gather_bf16_rows(mat: torch.Tensor, gather_idx: torch.Tensor) -> torch.Tensor:
    if (
        mat.shape[1] == 2304
        and mat.dtype == torch.bfloat16
        and mat.is_contiguous()
        and (mat.data_ptr() & 15) == 0
        and gather_idx.dtype in (torch.int64, torch.int32)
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
    m_tot = x_c.shape[0]
    _evict_fwd_contig(m_tot)
    m_avg = m_tot / max(1, bank.num_experts)
    max_wfwd = (65536 if k_in < 2304 else 49152) if is_nvfp4 else 16384
    wfwd_ok = (s_bf16 is not None or not is_nvfp4) and not is_dgrad and m_tot <= max_wfwd
    cfg = _select_cfg(
        m_tot, bank.num_experts, m_out, is_dgrad=is_dgrad, is_nvfp4=is_nvfp4, k_in=k_in, wfwd_ok=wfwd_ok
    )
    if is_nvfp4:
        if s_bf16 is not None:
            if not is_dgrad and cfg in (5, 6, 7):
                tm = 192 if cfg == 5 else 256
                wf_pair = _get_fwd_contig(ext, bank.data, s_bf16, tm, m_tot, is_nvfp4=True, max_m_tot=max_wfwd)
                if wf_pair is not None:
                    wf, sf = wf_pair
                    return ext.nvfp4_grouped_mm_v9(x_c, wf, sf, bank.global_scale, offs_i32, False, cfg, True, 1)
            l2_flag = 8 if (is_dgrad and 90.0 < m_avg <= 170.0 and cfg in (2, 5)) else 0
            return ext.nvfp4_grouped_mm_v9(x_c, bank.data, s_bf16, bank.global_scale, offs_i32, is_dgrad, cfg, True, l2_flag)
        return ext.nvfp4_grouped_mm_v9(
            x_c, bank.data, bank.scales.view(torch.uint8), bank.global_scale, offs_i32, is_dgrad, cfg, False, 0
        )
    w8 = bank.data.view(torch.uint8)
    if not is_dgrad and cfg in (5, 7) and m_tot <= max_wfwd:
        tm = 192 if cfg == 5 else 256
        wf_pair = _get_fwd_contig(ext, bank.data, bank.scales, tm, m_tot, is_nvfp4=False, max_m_tot=max_wfwd)
        if wf_pair is not None:
            wf, sf = wf_pair
            return ext.mxfp8_grouped_mm_v9_ex(x_c, wf, sf, offs_i32, False, cfg, 1)
    return ext.mxfp8_grouped_mm_v9_ex(x_c, w8, bank.scales, offs_i32, is_dgrad, cfg, 0)


def warm_sm90_lowp_grouped_mm(device: torch.device | None = None) -> bool:
    """Trigger JIT build/load of the SM90 grouped GEMM module once at model load (outside CUDAGraph capture)."""
    if (
        not env_flag("HALO_SM90_LOWP_GROUPED_MM", True)
        or torch.are_deterministic_algorithms_enabled()
        or not is_hopper_device(device)
    ):
        return False
    return _get_ext() is not None
