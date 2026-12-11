"""CPU structural, offset-equivalence, bijection, and guard tests for SM90 lowp grouped GEMM C7512 fix."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
import torch

from halo.kernels.lowp import sm90_lowp_grouped_mm as sm90
from tests.common.inkling2 import pack_sm90_tensors_torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CU_PATH = _REPO_ROOT / "halo" / "kernels" / "lowp" / "sm90_lowp_grouped_mm.cu"
_PY_PATH = _REPO_ROOT / "halo" / "kernels" / "lowp" / "sm90_lowp_grouped_mm.py"


def test_ctapool_register_budgets_respect_hopper_limits() -> None:
    src = _CU_PATH.read_text(encoding="utf-8")
    p_m = re.search(
        r"constexpr int P_REGS = \(N_CWG == 2\) \? (\d+) : \(\(N_CWG == 3\) \? (\d+) : (\d+)\);",
        src,
    )
    c_m = re.search(
        r"constexpr int C_REGS = \(N_CWG == 2\) \? (\d+) : \(\(N_CWG == 3\) \? (\d+) : (\d+)\);",
        src,
    )
    assert p_m is not None and c_m is not None
    p_regs = [int(p_m.group(i)) for i in (1, 2, 3)]
    c_regs = [int(c_m.group(i)) for i in (1, 2, 3)]

    # Hopper CTA launch budgets:
    #   384 thr (N_CWG=2, 3 WGs * 168) = 504 WG-regs
    #   512 thr (N_CWG=3, 4 WGs * 128) = 512 WG-regs
    #   640 thr (N_CWG=4, 5 WGs *  96) = 480 WG-regs
    for n_cwg, p_r, c_r, pool_cap in zip((2, 3, 4), p_regs, c_regs, (504, 512, 480), strict=True):
        assert p_r >= 24 and p_r % 8 == 0
        assert c_r >= 64 and c_r % 8 == 0
        assert p_r + n_cwg * c_r <= pool_cap, f"N_CWG={n_cwg}: {p_r}+{n_cwg}*{c_r} exceeds {pool_cap}"


def test_c7512_free_tiered_pipeline_structure() -> None:
    src = _CU_PATH.read_text(encoding="utf-8")
    assert "auto decode_packed_rs_ks =" in src
    assert "fence_ra2_regs" in src
    assert "if constexpr (N_CWG == 4 && TN_HI >= 128)" in src
    assert "uint32_t h0[2][4]" in src and "uint32_t h1[2][4]" in src
    # Old 32-reg double-buffered A-fragment array that triggered C7512 on TM=192/256 must be absent.
    assert "uint32_t ra0[4][4], ra1[4][4];" not in src

    # Tile metadata decoding inside run_k_and_store must happen after K-loop drains to keep R0..R23 minimal.
    run_idx = src.index("auto run_k_and_store = [&](auto tn_tag, int tile_id)")
    store_idx = src.index("const float gs = IS_NVFP4", run_idx)
    k_body = src[run_idx:store_idx]
    assert k_body.index("wgmma_wait<0>();") < k_body.index("decode_tile(tile_id")


@pytest.mark.parametrize(
    ("is_nvfp4", "is_dgrad", "has_sbf16"),
    [
        (True, False, True),
        (True, False, False),
        (True, True, True),
        (True, True, False),
        (False, False, False),
        (False, True, False),
    ],
)
def test_decode_ks_offsets_match_packed_layout(is_nvfp4: bool, is_dgrad: bool, has_sbf16: bool) -> None:
    """Verify per-ks base+stride SMEM addressing matches the original 4-ks loader byte-for-byte."""
    for c_wg in range(4):
        for ltid in range(128):
            warp = ltid >> 5
            lane = ltid & 31
            group_id = lane >> 2

            if is_nvfp4:
                k_w_off = c_wg * 2048 + warp * (128 if is_dgrad else 512) + lane * 4
                w_stride = 512 if is_dgrad else 128
                if not is_dgrad:
                    k_s_off = (
                        c_wg * 512 + (warp * 8 + group_id) * 16
                        if has_sbf16
                        else c_wg * 256 + (warp * 8 + group_id) * 8
                    )
                    s_stride = 4 if has_sbf16 else 2
                else:
                    k_s_off = (
                        c_wg * 512 + group_id * 16 + warp * 4
                        if has_sbf16
                        else c_wg * 256 + group_id * 8 + warp * 2
                    )
                    s_stride = 128 if has_sbf16 else 64
            else:
                k_w_off = c_wg * 4096 + warp * (256 if is_dgrad else 1024) + lane * 8
                w_stride = 1024 if is_dgrad else 256
                if not is_dgrad:
                    k_s_off = c_wg * 128 + (warp * 8 + group_id) * 4
                    s_stride = 2
                else:
                    k_s_off = c_wg * 128 + group_id * 4 + (warp >> 1) * 2
                    s_stride = 32

            for ks in range(4):
                w_addr = k_w_off + ks * w_stride
                s_addr = k_s_off + (ks >> 1) * s_stride if (not is_nvfp4 and not is_dgrad) else k_s_off + ks * s_stride

                # Reference original formulas from decode_packed_rs:
                if is_nvfp4 and not is_dgrad:
                    ref_w = c_wg * 2048 + warp * 512 + lane * 4 + ks * 128
                    ref_s = (
                        c_wg * 512 + (warp * 8 + group_id) * 16 + ks * 4
                        if has_sbf16
                        else c_wg * 256 + (warp * 8 + group_id) * 8 + ks * 2
                    )
                elif is_nvfp4 and is_dgrad:
                    ref_w = c_wg * 2048 + warp * 128 + lane * 4 + ks * 512
                    ref_s = (
                        c_wg * 512 + group_id * 16 + warp * 4 + ks * 128
                        if has_sbf16
                        else c_wg * 256 + group_id * 8 + warp * 2 + ks * 64
                    )
                elif not is_nvfp4 and not is_dgrad:
                    ref_w = c_wg * 4096 + warp * 1024 + lane * 8 + ks * 256
                    ref_s = c_wg * 128 + (warp * 8 + group_id) * 4 + (0 if ks < 2 else 2)
                else:
                    ref_w = c_wg * 4096 + warp * 256 + lane * 8 + ks * 1024
                    ref_s = c_wg * 128 + group_id * 4 + (warp >> 1) * 2 + ks * 32

                assert w_addr == ref_w
                assert s_addr == ref_s


@pytest.mark.parametrize("quant_format", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize(("n_dim", "k_dim"), [(256, 256), (384, 128)])
def test_sm90_pack_unpack_bijection_cpu(quant_format: str, n_dim: int, k_dim: int) -> None:
    gen = torch.Generator().manual_seed(17)
    experts = 2
    if quant_format == "nvfp4":
        w_raw = torch.randint(0, 256, (experts, n_dim, k_dim // 2), dtype=torch.uint8, generator=gen)
        s_raw = (torch.rand((experts, n_dim, k_dim // 16), generator=gen) * 3.0 + 0.25).to(torch.float8_e4m3fn)
    else:
        w_raw = (torch.randn((experts, n_dim, k_dim), generator=gen) * 20.0).to(torch.float8_e4m3fn)
        s_raw = torch.randint(118, 132, (experts, n_dim, k_dim // 32), dtype=torch.uint8, generator=gen)

    w_pack, s_pack = pack_sm90_tensors_torch(w_raw, s_raw, quant_format)
    assert w_pack.shape == w_raw.shape and w_pack.dtype == w_raw.dtype
    assert s_pack.shape == s_raw.shape and s_pack.dtype == s_raw.dtype

    w_rt, s_rt = sm90._unpack_sm90_tensors_torch(w_pack, s_pack, quant_format)
    assert torch.equal(w_rt.view(torch.uint8), w_raw.view(torch.uint8))
    assert torch.equal(s_rt.view(torch.uint8), s_raw.view(torch.uint8))


def test_sm90_select_cfg_divisibility_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_tm = {0: 128, 2: 128, 3: 192, 4: 192, 5: 192, 6: 256, 7: 256}
    for is_nvfp4 in (True, False):
        for is_dgrad in (False, True):
            for wfwd_ok in (False, True):
                for m_out, k_in in ((1152, 2304), (2304, 1152), (2304, 2304), (1024, 1024)):
                    for m_tot in (1024 * 8, 2048 * 8, 4096 * 8, 8192 * 8, 16384 * 8, 32768 * 8):
                        cfg = sm90._select_cfg(
                            m_tot, 128, m_out, is_dgrad=is_dgrad, is_nvfp4=is_nvfp4, k_in=k_in, wfwd_ok=wfwd_ok
                        )
                        assert cfg in cfg_tm
                        assert m_out % cfg_tm[cfg] == 0

    # Deterministic mode and env disable must gate off SM90 extension cleanly.
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    assert sm90._get_ext() is None
    assert sm90.warm_sm90_lowp_grouped_mm() is False

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    monkeypatch.setenv("HALO_SM90_LOWP_GROUPED_MM", "0")
    assert sm90._get_ext() is None
    assert sm90.warm_sm90_lowp_grouped_mm() is False


def test_sm90_python_wrapper_hygiene() -> None:
    tree = ast.parse(_PY_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("torch.distributed")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("torch.distributed")
    src = _PY_PATH.read_text(encoding="utf-8")
    assert 'os.environ.get("HALO_' not in src
    assert "os.environ.get('HALO_" not in src
