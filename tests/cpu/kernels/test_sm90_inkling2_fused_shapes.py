"""CPU unit tests for Inkling-2-Mini vectorized CUDA fused kernel shape guards, alignment contracts,
deterministic/env gates, autograd parity at Hq*D=3072, and CUDA source safety invariants."""

from __future__ import annotations

import re
from pathlib import Path
from unittest import mock

import pytest
import torch

from halo.kernels.inkling2 import sigmoid_gate
from halo.kernels.sm90_inkling2_fused import (
    can_use_cuda_bar_2304,
    can_use_cuda_dual_rms_norm_2304,
    can_use_cuda_head_norm_bf16,
    can_use_cuda_rms_norm_2304,
    can_use_cuda_short_conv_k4,
    can_use_cuda_sigmoid_gate_bf16,
    can_use_cuda_tanh_mix_rmsnorm_2304,
    get_fused_ext,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CU_PATH = _REPO_ROOT / "halo" / "kernels" / "sm90_inkling2_fused.cu"
_PY_PATH = _REPO_ROOT / "halo" / "kernels" / "sm90_inkling2_fused.py"
_INK2_K_PATH = _REPO_ROOT / "halo" / "kernels" / "inkling2.py"


class _FakeCudaTensor:
    """Minimal stand-in implementing the tensor metadata inspected by CUDA kernel shape/alignment guards."""

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype = torch.bfloat16,
        stride: tuple[int, ...] | None = None,
        ptr: int = 0x10000,
        is_cuda: bool = True,
        requires_grad: bool = False,
    ) -> None:
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.is_cuda = is_cuda
        self.requires_grad = requires_grad
        self._ptr = ptr
        if stride is None:
            s: list[int] = [1] * len(shape)
            acc = 1
            for idx in range(len(shape) - 1, -1, -1):
                s[idx] = acc
                acc *= max(shape[idx], 1)
            self._stride = tuple(s)
        else:
            self._stride = stride

    def stride(self, dim: int | None = None):
        if dim is None:
            return self._stride
        return self._stride[dim]

    def data_ptr(self) -> int:
        return self._ptr

    def element_size(self) -> int:
        return torch.empty((), dtype=self.dtype).element_size()

    def is_contiguous(self) -> bool:
        acc = 1
        for sz, st in zip(reversed(self.shape), reversed(self._stride), strict=True):
            if sz > 1 and st != acc:
                return False
            acc *= max(sz, 1)
        return True


def test_sigmoid_gate_accepts_inkling2_mini_3072_and_general_vec8_shapes(monkeypatch):
    monkeypatch.setenv("HALO_SM90_INKLING2_FUSED", "1")
    with mock.patch.object(torch, "are_deterministic_algorithms_enabled", return_value=False):
        # Inkling-2-Mini sliding attention: packed [T, 8664] slice at col offset 5528 (width Hq*D = 24*128 = 3072).
        a_slide = _FakeCudaTensor((1024, 3072))
        g_slide = _FakeCudaTensor((1024, 3072), stride=(8664, 1), ptr=0x10000 + 5528 * 2)
        dy_slide = _FakeCudaTensor((1024, 3072))
        assert can_use_cuda_sigmoid_gate_bf16(a_slide, g_slide)
        assert can_use_cuda_sigmoid_gate_bf16(a_slide, g_slide, dy_slide)

        # Inkling-2-Mini full attention: packed_q [T, 6552] slice at col offset 3480 (width 3072).
        a_full = _FakeCudaTensor((4096, 3072))
        g_full = _FakeCudaTensor((4096, 3072), stride=(6552, 1), ptr=0x10000 + 3480 * 2)
        assert can_use_cuda_sigmoid_gate_bf16(a_full, g_full)
        assert can_use_cuda_sigmoid_gate_bf16(a_full, g_full, _FakeCudaTensor((4096, 3072)))

        # Contiguous 3072, legacy 2304, and arbitrary cols % 8 == 0 across small and large token counts.
        for n_rows in (1, 1024, 4096, 32768):
            for cols in (8, 64, 1024, 2304, 3072, 4096, 6144):
                a = _FakeCudaTensor((n_rows, cols))
                g = _FakeCudaTensor((n_rows, cols))
                assert can_use_cuda_sigmoid_gate_bf16(a, g)
                assert can_use_cuda_sigmoid_gate_bf16(a, g, _FakeCudaTensor((n_rows, cols)))

        # Rejections: non-multiple-of-8 widths, non-BF16, misalignment, zero dims, CPU, shape mismatch.
        for bad_cols in (1, 7, 63, 3070, 3076):
            assert not can_use_cuda_sigmoid_gate_bf16(_FakeCudaTensor((16, bad_cols)), _FakeCudaTensor((16, bad_cols)))
        assert not can_use_cuda_sigmoid_gate_bf16(
            _FakeCudaTensor((16, 3072), dtype=torch.float32), _FakeCudaTensor((16, 3072), dtype=torch.float32)
        )
        assert not can_use_cuda_sigmoid_gate_bf16(
            _FakeCudaTensor((16, 3072), dtype=torch.float16), _FakeCudaTensor((16, 3072), dtype=torch.float16)
        )
        assert not can_use_cuda_sigmoid_gate_bf16(
            _FakeCudaTensor((16, 3072), ptr=0x10002), _FakeCudaTensor((16, 3072))
        )
        assert not can_use_cuda_sigmoid_gate_bf16(
            _FakeCudaTensor((16, 3072)), _FakeCudaTensor((16, 3072), stride=(3074, 1))
        )
        assert not can_use_cuda_sigmoid_gate_bf16(
            _FakeCudaTensor((16, 3072), stride=(1, 16)), _FakeCudaTensor((16, 3072))
        )
        assert not can_use_cuda_sigmoid_gate_bf16(_FakeCudaTensor((0, 3072)), _FakeCudaTensor((0, 3072)))
        assert not can_use_cuda_sigmoid_gate_bf16(_FakeCudaTensor((16, 3072), is_cuda=False), _FakeCudaTensor((16, 3072)))
        assert not can_use_cuda_sigmoid_gate_bf16(
            _FakeCudaTensor((16, 3072)), _FakeCudaTensor((16, 3072)), _FakeCudaTensor((16, 3072), dtype=torch.float32)
        )

    # Deterministic mode and env opt-out disable CUDA dispatch.
    with mock.patch.object(torch, "are_deterministic_algorithms_enabled", return_value=True):
        assert not can_use_cuda_sigmoid_gate_bf16(_FakeCudaTensor((1024, 3072)), _FakeCudaTensor((1024, 3072)))
    monkeypatch.setenv("HALO_SM90_INKLING2_FUSED", "0")
    with mock.patch.object(torch, "are_deterministic_algorithms_enabled", return_value=False):
        assert not can_use_cuda_sigmoid_gate_bf16(_FakeCudaTensor((1024, 3072)), _FakeCudaTensor((1024, 3072)))


def test_head_norm_accepts_inkling2_mini_d_rel_16_and_head_dim_128(monkeypatch):
    monkeypatch.setenv("HALO_SM90_INKLING2_FUSED", "1")
    with mock.patch.object(torch, "are_deterministic_algorithms_enabled", return_value=False):
        pos_i64 = _FakeCudaTensor((1, 1024), dtype=torch.int64)
        pos_i32 = _FakeCudaTensor((1, 1024), dtype=torch.int32)

        # Q head norm (D=128, Hq=24, strided from packed sliding GEMM [B, S, 8664]).
        xq = _FakeCudaTensor((1, 1024, 24, 128), stride=(1024 * 8664, 8664, 128, 1))
        sq_bf16 = _FakeCudaTensor((24, 128), dtype=torch.bfloat16)
        sq_fp32 = _FakeCudaTensor((24, 128), dtype=torch.float32)
        dyq = _FakeCudaTensor((1, 24, 1024, 128))
        assert can_use_cuda_head_norm_bf16(xq, sq_bf16, pos_i64, syb=24 * 1024 * 128, syh=1024 * 128, sys=128)
        assert can_use_cuda_head_norm_bf16(xq, sq_fp32, pos_i32, dyq, sdyb=24 * 1024 * 128, sdyh=1024 * 128, sdys=128)

        # K/V head norm (D=128, Hkv=8, scale=None).
        xk = _FakeCudaTensor((1, 4096, 8, 128))
        assert can_use_cuda_head_norm_bf16(xk, None, None, syb=8 * 4096 * 128, syh=4096 * 128, sys=128)

        # Relative-position-bias head norm (d_rel=16, Hq=24, strided slice at offset 5120 -> 16B aligned).
        xr = _FakeCudaTensor((1, 1024, 24, 16), stride=(1024 * 8664, 8664, 16, 1), ptr=0x10000 + 5120 * 2)
        sr_bf16 = _FakeCudaTensor((24, 16), dtype=torch.bfloat16)
        sr_fp32 = _FakeCudaTensor((24, 16), dtype=torch.float32)
        dyr = _FakeCudaTensor((1, 1024, 24, 16))
        assert can_use_cuda_head_norm_bf16(xr, sr_bf16, pos_i64, syb=1024 * 384, syh=16, sys=384)
        assert can_use_cuda_head_norm_bf16(xr, sr_fp32, pos_i64, dyr, sdyb=1024 * 384, sdyh=16, sdys=384)

        # All 5 compiled subwarp head dims pass; non-compiled dims fail cleanly to Triton fallback.
        for ok_d in (16, 32, 64, 128, 256):
            assert can_use_cuda_head_norm_bf16(_FakeCudaTensor((1, 8, 24, ok_d)))
        for bad_d in (8, 24, 48, 96, 192, 512):
            assert not can_use_cuda_head_norm_bf16(_FakeCudaTensor((1, 8, 24, bad_d)))

        # Reject non-BF16 input/dy, bad pos dtype, misaligned output/grad strides.
        assert not can_use_cuda_head_norm_bf16(_FakeCudaTensor((1, 8, 24, 16), dtype=torch.float32))
        assert not can_use_cuda_head_norm_bf16(xr, sr_bf16, _FakeCudaTensor((1, 1024), dtype=torch.float32))
        assert not can_use_cuda_head_norm_bf16(xr, sr_bf16, pos_i64, syh=12)
        assert not can_use_cuda_head_norm_bf16(xr, sr_bf16, pos_i64, dyr, sdys=380)


def test_inkling2_mini_auxiliary_cuda_shape_guards(monkeypatch):
    monkeypatch.setenv("HALO_SM90_INKLING2_FUSED", "1")
    with mock.patch.object(torch, "are_deterministic_algorithms_enabled", return_value=False):
        # BlockAttnRes (H=2304, K in 1..5, Q in 1..4).
        xs = tuple(_FakeCudaTensor((1024, 2304), dtype=torch.float32) for _ in range(4))
        q3 = _FakeCudaTensor((3, 2304), dtype=torch.bfloat16)
        assert can_use_cuda_bar_2304(xs, q3)
        assert not can_use_cuda_bar_2304((), q3)
        assert not can_use_cuda_bar_2304(xs, _FakeCudaTensor((5, 2304)))
        assert not can_use_cuda_bar_2304(xs, _FakeCudaTensor((3, 2304), requires_grad=True))
        assert not can_use_cuda_bar_2304((_FakeCudaTensor((1024, 3072)),), _FakeCudaTensor((1, 3072)))

        # DualRMSNorm (H=2304, mixed fp32/bf16 h/m, 2*H=4608 cat output / dhm).
        h2d = _FakeCudaTensor((1024, 2304), dtype=torch.float32)
        m2d = _FakeCudaTensor((1024, 2304), dtype=torch.float32)
        hm_cat = _FakeCudaTensor((1024, 4608), dtype=torch.bfloat16)
        dh = _FakeCudaTensor((1024, 2304), dtype=torch.float32)
        dm = _FakeCudaTensor((1024, 2304), dtype=torch.float32)
        assert can_use_cuda_dual_rms_norm_2304(h2d, m2d, hm_cat)
        assert can_use_cuda_dual_rms_norm_2304(h2d, m2d, hm_cat, dh=dh, dm=dm)
        assert can_use_cuda_dual_rms_norm_2304(h2d, m2d, hm_cat, dh=dh, dm=None)
        assert not can_use_cuda_dual_rms_norm_2304(
            _FakeCudaTensor((1024, 3072)), _FakeCudaTensor((1024, 3072)), _FakeCudaTensor((1024, 6144))
        )
        assert not can_use_cuda_dual_rms_norm_2304(h2d, m2d, _FakeCudaTensor((1024, 4608), dtype=torch.float16))

        # Standalone tanh_mix_rmsnorm (H=2304, bf16 fm/lw/out).
        lw = _FakeCudaTensor((2304,), dtype=torch.bfloat16)
        assert can_use_cuda_tanh_mix_rmsnorm_2304(h2d, m2d, hm_cat, lw, torch.bfloat16)
        assert can_use_cuda_tanh_mix_rmsnorm_2304(
            h2d, m2d, hm_cat, lw, torch.bfloat16, dy2d=_FakeCudaTensor((1024, 2304)), dh=dh, dm=dm
        )
        assert not can_use_cuda_tanh_mix_rmsnorm_2304(h2d, m2d, hm_cat, lw, torch.float32)

        # RMSNorm (H=2304, n_rows >= 2048 Hopper threshold preserved).
        assert can_use_cuda_rms_norm_2304(_FakeCudaTensor((2048, 2304)), lw, torch.bfloat16)
        assert not can_use_cuda_rms_norm_2304(_FakeCudaTensor((1024, 2304)), lw, torch.bfloat16)
        assert not can_use_cuda_rms_norm_2304(_FakeCudaTensor((2048, 3072)), _FakeCudaTensor((3072,)), torch.bfloat16)

        # Short conv K=4 (H % 8 == 0, B*S <= 1024 Hopper threshold preserved).
        w_conv = _FakeCudaTensor((2304, 4), dtype=torch.float32)
        assert can_use_cuda_short_conv_k4(_FakeCudaTensor((1, 1024, 2304)), w_conv, torch.bfloat16)
        assert can_use_cuda_short_conv_k4(
            _FakeCudaTensor((1, 1024, 1024)), _FakeCudaTensor((1024, 4), dtype=torch.float32), torch.bfloat16
        )
        assert not can_use_cuda_short_conv_k4(_FakeCudaTensor((1, 2048, 2304)), w_conv, torch.bfloat16)
        assert not can_use_cuda_short_conv_k4(
            _FakeCudaTensor((1, 1024, 2304)), _FakeCudaTensor((2304, 3), dtype=torch.float32), torch.bfloat16
        )


@pytest.mark.parametrize("cols", [3072, 2304, 64])
def test_sigmoid_gate_cpu_autograd_matches_reference(cols: int):
    torch.manual_seed(cols)
    a = torch.randn(2, 5, cols, dtype=torch.bfloat16, requires_grad=True)
    g_wide = torch.randn(2, 5, cols + 64, dtype=torch.bfloat16, requires_grad=True)
    g_strided = g_wide[:, :, :cols]

    y = sigmoid_gate(a, g_strided)
    loss = (y.float() * torch.linspace(-1.0, 1.0, y.numel()).view_as(y)).sum()
    loss.backward()

    a_ref = a.detach().clone().requires_grad_(True)
    g_ref = g_strided.detach().clone().requires_grad_(True)
    y_ref = (a_ref.float() * torch.sigmoid(g_ref.float())).to(torch.bfloat16)
    loss_ref = (y_ref.float() * torch.linspace(-1.0, 1.0, y_ref.numel()).view_as(y_ref)).sum()
    loss_ref.backward()

    torch.testing.assert_close(y, y_ref, rtol=0, atol=0)
    torch.testing.assert_close(a.grad, a_ref.grad, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(g_wide.grad[:, :, :cols], g_ref.grad, rtol=1e-2, atol=1e-2)


def test_sm90_inkling2_fused_cuda_source_and_hygiene_contracts(monkeypatch):
    cu_src = _CU_PATH.read_text(encoding="utf-8")
    py_src = _PY_PATH.read_text(encoding="utf-8")
    ink2_k_src = _INK2_K_PATH.read_text(encoding="utf-8")

    # Zero torch.distributed imports and zero raw HALO_* os.environ reads.
    for path, src in ((_PY_PATH, py_src), (_INK2_K_PATH, ink2_k_src)):
        assert "torch.distributed" not in src, f"Forbidden torch.distributed import in {path}"
        assert not re.search(r'os\.environ(?:\.get)?\s*[\(\[]\s*["\']HALO_', src), (
            f"Raw HALO_* os.environ read in {path}; use halo.env.env_flag"
        )

    # Required CUDA exports & generalized sigmoid_gate / dual_rms_norm kernels.
    for export in (
        "sigmoid_gate_bf16_fwd",
        "sigmoid_gate_bf16_bwd",
        "sigmoid_gate_2304_bf16_fwd",
        "sigmoid_gate_2304_bf16_bwd",
        "dual_rms_norm_cat_fwd_2304",
        "dual_rms_norm_bwd_add_2304",
        "head_norm_bf16_fwd",
        "head_norm_bf16_bwd",
    ):
        assert f'm.def("{export}"' in cu_src, f"Missing pybind export {export}"
    assert "constexpr int kAttnOut = 3072;" in cu_src
    assert "sigmoid_gate_3072_bf16_fwd_kernel" in cu_src
    assert "sigmoid_gate_3072_bf16_bwd_kernel" in cu_src
    assert "sigmoid_gate_vec8_bf16_fwd_kernel" in cu_src
    assert "sigmoid_gate_vec8_bf16_bwd_kernel" in cu_src
    assert "if (n_rows == 0)" in cu_src.split("moe_counting_sort_128_k8(")[1][:800]

    # Warp-safe head_norm: warp-granular exit and unconditional subwarp_sum outside head-divergent clip branch.
    bwd_body = cu_src.split("void head_norm_bf16_bwd_kernel(")[1].split("// === HOST ===")[0]
    assert "warp_hid0 >= total_h" in bwd_body
    clip_branch = bwd_body.split("if (ratio < 1.0f)")[1].split("if constexpr (MODE == 1 || MODE == 2)")[0]
    assert "subwarp_sum" not in clip_branch, "subwarp_sum must stay outside head-divergent ratio < 1.0f branch"

    # Portable PTX emission alongside native SM SASS in sm90_inkling2_fused.py.
    assert "code=[sm_{maj}{min_},compute_{maj}{min_}]" in py_src

    # Deterministic mode & env opt-out on loader.
    monkeypatch.setenv("HALO_SM90_INKLING2_FUSED", "0")
    assert get_fused_ext() is None
    monkeypatch.setenv("HALO_SM90_INKLING2_FUSED", "1")
    with mock.patch.object(torch, "are_deterministic_algorithms_enabled", return_value=True):
        assert get_fused_ext() is None
