"""Regression guards for Wave 29 sliding-window routing, EP2 single-barrier flag, and softcap CE alignment."""

from __future__ import annotations

import pytest
import torch

from halo.env import env_flag
from halo.kernels.gemma4_cuda_ops import get_gemma4_cuda_ext
from halo.models.attention import sdpa_flex_sliding as sfs


def test_hopper_sliding_routing_keeps_mid_window_on_exact_flex(monkeypatch):
    monkeypatch.delenv("HALO_FLASH_SLIDING", raising=False)
    monkeypatch.delenv("HALO_FLASH_SLIDING_MIN_TOKENS", raising=False)
    monkeypatch.setattr(sfs, "is_hopper_gpu", lambda: True)
    sentinel = ("fa3", "dense_fa3", True)
    monkeypatch.setattr(sfs, "_cached_flash_sliding_varlen_fn", lambda impl: sentinel)

    # 1024x1 (below min_tokens) and sliding-window shapes 2048x1/2048x2/4096x1 stay on exact forward.
    assert sfs._resolve_flash_sliding_varlen_fn(1024, 1024, 1024) is None
    assert sfs._resolve_flash_sliding_varlen_fn(2048, 2048, 1024) is None
    assert sfs._resolve_flash_sliding_varlen_fn(2048, 4096, 1024) is None
    assert sfs._resolve_flash_sliding_varlen_fn(4096, 4096, 1024) is None
    # Pure-causal high-batch 1024x6 and long-context >= 8*sw (8192/16384) route to FA3.
    assert sfs._resolve_flash_sliding_varlen_fn(1024, 6144, 1024) is sentinel
    assert sfs._resolve_flash_sliding_varlen_fn(8192, 8192, 1024) is sentinel
    assert sfs._resolve_flash_sliding_varlen_fn(16384, 16384, 1024) is sentinel


def test_ep2_single_barrier_flag_default_and_override(monkeypatch):
    monkeypatch.delenv("HALO_EP2_SINGLE_BARRIER", raising=False)
    assert env_flag("HALO_EP2_SINGLE_BARRIER", True) is True
    monkeypatch.setenv("HALO_EP2_SINGLE_BARRIER", "0")
    assert env_flag("HALO_EP2_SINGLE_BARRIER", True) is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_softcap_ce_cuda_rejects_misaligned_row_stride():
    ext = get_gemma4_cuda_ext()
    if ext is None:
        pytest.skip("gemma4 CUDA extension unavailable")
    dev = torch.device("cuda")
    logits = torch.randn((4, 17), device=dev, dtype=torch.bfloat16)
    targets = torch.zeros((4,), device=dev, dtype=torch.int64)
    loss_out = torch.empty((4,), device=dev, dtype=torch.float32)
    corr_out = torch.empty((4,), device=dev, dtype=torch.int32)
    inv_d = torch.ones((1,), device=dev, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="multiple of 8|aligned"):
        ext.softcap_ce_inplace_bf16_exact(
            logits, targets, loss_out, corr_out, inv_d, 1.0, 30.0, 1.0 / 30.0, 0.25, False, True, False
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
