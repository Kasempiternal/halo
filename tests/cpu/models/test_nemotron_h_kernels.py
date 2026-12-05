#!/usr/bin/env python
"""CPU contract tests for Nemotron-H fused kernels (grouped gated RMSNorm, ReLU2) and patch guards."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.distributed.expert_parallel.families.nemotron_h import (
    EPNemotronHMoELayer,
    _is_nemotron_block,
    _local_param_bytes,
    plan_nemotron_selective_checkpointing,
)
from halo.kernels.moe_permute import pad_hidden_width
from halo.kernels.nemotron_h import fused_relu2, fused_rms_norm_gated
from halo.models.families.nemotron_h import (
    UPSTREAM_MLP_FORWARD,
    UPSTREAM_RMS_NORM_GATED_FORWARD,
    apply_nemotron_h_patches,
)
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.parallelism import single_process_ep_config


def test_fused_rms_norm_gated_matches_upstream_with_and_without_gate():
    torch.manual_seed(0)
    hidden_size, group_size, eps = 32, 8, 1e-5
    ref = nemotron_modeling.NemotronHRMSNormGated(hidden_size, group_size=group_size, eps=eps)
    with torch.no_grad():
        ref.weight.copy_(torch.randn(hidden_size))

    for with_gate in (True, False):
        x0 = torch.randn(2, 6, hidden_size)
        g0 = torch.randn(2, 6, hidden_size) if with_gate else None

        x_ref = x0.clone().requires_grad_(True)
        g_ref = g0.clone().requires_grad_(True) if with_gate else None
        ref.weight.grad = None
        y_ref = UPSTREAM_RMS_NORM_GATED_FORWARD(ref, x_ref, gate=g_ref)
        y_ref.pow(2).sum().backward()
        w_ref_grad = ref.weight.grad.clone()

        x_opt = x0.clone().requires_grad_(True)
        g_opt = g0.clone().requires_grad_(True) if with_gate else None
        w_opt = nn.Parameter(ref.weight.detach().clone())
        y_opt = fused_rms_norm_gated(x_opt, w_opt, g_opt, group_size, eps)
        y_opt.pow(2).sum().backward()

        torch.testing.assert_close(y_opt, y_ref, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(x_opt.grad, x_ref.grad, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(w_opt.grad, w_ref_grad, atol=1e-6, rtol=1e-5)
        if with_gate:
            torch.testing.assert_close(g_opt.grad, g_ref.grad, atol=1e-6, rtol=1e-5)


def test_fused_relu2_matches_eager():
    torch.manual_seed(1)
    x0 = torch.randn(16, 32)
    x_ref = x0.clone().requires_grad_(True)
    y_ref = F.relu(x_ref).square()
    (y_ref * 0.5).sum().backward()

    x_opt = x0.clone().requires_grad_(True)
    y_opt = fused_relu2(x_opt)
    (y_opt * 0.5).sum().backward()

    torch.testing.assert_close(y_opt, y_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(x_opt.grad, x_ref.grad, atol=1e-6, rtol=1e-6)


def test_ep_nemotron_layer_detects_latent_and_relu2():
    for latent_size, expected_latent in ((TINY_NEMOTRON_H_CONFIG["moe_latent_size"], True), (None, False)):
        cfg = NemotronHConfig(**{**TINY_NEMOTRON_H_CONFIG, "moe_latent_size": latent_size})
        block = nemotron_modeling.NemotronHMoE(cfg, layer_idx=1)
        ep = EPNemotronHMoELayer(block, single_process_ep_config(cfg.n_routed_experts)).cpu()
        assert ep._has_latent_proj is expected_latent
        assert ep._use_fused_relu2 is True


def test_nemotron_patches_are_idempotent_on_norm_and_mlp():
    apply_nemotron_h_patches()
    norm_fwd = nemotron_modeling.NemotronHRMSNormGated.forward
    mlp_fwd = nemotron_modeling.NemotronHMLP.forward
    assert norm_fwd is not UPSTREAM_RMS_NORM_GATED_FORWARD
    assert mlp_fwd is not UPSTREAM_MLP_FORWARD
    apply_nemotron_h_patches()
    assert nemotron_modeling.NemotronHRMSNormGated.forward is norm_fwd
    assert nemotron_modeling.NemotronHMLP.forward is mlp_fwd


def test_selective_checkpointing_plan_prioritizes_moe_and_respects_budget():
    kinds = ["mamba", "moe", "mamba", "moe", "attention", "moe"] * 8 + ["mamba", "moe", "mamba", "moe"]
    hbm = 80 << 30
    static_sft = 40 << 30

    # Small sequence (1k): plenty of headroom -> uncheckpoints all blocks.
    u_1k = plan_nemotron_selective_checkpointing(kinds, 1024, static_sft, hbm)
    assert len(u_1k) == len(kinds)

    # Medium sequence (8k): partial headroom -> prioritizes MoE blocks first (later layers first).
    u_8k = plan_nemotron_selective_checkpointing(kinds, 8192, static_sft, hbm)
    assert 0 < len(u_8k) < len(kinds)
    assert all(kinds[i] in ("moe", "attention") for i in u_8k)

    # Large max-batch (49152 tokens): zero headroom -> keeps all layers checkpointed (no OOM).
    u_max = plan_nemotron_selective_checkpointing(kinds, 49152, static_sft, hbm)
    assert len(u_max) == 0


def test_is_nemotron_block_matches_fsdp_subclass_and_local_param_bytes():
    class NemotronHBlock(nn.Module):
        pass

    class FSDPNemotronHBlock(NemotronHBlock):
        pass

    assert _is_nemotron_block(NemotronHBlock()) is True
    assert _is_nemotron_block(FSDPNemotronHBlock()) is True
    assert _is_nemotron_block(nn.Linear(4, 4)) is False

    plain = nn.Parameter(torch.zeros(8, 4, dtype=torch.bfloat16))
    assert _local_param_bytes(plain) == 8 * 4 * 2

    class _FakeDTensor:
        def __init__(self):
            self._local_tensor = torch.zeros(4, dtype=torch.bfloat16)

        def numel(self):
            return 32

        def element_size(self):
            return 2

    assert _local_param_bytes(_FakeDTensor()) == 4 * 2


def test_pad_hidden_width_cpu_zero_pads_tail():
    x = torch.randn(5, 13, dtype=torch.bfloat16)
    y = pad_hidden_width(x, 16)
    assert y.shape == (5, 16)
    assert torch.equal(y[:, :13], x)
    assert torch.all(y[:, 13:] == 0)
    assert pad_hidden_width(x, 13) is x


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
