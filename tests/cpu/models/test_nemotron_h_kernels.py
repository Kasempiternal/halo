#!/usr/bin/env python
"""CPU contract tests for Nemotron-H fused kernels (grouped gated RMSNorm, ReLU2) and patch guards."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import NemotronHConfig, NemotronHForCausalLM
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.distributed.expert_parallel.families.nemotron_h import (
    EPNemotronHMoELayer,
    _is_nemotron_block,
    _local_param_bytes,
    _selective_gc_pre_hook,
    plan_nemotron_selective_checkpointing,
    register_nemotron_selective_checkpointing,
)
from halo.entrypoints.model_setup import default_offline_grpo_attn_implementation
from halo.kernels.moe_permute import pad_hidden_width
from halo.kernels.nemotron_h import fused_relu2, fused_rms_norm_gated
from halo.models.families.nemotron_h import (
    UPSTREAM_MLP_FORWARD,
    UPSTREAM_RMS_NORM_GATED_FORWARD,
    apply_nemotron_h_patches,
)
from halo.models.segment_markers import SegmentMarkers
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.packed_forward import build_packed_rows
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


def test_register_selective_checkpointing_hooks_backbone():
    cfg = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    model = NemotronHForCausalLM(cfg).cpu()
    ep_cfg = single_process_ep_config(cfg.n_routed_experts)
    for layer in model.model.layers:
        if type(layer.mixer).__name__ == "NemotronHMoE":
            layer.mixer = EPNemotronHMoELayer(layer.mixer, ep_cfg).cpu()

    register_nemotron_selective_checkpointing(model)
    assert _selective_gc_pre_hook in model.model._forward_pre_hooks.values()
    assert _selective_gc_pre_hook not in model._forward_pre_hooks.values()
    assert model.model._nemotron_root_ref() is model
    # Idempotent second registration.
    n_hooks = len(model.model._forward_pre_hooks)
    register_nemotron_selective_checkpointing(model)
    assert len(model.model._forward_pre_hooks) == n_hooks


def test_offline_grpo_packed_scoring_matches_padded_on_nemotron_h():
    apply_nemotron_h_patches()
    cfg = NemotronHConfig(**{**TINY_NEMOTRON_H_CONFIG, "_attn_implementation": "eager"})
    torch.manual_seed(7)
    model_pad = NemotronHForCausalLM(cfg).float().train()
    model_pack = NemotronHForCausalLM(cfg).float().train()
    model_pack.load_state_dict(model_pad.state_dict())

    prompts, comps = (4, 2, 6), (5, 3, 2)
    max_p, max_c = max(prompts), max(comps)
    ids = torch.zeros(len(prompts), max_p + max_c, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, (p_len, c_len) in enumerate(zip(prompts, comps, strict=True)):
        toks = torch.randint(1, cfg.vocab_size, (p_len + c_len,))
        ids[i, max_p - p_len : max_p + c_len] = toks
        mask[i, max_p - p_len : max_p + c_len] = 1
    comp_mask = mask[:, -max_c:]

    def _make_trainer(model, packed: bool, align: int = 1) -> OfflineGRPOTrainer:
        t = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
        t.model = model
        t._use_chunked_grpo_logprobs = True
        t._packs_microbatches = packed
        t._packed_token_align = align
        t.temperature = 1.0
        t.accelerator = SimpleNamespace(unwrap_model=lambda m, **kw: m)
        return t

    logps_pad = _make_trainer(model_pad, False)._get_per_token_logps(model_pad, ids, mask, max_c)
    logps_pack = _make_trainer(model_pack, True, align=16)._get_per_token_logps(model_pack, ids, mask, max_c)
    torch.testing.assert_close(logps_pack * comp_mask, logps_pad * comp_mask, atol=1e-4, rtol=1e-4)

    (logps_pad * comp_mask).sum().backward()
    (logps_pack * comp_mask).sum().backward()
    for (n1, p1), (n2, p2) in zip(model_pad.named_parameters(), model_pack.named_parameters(), strict=True):
        assert n1 == n2
        if p1.grad is not None or p2.grad is not None:
            torch.testing.assert_close(p2.grad, p1.grad, atol=1e-3, rtol=1e-3, msg=n1)


def test_build_packed_rows_align_to_adds_isolated_unscored_tail():
    ids = torch.tensor([[10, 11, 12, 13, 14, 0], [20, 21, 22, 0, 0, 0]], dtype=torch.long)
    spans = [(0, 5), (0, 3)]
    widths = [2, 1]
    markers = SegmentMarkers(seq_idx=True, cu_seq_lens=True)

    rows = build_packed_rows(ids, spans, widths, markers, align_to=16)
    assert rows.input_ids.shape == (1, 16)
    assert rows.position_ids.shape == (1, 16)
    # Real docs occupy [0..4] and [5..7]; isolated tail occupies [8..15] with restarted positions and seq_idx=2.
    assert rows.position_ids[0, 8].item() == 0
    assert rows.kwargs["seq_idx"][0, :5].eq(0).all()
    assert rows.kwargs["seq_idx"][0, 5:8].eq(1).all()
    assert rows.kwargs["seq_idx"][0, 8:].eq(2).all()
    assert rows.kwargs["cu_seq_lens_q"].tolist() == [0, 5, 8, 16]
    assert int(rows.hidden_index.max().item()) < 8

    # Already aligned -> no dummy tail appended.
    rows_exact = build_packed_rows(ids, spans, widths, markers, align_to=8)
    assert rows_exact.input_ids.shape == (1, 8)
    assert rows_exact.kwargs["cu_seq_lens_q"].tolist() == [0, 5, 8]


def test_default_offline_grpo_attn_prefers_flash_for_packable_nemotron_h():
    cfg = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    model_cfg = SimpleNamespace(attn_implementation=None)
    p_cfg = SimpleNamespace(is_cp_mode=False, is_pp_mode=False)

    with (
        patch("halo.entrypoints.model_setup.torch.cuda.is_available", return_value=True),
        patch("halo.entrypoints.model_setup.preferred_flash_impl", return_value="flash_attention_3"),
    ):
        assert (
            default_offline_grpo_attn_implementation(
                model_cfg,
                SimpleNamespace(use_chunked_grpo_logprobs=True, per_device_train_batch_size=8),
                sinks_reset=True,
                parallelism_config=p_cfg,
                checkpoint_config=cfg,
            )
            is None
        )
        assert (
            default_offline_grpo_attn_implementation(
                model_cfg,
                SimpleNamespace(use_chunked_grpo_logprobs=True, per_device_train_batch_size=1),
                sinks_reset=True,
                parallelism_config=p_cfg,
                checkpoint_config=cfg,
            )
            == "sdpa"
        )
        assert (
            default_offline_grpo_attn_implementation(
                model_cfg,
                SimpleNamespace(use_chunked_grpo_logprobs=False, per_device_train_batch_size=8),
                sinks_reset=True,
                parallelism_config=p_cfg,
                checkpoint_config=cfg,
            )
            == "sdpa"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
