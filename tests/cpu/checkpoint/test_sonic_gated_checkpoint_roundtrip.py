#!/usr/bin/env python
"""Verify SonicMoE interleaved ``gate_up_proj`` layout keeps HF load/save, ``state_dict()``, gathered & sharded EP
checkpoints, ``merge_ep_shards``, ``eval()``, LoRA, and lowp 100% bit-exact."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.checkpoint.parallel.ep import save_ep_sharded_checkpoint
from halo.checkpoint.tools.ep_shard_merge import merge_ep_shards
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer
from halo.distributed.expert_parallel.families.gemma4_dualpipe import Gemma4DualPipeFFNFunction
from halo.distributed.expert_parallel.moe_layer import compute as compute_mod
from halo.distributed.expert_parallel.moe_layer.compute import (
    deinterleave_gate_up_weight,
    interleave_gate_up_weight,
)
from halo.kernels.moe_fused_grouped import GluCombine
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from tests.common.checkpoint_io import safetensors_state_dict, save_context

NUM_EXPERTS = 4
HIDDEN = 32
INTER = 32


class _FakeHFGemma4Experts(nn.Module):
    def __init__(self, gate_up: torch.Tensor, down: torch.Tensor):
        super().__init__()
        self.num_experts = gate_up.shape[0]
        self.gate_up_proj = nn.Parameter(gate_up.clone())
        self.down_proj = nn.Parameter(down.clone())
        self.hidden_act = "gelu_pytorch_tanh"


class _StubConfig(SimpleNamespace):
    def save_pretrained(self, output_dir):
        with open(os.path.join(output_dir, "config.json"), "w") as fh:
            json.dump({"model_type": self.model_type}, fh)


def _make_ep_config(
    *, fp32_experts: bool = False, expert_lora: ExpertLoraSpec | None = None, experts_fsdp_managed: bool = False
) -> EPConfig:
    cfg = EPConfig(
        ep_size=1,
        stage_world_size=1,
        nvlink_domain_size=1,
        fp32_experts=fp32_experts,
        use_grouped_gemm=True,
        expert_lora=expert_lora,
        experts_fsdp_managed=experts_fsdp_managed,
    )
    cfg.finalize_expert_assignment(NUM_EXPERTS)
    return cfg


def _build_gemma4_ep_layer(
    gate_up_hf: torch.Tensor,
    down_hf: torch.Tensor,
    monkeypatch,
    *,
    sonic_enabled: bool,
    fp32_experts: bool = False,
    expert_lora: ExpertLoraSpec | None = None,
    experts_fsdp_managed: bool = False,
) -> EPGemma4MoELayer:
    monkeypatch.setenv("HALO_QUACK_SONIC_GATED", "1" if sonic_enabled else "0")
    monkeypatch.setattr(compute_mod, "is_hopper_gpu", lambda: True)
    monkeypatch.setattr(compute_mod, "quack_sonic_gated_available", lambda: sonic_enabled)
    monkeypatch.setattr(EPConfig, "grouped_gemm_enabled", property(lambda self: self.use_grouped_gemm))
    # Avoid touching real Gemma4 patching hooks in pure CPU unit tests.
    monkeypatch.setattr(EPGemma4MoELayer, "_adopt_routing", lambda self, orig: None)
    hf_experts = _FakeHFGemma4Experts(gate_up_hf, down_hf)
    cfg = _make_ep_config(
        fp32_experts=fp32_experts,
        expert_lora=expert_lora,
        experts_fsdp_managed=experts_fsdp_managed,
    )
    return EPGemma4MoELayer(hf_experts, cfg)


def _wrap_in_model(ep_layer: nn.Module) -> nn.Module:
    model = nn.Module()
    backbone = nn.Module()
    dec = nn.Module()
    dec.experts = ep_layer
    backbone.layers = nn.ModuleList([dec])
    model.model = backbone
    model.config = _StubConfig(model_type="gemma4", auto_map=None, tie_word_embeddings=False)
    return model


def test_interleave_deinterleave_roundtrip_exact():
    torch.manual_seed(0)
    w = torch.randn((NUM_EXPERTS, HIDDEN, 2 * INTER), dtype=torch.bfloat16)
    inter = interleave_gate_up_weight(w)
    assert inter.shape == w.shape
    assert inter.is_contiguous()
    assert torch.equal(inter[..., ::2], w[..., :INTER])
    assert torch.equal(inter[..., 1::2], w[..., INTER:])
    assert torch.equal(deinterleave_gate_up_weight(inter), w)


def test_sonic_state_dict_and_gather_and_eval_parity(monkeypatch):
    torch.manual_seed(1)
    gate_up_hf = torch.randn((NUM_EXPERTS, 2 * INTER, HIDDEN), dtype=torch.bfloat16)
    down_hf = torch.randn((NUM_EXPERTS, HIDDEN, INTER), dtype=torch.bfloat16)

    sonic = _build_gemma4_ep_layer(gate_up_hf, down_hf, monkeypatch, sonic_enabled=True)
    ref = _build_gemma4_ep_layer(gate_up_hf, down_hf, monkeypatch, sonic_enabled=False)

    assert sonic._gate_up_interleaved is True
    assert getattr(sonic.gate_up_proj, "_halo_gate_up_interleaved", False) is True
    assert sonic.gate_up_proj.shape == (NUM_EXPERTS, HIDDEN, 2 * INTER)
    assert sonic.gate_up_proj.is_contiguous()
    assert ref._gate_up_interleaved is False

    # 1. state_dict() exports identical concat [E, H, 2I] weights.
    sd_sonic = sonic.state_dict()
    sd_ref = ref.state_dict()
    assert torch.equal(sd_sonic["gate_up_proj"], sd_ref["gate_up_proj"])
    assert torch.equal(sd_sonic["down_proj"], sd_ref["down_proj"])

    # 2. Cross-flag load_state_dict round-trip (ref -> sonic and sonic -> ref) preserves layout and weights.
    gate_up_hf2 = torch.randn_like(gate_up_hf)
    down_hf2 = torch.randn_like(down_hf)
    ref2 = _build_gemma4_ep_layer(gate_up_hf2, down_hf2, monkeypatch, sonic_enabled=False)
    sd_ref2 = ref2.state_dict()
    sd_ref2_copy = sd_ref2["gate_up_proj"].clone()
    sonic.load_state_dict(sd_ref2)
    assert torch.equal(sd_ref2["gate_up_proj"], sd_ref2_copy), "load_state_dict must not mutate caller dict"
    assert sonic._gate_up_interleaved is True
    assert getattr(sonic.gate_up_proj, "_halo_gate_up_interleaved", False) is True
    assert torch.equal(sonic.state_dict()["gate_up_proj"], sd_ref2["gate_up_proj"])
    assert torch.equal(sonic.gate_up_proj.data, interleave_gate_up_weight(sd_ref2["gate_up_proj"]))

    # 3. gather_expert_state_dict() exports bit-identical HF [E, 2I, H] tensors.
    hub_sonic = sonic.gather_expert_state_dict(device="cpu")
    hub_ref2 = ref2.gather_expert_state_dict(device="cpu")
    assert set(hub_sonic) == set(hub_ref2)
    for k in hub_sonic:
        assert torch.equal(hub_sonic[k], hub_ref2[k]), f"gather mismatch on {k}"
    assert torch.equal(hub_sonic["gate_up_proj"], gate_up_hf2)
    assert torch.equal(hub_sonic["down_proj"], down_hf2)

    # 4. eval() no-grad per-expert loop forward parity (CPU fallback exercising _glu_combine_packed).
    sonic._use_grouped_mm = False
    ref2._use_grouped_mm = False
    x = torch.randn((8, HIDDEN), dtype=torch.bfloat16)
    topk_idx = torch.randint(0, NUM_EXPERTS, (8, 2), dtype=torch.long)
    topk_w = torch.softmax(torch.randn((8, 2)), dim=-1)
    sonic.eval()
    ref2.eval()
    with torch.no_grad():
        out_sonic = sonic(x, topk_idx, topk_w)
        out_ref = ref2(x, topk_idx, topk_w)
    assert torch.equal(out_sonic, out_ref)


def test_sharded_ep_save_merge_reload_roundtrip_bit_exact(tmp_path, monkeypatch):
    torch.manual_seed(2)
    gate_up_hf = torch.randn((NUM_EXPERTS, 2 * INTER, HIDDEN), dtype=torch.bfloat16)
    down_hf = torch.randn((NUM_EXPERTS, HIDDEN, INTER), dtype=torch.bfloat16)

    sonic = _build_gemma4_ep_layer(gate_up_hf, down_hf, monkeypatch, sonic_enabled=True)
    assert sonic._gate_up_interleaved is True
    model = _wrap_in_model(sonic)

    sharded_dir = str(tmp_path / "sharded")
    merged_dir = str(tmp_path / "merged")
    save_ep_sharded_checkpoint(save_context(model, is_save_rank=True), sharded_dir)
    merge_ep_shards(sharded_dir, merged_dir, verbose=False)

    merged_sd = safetensors_state_dict(merged_dir)
    gu_key = "model.layers.0.experts.gate_up_proj"
    dn_key = "model.layers.0.experts.down_proj"
    assert gu_key in merged_sd and dn_key in merged_sd
    assert torch.equal(merged_sd[gu_key], gate_up_hf), "sharded EP save + merge must reproduce exact HF gate_up_proj"
    assert torch.equal(merged_sd[dn_key], down_hf)

    # Reload merged HF tensors into a fresh SonicMoE layer and verify exact interleaved weights.
    reloaded = _build_gemma4_ep_layer(merged_sd[gu_key], merged_sd[dn_key], monkeypatch, sonic_enabled=True)
    assert torch.equal(reloaded.gate_up_proj.data, sonic.gate_up_proj.data)
    assert torch.equal(reloaded.down_proj.data, sonic.down_proj.data)


def test_sonic_disabled_for_lora_fp32_fsdp_and_lowp_deinterleaves(monkeypatch):
    torch.manual_seed(3)
    gate_up_hf = torch.randn((NUM_EXPERTS, 2 * INTER, HIDDEN), dtype=torch.bfloat16)
    down_hf = torch.randn((NUM_EXPERTS, HIDDEN, INTER), dtype=torch.bfloat16)

    lora_spec = ExpertLoraSpec(r=8, alpha=16.0, dropout=0.0)
    lora_layer = _build_gemma4_ep_layer(gate_up_hf, down_hf, monkeypatch, sonic_enabled=True, expert_lora=lora_spec)
    assert lora_layer._gate_up_interleaved is False

    fp32_layer = _build_gemma4_ep_layer(gate_up_hf, down_hf, monkeypatch, sonic_enabled=True, fp32_experts=True)
    assert fp32_layer._gate_up_interleaved is False

    fsdp_layer = _build_gemma4_ep_layer(
        gate_up_hf, down_hf, monkeypatch, sonic_enabled=True, experts_fsdp_managed=True
    )
    assert fsdp_layer._gate_up_interleaved is False

    # set_lowp_compute() de-interleaves an already-initialized SonicMoE layer back to exact concat layout.
    sonic = _build_gemma4_ep_layer(gate_up_hf, down_hf, monkeypatch, sonic_enabled=True)
    assert sonic._gate_up_interleaved is True
    sonic.set_lowp_compute(SimpleNamespace(native=False, backward_precision="bf16"), weight_cacheable=True)
    assert sonic._gate_up_interleaved is False
    assert not getattr(sonic.gate_up_proj, "_halo_gate_up_interleaved", False)
    assert torch.equal(sonic.gate_up_proj.data, gate_up_hf.transpose(1, 2).contiguous())


def test_dualpipe_frozen_moe_skips_moe_backward_and_cbwd():
    """Frozen MoE with trainable Dense MLP must skip combine_backward_async and MoE backward cleanly."""
    torch.manual_seed(4)
    tokens, hidden, mlp_inter, top_k = 6, 32, 48, 2

    class _StubBackend:
        def dispatch_forward_async(self, x, idx, w):
            handle = SimpleNamespace(topk=idx.shape[1])
            return SimpleNamespace(wait=lambda: (x, idx, w, handle, None))

        def combine_forward_async(self, moe_local_out, ep_handle):
            return SimpleNamespace(wait=lambda: moe_local_out)

        def combine_backward_async(self, grad_moe_out, ep_handle):
            raise AssertionError("combine_backward_async must not run when MoE inputs do not require grad")

        def dispatch_backward_async(self, grad_recv_x, grad_recv_w, ep_handle):
            raise AssertionError("dispatch_backward_async must not run when MoE inputs do not require grad")

    combine = GluCombine(activation=1)
    backend = _StubBackend()
    moe_in = torch.randn((tokens, hidden), dtype=torch.float32)
    top_k_idx = torch.randint(0, NUM_EXPERTS, (tokens, top_k), dtype=torch.int64)
    top_k_w = torch.softmax(torch.randn((tokens, top_k), dtype=torch.float32), dim=-1)
    exp_gu = interleave_gate_up_weight(torch.randn((NUM_EXPERTS, hidden, 2 * INTER), dtype=torch.float32))
    exp_gu._halo_gate_up_interleaved = True
    exp_dn = torch.randn((NUM_EXPERTS, INTER, hidden), dtype=torch.float32)

    for loss_uses_moe in (True, False):
        dense_in = torch.randn((tokens, hidden), dtype=torch.float32, requires_grad=True)
        mlp_gate_w = torch.randn((mlp_inter, hidden), dtype=torch.float32, requires_grad=True)
        mlp_up_w = torch.randn((mlp_inter, hidden), dtype=torch.float32, requires_grad=True)
        mlp_down_w = torch.randn((hidden, mlp_inter), dtype=torch.float32, requires_grad=True)

        mlp_out, moe_out = Gemma4DualPipeFFNFunction.apply(
            dense_in,
            moe_in,
            top_k_w,
            mlp_gate_w,
            mlp_up_w,
            mlp_down_w,
            exp_gu,
            exp_dn,
            top_k_idx,
            backend,
            NUM_EXPERTS,
            combine,
            1.0,
        )
        loss = (mlp_out + moe_out).sum() if loss_uses_moe else mlp_out.sum()
        loss.backward()

        ref_in = dense_in.detach().clone().requires_grad_(True)
        ref_g = mlp_gate_w.detach().clone().requires_grad_(True)
        ref_u = mlp_up_w.detach().clone().requires_grad_(True)
        ref_d = mlp_down_w.detach().clone().requires_grad_(True)
        ref_act = F.gelu(F.linear(ref_in, ref_g), approximate="tanh") * F.linear(ref_in, ref_u)
        F.linear(ref_act, ref_d).sum().backward()

        assert torch.allclose(dense_in.grad, ref_in.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(mlp_gate_w.grad, ref_g.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(mlp_up_w.grad, ref_u.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(mlp_down_w.grad, ref_d.grad, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
