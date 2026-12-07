"""CPU unit tests for Inkling 2 / Inkling-2-Mini kernel additions, softcapped SwiGLU latch, selective GC planner,
PEFT message-gate guard, grouped_mm frozen save guard, and unaligned masked softcap CE."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels.fused_glu import GluCombine, softcapped_silu_mul_eager
from halo.kernels.inkling2 import fused_rms_norm, sigmoid_gate
from halo.kernels.softcap_cross_entropy import fused_masked_softcap_ce
from halo.models.families.inkling2 import (
    _can_fuse_message_gate,
    _is_zero_logits_to_keep,
    _plan_inkling2_selective_gc,
    apply_inkling2_patches,
)
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


def test_softcapped_silu_combine_matches_upstream_and_latches_on_ep_layer():
    torch.manual_seed(0)
    gate = torch.randn(11, 32, dtype=torch.bfloat16, requires_grad=True)
    up = torch.randn(11, 32, dtype=torch.bfloat16, requires_grad=True)
    combine = GluCombine.softcapped_silu(4.0, 25.0)
    assert combine.name == "softcapped_silu"
    got = combine(gate, up)
    want = softcapped_silu_mul_eager(gate, up, 4.0, 25.0)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    ref = (torch.tanh(gate.float() / 4.0) * 4.0 * torch.sigmoid(gate.float()) * (torch.tanh(up.float() / 25.0) * 25.0)).to(
        torch.bfloat16
    )
    torch.testing.assert_close(got, ref, rtol=0, atol=0)

    packed = torch.cat([gate.detach(), up.detach()], dim=-1)
    torch.testing.assert_close(combine.packed(packed), got.detach(), rtol=0, atol=0)

    apply_inkling2_patches()
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    apply_ep_layers(model, single_process_ep_config())
    ep_mods = [m for m in model.modules() if isinstance(m, EPInkling2LoopMoELayer)]
    assert ep_mods
    for mod in ep_mods:
        assert isinstance(mod._fused_glu_mul, GluCombine)
        assert mod._glu_combine_name() == "softcapped_silu"


def test_unaligned_masked_softcap_ce_cpu_matches_reference():
    torch.manual_seed(1)
    bsz, seq, hidden, vocab = 2, 17, 32, 138  # 138 % 16 == 10 (mirrors 200058)
    h1 = torch.randn(bsz, seq, hidden, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w1 = torch.randn(vocab, hidden, requires_grad=True)
    w2 = w1.detach().clone().requires_grad_(True)
    labels = torch.randint(0, vocab, (bsz, seq))
    labels[:, :6] = -100

    loss_got, acc_got = fused_masked_softcap_ce(h1, w1, labels, softcap=30.0)
    loss_got.backward()

    logits = torch.tanh(F.linear(h2[:, :-1], w2).float() / 30.0) * 30.0
    loss_ref = F.cross_entropy(logits.reshape(-1, vocab), labels[:, 1:].reshape(-1), ignore_index=-100)
    loss_ref.backward()
    valid = labels[:, 1:] != -100
    acc_ref = (logits.argmax(dim=-1)[valid] == labels[:, 1:][valid]).float().mean()

    torch.testing.assert_close(loss_got, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(acc_got, acc_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h1.grad, h2.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w1.grad, w2.grad, rtol=1e-5, atol=1e-5)

    all_ignored = torch.full_like(labels, -100)
    z_loss, z_acc = fused_masked_softcap_ce(h1.detach().requires_grad_(True), w1.detach(), all_ignored, softcap=30.0)
    assert z_loss.item() == 0.0 and z_acc.item() == 0.0


def test_is_zero_logits_to_keep_handles_tensors_and_bools():
    assert _is_zero_logits_to_keep(0)
    assert not _is_zero_logits_to_keep(1)
    assert not _is_zero_logits_to_keep(False)
    assert not _is_zero_logits_to_keep(True)
    assert not _is_zero_logits_to_keep(torch.tensor([0, 1]))
    assert not _is_zero_logits_to_keep(torch.tensor(0))


def test_cpu_fallbacks_for_rms_norm_and_sigmoid_gate():
    torch.manual_seed(2)
    x = torch.randn(2, 5, 64, dtype=torch.float32)
    w = torch.randn(64, dtype=torch.bfloat16)
    got = fused_rms_norm(x, w, 1e-6, out_dtype=torch.bfloat16)
    want = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(torch.bfloat16)
    assert got.dtype == torch.bfloat16
    torch.testing.assert_close(got, want, rtol=0, atol=0)

    a = torch.randn(2, 5, 64, dtype=torch.bfloat16)
    g = torch.randn(2, 5, 64, dtype=torch.bfloat16)
    torch.testing.assert_close(sigmoid_gate(a, g), (a.float() * torch.sigmoid(g.float())).to(torch.bfloat16))


def test_selective_gc_planner_regimes_and_disable():
    cfg = SimpleNamespace(
        hidden_size=2304,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        d_rel=16,
        rel_extent=1024,
        num_experts_per_tok=8,
        moe_intermediate_size=1152,
        vocab_size=201024,
        unpadded_vocab_size=200058,
    )
    model = nn.Module()
    model.config = cfg
    model.layers = nn.ModuleList([nn.Module() for _ in range(24)])
    for layer in model.layers:
        layer.gradient_checkpointing = True
    model.trainable = nn.Parameter(torch.zeros(7_700_000 // 1000, dtype=torch.bfloat16))
    model._inkling2_trainable_bytes = 15_400_000
    model.train()

    # 48 logical calls matching Inkling-2-Mini (6 prelude + 3*12 core + 6 coda; full at 5, 11, 17, 23).
    call_specs = []
    for i in range(6):
        call_specs.append((i in (5, 11, 17, 23), False))
    for p in range(3):
        for i in range(6, 18):
            call_specs.append((i in (5, 11, 17, 23), p > 0))
    for i in range(18, 24):
        call_specs.append((i in (5, 11, 17, 23), False))
    assert len(call_specs) == 48

    total_mem = int(79.2 * (1024**3))
    weights_mem = int(49.2 * (1024**3))
    props = SimpleNamespace(total_memory=total_mem)
    dev = torch.device("cpu")
    with (
        mock.patch.object(torch.cuda, "get_device_properties", return_value=props),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=weights_mem),
    ):
        plan_1k = _plan_inkling2_selective_gc(model, call_specs, 1024, dev)
        assert all(m == "none" for m in plan_1k), f"1k should uncheckpoint all 48 calls: {set(plan_1k)}"

        plan_4k = _plan_inkling2_selective_gc(model, call_specs, 4096, dev)
        n_full_ckpt_4k = sum(1 for m in plan_4k if m in ("full", "offload"))
        assert n_full_ckpt_4k == 0, f"4k should keep all MoE sublayers uncheckpointed: {plan_4k}"
        # At seq <= 4 * rel_extent, weight-read-bound MoEs stay uncheckpointed ahead of loop attention.
        assert all(m in ("none", "attn_only") for m in plan_4k), f"unexpected 4k modes: {set(plan_4k)}"

        plan_8k = _plan_inkling2_selective_gc(model, call_specs, 8192, dev, seq_len=8192)
        for (is_full, _), m in zip(call_specs, plan_8k, strict=True):
            if is_full:
                assert m in ("none", "moe_only"), f"full-attn should uncheckpoint first at 8k: {m}"

        plan_32k = _plan_inkling2_selective_gc(model, call_specs, 32768, dev)
        assert sum(1 for m in plan_32k if m == "full") >= 36, f"32k should full-ckpt most calls: {plan_32k}"
        assert all(m in ("full", "attn_only", "moe_only", "none", "offload") for m in plan_32k)

        plan_96k = _plan_inkling2_selective_gc(model, call_specs, 98304, dev)
        assert any(m == "offload" for m in plan_96k), f"96k should trigger async pinned CPU offload: {set(plan_96k)}"

        # Disabling GC immediately returns all 'none' without stale state.
        for layer in model.layers:
            layer.gradient_checkpointing = False
        assert _plan_inkling2_selective_gc(model, call_specs, 32768, dev) == ["none"] * 48


def test_message_gate_guard_refuses_peft_wrapped_projections():
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    wrapped = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=r".*_message_gate\.forget_gate_proj"))
    gates = [m for n, m in wrapped.named_modules() if n.endswith("q_message_gate")]
    assert gates
    h = torch.zeros(1, 4, TINY_INKLING2_LOOP_TEXT["hidden_size"])
    assert not _can_fuse_message_gate(gates[0], h, h)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

