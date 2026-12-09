"""CPU unit tests for Inkling 2 / Inkling-2-Mini kernel additions, softcapped SwiGLU latch, honest GC planner,
PEFT message-gate guard, grouped_mm frozen save guard, unaligned masked softcap CE, SM90 bank unpack/move safety,
deterministic gates, and 1-GPU CUDA graph edge-case guards."""

from __future__ import annotations

import gc
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels.fused_glu import GluCombine, softcapped_silu_mul_eager
from halo.kernels.inkling2 import fused_rms_norm, sigmoid_gate
from halo.kernels.lowp.frozen_bank import FrozenExpertBank
from halo.kernels.lowp.sm90_lowp_grouped_mm import (
    _SM90_LAYOUT_TAG,
    _pack_sm90_tensors_torch,
    is_sm90_prepacked,
    supports_sm90_lowp_grouped_mm,
    unpack_sm90_bank_slice,
)
from halo.kernels.sm90_inkling2_fa3 import get_fa3_ext
from halo.kernels.sm90_inkling2_fused import get_fused_ext
from halo.kernels.softcap_cross_entropy import fused_masked_softcap_ce
from halo.models.families import inkling2 as ink2_mod
from halo.models.families.inkling2 import (
    _can_fuse_message_gate,
    _is_zero_logits_to_keep,
    _plan_inkling2_gc,
    apply_inkling2_patches,
    inkling2_cuda_graph_enabled,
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


def test_honest_gc_planner_always_checkpoints_enabled_layers():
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

    call_gc_flags = [True] * 48
    total_mem = int(79.2 * (1024**3))
    weights_mem = int(49.2 * (1024**3))
    props = SimpleNamespace(total_memory=total_mem)
    dev = torch.device("cpu")
    with (
        mock.patch.object(torch.cuda, "get_device_properties", return_value=props),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=weights_mem),
    ):
        for tokens in (1024, 4096, 8192, 32768):
            plan = _plan_inkling2_gc(model, call_gc_flags, tokens, dev)
            assert len(plan) == 48
            assert all(m in ("full", "offload") for m in plan), f"tokens={tokens} skipped GC: {set(plan)}"

        plan_1k = _plan_inkling2_gc(model, call_gc_flags, 1024, dev)
        assert plan_1k == ["full"] * 48

        plan_96k = _plan_inkling2_gc(model, call_gc_flags, 98304, dev)
        assert all(m in ("full", "offload") for m in plan_96k)
        assert any(m == "offload" for m in plan_96k), f"96k should trigger pinned offload on top of full GC: {set(plan_96k)}"

        # Disabling GC (or eval / no_grad) returns all 'none'.
        assert _plan_inkling2_gc(model, [False] * 48, 32768, dev) == ["none"] * 48
        model.eval()
        assert _plan_inkling2_gc(model, call_gc_flags, 1024, dev) == ["none"] * 48
        model.train()
        with torch.no_grad():
            assert _plan_inkling2_gc(model, call_gc_flags, 1024, dev) == ["none"] * 48


def test_sm90_bank_torch_unpack_bijection_and_module_move_safety(monkeypatch):
    """Verify bit-exact NVFP4/MXFP8 pack<->unpack on CPU, env-independent unpack, and EPFrozenBankMixin._apply safety."""
    torch.manual_seed(7)
    for fmt, data_shape, scale_shape, data_dtype, scale_dtype in (
        ("nvfp4", (2, 128, 64), (2, 128, 8), torch.uint8, torch.float8_e4m3fn),
        ("mxfp8", (2, 128, 128), (2, 128, 4), torch.float8_e4m3fn, torch.uint8),
    ):
        w_raw = torch.randint(0, 256, data_shape, dtype=torch.uint8).view(data_dtype)
        s_raw = torch.randint(0, 256, scale_shape, dtype=torch.uint8).view(scale_dtype)
        gs = torch.ones((2,), dtype=torch.float32) if fmt == "nvfp4" else None

        w_pack, s_pack = _pack_sm90_tensors_torch(w_raw, s_raw, fmt)
        assert not torch.equal(w_pack.view(torch.uint8), w_raw.view(torch.uint8))

        bank = FrozenExpertBank(fmt, w_pack.clone(), s_pack.clone(), gs)
        bank.data._halo_sm90_layout = _SM90_LAYOUT_TAG  # type: ignore[attr-defined]
        assert is_sm90_prepacked(bank)

        # Unpack must work even when HALO_SM90_LOWP_GROUPED_MM=0 and on CPU.
        monkeypatch.setenv("HALO_SM90_LOWP_GROUPED_MM", "0")
        w_unp, s_unp = unpack_sm90_bank_slice(bank, 0, 2)
        assert torch.equal(w_unp.view(torch.uint8), w_raw.view(torch.uint8))
        assert torch.equal(s_unp.view(torch.uint8), s_raw.view(torch.uint8))

        # EPFrozenBankMixin._apply (e.g. model.cpu() / model.to()) unpacks in-place rather than silently dropping tag.
        class _DummyBankMod(EPFrozenBankMixin, nn.Module):
            def __init__(self):
                super().__init__()
                self._frozen_formats = {"gate_up_proj": fmt}
                self.register_buffer("gate_up_proj_frozen_data", w_pack.clone(), persistent=False)
                self.register_buffer("gate_up_proj_frozen_scales", s_pack.clone(), persistent=False)
                if gs is not None:
                    self.register_buffer("gate_up_proj_frozen_global", gs.clone(), persistent=False)

        mod = _DummyBankMod()
        mod._buffers["gate_up_proj_frozen_data"]._halo_sm90_layout = _SM90_LAYOUT_TAG  # type: ignore[attr-defined]
        assert is_sm90_prepacked(mod.build_frozen_bank("gate_up_proj"))
        mod.to(device=torch.device("cpu"))
        moved_bank = mod.build_frozen_bank("gate_up_proj")
        assert not is_sm90_prepacked(moved_bank)
        assert torch.equal(moved_bank.data.view(torch.uint8), w_raw.view(torch.uint8))
        assert torch.equal(moved_bank.scales.view(torch.uint8), s_raw.view(torch.uint8))


def test_deterministic_mode_and_cuda_graph_edge_case_guards(monkeypatch):
    """Verify deterministic gates + all 4 CUDA-graph edge-case guards on CPU."""
    monkeypatch.setenv("HALO_INKLING2_CUDA_GRAPH", "1")
    monkeypatch.setenv("HALO_SM90_LOWP_GROUPED_MM", "1")
    monkeypatch.setenv("HALO_SM90_INKLING2_FA3", "1")
    monkeypatch.setenv("HALO_SM90_INKLING2_FUSED", "1")
    monkeypatch.setenv("WORLD_SIZE", "1")
    assert inkling2_cuda_graph_enabled()

    with mock.patch.object(torch, "are_deterministic_algorithms_enabled", return_value=True):
        assert not inkling2_cuda_graph_enabled()
        assert get_fa3_ext() is None
        assert get_fused_ext() is None
        dummy_bank = FrozenExpertBank(
            "mxfp8",
            torch.zeros((2, 128, 128), dtype=torch.uint8).view(torch.float8_e4m3fn),
            torch.zeros((2, 128, 4), dtype=torch.uint8),
            None,
        )
        assert not supports_sm90_lowp_grouped_mm(torch.zeros((4, 128), dtype=torch.bfloat16), dummy_bank, torch.zeros(2))

    # Build lightweight module to exercise hook, PEFT, pending_backward, weakref, and clone guards.
    class _FakeTextModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(16, 8)
            self.layers = nn.ModuleList([nn.Linear(8, 8, bias=False)])
            self.norm = nn.LayerNorm(8)
            self._adapters = ["default"]
            self.disable_adapters = False
            self.merged = False

        def active_adapters(self):
            return list(self._adapters)

    m = _FakeTextModel()
    for p in m.parameters():
        p.requires_grad_(False)
    p0 = m.layers[0].weight
    p0.requires_grad_(True)

    # Whitelisted embed_tokens hooks (singular & plural) pass; other submodule hooks and param hooks fail.
    def make_inputs_require_grad(_mod, _inp, out):
        return out

    def make_inputs_require_grads(_mod, _inp, out):
        return out

    for fn in (make_inputs_require_grad, make_inputs_require_grads):
        h = m.embed_tokens.register_forward_hook(fn)
        assert not ink2_mod._has_disallowed_module_hooks(m.embed_tokens, allow_embed_input_grad_hook=True)
        assert ink2_mod._has_disallowed_module_hooks(m.embed_tokens, allow_embed_input_grad_hook=False)
        h.remove()
    h_pre = m.norm.register_full_backward_pre_hook(lambda _mod, g: g)
    assert ink2_mod._has_disallowed_module_hooks(m.norm, allow_embed_input_grad_hook=False)
    h_pre.remove()

    hp = p0.register_hook(lambda g: g)
    assert ink2_mod._param_has_hooks(p0)
    hp.remove()
    hp2 = p0.register_post_accumulate_grad_hook(lambda _p: None)
    assert ink2_mod._param_has_hooks(p0)
    hp2.remove()

    class _DummyGraph:
        def __init__(self):
            self.replays = 0

        def replay(self):
            self.replays += 1

    fwd_g, bwd_g = _DummyGraph(), _DummyGraph()
    peft_mods = ink2_mod._collect_peft_modules(m)
    s_out = torch.ones((1, 4, 8), dtype=torch.float32)
    s_grad_flat = torch.ones((p0.numel(),), dtype=torch.float32)
    entry = ink2_mod._CUDAGraphEntry(
        key=("k",),
        pool=object(),
        g_fwd=fwd_g,
        g_bwd=bwd_g,
        s_ids=torch.zeros((1, 4), dtype=torch.long),
        s_emb=None,
        s_vk=None,
        s_pos=None,
        s_out=s_out,
        s_dh=torch.zeros((1, 4, 8), dtype=torch.float32),
        trainable=(p0,),
        s_grad_flat=s_grad_flat,
        grad_slices=((0, p0.numel(), p0.shape),),
        s_grads=(s_grad_flat.view(p0.shape),),
        peft_modules=peft_mods,
        peft_state=ink2_mod._peft_state_snapshot(peft_mods),
    )
    assert entry.is_valid(m)

    # Unfreezing a param, toggling callable PEFT adapters, or attaching a param hook invalidates replay.
    m.norm.weight.requires_grad_(True)
    assert not entry.is_valid(m)
    m.norm.weight.requires_grad_(False)
    assert entry.is_valid(m)
    m._adapters = ["other"]
    assert not entry.is_valid(m)
    m._adapters = ["default"]
    m.disable_adapters = True
    assert not entry.is_valid(m)
    m.disable_adapters = False
    assert entry.is_valid(m)

    # _GraphedBackboneFn clones s_out (no aliasing), sets pending_backward, and clears on backward or GC drop.
    inp = torch.zeros((1, 4), dtype=torch.long)
    out1 = ink2_mod._GraphedBackboneFn.apply(entry, inp, None, None, None, p0)
    assert out1.data_ptr() != s_out.data_ptr()
    assert entry.pending_backward is True
    loss1 = out1.sum()
    del out1
    gc.collect()
    assert entry.pending_backward is True
    loss1.backward()
    assert bwd_g.replays == 1
    assert entry.pending_backward is False
    assert p0.grad is not None and torch.all(p0.grad == 1.0)

    # Skipped backward cleans up pending_backward via weakref.finalize on ctx token.
    out2 = ink2_mod._GraphedBackboneFn.apply(entry, inp, None, None, None, p0)
    assert entry.pending_backward is True
    del out2
    gc.collect()
    assert entry.pending_backward is False

    # _release_cg_state respects pending_backward and releases cleanly once cleared.
    cg_state = {"entries": {("k",): entry}, "pool": entry.pool, "pool_tokens": 4}
    entry.pending_backward = True
    ink2_mod._release_cg_state(cg_state)
    assert cg_state["entries"]
    entry.pending_backward = False
    ink2_mod._release_cg_state(cg_state)
    assert not cg_state["entries"] and cg_state["pool"] is None

    # Post-capture submodule hook invalidates replay.
    h_late = m.norm.register_forward_hook(lambda _mod, _inp, out: out)
    assert not entry.is_valid(m)
    h_late.remove()
    assert entry.is_valid(m)

    # Real HF Inkling2LoopTextModel wrapped in PEFT get_peft_model must snapshot cleanly without raising PeftAdapterMixin ValueError.
    real_base = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    real_peft = get_peft_model(
        real_base,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=r".*self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear"),
    )
    text_mod = real_peft.base_model.model.model
    real_peft_mods = ink2_mod._collect_peft_modules(text_mod)
    assert real_peft_mods
    assert all(not isinstance(mod, type(text_mod)) for mod in real_peft_mods)
    snap0 = ink2_mod._peft_state_snapshot(real_peft_mods)
    assert len(snap0) == len(real_peft_mods)
    with real_peft.disable_adapter():
        snap_disabled = ink2_mod._peft_state_snapshot(real_peft_mods)
        assert snap_disabled != snap0
    assert ink2_mod._peft_state_snapshot(real_peft_mods) == snap0


def test_message_gate_guard_refuses_peft_wrapped_projections():
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    wrapped = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=r".*_message_gate\.forget_gate_proj"))
    gates = [m for n, m in wrapped.named_modules() if n.endswith("q_message_gate")]
    assert gates
    h = torch.zeros(1, 4, TINY_INKLING2_LOOP_TEXT["hidden_size"])
    assert not _can_fuse_message_gate(gates[0], h, h)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

