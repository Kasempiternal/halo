"""CPU unit tests for Inkling 2 / Inkling-2-Mini kernel additions, softcapped SwiGLU latch, honest GC planner,
PEFT message-gate guard, grouped_mm frozen save guard, unaligned masked softcap CE, SM90 bank unpack/move safety,
deterministic gates, and 1-GPU CUDA graph edge-case guards."""

from __future__ import annotations

import functools
import gc
from pathlib import Path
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
from halo.kernels.inkling2_attention import _cached_doc_end
from halo.kernels.lowp.frozen_bank import FrozenExpertBank
from halo.kernels.lowp.sm90_lowp_grouped_mm import (
    _SM90_LAYOUT_TAG,
    is_sm90_prepacked,
    supports_sm90_lowp_grouped_mm,
    unpack_sm90_bank_slice,
)
from halo.kernels.moe_route_sort import _CountingSort
from halo.kernels.sm90_inkling2_fa3 import get_fa3_ext, supports_sm90_fa3_rel_attn
from halo.kernels.sm90_inkling2_fused import get_fused_ext
from halo.kernels.softcap_cross_entropy import fused_masked_softcap_ce
from halo.models.families import inkling2 as ink2_mod
from halo.models.families.inkling2 import (
    _can_fuse_message_gate,
    _is_zero_logits_to_keep,
    _plan_inkling2_gc,
    _run_loop_backbone_body,
    apply_inkling2_patches,
    inkling2_cuda_graph_enabled,
)
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages, pack_sm90_tensors_torch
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

        w_pack, s_pack = pack_sm90_tensors_torch(w_raw, s_raw, fmt)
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


def _clone_tiny_inkling2_loop(
    *,
    dtype: torch.dtype = torch.float32,
    with_peft: bool = False,
    lora_dropout: float = 0.0,
) -> tuple[nn.Module, nn.Module]:
    """Build two identical tiny Inkling-2-Mini text backbones with excited message gates for exact parity testing."""
    torch.manual_seed(17)
    m_ref = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(dtype=dtype).train()
    excite_messages(m_ref)
    if with_peft:
        lora_cfg = LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=lora_dropout,
            target_modules=r".*self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        )
        m_ref = get_peft_model(m_ref, lora_cfg).train()
    torch.manual_seed(17)
    m_got = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(dtype=dtype).train()
    excite_messages(m_got)
    if with_peft:
        m_got = get_peft_model(m_got, lora_cfg).train()
    m_got.load_state_dict(m_ref.state_dict())
    if with_peft:
        m_ref.enable_input_require_grads()
        m_got.enable_input_require_grads()
    return m_ref, m_got


def _extract_text_model(model: nn.Module) -> nn.Module:
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model.model
    return model.model


@pytest.mark.parametrize("use_reentrant", [False, True], ids=["non_reentrant", "reentrant"])
@pytest.mark.parametrize("with_peft", [False, True], ids=["full_ft", "peft_lora_dropout"])
def test_hoisted_pure_functional_message_pass_honest_gc_parity(use_reentrant: bool, with_peft: bool):
    """Verify pass-level immutable ``normed_prev`` precompute under 100% honest full GC across ``use_reentrant`` modes,
    ``has_dropout`` (``lora_dropout=0.1``), ``ga=2``, and real ``get_peft_model`` against unpatched upstream."""
    apply_inkling2_patches()
    lora_dropout = 0.1 if with_peft else 0.0
    m_ref, m_got = _clone_tiny_inkling2_loop(dtype=torch.float32, with_peft=with_peft, lora_dropout=lora_dropout)
    text_ref = _extract_text_model(m_ref)
    text_got = _extract_text_model(m_got)
    cfg = text_got.config
    n_core = cfg.loop_layer_index_end - cfg.loop_layer_index_start
    total_calls = cfg.loop_layer_index_start + cfg.loop_num_passes * n_core + (cfg.num_hidden_layers - cfg.loop_layer_index_end)

    # Track exact ckpt invocations (proving 100% honest full GC) and message_input.norm invocations (proving hoisting).
    ckpt_calls = 0
    raw_ckpt = scoped_checkpoint_func(
        functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=use_reentrant, preserve_rng_state=with_peft)
    )

    @functools.wraps(raw_ckpt)
    def counting_ckpt(fn, *args, **kwargs):
        nonlocal ckpt_calls
        ckpt_calls += 1
        return raw_ckpt(fn, *args, **kwargs)

    msg_norm_calls = 0
    orig_norm_fwd = text_got.message_input.norm.forward

    def counting_msg_norm(*args, **kwargs):
        nonlocal msg_norm_calls
        msg_norm_calls += 1
        return orig_norm_fwd(*args, **kwargs)

    text_got.message_input.norm.forward = counting_msg_norm

    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    ga = 2
    batches = [
        torch.randint(3, vocab, (2, 12), generator=torch.Generator().manual_seed(100 + mb))
        for mb in range(ga)
    ]

    emb_hooks = getattr(text_got.embed_tokens, "_forward_hooks", None)
    has_peft_hook = bool(emb_hooks) and any(
        getattr(hk, "__name__", "") in ink2_mod._EMBED_INPUT_GRAD_HOOK_NAMES for hk in emb_hooks.values()
    )

    for mb, input_ids in enumerate(batches):
        # Reference: unpatched upstream forward (no GC, no hoisting).
        torch.manual_seed(500 + mb)
        out_ref = text_ref(input_ids=input_ids, use_cache=False).last_hidden_state
        (out_ref.square().mean() / ga).backward()

        # Candidate: _run_loop_backbone_body with 100% honest full GC + pass-precomputed immutable normed_prev.
        torch.manual_seed(500 + mb)
        out_got = _run_loop_backbone_body(
            text_got,
            input_ids,
            None,
            None,
            None,
            attention_mask=None,
            dict_masks=False,
            use_fast_masks=False,
            plan=["full"] * total_calls,
            offload_boxes=None,
            grad_anchor=None,
            ckpt_fn=counting_ckpt,
            emb_hooks=emb_hooks,
            has_peft_req_grad_hook=has_peft_hook,
            seq_len=input_ids.shape[1],
            dtype=torch.float32,
            device=input_ids.device,
        )
        (out_got.square().mean() / ga).backward()

        torch.testing.assert_close(out_got.detach(), out_ref.detach(), rtol=1e-5, atol=1e-5)

    assert ckpt_calls == total_calls * ga, f"expected {total_calls * ga} full-layer ckpt calls, got {ckpt_calls}"
    assert msg_norm_calls == (cfg.loop_num_passes - 1) * ga, (
        f"expected {(cfg.loop_num_passes - 1) * ga} pass-hoisted msg_norm calls, got {msg_norm_calls}"
    )

    ref_grads = {n: p.grad for n, p in text_ref.named_parameters() if p.requires_grad}
    got_grads = {n: p.grad for n, p in text_got.named_parameters() if p.requires_grad}
    assert ref_grads.keys() == got_grads.keys() and ref_grads
    for name, g_ref in ref_grads.items():
        g_got = got_grads[name]
        assert g_ref is not None and g_got is not None, f"missing grad on {name}"
        torch.testing.assert_close(g_got, g_ref, rtol=1e-5, atol=1e-5, msg=f"grad mismatch on {name}")


@pytest.mark.parametrize("use_reentrant", [False, True], ids=["non_reentrant", "reentrant"])
@pytest.mark.parametrize("mixed_gc", [False, True], ids=["all_full_gc", "mixed_gc"])
def test_sm90_hoisted_zerom_message_pass_honest_gc_lifecycle_and_parity(use_reentrant: bool, mixed_gc: bool):
    """Prove the exact ``(ptok, pstate)`` hoisted zero-``m`` autograd contract inside ``_run_loop_backbone_body``
    under honest full GC (and mixed GC), ``use_reentrant in {False, True}``, ``ga=2``, and PEFT LoRA:
    1. Forward & GC recompute never mutate ``pstate``.
    2. Backward runs all gates in strict reverse order before ``_MessagePassBegin.backward`` finalizes & clears.
    3. Forward outputs and all parameter gradients match unhoisted honest GC."""
    apply_inkling2_patches()
    m_ref, m_got = _clone_tiny_inkling2_loop(dtype=torch.bfloat16, with_peft=True, lora_dropout=0.0)
    text_ref = _extract_text_model(m_ref)
    text_got = _extract_text_model(m_got)
    cfg = text_got.config
    n_core = cfg.loop_layer_index_end - cfg.loop_layer_index_start
    total_calls = cfg.loop_layer_index_start + cfg.loop_num_passes * n_core + (cfg.num_hidden_layers - cfg.loop_layer_index_end)

    # Pure-PyTorch autograd-faithful mirror of _HoistedMsgPassState + _MessagePassBegin + _ZeroMMessageGate*.
    all_states: list[object] = []

    class _MockPassState:
        def __init__(self, msg_mod: nn.Module, normed_prev: torch.Tensor):
            self.msg_mod = msg_mod
            self.normed_prev = normed_prev.detach()
            self.du_acc: torch.Tensor | None = None
            self.started = False
            self.bwd_order: list[int | str] = []
            self.fwd_mutations = 0

    class _MockPassBegin(torch.autograd.Function):
        @staticmethod
        def forward(ctx, msg_mod, box, *xs):
            with torch.enable_grad():
                xs_det = tuple(x.detach().requires_grad_(True) for x in xs)
                normed = ink2_mod._precompute_normed_message_states(msg_mod, xs_det[:-1], xs_det[-1])
            st = _MockPassState(msg_mod, normed)
            box[0] = st
            ctx.state = st
            ctx.xs_det = xs_det
            ctx.normed = normed
            return torch.empty((1,), device=xs[0].device, dtype=torch.float32)

        @staticmethod
        def backward(ctx, _gtok):
            st: _MockPassState = ctx.state
            st.bwd_order.append("BEGIN")
            assert st.du_acc is not None
            dxs = torch.autograd.grad(ctx.normed, ctx.xs_det, st.du_acc, allow_unused=True)
            st.du_acc = None
            st.started = False
            return (None, None, *dxs)

    class _MockZeroMGate(torch.autograd.Function):
        @staticmethod
        def forward(ctx, h, tok, st: _MockPassState, g_idx: int, gate_mod: nn.Module, ln_mod: nn.Module):
            before = (st.started, st.du_acc is not None, len(st.bwd_order))
            loop_layer_idx, slot = divmod(g_idx, 4)
            with torch.no_grad():
                msg = ink2_mod._message_attention_from_normed(st.msg_mod, st.normed_prev, loop_layer_idx)[slot]
                out = ink2_mod._message_gate_rms_norm_forward(gate_mod, h, msg, ln_mod, torch.bfloat16)
            if (st.started, st.du_acc is not None, len(st.bwd_order)) != before:
                st.fwd_mutations += 1
            ctx.save_for_backward(h)
            ctx.state = st
            ctx.g_idx = g_idx
            ctx.gate_mod = gate_mod
            ctx.ln_mod = ln_mod
            return out

        @staticmethod
        def backward(ctx, dy):
            (h,) = ctx.saved_tensors
            st: _MockPassState = ctx.state
            st.bwd_order.append(ctx.g_idx)
            loop_layer_idx, slot = divmod(ctx.g_idx, 4)
            with torch.enable_grad():
                h_d = h.detach().requires_grad_(True)
                u_d = st.normed_prev.detach().requires_grad_(True)
                msg = ink2_mod._message_attention_from_normed(st.msg_mod, u_d, loop_layer_idx)[slot]
                out = ink2_mod._message_gate_rms_norm_forward(ctx.gate_mod, h_d, msg, ctx.ln_mod, torch.bfloat16)
                dh, du = torch.autograd.grad(out, (h_d, u_d), dy)
            if st.du_acc is None:
                st.du_acc = du.clone()
                st.started = True
            else:
                st.du_acc.add_(du)
            gtok = torch.zeros((1,), device=dy.device, dtype=torch.float32) if ctx.needs_input_grad[1] else None
            return (dh if ctx.needs_input_grad[0] else None), gtok, None, None, None, None

    def _mock_begin(msg_mod, _core_layers, prev_blocks, prev_hidden):
        box = [None]
        tok = _MockPassBegin.apply(msg_mod, box, *prev_blocks, prev_hidden)
        all_states.append(box[0])
        return tok, box[0]

    def _mock_single(gate_mod, h, ln_mod, ptok, pstate, g_idx):
        return _MockZeroMGate.apply(h, ptok, pstate, g_idx, gate_mod, ln_mod)

    def _mock_qkv(layer, h, ln_mod, ptok, pstate, g_base):
        return (
            _MockZeroMGate.apply(h, ptok, pstate, g_base, layer.q_message_gate, ln_mod),
            _MockZeroMGate.apply(h, ptok, pstate, g_base + 1, layer.k_message_gate, ln_mod),
            _MockZeroMGate.apply(h, ptok, pstate, g_base + 2, layer.v_message_gate, ln_mod),
        )

    def _mock_full_qkv(layer, qh, kh, vh, ptok, pstate, g_base):
        return (
            _MockZeroMGate.apply(qh, ptok, pstate, g_base, layer.q_message_gate, layer.q_input_layernorm),
            _MockZeroMGate.apply(kh, ptok, pstate, g_base + 1, layer.k_message_gate, layer.k_input_layernorm),
            _MockZeroMGate.apply(vh, ptok, pstate, g_base + 2, layer.v_message_gate, layer.v_input_layernorm),
        )

    plan = [
        ("full" if (not mixed_gc or idx % 2 == 0) else "none")
        for idx in range(total_calls)
    ]
    ckpt_calls = 0
    raw_ckpt = scoped_checkpoint_func(
        functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=use_reentrant, preserve_rng_state=False)
    )

    @functools.wraps(raw_ckpt)
    def counting_ckpt(fn, *args, **kwargs):
        nonlocal ckpt_calls
        ckpt_calls += 1
        return raw_ckpt(fn, *args, **kwargs)

    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    ga = 2
    batches = [torch.randint(3, vocab, (1, 10), generator=torch.Generator().manual_seed(200 + mb)) for mb in range(ga)]
    emb_hooks = getattr(text_got.embed_tokens, "_forward_hooks", None)
    has_peft_hook = bool(emb_hooks) and any(
        getattr(hk, "__name__", "") in ink2_mod._EMBED_INPUT_GRAD_HOOK_NAMES for hk in emb_hooks.values()
    )

    for input_ids in batches:
        # Reference: unhoisted honest GC through _run_loop_backbone_body.
        with mock.patch.object(ink2_mod, "can_hoist_message_pass", return_value=False):
            out_ref = _run_loop_backbone_body(
                text_ref,
                input_ids,
                None,
                None,
                None,
                attention_mask=None,
                dict_masks=False,
                use_fast_masks=False,
                plan=plan,
                offload_boxes=None,
                grad_anchor=None,
                ckpt_fn=raw_ckpt,
                emb_hooks=getattr(text_ref.embed_tokens, "_forward_hooks", None),
                has_peft_req_grad_hook=has_peft_hook,
                seq_len=input_ids.shape[1],
                dtype=torch.bfloat16,
                device=input_ids.device,
            )
            (out_ref.float().square().mean() / ga).backward()

        # Candidate: hoisted zero-m path under honest full/mixed GC.
        with (
            mock.patch.object(ink2_mod, "can_hoist_message_pass", return_value=True),
            mock.patch.object(ink2_mod, "begin_hoisted_message_pass", side_effect=_mock_begin),
            mock.patch.object(ink2_mod, "run_zerom_message_gate_single", side_effect=_mock_single),
            mock.patch.object(ink2_mod, "run_zerom_message_gate_qkv", side_effect=_mock_qkv),
            mock.patch.object(ink2_mod, "run_zerom_message_gate_full_qkv", side_effect=_mock_full_qkv),
        ):
            out_got = _run_loop_backbone_body(
                text_got,
                input_ids,
                None,
                None,
                None,
                attention_mask=None,
                dict_masks=False,
                use_fast_masks=False,
                plan=plan,
                offload_boxes=None,
                grad_anchor=None,
                ckpt_fn=counting_ckpt,
                emb_hooks=emb_hooks,
                has_peft_req_grad_hook=has_peft_hook,
                seq_len=input_ids.shape[1],
                dtype=torch.bfloat16,
                device=input_ids.device,
            )
            # Before backward starts, no pass state may have allocated backward buffers or mutated started.
            for st in all_states[-(cfg.loop_num_passes - 1) :]:
                assert not st.started and st.du_acc is None
            (out_got.float().square().mean() / ga).backward()

        torch.testing.assert_close(out_got.detach(), out_ref.detach(), rtol=0, atol=0)

    expected_ckpts = sum(1 for m in plan if m == "full") * ga
    assert ckpt_calls == expected_ckpts, f"expected {expected_ckpts} ckpt calls, got {ckpt_calls}"
    assert len(all_states) == (cfg.loop_num_passes - 1) * ga
    for st in all_states:
        assert st.fwd_mutations == 0, "pstate mutated during forward or GC recomputation!"
        assert st.du_acc is None and not st.started, "pstate backward buffers not released!"
        assert st.bwd_order[-1] == "BEGIN", f"_MessagePassBegin.backward did not run last: {st.bwd_order}"
        # Every gate index 0 .. 4*n_core - 1 ran exactly once before BEGIN, in descending layer order.
        gate_order = st.bwd_order[:-1]
        assert sorted(gate_order) == list(range(4 * n_core))
        layer_order = [g // 4 for g in gate_order]
        assert layer_order == sorted(layer_order, reverse=True), f"layers ran out of order: {layer_order}"

    for (name, p_ref), (_, p_got) in zip(m_ref.named_parameters(), m_got.named_parameters(), strict=True):
        if not p_ref.requires_grad:
            continue
        assert p_ref.grad is not None and p_got.grad is not None, f"missing grad on {name}"
        torch.testing.assert_close(p_got.grad, p_ref.grad, rtol=1e-2, atol=1e-2, msg=f"bf16 grad mismatch on {name}")


def test_honest_gc_planner_h100_80gb_with_hoisted_pass_budget():
    """Verify H100 80 GiB planning accounts for hoisted pass buffers and keeps 100% honest GC (never 'none')."""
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
        loop_num_passes=3,
    )
    model = nn.Module()
    model.config = cfg
    model.layers = nn.ModuleList([nn.Module() for _ in range(24)])
    for layer in model.layers:
        layer.gradient_checkpointing = True
    model._inkling2_trainable_bytes = 15_400_000
    model.train()

    call_gc_flags = [True] * 48
    total_mem = int(79.2 * (1024**3))
    weights_mem = int(24.0 * (1024**3))  # Frozen NVFP4/MXFP8 Inkling-2-Mini footprint
    props = SimpleNamespace(total_memory=total_mem)
    dev = torch.device("cpu")
    with (
        mock.patch.object(torch.cuda, "get_device_properties", return_value=props),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=weights_mem),
    ):
        for tokens in (1024, 4096, 16384, 32768):
            plan = _plan_inkling2_gc(model, call_gc_flags, tokens, dev)
            assert plan == ["full"] * 48, f"H100 80GB should stay full GC at tokens={tokens}, got {set(plan)}"
        plan_extreme = _plan_inkling2_gc(model, call_gc_flags, 131072, dev)
        assert all(m in ("full", "offload") for m in plan_extreme)
        assert any(m == "offload" for m in plan_extreme)


def test_gap1_empty_shape_and_allocator_aware_vram_guards():
    """Verify B=0 FA3 guard, T=0 _cached_doc_end guard, n_rows=0 _CountingSort guard, and allocator-aware VRAM check."""
    # 1. SM90 FA3 rejects B=0 cleanly and .cu guards all B/S<=0 entrypoints.
    fake_cuda = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, requires_grad=False, device=torch.device("cuda:0"))

    def mk(shape):
        return SimpleNamespace(shape=shape, ndim=len(shape), data_ptr=lambda: 0x10000, **fake_cuda.__dict__)

    assert not supports_sm90_fa3_rel_attn(
        mk((0, 24, 16, 128)), mk((0, 8, 16, 128)), mk((0, 8, 16, 128)),
        mk((0, 16, 24, 16)), mk((16, 64)), mk((0, 24, 16)),
    )
    fa3_cu = (Path(__file__).resolve().parents[3] / "halo" / "kernels" / "sm90_inkling2_fa3.cu").read_text(encoding="utf-8")
    assert fa3_cu.count("if (B <= 0 || S <= 0) return;") >= 3

    # 2. _cached_doc_end handles seq_len=0 without IndexError.
    pos = torch.empty((1, 0), dtype=torch.long)
    de = _cached_doc_end(pos, 2, 0, torch.device("cpu"))
    assert de is not None and de.shape == (2, 0) and de.dtype == torch.int32

    # 3. _CountingSort handles n_rows=0 without launching 0-grid Triton kernels.
    w = torch.empty((0, 2), dtype=torch.float32, requires_grad=True)
    e = torch.empty((0, 2), dtype=torch.int64)
    st_idx, sw, se, offs, inv_map = _CountingSort.apply(w, e, 4, None)
    assert st_idx.shape == (0,) and sw.shape == (0,) and se.shape == (0,)
    assert offs.tolist() == [0, 0, 0, 0] and inv_map.shape == (0, 2)
    sw.sum().backward()
    assert w.grad is not None and w.grad.shape == (0, 2)

    # 4. Allocator-aware free VRAM check respects external GPU pressure without double-counting reserved cache.
    cfg = SimpleNamespace(
        hidden_size=2304, num_attention_heads=24, num_key_value_heads=8, head_dim=128,
        d_rel=16, rel_extent=1024, num_experts_per_tok=8, moe_intermediate_size=1152,
        vocab_size=201024, unpadded_vocab_size=200058, loop_num_passes=3,
    )
    model = nn.Module()
    model.config = cfg
    model.layers = nn.ModuleList([nn.Module() for _ in range(24)])
    model._inkling2_trainable_bytes = 15_400_000
    model.train()
    props = SimpleNamespace(total_memory=int(80 * (1024**3)))
    cuda_dev = torch.device("cuda:0")
    with (
        mock.patch.object(torch.cuda, "get_device_properties", return_value=props),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=int(24 * (1024**3))),
        mock.patch.object(torch.cuda, "memory_reserved", return_value=int(34 * (1024**3))),
        mock.patch.object(torch.cuda, "mem_get_info", return_value=(int(50 * (1024**3)), int(80 * (1024**3)))),
    ):
        assert _plan_inkling2_gc(model, [True] * 48, 4096, cuda_dev) == ["full"] * 48
    with (
        mock.patch.object(torch.cuda, "get_device_properties", return_value=props),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=int(24 * (1024**3))),
        mock.patch.object(torch.cuda, "memory_reserved", return_value=int(25 * (1024**3))),
        mock.patch.object(torch.cuda, "mem_get_info", return_value=(int(1 * (1024**3)), int(80 * (1024**3)))),
    ):
        plan_tight = _plan_inkling2_gc(model, [True] * 48, 4096, cuda_dev)
        assert any(m == "offload" for m in plan_tight)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

