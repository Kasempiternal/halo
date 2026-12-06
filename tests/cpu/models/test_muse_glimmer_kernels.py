#!/usr/bin/env python
"""CPU contract tests for Muse Glimmer's fused kernels, masked softcapped head loss, and family patch guards."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_glimmer import (
    centered_rms_norm,
    centered_rms_norm_residual_add,
    centered_rms_norm_residual_pre_norm,
    fused_lora_linear,
    fused_shared_lora_2,
    fused_shared_lora_3,
    qk_norm_scale_rope,
    sigmoid_gate,
    weightless_rms_norm,
)
from halo.kernels.softcap_cross_entropy import fused_masked_softcap_ce
from halo.models.families import muse_glimmer as muse_glimmer_family


def test_centered_rmsnorm_and_residual_add_match_eager():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 32, requires_grad=True)
    res = torch.randn(2, 5, 32, requires_grad=True)
    w = nn.Parameter(torch.randn(32) * 0.1)

    x_ref = x.detach().clone().requires_grad_(True)
    res_ref = res.detach().clone().requires_grad_(True)
    w_ref = nn.Parameter(w.detach().clone())

    eps = 1e-5
    y_ref = res_ref + (x_ref * torch.rsqrt(x_ref.pow(2).mean(-1, keepdim=True) + eps)) * (1.0 + w_ref)
    y_ref.sum().backward()

    y_opt = centered_rms_norm_residual_add(x, res, w, eps)
    y_opt.sum().backward()

    torch.testing.assert_close(y_opt, y_ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(res.grad, res_ref.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(w.grad, w_ref.grad, atol=1e-6, rtol=1e-5)

    y_plain = centered_rms_norm(x.detach(), w.detach(), eps)
    torch.testing.assert_close(y_plain, y_ref.detach() - res_ref.detach(), atol=1e-6, rtol=1e-5)

    x2 = x.detach().clone().requires_grad_(True)
    res2 = res.detach().clone().requires_grad_(True)
    w_post = nn.Parameter(w.detach().clone())
    w_pre = nn.Parameter(torch.randn(32) * 0.1)
    x2_ref = x2.detach().clone().requires_grad_(True)
    res2_ref = res2.detach().clone().requires_grad_(True)
    w_post_ref = nn.Parameter(w_post.detach().clone())
    w_pre_ref = nn.Parameter(w_pre.detach().clone())

    rm_ref = res2_ref + centered_rms_norm(x2_ref, w_post_ref, eps)
    y2_ref = centered_rms_norm(rm_ref, w_pre_ref, 1e-6)
    (rm_ref * 0.3 + y2_ref * 0.7).sum().backward()

    rm_opt, y2_opt = centered_rms_norm_residual_pre_norm(x2, res2, w_post, w_pre, eps, 1e-6)
    (rm_opt * 0.3 + y2_opt * 0.7).sum().backward()

    torch.testing.assert_close(rm_opt, rm_ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(y2_opt, y2_ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(x2.grad, x2_ref.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(res2.grad, res2_ref.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(w_post.grad, w_post_ref.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(w_pre.grad, w_pre_ref.grad, atol=1e-6, rtol=1e-5)


def test_weightless_rmsnorm_qk_rope_and_sigmoid_gate_match_eager():
    torch.manual_seed(1)
    q = torch.randn(2, 6, 4, 16, requires_grad=True)
    q_ref = q.detach().clone().requires_grad_(True)
    cos = torch.randn(2, 6, 16)
    sin = torch.randn(2, 6, 16)

    out_rope = qk_norm_scale_rope(q, cos, sin, 1e-5, 3.87)
    out_rope.sum().backward()

    normed = weightless_rms_norm(q_ref, 1e-5).transpose(1, 2) * 3.87
    rot = torch.cat((-normed[..., 8:], normed[..., :8]), dim=-1)
    ref_rope = normed * cos.unsqueeze(1) + rot * sin.unsqueeze(1)
    ref_rope.sum().backward()

    torch.testing.assert_close(out_rope, ref_rope, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(q.grad, q_ref.grad, atol=1e-6, rtol=1e-5)

    out_nope = qk_norm_scale_rope(q.detach(), None, None, 1e-5, 1.0)
    torch.testing.assert_close(out_nope, weightless_rms_norm(q.detach(), 1e-5).transpose(1, 2), atol=1e-6, rtol=1e-5)

    a = torch.randn(2, 6, 32, requires_grad=True)
    g = torch.randn(2, 6, 32, requires_grad=True)
    a_ref, g_ref = a.detach().clone().requires_grad_(True), g.detach().clone().requires_grad_(True)
    sigmoid_gate(a, g).sum().backward()
    (a_ref * torch.sigmoid(g_ref)).sum().backward()
    torch.testing.assert_close(a.grad, a_ref.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(g.grad, g_ref.grad, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("frozen_head", [True, False], ids=["frozen_head", "trainable_head"])
@pytest.mark.parametrize("num_items", [None, 12], ids=["mean", "num_items"])
def test_masked_softcap_ce_matches_eager_and_handles_ignored_tokens(frozen_head, num_items):
    torch.manual_seed(2)
    hidden = torch.randn(2, 8, 24, requires_grad=True)
    weight = torch.randn(64, 24, requires_grad=not frozen_head)
    labels = torch.randint(0, 64, (2, 8))
    labels[:, :4] = -100

    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(not frozen_head)
    mult, cap = 0.196, 20.0

    logits = torch.tanh(F.linear(h_ref, w_ref) * mult / cap) * cap
    shift_logits = logits[:, :-1, :].reshape(-1, 64)
    shift_labels = labels[:, 1:].reshape(-1)
    if num_items is None:
        loss_ref = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="mean")
    else:
        loss_ref = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="sum") / num_items
    loss_ref.backward()

    loss_opt, acc_opt = fused_masked_softcap_ce(
        hidden, weight, labels, logit_scale=mult, softcap=cap, num_items_in_batch=num_items
    )
    loss_opt.backward()

    mask = shift_labels != -100
    acc_ref = (shift_logits.argmax(dim=-1)[mask] == shift_labels[mask]).float().mean()
    torch.testing.assert_close(loss_opt, loss_ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(acc_opt, acc_ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(hidden.grad, h_ref.grad, atol=1e-6, rtol=1e-5)
    if frozen_head:
        assert weight.grad is None
    else:
        torch.testing.assert_close(weight.grad, w_ref.grad, atol=1e-6, rtol=1e-5)


def test_masked_softcap_ce_handles_all_ignored_labels():
    hidden = torch.randn(1, 4, 16, requires_grad=True)
    weight = torch.randn(32, 16)
    labels = torch.full((1, 4), -100, dtype=torch.long)
    loss, acc = fused_masked_softcap_ce(hidden, weight, labels, logit_scale=0.196, softcap=20.0)
    loss.backward()
    assert loss.item() == 0.0 and acc.item() == 0.0
    assert torch.equal(hidden.grad, torch.zeros_like(hidden))


def test_fused_lora_linear_matches_peft_and_apply_patches_is_idempotent():
    torch.manual_seed(3)
    base = nn.Sequential(nn.Linear(16, 24, bias=False))
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["0"]))
    lora_mod = model.base_model.model[0]
    with torch.no_grad():
        lora_mod.lora_B["default"].weight.normal_(std=0.05)

    x = torch.randn(2, 5, 16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    out_ref = lora_mod(x_ref)
    out_opt = fused_lora_linear(
        x,
        lora_mod.get_base_layer().weight,
        lora_mod.lora_A["default"].weight,
        lora_mod.lora_B["default"].weight,
        float(lora_mod.scaling["default"]),
    )
    torch.testing.assert_close(out_opt, out_ref, atol=1e-6, rtol=1e-5)

    # On CPU, _extract_single_lora returns None (CUDA-only fast path).
    assert muse_glimmer_family._extract_single_lora(lora_mod, x) is None

    muse_glimmer_family.apply_muse_glimmer_patches()
    muse_glimmer_family.apply_muse_glimmer_patches()
    assert (
        muse_glimmer_family.muse_glimmer_modeling.MuseGlimmerTextCenteredRMSNorm.forward
        is muse_glimmer_family._centered_rms_norm_forward
    )


def test_selective_checkpointing_plan_stages_and_offload(monkeypatch):
    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.Module()
            self.input_layernorm.weight = nn.Parameter(torch.zeros(16))
            self.gradient_checkpointing = True
            self._gradient_checkpointing_func = lambda fn, *a, **kw: fn(*a, **kw)

    class _Model(nn.Module):
        def __init__(self, n_layers: int):
            super().__init__()
            self.config = type(
                "Cfg",
                (),
                {
                    "text_config": type(
                        "TCfg",
                        (),
                        {
                            "hidden_size": 6656,
                            "intermediate_size": 19968,
                            "num_attention_heads": 52,
                            "num_key_value_heads": 8,
                            "head_dim": 128,
                        },
                    )()
                },
            )()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([_Layer() for _ in range(n_layers)])

    total_h100 = 85_000_000_000
    alloc_steady = 63_800_000_000
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev: alloc_steady)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _dev: type("Props", (), {"total_memory": total_h100})()
    )

    m = _Model(52)
    m._muse_param_bytes = 60_000_000_000
    dev = torch.device("cpu")

    # 512 tokens: all 52 MLPs uncheckpointed, plus full-layer uncheckpointing at the tail, zero offload.
    muse_glimmer_family._plan_selective_checkpointing(m, 512, dev)
    layers = m.model.language_model.layers
    assert all(not layer._muse_offload_ckpt for layer in layers)
    assert all(not layer.gradient_checkpointing for layer in layers)
    assert any(not layer._muse_ckpt_attn_only for layer in layers[-4:])

    # 1k tokens: all 52 MLPs uncheckpointed, zero offload.
    muse_glimmer_family._plan_selective_checkpointing(m, 1024, dev)
    assert all(not layer._muse_offload_ckpt for layer in layers)
    assert all(not layer.gradient_checkpointing for layer in layers)

    # 4k tokens: partial MLP uncheckpointing at the tail, full GPU checkpointing at the front, zero offload.
    muse_glimmer_family._plan_selective_checkpointing(m, 4096, dev)
    assert all(not layer._muse_offload_ckpt for layer in layers)
    assert layers[0].gradient_checkpointing is True
    assert layers[-1]._muse_ckpt_attn_only is True and layers[-1].gradient_checkpointing is False

    # 32k tokens: exceeds H100 HBM -> offloads boundary inputs to pinned host RAM instead of OOMing.
    muse_glimmer_family._plan_selective_checkpointing(m, 32768, dev)
    assert sum(layer._muse_offload_ckpt for layer in layers) >= 40
    assert all(not layer._muse_ckpt_attn_only for layer in layers)
    assert all(layer.gradient_checkpointing != layer._muse_offload_ckpt for layer in layers)


def test_shared_lora_groups_match_individual_projections():
    torch.manual_seed(7)
    x_ref = torch.randn(2, 5, 16, requires_grad=True)
    x_grp = x_ref.detach().clone().requires_grad_(True)
    specs = []
    for out_dim in (12, 14, 10):
        w = torch.randn(out_dim, 16)
        a_ref = torch.randn(4, 16, requires_grad=True)
        b_ref = torch.randn(out_dim, 4, requires_grad=True)
        a_grp = a_ref.detach().clone().requires_grad_(True)
        b_grp = b_ref.detach().clone().requires_grad_(True)
        specs.append((w, a_ref, b_ref, a_grp, b_grp, 0.5))

    o0_r = fused_lora_linear(x_ref, specs[0][0], specs[0][1], specs[0][2], specs[0][5], 0.0)
    o1_r = fused_lora_linear(x_ref, specs[1][0], specs[1][1], specs[1][2], specs[1][5], 0.0)
    o0_g, o1_g = fused_shared_lora_2(
        x_grp, specs[0][0], specs[0][3], specs[0][4], specs[0][5], specs[1][0], specs[1][3], specs[1][4], specs[1][5]
    )
    assert torch.allclose(o0_r, o0_g, atol=1e-5)
    assert torch.allclose(o1_r, o1_g, atol=1e-5)
    (o0_r.sum() + 2.0 * o1_r.sum()).backward()
    (o0_g.sum() + 2.0 * o1_g.sum()).backward()
    assert torch.allclose(x_ref.grad, x_grp.grad, atol=1e-5)
    for i in (0, 1):
        assert torch.allclose(specs[i][1].grad, specs[i][3].grad, atol=1e-5)
        assert torch.allclose(specs[i][2].grad, specs[i][4].grad, atol=1e-5)

    x_ref3 = torch.randn(2, 5, 16, requires_grad=True)
    x_grp3 = x_ref3.detach().clone().requires_grad_(True)
    a3 = [s[1].detach().clone().requires_grad_(True) for s in specs]
    b3 = [s[2].detach().clone().requires_grad_(True) for s in specs]
    a3g = [s[1].detach().clone().requires_grad_(True) for s in specs]
    b3g = [s[2].detach().clone().requires_grad_(True) for s in specs]
    refs = [fused_lora_linear(x_ref3, specs[i][0], a3[i], b3[i], specs[i][5], 0.0) for i in range(3)]
    grps = fused_shared_lora_3(
        x_grp3,
        specs[0][0],
        a3g[0],
        b3g[0],
        specs[0][5],
        specs[1][0],
        a3g[1],
        b3g[1],
        specs[1][5],
        specs[2][0],
        a3g[2],
        b3g[2],
        specs[2][5],
    )
    for r, g in zip(refs, grps, strict=True):
        assert torch.allclose(r, g, atol=1e-5)
    sum(r.sum() for r in refs).backward()
    sum(g.sum() for g in grps).backward()
    assert torch.allclose(x_ref3.grad, x_grp3.grad, atol=1e-5)
    for i in range(3):
        assert torch.allclose(a3[i].grad, a3g[i].grad, atol=1e-5)
        assert torch.allclose(b3[i].grad, b3g[i].grad, atol=1e-5)


def test_softcap_ce_all_ignored_labels_keeps_loss_differentiable():
    h = torch.randn(2, 4, 8, requires_grad=True)
    w = torch.randn(16, 8, requires_grad=True)
    labels = torch.full((2, 4), LABEL_IGNORE_INDEX, dtype=torch.long)
    loss, acc = fused_masked_softcap_ce(h, w, labels, logit_scale=0.5, softcap=20.0)
    assert loss.requires_grad
    assert not acc.requires_grad
    loss.backward()
    assert torch.equal(h.grad, torch.zeros_like(h))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
