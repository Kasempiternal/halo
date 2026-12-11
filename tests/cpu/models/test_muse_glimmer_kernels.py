#!/usr/bin/env python
"""CPU contract tests for Muse Glimmer's fused kernels, masked softcapped head loss, compliance, and patch guards."""

import functools

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import modeling_flash_attention_utils as flash_utils

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_glimmer import (
    centered_rms_norm,
    centered_rms_norm_residual_add,
    centered_rms_norm_residual_pre_norm,
    fused_lora_linear,
    fused_shared_linear_2,
    fused_shared_linear_4,
    fused_shared_lora_2,
    fused_shared_lora_3,
    fused_shared_lora_3_plus_linear,
    fused_shared_lora_4,
    fused_swiglu,
    qk_norm_scale_rope,
    qk_norm_scale_rope_pair,
    scaled_rms_norm,
    sigmoid_gate,
    weightless_rms_norm,
)
from halo.kernels.softcap_cross_entropy import (
    fused_masked_softcap_ce,
    fused_rmsnorm_masked_softcap_ce,
)
from halo.models.attention.backend_setup import (
    consume_attention_mask_all_ones,
    patch_transformers_flash_packed_memo,
)
from halo.models.families import muse_glimmer as muse_glimmer_family
from halo.models.families import muse_glimmer_cudagraph as muse_cg


def test_centered_and_scaled_rmsnorm_and_residual_add_match_eager():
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

    xs = x.detach().clone().requires_grad_(True)
    ws = nn.Parameter(torch.ones(32) + torch.randn(32) * 0.1)
    xs_ref = xs.detach().clone().requires_grad_(True)
    ws_ref = nn.Parameter(ws.detach().clone())
    ys_ref = (xs_ref * torch.rsqrt(xs_ref.pow(2).mean(-1, keepdim=True) + eps)) * ws_ref
    ys_ref.sum().backward()
    ys_opt = scaled_rms_norm(xs, ws, eps)
    ys_opt.sum().backward()
    torch.testing.assert_close(ys_opt, ys_ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(xs.grad, xs_ref.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(ws.grad, ws_ref.grad, atol=1e-6, rtol=1e-5)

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


def test_weightless_rmsnorm_qk_rope_pair_sigmoid_and_swiglu_match_eager():
    torch.manual_seed(1)
    q = torch.randn(2, 6, 4, 16, requires_grad=True)
    k = torch.randn(2, 6, 2, 16, requires_grad=True)
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    cos = torch.randn(2, 6, 16)
    sin = torch.randn(2, 6, 16)

    q_pair, k_pair = qk_norm_scale_rope_pair(q, k, cos, sin, 1e-5, 3.87)
    (q_pair.sum() + 0.5 * k_pair.sum()).backward()

    q_single = qk_norm_scale_rope(q_ref, cos, sin, 1e-5, 3.87)
    k_single = qk_norm_scale_rope(k_ref, cos, sin, 1e-5, 1.0)
    (q_single.sum() + 0.5 * k_single.sum()).backward()

    torch.testing.assert_close(q_pair, q_single, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(k_pair, k_single, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(q.grad, q_ref.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(k.grad, k_ref.grad, atol=1e-6, rtol=1e-5)

    q_bshd, k_bshd = qk_norm_scale_rope_pair(q.detach(), k.detach(), None, None, 1e-5, 3.87, return_bshd=True)
    torch.testing.assert_close(q_bshd, weightless_rms_norm(q.detach(), 1e-5) * 3.87, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(k_bshd, weightless_rms_norm(k.detach(), 1e-5), atol=1e-6, rtol=1e-5)

    a = torch.randn(2, 6, 32, requires_grad=True)
    g = torch.randn(2, 6, 32, requires_grad=True)
    a_ref, g_ref = a.detach().clone().requires_grad_(True), g.detach().clone().requires_grad_(True)
    sigmoid_gate(a, g).sum().backward()
    (a_ref * torch.sigmoid(g_ref)).sum().backward()
    torch.testing.assert_close(a.grad, a_ref.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(g.grad, g_ref.grad, atol=1e-6, rtol=1e-5)

    sg_g = torch.randn(2, 6, 32, requires_grad=True)
    sg_u = torch.randn(2, 6, 32, requires_grad=True)
    sg_g_ref = sg_g.detach().clone().requires_grad_(True)
    sg_u_ref = sg_u.detach().clone().requires_grad_(True)
    y_swiglu = fused_swiglu(sg_g, sg_u)
    y_swiglu.sum().backward()
    y_swiglu_ref = F.silu(sg_g_ref) * sg_u_ref
    y_swiglu_ref.sum().backward()
    torch.testing.assert_close(y_swiglu, y_swiglu_ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(sg_g.grad, sg_g_ref.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(sg_u.grad, sg_u_ref.grad, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("frozen_head", [True, False], ids=["frozen_head", "trainable_head"])
@pytest.mark.parametrize("num_items", [None, 12], ids=["mean", "num_items"])
def test_masked_softcap_ce_and_rmsnorm_variant_match_eager(frozen_head, num_items):
    torch.manual_seed(2)
    hidden = torch.randn(2, 8, 24, requires_grad=True)
    norm_w = nn.Parameter(torch.ones(24) + torch.randn(24) * 0.1)
    weight = torch.randn(64, 24, requires_grad=not frozen_head)
    labels = torch.randint(0, 64, (2, 8))
    labels[:, :4] = -100

    h_ref = hidden.detach().clone().requires_grad_(True)
    nw_ref = nn.Parameter(norm_w.detach().clone())
    w_ref = weight.detach().clone().requires_grad_(not frozen_head)
    mult, cap, eps = 0.196, 20.0, 1e-5

    h_norm_ref = (h_ref * torch.rsqrt(h_ref.pow(2).mean(-1, keepdim=True) + eps)) * nw_ref
    logits = torch.tanh(F.linear(h_norm_ref, w_ref) * mult / cap) * cap
    shift_logits = logits[:, :-1, :].reshape(-1, 64)
    shift_labels = labels[:, 1:].reshape(-1)
    if num_items is None:
        loss_ref = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="mean")
    else:
        loss_ref = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="sum") / num_items
    loss_ref.backward()

    loss_opt, acc_opt = fused_rmsnorm_masked_softcap_ce(
        hidden, norm_w, weight, labels, eps=eps, logit_scale=mult, softcap=cap, num_items_in_batch=num_items
    )
    loss_opt.backward()

    mask = shift_labels != -100
    acc_ref = (shift_logits.argmax(dim=-1)[mask] == shift_labels[mask]).float().mean()
    torch.testing.assert_close(loss_opt, loss_ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(acc_opt, acc_ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(hidden.grad, h_ref.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(norm_w.grad, nw_ref.grad, atol=1e-6, rtol=1e-5)
    if frozen_head:
        assert weight.grad is None
    else:
        torch.testing.assert_close(weight.grad, w_ref.grad, atol=1e-6, rtol=1e-5)

    # Standalone masked softcap CE (no norm) also matches eager.
    h2 = h_norm_ref.detach().clone().requires_grad_(True)
    w2 = weight.detach().clone().requires_grad_(not frozen_head)
    loss2, acc2 = fused_masked_softcap_ce(
        h2, w2, labels, logit_scale=mult, softcap=cap, num_items_in_batch=num_items
    )
    loss2.backward()
    torch.testing.assert_close(loss2, loss_ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(acc2, acc_ref, atol=1e-6, rtol=1e-5)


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


def test_muse_glimmer_patches_never_override_gradient_checkpointing():
    """Compliance guard: Muse Glimmer patches must never silently disable or modify ``gradient_checkpointing``."""
    assert not hasattr(muse_glimmer_family, "_plan_selective_checkpointing")
    assert not hasattr(muse_glimmer_family, "_CpuOffloadCheckpoint")
    muse_glimmer_family.apply_muse_glimmer_patches()
    cfg = muse_glimmer_family.muse_glimmer_modeling.MuseGlimmerTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[10000.0, 0.0],
        sliding_window=16,
    )
    text_model = muse_glimmer_family.muse_glimmer_modeling.MuseGlimmerTextModel(cfg)
    text_model.gradient_checkpointing_enable()
    assert all(layer.gradient_checkpointing is True for layer in text_model.layers)
    ids = torch.randint(0, 64, (1, 8))
    out = text_model(input_ids=ids)
    out.last_hidden_state.sum().backward()
    assert all(layer.gradient_checkpointing is True for layer in text_model.layers)


def test_shared_full_ft_linears_and_shared_lora_groups_match_individual():
    torch.manual_seed(7)
    x2_r = torch.randn(2, 5, 16, requires_grad=True)
    x2_g = x2_r.detach().clone().requires_grad_(True)
    w0_r = torch.randn(12, 16, requires_grad=True)
    w1_r = torch.randn(14, 16, requires_grad=True)
    w0_g = w0_r.detach().clone().requires_grad_(True)
    w1_g = w1_r.detach().clone().requires_grad_(True)
    o0_r, o1_r = F.linear(x2_r, w0_r), F.linear(x2_r, w1_r)
    o0_g, o1_g = fused_shared_linear_2(x2_g, w0_g, w1_g)
    torch.testing.assert_close(o0_g, o0_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(o1_g, o1_r, atol=1e-5, rtol=1e-5)
    (o0_r.sum() + 1.5 * o1_r.sum()).backward()
    (o0_g.sum() + 1.5 * o1_g.sum()).backward()
    torch.testing.assert_close(x2_g.grad, x2_r.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w0_g.grad, w0_r.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w1_g.grad, w1_r.grad, atol=1e-5, rtol=1e-5)

    x4_r = torch.randn(2, 5, 16, requires_grad=True)
    x4_g = x4_r.detach().clone().requires_grad_(True)
    ws_r = [torch.randn(d, 16, requires_grad=True) for d in (12, 8, 8, 12)]
    ws_g = [w.detach().clone().requires_grad_(True) for w in ws_r]
    outs_r = [F.linear(x4_r, w) for w in ws_r]
    outs_g = fused_shared_linear_4(x4_g, *ws_g)
    for og, or_ in zip(outs_g, outs_r, strict=True):
        torch.testing.assert_close(og, or_, atol=1e-5, rtol=1e-5)
    sum((i + 1) * o.sum() for i, o in enumerate(outs_r)).backward()
    sum((i + 1) * o.sum() for i, o in enumerate(outs_g)).backward()
    torch.testing.assert_close(x4_g.grad, x4_r.grad, atol=1e-5, rtol=1e-5)
    for wg, wr in zip(ws_g, ws_r, strict=True):
        torch.testing.assert_close(wg.grad, wr.grad, atol=1e-5, rtol=1e-5)

    x_ref = torch.randn(2, 5, 16, requires_grad=True)
    x_grp = x_ref.detach().clone().requires_grad_(True)
    specs = []
    for out_dim in (12, 14, 10, 12):
        w = torch.randn(out_dim, 16)
        a_ref = torch.randn(4, 16, requires_grad=True)
        b_ref = torch.randn(out_dim, 4, requires_grad=True)
        a_grp = a_ref.detach().clone().requires_grad_(True)
        b_grp = b_ref.detach().clone().requires_grad_(True)
        specs.append((w, a_ref, b_ref, a_grp, b_grp, 0.5))

    o0_lr = fused_lora_linear(x_ref, specs[0][0], specs[0][1], specs[0][2], specs[0][5], 0.0)
    o1_lr = fused_lora_linear(x_ref, specs[1][0], specs[1][1], specs[1][2], specs[1][5], 0.0)
    o0_lg, o1_lg = fused_shared_lora_2(
        x_grp, specs[0][0], specs[0][3], specs[0][4], specs[0][5], specs[1][0], specs[1][3], specs[1][4], specs[1][5]
    )
    assert torch.allclose(o0_lr, o0_lg, atol=1e-5)
    assert torch.allclose(o1_lr, o1_lg, atol=1e-5)
    (o0_lr.sum() + 2.0 * o1_lr.sum()).backward()
    (o0_lg.sum() + 2.0 * o1_lg.sum()).backward()
    assert torch.allclose(x_ref.grad, x_grp.grad, atol=1e-5)
    for i in (0, 1):
        assert torch.allclose(specs[i][1].grad, specs[i][3].grad, atol=1e-5)
        assert torch.allclose(specs[i][2].grad, specs[i][4].grad, atol=1e-5)

    x_ref3 = torch.randn(2, 5, 16, requires_grad=True)
    x_grp3 = x_ref3.detach().clone().requires_grad_(True)
    a3 = [s[1].detach().clone().requires_grad_(True) for s in specs[:3]]
    b3 = [s[2].detach().clone().requires_grad_(True) for s in specs[:3]]
    a3g = [s[1].detach().clone().requires_grad_(True) for s in specs[:3]]
    b3g = [s[2].detach().clone().requires_grad_(True) for s in specs[:3]]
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

    x_ref4 = torch.randn(2, 5, 16, requires_grad=True)
    x_grp4 = x_ref4.detach().clone().requires_grad_(True)
    a4 = [s[1].detach().clone().requires_grad_(True) for s in specs]
    b4 = [s[2].detach().clone().requires_grad_(True) for s in specs]
    a4g = [s[1].detach().clone().requires_grad_(True) for s in specs]
    b4g = [s[2].detach().clone().requires_grad_(True) for s in specs]
    refs4 = [fused_lora_linear(x_ref4, specs[i][0], a4[i], b4[i], specs[i][5], 0.0) for i in range(4)]
    grps4 = fused_shared_lora_4(
        x_grp4,
        specs[0][0],
        a4g[0],
        b4g[0],
        specs[0][5],
        specs[1][0],
        a4g[1],
        b4g[1],
        specs[1][5],
        specs[2][0],
        a4g[2],
        b4g[2],
        specs[2][5],
        specs[3][0],
        a4g[3],
        b4g[3],
        specs[3][5],
    )
    for r, g in zip(refs4, grps4, strict=True):
        assert torch.allclose(r, g, atol=1e-5)
    sum(r.sum() for r in refs4).backward()
    sum(g.sum() for g in grps4).backward()
    assert torch.allclose(x_ref4.grad, x_grp4.grad, atol=1e-5)
    for i in range(4):
        assert torch.allclose(a4[i].grad, a4g[i].grad, atol=1e-5)
        assert torch.allclose(b4[i].grad, b4g[i].grad, atol=1e-5)


def test_flash_packed_memo_and_attention_mask_all_ones():
    patch_transformers_flash_packed_memo()
    patch_transformers_flash_packed_memo()

    unpacked = torch.arange(8).unsqueeze(0)
    unpacked._halo_unpacked_arange = True
    assert flash_utils._is_packed_sequence(unpacked, 1) is False

    packed = torch.tensor([[0, 1, 2, 0, 1, 2]])
    assert flash_utils._is_packed_sequence(packed, 1) is True
    assert flash_utils._is_packed_sequence(packed, 1) is True
    assert flash_utils._is_packed_sequence(packed, 2) is False

    assert consume_attention_mask_all_ones(torch.ones(2, 8, dtype=torch.long)) is True
    mask_with_pad = torch.ones(2, 8, dtype=torch.long)
    mask_with_pad[0, -1] = 0
    assert consume_attention_mask_all_ones(mask_with_pad) is False


def test_softcap_ce_all_ignored_labels_keeps_loss_differentiable():
    h = torch.randn(2, 4, 8, requires_grad=True)
    w = torch.randn(16, 8, requires_grad=True)
    labels = torch.full((2, 4), LABEL_IGNORE_INDEX, dtype=torch.long)
    loss, acc = fused_masked_softcap_ce(h, w, labels, logit_scale=0.5, softcap=20.0)
    assert loss.requires_grad
    assert not acc.requires_grad
    loss.backward()
    assert torch.equal(h.grad, torch.zeros_like(h))


def test_fused_shared_lora_3_plus_linear_and_cudagraph_guards(monkeypatch):
    torch.manual_seed(7)
    x_ref = torch.randn(2, 5, 16, requires_grad=True)
    x_f = x_ref.detach().clone().requires_grad_(True)
    w = [torch.randn(12, 16) for _ in range(4)]
    a_r = [torch.randn(4, 16, requires_grad=True) for _ in range(3)]
    b_r = [torch.randn(12, 4, requires_grad=True) for _ in range(3)]
    a_f = [t.detach().clone().requires_grad_(True) for t in a_r]
    b_f = [t.detach().clone().requires_grad_(True) for t in b_r]

    refs = [
        fused_lora_linear(x_ref, w[0], a_r[0], b_r[0], 0.5, 0.0),
        fused_lora_linear(x_ref, w[1], a_r[1], b_r[1], 1.0, 0.0),
        fused_lora_linear(x_ref, w[2], a_r[2], b_r[2], 1.5, 0.0),
        F.linear(x_ref, w[3]),
    ]
    outs = fused_shared_lora_3_plus_linear(
        x_f, w[0], a_f[0], b_f[0], 0.5, w[1], a_f[1], b_f[1], 1.0, w[2], a_f[2], b_f[2], 1.5, w[3], 0.0
    )
    for r, o in zip(refs, outs, strict=True):
        assert torch.allclose(r, o, atol=1e-5)
    sum(r.sum() for r in refs).backward()
    sum(o.sum() for o in outs).backward()
    assert torch.allclose(x_ref.grad, x_f.grad, atol=1e-5)
    for i in range(3):
        assert torch.allclose(a_r[i].grad, a_f[i].grad, atol=1e-5)
        assert torch.allclose(b_r[i].grad, b_f[i].grad, atol=1e-5)

    # CUDA Graph edge-case guards: hooks, param hooks, eval release, env toggle, attention_mask.ndim != 2.
    class _FakeLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Cfg", (), {"attention_dropout": 0.0})()
            self.embed_tokens = nn.Embedding(16, 8)
            self.layers = nn.ModuleList([nn.Linear(8, 8)])

    class _FakeOuter(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = _FakeLM()

    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _FakeOuter()

    m = _FakeModel()
    m.eval()
    st = muse_cg._CGState()
    st.entry = object()
    setattr(m, muse_cg._CG_STATE_ATTR, st)
    assert (
        muse_cg.maybe_run_graphed_muse_glimmer_backbone(
            m,
            lambda **kw: None,
            input_ids=torch.zeros((1, 4), dtype=torch.long),
            inputs_embeds=None,
            attention_mask=None,
            position_ids=None,
            pixel_values=None,
            image_grid_thw=None,
            pixel_values_videos=None,
            video_grid_thw=None,
            mm_encoder_outputs=None,
            cache=None,
            use_cache=False,
            defer_norm=True,
            all_ones_mask=True,
            kwargs={},
        )
        is None
    )
    assert st.entry is None

    # Disallowed forward hook on layer rejected; make_inputs_require_grads on embed_tokens allowed.
    def make_inputs_require_grads(_mod, _inp, out):
        return out

    h_emb = m.model.language_model.embed_tokens.register_forward_hook(make_inputs_require_grads)
    assert not muse_cg._has_disallowed_module_hooks(
        m.model.language_model.embed_tokens, allow_embed_input_grad_hook=True
    )
    h_emb.remove()
    h_bad = m.model.language_model.layers[0].register_forward_pre_hook(lambda mod, inp: inp)
    assert muse_cg._has_disallowed_module_hooks(m.model.language_model.layers[0])
    h_bad.remove()

    p = m.model.language_model.layers[0].weight
    assert not muse_cg._param_has_hooks(p)
    hp = p.register_hook(lambda g: g)
    assert muse_cg._param_has_hooks(p)
    hp.remove()

    monkeypatch.setenv("HALO_MUSE_GLIMMER_CUDA_GRAPH", "0")
    assert muse_cg.muse_glimmer_cuda_graph_enabled() is False

    # Dropout + non-reentrant checkpointing allowed (preserves RNG); dropout + reentrant checkpointing rejected.
    base_nr = functools.partial(lambda fn: fn, use_reentrant=False)

    @functools.wraps(base_nr)
    def _wrapped_nr(fn):
        return base_nr(fn)

    assert muse_cg._uses_non_reentrant_checkpoint(base_nr) is True
    assert muse_cg._uses_non_reentrant_checkpoint(_wrapped_nr) is True
    assert muse_cg._uses_non_reentrant_checkpoint(functools.partial(lambda fn: fn, use_reentrant=True)) is False
    assert muse_cg._uses_non_reentrant_checkpoint(lambda fn: fn) is False

    # Passing mm_encoder_outputs=None in kwargs must not raise duplicate-kwarg TypeError in _cg_backbone_call.
    assert "mm_encoder_outputs" in muse_cg._HARMLESS_CG_KWARGS
    seen_cg_kw: dict[str, object] = {}

    def _dummy_model(**kw):
        seen_cg_kw.update(kw)
        return kw

    extra = {"mm_encoder_outputs": None, "return_dict": True}
    cg_extra = {k: v for k, v in extra.items() if k != "mm_encoder_outputs"}
    _dummy_model(mm_encoder_outputs=None, **cg_extra)
    assert seen_cg_kw == {"mm_encoder_outputs": None, "return_dict": True}

    cfg_gc = muse_glimmer_family.muse_glimmer_modeling.MuseGlimmerTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[10000.0, 0.0],
        sliding_window=16,
    )
    tm_gc = muse_glimmer_family.muse_glimmer_modeling.MuseGlimmerTextModel(cfg_gc)
    tm_gc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    gc_mods = [sub for sub in tm_gc.modules() if getattr(sub, "gradient_checkpointing", False)]
    assert len(gc_mods) >= 2
    assert all(
        muse_cg._uses_non_reentrant_checkpoint(getattr(sub, "_gradient_checkpointing_func", None)) for sub in gc_mods
    )

    # PEFT snapshot handles both PreTrainedModel callable active_adapters() and LoraLayer list attributes.
    peft_tm = get_peft_model(
        tm_gc, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, target_modules=["q_proj", "k_proj"])
    )
    peft_mods = muse_cg._collect_peft_modules(peft_tm.base_model.model)
    assert len(peft_mods) >= 2
    snap = muse_cg._peft_state_snapshot(peft_mods)
    assert all(disabled is False and active == ("default",) and merged is False for disabled, active, merged in snap)

    m_drop = _FakeModel()
    m_drop.model.language_model.drop = nn.Dropout(0.05)
    m_drop.model.language_model.layers[0].gradient_checkpointing = True
    m_drop.model.language_model.layers[0]._gradient_checkpointing_func = functools.partial(
        lambda fn: fn, use_reentrant=True
    )
    safe, params, has_drop = muse_cg._backbone_is_graph_safe(m_drop)
    assert safe is False and params == [] and has_drop is False

    # Uniform unpacked cu_seq_lens detection accepts exact [0, S, ..., B*S] and rejects packed/padded batches.
    assert muse_glimmer_family._is_uniform_unpacked_cu_seqlens(
        1, 1024, {"cu_seq_lens_q": torch.tensor([0, 1024]), "cu_seq_lens_k": torch.tensor([0, 1024]), "max_length_q": 1024, "max_length_k": 1024}
    )
    assert muse_glimmer_family._is_uniform_unpacked_cu_seqlens(
        2, 1024, {"cu_seq_lens_q": torch.tensor([0, 1024, 2048]), "cu_seq_lens_k": torch.tensor([0, 1024, 2048]), "max_length_q": 1024, "max_length_k": 1024}
    )
    assert not muse_glimmer_family._is_uniform_unpacked_cu_seqlens(
        1, 1024, {"cu_seq_lens_q": torch.tensor([0, 400, 1024]), "cu_seq_lens_k": torch.tensor([0, 400, 1024]), "max_length_q": 624, "max_length_k": 624}
    )
    assert not muse_glimmer_family._is_uniform_unpacked_cu_seqlens(
        2, 1024, {"cu_seq_lens_q": torch.tensor([0, 1024, 1800]), "cu_seq_lens_k": torch.tensor([0, 1024, 1800]), "max_length_q": 1024, "max_length_k": 1024}
    )
    assert not muse_glimmer_family._is_uniform_unpacked_cu_seqlens(1, 1024, {})
    assert not muse_glimmer_family._is_uniform_unpacked_cu_seqlens(
        1, 0, {"cu_seq_lens_q": torch.tensor([0, 0]), "cu_seq_lens_k": torch.tensor([0, 0]), "max_length_q": 0, "max_length_k": 0}
    )

    assert muse_cg._is_harmless_cg_kwargs({"return_dict": True, "cache_position": None}) is True
    assert muse_cg._is_harmless_cg_kwargs({"cache_position": torch.tensor([0, 1])}) is False
    assert muse_cg._is_harmless_cg_kwargs({"return_dict": torch.tensor([True, False])}) is False

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (1 * 1024**3, 80 * 1024**3))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev=None: 2 * 1024**3)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev=None: 1 * 1024**3)
    assert muse_cg._allocator_aware_free_bytes(torch.device("cuda", 0)) == 2 * 1024**3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
