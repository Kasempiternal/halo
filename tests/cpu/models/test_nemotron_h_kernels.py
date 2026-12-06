#!/usr/bin/env python
"""CPU contract tests for Nemotron-H fused kernels (grouped gated RMSNorm, ReLU2) and patch guards."""

import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule
from transformers import NemotronHConfig, NemotronHForCausalLM
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher, _wire_ready
from halo.distributed.expert_parallel.families.nemotron_h import (
    EPNemotronHMoELayer,
    _is_nemotron_block,
    _local_param_bytes,
    _selective_gc_pre_hook,
    plan_nemotron_selective_checkpointing,
    register_nemotron_selective_checkpointing,
)
from halo.distributed.expert_parallel.moe_layer.grad_sync import EPGradSyncMixin, coalesce_ep_layer_grad_hooks
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy
from halo.entrypoints.model_setup import default_offline_grpo_attn_implementation
from halo.kernels.grad_norm import multi_tensor_l2_norm_sq
from halo.kernels.mamba2_ssd import mamba2_ssd_scan
from halo.kernels.moe_permute import (
    MoEGatherPermute,
    MoEWeightedUnpermute,
    build_inv_map,
    gather_reduce_rows,
    pad_hidden_width,
)
from halo.kernels.nemotron_h import fused_relu2, fused_rms_norm_gated, fused_sigmoid_biased_topk
from halo.models.families.nemotron_h import (
    UPSTREAM_MLP_FORWARD,
    UPSTREAM_RMS_NORM_GATED_FORWARD,
    apply_nemotron_h_patches,
)
from halo.models.head_transform import HeadTransform
from halo.models.segment_markers import SegmentMarkers
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.grpo.logprob_scoring import LogprobScoringMixin
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.packed_forward import build_packed_rows
from halo.trainers.head_projection import HeadProjector
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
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


def test_adamw_bf16_defer_param_grad_scale_matches_inplace():
    torch.manual_seed(7)
    p_exp_ref = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    p_oth_ref = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    p_exp_def = nn.Parameter(p_exp_ref.detach().clone())
    p_oth_def = nn.Parameter(p_oth_ref.detach().clone())

    g_exp = torch.randn(16, dtype=torch.bfloat16)
    g_oth = torch.randn(16, dtype=torch.bfloat16)
    clip = torch.tensor(0.375, dtype=torch.float32)

    opt_ref = AdamWBF16(
        [{"params": [p_exp_ref, p_oth_ref], "param_names": ["expert.up", "attn.q"]}],
        lr=1e-2,
        weight_decay=0.0,
        use_triton=False,
    )
    opt_def = AdamWBF16(
        [{"params": [p_exp_def, p_oth_def], "param_names": ["expert.up", "attn.q"]}],
        lr=1e-2,
        weight_decay=0.0,
        use_triton=False,
    )

    p_exp_ref.grad = g_exp.clone() * 0.125
    p_oth_ref.grad = g_oth.clone()
    opt_ref.defer_grad_scale(clip)
    opt_ref.step()

    p_exp_def.grad = g_exp.clone()
    p_oth_def.grad = g_oth.clone()
    opt_def.defer_param_grad_scale({id(p_exp_def)}, 0.125)
    opt_def.defer_grad_scale(clip)
    opt_def.step()

    assert torch.equal(p_exp_def, p_exp_ref)
    assert torch.equal(p_oth_def, p_oth_ref)

    # zero_grad clears any unconsumed deferred per-parameter scale.
    opt_def.defer_param_grad_scale({id(p_exp_def)}, 0.125)
    opt_def.zero_grad()
    assert opt_def._deferred_param_scale is None


def test_multi_tensor_l2_norm_sq_and_deferred_divisor_norm():
    torch.manual_seed(3)
    tensors = [torch.randn(31, dtype=torch.bfloat16), torch.randn(17, 5, dtype=torch.float32)]
    got = multi_tensor_l2_norm_sq(tensors, device=torch.device("cpu"))
    expected = sum(t.float().square().sum() for t in tensors)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)

    p_exp = nn.Parameter(torch.randn(8, dtype=torch.float32))
    p_oth = nn.Parameter(torch.randn(8, dtype=torch.float32))
    p_exp.grad = torch.full((8,), 8.0)
    p_oth.grad = torch.full((8,), 1.0)
    state = SimpleNamespace(global_step=4)

    class _Dummy(GradientClippingMixin):
        _device_mesh = None
        _fsdp_wrapped = False
        _ep_config = SimpleNamespace(expert_tp_size=1, expert_tp_group=None, dispatch_ep_group=None)
        _pp_chain_group = None

        def __init__(self):
            self.state = state
            self._deferred_expert_divisor = (state, 4, 8.0)

        def _get_sharded_expert_param_ids(self):
            return {id(p_exp)}

        def _tp_sharded_plain_param_ids(self):
            return set()

    norm = _Dummy()._compute_global_grad_norm([p_exp, p_oth])
    # After 1/8 scaling, both 8-element grads are all-ones -> sqrt(8 + 8) = 4.0.
    torch.testing.assert_close(norm, torch.tensor(4.0), rtol=1e-6, atol=1e-6)


def test_fused_sigmoid_biased_topk_parity_cpu_and_triton_interpret():
    torch.manual_seed(11)
    logits = torch.randn(5, 32, dtype=torch.float32, requires_grad=True)
    logits_ref = logits.detach().clone().requires_grad_(True)
    bias = torch.randn(32, dtype=torch.float32) * 0.25

    idx, w = fused_sigmoid_biased_topk(logits, bias, top_k=6, norm_topk_prob=True, scaling=2.5)
    scores_ref = logits_ref.sigmoid()
    idx_ref = torch.topk(scores_ref + bias, k=6, dim=-1, sorted=True)[1]
    w_ref = scores_ref.gather(1, idx_ref)
    w_ref = (w_ref / (w_ref.sum(dim=-1, keepdim=True) + 1e-20)) * 2.5

    assert torch.equal(idx.sort(dim=-1).values, idx_ref.sort(dim=-1).values)
    w_sorted = w.gather(1, idx.argsort(dim=-1))
    w_ref_sorted = w_ref.gather(1, idx_ref.argsort(dim=-1))
    torch.testing.assert_close(w_sorted, w_ref_sorted, rtol=1e-6, atol=1e-6)

    probe = """
import torch
from halo.kernels.grad_norm import _launch_chunk_l2_sq
from halo.kernels.moe_permute import _gather_reduce, build_inv_map, padded_gather_reduce
from halo.kernels.nemotron_h import _FusedSigmoidBiasedTopKFunction

torch.manual_seed(0)
# 1. Persistent Triton L2 norm-sq
shards = [torch.randn(100, dtype=torch.float32), torch.randn(5000, dtype=torch.float32), torch.randn(17, dtype=torch.float32)]
got_sq = _launch_chunk_l2_sq(shards)
ref_sq = sum(t.square().sum() for t in shards)
torch.testing.assert_close(got_sq, ref_sq, rtol=1e-4, atol=1e-4)

# 2. Fused sigmoid biased top-k fwd + bwd Triton kernels
for norm_topk in (True, False):
    x = torch.randn(4, 32, dtype=torch.float32, requires_grad=True)
    xr = x.detach().clone().requires_grad_(True)
    b = torch.randn(32, dtype=torch.bfloat16) * 0.1
    idx, w = _FusedSigmoidBiasedTopKFunction.apply(x, b, 6, norm_topk, 2.5, 1e-20)
    s = xr.sigmoid()
    idx_r = torch.topk(s + b.float(), k=6, dim=-1, sorted=True)[1]
    wr = s.gather(1, idx_r)
    if norm_topk:
        wr = wr / (wr.sum(dim=-1, keepdim=True) + 1e-20)
    wr = wr * 2.5
    assert torch.equal(idx, idx_r), (idx, idx_r)
    torch.testing.assert_close(w, wr, rtol=1e-5, atol=1e-5)
    gw = torch.randn_like(w)
    w.backward(gw)
    wr.backward(gw)
    torch.testing.assert_close(x.grad, xr.grad, rtol=1e-5, atol=1e-5)

# 3. _gather_reduce with padded_hidden zero tail
tok_idx = torch.tensor([0, 2, 0, 1, 2, 1], dtype=torch.long)
inv_map = build_inv_map(tok_idx, 3, 2)
src = torch.randn(6, 20, dtype=torch.float32)
wt = torch.rand(6, dtype=torch.float32)
out = _gather_reduce(src, inv_map, wt, padded_hidden=32)
ref = padded_gather_reduce(src, inv_map, wt)
torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
buf = out._halo_zero_padded_buf
assert buf.shape == (3, 32) and buf.data_ptr() == out.data_ptr()
assert torch.equal(buf[:, 20:], torch.zeros(3, 12))

# 4. Atomic-free Mamba-2 SSD fwd + bwd parity (2 chunks + causal upper-tile zeroing)
from halo.kernels.mamba2_ssd import mamba2_ssd_scan
from halo.models.families.nemotron_h import _grouped_chunk_scan

chunk_sz = 128
seq_l = 160
x_m = torch.randn(1, seq_l, 2, 16, dtype=torch.float32, requires_grad=True)
dt_m = torch.randn(1, seq_l, 2, dtype=torch.float32, requires_grad=True)
A_m = -torch.rand(2, dtype=torch.float32) - 0.1
A_m.requires_grad_(True)
B_m = torch.randn(1, seq_l, 1, 16, dtype=torch.float32, requires_grad=True)
C_m = torch.randn(1, seq_l, 1, 16, dtype=torch.float32, requires_grad=True)
D_m = torch.randn(2, dtype=torch.float32, requires_grad=True)
bias_m = torch.randn(2, dtype=torch.float32, requires_grad=True)
out_ssd = mamba2_ssd_scan(
    x_m, dt_m, A_m, B_m, C_m, chunk_size=chunk_sz, D=D_m, dt_bias=bias_m, dt_softplus=True, precision_mode="ieee"
)
go = torch.randn_like(out_ssd)
grads_ssd = torch.autograd.grad(out_ssd, [x_m, dt_m, A_m, B_m, C_m, D_m, bias_m], go)

xr_m, dtr_m, Ar_m, Br_m, Cr_m, Dr_m, br_m = [t.detach().clone().requires_grad_(True) for t in (x_m, dt_m, A_m, B_m, C_m, D_m, bias_m)]
out_ref, _ = _grouped_chunk_scan(xr_m, dtr_m, Ar_m, Br_m, Cr_m, chunk_sz, Dr_m, br_m, None, True, (0.0, float("inf")))
grads_ref = torch.autograd.grad(out_ref, [xr_m, dtr_m, Ar_m, Br_m, Cr_m, Dr_m, br_m], go)
torch.testing.assert_close(out_ssd, out_ref, rtol=1e-4, atol=1e-4)
for g_s, g_r in zip(grads_ssd, grads_ref, strict=True):
    torch.testing.assert_close(g_s, g_r, rtol=2e-3, atol=2e-3)
print("TRITON_INTERPRET_OK")
"""
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0 and "TRITON_INTERPRET_OK" in proc.stdout, (
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )


def test_gather_reduce_padded_hidden_and_dispatcher_zero_copy():
    tok_idx = torch.tensor([0, 1, 0, 2], dtype=torch.long)
    inv_map = build_inv_map(tok_idx, 3, 2)
    src = torch.randn(4, 12, dtype=torch.float32, requires_grad=True)
    wt = torch.rand(4, dtype=torch.float32, requires_grad=True)

    stashed: list[torch.Tensor] = []
    out = MoEWeightedUnpermute.apply(src, wt, tok_idx, inv_map, 16, stashed.append)
    assert out.shape == (3, 12) and len(stashed) == 1
    assert stashed[0].shape == (3, 16) and torch.equal(stashed[0][:, 12:], torch.zeros(3, 4))
    assert torch.allclose(out, gather_reduce_rows(src.detach(), inv_map, wt.detach()))

    disp = DeepEPDispatcher(single_process_ep_config(), num_experts=4, hidden_dim=12)
    disp.backend = SimpleNamespace(_needs_pad=True, _padded_hidden=16)
    disp.stash_zero_padded(stashed[0])
    assert _wire_ready(out, disp) is out
    consumed = disp.consume_zero_padded(out, 16)
    assert consumed is stashed[0]
    assert disp._zero_padded_buf is None

    # Backward stash via MoEGatherPermute survives autograd into a parent dispatch node (non-leaf grad).
    seen_reused: list[torch.Tensor | None] = []

    class _FakeDispatch(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, grad_recv):
            assert _wire_ready(grad_recv, disp) is grad_recv
            seen_reused.append(disp.consume_zero_padded(grad_recv, 16))
            return grad_recv.contiguous()

    tokens = torch.randn(3, 12, dtype=torch.float32, requires_grad=True)
    recv_x = _FakeDispatch.apply(tokens)
    permuted = MoEGatherPermute.apply(recv_x, tok_idx, inv_map, 16, disp.stash_zero_padded)
    permuted.sum().backward()
    assert len(seen_reused) == 1 and seen_reused[0] is not None
    assert seen_reused[0].shape == (3, 16) and torch.equal(seen_reused[0][:, 12:], torch.zeros(3, 4))
    assert disp._zero_padded_buf is None


def test_fsdp2_zero2_forward_prefetch_keeps_layer_units_and_runs_fwd_bwd(tmp_path):
    class _TinyBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(32, 8)
            self.layers = nn.ModuleList([nn.Linear(8, 8, bias=False) for _ in range(4)])

        def forward(self, x):
            h = self.embed(x)
            for layer in self.layers:
                h = layer(h)
            return h

    class _TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _TinyBackbone()
            self.lm_head = nn.Linear(8, 32, bias=False)

        def forward(self, x):
            return self.lm_head(self.model(x))

    if dist.is_initialized():
        pytest.skip("process group already initialized")
    store = dist.FileStore(str(tmp_path / "gloo_store"), 1)
    dist.init_process_group(backend="gloo", store=store, rank=0, world_size=1)
    try:
        mesh = DeviceMesh("cpu", [0])
        policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True)
        recorded: list[tuple[nn.Module, list[nn.Module]]] = []
        orig_prefetch = FSDPModule.set_modules_to_forward_prefetch

        def _spy_prefetch(self_mod, modules):
            recorded.append((self_mod, list(modules)))
            return orig_prefetch(self_mod, modules)

        model = _TinyLM()
        with patch.object(FSDPModule, "set_modules_to_forward_prefetch", autospec=True, side_effect=_spy_prefetch):
            groups = apply_fsdp2_per_layer(model, mesh, policy, False, IdentityParamSet())
        states = [layer._get_fsdp_state() for layer in model.model.layers]
        units = [[i for i, s in enumerate(states) if s is each] for each in dict.fromkeys(states)]
        assert units == [[0, 1], [2, 3]] and groups == 4
        assert recorded == [
            (model.model, [model.model.layers[0], model.model.layers[2]]),
            (model.model.layers[0], [model.model.layers[2]]),
            (model, [model.model, model.model.layers[0]]),
        ]
        out = model(torch.randint(0, 32, (2, 4)))
        out.sum().backward()

        recorded.clear()
        model_z3 = _TinyLM()
        with patch.object(FSDPModule, "set_modules_to_forward_prefetch", autospec=True, side_effect=_spy_prefetch):
            groups_z3 = apply_fsdp2_per_layer(model_z3, mesh, policy, True, IdentityParamSet())
        states_z3 = [layer._get_fsdp_state() for layer in model_z3.model.layers]
        units_z3 = [[i for i, s in enumerate(states_z3) if s is each] for each in dict.fromkeys(states_z3)]
        assert units_z3 == [[0], [1], [2], [3]] and groups_z3 == 6
        assert recorded == []
    finally:
        dist.destroy_process_group()


def test_packed_logps_target_alignment_matches_unpadded_grads():
    torch.manual_seed(19)
    n_real, hidden_dim, vocab = 13, 8, 24
    h_ref = torch.randn(n_real, hidden_dim, dtype=torch.float32, requires_grad=True)
    w_ref = torch.randn(vocab, hidden_dim, dtype=torch.float32, requires_grad=True)
    h_pad = h_ref.detach().clone().requires_grad_(True)
    w_pad = w_ref.detach().clone().requires_grad_(True)
    targets = torch.randint(0, vocab, (n_real,))
    grad_out = torch.randn(n_real, dtype=torch.float32)

    proj_ref = HeadProjector(w_ref, None, (), HeadTransform(), True)
    proj_pad = HeadProjector(w_pad, None, (), HeadTransform(), True)
    lp_ref, _ = proj_ref.logprobs(proj_ref.head_inputs(h_ref), targets, 1.0, False)
    pad = (-n_real) % 16
    lp_pad_full, _ = proj_pad.logprobs(
        tuple(F.pad(x, (0, 0, 0, pad)) for x in proj_pad.head_inputs(h_pad)),
        F.pad(targets, (0, pad), value=0),
        1.0,
        False,
    )
    lp_pad = lp_pad_full[:n_real]
    torch.testing.assert_close(lp_pad, lp_ref, rtol=1e-6, atol=1e-6)
    lp_ref.backward(grad_out)
    lp_pad.backward(grad_out)
    torch.testing.assert_close(h_pad.grad, h_ref.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(w_pad.grad, w_ref.grad, rtol=1e-6, atol=1e-6)


def test_mamba2_ssd_auto_precision_does_not_truncate_fp16():
    captured = {}

    def _fake_apply(*args):
        captured["use_bf16_tc"] = args[-2]
        captured["dot_prec"] = args[-1]
        return torch.zeros_like(args[0])

    with patch("halo.kernels.mamba2_ssd._Mamba2SSDFunction.apply", side_effect=_fake_apply):
        for dtype, expected_bf16_tc in ((torch.bfloat16, True), (torch.float16, False), (torch.float32, False)):
            x = torch.zeros(1, 16, 2, 8, dtype=dtype)
            dt = torch.zeros(1, 16, 2, dtype=dtype)
            A = -torch.ones(2, dtype=torch.float32)
            B = torch.zeros(1, 16, 1, 8, dtype=dtype)
            C = torch.zeros(1, 16, 1, 8, dtype=dtype)
            mamba2_ssd_scan(x, dt, A, B, C, chunk_size=16, precision_mode="auto")
            assert captured["use_bf16_tc"] is expected_bf16_tc
            assert captured["dot_prec"] == "ieee"


def test_packed_token_align_gated_off_under_balancing_and_routing_replay():
    class _DummyRouter(nn.Module):
        def __init__(self):
            super().__init__()
            self._capture_routing = False
            self._forced_topk_indices = None

    class _DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = _DummyRouter()

    class _Scorer(LogprobScoringMixin):
        _packed_token_align = 256

    model = _DummyModel()
    scorer = _Scorer()
    assert scorer._effective_packed_token_align(model) == 256
    model.router._capture_routing = True
    assert scorer._effective_packed_token_align(model) == 1
    model.router._capture_routing = False
    model.router.balancing_biases = torch.zeros(4)
    assert scorer._effective_packed_token_align(model) == 1
    del model.router.balancing_biases
    assert scorer._effective_packed_token_align(model) == 256


def test_selective_gc_respects_gradient_checkpointing_disable():
    class NemotronHBlock(nn.Module):
        block_type = "attention"

        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(2))
            self.gradient_checkpointing = True

    class _Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.gradient_checkpointing = True
            self.b0 = NemotronHBlock()

    backbone = _Backbone()
    backbone.train()
    # Populate cache while enabled (CPU param triggers safe fallback leaving b0.gradient_checkpointing=True).
    _selective_gc_pre_hook(backbone, (), {"input_ids": torch.zeros(1, 8, dtype=torch.long)})
    assert backbone._nemotron_gc_cache is not None
    # Simulate model.gradient_checkpointing_disable().
    backbone.gradient_checkpointing = False
    _selective_gc_pre_hook(backbone, (), {"input_ids": torch.zeros(1, 8, dtype=torch.long)})
    assert backbone.b0.gradient_checkpointing is False
    assert backbone._nemotron_gc_cache is None


def test_reattach_and_coalesce_ep_layer_grad_hooks_idempotent():
    class _FakeEPLayer(EPGradSyncMixin, nn.Module):
        def __init__(self, ep_cfg):
            super().__init__()
            self.ep_config = ep_cfg
            self._grad_sync_hooks = []
            self.gate = nn.Linear(4, 2, bias=False)
            self._hook_dp_averaged_params()

        def _live_router_module(self):
            return self.gate

        def replicated_named_params(self):
            return []

    fake_cfg = SimpleNamespace(
        uses_backward_grad_hooks=True,
        has_grad_sync_peers=True,
        stage_world_size=8,
        dp_scope_group=None,
        fp32_grad_reduce=False,
    )
    layers = nn.ModuleList([_FakeEPLayer(fake_cfg) for _ in range(7)])
    assert all(len(layer._grad_sync_hooks) == 1 for layer in layers)
    # Reattaching twice never duplicates hooks.
    layers[0].reattach_dp_average_grad_hooks()
    layers[0].reattach_dp_average_grad_hooks()
    assert len(layers[0]._grad_sync_hooks) == 1
    # Coalescing 7 layers into buckets of 5 creates 2 buckets ([0..4] and [5..6]).
    assert coalesce_ep_layer_grad_hooks(layers, layers_per_bucket=5) == 2
    assert all(len(layer._grad_sync_hooks) == 1 for layer in layers)
    assert len(layers[0]._grad_sync_bucket_peers) == 5
    # Reattaching one layer splits its bucket cleanly back to per-layer hooks without duplicates.
    layers[1].reattach_dp_average_grad_hooks()
    assert layers[0]._grad_sync_bucket_peers == ()
    assert all(len(layer._grad_sync_hooks) == 1 for layer in layers)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
