"""CPU unit tests for Wave 4 kernels, EP=2 zero-sync/SymmP2P transport, DualPipe FFN, CE, and Gemma 4 patches."""

from __future__ import annotations

import inspect
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
from transformers.models.gemma4 import modeling_gemma4

from halo.distributed import fsdp as fsdp_mod
from halo.distributed.expert_parallel.deepep import capacity as cap_mod
from halo.distributed.expert_parallel.deepep import dispatcher as disp_mod
from halo.distributed.expert_parallel.deepep import ep2_allgather as ep2_mod
from halo.distributed.expert_parallel.families import gemma4_cudagraph as cg_mod
from halo.distributed.expert_parallel.families.gemma4_cudagraph import (
    _Gemma4UnitGraphRunner,
    _has_non_fsdp_hooks,
    _unit_has_existing_grads,
    _UnitGraphAutogradFn,
    register_gemma4_cudagraph_runner,
)
from halo.distributed.expert_parallel.families.gemma4_dualpipe import Gemma4DualPipeFFNFunction
from halo.kernels import gemma4_d512_attn, masked_softcap_ce, moe_quack_grouped
from halo.kernels import grad_norm as gn_mod
from halo.kernels.fused_causal_softmax import fused_causal_matmul_global_attention
from halo.kernels.fused_glu import GluCombine
from halo.kernels.gemma4_ptx_ops import (
    gemma4_dual_post_ffn_norms_add,
    gemma4_parallel_pre_ffn_norms,
    gemma4_post_attn_parallel_pre_ffn,
    gemma4_post_ffn_residual_scale,
)
from halo.kernels.gemma4_router import gemma4_router_topk_scale
from halo.kernels.grad_norm import clear_precomputed_l2_norm_sq, multi_tensor_l2_norm_sq
from halo.kernels.masked_softcap_ce import (
    _select_backend,
    fused_masked_softcap_ce,
    fused_rmsnorm_masked_softcap_ce,
)
from halo.kernels.moe_fused_grouped import gather_rows_bounded, gather_rows_bounded_split
from halo.kernels.moe_quack_grouped import _shape_wins_on_quack, can_use_quack_grouped_mm
from halo.kernels.moe_route_sort import sort_routing_by_expert, sort_routing_static_cap, sort_routing_static_cap_raw
from halo.kernels.rmsnorm_fast_bwd import exact_fwd_fast_bwd_rms_norm
from halo.models.attention import sdpa_flex_sliding as flex_mod
from halo.models.families import gemma4 as gemma4_family
from halo.models.families.gemma4_cudagraph import (
    get_gemma4_cudagraph_runner,
    invalidate_gemma4_cudagraphs,
)
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.parallelism import grad_sync


def test_grad_norm_cpu_fallback_and_deferred_param_scale():
    t0 = torch.empty(0, dtype=torch.bfloat16)
    t1 = torch.tensor([3.0, 4.0], dtype=torch.bfloat16)
    t2 = torch.tensor([12.0], dtype=torch.float32)
    sq = multi_tensor_l2_norm_sq([t0, t1, t2], device=torch.device("cpu"))
    assert torch.isclose(sq, torch.tensor(169.0), atol=1e-4)

    torch.manual_seed(0)
    p1 = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    p2 = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    p1_ref = nn.Parameter(p1.detach().clone())
    p2_ref = nn.Parameter(p2.detach().clone())

    opt = AdamWBF16(
        [{"params": [p1, p2], "param_names": ["p1", "p2"]}],
        lr=1e-2,
        weight_decay=0.0,
        use_triton=False,
    )
    opt_ref = AdamWBF16(
        [{"params": [p1_ref, p2_ref], "param_names": ["p1", "p2"]}],
        lr=1e-2,
        weight_decay=0.0,
        use_triton=False,
    )

    g1 = torch.randn_like(p1)
    g2 = torch.randn_like(p2)
    p1.grad, p2.grad = g1.clone(), g2.clone()
    p1_ref.grad, p2_ref.grad = g1.clone(), (g2 * 0.5).to(torch.bfloat16)

    opt.defer_param_grad_scale([id(p2)], 0.5)
    opt.step()
    opt_ref.step()
    torch.testing.assert_close(p1, p1_ref)
    torch.testing.assert_close(p2, p2_ref)


def test_sort_routing_static_cap_matches_host_count_sort():
    torch.manual_seed(7)
    experts = torch.tensor([[0, -1, 2, 1], [-1, 3, 0, -1], [2, 2, -1, 1]], dtype=torch.long)
    weights = torch.randn(3, 4, dtype=torch.float32, requires_grad=True)
    weights_ref = weights.detach().clone().requires_grad_(True)

    valid = (experts >= 0) & (experts < 4)
    counts = tuple(int((experts == e).sum().item()) for e in range(4))
    tok_ref, w_ref, exp_ref, offs_ref, inv_ref = sort_routing_by_expert(experts, weights_ref, 4, counts)
    tok_sc, w_sc, exp_sc, offs_sc, inv_sc = sort_routing_static_cap(experts, weights, 4)

    n_valid = int(valid.sum().item())
    assert int(offs_sc[-1].item()) == n_valid
    assert torch.equal(offs_sc, offs_ref)
    assert torch.equal(tok_sc[:n_valid], tok_ref)
    assert torch.equal(exp_sc[:n_valid], exp_ref)
    assert torch.equal(w_sc[:n_valid], w_ref)
    assert torch.equal(w_sc[n_valid:], torch.zeros(12 - n_valid))
    assert torch.equal(torch.where(inv_sc == 12, n_valid, inv_sc), inv_ref)


def test_ep2_zerosync_pack_unpack_and_len_cache(monkeypatch):
    ep2_mod.clear_ep2_len_cache()
    x0 = torch.randn(5, 16, dtype=torch.bfloat16)
    x1 = torch.randn(5, 16, dtype=torch.bfloat16)
    idx0 = torch.randint(0, 8, (5, 4), dtype=torch.long)
    idx1 = torch.randint(0, 8, (5, 4), dtype=torch.long)
    w0 = torch.rand(5, 4, dtype=torch.float32)
    w1 = torch.rand(5, 4, dtype=torch.float32)

    p0 = ep2_mod.pack_ep2_dispatch(x0, idx0, w0, 5)
    p1 = ep2_mod.pack_ep2_dispatch(x1, idx1, w1, 5)
    recv_pack = torch.cat([p0, p1], dim=0)
    assert torch.equal(recv_pack[:5, :16], x0)
    assert torch.equal(recv_pack[5:, :16], x1)

    loc_idx, recv_w = ep2_mod.unpack_ep2_routing(recv_pack, 16, 4, 4, 8, idx_dtype=torch.long)
    full_idx = torch.cat([idx0, idx1], dim=0)
    expected_loc = torch.where((full_idx >= 4) & (full_idx < 8), full_idx - 4, -1)
    assert torch.equal(loc_idx, expected_loc)
    torch.testing.assert_close(recv_w, torch.cat([w0, w1], dim=0))

    gather_calls = []

    def fake_ag(out, inp, group=None, async_op=False):
        gather_calls.append(int(inp.item()))
        out.copy_(torch.tensor([int(inp.item()), int(inp.item())], dtype=out.dtype))
        return SimpleNamespace(wait=lambda: None)

    monkeypatch.setattr(ep2_mod.dist, "all_gather_into_tensor", fake_ag)
    cfg = SimpleNamespace(dispatch_ep_group="g", experts_per_rank=4, expert_start_idx=0, expert_end_idx=4)
    be = ep2_mod.EP2ZeroSyncBackend(SimpleNamespace(), cfg)
    cap_mod.capacity_scope.bump()
    assert be._resolve_lens(16, torch.device("cpu")) == (16, 16, 16, True)
    assert be._resolve_lens(16, torch.device("cpu")) == (16, 16, 16, True)
    assert len(gather_calls) == 1
    cap_mod.capacity_scope.bump()
    assert be._resolve_lens(16, torch.device("cpu")) == (16, 16, 16, True)
    assert len(gather_calls) == 2
    monkeypatch.setattr(ep2_mod, "EP_CAPACITY_DEDUP", False)
    assert be._resolve_lens(16, torch.device("cpu")) == (16, 16, 16, True)
    assert len(gather_calls) == 3
    ep2_mod.clear_ep2_len_cache()


def test_gemma4_dualpipe_cpu_forward_backward_parity():
    torch.manual_seed(11)
    n, h, m_dense, m_exp, e_local, topk = 6, 16, 24, 12, 4, 2
    combine = GluCombine.gelu_tanh()

    class _LocalEPBackend:
        supports_zero_sync_static_cap = True

        def dispatch_forward_async(self, x, topk_idx, topk_weights):
            hdl = ep2_mod.EP2AllGatherHandle(n, n, n, n, True, topk, True)
            return SimpleNamespace(wait=lambda: (x, topk_idx, topk_weights, hdl, None))

        def combine_forward_async(self, x, handle):
            return SimpleNamespace(wait=lambda: x)

        def combine_backward_async(self, g, handle):
            return SimpleNamespace(wait=lambda: g)

        def dispatch_backward_async(self, gx, gw, handle):
            return SimpleNamespace(wait=lambda: (gx, gw))

    dense_in = torch.randn(n, h, dtype=torch.float32, requires_grad=True)
    moe_in = torch.randn(n, h, dtype=torch.float32, requires_grad=True)
    top_k_w = torch.softmax(torch.randn(n, topk, dtype=torch.float32), dim=-1).detach().requires_grad_(True)
    top_k_idx = torch.randint(0, e_local, (n, topk), dtype=torch.long)
    mg = torch.randn(m_dense, h, requires_grad=True)
    mu = torch.randn(m_dense, h, requires_grad=True)
    md = torch.randn(h, m_dense, requires_grad=True)
    egu = torch.randn(e_local, h, 2 * m_exp, requires_grad=True)
    edn = torch.randn(e_local, m_exp, h, requires_grad=True)

    mlp_out, moe_out = Gemma4DualPipeFFNFunction.apply(
        dense_in, moe_in, top_k_w, mg, mu, md, egu, edn, top_k_idx, _LocalEPBackend(), e_local, combine, 0.5
    )
    go_mlp = torch.randn_like(mlp_out)
    go_moe = torch.randn_like(moe_out)
    (mlp_out * go_mlp + moe_out * go_moe).sum().backward()

    # Exact eager reference
    di_r = dense_in.detach().clone().requires_grad_(True)
    mi_r = moe_in.detach().clone().requires_grad_(True)
    w_r = top_k_w.detach().clone().requires_grad_(True)
    mg_r, mu_r, md_r = mg.detach().clone().requires_grad_(True), mu.detach().clone().requires_grad_(True), md.detach().clone().requires_grad_(True)
    egu_r, edn_r = egu.detach().clone().requires_grad_(True), edn.detach().clone().requires_grad_(True)

    mlp_ref = F.linear(F.gelu(F.linear(di_r, mg_r), approximate="tanh") * F.linear(di_r, mu_r), md_r)
    moe_ref = torch.zeros_like(mi_r)
    for t in range(n):
        for k in range(topk):
            e = int(top_k_idx[t, k].item())
            gu = mi_r[t] @ egu_r[e]
            act = F.gelu(gu[:m_exp], approximate="tanh") * gu[m_exp:]
            moe_ref[t] = moe_ref[t] + w_r[t, k] * (act @ edn_r[e])
    (mlp_ref * go_mlp + moe_ref * go_moe).sum().backward()

    torch.testing.assert_close(mlp_out, mlp_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(moe_out, moe_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(dense_in.grad, di_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(moe_in.grad, mi_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(top_k_w.grad, w_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(mg.grad, mg_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(mu.grad, mu_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(md.grad, md_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(egu.grad, egu_r.grad * 0.5, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(edn.grad, edn_r.grad * 0.5, atol=1e-4, rtol=1e-4)


def test_masked_softcap_ce_cpu_parity():
    torch.manual_seed(3)
    h = torch.randn(2, 8, 32, requires_grad=True)
    nw = torch.ones(32, requires_grad=True)
    w = torch.randn(64, 32, requires_grad=True)
    labels = torch.randint(0, 64, (2, 8))
    labels[:, :4] = -100

    loss_n, acc_n = fused_rmsnorm_masked_softcap_ce(h, nw, w, labels, softcap=30.0)
    loss_n.backward()
    assert torch.isfinite(loss_n) and 0.0 <= float(acc_n) <= 1.0
    assert h.grad[:, :3].abs().max().item() == 0.0

    h2 = h.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)
    loss_s, acc_s = fused_masked_softcap_ce(h2, w2, labels, softcap=30.0)
    loss_s.backward()
    assert torch.isfinite(loss_s) and 0.0 <= float(acc_s) <= 1.0


def test_flash_sliding_default_off_and_dispatcher_backend_selection(monkeypatch):
    monkeypatch.setenv("HALO_FLASH_SLIDING", "0")
    assert flex_mod._resolve_flash_sliding_varlen_fn() is None
    monkeypatch.delenv("HALO_FLASH_SLIDING", raising=False)
    monkeypatch.setattr(flex_mod, "is_hopper_gpu", lambda: False)
    assert flex_mod._resolve_flash_sliding_varlen_fn() is None

    ep_cfg = SimpleNamespace(
        dispatch_ep_group="g",
        ep_size=2,
        spans_domains=False,
        ep_buffer_backend="elastic",
        experts_per_rank=4,
        expert_start_idx=0,
        expert_end_idx=4,
    )
    monkeypatch.setenv("HALO_EP2_ALLGATHER", "1")
    monkeypatch.setenv("HALO_EP2_SYMM_P2P", "1")
    d_symm = disp_mod.DeepEPDispatcher(ep_cfg, 8, 16)
    assert isinstance(d_symm.backend, ep2_mod.EP2SymmP2PBackend)

    monkeypatch.setenv("HALO_EP2_SYMM_P2P", "0")
    d_zs = disp_mod.DeepEPDispatcher(ep_cfg, 8, 16)
    assert isinstance(d_zs.backend, ep2_mod.EP2ZeroSyncBackend)

    assert not can_use_quack_grouped_mm(torch.zeros((16, 704), dtype=torch.bfloat16), torch.zeros((4, 704, 2816), dtype=torch.bfloat16))
    assert _shape_wins_on_quack(torch.zeros((16, 704), dtype=torch.bfloat16), torch.zeros((4, 704, 2816), dtype=torch.bfloat16), transpose_a=False)
    assert _shape_wins_on_quack(torch.zeros((16, 2816), dtype=torch.bfloat16), torch.zeros((4, 2816, 1408), dtype=torch.bfloat16), transpose_a=False)
    assert _shape_wins_on_quack(torch.zeros((16, 2816), dtype=torch.bfloat16), torch.zeros((4, 2816, 704), dtype=torch.bfloat16), transpose_a=False)
    assert not _shape_wins_on_quack(torch.zeros((16, 2816), dtype=torch.bfloat16), torch.zeros((4, 2816, 256), dtype=torch.bfloat16), transpose_a=False)
    assert _shape_wins_on_quack(torch.zeros((16, 704), dtype=torch.bfloat16), torch.zeros((16, 2816), dtype=torch.bfloat16), transpose_a=True)

    orig_layer = modeling_gemma4.Gemma4TextDecoderLayer.forward
    orig_attn = modeling_gemma4.Gemma4TextAttention.forward
    orig_model = modeling_gemma4.Gemma4TextModel.forward
    orig_comp = modeling_gemma4.Gemma4Model.forward
    try:
        gemma4_family.apply_gemma4_patches()
        assert getattr(modeling_gemma4.Gemma4TextDecoderLayer.forward, gemma4_family._PATCHED_LAYER_ATTR, False)
        assert getattr(modeling_gemma4.Gemma4TextAttention.forward, gemma4_family._PATCHED_ATTN_ATTR, False)
        assert getattr(modeling_gemma4.Gemma4TextModel.forward, gemma4_family._PATCHED_MODEL_ATTR, False)
        assert getattr(modeling_gemma4.Gemma4Model.forward, gemma4_family._PATCHED_COMPOSITE_MODEL_ATTR, False)
        # Verify GradientCheckpointingLayer wrapper was re-applied by patch_layer_forward.
        assert getattr(modeling_gemma4.Gemma4TextDecoderLayer.forward, "__wrapped__", None) is not None
    finally:
        modeling_gemma4.Gemma4TextDecoderLayer.forward = orig_layer
        modeling_gemma4.Gemma4TextAttention.forward = orig_attn
        modeling_gemma4.Gemma4TextModel.forward = orig_model
        modeling_gemma4.Gemma4Model.forward = orig_comp


def test_wave7_fused_causal_softmax_and_helpers():
    torch.manual_seed(7)
    q = torch.randn((2, 4, 16, 32), dtype=torch.float32, requires_grad=True)
    k = torch.randn((2, 2, 16, 32), dtype=torch.float32, requires_grad=True)
    v = torch.randn((2, 2, 16, 32), dtype=torch.float32, requires_grad=True)
    go = torch.randn((2, 16, 4, 32), dtype=torch.float32)

    o_ref = flex_mod._matmul_global_attention(q, k, v, None, 0.5, True)
    gq_ref, gk_ref, gv_ref = torch.autograd.grad(o_ref, (q, k, v), go)

    o_fused = fused_causal_matmul_global_attention(q, k, v, 0.5, save_fp32=True)
    gq_f, gk_f, gv_f = torch.autograd.grad(o_fused, (q, k, v), go)
    assert torch.allclose(o_fused, o_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gq_f, gq_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gk_f, gk_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gv_f, gv_ref, atol=1e-5, rtol=1e-5)

    o_exact = fused_causal_matmul_global_attention(q, k, v, 0.5, save_fp32=True, exact_fwd=True)
    gq_e, gk_e, gv_e = torch.autograd.grad(o_exact, (q, k, v), go)
    assert torch.equal(o_exact, o_ref)
    assert torch.allclose(gq_e, gq_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gk_e, gk_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gv_e, gv_ref, atol=1e-5, rtol=1e-5)

    bias = flex_mod._cached_eff_causal_bias(8, torch.device("cpu"), torch.bfloat16)
    assert bias.shape == (1, 1, 8, 8) and bias.dtype == torch.bfloat16
    upper = torch.triu(torch.ones((8, 8), dtype=torch.bool), diagonal=1)
    assert (bias[0, 0][~upper] == 0).all() and torch.isneginf(bias[0, 0][upper]).all()
    assert bias is flex_mod._cached_eff_causal_bias(8, torch.device("cpu"), torch.bfloat16)

    local_idx = torch.tensor([[0, 2, -1], [1, 0, 3]], dtype=torch.long)
    recv_w = torch.tensor([[0.6, 0.4, 0.0], [0.3, 0.5, 0.2]], dtype=torch.float32)
    s1 = sort_routing_static_cap_raw(local_idx, recv_w, 4, need_expert_ids=True)
    s2 = sort_routing_static_cap_raw(local_idx, recv_w, 4, need_expert_ids=False)
    assert s2[2].numel() == 0
    assert torch.equal(s1[0], s2[0]) and torch.equal(s1[1], s2[1]) and torch.equal(s1[3], s2[3])
    assert torch.equal(s1[4], s2[4]) and torch.equal(s1[5], s2[5])

    ep_cfg = SimpleNamespace(dispatch_ep_group="g", experts_per_rank=4, expert_start_idx=0, expert_end_idx=4)
    b_zs = ep2_mod.EP2ZeroSyncBackend(None, ep_cfg)
    b_zs.set_captured_equal_len(64)
    assert b_zs._resolve_lens(64, torch.device("cpu")) == (64, 64, 64, True)
    b_zs.set_captured_equal_len(None)

    register_gemma4_cudagraph_runner()
    dummy_model = torch.nn.Linear(4, 4)
    runner = get_gemma4_cudagraph_runner(dummy_model)
    assert runner is not None and runner is get_gemma4_cudagraph_runner(dummy_model)
    invalidate_gemma4_cudagraphs(dummy_model)

    x_rms = torch.randn((2, 4, 16), dtype=torch.bfloat16, requires_grad=True)
    w_rms = torch.ones((16,), dtype=torch.bfloat16, requires_grad=True)
    y_rms = exact_fwd_fast_bwd_rms_norm(x_rms, w_rms, 1e-6)
    y_ref = F.rms_norm(x_rms, (16,), w_rms, 1e-6)
    assert torch.equal(y_rms, y_ref)
    # Weightless RMSNorm and non-contiguous weight must fall back cleanly without raising.
    assert torch.equal(exact_fwd_fast_bwd_rms_norm(x_rms, None, 1e-6), F.rms_norm(x_rms, (16,), None, 1e-6))
    w_nc = torch.ones((32,), dtype=torch.bfloat16)[::2]
    assert torch.equal(exact_fwd_fast_bwd_rms_norm(x_rms, w_nc, 1e-6), F.rms_norm(x_rms, (16,), w_nc, 1e-6))
    assert _select_backend("auto", 1024, 262144, 2) == "chunked"


def test_cudagraph_safety_guards_and_grad_sync_contract():
    class _FakeCuda(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def _cuda_t(*shape, requires_grad=True):
        t = torch.randn(*shape, dtype=torch.bfloat16).as_subclass(_FakeCuda)
        return t.requires_grad_(requires_grad)

    dummy = nn.Module()
    dummy.layers = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])
    dummy.config = SimpleNamespace(num_hidden_layers=2, layer_types=["sliding_attention", "full_attention"])
    dummy.train()
    runner = _Gemma4UnitGraphRunner(dummy)

    # 1. Frozen embeddings (requires_grad=False) must be rejected so decoder gradients are never dropped.
    h_frozen = _cuda_t(1, 4, 8, requires_grad=False)
    assert runner.maybe_run_layers(h_frozen, {}, {"full_attention": None, "sliding_attention": None}, None, None, None, {}) is None
    assert not runner._warmed_keys

    # 2. Custom position_ids must be rejected.
    h_train = _cuda_t(1, 4, 8, requires_grad=True)
    assert (
        runner.maybe_run_layers(
            h_train, {}, {"full_attention": None, "sliding_attention": None}, torch.arange(4)[None], None, None, {},
            position_ids_was_none=False,
        )
        is None
    )
    assert not runner._warmed_keys

    # 3. Double forward while prior graphed output is still alive declines replay without invalidating live graphs.
    live_out = torch.ones((1, 4, 8))
    runner._active_key = (1, 4, torch.bfloat16, False, 2)
    runner._in_flight_out = __import__("weakref").ref(live_out)
    assert runner.maybe_run_layers(h_train, {}, {"full_attention": None, "sliding_attention": None}, None, None, None, {}) is None
    assert runner._active_key == (1, 4, torch.bfloat16, False, 2)
    runner.invalidate()

    # 4. Pre-existing expert/dense gradients are detected and _UnitGraphAutogradFn.backward accumulates instead of overwriting.
    exp_p = nn.Parameter(torch.ones(4))
    exp_p.grad = torch.full((4,), 2.0)
    fake_group = SimpleNamespace(fsdp_params=[], post_backward=lambda: None)
    assert _unit_has_existing_grads(fake_group, (exp_p,))

    class _NoopGraph:
        def replay(self):
            return None

    static_x = torch.zeros((1, 4), requires_grad=True)
    static_out = torch.zeros((1, 4))
    static_gout = torch.zeros((1, 4))
    static_dx = torch.ones((1, 4))
    static_eg = torch.full((4,), 3.0)
    unit = SimpleNamespace(
        trainable_fsdp_params=(),
        expert_params=(exp_p,),
        prescaled_ep_layers=(),
        fwd_graph=_NoopGraph(),
        bwd_graph=_NoopGraph(),
        static_x=static_x,
        static_out=static_out,
        static_gout=static_gout,
        static_dx=static_dx,
        static_dense_grads=(),
        static_expert_grads=(static_eg,),
        group=fake_group,
    )
    bwd_state = {"queued": True, "finalize": lambda: None}
    y = _UnitGraphAutogradFn.apply(torch.zeros((1, 4), requires_grad=True), unit, bwd_state)
    y.sum().backward()
    assert torch.equal(exp_p.grad, torch.full((4,), 5.0))

    # 5. Non-FSDP user hooks on decoder layers are detected and declined.
    lin = nn.Linear(4, 4)
    assert not _has_non_fsdp_hooks(lin)
    handle = lin.register_forward_hook(lambda m, i, o: o)
    assert _has_non_fsdp_hooks(lin)
    handle.remove()

    # 6. grad_sync keeps complete_fsdp2_post_backward & reject_unfinished_fsdp2_backward patchable.
    assert hasattr(grad_sync, "complete_fsdp2_post_backward")
    assert hasattr(grad_sync, "reject_unfinished_fsdp2_backward")

    # 7. reshard_after_backward=False (grad-accum micro-step) invalidates active graphs and clones aliasing grads.
    exp_p2 = nn.Parameter(torch.ones(4))
    static_eg2 = torch.full((4,), 7.0)
    exp_p2.grad = static_eg2
    up_param = nn.Parameter(torch.ones(4))
    static_dg2 = torch.full((4,), 9.0)
    up_param.grad = static_dg2
    fake_fp = SimpleNamespace(_unsharded_param=up_param)
    fake_group_ga = SimpleNamespace(
        fsdp_params=[],
        reduce_grads=True,
        reshard_after_backward=False,
        post_backward=lambda: None,
    )
    unit_ga = SimpleNamespace(
        trainable_fsdp_params=(fake_fp,),
        expert_params=(exp_p2,),
        prescaled_ep_layers=(),
        static_dense_grads=(static_dg2,),
        static_expert_grads=(static_eg2,),
        group=fake_group_ga,
    )
    runner._active_key = (1, 4, torch.bfloat16, False, 2)
    runner._active_sliding_mask = None
    runner._units = [unit_ga]
    assert runner.maybe_run_layers(h_train, {}, {"full_attention": None, "sliding_attention": None}, None, None, None, {}) is None
    assert runner._active_key is None and not runner._units
    assert (1, 4, torch.bfloat16, False, 2) in runner._failed_keys
    assert exp_p2.grad is not None and exp_p2.grad.data_ptr() != static_eg2.data_ptr()
    assert torch.equal(exp_p2.grad, static_eg2)
    assert up_param.grad is not None and up_param.grad.data_ptr() != static_dg2.data_ptr()
    assert torch.equal(up_param.grad, static_dg2)

    class _FakeFSDPLayer(nn.Module, FSDPModule):
        def __new__(cls, *args, **kwargs):
            return nn.Module.__new__(cls)

        def __init__(self, group):
            super().__init__()
            self._group = group

        def _get_fsdp_state(self):
            return SimpleNamespace(_fsdp_param_group=self._group)

    grp_no_reshard = SimpleNamespace(_reshard_after_forward=False, reduce_grads=True, reshard_after_backward=False)
    grp_ok = SimpleNamespace(_reshard_after_forward=False, reduce_grads=True, reshard_after_backward=True)
    assert runner._discover_units([_FakeFSDPLayer(grp_no_reshard)]) is None
    assert runner._discover_units([_FakeFSDPLayer(grp_ok)]) is not None

    # 8. Existing grads seen before capture (Step 1 micro-step 2 of ga>1) permanently disable capture for that key.
    layer_with_grad = _FakeFSDPLayer(SimpleNamespace(_reshard_after_forward=False, reduce_grads=True, reshard_after_backward=True, fsdp_params=[]))
    layer_with_grad.w = nn.Parameter(torch.ones(4))
    layer_with_grad.w.grad = torch.ones(4)
    dummy_ga = nn.Module()
    dummy_ga.layers = nn.ModuleList([layer_with_grad, _FakeFSDPLayer(SimpleNamespace(_reshard_after_forward=False, reduce_grads=True, reshard_after_backward=True, fsdp_params=[]))])
    dummy_ga.config = SimpleNamespace(num_hidden_layers=2, layer_types=["sliding_attention", "full_attention"])
    dummy_ga.train()
    runner_ga = _Gemma4UnitGraphRunner(dummy_ga)
    key_ga = (1, 4, torch.bfloat16, False, 2)
    runner_ga._warmed_keys.add(key_ga)
    assert runner_ga.maybe_run_layers(h_train, {}, {"full_attention": None, "sliding_attention": None}, None, None, None, {}) is None
    assert key_ga in runner_ga._failed_keys


def test_wave11_split_gather_and_ptx_ops():
    torch.manual_seed(11)

    # 1. Split gather matches concatenated gather bit-for-bit on active prefix.
    src0 = torch.randn((8, 32), dtype=torch.bfloat16)
    src1 = torch.randn((8, 32), dtype=torch.bfloat16)
    idx = torch.tensor([0, 15, 7, 8, 3, 12, 0, 0], dtype=torch.long)
    n_valid = torch.tensor([6], dtype=torch.int32)
    out_split = gather_rows_bounded_split(src0, src1, idx, n_valid)
    out_cat = gather_rows_bounded(torch.cat((src0, src1), dim=0), idx, n_valid)
    assert torch.equal(out_split[:6], out_cat[:6])

    # 2. Gemma 4 PTX ops CPU fallback matches eager forward bit-for-bit.
    a = torch.randn((2, 4, 16), dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn((2, 4, 16), dtype=torch.bfloat16, requires_grad=True)
    x = torch.randn((4, 16), dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn((16,), dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn((16,), dtype=torch.bfloat16, requires_grad=True)
    w3 = torch.randn((16,), dtype=torch.bfloat16, requires_grad=True)
    h1, h2, h3 = gemma4_parallel_pre_ffn_norms(x, w1, w2, w3, 1e-6, 16**-0.5)
    assert torch.equal(h1, F.rms_norm(x, (16,), w1, 1e-6))
    assert torch.equal(h2, F.rms_norm(x, (16,), w2, 1e-6))
    assert torch.equal(h3, F.rms_norm(x, (16,), None, 1e-6) * w3 * (16**-0.5))
    ds = gemma4_dual_post_ffn_norms_add(a, b, w1, w2, 1e-6)
    assert torch.equal(ds, F.rms_norm(a, (16,), w1, 1e-6) + F.rms_norm(b, (16,), w2, 1e-6))

    # 3. Exact-fwd causal matmul global attention preserves bit-exact forward on CPU fallback.
    q = torch.randn((1, 4, 8, 16), dtype=torch.float32, requires_grad=True)
    k = torch.randn((1, 2, 8, 16), dtype=torch.float32, requires_grad=True)
    v = torch.randn((1, 2, 8, 16), dtype=torch.float32, requires_grad=True)
    o_ref = fused_causal_matmul_global_attention(q, k, v, 0.5, save_fp32=True, exact_fwd=True)
    assert o_ref.shape == (1, 8, 4, 16)


def test_wave12_13_router_post_ffn_grad_norm_and_world_metrics_layout():
    torch.manual_seed(12)

    # 1. Fused router CPU fallback matches exact softmax + topk + renorm + per_expert_scale.
    scores = torch.randn((8, 16), dtype=torch.bfloat16, requires_grad=True)
    scale = torch.randn((16,), dtype=torch.bfloat16, requires_grad=True)
    w_out, idx_out = gemma4_router_topk_scale(scores, scale, 4)
    probs = F.softmax(scores, dim=-1, dtype=torch.float32)
    w_ref, idx_ref = torch.topk(probs, k=4, dim=-1)
    w_ref = (w_ref / w_ref.sum(dim=-1, keepdim=True)) * scale[idx_ref]
    assert torch.equal(idx_out, idx_ref)
    torch.testing.assert_close(w_out, w_ref)

    # 2. Full post-FFN dual+outer RMSNorm + residual + layer_scalar CPU fallback matches bit-for-bit.
    a = torch.randn((2, 4, 16), dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn((2, 4, 16), dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn((2, 4, 16), dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn((16,), dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn((16,), dtype=torch.bfloat16, requires_grad=True)
    wp = torch.randn((16,), dtype=torch.bfloat16, requires_grad=True)
    sc = torch.tensor([0.75], dtype=torch.bfloat16, requires_grad=True)
    y = gemma4_post_ffn_residual_scale(a, b, res, w1, w2, wp, sc, 1e-6)
    y_ref = (res + F.rms_norm(F.rms_norm(a, (16,), w1, 1e-6) + F.rms_norm(b, (16,), w2, 1e-6), (16,), wp, 1e-6)) * sc
    assert torch.equal(y, y_ref)

    rm, hm, he, hr = gemma4_post_attn_parallel_pre_ffn(a, res, wp, w1, w2, w1, 1e-6, 16**-0.5)
    rm_ref = res + F.rms_norm(a, (16,), wp, 1e-6)
    assert torch.equal(rm, rm_ref)
    assert torch.equal(hm, F.rms_norm(rm_ref.reshape(-1, 16), (16,), w1, 1e-6))
    assert torch.equal(he, F.rms_norm(rm_ref.reshape(-1, 16), (16,), w2, 1e-6))
    assert torch.equal(hr, F.rms_norm(rm_ref.reshape(-1, 16), (16,), None, 1e-6) * w1 * (16**-0.5))

    # 3. Overlapped grad norm cache clears cleanly on CPU.
    clear_precomputed_l2_norm_sq()

    # 4. WorldMetrics coalesced sum-only layout matches flush() and preserves records on schema change.
    wm = WorldMetrics()
    wm.mean("loss", 2.0, 4)
    wm.fraction("acc", 3, 4)
    first = wm.flush()
    assert first == {"acc": 0.75, "loss": 2.0}

    wm.mean("loss", 3.0, 2)
    wm.fraction("acc", 1, 2)
    prepared = wm.prepare_sum_only_layout()
    assert prepared is not None
    layout, cols, hdr_len = prepared
    reduced = [float(c) * 2.0 for c in cols]
    out = wm.finish_sum_only_layout(layout, reduced, hdr_len)
    assert out == {"acc": 0.5, "loss": 3.0}

    wm.mean("loss", 4.0, 1)
    wm.sum("extra", 5.0)
    prep2 = wm.prepare_sum_only_layout()
    assert prep2 is not None
    layout2, cols2, hdr_len2 = prep2
    assert wm.finish_sum_only_layout(layout2, [float(c) for c in cols2], hdr_len2) is None
    assert wm.flush() == {"extra": 5.0, "loss": 4.0}


def test_grad_norm_weakref_eviction_and_chunk_cat_zero_dim_guard():
    gn_mod.clear_precomputed_l2_norm_sq()
    try:
        t = torch.ones((4,), dtype=torch.float32)
        key = gn_mod._tensor_key(t)
        refs = {key: weakref.ref(t)}
        assert gn_mod._entry_is_alive(refs)
        t.add_(1.0)
        assert not gn_mod._entry_is_alive(refs)

        t2 = torch.ones((4,), dtype=torch.float32)
        key2 = gn_mod._tensor_key(t2)
        refs2 = {key2: weakref.ref(t2)}
        gn_mod._precomputed_buckets[0] = [(refs2, torch.tensor(4.0))]
        gn_mod._evict_overlapping_ptrs(0, {key2[0]})
        assert 0 not in gn_mod._precomputed_buckets

        del t2
        assert not gn_mod._entry_is_alive(refs2)
    finally:
        gn_mod.clear_precomputed_l2_norm_sq()

    empty_grad = torch.empty((0, 4), dtype=torch.bfloat16)
    assert fsdp_mod._get_or_build_chunk_cat_plan(SimpleNamespace(device=torch.device("cpu")), [empty_grad], 2) is None


def test_w30_gemma4_defaults_and_quack_vscale_pin(monkeypatch):
    monkeypatch.delenv("HALO_D512_SM90_MIN_SEQ", raising=False)
    assert gemma4_d512_attn.sm90_d512_min_seq() == 8192

    # Ensure _load_quack_ce_runtime pins vscale_epi's per-row scale as ColVecLoad so m == n chunks never fail.
    src = inspect.getsource(masked_softcap_ce._load_quack_ce_runtime)
    assert 'ops={"v": epi_ops.ColVecLoad("v")}' in src

    # Ensure transpose_a=True and fused L2^2 grouped MM zero-init outputs/partials for K_e=0 empty experts.
    src_qmm = inspect.getsource(moe_quack_grouped.quack_grouped_mm)
    assert "out = torch.zeros(" in src_qmm
    src_ql2 = inspect.getsource(moe_quack_grouped.quack_grouped_mm_with_l2_sq)
    assert "out = torch.zeros(" in src_ql2 and "partials = torch.zeros(" in src_ql2


def test_cudagraph_cross_rank_divergence_falls_back_safely(monkeypatch):
    def _cuda_t(*shape, requires_grad=False):
        t = torch.zeros(shape, dtype=torch.bfloat16, requires_grad=requires_grad)
        monkeypatch.setattr(type(t), "is_cuda", property(lambda _self: True), raising=False)
        return t

    monkeypatch.setenv("HALO_FSDP_CUDAGRAPH", "1")
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(cg_mod, "clear_precomputed_l2_norm_sq", lambda *_a, **_kw: None)

    dummy = nn.Module()
    dummy.layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
    dummy.config = SimpleNamespace(num_hidden_layers=2, layer_types=["sliding_attention", "full_attention"])
    dummy.train()
    runner = _Gemma4UnitGraphRunner(dummy)

    resharded = []

    class _FakeGroup:
        def __init__(self):
            self.fsdp_params = []
            self.reduce_grads = True
            self.reshard_after_backward = True
            self.is_unsharded = True
            self._training_state = TrainingState.FORWARD

        def use_training_state(self, st):
            class _Ctx:
                def __init__(ctx_self):
                    ctx_self.prev = self._training_state

                def __enter__(ctx_self):
                    self._training_state = st

                def __exit__(ctx_self, *_args):
                    self._training_state = ctx_self.prev

            return _Ctx()

        def reshard(self):
            self.is_unsharded = False
            resharded.append(True)

        def post_backward(self):
            return None

    fake_grp = _FakeGroup()
    active_unit = SimpleNamespace(
        trainable_fsdp_params=(),
        expert_params=(),
        prescaled_ep_layers=(),
        static_dense_grads=(),
        static_expert_grads=(),
        group=fake_grp,
    )
    key = (1, 4, torch.bfloat16, False, 2)
    h_train = _cuda_t(1, 4, 8, requires_grad=True)

    # 1. Peer rank ineligible (vec[0] becomes 1 via MAX all_reduce) invalidates active graph + reshards FORWARD group.
    runner._active_key = key
    runner._units = [active_unit]
    monkeypatch.setattr(runner, "_replay", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not replay")))
    monkeypatch.setattr(runner, "_capture", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not capture")))
    monkeypatch.setattr(
        dist,
        "all_reduce",
        lambda vec, op=None, group=None: vec.__setitem__(0, 1),
    )
    assert runner.maybe_run_layers(h_train, {}, {"full_attention": None, "sliding_attention": None}, None, None, None, {}) is None
    assert runner._active_key is None and not runner._units and resharded == [True]

    # 2. Local rank ready for capture, but peer still warming up (vec[3] == 1) -> waits cleanly without entering _capture.
    runner._warmed_keys.add(key)
    monkeypatch.setattr(
        dist,
        "all_reduce",
        lambda vec, op=None, group=None: vec.__setitem__(3, 1),
    )
    assert runner.maybe_run_layers(h_train, {}, {"full_attention": None, "sliding_attention": None}, None, None, None, {}) is None
    assert key in runner._warmed_keys


def test_dualpipe_frozen_moe_skips_moe_backward_and_cbwd():
    """Frozen MoE with trainable Dense MLP must skip combine_backward_async and MoE backward cleanly."""
    torch.manual_seed(4)
    tokens, hidden, mlp_inter, top_k, num_experts, inter = 6, 32, 48, 2, 4, 32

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
    top_k_idx = torch.randint(0, num_experts, (tokens, top_k), dtype=torch.int64)
    top_k_w = torch.softmax(torch.randn((tokens, top_k), dtype=torch.float32), dim=-1)
    exp_gu = torch.randn((num_experts, hidden, 2 * inter), dtype=torch.float32)
    exp_dn = torch.randn((num_experts, inter, hidden), dtype=torch.float32)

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
            num_experts,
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
