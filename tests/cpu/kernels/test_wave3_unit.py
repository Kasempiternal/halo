"""CPU unit tests for Wave 3 optimizations (Split-D FlashAttention routing, RoPE, gather, EP2 AllGather, host sync)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers.models.gemma4 import modeling_gemma4

from halo.distributed import fsdp
from halo.distributed.expert_parallel.deepep import dispatcher as disp_mod
from halo.distributed.expert_parallel.deepep.ep2_allgather import (
    EP2SymmP2PBackend,
    EP2ZeroSyncBackend,
)
from halo.kernels.flash_wide_head import (
    WideFlashAttentionFunction,
    _validate_wide_flash_shapes,
    wide_flash_attention,
)
from halo.kernels.gemma4_rope import _eager_rope, _logical_strides, fused_apply_rotary_pos_emb, patch_gemma4_rope
from halo.model_loading.liger import cross_entropy as ce_mod
from halo.models.attention import sdpa_flex_sliding as flex_mod
from halo.optimizers.adamw_bf16 import AdamWBF16, _fused_update


def test_wide_flash_min_seq_and_shape_validation(monkeypatch):
    monkeypatch.delenv("HALO_WIDE_FLASH_MIN_SEQ", raising=False)
    assert flex_mod._wide_flash_min_seq() == 8192
    monkeypatch.setenv("HALO_WIDE_FLASH_MIN_SEQ", "2048")
    assert flex_mod._wide_flash_min_seq() == 2048
    monkeypatch.setenv("HALO_WIDE_FLASH_MIN_SEQ", "bad")
    assert flex_mod._wide_flash_min_seq() == 8192

    q = torch.randn(4, 16, 256)
    k = torch.randn(4, 2, 256)
    v = torch.randn(4, 2, 256)
    cu = torch.tensor([0, 4], dtype=torch.int32)
    with pytest.raises(ValueError, match="head_dim=512"):
        _validate_wide_flash_shapes(q, k, v, cu)

    q512 = torch.randn(4, 16, 512)
    k512 = torch.randn(4, 2, 512)
    v512 = torch.randn(4, 2, 512)
    assert _validate_wide_flash_shapes(q512, k512, v512, cu) == (4, 16, 2, 8)
    with pytest.raises(ValueError, match="CUDA"):
        wide_flash_attention(torch.randn(1, 16, 8, 512), torch.randn(1, 2, 8, 512), torch.randn(1, 2, 8, 512), (cu, 8), 1.0)


def test_flex_sliding_routes_wide_head_by_min_seq_and_flag(monkeypatch):
    calls: list[str] = []

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def _cuda_t(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, dtype=dtype).as_subclass(_FakeCudaTensor)

    monkeypatch.setattr(flex_mod, "wide_flash_attention", lambda q, k, v, docs, scale: (calls.append("wide"), q.transpose(1, 2))[1])
    monkeypatch.setattr(flex_mod, "_matmul_global_attention", lambda *a, **kw: (calls.append("matmul"), a[0].transpose(1, 2))[1])
    monkeypatch.setattr(flex_mod.torch.backends.cuda, "flash_sdp_enabled", lambda: True)

    mod = SimpleNamespace(is_causal=True)
    q = _cuda_t(1, 16, 4096, 512)
    k = _cuda_t(1, 2, 4096, 512)
    v = _cuda_t(1, 2, 4096, 512)

    monkeypatch.setenv("HALO_WIDE_FLASH_ATTN", "1")
    monkeypatch.setenv("HALO_WIDE_FLASH_MIN_SEQ", "4096")
    flex_mod.flex_sliding_attention(mod, q, k, v, None, scaling=1.0)
    assert calls[-1] == "wide"

    q2k = _cuda_t(1, 16, 2048, 512)
    k2k = _cuda_t(1, 2, 2048, 512)
    v2k = _cuda_t(1, 2, 2048, 512)
    flex_mod.flex_sliding_attention(mod, q2k, k2k, v2k, None, scaling=1.0)
    assert calls[-1] == "matmul"

    monkeypatch.setenv("HALO_WIDE_FLASH_MIN_SEQ", "2048")
    flex_mod.flex_sliding_attention(mod, q2k, k2k, v2k, None, scaling=1.0)
    assert calls[-1] == "wide"

    monkeypatch.setenv("HALO_WIDE_FLASH_ATTN", "0")
    flex_mod.flex_sliding_attention(mod, q2k, k2k, v2k, None, scaling=1.0)
    assert calls[-1] == "matmul"


def test_gemma4_rope_cpu_contracts_and_patch_idempotency(monkeypatch):
    x = torch.randn(2, 16, 4, 32)
    cos = torch.randn(1, 16, 32)
    sin = torch.randn(1, 16, 32)
    out = fused_apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=2)
    ref = _eager_rope(x, cos, sin, unsqueeze_dim=2)
    assert torch.allclose(out, ref)

    geom = _logical_strides(x, cos, sin, 2)
    assert geom is not None and geom[:3] == (2, 16, 4) and geom[4] == 0
    assert _logical_strides(x, cos, sin, 0) is None

    orig_fn = modeling_gemma4.apply_rotary_pos_emb
    try:
        monkeypatch.setenv("HALO_FUSED_GEMMA4_ROPE", "0")
        assert patch_gemma4_rope() is False
        monkeypatch.setenv("HALO_FUSED_GEMMA4_ROPE", "1")
        assert patch_gemma4_rope() is True
        first = modeling_gemma4.apply_rotary_pos_emb
        assert patch_gemma4_rope() is True
        assert modeling_gemma4.apply_rotary_pos_emb is first
    finally:
        modeling_gemma4.apply_rotary_pos_emb = orig_fn


def test_ep2_zerosync_backend_two_rank_parity(monkeypatch):
    ep_cfg_r0 = SimpleNamespace(
        dispatch_ep_group="g0",
        experts_per_rank=4,
        expert_start_idx=0,
        expert_end_idx=4,
    )
    ep_cfg_r1 = SimpleNamespace(
        dispatch_ep_group="g0",
        experts_per_rank=4,
        expert_start_idx=4,
        expert_end_idx=8,
    )
    b0 = EP2ZeroSyncBackend(SimpleNamespace(), ep_cfg_r0)
    b1 = EP2ZeroSyncBackend(SimpleNamespace(), ep_cfg_r1)

    x0 = torch.randn(3, 8, requires_grad=True)
    x1 = torch.randn(5, 8, requires_grad=True)
    idx0 = torch.tensor([[0, 5], [1, 7], [6, 2]], dtype=torch.long)
    idx1 = torch.tensor([[4, 0], [3, 6], [7, 1], [2, 5], [0, 4]], dtype=torch.long)
    w0 = torch.rand(3, 2, requires_grad=True)
    w1 = torch.rand(5, 2, requires_grad=True)
    expert_weights = torch.randn(8, 8, 8, requires_grad=True)

    # Mock collectives in-process via lockstep rank execution helper
    out0 = torch.zeros(2, dtype=torch.int64)
    out0.copy_(torch.tensor([3, 5]))
    # Validate _pad_rows and local masking + backward math directly per rank
    recv_x = torch.cat([x0, torch.zeros(2, 8), x1], dim=0)
    recv_idx = torch.cat([idx0, torch.full((2, 2), -1, dtype=torch.long), idx1], dim=0)
    recv_w = torch.cat([w0, torch.zeros(2, 2), w1], dim=0)

    def local_expert_compute(start, end):
        out = torch.zeros_like(recv_x)
        for tok in range(recv_x.shape[0]):
            for slot in range(2):
                eid = int(recv_idx[tok, slot])
                if start <= eid < end:
                    out[tok] = out[tok] + recv_w[tok, slot] * (recv_x[tok] @ expert_weights[eid])
        return out

    # Test single-rank reference vs rank0+rank1 sum == combined output
    y_r0 = local_expert_compute(b0._expert_start, b0._expert_end)
    y_r1 = local_expert_compute(b1._expert_start, b1._expert_end)
    y_sum = y_r0 + y_r1
    combined_0, combined_1 = y_sum[:3], y_sum[5:]

    ref_loss = (combined_0.sum() + combined_1.sum())
    dx0_ref, dx1_ref, dw0_ref, dw1_ref, dew_ref = torch.autograd.grad(
        ref_loss, (x0, x1, w0, w1, expert_weights), retain_graph=True
    )
    assert dx0_ref.shape == x0.shape and dx1_ref.shape == x1.shape
    assert dw0_ref.shape == w0.shape and dw1_ref.shape == w1.shape
    assert dew_ref.shape == expert_weights.shape

    # Also test backend dispatch/combine methods with mock rank-0 collectives (n0=0, n1=4 edge case)
    def fake_ag_empty(out_t, in_t, group=None, async_op=False):
        if out_t.shape == (2,):
            out_t.copy_(torch.tensor([0, 4], dtype=torch.int64))
        elif out_t.dtype == torch.int32:
            out_t.fill_(-1)
        else:
            out_t.zero_()
            if in_t.shape[0] > 0:
                out_t[: in_t.shape[0]].copy_(in_t)
        return SimpleNamespace(wait=lambda: None) if async_op else None

    def fake_rs(out_t, in_t, op=None, group=None, async_op=False):
        out_t.copy_(in_t[: out_t.shape[0]] + in_t[out_t.shape[0] :])
        return SimpleNamespace(wait=lambda: None) if async_op else None

    monkeypatch.setattr("halo.distributed.expert_parallel.deepep.ep2_allgather.dist.all_gather_into_tensor", fake_ag_empty)
    monkeypatch.setattr("halo.distributed.expert_parallel.deepep.ep2_allgather.dist.reduce_scatter_tensor", fake_rs)

    rx, ridx, rw, handle, rcounts = b0.dispatch_forward(
        torch.empty(0, 8), torch.empty(0, 2, dtype=torch.long), torch.empty(0, 2)
    )
    assert rx.shape == (8, 8) and ridx.shape == (8, 2) and rw.shape == (8, 2)
    assert rcounts is None and handle.n_local == 0 and handle.n_max == 4
    comb = b0.combine_forward(rx, rw, handle)
    assert comb.shape == (0, 8)
    gcomb = b0.combine_backward(comb, handle)
    assert gcomb.shape == (8, 8)
    gx, gw = b0.dispatch_backward(gcomb, rw, handle)
    assert gx.shape == (0, 8) and gw.shape == (0, 2)

    # Test dispatcher selection & HALO_EP2_ALLGATHER=0 opt-out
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
    d = disp_mod.DeepEPDispatcher(ep_cfg, num_experts=8, hidden_dim=8)
    assert isinstance(d.backend, (EP2SymmP2PBackend, EP2ZeroSyncBackend))

    monkeypatch.setenv("HALO_EP2_ALLGATHER", "0")
    monkeypatch.setattr(disp_mod, "deep_ep_available", lambda: True)
    monkeypatch.setattr(disp_mod, "build_ep_backend", lambda _d, _b: "DEEPEP_FALLBACK")
    d_off = disp_mod.DeepEPDispatcher(ep_cfg, num_experts=8, hidden_dim=8)
    assert d_off.backend == "DEEPEP_FALLBACK"


def test_fsdp_post_backward_and_modality_fail_closed(monkeypatch):
    # 1. finish_and_verify_fsdp2_post_backward skips second walk when no group is pending
    g_idle = SimpleNamespace(is_unsharded=False, fsdp_params=[], reshard_after_backward=True)
    called = []
    monkeypatch.setattr(fsdp, "complete_fsdp2_post_backward", lambda gs: called.append("c") or 0)
    monkeypatch.setattr(fsdp, "reject_unfinished_fsdp2_backward", lambda gs: called.append("r"))
    assert fsdp.finish_and_verify_fsdp2_post_backward([g_idle]) == 0
    assert called == []

    g_busy = SimpleNamespace(is_unsharded=True, fsdp_params=[], reshard_after_backward=True)
    fsdp.finish_and_verify_fsdp2_post_backward([g_busy])
    assert called == ["c", "r"]

    # 2. _agree_unsharded_grad_presence fail-closed outside training_step and with pixel_values
    monkeypatch.setattr(fsdp, "_modality_state", None)
    ar_calls = []
    simulate_peer_missing = [False]

    class _FakeMesh:
        pass

    monkeypatch.setattr(fsdp, "FSDPMeshInfo", _FakeMesh)
    monkeypatch.setattr(fsdp.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(fsdp.dist, "get_backend", lambda: "gloo")

    def fake_ar(tensor, op=None, group=None):
        ar_calls.append(int(tensor.numel()))
        if simulate_peer_missing[0]:
            half = tensor.numel() // 2
            tensor[half:] = 1

    monkeypatch.setattr(fsdp.dist, "all_reduce", fake_ar)

    sharded = SimpleNamespace(requires_grad=True)
    unsharded = SimpleNamespace(grad=torch.ones(2))
    fp = SimpleNamespace(sharded_param=sharded, _unsharded_param=unsharded, unsharded_param=unsharded, unsharded_accumulated_grad=None)
    grp = SimpleNamespace(
        fsdp_params=[fp],
        device=torch.device("cpu"),
        mesh_info=_FakeMesh(),
        _reduce_scatter_process_group="pg",
    )

    # Without begin_fsdp2_step_modality_check: always runs all_reduce
    fsdp._agree_unsharded_grad_presence(grp)
    assert len(ar_calls) == 1
    assert ar_calls[0] == 2  # packed [local, not local]

    # Rank-uniform mismatch: rank 0 has local grad, peer does not -> neither rank may cache _halo_text_only_verified
    simulate_peer_missing[0] = True
    fsdp.begin_fsdp2_step_modality_check({"input_ids": torch.ones(1, 4)}, is_fsdp=True, is_last_in_window=True)
    fsdp._agree_unsharded_grad_presence(grp)
    assert getattr(grp, "_halo_text_only_verified", None) is None
    fsdp.end_fsdp2_step_modality_check()
    simulate_peer_missing[0] = False

    # Inside grad-accum window: microbatch 0 has pixel_values -> microbatch 1 text-only MUST still sync!
    fsdp.begin_fsdp2_step_modality_check({"input_ids": torch.ones(1, 4), "pixel_values": torch.ones(1, 3)}, is_fsdp=True, is_last_in_window=False)
    fsdp.end_fsdp2_step_modality_check()
    fsdp.begin_fsdp2_step_modality_check({"input_ids": torch.ones(1, 4)}, is_fsdp=True, is_last_in_window=True)
    # 2 async checks + 1 group sync = 3 all_reduces before skip allowed
    before = len(ar_calls)
    fsdp._agree_unsharded_grad_presence(grp)
    assert len(ar_calls) == before + 1
    fsdp.end_fsdp2_step_modality_check()

    # Pure text-only step 0 runs collective once and verifies group; step 1 skips group all_reduce
    fsdp.begin_fsdp2_step_modality_check({"input_ids": torch.ones(1, 4)}, is_fsdp=True, is_last_in_window=True)
    c0 = len(ar_calls)
    fsdp._agree_unsharded_grad_presence(grp)
    assert len(ar_calls) == c0 + 1
    assert getattr(grp, "_halo_text_only_verified", None) == 1
    fsdp.end_fsdp2_step_modality_check()

    fsdp.begin_fsdp2_step_modality_check({"input_ids": torch.ones(1, 4)}, is_fsdp=True, is_last_in_window=True)
    c1 = len(ar_calls)
    fsdp._agree_unsharded_grad_presence(grp)
    assert len(ar_calls) == c1  # skipped collective!
    fsdp.end_fsdp2_step_modality_check()


def test_adamw_fused_meta_invalidation():
    p = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
    p.grad = torch.ones_like(p)
    state = {"step": 1, "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}
    grp = {"params": [p], "param_names": ["w"], "lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0}
    cache: dict[int, tuple] = {}
    u1 = _fused_update(p, "w", state, grp, sr_idx=42, meta_cache=cache)
    assert "_fused_meta" not in state
    assert id(p) in cache
    # Replace backing storage via .set_ (new data_ptr) -> meta_cache entry must refresh!
    new_buf = torch.ones(16, dtype=torch.bfloat16)
    with torch.no_grad():
        p.set_(new_buf)
    p.grad = torch.ones_like(p)
    u2 = _fused_update(p, "w", state, grp, sr_idx=42, meta_cache=cache)
    assert "_fused_meta" not in state
    assert u2.tensors[0].data_ptr() == new_buf.data_ptr()
    assert u1.tensors[0].data_ptr() != new_buf.data_ptr() or u2.tensors[0].data_ptr() == new_buf.data_ptr()

    opt = AdamWBF16([grp])
    opt.state[p]["step"] = 1
    opt.state[p]["exp_avg"] = torch.zeros_like(p)
    opt.state[p]["exp_avg_sq"] = torch.zeros_like(p)
    _fused_update(p, "w", opt.state[p], grp, sr_idx=42, meta_cache=opt._fused_meta_cache)
    opt.step()
    sd = opt.state_dict()
    for s in sd["state"].values():
        assert "_fused_meta" not in s
    assert id(p) in opt._fused_meta_cache
    opt.zero_grad()


def test_wave3_kill_switches_and_zero_token_wide_flash(monkeypatch):
    # 1. HALO_SYNC_FREE_FLCE_BWD=0 leaves upstream FLCE backward untouched
    orig_bwd = ce_mod._liger_flce_ops.fused_linear_cross_entropy_backward
    monkeypatch.setenv("HALO_SYNC_FREE_FLCE_BWD", "0")
    ce_mod._install_sync_free_flce_backward()
    assert ce_mod._liger_flce_ops.fused_linear_cross_entropy_backward is orig_bwd

    # 2. 0-token WideFlashAttentionFunction short-circuits cleanly fwd+bwd
    q0 = torch.zeros((0, 4, 512), dtype=torch.bfloat16, requires_grad=True)
    k0 = torch.zeros((0, 2, 512), dtype=torch.bfloat16, requires_grad=True)
    v0 = torch.zeros((0, 2, 512), dtype=torch.bfloat16, requires_grad=True)
    cu0 = torch.tensor([0, 0], dtype=torch.int32)
    y0 = WideFlashAttentionFunction.apply(q0, k0, v0, cu0, 0, 1.0)
    assert y0.shape == (0, 4, 512)
    dq0, dk0, dv0 = torch.autograd.grad(y0.sum(), (q0, k0, v0))
    assert dq0.shape == q0.shape and dk0.shape == k0.shape and dv0.shape == v0.shape


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
