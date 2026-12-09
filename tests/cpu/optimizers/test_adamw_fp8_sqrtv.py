#!/usr/bin/env python
"""CPU unit tests for the multi-tensor FP8 SqrtV AdamWBF16 path: eligibility gating, env toggle,
host launch tables, state_dict round-trip and cross-format conversion (plain + DTensor), and SM90/SM100 PTX."""

from __future__ import annotations

import copy
import os
import re
import types
from collections import Counter

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import triton
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.tensor import DeviceMesh, DTensor, Shard
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.optimizers import adamw_bf16, adamw_fp8_sqrtv
from halo.optimizers.adamw_bf16 import AdamWBF16, adamw_bf16_optimizer_from_args
from halo.optimizers.adamw_fp8_sqrtv import (
    _FP8_CAPTURE_RESERVE_SLOTS,
    _FP8_NUM_WARPS,
    _FP8_ROW_FIRST_PROGRAM,
    _FP8_ROW_N_BLOCKS,
    _FP8_ROW_SEED,
    _FP8_SUBBLOCKS,
    _FP8_TILES_PER_PROGRAM,
    FP8_MAX_TENSORS_PER_LAUNCH,
    FP8_SCALE_BLOCK_SIZE,
    _adamw_fp8_sqrtv_kernel,
    build_fp8_launch_tables,
    dequantize_fp8_moment_to_bf16,
    fp8_sqrtv_enabled,
    init_fp8_sqrtv_state,
    is_fp8_sqrtv_eligible,
    is_fp8_sqrtv_state,
    launch_fp8_sqrtv_fused,
    make_fp8_fused_update,
    quantize_moment_to_fp8_blockwise,
)
from halo.optimizers.muon import build_muon_optimizer
from halo.runtime.dtensor import to_local


class _FakeCudaParameter(nn.Parameter):
    @property
    def is_cuda(self) -> bool:
        return True


def test_fp8_eligibility_requires_bf16_contiguous_2d_hidden_multiple_of_128():
    assert is_fp8_sqrtv_eligible(torch.zeros(2, 64, dtype=torch.bfloat16))
    assert is_fp8_sqrtv_eligible(torch.zeros(2816, 704, dtype=torch.bfloat16))
    assert is_fp8_sqrtv_eligible(torch.zeros(4, 2816, 704, dtype=torch.bfloat16), "model.layers.0.experts.down_proj")
    assert is_fp8_sqrtv_eligible(
        torch.zeros(2816, 704, dtype=torch.bfloat16), "model.layers.0.self_attn.q_proj.weight"
    )
    assert is_fp8_sqrtv_eligible(
        torch.zeros(2816, 704, dtype=torch.bfloat16), "model.layers.0.shared_experts.gate_proj.weight"
    )
    # 0D/1D norms, scales, biases, and misaligned/non-bf16/non-contiguous tensors stay BF16.
    assert not is_fp8_sqrtv_eligible(torch.zeros((), dtype=torch.bfloat16))
    assert not is_fp8_sqrtv_eligible(torch.zeros(128, dtype=torch.bfloat16))
    assert not is_fp8_sqrtv_eligible(torch.zeros(2816, dtype=torch.bfloat16), "model.layers.0.input_layernorm.weight")
    assert not is_fp8_sqrtv_eligible(torch.zeros(0, 128, dtype=torch.bfloat16))
    assert not is_fp8_sqrtv_eligible(torch.zeros(1, 64, dtype=torch.bfloat16))
    assert not is_fp8_sqrtv_eligible(torch.zeros(1, 129, dtype=torch.bfloat16))
    assert not is_fp8_sqrtv_eligible(torch.zeros(2, 64, dtype=torch.float32))
    assert not is_fp8_sqrtv_eligible(torch.zeros(16, 16, dtype=torch.bfloat16).t())
    # High-sensitivity 2D/3D roles (embeddings/heads, routers, LoRA, convs) stay BF16.
    w = torch.zeros(128, 2816, dtype=torch.bfloat16)
    for excluded_name in (
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "model.embed_vision.embedding_projection.weight",
        "model.layers.0.router.proj.weight",
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.self_attn.q_proj.lora_A.default.weight",
        "model.layers.0.short_conv.conv1d.weight",
        "shared.weight",
        "score.weight",
    ):
        assert not is_fp8_sqrtv_eligible(w, excluded_name), excluded_name


@pytest.mark.parametrize(
    ("cap", "env_val", "expected"),
    [
        ((9, 0), None, True),
        ((10, 0), None, True),
        ((10, 3), None, True),
        ((12, 0), None, True),
        ((8, 9), None, False),
        ((8, 0), None, False),
        ((9, 0), "0", False),
        ((9, 0), "false", False),
        ((9, 0), "1", True),
        ((8, 9), "1", False),
    ],
)
def test_fp8_env_flag_gating_by_compute_capability(monkeypatch, cap, env_val, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: cap)
    if env_val is None:
        monkeypatch.delenv("HALO_ADAMW_FP8_SQRTV", raising=False)
    else:
        monkeypatch.setenv("HALO_ADAMW_FP8_SQRTV", env_val)
    assert fp8_sqrtv_enabled(torch.device("cuda", 0)) is expected
    assert fp8_sqrtv_enabled(torch.device("cpu")) is False
    assert fp8_sqrtv_enabled(torch.device("cuda", 0), override=True) is True
    assert fp8_sqrtv_enabled(torch.device("cuda", 0), override=False) is False


def test_build_fp8_launch_tables_addresses_every_role_and_program_count():
    per_prog = _FP8_SUBBLOCKS * _FP8_TILES_PER_PROGRAM * FP8_SCALE_BLOCK_SIZE  # 16,384
    shared_p = torch.zeros(per_prog + 4096, dtype=torch.bfloat16)
    params = [
        shared_p[1024:1152],  # 128 elems -> 1 block -> 1 tile -> 1 program
        shared_p[0:1024],  # 1024 elems -> 8 blocks -> 1 tile -> 1 program (negative offset!)
        torch.zeros(per_prog + 128, dtype=torch.bfloat16),  # 16,512 elems -> 129 blocks -> 17 tiles -> 2 programs
    ]
    group = {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01}
    updates = []
    for i, p in enumerate(params):
        p = nn.Parameter(p)
        p.grad = torch.zeros_like(p)
        st = {"step": i + 1}
        init_fp8_sqrtv_state(p, st)
        updates.append(make_fp8_fused_update(p, f"w{i}", st, group, sr_key=adamw_bf16._SR_KEY))

    index, hparams, num_programs = build_fp8_launch_tables(updates)
    rows = index.tolist()
    assert rows[_FP8_ROW_N_BLOCKS] == [1, 8, 129]
    assert rows[_FP8_ROW_FIRST_PROGRAM] == [0, 1, 2]
    assert num_programs == 4
    assert rows[_FP8_ROW_SEED] == [u.seed for u in updates]
    assert rows[3][1] < 0, "second param sits before first param base: negative int64 offset"
    for role in range(6):
        base = updates[0].tensors[role]
        for u, off in zip(updates, rows[3 + role], strict=True):
            t = u.tensors[role]
            assert base.data_ptr() + off * t.element_size() == t.data_ptr()
    assert hparams.shape == (8, 3) and hparams.dtype == torch.float32


def test_launch_fp8_rejects_bad_table_size_and_ineligible_tensors():
    p = nn.Parameter(torch.zeros(128, dtype=torch.bfloat16))
    p.grad = torch.zeros_like(p)
    st = {"step": 1}
    init_fp8_sqrtv_state(p, st)
    u = make_fp8_fused_update(
        p, "w", st, {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0}, sr_key=1
    )
    index, hparams, num_programs = build_fp8_launch_tables([u, u, u])
    with pytest.raises(ValueError, match="power-of-two table"):
        launch_fp8_sqrtv_fused([u, u, u], index, hparams, num_programs, None, None, table_size=2)
    with pytest.raises(ValueError, match="power-of-two table"):
        launch_fp8_sqrtv_fused([u, u, u], index, hparams, num_programs, None, None, table_size=3)

        bad_p = nn.Parameter(torch.zeros(64, dtype=torch.bfloat16))
        bad_p.grad = torch.zeros_like(bad_p)
        with pytest.raises(ValueError, match="numel%128==0"):
            make_fp8_fused_update(
                bad_p,
                "bad",
                {
                    "step": 1,
                    "exp_avg": torch.zeros(64, dtype=torch.float8_e4m3fn),
                    "exp_avg_sq": torch.zeros(64, dtype=torch.float8_e4m3fn),
                    "exp_avg_scale": torch.zeros(1, dtype=torch.bfloat16),
                    "exp_avg_sq_scale": torch.zeros(1, dtype=torch.bfloat16),
                },
                {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0},
                sr_key=1,
            )


def test_adamw_bf16_routes_eligible_params_to_fp8_and_small_params_to_bf16(monkeypatch):
    fp8_launches: list[tuple[list[int], torch.Tensor | None]] = []
    bf16_launches: list[tuple[list[int], torch.Tensor | None]] = []

    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(adamw_bf16, "_tensors_per_launch", lambda dev: 256)
    monkeypatch.setattr(
        adamw_bf16,
        "fused_adam_fp8_sqrtv_step",
        lambda updates, scale, skip: fp8_launches.append(([id(u.param) for u in updates], scale)),
    )
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused",
        lambda updates, index, hp, nprog, scale, skip, width: bf16_launches.append(
            ([id(u.param) for u in updates], scale)
        ),
    )

    p_big1 = _FakeCudaParameter(torch.randn(2, 128, dtype=torch.bfloat16))
    p_big2 = _FakeCudaParameter(torch.randn(8, 128, dtype=torch.bfloat16))
    p_norm = _FakeCudaParameter(torch.randn(256, dtype=torch.bfloat16))
    p_embed = _FakeCudaParameter(torch.randn(4, 128, dtype=torch.bfloat16))
    p_router = _FakeCudaParameter(torch.randn(4, 128, dtype=torch.bfloat16))
    p_small = _FakeCudaParameter(torch.randn(2, 32, dtype=torch.bfloat16))
    p_odd = _FakeCudaParameter(torch.randn(2, 65, dtype=torch.bfloat16))
    p_fp32 = nn.Parameter(torch.randn(2, 128, dtype=torch.float32))
    named = [
        ("model.layers.0.mlp.up_proj.weight", p_big1),
        ("model.layers.0.experts.down_proj", p_big2),
        ("model.layers.0.input_layernorm.weight", p_norm),
        ("model.embed_tokens.weight", p_embed),
        ("model.layers.0.router.proj.weight", p_router),
        ("model.layers.0.small.weight", p_small),
        ("model.layers.0.odd.weight", p_odd),
        ("model.layers.0.fp32.weight", p_fp32),
    ]
    for _, p in named:
        p.grad = torch.randn_like(p)

    opt = AdamWBF16(named, lr=1e-3, fp8_sqrtv=True)
    clip = torch.tensor(0.5)
    opt.defer_grad_scale(clip)
    bf16_params = [p_big1, p_big2, p_norm, p_embed, p_router, p_small, p_odd]
    versions_before = [p._version for p in bf16_params]
    opt.step()

    assert [ids for ids, _ in fp8_launches] == [[id(p_big1), id(p_big2)]]
    assert torch.equal(fp8_launches[0][1], clip)
    assert sorted(pid for ids, _ in bf16_launches for pid in ids) == sorted(
        [id(p_norm), id(p_embed), id(p_router), id(p_small), id(p_odd)]
    )
    assert all(torch.equal(scale, clip) for _, scale in bf16_launches)
    assert [p._version for p in bf16_params] == [v + 1 for v in versions_before]

    for p in (p_big1, p_big2):
        st = opt.state[p]
        assert is_fp8_sqrtv_state(st)
        assert st["exp_avg"].shape == p.shape
        assert st["exp_avg_sq"].shape == p.shape
        assert st["exp_avg_scale"].shape == (p.numel() // FP8_SCALE_BLOCK_SIZE,)
        assert st["exp_avg_sq_scale"].shape == (p.numel() // FP8_SCALE_BLOCK_SIZE,)
    for p in (p_norm, p_embed, p_router, p_small, p_odd):
        st = opt.state[p]
        assert not is_fp8_sqrtv_state(st)
        assert st["exp_avg"].dtype == torch.bfloat16
        assert st["exp_avg_sq"].dtype == torch.bfloat16


def test_quantize_dequantize_roundtrip_and_state_dict_conversion():
    torch.manual_seed(0)
    m = torch.randn(4, 128, dtype=torch.bfloat16) * 0.05
    v = torch.rand(4, 128, dtype=torch.bfloat16) * 1e-4 + 1e-6

    mq, ms = quantize_moment_to_fp8_blockwise(m, take_sqrt=False)
    svq, svs = quantize_moment_to_fp8_blockwise(v, take_sqrt=True)
    assert mq.dtype == torch.float8_e4m3fn and ms.dtype == torch.bfloat16 and ms.shape == (4,)
    assert svq.dtype == torch.float8_e4m3fn and svs.dtype == torch.bfloat16 and svs.shape == (4,)

    m_rec = dequantize_fp8_moment_to_bf16(mq, ms, square=False)
    v_rec = dequantize_fp8_moment_to_bf16(svq, svs, square=True)
    assert m_rec.dtype == torch.bfloat16 and v_rec.dtype == torch.bfloat16
    assert (m_rec.float() - m.float()).abs().max() < 0.015
    assert ((v_rec.float() - v.float()).abs() / v.float().clamp_min(1e-8)).mean() < 0.05

    p_fp8 = _FakeCudaParameter(torch.randn(4, 128, dtype=torch.bfloat16))
    opt_fp8 = AdamWBF16([("w", p_fp8)], lr=1e-3, fp8_sqrtv=True)
    opt_fp8.state[p_fp8] = {
        "step": 7,
        "exp_avg": mq.clone(),
        "exp_avg_sq": svq.clone(),
        "exp_avg_scale": ms.clone(),
        "exp_avg_sq_scale": svs.clone(),
    }
    saved_fp8 = copy.deepcopy(opt_fp8.state_dict())

    # 1. FP8 -> FP8 preserves exact FP8 dtypes and bit patterns.
    p_fp8_2 = _FakeCudaParameter(p_fp8.detach().clone())
    opt_fp8_2 = AdamWBF16([("w", p_fp8_2)], lr=1e-3, fp8_sqrtv=True)
    opt_fp8_2.load_state_dict(copy.deepcopy(saved_fp8))
    st2 = opt_fp8_2.state[p_fp8_2]
    assert is_fp8_sqrtv_state(st2)
    assert torch.equal(st2["exp_avg"].view(torch.uint8), mq.view(torch.uint8))
    assert torch.equal(st2["exp_avg_sq"].view(torch.uint8), svq.view(torch.uint8))
    assert torch.equal(st2["exp_avg_scale"], ms)
    assert torch.equal(st2["exp_avg_sq_scale"], svs)

    # 2. FP8 -> BF16 (disabled) dequantizes back to BF16 and drops scale keys.
    p_bf16 = _FakeCudaParameter(p_fp8.detach().clone())
    opt_bf16 = AdamWBF16([("w", p_bf16)], lr=1e-3, fp8_sqrtv=False)
    opt_bf16.load_state_dict(copy.deepcopy(saved_fp8))
    st_b = opt_bf16.state[p_bf16]
    assert not is_fp8_sqrtv_state(st_b)
    assert "exp_avg_scale" not in st_b and "exp_avg_sq_scale" not in st_b
    assert st_b["exp_avg"].dtype == torch.bfloat16 and st_b["exp_avg_sq"].dtype == torch.bfloat16
    assert torch.equal(st_b["exp_avg"], m_rec) and torch.equal(st_b["exp_avg_sq"], v_rec)

    # 2b. FP8 checkpoint restored into an excluded name (embed_tokens) dequantizes cleanly back to BF16.
    p_emb = _FakeCudaParameter(p_fp8.detach().clone())
    opt_emb = AdamWBF16([("model.embed_tokens.weight", p_emb)], lr=1e-3, fp8_sqrtv=True)
    opt_emb.load_state_dict(copy.deepcopy(saved_fp8))
    st_emb = opt_emb.state[p_emb]
    assert not is_fp8_sqrtv_state(st_emb)
    assert torch.equal(st_emb["exp_avg"], m_rec) and torch.equal(st_emb["exp_avg_sq"], v_rec)

    # 3. Legacy BF16 -> FP8 quantizes seamlessly on load.
    saved_bf16 = copy.deepcopy(opt_bf16.state_dict())
    p_fp8_3 = _FakeCudaParameter(p_fp8.detach().clone())
    opt_fp8_3 = AdamWBF16([("w", p_fp8_3)], lr=1e-3, fp8_sqrtv=True)
    opt_fp8_3.load_state_dict(copy.deepcopy(saved_bf16))
    st3 = opt_fp8_3.state[p_fp8_3]
    assert is_fp8_sqrtv_state(st3)
    assert st3["exp_avg"].dtype == torch.float8_e4m3fn
    assert st3["exp_avg_sq"].dtype == torch.float8_e4m3fn
    assert st3["exp_avg_scale"].shape == (4,)


def test_dcp_sharded_state_dict_roundtrip_mixed_dtensor_and_plain(monkeypatch):
    """FSDP2 DTensor + plain EP tensor state_dict round-trip via PyTorch DCP preserves FP8 + shapes."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29541"
    dist.init_process_group("gloo", rank=0, world_size=1)
    try:
        mesh = DeviceMesh("cpu", [0])

        class _MixedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.dense = nn.Parameter(
                    DTensor.from_local(torch.randn(8, 128, dtype=torch.bfloat16), mesh, [Shard(0)])
                )
                self.expert = nn.Parameter(torch.randn(4, 128, dtype=torch.bfloat16))
                self.norm = nn.Parameter(torch.randn(64, dtype=torch.bfloat16))

        m1 = _MixedModel()
        opt1 = AdamWBF16(m1.named_parameters(), lr=1e-3, fp8_sqrtv=True)
        for p in (m1.dense, m1.expert):
            st = {"step": 5}
            init_fp8_sqrtv_state(p, st)
            to_local(st["exp_avg_scale"]).fill_(0.25)
            to_local(st["exp_avg_sq_scale"]).fill_(0.125)
            opt1.state[p] = st
        assert isinstance(opt1.state[m1.dense]["exp_avg_scale"], DTensor)
        assert isinstance(opt1.state[m1.dense]["exp_avg_sq_scale"], DTensor)
        opt1.state[m1.norm] = {
            "step": 5,
            "exp_avg": torch.zeros_like(m1.norm),
            "exp_avg_sq": torch.zeros_like(m1.norm),
        }

        osd = get_optimizer_state_dict(m1, opt1, options=StateDictOptions(full_state_dict=False, cpu_offload=True))
        m2 = _MixedModel()
        opt2 = AdamWBF16(m2.named_parameters(), lr=1e-3, fp8_sqrtv=True)
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        monkeypatch.setattr(adamw_bf16, "_tensors_per_launch", lambda dev: 256)
        monkeypatch.setattr(
            adamw_bf16,
            "fused_adam_fp8_sqrtv_step",
            lambda updates, scale, skip: None,
        )
        monkeypatch.setattr(adamw_bf16, "_fused_adam_bf16_step", lambda updates, scale, skip: None)
        set_optimizer_state_dict(
            m2,
            opt2,
            optim_state_dict=copy.deepcopy(osd),
            options=StateDictOptions(full_state_dict=False, broadcast_from_rank0=False, strict=False),
        )
        for p in (m2.dense, m2.expert):
            st = opt2.state[p]
            assert is_fp8_sqrtv_state(st)
            assert st["exp_avg"].shape == p.shape
            assert st["exp_avg_sq"].shape == p.shape
            assert torch.equal(
                to_local(st["exp_avg_scale"]), torch.full((p.numel() // 128,), 0.25, dtype=torch.bfloat16)
            )
        assert isinstance(opt2.state[m2.dense]["exp_avg"], DTensor)
        assert isinstance(opt2.state[m2.dense]["exp_avg_scale"], DTensor)
        assert opt2.state[m2.dense]["exp_avg_scale"].placements == (Shard(0),)
        assert not is_fp8_sqrtv_state(opt2.state[m2.norm])
        assert opt2.state[m2.norm]["exp_avg"].dtype == torch.bfloat16
    finally:
        dist.destroy_process_group()


def test_muon_load_state_dict_preserves_scalar_fp8_moments_and_clears_caches(monkeypatch):
    """Muon.load_state_dict must box/unbox scalar_optimizer's FP8 moments (preserving eligible 2D+ tensors and
    dequantizing legacy 1D norm FP8 states cleanly to BF16) while clearing stale meta caches."""
    model = nn.Sequential(nn.Linear(16, 16, bias=False), nn.LayerNorm(128)).to(torch.bfloat16)
    opt = build_muon_optimizer(model, lr=1e-2, ns_use_kernels=False)
    scalar_opt = opt.scalar_optimizer
    assert scalar_opt is not None
    scalar_opt._fp8_sqrtv = True

    # Legacy 1D norm FP8 state dequantizes cleanly to BF16 on restore.
    norm_w = model[1].weight
    st = {"step": 4}
    init_fp8_sqrtv_state(norm_w, st)
    st["exp_avg"].copy_(torch.full((128,), 3.0).to(torch.float8_e4m3fn))
    st["exp_avg_sq"].copy_(torch.full((128,), 12.0).to(torch.float8_e4m3fn))
    st["exp_avg_scale"].fill_(0.5)
    st["exp_avg_sq_scale"].fill_(0.25)
    scalar_opt.state[norm_w] = st

    saved = copy.deepcopy(opt.state_dict())

    model2 = nn.Sequential(nn.Linear(16, 16, bias=False), nn.LayerNorm(128)).to(torch.bfloat16)
    opt2 = build_muon_optimizer(model2, lr=1e-2, ns_use_kernels=False)
    opt2.scalar_optimizer._fp8_sqrtv = True
    opt2.scalar_optimizer._fp8_meta_cache[999] = ("stale",)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    opt2.load_state_dict(copy.deepcopy(saved))

    restored = opt2.scalar_optimizer.state[model2[1].weight]
    assert not is_fp8_sqrtv_state(restored)
    assert torch.equal(restored["exp_avg"], torch.full((128,), 1.5, dtype=torch.bfloat16))
    assert torch.equal(restored["exp_avg_sq"], torch.full((128,), 9.0, dtype=torch.bfloat16))
    assert opt2.scalar_optimizer._fp8_meta_cache == {}

    # Eligible 2D+ param in scalar_optimizer preserves exact FP8 bits across Muon.load_state_dict.
    w_muon = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
    w_sc = nn.Parameter(torch.randn(2, 64, dtype=torch.bfloat16))
    sc_opt1 = AdamWBF16([("w_sc", w_sc)], lr=1e-3, fp8_sqrtv=True)
    m_opt1 = type(opt)(
        params=[{"params": [w_muon], "param_names": ["w_muon"], "weight_decay": 0.0}],
        lr=1e-2,
        ns_use_kernels=False,
        scalar_optimizer=sc_opt1,
    )
    st2d = {"step": 6}
    init_fp8_sqrtv_state(w_sc, st2d)
    st2d["exp_avg"].copy_(torch.full((2, 64), 3.0).to(torch.float8_e4m3fn))
    st2d["exp_avg_sq"].copy_(torch.full((2, 64), 12.0).to(torch.float8_e4m3fn))
    st2d["exp_avg_scale"].fill_(0.5)
    st2d["exp_avg_sq_scale"].fill_(0.25)
    sc_opt1.state[w_sc] = st2d
    saved2d = copy.deepcopy(m_opt1.state_dict())

    w_muon2 = nn.Parameter(w_muon.detach().clone())
    w_sc2 = nn.Parameter(w_sc.detach().clone())
    sc_opt2 = AdamWBF16([("w_sc", w_sc2)], lr=1e-3, fp8_sqrtv=True)
    sc_opt2._fp8_meta_cache[777] = ("stale",)
    m_opt2 = type(opt)(
        params=[{"params": [w_muon2], "param_names": ["w_muon"], "weight_decay": 0.0}],
        lr=1e-2,
        ns_use_kernels=False,
        scalar_optimizer=sc_opt2,
    )
    m_opt2.load_state_dict(copy.deepcopy(saved2d))
    restored2d = sc_opt2.state[w_sc2]
    assert is_fp8_sqrtv_state(restored2d)
    assert torch.equal(restored2d["exp_avg"].view(torch.uint8), st2d["exp_avg"].view(torch.uint8))
    assert torch.equal(restored2d["exp_avg_sq"].view(torch.uint8), st2d["exp_avg_sq"].view(torch.uint8))
    assert torch.equal(restored2d["exp_avg_scale"], st2d["exp_avg_scale"])
    assert torch.equal(restored2d["exp_avg_sq_scale"], st2d["exp_avg_sq_scale"])
    assert sc_opt2._fp8_meta_cache == {}

    # Loading that same FP8 checkpoint into an excluded live name preserves live param_names and dequantizes to BF16.
    w_muon3 = nn.Parameter(w_muon.detach().clone())
    w_emb3 = nn.Parameter(w_sc.detach().clone())
    sc_opt3 = AdamWBF16([("model.embed_tokens.weight", w_emb3)], lr=1e-3, fp8_sqrtv=True)
    m_opt3 = type(opt)(
        params=[{"params": [w_muon3], "param_names": ["w_muon"], "weight_decay": 0.0}],
        lr=1e-2,
        ns_use_kernels=False,
        scalar_optimizer=sc_opt3,
    )
    m_opt3.load_state_dict(copy.deepcopy(saved2d))
    assert sc_opt3.param_groups[0]["param_names"] == ["model.embed_tokens.weight"]
    restored_emb = sc_opt3.state[w_emb3]
    assert not is_fp8_sqrtv_state(restored_emb)
    assert torch.equal(restored_emb["exp_avg"], torch.full((2, 64), 1.5, dtype=torch.bfloat16))
    assert torch.equal(restored_emb["exp_avg_sq"], torch.full((2, 64), 9.0, dtype=torch.bfloat16))


def test_live_env_toggle_dispatches_existing_state_by_actual_format_without_cache_crash(monkeypatch):
    """Flipping HALO_ADAMW_FP8_SQRTV mid-run keeps initialized FP8 params on FP8 and BF16 params on BF16."""
    fp8_ids: list[int] = []
    bf16_ids: list[int] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (9, 0))
    monkeypatch.setattr(adamw_fp8_sqrtv, "is_sm90_or_newer", lambda dev: True)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(adamw_bf16, "_tensors_per_launch", lambda dev: 256)
    monkeypatch.setattr(
        adamw_bf16,
        "fused_adam_fp8_sqrtv_step",
        lambda updates, scale, skip: fp8_ids.extend(id(u.param) for u in updates),
    )
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused",
        lambda updates, index, hp, nprog, scale, skip, width: bf16_ids.extend(id(u.param) for u in updates),
    )

    p1 = _FakeCudaParameter(torch.randn(2, 128, dtype=torch.bfloat16))
    p2 = _FakeCudaParameter(torch.randn(2, 128, dtype=torch.bfloat16))
    opt = AdamWBF16([("p1", p1), ("p2", p2)], lr=1e-3)

    # Step 1: env=1 -> p1 initializes FP8; p2 has no grad yet.
    monkeypatch.setenv("HALO_ADAMW_FP8_SQRTV", "1")
    p1.grad = torch.randn_like(p1)
    p2.grad = None
    opt.step()
    assert fp8_ids == [id(p1)] and bf16_ids == []

    # Step 2: flip env=0 mid-run -> p1 stays on FP8 (no _fused_meta_cache crash!), p2 initializes BF16.
    fp8_ids.clear()
    bf16_ids.clear()
    monkeypatch.setenv("HALO_ADAMW_FP8_SQRTV", "0")
    p1.grad = torch.randn_like(p1)
    p2.grad = torch.randn_like(p2)
    opt.step()
    assert fp8_ids == [id(p1)] and bf16_ids == [id(p2)]
    assert is_fp8_sqrtv_state(opt.state[p1])
    assert not is_fp8_sqrtv_state(opt.state[p2])


def test_capture_reserve_preallocates_multi_launch_slots():
    assert _FP8_CAPTURE_RESERVE_SLOTS >= 16


def test_build_log_reports_fp8_moments_while_keeping_named_step_contract(monkeypatch, caplog):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (9, 0))
    monkeypatch.setattr(adamw_fp8_sqrtv, "is_sm90_or_newer", lambda dev: True)
    monkeypatch.delenv("HALO_ADAMW_FP8_SQRTV", raising=False)
    adamw_bf16._tensors_per_launch.cache_clear()
    try:
        model = nn.Module()
        model.weight = _FakeCudaParameter(torch.zeros(16, 128, dtype=torch.bfloat16))
        args = types.SimpleNamespace(
            weight_decay=0.0, learning_rate=1e-3, adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8
        )
        with caplog.at_level("INFO", logger=adamw_bf16.logger.name):
            adamw_bf16_optimizer_from_args(model, args, ["weight"])
        (line,) = [r.getMessage() for r in caplog.records if "AdamWBF16 optimizer" in r.getMessage()]
        assert "(SR, fused Triton step, up to 256 per launch)" in line
        assert "FP8 SqrtV moments" in line
    finally:
        adamw_bf16._tensors_per_launch.cache_clear()


@pytest.mark.parametrize("arch", (90, 100), ids=("sm90", "sm100"))
@pytest.mark.parametrize(("has_scale", "has_skip"), ((False, False), (True, True)), ids=("plain", "clip_and_skip"))
def test_compiled_fp8_sqrtv_ptx_uses_native_e4m3_evict_first_and_zero_spills(arch, has_scale, has_skip):
    target = GPUTarget("cuda", arch, 32)
    sig = {
        "p_base": "*bf16",
        "grad_base": "*bf16",
        "mq_base": "*fp8e4nv",
        "svq_base": "*fp8e4nv",
        "ms_base": "*bf16",
        "svs_base": "*bf16",
        "index_table": "*i64",
        "hparam_table": "*fp32",
        "num_tensors": "i32",
        "grad_scale_ptr": "*fp32" if has_scale else "*bf16",
        "skip_ptr": "*i1" if has_skip else "*bf16",
        "HAS_GRAD_SCALE": "constexpr",
        "HAS_SKIP": "constexpr",
        "P_ALIGNED": "constexpr",
        "GRAD_ALIGNED": "constexpr",
        "MQ_ALIGNED": "constexpr",
        "SVQ_ALIGNED": "constexpr",
        "TABLE_SIZE": "constexpr",
        "TILES_PER_PROGRAM": "constexpr",
        "SUBBLOCKS": "constexpr",
    }
    names = _adamw_fp8_sqrtv_kernel.arg_names
    div_args = ("p_base", "grad_base", "mq_base", "svq_base", "ms_base", "svs_base", "index_table", "hparam_table")
    attrs = {(names.index(a),): [["tt.divisibility", 16]] for a in div_args}
    src = ASTSource(
        fn=_adamw_fp8_sqrtv_kernel,
        signature=sig,
        constexprs={
            "HAS_GRAD_SCALE": has_scale,
            "HAS_SKIP": has_skip,
            "P_ALIGNED": True,
            "GRAD_ALIGNED": True,
            "MQ_ALIGNED": True,
            "SVQ_ALIGNED": True,
            "TABLE_SIZE": FP8_MAX_TENSORS_PER_LAUNCH,
            "TILES_PER_PROGRAM": _FP8_TILES_PER_PROGRAM,
            "SUBBLOCKS": _FP8_SUBBLOCKS,
        },
        attrs=attrs,
    )
    compiled = triton.compile(
        src,
        target=target,
        options={"num_warps": _FP8_NUM_WARPS, "num_stages": 1},
    )
    ptx = compiled.asm["ptx"]
    assert f'ttg.target = "cuda:{arch}"' in compiled.asm["ttgir"]
    cvts = Counter(c.split()[0] for c in re.findall(r"cvt\.[^\n]*e4m3[^\n]*", ptx))
    assert cvts["cvt.rn.satfinite.e4m3x2.f32"] >= 4, cvts
    assert cvts["cvt.rn.f16x2.e4m3x2"] >= 4, cvts
    assert len(re.findall(r"\bld\.local\b", ptx)) == 0
    assert len(re.findall(r"\bst\.local\b", ptx)) == 0
    assert "L1::evict_first" in ptx
    assert "ld.global.L1::evict_first.L2::cache_hint.v4.b32" in ptx
    assert "st.global.L1::evict_first.L2::cache_hint.v4.b32" in ptx
    assert compiled.metadata.shared <= 64
    if has_skip:
        assert "ld.global.b8" in ptx


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
