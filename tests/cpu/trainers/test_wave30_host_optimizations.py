"""CPU unit tests for Wave 30 trainer, DP clipping, and host-overhead optimizations."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.models.attention import backend_setup as attn_setup
from halo.trainers.distributed_trainer import _ensure_fast_model_train
from halo.trainers.parallelism import grad_clipping as gc_mod
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin


def test_fast_model_train_latch_and_invalidation():
    calls = []

    class _M(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 4)

        def train(self, mode: bool = True):
            calls.append(mode)
            return super().train(mode)

    m = _M()
    _ensure_fast_model_train(m)
    m.train(True)
    assert calls == [True]
    m.train(True)
    m.train(True)
    assert calls == [True]
    m.eval()
    assert calls == [True, False]
    m.train(True)
    assert calls == [True, False, True]
    m.add_module("extra", nn.Linear(4, 4))
    m.train(True)
    assert calls == [True, False, True, True]


def test_grad_scale_deferring_optimizer_cache_and_dp_clip():
    p = nn.Parameter(torch.zeros(16, dtype=torch.float32))
    p.grad = torch.full((16,), 3.0)
    deferred_scales: list[torch.Tensor] = []

    class _MockClip(GradientClippingMixin):
        def __init__(self):
            self.accelerator = SimpleNamespace(clip_grad_norm_=None)
            self._device_mesh = None
            self._fsdp_wrapped = False
            self._ep_config = None
            self._pp_chain_group = None
            self.optimizer = SimpleNamespace(
                defer_grad_scale=lambda s: deferred_scales.append(s),
                param_groups=[{"params": [p]}],
            )

        def _get_sharded_expert_param_ids(self):
            return set()

        def _tp_sharded_plain_param_ids(self):
            return set()

    mc = _MockClip()
    assert mc._grad_scale_deferring_optimizer([p]) is mc.optimizer
    assert mc._grad_scale_deferring_optimizer([p]) is mc.optimizer

    mc._install_dp_clip()
    norm = mc.accelerator.clip_grad_norm_([p], max_norm=1.0)
    assert float(norm) == pytest.approx(12.0, rel=1e-5)
    assert len(deferred_scales) == 1
    assert float(deferred_scales[0]) == pytest.approx(1.0 / (12.0 + 1e-6), rel=1e-5)


def test_triton_grad_norm_kill_switch(monkeypatch):
    dev = torch.device("cuda", 0)
    fake_shard = SimpleNamespace(
        is_cuda=True,
        device=dev,
        dtype=torch.bfloat16,
        is_contiguous=lambda: True,
        numel=lambda: 4,
    )
    called: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    monkeypatch.setattr(
        gc_mod, "multi_tensor_l2_norm_sq", lambda shards, *, device: called.append("triton") or torch.tensor(9.0)
    )
    monkeypatch.setattr(torch, "_foreach_norm", lambda shards, dtype=None: [torch.tensor(2.0)])
    monkeypatch.setattr(
        torch.linalg,
        "vector_norm",
        lambda x: SimpleNamespace(pow=lambda _: SimpleNamespace(to=lambda _d: torch.tensor(4.0))),
    )

    monkeypatch.setenv("HALO_TRITON_GRAD_NORM", "1")
    assert float(gc_mod.local_grad_norm_sq([fake_shard], device=dev)) == 9.0
    assert called == ["triton"]

    called.clear()
    monkeypatch.setenv("HALO_TRITON_GRAD_NORM", "0")
    assert float(gc_mod.local_grad_norm_sq([fake_shard], device=dev)) == 4.0
    assert called == []


def test_pending_attention_mask_check_clear():
    attn_setup._pending_mask_check[0] = (lambda: None, 123, 4, 0, None, None)
    attn_setup.clear_pending_attention_mask_check()
    assert not attn_setup._pending_mask_check


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
