"""CPU unit tests for Wave 3 trainer and grad-clipping host-overhead optimizations."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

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


def test_grad_scale_deferring_optimizer_cache():
    p = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))

    class _MockClip(GradientClippingMixin):
        def __init__(self):
            self.optimizer = SimpleNamespace(
                defer_grad_scale=lambda s: None,
                param_groups=[{"params": [p]}],
            )

    mc = _MockClip()
    assert mc._grad_scale_deferring_optimizer([p]) is mc.optimizer
    assert mc._grad_scale_deferring_optimizer([p]) is mc.optimizer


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
