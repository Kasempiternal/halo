"""CPU unit tests for Wave 30 trainer, DP clipping, and host-overhead optimizations."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.distributed import fsdp as fsdp_mod
from halo.models.attention import backend_setup as attn_setup
from halo.trainers import distributed_trainer as dt_mod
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


def test_log_cancels_prior_prefetch_when_on_log_requests_eval(monkeypatch):
    cancelled: list[object] = []
    monkeypatch.setattr(dt_mod, "cancel_fsdp2_root_prefetch", lambda m: cancelled.append(m))

    class _Base:
        def log(self, logs, start_time=None):
            self.control.should_evaluate = True

    class _Dummy(dt_mod.DistributedTrainerMixin, _Base):
        def __init__(self):
            self._fsdp_wrapped = True
            self._pp_runner = None
            self.model = object()
            self.state = SimpleNamespace(global_step=1, max_steps=10)
            self.control = SimpleNamespace(
                should_evaluate=False,
                should_save=False,
                should_training_stop=False,
                should_epoch_stop=False,
            )
            self.parallelism_config = SimpleNamespace(
                data_parallel_size=2,
                has_ep_group=False,
                is_tp_mode=False,
                is_cp_mode=False,
                is_expert_tp_mode=False,
                use_grouped_gemm=False,
                tp_size=1,
                cp_size=1,
                ep_size=1,
            )
            self._ep_config = None

        def _ep_layers(self):
            return []

        def _drain_token_counts(self):
            pass

        def _maybe_prefetch_fsdp2_root(self):
            return False

        def _top_level_model(self):
            return self.model

    dummy = _Dummy()
    dummy.log({"loss": 1.0})
    assert cancelled == [dummy.model]

    attn_setup._pending_mask_check[0] = (lambda: None, 123, 4, 0, None, None)
    attn_setup.clear_pending_attention_mask_check()
    assert not attn_setup._pending_mask_check


def test_fast_post_backward_early_rs_respects_extra_unsharded_grad(monkeypatch):
    """Multi-forward/step trainers (DPO/SMPO) may place a 2nd grad on ``_unsharded_param.grad`` after early RS."""
    waited_events: list[object] = []
    recorded_events: list[object] = []

    class _FakeEvent:
        def record(self, stream=None):
            recorded_events.append(self)

    class _FakeStream:
        def wait_event(self, ev):
            waited_events.append(ev)

        def record_event(self):
            ev = _FakeEvent()
            recorded_events.append(ev)
            return ev

    stream = _FakeStream()
    monkeypatch.setattr(fsdp_mod, "_group_event", lambda group, attr: _FakeEvent())

    def _make_group(unsharded_grad: torch.Tensor | None):
        orig_calls: list[str] = []
        reshard_calls: list[str] = []
        fp = SimpleNamespace(
            _unsharded_param=SimpleNamespace(grad=unsharded_grad),
            unsharded_accumulated_grad=None,
        )
        group = SimpleNamespace(
            device=SimpleNamespace(type="cuda"),
            device_handle=SimpleNamespace(current_stream=lambda: stream),
            comm_ctx=SimpleNamespace(_halo_post_reduce_event=None),
            mesh_info=object(),
            fsdp_params=[fp],
            reshard_after_backward=True,
            _training_state=None,
            _post_reduce_event=None,
            unshard=lambda *a, **kw: None,
            wait_for_unshard=lambda *a, **kw: None,
            post_backward=lambda *a, **kw: orig_calls.append("orig"),
            reshard=lambda: reshard_calls.append("reshard"),
        )
        fsdp_mod._install_fast_collectives_on_group(group)
        return group, orig_calls, reshard_calls

    early_ev_1 = _FakeEvent()
    group_single, orig_single, reshard_single = _make_group(unsharded_grad=None)
    group_single._halo_early_rs_done = True
    group_single._halo_early_rs_ev = early_ev_1
    group_single.post_backward()
    assert waited_events == [early_ev_1]
    assert group_single._halo_early_rs_done is False
    assert group_single._halo_early_rs_ev is None
    assert reshard_single == ["reshard"]
    assert orig_single == []

    early_ev_2 = _FakeEvent()
    group_multi, orig_multi, reshard_multi = _make_group(unsharded_grad=torch.ones(4))
    group_multi._halo_early_rs_done = True
    group_multi._halo_early_rs_ev = early_ev_2
    group_multi.post_backward()
    assert waited_events == [early_ev_1, early_ev_2]
    assert group_multi._halo_early_rs_done is False
    assert group_multi._halo_early_rs_ev is None
    assert orig_multi == ["orig"]
    assert reshard_multi == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
