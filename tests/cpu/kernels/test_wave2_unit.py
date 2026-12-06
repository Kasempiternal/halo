"""CPU unit tests for Wave 2 attention, MoE, and router primitives."""

from __future__ import annotations

import pytest
import torch

from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.kernels.fused_glu import GluCombine
from halo.kernels.moe_fused_grouped import FusedGroupedMoEFunction
from halo.kernels.moe_permute import atomic_free_index_1d
from halo.models.attention.sdpa_flex_sliding import sliding_causal_documents


def test_sliding_causal_documents_parses_packed_and_rejects_non_windowed():
    seq = 12
    window = 4
    pos = torch.arange(seq)
    doc = pos >= 5  # two packed docs: [0..4], [5..11]
    causal = pos[None] <= pos[:, None]
    same_doc = doc[None] == doc[:, None]
    in_win = (pos[:, None] - pos[None]) < window
    sliding_mask = (causal & same_doc & in_win)[None, None]

    res = sliding_causal_documents(sliding_mask, window)
    assert res is not None
    cu_seqlens, max_len = res
    assert cu_seqlens.tolist() == [0, 5, 12]
    assert max_len == 7
    assert sliding_causal_documents(sliding_mask, window) is res

    # Wrong window size misses and caches None under that window key without disturbing window=4.
    assert sliding_causal_documents(sliding_mask, 3) is None
    assert sliding_causal_documents(sliding_mask, window) is res

    # Full unwindowed causal mask must not match a finite window narrower than doc length.
    full_causal_mask = (causal & same_doc)[None, None]
    assert sliding_causal_documents(full_causal_mask, window) is None


def test_atomic_free_index_1d_matches_indexing_forward_and_backward():
    torch.manual_seed(0)
    idx = torch.randint(0, 16, (4, 8))
    upstream_grad = torch.randn(4, 8, dtype=torch.bfloat16)

    t_ref = torch.randn(16, dtype=torch.bfloat16, requires_grad=True)
    y_ref = t_ref[idx]
    (y_ref * upstream_grad).sum().backward()

    t_opt = t_ref.detach().clone().requires_grad_(True)
    y_opt = atomic_free_index_1d(t_opt, idx)
    (y_opt * upstream_grad).sum().backward()

    assert torch.equal(y_opt, y_ref)
    assert torch.allclose(t_opt.grad.float(), t_ref.grad.float(), atol=1e-2, rtol=1e-2)


def test_fused_grouped_moe_empty_dispatch_and_eligibility_guards():
    tokens = torch.zeros((4, 8), dtype=torch.bfloat16, requires_grad=True)
    w_gu = torch.zeros((2, 8, 16), dtype=torch.bfloat16, requires_grad=True)
    w_dn = torch.zeros((2, 8, 8), dtype=torch.bfloat16, requires_grad=True)
    weights = torch.zeros(0, dtype=torch.bfloat16, requires_grad=True)
    idx = torch.zeros(0, dtype=torch.long)
    inv_map = torch.zeros((4, 2), dtype=torch.long)
    offs = torch.zeros(2, dtype=torch.int32)

    out = FusedGroupedMoEFunction.apply(
        tokens, w_gu, w_dn, weights, idx, inv_map, offs, GluCombine.gelu_tanh(), 0.5
    )
    assert out.shape == (4, 8) and out.dtype == torch.bfloat16
    out.sum().backward()
    assert tokens.grad.shape == tokens.shape and torch.equal(tokens.grad, torch.zeros_like(tokens))
    assert w_gu.grad.shape == w_gu.shape and w_dn.grad.shape == w_dn.shape and weights.grad.shape == weights.shape

    class _DummyCompute(EPExpertComputeMixin):
        def __init__(self):
            self._use_grouped_mm = True
            self._lowp = None
            self.fp32_experts = False
            self._expert_adapters_enabled = False
            self._expert_lora_attrs = frozenset()
            self._fused_glu_mul = GluCombine.gelu_tanh()
            self.gate_up_proj = torch.zeros((2, 8, 16), dtype=torch.bfloat16)
            self.down_proj = torch.zeros((2, 8, 8), dtype=torch.bfloat16)

    dummy = _DummyCompute()
    # On CPU device, must cleanly decline CUDA-only fused path.
    assert not dummy._can_use_fused_grouped_moe(torch.device("cpu"), torch.bfloat16)
    dummy.fp32_experts = True
    assert not dummy._can_use_fused_grouped_moe(torch.device("cuda", 0), torch.bfloat16)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
