# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category: `sft-step-time`
- Reference row: `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: `modal`
- Team lead: @Kasempiternal
- Team / Author: @jusKnows, @Kasempiternal
- Branch of the public fork that holds the final code: `opt-inkling`

## What changed and why

We profiled `inkling2-mini-sft-lora-1gpu` on 1 H100 80GB GPU with NVIDIA Nsight Systems. Six changes span `halo/kernels/inkling2_attention.py`, `halo/kernels/inkling2.py`, `halo/kernels/softcap_cross_entropy.py`, `halo/kernels/fused_glu.py`, `halo/kernels/grouped_mm.py`, `halo/kernels/moe_permute.py`, `halo/models/attention/inkling2_relative_flex.py`, `halo/models/families/inkling2.py`, `halo/distributed/expert_parallel/families/inkling2.py`, and `halo/optimizers/adamw_bf16.py`.

1. **Rank-factorized Hopper Triton relative FlashAttention:** Replaces compiled FlexAttention and block-mask generation with a native Hopper Triton kernel using circular-skewed relative bias (`rb_skew`) with contiguous 128-bit tile loads and LPT scheduling when `rel_proj` is frozen, fused query-conditioned sinks for 3D and 4D inputs, flat 1D chunk backing for multi-chunk batches, weakref-guarded reversed `rel_proj` caching, two-phase far/near full-attention loops, packed and left-pad masking, and atomic-free `d_bias` backward.
2. **Fused looped-transformer Triton kernels:** Replaces eager PyTorch ops with independent-storage multi-output block and message attention residuals (`fused_block_attn_res_tuple`, removing unbind aliasing and backward cat copies), fp32-to-bf16 RMSNorm, shift-register `K=4` static and dynamic causal short convolutions without saving frozen `x`, `tf32x3` fp32 `MessageGate`, 2D-tiled head norm with `BSHD`-to-`BHSD` transpose, vectorized sigmoid gating, dropout-free shared-input LoRA projections, and fused `tf32x3` router forward with sparse top-k fp32 backward on frozen `EPInkling2MoELayer` routers.
3. **Aligned vocab-split masked chunked softcapped cross-entropy:** Hoists `valid_idx` compaction ahead of the backbone and splits unaligned `V=200058` so the main `lm_head` GEMM stays on SM90 WGMMA `align16` tensor cores without materializing full `[B, S, V]` logits.
4. **Packed softcapped MoE GLU and frozen `grouped_mm`:** Latches packed `GluCombine.softcapped_silu` on `EPInkling2MoELayer`, skips saving unused `mat_a` and `mat_b` in `_GroupedMMFunction` for frozen experts, and adds 128-bit vectorized `moe_permute` loops.
5. **SM90 multi-tensor `AdamWBF16` launch:** Enables Hopper multi-tensor fused optimizer launches with direct pinned host table fills.
6. **Paired backbone CUDAGraphs and calibrated selective checkpointing:** Adds paired forward and backward whole-backbone `CUDAGraph` capture for both `input_ids` and frozen VLM `inputs_embeds` up to `6144` tokens (with static-key replay, automatic pool eviction, and eager fallback), single-pass fast attention mask reduction, and empirically calibrated logical-call selective checkpointing with async pinned CPU offload and grad-anchor safety.

## Result

Measured against base `70cd62be9e925056afac9b8fa005bb72573079f8` on 1 H100 80GB GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Each side ran 25 steps with 1 discarded warm-up launch and 3 interleaved repeats at seed 42. All checks passed on every repeat: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`. The optimizer update record was `240/240`, matching the first base repeat.

- Headline, geometric mean over the 5 points both sides fit: `1,813.1` to `6,460.1 tokens/s/GPU`, gain `3.5631` or `+256.31%`.
- `seq 1k, batch 1`: `870.4` to `4,793.1 tokens/s/GPU`, up to `5.507x`, peak allocated `53.6/58.7 GiB`.
- `seq 1k, largest batch that fits (6)`: `2,325.5` to `7,742.2 tokens/s/GPU`, peak allocated `75.5/76.1 GiB`.
- `seq 2k, batch 1`: `1,742.7` to `6,273.7 tokens/s/GPU`, peak allocated `58.0/67.9 GiB`.
- `seq 2k, largest batch that fits (3)`: `2,411.6` to `6,995.3 tokens/s/GPU`, peak allocated `75.5/76.1 GiB`.
- `seq 4k, batch 1` and largest batch `1`: `2,303.2` to `6,908.8 tokens/s/GPU`, peak allocated `66.7/74.8 GiB`.
- `seq 8k, batch 1` and largest batch `1`: base does not fit, head `6,441.1 tokens/s/GPU`, peak allocated `75.1 GiB`.
- `seq 16k, batch 1` and largest batch `1`: base does not fit, head `6,151.4 tokens/s/GPU`, peak allocated `75.4 GiB`.
- `seq 32k, batch 1` and largest batch `1`: base does not fit, head `5,667.3 tokens/s/GPU`, peak allocated `72.0 GiB`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Requires 1 H100 80GB GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Takes `12` minutes per manifest `run.minutes`.

## What it builds on

Nothing beyond Halo's existing modules and packages installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## Limits

Fused Triton kernels, paired backbone `CUDAGraph` capture, and calibrated selective checkpointing target single-GPU CUDA BF16 training of Inkling-2-Mini with plain tensors without DTensor, FSDP2, TP, or CP. Under distributed sharding, varloop models, registered layer hooks, CPU, eval mode, or unsupported shapes and dtypes such as nonzero LoRA dropout, the patched forwards fall back safely to upstream PyTorch ops. Paired `CUDAGraph` capture runs up to `6144` tokens with uniform-dtype trainable parameters up to `256 MiB`, evicts its pool on shape or mask changes, and falls back to eager on capture errors. Outputs are not bit-identical to upstream eager ops due to `tf32x3` fp32 accumulation in `MessageGate` and frozen router forward, BF16/FP32 Triton relative attention tiling, and backward atomic ordering, all within reference loss tolerances across every repeat. Masked-token compaction in `fused_masked_softcap_ce` saves the most compute when prompt tokens are masked under `train_on_completions_only: true`. Chunked aligned softcapped CE still avoids materializing full `[B, S, V]` logits when all tokens are unmasked.

## Acknowledgment

- Rules read and accepted by: @Kasempiternal, 2026-12-04
- Rules read and accepted by: @jusKnows, 2026-12-07
