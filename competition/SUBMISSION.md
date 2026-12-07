# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category: `sft-step-time`
- Reference row: `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: `modal`
- Team lead: @Kasempiternal
- Branch of the public fork that holds the final code: `opt-inkling`

## What changed and why

We profiled `inkling2-mini-sft-lora-1gpu` on 1 H100 80GB GPU with NVIDIA Nsight Systems. Six changes span `halo/kernels/inkling2_attention.py`, `halo/kernels/inkling2.py`, `halo/kernels/softcap_cross_entropy.py`, `halo/kernels/fused_glu.py`, `halo/kernels/grouped_mm.py`, `halo/kernels/moe_permute.py`, `halo/models/attention/inkling2_relative_flex.py`, `halo/models/families/inkling2.py`, `halo/distributed/expert_parallel/families/inkling2.py`, and `halo/optimizers/adamw_bf16.py`.

1. **Rank-factorized Hopper Triton relative FlashAttention:** Replaces compiled FlexAttention and block-mask generation with a native Hopper Triton kernel featuring fused query-conditioned sinks, cached reversed `rel_proj` weights, two-phase far/near full-attention loops, packed and left-pad masking, Q-chunking, and atomic-free `d_bias` backward without materializing the full relative bias matrix.
2. **Fused looped-transformer Triton kernels:** Replaces eager PyTorch ops with zero-cat scalar-register block and message attention residuals, fp32-to-bf16 RMSNorm, shift-register `K=4` static and dynamic causal short convolutions without saving frozen `x`, exact `tf32x3` fp32 `MessageGate`, 2D-tiled head norm with `BSHD`-to-`BHSD` transpose, vectorized sigmoid gating, dropout-free shared-input LoRA projections, and register-only sigmoid biased top-k routing.
3. **Aligned vocab-split masked chunked softcapped cross-entropy:** Compacts out ignored prompt tokens and splits unaligned `V=200058` so the main `lm_head` GEMM stays on SM90 WGMMA `align16` tensor cores. Computes softcapped cross-entropy and in-place logit gradients in chunks without materializing full `[B, S, V]` logits.
4. **Packed softcapped MoE GLU and frozen `grouped_mm`:** Latches packed `GluCombine.softcapped_silu` on `EPInkling2MoELayer`, skips saving unused `mat_a` and `mat_b` in `_GroupedMMFunction` for frozen experts, and adds 128-bit vectorized `moe_permute` loops.
5. **SM90 multi-tensor `AdamWBF16` launch:** Enables Hopper multi-tensor fused optimizer launches with direct pinned host table fills.
6. **Loop-aware selective checkpointing and async CPU offload:** Moves `message_input` inside each loop layer checkpoint frame and adds logical-call-indexed greedy selective gradient checkpointing with async pinned CPU offload fallback and kernel warmups.

## Result

Measured against base `70cd62be9e925056afac9b8fa005bb72573079f8` on 1 H100 80GB GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Each side ran 25 steps with 1 discarded warm-up launch and 3 interleaved repeats at seed 42. All checks passed on every repeat: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`. The optimizer update record was `240/240`, matching the first base repeat.

- Headline, geometric mean over the 5 points both sides fit: `1,984.8` to `5,733.3 tokens/s/GPU`, gain `2.8887` or `+188.87%`.
- `seq 1k, batch 1`: `1,162.4` to `3,139.6 tokens/s/GPU`, peak allocated `53.6/58.8 GiB`.
- `seq 1k, largest batch that fits (6)`: `2,361.0` to `7,472.8 tokens/s/GPU`, up to `3.165x`, peak allocated `75.5/75.3 GiB`.
- `seq 2k, batch 1`: `1,989.2` to `5,799.3 tokens/s/GPU`, peak allocated `58.0/68.0 GiB`.
- `seq 2k, largest batch that fits (3)`: `2,422.6` to `6,988.9 tokens/s/GPU`, peak allocated `75.5/75.3 GiB`.
- `seq 4k, batch 1` and largest batch `1`: `2,328.9` to `6,514.7 tokens/s/GPU`, peak allocated `66.7/75.0 GiB`.
- `seq 8k, batch 1` and largest batch `1`: base does not fit, head `6,582.7 tokens/s/GPU`, peak allocated `73.6 GiB`.
- `seq 16k, batch 1` and largest batch `1`: base does not fit, head `6,295.6 tokens/s/GPU`, peak allocated `71.1 GiB`.
- `seq 32k, batch 1` and largest batch `1`: base does not fit, head `5,534.1 tokens/s/GPU`, peak allocated `70.0 GiB`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Requires 1 H100 80GB GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Takes `12` minutes per manifest `run.minutes`.

## What it builds on

Nothing beyond Halo's existing modules and packages installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## Limits

Fused Triton kernels and loop-aware selective checkpointing target CUDA BF16 training of Inkling-2-Mini with plain tensors without DTensor, FSDP2, TP, or CP. Under distributed sharding, CPU, eval mode, or unsupported shapes and dtypes such as nonzero LoRA dropout, the patched forwards fall back safely to upstream PyTorch ops. Masked-token compaction in `fused_masked_softcap_ce` saves the most compute when prompt tokens are masked under `train_on_completions_only: true`. Chunked aligned softcapped CE still avoids materializing full `[B, S, V]` logits when all tokens are unmasked.

## Acknowledgment

- Rules read and accepted by: @Kasempiternal, 2026-12-04
- Rules read and accepted by: @jusKnows, 2026-12-07
