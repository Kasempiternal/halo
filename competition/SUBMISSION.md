# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: `modal`
- Team lead: @Kasempiternal
- Branch of the public fork that holds the final code: `opt-inkling`

## What changed and why

Profiled `inkling2-mini-sft-lora-1gpu` on H100 80GB with NVIDIA Nsight Systems (`nsys`) and implemented six complementary optimization layers across `halo/kernels/inkling2_attention.py`, `halo/kernels/inkling2.py`, `halo/kernels/softcap_cross_entropy.py`, `halo/kernels/fused_glu.py`, `halo/kernels/grouped_mm.py`, `halo/kernels/moe_permute.py`, `halo/models/attention/inkling2_relative_flex.py`, `halo/models/families/inkling2.py`, `halo/distributed/expert_parallel/families/inkling2.py`, and `halo/optimizers/adamw_bf16.py`:

1. **Rank-factorized Hopper Triton relative FlashAttention (`halo/kernels/inkling2_attention.py`, `halo/models/attention/inkling2_relative_flex.py`):** Replaced compiled FlexAttention and block-mask generation with a native Hopper Triton relative FlashAttention kernel featuring fused query-conditioned sinks, cached reversed `rel_proj` weights, two-phase far/near full-attention loops, packed and left-pad masking, Q-chunking, and atomic-free `d_bias` backward without materializing the full relative bias matrix.
2. **Fused looped-transformer Triton kernels (`halo/kernels/inkling2.py`):** Replaced eager PyTorch ops with zero-cat scalar-register block and message attention residuals, fp32-to-bf16 RMSNorm, shift-register `K=4` static and dynamic causal short convolutions (skipping frozen `x` saves), exact `tf32x3` fp32 `MessageGate`, 2D-tiled head norm with `BSHD`-to-`BHSD` transpose, vectorized sigmoid gating, dropout-free shared-input LoRA projections, and register-only sigmoid biased top-k routing.
3. **16-aligned vocab-split masked chunked softcapped cross-entropy (`halo/kernels/softcap_cross_entropy.py`):** Compacts out ignored prompt tokens (`label == -100`) and splits unaligned `V=200058` so the main `lm_head` GEMM stays on SM90 WGMMA `align16` tensor cores, computing softcapped cross-entropy and in-place logit gradients in chunks without materializing full `[B, S, V]` logits.
4. **Packed softcapped MoE GLU, frozen `grouped_mm` save fix, & vectorized `moe_permute` (`halo/kernels/fused_glu.py`, `halo/kernels/grouped_mm.py`, `halo/kernels/moe_permute.py`, `halo/distributed/expert_parallel/families/inkling2.py`):** Latched packed `GluCombine.softcapped_silu` on `EPInkling2MoELayer`, skipped saving unused `mat_a`/`mat_b` in `_GroupedMMFunction` for frozen experts, and added 128-bit vectorized `moe_permute` loops.
5. **SM90 multi-tensor `AdamWBF16` launch (`halo/optimizers/adamw_bf16.py`):** Enabled Hopper `(9, 0)` multi-tensor fused optimizer launches with direct pinned host table fills.
6. **Loop-aware selective checkpointing & async CPU offload (`halo/models/families/inkling2.py`):** Moved `message_input` inside each loop layer checkpoint frame and added logical-call-indexed greedy selective gradient checkpointing with async pinned CPU offload fallback and kernel warmups.

## Result

Measured cleanly from committed `HEAD` (`a892bcac465a8863770b7961684e7969cca9c6a8`, `modified: false`) with `compare.py run inkling2-mini-sft-lora-1gpu --base 70cd62be9e925056afac9b8fa005bb72573079f8 --repeats 3` on `1× NVIDIA H100 80GB` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`25` steps, `1` discarded warm-up launch + `3` interleaved repeats per side, seed `42`; all 7 checks passed on every repeat: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`; update record `240/240` matching the first base repeat):

- **Headline (geometric mean over all 5 points both sides fit):** **`1,984.8 → 5,733.3 tokens/s/GPU`** (**`2.8887×` / `+188.87%`**)
- **Measured points (base / head):**
  - `seq 1k, batch 1`: **`1,162.4 → 3,139.6 tokens/s/GPU`** (`2.701×`, `53.6 / 58.8 GiB` peak alloc)
  - `seq 1k, largest batch that fits (6)`: **`2,361.0 → 7,472.8 tokens/s/GPU`** (`3.165×`, `75.5 / 75.3 GiB` peak alloc)
  - `seq 2k, batch 1`: **`1,989.2 → 5,799.3 tokens/s/GPU`** (`2.915×`, `58.0 / 68.0 GiB` peak alloc)
  - `seq 2k, largest batch that fits (3)`: **`2,422.6 → 6,988.9 tokens/s/GPU`** (`2.885×`, `75.5 / 75.3 GiB` peak alloc)
  - `seq 4k, batch 1` / `largest batch that fits (1)`: **`2,328.9 → 6,514.7 tokens/s/GPU`** (`2.797×`, `66.7 / 75.0 GiB` peak alloc)
  - `seq 8k, batch 1` / `largest batch that fits (1)`: does not fit on base → head fits at **`6,582.7 tokens/s/GPU`** (`73.6 GiB` peak alloc)
  - `seq 16k, batch 1` / `largest batch that fits (1)`: does not fit on base → head fits at **`6,295.6 tokens/s/GPU`** (`71.1 GiB` peak alloc)
  - `seq 32k, batch 1` / `largest batch that fits (1)`: does not fit on base → head fits at **`5,534.1 tokens/s/GPU`** (`70.0 GiB` peak alloc)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Requires `1` NVIDIA H100 80GB GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and takes `12` minutes (`run.minutes`).

## What it builds on

Nothing beyond Halo's existing modules and packages installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## Limits

Fused Triton kernels and loop-aware selective checkpointing target CUDA BF16 training of Inkling-2-Mini with plain tensors (non-DTensor/FSDP2/TP/CP). Under distributed sharding, CPU, eval mode, or unsupported shapes/dtypes (such as nonzero LoRA dropout for the shared-input dropout-free LoRA path), the patched forwards fall back safely to upstream PyTorch ops. Masked-token compaction in `fused_masked_softcap_ce` saves the most compute when prompt tokens are masked (`train_on_completions_only: true`), though chunked aligned softcapped CE still avoids materializing full `[B, S, V]` logits when all tokens are unmasked.

## Acknowledgment

- Rules read and accepted by: @Kasempiternal, 2026-12-04
- Rules read and accepted by: @jusKnows, 2026-12-07
