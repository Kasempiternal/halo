# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: `modal`
- Team lead: @Kasempiternal
- Branch of the public fork that holds the final code: `opt-meta`

## What changed and why

Profiled `muse-glimmer-30b-sft-lora-1gpu` on H100 80GB with NVIDIA Nsight Systems (`nsys`) and implemented three complementary optimization layers in `halo/kernels/softcap_cross_entropy.py`, `halo/kernels/muse_glimmer.py`, `halo/models/families/muse_glimmer.py`, and `halo/model_loading/model_preparation.py`:

1. **Masked-token compaction + chunked in-place softcapped cross-entropy (`fused_masked_softcap_ce`):** Compacts out ignored prompt tokens (`label == -100`) before `lm_head`, computes `output_multiplier`, `softcap * tanh`, log-sum-exp, `token_accuracy`, and in-place logit gradients per chunk in one Triton pass, skips `dW` when `lm_head` is frozen, and never materializes `[B, S, 202048]` logits (eliminating OOM at `8k–32k`).
2. **Fused Muse Glimmer decoder kernels + `lora_dropout`-aware LoRA fusion:** Fused Triton `centered_rms_norm`, `centered_rms_norm_residual_pre_norm` (post-attention norm + residual add + pre-MLP norm in 1 pass), zero-copy BSHD Flash Attention `qk_norm_scale_rope`, `weightless_rms_norm`, 128-bit vectorized `sigmoid_gate`, `GluCombine.silu`, and `fused_lora_linear` (using PyTorch's vectorized `torch._fused_dropout`, 128-bit vectorized `_masked_scale_add_kernel` in backward, and in-place `addmm_` epilogue) with load-time Triton warmups via `register_kernel_warmup`.
3. **3-regime memory-budgeted selective checkpointing & pooled pinned-CPU offload:** Reinvests HBM freed by fused softcapped CE to uncheckpoint MLP sublayers first (holding ~73% of layer GEMM FLOPs) and tail full layers at `1k–4k`, keeps standard full GPU checkpointing when balanced, and automatically offloads only the earliest checkpoint boundary inputs to a reusable pinned host buffer pool (with exact CPU+CUDA RNG restoration) when full GPU checkpointing exceeds device HBM at `16k–32k`.

## Result

Measured with `compare.py run muse-glimmer-30b-sft-lora-1gpu --base f08583f65e4bb927f0f3d61d6d16daaa01ef7824 --repeats 3` on `1× NVIDIA H100 80GB HBM3` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`25` steps, `1` discarded warm-up + `3` interleaved repeats per side, seed `42`; all 7 checks passed on every repeat: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`):

- **Headline (geometric mean over all 5 points both sides fit):** **`2,003.5 → 3,151.0 tokens/s/GPU`** (**`1.5727×` / `+57.27%`**)
- **Measured points:**
  - `seq 1k, batch 1`: `1,716.2 → 2,769.9 tokens/s/GPU` (`1.614×`, `61.1 → 70.8 GiB`)
  - `seq 1k, largest batch that fits (6)`: `2,076.8 → 3,313.0 tokens/s/GPU` (`1.595×`, `78.0 → 71.5 GiB`)
  - `seq 2k, batch 1`: `2,030.1 → 3,208.8 tokens/s/GPU` (`1.581×`, `64.4 → 71.1 GiB`)
  - `seq 2k, largest batch that fits (3)`: `2,012.4 → 3,282.8 tokens/s/GPU` (`1.631×`, `78.0 → 71.6 GiB`)
  - `seq 4k, batch 1`: `2,216.9 → 3,213.5 tokens/s/GPU` (`1.450×`, `71.2 → 71.2 GiB`)
  - `seq 4k, largest batch that fits (1)`: `2,216.9 → 3,213.5 tokens/s/GPU` (`1.450×`, `71.2 → 71.2 GiB`)
  - `seq 8k, batch 1` / `largest batch (1)`: base OOM → head fits (`70.4 GiB`)
  - `seq 16k, batch 1` / `largest batch (1)`: base OOM → head fits (`73.6 GiB`)
  - `seq 32k, batch 1` / `largest batch (1)`: base OOM → head fits (`73.4 GiB`)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Requires `1× NVIDIA H100 80GB` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and takes ~`3` minutes per launch (after weights are cached).

## What it builds on

Nothing beyond Halo's existing `halo/kernels/fused_glu.py`, `halo/kernels/fp32_matmul.py`, `halo/models/gradient_checkpointing.py`, and `halo/models/kernel_warmups.py`.

## Limits

Fused Triton kernels and selective checkpointing target single-GPU / non-sharded CUDA BF16 training of Muse Glimmer (plain tensors). Under FSDP2, TP, CP, CPU, or eval mode, the patched forwards fall back safely to upstream PyTorch ops. Masked-token compaction in `fused_masked_softcap_ce` yields its largest compute savings when prompt tokens are masked (`train_on_completions_only: true`), though chunked softcapped CE still eliminates `[B, S, V]` logit materialization when all tokens are unmasked.

## Acknowledgment

- Rules read and accepted by: @Kasempiternal, 2026-12-04
- Rules read and accepted by: @jusKnows, 2026-12-05
