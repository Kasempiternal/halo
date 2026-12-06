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

Profiled `muse-glimmer-30b-sft-lora-1gpu` on H100 80GB with NVIDIA Nsight Systems (`nsys`) across three iterative passes and implemented four complementary optimization layers in `halo/kernels/softcap_cross_entropy.py`, `halo/kernels/muse_glimmer.py`, `halo/models/families/muse_glimmer.py`, `halo/model_loading/model_preparation.py`, and `halo/optimizers/adamw_bf16.py`:

1. **Masked-token compaction + chunked in-place softcapped cross-entropy (`fused_masked_softcap_ce`):** Compacts out ignored prompt tokens (`label == -100`) before `lm_head`, computes `output_multiplier`, `softcap * tanh`, log-sum-exp, `token_accuracy`, and in-place logit gradients per chunk in one Triton pass, skips `dW` when `lm_head` is frozen, and never materializes `[B, S, 202048]` logits (eliminating OOM at `8k–32k`).
2. **Fused Muse Glimmer decoder kernels + shared-dropout cuBLAS LoRA (`fused_shared_lora_2` / `fused_shared_lora_3`):** Fused Triton `centered_rms_norm`, `centered_rms_norm_residual_pre_norm` (post-attention norm + residual add + pre-MLP norm in 1 pass), zero-copy BSHD Flash Attention `qk_norm_scale_rope`, `weightless_rms_norm`, 128-bit vectorized `sigmoid_gate`, `GluCombine.silu`, and cuBLAS epilogue-fused LoRA linears that share one `torch._fused_dropout` mask + `dX` accumulation across `Gate+Up` (2-way) and `Q+K+V` (3-way) even under `lora_dropout > 0`, with load-time Triton warmups via `register_kernel_warmup`.
3. **SM90 Hopper multi-tensor `AdamWBF16` launch:** Enabled multi-tensor fused optimizer stepping on Hopper `(9, 0)` (verified bit-exact against single-tensor stepping), collapsing 728 per-parameter optimizer launches per step into 3 multi-tensor launches.
4. **3-regime memory-budgeted selective checkpointing & async copy-stream pinned-CPU offload:** Reinvests HBM freed by fused softcapped CE to uncheckpoint MLP sublayers first (~73% of layer GEMM FLOPs) and full layers at `1k–4k`, and automatically offloads earliest checkpoint boundary inputs over a dedicated async CUDA copy stream with 1-layer-ahead backward H2D prefetch (and exact CPU+CUDA RNG restoration) at `16k–32k`.

## Result

Measured cleanly from committed `HEAD` (`45fd295a`, `modified: false`) with `compare.py run muse-glimmer-30b-sft-lora-1gpu --base f08583f65e4bb927f0f3d61d6d16daaa01ef7824 --repeats 3` on `1× NVIDIA H100 80GB HBM3` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`25` steps, `1` discarded warm-up + `3` interleaved repeats per side, seed `42`; all 7 checks passed on every repeat: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`):

- **Headline (geometric mean over all 5 points both sides fit):** **`1,988.7 → 3,616.4 tokens/s/GPU`** (**`1.8184×` / `+81.84%`**)
- **Measured points:**
  - `seq 1k, batch 1`: **`1,666.8 → 4,121.9 tokens/s/GPU`** (`2.473×`, `61.1 → 72.0 GiB`)
  - `seq 1k, largest batch that fits (6)`: **`2,045.2 → 3,483.1 tokens/s/GPU`** (`1.703×`, `78.0 → 74.3 GiB`)
  - `seq 2k, batch 1`: **`2,018.4 → 3,654.1 tokens/s/GPU`** (`1.810×`, `64.4 → 74.7 GiB`)
  - `seq 2k, largest batch that fits (3)`: **`2,051.8 → 3,431.3 tokens/s/GPU`** (`1.672×`, `78.0 → 74.3 GiB`)
  - `seq 4k, batch 1` / `largest batch (1)`: **`2,203.6 → 3,436.2 tokens/s/GPU`** (`1.559×`, `71.2 → 74.9 GiB`)
  - `seq 8k, batch 1` / `largest batch (1)`: base OOM → head fits at **`3,357.6 tokens/s/GPU`** (`74.6 GiB`)
  - `seq 16k, batch 1` / `largest batch (1)`: base OOM → head fits at **`3,237.2 tokens/s/GPU`** (`73.7 GiB`)
  - `seq 32k, batch 1` / `largest batch (1)`: base OOM → head fits at **`2,987.6 tokens/s/GPU`** (`76.4 GiB`)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Requires `1× NVIDIA H100 80GB` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and takes ~`3` minutes per launch (after weights are cached).

## What it builds on

Nothing beyond Halo's existing `halo/kernels/fused_glu.py`, `halo/kernels/fp32_matmul.py`, `halo/models/gradient_checkpointing.py`, `halo/models/kernel_warmups.py`, and `halo/optimizers/adamw_bf16.py`.

## Limits

Fused Triton kernels and selective checkpointing target single-GPU / non-sharded CUDA BF16 training of Muse Glimmer (plain tensors). Under FSDP2, TP, CP, CPU, or eval mode, the patched forwards fall back safely to upstream PyTorch ops. Masked-token compaction in `fused_masked_softcap_ce` yields its largest compute savings when prompt tokens are masked (`train_on_completions_only: true`), though chunked softcapped CE still eliminates `[B, S, V]` logit materialization when all tokens are unmasked.

## Acknowledgment

- Rules read and accepted by: @Kasempiternal, 2026-12-04
- Rules read and accepted by: @jusKnows, 2026-12-06
