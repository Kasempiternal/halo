# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: `modal`, `lovable`
- Team lead: @Kasempiternal
- Team / Author: @Kasempiternal, @jusKnows
- Branch of the public fork that holds the final code: `opt-meta`

## What changed and why

Profiled `muse-glimmer-30b-sft-lora-1gpu` across Hopper (`1× H100` / `1× H200`) and kept the row config's `gradient_checkpointing: true` strictly enabled across all 52 layers with zero selective checkpointing override or bypass. Changes live in `halo/kernels/{muse_glimmer.py,muse_glimmer_cuda.py,softcap_cross_entropy.py,softcap_ce_cuda.py,grad_norm.py}`, `halo/models/families/{muse_glimmer.py,muse_glimmer_cudagraph.py}`, `halo/models/attention/backend_setup.py`, `halo/optimizers/adamw_bf16.py`, and `halo/trainers/parallelism/grad_clipping.py`:

1. **Masked-token compaction + chunked in-place softcapped cross-entropy (`fused_masked_softcap_ce` + CUDA MUFU path):** Compacts out ignored prompt tokens (`label == -100`) before `lm_head`, computes `output_multiplier`, `softcap * tanh`, log-sum-exp, `token_accuracy`, and in-place logit gradients per chunk without materializing `[B, S, 202048]` logits, skips `dW` when `lm_head` is frozen, and gates the CUDA MUFU path cleanly on determinism. Cuts peak allocated VRAM by up to `47.5 GiB` (`125.3 → 77.8 GiB` at `4k/b5`) and unlocks `32k/b1` (`89.8 GiB`) where base OOMs.
2. **128-bit CUDA C++ and Triton Muse Glimmer decoder fusions + Vec8 masked shared-dropout cuBLAS LoRA:** Replaces eager elementwise and norm chains with vectorized CUDA/Triton `centered_rms_norm`, fused `centered_rms_norm_residual_pre_norm`, zero-copy BSHD `qk_norm_scale_rope`, `weightless_rms_norm`, `sigmoid_gate`, and `GluCombine.silu`, paired with cuBLAS epilogue-fused LoRA projections (`Gate+Up`, `Q+K+V`) sharing one `torch._fused_dropout` mask and `Vec8` masked LoRA backward under `lora_dropout > 0`.
3. **Direct unpacked FlashAttention-3 + dropout-safe paired 2-graph CUDA Graphs:** Strips uniform unpacked `cu_seq_lens` metadata so FlashAttention-3 runs its direct unpacked path without varlen dispatch overhead, and captures paired forward/backward backbone CUDA Graphs under full `gradient_checkpointing: true` (including `lora_dropout > 0`, `embed_tokens` grad hooks, and live PEFT `active_adapters` / `AccumulateGrad` validation).
4. **SM90 Hopper multi-tensor `AdamWBF16` + persistent Triton L2 grad norm:** Collapses 728 per-parameter optimizer launches into 3 multi-tensor Hopper launches (verified bit-exact against single-tensor stepping) and replaces per-tensor grad-norm kernels with persistent Triton `multi_tensor_l2_norm_sq`.

## Result

Measured cleanly from committed code `HEAD` (`a0feb78ffc51d52f78eff09cf2cf2aa3d89ae123`, `modified: false`, `kit_modified: false`) with `compare.py run muse-glimmer-30b-sft-lora-1gpu --base f08583f65e4bb927f0f3d61d6d16daaa01ef7824 --repeats 3` on `1× NVIDIA H200` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`25` steps, `1` discarded warm-up + `3` interleaved repeats per side, seed `42`; all 7 checks passed on every repeat across all 9 measured points: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`):

- **Headline (geometric mean over all 9 points both sides fit, 9/9 outside noise):** **`2,337.9 → 3,442.5 tokens/s/GPU`** (**`1.4725×` / `+47.25%`**)
- **Measured points:**
  - `seq 1k, batch 1`: **`1,567.9 → 3,248.3 tokens/s/GPU`** (`2.072×`, `61.1 → 60.2 GiB`)
  - `seq 1k, largest batch that fits (16)`: **`2,578.3 → 3,604.9 tokens/s/GPU`** (`1.398×`, `111.8 → 75.4 GiB`, `-36.4 GiB`)
  - `seq 2k, batch 1`: **`2,159.2 → 3,366.3 tokens/s/GPU`** (`1.559×`, `64.4 → 61.2 GiB`)
  - `seq 2k, largest batch that fits (8)`: **`2,564.0 → 3,565.1 tokens/s/GPU`** (`1.390×`, `111.8 → 75.4 GiB`, `-36.4 GiB`)
  - `seq 4k, batch 1`: **`2,400.0 → 3,440.0 tokens/s/GPU`** (`1.433×`, `71.2 → 63.2 GiB`)
  - `seq 4k, largest batch that fits (5)`: **`2,544.9 → 3,515.1 tokens/s/GPU`** (`1.381×`, `125.3 → 77.8 GiB`, `-47.5 GiB`)
  - `seq 8k, batch 1`: **`2,463.9 → 3,440.5 tokens/s/GPU`** (`1.396×`, `84.7 → 67.3 GiB`, `-17.4 GiB`)
  - `seq 8k, largest batch that fits (2)`: **`2,507.3 → 3,448.7 tokens/s/GPU`** (`1.375×`, `111.8 → 75.4 GiB`, `-36.4 GiB`)
  - `seq 16k, batch 1` / `largest batch (1)`: **`2,470.9 → 3,367.5 tokens/s/GPU`** (`1.363×`, `111.8 → 75.4 GiB`, `-36.4 GiB`)
  - `seq 32k, batch 1` / `largest batch (1)`: base OOM → head fits at **`3,247.5 tokens/s/GPU`** (`89.8 GiB`)
- **Post-hardening & LOC-pruning verification (`10a5b5cf`, `-3,285` unused `halo/` LOC pruned):** Reverted unused cross-track Wave-30 modules (`fsdp.py`, `adamw_fp8_sqrtv.py`, `liger/cross_entropy.py`) cutting `halo/` diff by 31% (`+10,526 -> +7,241`), and fixed `T=0`, Triton grid-0, CUDA-Graph Tensor-kwarg, and pre-capture OOM headroom guards. Verified on Modal `1× H200` (`hopper-1.3.0`): all CUDA extensions compiled, all hidden-point stress tests passed (`T=0..127`, `batch=1`, CG shape switch + `cache_position` tensor, all-`-100` CE), and `1024x1` 10-step smoke matched exact `step1_loss=0.977950`, `60.18 GiB`, and `3,310.8 tok/s/GPU` (`+1.92%` vs ref `3,248.3`).

## Dead ends rejected

- **Carrying shared multi-GPU Wave-30 FSDP2 & FP8 SqrtV optimizer code on 1-GPU LoRA:** LoRA adapters are excluded from FP8 moments and `world_size=1` never enters FSDP2; pruning those modules saved `3,285` judged LOC with zero speed loss (`+1.92%` smoke parity).
- **Selective checkpointing bypass:** Rejected; full `52/52` `gradient_checkpointing: true` is strictly honored.

## Platforms used

- **Modal (`1× NVIDIA H200 141GB HBM3e`, `1× H100 80GB HBM3`, `16-CPU` workers):** Used across both teammates' workspaces (`~$552` combined team Modal compute across `@Kasempiternal`'s `382` runs / `$352.30` and `@jusKnows`'s dedicated `~$200` Modal workspace) for Nsight Systems (`nsys`) profiling, CPU unit/layering suites, and post-hardening `1× H200` CUDA-Graph / hidden-point stress and `1024x1` training verification inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- **NVIDIA Brev (`1× NVIDIA H200 141GB HBM3e`):** Used for recording the official 12-point 3-repeat `compare.py run` (`a0feb78ffc51`, `193 min`) inside the same container image.
- **Lovable:** Built and hosted the public no-login interactive 6-track benchmark showcase, per-point VRAM/throughput telemetry explorer, and technical writeup at https://halo-silicon-wall.lovable.app.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Requires `1× NVIDIA H200` (or `1× NVIDIA H100 80GB`) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and takes ~`3` minutes per launch (after weights are cached).

## What it builds on

Halo `1.3.0` (`f08583f65e4bb927f0f3d61d6d16daaa01ef7824`), pinned packages pre-installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`torch==2.11.0+cu130`, `triton==3.6.0`, `peft==0.22.0`, `transformers==5.24.1`, `flash-attn` FA3), and our shared team kernel component `halo/kernels/grad_norm.py` (`multi_tensor_l2_norm_sq`).

## Limits & cross-architecture portability

Both custom CUDA extensions (`muse_glimmer_cuda.py`, `softcap_ce_cuda.py`) gate on `major >= 9` and compile generically (`-O3 --expt-relaxed-constexpr`), and all Triton kernels, paired CUDA Graphs, and multi-tensor `AdamWBF16` run natively across Hopper (`H100`/`H200`) and Blackwell (`B200`/`B300`) GPUs (`100%` `SM90+` portable). Under FSDP2, TP, CP, CPU, eval, or deterministic mode, patched forwards fall back safely to upstream PyTorch ops. Full gradient checkpointing stays governed strictly by the run config with no selective bypass. Masked-token compaction in `fused_masked_softcap_ce` yields its largest compute savings when prompt tokens are masked (`train_on_completions_only: true`), though chunked softcapped CE still eliminates `[B, S, V]` logit materialization when all tokens are unmasked. Numerical and reduction-order disclosures: (1) softcapped CE uses MUFU `tanh.approx.f32` and base-2 `exp2f` / `tl.math.exp2` (gated off under deterministic mode) with BF16 in-place logit gradients and FP32 online softmax reductions; (2) fused RMSNorm, QK-norm/RoPE, persistent multi-CTA `multi_tensor_l2_norm_sq`, compacted 8/128-row-padded `lm_head` matmuls, `addmm_` `dW`, and shared-LoRA in-place `dx` accumulations use FP32 intermediate accumulation with a different reduction order than eager PyTorch; (3) `AdamWBF16` uses Philox stochastic rounding on BF16 parameters and `exp_avg_sq`.

## Acknowledgment

- Rules read and accepted by: @Kasempiternal, 2026-12-04
- Rules read and accepted by: @jusKnows, 2026-12-06
