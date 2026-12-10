# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category: `async-rl`
- Reference row: `nemotron-3.5-lightning-offline-grpo-ep8`
- Best-use tracks: `modal`, `lovable`
- Team lead: @Kasempiternal
- Team / Author: @jusKnows, @Kasempiternal
- Branch of the public fork that holds the final code: `opt-nemotron`

## What changed and why

We profiled `nemotron-3.5-lightning-offline-grpo-ep8` on 8 H100 GPUs and kept the row config's `gradient_checkpointing: true` enabled across all 52 layers with no selective bypass or override. Changes live in `halo/kernels/`, `halo/models/families/nemotron_h.py`, `halo/distributed/`, `halo/optimizers/`, `halo/trainers/`, `halo/entrypoints/model_setup.py`, and `scripts/training/grpo/offline.py`.

1. **Packed varlen FlashAttention-3 and zero-sync host prep:** Packs multi-row offline GRPO micro-batches into one document-isolated varlen sequence under `flash_attention_3` with `256`-token isolated unscored tail alignment, disabled when balancing or replay is active. Also aligns 1D head targets to `256`, caches unwrapped backbones and head projections weakly, derives `row_spans` on CPU without D2H sync, and uses 2 pinned async H2D copies.
2. **Atomic-free Triton Mamba-2 SSD and fused MoE kernels:** Replaces eager Mamba-2 scans with `seq_idx`-isolated atomic-free Triton forward and backward SSD kernels using automatic fp16/fp32 precision and `do_not_specialize=['nchunks']` warmup at `nchunks=2`. Adds fused Triton grouped gated RMSNorm, `ReLU2`, a single-launch sigmoid-biased top-k router, and zero-copy `2688` to `2816` DeepEP wire padding inside `_gather_reduce`.
3. **ZeRO-2 FSDP2 coalescing and EP communication overlap:** Uses `512 MiB` ZeRO-2 FSDP2 unit coalescing with aligned async collectives and fast pre-forward ported from teammate `@Kasempiternal`'s `opt/gemma4-wave30` branch (adding `+8.5%` raw throughput on its own under full checkpointing). Groups EP replicated gradient hooks into 5-layer buckets and overlaps the shared expert on a side stream during backward.
4. **SM90 multi-tensor `AdamWBF16` and Triton L2 norm:** Enables Hopper multi-tensor optimizer launches with direct pinned host tables and folds power-of-two `1/8` expert gradient scaling into `AdamWBF16`. Replaces per-tensor norm ops with a vectorized persistent Triton `multi_tensor_l2_norm_sq` kernel and merges FSDP and EP `AllReduce_f32` collectives.

We also ablated three opt-in paths on the same 8 H100 node (100 steps each, full checkpointing): `HALO_FSDP_UNIT_MB=512` hit `19.419 samples/s/GPU` (`19.389` median) vs `17.903` without it, `HALO_ADAMW_FP8_SQRTV=1` hit `18.348` at `28.09 GiB`, `HALO_QUACK_GROUPED_MM=1` hit `16.000` (`17.465` median, extra JIT spikes on the gateless `(2688, 1856)` shape), and `HALO_EP8_ALLGATHER=1` hit `17.141` (`moe_latent_size` is `null` with `top_k=6`, so DeepEP sends fewer rows than all-gather). The three slower or higher-variance toggles stay off by default in commit `2412fbe3dea85100ce657e06bfcd0a56ff34220b`.

## Result

Measured with `compare.py run nemotron-3.5-lightning-offline-grpo-ep8` on commit `2412fbe3dea85100ce657e06bfcd0a56ff34220b` against base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` on 8 H100 80GB HBM3 GPUs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Each side ran 100 steps with 1 discarded warm-up launch and 3 interleaved repeats at seed 42 (`1534.1 s` total wall time). All checks passed on every repeat: `finite_loss`, `batch_digests`, `step1_loss`, and `loss_mean`.

- Headline: `4.46` to `19.6 samples/s/GPU`, gain `4.3906` or `+339.06%`.
- `seq 6k, batch 8`: baseline `4.46` (`4.457`, `4.459`, `4.451`), head `19.6 samples/s/GPU` (`19.364`, `19.569`, `19.596`).
- Peak allocated GiB, base/head: `44.1/36.0` (`-8.1 GiB` lower than baseline).
- Median seconds to step 1, base/head: `67.7/66.9`.
- Median seconds to measured window, base/head: `75.4/68.7`.
- Step-1 gradient norm, base/head: `0.5` median, range `0.5` to `0.5`, versus `0.5`.
- Optimizer update record, base/head: `378/378`, matching the first base repeat.

## Platforms used

- **Modal (`8x H100 80GB HBM3`):** Used for earlier Nsight Systems profiling passes (Passes 1-6) and CPU unit tests inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- **NVIDIA Brev / SFCompute (`8x H100 80GB HBM3`, `NV18` NVSwitch):** Used for removing selective GC, running the 7-way ablation, and recording the official 3-repeat `compare.py run` (`1534.1 s` wall time) inside the same container image.
- **Lovable:** Built and hosted the public no-login interactive 6-track benchmark showcase, per-point VRAM/throughput telemetry explorer, and technical writeup at https://halo-silicon-wall.lovable.app.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

Needs 8 H100 GPUs on one node inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Takes `4` minutes per manifest `run.minutes`.

## What it builds on

Halo and the packages already installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, plus team components (`halo/distributed/fsdp.py`, `halo/kernels/grad_norm.py`, `halo/kernels/tied_embed_grad.py`, and opt-in `moe_quack_grouped.py` and `adamw_fp8_sqrtv.py`) ported from teammate `@Kasempiternal`'s `opt/gemma4-wave30` branch.

## Limits

Varlen micro-batch packing with FlashAttention-3 applies to multi-row chunked offline GRPO without CP or PP on models passing `reject_unpackable_model`. Other topologies or models fall back cleanly to the unpacked dense or padded path. Full gradient checkpointing stays governed strictly by the run config.

## Acknowledgment

- Rules read and accepted by: @Kasempiternal, 2026-12-04
- Rules read and accepted by: @jusKnows, 2026-12-06
