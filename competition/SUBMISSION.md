# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category: `async-rl`
- Reference row: `nemotron-3.5-lightning-offline-grpo-ep8`
- Best-use tracks: `modal`
- Team lead: @Kasempiternal
- Team / Author: @jusKnows, @Kasempiternal
- Branch of the public fork that holds the final code: `opt-nemotron`

## What changed and why

We profiled `nemotron-3.5-lightning-offline-grpo-ep8` on 8 H100 GPUs across six Nsight Systems passes. The changes target compute, communication, and host stalls in `halo/kernels/`, `halo/models/families/nemotron_h.py`, `halo/distributed/`, `halo/optimizers/adamw_bf16.py`, `halo/trainers/`, `halo/entrypoints/model_setup.py`, and `scripts/training/grpo/offline.py`.

1. **Packed varlen FlashAttention-3 and zero-sync host preparation:** Packs multi-row offline GRPO micro-batches into one document-isolated varlen sequence under `flash_attention_3` with `256`-token isolated unscored tail alignment, gated off when balancing or replay is active. Also aligns 1D head targets to `256`, caches unwrapped backbones and head projections weakly, derives `row_spans` on CPU without D2H sync, and uses 2 pinned async H2D copies.
2. **Atomic-free Triton Mamba-2 SSD and fused MoE kernels:** Replaces eager Mamba-2 scans with `seq_idx`-isolated atomic-free Triton forward and backward SSD kernels using automatic fp16/fp32 precision and `do_not_specialize=['nchunks']` warmup at `nchunks=2`. Adds fused Triton grouped gated RMSNorm, `ReLU2`, a single-launch sigmoid-biased top-k router, and zero-copy `2688` to `2816` DeepEP wire padding inside `_gather_reduce`.
3. **FSDP2 prefetch, coalesced EP all-reduce, and selective GC:** Wires ZeRO-2 explicit 2-ahead forward prefetching while keeping `LAYERS_PER_UNIT=2`. Groups EP replicated gradient hooks into 5-layer buckets, overlaps the shared expert on a side stream during backward, and applies rank-synchronized selective GC across `dp_scope_group` with pre-seeded DeepEP `capacity_scope` so all 52 of 52 blocks stay uncheckpointed inside `57.6 GiB`.
4. **SM90 multi-tensor `AdamWBF16` and Triton L2 norm:** Enables Hopper multi-tensor optimizer launches with direct pinned host tables and folds power-of-two `1/8` expert gradient scaling into `AdamWBF16` while leaving `_adam_bf16_sr_kernel` untouched. Replaces per-tensor norm ops with a vectorized persistent Triton `multi_tensor_l2_norm_sq` kernel and merges FSDP and EP `AllReduce_f32` collectives.

## Result

Measured with `compare.py run nemotron-3.5-lightning-offline-grpo-ep8` against base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` on 8 H100 80GB HBM3 GPUs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Each side ran 100 steps with 1 discarded warm-up launch and 3 interleaved repeats at seed 42. All checks passed on every repeat: `finite_loss`, `batch_digests`, `step1_loss`, and `loss_mean`.

- Headline: `4.48` to `23.7 samples/s/GPU`, gain `5.2748` or `+427.48%`.
- `seq 6k, batch 8`: baseline `4.48`, head `23.7 samples/s/GPU`.
- Peak allocated GiB, base/head: `44.0/57.6`.
- Median seconds to step 1, base/head: `166.1/185.2`.
- Median seconds to measured window, base/head: `173.9/187.6`.
- Step-1 gradient norm, base/head: `0.5` median, range `0.5` to `0.5`, versus `0.5`.
- Optimizer update record, base/head: `378/378`, matching the first base repeat.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

Needs 8 H100 GPUs on one node inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Takes `4` minutes per manifest `run.minutes`.

## What it builds on

Nothing beyond Halo and the packages already installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## Limits

Varlen micro-batch packing with FlashAttention-3 applies to multi-row chunked offline GRPO without CP or PP on models passing `reject_unpackable_model`. Other topologies or models fall back cleanly to the unpacked dense or padded path. Selective checkpointing scales dynamically with packed token count and GPU HBM headroom, falling back to full checkpointing when memory is tight.

## Acknowledgment

- Rules read and accepted by: @Kasempiternal, 2026-12-04
- Rules read and accepted by: @jusKnows, 2026-12-06
