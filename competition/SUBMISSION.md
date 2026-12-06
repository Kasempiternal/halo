# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): `async-rl` (offline GRPO on Nemotron)
- Reference row (optimization tracks): `nemotron-3.5-lightning-offline-grpo-ep8`
- Best-use tracks: `modal`
- Team lead: @Kasempiternal
- Branch of the public fork that holds the final code: `opt-nemotron`

## What changed and why

Used NVIDIA Nsight Systems (`nsys`) across five iterative 8× H100 profiling passes on `nemotron-3.5-lightning-offline-grpo-ep8` (`6144x8`, EP=8 + FSDP2) to eliminate five compounding GPU, communication, and host-stall bottlenecks:

1. **Varlen FlashAttention-3 packed offline GRPO with 256-token tail alignment** (`halo/trainers/grpo/offline/trainer.py`, `halo/trainers/grpo/logprob_scoring.py`, `halo/trainers/grpo/packed_forward.py`, `halo/entrypoints/model_setup.py`, `scripts/training/grpo/offline.py`): automatically packs multi-row chunked offline GRPO batches into one document-isolated `[1, N]` varlen sequence using Hopper `flash_attention_3` with host-precomputed `cu_seq_lens_q/k` + `seq_idx` (stripping ~42.5% padding waste and speeding up attention `16.7×`), and appends an isolated unscored tail document (`align_to=256`, excluded from `hidden_index`) to eliminate per-step cuBLASLt `cuKernelSetAttribute` cubin-load stalls and cross-rank stragglers.
2. **Fused Triton Mamba-2 SSD + Nemotron-H kernels** (`halo/kernels/mamba2_ssd.py`, `halo/kernels/nemotron_h.py`, `halo/kernels/moe_permute.py`, `halo/models/families/nemotron_h.py`): replaced eager Python/PyTorch Mamba-2 chunked scan with native `seq_idx`-isolated Triton forward+backward SSD kernels, fused grouped gated RMSNorm and `ReLU2` into single-pass Triton kernels, enabled shared-expert overlap with DeepEP dispatch (`_PREFER_SHARED_OVERLAP = True`), and fused DeepEP wire hidden-width padding.
3. **Rank-synchronized HBM-calibrated selective gradient checkpointing on the backbone** (`halo/distributed/expert_parallel/families/nemotron_h.py`): hooked the memory-budgeted selective GC planner onto `backbone_with_layers(model)` (with cached `(gc_blocks, kinds)` and live `AdamWBF16` static-memory sizing), eliminating all 52/52 block recomputes on `6144x8` while keeping peak VRAM at `58.2 GiB` (`~21 GiB` safety headroom).
4. **SM90 Hopper multi-tensor `AdamWBF16` & vectorized single-group EP gradient scaling** (`halo/optimizers/adamw_bf16.py`, `halo/trainers/parallelism/grad_sync.py`): enabled Hopper `(9, 0)` multi-tensor fused optimizer launches and replaced the 6,500-parameter walk + 46 sequential `grad.div_(8)` launches with a cached sharded-expert list and bit-exact power-of-two `torch._foreach_mul_`.

## Result

Measured cleanly from committed `HEAD` (`8ba03aa5`, `modified: false`) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on **8× NVIDIA H100 80GB HBM3** (`seed: 42`, `100` steps, 1 discarded warm-up + 3 interleaved repeats per side vs `base f08583f65e4bb927f0f3d61d6d16daaa01ef7824`):

- **Headline (`nemotron-3.5-lightning-offline-grpo-ep8`, `seq 6k, batch 8`):** **`4.49 → 21.9 samples/s/GPU`** (**`4.8818×` / `+388.18%`**)
  - Repeat medians: base `[4.486, 4.476, 4.490]` vs head `[21.901, 21.930, 21.864]`
  - All checks passed on every repeat: `finite_loss ok`, `batch_digests ok`, `step1_loss ok`, `loss_mean ok`
  - Step-1 gradient norm: `0.5 (0.5 to 0.5) / 0.5`; optimizer update record: `378/378, as the first base repeat`
  - Peak allocated VRAM (base / head): `44.0 GiB / 58.2 GiB`; median time to measured window: `172.5 s / 172.1 s`

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

Requires `8` NVIDIA H100 80GB GPUs on one node inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and takes ~`4` minutes per launch.

## What it builds on

Nothing beyond packages already installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`torch`, `triton`, `flash-attn`, `deep_ep`, `causal-conv1d`, `transformers`, `trl`).

## Limits

Varlen micro-batch packing with FlashAttention-3 applies to multi-row chunked offline GRPO (non-CP, non-PP) on models whose sequence mixers pass `reject_unpackable_model` (isolated by `seq_idx` / `cu_seq_lens`); other topologies or models fall back cleanly to the un-packed dense or padded path. Selective checkpointing scales dynamically with per-step packed token count and GPU HBM headroom, falling back to full checkpointing when memory headroom is tight.

## Acknowledgment

- Rules read and accepted by: @Kasempiternal, 2026-12-04
- Rules read and accepted by: @jusKnows, 2026-12-06
