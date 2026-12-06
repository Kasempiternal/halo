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

Used NVIDIA Nsight Systems (`nsys`) across six iterative 8× H100 profiling passes on `nemotron-3.5-lightning-offline-grpo-ep8` (`6144x8`, EP=8 + FSDP2) to lift GPU utilization (`76.0% → 86.0%` in Pass 6 alone) and eliminate compounding compute, communication, and host-stall bottlenecks:

1. **Varlen FlashAttention-3 packed offline GRPO & zero-sync pre-forward path** (`halo/trainers/grpo/offline/{trainer,group_sampler}.py`, `halo/trainers/grpo/{logprob_scoring,packed_forward}.py`, `halo/trainers/hidden_state_forward.py`, `halo/trainers/loop/dataloaders.py`, `halo/entrypoints/model_setup.py`, `scripts/training/grpo/offline.py`): packs multi-row chunked offline GRPO micro-batches into one document-isolated `[1, N]` varlen sequence under Hopper `flash_attention_3` (`cu_seq_lens_q/k` + `seq_idx`), adds 256-token isolated unscored tail alignment (automatically gated off when expert load balancing or routing capture/replay is active) and 256-aligned 1D `lm_head` targets (zero-padded rows sliced off before loss), caches unwrapped backbones and output embeddings weakly to remove recursive 1,500-module tree walks, derives `row_spans` on CPU before async pinned device transfer (zero extra batch dict keys, zero D2H sync), and coalesces packed row metadata into two pinned async H2D copies (`int64` + `int32`).
2. **Atomic-free Triton Mamba-2 SSD & fused Nemotron-H / MoE kernels** (`halo/kernels/mamba2_ssd.py`, `halo/kernels/nemotron_h.py`, `halo/kernels/moe_permute.py`, `halo/models/families/nemotron_h.py`, `halo/distributed/expert_parallel/{moe_layer/compute.py,deepep/backends.py,deepep/dispatcher.py}`): replaced eager Mamba-2 chunked scan with native `seq_idx`-isolated Triton forward+backward SSD kernels (`ddA_cs` backward atomics replaced by deterministic partial slots; `precision_mode="auto"` keeps exact IEEE fp32 on `float16`; `do_not_specialize=["nchunks"]` preserves 128-bit vector loads; warmed at `2 * chunk_size` with `_is_plain_cuda` checked on all tensor inputs), added fused Triton grouped gated RMSNorm, `ReLU2`, and single-launch fp32 `fused_sigmoid_biased_topk` router (saving ~0.6 GiB VRAM and 2,500+ eager ops across 3 steps), and fused `2688 → 2816` zero-padding directly into `_gather_reduce_kernel` (cutting `pad_hidden` launches in half zero-copy via `dispatcher.stash_zero_padded`).
3. **FSDP2 forward prefetch, 5-layer coalesced EP all-reduce, & selective GC** (`halo/distributed/fsdp.py`, `halo/distributed/expert_parallel/{parallelize.py,families/nemotron_h.py,moe_layer/layer.py,moe_layer/grad_sync.py}`): wired ZeRO-2 explicit 2-ahead forward prefetching while keeping `LAYERS_PER_UNIT=2` and `lm_head` on root; re-bucketed consecutive EP layers' replicated gradient hooks into 5-layer `_LayerGradCoalescer` buckets (`23 → 5` AllReduces/step, `2.61×` faster) with idempotent `reattach_dp_average_grad_hooks`; placed `shared_fn()` between `_compute_experts` and `combine` via `input_ready_evt` for BWD stream overlap; and hooked rank-synchronized HBM-calibrated selective GC onto `backbone_with_layers(model)` using `ep_config.dp_scope_group`, pre-seeding DeepEP's `capacity_scope` to drop a duplicate blocking `MAX` all-reduce, respecting `gradient_checkpointing_disable()`, and uncheckpointing all 52/52 blocks safely within `57.6 GiB` peak HBM.
4. **SM90 multi-tensor `AdamWBF16`, deferred `1/8` expert scaling, & vectorized Triton L2 norm** (`halo/optimizers/adamw_bf16.py`, `halo/kernels/grad_norm.py`, `halo/trainers/parallelism/{grad_sync,grad_clipping}.py`): enabled Hopper `(9, 0)` multi-tensor fused optimizer launches with direct pinned host table allocation, folded power-of-two single-group EP gradient scaling (`1/8`) into `AdamWBF16.step()` via `defer_param_grad_scale` (preserving `_adam_bf16_sr_kernel` TTGIR/PTX untouched), replaced per-tensor `_foreach_norm` + `torch.stack` with a vectorized persistent single-launch Triton `multi_tensor_l2_norm_sq` kernel (`tl.multiple_of` + 32-bit lane offsets over 64-bit block pointers), and merged identical-rank FSDP + EP norm `AllReduce_f32` collectives into one.

## Result

Measured cleanly from committed `HEAD` (`43523a6d`, `modified: false`) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on **8× NVIDIA H100 80GB HBM3** (`seed: 42`, `100` steps, 1 discarded warm-up + 3 interleaved repeats per side vs `base f08583f65e4bb927f0f3d61d6d16daaa01ef7824`):

- **Headline (`nemotron-3.5-lightning-offline-grpo-ep8`, `seq 6k, batch 8`):** **`4.48 → 23.7 samples/s/GPU`** (**`5.2748×` / `+427.48%`**)
  - Repeat rates: base `[4.485, 4.480, 4.487]` (median `4.485`) vs head `[23.656, 23.607, 23.762]` (median `23.656`)
  - All checks passed on every repeat: `finite_loss ok`, `batch_digests ok`, `step1_loss ok` (bitwise identical `-0.120664` across all 3 repeats), `loss_mean ok` (`-0.159314` base vs `-0.159388` head, diff `7.4e-5` vs allowed `1.68e-3`)
  - Step-1 gradient norm: `0.5 (0.5 to 0.5) / 0.5`; optimizer update record: `378/378, as the first base repeat`
  - Peak allocated VRAM (base / head): `44.0 GiB / 57.6 GiB` (`22.0 GiB` free headroom); median time to measured window: `173.9 s / 187.6 s`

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
