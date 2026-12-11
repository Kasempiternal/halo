# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category: `async-rl`
- Reference row: `nemotron-3.5-lightning-offline-grpo-ep8`
- Best-use tracks: `modal`, `lovable`
- Team lead: @Kasempiternal
- Team / Author: @Kasempiternal, @jusKnows
- Branch of the public fork that holds the final code: `opt-nemotron`

## What changed and why

We profiled `nemotron-3.5-lightning-offline-grpo-ep8` on 8 H100 80GB HBM3 GPUs and kept the row config's `gradient_checkpointing: true` enabled across all 52 layers with zero selective bypass or override. Changes live in `halo/kernels/`, `halo/models/`, `halo/model_loading/liger/fused_modules.py`, `halo/distributed/`, `halo/optimizers/adamw_bf16.py`, `halo/runtime/process_group.py`, `halo/trainers/`, `halo/entrypoints/model_setup.py`, and `scripts/training/grpo/offline.py`.

1. **Packed varlen FlashAttention-3, post-last-mixer tail pruning, and zero-sync host prep:** Packs multi-row offline GRPO micro-batches into one document-isolated varlen sequence under `flash_attention_3` with `256`-token isolated unscored tail alignment (disabled when MoE balancing or routing replay is active) and prunes unscored prompt/padding tokens immediately after the last sequence-mixing layer (`L50` Mamba) before trailing pointwise MoE (`L51`) and `norm_f`. Caches unwrapped backbones and head projections weakly, derives `row_spans` on CPU without D2H sync, and uses 2 pinned async H2D copies.
2. **Atomic-free Triton Mamba-2 SSD and fused Nemotron-H / MoE kernels:** Replaces eager Mamba-2 scans with `seq_idx`-isolated atomic-free Triton forward and backward SSD kernels (`fp32` chunk-decay cumsums, `512`-wide 4-warp reverse state passing, zero-copy narrow-slice mixer projections, and packed 3-way split backward). Adds Pass-1 `rstd`-free Triton Gemma RMSNorm, Pass-1 in-place `ReLU2`, fused Triton grouped gated RMSNorm, BF16 TensorCore `-> fp32` router projection, single-launch sigmoid-biased top-k routing, and zero-copy `2688 -> 2816` DeepEP wire padding inside `_gather_reduce`.
3. **Dead-terminal recompute elimination under full 52/52 gradient checkpointing:** During Pass-2 activation recomputation (`scope.is_recompute`), skips terminal forward matmuls whose forward tensor values have zero value-reading consumers (`Mamba.out_proj`, `Attention.o_proj`, `shared_experts.down_proj` feeding `AddBackward0`, and routed `down_proj` + `MoEWeightedUnpermute` + `route_sort` feeding `ReplayCombineFunction`), while computing exact parameter and input gradients in backward and disabling redundant per-layer RNG state stashing when model dropout is zero.
4. **Pass-1 shared-expert / DeepEP dispatch overlap and 1D EP NVLS non-expert gradient sync:** Launches `shared_experts` on a side stream ahead of blocking `24`-SM DeepEP NVLink `dispatch_forward` in Pass 1 (utilizing `108` otherwise-idle SMs) while keeping pre-combine launch in Pass 2 so LIFO `seq_nr` autograd overlaps `combine_backward` with `shared_backward`. Uses non-hybrid intranode static-capacity `ElasticBuffer` (`EP_AVOID_RECORD_STREAM=1`) and replaces per-layer FSDP2 ZeRO-2 gather/reduce-scatter of small replicated non-expert parameters with bucketed async NCCL NVLS `AllReduce` (`EPReplicatedGradSync`), guarded by an automatic `18 GiB` VRAM / `131k`-token headroom check that falls back cleanly to FSDP2 + coalesced EP router hooks.
5. **Zero-spike static-arena head logprob scorer, cached-plan `AdamWBF16`, and cached-plan Triton L2 norm:** Computes `lm_head` log-probs in `[1024, V]` `fp32` tiles while saving `bf16` logits into a reusable `[6144, V]` static workspace (eliminating dynamic `[N, V]` allocator defrag spikes and backward head GEMM recomputation, with automatic fallback above `6144` tokens or low VRAM). Caches static device/offset plans for SM90 multi-tensor `AdamWBF16` (with deferred `1/8` expert gradient scaling) and persistent Triton `multi_tensor_l2_norm_sq`.

## Numerical differences disclosure

All weights, activations, DeepEP NVLink wire payloads, optimizer moments (`AdamWBF16` with stochastic rounding), and reductions remain pure BF16/FP32 (zero FP8 quantization). Minor floating-point rounding and reduction-order differences relative to stock eager PyTorch come from:
- BF16 TensorCore `tl.dot` router projection accumulating into `fp32` (vs upcasting activations/weights to `fp32` cuBLAS);
- `fp32` (vs `fp64`) intra-chunk `A * dt` decay cumsums in Triton Mamba-2 SSD;
- Fused single-pass Triton Gemma RMSNorm and grouped gated RMSNorm (`fp32` variance + scale multiply);
- Computing backward `dlogits = g * (onehot - softmax)` from forward-saved `bf16` logits + exact `fp32` `logsumexp` in the static-arena head scorer (`<= 1.9e-6` forward log-prob max diff).

On 100-step `recording.py` verification at `6144x8` (`seed=42`), `step1_loss = -0.120675` (reference band `[-0.121850, -0.119437]`) and `loss_mean = -0.158121` (reference `-0.159131 ± 0.002705`) at `23.569 samples/s/GPU` (`5.288x` over `4.457 samples/s/GPU` baseline, `339.47 ms/step`, `47.29 GiB` peak allocated VRAM).

## Result

- Official 3-repeat `compare.py` anchor (`competition/result.json`, commit `2412fbe3dea8`, `8× H100`): `4.46` -> `19.6 samples/s/GPU`, gain `4.3906x` (`+339.06%`), all checks passed (`finite_loss`, `batch_digests`, `step1_loss`, `loss_mean`).
- Verified 100-step `recording.py` Wave Y proof (`8× H100`, `6144x8`, `seed=42`, zero custom env flags): **`23.569 samples/s/GPU`** (**`5.2880x`**, `+428.80%`, **`339.47 ms/step`** vs `1,794.9 ms` base), `peak_mem_allocated_gib = 47.29 GiB`, `step1_loss = -0.120675` (`PASS`), `loss_mean = -0.158121` (`PASS`), `step1_grad_norm = 0.49886`.
- Post-hardening single-container `relaxed_repeats.py` back-to-back verification (`a4d071bf` vs `f08583f6`, Modal `8× NVIDIA H200`): **`23.579` vs `4.997 samples/s/GPU`** (**`4.718x`** on H200), bit-exact `step1_loss = -0.120675`, `378/378` stepped parameters, `47.29 GiB`, `0` real check failures (`finite_loss`, `batch_digests`, `step1_loss` all `ok`), plus `18/18` `test_nemotron_h_kernels.py` and `16/16` `test_import_layering.py` (`901` subtests) in `hopper-1.3.0`.

## Dead ends rejected (paired `8× H100` ablations)

- **`HALO_DEEPEP_FP8_DISPATCH=1` (`1×128` block-scaled FP8 wire):** `+2.89 ms/step` slower than pure-BF16 (`Y3`); quant/dequant kernel cost exceeded intra-node NVLink wire savings at `~4,864` packed tokens — pruned.
- **`HALO_DEEPEP_NO_CPU_SYNC=1`:** `+3.40 ± 1.45 ms/step` slower; padding expert GEMMs to worst-case `8,192` capacity outweighed removing overlapped CPU sync — pruned.
- **Pass-2 `_before_dispatch` shared-expert launch:** Lowered `shared_experts` autograd `seq_nr` below `_compute_experts`, serializing `shared_backward` ahead of `combine_backward`; restricted `_before_dispatch` strictly to Pass 1 (`not is_recompute`).
- **Dynamic `[N, 131072]` `fp32` `head_logprobs` allocation:** Caused `0.3s–1.0s` `expandable_segments` allocator defrag spikes on sequence-length high-water marks; replaced with persistent `[1024, V]` `fp32` + `[6144, V]` `bf16` static arena.

## Platforms used

- **Modal (`8× H100 80GB HBM3`, `8× H200`, `1× H100`, `16-CPU` workers):** Primary compute platform across both teammates' workspaces (`~$552` combined team Modal compute across `@Kasempiternal`'s `382` runs / `$352.30` — including `50+` dedicated Nemotron runs / `$79.89` — and `@jusKnows`'s dedicated `~$200` Modal workspace) running CUPTI/Nsight Systems kernel profiling, `1× H100` numerical/allocator preflights, 60-step paired additive `8× H100` ablation ladders, 100-step `5.288x` Wave Y verification, post-hardening `8× H200` `relaxed_repeats.py` verification (`4.718x`), and CPU suites inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- **NVIDIA Brev / SFCompute (`8× H100 80GB HBM3`, `NV18` NVSwitch):** Ran earlier 3-repeat interleaved `compare.py` anchor (`4.3906x`) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- **Lovable:** Built and hosted the public no-login interactive 6-track benchmark showcase, VRAM/throughput telemetry explorer, and technical writeup at https://halo-silicon-wall.lovable.app.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

Needs 8 H100 (or 8 H200) GPUs on one node inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Takes `4` minutes per manifest `run.minutes`.

## What it builds on

Halo `1.3.0` (`f08583f65e4bb927f0f3d61d6d16daaa01ef7824`) and pinned packages pre-installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`torch==2.11.0+cu130`, `triton==3.6.0`, `nvidia-nccl-cu13==2.31.2`, `DeepEP` `af9a040`, `flash-attn` FA3, `causal-conv1d==1.6.2.post1`, `transformers==5.24.1`).

## Limits & cross-architecture portability

All optimizations are implemented in pure PyTorch and Triton with zero `sm_90a`-only assembly (`~99%` portable across Hopper `H100`/`H200`, Blackwell `B200`/`B300`, and RTX PRO Blackwell; verified directly on both `8× H100` and `8× H200`). Varlen micro-batch packing with FlashAttention-3 applies to multi-row chunked offline GRPO without CP or PP on models passing `reject_unpackable_model`. `EPReplicatedGradSync` and the static-arena head scorer automatically check per-rank VRAM and token headroom and fall back cleanly to FSDP2 and dual-chunked head scoring on extreme shapes. Full gradient checkpointing stays governed strictly by the run config across all 52 layers.

## Acknowledgment

- Rules read and accepted by: @Kasempiternal, 2026-12-04
- Rules read and accepted by: @jusKnows, 2026-12-06
