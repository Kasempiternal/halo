# Submission

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `gemma4-26b-a4b-sft-ep2`
- Best-use tracks: `modal`, `lovable`
- Team lead: @Kasempiternal
- Team / Author: @Kasempiternal, @jusKnows
- Branch of the public fork that holds the final code: `opt-gemma`

## What changed and why

Profiled `gemma4-26b-a4b-sft-ep2` end-to-end with NVIDIA Nsight Systems (`nsys`) on Hopper `2× NVIDIA H200` and eliminated every major GPU compute, communication, memory, and CPU-launch bottleneck across `halo/kernels/{moe_quack_grouped.py,moe_fused_grouped.py,moe_route_sort.py,gemma4_cuda_ops.py,gemma4_d512_attn.py,gemma4_ptx_ops.py,gemma4_qkv_norm_rope.py,gemma4_rope.py,gemma4_router.py,flash_wide_head.py,fused_causal_softmax.py,masked_softcap_ce.py,rmsnorm_fast_bwd.py,grad_norm.py,tied_embed_grad.py}`, `halo/distributed/expert_parallel/{deepep/ep2_allgather.py,families/gemma4.py,families/gemma4_cudagraph.py,families/gemma4_dualpipe.py}`, `halo/distributed/fsdp.py`, `halo/models/{families/gemma4.py,families/gemma4_cudagraph.py,attention/sdpa_flex_sliding.py}`, `halo/optimizers/{adamw_bf16.py,adamw_fp8_sqrtv.py}`, and `halo/trainers/{distributed_trainer.py,parallelism/grad_clipping.py,parallelism/grad_sync.py}`:

1. **SM90 Quack WGMMA+TMA grouped GEMM MoE + zero-sync static-cap routing + register-space L2-sq norms:** Replaces `F.grouped_mm` and host-syncing routing sorts with CuTe DSL (`quack`) WGMMA+TMA grouped GEMMs, descending-K varlen-K scheduling, fused GeGLU/permute/unpermute, and register-space varlen-K L2-sq gradient norm accumulation during expert backward.
2. **EP2 SymmetricMemory Copy-Engine P2P dispatch/combine:** Replaces DeepEP buffer spin-barriers on 2-GPU NVLink EP with symmetric-memory copy-engine P2P dispatch/combine and zero-sync static-cap arenas, fully CUDA-Graph capturable.
3. **FSDP2 ZeRO-2 per-unit CUDA Graphs + async communication overlap:** Captures per-FSDP2-unit forward and backward CUDA Graphs with async next-unit AllGather, root prefetch, and `lm_head`/ReduceScatter/grad-norm overlap, collapsing hundreds of per-step Python/CUDA launches into direct graph replays.
4. **Wide-head `d=512` attention + fused Gemma-4 decoder ops:** Adds dedicated `d=512` Hopper Triton/Flash attention (`gemma4_d512_attn.py`, `flash_wide_head.py`), zero-alloc static causal/sliding masks (`sdpa_flex_sliding.py`), fused QKV-norm-RoPE, fused router, vectorized CUDA/PTX Gemma-4 decoder fusions (`gemma4_cuda_ops.py`, `gemma4_ptx_ops.py`), and fast-backward RMSNorm (`rmsnorm_fast_bwd.py`).
5. **Masked-token compacted softcapped cross-entropy + tied-embedding gradient scatter:** Compacts out masked prompt tokens (`label == -100`) before `lm_head`, computes softcapped CE and in-place logit gradients in chunks without materializing `[B, S, 262144]` logits (`masked_softcap_ce.py`), and fuses tied embedding gradient scatter (`tied_embed_grad.py`).
6. **Role-aware block-scaled FP8 SqrtV `AdamWBF16` + multi-tensor L2 grad norm:** Stores `B=128` block-scaled FP8 E4M3 first and `sqrt(v)` second moments for hidden 2D+ BF16 weights (keeping 1D norms, embeddings/heads, routers, LoRA, and convs on BF16 moments), cutting peak VRAM by up to `38.0 GiB` and unlocking `8k` and `16k` sequences where baseline OOMs.

## Result

Measured cleanly in a single container from committed code `HEAD` (`3b551b9d0ef2763d70f52b6cab4f8760a5cc254b`, `modified: false`, `kit_modified: false`, `points_complete: true`) with `compare.py run gemma4-26b-a4b-sft-ep2 --base f08583f65e4bb927f0f3d61d6d16daaa01ef7824 --repeats 3` on `2× NVIDIA H200` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`25` steps, `1` discarded warm-up + `3` interleaved repeats per side, seed `42`; all 7 checks passed on every repeat across all 5 scored points: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`; `627/627` stepped parameters matching base):

- **Headline (geometric mean over all 5 points both sides fit, 5/5 outside noise):** **`4,754.3 → 12,797.2 tokens/s/GPU`** (**`2.6917×` / `+169.17%`**)
- **Measured points:**
  - `seq 1k, batch 1`: **`2,865.9 → 8,312.0 tokens/s/GPU`** (`2.900×`, `101.7 → 80.9 GiB`, `-20.8 GiB`)
  - `seq 1k, largest batch that fits (6)`: **`3,006.2 → 17,239.8 tokens/s/GPU`** (`5.735×`, `135.4 → 97.4 GiB`, **`-38.0 GiB`**)
  - `seq 2k, batch 1`: **`5,141.9 → 11,570.1 tokens/s/GPU`** (`2.250×`, `101.8 → 81.0 GiB`, `-20.8 GiB`)
  - `seq 2k, largest batch that fits (2)`: **`7,483.4 → 14,705.9 tokens/s/GPU`** (`1.965×`, `117.9 → 84.1 GiB`, `-33.8 GiB`)
  - `seq 4k, batch 1` / `largest batch (1)`: **`7,326.7 → 14,076.8 tokens/s/GPU`** (`1.921×`, `121.8 → 88.0 GiB`, `-33.8 GiB`)
  - `seq 8k, batch 1` / `largest batch (1)`: base OOM → head fits at **`15,917.0 tokens/s/GPU`** (`90.9 GiB`)
  - `seq 16k, batch 1` / `largest batch (1)`: base OOM → head fits at **`13,792.1 tokens/s/GPU`** (`106.3 GiB`)
  - `seq 32k, batch 1` / `largest batch (1)`: base OOM, head OOM

## Platforms used

- **Modal (`2× NVIDIA H200 141GB HBM3e SXM`, `1× H200`, CPU workers):** Used for all Nsight Systems (`nsys`) profiling, kernel microbenchmarks, parity gates, and the complete single-container 65-launch 3-repeat official `compare.py run` (`3b551b9d0ef2`) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with persistent Modal Volume v2 caching.
- **Lovable:** Built and hosted the public no-login interactive 6-track benchmark showcase, per-point VRAM/throughput telemetry explorer, and technical writeup at https://halo-silicon-wall.lovable.app.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1
```

Requires `2× NVIDIA H200` (NVLink) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and takes ~`3` minutes per launch (after weights are cached).

## What it builds on

Halo and the packages already installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (including `quack-kernels`, `liger-kernel`, FlashAttention, and Triton).

## Limits

SM90 Quack grouped GEMMs, EP2 SymmetricMemory P2P, and FSDP2 ZeRO-2 CUDA Graphs target Hopper (`SM90+`) EP=2 BF16 full SFT and fall back cleanly to standard Halo paths on non-Hopper GPUs, CPU, eval, or deterministic mode. Masked-token compaction in `fused_masked_softcap_ce` yields its largest compute savings when prompt tokens are masked (`train_on_completions_only: true`), though chunked softcapped CE still eliminates `[B, S, 262144]` logit materialization when all tokens are unmasked. FP8 SqrtV optimizer moments keep 1D norms, embeddings/heads, routers, LoRA, and conv parameters on BF16 moments. Competition parity checks follow the Halo Discord FAQ guidance for `gemma4-26b-a4b-sft-ep2` permitting minor step-2 BF16 rounding drift across reduction orders; on 2x H200 SXM all 7 parity checks pass (`step1_loss`, `loss_band`, `loss_mean` within tolerance).

## Acknowledgment

- Rules read and accepted by: @Kasempiternal, 2026-12-04
- Rules read and accepted by: @jusKnows, 2026-12-06
