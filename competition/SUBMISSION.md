# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: `modal`, `lovable`
- Team lead: @Kasempiternal
- Team / Author: @Kasempiternal, @jusKnows
- Branch of the public fork that holds the final code: `opt-inkling`

## What changed and why

Profiled `inkling2-mini-sft-lora-1gpu` on Hopper (`1× NVIDIA H100 80GB HBM3` and `1× H200`) and kept the row config's `gradient_checkpointing: true` strictly active across all 48 looped layers with zero selective checkpointing override or bypass. Changes live in `halo/kernels/lowp/{sm90_lowp_grouped_mm.cu,sm90_lowp_grouped_mm.py,frozen_bank.py,dequant_triton.py}`, `halo/kernels/{sm90_inkling2_fa3.cu,sm90_inkling2_fa3.py,sm90_inkling2_fused.cu,sm90_inkling2_fused.py,inkling2.py,inkling2_attention.py,softcap_cross_entropy.py,fused_glu.py,moe_permute.py,moe_route_sort.py,grouped_mm.py}`, `halo/models/families/inkling2.py`, `halo/models/attention/inkling2_relative_flex.py`, `halo/distributed/expert_parallel/{families/inkling2.py,moe_layer/compute.py,moe_layer/frozen_banks.py}`, `halo/model_loading/parallel/loader.py`, `halo/entrypoints/model_setup.py`, and `halo/optimizers/adamw_bf16.py`:

1. **Lossless native-packed NVFP4/MXFP8 frozen expert banks + stall-free Hopper SM90a RS-WGMMA grouped GEMM (`sm90_lowp_grouped_mm.cu`):** Keeps frozen quantized experts in their exact native NVFP4/MXFP8 checkpoint storage instead of dequantizing 52.8 GB to BF16 at load (cutting startup by `12–19 s` and slashing peak VRAM by up to `38.4 GiB`), and executes register-sourced Hopper WGMMA (`HGMMA`) grouped GEMMs directly from packed weights using `k32` half-stage ping-pong (`WARPGROUP.DEPBAR.LE gsb0, 0x1`) and pipelined 4-HGMMA bursts — verified via `nvcc -arch=sm_90a -Xptxas=-v` + `cuobjdump -sass` at `0/66` `ptxas C7512` serializations and `0` spills across all 56 ping-pong configs.
2. **Custom Hopper SM90a FlashAttention-3 relative-position-bias kernels (`sm90_inkling2_fa3.cu`):** Replaces compiled FlexAttention across all sliding and full attention layers with dedicated SM90a FA3 kernels carrying Inkling-2's `d_rel=16` relative position bias.
3. **Zero-spill SM90a fused Inkling-2 CUDA/Triton decoder kernels (`sm90_inkling2_fused.cu`, `inkling2.py`):** Fuses exact-`3072` `sigmoid_gate` (144 launches/step), `d_rel=16` `head_norm` (144 launches/step, with warp-uniform `__shfl_xor_sync`), 1-barrier `dual_rms_norm_2304`, `BlockAttnRes`, `tanh_mix_rmsnorm`, and MoE SwiGLU/permute with FP32 internal accumulation and BF16 boundary writes — verified at `0` register spills across the entire `.cu` file on `sm_90a`, `sm_80`, and `sm_100`.
4. **Hoisted zero-`m` `MessageGate` under strict 48/48 full GC + CUDA Graph capture + masked softcapped CE:** Eliminates redundant `BlockAttnRes` / FP32 message materializations inside every loop layer while keeping all 48 layers strictly checkpointed (`ckpt_fn(_full_fn, ...)`), adds PEFT/dropout/determinism-safe CUDA Graph capture, compacts ignored prompt tokens (`label == -100`) before chunked softcapped cross-entropy (`softcap_cross_entropy.py`), and collapses optimizer launches with SM90 multi-tensor `AdamWBF16` (FP32 moments, BF16 parameter updates).

## Result

Measured cleanly in a single container from committed code `HEAD` (`a4c4e8c49bfc51c4d208f8a43fede63bcd8f6e5c`, `modified: false`, `kit_modified: false`, `points_complete: true`) with `compare.py run inkling2-mini-sft-lora-1gpu --base 70cd62be9e925056afac9b8fa005bb72573079f8 --repeats 3` on `1× NVIDIA H100 80GB HBM3` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`25` steps, `1` discarded warm-up + `3` interleaved repeats per side, seed `42`; all 7 checks passed on every repeat across all 5 scored points: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`; `240/240` stepped parameters matching base):

- **Headline (geometric mean over all 5 points both sides fit, 5/5 outside noise):** **`2,088.7 → 9,186.6 tokens/s/GPU`** (**`4.3983×` / `+339.83%`**)
- **Measured points:**
  - `seq 1k, batch 1`: **`1,439.4 → 6,909.6 tokens/s/GPU`** (`4.800×`, `53.6 → 38.3 GiB`, `-15.3 GiB`)
  - `seq 1k, largest batch that fits (6)`: **`2,361.7 → 10,932.7 tokens/s/GPU`** (`4.629×`, `75.5 → 37.1 GiB`, **`-38.4 GiB`**)
  - `seq 2k, batch 1`: **`2,071.9 → 8,466.2 tokens/s/GPU`** (`4.086×`, `58.0 → 38.9 GiB`, `-19.1 GiB`)
  - `seq 2k, largest batch that fits (3)`: **`2,418.5 → 10,529.9 tokens/s/GPU`** (`4.354×`, `75.5 → 37.1 GiB`, **`-38.4 GiB`**)
  - `seq 4k, batch 1` / `largest batch (1)`: **`2,333.6 → 9,715.6 tokens/s/GPU`** (`4.163×`, `66.7 → 36.0 GiB`, `-30.7 GiB`)
  - `seq 8k, batch 1` / `largest batch (1)`: base OOM → head fits at **`10,062.0 tokens/s/GPU`** (`26.3 GiB`)
  - `seq 16k, batch 1` / `largest batch (1)`: base OOM → head fits at **`10,062.4 tokens/s/GPU`** (`27.9 GiB`)
  - `seq 32k, batch 1` / `largest batch (1)`: base OOM → head fits at **`9,275.6 tokens/s/GPU`** (`35.8 GiB`)
- **Post-hardening 5-point verification (`d29d9a76`, `-603` dead `halo/` LOC pruned):** After adding `B=0`/`T=0`/`n_rows=0` guards, allocator-aware `mem_get_info` VRAM planning, and pruning dead CUDA/Python helpers, all 3 SM90a `.cu` extensions compiled cleanly (`0` NVCC errors), GPU hidden-point stress tests passed, and a pinned `1× NVIDIA H100 80GB HBM3` `relaxed_repeats.py` 5-point preview passed every real check (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band` all `ok`, `240/240` stepped params) at **`4.773×`** (`1024x1` `6,742.6`, `1024x6` `10,914.9`, `2048x1` `8,325.0`, `2048x3` `10,517.0`, `4096x1` `9,651.2 tok/s/GPU`; `36.0–38.9 GiB`).

## Dead ends rejected

- **Naive `k64` RS-WGMMA scheduling & fused epilogue variants (`FUSE_MODE`, `SCHED_MODE=2`):** Triggered `ptxas C7512` WGMMA barrier stalls (`4/5` configs stalled) and register spills; switching to `k32` half-stage ping-pong (`WARPGROUP.DEPBAR.LE gsb0, 0x1`) eliminated all stalls (`0/66` C7512) and spills, and dead experimental branches were pruned (`-603` judged LOC).
- **Selective gradient-checkpointing bypass:** Rejected strictly for competition integrity; every looped layer stays 100% under `gradient_checkpointing: true` (`48/48` layers).

## Platforms used

- **Modal (`1× NVIDIA H100 80GB HBM3`, `1× H200`, `16-CPU` workers):** Primary compute platform across both teammates' Modal workspaces (`~$552` combined team Modal compute across `@Kasempiternal`'s `382` runs / `$352.30` and `@jusKnows`'s dedicated `~$200` Modal workspace), powering CPU model/dataset caching, `1× H200` kernel parity gates, the 65-launch 3-repeat official `compare.py run` (`87 min`, `4.3983×`), and the post-hardening `1× H100` 5-point `relaxed_repeats.py` verification (`4.773×`) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- **NVIDIA Brev (`1× H100 80GB HBM3`, `1× H200 141GB HBM3e`):** Used for earlier Hopper SM90a kernel microbenchmarks, profiling passes, and ablation validation inside the same container image.
- **Lovable:** Built and hosted the public no-login interactive 6-track benchmark showcase, per-point VRAM/throughput telemetry explorer, and technical writeup at https://halo-silicon-wall.lovable.app.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Requires `1× NVIDIA H100 80GB` (or `1× NVIDIA H200`) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and takes ~`2` minutes per launch (after weights and CUDA extensions are cached).

## What it builds on

Halo `1.3.0` (`70cd62be9e925056afac9b8fa005bb72573079f8`) and pinned packages pre-installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`torch==2.11.0+cu130`, `triton==3.6.0`, `peft==0.22.0`, `transformers==5.24.1`, `flash-attn` FA2/FA3).

## Limits & cross-architecture portability

Fused decoder kernels (`sm90_inkling2_fused.cu` compiling dynamically for `-gencode=arch=compute_{maj}{min_}`, verified `0` register spills on `sm_80`, `sm_90a`, and `sm_100`), Triton ops (`inkling2.py`), masked chunked `softcap_cross_entropy.py`, CUDA Graphs, `48/48` honest GC, and `AdamWBF16` run natively across Hopper (`H100`/`H200`) and Blackwell (`B200`/`B300`). Custom `sm_90a` RS-WGMMA NVFP4/MXFP8 grouped GEMMs and `sm_90a` FA3 relative-attention kernels target Hopper (`SM90a`) where hardware lacks Blackwell's native `tcgen05` FP4/FA4 paths, and fall back cleanly to Triton/PyTorch paths on Blackwell, non-Hopper GPUs, CPU, eval, or deterministic mode. Frozen NVFP4 (`W4A16`) and MXFP8 (`W8A16`) expert weights remain in their lossless native checkpoint formats and are dequantized in-register to BF16 with zero extra quantization; all tensor-core accumulations and softmax/norm reductions execute in FP32 with BF16 boundary outputs and tile/warp reduction-order differences vs eager PyTorch (producing expected BF16 ULP-level variation within the official `step1_loss`, `loss_band`, and `loss_mean` gates). Fused CUDA/Triton softcapped SwiGLU, softmax, and CE kernels use `--use_fast_math` / PTX fast approximations (`ex2.approx.ftz.f32`, `rcp.approx.ftz.f32`, Triton `libdevice.tanh`), and `AdamWBF16` retains FP32 moments (`exp_avg`, `exp_avg_sq`) while rounding parameter updates to BF16. Full gradient checkpointing stays strictly governed by the run config across all 48 layers with zero selective bypass. Masked-token compaction in `fused_masked_softcap_ce` yields its largest compute savings when prompt tokens are masked (`train_on_completions_only: true`), though chunked softcapped CE still eliminates `[B, S, V]` logit materialization on unmasked batches.

## Acknowledgment

- Rules read and accepted by: @Kasempiternal, 2026-12-04
- Rules read and accepted by: @jusKnows, 2026-12-06
