# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category: `sft-step-time`
- Reference row: `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: `modal`
- Team lead: @Kasempiternal
- Team / Author: @jusKnows, @Kasempiternal
- Branch of the public fork that holds the final code: `opt-inkling`
- Measured code commit: `7d629fab2c92388205d0fd24dcb72c0fb79c66e3`

## What changed and why

We profiled `inkling2-mini-sft-lora-1gpu` on 1 NVIDIA H100 80GB HBM3 GPU with NVIDIA Nsight Systems and Nsight Compute. After removing eager dispatch overhead with Triton fusions and paired CUDAGraphs, profile time sat inside frozen NVFP4/MXFP8 MoE expert GEMMs, relative FlashAttention, looped-layer message gates, MoE routing and permutation, and dense elementwise wrappers. We added three JIT-compiled CUDA extensions built strictly inside `TORCH_EXTENSIONS_DIR` or `TMPDIR`, keeping activations lossless in BF16 and FP32 and preserving training semantics.

1. **SM90a RS-WGMMA NVFP4 and MXFP8 grouped GEMMs:** In `halo/kernels/lowp/sm90_lowp_grouped_mm.cu` and `.py`, we add a fused Hopper v9 grouped GEMM for frozen NVFP4 W4A16 and MXFP8 W8A16 expert banks using in-place bijective weight prepacking with an inverse unpack path for fallback dequantization. NVFP4 block scales expand to BF16 while memory allows. Contiguous packed forward weights sit in a weakref-guarded cache keyed to the persistent bank tensor rather than a temporary view, with automatic eviction when token count grows. Intermediate NVFP4 DGRAD batches use L2 group scheduling, and tile geometry follows quantization format and average tokens per expert.
2. **Hopper SM90 FA3 relative FlashAttention:** In `halo/kernels/sm90_inkling2_fa3.cu`, `.py`, and `halo/kernels/inkling2_attention.py`, we replace compiled FlexAttention with a native SM90a FlashAttention kernel supporting circular-skewed relative bias and query-conditioned sinks, backed by the compact Hopper Triton kernel as fallback. The `bwd_dkv` kernel overlaps bias index reads with `S^T` and drains `dP^T = V @ dO^T` through `wgmma_wait<1>()` so `dS^T` overlaps `dV` WGMMA within the two-consumer-warpgroup register budget. The `bwd_dq_drs` kernel uses burst `wgmma_rs_mn_16` with intra-warp sync, and relative-bias backward stays deterministic and atomic-free.
3. **Exact-width CUDA fusions and hoisted zero-`m` `MessageGate`:** In `halo/kernels/sm90_inkling2_fused.cu`, `.py`, and `halo/kernels/inkling2.py`, we hoist the shared normalized loop-pass representations once per recurrence pass so the 48 loop gates compute zero-`m` updates without materializing separate FP32 message tensors per layer. A full cross-warp `__syncthreads()` barrier in `block_sum_288` fixes a shared-memory write-after-read race across sequential reductions so repeated runs match on step-1 loss. The same module supplies 1-pass `BlockAttnRes` for `H=2304`, a 288-thread streaming `softcapped_silu_fwd` for `W=1152` paired with adjoint backward that drops saved expert outputs, ILP-2 cached `gather_2304_bf16`, `K=4` shift-register causal short convolutions, deterministic `E=128` `top_k=8` MoE counting sort, sub-warp vectorized BF16 `head_norm` for `head_dim` 64, 128, and 256, vectorized BF16 `sigmoid_gate_2304`, and 1-pass `RMSNorm` forward and backward `dx`.
4. **Exact BF16 and Ozaki split-K router forward with overlapped LoRA backward:** In `halo/kernels/inkling2.py` and `halo/distributed/expert_parallel/families/inkling2.py`, frozen `EPInkling2MoELayer` router forward covers all four BF16 and FP32 operand dtype pairs: exact single-pass BF16xBF16 with FP32 accumulation when both inputs are BF16, Ozaki BF16-split decomposition for mixed pairs, and split-K FP32 otherwise, alongside sparse top-k FP32 backward. Batched shared-input LoRA backward overlaps on a side CUDA stream and reuses concatenated `dh` buffers instead of duplicating `torch.cat`.
5. **Aligned vocab-split masked chunked softcapped cross-entropy:** In `halo/kernels/softcap_cross_entropy.py`, we hoist valid-token compaction ahead of the backbone and split `V=200058` so the main `lm_head` GEMM stays on 16-aligned SM90 WGMMA tensor cores without materializing full `[B, S, V]` logits.
6. **Parallel bank prepacking and SM90 multi-tensor `AdamWBF16`:** In `halo/model_loading/parallel/loader.py`, `halo/entrypoints/model_setup.py`, and `halo/optimizers/adamw_bf16.py`, frozen expert banks prepack during loading and optimizer steps launch as Hopper multi-tensor kernels with pinned host pointer tables.
7. **Paired backbone CUDAGraphs and zero-`m` selective checkpointing:** In `halo/models/families/inkling2.py`, we capture paired forward and backward whole-backbone CUDAGraphs with static-key replay, automatic pool eviction on shape changes, and eager fallback. Selective logical-call gradient checkpointing uses `use_reentrant=False` and adds a whole-plan check for hoisted zero-`m` activation usage, with or without saved `fm` buffers. All 48 logical calls stay uncheckpointed whenever contiguous weights and activations fit in GPU memory, with async pinned CPU offload above that.

## Result

Measured on 1 NVIDIA H100 80GB HBM3 GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (CUDA `13.0`, PyTorch `2.11.0+cu130`, NGC `26.03`, Transformers `5.24.1`) comparing clean commit `7d629fab2c92388205d0fd24dcb72c0fb79c66e3` (`modified: false`, `kit_modified: false`, `head_changed_during_run: false`) against base `70cd62be9e925056afac9b8fa005bb72573079f8`. Each side ran 25 steps with 1 discarded warm-up launch and 3 interleaved repeats at seed 42 (`compare.py run inkling2-mini-sft-lora-1gpu --repeats 3`, wall time `4562.1` s). All 7 checks passed on every repeat: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`. The optimizer update record was `240/240`, matching the first base repeat on every fitted point.

- Headline geometric mean over the 5 points both sides fit: `1,990.8` to `12,704.4 tokens/s/GPU`, gain `6.3815` (`+538.15%`, 5 points outside noise).
- `seq 1k, batch 1`: `1,155.3` to `9,349.5 tokens/s/GPU` (`8.093x`), peak allocated `53.6/44.6 GiB`.
- `seq 1k, largest batch that fits (6)`: `2,366.6` to `15,339.0 tokens/s/GPU` (`6.481x`), peak allocated `75.5/74.5 GiB`.
- `seq 2k, batch 1`: `2,014.7` to `11,613.2 tokens/s/GPU` (`5.764x`), peak allocated `58.0/51.5 GiB`.
- `seq 2k, largest batch that fits (3)`: `2,429.0` to `14,744.2 tokens/s/GPU` (`6.070x`), peak allocated `75.5/74.5 GiB`.
- `seq 4k, batch 1` and largest batch `1`: `2,337.3` to `13,477.7 tokens/s/GPU` (`5.766x`), peak allocated `66.7/61.1 GiB`.
- `seq 8k, batch 1` and largest batch `1`: base does not fit, head `14,101.3 tokens/s/GPU`, peak allocated `69.6 GiB`.
- `seq 16k, batch 1` and largest batch `1`: base does not fit, head `10,980.3 tokens/s/GPU`, peak allocated `72.8 GiB`.
- `seq 32k, batch 1` and largest batch `1`: base does not fit, head `9,507.7 tokens/s/GPU`, peak allocated `77.6 GiB`.

Median launch-to-step-1 time dropped from `43.8`–`45.8` s to `28.2`–`28.4` s across the 5 fitted points. Full unit output before the sweep passed `ruff check` on all modified Python files and `184` Inkling-2 and optimizer CPU tests.

## Platforms used

- **Modal (1x H100 80GB):** Early Triton fusion passes, initial kernel parity verification, Nsight Systems profiling, and early-milestone reference sweeps inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- **NVIDIA Brev (1x H100 80GB HBM3 SXM5 on Nebius):** Custom SM90a CUDA kernel development and tuning (grouped GEMM, FA3 relative attention, fused `H=2304` kernels), CUDAGraph parity and determinism checks, Nsight Systems and Nsight Compute profiling, the 184-test CPU check, and the final 3-repeat interleaved `compare.py` sweep stored in `competition/result.json`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Requires 1 H100 80GB GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Takes `12` minutes per manifest `run.minutes` (including first-run JIT extension builds). For the full sweep, pass `run inkling2-mini-sft-lora-1gpu --base 70cd62be9e925056afac9b8fa005bb72573079f8 --repeats 3`.

## What it builds on

Nothing beyond Halo's existing modules and packages installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## Limits

The custom SM90a grouped GEMM and FA3 extensions require a Hopper GPU and compile lazily into `TORCH_EXTENSIONS_DIR` or `TMPDIR`. Exact-width CUDA fusions, Triton kernels, paired backbone CUDAGraph capture, and `use_reentrant=False` selective checkpointing target single-GPU CUDA BF16 training with plain tensors. Distributed runs, non-Hopper GPUs, varloop models, layer hooks, CPU execution, eval mode, and nonzero LoRA dropout fall back to Triton or upstream PyTorch ops.

Paired CUDAGraph capture keys on static sequence and batch shapes, evicts cached pools on changes, and falls back to eager mode when headroom is tight. On an 80GB H100 it captured through `seq 16k` and ran eager at `seq 32k`. Outputs are not bit-identical to upstream eager ops because of reassociation in WGMMA, FA3, and split-K accumulations plus fast-math transcendentals. Step-1 losses matched bit-for-bit across all 3 repeats on every fitted point, and all 7 reference checks passed. Masked-token compaction in `fused_masked_softcap_ce` saves the most work when prompt tokens are masked, while still avoiding full `[B, S, V]` logit allocation otherwise.

## Acknowledgment

- Rules read and accepted by: @Kasempiternal, 2026-12-04
- Rules read and accepted by: @jusKnows, 2026-12-07
