# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category: `data-processing`
- Reference row: `qwen3-4b-data-processing-cpu16`
- Best-use tracks: `modal`, `lovable`
- Team lead: @Kasempiternal
- Team / Author: @Kasempiternal, @jusKnows
- Branch of the public fork that holds the final code: `opt-hf`

## What changed and why

We profiled Halo's offline raw-text data-preparation and tokenization stages on 16 pinned CPUs across `prepare_dataset_tool.py`, `preparation.py`, `tokenization.py`, `parquet_reader.py`, `batch_text_packing.py`, and `coordinated_map.py`. All changes live in `halo/data/preprocessed/` and `halo/data/pipeline/coordinated_map.py`, with zero new third-party dependencies, zero import-time compilation, and zero persistent on-disk `.so` cache (compilation runs lazily inside the measured clock on every cold launch). Per competition FAQ disclosure: when `tokenizer_backend: hf` is configured on supported raw-text datasets, `_native_prep.c` replaces the Python preprocessing/tokenization and BFD packing loop while producing bit-identical token IDs and Arrow shard outputs (falling back automatically to the Python/HF Rust path when unsupported or `HALO_NATIVE_DATA_PREP=0`).

1. **Lazy parallel dialect-specialized micro-TU C99 build (`_native_prep.c`, `native_prep.py`, `prepare_dataset_tool.py`):** Splits the native C99 engine into 17 micro-translation units grouped into minimal `fused`/`tok` x `qwen3`/`o200k`/`gemma4` profiles compiled in parallel at `-O1`/`-O0` and linked via `ld.gold`. Overlaps compilation with `AutoConfig` and Parquet header parsing under a strict `try/finally` join, verifies the dialect inside `bpe_load_json` with automatic fallback to the full build, and snapshots the library cache under `_native_lib_lock` so `parquet_reader.py` reuses already-compiled symbols with zero recompilation.
2. **Fused `mmap` Parquet decode into L3-hot hugepage token slabs (`_native_prep.c`, `parquet_reader.py`):** Scans Compact Thrift page headers over `mmap` (resolved by flattened Parquet leaf path with strict PLAIN/RLE/Thrift bounds checks), decompresses Snappy/PLAIN/DICT pages directly into thread-local `MADV_HUGEPAGE` slabs using byte-balanced work partitioning across 16 pinned threads, and preserves the VLM image-column refusal guard before projection.
3. **Zero-padding 3-way 64B `Short16` BPE, 8-word MSHR prefetch & headerless SSE2 scanners (`_native_prep.c`):** Uses headerless GCC vector SSE2 pretokenizer and 2-byte `added_first` scanners (avoiding `<emmintrin.h>` compile overhead, with `#ifdef __AVX2__` support), a lazy-`calloc` 64B-aligned 3-way `Short16Set` (`SHORT16_SET_BITS=13`, zero eager memset tax) with branchless `hash_short15`, an 8-word MSHR prefetch pipeline overlapping L2/L3 cache-line fetches, a lock-free 512K shared `OovHt`, and parallel `merge_ht` zeroing.
4. **Exact C-side Unicode 16.0 NFC window extraction (`_native_prep.c`, `_ucd16_table.py`, `native_prep.py`):** Extracts only codepoints with `CCC != 0`, `NFC_QC != YES`, or Hangul composition triggers (verified across all `1,114,112` Unicode 16.0 codepoints with `0` missed) plus one preceding codepoint, then verifies the entire batch in a single `unicodedata.is_normalized("NFC", ...)` call and patches only the rare non-NFC documents.
5. **Hardware-bitset BFD packing and direct C99 `writev()` Arrow IPC (`_native_prep.c`, `native_prep.py`):** Runs exact multi-threaded hardware-bitset Best-Fit-Decreasing packing and writes 4 Arrow IPC stream shards directly via `writev()` using a live PyArrow-self-verified header template and content-sensitive `ShardFpSample` dataset fingerprinting.

## Result

Measured on code commit `0113506106968cbe7839a719b2f44009b0b496b3` against base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 16 pinned CPUs (`CPUs 0-15`, AMD EPYC 7B13, 0 GPUs). Each launch ran cold over the pinned `HuggingFaceFW/fineweb-edu` `sample-10BT` 100k-row sample with 1 discarded warm-up launch and 5 interleaved repeats per side.

- **Headline (`qwen3-4b-data-processing-cpu16`):** `1,929.8` to `140,252.5 rows/s` (`51.820 s` -> `0.713 s`), gain **`72.6788x`** (`+7,167.88%`).
  - Checks passed on every repeat: `inputs`, `batch_digests` (`22,199` packed rows, 100% bit-exact `content_sha256`), `cold_launches` (`1.000` warm-up ratio), and `whole_launch` (`51.11 s` saved in clock / `50.70 s` saved launch-to-exit; `68.9 s` -> `18.2 s`, warm-up `18.1 s`).
  - CPU seconds per pinned CPU and second, median base/head: `0.75/0.67` by process tree and cgroup.
- **Companion (`qwen3-4b-tokenization-cpu16`, same commit `01135061`):** `2,136,876.5` to `169,460,275.2 tok/s` (`48.668 s` -> `0.614 s`), gain **`79.3028x`** (`+7,830.28%`), `1.000` warm-up ratio, `48.05 s` saved in clock / `48.60 s` saved launch-to-exit, 100% bit-exact `batch_digests` across `103,997,880` tokens.
- **Cross-tokenizer verification:** `0/2,010` mismatches across all 7 Halo reference tokenizers (`Qwen3-4B`, `Gemma-4-26B`, `gpt-oss-20b`, `Inkling-2-Small`, `Mistral-Small-4-119B`, `Nemotron-3.5-Lightning`, `Muse-Spark-816B`) on both standalone tokenization and fused Parquet-to-Arrow IPC paths.
- **Post-hardening & `v03_cold_O1` Modal `compare.py --repeats 3` verification:** After hardening `_native_prep.c` (`pthread_create` partial-join checks, `malloc`/`realloc` NULL checks, `int32` overflow & `max_length==0` guards, `surrogateescape`) and backporting the cold-tuned `v03_cold_O1` 3-way `Short16` + 8-word MSHR prefetch + branchless `hash_short15` upgrade, verified inside Modal `16-CPU` `hopper-1.3.0`: `gcc -Wall -Wextra -Werror` OK, `22/22` `test_batch_text_packing.py` + `16/16` `test_import_layering.py` (`898` subtests) PASS, and official `compare.py --repeats 3` **`verdict.pass == True`** (`failed: []`, median `144,717.8 rows/s`, peak `147,710.5 rows/s`, `+21.3%` over prior v0.2 Modal `119.3k rows/s`).

## Dead ends rejected

- **Monolithic `-O3` single-TU compilation with `<emmintrin.h>`:** Spent `>1.5 s` inside the measured cold-launch clock on GCC optimization passes and intrinsic headers; splitting into 17 dialect-specialized micro-TUs compiled in parallel at `-O1`/`-O0` with headerless GCC vector SSE2 + `ld.gold` cut cold build below `0.15 s` overlapped with `AutoConfig`.
- **Persistent on-disk `.so` cache or import-time compilation:** Rejected strictly to honor Halo's `cold_launches` and `whole_launch` anti-cheat checks (`1.000` warm-up ratio).

## Platforms used

- **Modal (`16-CPU` containers):** Used across both teammates' Modal workspaces (`~$552` combined team Modal compute across `@Kasempiternal`'s `382` runs / `$352.30` and `@jusKnows`'s dedicated `~$200` Modal workspace) for stage-by-stage X-ray profiling, CPU test/convention suites, Round-1 5-repeat `compare.py` (`37.72x` DP / `31.75x` TOK), and post-hardening official 3-repeat `compare.py` verification (`verdict.pass == True`) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- **NVIDIA Brev (`GCP n2d-standard-16`, 16 vCPU AMD EPYC 7B13, 64 GiB RAM):** Used for the Round-2 official 5-repeat interleaved `compare.py` runs (`72.679x` DP / `79.303x` TOK) inside the same container image.
- **Lovable:** Built and hosted the public no-login interactive 6-track benchmark showcase, per-point VRAM/throughput telemetry explorer, and technical writeup at https://halo-silicon-wall.lovable.app.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Requires 0 GPUs and 16 pinned CPUs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Takes `3` minutes per manifest `run.minutes` from an empty scratch root (`18.2 s` median launch-to-exit once cached versus `68.9 s` base).

## What it builds on

Nothing beyond Halo `1.3.0` (`f08583f65e4bb927f0f3d61d6d16daaa01ef7824`) and packages/toolchains pre-installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`gcc`, `ld.gold`, `pyarrow==24.0.0`, `numpy==2.4.6`, `tokenizers==0.23.1`, `datasets==5.0.1`, `trl==1.14.2`).

## Limits & portability

`100%` hardware-portable across Linux x86_64 POSIX hosts with `gcc` (independent of GPU SKU) for raw-text (`mode=text`, non-VLM, `train_on_completions_only=False`) HuggingFace fast tokenizers using supported ByteLevel or SentencePiece-style BPE vocabularies fitting in `int32`. Unsupported tokenizers, chat/VLM datasets, `append_eos=False` packed corpora, `wrapped` packing, or `HALO_NATIVE_DATA_PREP=0` fall back automatically to Halo's standard pipeline.

## Acknowledgment

- Rules read and accepted by: @Kasempiternal, 2026-12-04
- Rules read and accepted by: @jusKnows, 2026-12-05
