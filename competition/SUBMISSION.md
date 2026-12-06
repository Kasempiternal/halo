# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `data-processing` (also verified on `tokenization`)
- Reference row (optimization tracks): `qwen3-4b-data-processing-cpu16` (also verified `qwen3-4b-tokenization-cpu16`)
- Best-use tracks: `modal`
- Team lead: @Kasempiternal
- Branch of the public fork that holds the final code: `opt-hf`

## What changed and why

Profiled Halo's offline raw-text preparation and tokenization path (`prepare_dataset_tool.py`, `preparation.py`, `tokenization.py`, `coordinated_map.py`) on 16 pinned CPUs and eliminated five compounding CPU bottlenecks without adding any third-party dependencies:

1. **Multi-threaded Parquet page decompression + single-chunk decode** (`halo/data/preprocessed/parquet_reader.py`, `halo/data/preprocessed/prepare_dataset_tool.py`): scans Parquet Compact Thrift `PageHeader` offsets over `mmap`, decompresses all pages concurrently across 16 threads via GIL-releasing `pyarrow.Codec` (`snappy`/`zstd`/etc.), and decodes `PLAIN` and `RLE_DICTIONARY` string pages via single-copy `memoryview` directly into a single-chunk `pa.StringArray`/`LargeStringArray` (eliminating both single-threaded decompression and `combine_chunks()` copies), while preserving the VLM image-column guard before column projection and overlapping Parquet I/O with tokenizer and `gigatoken` loading.
2. **Zero-copy Arrow ↔ Awkward ↔ equivalence-verified `gigatoken` batch encoder** (`halo/data/preprocessed/batch_text_packing.py`): uses O(1) PyArrow `null_count` + `min(binary_length)` fast-path validation, guards >2 GiB string offsets via `pa.large_string()`, and feeds raw UTF-8 buffers zero-copy to `gigatoken.encode_batch(..., parallel=True)` after verifying exact equivalence against the HF Rust backend across `vocab_size`, all `all_special_tokens`, added vocabulary, and multi-script inputs (falling back automatically to thread-safe `ThreadPoolExecutor` over GIL-releasing HF Rust `encode_batch_fast`).
3. **Single-pass exact integer-bitmask BFD sequence packing** (`halo/data/preprocessed/batch_text_packing.py`, `halo/data/preprocessed/preparation.py`): eliminates the throwaway ~800 MB `attention_mask`, redundant filter map, and 3 intermediate Arrow disk round-trips by running exact bitmask Best-Fit-Decreasing (`avail_mask >> length`, 3.4× faster than a 12-level segment tree and 100% bit-exact with TRL `_pack_bfd`) directly over flat `int32` NumPy arrays.
4. **Vectorized C-level EOS insertion & shared zero-copy `attention_mask`** (`halo/data/preprocessed/tokenization.py`, `batch_text_packing.py`): replaces 100k Python row loops with `np.insert` and builds `attention_mask` as a zero-copy view over a single shared `int8` ones buffer.

## Result

Measured cleanly from committed `HEAD` (`a4858a99`, `modified: false`) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 16 pinned CPUs (`CPUs 0-15`, cold run of 100,000 FineWeb-Edu rows per launch, 1 discarded warm-up + 3 interleaved repeats per side vs `base f08583f65e4bb927f0f3d61d6d16daaa01ef7824`):

- **Primary (`qwen3-4b-data-processing-cpu16`):** **`2,373.2 → 24,863.3 rows/s`** (**`10.4769×` / `+947.69%`**)
  - All checks passed on every repeat: `inputs ok`, `batch_digests ok`, `cold_launches ok`, `whole_launch ok` (`38.1 s` clock saved / `36.2 s` launch-to-exit saved: `73.6 s → 37.4 s`)
- **Co-verified on the same commit (`qwen3-4b-tokenization-cpu16`):** **`2,830,644.9 → 30,329,871.3 text-tokens/s`** (**`10.7148×` / `+971.48%`**)
  - All checks passed on every repeat: `inputs ok`, `batch_digests ok`, `cold_launches ok`, `whole_launch ok` (`33.3 s` clock saved / `32.9 s` launch-to-exit saved: `62.8 s → 29.9 s`)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

(And for tokenization: `python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16`.)
Requires `0` GPUs (`16` pinned CPUs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`) and takes `< 1` minute per launch (`37.4 s` median launch-to-exit vs `73.6 s` base).

## What it builds on

Nothing beyond packages already installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`pyarrow`, `numpy`, `awkward`, `gigatoken`, `tokenizers`, `datasets`, `trl`).

## Limits

Applies to raw-text (`mode=text`, non-VLM, `train_on_completions_only=False`) HuggingFace fast tokenizers whose vocabulary fits in `int32` and that pass the runtime equivalence probe for `gigatoken` (falling back automatically to multi-threaded HF Rust `encode_batch_fast` if `gigatoken` diverges or is absent, and to standard Halo maps for chat/VLM/`append_eos=False` packed corpora or `wrapped` packing).

## Acknowledgment

- Rules read and accepted by: @Kasempiternal, 2026-12-04
- Rules read and accepted by: @jusKnows, 2026-12-05
