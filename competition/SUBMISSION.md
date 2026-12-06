# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `qwen3-4b-data-processing-cpu16`
- Best-use tracks: `modal`
- Team lead: @Kasempiternal
- Branch of the public fork that holds the final code: `opt-hf`

## What changed and why

Profiled Halo's offline raw-text data-preparation path (`prepare_dataset_tool.py`, `preparation.py`, `tokenization.py`, `coordinated_map.py`) on 16 pinned CPUs and eliminated compounding I/O, Python GC, tokenization, packing, and serialization bottlenecks without adding any third-party dependencies:

1. **Validated parallel Parquet page reader with hybrid column offload** (`halo/data/preprocessed/parquet_reader.py`, `halo/data/preprocessed/prepare_dataset_tool.py`): maps column names to flattened Parquet leaf indices (`descr.path`), scans Compact Thrift page headers over `mmap` with strict PLAIN/RLE/Thrift bounds checks and `LZ4_RAW` codec handling, preserves `schema.metadata`, fails loud on corrupt streams, offloads small/non-string columns concurrently to C++ `pq.read_table`, and decompresses large string columns concurrently via GIL-free `pyarrow.Codec` into single-chunk `pa.StringArray`/`LargeStringArray` buffers while preserving the VLM image-column guard before column projection.
2. **Thread-safe cyclic GC pause during acyclic bulk allocations** (`parquet_reader.py`, `batch_text_packing.py`, `prepare_dataset_tool.py`): importing the training stack leaves hundreds of thousands of long-lived objects tracked by CPython's cyclic GC; a refcounted `gc_paused()` context avoids Gen-0/1/2 stop-the-world pauses while allocating transient `memoryview`, tokenizer, and bin-packing structures.
3. **Speculative pipeline overlap + equivalence-verified zero-copy `gigatoken` encoding** (`halo/data/preprocessed/batch_text_packing.py`, `prepare_dataset_tool.py`, `preparation.py`): overlaps `AutoTokenizer.from_pretrained` (reusing the loaded `hf_config` and `local_files_only`) with `gigatoken` loading, Parquet reading, and zero-copy Arrow-to-Awkward-to-`gigatoken` encoding. Stores Rust tokenizer handles in `WeakKeyDictionary` caches so tokenizers remain picklable, validates equivalence against the HF Rust backend across `vocab_size`, `all_special_tokens`, adjacent unspaced special tokens, added vocabulary, and multi-script probes before consuming pre-encoded buffers, enforces fail-loud `resolve_tokenizer_backend` for explicit `tokenizer_backend="gigatoken"`, and falls back to thread-safe `ThreadPoolExecutor` over HF Rust `encode_batch_fast` otherwise.
4. **Fused exact bitmask BFD packing with single-pass C `bytes.join`** (`halo/data/preprocessed/batch_text_packing.py`, `halo/data/preprocessed/preparation.py`): eliminates throwaway `attention_mask` allocation, redundant filter maps, and intermediate Arrow disk round-trips. Runs exact Python integer-bitmask Best-Fit-Decreasing with fixed list queues and materializes packed `int32` buffers through a single `b"".join` over zero-copy byte `memoryview` slices (avoiding per-row NumPy slice views), with `int32` offset overflow guards and worker-sized vectorized `np.insert` EOS insertion on the standalone tokenization path.

## Result

Measured cleanly from committed `HEAD` (`411b2bf9`, `modified: false`, `kit_modified: false`) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 16 pinned CPUs (`CPUs 0-15`, cold run of the pinned `HuggingFaceFW/fineweb-edu` `sample-10BT` sample per launch, 1 discarded warm-up + 5 interleaved repeats per side vs `base f08583f65e4bb927f0f3d61d6d16daaa01ef7824`):

- **`qwen3-4b-data-processing-cpu16`:** **`2,498.1 → 33,222.6 rows/s`** (**`13.2993×` / `+1229.93%`**)
  - All checks passed on every repeat: `inputs`, `batch_digests`, `cold_launches` (warm-up/median ratio `1.06`), `whole_launch` (`37.0 s` saved in clock / `35.2 s` saved launch-to-exit: `63.9 s → 28.7 s`, warm-up `35.0 s`).
  - Median CPU seconds per pinned CPU and second: `0.73 → 0.17` by process tree.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Requires `0` GPUs (`16` pinned CPUs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; `run.minutes: 3` from an empty scratch root and cache; `28.7 s` median launch-to-exit vs `63.9 s` base once cached).

## What it builds on

Nothing beyond packages already installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`pyarrow`, `numpy`, `awkward`, `gigatoken`, `tokenizers`, `datasets`, `trl`).

## Limits

Applies to raw-text (`mode=text`, non-VLM, `train_on_completions_only=False`) HuggingFace fast tokenizers whose vocabulary fits in `int32` and that pass the runtime equivalence probe for `gigatoken` (falling back automatically to multi-threaded HF Rust `encode_batch_fast` when `gigatoken` diverges or is absent, and to standard Halo maps for chat/VLM/`append_eos=False` packed corpora or `wrapped` packing).

## Acknowledgment

- Rules read and accepted by: @Kasempiternal, 2026-12-04
- Rules read and accepted by: @jusKnows, 2026-12-05
