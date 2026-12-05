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

Audited Halo's offline raw-text preparation path (`prepare_dataset_tool.py`, `preparation.py`, `tokenization.py`, `loading.py`) and removed four compounding CPU bottlenecks without adding dependencies:

1. **Direct column-projected Parquet loading + 3-thread overlapped init** (`halo/data/sources/loading.py`, `halo/data/preprocessed/prepare_dataset_tool.py`): reads local Parquet files directly via `pyarrow.parquet.read_table` (projecting only `text_field` for raw-text bakes) instead of copying through `datasets.load_dataset` cache files, overlapped concurrently with `AutoTokenizer.from_pretrained` and `gigatoken.Tokenizer.from_json`.
2. **Zero-copy Arrow ↔ Awkward ↔ equivalence-verified `gigatoken` batch encoder** (`halo/data/preprocessed/batch_text_packing.py`): filters empty/null rows in PyArrow C++ (respecting `dataset._indices`), exposes raw UTF-8 string buffers zero-copy to `gigatoken.encode_batch(..., parallel=True)` after verifying bit-identical output against the HF Rust backend on a multi-script/special-token probe (with automatic fallback to forked HF `encode_batch_fast`).
3. **Fused single-pass in-memory BFD sequence packing** (`halo/data/preprocessed/batch_text_packing.py`, `halo/data/preprocessed/preparation.py`): eliminates the throwaway ~800 MB `attention_mask`, the redundant 16-worker filter pass, and 3 intermediate Arrow disk round-trips by running bit-exact TRL `_pack_bfd` (`bfd` / `bfd_split`) directly over flat `int32` NumPy token arrays in single-threaded CPython (avoiding 16-thread GIL contention).
4. **Vectorized C-level EOS insertion** (`halo/data/preprocessed/tokenization.py`, `batch_text_packing.py`): replaces 100k Python row loops with `np.insert` and zero-copy `int8` `attention_mask` Arrow views.

## Result

Measured with `compare.py run qwen3-4b-data-processing-cpu16 --base f08583f65e4bb927f0f3d61d6d16daaa01ef7824 --repeats 3` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 16 pinned CPUs (`CPUs 0-15`, cold run of 100,000 FineWeb-Edu rows per launch, 1 discarded warm-up + 3 interleaved repeats per side, seed `42`):

- **Headline:** **`2,677.6 → 22,763.5 rows/s`** (**`8.5015×` / `+750.15%`**)
- **Measured points:**
  - `whole sample`: baseline `2,677.6 rows/s`, head `22,763.5 rows/s` (`inputs ok`, `batch_digests ok`, `cold_launches ok` `0.95`, `whole_launch ok` `33.0 s` clock / `31.2 s` launch saved)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Requires `0` GPUs (`16` pinned CPUs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`) and takes `< 1` minute per launch (`~30.8 s` median launch-to-exit vs `62.0 s` base).

## What it builds on

Nothing beyond packages already installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`pyarrow`, `numpy`, `awkward`, `gigatoken`, `tokenizers`, `datasets`, `trl`).

## Limits

Applies to raw-text (`mode=text`, non-VLM, `train_on_completions_only=False`) HuggingFace fast tokenizers whose vocabulary fits in `int32` and that pass the runtime equivalence probe for `gigatoken` (falling back automatically to forked HF Rust `encode_batch_fast` if `gigatoken` diverges or is absent, and to standard Halo maps for chat/VLM/`append_eos=False` packed corpora or `wrapped` packing).

## Acknowledgment

- Rules read and accepted by: @Kasempiternal, 2026-12-04
- Rules read and accepted by: @jusKnows, 2026-12-05
