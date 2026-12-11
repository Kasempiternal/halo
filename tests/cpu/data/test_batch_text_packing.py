#!/usr/bin/env python
"""CPU contract tests for batched Rust/gigatoken tokenization, bitset BFD packing, and parallel Parquet reading."""

import ctypes
import json
import pickle
import random
import struct
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from trl.data_utils import _pack_bfd

import halo.data.preprocessed.preparation as prep_mod
from halo.data.preprocessed.batch_text_packing import (
    _pack_bfd_flat_batch,
    _pack_bfd_sequences,
    cache_prebuilt_gigatoken,
    fast_tokenize_and_pack_text_dataset,
    fast_tokenize_text_dataset,
)
from halo.data.preprocessed.metadata import (
    PreprocessedDatasetMetadata,
    PreprocessingConfig,
    load_preprocessed_metadata,
)
from halo.data.preprocessed.native_prep import (
    _compile_native_lib,
    _get_packed_arrow_ipc_template,
    get_native_lib,
    load_native_bpe_model,
    native_bfd_pack_flat,
    native_fused_parquet_tokenize_pack_and_write_arrow,
    native_tokenize_arrow_column,
    peek_native_bpe_dialect,
    try_load_fast_native_tokenizer,
    write_packed_arrow_dataset_fast,
)
from halo.data.preprocessed.parquet_reader import (
    _decode_plain_slices,
    _decode_rle_bitpacked,
    _skip_thrift,
    parse_native_parquet_pages,
    read_parquet_table,
)
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, run_dataset_preparation
from halo.data.preprocessed.tokenization import tokenize_dataset


@pytest.mark.parametrize("strategy,overflow", [("bfd", "truncate"), ("bfd_split", "split")])
def test_in_memory_bfd_packers_match_trl_bit_for_bit(strategy, overflow):
    seqs = [
        [10, 11, 12, 99],
        [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 99],
        [30, 31, 99],
        [40, 41, 42, 43, 99],
        [50, 51, 52, 53, 54, 55, 99],
        [60, 99],
    ]
    seq_length = 6
    trl_in = pa.Table.from_arrays([pa.array(seqs, type=pa.list_(pa.int64()))], names=["input_ids"])
    trl_out = _pack_bfd(trl_in, seq_length, on_seq_length_overflow=overflow)

    schema = pa.schema([("input_ids", pa.list_(pa.int32())), ("seq_lengths", pa.list_(pa.int32()))])
    list_batch = _pack_bfd_sequences(seqs, seq_length, strategy, schema)
    assert list_batch.column("input_ids").to_pylist() == trl_out.column("input_ids").to_pylist()
    assert list_batch.column("seq_lengths").to_pylist() == trl_out.column("seq_lengths").to_pylist()

    raw_seqs = [s[:-1] for s in seqs]
    offsets = np.cumsum([0] + [len(s) for s in raw_seqs], dtype=np.int64)
    values = np.array([tok for s in raw_seqs for tok in s], dtype=np.int32)
    flat_batch = _pack_bfd_flat_batch(
        offsets,
        values,
        0,
        len(raw_seqs),
        eos_id=99,
        seq_length=seq_length,
        strategy=strategy,
        schema=schema,
    )
    assert flat_batch.column("input_ids").to_pylist() == trl_out.column("input_ids").to_pylist()
    assert flat_batch.column("seq_lengths").to_pylist() == trl_out.column("seq_lengths").to_pylist()


@pytest.mark.parametrize("strategy,overflow", [("bfd", "truncate"), ("bfd_split", "split")])
def test_bitset_bfd_matches_trl_on_randomized_ties(strategy, overflow):
    rng = random.Random(12345)
    seq_length = 64
    seqs = [
        [rng.randint(1, 500) for _ in range(rng.choice([1, 2, 7, 16, 31, 32, 33, 63, 64, 95]))] + [0]
        for _ in range(200)
    ]
    trl_in = pa.Table.from_arrays([pa.array(seqs, type=pa.list_(pa.int64()))], names=["input_ids"])
    trl_out = _pack_bfd(trl_in, seq_length, on_seq_length_overflow=overflow)

    schema = pa.schema([("input_ids", pa.list_(pa.int32())), ("seq_lengths", pa.list_(pa.int32()))])
    raw_seqs = [s[:-1] for s in seqs]
    offsets = np.cumsum([0] + [len(s) for s in raw_seqs], dtype=np.int64)
    values = np.array([tok for s in raw_seqs for tok in s], dtype=np.int32)
    flat_batch = _pack_bfd_flat_batch(
        offsets,
        values,
        0,
        len(raw_seqs),
        eos_id=0,
        seq_length=seq_length,
        strategy=strategy,
        schema=schema,
    )
    assert flat_batch.column("input_ids").to_pylist() == trl_out.column("input_ids").to_pylist()
    assert flat_batch.column("seq_lengths").to_pylist() == trl_out.column("seq_lengths").to_pylist()


def test_fast_text_tokenize_and_pack_matches_reference_on_byte_level_bpe():
    vocab = {"<eos>": 0, "a": 1, "b": 2, "c": 3, " ": 4, "d": 5}
    raw = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>", pad_token="<eos>")

    ds = Dataset.from_dict({"text": ["a b c", "", None, "a b c d a b", "b"]})
    cfg = PreprocessingConfig(
        model_name_or_path="synthetic",
        mode="text",
        text_field="text",
        max_length=4,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        tokenizer_backend="hf",
    )

    tok_fast = fast_tokenize_text_dataset(ds, tok, cfg, "train", num_proc=4)
    assert tok_fast["input_ids"] == [[1, 2, 3, 0], [1, 2, 3, 5, 1, 2, 0], [2, 0]]
    assert tok_fast["attention_mask"] == [[1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1], [1, 1]]

    packed_fast = fast_tokenize_and_pack_text_dataset(ds, tok, cfg, "train", num_proc=4)
    assert packed_fast is not None
    trl_in = pa.Table.from_arrays([pa.array(tok_fast["input_ids"], type=pa.list_(pa.int64()))], names=["input_ids"])
    trl_out = _pack_bfd(trl_in, 4, on_seq_length_overflow="truncate")
    assert packed_fast["input_ids"] == trl_out.column("input_ids").to_pylist()
    assert packed_fast["seq_lengths"] == trl_out.column("seq_lengths").to_pylist()

    cfg_unpacked = PreprocessingConfig(
        model_name_or_path="synthetic",
        mode="text",
        text_field="text",
        max_length=4,
        append_eos=True,
        pack_sequences=False,
        tokenizer_backend="hf",
    )
    unpacked = tokenize_dataset(ds, tok, cfg_unpacked, "train")
    assert unpacked["input_ids"] == [[1, 2, 3, 0], [1, 2, 3, 0], [2, 0]]

    subset = ds.select([0, 4])
    sub_tok = tokenize_dataset(subset, tok, cfg_unpacked, "train")
    assert sub_tok["input_ids"] == [[1, 2, 3, 0], [2, 0]]


def test_parallel_parquet_reader_matches_pyarrow_on_multi_page_snappy(tmp_path):
    # >1 MB compressed payload across multiple data pages (dictionary + PLAIN fallback) with Snappy.
    texts = [f"doc-{i:05d} " + ("alpha beta gamma delta " * 30) + f"end-{i}" for i in range(4000)]
    ids = [f"id-{i}" for i in range(4000)]
    table = pa.table({"id": ids, "text": texts})
    pq_path = tmp_path / "sample.parquet"
    pq.write_table(table, pq_path, compression="snappy", data_page_size=64 * 1024)

    expected_all = pq.read_table(pq_path)
    got_all = read_parquet_table(str(pq_path), num_proc=4)
    assert got_all.equals(expected_all)

    expected_txt = pq.read_table(pq_path, columns=["text"])
    got_txt = read_parquet_table(str(pq_path), columns=["text"], num_proc=4)
    assert got_txt.equals(expected_txt)

    # Null values trigger clean fallback to pq.read_table without losing rows.
    null_path = tmp_path / "with_nulls.parquet"
    pq.write_table(pa.table({"text": ["hello", None, "world"]}), null_path, compression="snappy")
    assert read_parquet_table(str(null_path), num_proc=4).equals(pq.read_table(null_path))


def test_text_parquet_projection_never_hides_unconsumed_image_columns(tmp_path):
    vocab = {"<eos>": 0, "hello": 1}
    raw = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>", pad_token="<eos>")
    model_dir = tmp_path / "tok"
    tok.save_pretrained(model_dir)

    pq_path = tmp_path / "mixed.parquet"
    pq.write_table(pa.table({"text": ["hello"], "images": [b"pngbytes"]}), pq_path)

    args = PrepareDatasetArguments(input=str(pq_path), output=str(tmp_path / "out"))
    cfg = PreprocessingConfig(
        model_name_or_path=str(model_dir),
        mode="text",
        text_field="text",
        max_length=16,
        pack_sequences=False,
        num_proc=1,
    )
    with pytest.raises(ValueError, match="image column"):
        run_dataset_preparation(args, cfg)


def test_parallel_parquet_reader_handles_nested_prefix_metadata_and_mixed_columns(tmp_path):
    # Preceding struct shifts Parquet flattened leaf indices relative to Arrow top-level field indices.
    n = 4000
    meta = {b"custom_key": b"custom_val"}
    struct_col = pa.array([{"a": i, "b": f"nested-{i}"} for i in range(n)])
    score_col = pa.array([float(i) for i in range(n)], type=pa.float32())
    text_col = pa.array([f"row-{i:05d} " + ("lorem ipsum dolor sit amet " * 25) for i in range(n)])
    schema = pa.schema(
        [("meta", struct_col.type), ("score", pa.float32()), ("text", pa.string())],
        metadata=meta,
    )
    table = pa.Table.from_arrays([struct_col, score_col, text_col], schema=schema)
    pq_path = tmp_path / "nested.parquet"
    pq.write_table(table, pq_path, compression="snappy", data_page_size=64 * 1024)

    got_text = read_parquet_table(str(pq_path), columns=["text"], num_proc=4)
    exp_text = pq.read_table(pq_path, columns=["text"])
    assert got_text.equals(exp_text, check_metadata=True)

    got_all = read_parquet_table(str(pq_path), num_proc=4)
    exp_all = pq.read_table(pq_path)
    assert got_all.equals(exp_all, check_metadata=True)

    # LZ4_RAW codec mapping matches PyArrow bit-for-bit.
    lz4_path = tmp_path / "lz4_raw.parquet"
    pq.write_table(pa.table({"text": text_col}), lz4_path, compression="lz4", data_page_size=64 * 1024)
    assert read_parquet_table(str(lz4_path), num_proc=4).equals(pq.read_table(lz4_path), check_metadata=True)


def test_parquet_reader_rejects_truncated_plain_and_zero_length_rle_and_skips_list_bools():
    # Truncated PLAIN payload fails loud instead of emitting out-of-bounds Arrow offsets.
    bad_plain = struct.pack("<I", 10) + b"abc"
    with pytest.raises(ValueError, match="Truncated"):
        _decode_plain_slices(bad_plain, 0, 1)
    trailing_plain = struct.pack("<I", 3) + b"abc" + b"x"
    with pytest.raises(ValueError, match="trailing"):
        _decode_plain_slices(trailing_plain, 0, 1)

    # Zero-length RLE (0) and bitpacked (1) headers fail loud instead of infinite-looping.
    for hdr in (b"\x00", b"\x01"):
        with pytest.raises(ValueError, match="zero-length"):
            _decode_rle_bitpacked(memoryview(hdr), 0, 1, 1)
    with pytest.raises(ValueError, match="bit_width"):
        _decode_rle_bitpacked(memoryview(b"\x02\x00"), 0, 33, 1)

    # Compact Thrift LIST<BOOL> with 3 elements consumes 1 header byte + 3 element bytes (not 0).
    list_bool = memoryview(bytes([(3 << 4) | 1, 1, 0, 1]))
    assert _skip_thrift(list_bool, 0, 9) == 4
    # Struct field BOOL consumes 0 payload bytes (encoded in field header nibble).
    assert _skip_thrift(memoryview(b""), 0, 1) == 0


def test_gigatoken_weak_cache_keeps_tokenizer_picklable():
    class _Unpicklable:
        def __reduce__(self):
            raise TypeError("cannot pickle rust backend")

    vocab = {"<eos>": 0, "hello": 1}
    raw = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>", pad_token="<eos>")
    cache_prebuilt_gigatoken(tok, _Unpicklable())
    # Must pickle cleanly when falling back to multiprocessing coordinated_map.
    restored = pickle.loads(pickle.dumps(tok))
    assert restored.eos_token_id == 0


def test_explicit_gigatoken_backend_enforces_fail_loud_in_fused_pack(monkeypatch):
    def _fail(_tok, _backend):
        raise ValueError("forced gigatoken divergence")

    monkeypatch.setattr(prep_mod, "resolve_tokenizer_backend", _fail)
    vocab = {"<eos>": 0, "a": 1}
    raw = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>", pad_token="<eos>")
    ds = Dataset.from_dict({"text": ["a"]})
    cfg = PreprocessingConfig(
        model_name_or_path="synthetic",
        mode="text",
        text_field="text",
        max_length=8,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        tokenizer_backend="gigatoken",
        num_proc=1,
    )
    with pytest.raises(ValueError, match="forced gigatoken divergence"):
        preprocess_dataset(ds, tok, cfg)


def _build_synthetic_qwen3_bytelevel_dir(model_dir):
    """Create a real local ByteLevel BPE tokenizer matching Qwen3's regex + NFC + non-self-consistent tiebreak."""
    byte_chars = {}
    n = 0
    for b in range(256):
        if (33 <= b <= 126) or (161 <= b <= 172) or (174 <= b <= 255):
            byte_chars[b] = chr(b)
        else:
            byte_chars[b] = chr(256 + n)
            n += 1
    vocab = {byte_chars[b]: b for b in range(256)}
    # Add multi-byte merges including non-self-consistent "abab" (rank(ab,a) < rank(a,b) -> ["aba","b"]).
    extra_tokens = ["ab", "aba", "abab", "th", "the", "\u0120th", "\u0120the", "caf", "caf\u00c3\u00a9", "aa", "aaaa"]
    for tok_s in extra_tokens:
        if tok_s not in vocab:
            vocab[tok_s] = len(vocab)
    merges = [
        ("ab", "a"),
        ("a", "b"),
        ("t", "h"),
        ("th", "e"),
        ("\u0120", "t"),
        ("\u0120t", "h"),
        ("\u0120th", "e"),
        ("a", "a"),
        ("aa", "aa"),
    ]
    # Note: "\u0120t" isn't in vocab above; add intermediate tokens explicitly so every merge resolves.
    for inter in ("\u0120t", "ca", "caf", "c", "f"):
        if inter not in vocab:
            vocab[inter] = len(vocab)

    qwen3_regex = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
        r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    raw = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=False))
    raw.normalizer = normalizers.NFC()
    raw.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(qwen3_regex), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )
    raw.decoder = decoders.ByteLevel()
    raw.add_special_tokens(
        [
            AddedToken("<|im|>", special=True, lstrip=False, rstrip=False, single_word=False, normalized=False),
            AddedToken("<|im_end|>", special=True, lstrip=False, rstrip=False, single_word=False, normalized=False),
        ]
    )
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<|im_end|>", pad_token="<|im_end|>")
    tok.save_pretrained(model_dir)
    # Write minimal config.json so AutoConfig.from_pretrained succeeds for pack_sequences=True.
    with open(model_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump({"model_type": "qwen3", "vocab_size": len(tok)}, handle)
    return tok


@pytest.mark.parametrize("strategy,overflow", [("bfd", "truncate"), ("bfd_split", "split")])
def test_native_c99_bfd_packer_matches_trl_both_strategies(strategy, overflow):
    if get_native_lib() is None:
        pytest.skip("native C99 data-prep library unavailable on this platform")
    rng = random.Random(2026)
    seq_length = 64
    seqs = [
        [rng.randint(1, 500) for _ in range(rng.choice([1, 3, 15, 31, 32, 63, 64, 99]))] + [7]
        for _ in range(250)
    ]
    raw_seqs = [s[:-1] for s in seqs]
    offsets = np.cumsum([0] + [len(s) for s in raw_seqs], dtype=np.int64)
    values = np.array([tok for s in raw_seqs for tok in s], dtype=np.int32)

    # Pack across multiple 60-row batches and 4 threads, comparing batch-by-batch against TRL _pack_bfd.
    batches = native_bfd_pack_flat(
        offsets,
        values,
        eos_id=7,
        seq_length=seq_length,
        strategy=strategy,
        pack_batch_rows=60,
        num_threads=4,
    )
    assert batches is not None
    got = pa.Table.from_batches(batches)
    exp_ids, exp_lens = [], []
    for start in range(0, len(seqs), 60):
        trl_in = pa.Table.from_arrays([pa.array(seqs[start : start + 60], type=pa.list_(pa.int64()))], names=["input_ids"])
        trl_out = _pack_bfd(trl_in, seq_length, on_seq_length_overflow=overflow)
        exp_ids.extend(trl_out.column("input_ids").to_pylist())
        exp_lens.extend(trl_out.column("seq_lengths").to_pylist())
    assert got.column("input_ids").to_pylist() == exp_ids
    assert got.column("seq_lengths").to_pylist() == exp_lens


def test_native_c99_bpe_nfc_long_tiebreak_and_fused_parquet_parity(tmp_path, monkeypatch):
    if get_native_lib() is None:
        pytest.skip("native C99 data-prep library unavailable on this platform")
    model_dir = tmp_path / "qwen3_synth"
    hf_tok = _build_synthetic_qwen3_bytelevel_dir(model_dir)

    native_model = load_native_bpe_model(str(model_dir), num_threads=2)
    assert native_model is not None
    assert native_model.vocab_size == len(hf_tok)

    # Edge cases: non-self-consistent "abab", decomposed NFC "cafe\u0301", long >64B pretoken, overlapping specials.
    samples = [
        "the abab test It's DON'T we've I'll 12345",
        "cafe\u0301 and na\u0069\u0308ve with combining mark e\u0301",
        "a" * 100 + " " + "b" * 80,
        "<|im|>hello<|im_end|>world<|im_end|><|im|>",
        "   \r\n\n  trailing   spaces   ",
    ]
    for text in samples:
        exp = hf_tok(text, add_special_tokens=False)["input_ids"]
        assert native_model.encode_single(text) == exp

    # Verify FastNativeTextTokenizer lazy hydration and pickling.
    cfg = PreprocessingConfig(
        model_name_or_path=str(model_dir),
        mode="text",
        text_field="text",
        max_length=32,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )
    fast_tok = try_load_fast_native_tokenizer(cfg, num_threads=2)
    assert fast_tok is not None
    assert len(fast_tok) == len(hf_tok)
    assert fast_tok.eos_token_id == hf_tok.eos_token_id
    restored = pickle.loads(pickle.dumps(fast_tok))
    assert restored.eos_token_id == hf_tok.eos_token_id
    assert fast_tok.backend_tokenizer.to_str() == hf_tok.backend_tokenizer.to_str()

    # Build a multi-page Snappy Parquet with empty rows, decomposed NFC rows, long rows, and specials.
    corpus = (samples + [""]) * 80
    pq_path = tmp_path / "corpus.parquet"
    pq.write_table(pa.table({"text": corpus}), pq_path, compression="snappy", data_page_size=4096)

    out_native = tmp_path / "out_native"
    out_ref = tmp_path / "out_ref"

    monkeypatch.setenv("HALO_NATIVE_DATA_PREP", "1")
    run_dataset_preparation(PrepareDatasetArguments(input=str(pq_path), output=str(out_native)), cfg)

    monkeypatch.setenv("HALO_NATIVE_DATA_PREP", "0")
    run_dataset_preparation(PrepareDatasetArguments(input=str(pq_path), output=str(out_ref)), cfg)

    ds_native = load_from_disk(str(out_native))["train"]
    ds_ref = load_from_disk(str(out_ref))["train"]
    assert ds_native["input_ids"] == ds_ref["input_ids"]
    assert ds_native["seq_lengths"] == ds_ref["seq_lengths"]

    meta_native = load_preprocessed_metadata(str(out_native))
    meta_ref = load_preprocessed_metadata(str(out_ref))
    assert meta_native.total_train_examples == meta_ref.total_train_examples
    assert meta_native.tokenizer_vocab_size == meta_ref.tokenizer_vocab_size
    assert meta_native.packed is True

    # Also verify unpacked tokenize_dataset parity (including NFC patching!).
    raw_ds = Dataset.from_dict({"text": corpus})
    cfg_tok = PreprocessingConfig(
        model_name_or_path=str(model_dir),
        mode="text",
        text_field="text",
        max_length=32,
        append_eos=True,
        pack_sequences=False,
        num_proc=2,
    )
    monkeypatch.setenv("HALO_NATIVE_DATA_PREP", "1")
    tok_native = tokenize_dataset(raw_ds, try_load_fast_native_tokenizer(cfg_tok, num_threads=2), cfg_tok, "train")
    monkeypatch.setenv("HALO_NATIVE_DATA_PREP", "0")
    tok_ref = tokenize_dataset(raw_ds, hf_tok, cfg_tok, "train")
    assert tok_native["input_ids"] == tok_ref["input_ids"]
    assert tok_native["attention_mask"] == tok_ref["attention_mask"]


def _build_synthetic_gemma4_dir(model_dir, *, add_invalid_barrier_merge: bool = False):
    """Create a local Gemma-4 style raw-UTF-8 BPE tokenizer (Replace ' '->'▁' + Split + <0xXX> byte fallback)."""
    vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "\u2581": 4}
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = len(vocab)
    # Include printable ASCII except space (0x20) and omit control bytes so <0x00>/<0x0D> test byte fallback.
    for cp in range(33, 127):
        vocab[chr(cp)] = len(vocab)
    vocab["\n"] = len(vocab)
    vocab["\u00e9"] = len(vocab)  # 'é' in vocab; emoji '🚀' omitted to exercise multi-byte <0xXX> fallback
    for tok_s in (
        "\u2581\u2581",
        "\u2581\u2581\u2581",
        "\u2581t",
        "\u2581th",
        "\u2581the",
        "</",
        "\u2581</",
        ">\u2581</",
        "he",
        "hel",
        "hell",
        "hello",
    ):
        vocab[tok_s] = len(vocab)
    merges = [
        ("\u2581", "\u2581"),
        ("\u2581\u2581", "\u2581"),
        ("\u2581", "t"),
        ("\u2581t", "h"),
        ("\u2581th", "e"),
        ("<", "/"),
        ("\u2581", "</"),
        (">", "\u2581</"),
        ("h", "e"),
        ("he", "l"),
        ("hel", "l"),
        ("hell", "o"),
    ]
    if add_invalid_barrier_merge:
        vocab["\u2581\u2581t"] = len(vocab)
        merges.append(("\u2581\u2581", "t"))

    raw = Tokenizer(models.BPE(vocab=vocab, merges=merges, byte_fallback=True, fuse_unk=True, unk_token="<unk>"))
    raw.normalizer = normalizers.Replace(" ", "\u2581")
    raw.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous", invert=False)
    raw.add_special_tokens(
        [
            AddedToken("<pad>", special=True, lstrip=False, rstrip=False, single_word=False, normalized=False),
            AddedToken("<eos>", special=True, lstrip=False, rstrip=False, single_word=False, normalized=False),
            AddedToken("<|tool>", special=True, lstrip=False, rstrip=False, single_word=False, normalized=False),
        ]
    )
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>", pad_token="<pad>")
    tok.save_pretrained(model_dir)
    with open(model_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump({"model_type": "gemma4", "vocab_size": len(tok)}, handle)
    return tok


def test_native_c99_gemma4_space_metaspace_byte_fallback_parity(tmp_path, monkeypatch):
    if get_native_lib() is None:
        pytest.skip("native C99 data-prep library unavailable on this platform")
    model_dir = tmp_path / "gemma4_synth"
    hf_tok = _build_synthetic_gemma4_dir(model_dir)

    native_model = load_native_bpe_model(str(model_dir), num_threads=2)
    assert native_model is not None
    assert native_model.vocab_size == len(hf_tok)

    samples = [
        "hello the world  two   three spaces",
        "a> </b> and a>  </b> and a>\n</b>",
        "caf\u00e9 \U0001f680 \x00\r\n literal \u2581a and \u2581 a",
        "<|tool>hello the<eos> world",
        "h" * 80 + " " + "hello" * 20,
    ]
    for text in samples:
        exp = hf_tok(text, add_special_tokens=False)["input_ids"]
        assert native_model.encode_single(text) == exp

    # Invalid multi-space+word merge must trip dynamic barrier verification and cleanly return None.
    bad_dir = tmp_path / "gemma4_bad"
    _build_synthetic_gemma4_dir(bad_dir, add_invalid_barrier_merge=True)
    assert load_native_bpe_model(str(bad_dir), num_threads=2) is None

    corpus = (samples + [""]) * 40
    pq_path = tmp_path / "gemma4.parquet"
    pq.write_table(pa.table({"text": corpus}), pq_path, compression="snappy", data_page_size=4096)
    cfg = PreprocessingConfig(
        model_name_or_path=str(model_dir),
        mode="text",
        text_field="text",
        max_length=32,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )
    out_native = tmp_path / "out_g4_native"
    out_ref = tmp_path / "out_g4_ref"
    monkeypatch.setenv("HALO_NATIVE_DATA_PREP", "1")
    run_dataset_preparation(PrepareDatasetArguments(input=str(pq_path), output=str(out_native)), cfg)
    monkeypatch.setenv("HALO_NATIVE_DATA_PREP", "0")
    run_dataset_preparation(PrepareDatasetArguments(input=str(pq_path), output=str(out_ref)), cfg)

    ds_native = load_from_disk(str(out_native))["train"]
    ds_ref = load_from_disk(str(out_ref))["train"]
    assert ds_native["input_ids"] == ds_ref["input_ids"]
    assert ds_native["seq_lengths"] == ds_ref["seq_lengths"]


def test_native_prep_import_does_not_compile_eagerly():
    probe = (
        "import halo.data.preprocessed.native_prep as np_mod; "
        "assert not np_mod._native_lib_attempted and np_mod._native_lib is None "
        "and not np_mod._native_lib_cache and not np_mod._packed_ipc_template_attempted"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_native_c99_bytelevel_token_to_id_and_special_tokens_map_fallback(tmp_path):
    if get_native_lib() is None:
        pytest.skip("native C99 data-prep library unavailable on this platform")
    model_dir = tmp_path / "qwen3_tok_id"
    hf_tok = _build_synthetic_qwen3_bytelevel_dir(model_dir)
    native_model = load_native_bpe_model(str(model_dir), num_threads=2)
    assert native_model is not None

    # ByteLevel alphabet tokens ("Ċ" -> 0x0A, "Ġ" -> 0x20) must map via bytelevel_utf8_to_raw,
    # whereas raw "\n" / " " are not ByteLevel vocab keys and must return None.
    assert native_model.token_to_id("\u010a") == hf_tok.convert_tokens_to_ids("\u010a")
    assert native_model.token_to_id("\u0120") == hf_tok.convert_tokens_to_ids("\u0120")
    assert native_model.token_to_id("\n") is None
    assert native_model.token_to_id(" ") is None
    assert native_model.token_to_id("<|im_end|>") == hf_tok.convert_tokens_to_ids("<|im_end|>")

    cfg_byte_eos = PreprocessingConfig(
        model_name_or_path=str(model_dir), mode="text", text_field="text", eos_token="\u010a", num_proc=2
    )
    fast_byte_eos = try_load_fast_native_tokenizer(cfg_byte_eos, num_threads=2)
    assert fast_byte_eos is not None
    assert fast_byte_eos.eos_token_id == hf_tok.convert_tokens_to_ids("\u010a")

    cfg_raw_nl = PreprocessingConfig(
        model_name_or_path=str(model_dir), mode="text", text_field="text", eos_token="\n", num_proc=2
    )
    assert try_load_fast_native_tokenizer(cfg_raw_nl, num_threads=2) is None

    # Remove eos/pad from tokenizer_config.json and supply them via special_tokens_map.json.
    tok_cfg_path = model_dir / "tokenizer_config.json"
    tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
    tok_cfg.pop("eos_token", None)
    tok_cfg.pop("pad_token", None)
    tok_cfg_path.write_text(json.dumps(tok_cfg), encoding="utf-8")
    (model_dir / "special_tokens_map.json").write_text(
        json.dumps({"eos_token": {"content": "<|im_end|>"}, "pad_token": "<|im|>"}), encoding="utf-8"
    )
    auto_tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    cfg_stm = PreprocessingConfig(model_name_or_path=str(model_dir), mode="text", text_field="text", num_proc=2)
    fast_stm = try_load_fast_native_tokenizer(cfg_stm, num_threads=2)
    assert fast_stm is not None
    assert fast_stm.eos_token == auto_tok.eos_token == "<|im_end|>"
    assert fast_stm.eos_token_id == auto_tok.eos_token_id
    assert fast_stm.pad_token == auto_tok.pad_token == "<|im|>"
    assert fast_stm.pad_token_id == auto_tok.pad_token_id


def test_native_c99_bfd_long_context_131k_and_fast_writer_fingerprint_sensitivity(tmp_path, monkeypatch):
    if get_native_lib() is None:
        pytest.skip("native C99 data-prep library unavailable on this platform")
    # 1. Long-context (131,072) BFD packing on tiny rows must not over-allocate by bins_cap * seq_length.
    seq_length = 131_072
    raw_seqs = [[10 + i, 20 + i, 30 + i] for i in range(10)]
    offsets = np.cumsum([0] + [len(s) for s in raw_seqs], dtype=np.int64)
    values = np.array([tok for s in raw_seqs for tok in s], dtype=np.int32)
    batches = native_bfd_pack_flat(
        offsets, values, eos_id=7, seq_length=seq_length, strategy="bfd", pack_batch_rows=1000, num_threads=2
    )
    assert batches is not None and len(batches) == 1
    assert batches[0].num_rows == 1
    assert sum(batches[0].column("seq_lengths").to_pylist()[0]) == 40

    # Also verify fused Parquet phase 2 at max_length=131_072 matches non-native reference cleanly.
    model_dir = tmp_path / "qwen3_131k"
    _build_synthetic_qwen3_bytelevel_dir(model_dir)
    pq_path = tmp_path / "tiny131k.parquet"
    pq.write_table(pa.table({"text": [f"the abab row {i}" for i in range(10)]}), pq_path, compression="snappy")
    cfg = PreprocessingConfig(
        model_name_or_path=str(model_dir),
        mode="text",
        text_field="text",
        max_length=seq_length,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )
    out_nat = tmp_path / "out_131k_nat"
    out_ref = tmp_path / "out_131k_ref"
    monkeypatch.setenv("HALO_NATIVE_DATA_PREP", "1")
    run_dataset_preparation(PrepareDatasetArguments(input=str(pq_path), output=str(out_nat)), cfg)
    monkeypatch.setenv("HALO_NATIVE_DATA_PREP", "0")
    run_dataset_preparation(PrepareDatasetArguments(input=str(pq_path), output=str(out_ref)), cfg)
    assert load_from_disk(str(out_nat))["train"]["input_ids"] == load_from_disk(str(out_ref))["train"]["input_ids"]

    # 2. Fast Arrow writer must produce distinct _fingerprint values for same-shape, different-content shards.
    schema = pa.schema([("input_ids", pa.list_(pa.int32())), ("seq_lengths", pa.list_(pa.int32()))])
    batch_a = pa.RecordBatch.from_arrays(
        [pa.array([[1, 2, 3]], type=pa.list_(pa.int32())), pa.array([[3]], type=pa.list_(pa.int32()))], schema=schema
    )
    batch_b = pa.RecordBatch.from_arrays(
        [pa.array([[9, 8, 7]], type=pa.list_(pa.int32())), pa.array([[3]], type=pa.list_(pa.int32()))], schema=schema
    )
    meta = PreprocessedDatasetMetadata(
        model_name="synthetic",
        tokenizer_vocab_size=32,
        rendered_chat_template=None,
        eos_token_ids=None,
        final_turn_closer_ids=None,
        max_length=16,
        packed=True,
        packing_strategy="bfd",
        train_on_completions_only=False,
        is_vlm=False,
        has_pixel_values=False,
        num_shards=1,
        total_train_examples=1,
        total_test_examples=0,
        config={},
    )
    dir_a, dir_b = tmp_path / "fp_a", tmp_path / "fp_b"
    write_packed_arrow_dataset_fast(str(dir_a), {"train": [batch_a]}, meta, num_threads=1)
    write_packed_arrow_dataset_fast(str(dir_b), {"train": [batch_b]}, meta, num_threads=1)
    fp_a = json.loads((dir_a / "train" / "state.json").read_text(encoding="utf-8"))["_fingerprint"]
    fp_b = json.loads((dir_b / "train" / "state.json").read_text(encoding="utf-8"))["_fingerprint"]
    assert fp_a != fp_b


def test_native_modular_profiles_peek_and_dialect_mismatch_rejection(tmp_path):
    if get_native_lib() is None:
        pytest.skip("native C99 data-prep library unavailable on this platform")
    qwen_dir = tmp_path / "qwen3_mod"
    gemma_dir = tmp_path / "gemma4_mod"
    _build_synthetic_qwen3_bytelevel_dir(qwen_dir)
    _build_synthetic_gemma4_dir(gemma_dir)

    assert peek_native_bpe_dialect(str(qwen_dir)) == "qwen3"
    assert peek_native_bpe_dialect(str(gemma_dir)) == "gemma4"
    assert peek_native_bpe_dialect(str(tmp_path / "missing")) is None

    # Simulate a large added_tokens header (>128 KB) like Mistral-Small-4 / Muse-Spark before pre_tokenizer.
    big_o200k_dir = tmp_path / "big_o200k"
    big_o200k_dir.mkdir()
    pad_added = ",".join(f'{{"id":{i},"content":"<tok_{i:05d}>"}}' for i in range(4500))
    (big_o200k_dir / "tokenizer.json").write_text(
        f'{{"added_tokens":[{pad_added}],"pre_tokenizer":{{"pattern":{{"Regex":"[\\\\p{{Lu}}\\\\p{{Lt}}\\\\p{{Lm}}\\\\p{{Lo}}\\\\p{{M}}]*[\\\\p{{Ll}}\\\\p{{Lm}}\\\\p{{Lo}}\\\\p{{M}}]+"}}}}}}',
        encoding="utf-8",
    )
    assert (big_o200k_dir / "tokenizer.json").stat().st_size > 128 * 1024
    assert peek_native_bpe_dialect(str(big_o200k_dir)) == "o200k"

    # Minimal dialect profiles compile cleanly; mismatched profiles reject in C and fall back to "full".
    lib_gemma = _compile_native_lib("tok_gemma4")
    lib_qwen = _compile_native_lib("fused_qwen3")
    assert lib_gemma is not None and lib_qwen is not None
    vs, pk, nk = ctypes.c_int32(0), ctypes.c_int32(0), ctypes.c_int32(0)
    assert not lib_gemma.bpe_load_json(
        str(qwen_dir / "tokenizer.json").encode(), 2, ctypes.byref(vs), ctypes.byref(pk), ctypes.byref(nk)
    )
    assert not lib_qwen.bpe_load_json(
        str(gemma_dir / "tokenizer.json").encode(), 2, ctypes.byref(vs), ctypes.byref(pk), ctypes.byref(nk)
    )
    ptr_g = lib_gemma.bpe_load_json(
        str(gemma_dir / "tokenizer.json").encode(), 2, ctypes.byref(vs), ctypes.byref(pk), ctypes.byref(nk)
    )
    assert ptr_g
    lib_gemma.bpe_free(ptr_g)
    ptr_q = lib_qwen.bpe_load_json(
        str(qwen_dir / "tokenizer.json").encode(), 2, ctypes.byref(vs), ctypes.byref(pk), ctypes.byref(nk)
    )
    assert ptr_q
    lib_qwen.bpe_free(ptr_q)
    assert load_native_bpe_model(str(qwen_dir), num_threads=2, mode="tok") is not None
    assert load_native_bpe_model(str(qwen_dir), num_threads=2, mode="fused") is not None
    assert load_native_bpe_model(str(gemma_dir), num_threads=2, mode="tok") is not None
    assert load_native_bpe_model(str(gemma_dir), num_threads=2, mode="fused") is not None


def test_native_short16_sse2_boundaries_and_exact_nfc_window_extraction(tmp_path, monkeypatch):
    if get_native_lib() is None:
        pytest.skip("native C99 data-prep library unavailable on this platform")
    model_dir = tmp_path / "qwen3_nfc_sse2"
    hf_tok = _build_synthetic_qwen3_bytelevel_dir(model_dir)

    # Exercise Short16 lengths (7,8,15,16,17), SSE2 16B word-scan boundaries (15,16,17,31,32,33),
    # and all NFC-relevant Unicode classes (decomposed accents, Hangul L+V+T, LV+T, Angstrom,
    # multi-combining-mark canonical reordering) embedded inside long clean CJK/Cyrillic/ASCII text.
    samples = [
        "short7_ len8____ exactly15bytes_ sixteen16bytes__ seventeen17bytes_",
        " ".join("a" * n for n in (14, 15, 16, 17, 31, 32, 33)) + " " + " ".join("b" * n + "\u00e9" for n in (14, 15, 16, 17)),
        "\u4e2d\u6587\u6d4b\u8bd5 " * 20 + "cafe\u0301 " + "\u041f\u0440\u0438\u0432\u0435\u0442 " * 20,
        "hangul \u1100\u1161\u11a8 and \uac00\u11a8 plus angstrom \u212b and reorder a\u0323\u0302 end",
        "the " + "a" * 16 + "'s " + "b" * 15 + "'re " + "c" * 17 + "'ve",
    ]
    corpus = samples * 25
    raw_ds = Dataset.from_dict({"text": corpus})
    cfg_tok = PreprocessingConfig(
        model_name_or_path=str(model_dir),
        mode="text",
        text_field="text",
        max_length=128,
        append_eos=True,
        pack_sequences=False,
        num_proc=2,
    )
    monkeypatch.setenv("HALO_NATIVE_DATA_PREP", "1")
    tok_nat = tokenize_dataset(raw_ds, try_load_fast_native_tokenizer(cfg_tok, num_threads=2, mode="tok"), cfg_tok, "train")
    monkeypatch.setenv("HALO_NATIVE_DATA_PREP", "0")
    tok_ref = tokenize_dataset(raw_ds, hf_tok, cfg_tok, "train")
    assert tok_nat["input_ids"] == tok_ref["input_ids"]
    assert tok_nat["attention_mask"] == tok_ref["attention_mask"]

    pq_path = tmp_path / "nfc_sse2.parquet"
    pq.write_table(pa.table({"text": corpus}), pq_path, compression="snappy", data_page_size=4096)
    cfg_pack = PreprocessingConfig(
        model_name_or_path=str(model_dir),
        mode="text",
        text_field="text",
        max_length=128,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )
    out_nat, out_ref = tmp_path / "pack_nat", tmp_path / "pack_ref"
    monkeypatch.setenv("HALO_NATIVE_DATA_PREP", "1")
    run_dataset_preparation(PrepareDatasetArguments(input=str(pq_path), output=str(out_nat)), cfg_pack)
    monkeypatch.setenv("HALO_NATIVE_DATA_PREP", "0")
    run_dataset_preparation(PrepareDatasetArguments(input=str(pq_path), output=str(out_ref)), cfg_pack)
    assert load_from_disk(str(out_nat))["train"]["input_ids"] == load_from_disk(str(out_ref))["train"]["input_ids"]
    assert load_from_disk(str(out_nat))["train"]["seq_lengths"] == load_from_disk(str(out_ref))["train"]["seq_lengths"]


def test_native_direct_c99_arrow_ipc_writer_multi_file_and_fingerprint(tmp_path):
    if get_native_lib() is None:
        pytest.skip("native C99 data-prep library unavailable on this platform")
    assert _get_packed_arrow_ipc_template() is not None

    model_dir = tmp_path / "qwen3_ipc"
    hf_tok = _build_synthetic_qwen3_bytelevel_dir(model_dir)
    model = load_native_bpe_model(str(model_dir), num_threads=2, mode="fused")
    assert model is not None

    corpus_a = [f"the abab row {i} cafe\u0301" for i in range(400)]
    corpus_b = [f"the abab row {i} caf\u00e9" for i in range(400)]
    corpus_c = [f"the baba row {i} cafe\u0301" for i in range(400)]
    pq_a, pq_b, pq_c = tmp_path / "a.parquet", tmp_path / "b.parquet", tmp_path / "c.parquet"
    for path, rows in ((pq_a, corpus_a), (pq_b, corpus_b), (pq_c, corpus_c)):
        pq.write_table(pa.table({"text": rows}), path, compression="snappy", data_page_size=2048)

    def _run_direct(pq_path, out_dir, n_files):
        pf = pq.ParquetFile(pq_path)
        pages = parse_native_parquet_pages(str(pq_path), pf, "text")
        assert pages is not None
        res = native_fused_parquet_tokenize_pack_and_write_arrow(
            str(pq_path),
            pages,
            pf.num_row_groups,
            model,
            output_dir=str(out_dir),
            model_name=str(model_dir),
            vocab_size=model.vocab_size,
            eos_id=hf_tok.eos_token_id,
            seq_length=64,
            strategy="bfd",
            pack_batch_rows=100,
            num_threads=4,
            num_output_files=n_files,
        )
        assert res is not None
        return res

    out_1f = tmp_path / "out_1f"
    out_4f = tmp_path / "out_4f"
    out_4f_nfc_eq = tmp_path / "out_4f_nfc_eq"
    out_4f_diff = tmp_path / "out_4f_diff"
    r1 = _run_direct(pq_a, out_1f, 1)
    r4 = _run_direct(pq_a, out_4f, 4)
    r4_eq = _run_direct(pq_b, out_4f_nfc_eq, 4)
    r4_diff = _run_direct(pq_c, out_4f_diff, 4)
    assert r1 == r4 == r4_eq

    ds_1f = load_from_disk(str(out_1f))["train"]
    ds_4f = load_from_disk(str(out_4f))["train"]
    ds_eq = load_from_disk(str(out_4f_nfc_eq))["train"]
    assert ds_1f["input_ids"] == ds_4f["input_ids"] == ds_eq["input_ids"]
    assert ds_1f["seq_lengths"] == ds_4f["seq_lengths"] == ds_eq["seq_lengths"]
    assert len(list((out_4f / "train").glob("data-*.arrow"))) == 4

    # Same-shape different-content corpus MUST yield a different _fingerprint.
    assert r4_diff[0] == r4[0]
    fp_a = json.loads((out_4f / "train" / "state.json").read_text(encoding="utf-8"))["_fingerprint"]
    fp_eq = json.loads((out_4f_nfc_eq / "train" / "state.json").read_text(encoding="utf-8"))["_fingerprint"]
    fp_diff = json.loads((out_4f_diff / "train" / "state.json").read_text(encoding="utf-8"))["_fingerprint"]
    assert fp_a == fp_eq
    assert fp_a != fp_diff


def test_native_edge_cases_empty_single_odd_lengths_and_surrogates(tmp_path, monkeypatch):
    model_dir = tmp_path / "qwen3_edge"
    hf_tok = _build_synthetic_qwen3_bytelevel_dir(model_dir)
    fast_tok = try_load_fast_native_tokenizer(
        PreprocessingConfig(model_name_or_path=str(model_dir), mode="text", tokenizer_backend="hf"),
        num_threads=4,
    )
    if get_native_lib() is None:
        assert fast_tok is None
        pytest.skip("native C99 data-prep library unavailable on this platform")
    assert fast_tok is not None
    model = fast_tok._native_model

    # 1. surrogateescape lone surrogate in encode_single must not raise UnicodeEncodeError.
    sur_ids = model.encode_single("abc\udc80def")
    assert len(sur_ids) >= 2

    # 2. Empty column (0 rows) and all-empty strings -> empty table / ValueError parity.
    empty_tbl = native_tokenize_arrow_column(
        model, pa.array([], type=pa.string()), eos_id=hf_tok.eos_token_id, add_eos=True, truncate=False, max_length=32, num_threads=4
    )
    assert empty_tbl is not None and empty_tbl.num_rows == 0
    assert native_bfd_pack_flat(np.array([0], dtype=np.int64), np.array([], dtype=np.int32), eos_id=0, seq_length=16, strategy="bfd", pack_batch_rows=10, num_threads=4) == []

    # 3. 1-row & odd-length documents with num_rows < num_threads and max_length=0 truncation.
    odd_docs = ["a", "ab ab", "ab ab ab", "abab abab abab abab", "ab " * 63 + "ab"]
    for doc in odd_docs[:2]:
        ds_one = Dataset.from_dict({"text": [doc]})
        cfg_p = PreprocessingConfig(
            model_name_or_path=str(model_dir), mode="text", pack_sequences=True, packing_strategy="bfd", max_length=64, tokenizer_backend="hf"
        )
        monkeypatch.setenv("HALO_NATIVE_DATA_PREP", "1")
        nat = fast_tokenize_and_pack_text_dataset(ds_one, fast_tok, cfg_p, "train", num_proc=8)
        monkeypatch.setenv("HALO_NATIVE_DATA_PREP", "0")
        ref = fast_tokenize_and_pack_text_dataset(ds_one, hf_tok, cfg_p, "train", num_proc=1)
        assert nat is not None and ref is not None
        assert nat["input_ids"] == ref["input_ids"]
        assert nat["seq_lengths"] == ref["seq_lengths"]

    monkeypatch.setenv("HALO_NATIVE_DATA_PREP", "1")
    trunc_zero = native_tokenize_arrow_column(
        model, pa.array(odd_docs, type=pa.string()), eos_id=hf_tok.eos_token_id, add_eos=True, truncate=True, max_length=0, num_threads=8
    )
    assert trunc_zero is not None and trunc_zero.num_rows == len(odd_docs)
    assert all(row == [hf_tok.eos_token_id] for row in trunc_zero["input_ids"].to_pylist())

    # 4. 0-row Parquet and all-empty-string Parquet raise the same ValueError as stock Halo.
    pq_empty = tmp_path / "empty.parquet"
    pq.write_table(pa.table({"text": pa.array([], type=pa.string())}), pq_empty)
    cfg_zero = PreprocessingConfig(
        model_name_or_path=str(model_dir), mode="text", pack_sequences=True, packing_strategy="bfd", max_length=32, tokenizer_backend="hf"
    )
    with pytest.raises(ValueError, match="no rows"):
        run_dataset_preparation(PrepareDatasetArguments(input=str(pq_empty), output=str(tmp_path / "out_empty")), cfg_zero)

    pq_blank = tmp_path / "blank.parquet"
    pq.write_table(pa.table({"text": ["", ""]}), pq_blank)
    with pytest.raises(ValueError, match="dropped during tokenization"):
        run_dataset_preparation(PrepareDatasetArguments(input=str(pq_blank), output=str(tmp_path / "out_blank")), cfg_zero)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
