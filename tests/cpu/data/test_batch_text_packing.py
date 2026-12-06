#!/usr/bin/env python
"""CPU contract tests for batched Rust/gigatoken tokenization, bitset BFD packing, and parallel Parquet reading."""

import pickle
import random
import struct

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from trl.data_utils import _pack_bfd

import halo.data.preprocessed.preparation as prep_mod
from halo.data.preprocessed.batch_text_packing import (
    _pack_bfd_flat_batch,
    _pack_bfd_sequences,
    cache_prebuilt_gigatoken,
    fast_tokenize_and_pack_text_dataset,
    fast_tokenize_text_dataset,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.parquet_reader import (
    _decode_plain_slices,
    _decode_rle_bitpacked,
    _skip_thrift,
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
