#!/usr/bin/env python
"""CPU contract tests for batched Rust/gigatoken text tokenization and fused in-memory BFD sequence packing."""

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from trl.data_utils import _pack_bfd

from halo.data.preprocessed.batch_text_packing import (
    _pack_bfd_flat_batch,
    _pack_bfd_sequences,
    fast_tokenize_and_pack_text_dataset,
    fast_tokenize_text_dataset,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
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

    # Also verify the flat-NumPy (tok_offsets, tok_values) path with eos_id=99 appended during packing.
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

    tok_fast = fast_tokenize_text_dataset(ds, tok, cfg, "train", num_proc=1)
    assert tok_fast["input_ids"] == [[1, 2, 3, 0], [1, 2, 3, 5, 1, 2, 0], [2, 0]]
    assert tok_fast["attention_mask"] == [[1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1], [1, 1]]

    packed_fast = fast_tokenize_and_pack_text_dataset(ds, tok, cfg, "train", num_proc=1)
    assert packed_fast is not None
    trl_in = pa.Table.from_arrays([pa.array(tok_fast["input_ids"], type=pa.list_(pa.int64()))], names=["input_ids"])
    trl_out = _pack_bfd(trl_in, 4, on_seq_length_overflow="truncate")
    assert packed_fast["input_ids"] == trl_out.column("input_ids").to_pylist()
    assert packed_fast["seq_lengths"] == trl_out.column("seq_lengths").to_pylist()

    # Verify tokenize_dataset dispatches cleanly and respects truncation when pack_sequences=False.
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

    # Verify _indices views (like train_test_split / select) are respected.
    subset = ds.select([0, 4])
    sub_tok = tokenize_dataset(subset, tok, cfg_unpacked, "train")
    assert sub_tok["input_ids"] == [[1, 2, 3, 0], [2, 0]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
