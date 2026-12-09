"""Batched Rust/gigatoken text tokenization and fused in-memory bitset BFD sequence packing over Arrow columns."""

from __future__ import annotations

import contextlib
import importlib
import logging
import os
import struct
import weakref
from array import array
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from datasets.table import InMemoryTable
from transformers import PreTrainedTokenizerBase

from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.native_prep import (
    FastNativeTextTokenizer,
    fast_derived_fingerprint,
    get_native_bpe_model,
    native_bfd_pack_flat,
    native_tokenize_arrow_column,
)
from halo.data.preprocessed.parquet_reader import gc_paused

_gigatoken_mods: tuple[Any, Any] | None = None


def _get_gigatoken_modules() -> tuple[Any, Any]:
    """Lazily import ``awkward`` and ``gigatoken`` only when the native C99 path does not handle the tokenizer."""
    global _gigatoken_mods
    if _gigatoken_mods is None:
        try:
            _gigatoken_mods = (importlib.import_module("awkward"), importlib.import_module("gigatoken"))
        except ImportError:
            _gigatoken_mods = (None, None)
    return _gigatoken_mods

logger = logging.getLogger(__name__)

_TOKENIZE_BATCH_ROWS = 2000
_INT32_MAX = (1 << 31) - 1
_FIXED_QUEUE_MAX_SEQ = 16384
_MAX_ADDED_VOCAB_PROBES = 128
_PACK_I32 = struct.Struct("=i").pack
_GIGATOKEN_PROBES = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)

# Lower-case module-level caches keyed by weak reference so Rust objects never sit on tokenizer.__dict__.
_prebuilt_gigatoken_cache: weakref.WeakKeyDictionary[object, object] = weakref.WeakKeyDictionary()
_verified_gigatoken_cache: weakref.WeakKeyDictionary[object, object | None] = weakref.WeakKeyDictionary()
_speculative_encode_cache: weakref.WeakKeyDictionary[
    object, tuple[str, object, int, int, np.ndarray, np.ndarray]
] = weakref.WeakKeyDictionary()


def _unwrap_tokenizer(tokenizer: object) -> object:
    """Return the underlying HF tokenizer when wrapped in ``GigatokenTokenizerProxy``."""
    if type(tokenizer).__name__ == "GigatokenTokenizerProxy":
        return object.__getattribute__(tokenizer, "_wrapped")
    return tokenizer


def cache_prebuilt_gigatoken(tokenizer: object, gt: object) -> None:
    """Associate a preloaded ``gigatoken.Tokenizer`` with ``tokenizer`` without polluting its pickled state."""
    key = _unwrap_tokenizer(tokenizer)
    with contextlib.suppress(TypeError):
        _prebuilt_gigatoken_cache[key] = gt


def cache_speculative_text_encoding(
    dataset: Dataset,
    text_field: str,
    gt: object,
    valid_len: int,
    original_len: int,
    tok_offsets: np.ndarray,
    tok_values: np.ndarray,
) -> None:
    """Stash a pre-encoded flat token buffer keyed weakly to ``dataset`` until ``gt`` is verified."""
    with contextlib.suppress(TypeError):
        _speculative_encode_cache[dataset] = (text_field, gt, valid_len, original_len, tok_offsets, tok_values)


def speculative_encode_text_dataset(dataset: Dataset, text_field: str, gt: object, num_proc: int) -> None:
    """Filter and encode ``dataset[text_field]`` via ``gt`` while ``AutoTokenizer`` finishes loading."""
    ak, _ = _get_gigatoken_modules()
    if gt is None or ak is None or text_field not in dataset.column_names:
        return
    try:
        valid_texts, original_len = _filter_non_empty_texts(dataset, text_field)
        valid_len = len(valid_texts)
        if valid_len == 0:
            return
        tok_offsets, tok_values = _gigatoken_encode_flat(gt, valid_texts, num_proc)
    except (ValueError, RuntimeError, TypeError) as exc:
        logger.debug("Skipping speculative gigatoken encode (%s: %s)", type(exc).__name__, exc)
        return
    cache_speculative_text_encoding(dataset, text_field, gt, valid_len, original_len, tok_offsets, tok_values)


def can_fast_tokenize_text(tokenizer: PreTrainedTokenizerBase, config: PreprocessingConfig) -> bool:
    """True when ``tokenizer`` exposes a fast native or Rust backend matching ``build_text_row_processor``."""
    if config.mode != "text" or config.is_vlm or config.train_on_completions_only:
        return False
    if config.tokenizer_backend not in ("hf", "gigatoken"):
        return False
    if type(tokenizer) is FastNativeTextTokenizer:
        return len(tokenizer) < _INT32_MAX
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not hasattr(backend, "encode_batch_fast"):
        return False
    if getattr(tokenizer, "split_special_tokens", False):
        return False
    return len(tokenizer) < _INT32_MAX


def can_fuse_text_pack(tokenizer: PreTrainedTokenizerBase, config: PreprocessingConfig) -> bool:
    """True when text tokenization and TRL BFD packing can fuse into one multi-core pass."""
    return (
        can_fast_tokenize_text(tokenizer, config)
        and config.pack_sequences
        and config.packing_strategy in ("bfd", "bfd_split")
    )


def _bfd_assign_bins(lengths: list[int], seq_length: int) -> list[list[int]]:
    """Exact ``trl.data_utils._pack_bfd`` bin assignment using a C-level Python integer bitmask."""
    order = sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True)
    avail_mask = 0
    bins: list[list[int]] = []

    if seq_length <= _FIXED_QUEUE_MAX_SEQ:
        queues: list[list[list[int]]] = [[] for _ in range(seq_length + 1)]
        heads = [0] * (seq_length + 1)
        for idx in order:
            length = lengths[idx]
            shifted = avail_mask >> length
            if shifted:
                space = length + (shifted & -shifted).bit_length() - 1
                queue = queues[space]
                head = heads[space]
                bucket = queue[head]
                head += 1
                if head == len(queue):
                    queue.clear()
                    heads[space] = 0
                    avail_mask ^= 1 << space
                else:
                    heads[space] = head
            else:
                space = seq_length
                bucket = []
                bins.append(bucket)
            bucket.append(idx)
            rem = space - length
            if rem > 0:
                queue = queues[rem]
                if not queue:
                    avail_mask |= 1 << rem
                queue.append(bucket)
        return bins

    space_to_bin: dict[int, deque[list[int]]] = defaultdict(deque)
    for idx in order:
        length = lengths[idx]
        shifted = avail_mask >> length
        if shifted:
            space = length + (shifted & -shifted).bit_length() - 1
            queue_dq = space_to_bin[space]
            bucket = queue_dq.popleft()
            if not queue_dq:
                avail_mask ^= 1 << space
        else:
            space = seq_length
            bucket = []
            bins.append(bucket)
        bucket.append(idx)
        rem = space - length
        if rem > 0:
            queue_dq = space_to_bin[rem]
            if not queue_dq:
                avail_mask |= 1 << rem
            queue_dq.append(bucket)
    return bins


def _pack_bfd_sequences(
    seqs: list[list[int]], seq_length: int, strategy: str, schema: pa.Schema
) -> pa.RecordBatch:
    """Bit-identical in-memory equivalent of ``trl.data_utils._pack_bfd`` for one batch of token lists."""
    if strategy == "bfd":
        prepared = [s[:seq_length] for s in seqs if s]
    else:
        prepared = []
        for s in seqs:
            n = len(s)
            if n == 0:
                continue
            if n <= seq_length:
                prepared.append(s)
            else:
                for start in range(0, n, seq_length):
                    prepared.append(s[start : start + seq_length])

    if not prepared:
        empty_list = pa.ListArray.from_arrays(pa.array(np.zeros(1, dtype=np.int32)), pa.array([], type=pa.int32()))
        return pa.RecordBatch.from_arrays([empty_list, empty_list], schema=schema)

    lengths = [len(s) for s in prepared]
    bins = _bfd_assign_bins(lengths, seq_length)

    flat_ids = array("i")
    flat_lens = array("i")
    id_offsets = array("i", [0])
    len_offsets = array("i", [0])
    for bucket in bins:
        tok_total = 0
        for idx in bucket:
            seq = prepared[idx]
            flat_ids.extend(seq)
            seq_len = len(seq)
            flat_lens.append(seq_len)
            tok_total += seq_len
        id_offsets.append(id_offsets[-1] + tok_total)
        len_offsets.append(len_offsets[-1] + len(bucket))

    pa_ids = pa.ListArray.from_arrays(
        pa.array(np.frombuffer(id_offsets, dtype=np.int32)),
        pa.array(np.frombuffer(flat_ids, dtype=np.int32)),
    )
    pa_lens = pa.ListArray.from_arrays(
        pa.array(np.frombuffer(len_offsets, dtype=np.int32)),
        pa.array(np.frombuffer(flat_lens, dtype=np.int32)),
    )
    return pa.RecordBatch.from_arrays([pa_ids, pa_lens], schema=schema)


def _pack_bfd_flat_batch(
    tok_offsets: np.ndarray,
    tok_values: np.ndarray,
    row_start: int,
    row_end: int,
    *,
    eos_id: int,
    seq_length: int,
    strategy: str,
    schema: pa.Schema,
    tok_byte_view: memoryview | None = None,
) -> pa.RecordBatch:
    """Bit-identical ``_pack_bfd`` directly over flat ``(tok_offsets, tok_values)`` NumPy buffers."""
    raw_lens = np.diff(tok_offsets[row_start : row_end + 1]).tolist()
    row_starts = tok_offsets[row_start:row_end].tolist()

    if strategy == "bfd":
        lengths = [seq_length if rl >= seq_length else rl + 1 for rl in raw_lens]
        if not lengths:
            empty_list = pa.ListArray.from_arrays(pa.array(np.zeros(1, dtype=np.int32)), pa.array([], type=pa.int32()))
            return pa.RecordBatch.from_arrays([empty_list, empty_list], schema=schema)

        total_toks = sum(lengths)
        if total_toks > _INT32_MAX:
            raise OverflowError(f"Packed batch token count {total_toks} exceeds int32 Arrow list offsets.")

        bins = _bfd_assign_bins(lengths, seq_length)
        own_mv = tok_byte_view is None
        if own_mv:
            contig = np.ascontiguousarray(tok_values, dtype=np.int32)
            mv = memoryview(contig).cast("B")
        else:
            mv = tok_byte_view

        eos_bytes = _PACK_I32(eos_id)
        chunks: list[memoryview | bytes] = []
        append_chunk = chunks.append
        flat_lens = [0] * len(lengths)
        id_offsets = [0] * (len(bins) + 1)
        len_offsets = [0] * (len(bins) + 1)

        tok_pos = 0
        piece_pos = 0
        try:
            for b_idx, bucket in enumerate(bins):
                for idx in bucket:
                    rl = raw_lens[idx]
                    src_b = row_starts[idx] << 2
                    if rl >= seq_length:
                        append_chunk(mv[src_b : src_b + (seq_length << 2)])
                        tok_pos += seq_length
                        flat_lens[piece_pos] = seq_length
                    else:
                        if rl:
                            append_chunk(mv[src_b : src_b + (rl << 2)])
                            tok_pos += rl
                        append_chunk(eos_bytes)
                        tok_pos += 1
                        flat_lens[piece_pos] = rl + 1
                    piece_pos += 1
                id_offsets[b_idx + 1] = tok_pos
                len_offsets[b_idx + 1] = piece_pos
            joined = b"".join(chunks)
        finally:
            chunks.clear()
            if own_mv:
                mv.release()

        pa_vals = pa.Array.from_buffers(pa.int32(), total_toks, [None, pa.py_buffer(joined)])
        pa_id_offs = pa.array(np.fromiter(id_offsets, dtype=np.int32, count=len(id_offsets)))
        pa_len_offs = pa.array(np.fromiter(len_offsets, dtype=np.int32, count=len(len_offsets)))
        pa_flat_lens = pa.array(np.fromiter(flat_lens, dtype=np.int32, count=len(flat_lens)))
        pa_ids = pa.ListArray.from_arrays(pa_id_offs, pa_vals)
        pa_lens = pa.ListArray.from_arrays(pa_len_offs, pa_flat_lens)
        return pa.RecordBatch.from_arrays([pa_ids, pa_lens], schema=schema)

    starts: list[int] = []
    copy_lens: list[int] = []
    append_eos_flags: list[bool] = []
    lengths = []
    for s, raw_len in zip(row_starts, raw_lens, strict=True):
        total = raw_len + 1
        pos = 0
        while pos < total:
            chunk = min(seq_length, total - pos)
            has_eos = (pos + chunk) == total
            starts.append(s + pos)
            copy_lens.append(chunk - 1 if has_eos else chunk)
            append_eos_flags.append(has_eos)
            lengths.append(chunk)
            pos += chunk

    if not lengths:
        empty_list = pa.ListArray.from_arrays(pa.array(np.zeros(1, dtype=np.int32)), pa.array([], type=pa.int32()))
        return pa.RecordBatch.from_arrays([empty_list, empty_list], schema=schema)

    total_toks = sum(lengths)
    if total_toks > _INT32_MAX:
        raise OverflowError(f"Packed split batch token count {total_toks} exceeds int32 Arrow list offsets.")

    bins = _bfd_assign_bins(lengths, seq_length)
    own_mv = tok_byte_view is None
    if own_mv:
        contig = np.ascontiguousarray(tok_values, dtype=np.int32)
        mv = memoryview(contig).cast("B")
    else:
        mv = tok_byte_view

    eos_bytes = _PACK_I32(eos_id)
    chunks = []
    append_chunk = chunks.append
    flat_lens = [0] * len(lengths)
    id_offsets = [0] * (len(bins) + 1)
    len_offsets = [0] * (len(bins) + 1)

    tok_pos = 0
    piece_pos = 0
    try:
        for b_idx, bucket in enumerate(bins):
            for idx in bucket:
                c_len = copy_lens[idx]
                if c_len:
                    src_b = starts[idx] << 2
                    append_chunk(mv[src_b : src_b + (c_len << 2)])
                    tok_pos += c_len
                if append_eos_flags[idx]:
                    append_chunk(eos_bytes)
                    tok_pos += 1
                flat_lens[piece_pos] = lengths[idx]
                piece_pos += 1
            id_offsets[b_idx + 1] = tok_pos
            len_offsets[b_idx + 1] = piece_pos
        joined = b"".join(chunks)
    finally:
        chunks.clear()
        if own_mv:
            mv.release()

    pa_vals = pa.Array.from_buffers(pa.int32(), total_toks, [None, pa.py_buffer(joined)])
    pa_id_offs = pa.array(np.fromiter(id_offsets, dtype=np.int32, count=len(id_offsets)))
    pa_len_offs = pa.array(np.fromiter(len_offsets, dtype=np.int32, count=len(len_offsets)))
    pa_flat_lens = pa.array(np.fromiter(flat_lens, dtype=np.int32, count=len(flat_lens)))
    pa_ids = pa.ListArray.from_arrays(pa_id_offs, pa_vals)
    pa_lens = pa.ListArray.from_arrays(pa_len_offs, pa_flat_lens)
    return pa.RecordBatch.from_arrays([pa_ids, pa_lens], schema=schema)


def _split_safe_token_ranges(tok_offsets: np.ndarray, n_rows: int, target_batch_rows: int, add_eos: bool) -> list[tuple[int, int]]:
    """Partition ``[0, n_rows)`` into spans whose emitted token count stays below ``_INT32_MAX``."""
    ranges: list[tuple[int, int]] = []
    rs = 0
    while rs < n_rows:
        re = min(rs + target_batch_rows, n_rows)
        while re > rs + 1 and int(tok_offsets[re] - tok_offsets[rs]) + (re - rs if add_eos else 0) > _INT32_MAX:
            re = rs + (re - rs) // 2
        span_toks = int(tok_offsets[re] - tok_offsets[rs]) + (re - rs if add_eos else 0)
        if span_toks > _INT32_MAX:
            raise OverflowError(f"Single row token count {span_toks} exceeds int32 Arrow list offsets.")
        ranges.append((rs, re))
        rs = re
    return ranges


def _flat_tokens_to_tokenized_batch(
    tok_offsets: np.ndarray,
    tok_values: np.ndarray,
    row_start: int,
    row_end: int,
    *,
    eos_id: int | None,
    add_eos: bool,
    truncate: bool,
    max_length: int,
    schema: pa.Schema,
    ones_buf: np.ndarray | None = None,
) -> pa.RecordBatch:
    """Slice ``(tok_offsets, tok_values)`` into a zero-copy ``(input_ids, attention_mask)`` RecordBatch."""
    cap = (max_length - 1 if add_eos else max_length) if truncate else None
    n_rows = row_end - row_start
    raw_lens = np.diff(tok_offsets[row_start : row_end + 1])
    copy_lens = np.minimum(raw_lens, cap) if cap is not None else raw_lens
    out_lens = copy_lens + (1 if add_eos else 0)
    keep = out_lens > 0
    all_kept = bool(np.all(keep))
    if not all_kept:
        kept_indices = np.nonzero(keep)[0]
        copy_lens = copy_lens[kept_indices]
        out_lens = out_lens[kept_indices]
        src_starts = tok_offsets[row_start + kept_indices]
        n_rows = len(kept_indices)
    else:
        src_starts = tok_offsets[row_start:row_end]

    total_toks = int(np.sum(out_lens, dtype=np.int64))
    if total_toks > _INT32_MAX:
        raise OverflowError(f"Tokenized batch count {total_toks} exceeds int32 Arrow list offsets.")

    out_offsets = np.empty(n_rows + 1, dtype=np.int32)
    out_offsets[0] = 0
    np.cumsum(out_lens, dtype=np.int32, out=out_offsets[1:])

    if not add_eos and cap is None and all_kept:
        base = int(tok_offsets[row_start])
        flat_ids = tok_values[base : base + total_toks]
    elif add_eos and cap is None:
        # Pure C vectorized EOS insertion (zero Python row loop, releases GIL across threads).
        base = int(tok_offsets[row_start])
        end = int(tok_offsets[row_end])
        rel_ends = tok_offsets[row_start + 1 : row_end + 1] - base
        flat_ids = np.insert(tok_values[base:end], rel_ends, np.int32(eos_id))
    else:
        flat_ids = np.empty(total_toks, dtype=np.int32)
        src_list = src_starts.tolist()
        clen_list = copy_lens.tolist()
        dst = 0
        if add_eos:
            for s, c in zip(src_list, clen_list, strict=True):
                if c:
                    flat_ids[dst : dst + c] = tok_values[s : s + c]
                    dst += c
                flat_ids[dst] = eos_id
                dst += 1
        else:
            for s, c in zip(src_list, clen_list, strict=True):
                if c:
                    flat_ids[dst : dst + c] = tok_values[s : s + c]
                    dst += c

    pa_offsets = pa.array(out_offsets)
    pa_ids = pa.ListArray.from_arrays(pa_offsets, pa.array(flat_ids))
    mask_arr = (
        ones_buf[:total_toks]
        if (ones_buf is not None and total_toks <= len(ones_buf))
        else np.ones(total_toks, dtype=np.int8)
    )
    pa_mask = pa.ListArray.from_arrays(pa_offsets, pa.array(mask_arr))
    return pa.RecordBatch.from_arrays([pa_ids, pa_mask], schema=schema)


def preload_gigatoken_from_dir(model_dir: str):
    """Load a ``gigatoken.Tokenizer`` directly from ``model_dir/tokenizer.json`` when available, else ``None``."""
    ak, gigatoken = _get_gigatoken_modules()
    if gigatoken is None or ak is None or not model_dir:
        return None
    tok_json = os.path.join(model_dir, "tokenizer.json")
    if not os.path.isfile(tok_json):
        return None
    try:
        with open(tok_json, "rb") as handle:
            return gigatoken.Tokenizer.from_json(handle.read())
    except (OSError, ValueError, RuntimeError) as exc:
        logger.debug("Skipping gigatoken preload from %s (%s: %s)", tok_json, type(exc).__name__, exc)
        return None


def _try_build_verified_gigatoken(tokenizer: PreTrainedTokenizerBase):
    """Build a ``gigatoken.Tokenizer`` when installed and verified bit-identical to ``tokenizer`` on probes."""
    ak, gigatoken = _get_gigatoken_modules()
    if gigatoken is None or ak is None:
        return None
    cache_key = _unwrap_tokenizer(tokenizer)
    sentinel = object()
    cached = _verified_gigatoken_cache.get(cache_key, sentinel)
    if cached is not sentinel:
        return cached
    try:
        prebuilt = _prebuilt_gigatoken_cache.get(cache_key)
        if prebuilt is not None:
            gt = prebuilt
        else:
            name_or_path = getattr(cache_key, "name_or_path", "")
            tok_json = os.path.join(name_or_path, "tokenizer.json") if name_or_path else ""
            if tok_json and os.path.isfile(tok_json):
                with open(tok_json, "rb") as handle:
                    gt = gigatoken.Tokenizer.from_json(handle.read())
            else:
                gt = gigatoken.Tokenizer(cache_key)

        # Reject if the live tokenizer gained in-memory added/special tokens beyond the JSON snapshot.
        gt_vocab = getattr(gt, "vocab_size", None)
        if isinstance(gt_vocab, int) and gt_vocab != len(cache_key):  # type: ignore[arg-type]
            _verified_gigatoken_cache[cache_key] = None
            return None

        backend = cache_key.backend_tokenizer  # type: ignore[attr-defined]
        saved_pad = backend.padding
        saved_trunc = backend.truncation
        backend.no_padding()
        backend.no_truncation()
        try:
            probes = list(_GIGATOKEN_PROBES)
            specials = [t for t in cache_key.all_special_tokens if isinstance(t, str) and t]  # type: ignore[attr-defined]
            special_set = set(specials)
            if specials:
                probes.append(" text between ".join(specials))
                # Probe unspaced/adjacent specials to catch lstrip/rstrip/single_word divergences.
                probes.append("a" + specials[0] + "b" + "".join(specials[:8]) + "c")
            added_vocab = cache_key.get_added_vocab() if hasattr(cache_key, "get_added_vocab") else {}
            non_special_added = [t for t in added_vocab if t not in special_set][:_MAX_ADDED_VOCAB_PROBES]
            if non_special_added:
                probes.append(" ".join(non_special_added))
                probes.append("x" + non_special_added[0] + "y")
            hf_ids = [e.ids for e in backend.encode_batch_fast(probes, add_special_tokens=False)]
        finally:
            if saved_pad is not None:
                backend.enable_padding(**saved_pad)
            if saved_trunc is not None:
                backend.enable_truncation(**saved_trunc)

        gt_ak = gt.encode_batch(probes, parallel=False)
        gt_ids = gt_ak.to_list()
        if hf_ids != gt_ids:
            logger.debug("gigatoken probe diverged from HF tokenizer; falling back to HF Rust backend.")
            _verified_gigatoken_cache[cache_key] = None
            return None
        _verified_gigatoken_cache[cache_key] = gt
        return gt
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        logger.debug(
            "gigatoken initialization skipped (%s: %s); falling back to HF Rust backend.", type(exc).__name__, exc
        )
        with contextlib.suppress(TypeError):
            _verified_gigatoken_cache[cache_key] = None
        return None


def _arrow_strings_to_awkward(col: pa.ChunkedArray | pa.Array):
    """Zero-copy non-nullable Awkward string array directly from a PyArrow string/large_string column."""
    ak, _ = _get_gigatoken_modules()
    if isinstance(col, pa.ChunkedArray):
        if col.num_chunks == 0:
            return ak.Array([])
        if col.num_chunks == 1:
            arr = col.chunk(0)
        else:
            if pa.types.is_string(col.type):
                total_bytes = int(pc.sum(pc.binary_length(col)).as_py() or 0)
                if total_bytes >= _INT32_MAX:
                    col = col.cast(pa.large_string())
            arr = col.combine_chunks()
    else:
        arr = col
    n = len(arr)
    if n == 0:
        return ak.Array([])
    bufs = arr.buffers()
    off_dtype = np.int64 if pa.types.is_large_string(arr.type) else np.int32
    byte_off = arr.offset * np.dtype(off_dtype).itemsize
    offsets = np.frombuffer(bufs[1], dtype=off_dtype, offset=byte_off, count=n + 1)
    start_byte = int(offsets[0])
    if off_dtype is np.int32 or start_byte != 0:
        offsets = offsets.astype(np.int64, copy=True)
        if start_byte != 0:
            offsets -= start_byte
    raw_bytes = np.frombuffer(bufs[2], dtype=np.uint8, offset=start_byte, count=int(offsets[-1]))
    return ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(offsets),
            ak.contents.NumpyArray(raw_bytes, parameters={"__array__": "char"}),
            parameters={"__array__": "string"},
        )
    )


def _gigatoken_encode_flat(gt, valid_texts: pa.ChunkedArray | pa.Array, num_proc: int) -> tuple[np.ndarray, np.ndarray]:
    """Encode Arrow string column via gigatoken, returning zero-copy ``(offsets[int64], values[int32])``."""
    ak_texts = _arrow_strings_to_awkward(valid_texts)
    ak_ids = gt.encode_batch(ak_texts, parallel=(num_proc > 1))
    layout = ak_ids.layout
    offsets = np.asarray(layout.offsets.data, dtype=np.int64)
    raw_vals = np.asarray(layout.content.data)
    values = raw_vals.view(np.int32) if raw_vals.dtype == np.uint32 else raw_vals.astype(np.int32, copy=False)
    return offsets, values


def _encode_text_batch(
    backend,
    texts: list[str],
    *,
    eos_id: int | None,
    add_eos: bool,
    truncate: bool,
    max_length: int,
) -> list[list[int]]:
    """Encode a batch of non-empty strings through the HF Rust backend with exact Halo truncation/EOS rules."""
    encodings = backend.encode_batch_fast(texts, add_special_tokens=False)
    cap = (max_length - 1 if add_eos else max_length) if truncate else None
    seqs: list[list[int]] = []
    for enc in encodings:
        ids = enc.ids
        if cap is not None and len(ids) > cap:
            ids = ids[:cap]
        if add_eos:
            ids.append(eos_id)
        seqs.append(ids)
    return seqs


def _seqs_to_tokenized_batch(seqs: list[list[int]], schema: pa.Schema) -> pa.RecordBatch:
    """Convert non-empty token lists into a zero-copy ``(input_ids, attention_mask)`` Arrow RecordBatch."""
    flat_ids = array("i")
    offsets = array("i", [0])
    for seq in seqs:
        if not seq:
            continue
        flat_ids.extend(seq)
        offsets.append(offsets[-1] + len(seq))
    n_tok = offsets[-1]
    pa_offsets = pa.array(np.frombuffer(offsets, dtype=np.int32))
    pa_ids = pa.ListArray.from_arrays(pa_offsets, pa.array(np.frombuffer(flat_ids, dtype=np.int32)))
    pa_mask = pa.ListArray.from_arrays(pa_offsets, pa.array(np.ones(n_tok, dtype=np.int8)))
    return pa.RecordBatch.from_arrays([pa_ids, pa_mask], schema=schema)


def _filter_non_empty_texts(dataset: Dataset, text_field: str) -> tuple[pa.ChunkedArray | pa.Array, int]:
    """Filter nulls and empty strings in PyArrow C++, zero-copy when every row is already valid and non-empty."""
    col = dataset.data.column(text_field)
    if dataset._indices is not None:
        col = pc.take(col, dataset._indices.column(0))
    original_len = len(col)
    if original_len == 0:
        return col, 0
    if not (pa.types.is_string(col.type) or pa.types.is_large_string(col.type)):
        valid = [t for t in col.to_pylist() if isinstance(t, str) and t]
        return pa.array(valid, type=pa.large_string()), original_len
    if col.null_count == 0:
        min_len = pc.min(pc.binary_length(col)).as_py()
        if min_len is not None and min_len > 0:
            return col, original_len
    mask = pc.and_(pc.is_valid(col), pc.greater(pc.binary_length(col), 0))
    valid_col = pc.filter(col, mask)
    return valid_col, original_len


def _run_threaded_batches(
    text_col: pa.ChunkedArray | pa.Array,
    backend,
    *,
    batch_rows: int,
    num_proc: int,
    worker_batch_fn,
) -> list[pa.RecordBatch]:
    """Thread-safe fallback over the GIL-releasing HF Rust ``tokenizers`` backend (no ``os.fork()``)."""
    n_valid = len(text_col)
    n_batches = (n_valid + batch_rows - 1) // batch_rows
    saved_pad = backend.padding
    saved_trunc = backend.truncation
    backend.no_padding()
    backend.no_truncation()

    try:
        spans = [(b * batch_rows, min(batch_rows, n_valid - b * batch_rows)) for b in range(n_batches)]

        def _run_span(span: tuple[int, int]) -> pa.RecordBatch:
            texts = text_col.slice(span[0], span[1]).to_pylist()
            return worker_batch_fn(texts)

        if num_proc > 1 and n_batches > 1:
            with ThreadPoolExecutor(max_workers=min(num_proc, n_batches)) as pool:
                return list(pool.map(_run_span, spans))
        return [_run_span(span) for span in spans]
    finally:
        if saved_pad is not None:
            backend.enable_padding(**saved_pad)
        if saved_trunc is not None:
            backend.enable_truncation(**saved_trunc)


def check_dropped_rows(original_len: int, valid_len: int, split_name: str, config: PreprocessingConfig) -> None:
    if original_len > 0 and valid_len == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during tokenization "
            f"({original_len} → 0). The usual cause is a wrong field name (check conversation_field / text_field) "
            f"or an assistant_message_template that does not match the rendered assistant turn, "
            f"not max_length={config.max_length}. Inspect one raw example against the config."
        )
    report_rejected_rows(
        original_len, valid_len, f"tokenization of '{split_name}' (rows over max_length={config.max_length})"
    )


def _tokenized_table_to_flat_tokens(table: pa.Table) -> tuple[np.ndarray, np.ndarray]:
    """Flatten a chunked ``list<int32>`` ``input_ids`` column into contiguous ``(offsets[int64], values[int32])``."""
    col = table.column("input_ids")
    chunks = col.chunks
    total_rows = len(col)
    if len(chunks) == 1:
        arr = chunks[0]
        offs = arr.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        if offs[0] != 0:
            offs = offs - offs[0]
        vals = arr.values.to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
        return offs, vals
    total_toks = sum(len(ch.values) for ch in chunks)
    offs = np.empty(total_rows + 1, dtype=np.int64)
    vals = np.empty(total_toks, dtype=np.int32)
    offs[0] = 0
    row_pos = 0
    tok_pos = 0
    for ch in chunks:
        n_r = len(ch)
        if n_r == 0:
            continue
        ch_offs = ch.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        base_off = int(ch_offs[0])
        n_t = int(ch_offs[n_r] - base_off)
        offs[row_pos + 1 : row_pos + n_r + 1] = (ch_offs[1 : n_r + 1] - base_off) + tok_pos
        if n_t > 0:
            ch_vals = ch.values.to_numpy(zero_copy_only=False)
            vals[tok_pos : tok_pos + n_t] = ch_vals[base_off : base_off + n_t]
        row_pos += n_r
        tok_pos += n_t
    return offs, vals


def fast_tokenize_text_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    config: PreprocessingConfig,
    split_name: str,
    num_proc: int,
) -> Dataset:
    """Fast multi-core text tokenization producing ``(input_ids, attention_mask)`` without disk round-trips."""
    logger.info(f"[fast text tokenization ({split_name})] Main (rank 0)...")
    with gc_paused():
        spec = _speculative_encode_cache.pop(dataset, None)
        schema = pa.schema([("input_ids", pa.list_(pa.int32())), ("attention_mask", pa.list_(pa.int8()))])
        eos_id = tokenizer.eos_token_id
        add_eos = bool(config.append_eos and eos_id is not None)
        truncate = not config.pack_sequences
        max_length = config.max_length

        native_model = get_native_bpe_model(tokenizer, num_threads=num_proc) if spec is None else None
        if native_model is not None:
            valid_texts, original_len = _filter_non_empty_texts(dataset, config.text_field)
            valid_len = len(valid_texts)
            if valid_len == 0:
                check_dropped_rows(original_len, 0, split_name, config)
                return Dataset(InMemoryTable(pa.Table.from_batches([], schema=schema)))
            native_table = native_tokenize_arrow_column(
                native_model,
                valid_texts,
                eos_id=eos_id,
                add_eos=add_eos,
                truncate=truncate,
                max_length=max_length,
                num_threads=num_proc,
            )
            if native_table is not None:
                check_dropped_rows(original_len, native_table.num_rows, split_name, config)
                fp = fast_derived_fingerprint(
                    dataset._fingerprint,
                    getattr(tokenizer, "name_or_path", ""),
                    len(tokenizer),
                    eos_id,
                    config.text_field,
                    max_length,
                    add_eos,
                    truncate,
                    split_name,
                )
                logger.info(f"[fast text tokenization ({split_name})] Main (rank 0) completed")
                return Dataset(InMemoryTable(native_table), fingerprint=fp)

        gt = _try_build_verified_gigatoken(tokenizer)
        if gt is not None and spec is not None and spec[0] == config.text_field and spec[1] is gt:
            _, _, valid_len, original_len, tok_offsets, tok_values = spec
            valid_texts = None
        else:
            valid_texts, original_len = _filter_non_empty_texts(dataset, config.text_field)
            valid_len = len(valid_texts)
            if valid_len == 0:
                check_dropped_rows(original_len, 0, split_name, config)
                return Dataset(InMemoryTable(pa.Table.from_batches([], schema=schema)))
            tok_offsets = tok_values = None

        if gt is not None:
            if tok_offsets is None or tok_values is None:
                tok_offsets, tok_values = _gigatoken_encode_flat(gt, valid_texts, num_proc)  # type: ignore[arg-type]
            # One batch per worker minimizes np.insert dispatch overhead while respecting int32 offsets.
            batch_rows = max(_TOKENIZE_BATCH_ROWS, (valid_len + max(1, num_proc) - 1) // max(1, num_proc))
            ranges = _split_safe_token_ranges(tok_offsets, valid_len, batch_rows, add_eos)
            max_span_toks = max(
                int(tok_offsets[re] - tok_offsets[rs]) + (re - rs if add_eos else 0) for rs, re in ranges
            )
            ones_buf = np.ones(max_span_toks, dtype=np.int8)

            def _build_batch(span: tuple[int, int]) -> pa.RecordBatch:
                return _flat_tokens_to_tokenized_batch(
                    tok_offsets,
                    tok_values,
                    span[0],
                    span[1],
                    eos_id=eos_id,
                    add_eos=add_eos,
                    truncate=truncate,
                    max_length=max_length,
                    schema=schema,
                    ones_buf=ones_buf,
                )

            if num_proc > 1 and len(ranges) > 1:
                with ThreadPoolExecutor(max_workers=min(num_proc, len(ranges))) as pool:
                    batches = list(pool.map(_build_batch, ranges))
            else:
                batches = [_build_batch(span) for span in ranges]
        else:
            backend = tokenizer.backend_tokenizer

            def _process(texts: list[str]) -> pa.RecordBatch:
                seqs = _encode_text_batch(
                    backend, texts, eos_id=eos_id, add_eos=add_eos, truncate=truncate, max_length=max_length
                )
                return _seqs_to_tokenized_batch(seqs, schema)

            batches = _run_threaded_batches(
                valid_texts,  # type: ignore[arg-type]
                backend,
                batch_rows=_TOKENIZE_BATCH_ROWS,
                num_proc=num_proc,
                worker_batch_fn=_process,
            )

        table = pa.Table.from_batches(batches, schema=schema)
    check_dropped_rows(original_len, table.num_rows, split_name, config)
    fp = fast_derived_fingerprint(
        dataset._fingerprint,
        getattr(tokenizer, "name_or_path", ""),
        len(tokenizer),
        eos_id,
        config.text_field,
        max_length,
        add_eos,
        truncate,
        split_name,
    )
    logger.info(f"[fast text tokenization ({split_name})] Main (rank 0) completed")
    return Dataset(InMemoryTable(table), fingerprint=fp)


def fast_tokenize_and_pack_text_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    config: PreprocessingConfig,
    split_name: str,
    num_proc: int,
) -> Dataset | None:
    """Fused multi-core tokenization + exact TRL bitset BFD packing in one pass. Returns ``None`` to fall back if an
    ``append_eos=False`` corpus produces empty tokenizations that shift packing batch boundaries."""
    eos_id = tokenizer.eos_token_id
    add_eos = bool(config.append_eos and eos_id is not None)
    if not add_eos:
        return None

    logger.info(f"[fused text tokenize+pack ({split_name})] Main (rank 0)...")
    with gc_paused():
        spec = _speculative_encode_cache.pop(dataset, None)
        seq_length = config.max_length
        strategy = config.packing_strategy
        schema = pa.schema([("input_ids", pa.list_(pa.int32())), ("seq_lengths", pa.list_(pa.int32()))])

        native_model = get_native_bpe_model(tokenizer, num_threads=num_proc) if spec is None else None
        if native_model is not None:
            valid_texts, original_len = _filter_non_empty_texts(dataset, config.text_field)
            valid_len = len(valid_texts)
            if valid_len == 0:
                check_dropped_rows(original_len, 0, split_name, config)
                raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")
            check_dropped_rows(original_len, valid_len, split_name, config)
            native_tok_tbl = native_tokenize_arrow_column(
                native_model,
                valid_texts,
                eos_id=None,
                add_eos=False,
                truncate=False,
                max_length=seq_length,
                num_threads=num_proc,
            )
            if native_tok_tbl is not None:
                tok_offsets, tok_values = _tokenized_table_to_flat_tokens(native_tok_tbl)
                packed_batches = native_bfd_pack_flat(
                    tok_offsets,
                    tok_values,
                    eos_id=eos_id,
                    seq_length=seq_length,
                    strategy=strategy,
                    pack_batch_rows=PACK_BATCH_ROWS,
                    num_threads=num_proc,
                    schema=schema,
                )
                if packed_batches is not None:
                    table = pa.Table.from_batches(packed_batches, schema=schema)
                    fp = fast_derived_fingerprint(
                        dataset._fingerprint,
                        getattr(tokenizer, "name_or_path", ""),
                        len(tokenizer),
                        eos_id,
                        config.text_field,
                        seq_length,
                        strategy,
                        split_name,
                    )
                    logger.info(f"[fused text tokenize+pack ({split_name})] Main (rank 0) completed")
                    return Dataset(InMemoryTable(table), fingerprint=fp)

        gt = _try_build_verified_gigatoken(tokenizer)
        if gt is not None and spec is not None and spec[0] == config.text_field and spec[1] is gt:
            _, _, valid_len, original_len, tok_offsets, tok_values = spec
            valid_texts = None
        else:
            valid_texts, original_len = _filter_non_empty_texts(dataset, config.text_field)
            valid_len = len(valid_texts)
            tok_offsets = tok_values = None

        if valid_len == 0:
            check_dropped_rows(original_len, 0, split_name, config)
            raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")

        check_dropped_rows(original_len, valid_len, split_name, config)

        if gt is not None:
            if tok_offsets is None or tok_values is None:
                tok_offsets, tok_values = _gigatoken_encode_flat(gt, valid_texts, num_proc)  # type: ignore[arg-type]
            native_batches = native_bfd_pack_flat(
                tok_offsets,
                tok_values,
                eos_id=eos_id,
                seq_length=seq_length,
                strategy=strategy,
                pack_batch_rows=PACK_BATCH_ROWS,
                num_threads=num_proc,
                schema=schema,
            )
            if native_batches is not None:
                batches = native_batches
            else:
                n_batches = (valid_len + PACK_BATCH_ROWS - 1) // PACK_BATCH_ROWS
                ranges = [(b * PACK_BATCH_ROWS, min((b + 1) * PACK_BATCH_ROWS, valid_len)) for b in range(n_batches)]
                contig_vals = np.ascontiguousarray(tok_values, dtype=np.int32)
                tok_mv = memoryview(contig_vals).cast("B")
                try:
                    # Single-threaded bitset packing + C bytes.join avoids GIL contention and NumPy view overhead.
                    batches = [
                        _pack_bfd_flat_batch(
                            tok_offsets,
                            contig_vals,
                            rs,
                            re,
                            eos_id=eos_id,
                            seq_length=seq_length,
                            strategy=strategy,
                            schema=schema,
                            tok_byte_view=tok_mv,
                        )
                        for rs, re in ranges
                    ]
                finally:
                    tok_mv.release()
        else:
            backend = tokenizer.backend_tokenizer

            def _process(texts: list[str]) -> pa.RecordBatch:
                seqs = _encode_text_batch(
                    backend, texts, eos_id=eos_id, add_eos=True, truncate=False, max_length=seq_length
                )
                return _pack_bfd_sequences(seqs, seq_length, strategy, schema)

            batches = _run_threaded_batches(
                valid_texts,  # type: ignore[arg-type]
                backend,
                batch_rows=PACK_BATCH_ROWS,
                num_proc=num_proc,
                worker_batch_fn=_process,
            )

        table = pa.Table.from_batches(batches, schema=schema)
    fp = fast_derived_fingerprint(
        dataset._fingerprint,
        getattr(tokenizer, "name_or_path", ""),
        len(tokenizer),
        eos_id,
        config.text_field,
        seq_length,
        strategy,
        split_name,
    )
    logger.info(f"[fused text tokenize+pack ({split_name})] Main (rank 0) completed")
    return Dataset(InMemoryTable(table), fingerprint=fp)
