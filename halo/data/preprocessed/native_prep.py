"""Native C99 + POSIX pthreads bridge for raw-text Parquet decoding, BPE tokenization, BFD packing, and Arrow writing."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import logging
import mmap
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import unicodedata
import weakref
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pyarrow as pa
from transformers import AutoTokenizer

from halo.data.preprocessed._ucd16_table import load_ucd16_tables
from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig
from halo.data.preprocessed.shard_index import write_stamped_sidecar
from halo.data.sources.paths import METADATA_FILE
from halo.env import env_flag

logger = logging.getLogger(__name__)

_NORM_NFC = 1
_MAX_NATIVE_SHARDS = 128

_PACKED_FEATURES_DICT = {
    "input_ids": {"feature": {"dtype": "int32", "_type": "Value"}, "_type": "List"},
    "seq_lengths": {"feature": {"dtype": "int32", "_type": "Value"}, "_type": "List"},
}
_PACKED_HF_META = {
    b"huggingface": json.dumps({"info": {"features": _PACKED_FEATURES_DICT}}, separators=(", ", ": ")).encode("utf-8")
}
_PACKED_SCHEMA = pa.schema(
    [("input_ids", pa.list_(pa.int32())), ("seq_lengths", pa.list_(pa.int32()))],
    metadata=_PACKED_HF_META,
)
_PACKED_SCHEMA_PLAIN = pa.schema([("input_ids", pa.list_(pa.int32())), ("seq_lengths", pa.list_(pa.int32()))])
_TOKENIZED_SCHEMA = pa.schema([("input_ids", pa.list_(pa.int32())), ("attention_mask", pa.list_(pa.int8()))])

_PARITY_PROBES = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)


def fast_parquet_fingerprint(path: str, columns: Sequence[str] | None, num_rows: int) -> str:
    """Sub-millisecond content-sensitive ``datasets.Dataset`` fingerprint avoiding multi-second table pickling."""
    h = hashlib.sha256()
    st = os.stat(path)
    h.update(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}|{st.st_ino}|{num_rows}".encode())
    if columns is not None:
        h.update(f"|{','.join(columns)}".encode())
    with open(path, "rb") as handle:
        head_sz = min(st.st_size, 4096)
        if head_sz > 0:
            h.update(handle.read(head_sz))
        if st.st_size > head_sz:
            handle.seek(max(head_sz, st.st_size - 4096))
            h.update(handle.read(4096))
    return h.hexdigest()[:16]


def fast_derived_fingerprint(*parts: object) -> str:
    """Fast deterministic 16-hex ``datasets.Dataset`` fingerprint from input fingerprint and config knobs."""
    h = hashlib.sha256()
    for part in parts:
        h.update(repr(part).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


class _PqPageDesc(ctypes.Structure):
    _fields_ = [
        ("dpos", ctypes.c_int64),
        ("csz", ctypes.c_int32),
        ("usz", ctypes.c_int32),
        ("ptype", ctypes.c_int32),
        ("enc", ctypes.c_int32),
        ("n_vals", ctypes.c_int32),
        ("codec", ctypes.c_int32),
        ("is_opt", ctypes.c_int32),
        ("rg_idx", ctypes.c_int32),
    ]


class _ArrowStrChunkOut(ctypes.Structure):
    _fields_ = [
        ("offs_ptr", ctypes.c_void_p),
        ("data_ptr", ctypes.c_void_p),
        ("n_rows", ctypes.c_int64),
        ("data_bytes", ctypes.c_int64),
        ("has_empty", ctypes.c_int32),
        ("err", ctypes.c_int32),
    ]


class _ArrowStrChunkIn(ctypes.Structure):
    _fields_ = [
        ("offs_ptr", ctypes.c_void_p),
        ("data_ptr", ctypes.c_void_p),
        ("n_rows", ctypes.c_int64),
        ("row_offset", ctypes.c_int64),
        ("is_large", ctypes.c_int32),
    ]


class _TokChunkOut(ctypes.Structure):
    _fields_ = [
        ("offs_ptr", ctypes.c_void_p),
        ("vals_ptr", ctypes.c_void_p),
        ("n_rows", ctypes.c_int64),
        ("n_toks", ctypes.c_int64),
        ("suspect_rows", ctypes.c_void_p),
        ("n_suspect", ctypes.c_int64),
        ("sus_win_bytes", ctypes.c_void_p),
        ("sus_win_offs", ctypes.c_void_p),
        ("sus_win_total", ctypes.c_int64),
        ("r_start", ctypes.c_int64),
        ("r_end", ctypes.c_int64),
        ("err", ctypes.c_int32),
    ]


class _PackedShardOut(ctypes.Structure):
    _fields_ = [
        ("ids_offs", ctypes.c_void_p),
        ("ids_vals", ctypes.c_void_p),
        ("lens_offs", ctypes.c_void_p),
        ("lens_vals", ctypes.c_void_p),
        ("n_bins", ctypes.c_int64),
        ("n_toks", ctypes.c_int64),
        ("n_pieces", ctypes.c_int64),
        ("err", ctypes.c_int32),
    ]


class _ArrowIpcTemplate(ctypes.Structure):
    _fields_ = [
        ("schema_msg", ctypes.c_void_p),
        ("rb_hdr_tmpl", ctypes.c_void_p),
        ("schema_msg_len", ctypes.c_int32),
        ("rb_hdr_len", ctypes.c_int32),
        ("body_align", ctypes.c_int32),
        ("off_body_length", ctypes.c_int32),
        ("off_rb_length", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
        ("off_node_len", ctypes.c_int32 * 4),
        ("off_buf_off", ctypes.c_int32 * 4),
        ("off_buf_len", ctypes.c_int32 * 4),
        ("off_null_buf_off", ctypes.c_int32 * 3),
        ("pad1", ctypes.c_int32),
    ]


class _ShardFpSample(ctypes.Structure):
    _fields_ = [
        ("n_bins", ctypes.c_int64),
        ("n_toks", ctypes.c_int64),
        ("n_pieces", ctypes.c_int64),
        ("n_io_head", ctypes.c_int32),
        ("n_io_tail", ctypes.c_int32),
        ("n_lo_head", ctypes.c_int32),
        ("n_lo_tail", ctypes.c_int32),
        ("n_iv_head", ctypes.c_int32),
        ("n_iv_tail", ctypes.c_int32),
        ("n_iv_stride", ctypes.c_int32),
        ("n_lv_head", ctypes.c_int32),
        ("n_lv_tail", ctypes.c_int32),
        ("n_lv_stride", ctypes.c_int32),
        ("io_head", ctypes.c_int32 * 32),
        ("io_tail", ctypes.c_int32 * 32),
        ("lo_head", ctypes.c_int32 * 32),
        ("lo_tail", ctypes.c_int32 * 32),
        ("iv_head", ctypes.c_int32 * 64),
        ("iv_tail", ctypes.c_int32 * 64),
        ("iv_stride", ctypes.c_int32 * 65),
        ("lv_head", ctypes.c_int32 * 64),
        ("lv_tail", ctypes.c_int32 * 64),
        ("lv_stride", ctypes.c_int32 * 65),
    ]


class _NativeMemOwner:
    """Owns a C heap pointer wrapped in ``pyarrow.foreign_buffer`` and releases it on GC."""

    __slots__ = ("_free", "_ptr")

    def __init__(self, ptr: int, free_fn: Any) -> None:
        self._ptr = ptr
        self._free = free_fn

    def __del__(self) -> None:
        ptr = self._ptr
        if ptr:
            self._ptr = 0
            self._free(ptr)


def _foreign_buf(ptr: int | None, nbytes: int, free_fn: Any) -> pa.Buffer:
    if not ptr:
        return pa.py_buffer(b"")
    owner = _NativeMemOwner(ptr, free_fn)
    return pa.foreign_buffer(ptr, nbytes, owner)


def _bind_prototypes(lib: ctypes.CDLL) -> None:
    lib.native_init_ucd.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.native_init_ucd.restype = None
    lib.native_free.argtypes = [ctypes.c_void_p]
    lib.native_free.restype = None

    if hasattr(lib, "pq_decode_text_chunks"):
        lib.pq_decode_text_chunks.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_PqPageDesc),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(_ArrowStrChunkOut),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.pq_decode_text_chunks.restype = ctypes.c_int32

    lib.bpe_load_json.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.bpe_load_json.restype = ctypes.c_void_p
    lib.bpe_free.argtypes = [ctypes.c_void_p]
    lib.bpe_free.restype = None
    lib.bpe_token_to_id.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
    lib.bpe_token_to_id.restype = ctypes.c_int32
    lib.bpe_encode_single.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.bpe_encode_single.restype = ctypes.c_int32

    if hasattr(lib, "bpe_tokenize_arrow_chunks"):
        lib.bpe_tokenize_arrow_chunks.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ArrowStrChunkIn),
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(_TokChunkOut),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.bpe_tokenize_arrow_chunks.restype = ctypes.c_int32

    if hasattr(lib, "pq_fused_tokenize_phase1"):
        lib.pq_fused_tokenize_phase1.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_PqPageDesc),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.pq_fused_tokenize_phase1.restype = ctypes.c_void_p
    if hasattr(lib, "fused_tok_get_suspect_windows"):
        lib.fused_tok_get_suspect_windows.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.fused_tok_get_suspect_windows.restype = ctypes.c_int32
        lib.fused_tok_get_suspect_doc.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.fused_tok_get_suspect_doc.restype = ctypes.c_int32
        lib.fused_tok_patch_row.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_int32,
        ]
        lib.fused_tok_patch_row.restype = ctypes.c_int32
        lib.fused_tok_free.argtypes = [ctypes.c_void_p]
        lib.fused_tok_free.restype = None

    if hasattr(lib, "pq_fused_pack_phase2"):
        lib.pq_fused_pack_phase2.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(_PackedShardOut),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.pq_fused_pack_phase2.restype = ctypes.c_int32

    if hasattr(lib, "pq_fused_pack_and_write_arrow"):
        lib.pq_fused_pack_and_write_arrow.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(_ArrowIpcTemplate),
            ctypes.POINTER(_ShardFpSample),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.pq_fused_pack_and_write_arrow.restype = ctypes.c_int32

    if hasattr(lib, "bfd_pack_flat_shards"):
        lib.bfd_pack_flat_shards.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(_PackedShardOut),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.bfd_pack_flat_shards.restype = ctypes.c_int32


_BASE_PARTS: tuple[tuple[str, str], ...] = (
    ("1", "-O1"),
    ("2A", "-O1"),
    ("2B", "-O1"),
    ("3A", "-O0"),
    ("3B", "-O0"),
    ("4A", "-O1"),
    ("4B", "-O1"),
    ("6", "-O1"),
)
_PROFILE_SPECS: dict[str, tuple[tuple[str, ...], tuple[tuple[str, str], ...]]] = {
    "full": (
        (),
        (
            *_BASE_PARTS,
            ("5Q", "-O1"),
            ("5O", "-O1"),
            ("5G", "-O1"),
            ("7", "-O1"),
            ("8A", "-O1"),
            ("8B", "-O0"),
            ("9", "-O1"),
            ("10", "-O1"),
            ("11", "-O1"),
        ),
    ),
    "fused_qwen3": (
        ("-DNP_DIALECT_ONLY", "-DNP_DIALECT_QWEN3"),
        (*_BASE_PARTS, ("5Q", "-O1"), ("7", "-O1"), ("8A", "-O1"), ("8B", "-O0")),
    ),
    "fused_o200k": (
        ("-DNP_DIALECT_ONLY", "-DNP_DIALECT_O200K"),
        (*_BASE_PARTS, ("5O", "-O1"), ("7", "-O1"), ("8A", "-O1"), ("8B", "-O0")),
    ),
    "fused_gemma4": (
        ("-DNP_DIALECT_ONLY", "-DNP_DIALECT_GEMMA4"),
        (*_BASE_PARTS, ("5G", "-O1"), ("7", "-O1"), ("8A", "-O1"), ("8B", "-O0")),
    ),
    "tok_qwen3": (
        ("-DNP_DIALECT_ONLY", "-DNP_DIALECT_QWEN3"),
        (*_BASE_PARTS, ("5Q", "-O1"), ("9", "-O1"), ("10", "-O1")),
    ),
    "tok_o200k": (
        ("-DNP_DIALECT_ONLY", "-DNP_DIALECT_O200K"),
        (*_BASE_PARTS, ("5O", "-O1"), ("9", "-O1"), ("10", "-O1")),
    ),
    "tok_gemma4": (
        ("-DNP_DIALECT_ONLY", "-DNP_DIALECT_GEMMA4"),
        (*_BASE_PARTS, ("5G", "-O1"), ("9", "-O1"), ("10", "-O1")),
    ),
}

_PEEK_QWEN3_SIG = b"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+"
_PEEK_O200K_SIG = b"[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+"


def _match_peek_dialect(buf: bytes) -> str | None:
    if _PEEK_QWEN3_SIG in buf:
        return "qwen3"
    if _PEEK_O200K_SIG in buf:
        return "o200k"
    if b'"MergedWithPrevious"' in buf and (b"\\u2581" in buf or b"\xe2\x96\x81" in buf):
        return "gemma4"
    return None


def peek_native_bpe_dialect(model_dir: str) -> str | None:
    """Sub-0.2ms peek of ``model_dir/tokenizer.json`` header to select a minimal dialect compile profile."""
    if not model_dir:
        return None
    tok_json = os.path.join(model_dir, "tokenizer.json")
    try:
        with open(tok_json, "rb") as handle:
            head = handle.read(65536)
            dialect = _match_peek_dialect(head)
            if dialect is not None or len(head) < 65536:
                return dialect
            # Models with large added_tokens lists (e.g. Mistral-Small-4, Nemotron-3.5, Muse-Spark)
            # place normalizer/pre_tokenizer between 64 KB and 512 KB.
            tail = handle.read(524288 - 65536)
    except OSError:
        return None
    return _match_peek_dialect(head[-256:] + tail)


def _native_env_enabled() -> bool:
    return env_flag("HALO_NATIVE_DATA_PREP", default=True)


def _compile_one_part(
    part_id: str, opt_flag: str, extra_defs: tuple[str, ...], src_path: str, obj_path: str
) -> tuple[int, str]:
    cmd = [
        "gcc",
        opt_flag,
        "-fPIC",
        "-fno-asynchronous-unwind-tables",
        "-pipe",
        "-DNP_SPLIT_BUILD",
        *extra_defs,
        f"-DNP_PART_{part_id}",
        "-c",
        "-o",
        obj_path,
        src_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode, proc.stderr


def _compile_native_lib(profile: str = "full") -> ctypes.CDLL | None:
    if sys.platform != "linux" or not _native_env_enabled():
        return None
    spec = _PROFILE_SPECS.get(profile)
    if spec is None:
        return None
    extra_defs, parts = spec
    src_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_native_prep.c")
    if not os.path.isfile(src_path):
        return None
    try:
        try:
            avail_cpus = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            avail_cpus = os.cpu_count() or 1
        workers = max(1, min(len(parts), avail_cpus))
        with tempfile.TemporaryDirectory(prefix=f"halo_native_prep_{profile}_") as build_dir:
            obj_paths = [os.path.join(build_dir, f"p{pid}.o") for pid, _ in parts]
            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [
                        pool.submit(_compile_one_part, pid, opt, extra_defs, src_path, obj)
                        for (pid, opt), obj in zip(parts, obj_paths, strict=True)
                    ]
                    results = [fut.result() for fut in futures]
            else:
                results = [
                    _compile_one_part(pid, opt, extra_defs, src_path, obj)
                    for (pid, opt), obj in zip(parts, obj_paths, strict=True)
                ]
            for rc, err in results:
                if rc != 0:
                    logger.debug("Skipping native data-prep C99 compile (gcc rc=%d): %s", rc, err[:400])
                    return None

            so_path = os.path.join(build_dir, f"halo_native_prep_{profile}.so")
            lib: ctypes.CDLL | None = None
            for linker in ("ld.gold", "ld"):
                if shutil.which(linker) is None:
                    continue
                ld_proc = subprocess.run(
                    [linker, "-shared", "-o", so_path, *obj_paths],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if ld_proc.returncode == 0:
                    with contextlib.suppress(OSError):
                        lib = ctypes.CDLL(so_path)
                    if lib is not None:
                        break
            if lib is None:
                gcc_link = subprocess.run(
                    ["gcc", "-shared", "-pthread", "-o", so_path, *obj_paths],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if gcc_link.returncode != 0:
                    logger.debug("Skipping native data-prep link (gcc rc=%d): %s", gcc_link.returncode, gcc_link.stderr[:400])
                    return None
                lib = ctypes.CDLL(so_path)

            _bind_prototypes(lib)
            idx_bytes, page_bytes = load_ucd16_tables()
            lib.native_init_ucd(idx_bytes, page_bytes, len(page_bytes) // 128)
            return lib
    except (OSError, ValueError, RuntimeError) as exc:
        logger.debug("Native data-prep engine unavailable (%s: %s)", type(exc).__name__, exc)
        return None


_native_lib_lock = threading.Lock()
_native_lib_cache: dict[str, ctypes.CDLL | None] = {}
_native_lib_attempted: bool = False
_native_lib: ctypes.CDLL | None = None


def get_native_lib(profile: str = "full") -> ctypes.CDLL | None:
    """Return the loaded C99 native preparation shared library for ``profile`` when enabled and available."""
    global _native_lib, _native_lib_attempted
    if not _native_env_enabled():
        return None
    if profile == "full" and _native_lib_attempted:
        return _native_lib
    if profile in _native_lib_cache:
        return _native_lib_cache[profile]
    with _native_lib_lock:
        if profile == "full" and _native_lib_attempted:
            return _native_lib
        if profile not in _native_lib_cache:
            # If the full library is already compiled, every specialized profile is a strict subset of it.
            if profile != "full" and _native_lib_attempted and _native_lib is not None:
                _native_lib_cache[profile] = _native_lib
            else:
                compiled = _compile_native_lib(profile)
                _native_lib_cache[profile] = compiled
                if profile == "full":
                    _native_lib = compiled
                    _native_lib_attempted = True
        return _native_lib_cache[profile]


def get_native_lib_with_symbol(symbol: str, fallback_profile: str = "full") -> ctypes.CDLL | None:
    """Reuse any already-compiled native profile exposing ``symbol`` before compiling ``fallback_profile``."""
    if not _native_env_enabled():
        return None
    with _native_lib_lock:
        full_lib = _native_lib if _native_lib_attempted else None
        cached_libs = tuple(_native_lib_cache.values())
    if full_lib is not None and hasattr(full_lib, symbol):
        return full_lib
    for cached in cached_libs:
        if cached is not None and hasattr(cached, symbol):
            return cached
    return get_native_lib(fallback_profile)


class NativeBpeModel:
    """RAII wrapper around a compiled C99 ``BpeModel`` handle."""

    __slots__ = ("_lib", "_ptr", "norm_kind", "pretok_kind", "tokenizer_json_path", "vocab_size")

    def __init__(
        self,
        lib: ctypes.CDLL,
        ptr: int,
        vocab_size: int,
        pretok_kind: int,
        norm_kind: int,
        tokenizer_json_path: str,
    ) -> None:
        self._lib = lib
        self._ptr = ptr
        self.vocab_size = vocab_size
        self.pretok_kind = pretok_kind
        self.norm_kind = norm_kind
        self.tokenizer_json_path = tokenizer_json_path

    def token_to_id(self, token: str | None) -> int | None:
        if not token or not self._ptr:
            return None
        raw = token.encode("utf-8")
        tid = int(self._lib.bpe_token_to_id(self._ptr, raw, len(raw)))
        return tid if tid >= 0 else None

    def encode_single(self, text: str) -> list[int]:
        if not self._ptr:
            raise RuntimeError("NativeBpeModel is closed.")
        s = unicodedata.normalize("NFC", text) if self.norm_kind == _NORM_NFC else text
        raw = s.encode("utf-8", errors="surrogateescape")
        out_ptr = ctypes.c_void_p(0)
        out_len = ctypes.c_int32(0)
        rc = self._lib.bpe_encode_single(self._ptr, raw, len(raw), ctypes.byref(out_ptr), ctypes.byref(out_len))
        if rc != 0:
            raise RuntimeError(f"native bpe_encode_single failed with rc={rc}")
        n = out_len.value
        try:
            if n <= 0 or not out_ptr.value:
                return []
            return np.ctypeslib.as_array((ctypes.c_int32 * n).from_address(out_ptr.value)).tolist()
        finally:
            if out_ptr.value:
                self._lib.native_free(out_ptr)

    def __del__(self, _suppress: Any = contextlib.suppress) -> None:
        ptr = getattr(self, "_ptr", 0)
        if ptr:
            self._ptr = 0
            with _suppress(Exception):
                self._lib.bpe_free(ptr)


def load_native_bpe_model(
    model_dir: str,
    num_threads: int = 16,
    *,
    mode: str = "tok",
    lib_profile: str | None = None,
) -> NativeBpeModel | None:
    """Load ``model_dir/tokenizer.json`` into the C99 BPE engine when its normalizer/pretokenizer are supported."""
    if not model_dir or not _native_env_enabled():
        return None
    tok_json = os.path.join(model_dir, "tokenizer.json")
    if not os.path.isfile(tok_json):
        return None
    profile = lib_profile
    if profile is None:
        if _native_lib_attempted and _native_lib is not None:
            profile = "full"
        else:
            dialect = peek_native_bpe_dialect(model_dir)
            profile = f"{mode}_{dialect}" if dialect is not None and mode in ("fused", "tok") else "full"
    lib = get_native_lib(profile)
    if lib is None:
        return None
    vs = ctypes.c_int32(0)
    pk = ctypes.c_int32(0)
    nk = ctypes.c_int32(0)
    tok_bytes = os.fsencode(tok_json)
    n_thr = max(1, min(int(num_threads), 32))
    ptr = lib.bpe_load_json(tok_bytes, n_thr, ctypes.byref(vs), ctypes.byref(pk), ctypes.byref(nk))
    if not ptr and profile != "full":
        lib = get_native_lib("full")
        if lib is None:
            return None
        ptr = lib.bpe_load_json(tok_bytes, n_thr, ctypes.byref(vs), ctypes.byref(pk), ctypes.byref(nk))
    if not ptr:
        return None
    return NativeBpeModel(lib, int(ptr), vs.value, pk.value, nk.value, tok_json)


def _extract_special_token_str(raw: Any) -> str | None:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, dict):
        content = raw.get("content")
        if isinstance(content, str):
            return content
    return None


def _rebuild_fast_native_tokenizer(
    model_dir: str,
    trust_remote_code: bool,
    pad_token: str | None,
    eos_token: str | None,
    bos_token: str | None,
) -> Any:
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=trust_remote_code, local_files_only=True)
    if pad_token:
        tok.pad_token = pad_token
    if eos_token:
        tok.eos_token = eos_token
    if bos_token:
        tok.bos_token = bos_token
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


class FastNativeTextTokenizer:
    """Zero-wait native-backed text tokenizer that lazily hydrates ``AutoTokenizer`` only on fallback or metadata."""

    def __init__(
        self,
        model_dir: str,
        native_model: NativeBpeModel,
        *,
        trust_remote_code: bool,
        hf_config: Any,
        eos_token: str | None,
        eos_token_id: int | None,
        pad_token: str | None,
        pad_token_id: int | None,
        bos_token: str | None,
        bos_token_id: int | None,
    ) -> None:
        self._model_dir = model_dir
        self._native_model = native_model
        self._trust_remote_code = trust_remote_code
        self._hf_config = hf_config
        self._hydrated: Any = None
        self.name_or_path = model_dir
        self.split_special_tokens = False
        self.chat_template: str | None = None
        self._eos_token = eos_token
        self._eos_token_id = eos_token_id
        self._pad_token = pad_token
        self._pad_token_id = pad_token_id
        self._bos_token = bos_token
        self._bos_token_id = bos_token_id

    @property
    def eos_token(self) -> str | None:
        return self._hydrated.eos_token if self._hydrated is not None else self._eos_token

    @eos_token.setter
    def eos_token(self, value: str | None) -> None:
        self._eos_token = value
        self._eos_token_id = self._native_model.token_to_id(value)
        if self._hydrated is not None:
            self._hydrated.eos_token = value

    @property
    def eos_token_id(self) -> int | None:
        return self._hydrated.eos_token_id if self._hydrated is not None else self._eos_token_id

    @property
    def pad_token(self) -> str | None:
        return self._hydrated.pad_token if self._hydrated is not None else self._pad_token

    @pad_token.setter
    def pad_token(self, value: str | None) -> None:
        self._pad_token = value
        self._pad_token_id = self._native_model.token_to_id(value)
        if self._hydrated is not None:
            self._hydrated.pad_token = value

    @property
    def pad_token_id(self) -> int | None:
        return self._hydrated.pad_token_id if self._hydrated is not None else self._pad_token_id

    @property
    def bos_token(self) -> str | None:
        return self._hydrated.bos_token if self._hydrated is not None else self._bos_token

    @bos_token.setter
    def bos_token(self, value: str | None) -> None:
        self._bos_token = value
        self._bos_token_id = self._native_model.token_to_id(value)
        if self._hydrated is not None:
            self._hydrated.bos_token = value

    @property
    def bos_token_id(self) -> int | None:
        return self._hydrated.bos_token_id if self._hydrated is not None else self._bos_token_id

    def _hydrate(self) -> Any:
        if self._hydrated is None:
            load_kwargs: dict[str, Any] = {"trust_remote_code": self._trust_remote_code, "local_files_only": True}
            if self._hf_config is not None:
                load_kwargs["config"] = self._hf_config
            tok = AutoTokenizer.from_pretrained(self._model_dir, **load_kwargs)
            if self._pad_token is not None:
                tok.pad_token = self._pad_token
            if self._eos_token is not None:
                tok.eos_token = self._eos_token
            if self._bos_token is not None:
                tok.bos_token = self._bos_token
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            self._hydrated = tok
        return self._hydrated

    def __len__(self) -> int:
        if self._hydrated is not None:
            return len(self._hydrated)
        return self._native_model.vocab_size

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._hydrate()(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._hydrate(), name)

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _rebuild_fast_native_tokenizer,
            (self._model_dir, self._trust_remote_code, self._pad_token, self._eos_token, self._bos_token),
        )


def try_load_fast_native_tokenizer(
    config: PreprocessingConfig,
    *,
    hf_config: Any = None,
    num_threads: int = 16,
    mode: str = "tok",
    lib_profile: str | None = None,
) -> FastNativeTextTokenizer | None:
    """Build a ``FastNativeTextTokenizer`` for local ``mode='text'`` configs backed by a supported ``tokenizer.json``."""
    if (
        config.is_vlm
        or config.mode != "text"
        or config.tokenizer_backend != "hf"
        or config.train_on_completions_only
        or config.chat_template
        or not os.path.isdir(config.model_name_or_path)
    ):
        return None
    cfg_path = os.path.join(config.model_name_or_path, "tokenizer_config.json")
    if not os.path.isfile(cfg_path):
        return None
    try:
        with open(cfg_path, encoding="utf-8") as handle:
            tok_cfg = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(tok_cfg, dict) or tok_cfg.get("split_special_tokens", False):
        return None

    special_map: dict[str, Any] = {}
    stm_path = os.path.join(config.model_name_or_path, "special_tokens_map.json")
    if os.path.isfile(stm_path):
        try:
            with open(stm_path, encoding="utf-8") as handle:
                loaded_stm = json.load(handle)
        except (OSError, ValueError):
            return None
        if not isinstance(loaded_stm, dict):
            return None
        special_map = loaded_stm

    def _resolve_special(override: str | None, key: str) -> tuple[bool, str | None]:
        if override:
            return True, override
        raw = tok_cfg.get(key)
        if raw is None:
            raw = special_map.get(key)
        if raw is None:
            return True, None
        extracted = _extract_special_token_str(raw)
        if extracted is None:
            return False, None
        return True, extracted

    ok_eos, eos_str = _resolve_special(config.eos_token, "eos_token")
    ok_pad, pad_raw = _resolve_special(config.pad_token, "pad_token")
    ok_bos, bos_str = _resolve_special(config.bos_token, "bos_token")
    if not (ok_eos and ok_pad and ok_bos):
        return None
    pad_str = pad_raw or eos_str

    native_model = load_native_bpe_model(
        config.model_name_or_path, num_threads=num_threads, mode=mode, lib_profile=lib_profile
    )
    if native_model is None:
        return None

    # Refuse if tokenizer_config declares added tokens beyond tokenizer.json's vocab_size.
    added_dec = tok_cfg.get("added_tokens_decoder")
    if isinstance(added_dec, dict):
        for raw_id in added_dec:
            try:
                if int(raw_id) >= native_model.vocab_size:
                    return None
            except ValueError:
                return None

    eos_id = native_model.token_to_id(eos_str) if eos_str else None
    pad_id = native_model.token_to_id(pad_str) if pad_str else None
    bos_id = native_model.token_to_id(bos_str) if bos_str else None
    if eos_str and eos_id is None:
        return None
    if pad_str and pad_id is None:
        return None
    if bos_str and bos_id is None:
        return None

    return FastNativeTextTokenizer(
        config.model_name_or_path,
        native_model,
        trust_remote_code=config.trust_remote_code,
        hf_config=hf_config,
        eos_token=eos_str,
        eos_token_id=eos_id,
        pad_token=pad_str,
        pad_token_id=pad_id,
        bos_token=bos_str,
        bos_token_id=bos_id,
    )


_verified_native_bpe_cache: weakref.WeakKeyDictionary[object, NativeBpeModel | None] = weakref.WeakKeyDictionary()


def get_native_bpe_model(tokenizer: object, num_threads: int = 16) -> NativeBpeModel | None:
    """Return a verified ``NativeBpeModel`` for ``tokenizer`` (instant for ``FastNativeTextTokenizer``)."""
    if not _native_env_enabled():
        return None
    if type(tokenizer) is FastNativeTextTokenizer:
        return tokenizer._native_model
    if getattr(tokenizer, "split_special_tokens", False):
        return None

    key = (
        object.__getattribute__(tokenizer, "_wrapped")
        if type(tokenizer).__name__ == "GigatokenTokenizerProxy"
        else tokenizer
    )
    sentinel = object()
    cached = _verified_native_bpe_cache.get(key, sentinel)
    if cached is not sentinel:
        return cached  # type: ignore[return-value]

    name_or_path = getattr(key, "name_or_path", "")
    model = load_native_bpe_model(name_or_path, num_threads=num_threads) if name_or_path else None
    if model is None:
        with contextlib.suppress(TypeError):
            _verified_native_bpe_cache[key] = None
        return None

    try:
        if len(key) != model.vocab_size:  # type: ignore[arg-type]
            _verified_native_bpe_cache[key] = None
            return None
        backend = getattr(key, "backend_tokenizer", None)
        if backend is None or not hasattr(backend, "encode_batch_fast"):
            _verified_native_bpe_cache[key] = None
            return None
        saved_pad = backend.padding
        saved_trunc = backend.truncation
        backend.no_padding()
        backend.no_truncation()
        try:
            probes = list(_PARITY_PROBES)
            specials = [t for t in getattr(key, "all_special_tokens", ()) if isinstance(t, str) and t]
            if specials:
                probes.append(" ".join(specials[:8]))
            hf_ids = [enc.ids for enc in backend.encode_batch_fast(probes, add_special_tokens=False)]
        finally:
            if saved_pad is not None:
                backend.enable_padding(**saved_pad)
            if saved_trunc is not None:
                backend.enable_truncation(**saved_trunc)
        native_ids = [model.encode_single(p) for p in probes]
        if native_ids != hf_ids:
            _verified_native_bpe_cache[key] = None
            return None
        _verified_native_bpe_cache[key] = model
        return model
    except (OSError, ValueError, RuntimeError, TypeError):
        with contextlib.suppress(TypeError):
            _verified_native_bpe_cache[key] = None
        return None


def native_decode_parquet_pages(
    mm_addr: int,
    pages: Sequence[tuple[int, int, int, int, int, int, int, int, int]],
    num_row_groups: int,
    expected_rows: int,
    target_type: pa.DataType,
    num_threads: int,
) -> pa.ChunkedArray | None:
    """Decode pre-parsed Parquet string/large_string column pages in C99 pthreads into zero-copy Arrow chunks."""
    lib = get_native_lib_with_symbol("pq_decode_text_chunks")
    if lib is None or num_threads < 1 or not pages:
        return None
    is_large = pa.types.is_large_string(target_type)
    n_threads = max(1, min(int(num_threads), _MAX_NATIVE_SHARDS))
    c_pages = (_PqPageDesc * len(pages))(*(_PqPageDesc(*p) for p in pages))
    chunks_out = (_ArrowStrChunkOut * n_threads)()
    n_out = ctypes.c_int32(0)
    rc = lib.pq_decode_text_chunks(
        mm_addr,
        c_pages,
        len(pages),
        num_row_groups,
        1 if is_large else 0,
        n_threads,
        chunks_out,
        ctypes.byref(n_out),
    )
    if rc != 0 or n_out.value <= 0:
        return None

    arr_type = pa.large_string() if is_large else pa.string()
    off_width = 8 if is_large else 4
    arrays: list[pa.Array] = []
    total_rows = 0
    for i in range(n_out.value):
        ch = chunks_out[i]
        if ch.n_rows <= 0:
            if ch.offs_ptr:
                lib.native_free(ch.offs_ptr)
            if ch.data_ptr:
                lib.native_free(ch.data_ptr)
            continue
        offs_buf = _foreign_buf(ch.offs_ptr, (ch.n_rows + 1) * off_width, lib.native_free)
        data_buf = _foreign_buf(ch.data_ptr, ch.data_bytes, lib.native_free)
        arrays.append(pa.Array.from_buffers(arr_type, ch.n_rows, [None, offs_buf, data_buf]))
        total_rows += ch.n_rows
    if total_rows != expected_rows:
        return None
    return pa.chunked_array(arrays, type=arr_type)


def native_tokenize_arrow_column(
    model: NativeBpeModel,
    col: pa.ChunkedArray | pa.Array,
    *,
    eos_id: int | None,
    add_eos: bool,
    truncate: bool,
    max_length: int,
    num_threads: int,
) -> pa.Table | None:
    """Tokenize a non-null Arrow string/large_string column in C99 pthreads -> ``(input_ids, attention_mask)``."""
    lib = (
        model._lib
        if hasattr(model._lib, "bpe_tokenize_arrow_chunks")
        else get_native_lib_with_symbol("bpe_tokenize_arrow_chunks")
    )
    if lib is None or not model._ptr:
        return None
    chunks = list(col.chunks) if isinstance(col, pa.ChunkedArray) else [col]
    in_descs: list[_ArrowStrChunkIn] = []
    keep_alive: list[Any] = []
    total_rows = 0
    for arr in chunks:
        if len(arr) == 0:
            continue
        if arr.null_count > 0 or not (pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type)):
            return None
        bufs = arr.buffers()
        if bufs[1] is None:
            return None
        data_addr = bufs[2].address if bufs[2] is not None else 0
        is_large = 1 if pa.types.is_large_string(arr.type) else 0
        in_descs.append(_ArrowStrChunkIn(bufs[1].address, data_addr, len(arr), arr.offset, is_large))
        keep_alive.append(bufs)
        total_rows += len(arr)

    if total_rows == 0:
        return pa.Table.from_batches([], schema=_TOKENIZED_SCHEMA)

    n_threads = max(1, min(int(num_threads), _MAX_NATIVE_SHARDS))
    c_in = (_ArrowStrChunkIn * len(in_descs))(*in_descs)
    outs = (_TokChunkOut * n_threads)()
    n_out = ctypes.c_int32(0)
    rc = lib.bpe_tokenize_arrow_chunks(
        model._ptr,
        c_in,
        len(in_descs),
        total_rows,
        int(eos_id) if eos_id is not None else 0,
        1 if add_eos else 0,
        1 if truncate else 0,
        int(max_length),
        n_threads,
        outs,
        ctypes.byref(n_out),
    )
    del keep_alive
    if rc != 0 or n_out.value <= 0:
        return None

    # Single-call batched NFC check over C-extracted '\n'-delimited non-ASCII windows (~0.05ms when already NFC).
    patches_by_chunk: dict[int, dict[int, list[int]]] = {}
    cap_len = (max_length - 1 if add_eos else max_length) if truncate else None

    for w in range(n_out.value):
        ch = outs[w]
        try:
            if model.norm_kind == _NORM_NFC and ch.n_suspect > 0 and ch.suspect_rows:
                wbytes = (
                    ctypes.string_at(ch.sus_win_bytes, ch.sus_win_total)
                    if ch.sus_win_bytes and ch.sus_win_total > 0
                    else b""
                )
                all_win = wbytes.decode("utf-8", errors="surrogateescape")
                if not unicodedata.is_normalized("NFC", all_win):
                    sus_arr = np.ctypeslib.as_array((ctypes.c_int64 * ch.n_suspect).from_address(ch.suspect_rows))
                    woff_arr = (
                        np.ctypeslib.as_array((ctypes.c_int32 * (ch.n_suspect + 1)).from_address(ch.sus_win_offs))
                        if ch.sus_win_offs
                        else None
                    )
                    span_start, span_end = int(ch.r_start), int(ch.r_end)
                    need_remap = ch.n_rows != (span_end - span_start)
                    kept_pos_map: dict[int, int] | None = None
                    for idx_s, gr in enumerate(sus_arr.tolist()):
                        if woff_arr is not None:
                            w_slice = wbytes[int(woff_arr[idx_s]) : int(woff_arr[idx_s + 1])]
                            if unicodedata.is_normalized("NFC", w_slice.decode("utf-8", errors="surrogateescape")):
                                continue
                        raw_text = col[gr].as_py()
                        if isinstance(raw_text, str) and not unicodedata.is_normalized("NFC", raw_text):
                            ids = model.encode_single(raw_text)
                            if cap_len is not None and len(ids) > cap_len:
                                ids = ids[:cap_len]
                            if add_eos and eos_id is not None:
                                ids.append(eos_id)
                            if need_remap:
                                if kept_pos_map is None:
                                    kept_pos_map = {}
                                    kpos = 0
                                    for ridx in range(span_start, span_end):
                                        txt = col[ridx].as_py()
                                        if isinstance(txt, str) and txt:
                                            kept_pos_map[ridx] = kpos
                                            kpos += 1
                                local_r = kept_pos_map.get(gr)
                                if local_r is not None:
                                    patches_by_chunk.setdefault(w, {})[local_r] = ids
                            else:
                                patches_by_chunk.setdefault(w, {})[gr - span_start] = ids
        finally:
            if ch.suspect_rows:
                lib.native_free(ch.suspect_rows)
                ch.suspect_rows = 0
            if ch.sus_win_bytes:
                lib.native_free(ch.sus_win_bytes)
                ch.sus_win_bytes = 0
            if ch.sus_win_offs:
                lib.native_free(ch.sus_win_offs)
                ch.sus_win_offs = 0

    max_toks = max((outs[w].n_toks for w in range(n_out.value)), default=0)
    ones_buf = np.ones(max(1, max_toks), dtype=np.int8)
    ones_pa = pa.py_buffer(ones_buf)

    batches: list[pa.RecordBatch] = []
    for w in range(n_out.value):
        ch = outs[w]
        if ch.n_rows <= 0:
            if ch.offs_ptr:
                lib.native_free(ch.offs_ptr)
            if ch.vals_ptr:
                lib.native_free(ch.vals_ptr)
            continue
        if w in patches_by_chunk:
            offs_np = np.ctypeslib.as_array((ctypes.c_int32 * (ch.n_rows + 1)).from_address(ch.offs_ptr))
            vals_np = np.ctypeslib.as_array((ctypes.c_int32 * max(1, ch.n_toks)).from_address(ch.vals_ptr))
            patch_map = patches_by_chunk[w]
            new_parts: list[np.ndarray] = []
            new_offs = np.empty(ch.n_rows + 1, dtype=np.int32)
            new_offs[0] = 0
            pos = 0
            overflow = False
            for r in range(ch.n_rows):
                if r in patch_map:
                    arr_r = np.asarray(patch_map[r], dtype=np.int32)
                else:
                    arr_r = vals_np[offs_np[r] : offs_np[r + 1]]
                new_parts.append(arr_r)
                pos += len(arr_r)
                if pos >= 0x7FFFFFFF:
                    overflow = True
                    break
                new_offs[r + 1] = pos
            if overflow:
                lib.native_free(ch.offs_ptr)
                lib.native_free(ch.vals_ptr)
                for w2 in range(w + 1, n_out.value):
                    rem = outs[w2]
                    if rem.offs_ptr:
                        lib.native_free(rem.offs_ptr)
                    if rem.vals_ptr:
                        lib.native_free(rem.vals_ptr)
                return None
            flat_new = np.concatenate(new_parts) if new_parts else np.empty(0, dtype=np.int32)
            lib.native_free(ch.offs_ptr)
            lib.native_free(ch.vals_ptr)
            pa_offs = pa.array(new_offs)
            pa_ids = pa.ListArray.from_arrays(pa_offs, pa.array(flat_new))
            mask_arr = (
                pa.Array.from_buffers(pa.int8(), pos, [None, ones_pa])
                if pos <= len(ones_buf)
                else pa.array(np.ones(pos, dtype=np.int8))
            )
            pa_mask = pa.ListArray.from_arrays(pa_offs, mask_arr)
            batches.append(pa.RecordBatch.from_arrays([pa_ids, pa_mask], schema=_TOKENIZED_SCHEMA))
        else:
            offs_buf = _foreign_buf(ch.offs_ptr, (ch.n_rows + 1) * 4, lib.native_free)
            vals_buf = _foreign_buf(ch.vals_ptr, ch.n_toks * 4, lib.native_free)
            pa_offs = pa.Array.from_buffers(pa.int32(), ch.n_rows + 1, [None, offs_buf])
            pa_vals = pa.Array.from_buffers(pa.int32(), ch.n_toks, [None, vals_buf])
            pa_ids = pa.ListArray.from_arrays(pa_offs, pa_vals)
            pa_mask = pa.ListArray.from_arrays(pa_offs, pa.Array.from_buffers(pa.int8(), ch.n_toks, [None, ones_pa]))
            batches.append(pa.RecordBatch.from_arrays([pa_ids, pa_mask], schema=_TOKENIZED_SCHEMA))

    return pa.Table.from_batches(batches, schema=_TOKENIZED_SCHEMA)


def _shards_to_record_batches(
    lib: ctypes.CDLL, shards: Any, n_shards: int, schema: pa.Schema = _PACKED_SCHEMA_PLAIN
) -> list[pa.RecordBatch]:
    batches: list[pa.RecordBatch] = []
    for i in range(n_shards):
        sh = shards[i]
        if sh.n_bins <= 0:
            for ptr in (sh.ids_offs, sh.ids_vals, sh.lens_offs, sh.lens_vals):
                if ptr:
                    lib.native_free(ptr)
            continue
        io_buf = _foreign_buf(sh.ids_offs, (sh.n_bins + 1) * 4, lib.native_free)
        iv_buf = _foreign_buf(sh.ids_vals, sh.n_toks * 4, lib.native_free)
        lo_buf = _foreign_buf(sh.lens_offs, (sh.n_bins + 1) * 4, lib.native_free)
        lv_buf = _foreign_buf(sh.lens_vals, sh.n_pieces * 4, lib.native_free)
        pa_ids = pa.ListArray.from_arrays(
            pa.Array.from_buffers(pa.int32(), sh.n_bins + 1, [None, io_buf]),
            pa.Array.from_buffers(pa.int32(), sh.n_toks, [None, iv_buf]),
        )
        pa_lens = pa.ListArray.from_arrays(
            pa.Array.from_buffers(pa.int32(), sh.n_bins + 1, [None, lo_buf]),
            pa.Array.from_buffers(pa.int32(), sh.n_pieces, [None, lv_buf]),
        )
        batches.append(pa.RecordBatch.from_arrays([pa_ids, pa_lens], schema=schema))
    return batches


def native_bfd_pack_flat(
    tok_offsets: np.ndarray,
    tok_values: np.ndarray,
    *,
    eos_id: int,
    seq_length: int,
    strategy: str,
    pack_batch_rows: int,
    num_threads: int,
    schema: pa.Schema = _PACKED_SCHEMA_PLAIN,
) -> list[pa.RecordBatch] | None:
    """16-thread C99 hardware-bitmask BFD packer directly over flat ``(tok_offsets[int64], tok_values[int32])``."""
    lib = get_native_lib_with_symbol("bfd_pack_flat_shards")
    if lib is None or strategy not in ("bfd", "bfd_split"):
        return None
    n_rows = len(tok_offsets) - 1
    if n_rows <= 0:
        return []
    offs_c = np.ascontiguousarray(tok_offsets, dtype=np.int64)
    vals_c = np.ascontiguousarray(tok_values, dtype=np.int32)
    n_threads = max(1, min(int(num_threads), _MAX_NATIVE_SHARDS))
    shards = (_PackedShardOut * n_threads)()
    n_shards = ctypes.c_int32(0)
    rc = lib.bfd_pack_flat_shards(
        int(offs_c.ctypes.data),
        int(vals_c.ctypes.data),
        n_rows,
        int(eos_id),
        int(seq_length),
        0 if strategy == "bfd" else 1,
        int(pack_batch_rows),
        n_threads,
        shards,
        ctypes.byref(n_shards),
    )
    if rc != 0:
        return None
    return _shards_to_record_batches(lib, shards, n_shards.value, schema=schema)


def _check_and_patch_fused_nfc(lib: ctypes.CDLL, tok_handle: int, model: NativeBpeModel, ns: int) -> bool:
    """Single-call batched NFC check over C-extracted '\n'-delimited non-ASCII windows; patches only non-NFC docs."""
    gidx = (ctypes.c_int64 * ns)()
    woffs = (ctypes.c_int32 * (ns + 1))()
    wptr = ctypes.c_void_p(0)
    wtotal = ctypes.c_int64(0)
    if lib.fused_tok_get_suspect_windows(tok_handle, gidx, woffs, ctypes.byref(wptr), ctypes.byref(wtotal)) != 0:
        return False
    try:
        wbytes = ctypes.string_at(wptr.value, wtotal.value) if wptr.value and wtotal.value > 0 else b""
    finally:
        if wptr.value:
            lib.native_free(wptr)
    if unicodedata.is_normalized("NFC", wbytes.decode("utf-8", errors="surrogateescape")):
        return True
    for i in range(ns):
        win = wbytes[woffs[i] : woffs[i + 1]].decode("utf-8", errors="surrogateescape")
        if not unicodedata.is_normalized("NFC", win):
            dptr = ctypes.c_void_p(0)
            dlen = ctypes.c_int32(0)
            if lib.fused_tok_get_suspect_doc(tok_handle, i, ctypes.byref(dptr), ctypes.byref(dlen)) != 0:
                return False
            full = ctypes.string_at(dptr.value, dlen.value).decode("utf-8", errors="surrogateescape")
            norm_bytes = unicodedata.normalize("NFC", full).encode("utf-8", errors="surrogateescape")
            if lib.fused_tok_patch_row(tok_handle, model._ptr, gidx[i], norm_bytes, len(norm_bytes)) != 0:
                return False
    return True


def native_fused_parquet_tokenize_and_pack(
    pq_path: str,
    pages: Sequence[tuple[int, int, int, int, int, int, int, int, int]],
    num_row_groups: int,
    model: NativeBpeModel,
    *,
    eos_id: int,
    seq_length: int,
    strategy: str,
    pack_batch_rows: int,
    num_threads: int,
) -> tuple[list[pa.RecordBatch], int, int] | None:
    """Fused C99 Parquet Snappy/PLAIN/DICT -> L3-hot BPE -> batched NFC check -> 16-shard BFD pack."""
    lib = (
        model._lib
        if hasattr(model._lib, "pq_fused_tokenize_phase1")
        else get_native_lib_with_symbol("pq_fused_tokenize_phase1")
    )
    if lib is None or not model._ptr or not pages or strategy not in ("bfd", "bfd_split"):
        return None

    c_pages = (_PqPageDesc * len(pages))(*(_PqPageDesc(*p) for p in pages))
    n_threads = max(1, min(int(num_threads), _MAX_NATIVE_SHARDS))
    with open(pq_path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        mm_arr = np.frombuffer(mm, dtype=np.uint8)
        try:
            mm_addr = int(mm_arr.ctypes.data)
            tot_valid = ctypes.c_int64(0)
            tot_orig = ctypes.c_int64(0)
            n_suspect = ctypes.c_int64(0)
            tok_handle = lib.pq_fused_tokenize_phase1(
                mm_addr,
                c_pages,
                len(pages),
                num_row_groups,
                model._ptr,
                n_threads,
                ctypes.byref(tot_valid),
                ctypes.byref(tot_orig),
                ctypes.byref(n_suspect),
            )
        finally:
            del mm_arr
        if not tok_handle:
            return None

        try:
            if (
                model.norm_kind == _NORM_NFC
                and n_suspect.value > 0
                and not _check_and_patch_fused_nfc(lib, tok_handle, model, int(n_suspect.value))
            ):
                return None

            if tot_valid.value == 0:
                return [], int(tot_orig.value), 0

            shards = (_PackedShardOut * n_threads)()
            n_shards = ctypes.c_int32(0)
            rc_p2 = lib.pq_fused_pack_phase2(
                tok_handle,
                int(eos_id),
                int(seq_length),
                0 if strategy == "bfd" else 1,
                int(pack_batch_rows),
                n_threads,
                shards,
                ctypes.byref(n_shards),
            )
            if rc_p2 != 0:
                return None
            batches = _shards_to_record_batches(lib, shards, n_shards.value, schema=_PACKED_SCHEMA)
            return batches, int(tot_orig.value), int(tot_valid.value)
        finally:
            lib.fused_tok_free(tok_handle)


_ARROW_IPC_EOS = b"\xff\xff\xff\xff\x00\x00\x00\x00"
_packed_ipc_template_lock = threading.Lock()
_packed_ipc_template_attempted: bool = False
_packed_ipc_template: tuple[_ArrowIpcTemplate, bytes, bytes] | None = None


def _make_dummy_packed_batch(n_bins: int, n_toks: int, n_pieces: int) -> pa.RecordBatch:
    ids_offs = np.arange(n_bins + 1, dtype=np.int32)
    ids_offs[-1] = n_toks
    lens_offs = np.arange(n_bins + 1, dtype=np.int32)
    lens_offs[-1] = n_pieces
    pa_ids = pa.ListArray.from_arrays(pa.array(ids_offs), pa.array(np.arange(n_toks, dtype=np.int32)))
    pa_lens = pa.ListArray.from_arrays(pa.array(lens_offs), pa.array(np.arange(n_pieces, dtype=np.int32)))
    return pa.RecordBatch.from_arrays([pa_ids, pa_lens], schema=_PACKED_SCHEMA)


def _serialize_ipc_stream(batches: Sequence[pa.RecordBatch]) -> bytes:
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, _PACKED_SCHEMA) as writer:
        for batch in batches:
            writer.write_batch(batch)
    return sink.getvalue().to_pybytes()


def _ipc_layout(n_bins: int, n_toks: int, n_pieces: int, align: int) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    def _pad(n: int) -> int:
        return (align - (n & (align - 1))) & (align - 1)

    l0 = (n_bins + 1) * 4
    o0 = 0
    l1 = n_toks * 4
    o1 = o0 + l0 + _pad(l0)
    l2 = (n_bins + 1) * 4
    o2 = o1 + l1 + _pad(l1)
    l3 = n_pieces * 4
    o3 = o2 + l2 + _pad(l2)
    body = o3 + l3 + _pad(l3)
    return body, (o0, o1, o2, o3), (l0, l1, l2, l3)


def _build_packed_arrow_ipc_template() -> tuple[_ArrowIpcTemplate, bytes, bytes] | None:
    """Self-verifying Arrow IPC RecordBatch template derived directly from live PyArrow serialization."""
    try:
        schema_stream = _serialize_ipc_stream([])
        if not schema_stream.endswith(_ARROW_IPC_EOS):
            return None
        schema_msg = schema_stream[: -len(_ARROW_IPC_EOS)]
        s_len = len(schema_msg)

        def _split_rb_msg(n_bins: int, n_toks: int, n_pieces: int) -> tuple[pa.RecordBatch, bytes, bytes] | None:
            batch = _make_dummy_packed_batch(n_bins, n_toks, n_pieces)
            raw = _serialize_ipc_stream([batch])
            if not raw.startswith(schema_msg) or not raw.endswith(_ARROW_IPC_EOS):
                return None
            rb_msg = raw[s_len : -len(_ARROW_IPC_EOS)]
            if len(rb_msg) < 16 or rb_msg[:4] != b"\xff\xff\xff\xff":
                return None
            meta_sz = struct.unpack_from("<I", rb_msg, 4)[0]
            hdr_len = 8 + meta_sz
            if hdr_len > len(rb_msg) or hdr_len > 1024:
                return None
            return batch, rb_msg[:hdr_len], rb_msg[hdr_len:]

        res_a = _split_rb_msg(13, 37, 29)
        res_b = _split_rb_msg(17, 53, 41)
        res_c = _split_rb_msg(23, 71, 59)
        if res_a is None or res_b is None or res_c is None:
            return None
        _, hdr_a, body_a_raw = res_a
        _, hdr_b, body_b_raw = res_b
        batch_c, hdr_c, body_c_raw = res_c
        if not (len(hdr_a) == len(hdr_b) == len(hdr_c)):
            return None

        align = 0
        for cand in (64, 8):
            ba, _, _ = _ipc_layout(13, 37, 29, cand)
            bb, _, _ = _ipc_layout(17, 53, 41, cand)
            if ba == len(body_a_raw) and bb == len(body_b_raw):
                align = cand
                break
        if align == 0:
            return None

        body_a, offs_a, lens_a = _ipc_layout(13, 37, 29, align)
        body_b, offs_b, lens_b = _ipc_layout(17, 53, 41, align)

        def _find_i64_pair(va: int, vb: int) -> list[int]:
            hits = []
            for pos in range(8, len(hdr_a) - 7, 4):
                if struct.unpack_from("<q", hdr_a, pos)[0] == va and struct.unpack_from("<q", hdr_b, pos)[0] == vb:
                    hits.append(pos)
            return hits

        body_hits = _find_i64_pair(body_a, body_b)
        n1_hits = _find_i64_pair(37, 53)
        b1_off_hits = [
            pos
            for pos in _find_i64_pair(offs_a[1], offs_b[1])
            if pos + 8 <= len(hdr_a) - 8
            and struct.unpack_from("<q", hdr_a, pos + 8)[0] == lens_a[1]
            and struct.unpack_from("<q", hdr_b, pos + 8)[0] == lens_b[1]
        ]
        if len(body_hits) != 1 or len(n1_hits) != 1 or len(b1_off_hits) != 1:
            return None
        off_body = body_hits[0]
        off_n1 = n1_hits[0]
        off_n0, off_n2, off_n3 = off_n1 - 16, off_n1 + 16, off_n1 + 32
        off_b1_off = b1_off_hits[0]
        off_b0_off, off_b2_off, off_b3_off = off_b1_off - 32, off_b1_off + 32, off_b1_off + 64
        off_buf_off = (off_b0_off, off_b1_off, off_b2_off, off_b3_off)
        off_buf_len = (off_b0_off + 8, off_b1_off + 8, off_b2_off + 8, off_b3_off + 8)
        off_node_len = (off_n0, off_n1, off_n2, off_n3)
        # Zero-length validity buffers (Buffers 2, 4, 6) carry the stream offset (o1, o2, o3) in PyArrow IPC.
        off_null_buf_off = tuple(
            (b_off - 16)
            if (
                b_off - 16 >= 8
                and struct.unpack_from("<q", hdr_a, b_off - 16)[0] == oa
                and struct.unpack_from("<q", hdr_b, b_off - 16)[0] == ob
            )
            else 0
            for b_off, oa, ob in (
                (off_b1_off, offs_a[1], offs_b[1]),
                (off_b2_off, offs_a[2], offs_b[2]),
                (off_b3_off, offs_a[3], offs_b[3]),
            )
        )

        rb_len_hits = [pos for pos in _find_i64_pair(13, 17) if pos not in (off_n0, off_n2)]
        if len(rb_len_hits) != 1:
            return None
        off_rb_len = rb_len_hits[0]

        def _patch(n_bins: int, n_toks: int, n_pieces: int) -> bytes:
            b_len, boffs, blens = _ipc_layout(n_bins, n_toks, n_pieces, align)
            buf = bytearray(hdr_a)
            struct.pack_into("<q", buf, off_body, b_len)
            struct.pack_into("<q", buf, off_rb_len, n_bins)
            for p_off, val in zip(off_node_len, (n_bins, n_toks, n_bins, n_pieces), strict=True):
                struct.pack_into("<q", buf, p_off, val)
            for p_off, val in zip(off_buf_off, boffs, strict=True):
                struct.pack_into("<q", buf, p_off, val)
            for p_off, val in zip(off_buf_len, blens, strict=True):
                struct.pack_into("<q", buf, p_off, val)
            for p_off, val in zip(off_null_buf_off, boffs[1:], strict=True):
                if p_off > 0:
                    struct.pack_into("<q", buf, p_off, val)
            return bytes(buf)

        if _patch(17, 53, 41) != hdr_b:
            return None
        patched_c = _patch(23, 71, 59)
        if patched_c != hdr_c:
            return None
        rt = pa.ipc.open_stream(pa.py_buffer(schema_msg + patched_c + body_c_raw + _ARROW_IPC_EOS)).read_all()
        if not rt.equals(pa.Table.from_batches([batch_c]), check_metadata=True):
            return None

        schema_keep = ctypes.create_string_buffer(schema_msg, len(schema_msg))
        hdr_keep = ctypes.create_string_buffer(hdr_a, len(hdr_a))
        tmpl = _ArrowIpcTemplate(
            schema_msg=ctypes.addressof(schema_keep),
            rb_hdr_tmpl=ctypes.addressof(hdr_keep),
            schema_msg_len=len(schema_msg),
            rb_hdr_len=len(hdr_a),
            body_align=align,
            off_body_length=off_body,
            off_rb_length=off_rb_len,
            pad0=0,
            off_node_len=(ctypes.c_int32 * 4)(*off_node_len),
            off_buf_off=(ctypes.c_int32 * 4)(*off_buf_off),
            off_buf_len=(ctypes.c_int32 * 4)(*off_buf_len),
            off_null_buf_off=(ctypes.c_int32 * 3)(*off_null_buf_off),
            pad1=0,
        )
        return tmpl, schema_keep, hdr_keep
    except (OSError, ValueError, RuntimeError, struct.error):
        return None


def _get_packed_arrow_ipc_template() -> tuple[_ArrowIpcTemplate, bytes, bytes] | None:
    global _packed_ipc_template_attempted, _packed_ipc_template
    if not _packed_ipc_template_attempted:
        with _packed_ipc_template_lock:
            if not _packed_ipc_template_attempted:
                _packed_ipc_template = _build_packed_arrow_ipc_template()
                _packed_ipc_template_attempted = True
    return _packed_ipc_template


def _update_fp_from_shard_samples(fp: Any, fps: Any, n_shards: int, data_files: Sequence[dict[str, str]]) -> None:
    n_files = len(data_files)
    base, rem, cur = n_shards // n_files, n_shards % n_files, 0
    for f_idx, f_entry in enumerate(data_files):
        cnt = base + (1 if f_idx < rem else 0)
        f_rows = sum(int(fps[s].n_bins) for s in range(cur, cur + cnt))
        fp.update(f"|{f_entry['filename']}:{f_rows}".encode())
        for s in range(cur, cur + cnt):
            sf = fps[s]
            fp.update(f":{sf.n_toks}".encode())
            if sf.n_io_head > 0:
                fp.update(memoryview(sf.io_head).cast("B")[: sf.n_io_head * 4])
                fp.update(memoryview(sf.io_tail).cast("B")[: sf.n_io_tail * 4])
            if sf.n_iv_head > 0:
                fp.update(memoryview(sf.iv_head).cast("B")[: sf.n_iv_head * 4])
                fp.update(memoryview(sf.iv_tail).cast("B")[: sf.n_iv_tail * 4])
                if sf.n_iv_stride > 0:
                    fp.update(memoryview(sf.iv_stride).cast("B")[: sf.n_iv_stride * 4])
            fp.update(f":{sf.n_pieces}".encode())
            if sf.n_lo_head > 0:
                fp.update(memoryview(sf.lo_head).cast("B")[: sf.n_lo_head * 4])
                fp.update(memoryview(sf.lo_tail).cast("B")[: sf.n_lo_tail * 4])
            if sf.n_lv_head > 0:
                fp.update(memoryview(sf.lv_head).cast("B")[: sf.n_lv_head * 4])
                fp.update(memoryview(sf.lv_tail).cast("B")[: sf.n_lv_tail * 4])
                if sf.n_lv_stride > 0:
                    fp.update(memoryview(sf.lv_stride).cast("B")[: sf.n_lv_stride * 4])
        cur += cnt


def native_fused_parquet_tokenize_pack_and_write_arrow(
    pq_path: str,
    pages: Sequence[tuple[int, int, int, int, int, int, int, int, int]],
    num_row_groups: int,
    model: NativeBpeModel,
    *,
    output_dir: str,
    model_name: str,
    vocab_size: int,
    eos_id: int,
    seq_length: int,
    strategy: str,
    pack_batch_rows: int,
    num_threads: int,
    num_output_files: int = 1,
) -> tuple[int, int, int] | None:
    """End-to-end C99 Parquet -> BPE -> batched NFC -> BFD pack -> direct ``writev()`` Arrow IPC stream files."""
    lib = (
        model._lib
        if hasattr(model._lib, "pq_fused_pack_and_write_arrow")
        else get_native_lib_with_symbol("pq_fused_pack_and_write_arrow")
    )
    if lib is None or not model._ptr or not pages or strategy not in ("bfd", "bfd_split"):
        return None
    tmpl_pack = _get_packed_arrow_ipc_template()
    if tmpl_pack is None:
        return None
    tmpl, _keep_schema, _keep_hdr = tmpl_pack

    c_pages = (_PqPageDesc * len(pages))(*(_PqPageDesc(*p) for p in pages))
    n_threads = max(1, min(int(num_threads), _MAX_NATIVE_SHARDS))
    with open(pq_path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        mm_arr = np.frombuffer(mm, dtype=np.uint8)
        try:
            mm_addr = int(mm_arr.ctypes.data)
            tot_valid = ctypes.c_int64(0)
            tot_orig = ctypes.c_int64(0)
            n_suspect = ctypes.c_int64(0)
            tok_handle = lib.pq_fused_tokenize_phase1(
                mm_addr,
                c_pages,
                len(pages),
                num_row_groups,
                model._ptr,
                n_threads,
                ctypes.byref(tot_valid),
                ctypes.byref(tot_orig),
                ctypes.byref(n_suspect),
            )
        finally:
            del mm_arr
        if not tok_handle:
            return None

        try:
            if (
                model.norm_kind == _NORM_NFC
                and n_suspect.value > 0
                and not _check_and_patch_fused_nfc(lib, tok_handle, model, int(n_suspect.value))
            ):
                return None

            if tot_valid.value == 0:
                return 0, int(tot_orig.value), 0

            n_batches = (int(tot_valid.value) + pack_batch_rows - 1) // pack_batch_rows
            max_shards = max(1, min(n_threads, n_batches, _MAX_NATIVE_SHARDS))
            n_files = max(1, min(int(num_output_files), max_shards))

            train_dir = os.path.join(output_dir, "train")
            os.makedirs(train_dir, exist_ok=True)
            fnames = [f"data-{i:05d}-of-{n_files:05d}.arrow" for i in range(n_files)]
            fpath_bytes = [os.fsencode(os.path.join(train_dir, fn)) for fn in fnames]
            c_paths = (ctypes.c_char_p * n_files)(*fpath_bytes)
            fps = (_ShardFpSample * max_shards)()
            out_n_shards = ctypes.c_int32(0)
            out_n_files = ctypes.c_int32(0)
            out_total_bins = ctypes.c_int64(0)

            rc = lib.pq_fused_pack_and_write_arrow(
                tok_handle,
                int(eos_id),
                int(seq_length),
                0 if strategy == "bfd" else 1,
                int(pack_batch_rows),
                n_threads,
                n_files,
                c_paths,
                ctypes.byref(tmpl),
                fps,
                ctypes.byref(out_n_shards),
                ctypes.byref(out_n_files),
                ctypes.byref(out_total_bins),
            )
            if rc != 0 or out_n_files.value <= 0 or out_total_bins.value <= 0:
                return None

            actual_files = int(out_n_files.value)
            data_files = [{"filename": fnames[i]} for i in range(actual_files)]
            fp = hashlib.sha256()
            fp.update(
                f"train|{model_name}|{vocab_size}|{seq_length}|{strategy}|{out_total_bins.value}|0".encode()
            )
            _update_fp_from_shard_samples(fp, fps, int(out_n_shards.value), data_files)

            with open(os.path.join(output_dir, "dataset_dict.json"), "w", encoding="utf-8") as handle_dd:
                json.dump({"splits": ["train"]}, handle_dd)
            info_payload = json.dumps(
                {
                    "citation": "",
                    "description": "",
                    "features": _PACKED_FEATURES_DICT,
                    "homepage": "",
                    "license": "",
                },
                indent=2,
            )
            with open(os.path.join(train_dir, "dataset_info.json"), "w", encoding="utf-8") as handle_di:
                handle_di.write(info_payload)
            state = {
                "_data_files": data_files,
                "_fingerprint": fp.hexdigest()[:16],
                "_format_columns": None,
                "_format_kwargs": {},
                "_format_type": None,
                "_output_all_columns": False,
                "_split": None,
            }
            with open(os.path.join(train_dir, "state.json"), "w", encoding="utf-8") as handle_st:
                json.dump(state, handle_st, indent=2)
            return int(out_total_bins.value), int(tot_orig.value), int(tot_valid.value)
        finally:
            lib.fused_tok_free(tok_handle)


def _write_one_arrow_shard(path: str, batches: Sequence[pa.RecordBatch], schema: pa.Schema) -> None:
    with pa.OSFile(path, "wb") as sink, pa.ipc.new_stream(sink, schema) as writer:
        for batch in batches:
            writer.write_batch(batch)


def write_packed_arrow_dataset_fast(
    output_dir: str,
    split_batches: dict[str, list[pa.RecordBatch]],
    metadata: PreprocessedDatasetMetadata,
    num_threads: int = 16,
) -> None:
    """Write an unsharded HF ``DatasetDict`` using parallel multi-file Arrow IPC streams + exact Halo metadata."""
    os.makedirs(output_dir, exist_ok=True)
    splits_order = list(split_batches)
    with open(os.path.join(output_dir, "dataset_dict.json"), "w", encoding="utf-8") as handle:
        json.dump({"splits": splits_order}, handle)

    info_payload = json.dumps(
        {
            "citation": "",
            "description": "",
            "features": _PACKED_FEATURES_DICT,
            "homepage": "",
            "license": "",
        },
        indent=2,
    )

    write_tasks: list[tuple[str, list[pa.RecordBatch], pa.Schema]] = []
    for split_name, batches in split_batches.items():
        split_dir = os.path.join(output_dir, split_name)
        os.makedirs(split_dir, exist_ok=True)
        non_empty = [b for b in batches if b.num_rows > 0]
        if not non_empty:
            empty_list = pa.ListArray.from_arrays(
                pa.array(np.zeros(1, dtype=np.int32)), pa.array([], type=pa.int32())
            )
            non_empty = [pa.RecordBatch.from_arrays([empty_list, empty_list], schema=_PACKED_SCHEMA)]
        n_files = len(non_empty)
        data_files: list[dict[str, str]] = []
        fp = hashlib.sha256()
        fp.update(
            f"{split_name}|{metadata.model_name}|{metadata.tokenizer_vocab_size}|"
            f"{metadata.max_length}|{metadata.packing_strategy}|"
            f"{metadata.total_train_examples}|{metadata.total_test_examples}".encode()
        )
        for idx, batch in enumerate(non_empty):
            fname = f"data-{idx:05d}-of-{n_files:05d}.arrow"
            data_files.append({"filename": fname})
            fp.update(f"|{fname}:{batch.num_rows}".encode())
            for col_idx in range(batch.num_columns):
                arr = batch.column(col_idx)
                offs_np = arr.offsets.to_numpy(zero_copy_only=False)
                vals_np = arr.values.to_numpy(zero_copy_only=False)
                n_vals = len(vals_np)
                fp.update(f":{n_vals}".encode())
                if len(offs_np) > 0:
                    fp.update(offs_np[:32].tobytes())
                    fp.update(offs_np[-32:].tobytes())
                if n_vals > 0:
                    fp.update(vals_np[:64].tobytes())
                    fp.update(vals_np[-64:].tobytes())
                    if n_vals > 128:
                        stride = max(1, n_vals // 64)
                        fp.update(vals_np[::stride].tobytes())
            aligned = (
                batch
                if batch.schema.metadata == _PACKED_SCHEMA.metadata
                else pa.RecordBatch.from_arrays(batch.columns, schema=_PACKED_SCHEMA)
            )
            write_tasks.append((os.path.join(split_dir, fname), [aligned], _PACKED_SCHEMA))

        with open(os.path.join(split_dir, "dataset_info.json"), "w", encoding="utf-8") as handle:
            handle.write(info_payload)
        state = {
            "_data_files": data_files,
            "_fingerprint": fp.hexdigest()[:16],
            "_format_columns": None,
            "_format_kwargs": {},
            "_format_type": None,
            "_output_all_columns": False,
            "_split": None,
        }
        with open(os.path.join(split_dir, "state.json"), "w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2)

    workers = max(1, min(int(num_threads), len(write_tasks)))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_write_one_arrow_shard, p, bs, sc) for p, bs, sc in write_tasks]
            for fut in futures:
                fut.result()
    else:
        for p, bs, sc in write_tasks:
            _write_one_arrow_shard(p, bs, sc)

    write_stamped_sidecar(os.path.join(output_dir, METADATA_FILE), metadata)
    logger.info(f"Saved metadata to {os.path.join(output_dir, METADATA_FILE)}")
