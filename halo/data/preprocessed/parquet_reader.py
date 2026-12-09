"""Parallel per-page Parquet reader for string columns with strict validation and PyArrow fallback."""

from __future__ import annotations

import contextlib
import gc
import mmap
import struct
import threading
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from halo.data.preprocessed.native_prep import get_native_lib_with_symbol, native_decode_parquet_pages

# Deprecated Hadoop-framed "LZ4" is omitted intentionally so PyArrow decodes it safely.
_CODEC_MAP = {
    "SNAPPY": "snappy",
    "ZSTD": "zstd",
    "GZIP": "gzip",
    "LZ4_RAW": "lz4_raw",
    "UNCOMPRESSED": None,
}
_INT32_MAX = (1 << 31) - 1
_UNPACK_U32 = struct.Struct("<I").unpack_from
# Minimum compressed column payload (bytes) before parallel page decode pays off over pq.read_table.
_MIN_PARALLEL_BYTES = 1 << 20
# In multi-column reads containing a large column, offload small columns to concurrent C++ pq.read_table.
_SMALL_COL_OFFLOAD_BYTES = 8 << 20
_MAX_RLE_BIT_WIDTH = 32
_RLE_ENCODING = 3
_NATIVE_PARQUET_CODECS = {"UNCOMPRESSED": 0, "SNAPPY": 1}

_gc_pause_lock = threading.Lock()
_gc_pause_state = [0, False]


@contextlib.contextmanager
def gc_paused() -> Iterator[None]:
    """Thread-safe refcounted pause of cyclic GC during short acyclic bulk allocations."""
    with _gc_pause_lock:
        if _gc_pause_state[0] == 0:
            was_enabled = gc.isenabled()
            _gc_pause_state[1] = was_enabled
            if was_enabled:
                gc.disable()
        _gc_pause_state[0] += 1
    try:
        yield
    finally:
        with _gc_pause_lock:
            _gc_pause_state[0] -= 1
            if _gc_pause_state[0] == 0 and _gc_pause_state[1]:
                gc.enable()


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    buf_len = len(buf)
    while True:
        if pos >= buf_len or shift > 63:
            raise ValueError("Truncated or overflowing Thrift/RLE varint.")
        byte = buf[pos]
        pos += 1
        val |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return val, pos
        shift += 7


def _zigzag_to_int(val: int) -> int:
    return (val >> 1) ^ -(val & 1)


def _skip_thrift(buf: memoryview, pos: int, ftype: int, *, in_container: bool = False) -> int:
    buf_len = len(buf)
    if ftype in (1, 2):
        # Compact Thrift packs struct bools in the header nibble (0 B), but container elements take 1 B.
        nxt = pos + (1 if in_container else 0)
        if nxt > buf_len:
            raise ValueError("Truncated Thrift boolean.")
        return nxt
    if ftype == 3:
        nxt = pos + 1
        if nxt > buf_len:
            raise ValueError("Truncated Thrift byte.")
        return nxt
    if ftype in (4, 5, 6):
        _, pos = _read_varint(buf, pos)
        return pos
    if ftype == 7:
        nxt = pos + 8
        if nxt > buf_len:
            raise ValueError("Truncated Thrift double.")
        return nxt
    if ftype == 8:
        length, pos = _read_varint(buf, pos)
        nxt = pos + length
        if length < 0 or nxt > buf_len:
            raise ValueError("Truncated Thrift binary field.")
        return nxt
    if ftype in (9, 10):
        if pos >= buf_len:
            raise ValueError("Truncated Thrift list/set header.")
        hdr = buf[pos]
        pos += 1
        size = hdr >> 4
        etype = hdr & 0x0F
        if size == 15:
            size, pos = _read_varint(buf, pos)
        for _ in range(size):
            pos = _skip_thrift(buf, pos, etype, in_container=True)
        return pos
    if ftype == 11:
        size, pos = _read_varint(buf, pos)
        if size > 0:
            if pos >= buf_len:
                raise ValueError("Truncated Thrift map header.")
            kv = buf[pos]
            pos += 1
            ktype, vtype = kv >> 4, kv & 0x0F
            for _ in range(size):
                pos = _skip_thrift(buf, pos, ktype, in_container=True)
                pos = _skip_thrift(buf, pos, vtype, in_container=True)
        return pos
    if ftype == 12:
        while True:
            if pos >= buf_len:
                raise ValueError("Truncated Thrift struct.")
            byte = buf[pos]
            pos += 1
            if byte == 0:
                return pos
            if (byte >> 4) == 0:
                _, pos = _read_varint(buf, pos)
            pos = _skip_thrift(buf, pos, byte & 0x0F)
    raise ValueError(f"Unsupported Thrift compact field type: {ftype}")


def _parse_page_header(buf: memoryview, pos: int) -> tuple[int, int, int, dict[int, int] | None, int]:
    """Parse Parquet Compact-Thrift PageHeader -> ``(page_type, uncomp_sz, comp_sz, subheader, data_pos)``."""
    ptype = -1
    usz = -1
    csz = -1
    sub: dict[int, int] | None = None
    fid = 0
    buf_len = len(buf)
    while True:
        if pos >= buf_len:
            raise ValueError("Truncated Parquet PageHeader.")
        byte = buf[pos]
        pos += 1
        if byte == 0:
            break
        delta = byte >> 4
        ftype = byte & 0x0F
        if delta == 0:
            zz, pos = _read_varint(buf, pos)
            fid = _zigzag_to_int(zz)
        else:
            fid += delta
        if fid == 1 and ftype == 5:
            zz, pos = _read_varint(buf, pos)
            ptype = _zigzag_to_int(zz)
        elif fid == 2 and ftype == 5:
            zz, pos = _read_varint(buf, pos)
            usz = _zigzag_to_int(zz)
        elif fid == 3 and ftype == 5:
            zz, pos = _read_varint(buf, pos)
            csz = _zigzag_to_int(zz)
        elif fid in (5, 7) and ftype == 12:
            fields: dict[int, int] = {}
            dfid = 0
            while True:
                if pos >= buf_len:
                    raise ValueError("Truncated Parquet PageHeader subheader.")
                db = buf[pos]
                pos += 1
                if db == 0:
                    break
                dd = db >> 4
                dt = db & 0x0F
                if dd == 0:
                    zz, pos = _read_varint(buf, pos)
                    dfid = _zigzag_to_int(zz)
                else:
                    dfid += dd
                if dfid in (1, 2, 3, 4) and dt == 5:
                    zz, pos = _read_varint(buf, pos)
                    fields[dfid] = _zigzag_to_int(zz)
                else:
                    pos = _skip_thrift(buf, pos, dt)
            sub = fields
        else:
            pos = _skip_thrift(buf, pos, ftype)
    return ptype, usz, csz, sub, pos


def _decode_rle_bitpacked(buf: memoryview, pos: int, bit_width: int, count: int) -> list[int]:
    if bit_width < 0 or bit_width > _MAX_RLE_BIT_WIDTH:
        raise ValueError(f"Unsupported Parquet RLE bit_width: {bit_width}")
    if bit_width == 0:
        return [0] * count
    out: list[int] = []
    mask = (1 << bit_width) - 1
    byte_width = (bit_width + 7) // 8
    buf_len = len(buf)
    while len(out) < count:
        hdr, pos = _read_varint(buf, pos)
        if hdr in (0, 1):
            raise ValueError(f"Invalid zero-length Parquet RLE/bitpacked header: {hdr}")
        if hdr & 1:
            n_groups = hdr >> 1
            n_bytes = n_groups * bit_width
            if pos + n_bytes > buf_len:
                raise ValueError("Truncated Parquet bitpacked run.")
            bit_buf = int.from_bytes(buf[pos : pos + n_bytes], "little")
            pos += n_bytes
            n_take = min(n_groups * 8, count - len(out))
            for _ in range(n_take):
                out.append(bit_buf & mask)
                bit_buf >>= bit_width
        else:
            run_len = hdr >> 1
            if pos + byte_width > buf_len:
                raise ValueError("Truncated Parquet RLE run.")
            val = int.from_bytes(buf[pos : pos + byte_width], "little")
            pos += byte_width
            out.extend([val] * min(run_len, count - len(out)))
    return out


def _decode_plain_slices(raw: bytes, body_off: int, n_vals: int) -> tuple[list[memoryview], list[int], int]:
    raw_len = len(raw)
    if body_off < 0 or body_off > raw_len or n_vals < 0:
        raise ValueError("Invalid Parquet PLAIN page offset or value count.")
    mv = memoryview(raw)
    slices: list[memoryview] = [mv[0:0]] * n_vals
    lengths: list[int] = [0] * n_vals
    pos = body_off
    unpack = _UNPACK_U32
    total_bytes = 0
    for i in range(n_vals):
        if pos + 4 > raw_len:
            raise ValueError("Truncated Parquet PLAIN string length.")
        slen = unpack(raw, pos)[0]
        pos += 4
        nxt = pos + slen
        if nxt > raw_len:
            raise ValueError("Truncated Parquet PLAIN string payload.")
        slices[i] = mv[pos:nxt]
        lengths[i] = slen
        total_bytes += slen
        pos = nxt
    if pos != raw_len:
        raise ValueError(f"Unexpected trailing bytes in Parquet PLAIN page: {raw_len - pos}")
    return slices, lengths, total_bytes


def _build_string_array(
    slices: list[memoryview], lengths: list[int], total_bytes: int, target_type: pa.DataType
) -> pa.Array | None:
    is_large = pa.types.is_large_string(target_type)
    if not is_large and total_bytes >= _INT32_MAX:
        return None
    n_vals = len(lengths)
    joined = b"".join(slices)
    if len(joined) != total_bytes:
        raise ValueError(f"Parquet decoded byte length mismatch: {len(joined)} != {total_bytes}")
    off_dtype = np.int64 if is_large else np.int32
    offsets = np.empty(n_vals + 1, dtype=off_dtype)
    offsets[0] = 0
    np.cumsum(np.fromiter(lengths, dtype=off_dtype, count=n_vals), dtype=off_dtype, out=offsets[1:])
    arr_type = pa.large_string() if is_large else pa.string()
    return pa.Array.from_buffers(arr_type, n_vals, [None, pa.py_buffer(offsets), pa.py_buffer(joined)])


def _map_leaf_columns(pf: pq.ParquetFile) -> dict[str, int]:
    """Map unambiguous Parquet leaf path strings to flattened leaf column indices."""
    pq_schema = pf.metadata.schema
    leaf_by_path: dict[str, int] = {}
    duplicates: set[str] = set()
    for leaf_idx in range(pf.metadata.num_columns):
        leaf_path = pq_schema.column(leaf_idx).path
        if leaf_path in leaf_by_path:
            duplicates.add(leaf_path)
        else:
            leaf_by_path[leaf_path] = leaf_idx
    for dup in duplicates:
        leaf_by_path.pop(dup, None)
    return leaf_by_path


def _classify_columns(
    pf: pq.ParquetFile, target_cols: list[str]
) -> tuple[list[tuple[str, int, int, bool]], list[str]]:
    """Split ``target_cols`` into ``(parallel_specs, fallback_names)`` using flattened Parquet leaf indices."""
    schema = pf.schema_arrow
    leaf_by_path = _map_leaf_columns(pf)
    eligible: list[tuple[str, int, int, bool, int]] = []
    fallback: list[str] = []

    for name in target_cols:
        arrow_idx = schema.get_field_index(name)
        if arrow_idx < 0 or "." in name or name not in leaf_by_path:
            fallback.append(name)
            continue
        field = schema.field(arrow_idx)
        if not (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)):
            fallback.append(name)
            continue
        leaf_idx = leaf_by_path[name]
        descr = pf.metadata.schema.column(leaf_idx)
        if descr.max_repetition_level != 0 or descr.max_definition_level > 1:
            fallback.append(name)
            continue
        col_comp = 0
        col_uncomp = 0
        ok = True
        for rg_idx in range(pf.num_row_groups):
            cm = pf.metadata.row_group(rg_idx).column(leaf_idx)
            if cm.physical_type != "BYTE_ARRAY" or cm.compression not in _CODEC_MAP:
                ok = False
                break
            if cm.statistics is None or not cm.statistics.has_null_count or cm.statistics.null_count != 0:
                ok = False
                break
            col_comp += cm.total_compressed_size
            col_uncomp += cm.total_uncompressed_size
        if not ok or col_comp < _MIN_PARALLEL_BYTES:
            fallback.append(name)
            continue
        if pa.types.is_string(field.type) and col_uncomp >= _INT32_MAX:
            fallback.append(name)
            continue
        eligible.append((name, arrow_idx, leaf_idx, descr.max_definition_level == 1, col_comp))

    has_large = any(col_comp >= _SMALL_COL_OFFLOAD_BYTES for *_, col_comp in eligible)
    parallel_specs: list[tuple[str, int, int, bool]] = []
    for name, arrow_idx, leaf_idx, is_opt, col_comp in eligible:
        if has_large and len(target_cols) > 1 and col_comp < _SMALL_COL_OFFLOAD_BYTES:
            fallback.append(name)
        else:
            parallel_specs.append((name, arrow_idx, leaf_idx, is_opt))
    return parallel_specs, fallback


def parse_native_parquet_pages(
    path: str, pf: pq.ParquetFile, column_name: str
) -> list[tuple[int, int, int, int, int, int, int, int, int]] | None:
    """Validate and parse v1 DATA/DICT page headers for one non-null SNAPPY/UNCOMPRESSED string column."""
    schema = pf.schema_arrow
    arrow_idx = schema.get_field_index(column_name)
    if arrow_idx < 0 or "." in column_name:
        return None
    field = schema.field(arrow_idx)
    if not (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)):
        return None
    leaf_by_path = _map_leaf_columns(pf)
    if column_name not in leaf_by_path:
        return None
    leaf_idx = leaf_by_path[column_name]
    descr = pf.metadata.schema.column(leaf_idx)
    if descr.max_repetition_level != 0 or descr.max_definition_level > 1:
        return None
    is_opt = descr.max_definition_level == 1

    with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        mv = memoryview(mm)
        try:
            file_len = len(mv)
            pages: list[tuple[int, int, int, int, int, int, int, int, int]] = []
            for rg_idx in range(pf.num_row_groups):
                cm = pf.metadata.row_group(rg_idx).column(leaf_idx)
                codec = _NATIVE_PARQUET_CODECS.get(cm.compression)
                if codec is None or cm.physical_type != "BYTE_ARRAY":
                    return None
                if cm.statistics is None or not cm.statistics.has_null_count or cm.statistics.null_count != 0:
                    return None
                start = cm.dictionary_page_offset if cm.has_dictionary_page else cm.data_page_offset
                end = start + cm.total_compressed_size
                if start < 0 or end > file_len:
                    return None
                pos = start
                while pos < end:
                    ptype, usz, csz, sub, dpos = _parse_page_header(mv, pos)
                    if sub is None or ptype not in (0, 2) or usz < 0 or csz < 0 or dpos + csz > end:
                        return None
                    if 1 not in sub or sub[1] < 0:
                        return None
                    enc = sub.get(2, -1)
                    if ptype == 0:
                        if enc not in (0, 2, 8):
                            return None
                        if is_opt and sub.get(3) != _RLE_ENCODING:
                            return None
                    elif not cm.has_dictionary_page or enc not in (0, 2):
                        return None
                    pages.append((dpos, csz, usz, ptype, enc, sub[1], codec, 1 if is_opt else 0, rg_idx))
                    pos = dpos + csz
                if pos != end:
                    return None
            return pages if pages else None
        finally:
            mv.release()


def _try_read_parquet_parallel(
    path: str,
    pf: pq.ParquetFile,
    columns: Sequence[str] | None,
    max_workers: int,
) -> pa.Table | None:
    num_rows = pf.metadata.num_rows
    if max_workers <= 1 or num_rows == 0:
        return None

    schema = pf.schema_arrow
    target_cols = list(columns) if columns is not None else list(schema.names)
    if any(schema.get_field_index(name) < 0 for name in target_cols):
        return None

    parallel_specs, fallback_cols = _classify_columns(pf, target_cols)
    if not parallel_specs:
        return None

    codecs: dict[str, pa.Codec | None] = {}
    tasks: list[tuple[int, int, int, int, int, int, dict[int, int], str, bool]] = []
    par_arrays: dict[str, pa.Array | pa.ChunkedArray] = {}
    fallback_future = None
    fallback_pool: ThreadPoolExecutor | None = None
    use_native = get_native_lib_with_symbol("pq_decode_text_chunks") is not None
    try:
        if fallback_cols:
            fallback_pool = ThreadPoolExecutor(max_workers=1)
            fallback_future = fallback_pool.submit(pq.read_table, path, columns=fallback_cols)

        with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            mv = memoryview(mm)
            mm_arr = np.frombuffer(mm, dtype=np.uint8) if use_native else None
            try:
                file_len = len(mv)
                py_specs: list[tuple[int, str, int, int, bool]] = []
                native_jobs: list[
                    tuple[
                        int,
                        str,
                        int,
                        int,
                        bool,
                        list[tuple[int, int, int, int, int, int, int, int, int]],
                        list[tuple[int, int, int, int, int, int, dict[int, int], str, bool]],
                    ]
                ] = []
                for c_pos, (name, arrow_idx, leaf_idx, is_opt) in enumerate(parallel_specs):
                    col_pages: list[tuple[int, int, int, int, int, int, int, int, int]] = []
                    col_native_ok = use_native
                    col_tasks: list[tuple[int, int, int, int, int, int, dict[int, int], str, bool]] = []
                    for rg_idx in range(pf.num_row_groups):
                        cm = pf.metadata.row_group(rg_idx).column(leaf_idx)
                        comp = cm.compression
                        native_codec = _NATIVE_PARQUET_CODECS.get(comp)
                        if native_codec is None:
                            col_native_ok = False
                        if comp not in codecs:
                            cname = _CODEC_MAP[comp]
                            codecs[comp] = pa.Codec(cname) if cname is not None else None
                        start = cm.dictionary_page_offset if cm.has_dictionary_page else cm.data_page_offset
                        end = start + cm.total_compressed_size
                        if start < 0 or end > file_len:
                            raise ValueError("Parquet column chunk offset exceeds file bounds.")
                        pos = start
                        while pos < end:
                            ptype, usz, csz, sub, dpos = _parse_page_header(mv, pos)
                            if sub is None or ptype not in (0, 2) or usz < 0 or csz < 0:
                                return None
                            if dpos + csz > end:
                                raise ValueError("Parquet page payload exceeds column chunk bounds.")
                            if 1 not in sub or sub[1] < 0:
                                return None
                            if ptype == 0:
                                if sub.get(2) not in (0, 2, 8):
                                    return None
                                # DATA_PAGE v1 BIT_PACKED def levels lack the 4-byte RLE length prefix.
                                if is_opt and sub.get(3) != _RLE_ENCODING:
                                    return None
                            elif ptype == 2 and (not cm.has_dictionary_page or sub.get(2) not in (0, 2)):
                                return None
                            col_tasks.append((len(py_specs), rg_idx, ptype, dpos, csz, usz, sub, comp, is_opt))
                            if col_native_ok and native_codec is not None:
                                col_pages.append(
                                    (dpos, csz, usz, ptype, sub.get(2, 0), sub[1], native_codec, 1 if is_opt else 0, rg_idx)
                                )
                            pos = dpos + csz
                        if pos != end:
                            raise ValueError(f"Parquet column chunk ended at {pos} != {end}.")

                    if col_native_ok and mm_arr is not None and len(col_pages) >= 2:
                        native_jobs.append((c_pos, name, arrow_idx, leaf_idx, is_opt, col_pages, col_tasks))
                    else:
                        py_specs.append((c_pos, name, arrow_idx, leaf_idx, is_opt))
                        tasks.extend(col_tasks)

                if native_jobs and mm_arr is not None:
                    mm_addr = int(mm_arr.ctypes.data)
                    avail_w = max(1, max_workers - (1 if fallback_cols else 0))
                    if len(native_jobs) == 1 or avail_w <= 1:
                        for c_pos, name, arrow_idx, leaf_idx, is_opt, col_pages, col_tasks in native_jobs:
                            decoded = native_decode_parquet_pages(
                                mm_addr, col_pages, pf.num_row_groups, num_rows, schema.field(arrow_idx).type, avail_w
                            )
                            if decoded is not None:
                                par_arrays[name] = decoded
                            else:
                                py_pos = len(py_specs)
                                py_specs.append((c_pos, name, arrow_idx, leaf_idx, is_opt))
                                tasks.extend((py_pos, *t[1:]) for t in col_tasks)
                    else:
                        # Decode multiple native string columns (e.g. id + text) concurrently, budgeted by byte size.
                        job_bytes = [max(1, sum(p[2] for p in j[5])) for j in native_jobs]
                        tot_b = sum(job_bytes)
                        allocs = [max(1, int(round(avail_w * (b / tot_b)))) for b in job_bytes]
                        while sum(allocs) > avail_w:
                            idx_max = max(range(len(allocs)), key=allocs.__getitem__)
                            if allocs[idx_max] <= 1:
                                break
                            allocs[idx_max] -= 1
                        while sum(allocs) < avail_w:
                            idx_big = max(range(len(job_bytes)), key=job_bytes.__getitem__)
                            allocs[idx_big] += 1

                        def _run_native_col(job_and_w):
                            job, nw = job_and_w
                            _, col_name, a_idx, _, _, c_pages, _ = job
                            return col_name, native_decode_parquet_pages(
                                mm_addr, c_pages, pf.num_row_groups, num_rows, schema.field(a_idx).type, nw
                            )

                        with ThreadPoolExecutor(max_workers=len(native_jobs)) as npool:
                            decoded_list = list(npool.map(_run_native_col, zip(native_jobs, allocs, strict=True)))
                        for job, (col_name, decoded) in zip(native_jobs, decoded_list, strict=True):
                            if decoded is not None:
                                par_arrays[col_name] = decoded
                            else:
                                c_pos, name, arrow_idx, leaf_idx, is_opt, _, col_tasks = job
                                py_pos = len(py_specs)
                                py_specs.append((c_pos, name, arrow_idx, leaf_idx, is_opt))
                                tasks.extend((py_pos, *t[1:]) for t in col_tasks)

                if tasks:
                    if len(tasks) < 2 and not par_arrays:
                        return None

                    def _decompress(task):
                        _, _, _, dpos, csz, usz, _, comp, _ = task
                        codec = codecs[comp]
                        raw = (
                            bytes(mv[dpos : dpos + csz])
                            if codec is None
                            else codec.decompress(mv[dpos : dpos + csz], decompressed_size=usz, asbytes=True)
                        )
                        if len(raw) != usz:
                            raise ValueError(f"Decompressed Parquet page size {len(raw)} != header {usz}.")
                        return raw

                    # Phase 1: 100% GIL-free parallel decompression across pinned CPU workers.
                    decomp_workers = max(1, min(max_workers - (1 if fallback_cols else 0), len(tasks)))
                    with ThreadPoolExecutor(max_workers=decomp_workers) as pool:
                        raw_pages = list(pool.map(_decompress, tasks))
                else:
                    raw_pages = []
            finally:
                del mm_arr
                mv.release()

        # Phase 2: acyclic single-copy string assembly with cyclic GC paused to avoid Gen-1/2 sweeps.
        if tasks:
            with gc_paused():
                dicts: dict[tuple[int, int], tuple[list[memoryview], list[int]]] = {}
                col_slices: list[list[memoryview]] = [[] for _ in py_specs]
                col_lengths: list[list[int]] = [[] for _ in py_specs]
                col_bytes: list[int] = [0] * len(py_specs)

                for task, raw in zip(tasks, raw_pages, strict=True):
                    py_pos, rg_idx, ptype, _, _, _, sub, _, is_opt = task
                    n_vals = sub[1]
                    if ptype == 2:
                        d_slices, d_lens, _ = _decode_plain_slices(raw, 0, n_vals)
                        dicts[(py_pos, rg_idx)] = (d_slices, d_lens)
                        continue
                    enc = sub[2]
                    if is_opt:
                        if len(raw) < 4:
                            raise ValueError("Truncated Parquet definition-level length prefix.")
                        body_off = 4 + _UNPACK_U32(raw, 0)[0]
                    else:
                        body_off = 0
                    if body_off > len(raw):
                        raise ValueError("Parquet definition-level payload exceeds page length.")
                    if enc == 0:
                        s_list, l_list, n_bytes = _decode_plain_slices(raw, body_off, n_vals)
                        col_slices[py_pos].extend(s_list)
                        col_lengths[py_pos].extend(l_list)
                        col_bytes[py_pos] += n_bytes
                    else:
                        dict_entry = dicts.get((py_pos, rg_idx))
                        if dict_entry is None or body_off >= len(raw):
                            raise ValueError("Missing Parquet dictionary page or bit-width header.")
                        d_slices, d_lens = dict_entry
                        d_size = len(d_slices)
                        bw = raw[body_off]
                        idxs = _decode_rle_bitpacked(memoryview(raw), body_off + 1, bw, n_vals)
                        if idxs and (min(idxs) < 0 or max(idxs) >= d_size):
                            raise ValueError("Parquet dictionary index out of bounds.")
                        col_slices[py_pos].extend(d_slices[i] for i in idxs)
                        row_lens = [d_lens[i] for i in idxs]
                        col_lengths[py_pos].extend(row_lens)
                        col_bytes[py_pos] += sum(row_lens)

                for py_pos, (_, name, arrow_idx, _, _) in enumerate(py_specs):
                    lengths = col_lengths[py_pos]
                    if len(lengths) != num_rows:
                        raise ValueError(f"Parquet column {name!r} decoded {len(lengths)} rows != {num_rows}.")
                    field = schema.field(arrow_idx)
                    arr = _build_string_array(col_slices[py_pos], lengths, col_bytes[py_pos], field.type)
                    if arr is None:
                        return None
                    par_arrays[name] = arr
                # Drop temporary memoryviews promptly before gc re-enables.
                col_slices.clear()
                dicts.clear()

        fallback_table = fallback_future.result() if fallback_future is not None else None
    finally:
        if fallback_pool is not None:
            fallback_pool.shutdown(wait=True)

    fields = [schema.field(schema.get_field_index(name)) for name in target_cols]
    out_cols: list[pa.Array | pa.ChunkedArray] = [
        par_arrays[name] if name in par_arrays else fallback_table.column(name)  # type: ignore[union-attr]
        for name in target_cols
    ]
    return pa.Table.from_arrays(out_cols, schema=pa.schema(fields, metadata=schema.metadata))


def read_parquet_table(
    path: str,
    columns: Sequence[str] | None = None,
    *,
    num_proc: int = 1,
    parquet_file: pq.ParquetFile | None = None,
) -> pa.Table:
    """Read a local Parquet file into a PyArrow table using parallel per-page decompression when eligible."""
    pf = parquet_file if parquet_file is not None else pq.ParquetFile(path)
    if num_proc > 1:
        table = _try_read_parquet_parallel(path, pf, columns, max_workers=num_proc)
        if table is not None:
            return table
    return pq.read_table(path, columns=list(columns) if columns is not None else None)
