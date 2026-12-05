"""Parallel per-page Parquet reader for uncompressed/compressed string columns with automatic PyArrow fallback."""

from __future__ import annotations

import mmap
import struct
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_CODEC_MAP = {
    "SNAPPY": "snappy",
    "ZSTD": "zstd",
    "GZIP": "gzip",
    "LZ4": "lz4",
    "LZ4_RAW": "lz4",
    "UNCOMPRESSED": None,
}
_INT32_MAX = (1 << 31) - 1
_UNPACK_U32 = struct.Struct("<I").unpack_from
# Minimum compressed column payload (bytes) before parallel page decode pays off over pq.read_table.
_MIN_PARALLEL_BYTES = 1 << 20


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        val |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return val, pos
        shift += 7


def _zigzag_to_int(val: int) -> int:
    return (val >> 1) ^ -(val & 1)


def _skip_thrift(buf: memoryview, pos: int, ftype: int) -> int:
    if ftype in (1, 2):
        return pos
    if ftype == 3:
        return pos + 1
    if ftype in (4, 5, 6):
        _, pos = _read_varint(buf, pos)
        return pos
    if ftype == 7:
        return pos + 8
    if ftype == 8:
        length, pos = _read_varint(buf, pos)
        return pos + length
    if ftype in (9, 10):
        hdr = buf[pos]
        pos += 1
        size = hdr >> 4
        etype = hdr & 0x0F
        if size == 15:
            size, pos = _read_varint(buf, pos)
        for _ in range(size):
            pos = _skip_thrift(buf, pos, etype)
        return pos
    if ftype == 11:
        size, pos = _read_varint(buf, pos)
        if size > 0:
            kv = buf[pos]
            pos += 1
            ktype, vtype = kv >> 4, kv & 0x0F
            for _ in range(size):
                pos = _skip_thrift(buf, pos, ktype)
                pos = _skip_thrift(buf, pos, vtype)
        return pos
    if ftype == 12:
        while True:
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
    while True:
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
    if bit_width == 0:
        return [0] * count
    out: list[int] = []
    mask = (1 << bit_width) - 1
    byte_width = (bit_width + 7) // 8
    while len(out) < count:
        hdr, pos = _read_varint(buf, pos)
        if hdr & 1:
            n_groups = hdr >> 1
            n_bytes = n_groups * bit_width
            bit_buf = int.from_bytes(buf[pos : pos + n_bytes], "little")
            pos += n_bytes
            n_take = min(n_groups * 8, count - len(out))
            for _ in range(n_take):
                out.append(bit_buf & mask)
                bit_buf >>= bit_width
        else:
            run_len = hdr >> 1
            val = int.from_bytes(buf[pos : pos + byte_width], "little")
            pos += byte_width
            out.extend([val] * min(run_len, count - len(out)))
    return out


def _decode_plain_slices(
    raw: bytes, body_off: int, n_vals: int
) -> tuple[list[memoryview], list[int]]:
    mv = memoryview(raw)
    slices: list[memoryview] = [mv[0:0]] * n_vals
    lengths: list[int] = [0] * n_vals
    pos = body_off
    unpack = _UNPACK_U32
    for i in range(n_vals):
        slen = unpack(raw, pos)[0]
        pos += 4
        slices[i] = mv[pos : pos + slen]
        lengths[i] = slen
        pos += slen
    return slices, lengths


def _build_string_array(slices: list[memoryview], lengths: list[int], target_type: pa.DataType) -> pa.Array:
    n_vals = len(lengths)
    joined = b"".join(slices)
    use_large = pa.types.is_large_string(target_type) or len(joined) >= _INT32_MAX
    arr_type = pa.large_string() if use_large else pa.string()
    off_dtype = np.int64 if use_large else np.int32
    offsets = np.empty(n_vals + 1, dtype=off_dtype)
    offsets[0] = 0
    np.cumsum(np.fromiter(lengths, dtype=off_dtype, count=n_vals), dtype=off_dtype, out=offsets[1:])
    arr = pa.Array.from_buffers(arr_type, n_vals, [None, pa.py_buffer(offsets), pa.py_buffer(joined)])
    return arr if arr.type == target_type else arr.cast(target_type)


def _try_read_parquet_parallel(
    path: str,
    pf: pq.ParquetFile,
    columns: Sequence[str] | None,
    max_workers: int,
) -> pa.Table | None:
    if max_workers <= 1 or pf.metadata.num_rows == 0:
        return None

    schema = pf.schema_arrow
    target_cols = list(columns) if columns is not None else list(schema.names)
    col_indices = [schema.get_field_index(name) for name in target_cols]
    if any(idx < 0 for idx in col_indices):
        return None

    total_comp_bytes = 0
    col_is_opt: list[bool] = []
    for col_idx in col_indices:
        field = schema.field(col_idx)
        if not (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)):
            return None
        descr = pf.metadata.schema.column(col_idx)
        if descr.max_repetition_level != 0 or descr.max_definition_level > 1:
            return None
        col_is_opt.append(descr.max_definition_level == 1)
        for rg_idx in range(pf.num_row_groups):
            cm = pf.metadata.row_group(rg_idx).column(col_idx)
            if cm.physical_type != "BYTE_ARRAY" or cm.compression not in _CODEC_MAP:
                return None
            if cm.statistics is None or not cm.statistics.has_null_count or cm.statistics.null_count != 0:
                return None
            total_comp_bytes += cm.total_compressed_size

    if total_comp_bytes < _MIN_PARALLEL_BYTES:
        return None

    codecs: dict[str, pa.Codec | None] = {}
    tasks: list[tuple[int, int, int, int, int, int, dict[int, int], str, bool]] = []
    with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        mv = memoryview(mm)
        try:
            for c_pos, col_idx in enumerate(col_indices):
                is_opt = col_is_opt[c_pos]
                for rg_idx in range(pf.num_row_groups):
                    cm = pf.metadata.row_group(rg_idx).column(col_idx)
                    comp = cm.compression
                    if comp not in codecs:
                        cname = _CODEC_MAP[comp]
                        codecs[comp] = pa.Codec(cname) if cname is not None else None
                    start = cm.dictionary_page_offset if cm.has_dictionary_page else cm.data_page_offset
                    end = start + cm.total_compressed_size
                    pos = start
                    while pos < end:
                        ptype, usz, csz, sub, dpos = _parse_page_header(mv, pos)
                        if sub is None or ptype not in (0, 2) or usz < 0 or csz < 0:
                            return None
                        if ptype == 0 and sub.get(2) not in (0, 2, 8):
                            return None
                        tasks.append((c_pos, rg_idx, ptype, dpos, csz, usz, sub, comp, is_opt))
                        pos = dpos + csz

            if len(tasks) < 2:
                return None

            def _decompress(task):
                _, _, _, dpos, csz, usz, _, comp, _ = task
                codec = codecs[comp]
                if codec is None:
                    return bytes(mv[dpos : dpos + csz])
                return codec.decompress(mv[dpos : dpos + csz], decompressed_size=usz, asbytes=True)

            # Phase 1: 100% GIL-free parallel decompression across all pinned CPU workers.
            with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
                raw_pages = list(pool.map(_decompress, tasks))
        finally:
            mv.release()

    # Phase 2: zero-contention single-copy string assembly into one contiguous Arrow buffer per column.
    dicts: dict[tuple[int, int], tuple[list[memoryview], list[int]]] = {}
    col_slices: list[list[memoryview]] = [[] for _ in col_indices]
    col_lengths: list[list[int]] = [[] for _ in col_indices]

    for task, raw in zip(tasks, raw_pages, strict=True):
        c_pos, rg_idx, ptype, _, _, _, sub, _, is_opt = task
        if ptype == 2:
            dicts[(c_pos, rg_idx)] = _decode_plain_slices(raw, 0, sub[1])
            continue
        n_vals = sub[1]
        enc = sub[2]
        body_off = (4 + _UNPACK_U32(raw, 0)[0]) if is_opt else 0
        if enc == 0:
            s_list, l_list = _decode_plain_slices(raw, body_off, n_vals)
            col_slices[c_pos].extend(s_list)
            col_lengths[c_pos].extend(l_list)
        else:
            d_slices, d_lens = dicts[(c_pos, rg_idx)]
            bw = raw[body_off]
            idxs = _decode_rle_bitpacked(memoryview(raw), body_off + 1, bw, n_vals)
            col_slices[c_pos].extend(d_slices[i] for i in idxs)
            col_lengths[c_pos].extend(d_lens[i] for i in idxs)

    fields = [schema.field(idx) for idx in col_indices]
    arrays = [
        _build_string_array(slices, lengths, field.type)
        for slices, lengths, field in zip(col_slices, col_lengths, fields, strict=True)
    ]
    return pa.Table.from_arrays(arrays, schema=pa.schema(fields))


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
        try:
            table = _try_read_parquet_parallel(path, pf, columns, max_workers=num_proc)
            if table is not None:
                return table
        except Exception:
            pass
    return pq.read_table(path, columns=list(columns) if columns is not None else None)
