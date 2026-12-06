"""The flattened varlen input of a packed GRPO micro-batch: its rows concatenated into one ``[1, N]`` sequence whose
positions restart per row, the document markers the family's mixers read, and the hidden positions each row scores."""

from typing import NamedTuple

import torch

from halo.models.segment_markers import SegmentMarkers, positions_restart, segment_marker_kwargs


class PackedRows(NamedTuple):
    """``input_ids`` and ``position_ids`` are ``[1, N]``; ``kwargs`` the markers to forward beside them (empty for one
    document, which runs as the per-row path does); ``hidden_index`` the flat positions whose hidden states predict each
    row's real completion tokens, row after row."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    kwargs: dict
    hidden_index: torch.Tensor


def _move_marker_kwargs(kwargs: dict, device: torch.device) -> dict:
    """Coalesce unique int32 marker tensors (``seq_idx``, ``cu_seq_lens``) into one pinned async H2D copy on CUDA."""
    if not kwargs or device.type == "cpu":
        return kwargs
    unique: dict[int, torch.Tensor] = {}
    for value in kwargs.values():
        if torch.is_tensor(value):
            unique[id(value)] = value
    if not unique:
        return kwargs
    moved: dict[int, torch.Tensor] = {}
    if device.type == "cuda":
        i32_items = [(vid, t) for vid, t in unique.items() if t.dtype == torch.int32]
        if i32_items:
            total_i32 = sum(t.numel() for _, t in i32_items)
            host_i32 = torch.empty(total_i32, dtype=torch.int32, pin_memory=True)
            offset = 0
            slices: list[tuple[int, int, int, torch.Size]] = []
            for vid, t in i32_items:
                n = t.numel()
                host_i32[offset : offset + n].copy_(t.reshape(-1))
                slices.append((vid, offset, n, t.shape))
                offset += n
            dev_i32 = host_i32.to(device, non_blocking=True)
            for vid, start, n, shape in slices:
                moved[vid] = dev_i32[start : start + n].view(shape)
        for vid, t in unique.items():
            if vid not in moved:
                moved[vid] = t.pin_memory().to(device, non_blocking=True)
    else:
        for vid, t in unique.items():
            moved[vid] = t.to(device, non_blocking=True)
    return {key: moved.get(id(value), value) for key, value in kwargs.items()}


def build_packed_rows(
    input_ids: torch.Tensor,
    spans: list[tuple[int, int]],
    widths: list[int],
    markers: SegmentMarkers,
    align_to: int = 1,
) -> PackedRows:
    """Rows ``input_ids[i, lo:hi]`` for ``(lo, hi)`` in ``spans``, flattened. ``widths[i]`` is how many trailing
    positions row ``i`` scores (the per-row path's ``hidden[:, :-1][:, -width:]``), so its hidden positions are the
    ``width`` before its last token. When ``align_to > 1``, appends an isolated unscored tail document so total tokens
    are a multiple of ``align_to`` (quantizing cuBLASLt GEMM shapes and Mamba chunks without affecting any scored
    token's output or gradient)."""
    if not spans:
        raise ValueError("build_packed_rows requires at least one span")
    row_width = input_ids.size(1)
    n_real = sum(hi - lo for lo, hi in spans)
    pad = (-n_real) % align_to if align_to > 1 else 0
    n_tokens = n_real + pad
    n_hidden = sum(widths)
    device = input_ids.device
    use_pinned = device.type == "cuda"
    host_i64 = torch.empty(2 * n_tokens + n_hidden, dtype=torch.int64, pin_memory=use_pinned)
    src = host_i64[:n_tokens]
    pos = host_i64[n_tokens : 2 * n_tokens]
    hid = host_i64[2 * n_tokens :]
    cursor = 0
    hid_cursor = 0
    for i, ((lo, hi), width) in enumerate(zip(spans, widths, strict=True)):
        length = hi - lo
        torch.arange(i * row_width + lo, i * row_width + hi, dtype=torch.int64, out=src[cursor : cursor + length])
        torch.arange(length, dtype=torch.int64, out=pos[cursor : cursor + length])
        end = cursor + length
        torch.arange(end - 1 - width, end - 1, dtype=torch.int64, out=hid[hid_cursor : hid_cursor + width])
        cursor = end
        hid_cursor += width
    if pad:
        # Reuse the first real token's index so the isolated tail stays in-vocabulary; positions restart at 0 so
        # seq_idx and cu_seq_lens isolate it, and hidden_index excludes it so its loss gradient is identically zero.
        src[cursor:].fill_(spans[0][0])
        torch.arange(pad, dtype=torch.int64, out=pos[cursor:])
    pos_2d = pos.unsqueeze(0)
    kwargs = segment_marker_kwargs(pos_2d, markers) if positions_restart(pos_2d) else {}
    dev_i64 = host_i64 if device.type == "cpu" else host_i64.to(device, non_blocking=True)
    dev_src = dev_i64[:n_tokens]
    dev_pos = dev_i64[n_tokens : 2 * n_tokens].unsqueeze(0)
    dev_hid = dev_i64[2 * n_tokens :]
    return PackedRows(
        input_ids.reshape(-1)[dev_src].unsqueeze(0),
        dev_pos,
        _move_marker_kwargs(kwargs, device),
        dev_hid,
    )
