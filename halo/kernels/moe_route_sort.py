"""Expert-sorted routing for the grouped-GEMM MoE compute. On CUDA a counting sort in three Triton launches, sized by
the dispatch's host-side receive counts or, at ``ep_size`` 1, by every slot; off CUDA the torch construction."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.histogram import sync_free_bincount
from halo.kernels.moe_permute import build_inv_map

# Whole rows of the padded top_k, so every slot of a row lands in the one program that builds its ``inv_map``.
_BLOCK_SLOTS = 1024
_LANE_BITS = (_BLOCK_SLOTS - 1).bit_length()
_STATIC_BLOCK_SLOTS = 256
# Elements of one scan tile, blocks x padded local experts.
_SCAN_TILE = 2048
RECEIVE_COUNTS_DISAGREE = "DeepEP receive counts disagree with the received expert ids"
# At ep_size 1 no dispatch pads, so an id outside the local range came from the routing itself.
NONLOCAL_EXPERT_ID_MESSAGE = (
    "An expert id outside the local experts at ep_size 1, where the routing hands over only local ids"
)


@triton.jit
def _block_slots(experts_ptr, n_rows, n_local, TOP_K: tl.constexpr, K_PAD: tl.constexpr, ROWS: tl.constexpr):
    # This program's ROWS rows as ROWS * K_PAD lanes in slot order; lanes past TOP_K or the last row hold no slot.
    lane = tl.arange(0, ROWS * K_PAD)
    row = tl.program_id(0).to(tl.int64) * ROWS + lane // K_PAD
    k = lane % K_PAD
    exists = (row < n_rows) & (k < TOP_K)
    slot = row * TOP_K + k
    expert = tl.load(experts_ptr + slot, mask=exists, other=-1)
    local = exists & (expert >= 0) & (expert < n_local)
    return lane, slot, exists, expert, local


# The row, block and slot counts change every dispatch; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_rows"])
def _histogram_kernel(
    experts_ptr,
    hist_ptr,
    n_rows,
    n_local,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
):
    # hist[b, e] = the local slots of block b routed to expert e.
    _, _, _, expert, local = _block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
    counts = tl.histogram(tl.where(local, expert, 0).to(tl.int32), E_PAD, mask=local)
    tl.store(hist_ptr + tl.program_id(0).to(tl.int64) * E_PAD + tl.arange(0, E_PAD), counts)


@triton.jit(do_not_specialize=["n_blocks", "n_valid"])
def _scan_kernel(
    hist_ptr, offs_ptr, shift_ptr, ok_ptr, n_blocks, n_local, n_valid, E_PAD: tl.constexpr, CHUNK: tl.constexpr
):
    # offs[e] = the end of expert e's group, its slots and every lower expert's summed over the blocks.
    # shift[b, e] = where block b's first expert-e slot lands, minus that slot's position in the block's sorted order.
    # ok = the local slots number n_valid, the host count that sized the outputs.
    e = tl.arange(0, E_PAD)
    totals = tl.zeros((E_PAD,), dtype=tl.int32)
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        h = tl.load(hist_ptr + b[:, None] * E_PAD + e[None, :], mask=(b < n_blocks)[:, None], other=0)
        totals += tl.sum(h, axis=0)
    end = tl.cumsum(totals, axis=0)
    tl.store(offs_ptr + e, end, mask=e < n_local)
    running = end - totals
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        tile = b[:, None] * E_PAD + e[None, :]
        in_range = (b < n_blocks)[:, None]
        h = tl.load(hist_ptr + tile, mask=in_range, other=0)
        block_start = running[None, :] + tl.cumsum(h, axis=0) - h
        first_in_block = tl.cumsum(h, axis=1) - h
        tl.store(shift_ptr + tile, block_start - first_in_block, mask=in_range)
        running += tl.sum(h, axis=0)
    tl.store(ok_ptr, (tl.sum(totals, axis=0) == n_valid).to(tl.int32))


@triton.jit(do_not_specialize=["n_rows", "n_valid"])
def _place_kernel(
    experts_ptr,
    weights_ptr,
    shift_ptr,
    dest_ptr,
    sorted_token_ptr,
    sorted_weight_ptr,
    sorted_expert_ptr,
    inv_map_ptr,
    n_rows,
    n_local,
    n_valid,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
    LANE_BITS: tl.constexpr,
):
    lane, slot, exists, expert, local = _block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
    pid = tl.program_id(0).to(tl.int64)
    # The block's slots by expert, in slot order within one: (expert, lane) packed in one int64 and sorted, the
    # non-local slots keyed past every expert. A sorted lane's position is its index ``lane``.
    key = tl.where(local, expert, n_local).to(tl.int64)
    packed = tl.sort((key << LANE_BITS) | lane.to(tl.int64))
    s_key = packed >> LANE_BITS
    s_lane = packed - (s_key << LANE_BITS)
    s_local = s_key < n_local
    shift = tl.load(shift_ptr + pid * E_PAD + s_key, mask=s_local, other=0).to(tl.int64)
    s_dest = tl.where(s_local, shift + lane, n_valid)
    s_row = pid * ROWS + s_lane // K_PAD
    s_slot = s_row * TOP_K + s_lane % K_PAD
    tl.store(sorted_token_ptr + s_dest, s_row, mask=s_local)
    tl.store(sorted_weight_ptr + s_dest, tl.load(weights_ptr + s_slot, mask=s_local), mask=s_local)
    tl.store(sorted_expert_ptr + s_dest, s_key, mask=s_local)
    # Back in slot order by a sort on the lane (every lane distinct), then each row's sorted positions ascending, its
    # non-local slots last as the sentinel n_valid.
    dest = tl.sort((s_lane << 32) | s_dest) - (lane.to(tl.int64) << 32)
    tl.store(dest_ptr + slot, dest.to(tl.int32), mask=exists)
    row_dest = tl.sort(tl.reshape(dest, ROWS, K_PAD), dim=1)
    tl.store(inv_map_ptr + tl.reshape(slot, ROWS, K_PAD), row_dest, mask=tl.reshape(exists, ROWS, K_PAD))


class _CountingSort(torch.autograd.Function):
    """Only the gate weights carry a gradient, each slot's read back at its sorted position."""

    @staticmethod
    def forward(
        ctx, weights: torch.Tensor, experts: torch.Tensor, num_local_experts: int, counts: tuple[int, ...] | None
    ):
        n_rows, top_k = experts.shape
        device = experts.device
        k_pad = triton.next_power_of_2(top_k)
        rows = _BLOCK_SLOTS // k_pad
        e_pad = triton.next_power_of_2(num_local_experts)
        n_blocks = triton.cdiv(n_rows, rows)
        n_valid = n_rows * top_k if counts is None else sum(counts)
        experts, weights = experts.contiguous(), weights.contiguous()
        hist = torch.empty((n_blocks, e_pad), dtype=torch.int32, device=device)
        shift = torch.empty_like(hist)
        offs = torch.empty(num_local_experts, dtype=torch.int32, device=device)
        ok = torch.empty(1, dtype=torch.int32, device=device)
        dest = torch.empty(n_rows * top_k, dtype=torch.int32, device=device)
        sorted_token_idx = torch.empty(n_valid, dtype=torch.long, device=device)
        sorted_weights = torch.empty(n_valid, dtype=weights.dtype, device=device)
        sorted_expert_ids = torch.empty(n_valid, dtype=experts.dtype, device=device)
        inv_map = torch.empty((n_rows, top_k), dtype=torch.long, device=device)
        block = {"TOP_K": top_k, "K_PAD": k_pad, "ROWS": rows, "E_PAD": e_pad}
        _histogram_kernel[(n_blocks,)](experts, hist, n_rows, num_local_experts, **block)
        _scan_kernel[(1,)](
            hist, offs, shift, ok, n_blocks, num_local_experts, n_valid, E_PAD=e_pad, CHUNK=max(1, _SCAN_TILE // e_pad)
        )
        # Before the placement, as a wrong total would write past the outputs the counts sized or leave them short.
        torch._assert_async(ok, NONLOCAL_EXPERT_ID_MESSAGE if counts is None else RECEIVE_COUNTS_DISAGREE)
        _place_kernel[(n_blocks,)](
            experts,
            weights,
            shift,
            dest,
            sorted_token_idx,
            sorted_weights,
            sorted_expert_ids,
            inv_map,
            n_rows,
            num_local_experts,
            n_valid,
            LANE_BITS=_LANE_BITS,
            **block,
        )
        ctx.save_for_backward(dest)
        ctx.weights_shape = weights.shape
        ctx.mark_non_differentiable(sorted_token_idx, sorted_expert_ids, offs, inv_map)
        # The integer outputs take no gradient; materialized, each would cost a zero-fill in every backward.
        ctx.set_materialize_grads(False)
        return sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map

    @staticmethod
    def backward(ctx, _token_grad, sorted_weights_grad, _expert_grad, _offs_grad, _inv_map_grad):
        if sorted_weights_grad is None:
            return None, None, None, None
        (dest,) = ctx.saved_tensors
        # The zero padded on at n_valid is every non-local slot's gradient. gather, as index_select takes a separate
        # kernel for an index of up to 16 rows: one kernel at every receive size, loaded by the warm-up.
        grad = F.pad(sorted_weights_grad, (0, 1)).gather(0, dest)
        return grad.view(ctx.weights_shape), None, None, None


# Eager under torch.compile, as its kernels are already fused and, traced, the host counts would become graph inputs
# that change every step.
@torch.compiler.disable
def _counting_sort(
    experts: torch.Tensor, weights: torch.Tensor, num_local_experts: int, counts: tuple[int, ...] | None
):
    return _CountingSort.apply(weights, experts, num_local_experts, counts)


def _argsort_routing(
    experts: torch.Tensor, weights: torch.Tensor, num_local_experts: int, counts: tuple[int, ...] | None
):
    """``counts`` sizes the compaction, None when every id is local."""
    n_rows, top_k = experts.shape
    flat_experts = experts.reshape(-1)
    flat_weights = weights.reshape(-1)
    flat_token_idx = torch.arange(n_rows, device=experts.device).unsqueeze(1).expand(-1, top_k).reshape(-1)
    valid = (flat_experts >= 0) & (flat_experts < num_local_experts)
    if counts is None:
        # An id outside the range would be sorted in as an expert of its own, misaligning the groups.
        torch._assert_async(valid.all(), NONLOCAL_EXPERT_ID_MESSAGE)
    else:
        num_valid = sum(counts)
        # A count that disagrees with the received ids would silently truncate or -1-pad the compaction.
        torch._assert_async(valid.sum() == num_valid, RECEIVE_COUNTS_DISAGREE)
        valid_idx = torch.nonzero_static(valid, size=num_valid).squeeze(1)
        flat_experts = flat_experts[valid_idx]
        flat_weights = flat_weights[valid_idx]
        flat_token_idx = flat_token_idx[valid_idx]
    order = torch.argsort(flat_experts, stable=True)
    sorted_expert_ids = flat_experts[order]
    sorted_token_idx = flat_token_idx[order]
    # unique_consecutive(return_counts=True) would size its output from the run count.
    offs = torch.cumsum(sync_free_bincount(sorted_expert_ids, num_local_experts, dtype=torch.long), 0).to(torch.int32)
    inv_map = build_inv_map(sorted_token_idx, n_rows, top_k)
    return sorted_token_idx, flat_weights[order], sorted_expert_ids, offs, inv_map


def sort_routing_by_expert(
    experts: torch.Tensor, weights: torch.Tensor, num_local_experts: int, counts: tuple[int, ...] | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each local expert's slots in slot order, ids outside ``[0, num_local_experts)`` (DeepEP's ``-1``) dropped,
    ``offs`` the int32 group ends. ``counts[e]`` is the host-side slot count of expert ``e``, None when every id is
    local; a size that disagrees with the ids trips a device-side assert. On CUDA nothing is read back and the kernels
    take only unspecialized launch scalars, so one compile serves every receive, where the torch argsort picks kernels
    by slot count. A per-sort copy of the counts would stage through a pinned host block and grow the pinned pool. Both
    paths return the same integers in the same order."""
    if counts is not None and len(counts) != num_local_experts:
        raise ValueError(f"{len(counts)} receive counts for {num_local_experts} local experts")
    if experts.is_cuda:
        return _counting_sort(experts, weights, num_local_experts, counts)
    return _argsort_routing(experts, weights, num_local_experts, counts)


@triton.jit(do_not_specialize=["n_blocks"])
def _scan_static_cap_kernel(
    hist_ptr,
    offs_ptr,
    shift_ptr,
    n_blocks,
    n_local,
    E_PAD: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Prefix-sum per-block expert histograms into ``offs[E_local]`` and ``shift[n_blocks, E_PAD]`` with no host count."""
    e = tl.arange(0, E_PAD)
    totals = tl.zeros((E_PAD,), dtype=tl.int32)
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        h = tl.load(hist_ptr + b[:, None] * E_PAD + e[None, :], mask=(b < n_blocks)[:, None], other=0)
        totals += tl.sum(h, axis=0)
    end = tl.cumsum(totals, axis=0)
    tl.store(offs_ptr + e, end, mask=e < n_local)
    running = end - totals
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        tile = b[:, None] * E_PAD + e[None, :]
        in_range = (b < n_blocks)[:, None]
        h = tl.load(hist_ptr + tile, mask=in_range, other=0)
        block_start = running[None, :] + tl.cumsum(h, axis=0) - h
        first_in_block = tl.cumsum(h, axis=1) - h
        tl.store(shift_ptr + tile, block_start - first_in_block, mask=in_range)
        running += tl.sum(h, axis=0)


@triton.jit(do_not_specialize=["n_rows", "n_cap"])
def _place_static_cap_kernel(
    experts_ptr,
    weights_ptr,
    shift_ptr,
    dest_ptr,
    sorted_token_ptr,
    sorted_weight_ptr,
    sorted_expert_ptr,
    inv_map_ptr,
    n_rows,
    n_local,
    n_cap,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
    LANE_BITS: tl.constexpr,
    WRITE_EXPERT: tl.constexpr = True,
    INT32_SORT: tl.constexpr = False,
):
    lane, slot, exists, expert, local = _block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
    pid = tl.program_id(0).to(tl.int64)
    if INT32_SORT:
        lane32 = lane.to(tl.int32)
        key32 = tl.where(local, expert, n_local).to(tl.int32)
        packed32 = tl.sort((key32 << LANE_BITS) | lane32)
        s_key32 = packed32 >> LANE_BITS
        s_lane32 = packed32 - (s_key32 << LANE_BITS)
        s_local = s_key32 < n_local
        shift32 = tl.load(shift_ptr + pid * E_PAD + s_key32.to(tl.int64), mask=s_local, other=0).to(tl.int32)
        s_dest32 = tl.where(s_local, shift32 + lane32, n_cap.to(tl.int32))
        s_dest = s_dest32.to(tl.int64)
        s_row = pid * ROWS + (s_lane32 // K_PAD).to(tl.int64)
        s_slot = s_row * TOP_K + (s_lane32 % K_PAD).to(tl.int64)
        tl.store(sorted_token_ptr + s_dest, s_row, mask=s_local)
        tl.store(sorted_weight_ptr + s_dest, tl.load(weights_ptr + s_slot, mask=s_local), mask=s_local)
        if WRITE_EXPERT:
            tl.store(sorted_expert_ptr + s_dest, s_key32.to(tl.int64), mask=s_local)
        dest32 = tl.sort((s_lane32 << (31 - LANE_BITS)) | s_dest32) - (lane32 << (31 - LANE_BITS))
        tl.store(dest_ptr + slot, dest32, mask=exists)
        row_dest32 = tl.sort(tl.reshape(dest32, ROWS, K_PAD), dim=1)
        tl.store(
            inv_map_ptr + tl.reshape(slot, ROWS, K_PAD),
            row_dest32.to(tl.int64),
            mask=tl.reshape(exists, ROWS, K_PAD),
        )
    else:
        key = tl.where(local, expert, n_local).to(tl.int64)
        packed = tl.sort((key << LANE_BITS) | lane.to(tl.int64))
        s_key = packed >> LANE_BITS
        s_lane = packed - (s_key << LANE_BITS)
        s_local = s_key < n_local
        shift = tl.load(shift_ptr + pid * E_PAD + s_key, mask=s_local, other=0).to(tl.int64)
        s_dest = tl.where(s_local, shift + lane, n_cap)
        s_row = pid * ROWS + s_lane // K_PAD
        s_slot = s_row * TOP_K + s_lane % K_PAD
        tl.store(sorted_token_ptr + s_dest, s_row, mask=s_local)
        tl.store(sorted_weight_ptr + s_dest, tl.load(weights_ptr + s_slot, mask=s_local), mask=s_local)
        if WRITE_EXPERT:
            tl.store(sorted_expert_ptr + s_dest, s_key, mask=s_local)
        dest = tl.sort((s_lane << 32) | s_dest) - (lane.to(tl.int64) << 32)
        tl.store(dest_ptr + slot, dest.to(tl.int32), mask=exists)
        row_dest = tl.sort(tl.reshape(dest, ROWS, K_PAD), dim=1)
        tl.store(inv_map_ptr + tl.reshape(slot, ROWS, K_PAD), row_dest, mask=tl.reshape(exists, ROWS, K_PAD))


class _StaticCapCountingSort(torch.autograd.Function):
    """Device-only static-capacity counting sort with zero host synchronization."""

    @staticmethod
    def forward(ctx, weights: torch.Tensor, experts: torch.Tensor, num_local_experts: int):
        sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, dest = sort_routing_static_cap_raw(
            experts, weights, num_local_experts
        )
        ctx.save_for_backward(dest)
        ctx.weights_shape = weights.shape
        ctx.mark_non_differentiable(sorted_token_idx, sorted_expert_ids, offs, inv_map)
        ctx.set_materialize_grads(False)
        return sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map

    @staticmethod
    def backward(ctx, _token_grad, sorted_weights_grad, _expert_grad, _offs_grad, _inv_map_grad):
        if sorted_weights_grad is None:
            return None, None, None
        (dest,) = ctx.saved_tensors
        grad = F.pad(sorted_weights_grad, (0, 1)).gather(0, dest)
        return grad.view(ctx.weights_shape), None, None


def sort_routing_static_cap_raw(
    experts: torch.Tensor, weights: torch.Tensor, num_local_experts: int, *, need_expert_ids: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Raw (non-autograd) zero-sync static-cap sort returning ``(tok_idx, weights, exp_ids, offs, inv_map, dest)``."""
    n_rows, top_k = experts.shape
    n_cap = n_rows * top_k
    device = experts.device
    if not experts.is_cuda:
        flat_experts = experts.reshape(-1)
        flat_weights = weights.reshape(-1)
        flat_token_idx = torch.arange(n_rows, device=device).unsqueeze(1).expand(-1, top_k).reshape(-1)
        valid = (flat_experts >= 0) & (flat_experts < num_local_experts)
        valid_pos = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        v_exp = flat_experts.index_select(0, valid_pos)
        v_w = flat_weights.index_select(0, valid_pos)
        v_tok = flat_token_idx.index_select(0, valid_pos)
        order = torch.argsort(v_exp, stable=True)
        n_valid = int(order.numel())
        s_exp_v = v_exp.index_select(0, order)
        s_tok_v = v_tok.index_select(0, order)
        s_w_v = v_w.index_select(0, order)

        offs = torch.cumsum(sync_free_bincount(s_exp_v, num_local_experts, dtype=torch.long), 0).to(torch.int32)
        sorted_token_idx = torch.zeros(n_cap, dtype=torch.long, device=device)
        sorted_expert_ids = torch.zeros(n_cap, dtype=experts.dtype, device=device) if need_expert_ids else experts.new_empty(0)
        if n_valid > 0:
            sorted_token_idx[:n_valid] = s_tok_v
            if need_expert_ids:
                sorted_expert_ids[:n_valid] = s_exp_v
        sorted_weights = (
            torch.cat([s_w_v, weights.new_zeros(n_cap - n_valid)], dim=0) if n_valid < n_cap else s_w_v
        )
        inv_map = build_inv_map(s_tok_v, n_rows, top_k)
        inv_map = torch.where(inv_map == n_valid, n_cap, inv_map)
        dest = torch.full((n_cap,), n_cap, dtype=torch.long, device=device)
        if n_valid > 0:
            dest[valid_pos.index_select(0, order)] = torch.arange(n_valid, dtype=torch.long, device=device)
        return sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, dest

    k_pad = triton.next_power_of_2(top_k)
    block_slots = max(_STATIC_BLOCK_SLOTS, k_pad)
    lane_bits = (block_slots - 1).bit_length()
    rows = block_slots // k_pad
    e_pad = triton.next_power_of_2(num_local_experts)
    n_blocks = triton.cdiv(n_rows, rows)
    use_int32_sort = (num_local_experts < (1 << (31 - lane_bits))) and (n_cap < (1 << (31 - lane_bits)))
    experts_c, weights_c = experts.contiguous(), weights.contiguous()
    hist = torch.empty((n_blocks, e_pad), dtype=torch.int32, device=device)
    shift = torch.empty_like(hist)
    offs = torch.empty(num_local_experts, dtype=torch.int32, device=device)
    dest = torch.empty(n_cap, dtype=torch.int32, device=device)
    sorted_token_idx = torch.zeros(n_cap, dtype=torch.long, device=device)
    sorted_weights = torch.zeros(n_cap, dtype=weights.dtype, device=device)
    sorted_expert_ids = (
        torch.zeros(n_cap, dtype=experts.dtype, device=device)
        if need_expert_ids
        else experts.new_empty(0)
    )
    inv_map = torch.empty((n_rows, top_k), dtype=torch.long, device=device)
    if n_rows > 0:
        block = {"TOP_K": top_k, "K_PAD": k_pad, "ROWS": rows, "E_PAD": e_pad}
        _histogram_kernel[(n_blocks,)](experts_c, hist, n_rows, num_local_experts, **block)
        _scan_static_cap_kernel[(1,)](
            hist, offs, shift, n_blocks, num_local_experts, E_PAD=e_pad, CHUNK=max(1, _SCAN_TILE // e_pad)
        )
        _place_static_cap_kernel[(n_blocks,)](
            experts_c,
            weights_c,
            shift,
            dest,
            sorted_token_idx,
            sorted_weights,
            sorted_expert_ids if need_expert_ids else sorted_token_idx,
            inv_map,
            n_rows,
            num_local_experts,
            n_cap,
            LANE_BITS=lane_bits,
            WRITE_EXPERT=need_expert_ids,
            INT32_SORT=use_int32_sort,
            **block,
        )
    else:
        offs.zero_()
    return sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, dest


@torch.compiler.disable
def sort_routing_static_cap(
    experts: torch.Tensor, weights: torch.Tensor, num_local_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync counting sort into fixed ``n_rows * top_k`` static buffers (CUDA and CPU)."""
    if experts.is_cuda:
        return _StaticCapCountingSort.apply(weights, experts, num_local_experts)
    tok, w, exp, offs, inv_map, _dest = sort_routing_static_cap_raw(experts, weights, num_local_experts)
    return tok, w, exp, offs, inv_map


def warm_route_sort_kernels(top_k: int, num_local_experts: int, device: torch.device) -> None:
    """Sort one synthetic receive forward and backward with grad enabled; one call covers every receive size, with
    counts or without. The ids and weights carry the dtypes the expert compute is handed: int64 (DeepEP's
    ``topk_idx_t``, the routers' top-k) and fp32 (DeepEP's, and every family's routing casts to it)."""
    experts = torch.zeros((1, top_k), dtype=torch.long, device=device)
    weights = torch.zeros((1, top_k), dtype=torch.float32, device=device, requires_grad=True)
    counts = (top_k,) + (0,) * (num_local_experts - 1)
    sorted_weights = sort_routing_by_expert(experts, weights, num_local_experts, counts)[1]
    torch.autograd.grad(sorted_weights.sum(), weights)
    if device.type == "cuda":
        static_weights = sort_routing_static_cap(experts, weights, num_local_experts)[1]
        torch.autograd.grad(static_weights.sum(), weights)
