"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step bumps ``_version`` itself, as its Triton stores are
invisible to ATen and the low-precision weight cache keys on the counter."""

import functools
import logging
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.distributed.tensor import DTensor

from halo.env import env_flag

from halo.optimizers.adamw_fp8_sqrtv import (
    FP8_MAX_TENSORS_PER_LAUNCH,
    _FP8FusedUpdate,
    box_fp8_state_dict,
    dequantize_fp8_moment_to_bf16,
    fp8_sqrtv_enabled,
    fused_adam_fp8_sqrtv_step,
    init_fp8_sqrtv_state,
    is_fp8_sqrtv_eligible,
    is_fp8_sqrtv_state,
    make_fp8_fused_update,
    quantize_moment_to_fp8_blockwise,
    unbox_fp8_state_entry,
)
from halo.optimizers.param_groups import decay_groups
from halo.optimizers.step_skip import DeviceStepSkipMixin, write_unless_skipped
from halo.optimizers.stochastic_rounding import (
    SR_BLOCK_SIZE,
    _splitmix64,
    require_param_names,
    sr_param_index,
    sr_round_to_bf16,
    sr_seed_pair,
    stochastic_round_to_bf16,
)
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Key of this optimizer's rounding noise; Muon keys its own, so the two never share a stream.
_SR_KEY = 0xB165EED
# One thread per Philox lane of four elements, which beats Triton's default 4 warps on a memory-bound step.
_ADAM_NUM_WARPS = SR_BLOCK_SIZE // 4 // 32
# Rows of the int64 index table (_launch_tables): first program, element count, seed, each role's element offset.
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_SEED = tl.constexpr(2)
_ROW_P = tl.constexpr(3)
_ROW_GRAD = tl.constexpr(4)
_ROW_EA = tl.constexpr(5)
_ROW_EASQ = tl.constexpr(6)
_ROLE_ROWS = tuple(row.value for row in (_ROW_P, _ROW_GRAD, _ROW_EA, _ROW_EASQ))
_INDEX_ROWS = _ROW_EASQ.value + 1
# Rows of the fp32 scalar table, in _FusedUpdate.hparams order.
_ROW_BETA1 = tl.constexpr(0)
_ROW_BETA2 = tl.constexpr(1)
_ROW_STEP_SIZE = tl.constexpr(2)
_ROW_BC2_SQRT = tl.constexpr(3)
_ROW_EPS = tl.constexpr(4)
_ROW_WD_FACTOR = tl.constexpr(5)
# 1 - beta from the float64 betas, as the eager step and the bias corrections take it: 1 minus the fp32-rounded beta
# is off by that rounding over 1 - beta (1.3e-5 relative at beta2 0.999), which the bias correction does not cancel.
_ROW_ONE_MINUS_BETA1 = tl.constexpr(6)
_ROW_ONE_MINUS_BETA2 = tl.constexpr(7)
# Each program binary-searches its launch's first-program row, one probe per halving: 8 probes at this cap.
_MAX_TENSORS_PER_LAUNCH = 256
# Hopper, Blackwell, and RTX PRO Blackwell share the multi-tensor fused launch (up to 256 tensors per launch).
_MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(9, 0), (10, 0), (10, 3), (12, 0)})
_HPARAM_ROWS = _ROW_ONE_MINUS_BETA2.value + 1
_MAX_STAGING_SLOTS_PER_DEVICE = 16
# Per CUDA device index: list of [event | None, index_pinned_buf, hparams_pinned_buf].
_staging_pool: dict[int, list[list[Any]]] = {}
# A program's lookup and table reads run once for all its blocks (the two 1 - beta reads run per block), so a block
# costs about what a lone launch's program does; more would leave a launch of small tensors too few programs to fill
# the GPU.
_BLOCKS_PER_PROGRAM = 16
# 64K registers over 2,048 threads, a lone tensor's launch's count. Uncapped, the per-tensor scalars a program holds
# across its blocks take 48, and an SM fits 5 programs instead of 8. On Hopper (sm_90), 48 regs fits 5 CTAs/SM
# (1280 threads/SM) with zero spills and reaches 4.15 TB/s on H200 mixed R/W HBM3e.
_ADAM_MAX_REGISTERS = 32
_HOPPER_ADAM_MAX_REGISTERS = 48
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
_DIVISIBILITY = tl.constexpr(16)
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit
def _program_blocks(
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The tensor slot this program steps, its element count and the range ``[first, end)`` of its blocks. The slot is
    binary-searched in the sorted first-program row; a probe past ``num_tensors`` reads the last tensor's entry."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
    # Hinted on the load, as Triton drops a hint applied to the value this call returns.
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, _DIVISIBILITY)
    first = (pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
    return tensor, n_elements, first, tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused Adam step for a group of bf16 params: reads bf16, computes fp32, stochastically rounds the writes.
    A block's index within its tensor keys the noise exactly as a launch over that tensor alone would. The clip scale
    applies as CUDA's ``grad.mul_(scale)`` computes it, scale and product rounded to the gradient's dtype. The
    divisibility flags restore what the table loads hide from the compiler: the per-element code, each element's FMA
    association included, depends on them, so a tensor matches its lone launch bit for bit only under its own flags.
    ``num_tensors`` is unspecialized, so how many tensors a launch steps selects no variant."""
    # One Philox call per lane of four elements: 4 x 32 bits give each element two 16-bit draws (high half for the
    # second moment, low half for the weight). A call per element would make the Philox rounds the bound over memory.
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    seed = tl.load(index_table + _ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    for block in range(first_block, end_block):
        lane = tl.arange(0, QUARTER)
        offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask)
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)

        # Read here: hoisted, they change sm_100/sm_103's f32x2 pairing against the per-parameter kernel.
        one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
        one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        # exp_avg is a signed ~zero-mean EMA, so nearest rounding is already unbiased.
        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        # Near the bf16 underflow floor nearest rounding biases this accumulator, and the step, by tens of percent.
        tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

        # The weight update reads the un-rounded second moment.
        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask)


class _FusedUpdate(NamedTuple):
    param: Tensor
    tensors: tuple[Tensor, Tensor, Tensor, Tensor]  # local p, grad, exp_avg, exp_avg_sq
    hparams: tuple[float, float, float, float, float, float, float, float]  # _ROW_BETA1 .. _ROW_ONE_MINUS_BETA2
    seed: int
    divisible: tuple[bool, bool, bool, bool, bool]  # _divisibility(tensors)

    @property
    def group_key(self) -> tuple:
        """A launch specializes on each role's dtype and device and on the divisibility flags."""
        return (*((tensor.device, tensor.dtype) for tensor in self.tensors), self.divisible)


def _step_hparams(group: dict, step: int) -> tuple[float, float, float, float, float, float]:
    """In ``_ROW_BETA1 .. _ROW_WD_FACTOR`` order."""
    beta1, beta2 = group["betas"]
    lr = group["lr"]
    step_size = lr / (1.0 - beta1**step)
    bc2_sqrt = math.sqrt(1.0 - beta2**step)
    return beta1, beta2, step_size, bc2_sqrt, group["eps"], 1.0 - lr * group["weight_decay"]


def _flagged_fp32_operands(
    skip: Tensor, dtype: torch.dtype, beta1: float, beta2: float, wd_factor: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """0-dim operands that let the skip flag ride the update's own ops: a -0.0 gradient, the moment decays, the weight
    decay factor and ``eps``. Unset, each holds its float's value, so the step writes the same bits. Set, the factors
    are one and ``eps`` is infinite: the moments keep their values and the weight update is a signed zero, which keeps
    every weight except a -0.0 one beside a negative (or -0.0) ``exp_avg``, which turns +0.0."""
    factors = tuple(
        torch.full((), value, dtype=dtype, device=skip.device).masked_fill_(skip, identity)
        for value, identity in ((beta1, 1.0), (beta2, 1.0), (wd_factor, 1.0), (eps, math.inf))
    )
    return torch.full((), -0.0, dtype=torch.float32, device=skip.device), *factors


def _divisibility(tensors: Sequence[Tensor]) -> tuple[bool, bool, bool, bool, bool]:
    """What Triton would mark divisible in a launch over ``tensors`` alone: the element count, each tensor's start."""
    divisor = _DIVISIBILITY.value
    return (tensors[0].numel() % divisor == 0, *(tensor.data_ptr() % divisor == 0 for tensor in tensors))


def _specialization(divisible: Iterable[tuple[bool, ...]]) -> dict[str, bool]:
    """The flags must agree, as flags other than a tensor's own compile other per-element code for it."""
    distinct = set(divisible)
    if len(distinct) != 1:
        raise ValueError(f"a fused AdamWBF16 launch takes one specialization, got {sorted(distinct)}")
    return dict(zip(_DIVISIBILITY_FLAGS, distinct.pop(), strict=True))


def _fused_update(
    p: Tensor,
    name: str,
    state: dict,
    group: dict,
    sr_idx: int | None = None,
    meta_cache: dict[int, tuple] | None = None,
) -> _FusedUpdate:
    p_ptr = p.data_ptr()
    ea = state["exp_avg"]
    easq = state["exp_avg_sq"]
    ea_ptr = ea.data_ptr()
    easq_ptr = easq.data_ptr()
    pid = id(p)
    meta = meta_cache.get(pid) if meta_cache is not None else None
    if meta is not None and meta[0] == p_ptr and meta[1] == ea_ptr and meta[2] == easq_ptr:
        _, _, _, p_local, ea_local, easq_local, numel_div, p_al, ea_al, easq_al = meta
    else:
        p_local = to_local(p)
        ea_local = to_local(ea)
        easq_local = to_local(easq)
        divisor = _DIVISIBILITY.value
        numel_div = p_local.numel() % divisor == 0
        p_al = p_local.data_ptr() % divisor == 0
        ea_al = ea_local.data_ptr() % divisor == 0
        easq_al = easq_local.data_ptr() % divisor == 0
        if meta_cache is not None:
            meta_cache[pid] = (p_ptr, ea_ptr, easq_ptr, p_local, ea_local, easq_local, numel_div, p_al, ea_al, easq_al)

    grad_local = to_local(p.grad)
    tensors = (p_local, grad_local, ea_local, easq_local)
    step = state["step"]
    param_idx = sr_param_index(name) if sr_idx is None else sr_idx
    # The kernel derives both noise streams from the first seed.
    seed = sr_seed_pair(_SR_KEY, step, param_idx)[0]
    beta1, beta2 = group["betas"]
    hparams = (*_step_hparams(group, step), 1.0 - beta1, 1.0 - beta2)
    divisible = (numel_div, p_al, grad_local.data_ptr() % _DIVISIBILITY.value == 0, ea_al, easq_al)
    return _FusedUpdate(p, tensors, hparams, seed, divisible)


def _launch_tables(updates: Sequence[_FusedUpdate]) -> tuple[Tensor, Tensor, int]:
    """The int64 index table, the fp32 scalar table (rounded from Python floats as the launcher rounds a float
    argument) and the total program count. An empty update owns no program."""
    # One launch shares each role's dtype, so the first update's tensors give every role's base and element size.
    bases = [tensor.data_ptr() for tensor in updates[0].tensors]
    sizes = [tensor.element_size() for tensor in updates[0].tensors]
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    rows: list[list[int]] = [[] for _ in range(_INDEX_ROWS)]
    first_programs, numels, seeds = rows[_ROW_FIRST_PROGRAM], rows[_ROW_NUMEL], rows[_ROW_SEED]
    offsets = [rows[row] for row in _ROLE_ROWS]
    num_programs = 0
    for update in updates:
        n = update.tensors[0].numel()
        first_programs.append(num_programs)
        numels.append(n)
        seeds.append(update.seed)
        for column, tensor, base, size in zip(offsets, update.tensors, bases, sizes, strict=True):
            byte_offset = tensor.data_ptr() - base
            if tensor.numel() != n or not tensor.is_contiguous() or byte_offset % size:
                raise ValueError(
                    f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                    f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                    f"{n}-element parameter"
                )
            column.append(byte_offset // size)
        num_programs += (n + per_program - 1) // per_program
    index = torch.tensor(rows, dtype=torch.int64)
    hparams = torch.tensor(list(zip(*(update.hparams for update in updates), strict=True)), dtype=torch.float32)
    return index, hparams, num_programs


def _launch_fused(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
) -> None:
    if len(updates) > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {len(updates)} tensors"
        )
    p, grad, exp_avg, exp_avg_sq = updates[0].tensors
    is_hopper = _is_hopper_device(p.device)
    _adam_bf16_sr_kernel[(num_programs,)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        len(updates),
        grad_scale if grad_scale is not None else grad,
        skip if skip is not None else grad,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_SKIP=skip is not None,
        TABLE_SIZE=table_size,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=SR_BLOCK_SIZE,
        num_warps=_ADAM_NUM_WARPS,
        maxnreg=_HOPPER_ADAM_MAX_REGISTERS if is_hopper else _ADAM_MAX_REGISTERS,
        **_specialization(update.divisible for update in updates),
    )


@functools.cache
def _is_hopper_device(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_available() and torch.cuda.get_device_capability(device) == (9, 0)


@functools.cache
def _tensors_per_launch(device: torch.device) -> int:
    if torch.cuda.get_device_capability(device) in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        return _MAX_TENSORS_PER_LAUNCH
    return 1


def _acquire_staging_slot(device: torch.device) -> list[Any]:
    dev_idx = 0 if device.index is None else device.index
    pool = _staging_pool.setdefault(dev_idx, [])
    for idx, slot in enumerate(pool):
        if slot[0] is None or slot[0].query():
            pool.append(pool.pop(idx))
            return slot
    if len(pool) < _MAX_STAGING_SLOTS_PER_DEVICE:
        slot = [
            None,
            torch.empty(_INDEX_ROWS * _MAX_TENSORS_PER_LAUNCH, dtype=torch.int64, pin_memory=True),
            torch.empty(_HPARAM_ROWS * _MAX_TENSORS_PER_LAUNCH, dtype=torch.float32, pin_memory=True),
        ]
        pool.append(slot)
        return slot
    oldest = pool.pop(0)
    oldest[0].synchronize()
    pool.append(oldest)
    return oldest


def _fused_adam_bf16_step(updates: Sequence[_FusedUpdate], grad_scale: Tensor | None, skip: Tensor | None) -> None:
    """Step non-empty ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one kernel launch."""
    device = updates[0].tensors[0].device
    if device.type == "cuda" and torch.cuda.is_available():
        n = len(updates)
        slot = _acquire_staging_slot(device)
        index_buf = slot[1][: _INDEX_ROWS * n].view(_INDEX_ROWS, n)
        hparams_buf = slot[2][: _HPARAM_ROWS * n].view(_HPARAM_ROWS, n)
        idx_np = np.asarray(index_buf)
        hp_np = np.asarray(hparams_buf)
        bases = [tensor.data_ptr() for tensor in updates[0].tensors]
        sizes = [tensor.element_size() for tensor in updates[0].tensors]
        per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
        num_programs = 0
        for col, update in enumerate(updates):
            u_tensors = update.tensors
            elem_count = u_tensors[0].numel()
            idx_np[0, col] = num_programs
            idx_np[1, col] = elem_count
            idx_np[2, col] = update.seed
            for role_offset, (tensor, base, size) in enumerate(zip(u_tensors, bases, sizes, strict=True)):
                byte_offset = tensor.data_ptr() - base
                if tensor.numel() != elem_count or not tensor.is_contiguous() or byte_offset % size:
                    raise ValueError(
                        f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                        f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                        f"{elem_count}-element parameter"
                    )
                idx_np[3 + role_offset, col] = byte_offset // size
            hp = update.hparams
            hp_np[0, col] = hp[0]
            hp_np[1, col] = hp[1]
            hp_np[2, col] = hp[2]
            hp_np[3, col] = hp[3]
            hp_np[4, col] = hp[4]
            hp_np[5, col] = hp[5]
            hp_np[6, col] = hp[6]
            hp_np[7, col] = hp[7]
            num_programs += (elem_count + per_program - 1) // per_program
        index_dev = index_buf.to(device, non_blocking=True)
        hparams_dev = hparams_buf.to(device, non_blocking=True)
        _launch_fused(updates, index_dev, hparams_dev, num_programs, grad_scale, skip, _tensors_per_launch(device))
        event = slot[0]
        if event is None:
            event = torch.cuda.Event()
            slot[0] = event
        event.record(torch.cuda.current_stream(device))
        return
    index, hparams, num_programs = _launch_tables(updates)
    # A pageable copy would synchronize the stream at the step's head.
    index = index.pin_memory().to(device, non_blocking=True)
    hparams = hparams.pin_memory().to(device, non_blocking=True)
    _launch_fused(updates, index, hparams, num_programs, grad_scale, skip, _tensors_per_launch(device))


_U64_C0 = np.uint64(0x9E3779B97F4A7C15)
_U64_C1 = np.uint64(0xBF58476D1CE4E5B9)
_U64_C2 = np.uint64(0x94D049BB133111EB)
_U64_S30 = np.uint64(30)
_U64_S27 = np.uint64(27)
_U64_S31 = np.uint64(31)
_U64_SEED_MASK = np.uint64(0x3FFFFFFF)


def _splitmix64_seeds_i64(param_indices_u64: np.ndarray, step: int) -> np.ndarray:
    """Vectorized exact replica of ``sr_seed_pair(_SR_KEY, step, index)[0]``."""
    h0 = np.uint64(_splitmix64(_SR_KEY ^ step))
    with np.errstate(over="ignore"):
        x = (param_indices_u64 ^ h0) + _U64_C0
        x = (x ^ (x >> _U64_S30)) * _U64_C1
        x = (x ^ (x >> _U64_S27)) * _U64_C2
        return ((x ^ (x >> _U64_S31)) & _U64_SEED_MASK).astype(np.int64)


@dataclass
class _FastBucket:
    """Cached per-launch static metadata for ``HALO_FAST_ADAMW_PLAN``."""

    params: tuple[Tensor, ...]
    states: tuple[dict[str, Any], ...]
    p_ptrs: list[int]
    ea_ptrs: list[int]
    easq_ptrs: list[int]
    numels_list: list[int]
    has_dtensor: bool
    base_p: Tensor
    base_ea: Tensor
    base_easq: Tensor
    device: torch.device
    table_size: int
    is_hopper: bool
    num_programs: int
    grad_aligned: bool
    grad_elem_size: int
    grad_elem_shift: int
    spec_kwargs: dict[str, bool]
    first_programs_np: np.ndarray
    numels_np: np.ndarray
    p_offs_np: np.ndarray
    ea_offs_np: np.ndarray
    easq_offs_np: np.ndarray
    param_indices_u64: np.ndarray
    group_slices: tuple[tuple[int, int, int], ...]
    last_grad_ptrs: list[int] | None = None
    last_grad_offs_np: np.ndarray | None = None
    expected_steps: list[int] | None = None
    is_scaled: bool = False


@dataclass
class _FastAdamWPlan:
    """Steady-state launch plan across all parameter groups for ``AdamWBF16``."""

    num_groups: int
    group_sizes: tuple[int, ...]
    use_triton: bool
    scaled_ids: frozenset[int]
    buckets: tuple[_FastBucket, ...]
    extra_entries: tuple[tuple[int, Tensor, str, dict[str, Any], bool, bool], ...]
    fused_params: list[Tensor]
    expected_step: int


def _launch_fast_bucket(
    bucket: _FastBucket,
    base_grad: Tensor,
    grad_offs_np: np.ndarray,
    step: int,
    group_hparams: list[np.ndarray],
    grad_scale: Tensor | None,
    skip: Tensor | None,
) -> None:
    n = len(bucket.params)
    device = bucket.device
    slot = _acquire_staging_slot(device)
    index_buf = slot[1][: _INDEX_ROWS * n].view(_INDEX_ROWS, n)
    hparams_buf = slot[2][: _HPARAM_ROWS * n].view(_HPARAM_ROWS, n)
    idx_np = np.asarray(index_buf)
    hp_np = np.asarray(hparams_buf)

    idx_np[0] = bucket.first_programs_np
    idx_np[1] = bucket.numels_np
    idx_np[2] = _splitmix64_seeds_i64(bucket.param_indices_u64, step)
    idx_np[3] = bucket.p_offs_np
    idx_np[4] = grad_offs_np
    idx_np[5] = bucket.ea_offs_np
    idx_np[6] = bucket.easq_offs_np

    for start, end, g_idx in bucket.group_slices:
        hp_np[:, start:end] = group_hparams[g_idx]

    index_dev = index_buf.to(device, non_blocking=True)
    hparams_dev = hparams_buf.to(device, non_blocking=True)
    _adam_bf16_sr_kernel[(bucket.num_programs,)](
        bucket.base_p,
        base_grad,
        bucket.base_ea,
        bucket.base_easq,
        index_dev,
        hparams_dev,
        n,
        grad_scale if grad_scale is not None else base_grad,
        skip if skip is not None else base_grad,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_SKIP=skip is not None,
        TABLE_SIZE=bucket.table_size,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=SR_BLOCK_SIZE,
        num_warps=_ADAM_NUM_WARPS,
        maxnreg=_HOPPER_ADAM_MAX_REGISTERS if bucket.is_hopper else _ADAM_MAX_REGISTERS,
        **bucket.spec_kwargs,
    )
    event = slot[0]
    if event is None:
        event = torch.cuda.Event()
        slot[0] = event
    event.record(torch.cuda.current_stream(device))


def _scaled_grad(grad: Tensor, grad_scale: Tensor | None) -> Tensor:
    return grad if grad_scale is None else grad * grad_scale


def _eager_adam_bf16_step(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    beta1: float,
    beta2: float,
    sr_seeds: tuple[int, int],
    grad_scale: Tensor | None = None,
    skip: Tensor | None = None,
):
    """Eager Adam step for one bf16 parameter, seeding its two SR writes with ``sr_seeds``."""
    easq_seed, weight_seed = sr_seeds
    p_data = to_local(p).detach()
    grad_fp32 = _scaled_grad(to_local(grad), grad_scale).float()
    exp_avg = to_local(exp_avg)
    exp_avg_sq = to_local(exp_avg_sq)

    # In fp32, as in the kernel, since in-place bf16 ops would lose small gradients.
    ea_fp32 = exp_avg.float()
    ea_fp32.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
    write_unless_skipped(exp_avg, ea_fp32.bfloat16(), skip)

    easq_fp32 = exp_avg_sq.float()
    easq_fp32.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)

    # sqrt() stays out of place, as the SR store below reads the un-rounded second moment.
    p_fp32 = p_data.float() * wd_factor
    denom = easq_fp32.sqrt().div_(bc2_sqrt).add_(eps)
    p_fp32.addcdiv_(ea_fp32, denom, value=-step_size)
    del denom

    write_unless_skipped(exp_avg_sq, stochastic_round_to_bf16(easq_fp32, seed=easq_seed), skip)
    write_unless_skipped(p_data, stochastic_round_to_bf16(p_fp32, seed=weight_seed), skip)
    # A DTensor's copy_ bumps only the local shard's counter, not the wrapper's cached_fake_quant reads.
    torch.autograd.graph.increment_version(p)


class AdamWBF16(DeviceStepSkipMixin, torch.optim.Optimizer):
    """bf16 params take the fused Triton step (eager with ``use_triton=False`` or off CUDA), many per launch on
    sm_90/100/103/120 and one elsewhere; fp32 params (``fp32_router`` / ``fp32_experts``) take plain AdamW. On SM90+,
    bf16 params with ``numel >= 128`` and ``numel % 128 == 0`` store ``m`` and ``sqrt(v)`` in FP8 E4M3 with B=128 BF16
    scales (controlled by ``HALO_ADAMW_FP8_SQRTV``)."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        use_triton: bool = True,
        fp8_sqrtv: bool | None = None,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")

        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        require_param_names(self.param_groups, type(self).__name__)
        self._use_triton = use_triton
        self._fp8_sqrtv = fp8_sqrtv
        self._grad_scale: Tensor | None = None
        self._deferred_param_scale: tuple[frozenset[int], float] | None = None
        self._sr_indices: dict[str, int] = {}
        self._fused_meta_cache: dict[int, tuple] = {}
        self._fp8_meta_cache: dict[int, tuple] = {}
        self._fast_plan: _FastAdamWPlan | None = None
        self._loading_param_names: list[list[str]] | None = None

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # PyTorch's Optimizer.load_state_dict hardcodes casting every non-"step" tensor to param.dtype, which would
        # silently upcast FP8 E4M3 moments to BF16, and overwrites group metadata including "param_names" from the
        # saved dict. Preserve live param_names so role-based FP8 eligibility inspects the live model's names, and
        # box FP8/scale tensors across super().load_state_dict for restore/cross-conversion in __setstate__.
        self._loading_param_names = [list(g["param_names"]) for g in self.param_groups]
        try:
            super().load_state_dict(box_fp8_state_dict(state_dict))
        finally:
            self._loading_param_names = None

    def _restore_state_entry(
        self,
        p: Tensor,
        entry: dict[str, Any],
        fp8_dev_cache: dict[torch.device, bool] | None = None,
        *,
        name: str | None = None,
    ) -> None:
        unbox_fp8_state_entry(p, entry)
        p_local = to_local(p)
        dev = p_local.device
        has_fp8 = is_fp8_sqrtv_state(entry)
        if fp8_dev_cache is None:
            want_fp8_dev = fp8_sqrtv_enabled(dev, self._fp8_sqrtv)
        else:
            if dev not in fp8_dev_cache:
                fp8_dev_cache[dev] = fp8_sqrtv_enabled(dev, self._fp8_sqrtv)
            want_fp8_dev = fp8_dev_cache[dev]
        want_fp8 = (
            p.dtype == torch.bfloat16
            and self._use_triton
            and p.is_cuda
            and want_fp8_dev
            and is_fp8_sqrtv_eligible(p_local, name)
        )
        if has_fp8 and not want_fp8:
            entry["exp_avg"] = dequantize_fp8_moment_to_bf16(
                entry["exp_avg"], entry.pop("exp_avg_scale"), square=False
            )
            entry["exp_avg_sq"] = dequantize_fp8_moment_to_bf16(
                entry["exp_avg_sq"], entry.pop("exp_avg_sq_scale"), square=True
            )
        elif not has_fp8 and want_fp8 and "exp_avg" in entry and "exp_avg_sq" in entry:
            entry["exp_avg"], entry["exp_avg_scale"] = quantize_moment_to_fp8_blockwise(
                entry["exp_avg"], take_sqrt=False
            )
            entry["exp_avg_sq"], entry["exp_avg_sq_scale"] = quantize_moment_to_fp8_blockwise(
                entry["exp_avg_sq"], take_sqrt=True
            )

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        live_names = getattr(self, "_loading_param_names", None)
        if live_names is not None and len(live_names) == len(self.param_groups):
            for g, names in zip(self.param_groups, live_names, strict=True):
                if len(names) == len(g["params"]):
                    g["param_names"] = names
        self._fused_meta_cache.clear()
        self._fp8_meta_cache.clear()
        self._fast_plan = None
        fp8_dev_cache: dict[torch.device, bool] = {}
        param_names = {
            id(p): name for g in self.param_groups for p, name in zip(g["params"], g["param_names"], strict=True)
        }
        for p, entry in self.state.items():
            if isinstance(p, Tensor) and isinstance(entry, dict):
                self._restore_state_entry(p, entry, fp8_dev_cache, name=param_names.get(id(p)))

    def defer_grad_scale(self, scale: Tensor) -> None:
        """Multiply every gradient by ``scale`` (a device fp32 scalar) once, inside the next :meth:`step`. Each is
        scaled exactly as ``grad.mul_(scale)`` would, product rounded to its dtype, so the step matches clip-then-step
        bit for bit and bf16 rounding absorbs the coefficient's last-bit run-to-run noise as the in-place clip does."""
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def defer_param_grad_scale(self, param_ids: Iterable[int], scale: float) -> None:
        """Multiply gradients of parameters in ``param_ids`` by ``scale`` once inside the next :meth:`step`, folding
        it with any global :meth:`defer_grad_scale` without touching ``_adam_bf16_sr_kernel``."""
        self._deferred_param_scale = (frozenset(param_ids), float(scale))

    def settle_step(self, skipped: bool) -> None:
        super().settle_step(skipped)
        if skipped:
            self._fused_meta_cache.clear()
            self._fp8_meta_cache.clear()
            self._fast_plan = None

    def zero_grad(self, set_to_none: bool = True) -> None:
        # A scale deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        self._deferred_param_scale = None
        super().zero_grad(set_to_none=set_to_none)

    def _build_fast_plan(self, scaled_ids: frozenset[int]) -> _FastAdamWPlan | None:
        if not self._use_triton or not torch.cuda.is_available():
            return None
        pending: dict[tuple, list[tuple[int, Tensor, str, dict[str, Any], Tensor, Tensor, Tensor, Tensor, int, tuple[bool, ...]]]] = defaultdict(list)
        extra_entries: list[tuple[int, Tensor, str, dict[str, Any], bool, bool]] = []
        fused_params: list[Tensor] = []
        buckets_items: list[tuple[bool, list[tuple[int, Tensor, str, dict[str, Any], Tensor, Tensor, Tensor, Tensor, int, tuple[bool, ...]]]]] = []
        expected_step: int | None = None

        for g_idx, group in enumerate(self.param_groups):
            for p, name in zip(group["params"], group["param_names"], strict=True):
                state = self.state.get(p)
                if not state or "step" not in state:
                    return None
                step_val = state["step"]
                if expected_step is None:
                    expected_step = step_val
                elif step_val != expected_step:
                    return None
                is_scaled = id(p) in scaled_ids
                if p.grad is None:
                    extra_entries.append((g_idx, p, name, state, True, is_scaled))
                    continue
                if p.dtype == torch.bfloat16 and p.is_cuda:
                    if "exp_avg" not in state or "exp_avg_sq" not in state:
                        return None
                    fused_params.append(p)
                    if is_fp8_sqrtv_state(state):
                        extra_entries.append((g_idx, p, name, state, False, is_scaled))
                        continue
                    p_local = to_local(p)
                    if not p_local.numel():
                        extra_entries.append((g_idx, p, name, state, False, is_scaled))
                        continue
                    grad_local = to_local(p.grad)
                    ea_local = to_local(state["exp_avg"])
                    easq_local = to_local(state["exp_avg_sq"])
                    tensors = (p_local, grad_local, ea_local, easq_local)
                    if any(t.numel() != p_local.numel() or not t.is_contiguous() for t in tensors):
                        return None
                    divisible = _divisibility(tensors)
                    key = ((*((t.device, t.dtype) for t in tensors), divisible), is_scaled)
                    sr_idx = self._sr_indices.get(name)
                    if sr_idx is None:
                        sr_idx = sr_param_index(name)
                        self._sr_indices[name] = sr_idx
                    launch = pending[key]
                    launch.append((g_idx, p, name, state, p_local, grad_local, ea_local, easq_local, sr_idx, divisible))
                    if len(launch) == _tensors_per_launch(p_local.device):
                        buckets_items.append((is_scaled, list(launch)))
                        launch.clear()
                    continue
                if "exp_avg" not in state or "exp_avg_sq" not in state:
                    return None
                extra_entries.append((g_idx, p, name, state, False, is_scaled))

        for (_group_key, is_scaled), launch in pending.items():
            if launch:
                buckets_items.append((is_scaled, list(launch)))

        if expected_step is None or not buckets_items:
            return None

        per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
        fast_buckets: list[_FastBucket] = []
        for is_scaled, items in buckets_items:
            n = len(items)
            first_item = items[0]
            base_p, base_grad, base_ea, base_easq = first_item[4], first_item[5], first_item[6], first_item[7]
            device = base_p.device
            p_size = base_p.element_size()
            grad_size = base_grad.element_size()
            ea_size = base_ea.element_size()
            easq_size = base_easq.element_size()
            base_p_ptr = base_p.data_ptr()
            base_grad_ptr = base_grad.data_ptr()
            base_ea_ptr = base_ea.data_ptr()
            base_easq_ptr = base_easq.data_ptr()

            first_programs = np.empty(n, dtype=np.int64)
            numels_np = np.empty(n, dtype=np.int64)
            p_offs_np = np.empty(n, dtype=np.int64)
            grad_offs_np = np.empty(n, dtype=np.int64)
            ea_offs_np = np.empty(n, dtype=np.int64)
            easq_offs_np = np.empty(n, dtype=np.int64)
            param_indices_u64 = np.empty(n, dtype=np.uint64)

            p_ptrs: list[int] = []
            ea_ptrs: list[int] = []
            easq_ptrs: list[int] = []
            grad_ptrs: list[int] = []
            numels_list: list[int] = []
            group_slices: list[tuple[int, int, int]] = []
            has_dtensor = False
            num_programs = 0
            cur_g_idx = first_item[0]
            slice_start = 0

            for col, (g_idx, p, _name, state, p_l, g_l, ea_l, easq_l, sr_idx, _div) in enumerate(items):
                if isinstance(p, DTensor) or isinstance(p.grad, DTensor):
                    has_dtensor = True
                elem_count = p_l.numel()
                p_off_b = p_l.data_ptr() - base_p_ptr
                g_off_b = g_l.data_ptr() - base_grad_ptr
                ea_off_b = ea_l.data_ptr() - base_ea_ptr
                easq_off_b = easq_l.data_ptr() - base_easq_ptr
                if (
                    p_off_b % p_size
                    or g_off_b % grad_size
                    or ea_off_b % ea_size
                    or easq_off_b % easq_size
                ):
                    return None
                first_programs[col] = num_programs
                numels_np[col] = elem_count
                p_offs_np[col] = p_off_b // p_size
                grad_offs_np[col] = g_off_b // grad_size
                ea_offs_np[col] = ea_off_b // ea_size
                easq_offs_np[col] = easq_off_b // easq_size
                param_indices_u64[col] = sr_idx
                num_programs += (elem_count + per_program - 1) // per_program

                p_ptrs.append(p.data_ptr())
                ea_ptrs.append(state["exp_avg"].data_ptr())
                easq_ptrs.append(state["exp_avg_sq"].data_ptr())
                grad_ptrs.append(g_l.data_ptr())
                numels_list.append(elem_count)

                if g_idx != cur_g_idx:
                    group_slices.append((slice_start, col, cur_g_idx))
                    cur_g_idx = g_idx
                    slice_start = col
            group_slices.append((slice_start, n, cur_g_idx))

            spec_kwargs = _specialization(item[9] for item in items)
            fast_buckets.append(
                _FastBucket(
                    params=tuple(item[1] for item in items),
                    states=tuple(item[3] for item in items),
                    p_ptrs=p_ptrs,
                    ea_ptrs=ea_ptrs,
                    easq_ptrs=easq_ptrs,
                    numels_list=numels_list,
                    has_dtensor=has_dtensor,
                    base_p=base_p,
                    base_ea=base_ea,
                    base_easq=base_easq,
                    device=device,
                    table_size=_tensors_per_launch(device),
                    is_hopper=_is_hopper_device(device),
                    num_programs=num_programs,
                    grad_aligned=spec_kwargs["GRAD_ALIGNED"],
                    grad_elem_size=grad_size,
                    grad_elem_shift=grad_size.bit_length() - 1,
                    spec_kwargs=spec_kwargs,
                    first_programs_np=first_programs,
                    numels_np=numels_np,
                    p_offs_np=p_offs_np,
                    ea_offs_np=ea_offs_np,
                    easq_offs_np=easq_offs_np,
                    param_indices_u64=param_indices_u64,
                    group_slices=tuple(group_slices),
                    last_grad_ptrs=grad_ptrs,
                    last_grad_offs_np=grad_offs_np,
                    expected_steps=[expected_step] * n,
                    is_scaled=is_scaled,
                )
            )

        return _FastAdamWPlan(
            num_groups=len(self.param_groups),
            group_sizes=tuple(len(g["params"]) for g in self.param_groups),
            use_triton=self._use_triton,
            scaled_ids=scaled_ids,
            buckets=tuple(fast_buckets),
            extra_entries=tuple(extra_entries),
            fused_params=fused_params,
            expected_step=expected_step,
        )

    def _try_fast_step(
        self,
        plan: _FastAdamWPlan,
        scaled_ids: frozenset[int],
        scale_for: Any,
        skip: Tensor | None,
    ) -> bool:
        if (
            plan.num_groups != len(self.param_groups)
            or plan.use_triton != self._use_triton
            or plan.scaled_ids != scaled_ids
            or any(len(g["params"]) != sz for g, sz in zip(self.param_groups, plan.group_sizes, strict=True))
        ):
            return False

        expected_step = plan.expected_step
        for _g_idx, p, _name, state, was_none, _is_scaled in plan.extra_entries:
            if self.state.get(p) is not state or state.get("step") != expected_step:
                return False
            if was_none:
                if p.grad is not None:
                    return False
            else:
                if p.grad is None:
                    return False

        prepared_buckets: list[tuple[list[Tensor], list[int], np.ndarray]] = []
        for bucket in plan.buckets:
            if (
                [p.data_ptr() for p in bucket.params] != bucket.p_ptrs
                or [s["exp_avg"].data_ptr() for s in bucket.states] != bucket.ea_ptrs
                or [s["exp_avg_sq"].data_ptr() for s in bucket.states] != bucket.easq_ptrs
                or [s.get("step") for s in bucket.states] != bucket.expected_steps
            ):
                return False
            try:
                grads = [p.grad for p in bucket.params]
                if bucket.has_dtensor:
                    grad_locals = [g._local_tensor if isinstance(g, DTensor) else g for g in grads]
                elif len(set(map(type, grads))) == 1 and type(grads[0]) is torch.Tensor:
                    grad_locals = grads
                else:
                    grad_locals = [to_local(g) for g in grads]
                grad_ptrs = [g.data_ptr() for g in grad_locals]
            except AttributeError:
                return False
            if (
                False in map(Tensor.is_contiguous, grad_locals)
                or [g.numel() for g in grad_locals] != bucket.numels_list
            ):
                return False
            if grad_ptrs == bucket.last_grad_ptrs and bucket.last_grad_offs_np is not None:
                grad_offs_np = bucket.last_grad_offs_np
            else:
                base_grad_ptr = grad_ptrs[0]
                ptrs_u64 = np.array(grad_ptrs, dtype=np.uint64)
                byte_offs_i64 = (ptrs_u64 - np.uint64(base_grad_ptr)).view(np.int64)
                if (byte_offs_i64 & (bucket.grad_elem_size - 1)).any():
                    return False
                if bucket.grad_aligned:
                    if (base_grad_ptr & 15) != 0 or bool((byte_offs_i64 & 15).any()):
                        return False
                elif (base_grad_ptr & 15) == 0 or bool(((ptrs_u64 & 15) == 0).any()):
                    return False
                grad_offs_np = byte_offs_i64 >> bucket.grad_elem_shift
            prepared_buckets.append((grad_locals, grad_ptrs, grad_offs_np))

        new_step = expected_step + 1
        plan.expected_step = new_step
        group_hparams: list[np.ndarray] = []
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            hp = (*_step_hparams(group, new_step), 1.0 - beta1, 1.0 - beta2)
            group_hparams.append(np.asarray(hp, dtype=np.float32).reshape(_HPARAM_ROWS, 1))

        for bucket, (grad_locals, grad_ptrs, grad_offs_np) in zip(plan.buckets, prepared_buckets, strict=True):
            for s in bucket.states:
                s["step"] = new_step
            bucket.expected_steps = [new_step] * len(bucket.params)
            bucket.last_grad_ptrs = grad_ptrs
            bucket.last_grad_offs_np = grad_offs_np
            _launch_fast_bucket(
                bucket,
                grad_locals[0],
                grad_offs_np,
                new_step,
                group_hparams,
                scale_for(bucket.device, bucket.is_scaled),
                skip,
            )

        if plan.extra_entries:
            pending_fp8: dict[tuple, list[_FP8FusedUpdate]] = defaultdict(list)
            flagged_operands: dict[tuple[int, torch.dtype], tuple[Tensor, ...]] = {}
            fp8_hparams_caches: dict[int, dict[int, tuple[float, float, float, float, float, float, float, float]]] = {}
            for g_idx, p, name, state, was_none, is_scaled in plan.extra_entries:
                state["step"] = new_step
                if was_none:
                    continue
                group = self.param_groups[g_idx]
                if p.dtype == torch.bfloat16 and p.is_cuda:
                    if is_fp8_sqrtv_state(state):
                        sr_idx = self._sr_indices.get(name)
                        if sr_idx is None:
                            sr_idx = sr_param_index(name)
                            self._sr_indices[name] = sr_idx
                        fp8_hparams_cache = fp8_hparams_caches.setdefault(g_idx, {})
                        fp8_update = make_fp8_fused_update(
                            p,
                            name,
                            state,
                            group,
                            sr_key=_SR_KEY,
                            sr_idx=sr_idx,
                            meta_cache=self._fp8_meta_cache,
                            hparams_cache=fp8_hparams_cache,
                        )
                        fp8_key = (fp8_update.group_key, is_scaled)
                        fp8_launch = pending_fp8[fp8_key]
                        fp8_launch.append(fp8_update)
                        if len(fp8_launch) == FP8_MAX_TENSORS_PER_LAUNCH:
                            fused_adam_fp8_sqrtv_step(fp8_launch, scale_for(p.device, is_scaled), skip)
                            fp8_launch.clear()
                    continue
                p_scale = scale_for(p.device, is_scaled)
                beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, new_step)
                if p.dtype == torch.bfloat16:
                    _eager_adam_bf16_step(
                        p,
                        p.grad,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        step_size,
                        bc2_sqrt,
                        eps,
                        wd_factor,
                        beta1,
                        beta2,
                        sr_seed_pair(_SR_KEY, new_step, sr_param_index(name)),
                        p_scale,
                        skip,
                    )
                    continue
                p_data = to_local(p).detach()
                exp_avg = to_local(state["exp_avg"])
                exp_avg_sq = to_local(state["exp_avg_sq"])
                grad_fp32 = _scaled_grad(to_local(p.grad), p_scale).float()
                ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
                if skip is not None:
                    op_key = (g_idx, p_data.dtype)
                    if op_key not in flagged_operands:
                        flagged_operands[op_key] = _flagged_fp32_operands(
                            skip, p_data.dtype, beta1, beta2, wd_factor, eps
                        )
                    skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands[op_key]
                    grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
                exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=1.0 - beta1)
                exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
                if group["weight_decay"] != 0.0:
                    p_data.mul_(p_decay)
                denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
                p_data.addcdiv_(exp_avg, denom, value=-step_size)

            for (_gk, is_scaled), fp8_launch in pending_fp8.items():
                if fp8_launch:
                    dev = fp8_launch[0].tensors[0].device
                    fused_adam_fp8_sqrtv_step(fp8_launch, scale_for(dev, is_scaled), skip)

        if plan.fused_params:
            torch.autograd.graph.increment_version(plan.fused_params)
        return True

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        deferred_param_scale, self._deferred_param_scale = self._deferred_param_scale, None
        scaled_ids = deferred_param_scale[0] if deferred_param_scale is not None else frozenset()
        param_scale_val = deferred_param_scale[1] if deferred_param_scale is not None else 1.0
        scaled_grad_scales: dict[torch.device, Tensor] = {}

        def _scale_for(device: torch.device, is_scaled: bool) -> Tensor | None:
            if not is_scaled:
                return grad_scale
            cached = scaled_grad_scales.get(device)
            if cached is None:
                if grad_scale is None:
                    cached = torch.full((), param_scale_val, dtype=torch.float32, device=device)
                else:
                    cached = (grad_scale.to(device=device, dtype=torch.float32) * param_scale_val).reshape(())
                scaled_grad_scales[device] = cached
            return cached

        skip = self._take_step_skip(self.param_groups)
        fast_plan_enabled = env_flag("HALO_FAST_ADAMW_PLAN", False)
        if fast_plan_enabled:
            if self._fast_plan is not None:
                if self._try_fast_step(self._fast_plan, scaled_ids, _scale_for, skip):
                    return loss
                self._fast_plan = None
        elif self._fast_plan is not None:
            self._fast_plan = None
        # A full launch goes out at once, so the GPU starts on it while the host builds the rest.
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        pending_fp8: dict[tuple, list[_FP8FusedUpdate]] = defaultdict(list)
        fp8_dev_enabled: dict[torch.device, bool] = {}
        fused_params = []
        for group in self.param_groups:
            # They carry the group's hyperparameters, so they live per group (and dtype).
            flagged_operands: dict[torch.dtype, tuple[Tensor, ...]] = {}
            fp8_hparams_cache: dict[int, tuple[float, float, float, float, float, float, float, float]] = {}
            for p, name in zip(group["params"], group["param_names"], strict=True):
                # A param with no grad counts too, so replicas whose grad presence differs agree on its seed's step;
                # momentum states allocate lazily once a gradient actually arrives.
                state = self.state[p]
                if not state:
                    state["step"] = 0
                state["step"] += 1
                if p.grad is None:
                    continue

                is_scaled = id(p) in scaled_ids
                if p.dtype == torch.bfloat16 and self._use_triton and p.is_cuda:
                    p_local = to_local(p)
                    dev = p_local.device
                    if "exp_avg" not in state:
                        use_fp8_dev = fp8_dev_enabled.get(dev)
                        if use_fp8_dev is None:
                            use_fp8_dev = fp8_sqrtv_enabled(dev, self._fp8_sqrtv)
                            fp8_dev_enabled[dev] = use_fp8_dev
                        if use_fp8_dev and is_fp8_sqrtv_eligible(p_local, name):
                            init_fp8_sqrtv_state(p, state)
                        else:
                            state["exp_avg"] = torch.zeros_like(p)
                            state["exp_avg_sq"] = torch.zeros_like(p)
                    fused_params.append(p)
                    sr_idx = self._sr_indices.get(name)
                    if sr_idx is None:
                        sr_idx = sr_param_index(name)
                        self._sr_indices[name] = sr_idx
                    # Dispatch strictly by the initialized state's actual format so a mid-run env toggle never mixes
                    # 1B FP8 buffers into the 2B BF16 kernel (or vice versa).
                    if is_fp8_sqrtv_state(state):
                        fp8_update = make_fp8_fused_update(
                            p,
                            name,
                            state,
                            group,
                            sr_key=_SR_KEY,
                            sr_idx=sr_idx,
                            meta_cache=self._fp8_meta_cache,
                            hparams_cache=fp8_hparams_cache,
                        )
                        fp8_key = (fp8_update.group_key, is_scaled)
                        fp8_launch = pending_fp8[fp8_key]
                        fp8_launch.append(fp8_update)
                        if len(fp8_launch) == FP8_MAX_TENSORS_PER_LAUNCH:
                            fused_adam_fp8_sqrtv_step(fp8_launch, _scale_for(dev, is_scaled), skip)
                            fp8_launch.clear()
                        continue
                    update = _fused_update(p, name, state, group, sr_idx=sr_idx, meta_cache=self._fused_meta_cache)
                    if not update.tensors[0].numel():
                        continue
                    key = (update.group_key, is_scaled)
                    launch = pending[key]
                    launch.append(update)
                    if len(launch) == _tensors_per_launch(dev):
                        _fused_adam_bf16_step(launch, _scale_for(dev, is_scaled), skip)
                        launch.clear()
                    continue
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                p_scale = _scale_for(p.device, is_scaled)
                beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, state["step"])
                if p.dtype == torch.bfloat16:
                    _eager_adam_bf16_step(
                        p,
                        p.grad,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        step_size,
                        bc2_sqrt,
                        eps,
                        wd_factor,
                        beta1,
                        beta2,
                        sr_seed_pair(_SR_KEY, state["step"], sr_param_index(name)),
                        p_scale,
                        skip,
                    )
                    continue

                # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one sharding,
                # so the pointwise update on local shards writes through.
                p_data = to_local(p).detach()
                exp_avg = to_local(state["exp_avg"])
                exp_avg_sq = to_local(state["exp_avg_sq"])
                grad_fp32 = _scaled_grad(to_local(p.grad), p_scale).float()
                ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
                if skip is not None:
                    if p_data.dtype not in flagged_operands:
                        flagged_operands[p_data.dtype] = _flagged_fp32_operands(
                            skip, p_data.dtype, beta1, beta2, wd_factor, eps
                        )
                    skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands[p_data.dtype]
                    # A select, as a non-finite gradient survives multiplication by zero.
                    grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
                exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=1.0 - beta1)
                exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
                if group["weight_decay"] != 0.0:
                    p_data.mul_(p_decay)
                denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
                p_data.addcdiv_(exp_avg, denom, value=-step_size)

        for (_group_key, is_scaled), fp8_launch in pending_fp8.items():
            if fp8_launch:
                dev = fp8_launch[0].tensors[0].device
                fused_adam_fp8_sqrtv_step(fp8_launch, _scale_for(dev, is_scaled), skip)
        for (_group_key, is_scaled), launch in pending.items():
            if launch:
                dev = launch[0].tensors[0].device
                _fused_adam_bf16_step(launch, _scale_for(dev, is_scaled), skip)
        if fused_params:
            torch.autograd.graph.increment_version(fused_params)
        if fast_plan_enabled:
            self._fast_plan = self._build_fast_plan(scaled_ids)
        return loss


def adamw_bf16_optimizer_from_args(model: torch.nn.Module, args: Any, decay_parameters: Sequence[str]):
    # Two groups even when one is empty, as the count defines the index space of a saved state dict.
    grouped = decay_groups(model.named_parameters(), decay_parameters, args.weight_decay, keep_empty=True)
    optimizer = AdamWBF16(
        grouped,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
    if is_global_main_process():
        bf16_named = [
            (name, p)
            for g in grouped
            for p, name in zip(g["params"], g["param_names"], strict=True)
            if p.dtype == torch.bfloat16
        ]
        bf16_count = sum(p.numel() for _, p in bf16_named)
        fp32_count = sum(p.numel() for g in grouped for p in g["params"] if p.dtype == torch.float32)
        launch_device = next((p.device for _, p in bf16_named if p.is_cuda), None)
        bf16_step = (
            "eager step"
            if launch_device is None
            else f"fused Triton step, up to {_tensors_per_launch(launch_device)} per launch"
        )
        fp8_count = (
            sum(p.numel() for name, p in bf16_named if is_fp8_sqrtv_eligible(to_local(p), name))
            if launch_device is not None and fp8_sqrtv_enabled(launch_device)
            else 0
        )
        fp8_note = f", {fp8_count / 1e6:.1f}M FP8 SqrtV moments" if fp8_count else ""
        logger.info(
            f"✓ AdamWBF16 optimizer: {bf16_count / 1e6:.1f}M bf16 params (SR, {bf16_step}){fp8_note}, "
            f"{fp32_count / 1e6:.1f}M fp32 params (standard)"
        )
    return optimizer
