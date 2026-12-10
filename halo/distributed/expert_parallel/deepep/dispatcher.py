"""The DeepEP token dispatcher, its dispatch/combine autograd functions and their checkpoint-recompute replay."""

from __future__ import annotations

import contextlib
import logging
import sys
import weakref

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.deepep.backends import (
    DeepEPBackend,
    _ElasticBackend,
    build_ep_backend,
    deep_ep,
    deep_ep_available,
    free_all_ep_buffers,
)
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.distributed.expert_parallel.deepep.ep_allgather import EPAllGatherBackend, clear_ep_ag_len_cache
from halo.env import env_flag
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass
from halo.runtime.collectives import barrier
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Dispatchers holding a claim, which teardown drops. Weak, so it follows each rank's garbage collector and never
# decides which buffers are freed or in what order.
_live_dispatchers: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def _deterministic_dispatch() -> bool:
    """HF's ``Trainer.__init__`` turns torch's deterministic mode on for ``full_determinism``."""
    return torch.are_deterministic_algorithms_enabled()


def _release_uninitialized_memory_fill() -> None:
    """Switch off ``fill_uninitialized_memory`` under deterministic mode, for the process: DeepEP asserts the two are
    not on together (the fill races its communication-stream allocations)."""
    if torch.are_deterministic_algorithms_enabled() and torch.utils.deterministic.fill_uninitialized_memory:
        torch.utils.deterministic.fill_uninitialized_memory = False
        if is_global_main_process():
            logger.warning(
                "Deterministic algorithms are on with an EP model: setting "
                "torch.utils.deterministic.fill_uninitialized_memory=False for the rest of the process, "
                "which DeepEP's dispatch and combine require under deterministic mode."
            )


def _matches_zero_padded(t: torch.Tensor, buf: torch.Tensor, padded_hidden: int) -> bool:
    return (
        buf.is_contiguous()
        and buf.dtype == t.dtype
        and buf.device == t.device
        and buf.data_ptr() == t.data_ptr()
        and t.ndim >= 1
        and t.stride(-1) == 1
        and (t.ndim == 1 or t.stride(-2) == padded_hidden)
        and buf.shape == (*t.shape[:-1], padded_hidden)
    )


def _wire_ready(t: torch.Tensor, dispatcher) -> torch.Tensor:
    """Avoid an extra ``.contiguous()`` copy when ``t`` is a pre-padded ``[:, :hidden]`` view for elastic DeepEP."""
    backend = getattr(dispatcher, "backend", None)
    if backend is not None and getattr(backend, "_needs_pad", False):
        padded_hidden = backend._padded_hidden
        entry = getattr(dispatcher, "_zero_padded_buf", None)
        if entry is not None and entry[0]._version == entry[1] and _matches_zero_padded(t, entry[0], padded_hidden):
            return t
        attached = getattr(t, "_halo_zero_padded_buf", None)
        if attached is not None and _matches_zero_padded(t, attached, padded_hidden):
            return t
    return t.contiguous()


def _dispatch_backward(ctx, grad_recv_x: torch.Tensor, grad_recv_topk_weights) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradient of a dispatch: a combine over the layout cached on ``ctx.handle``."""
    slot = getattr(ctx, "arena_slot", 0)
    if slot == 0:
        grad_x, grad_topk_weights = ctx.dispatcher.backend.dispatch_backward(
            _wire_ready(grad_recv_x, ctx.dispatcher), grad_recv_topk_weights, ctx.handle
        )
    else:
        grad_x, grad_topk_weights = ctx.dispatcher.backend.dispatch_backward(
            _wire_ready(grad_recv_x, ctx.dispatcher), grad_recv_topk_weights, ctx.handle, slot=slot
        )
    if grad_x.dtype != ctx.input_dtype:
        grad_x = grad_x.to(ctx.input_dtype)
    return grad_x, grad_topk_weights


def _combine_backward(ctx, grad_combined_x: torch.Tensor) -> torch.Tensor:
    """The gradient of a combine: a dispatch over the layout cached on ``ctx.handle``."""
    slot = getattr(ctx, "arena_slot", 0)
    if slot == 0:
        grad_x = ctx.dispatcher.backend.combine_backward(grad_combined_x.contiguous(), ctx.handle)
    else:
        grad_x = ctx.dispatcher.backend.combine_backward(grad_combined_x.contiguous(), ctx.handle, slot=slot)
    if grad_x.dtype != ctx.input_dtype:
        grad_x = grad_x.to(ctx.input_dtype)
    return grad_x


class DeepEPDispatchFunction(torch.autograd.Function):
    """DeepEP dispatch; its backward is a combine. The handle and receive counts pass through as non-tensor outputs."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor, dispatcher, arena_slot: int = 0):
        x = x.contiguous()
        topk_idx = topk_idx.contiguous().to(
            torch.long if isinstance(dispatcher.backend, EPAllGatherBackend) else deep_ep().topk_idx_t
        )
        # DeepEP asserts contiguous float32 top-k weights.
        topk_weights = topk_weights.to(dtype=torch.float32).contiguous()
        if arena_slot == 0:
            recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = dispatcher.backend.dispatch_forward(
                x, topk_idx, topk_weights
            )
        else:
            recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = dispatcher.backend.dispatch_forward(
                x, topk_idx, topk_weights, slot=arena_slot
            )
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        ctx.arena_slot = arena_slot
        return recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts

    @staticmethod
    def backward(ctx, grad_recv_x, grad_recv_topk_idx, grad_recv_topk_weights, grad_handle, grad_recv_counts):
        grad_x, grad_topk_weights = _dispatch_backward(ctx, grad_recv_x, grad_recv_topk_weights)
        return grad_x, None, grad_topk_weights, None, None


class DeepEPCombineFunction(torch.autograd.Function):
    """DeepEP combine; its backward is a dispatch reusing the layout ``handle`` carries."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        handle: object,
        dispatcher,
        bias: torch.Tensor | None = None,
        arena_slot: int = 0,
    ):
        x = _wire_ready(x, dispatcher)
        topk_weights = topk_weights.to(dtype=torch.float32).contiguous()
        use_bias = (
            bias is not None
            and isinstance(dispatcher.backend, _ElasticBackend)
            and env_flag("HALO_DEEPEP_COMBINE_BIAS", False)
        )
        if use_bias:
            combined_x = dispatcher.backend.combine_forward(
                x, topk_weights, handle, bias=bias.contiguous(), slot=arena_slot
            )
        else:
            if arena_slot == 0:
                combined_x = dispatcher.backend.combine_forward(x, topk_weights, handle)
            else:
                combined_x = dispatcher.backend.combine_forward(x, topk_weights, handle, slot=arena_slot)
            if bias is not None:
                combined_x = combined_x + bias
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        ctx.arena_slot = arena_slot
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return combined_x

    @staticmethod
    def backward(ctx, grad_combined_x):
        grad_x = _combine_backward(ctx, grad_combined_x)
        grad_bias = None
        if ctx.has_bias and ctx.needs_input_grad[4]:
            grad_bias = grad_combined_x if grad_combined_x.dtype == ctx.bias_dtype else grad_combined_x.to(ctx.bias_dtype)
        return grad_x, None, None, None, grad_bias, None


class ReplayDispatchFunction(torch.autograd.Function):
    """A dispatch replayed from its cached results during the GC recompute; its backward is the combine."""

    @staticmethod
    def forward(
        ctx,
        x,
        topk_idx,
        topk_weights,
        dispatcher,
        cached_recv_x,
        cached_recv_topk_idx,
        cached_recv_topk_weights,
        cached_handle,
        arena_slot: int = 0,
    ):
        ctx.dispatcher = dispatcher
        ctx.handle = cached_handle
        ctx.input_dtype = x.dtype
        ctx.arena_slot = arena_slot
        return cached_recv_x, cached_recv_topk_idx, cached_recv_topk_weights, cached_handle

    @staticmethod
    def backward(ctx, grad_recv_x, grad_recv_topk_idx, grad_recv_topk_weights, grad_handle):
        grad_x, grad_topk_weights = _dispatch_backward(ctx, grad_recv_x, grad_recv_topk_weights)
        return grad_x, None, grad_topk_weights, None, None, None, None, None, None


class ReplayCombineFunction(torch.autograd.Function):
    """A combine replayed from its cached result during the GC recompute; its backward is the dispatch."""

    @staticmethod
    def forward(
        ctx,
        x,
        topk_weights,
        handle,
        dispatcher,
        cached_combined_x,
        bias: torch.Tensor | None = None,
        arena_slot: int = 0,
    ):
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        ctx.arena_slot = arena_slot
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return cached_combined_x

    @staticmethod
    def backward(ctx, grad_combined_x):
        grad_x = _combine_backward(ctx, grad_combined_x)
        grad_bias = None
        if ctx.has_bias and ctx.needs_input_grad[5]:
            grad_bias = grad_combined_x if grad_combined_x.dtype == ctx.bias_dtype else grad_combined_x.to(ctx.bias_dtype)
        return grad_x, None, None, None, None, grad_bias, None


class DeepEPDispatcher:
    """One MoE layer's token dispatcher. At ``ep_size <= 1`` every expert is local (and DeepEP cannot run), so dispatch
    and combine are the identity and no backend is built."""

    def __init__(self, ep_config: EPConfig, num_experts: int, hidden_dim: int, arena_slot: int = 0):
        self.ep_config = ep_config
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.arena_slot = arena_slot
        # Under expert TP each ETP group dispatches within its own sub-EP group; without it this is the EP group.
        self.dispatch_group = ep_config.dispatch_ep_group
        self.ep_size = ep_config.ep_size
        self.spans_domains = ep_config.spans_domains
        self._noop = self.ep_size <= 1
        self._live = False
        self.backend: DeepEPBackend | None = None
        self._zero_padded_buf: tuple[torch.Tensor, int] | None = None

        if self._noop:
            if is_global_main_process():
                logger.info(f"DeepEPDispatcher (noop): all experts local, ep_size={self.ep_size}")
            return
        if (
            not self.spans_domains
            and self.dispatch_group is not None
            and ep_config.expert_start_idx is not None
            and ep_config.expert_end_idx is not None
            and ep_config.ep_buffer_backend != "legacy"
            and env_flag("HALO_EP8_ALLGATHER", False)
        ):
            self.backend = EPAllGatherBackend(self, ep_config)
            return
        if not deep_ep_available():
            raise ImportError(
                "DeepEP is required for Expert Parallelism but is not installed. "
                "See agent-docs/infrastructure/deepep.md for installation instructions."
            )
        self.backend = build_ep_backend(self, ep_config.ep_buffer_backend)

    def stash_zero_padded(self, buf: torch.Tensor) -> None:
        """Hold one pre-padded ``[N, padded_hidden]`` buffer produced by ``_gather_reduce`` until the matching wire
        call consumes or replaces it (survives C++ autograd wrapper round-trips across backward nodes)."""
        self._zero_padded_buf = (buf, buf._version)

    def consume_zero_padded(self, t: torch.Tensor, padded_hidden: int) -> torch.Tensor | None:
        """Return and release the stashed zero-padded buffer if it backs ``t`` unmodified; always clears the slot."""
        entry = self._zero_padded_buf
        self._zero_padded_buf = None
        if entry is not None and entry[0]._version == entry[1] and _matches_zero_padded(t, entry[0], padded_hidden):
            return entry[0]
        attached = getattr(t, "_halo_zero_padded_buf", None)
        if attached is not None and _matches_zero_padded(t, attached, padded_hidden):
            return attached
        return None

    def dispatch(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        owner: nn.Module,
        arena_slot: int | None = None,
    ):
        """Dispatch tokens to their experts' ranks →
        ``(recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts)``; the identity in no-op mode. In a recompute
        scope the original pass caches its results under ``owner`` and the recompute replays them, since a second
        DeepEP dispatch invalidates the original backward's handle and corrupts every gradient."""
        if self._noop:
            return x, topk_idx, topk_weights, None, None
        slot_idx = self.arena_slot if arena_slot is None else arena_slot
        scope = active_recompute_scope()
        if scope is None and owner.training and in_backward_pass():
            raise RuntimeError(
                f"{type(owner).__name__}: training forward inside backward with no EP checkpoint "
                f"scope — gradient checkpointing was re-enabled without install_recompute_scopes "
                f"(TRL's disable_gradient_checkpointing context manager re-installs a bare "
                f"checkpoint on exit). A second DeepEP dispatch here corrupts every gradient."
            )
        slot = scope.slot(owner, "dispatch") if scope is not None else None
        if scope is not None and scope.is_recompute:
            replayed = ReplayDispatchFunction.apply(
                x,
                topk_idx,
                topk_weights,
                self,
                slot["recv_x"],
                slot["recv_topk_idx"],
                slot["recv_topk_weights"],
                slot["handle"],
                slot_idx,
            )
            return (*replayed, slot["recv_counts"])
        self._ensure_buffer(x.shape[0], topk_idx.shape[1], slot=slot_idx)
        recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = DeepEPDispatchFunction.apply(
            x, topk_idx, topk_weights, self, slot_idx
        )
        if slot is not None:
            # Detached aliases, not clones: DeepEP's copy epilogue lands every result in an allocator-owned
            # tensor (never a view of the shared arena) and nothing downstream writes into them in place.
            slot.update(
                recv_x=recv_x.detach(),
                recv_topk_idx=recv_topk_idx.detach() if recv_topk_idx is not None else None,
                recv_topk_weights=recv_topk_weights.detach() if recv_topk_weights is not None else None,
                handle=handle,
                recv_counts=recv_counts,
            )
        return recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts

    def _ensure_buffer(self, num_tokens: int, num_topk: int, *, slot: int = 0) -> None:
        """COLLECTIVE over the EP group."""
        _release_uninitialized_memory_fill()
        deterministic = _deterministic_dispatch()
        if slot == 0:
            self.backend.ensure(num_tokens, num_topk, deterministic=deterministic)
        else:
            self.backend.ensure_slot(slot, num_tokens, num_topk, deterministic)
        if not self._live:
            _live_dispatchers[id(self)] = self
            self._live = True

    def ensure_slot(self, slot: int, num_tokens: int, num_topk: int) -> None:
        """COLLECTIVE over the EP group. Build or grow the arena for ``slot``."""
        if self._noop:
            return
        self._ensure_buffer(num_tokens, num_topk, slot=slot)

    def combine(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        handle: object,
        *,
        owner: nn.Module,
        bias: torch.Tensor | None = None,
        arena_slot: int | None = None,
    ) -> torch.Tensor:
        """Combine expert outputs back to their tokens' positions; the identity in no-op mode. Replayed under
        ``owner`` in a recompute like :meth:`dispatch`, since the combine writes the same shared buffer."""
        if self._noop:
            return x if bias is None else x + bias
        slot_idx = self.arena_slot if arena_slot is None else arena_slot
        scope = active_recompute_scope()
        if scope is None:
            return DeepEPCombineFunction.apply(x, topk_weights, handle, self, bias, slot_idx)
        slot = scope.slot(owner, "combine")
        if scope.is_recompute:
            return ReplayCombineFunction.apply(x, topk_weights, handle, self, slot["combined"], bias, slot_idx)
        combined = DeepEPCombineFunction.apply(x, topk_weights, handle, self, bias, slot_idx)
        slot["combined"] = combined.detach()
        return combined

    def dispatch_async(
        self,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        slot: int = 0,
        do_cpu_sync: bool = False,
        do_expand: bool = False,
        previous_event=None,
        allocate_on_comm_stream: bool = True,
        async_with_compute_stream: bool = True,
    ):
        """Non-blocking DeepEP dispatch returning ``(recv_x, recv_topk_idx, recv_topk_weights, handle, event_overlap)``."""
        if self._noop:
            return x, topk_idx, topk_weights, None, None
        x_in = (x[0].contiguous(), x[1].contiguous()) if isinstance(x, tuple) else x.contiguous()
        num_tokens = x_in[0].shape[0] if isinstance(x_in, tuple) else x_in.shape[0]
        topk_idx_in = topk_idx.contiguous().to(
            torch.long if isinstance(self.backend, EPAllGatherBackend) else deep_ep().topk_idx_t
        )
        topk_weights_in = topk_weights.to(dtype=torch.float32).contiguous()
        self._ensure_buffer(num_tokens, topk_idx_in.shape[1], slot=slot)
        return self.backend.dispatch_async(
            x_in,
            topk_idx_in,
            topk_weights_in,
            slot=slot,
            do_cpu_sync=do_cpu_sync,
            do_expand=do_expand,
            previous_event=previous_event,
            allocate_on_comm_stream=allocate_on_comm_stream,
            async_with_compute_stream=async_with_compute_stream,
        )

    def combine_async(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        handle: object,
        *,
        slot: int = 0,
        bias=None,
        previous_event=None,
        allocate_on_comm_stream: bool = True,
        async_with_compute_stream: bool = True,
    ):
        """Non-blocking DeepEP combine returning ``(combined_x, event_overlap)``."""
        if self._noop:
            if bias is None:
                return x, None
            if isinstance(bias, tuple):
                out = x
                for b in bias:
                    if b is not None:
                        out = out + b
                return out, None
            return x + bias, None
        x_wire = _wire_ready(x, self)
        topk_weights_in = topk_weights.to(dtype=torch.float32).contiguous()
        return self.backend.combine_async(
            x_wire,
            topk_weights_in,
            handle,
            slot=slot,
            bias=bias,
            previous_event=previous_event,
            allocate_on_comm_stream=allocate_on_comm_stream,
            async_with_compute_stream=async_with_compute_stream,
        )

    def combine_backward_async(
        self,
        grad_combined_x: torch.Tensor,
        handle: object,
        *,
        slot: int = 0,
        previous_event=None,
        allocate_on_comm_stream: bool = True,
        async_with_compute_stream: bool = True,
    ):
        """Non-blocking combine backward (dispatch reuse) returning ``(grad_x, event_overlap)``."""
        if self._noop:
            return grad_combined_x, None
        return self.backend.combine_backward_async(
            grad_combined_x.contiguous(),
            handle,
            slot=slot,
            previous_event=previous_event,
            allocate_on_comm_stream=allocate_on_comm_stream,
            async_with_compute_stream=async_with_compute_stream,
        )

    def dispatch_backward_async(
        self,
        grad_recv_x: torch.Tensor,
        grad_recv_topk_weights,
        handle: object,
        *,
        slot: int = 0,
        previous_event=None,
        allocate_on_comm_stream: bool = True,
        async_with_compute_stream: bool = True,
    ):
        """Non-blocking dispatch backward (combine) returning ``(grad_x, grad_w, event_overlap)``."""
        if self._noop:
            return grad_recv_x, grad_recv_topk_weights, None
        return self.backend.dispatch_backward_async(
            _wire_ready(grad_recv_x, self),
            grad_recv_topk_weights,
            handle,
            slot=slot,
            previous_event=previous_event,
            allocate_on_comm_stream=allocate_on_comm_stream,
            async_with_compute_stream=async_with_compute_stream,
        )

    def destroy(self, *, free_buffer: bool = True) -> None:
        """Drop this layer's claim (idempotent). With ``free_buffer``, COLLECTIVE over the EP group: freed once no
        layer on any rank claims it, so call only from a rank-synchronized point."""
        if not self._live:
            return
        self._live = False  # first, against re-entry
        _live_dispatchers.pop(id(self), None)
        self.backend.destroy(free_buffer=free_buffer)

    def __del__(self, _is_finalizing=sys.is_finalizing):
        # Interpreter teardown can clear this module's globals before the finalizer runs, so the
        # shutdown probe is bound as a default; past it the CUDA context may already be gone.
        if _is_finalizing():
            return
        # Drop the claim only: freeing is a collective, and the garbage collector fires at a moment no
        # other rank agrees on. destroy_all_dispatchers() frees what this leaves, at a barriered teardown.
        with contextlib.suppress(Exception):
            self.destroy(free_buffer=False)


def destroy_all_dispatchers() -> None:
    """COLLECTIVE over the world. Free every DeepEP buffer; call before ``dist.destroy_process_group()``, as Gin frees
    through the group communicator (after it, ``cudaErrorIllegalAddress``). The leading barrier aligns ranks after
    rank-asymmetric work under the process-group timeout, instead of the device-side
    ``HALO_DEEPEP_GPU_TIMEOUT_SECONDS`` spin of ``buffer.destroy()``; a MoE-less pipeline stage enters it too.
    Dispatchers only drop claims and arenas free in build order, since live dispatchers depend on each rank's GC and a
    free on the last claim would spin ranks in different barriers."""
    barrier()
    for dispatcher in list(_live_dispatchers.values()):
        dispatcher.destroy(free_buffer=False)
    free_all_ep_buffers()
    clear_ep_ag_len_cache()
    # The capacity entries hold their EP groups, which would pin every communicator past teardown.
    capacity_scope.clear()
