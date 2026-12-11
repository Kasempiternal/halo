"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan rewritten per group and per
document, and the two values no serving engine reads the way upstream's trainer does. Idempotent; a moved upstream
signature fails loud. The composite's head accessors, which change no forward, are set at import."""

import functools
import logging
from types import ModuleType
from typing import NamedTuple

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn

from halo.env import env_flag
from halo.kernels.mamba2_ssd import mamba2_ssd_scan
from halo.kernels.nemotron_h import fused_relu2, fused_rms_norm_gated, fused_sigmoid_biased_topk, pack_split3_grads
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.introspection.config_access import model_type_matches
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25
# The upstream originals, read here before apply_nemotron_h_patches replaces them.
UPSTREAM_MAMBA2_CHUNK_SCAN = nemotron_modeling.mamba2_chunk_scan
UPSTREAM_MAMBA2_SPLIT_CONV1D_SCAN_COMBINED = nemotron_modeling.mamba2_split_conv1d_scan_combined
UPSTREAM_MAMBA2_MIXER_INIT = nemotron_modeling.NemotronHMamba2Mixer.__init__
UPSTREAM_MAMBA2_MIXER_FORWARD = nemotron_modeling.NemotronHMamba2Mixer.forward
UPSTREAM_RMS_NORM_GATED_FORWARD = nemotron_modeling.NemotronHRMSNormGated.forward
UPSTREAM_MLP_FORWARD = nemotron_modeling.NemotronHMLP.forward
UPSTREAM_ATTENTION_FORWARD = nemotron_modeling.NemotronHAttention.forward
UPSTREAM_RADIO_LAYER_SCALE_INIT = radio_modeling.RadioLayerScale.__init__
# None on a PEFT release without it, which apply_nemotron_h_patches refuses.
UPSTREAM_PEFT_MAMBA_TARGET_CHECK = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, and the documents sharing a padded batch, longest
    first."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    return _RowLayout(
        tuple(tuple(lengths) for lengths in per_row),
        _padded_batches([length for lengths in per_row for length in lengths]),
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)


def _grouped_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _grouped_chunk_scan(hidden_batch, dt_batch, A, b_batch, c_batch, **scan_arguments)
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)


def _is_plain_cuda(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda and type(tensor.data) is torch.Tensor


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """CUDA bf16/fp16 uses fused Triton Mamba-2 SSD with native ``seq_idx`` isolation; fp32/CPU keeps grouped body."""
    if (
        hidden_states.dtype in (torch.bfloat16, torch.float16)
        and chunk_size >= 16
        and _is_plain_cuda(hidden_states)
        and _is_plain_cuda(dt)
        and _is_plain_cuda(A)
        and _is_plain_cuda(B)
        and _is_plain_cuda(C)
        and (D is None or _is_plain_cuda(D))
        and (dt_bias is None or _is_plain_cuda(dt_bias))
        and (initial_states is None or _is_plain_cuda(initial_states))
        and (seq_idx is None or _is_plain_cuda(seq_idx))
    ):
        if seq_idx is not None and (initial_states is not None or return_final_states):
            layout = _row_layout(seq_idx)
            if sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
        return mamba2_ssd_scan(
            hidden_states,
            dt,
            A,
            B,
            C,
            chunk_size=chunk_size,
            D=D,
            dt_bias=dt_bias,
            initial_states=initial_states,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            return_final_states=return_final_states,
            seq_idx=seq_idx,
        )

    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    with torch.autocast(hidden_states.device.type, enabled=False):
        layout = None if seq_idx is None else _row_layout(seq_idx)
        if layout is not None and sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
            if initial_states is not None or return_final_states:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
            return _scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
        output, final_state = _grouped_chunk_scan(
            hidden_states, dt, A, B, C, initial_states=initial_states, **scan_arguments
        )
    return (output, final_state) if return_final_states else output


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


_ZERO_SCALARS: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _zero_expand(x: torch.Tensor, out_features: int) -> torch.Tensor:
    key = (x.device, x.dtype)
    z = _ZERO_SCALARS.get(key)
    if z is None:
        if x.is_cuda:
            with torch.cuda.stream(torch.cuda.default_stream(x.device)):
                z = torch.zeros((1,), device=x.device, dtype=x.dtype)
            torch.cuda.current_stream(x.device).wait_stream(torch.cuda.default_stream(x.device))
        else:
            z = torch.zeros((1,), device=x.device, dtype=x.dtype)
        _ZERO_SCALARS[key] = z
    return z.view(*([1] * (x.ndim - 1)), 1).expand(*x.shape[:-1], out_features)


class _SkipRecomputeLinearFwd(torch.autograd.Function):
    """Skip terminal linear matmul during GC recompute when its forward output has zero value-reading consumers."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        return _zero_expand(x, weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight = ctx.saved_tensors
        g2d = grad_output.reshape(-1, grad_output.shape[-1])
        if g2d.stride(-1) != 1:
            g2d = g2d.contiguous()
        x2d = x.reshape(-1, x.shape[-1])
        if x2d.stride(-1) != 1:
            x2d = x2d.contiguous()
        w_dt = weight if weight.dtype == g2d.dtype else weight.to(g2d.dtype)
        dx = torch.mm(g2d, w_dt).to(x.dtype).view(x.shape) if ctx.needs_input_grad[0] else None
        dw = torch.mm(g2d.t(), x2d.to(g2d.dtype)).to(weight.dtype) if ctx.needs_input_grad[1] else None
        db = g2d.sum(dim=0).to(weight.dtype) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
        return dx, dw, db


def _can_skip_terminal_recompute_linear(owner: nn.Module, proj: nn.Module, x: torch.Tensor) -> bool:
    if not (
        x.is_cuda
        and type(proj) is nn.Linear
        and _is_plain_cuda(proj.weight)
        and env_flag("HALO_GC_SKIP_DEAD_TERMINAL", True)
    ):
        return False
    scope = active_recompute_scope()
    if scope is None or not (scope.is_recompute and scope.grad_enabled):
        return False
    return not (owner._forward_hooks or proj._forward_hooks or proj._forward_pre_hooks)


def _terminal_linear(owner: nn.Module, proj: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if _can_skip_terminal_recompute_linear(owner, proj, x):
        return _SkipRecomputeLinearFwd.apply(x, proj.weight, proj.bias)
    return proj(x)


class _DirectSliceSplit3(torch.autograd.Function):
    """Zero-copy 3-way trailing-dim narrow split avoiding ``CatArrayBatchedCopy`` allocation/staging overhead."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, s0: int, s1: int, s2: int):
        ctx.sizes = (s0, s1, s2)
        ctx.shape = x.shape
        ctx.dtype = x.dtype
        ctx.device = x.device
        return x.narrow(-1, 0, s0), x.narrow(-1, s0, s1), x.narrow(-1, s0 + s1, s2)

    @staticmethod
    def backward(ctx, d0: torch.Tensor | None, d1: torch.Tensor | None, d2: torch.Tensor | None):
        s0, s1, s2 = ctx.sizes
        if ctx.device.type == "cuda" and d0 is not None and d1 is not None and d2 is not None:
            return pack_split3_grads(d0, d1, d2, ctx.shape, ctx.dtype), None, None, None
        dx = torch.empty(ctx.shape, device=ctx.device, dtype=ctx.dtype)
        for offset, width, grad in ((0, s0, d0), (s0, s1, d1), (s0 + s1, s2, d2)):
            sl = dx.narrow(-1, offset, width)
            if grad is None:
                sl.zero_()
            else:
                sl.copy_(grad)
        return dx, None, None, None


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward
    causal_conv1d_fn = getattr(nemotron_modeling, "causal_conv1d_fn", None)

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)

    @functools.wraps(original_forward)
    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        if (
            causal_conv1d_fn is not None
            and cache is None
            and attention_mask is None
            and hidden_states.ndim == 3
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and _is_plain_cuda(hidden_states)
            and self.chunk_size >= 16
            and (
                env_flag("HALO_FAST_MAMBA_MIXER", True)
                or _can_skip_terminal_recompute_linear(self, self.out_proj, hidden_states)
            )
        ):
            batch_size, seq_len, _ = hidden_states.shape
            dtype = hidden_states.dtype
            projected = self.in_proj(hidden_states)
            gate, xbc, dt = _DirectSliceSplit3.apply(
                projected, self.intermediate_size, self.conv_dim, self.num_heads
            )
            conv_out = causal_conv1d_fn(
                xbc.transpose(1, 2),
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                activation=self.activation,
                seq_idx=kwargs.get("seq_idx"),
            ).transpose(1, 2)
            bg_dim = self.n_groups * self.ssm_state_size
            x_ssm, b_ssm, c_ssm = _DirectSliceSplit3.apply(conv_out, self.intermediate_size, bg_dim, bg_dim)
            scan_out = mamba2_ssd_scan(
                x_ssm.view(batch_size, seq_len, self.num_heads, self.head_dim),
                dt,
                -torch.exp(self.A_log.float()),
                b_ssm.view(batch_size, seq_len, self.n_groups, self.ssm_state_size),
                c_ssm.view(batch_size, seq_len, self.n_groups, self.ssm_state_size),
                chunk_size=self.chunk_size,
                D=self.D,
                dt_bias=self.dt_bias,
                initial_states=None,
                dt_softplus=True,
                dt_limit=self.time_step_limit,
                return_final_states=False,
                seq_idx=kwargs.get("seq_idx"),
            ).reshape(batch_size, seq_len, -1)
            normed = self.norm(scan_out, gate)
            return _terminal_linear(self, self.out_proj, normed.to(dtype))
        return original_forward(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def _patch_rms_norm_gated() -> None:
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    if getattr(norm_cls.forward, "_halo_nemotron_patched", False):
        return
    original_forward = UPSTREAM_RMS_NORM_GATED_FORWARD

    @functools.wraps(original_forward)
    def forward(self, hidden_states, gate=None):
        if (
            _is_plain_cuda(hidden_states)
            and _is_plain_cuda(self.weight)
            and (gate is None or _is_plain_cuda(gate))
        ):
            out_dtype = gate.dtype if gate is not None else None
            return fused_rms_norm_gated(
                hidden_states,
                self.weight,
                gate,
                self.group_size,
                self.variance_epsilon,
                out_dtype=out_dtype,
            )
        return original_forward(self, hidden_states, gate=gate)

    forward._halo_nemotron_patched = True
    patch_layer_forward(norm_cls, forward)


def _patch_mlp_relu2() -> None:
    mlp_cls = nemotron_modeling.NemotronHMLP
    if getattr(mlp_cls.forward, "_halo_nemotron_patched", False):
        return
    original_forward = UPSTREAM_MLP_FORWARD

    @functools.wraps(original_forward)
    def forward(self, x):
        if _is_plain_cuda(x) and type(self.act_fn).__name__ == "ReLUSquaredActivation":
            return _terminal_linear(self, self.down_proj, fused_relu2(self.up_proj(x), inplace=True))
        return original_forward(self, x)

    forward._halo_nemotron_patched = True
    patch_layer_forward(mlp_cls, forward)


def _patch_attention_terminal() -> None:
    attn_cls = nemotron_modeling.NemotronHAttention
    if getattr(attn_cls.forward, "_halo_nemotron_patched", False):
        return
    original_forward = UPSTREAM_ATTENTION_FORWARD
    all_attn = nemotron_modeling.ALL_ATTENTION_FUNCTIONS
    eager_attn = nemotron_modeling.eager_attention_forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        if cache is None and _can_skip_terminal_recompute_linear(self, self.o_proj, hidden_states):
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            q = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            k = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            attn_fn = all_attn.get_interface(self.config._attn_implementation, eager_attn)
            attn_out, attn_weights = attn_fn(
                self,
                q,
                k,
                v,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                **kwargs,
            )
            attn_out = attn_out.reshape(*input_shape, -1).contiguous()
            return _SkipRecomputeLinearFwd.apply(attn_out, self.o_proj.weight, self.o_proj.bias), attn_weights
        return original_forward(self, hidden_states, attention_mask=attention_mask, cache=cache, **kwargs)

    forward._halo_nemotron_patched = True
    patch_layer_forward(attn_cls, forward)


def _warm_nemotron_h_kernels(model: nn.Module) -> None:
    config = getattr(model, "config", None)
    if config is None or not model_type_matches(config, "nemotron_h"):
        return
    param = next((p for p in model.parameters() if p.is_cuda), None)
    if param is None:
        return
    device = param.device
    text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
    nheads = getattr(text_cfg, "mamba_num_heads", 64)
    headdim = getattr(text_cfg, "mamba_head_dim", 64)
    ngroups = getattr(text_cfg, "n_groups", 8)
    dstate = getattr(text_cfg, "ssm_state_size", 128)
    chunk_size = getattr(text_cfg, "chunk_size", 128)
    if chunk_size < 16:
        return

    warm_len = 2 * chunk_size
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        for has_si in (False, True):
            x = torch.zeros((1, warm_len, nheads, headdim), device=device, dtype=torch.bfloat16, requires_grad=True)
            dt = torch.zeros((1, warm_len, nheads), device=device, dtype=torch.bfloat16, requires_grad=True)
            A = -torch.ones((nheads,), device=device, dtype=torch.float32, requires_grad=True)
            B = torch.zeros((1, warm_len, ngroups, dstate), device=device, dtype=torch.bfloat16, requires_grad=True)
            C = torch.zeros((1, warm_len, ngroups, dstate), device=device, dtype=torch.bfloat16, requires_grad=True)
            D = torch.ones((nheads,), device=device, dtype=torch.bfloat16, requires_grad=True)
            bias = torch.zeros((nheads,), device=device, dtype=torch.bfloat16, requires_grad=True)
            si = torch.zeros((1, warm_len), device=device, dtype=torch.int32) if has_si else None
            out = mamba2_ssd_scan(
                x, dt, A, B, C, chunk_size=chunk_size, D=D, dt_bias=bias, dt_softplus=True, seq_idx=si
            )
            torch.autograd.grad(out.sum(), [x, dt, A, B, C, D, bias])

        inter = nheads * headdim
        xn = torch.zeros((1, 16, inter), device=device, dtype=torch.float32, requires_grad=True)
        gn = torch.zeros((1, 16, inter), device=device, dtype=torch.bfloat16, requires_grad=True)
        wn = torch.ones((inter,), device=device, dtype=torch.bfloat16, requires_grad=True)
        yn = fused_rms_norm_gated(xn, wn, gn, inter // ngroups, 1e-5, out_dtype=torch.bfloat16)
        torch.autograd.grad(yn.sum(), [xn, wn, gn])

        xr = torch.zeros((16, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
        torch.autograd.grad(fused_relu2(xr).sum(), [xr])

        n_experts = getattr(text_cfg, "n_routed_experts", 0) or 0
        top_k = getattr(text_cfg, "num_experts_per_tok", 0) or 0
        n_group = getattr(text_cfg, "n_group", 1) or 1
        norm_topk = bool(getattr(text_cfg, "norm_topk_prob", True))
        if n_group == 1 and 0 < n_experts <= 512 and 0 < top_k <= min(16, n_experts):
            xl = torch.zeros((16, n_experts), device=device, dtype=torch.float32, requires_grad=True)
            for b_dtype in (torch.float32, torch.bfloat16):
                xb = torch.zeros((n_experts,), device=device, dtype=b_dtype)
                _, xw = fused_sigmoid_biased_topk(xl, xb, top_k, norm_topk, 1.0)
                torch.autograd.grad(xw.sum(), [xl])


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHRMSNormGated.forward, ("self", "hidden_states", "gate"), patch
    )
    verify_upstream_parameters(nemotron_modeling.NemotronHMLP.forward, ("self", "x"), patch)
    verify_upstream_parameters(
        nemotron_modeling.NemotronHAttention.forward, ("self", "hidden_states", "attention_mask", "cache", "kwargs"), patch
    )
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    _patch_rms_norm_gated()
    _patch_mlp_relu2()
    _patch_attention_terminal()
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    register_kernel_warmup(_warm_nemotron_h_kernels)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H with Triton Mamba-2 SSD scan, fused RMSNormGated, fused ReLU2, its time-step limit, "
            "Radio's lambda1, and PEFT's Mamba target check to admit out_proj"
        )
