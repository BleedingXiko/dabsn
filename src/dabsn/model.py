"""DABSN blocks, backbones, task models, and language-model wrappers."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch._subclasses.fake_tensor import is_fake
from torch.utils.checkpoint import checkpoint

from .adapters import build_input_adapter, build_output_head
from .components import BuildContext, ComponentOutput
from .config import (
    DABSNConfig,
    DABSNLayerSpec,
    CapacityOption,
    EngramOption,
    TemporalCreditMode,
    coerce_engram_config,
    validate_training_architecture,
)
from .core import DABSNCore
from .capacity import DABSNCapacitySubsystem, capacity_config
from .engram import DABSNEngram
from .read import DABSNRead, _stream_is_capturing


class MLPRMSNorm(nn.Module):
    """Scale-only normalization used exclusively by the optional MLP branch."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.is_cuda:
            from .kernels.mlp import cuda_mlp_rms_norm

            normalized = cuda_mlp_rms_norm(inputs, self.weight, self.eps)
            if normalized is not None:
                return normalized
        if hasattr(F, "rms_norm"):
            if inputs.dtype == self.weight.dtype == torch.float32:
                return F.rms_norm(inputs, (inputs.shape[-1],), self.weight, self.eps)
            normalized = F.rms_norm(inputs.float(), (inputs.shape[-1],), None, self.eps)
            return normalized.to(inputs.dtype) * self.weight
        scale = torch.rsqrt(inputs.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (inputs.float() * scale).to(inputs.dtype) * self.weight


def _residual_mlp(inputs: Tensor, norm: MLPRMSNorm, fc1: nn.Linear, fc2: nn.Linear) -> Tensor:
    from .kernels.grouped_gemm import fused_relu2

    return inputs + fc2(fused_relu2(fc1(norm(inputs))))


class ResidualMLPComponent(nn.Module):
    """Standalone post-DABSN residual MLP branch."""

    def __init__(self, dim: int, ratio: float) -> None:
        super().__init__()
        inner_dim = int(round(float(ratio) * int(dim)))
        if inner_dim <= 0:
            raise ValueError("mlp_ratio is too small to produce a non-empty MLP")
        self.dim = int(dim)
        self.ratio = float(ratio)
        self.norm = MLPRMSNorm(self.dim)
        self.fc1 = nn.Linear(self.dim, inner_dim, bias=False)
        self.fc2 = nn.Linear(inner_dim, self.dim, bias=False)
        nn.init.normal_(self.fc1.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc2.weight)

    def forward(self, inputs: Tensor) -> Tensor:
        return _residual_mlp(inputs, self.norm, self.fc1, self.fc2)


class _AppendBankSlice(torch.autograd.Function):
    """Append one chunk's rows into a preallocated growing online bank buffer.

    Eliminates O(T^2 / chunk) ``torch.cat`` copies across chunks of a multi-chunk
    online step while preserving exact logical length ``pos1`` (no scanning over
    unused capacity) and exact O(chunk) autograd routing.
    """

    @staticmethod
    def forward(ctx, buffer: Tensor, rows: Tensor, pos0: int, pos1: int) -> Tensor:
        with torch.no_grad():
            buffer[:, pos0:pos1].copy_(rows.detach().to(buffer.dtype))
        ctx.pos0 = pos0
        ctx.pos1 = pos1
        ctx.rows_dtype = rows.dtype
        return buffer.detach()[:, :pos1]

    @staticmethod
    def backward(ctx, grad: Tensor):
        return None, grad[:, ctx.pos0 : ctx.pos1].to(ctx.rows_dtype), None, None


def _append_growing_bank(
    workspace: dict[str, Any],
    carried: Mapping[str, Tensor],
    chunk_bank: Mapping[str, Tensor],
) -> dict[str, Tensor] | None:
    """Append ``chunk_bank`` into a step-scoped preallocated growing bank.

    Returns None when the workspace is unavailable or does not match the chunk.
    """
    write = chunk_bank["write"]
    batch, steps = int(write.shape[0]), int(write.shape[1])
    cap = int(workspace["capacity"])
    if batch != int(workspace["batch"]):
        return None
    buffers: dict[str, Tensor] | None = workspace.get("buffers")
    cur_len = int(workspace["length"])
    if cur_len + steps > cap:
        return None
    if buffers is None:
        existing = int(carried["write"].shape[1]) if carried else 0
        if existing != cur_len:
            return None
        buffers = {}
        for name in _FIXED_BANK_NAMES:
            val = chunk_bank[name]
            buf = val.detach().new_empty((batch, cap) + tuple(val.shape[2:]))
            if existing > 0:
                buf[:, :existing].copy_(carried[name].detach().to(buf.dtype))
            buffers[name] = buf
        workspace["buffers"] = buffers
    elif carried and int(carried["write"].shape[1]) != cur_len:
        return None

    pos0, pos1 = cur_len, cur_len + steps
    bank: dict[str, Tensor] = {}
    for name in _FIXED_BANK_NAMES:
        val = chunk_bank[name]
        if name in ("valid", "position"):
            with torch.no_grad():
                buffers[name][:, pos0:pos1].copy_(val)
            bank[name] = buffers[name][:, :pos1]
        else:
            bank[name] = _AppendBankSlice.apply(buffers[name], val, pos0, pos1)
    workspace["length"] = pos1
    return bank


class _WriteBankRows(torch.autograd.Function):
    """Write one chunk's rows into a persistent online bank buffer in place.

    ``buffer`` is detached carried storage; ``rows`` carries the chunk's
    gradient. The returned tensor is the buffer itself (marked dirty), so the
    read sees the whole bank without a copy, while backward routes the bank
    gradient to the chunk rows only -- O(chunk), never O(capacity) autograd.
    """

    @staticmethod
    def forward(ctx, buffer: Tensor, rows: Tensor, slots: Tensor) -> Tensor:
        index = slots.view(*slots.shape, *([1] * (rows.dim() - 2))).expand_as(rows)
        buffer.scatter_(1, index, rows.detach().to(buffer.dtype))
        ctx.mark_dirty(buffer)
        ctx.save_for_backward(index)
        ctx.rows_dtype = rows.dtype
        return buffer

    @staticmethod
    def backward(ctx, grad: Tensor):
        (index,) = ctx.saved_tensors
        return None, grad.gather(1, index).to(ctx.rows_dtype), None


_FIXED_BANK_NAMES = (
    "write",
    "novelty_mean",
    "plasticity_mean",
    "energy_mean",
    "saturation_mean",
    "valid",
    "position",
)


def allocate_fixed_online_bank(
    block: "DABSNBlock",
    batch: int,
    capacity: int,
    *,
    device,
    dtype: torch.dtype,
) -> dict[str, Tensor]:
    """An empty fixed-capacity online bank (every slot invalid) for ``block``.

    Equivalent to no bank: the first chunk counts zero valid entries either way.
    """

    shape = (int(batch), int(capacity))
    bank = {"write": torch.zeros(shape + (int(block.state_dim),), device=device, dtype=dtype)}
    for name in ("novelty_mean", "plasticity_mean", "energy_mean", "saturation_mean"):
        bank[name] = torch.zeros(shape, device=device, dtype=dtype)
    bank["valid"] = torch.zeros(shape, device=device, dtype=torch.bool)
    bank["position"] = torch.zeros(shape, device=device, dtype=torch.int64)
    return bank


def _fixed_online_bank(
    carried: Mapping[str, Tensor],
    chunk_bank: Mapping[str, Tensor],
    old_counts: Tensor,
    capacity: int,
) -> dict[str, Tensor]:
    """Fixed-capacity online read bank (``block._online_bank_capacity``, off by default).

    Allocated once at ``capacity`` entries and filled in place slot by slot, so
    every chunk sees the same shapes and no chunk copies the bank. Slot equals
    stream position (both restart at a lane reset), unfilled slots are invalid,
    and invalid entries are masked exactly as entries invalidated by a stream
    reset already are. Admission is untouched: membership is still decided over
    every valid entry. The carried buffers are consumed (updated in place), as
    Capacity's online feature state already is.
    """

    write = chunk_bank["write"]
    batch, steps = int(write.shape[0]), int(write.shape[1])
    if steps > capacity:
        raise ValueError(f"online chunk of {steps} steps exceeds the fixed bank capacity {capacity}")
    if carried:
        if int(carried["write"].shape[1]) != capacity:
            raise ValueError(
                f"online read bank holds {int(carried['write'].shape[1])} entries, "
                f"expected the fixed capacity {capacity}"
            )
        buffers = {name: carried[name].detach() for name in _FIXED_BANK_NAMES}
    else:
        buffers = {
            name: value.detach().new_zeros((batch, capacity) + tuple(value.shape[2:]))
            for name, value in chunk_bank.items()
        }
    # Overflow is a hard failure decided on device: no host sync, capturable.
    torch._assert_async(
        old_counts.max() <= capacity - steps,
        "online read bank overflow: the fixed capacity is full",
    )
    slots = old_counts.unsqueeze(1) + torch.arange(
        steps, dtype=torch.int64, device=write.device
    ).unsqueeze(0)
    bank: dict[str, Tensor] = {}
    for name in _FIXED_BANK_NAMES:
        value = chunk_bank[name]
        if name in ("valid", "position"):
            with torch.no_grad():
                buffers[name].scatter_(1, slots, value)
            bank[name] = buffers[name]
        else:
            bank[name] = _WriteBankRows.apply(buffers[name], value, slots)
    return bank


class DABSNBlock(nn.Module):
    """One canonical core plus admitted/permanent/long read."""

    input_dim: int
    hidden_dim: int
    state_dim: int
    core: DABSNCore
    read: DABSNRead
    read_gain: Tensor
    field_read_gain: Tensor | None
    state_to_hidden: nn.Module
    residual_skip: nn.Linear | None
    mlp_ratio: float | None
    mlp_norm: MLPRMSNorm | None
    mlp_fc1: nn.Linear | None
    mlp_fc2: nn.Linear | None

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        state_dim: int,
        read_geometry: str,
        *,
        residual: bool = False,
        mlp_ratio: float | None = None,
        capacity: CapacityOption = None,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.state_dim = state_dim
        self.read_geometry = read_geometry
        self.core = DABSNCore(input_dim=input_dim, hidden_dim=state_dim)
        self.read = DABSNRead(hidden_dim=state_dim, read_geometry=read_geometry)
        self.read_gain = nn.Parameter(torch.full((1,), 0.01))
        self.field_read_gain = (
            nn.Parameter(torch.full((1,), 1.0)) if read_geometry == "field" else None
        )
        resolved_capacity = capacity_config(capacity)
        self.capacity_config = resolved_capacity
        self.capacity_behind = resolved_capacity is not None and resolved_capacity.placement == "behind"
        self.capacity_module = (
            None
            if resolved_capacity is None
            else DABSNCapacitySubsystem(
                hidden_dim if self.capacity_behind else input_dim,
                hidden_dim if self.capacity_behind else state_dim,
                resolved_capacity,
            )
        )
        self.state_to_hidden = (
            nn.Identity() if state_dim == hidden_dim else nn.Linear(state_dim, hidden_dim)
        )
        self.residual = bool(residual)
        self.residual_skip = None
        if self.residual and input_dim != hidden_dim:
            self.residual_skip = nn.Linear(input_dim, hidden_dim, bias=False)
            nn.init.normal_(
                self.residual_skip.weight,
                mean=0.0,
                std=(1.0 / input_dim) ** 0.5,
            )

        if mlp_ratio is not None and float(mlp_ratio) <= 0:
            raise ValueError("mlp_ratio must be positive or None")
        self.mlp_ratio = None if mlp_ratio is None else float(mlp_ratio)
        self.mlp_norm = None
        self.mlp_fc1 = None
        self.mlp_fc2 = None
        if self.mlp_ratio is not None:
            inner_dim = int(round(self.mlp_ratio * hidden_dim))
            if inner_dim <= 0:
                raise ValueError("mlp_ratio is too small to produce a non-empty MLP")
            self.mlp_norm = MLPRMSNorm(hidden_dim)
            self.mlp_fc1 = nn.Linear(hidden_dim, inner_dim, bias=False)
            self.mlp_fc2 = nn.Linear(inner_dim, hidden_dim, bias=False)
            nn.init.normal_(self.mlp_fc1.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.mlp_fc2.weight)
        self.last_trace: dict[str, object] = {}
        self.last_signals: dict[str, Tensor] = {}

    def _finish_block(self, inputs: Tensor, dabsn_output: Tensor) -> Tensor:
        """Apply the configured residual projection."""

        hidden = dabsn_output
        if self.residual:
            skip = inputs if self.residual_skip is None else self.residual_skip(inputs)
            hidden = skip + hidden
        return hidden

    def forward_mlp(self, hidden: Tensor) -> Tensor:
        """Apply the downstream dense MLP to the completed DABSN output."""

        if self.mlp_fc2 is None:
            return hidden
        assert self.mlp_fc1 is not None and self.mlp_norm is not None
        return _residual_mlp(hidden, self.mlp_norm, self.mlp_fc1, self.mlp_fc2)

    def _merge_world(self, inputs, fused, initial_features=None, *, carry=False):
        """Merge Capacity once, on the configured side of projection and residual."""
        capacity = self.capacity_module
        if capacity is None:
            return self._finish_block(inputs, self.state_to_hidden(fused)), None
        source = self._finish_block(inputs, self.state_to_hidden(fused)) if self.capacity_behind else inputs
        result = capacity(source, initial_features=initial_features, return_state=carry)
        contribution, state = result if carry else (result, None)
        if self.capacity_behind:
            return source + contribution, state
        return self._finish_block(inputs, self.state_to_hidden(fused + contribution)), state

    def _resolve_block_chunk_t(self, inputs: Tensor) -> int:
        """Decide the time-chunk width for the core scan.

        ``block_chunk_t``/``DABSN_BLOCK_CHUNK_T``: ``-1`` forces off, ``>0`` is an
        explicit width, ``0`` (default) is auto -- engage only under real device
        memory pressure. On CPU (or when free memory is unknown) auto stays off,
        so CPU behavior and the release gate are unchanged.

        Chunking is off under CUDA-graph capture at any setting: the per-chunk
        ``checkpoint`` recompute is not capturable, and a graph already bounds
        activation memory by replaying one fixed allocation. ``_capture_no_chunk``
        (set by ``runtime.graph``) covers the warmup iterations too, so warmup and
        capture run the same structure.
        """
        # Under compilation, off -- for the same reason it is off under capture,
        # and before anything host-side is touched. Everything below this line
        # reads process state rather than tensors: an environment variable, live
        # free memory, a Python dict cache. None of that belongs inside a traced
        # graph, the compiler bounds the activation footprint itself, and a
        # structural decision made mid-trace would only produce recompiles.
        if torch.compiler.is_compiling():
            return 0
        T = int(inputs.shape[1])
        raw = os.environ.get("DABSN_BLOCK_CHUNK_T")
        setting = int(raw) if raw not in (None, "") else 0
        if getattr(self, "_capture_no_chunk", False) or _stream_is_capturing():
            if setting > 0:
                from .runtime.dispatch import warn_routing_once

                warn_routing_once(
                    "block_chunk",
                    "DABSN_BLOCK_CHUNK_T is set but CUDA-graph capture cannot "
                    "replay checkpoint recompute; chunking is off for graphed "
                    "steps (the graph bounds activation memory itself)",
                    chunk_t=setting,
                )
            return 0
        if setting < 0:
            return 0  # forced off
        if setting > 0:
            return min(setting, T)
        # auto: decided ONCE per execution shape and remembered. Re-deciding per
        # call would read whatever free memory happens to be around at that
        # moment, so the same shape could chunk on one step and not the next --
        # nondeterministic structure, and a warmup/capture mismatch waiting to
        # happen. The first answer for a shape is the answer for that shape.
        B = int(inputs.shape[0])
        H = int(self.state_dim)
        key = (B, T, H, inputs.dtype)
        # Plain attribute rather than `self.__dict__.setdefault(...)`: reaching
        # into `__dict__` is untraceable ("Dynamo does not know how to trace
        # method setdefault"), and it is the same lazy init either way.
        cache = getattr(self, "_block_chunk_auto", None)
        if cache is None:
            cache = {}
            self._block_chunk_auto = cache
        if key in cache:
            return cache[key]
        if not inputs.is_cuda:
            cache[key] = 0
            return 0
        try:
            free_bytes, _total = torch.cuda.mem_get_info(inputs.device)
        except Exception:  # noqa: BLE001 - any driver refusal means "don't chunk"
            cache[key] = 0
            return 0
        elem = inputs.element_size()
        # ~8 full-T [B,T,H] tapes are the core's activation working set.
        est = 8 * B * T * H * elem
        decision = 0
        if est > 0.5 * float(free_bytes):
            # Target roughly a quarter of the footprint per chunk.
            target = max(1, int(T * (0.5 * free_bytes) / est) // 4)
            decision = max(1, min(target, T))
        cache[key] = decision
        return decision

    def _chunked_core(self, inputs: Tensor, chunk_t: int):
        """Run the core scan in exact time-chunks, carrying (budget, energy,
        saturation) across chunk boundaries and assembling the full-T public
        tapes. Each chunk is wrapped in ``torch.utils.checkpoint`` while training
        so only one chunk's activation graph is live at a time -- the core's
        activation working set drops from O(T) to O(chunk_t). Exactness is the
        same carried-state parity the release gate pins (chunked == full).
        """
        B, T, _ = inputs.shape
        carry = self.core.initial_state(B, device=inputs.device, dtype=inputs.dtype)
        tapes: list[list[Tensor]] = [[] for _ in range(7)]
        use_ckpt = self.training and torch.is_grad_enabled()
        for t0 in range(0, T, chunk_t):
            t1 = min(T, t0 + chunk_t)
            chunk = inputs[:, t0:t1]

            def run(chunk_in, b_in, e_in, c_in):
                result, final = self.core.forward_from_state(
                    chunk_in,
                    initial_state=(b_in, e_in, c_in),
                    return_writes=True,
                    return_cocktail=True,
                    return_final_state=True,
                )
                return (*result, *final)

            if use_ckpt:
                outs = checkpoint(run, chunk, carry[0], carry[1], carry[2], use_reentrant=False)
            else:
                outs = run(chunk, carry[0], carry[1], carry[2])
            for i in range(7):
                tapes[i].append(outs[i])
            carry = (outs[7], outs[8], outs[9])
        return tuple(torch.cat(parts, dim=1) for parts in tapes)

    def forward_world(self, inputs: Tensor) -> Tensor:
        if inputs.dim() == 4:
            batch, cells, steps, dim = inputs.shape
            inputs = inputs.reshape(batch, cells * steps, dim)
        chunk_t = self._resolve_block_chunk_t(inputs)
        if chunk_t and chunk_t < int(inputs.shape[1]):
            trajectory, novelty, plasticity, expression, write, energy, saturation = (
                self._chunked_core(inputs, chunk_t)
            )
        else:
            trajectory, novelty, plasticity, expression, write, energy, saturation = self.core(
                inputs,
                return_writes=True,
                return_cocktail=True,
            )
        y, budget = trajectory.split(self.state_dim, dim=-1)
        read = self.read(
            y,
            budget,
            expression,
            write,
            novelty,
            plasticity,
            energy,
            saturation,
            field_shape=None,
        )
        fused_state = y + self.read_gain * read
        output, _ = self._merge_world(inputs, fused_state)
        compiling = torch.compiler.is_compiling()
        fake_tensor = not compiling and is_fake(inputs)
        trace_enabled = (
            not compiling
            and not fake_tensor
            and (os.environ.get("DABSN_COLLECT_TRACES", "0") == "1" or not inputs.is_cuda)
        )
        if trace_enabled:
            self.last_signals = {
                "ay": expression.detach(),
                "write": write.detach(),
                "y": y.detach(),
                "b": budget.detach(),
                "read": read.detach(),
                "novelty": novelty.detach(),
                "plasticity": plasticity.detach(),
                "energy": energy.detach(),
                "saturation": saturation.detach(),
            }
        else:
            self.last_signals = {}
        self.last_trace = {
            "read_geometry": self.read_geometry,
            # Resolving a lazily recorded width is a host sync: only with traces.
            "admitted_n_max": (
                self.read.last_n_max if trace_enabled else self.read.peek_last_n_max()
            ),
            "hybrid_gate": self.read.last_hybrid_gate,
            "seq_norm": self.read.last_seq_norm,
            "field_norm": self.read.last_field_norm,
            "field_neighbors": self.read.last_field_neighbors,
            "admit_gate_mean": self.read.last_admit_gate_mean,
            "core_path": "seq_scan",
            "long_scan_norm": self.read.last_long_scan_norm,
            "read_contract": self.read.last_read_contract,
            "read_gain": float(self.read_gain.detach().cpu()) if trace_enabled else None,
            "capacity_mode": None if self.capacity_module is None else self.capacity_module.mode,
            "capacity_size": 0 if self.capacity_module is None else self.capacity_module.size,
            "capacity_active_units": 0 if self.capacity_module is None else self.capacity_module.active_units,
            "capacity_ratio": None if self.capacity_module is None else self.capacity_module.capacity_ratio,
            "capacity_activation": None if self.capacity_module is None else self.capacity_module.activation,
        }
        return output

    def forward_world_online(self, inputs: Tensor, layer_state):
        """Run one bounded online-credit chunk from explicit layer state."""

        from .temporal_credit import (
            OnlineCoreFrame,
            OnlineLayerState,
            OnlineLongReadFrame,
        )

        self.validate_online()
        if not isinstance(layer_state, OnlineLayerState):
            raise TypeError("forward_world_online requires OnlineLayerState")
        core_frame = OnlineCoreFrame(layer_state.core_eligibility)
        result, final_core = self.core.forward_from_state(
            inputs,
            initial_state=layer_state.core_recurrent,
            return_writes=True,
            return_cocktail=True,
            return_final_state=True,
            temporal_credit="online",
            eligibility_state=layer_state.core_eligibility,
            online_frame=core_frame,
        )
        trajectory, novelty, plasticity, expression, write, energy, saturation = result
        y, budget = trajectory.split(self.state_dim, dim=-1)
        long_frame = OnlineLongReadFrame(layer_state.long_eligibility)
        if self.read_geometry == "seq":
            batch, chunk_steps = write.shape[:2]
            if layer_state.read_bank:
                old_counts = layer_state.read_bank["valid"].sum(dim=1, dtype=torch.int64)
            else:
                old_counts = torch.zeros(batch, dtype=torch.int64, device=write.device)
            chunk_bank = {
                "write": write,
                "novelty_mean": novelty.mean(dim=-1),
                "plasticity_mean": plasticity.mean(dim=-1),
                "energy_mean": energy.mean(dim=-1),
                "saturation_mean": saturation.mean(dim=-1),
                "valid": torch.ones(
                    batch, chunk_steps, dtype=torch.bool, device=write.device
                ),
                "position": old_counts.unsqueeze(1)
                + torch.arange(chunk_steps, dtype=torch.int64, device=write.device).unsqueeze(0),
            }
            capacity = getattr(self, "_online_bank_capacity", None)
            if capacity:
                bank = _fixed_online_bank(layer_state.read_bank, chunk_bank, old_counts,
                                          int(capacity))
            else:
                growing = None
                if write.is_cuda and not torch.compiler.is_compiling() and not _stream_is_capturing():
                    from .kernels.core_persistent import _ONLINE_OPERANDS
                    scope = _ONLINE_OPERANDS.get()
                    if scope is not None:
                        ws = scope.get("growing_bank")
                        if ws is not None:
                            growing = _append_growing_bank(ws, layer_state.read_bank, chunk_bank)
                if growing is not None:
                    bank = growing
                else:
                    bank = (
                        chunk_bank
                        if not layer_state.read_bank
                        else {
                            name: torch.cat((layer_state.read_bank[name], value), dim=1)
                            for name, value in chunk_bank.items()
                        }
                    )

            def widen(name: str) -> Tensor:
                return bank[f"{name}_mean"].unsqueeze(-1).expand(-1, -1, self.state_dim)

            read, final_long = self.read.forward_query_bank(
                y,
                budget,
                expression,
                write,
                novelty,
                plasticity,
                energy,
                saturation,
                bank_y=None,
                bank_b=None,
                bank_ay=None,
                bank_write=bank["write"],
                bank_novelty=widen("novelty"),
                bank_p=widen("plasticity"),
                bank_energy=widen("energy"),
                bank_saturation=widen("saturation"),
                query_start=old_counts,
                bank_valid_mask=bank["valid"],
                bank_positions=bank["position"],
                initial_long_state=layer_state.long_recurrent,
                return_long_state=True,
                temporal_credit="online",
                long_eligibility_state=layer_state.long_eligibility,
                online_long_frame=long_frame,
                _static_bank_width=bool(capacity),
                _appended_write_tail=bool(layer_state.read_bank) and not capacity,
                # Only the current chunk's bank rows carry gradient; carried
                # rows are detached (fixed bank: slots from old_counts; growing
                # bank: the appended tail).
                _grad_rows_from=(
                    old_counts
                    if capacity
                    else torch.full_like(old_counts, int(bank["write"].shape[1]) - chunk_steps)
                ),
            )
            next_bank = {name: value.detach() for name, value in bank.items()}
        else:
            if layer_state.read_bank:
                raise ValueError("only seq geometry may carry an online query bank")
            read, final_long = self.read(
                y,
                budget,
                expression,
                write,
                novelty,
                plasticity,
                energy,
                saturation,
                field_shape=None,
                temporal_credit="online",
                initial_long_state=layer_state.long_recurrent,
                long_eligibility_state=layer_state.long_eligibility,
                online_long_frame=long_frame,
                return_long_state=True,
            )
            next_bank = {}
        fused_state = y + self.read_gain * read
        capacity_recurrent = layer_state.capacity_recurrent
        capacity_eligibility = layer_state.capacity_eligibility
        if self.capacity_module is not None:
            cap, capacity_recurrent, capacity_eligibility = self.capacity_module.forward_online(
                inputs, layer_state.capacity_recurrent, layer_state.capacity_eligibility
            )
            fused_state = fused_state + cap
        dabsn_output = self.state_to_hidden(fused_state)
        output = self._finish_block(inputs, dabsn_output)
        next_layer = OnlineLayerState(
            capacity_contract=layer_state.capacity_contract,
            core_recurrent=tuple(value.detach() for value in final_core),
            core_eligibility=layer_state.core_eligibility,
            long_recurrent=tuple(value.detach() for value in final_long),
            long_eligibility=layer_state.long_eligibility,
            read_bank=next_bank,
            capacity_recurrent=capacity_recurrent,
            capacity_eligibility=capacity_eligibility,
        )
        return output, next_layer, (core_frame, long_frame)

    def capacity_routing_health(self, inputs: Tensor) -> dict[str, object] | None:
        if self.capacity_module is None:
            return None
        if self.capacity_behind:
            raise ValueError("call capacity_module.routing_health on the completed Block output")
        return self.capacity_module.routing_health(inputs)

    def forward_online(self, inputs: Tensor, layer_state):
        return self.forward_world_online(inputs, layer_state)

    def validate_online(self) -> None:
        validate_training_architecture(
            "online", self.capacity_config, mlp_ratio=self.mlp_ratio, moe=None,
        )

    def forward_sequence_online(self, inputs: Tensor, temporal_state, *, with_terms=False):
        return self(inputs, temporal_state=temporal_state, with_terms=with_terms)

    def forward(self, inputs: Tensor, *, _online_state=None, temporal_state=None, with_terms=False):
        if temporal_state is not None:
            if _online_state is not None:
                raise ValueError("pass only one online state")
            return self._online_chunk(inputs, temporal_state, with_terms=with_terms)
        if _online_state is not None:
            return self.forward_online(inputs, _online_state)
        hidden = self.forward_mlp(self.forward_world(inputs))
        return ComponentOutput(hidden) if with_terms else hidden

    def _online_chunk(self, inputs, temporal_state, *, with_terms):
        from .temporal_credit import OnlineTemporalState

        if not isinstance(temporal_state, OnlineTemporalState):
            raise TypeError("forward_online requires OnlineTemporalState")
        if temporal_state.active_frames:
            raise RuntimeError("previous online chunk still has pending replay")
        if inputs.dim() != 3:
            raise ValueError("online backbone chunks currently require [B,T,H] inputs")
        if len(temporal_state.layers) != 1:
            raise ValueError("online temporal state must contain one DABSN layer")
        hidden, next_layer, frames = self.forward_online(inputs, temporal_state.layers[0])
        pending = OnlineTemporalState(
            layers=(next_layer,),
            stream_policy=temporal_state.stream_policy,
            stream_ids=temporal_state.stream_ids,
            pending_reset_mask=torch.zeros_like(temporal_state.pending_reset_mask),
            chunk_position=temporal_state.chunk_position + 1,
            accumulation_position=temporal_state.accumulation_position,
            temporal_chunk_size=temporal_state.temporal_chunk_size,
            eligibility_batch_mode=temporal_state.eligibility_batch_mode,
            eligibility_lane_group_size=temporal_state.eligibility_lane_group_size,
            active_frames=tuple(frames),
            schema_version=temporal_state.schema_version,
        )
        return (ComponentOutput(hidden) if with_terms else hidden), pending


class DABSNBackbone(nn.Module):
    """One DABSN layer and its optional downstream transformation."""

    def __init__(
        self,
        input_dim: int,
        layer: DABSNLayerSpec,
        grad_checkpoint: bool = False,
        *,
        residual: bool = False,
        mlp_ratio: float | None = None,
        moe: Mapping[str, object] | None = None,
        temporal_credit: TemporalCreditMode = "bptt",
    ) -> None:
        super().__init__()
        validate_training_architecture(temporal_credit, layer.capacity, mlp_ratio=mlp_ratio, moe=moe)
        self.temporal_credit = temporal_credit
        self.input_dim = input_dim
        self.output_dim = layer.hidden_dim
        self.layer_spec = layer
        self.mlp_ratio = mlp_ratio
        self.grad_checkpoint = grad_checkpoint
        self.layer = DABSNBlock(
            input_dim, layer.hidden_dim, layer.resolved_state_dim, layer.read_geometry,
            residual=residual, mlp_ratio=mlp_ratio, capacity=layer.capacity,
        )
        self.moe = None
        self.moe_config = None
        self.loss_declarations = ()
        self.report_declarations = ()
        if moe is not None:
            from .providers import SparseMoEProvider

            self.moe_config = {"hidden_dim": layer.hidden_dim, **moe}
            if self.moe_config["hidden_dim"] != layer.hidden_dim:
                raise ValueError("MoE hidden_dim must match the DABSN output width")
            provider = SparseMoEProvider()
            provider.validate_config(self.moe_config)
            self.moe = provider.build(self.moe_config, BuildContext())
            self.loss_declarations = provider.loss_terms
            self.report_declarations = provider.reports

    def _forward(self, inputs: Tensor, *, with_terms: bool):
        field_rank = inputs.dim() in (4, 5)
        if inputs.dim() == 5:
            batch, height, width, steps, dim = inputs.shape
            hidden = inputs.reshape(batch, height * width, steps, dim)
        elif inputs.dim() == 4:
            batch, height, width, dim = inputs.shape
            hidden = inputs.reshape(batch, height * width, dim)
        else:
            hidden = inputs
        # Checkpoint recompute cannot be captured into a CUDA graph: it re-runs
        # forward during backward against capture-pool addresses that no longer
        # hold those activations at replay, which surfaces as an illegal memory
        # access at the next sync. `runtime.graph` already pins it off across the
        # whole warmup+capture window; this is the guard for a capture taken
        # without that helper, so the step degrades to plain (correct, heavier)
        # activations instead of corrupting the recorded graph.
        # The terms entry point historically runs without activation checkpointing.
        recompute = (
            not with_terms
            and self.grad_checkpoint
            and self.training
            and not _stream_is_capturing()
        )
        hidden = checkpoint(self.layer, hidden, use_reentrant=False) if recompute else self.layer(hidden)
        result = self._downstream(hidden, with_terms=with_terms)
        value = result.value if isinstance(result, ComponentOutput) else result
        if field_rank and value.dim() > 2:
            value = value.reshape(batch, height, width, -1)
        if isinstance(result, ComponentOutput):
            return ComponentOutput(value, result.loss_terms, result.reports, result.next_state)
        return value

    def _downstream(self, hidden: Tensor, *, with_terms: bool):
        if self.moe is None:
            return ComponentOutput(hidden) if with_terms else hidden
        return self.moe(hidden, with_terms=True) if with_terms else self.moe(hidden)

    def forward(self, inputs: Tensor) -> Tensor:
        return self._forward(inputs, with_terms=False)

    def forward_online(self, inputs: Tensor, temporal_state, *, with_terms: bool = False):
        """Run one bounded chunk with explicit per-layer online state."""

        self.validate_online()
        return self.layer(inputs, temporal_state=temporal_state, with_terms=with_terms)

    def validate_online(self) -> None:
        validate_training_architecture(
            "online", self.layer_spec.capacity, mlp_ratio=self.mlp_ratio, moe=self.moe_config,
        )

    def forward_with_terms(self, inputs: Tensor) -> ComponentOutput:
        return self._forward(inputs, with_terms=True)

    def post_optimizer_step(self, *, step_applied: bool) -> None:
        if step_applied and self.moe is not None:
            self.moe.post_optimizer_step()

    def read_traces(self) -> list[dict[str, object]]:
        return [self.layer.last_trace]

    def signal_traces(self) -> list[dict[str, Tensor]]:
        return [self.layer.last_signals]

    def set_hybrid_gate_override(self, value: float | None) -> None:
        if self.layer.read_geometry == "hybrid":
            self.layer.read.hybrid_gate_override = value


class DABSNModel(nn.Module):
    """DABSN backbone plus a registered per-position output head."""

    is_dabsn = True
    _dabsn_config: DABSNConfig

    @property
    def temporal_credit(self) -> TemporalCreditMode:
        return self._temporal_credit

    def __init__(
        self,
        input_dim: int,
        out_dim: int,
        layer: DABSNLayerSpec | None = None,
        output_adapter: str = "field",
        grad_checkpoint: bool = False,
        residual: bool = False,
        mlp_ratio: float | None = None,
        moe: Mapping[str, object] | None = None,
        *,
        hidden_dim: int | None = None,
        state_dim: int | None = None,
        read_geometry: str = "field",
        capacity: CapacityOption = None,
        temporal_credit: TemporalCreditMode = "bptt",
    ) -> None:
        super().__init__()
        if layer is not None and not isinstance(layer, DABSNLayerSpec):
            raise TypeError(
                "layer must be one DABSNLayerSpec; a DABSN model owns exactly one layer "
                f"(got {type(layer).__name__})"
            )
        if layer is None:
            layer = DABSNLayerSpec(input_dim if hidden_dim is None else hidden_dim,
                                   state_dim, read_geometry, capacity)
        elif hidden_dim is not None or state_dim is not None or read_geometry != "field" or capacity is not None:
            raise ValueError("pass either a layer spec or individual layer settings")
        self._temporal_credit = temporal_credit
        validate_training_architecture(
            temporal_credit, layer.capacity, mlp_ratio=mlp_ratio, moe=moe,
        )
        self.input_dim = input_dim
        self.out_dim = out_dim
        self.output_adapter_kind = output_adapter
        self.backbone = DABSNBackbone(
            input_dim,
            layer,
            grad_checkpoint,
            residual=residual,
            mlp_ratio=mlp_ratio,
            moe=moe,
            temporal_credit=temporal_credit,
        )
        self.output_adapter = build_output_head(
            output_adapter,
            self.backbone.output_dim,
            out_dim,
        )

    def forward_hidden(self, inputs: Tensor) -> Tensor:
        return self.backbone(inputs)

    def forward_hidden_online(self, inputs: Tensor, temporal_state, *, with_terms: bool = False):
        return self.backbone.forward_online(inputs, temporal_state, with_terms=with_terms)

    def project_sequence(self, hidden: Tensor) -> Tensor:
        return self.output_adapter(hidden)

    def project_positions(self, hidden: Tensor, positions: Tensor) -> Tensor:
        if hidden.dim() != 3:
            raise ValueError("project_positions expects hidden states shaped [B, T, H]")
        if positions.dim() == 1:
            selected = hidden[:, positions, :]
        elif positions.dim() == 2:
            selected = torch.gather(
                hidden,
                1,
                positions.unsqueeze(-1).expand(-1, -1, hidden.shape[-1]),
            )
        else:
            raise ValueError("positions must be [K] or [B, K]")
        return self.output_adapter(selected)

    def forward_sequence(self, inputs: Tensor) -> Tensor:
        return self.project_sequence(self.forward_hidden(inputs))

    def forward_sequence_online(self, inputs: Tensor, temporal_state, *, with_terms: bool = False):
        hidden, pending = self.forward_hidden_online(inputs, temporal_state, with_terms=with_terms)
        if isinstance(hidden, ComponentOutput):
            return ComponentOutput(self.project_sequence(hidden.value), hidden.loss_terms,
                                   hidden.reports, hidden.next_state), pending
        return self.project_sequence(hidden), pending

    def forward_with_terms(self, inputs: Tensor) -> ComponentOutput:
        result = self.backbone.forward_with_terms(inputs)
        return ComponentOutput(
            self.project_sequence(cast(Tensor, result.value)),
            result.loss_terms,
            result.reports,
            result.next_state,
        )

    def post_optimizer_step(self, *, step_applied: bool) -> None:
        self.backbone.post_optimizer_step(step_applied=step_applied)

    def forward(self, inputs: Tensor) -> Tensor:
        output = self.forward_sequence(inputs)
        return output if output.dim() < 3 else output[:, -1, :]

    def read_traces(self) -> list[dict[str, object]]:
        return self.backbone.read_traces()

    def signal_traces(self) -> list[dict[str, Tensor]]:
        return self.backbone.signal_traces()

    @property
    def last_signals(self) -> dict[str, Tensor]:
        traces = self.signal_traces()
        return traces[-1] if traces else {}

    def set_hybrid_gate_override(self, value: float | None) -> None:
        self.backbone.set_hybrid_gate_override(value)

    def num_params(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class DABSNTaskModel(nn.Module):
    """Input adapter plus canonical DABSN model."""

    is_dabsn = True
    _dabsn_config: DABSNConfig

    @property
    def temporal_credit(self) -> TemporalCreditMode:
        return self._temporal_credit

    def __init__(
        self,
        raw_input_dim: int,
        model_input_dim: int,
        out_dim: int,
        layer: DABSNLayerSpec | None = None,
        input_adapter: str = "identity",
        output_adapter: str = "field",
        grad_checkpoint: bool = False,
        residual: bool = False,
        mlp_ratio: float | None = None,
        moe: Mapping[str, object] | None = None,
        *,
        hidden_dim: int | None = None,
        state_dim: int | None = None,
        read_geometry: str = "field",
        capacity: CapacityOption = None,
        temporal_credit: TemporalCreditMode = "bptt",
    ) -> None:
        super().__init__()
        self._temporal_credit = temporal_credit
        self.raw_input_dim = int(raw_input_dim)
        self.model_input_dim = int(model_input_dim)
        self.out_dim = int(out_dim)
        self.input_adapter_kind = input_adapter
        self.output_adapter_kind = output_adapter
        self.input_adapter = build_input_adapter(
            input_adapter,
            self.raw_input_dim,
            self.model_input_dim,
        )
        self.body = DABSNModel(
            input_dim=int(getattr(self.input_adapter, "output_dim", self.model_input_dim)),
            out_dim=self.out_dim,
            layer=layer,
            hidden_dim=hidden_dim,
            state_dim=state_dim,
            read_geometry=read_geometry,
            capacity=capacity,
            output_adapter=output_adapter,
            grad_checkpoint=grad_checkpoint,
            residual=residual,
            mlp_ratio=mlp_ratio,
            moe=moe,
            temporal_credit=temporal_credit,
        )

    @property
    def backbone(self) -> DABSNBackbone:
        return self.body.backbone

    def forward_hidden(self, inputs: Tensor) -> Tensor:
        return self.body.forward_hidden(self.input_adapter(inputs))

    def forward_hidden_online(self, inputs: Tensor, temporal_state, *, with_terms: bool = False):
        return self.body.forward_hidden_online(self.input_adapter(inputs), temporal_state, with_terms=with_terms)

    def project_sequence(self, hidden: Tensor) -> Tensor:
        return self.body.project_sequence(hidden)

    def project_positions(self, hidden: Tensor, positions: Tensor) -> Tensor:
        return self.body.project_positions(hidden, positions)

    def forward_sequence(self, inputs: Tensor) -> Tensor:
        return self.project_sequence(self.forward_hidden(inputs))

    def forward_sequence_online(self, inputs: Tensor, temporal_state, *, with_terms: bool = False):
        hidden, pending = self.forward_hidden_online(inputs, temporal_state, with_terms=with_terms)
        if isinstance(hidden, ComponentOutput):
            return ComponentOutput(self.project_sequence(hidden.value), hidden.loss_terms,
                                   hidden.reports, hidden.next_state), pending
        return self.project_sequence(hidden), pending

    def forward_with_terms(self, inputs: Tensor) -> ComponentOutput:
        result = self.body.forward_with_terms(self.input_adapter(inputs))
        return result

    def post_optimizer_step(self, *, step_applied: bool) -> None:
        self.body.post_optimizer_step(step_applied=step_applied)

    def forward(self, inputs: Tensor) -> Tensor:
        output = self.forward_sequence(inputs)
        return output if output.dim() < 3 else output[:, -1, :]

    def read_traces(self) -> list[dict[str, object]]:
        return self.body.read_traces()

    def signal_traces(self) -> list[dict[str, Tensor]]:
        return self.body.signal_traces()

    @property
    def last_signals(self) -> dict[str, Tensor]:
        return self.body.last_signals

    def set_hybrid_gate_override(self, value: float | None) -> None:
        self.body.set_hybrid_gate_override(value)

    def num_params(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class DABSNSequenceLM(nn.Module):
    """Token embedding/readout wrapper around the canonical backbone."""

    is_dabsn_sequence_lm = True
    backbone: DABSNBackbone

    def save_pretrained(self, directory: str | os.PathLike) -> None:
        """Export a local config and self-describing weights without replacing files."""
        from .checkpoint import _save_pretrained

        _save_pretrained(self, directory)

    @classmethod
    def from_pretrained(cls, path: str | os.PathLike, *, map_location=None,
                        trusted_providers=()) -> DABSNSequenceLM:
        """Load a local directory or an existing DABSN SafeTensors file."""
        from .checkpoint import _load_pretrained

        return _load_pretrained(path, map_location=map_location, trusted_providers=trusted_providers)

    def __init__(
        self,
        vocab: int,
        hidden_dim: int,
        *,
        read_geometry: str = "seq",
        embedding_dim: int | None = None,
        tensor_parallel_axis: str | None = None,
        state_dim: int | None = None,
        tie_embeddings: bool = False,
        grad_checkpoint: bool = False,
        residual: bool = False,
        mlp_ratio: float | None = None,
        moe: Mapping[str, object] | None = None,
        temporal_credit: TemporalCreditMode = "bptt",
        capacity: CapacityOption = None,
        engram: EngramOption = None,
    ) -> None:
        super().__init__()
        self.block_name = "dabsn"
        self.vocab = int(vocab)
        self.hidden_dim = int(hidden_dim)
        self.state_dim = None if state_dim is None else int(state_dim)
        self.tie_embeddings = bool(tie_embeddings)
        self.residual = bool(residual)
        self.mlp_ratio = None if mlp_ratio is None else float(mlp_ratio)
        self._temporal_credit: TemporalCreditMode = temporal_credit
        self.layer_spec = DABSNLayerSpec(hidden_dim, state_dim, read_geometry, capacity, tensor_parallel_axis)
        engram_config = coerce_engram_config(engram)
        if self.layer_spec.capacity is not None and engram_config is not None:
            raise ValueError("choose either Capacity or Engram for the sequence LM")
        validate_training_architecture(
            temporal_credit, self.layer_spec.capacity, mlp_ratio=mlp_ratio, moe=moe,
        )
        self.embedding_dim = hidden_dim if embedding_dim is None else embedding_dim
        self.embed = nn.Embedding(self.vocab, self.embedding_dim)
        self.backbone = DABSNBackbone(
            self.embedding_dim, self.layer_spec, grad_checkpoint,
            residual=residual, mlp_ratio=mlp_ratio, moe=moe, temporal_credit=temporal_credit,
        )
        self.readout = nn.Linear(self.backbone.output_dim, self.vocab)
        if self.tie_embeddings and self.backbone.output_dim == self.embedding_dim:
            self.readout.weight = self.embed.weight
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.readout.bias)
        self.engram = (None if engram_config is None else
                       DABSNEngram(self.vocab, self.backbone.output_dim, engram_config))

    @property
    def temporal_credit(self) -> TemporalCreditMode:
        return self._temporal_credit

    def forward_with_terms(self, ids: Tensor):
        result = self._forward_hidden_with_terms(ids)
        return type(result)(
            self.readout(result.value),
            result.loss_terms,
            result.reports,
            result.next_state,
        )

    def _forward_hidden_with_terms(self, ids: Tensor) -> ComponentOutput:
        result = self.backbone.forward_with_terms(self.embed(ids))
        if self.engram is None:
            return result
        return replace(result, value=self.engram(cast(Tensor, result.value), ids))

    def post_optimizer_step(self, *, step_applied: bool) -> None:
        self.backbone.post_optimizer_step(step_applied=step_applied)

    def forward_hidden(self, ids: Tensor) -> Tensor:
        hidden = self.backbone(self.embed(ids))
        return hidden if self.engram is None else self.engram(hidden, ids)

    def _advance_engram(self, hidden: Tensor, ids: Tensor, suffix: Tensor | None):
        if self.engram is None:
            return hidden, None
        if suffix is None:
            suffix = self.engram.initial_suffix(ids.shape[0], device=ids.device)
        hidden = self.engram(hidden, ids, suffix)
        return hidden, self.engram.advance_suffix(ids, suffix)

    def forward_hidden_online(self, ids: Tensor, temporal_state, *, with_terms: bool = False):
        hidden, pending = self.backbone.forward_online(self.embed(ids), temporal_state, with_terms=with_terms)
        if self.engram is None:
            return hidden, pending
        value = cast(Tensor, hidden.value) if isinstance(hidden, ComponentOutput) else hidden
        value, suffix = self._advance_engram(value, ids, temporal_state.engram_suffix)
        if isinstance(hidden, ComponentOutput):
            value = replace(hidden, value=value)
        return value, replace(pending, engram_suffix=suffix)

    def project_sequence(self, hidden: Tensor) -> Tensor:
        return self.readout(hidden)

    def project_positions(self, hidden: Tensor, positions: Tensor) -> Tensor:
        if hidden.dim() != 3:
            raise ValueError("project_positions expects hidden states shaped [B, T, H]")
        if positions.dim() == 1:
            selected = hidden[:, positions, :]
        elif positions.dim() == 2:
            selected = torch.gather(
                hidden,
                1,
                positions.unsqueeze(-1).expand(-1, -1, hidden.shape[-1]),
            )
        else:
            raise ValueError("positions must be [K] or [B, K]")
        return self.readout(selected)

    def forward_sequence(self, ids: Tensor) -> Tensor:
        return self.project_sequence(self.forward_hidden(ids))

    def forward_sequence_online(self, ids: Tensor, temporal_state, *, with_terms: bool = False):
        hidden, pending = self.forward_hidden_online(
            ids, temporal_state, with_terms=with_terms
        )
        if isinstance(hidden, ComponentOutput):
            return ComponentOutput(
                self.project_sequence(cast(Tensor, hidden.value)),
                hidden.loss_terms,
                hidden.reports,
                hidden.next_state,
            ), pending
        return self.project_sequence(hidden), pending

    def forward(self, ids: Tensor) -> Tensor:
        return self.readout(self.forward_hidden(ids)[:, -1, :])

    def read_traces(self) -> list[dict[str, object]]:
        return self.backbone.read_traces()

    def signal_traces(self) -> list[dict[str, Tensor]]:
        return self.backbone.signal_traces()

    def set_hybrid_gate_override(self, value: float | None) -> None:
        self.backbone.set_hybrid_gate_override(value)

    def num_params(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def build_dabsn(
    input_dim: int,
    out_dim: int,
    hidden_dim: int,
    read_geometry: str = "field",
    state_dim: int | None = None,
    output_adapter: str = "field",
    grad_checkpoint: bool = False,
    residual: bool = False,
    mlp_ratio: float | None = None,
    moe: Mapping[str, object] | None = None,
    capacity: CapacityOption = None,
    temporal_credit: TemporalCreditMode = "bptt",
    tensor_parallel_axis: str | None = None,
) -> DABSNModel:
    config = DABSNConfig(
        input_dim=input_dim,
        out_dim=out_dim,
        hidden_dim=hidden_dim,
        geometry=read_geometry,
        state_dim=state_dim,
        output_adapter=output_adapter,
        residual=residual,
        mlp_ratio=mlp_ratio,
        moe=moe,
        capacity=capacity,
        temporal_credit=temporal_credit,
        tensor_parallel_axis=tensor_parallel_axis,
    )
    model = build_dabsn_from_config(config, grad_checkpoint=grad_checkpoint)
    if not isinstance(model, DABSNModel):
        raise RuntimeError("identity-input DABSN construction returned a task model")
    return model


def build_dabsn_from_config(
    config: DABSNConfig | Mapping[str, object],
    *,
    grad_checkpoint: bool = False,
) -> DABSNModel | DABSNTaskModel:
    if not isinstance(config, DABSNConfig):
        config = DABSNConfig(**cast(Any, dict(config)))
    layer = config.layer_spec()
    if config.input_adapter not in {"identity", "tensor"}:
        model: DABSNModel | DABSNTaskModel = DABSNTaskModel(
            raw_input_dim=config.input_dim,
            model_input_dim=config.hidden_dim if config.adapter_dim is None else config.adapter_dim,
            out_dim=config.out_dim,
            layer=layer,
            input_adapter=config.input_adapter,
            output_adapter=config.output_adapter,
            grad_checkpoint=grad_checkpoint,
            residual=config.residual,
            mlp_ratio=config.mlp_ratio,
            moe=config.moe,
            temporal_credit=config.temporal_credit,
        )
    else:
        model = DABSNModel(
            input_dim=config.input_dim,
            out_dim=config.out_dim,
            layer=layer,
            output_adapter=config.output_adapter,
            grad_checkpoint=grad_checkpoint,
            residual=config.residual,
            mlp_ratio=config.mlp_ratio,
            moe=config.moe,
            temporal_credit=config.temporal_credit,
        )
    model._dabsn_config = config
    return model


def dabsn_adamw_param_groups(
    model: nn.Module,
    weight_decay: float,
) -> list[dict[str, object]]:
    embedded = {id(module.weight) for module in model.modules() if isinstance(module, nn.Embedding)}
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim < 2 or name.endswith(".bias") or id(parameter) in embedded:
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    groups: list[dict[str, object]] = [{"params": decay, "weight_decay": float(weight_decay)}]
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups
