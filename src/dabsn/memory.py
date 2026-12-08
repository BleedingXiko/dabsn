"""Carried DABSN memory: ingest a corpus once, save it, reload it, query it.

A DABSN block's read scores every query position against a *bank* of past
writes. :func:`ingest` runs a model over context in time-chunks and keeps that
bank instead of discarding it, so the result is a standalone object that can be
written to disk and reloaded into a fresh process.

The entry point that makes this exact is :meth:`DABSNRead.forward_query_bank`,
which takes an externally supplied bank plus a ``query_start`` causal offset.
Chunked ingest against a growing bank reproduces one dense pass to float32
rounding -- see ``tests/test_memory_carry.py``.

Three states carry, plus optional Capacity recurrent features, for exactness:

``bank``
    Per layer, the five write-tape fields the read actually scores against:
    ``write``, ``novelty``, ``plasticity``, ``energy``, ``saturation``. Grows
    with ingested tokens.
``core``
    The core's ``(budget, energy, saturation)`` triple -- the homeostatic state.
    It persists like everything else; energy and saturation are part of the
    retrieval address via the cocktail term, so dropping them would score
    carried writes against a state they were never written under.
``long``
    The long-scan ``(long, expected, retention)`` EMA.
``capacity``
    When enabled, Capacity's recurrent feature tensor. This is execution state;
    Capacity's learned parameters belong to the model checkpoint.

Nothing here touches :meth:`DABSNBlock.forward`, which stays the hot path for
``checkpoint()``, the dispatch hooks, and CUDA-graph capture.

Usage::

    memory = ingest(model, context_ids)
    save(memory, "corpus.dmem")

    memory = load("corpus.dmem", model=model)
    logits, memory = forward_with_memory(model, query_ids, memory)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence, cast

import torch
import torch.nn as nn
from torch import Tensor

from .model import DABSNBlock, DABSNSequenceLM
from .prepared_memory import (
    FORMAT as PREPARED_FORMAT,
    CAPACITY_FORMAT as PREPARED_CAPACITY_FORMAT,
    PreparedAdmittedBank,
    PreparedBankPage,
    PreparedDABSNMemory,
    PreparedLayerMemory,
    append_prepared_bank,
    load_prepared_payload,
    prepare_admitted_bank,
    prepared_memory_bytes,
    read_parameter_identity,
    save_prepared,
)

__all__ = [
    "DABSNMemory",
    "LayerMemory",
    "PreparedAdmittedBank",
    "PreparedBankPage",
    "PreparedDABSNMemory",
    "PreparedLayerMemory",
    "ingest",
    "forward_with_memory",
    "prepare_for_inference",
    "prepared_memory_bytes",
    "save",
    "load",
    "save_prepared",
    "load_prepared",
    "embed_in_checkpoint",
    "extract_from_checkpoint",
    "GraphedDecoder",
    "make_graphed_decoder",
    "BatchedGraphedDecoder",
    "make_batched_graphed_decoder",
]

FORMAT = "dabsn_memory_v1"
CAPACITY_FORMAT = "dabsn_memory_v2"

#: What the bank actually has to hold.
#:
#: ``forward_query_bank`` takes eight bank tapes and uses four of them *only*
#: through ``.mean(dim=-1)``:
#:
#: * ``admission()`` (``read.py:58``) reduces novelty/plasticity/energy/saturation
#: * ``key_bias`` (``read.py:609``) reduces plasticity and novelty
#: * ``bank_cocktail`` (``read.py:631``) reduces all four
#:
#: So they cost one scalar per position, not one vector. Only ``write`` is ever
#: gathered at full width (for ``bank_writes`` and the induction head's
#: ``next_writes``). Storing those four as full ``[B, T, H]`` tapes -- which the
#: first version of this module did -- costs 5x more than the read can use, and
#: turns a sub-quadratic bank into something heavier than a KV cache.
#:
#: ``bank_y``/``bank_b``/``bank_ay`` are deleted on entry to the read and are
#: never stored at all.
VECTOR_FIELDS = ("write",)
MEAN_FIELDS = ("novelty", "plasticity", "energy", "saturation")
BANK_FIELDS = VECTOR_FIELDS + tuple(f"{name}_mean" for name in MEAN_FIELDS)

_CORE_FIELDS = ("budget", "energy", "saturation")
_LONG_FIELDS = ("long", "expected", "retention")


@dataclass
class LayerMemory:
    """One block's carried state."""

    bank: dict[str, Tensor]
    core: tuple[Tensor, Tensor, Tensor]
    long: tuple[Tensor, Tensor, Tensor]
    capacity: Tensor | None = None
    # Spare-capacity bank buffers this layer's bank views into (incremental
    # extension, e.g. token-by-token decode). Runtime only: never serialized.
    _growth: "_BankGrowth | None" = field(default=None, repr=False, compare=False)

    @property
    def entries(self) -> int:
        return int(self.bank["write"].shape[1]) if self.bank else 0

    def to(self, *, device=None, dtype=None) -> "LayerMemory":
        def cast(t: Tensor) -> Tensor:
            return t.to(device=device, dtype=dtype)

        return LayerMemory(
            bank={k: cast(v) for k, v in self.bank.items()},
            core=(cast(self.core[0]), cast(self.core[1]), cast(self.core[2])),
            long=(cast(self.long[0]), cast(self.long[1]), cast(self.long[2])),
            capacity=None if self.capacity is None else self.capacity.to(
                device=device, dtype=None if dtype is None else torch.promote_types(dtype, torch.float32)
            ),
        )

    def nbytes(self) -> int:
        tensors = list(self.bank.values()) + list(self.core) + list(self.long)
        if self.capacity is not None:
            tensors.append(self.capacity)
        return sum(t.numel() * t.element_size() for t in tensors)


@dataclass
class DABSNMemory:
    """Carried memory for a whole model: one :class:`LayerMemory` per block."""

    layers: list[LayerMemory] = field(default_factory=list)
    position: int = 0
    batch_size: int = 0
    fingerprint: dict[str, object] = field(default_factory=dict)
    engram_suffix: Tensor | None = None

    @property
    def entries(self) -> int:
        """Bank entries in layer 0, i.e. tokens ingested."""
        return self.layers[0].entries if self.layers else 0

    def nbytes(self) -> int:
        suffix = self.engram_suffix
        return sum(layer.nbytes() for layer in self.layers) + (
            0 if suffix is None else suffix.numel() * suffix.element_size()
        )

    def to(self, device=None, dtype=None) -> "DABSNMemory":
        return DABSNMemory(
            layers=[layer.to(device=device, dtype=dtype) for layer in self.layers],
            position=self.position,
            batch_size=self.batch_size,
            fingerprint=dict(self.fingerprint),
            engram_suffix=None if self.engram_suffix is None else self.engram_suffix.to(device=device),
        )

    def __repr__(self) -> str:  # pragma: no cover - display only
        mb = self.nbytes() / 1024 / 1024
        return (
            f"DABSNMemory(tokens={self.position}, batch={self.batch_size}, "
            f"layers={len(self.layers)}, {mb:.1f} MiB)"
        )


def fingerprint_of(model: DABSNSequenceLM) -> dict[str, object]:
    """Architecture identity a memory file must match to be reloadable."""
    return {
        "vocab": int(model.vocab),
        "hidden_dim": int(model.hidden_dim),
        "embedding_dim": model.embedding_dim,
        "layer": model.layer_spec.to_metadata(),
        "tie_embeddings": bool(model.tie_embeddings),
        "residual": bool(model.residual),
        "mlp_ratio": model.mlp_ratio,
        "moe": model.backbone.moe_config,
        **({"engram": model.engram.config.to_metadata()} if model.engram is not None else {}),
    }


def _check_fingerprint(memory: DABSNMemory | PreparedDABSNMemory, model: DABSNSequenceLM) -> None:
    expected = fingerprint_of(model)
    if len(memory.layers) != 1:
        raise ValueError("memory must contain the state of one DABSN layer")
    capacity = model.backbone.layer.capacity_module
    features = memory.layers[0].capacity
    if capacity is None and features is not None:
        raise ValueError("Capacity memory exists but the model has Capacity disabled")
    if capacity is not None and (
        not isinstance(features, Tensor) or not features.is_floating_point()
        or features.shape != capacity.feature_shape(memory.batch_size)
    ):
        raise ValueError("Capacity memory features do not match the model")
    if model.engram is not None:
        model.engram.validate_suffix(memory.engram_suffix, memory.batch_size)
    elif memory.engram_suffix is not None:
        raise ValueError("memory contains an Engram suffix for a model without Engram")
    if not memory.fingerprint:
        return
    observed = dict(memory.fingerprint)
    observed_layer = observed.get("layer")
    if isinstance(observed_layer, dict) and isinstance(observed_layer.get("capacity"), dict):
        layer_copy = dict(observed_layer)
        cap_copy = dict(observed_layer["capacity"])
        cap_copy.setdefault("capacity_ratio", None)
        cap_copy.setdefault("activation", "tanh")
        layer_copy["capacity"] = cap_copy
        observed["layer"] = layer_copy
    if observed != expected:
        mismatched = [
            f"{key}: memory={observed.get(key)!r} model={value!r}"
            for key, value in expected.items()
            if observed.get(key) != value
        ]
        raise ValueError("memory was built by a different architecture: " + "; ".join(mismatched))


def _check_prepared_memory(memory: PreparedDABSNMemory, model: DABSNSequenceLM) -> None:
    if memory.format not in (PREPARED_FORMAT, PREPARED_CAPACITY_FORMAT):
        raise ValueError(f"unsupported prepared memory format {memory.format!r}")
    _check_fingerprint(memory, model)
    identity = memory.layers[0].bank.identity.get("read_parameters")
    if identity != read_parameter_identity(model.backbone.layer.read):
        raise ValueError("prepared memory read parameters do not match the current model")


def _require_seq_geometry(model: DABSNSequenceLM) -> None:
    if model.layer_spec.read_geometry != "seq":
        raise NotImplementedError("incremental query-bank decoding requires seq read geometry")


def _chunks(total: int, size: int | None) -> Iterator[tuple[int, int]]:
    if size is None or size <= 0 or size >= total:
        yield 0, total
        return
    for start in range(0, total, size):
        yield start, min(total, start + size)


class _BankStore:
    """One block's bank for one ``_run`` call, allocated once at its final size.

    The final length (carried entries plus this call's tokens) is known before
    the first chunk, so every chunk is written in place and the read receives a
    prefix view: the same values ``torch.cat`` would build, without copying the
    whole bank on every chunk (O(N) per call instead of O(N^2)). The carried
    memory's own tensors are copied once, never mutated.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = int(capacity)
        self.buffers: dict[str, Tensor] | None = None
        self.filled = 0

    def append(self, layer: LayerMemory | None, chunk: dict[str, Tensor]) -> dict[str, Tensor]:
        steps = int(chunk["write"].shape[1])
        if self.buffers is None:
            carried = layer.bank if layer is not None and layer.bank else None
            self.filled = 0 if carried is None else int(carried["write"].shape[1])
            if self.filled + steps > self.capacity:
                raise RuntimeError("memory bank store sized too small")
            self.buffers = {}
            for key in BANK_FIELDS:
                value = chunk[key]
                buffer = value.new_empty((value.shape[0], self.capacity) + tuple(value.shape[2:]))
                if carried is not None:
                    buffer[:, : self.filled].copy_(carried[key])
                self.buffers[key] = buffer
        if self.filled + steps > self.capacity:
            raise RuntimeError("memory bank store sized too small")
        stop = self.filled + steps
        for key in BANK_FIELDS:
            self.buffers[key][:, self.filled:stop].copy_(chunk[key])
        self.filled = stop
        return {key: buffer[:, :stop] for key, buffer in self.buffers.items()}


class _BankGrowth:
    """Bank buffers with spare capacity, shared by the memories that view them.

    Extending a carried memory appends in place when that memory is the tip
    (``filled`` equals its entry count) and there is room: every existing view
    ends at or before ``filled``, so writing past it changes no visible value.
    Otherwise (no room, or a sibling already extended the same parent) the
    bank is copied into a new buffer with 25% headroom -- amortized O(1) copies
    per appended token instead of the O(N) ``torch.cat`` per call.
    """

    def __init__(self, buffers: dict[str, Tensor], filled: int) -> None:
        self.buffers = buffers
        self.filled = int(filled)
        self._decode_metadata: Tensor | None = None
        self._decode_stamp: tuple[int, ...] = ()
        self._decode_parameters: tuple[float, ...] = ()
        self._decode_entries = 0

    @property
    def capacity(self) -> int:
        return int(self.buffers["write"].shape[1])

    def append(self, chunk: dict[str, Tensor], steps: int, extend: bool) -> None:
        if self._decode_metadata is not None and self._decode_stamp != self._versions():
            self._decode_entries = 0
        for key in BANK_FIELDS:
            self.buffers[key][:, self.filled:self.filled + steps].copy_(chunk[key])
        if extend:
            self.filled += steps
        if self._decode_metadata is not None:
            self._decode_stamp = self._versions()

    def _versions(self) -> tuple[int, ...]:
        return tuple(self.buffers[key]._version for key in BANK_FIELDS)

    def cpu_decode_metadata(self, extension, parameters: tuple[float, ...]) -> Tensor | None:
        write = self.buffers["write"]
        # Inference tensors have no version counter to detect caller edits.
        if torch.is_inference(write):
            return None
        stamp = self._versions()
        if self._decode_metadata is None:
            self._decode_metadata = write.new_empty((*write.shape[:2], 7), dtype=torch.float32)
        if self._decode_stamp != stamp or self._decode_parameters != parameters:
            self._decode_entries = 0
        if self._decode_entries < self.filled:
            rows = slice(self._decode_entries, self.filled)
            tags = torch.stack(
                [self.buffers[f"{name}_mean"][:, rows].float()
                 for name in ("energy", "saturation", "novelty", "plasticity")],
                dim=-1,
            )
            extension.prepare_bank_decode_metadata_cpu(
                write[:, rows], tags, self._decode_metadata[:, rows], parameters,
            )
            self._decode_entries = self.filled
            self._decode_stamp = stamp
            self._decode_parameters = parameters
        return self._decode_metadata[:, :self.filled]


def _append_bank(
    layer: LayerMemory | None, chunk: dict[str, Tensor], extend: bool
) -> tuple[dict[str, Tensor], _BankGrowth | None]:
    """The bank a read sees after ``chunk``: carried entries then the chunk's.

    Same values as ``torch.cat``; storage policy only (see :class:`_BankGrowth`).
    A read-only query (``extend=False``) writes scratch slots past the tip and
    leaves ``filled`` alone, so no visible entry ever changes."""
    if layer is None or not layer.bank:
        return chunk, None
    if any(layer.bank[key].dtype != chunk[key].dtype for key in BANK_FIELDS):
        # Mixed precision: keep torch.cat's dtype promotion exactly.
        return {key: torch.cat([layer.bank[key], chunk[key]], dim=1) for key in BANK_FIELDS}, None
    n = layer.entries
    steps = int(chunk["write"].shape[1])
    growth = layer._growth
    if growth is not None and growth.filled == n and n + steps <= growth.capacity:
        growth.append(chunk, steps, extend)
        if extend:
            return {key: buf[:, :n + steps] for key, buf in growth.buffers.items()}, growth
        return {key: buf[:, :n + steps] for key, buf in growth.buffers.items()}, None
    if not extend:
        return {key: torch.cat([layer.bank[key], chunk[key]], dim=1) for key in BANK_FIELDS}, None
    need = n + steps
    capacity = need + max(64, need // 4)
    buffers = {}
    for key in BANK_FIELDS:
        old = layer.bank[key]
        buf = old.new_empty((old.shape[0], capacity) + tuple(old.shape[2:]))
        buf[:, :n].copy_(old)
        buf[:, n:need].copy_(chunk[key])
        buffers[key] = buf
    growth = _BankGrowth(buffers, need)
    return {key: buf[:, :need] for key, buf in buffers.items()}, growth


def _block_step(
    block: DABSNBlock,
    inputs: Tensor,
    core_state,
    long_state,
    capacity_state: Tensor | None,
    append,
    *,
    query_start: int | Tensor,
    bank_valid_mask: Tensor | None = None,
    static_width: bool = False,
    cpu_decode_growth=None,
):
    """One block over ``inputs`` from carried state: core, read against the bank
    ``append(chunk)`` returns (carried entries then this chunk's), Capacity,
    ``state_to_hidden``. Returns (hidden, bank, core, long, capacity)."""
    result, final_core = block.core.forward_from_state(
        inputs,
        initial_state=core_state,
        return_writes=True,
        return_cocktail=True,
        return_final_state=True,
    )
    trajectory, novelty, plasticity, expression, write, energy, saturation = result
    y, budget = trajectory.split(block.state_dim, dim=-1)

    chunk = {
        "write": write,
        "novelty_mean": novelty.mean(dim=-1),
        "plasticity_mean": plasticity.mean(dim=-1),
        "energy_mean": energy.mean(dim=-1),
        "saturation_mean": saturation.mean(dim=-1),
    }
    bank = append(chunk)

    # Hand the read back full-width tapes without owning full-width memory: a
    # stride-0 expand of the stored mean is a view; the read takes a broadcast
    # tape's mean as the stored value itself (``read._tag_mean``).
    hidden_dim = int(write.shape[-1])

    def widen(name: str) -> Tensor:
        return bank[f"{name}_mean"].unsqueeze(-1).expand(-1, -1, hidden_dim)

    retrieved, final_long = block.read.forward_query_bank(
        y,
        budget,
        expression,
        write,
        novelty,
        plasticity,
        energy,
        saturation,
        # Deleted on entry to forward_query_bank; never scored, never stored.
        bank_y=None,
        bank_b=None,
        bank_ay=None,
        bank_write=bank["write"],
        bank_novelty=widen("novelty"),
        bank_p=widen("plasticity"),
        bank_energy=widen("energy"),
        bank_saturation=widen("saturation"),
        query_start=query_start,
        bank_valid_mask=bank_valid_mask,
        initial_long_state=long_state,
        return_long_state=True,
        _static_bank_width=static_width,
        _cpu_decode_growth=None if cpu_decode_growth is None else cpu_decode_growth(),
        _cpu_decode_query_means=None if cpu_decode_growth is None else (
            chunk["energy_mean"], chunk["saturation_mean"],
            chunk["novelty_mean"], chunk["plasticity_mean"],
        ),
    )
    fused = y + block.read_gain * retrieved
    capacity = None
    if block.capacity_module is not None:
        contribution, capacity = block.capacity_module.forward_sequence(
            inputs, initial_features=capacity_state, return_state=True
        )
        fused = fused + contribution
    dabsn_output = block.state_to_hidden(fused)
    hidden = block._finish_block(inputs, dabsn_output)
    hidden = block.forward_mlp(hidden)
    return hidden, bank, final_core, final_long, capacity


def _ingest_block(
    block: DABSNBlock,
    inputs: Tensor,
    layer: LayerMemory | None,
    position: int,
    store: _BankStore | None = None,
    extend: bool = True,
) -> tuple[Tensor, LayerMemory]:
    """Run one block over ``inputs``, extending ``layer``'s bank.

    Mirrors :meth:`DABSNBlock.forward` -- core, read, ``state_to_hidden`` -- but
    from carried state and against the accumulated bank. ``block.forward`` is
    deliberately not reused: it owns no carry and must stay capture-clean.
    """
    batch = inputs.shape[0]
    core_state = (
        layer.core
        if layer is not None
        else block.core.initial_state(batch, device=inputs.device, dtype=inputs.dtype)
    )
    if block.capacity_module is not None:
        if layer is not None and layer.capacity is None:
            raise ValueError("carried memory is missing Capacity features")
    elif layer is not None and layer.capacity is not None:
        raise ValueError("carried memory contains Capacity features for a disabled layer")
    growth: list[_BankGrowth | None] = [None]

    def append(chunk: dict[str, Tensor]) -> dict[str, Tensor]:
        if store is not None:
            return store.append(layer, chunk)
        bank, growth[0] = _append_bank(layer, chunk, extend)
        return bank

    hidden, bank, final_core, final_long, capacity = _block_step(
        block,
        inputs,
        core_state,
        None if layer is None else layer.long,
        None if layer is None else layer.capacity,
        append,
        query_start=position,
        cpu_decode_growth=(lambda: growth[0]) if inputs.device.type == "cpu" else None,
    )
    return hidden, LayerMemory(bank=bank, core=final_core, long=final_long, capacity=capacity,
                               _growth=growth[0])


def _ingest_prepared_block(
    block: DABSNBlock,
    inputs: Tensor,
    layer: PreparedLayerMemory,
    position: int,
) -> tuple[Tensor, PreparedLayerMemory]:
    """Run one block while functionally extending its paged admitted bank."""
    result, final_core = block.core.forward_from_state(
        inputs,
        initial_state=layer.core,
        return_writes=True,
        return_cocktail=True,
        return_final_state=True,
    )
    trajectory, novelty, plasticity, expression, write, energy, saturation = result
    y, budget = trajectory.split(block.state_dim, dim=-1)
    bank = append_prepared_bank(
        layer.bank,
        block.read,
        write,
        novelty.mean(dim=-1),
        plasticity.mean(dim=-1),
        energy.mean(dim=-1),
        saturation.mean(dim=-1),
    )
    retrieved, final_long = block.read.forward_query_prepared(
        y,
        budget,
        expression,
        write,
        novelty,
        plasticity,
        energy,
        saturation,
        bank=bank,
        query_start=position,
        initial_long_state=layer.long,
        return_long_state=True,
    )
    fused = y + block.read_gain * retrieved
    capacity = None
    if block.capacity_module is not None:
        if layer.capacity is None:
            raise ValueError("prepared memory is missing Capacity features")
        contribution, capacity = block.capacity_module.forward_sequence(
            inputs, initial_features=layer.capacity, return_state=True
        )
        fused = fused + contribution
    elif layer.capacity is not None:
        raise ValueError("prepared memory contains Capacity features for a disabled layer")
    dabsn_output = block.state_to_hidden(fused)
    hidden = block._finish_block(inputs, dabsn_output)
    hidden = block.forward_mlp(hidden)
    return hidden, PreparedLayerMemory(bank=bank, core=final_core, long=final_long, capacity=capacity)


def _run_prepared(
    model: DABSNSequenceLM,
    ids: Tensor,
    memory: PreparedDABSNMemory,
    *,
    chunk_size: int | None,
    extend: bool,
) -> tuple[Tensor, PreparedDABSNMemory]:
    _require_seq_geometry(model)
    _check_prepared_memory(memory, model)
    backbone = model.backbone
    if ids.dim() != 2:
        raise ValueError(f"ids must be [B, T]; got {tuple(ids.shape)}")
    if memory.batch_size != int(ids.shape[0]):
        raise ValueError(
            f"memory holds batch {memory.batch_size} but ids are batch {int(ids.shape[0])}; "
            "a bank is per-lane and cannot be rebatched"
        )
    layer = memory.layers[0]
    position = memory.position
    suffix = memory.engram_suffix
    outputs: list[Tensor] = []
    with torch.no_grad():
        for start, stop in _chunks(int(ids.shape[1]), chunk_size):
            chunk = ids[:, start:stop]
            hidden = model.embed(chunk)
            hidden, layer = _ingest_prepared_block(backbone.layer, hidden, layer, position)
            hidden = backbone._downstream(hidden, with_terms=False)
            hidden, suffix = model._advance_engram(hidden, chunk, suffix)
            outputs.append(hidden)
            position += stop - start
    result = PreparedDABSNMemory(
        layers=(layer,),
        position=position,
        batch_size=memory.batch_size,
        fingerprint=dict(memory.fingerprint),
        source_format=memory.source_format,
        engram_suffix=suffix,
    )
    if not extend:
        result = memory
    return torch.cat(outputs, dim=1), result


def _run(
    model: DABSNSequenceLM,
    ids: Tensor,
    memory: DABSNMemory | PreparedDABSNMemory | None,
    *,
    chunk_size: int | None,
    extend: bool,
) -> tuple[Tensor, DABSNMemory | PreparedDABSNMemory]:
    if isinstance(memory, PreparedDABSNMemory):
        return _run_prepared(model, ids, memory, chunk_size=chunk_size, extend=extend)
    _require_seq_geometry(model)
    backbone = model.backbone
    if ids.dim() != 2:
        raise ValueError(f"ids must be [B, T]; got {tuple(ids.shape)}")

    if memory is None:
        memory = DABSNMemory(
            layers=[],
            position=0,
            batch_size=int(ids.shape[0]),
            fingerprint=fingerprint_of(model),
        )
        layer: LayerMemory | None = None
    else:
        _check_fingerprint(memory, model)
        if memory.batch_size != int(ids.shape[0]):
            raise ValueError(
                f"memory holds batch {memory.batch_size} but ids are batch "
                f"{int(ids.shape[0])}; a bank is per-lane and cannot be rebatched"
            )
        layer = memory.layers[0]

    position = memory.position
    suffix = memory.engram_suffix
    outputs: list[Tensor] = []
    chunks = list(_chunks(int(ids.shape[1]), chunk_size))
    store = None
    if len(chunks) > 1:
        store = _BankStore((0 if layer is None else layer.entries) + int(ids.shape[1]))
    with torch.no_grad():
        for start, stop in chunks:
            chunk = ids[:, start:stop]
            hidden = model.embed(chunk)
            hidden, layer = _ingest_block(backbone.layer, hidden, layer, position, store, extend)
            hidden = backbone._downstream(hidden, with_terms=False)
            hidden, suffix = model._advance_engram(hidden, chunk, suffix)
            outputs.append(hidden)
            position += stop - start

    result = DABSNMemory(
        layers=[] if layer is None else [layer],
        position=position,
        batch_size=int(ids.shape[0]),
        fingerprint=fingerprint_of(model),
        engram_suffix=suffix,
    )
    if not extend and memory is not None:
        # Caller wanted a read-only query: hand back the memory they came in
        # with, not one grown by the query tokens.
        result = memory
    return torch.cat(outputs, dim=1), result


def _autocast_only_parameters(model: nn.Module, step, restore) -> list:
    """Run one ``step`` recording how each floating parameter is consumed. A
    parameter consumed only by autocast's cast to the active 16-bit dtype is
    swapped (``.data``) for that cast, made once; the caller restores the
    originals after capture and keeps the casts alive (the graph reads them).
    Returns (parameter, original, cast) triples, also kept on
    ``step.__self__._precast_originals``. A parameter with any other recorded
    use, or none, is left alone."""
    from torch.utils._python_dispatch import TorchDispatchMode

    owner = getattr(step, "__self__", None)
    if not torch.is_autocast_enabled("cuda"):
        if owner is not None:
            owner._precast_originals = []
        return []
    target = torch.get_autocast_dtype("cuda")
    params = {p.data_ptr(): p for p in model.parameters()
              if p.is_floating_point() and p.dtype == torch.float32 and p.is_cuda}
    uses: dict[int, set] = {ptr: set() for ptr in params}

    class Recorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            cast = (func is torch.ops.aten._to_copy.default
                    and kwargs.get("dtype") == target)
            for value in list(args) + list(kwargs.values()):
                items = value if isinstance(value, (list, tuple)) else (value,)
                for item in items:
                    if isinstance(item, Tensor) and item.data_ptr() in uses:
                        uses[item.data_ptr()].add("cast" if cast else str(func))
            return func(*args, **kwargs)

    with Recorder():
        step()
    restore()
    swapped = []
    for ptr, parameter in params.items():
        if uses[ptr] == {"cast"}:
            original = parameter.data
            casted = original.to(target)
            parameter.data = casted
            swapped.append((parameter, original, casted))
    if owner is not None:
        owner._precast_originals = swapped
    return swapped


class GraphedDecoder:
    """Token-by-token decode against carried memory as one CUDA graph replay.

    Each layer's bank lives in a fixed-capacity, zero-filled buffer; the new
    token's entries are written in-graph at a device-side slot, the read sees
    the full static width with the unfilled tail masked invalid (zero weight;
    admission and the causal mask are unchanged), and the carried core, long
    and Capacity states advance in-graph. Same equations as
    ``forward_with_memory(..., extend=True)`` one token at a time -- parity to
    FP32 summation order (tests/test_memory_graphed_decode_cuda.py). Opt-in:
    nothing else changes when it is not used.
    """

    def __init__(self, model: DABSNSequenceLM, memory: DABSNMemory, capacity: int) -> None:
        from .runtime.graph import _pin_capture_safe_recompute, _suspend_nested_scan_graphs

        _require_seq_geometry(model)
        _check_fingerprint(memory, model)
        if not memory.layers:
            raise ValueError("graphed decode needs a non-empty memory (ingest a prompt first)")
        backbone = model.backbone
        self.model = model
        self.backbone = backbone
        entries = memory.entries
        if any(layer.entries != entries for layer in memory.layers) or entries != memory.position:
            raise ValueError("graphed decode expects one bank entry per ingested token")
        self.capacity = int(capacity)
        if self.capacity <= entries:
            raise ValueError(f"capacity {capacity} must exceed the {entries} carried entries")
        device = memory.layers[0].bank["write"].device
        if device.type != "cuda":
            raise ValueError("graphed decode requires CUDA memory")
        self.batch = memory.batch_size
        self.fingerprint = dict(memory.fingerprint)
        self.banks: list[dict[str, Tensor]] = []
        for layer in memory.layers:
            bufs = {}
            for key in BANK_FIELDS:
                value = layer.bank[key]
                buf = value.new_zeros((value.shape[0], self.capacity) + tuple(value.shape[2:]))
                buf[:, :entries].copy_(value)
                bufs[key] = buf
            self.banks.append(bufs)
        self.core = [tuple(t.clone() for t in layer.core) for layer in memory.layers]
        self.long = [tuple(t.clone() for t in layer.long) for layer in memory.layers]
        self.caps = [None if layer.capacity is None else layer.capacity.clone()
                     for layer in memory.layers]
        self.engram_suffix = None if memory.engram_suffix is None else memory.engram_suffix.clone()
        self.filled = torch.full((1,), entries, device=device, dtype=torch.int64)
        self.slots = torch.arange(self.capacity, device=device)
        self.ids = torch.zeros((self.batch, 1), device=device, dtype=torch.int64)
        self.logits: Tensor | None = None
        self._host_filled = entries

        from .kernels.core_persistent import recurrent_cache

        restore_scan = _suspend_nested_scan_graphs()
        restore_recompute = _pin_capture_safe_recompute(model)
        scope = recurrent_cache()
        scope.__enter__()
        try:
            # Warmups advance the state; restore it after each (the carried
            # states are small; a warmup writes only bank column ``entries``,
            # which is re-zeroed -- no bank-sized snapshot).
            snapshot = self._state_tensors()
            saved = [t.clone() for t in snapshot]

            def restore() -> None:
                for t, v in zip(snapshot, saved):
                    t.copy_(v)
                for bufs in self.banks:
                    for buf in bufs.values():
                        buf[:, entries].zero_()

            side = torch.cuda.Stream(device=device)
            side.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side), torch.no_grad():
                # Under 16-bit autocast a captured graph re-casts every FP32
                # weight on each replay (the autocast cast cache is unusable
                # under capture): measured 3.15 vs 1.10 ms/token at H4096.
                # Parameters whose every use in a step is autocast's cast to
                # the 16-bit dtype are cast once here instead -- the identical
                # values, without the per-token copy.
                self._precast = _autocast_only_parameters(model, self._body, restore)
                for _ in range(2):
                    self._body()
                    restore()
            torch.cuda.current_stream(device).wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(self.graph):
                self.logits = self._body()
            restore()
            # Cached operands the graph read (e.g. the core's recurrent matrix)
            # stay alive with the graph even if the cache later rebuilds them.
            from .kernels.core_persistent import cached_recurrent_operands

            self._keep = cached_recurrent_operands()
        finally:
            # The graph reads the 16-bit copies (kept alive in ``_precast``);
            # the model's own parameters go back to their FP32 storage.
            for parameter, original, _ in getattr(self, "_precast_originals", []):
                parameter.data = original
            scope.__exit__(None, None, None)
            restore_recompute()
            restore_scan()

    def _state_tensors(self) -> list[Tensor]:
        """Everything a step advances except the bank buffers."""
        out = [self.filled]
        for core, long, cap in zip(self.core, self.long, self.caps):
            out.extend(core)
            out.extend(long)
            if cap is not None:
                out.append(cap)
        if self.engram_suffix is not None:
            out.append(self.engram_suffix)
        return out

    def _body(self) -> Tensor:
        model, backbone = self.model, self.backbone
        slot = self.filled
        torch._assert_async(slot < self.capacity, "graphed decode bank capacity exhausted")
        valid = (self.slots <= slot).unsqueeze(0).expand(self.batch, -1)
        query_start = slot.expand(self.batch)
        hidden = model.embed(self.ids)
        bufs = self.banks[0]

        def append(chunk: dict[str, Tensor], bufs=bufs) -> dict[str, Tensor]:
            for key in BANK_FIELDS:
                bufs[key].index_copy_(1, slot, chunk[key].to(bufs[key].dtype))
            return bufs

        hidden, _, core, long, cap = _block_step(
            backbone.layer, hidden, self.core[0], self.long[0], self.caps[0], append,
            query_start=query_start, bank_valid_mask=valid, static_width=True)
        for static, value in zip(self.core[0], core):
            static.copy_(value)
        for static, value in zip(self.long[0], long):
            static.copy_(value)
        if cap is not None:
            cast(Tensor, self.caps[0]).copy_(cap)
        hidden = backbone._downstream(hidden, with_terms=False)
        if self.engram_suffix is not None:
            hidden, suffix = model._advance_engram(hidden, self.ids, self.engram_suffix)
            self.engram_suffix.copy_(cast(Tensor, suffix))
        logits = model.project_sequence(hidden)
        self.filled.add_(1)
        return logits

    def step(self, ids: Tensor) -> Tensor:
        """Logits ``[B, 1, vocab]`` for one token per lane; extends the memory.
        The returned tensor is the graph's static output (overwritten by the
        next step): clone it to keep it."""
        if tuple(ids.shape) != (self.batch, 1):
            raise ValueError(f"ids must be [{self.batch}, 1]; got {tuple(ids.shape)}")
        if self._host_filled >= self.capacity:
            raise RuntimeError("graphed decode bank capacity exhausted")
        self.ids.copy_(ids)
        self.graph.replay()
        self._host_filled += 1
        return cast(Tensor, self.logits)

    def memory(self) -> DABSNMemory:
        """The carried memory so far (copies; the decoder keeps running)."""
        n = self._host_filled
        layers = [
            LayerMemory(
                bank={key: buf[:, :n].clone() for key, buf in bufs.items()},
                core=cast(tuple[Tensor, Tensor, Tensor], tuple(t.clone() for t in core)),
                long=cast(tuple[Tensor, Tensor, Tensor], tuple(t.clone() for t in long)),
                capacity=None if cap is None else cap.clone(),
            )
            for bufs, core, long, cap in zip(self.banks, self.core, self.long, self.caps)
        ]
        return DABSNMemory(layers=layers, position=n, batch_size=self.batch,
                           fingerprint=dict(self.fingerprint),
                           engram_suffix=None if self.engram_suffix is None else self.engram_suffix.clone())


def make_graphed_decoder(
    model: DABSNSequenceLM, memory: DABSNMemory, *, capacity: int
) -> GraphedDecoder:
    """Capture one-token decode against ``memory`` (bank room for ``capacity``
    entries in all: carried plus generated). See :class:`GraphedDecoder`."""
    return GraphedDecoder(model, memory, capacity)


class _BatchedDecodeState:
    """Fixed-width bank storage and one-token advance with per-lane positions."""

    @torch.no_grad()
    def __init__(self, model: DABSNSequenceLM, memories: Sequence[DABSNMemory], capacity: int):
        _require_seq_geometry(model)
        if not memories:
            raise ValueError("batched decode needs at least one prompt memory")
        self.model = model
        self.device = model.embed.weight.device
        if any(not isinstance(memory, DABSNMemory) for memory in memories):
            raise TypeError("batched decode needs raw batch-1 DABSNMemory objects")
        self.lengths = tuple(memory.position for memory in memories)
        self.fingerprint = fingerprint_of(model)
        layers = []
        for memory in memories:
            if memory.batch_size != 1 or memory.position < 1:
                raise ValueError("each prompt memory must contain one nonempty sequence")
            _check_fingerprint(memory, model)
            if memory.entries != memory.position:
                raise ValueError("batched decode expects one bank entry per ingested token")
            layers.append(memory.layers[0])
        if capacity <= max(self.lengths):
            raise ValueError("capacity must exceed the longest prompt")

        def check_lane(value: Tensor, first: Tensor, shape: tuple[int, ...]) -> None:
            if value.device != self.device or value.dtype != first.dtype or value.shape != shape:
                raise ValueError("prompt memories must share device, per-field dtype, and model widths")

        self.bank = {}
        for key in BANK_FIELDS:
            first = layers[0].bank[key]
            tail = (model.layer_spec.resolved_state_dim,) if key == "write" else ()
            storage = first.new_zeros((len(layers), capacity, *tail))
            for lane, (layer, length) in enumerate(zip(layers, self.lengths)):
                value = layer.bank[key]
                check_lane(value, first, (1, length, *tail))
                storage[lane:lane + 1, :length].copy_(value)
            self.bank[key] = storage

        def stack_field(values: Sequence[Tensor]) -> Tensor:
            first = values[0]
            for value in values:
                check_lane(value, first, (1, *first.shape[1:]))
            return torch.cat(tuple(values), dim=0)

        self.core = cast(tuple[Tensor, Tensor, Tensor], tuple(
            stack_field(parts) for parts in zip(*(layer.core for layer in layers))
        ))
        self.long = cast(tuple[Tensor, Tensor, Tensor], tuple(
            stack_field(parts) for parts in zip(*(layer.long for layer in layers))
        ))
        self.features = (
            None if layers[0].capacity is None else
            stack_field([cast(Tensor, layer.capacity) for layer in layers])
        )
        self.engram_suffix = (None if model.engram is None else
                              stack_field([cast(Tensor, memory.engram_suffix) for memory in memories]))
        self.filled = torch.tensor(self.lengths, device=self.device, dtype=torch.int64)
        self.slots = torch.arange(capacity, device=self.device)

    def tensors(self) -> tuple[Tensor, ...]:
        """State to restore after graph warmup and capture."""
        tensors = (self.filled, *self.core, *self.long)
        if self.features is not None:
            tensors = (*tensors, self.features)
        if self.engram_suffix is not None:
            tensors = (*tensors, self.engram_suffix)
        return tensors

    def advance(self, ids: Tensor) -> Tensor:
        position = self.filled[:, None]
        valid = self.slots[None, :] <= position
        backbone = self.model.backbone

        def append(chunk: dict[str, Tensor]) -> dict[str, Tensor]:
            for key, buffer in self.bank.items():
                entry = chunk[key].to(buffer.dtype)
                index = position[..., None].expand_as(entry) if entry.ndim == 3 else position
                buffer.scatter_(1, index, entry)
            return self.bank

        hidden, _, core, long, features = _block_step(
            backbone.layer, self.model.embed(ids), self.core, self.long, self.features, append,
            query_start=self.filled, bank_valid_mask=valid, static_width=True,
        )
        for destination, value in zip((*self.core, *self.long), (*core, *long)):
            destination.copy_(value)
        if self.features is not None:
            self.features.copy_(features)
        hidden = backbone._downstream(hidden, with_terms=False)
        if self.engram_suffix is not None:
            hidden, suffix = self.model._advance_engram(hidden, ids, self.engram_suffix)
            self.engram_suffix.copy_(cast(Tensor, suffix))
        self.filled.add_(1)
        return self.model.project_sequence(hidden)

    def unpack(self, steps: int) -> list[DABSNMemory]:
        memories = []
        for lane, prompt_length in enumerate(self.lengths):
            lane_slice = slice(lane, lane + 1)
            length = prompt_length + steps
            layer = LayerMemory(
                bank={key: value[lane_slice, :length].clone() for key, value in self.bank.items()},
                core=cast(tuple[Tensor, Tensor, Tensor], tuple(t[lane_slice].clone() for t in self.core)),
                long=cast(tuple[Tensor, Tensor, Tensor], tuple(t[lane_slice].clone() for t in self.long)),
                capacity=None if self.features is None else self.features[lane_slice].clone(),
            )
            suffix = None if self.engram_suffix is None else self.engram_suffix[lane_slice].clone()
            memories.append(DABSNMemory([layer], length, 1, dict(self.fingerprint), suffix))
        return memories


class BatchedGraphedDecoder:
    """One CUDA replay for prompts with independent lengths and carried states.

    Each call advances every lane by one token. Batch membership, model, and
    bank capacity are fixed when the graph is captured.
    """

    @torch.inference_mode(False)
    def __init__(self, model: DABSNSequenceLM, memories: Sequence[DABSNMemory], capacity: int):
        from .kernels.core_persistent import cached_recurrent_operands, recurrent_cache
        from .runtime.graph import _pin_capture_safe_recompute, _suspend_nested_scan_graphs

        device = model.embed.weight.device
        if device.type != "cuda":
            raise ValueError("batched graphed decode requires a CUDA model and prompt memories")
        self._state = _BatchedDecodeState(model, memories, capacity)
        self.batch = len(self._state.lengths)
        self.filled = self._state.filled
        self.ids = torch.zeros((self.batch, 1), device=device, dtype=torch.int64)
        self._steps = 0
        self._max_steps = capacity - max(self._state.lengths)
        snapshot = self._state.tensors()
        saved = tuple(t.clone() for t in snapshot)

        def restore() -> None:
            for destination, initial in zip(snapshot, saved):
                destination.copy_(initial)
            # Each warmup writes one slot that was invalid at capture entry.
            # The next step overwrites that same slot before reading it.

        restore_scan = _suspend_nested_scan_graphs()
        restore_recompute = _pin_capture_safe_recompute(model)
        try:
            with torch.cuda.device(device), torch.no_grad(), recurrent_cache():
                current = torch.cuda.current_stream(device)
                side = torch.cuda.Stream(device=device)
                side.wait_stream(current)
                with torch.cuda.stream(side):
                    self._precast = _autocast_only_parameters(model, self._body, restore)
                    for _ in range(2):
                        self._body()
                        restore()
                current.wait_stream(side)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.logits = self._body()
                restore()
                self._keep = cached_recurrent_operands()
        finally:
            for parameter, original, _ in getattr(self, "_precast_originals", []):
                parameter.data = original
            restore_recompute()
            restore_scan()

    def _body(self) -> Tensor:
        return self._state.advance(self.ids)

    def step(self, ids: Tensor) -> Tensor:
        """Advance all lanes. Clone the static logits to keep them across steps."""
        if ids.shape != self.ids.shape or ids.device != self.ids.device or ids.dtype != torch.int64:
            raise ValueError(f"ids must be int64 {list(self.ids.shape)} on {self.ids.device}")
        if self._steps >= self._max_steps:
            raise RuntimeError("batched graphed decode bank capacity exhausted")
        self.ids.copy_(ids)
        self.graph.replay()
        self._steps += 1
        return self.logits

    def memories(self) -> list[DABSNMemory]:
        """Return independent, unpadded snapshots using the existing memory format."""
        return self._state.unpack(self._steps)


def make_batched_graphed_decoder(
    model: DABSNSequenceLM, memories: Sequence[DABSNMemory], *, capacity: int,
) -> BatchedGraphedDecoder:
    """Capture one-token decode over independently ingested batch-1 memories."""
    return BatchedGraphedDecoder(model, memories, capacity)


def ingest(
    model: DABSNSequenceLM,
    ids: Tensor,
    memory: DABSNMemory | PreparedDABSNMemory | None = None,
    *,
    chunk_size: int | None = 512,
) -> DABSNMemory | PreparedDABSNMemory:
    """Read ``ids`` into memory, extending ``memory`` when one is supplied.

    ``chunk_size`` bounds the activation working set: ingest never materializes
    the whole sequence's graph, so a corpus larger than one pass still fits.
    Exactness does not depend on the width -- any chunking reproduces one dense
    pass.
    """
    _, result = _run(model, ids, memory, chunk_size=chunk_size, extend=True)
    return result


def forward_with_memory(
    model: DABSNSequenceLM,
    ids: Tensor,
    memory: DABSNMemory | PreparedDABSNMemory | None = None,
    *,
    chunk_size: int | None = None,
    extend: bool = False,
    return_hidden: bool = False,
) -> tuple[Tensor, DABSNMemory | PreparedDABSNMemory]:
    """Score ``ids`` against carried ``memory``.

    Returns ``(logits, memory)`` with logits shaped ``[B, T, vocab]``. With
    ``extend=False`` (the default) the returned memory is the input memory
    unchanged, so repeated independent queries all see the same corpus.
    """
    hidden, result = _run(model, ids, memory, chunk_size=chunk_size, extend=extend)
    if return_hidden:
        return hidden, result
    return model.project_sequence(hidden), result


def _compact(tensor: Tensor) -> Tensor:
    """CPU copy holding only this tensor's elements (a bank may view a larger
    growth buffer; ``torch.save`` would otherwise write the whole storage)."""
    out = tensor.detach().cpu()
    if out.untyped_storage().nbytes() != out.numel() * out.element_size():
        out = out.clone(memory_format=torch.contiguous_format)
    return out


def _to_payload(memory: DABSNMemory) -> dict[str, object]:
    return {
        "format": CAPACITY_FORMAT if any(layer.capacity is not None for layer in memory.layers) else FORMAT,
        "position": int(memory.position),
        "batch_size": int(memory.batch_size),
        "fingerprint": memory.fingerprint,
        **({"engram_suffix": _compact(memory.engram_suffix)} if memory.engram_suffix is not None else {}),
        "layers": [
            {
                "bank": {k: _compact(v) for k, v in layer.bank.items()},
                "core": [t.detach().cpu() for t in layer.core],
                "long": [t.detach().cpu() for t in layer.long],
                **({"capacity": layer.capacity.detach().cpu()} if layer.capacity is not None else {}),
            }
            for layer in memory.layers
        ],
    }


def _from_payload(payload: dict[str, object]) -> DABSNMemory:
    if payload.get("format") not in (FORMAT, CAPACITY_FORMAT):
        raise ValueError(
            f"not a DABSN memory payload: format={payload.get('format')!r}, expected {FORMAT!r}"
        )
    raw_layers = payload.get("layers")
    if not isinstance(raw_layers, Sequence):
        raise ValueError("memory payload layers must be a sequence")
    layers: list[LayerMemory] = []
    for raw_entry in raw_layers:
        if not isinstance(raw_entry, Mapping):
            raise ValueError("memory payload layer entries must be objects")
        entry = cast(Mapping[str, object], raw_entry)
        raw_bank = entry.get("bank")
        if not isinstance(raw_bank, Mapping):
            raise ValueError("memory payload layer bank must be an object")
        bank = cast(Mapping[str, object], raw_bank)
        missing = [k for k in BANK_FIELDS if k not in bank]
        if missing:
            raise ValueError(f"memory payload is missing bank fields: {missing}")
        raw_core = entry.get("core")
        raw_long = entry.get("long")
        if not isinstance(raw_core, Sequence) or len(raw_core) != 3:
            raise ValueError("memory payload core state must contain three tensors")
        if not isinstance(raw_long, Sequence) or len(raw_long) != 3:
            raise ValueError("memory payload long state must contain three tensors")
        tensors = [*bank.values(), *raw_core, *raw_long]
        if entry.get("capacity") is not None:
            tensors.append(entry["capacity"])
        if any(not isinstance(value, Tensor) for value in tensors):
            raise ValueError("memory payload state values must be tensors")
        layers.append(
            LayerMemory(
                capacity=cast(Tensor | None, entry.get("capacity")),
                bank={k: cast(Tensor, bank[k]) for k in BANK_FIELDS},
                core=(
                    cast(Tensor, raw_core[0]),
                    cast(Tensor, raw_core[1]),
                    cast(Tensor, raw_core[2]),
                ),
                long=(
                    cast(Tensor, raw_long[0]),
                    cast(Tensor, raw_long[1]),
                    cast(Tensor, raw_long[2]),
                ),
            )
        )
    raw_fingerprint = payload.get("fingerprint") or {}
    if not isinstance(raw_fingerprint, Mapping):
        raise ValueError("memory payload fingerprint must be an object")
    suffix = payload.get("engram_suffix")
    if suffix is not None and (not isinstance(suffix, Tensor) or suffix.dtype != torch.long or suffix.ndim != 2):
        raise ValueError("memory Engram suffix must be a two-dimensional int64 tensor")
    return DABSNMemory(
        layers=layers,
        position=int(cast(Any, payload["position"])),
        batch_size=int(cast(Any, payload["batch_size"])),
        fingerprint=dict(cast(Mapping[str, object], raw_fingerprint)),
        engram_suffix=suffix,
    )


def save(memory: DABSNMemory, path: str | Path) -> Path:
    """Write ``memory`` to its own file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(_to_payload(memory), destination)
    return destination


def load(
    path: str | Path,
    *,
    model: DABSNSequenceLM | None = None,
    map_location="cpu",
    device=None,
    dtype=None,
) -> DABSNMemory:
    """Read a memory file. Pass ``model`` to check it matches before use."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if isinstance(payload, dict) and "dabsn_memory" in payload:
        payload = payload["dabsn_memory"]
    if isinstance(payload, Mapping) and payload.get("format") in (PREPARED_FORMAT, PREPARED_CAPACITY_FORMAT):
        raise ValueError("prepared v2 memory must be loaded with load_prepared()")
    memory = _from_payload(payload)
    if model is not None:
        _check_fingerprint(memory, model)
        reference = next(model.parameters())
        memory = memory.to(
            device=device if device is not None else reference.device,
            dtype=dtype if dtype is not None else reference.dtype,
        )
    elif device is not None or dtype is not None:
        memory = memory.to(device=device, dtype=dtype)
    return memory


def prepare_for_inference(
    model: DABSNSequenceLM,
    memory: DABSNMemory,
    *,
    page_size: int = 256,
) -> PreparedDABSNMemory:
    """Prepare a raw bank once without modifying or overwriting it."""
    _require_seq_geometry(model)
    _check_fingerprint(memory, model)
    if memory.batch_size <= 0 or not memory.layers:
        raise ValueError("cannot prepare an empty DABSN memory")
    layer = memory.layers[0]
    prepared = PreparedLayerMemory(
        bank=prepare_admitted_bank(model.backbone.layer.read, layer.bank, page_size=page_size),
        core=tuple(tensor.clone() for tensor in layer.core),
        long=tuple(tensor.clone() for tensor in layer.long),
        capacity=None if layer.capacity is None else layer.capacity.clone(),
    )
    return PreparedDABSNMemory(
        layers=(prepared,),
        position=memory.position,
        batch_size=memory.batch_size,
        fingerprint=dict(memory.fingerprint),
        source_format=CAPACITY_FORMAT if any(layer.capacity is not None for layer in memory.layers) else FORMAT,
        engram_suffix=None if memory.engram_suffix is None else memory.engram_suffix.clone(),
    )


def load_prepared(
    path: str | Path,
    *,
    model: DABSNSequenceLM | None = None,
    map_location="cpu",
    device=None,
    dtype=None,
) -> PreparedDABSNMemory:
    """Load an explicit v2 prepared-memory file."""
    memory = load_prepared_payload(path, map_location=map_location)
    if model is not None:
        reference = next(model.parameters())
        memory = memory.to(
            device=device if device is not None else reference.device,
            dtype=dtype if dtype is not None else reference.dtype,
        )
        _check_prepared_memory(memory, model)
    elif device is not None or dtype is not None:
        memory = memory.to(device=device, dtype=dtype)
    return memory


def embed_in_checkpoint(
    memory: DABSNMemory,
    checkpoint: str | Path,
    *,
    destination: str | Path | None = None,
) -> Path:
    """Attach ``memory`` to an existing checkpoint under ``dabsn_memory``.

    The checkpoint stays loadable by anything that ignores unknown keys, so a
    model and the corpus it has already read can ship as one file.
    """
    source = Path(checkpoint)
    target = Path(destination) if destination is not None else source
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(
            f"can only embed memory into a dict checkpoint; {source} holds {type(payload).__name__}"
        )
    payload["dabsn_memory"] = _to_payload(memory)
    torch.save(payload, target)
    return target


def extract_from_checkpoint(
    checkpoint: str | Path,
    *,
    model: DABSNSequenceLM | None = None,
    map_location="cpu",
) -> DABSNMemory | None:
    """Pull an embedded memory back out, or ``None`` if the file has none."""
    payload = torch.load(Path(checkpoint), map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or "dabsn_memory" not in payload:
        return None
    memory = _from_payload(payload["dabsn_memory"])
    if model is not None:
        _check_fingerprint(memory, model)
        reference = next(model.parameters())
        memory = memory.to(device=reference.device, dtype=reference.dtype)
    return memory


def memory_cost(
    model: DABSNSequenceLM, tokens: int, *, batch_size: int = 1, bytes_per_element: int = 4
) -> dict[str, object]:
    """Bank bytes for ``tokens`` ingested tokens, before running anything.

    One vector of ``state_dim`` per layer for the write tape, plus one scalar
    per layer for each of the four reduced fields.
    """
    per_token = model.layer_spec.resolved_state_dim + len(MEAN_FIELDS)
    total = per_token * tokens * batch_size * bytes_per_element
    return {
        "bytes_per_token": per_token * bytes_per_element * batch_size,
        "total_bytes": total,
        "total_mib": total / 1024 / 1024,
    }
