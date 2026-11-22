"""Fixed-shape CUDA-graph execution for DABSN training steps.

CUDA Graphs remove Python and kernel-launch overhead by recording the forward
and backward device work once and replaying it.  A graph is specialised to the
*shape* of the tensors the caller supplies, never to a hard-coded context
length or batch size: a training run picks one shape, records it, and replays
it; a different run (or a caller-managed shape cache) records any other shape
that fits device memory.

This is deliberately task-neutral.  It graphs an :class:`~torch.nn.Module`
using its live activation dtype and shape and returns a callable with an
identical signature.  It does not know about tokens, targets, a loss function,
or a maximum sequence length, and it never wraps the module in
``torch.compile``/Dynamo -- ``make_graphed_callables`` records the eager
forward/backward directly, so DABSN's custom-autograd boundaries are preserved.
"""

from __future__ import annotations

import os
from contextlib import ExitStack
from collections.abc import Callable, Sequence
from typing import cast

import torch
from torch import Tensor, nn

Reduce = Callable[[object], Tensor]


def _suspend_nested_scan_graphs():
    """Give an outer CUDA graph exclusive ownership of capture.

    DABSN's scan graphs are the normal eager-training optimisation.  Building a
    whole-module graph is a different capture layer: its warmups run on a side
    stream and must execute the same uncaptured scan structure that the outer
    recording will see.  Temporarily disabling inner scan capture across the
    *entire* build window prevents nested graphs and default/capture-stream
    dependencies.  The caller's policy is restored exactly afterward.
    """

    key = "DABSN_SCAN_GRAPH"
    existed = key in os.environ
    previous = os.environ.get(key)
    os.environ[key] = "0"

    def restore() -> None:
        if existed:
            assert previous is not None
            os.environ[key] = previous
        else:
            os.environ.pop(key, None)

    return restore


def _default_reduce(output: object) -> Tensor:
    """Collapse arbitrary module output to a scalar for gradient checking."""

    if torch.is_tensor(output):
        return cast(Tensor, output).float().square().mean()
    if isinstance(output, (list, tuple)):
        tensors = [value for value in output if torch.is_tensor(value)]
    elif isinstance(output, dict):
        tensors = [value for value in output.values() if torch.is_tensor(value)]
    else:  # pragma: no cover - defensive
        raise TypeError(f"cannot reduce module output of type {type(output)!r}")
    if not tensors:
        raise ValueError("module output contained no tensors to reduce")
    return sum(
        (tensor.float().square().mean() for tensor in tensors),
        tensors[0].new_zeros(()),
    )


def _read_submodules(module: nn.Module) -> list[nn.Module]:
    """DABSN admitted-read submodules (duck-typed to keep this file neutral)."""

    return [m for m in module.modules() if hasattr(m, "read_geometry")]


def _pin_capture_safe_recompute(module: nn.Module):
    """Take activation recompute out of the capture window.

    Two paths re-run forward during backward: the backbone's ``grad_checkpoint``
    and the block's auto time-chunking. Neither survives capture. The recompute
    allocates as it runs, so it is recorded against capture-pool addresses that
    no longer hold those activations at replay -- surfacing as
    ``cudaErrorIllegalAddress`` at whatever call next synchronizes. Worse, the
    block's *auto* decision reads live free memory, so warmup and capture can
    disagree on the chunk count and record a graph whose structure never
    matched -- the same misalignment ``_pin_capture_safe_reads`` exists to
    prevent. A captured graph already bounds activation memory by replaying one
    fixed allocation, so recompute buys nothing inside it. Returns a restore
    closure; eager and non-graph steps keep checkpointing untouched.
    """

    backbones = [m for m in module.modules() if hasattr(m, "grad_checkpoint")]
    blocks = [m for m in module.modules() if hasattr(m, "_resolve_block_chunk_t")]
    saved_ckpt = [(m, getattr(m, "grad_checkpoint")) for m in backbones]
    saved_chunk = [(m, getattr(m, "_capture_no_chunk", None)) for m in blocks]

    for m in backbones:
        setattr(m, "grad_checkpoint", False)
    for m in blocks:
        setattr(m, "_capture_no_chunk", True)

    def restore() -> None:
        for m, prev in saved_ckpt:
            setattr(m, "grad_checkpoint", prev)
        for m, prev in saved_chunk:
            if prev is None:
                if hasattr(m, "_capture_no_chunk"):
                    delattr(m, "_capture_no_chunk")
            else:
                setattr(m, "_capture_no_chunk", prev)

    return restore


def _pin_capture_safe_reads(module: nn.Module, sample_args: Sequence[Tensor]):
    """Make the admitted read shape-stable for graph capture, and sub-quadratic.

    The read sizes its bank to the data-dependent admitted count by default --
    not capturable, and it *differs between warmup and capture*, which corrupts
    the recorded graph (misaligned addresses). CUDA-graph capture requires one
    static width. Forcing the full ``seq_len`` width is capturable but turns the
    sparse read into an O(T^2) attention, which at long context dominates the
    core cost. Instead: run a short eager pre-warmup to observe the natural
    admitted width, then pin a padded static cap (``_capture_bank_width``) so the
    captured read is fixed-shape AND O(T * admitted). Returns a restore closure.
    """

    reads = _read_submodules(module)
    saved = [
        (m, getattr(m, "_capture_safe_bank", None), getattr(m, "_capture_bank_width", None))
        for m in reads
    ]

    observed = 0
    if reads:
        try:
            with torch.no_grad():
                for _ in range(2):
                    module(*sample_args)
            for m in reads:
                width = getattr(m, "last_n_max", None)
                if isinstance(width, int):
                    observed = max(observed, width)
        except Exception:  # pragma: no cover - measurement is best-effort
            observed = 0

    # Generous pad so a captured batch that admits a bit more than the warmup
    # batches is still covered exactly; the read clamps the cap to seq_len, so
    # observed==0 (measurement failed) safely falls back to the full width.
    cap = observed * 2 + 64 if observed > 0 else None
    for m in reads:
        setattr(m, "_capture_safe_bank", True)
        if cap is not None:
            setattr(m, "_capture_bank_width", cap)

    def restore() -> None:
        for m, prev_flag, prev_width in saved:
            if prev_flag is None:
                if hasattr(m, "_capture_safe_bank"):
                    delattr(m, "_capture_safe_bank")
            else:
                setattr(m, "_capture_safe_bank", prev_flag)
            if prev_width is None:
                if hasattr(m, "_capture_bank_width"):
                    delattr(m, "_capture_bank_width")
            else:
                setattr(m, "_capture_bank_width", prev_width)

    return restore


def _find_backbone(module: nn.Module):
    """Locate a DABSN backbone if the graphed module exposes one."""

    backbone = getattr(module, "backbone", None)
    if backbone is None:
        body = getattr(module, "body", None)
        backbone = getattr(body, "backbone", None)
    if backbone is not None and hasattr(backbone, "blocks"):
        return backbone
    return None


def _block_grad_signature(module: nn.Module) -> list[dict[str, float]] | None:
    """Per-block core/read gradient norms, or ``None`` for a non-DABSN module."""

    backbone = _find_backbone(module)
    if backbone is None:
        return None
    rows: list[dict[str, float]] = []
    for index, block in enumerate(backbone.blocks):
        core_grad = block.core.W.weight.grad
        gain_grad = block.read_gain.grad
        rows.append(
            {
                "block": float(index),
                "core": 0.0 if core_grad is None else float(core_grad.detach().float().norm()),
                "read": 0.0 if gain_grad is None else float(gain_grad.detach().float().norm()),
            }
        )
    return rows


def _assert_close(name: str, eager: float, graphed: float, *, rtol: float, atol: float) -> None:
    if not torch.isfinite(torch.tensor(graphed)).item():
        raise RuntimeError(f"CUDA-graph {name} is not finite: {graphed!r}")
    if abs(eager - graphed) > atol + rtol * abs(eager):
        raise RuntimeError(
            f"CUDA-graph {name} parity failed: eager={eager:.9g}, graphed={graphed:.9g}"
        )


def _assert_signatures_close(
    eager: Sequence[dict[str, float]],
    graphed: Sequence[dict[str, float]],
    *,
    rtol: float,
    atol: float,
) -> None:
    if len(eager) != len(graphed):
        raise RuntimeError("CUDA-graph capture changed the DABSN depth")
    failures: list[dict[str, float | str]] = []
    for expected, observed in zip(eager, graphed):
        if int(expected["block"]) != int(observed["block"]):
            raise RuntimeError("CUDA-graph capture changed block ordering")
        for key in ("core", "read"):
            a, b = expected[key], observed[key]
            if not torch.isfinite(torch.tensor(b)).item() or abs(a - b) > atol + rtol * abs(a):
                failures.append(
                    {"block": expected["block"], "gradient": key, "eager": a, "graphed": b}
                )
    if failures:
        raise RuntimeError(f"CUDA-graph gradient parity failed: {failures}")


def _reject_capture_of_a_replicated_module(module: nn.Module) -> None:
    """Refuse to record a step whose gradients are owned by a collective.

    DDP and FSDP do their work through autograd hooks: DDP fires a reducer hook
    per gradient bucket, FSDP all-gathers parameters before a module runs and
    reduce-scatters gradients after. Those hooks are the boundary between what
    the graph can legally replay and what it cannot -- the reducer keeps a
    reference to AccumulateGrad nodes across iterations, so a recorded region
    replays against nodes that belong to a previous iteration's graph, and
    FSDP's all-gather allocates outside the captured pool.

    PyTorch signals this rather than crashing: the AccumulateGrad stream-mismatch
    warning names DDP and graph capture in the same sentence. A warning during
    a long training run is not enough -- by the time anyone reads it the
    gradients are already wrong. So this is a hard failure with the two ways
    out, per the rule that everything either works together or says what to do
    instead.

    Wrap ORDER is what makes the good path possible: capture the inner module
    first, then wrap the graphed callable in DDP. The recorded region then
    contains only the module's own math and the reducer hooks stay outside it.
    """
    kind = None
    for cls_path, label in (
        ("torch.nn.parallel.distributed.DistributedDataParallel", "DDP"),
        ("torch.distributed.fsdp.fully_sharded_data_parallel.FullyShardedDataParallel", "FSDP"),
    ):
        name = type(module).__module__ + "." + type(module).__qualname__
        if name == cls_path:
            kind = label
            break
    if kind is None:
        return
    raise RuntimeError(
        f"refusing to CUDA-graph a {kind}-wrapped module.\n"
        f"{kind} installs autograd hooks that own gradient communication, and a "
        "recorded region replays against hook state from the iteration it was "
        "captured in -- the gradients silently stop being correct rather than "
        "raising.\n"
        "Fixes, in order:\n"
        "  1. Capture the INNER module, then wrap the graphed callable: "
        "`graphed = make_graphed_train_callable(model, args); ddp = "
        f"wrap_distributed(graphed, state)`. The {kind} hooks then sit outside "
        "the recorded region, which is the supported arrangement.\n"
        "  2. Or leave capture off for distributed runs (DABSN_SCAN_GRAPH=0 "
        "also disables the per-chunk scan graphs). Data-parallel throughput is "
        "dominated by the collective, not by launch overhead, so capture buys "
        "much less here than it does single-GPU."
    )


def make_graphed_train_callable(
    module: nn.Module,
    sample_args: Sequence[Tensor],
    *,
    warmup_iters: int = 3,
    verify: bool = True,
    loss_reduce: Reduce | None = None,
    loss_rtol: float = 2.0e-2,
    loss_atol: float = 1.0e-3,
    grad_rtol: float = 3.0e-2,
    grad_atol: float = 1.0e-4,
) -> nn.Module:
    """Return a CUDA-graphed training callable for ``module`` at a live shape.

    Parameters
    ----------
    module:
        The parameter-owning module to record.  Its natural output is returned
        unchanged by the graphed callable, so the caller keeps ownership of the
        loss and optimiser step. Treat each replay as an independent single
        backward and accumulate with :class:`ManualGradientAccumulator`;
        correctness then never depends on autograd accumulating across graph
        replay streams.
    sample_args:
        Example inputs whose shapes/dtypes/device fix the recorded graph.  Any
        positive shape that fits device memory is allowed; no context length is
        assumed or capped.
    warmup_iters:
        Eager warmup iterations before capture (``make_graphed_callables``
        requires at least one to prime autograd and allocators).
    verify:
        When ``True`` (and on CUDA), compare eager vs. graphed loss and, for a
        DABSN backbone, every block's core/read gradient norms, raising on drift.
        The default tolerances guard against *gross* drift -- a dead block, an
        unwired gradient, a NaN -- not bit-parity: a captured graph and a fresh
        eager pass select different GEMM kernels, so fp16/bf16 training legitimately
        differs by ~1e-2. A real defect shows as a ~100% norm gap, far outside these.

    Notes
    -----
    On CPU or any non-CUDA input the module is returned unchanged -- CUDA Graphs
    are a CUDA-only optimisation and every reference/CPU code path stays eager.
    """

    sample_args = tuple(sample_args)
    if not sample_args or any(not torch.is_tensor(t) or not t.is_cuda for t in sample_args):
        return module
    if warmup_iters < 1:
        raise ValueError("warmup_iters must be at least one")
    _reject_capture_of_a_replicated_module(module)

    reduce = loss_reduce or _default_reduce

    module.train()
    module.zero_grad(set_to_none=True)

    # Building a graph is not a stream update. Preserve caller-owned carried
    # tensors across warmup and verification without recording resets in replay.
    from ..capacity import DABSNCapacitySubsystem
    carried = []
    if any(isinstance(child, DABSNCapacitySubsystem) for child in module.modules()):
        seen = set()
        for tensor in (*module.buffers(), *sample_args):
            if id(tensor) not in seen:
                seen.add(id(tensor))
                carried.append((tensor, tensor.detach().clone()))

    def restore_carried() -> None:
        with torch.no_grad():
            for tensor, original in carried:
                tensor.copy_(original)

    # Pin the admitted read to a fixed, sub-quadratic width for the whole build
    # (warmup + capture must agree, or the recorded graph misaligns). Restored
    # afterward so eager/non-graph steps keep their data-dependent sparse width.
    # Recompute must be off for the whole build too: the eager pre-warmup inside
    # _pin_capture_safe_reads, the warmup iters, and the capture all have to run
    # the same structure, and checkpoint recompute is not capturable at all.
    restore_scan_graphs = _suspend_nested_scan_graphs()
    restore_recompute = None
    restore_reads = None
    capacity_capture = ExitStack()
    try:
        from ..kernels.capacity import capture_capacity_rows, finalize_capacity_gradients
        capacity_capture.enter_context(capture_capacity_rows(module))
        restore_recompute = _pin_capture_safe_recompute(module)
        restore_reads = _pin_capture_safe_reads(module, sample_args)
        eager_loss = None
        eager_signature = None
        if verify:
            restore_carried()
            eager_loss = float(reduce(module(*sample_args)).detach())
            restore_carried()
            reduce(module(*sample_args)).backward()
            finalize_capacity_gradients(module)
            eager_signature = _block_grad_signature(module)
            module.zero_grad(set_to_none=True)

        # make_graphed_callables records the eager forward/backward as CUDA work.
        # It does NOT invoke Dynamo/AOTAutograd, so DABSN custom-autograd Functions
        # are captured intact rather than traced or rewritten.
        restore_carried()
        graphed = torch.cuda.make_graphed_callables(
            module,
            sample_args=sample_args,
            num_warmup_iters=int(warmup_iters),
            allow_unused_input=True,
        )

        # Flush capture's transient so the first independent single backward
        # begins from the same state as every later replay. Cross-replay
        # accumulation is intentionally delegated to ManualGradientAccumulator.
        restore_carried()
        reduce(graphed(*sample_args)).backward()
        finalize_capacity_gradients(module)
        torch.cuda.synchronize()
        module.zero_grad(set_to_none=True)

        if verify:
            assert eager_loss is not None
            restore_carried()
            graph_loss = float(reduce(graphed(*sample_args)).detach())
            restore_carried()
            reduce(graphed(*sample_args)).backward()
            finalize_capacity_gradients(module)
            graph_signature = _block_grad_signature(module)
            module.zero_grad(set_to_none=True)
            _assert_close("loss", eager_loss, graph_loss, rtol=loss_rtol, atol=loss_atol)
            if eager_signature is not None and graph_signature is not None:
                _assert_signatures_close(
                    eager_signature, graph_signature, rtol=grad_rtol, atol=grad_atol
                )
    finally:
        restore_carried()
        capacity_capture.close()
        if restore_reads is not None:
            restore_reads()
        if restore_recompute is not None:
            restore_recompute()
        restore_scan_graphs()

    return cast(nn.Module, graphed)


_ONLINE_BANK_NAMES = (
    "write",
    "novelty_mean",
    "plasticity_mean",
    "energy_mean",
    "saturation_mean",
    "valid",
    "position",
)


def _online_layer_tensors(layer) -> list[Tensor]:
    """A layer's carried tensors in one fixed order (the static-buffer ABI)."""

    tensors: list[Tensor] = [*layer.core_recurrent, *layer.core_eligibility.tensors(),
                             *layer.long_recurrent, layer.long_eligibility.traces]
    if layer.read_bank:
        tensors.extend(layer.read_bank[name] for name in _ONLINE_BANK_NAMES)
    tensors.extend(layer.capacity_recurrent[name] for name in sorted(layer.capacity_recurrent))
    tensors.extend(layer.capacity_eligibility[name] for name in sorted(layer.capacity_eligibility))
    return tensors


def _online_state_tensors(state) -> list[Tensor]:
    return [tensor for layer in state.layers for tensor in _online_layer_tensors(layer)]


def _online_state_from(template, tensors: Sequence[Tensor], **metadata):
    """Rebuild ``template``'s structure around ``tensors`` (same order as above)."""

    from ..temporal_credit import (
        CoreEligibilityState,
        LongReadEligibilityState,
        OnlineLayerState,
        OnlineTemporalState,
    )

    values = iter(tensors)
    layers = []
    for layer in template.layers:
        core = tuple(next(values) for _ in range(3))
        eligibility = CoreEligibilityState(*(next(values) for _ in range(6)))
        long = tuple(next(values) for _ in range(3))
        long_eligibility = LongReadEligibilityState(next(values))
        bank = ({name: next(values) for name in _ONLINE_BANK_NAMES} if layer.read_bank else {})
        recurrent = {name: next(values) for name in sorted(layer.capacity_recurrent)}
        capacity_eligibility = {name: next(values) for name in sorted(layer.capacity_eligibility)}
        layers.append(OnlineLayerState(
            core_recurrent=core, core_eligibility=eligibility, long_recurrent=long,
            long_eligibility=long_eligibility, read_bank=bank, capacity_recurrent=recurrent,
            capacity_eligibility=capacity_eligibility,
            capacity_contract=layer.capacity_contract,
        ))
    if next(values, None) is not None:
        raise RuntimeError("online static state has tensors the template does not hold")
    fields = dict(
        stream_policy=template.stream_policy,
        stream_ids=template.stream_ids,
        pending_reset_mask=template.pending_reset_mask,
        chunk_position=template.chunk_position,
        accumulation_position=template.accumulation_position,
        temporal_chunk_size=template.temporal_chunk_size,
        eligibility_batch_mode=template.eligibility_batch_mode,
        eligibility_lane_group_size=template.eligibility_lane_group_size,
        schema_version=template.schema_version,
    )
    fields.update(metadata)
    return OnlineTemporalState(layers=tuple(layers), **fields)


class GraphedOnlineStep:
    """CUDA-graph one online temporal-credit chunk (opt-in; eager stays default).

    One replay runs a whole chunk: forward through every block, the loss,
    backward with the core / long-read / Capacity eligibility replays, and the
    carried-state advance, all against static buffers this object owns. The
    next state is copied back into those buffers inside the graph, so replays
    chain chunk to chunk with no Python and no host sync.

    Contract (checked at build):

    * every seq block reads a fixed-capacity online bank
      (``block._online_bank_capacity``; set here from ``bank_capacity``). Its
      static width is the full capacity: admission still decides membership
      over every valid entry and nothing admitted is ever dropped; overflow is
      a device-side hard failure.
    * vectorized eligibility (one lane group), fixed chunk shape, inputs whose
      length per update is a whole number of chunks.
    * dense parameter gradients are accumulated in persistent buffers inside
      the graph and installed by :meth:`install_gradients` (adding to any
      existing ``.grad``); sparse Capacity rows use the framework's deferred
      captured-row path and are finalized after each replay.

    The math is the eager online step's; parity is checked against the eager
    fixed-bank step (and that against the growing bank) by the test suite.
    """

    def __init__(
        self,
        model: nn.Module,
        temporal_state,
        sample_inputs: Tensor,
        sample_targets: Tensor,
        *,
        bank_capacity: int,
        loss_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
        warmup_iters: int = 2,
    ) -> None:
        from ..temporal_credit import _online_blocks
        from ..model import allocate_fixed_online_bank

        if not sample_inputs.is_cuda:
            raise ValueError("GraphedOnlineStep requires CUDA inputs")
        if temporal_state.eligibility_batch_mode != "vectorized":
            raise ValueError("GraphedOnlineStep supports vectorized eligibility only")
        if temporal_state.active_frames:
            raise RuntimeError("cannot capture with a pending online replay")
        _reject_capture_of_a_replicated_module(model)
        self.model = model
        self.chunk = int(sample_inputs.shape[1])
        self.batch = int(sample_inputs.shape[0])
        self.bank_capacity = int(bank_capacity)
        if self.bank_capacity < self.chunk:
            raise ValueError("bank_capacity must hold at least one chunk")
        from .api import _default_loss, _result_declarations
        self.loss_fn = loss_fn or _default_loss
        if _result_declarations(model)[0]:
            raise ValueError(
                "GraphedOnlineStep does not capture component loss terms; use the eager step"
            )
        blocks = _online_blocks(model)
        for block in blocks:
            if getattr(block, "read_geometry", None) != "seq":
                raise ValueError("GraphedOnlineStep requires seq read geometry in every block")
            block._online_bank_capacity = self.bank_capacity
        # Static state: our own buffers, each seq block with an empty fixed bank.
        layers = []
        for block, layer in zip(blocks, temporal_state.layers):
            if not layer.read_bank:
                layer = type(layer)(
                    core_recurrent=layer.core_recurrent,
                    core_eligibility=layer.core_eligibility,
                    long_recurrent=layer.long_recurrent,
                    long_eligibility=layer.long_eligibility,
                    read_bank=allocate_fixed_online_bank(
                        block, self.batch, self.bank_capacity,
                        device=sample_inputs.device, dtype=layer.core_recurrent[0].dtype,
                    ),
                    capacity_recurrent=layer.capacity_recurrent,
                    capacity_eligibility=layer.capacity_eligibility,
                    capacity_contract=layer.capacity_contract,
                )
            elif int(layer.read_bank["write"].shape[1]) != self.bank_capacity:
                raise ValueError("carried read bank does not have the fixed bank capacity")
            layers.append(layer)
        from dataclasses import replace

        # The template's structure must be the layers WITH their fixed banks:
        # it decides which carried tensors the static buffers hold.
        template = replace(temporal_state, layers=tuple(layers), active_frames=())
        self._template = template
        self._state = [t.detach().clone().contiguous() for t in _online_state_tensors(template)]
        # Fresh lane values for resets (bank: every slot invalid).
        from ..temporal_credit import initial_online_temporal_state
        fresh = initial_online_temporal_state(
            model, self.batch, stream_policy=template.stream_policy,
            stream_ids=template.stream_ids, device=sample_inputs.device,
            dtype=template.layers[0].core_recurrent[0].dtype,
            eligibility_dtype=template.layers[0].core_eligibility.dtype,
        )
        fresh_layers = [
            type(layer)(
                core_recurrent=layer.core_recurrent, core_eligibility=layer.core_eligibility,
                long_recurrent=layer.long_recurrent, long_eligibility=layer.long_eligibility,
                read_bank=allocate_fixed_online_bank(
                    block, self.batch, self.bank_capacity, device=sample_inputs.device,
                    dtype=layer.core_recurrent[0].dtype),
                capacity_recurrent=layer.capacity_recurrent,
                capacity_eligibility=layer.capacity_eligibility,
                capacity_contract=layer.capacity_contract,
            )
            for block, layer in zip(blocks, fresh.layers)
        ]
        self._fresh = [t for layer in fresh_layers for t in _online_layer_tensors(layer)]
        self._inputs = sample_inputs.detach().clone()
        self._targets = sample_targets.detach().clone()
        self._weight = torch.ones((), device=sample_inputs.device, dtype=torch.float32)
        self._loss_total = torch.zeros((), device=sample_inputs.device, dtype=torch.float32)
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        from .optimizer import capacity_sparse_parameters
        sparse = set(capacity_sparse_parameters(model))
        self._dense = [p for p in self.parameters if p not in sparse]
        self._accumulators: dict[nn.Parameter, Tensor] = {}
        self._chunks_since_reset = 0
        self._build(int(warmup_iters))

    # -- capture -----------------------------------------------------------
    def _body(self) -> tuple[Tensor, Tensor]:
        from ..temporal_credit import finalize_online_temporal_state

        state = _online_state_from(self._template, self._state, active_frames=())
        forward = getattr(self.model, "forward_sequence_online")
        output, pending = forward(self._inputs, state)
        loss = self.loss_fn(output, self._targets)
        (loss * self._weight).backward()
        completed = finalize_online_temporal_state(pending)
        with torch.no_grad():
            for static, value in zip(self._state, _online_state_tensors(completed)):
                if static.data_ptr() != value.data_ptr():
                    static.copy_(value)
        return loss.detach(), output.detach()

    def _build(self, warmup_iters: int) -> None:
        from ..kernels import capacity as capacity_kernels

        model = self.model
        model.train()
        snapshot = [t.clone() for t in self._state]
        restore_scan = _suspend_nested_scan_graphs()
        restore_recompute = _pin_capture_safe_recompute(model)
        previous_defer = capacity_kernels._DEFER_ROWS
        previous_slots = capacity_kernels._DEFER_SLOTS
        capacity_kernels._DEFER_ROWS = True
        capacity_kernels._DEFER_SLOTS = {}
        try:
            model.zero_grad(set_to_none=True)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(max(1, warmup_iters)):
                    # Each warmup starts from the build-time state: chained
                    # warmups would advance (and could overflow) the fixed bank.
                    for static, original in zip(self._state, snapshot):
                        static.copy_(original)
                    capacity_kernels._DEFER_SLOTS.clear()
                    self._body()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            capacity_kernels.finalize_capacity_gradients(model)
            # Accumulators are allocated OUTSIDE the capture: a zero-fill
            # recorded in the graph would reset them on every replay.
            for parameter in self._dense:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError("captured online step produced a sparse dense-group grad")
                self._accumulators[parameter] = torch.zeros_like(gradient)
            model.zero_grad(set_to_none=True)
            for static, original in zip(self._state, snapshot):
                static.copy_(original)
            self.graph = torch.cuda.CUDAGraph()
            capacity_kernels._DEFER_SLOTS.clear()
            with torch.cuda.graph(self.graph):
                loss, output = self._body()
                self._loss = loss
                self._output = output
                self._loss_total.add_(loss * self._weight)
                for parameter, accumulator in self._accumulators.items():
                    if parameter.grad is None:
                        raise RuntimeError("captured online step lost a parameter gradient")
                    accumulator.add_(parameter.grad)
        finally:
            capacity_kernels._DEFER_ROWS = previous_defer
            capacity_kernels._DEFER_SLOTS = previous_slots
            restore_recompute()
            restore_scan()
        torch.cuda.synchronize()
        # The capture's own execution recorded but did not run; clear grads and
        # put the carried state back to the pre-capture snapshot.
        model.zero_grad(set_to_none=True)
        for static, original in zip(self._state, snapshot):
            static.copy_(original)
        for accumulator in self._accumulators.values():
            accumulator.zero_()
        self._loss_total.zero_()
        # Capture consumed no rows, but its generation counters were bumped by
        # nothing: mark every pending slot consumed at its current generation.
        for parameter in model.parameters():
            for pending in getattr(parameter, "_capacity_pending_rows", {}).values():
                pending["consumed"] = int(pending["generation"].item())

    # -- execution -----------------------------------------------------------
    @property
    def state(self):
        """The carried state as an ``OnlineTemporalState`` view of the static buffers."""
        return _online_state_from(self._template, self._state, active_frames=())

    @torch.no_grad()
    def reset(self, mask: Tensor | None = None) -> None:
        """Reset every lane (``mask=None``) or the masked lanes to fresh state."""
        for static, fresh in zip(self._state, self._fresh):
            if mask is None:
                static.copy_(fresh)
            else:
                lanes = mask.to(device=static.device, dtype=torch.bool).reshape(
                    -1, *([1] * (static.dim() - 1)))
                static.copy_(torch.where(lanes, fresh, static))

    def chunk_step(self, inputs: Tensor, targets: Tensor, *, weight: float = 1.0) -> Tensor:
        """Replay one chunk. Returns the chunk's (unweighted) loss as a device tensor."""
        from ..kernels.capacity import finalize_capacity_gradients

        if tuple(inputs.shape) != tuple(self._inputs.shape):
            raise ValueError(f"graphed chunk expects inputs {tuple(self._inputs.shape)}")
        self._inputs.copy_(inputs)
        self._targets.copy_(targets)
        self._weight.fill_(float(weight))
        self.graph.replay()
        finalize_capacity_gradients(self.model)
        return self._loss

    @torch.no_grad()
    def install_gradients(self) -> None:
        """Add the accumulated dense gradients to ``.grad``, then clear them."""
        for parameter, accumulator in self._accumulators.items():
            if parameter.grad is None:
                parameter.grad = accumulator.clone()
            else:
                parameter.grad.add_(accumulator)
            accumulator.zero_()

    def backward_step(
        self,
        inputs: Tensor,
        targets: Tensor,
        *,
        stream_reset_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """The graphed counterpart of one online microbatch backward.

        Applies the template's stream policy (``reset_each_batch`` resets every
        lane; ``carry_lanes`` resets the masked lanes), runs every chunk, and
        installs the gradients. Returns ``(weighted loss, last chunk output)``.
        """
        total = int(inputs.shape[1])
        if total % self.chunk:
            raise ValueError("graphed online inputs must be a whole number of chunks")
        if self._template.stream_policy == "reset_each_batch":
            self.reset()
        elif stream_reset_mask is not None:
            self.reset(stream_reset_mask)
        self._loss_total.zero_()
        weight = self.chunk / total
        for start in range(0, total, self.chunk):
            self.chunk_step(inputs[:, start:start + self.chunk],
                            targets[:, start:start + self.chunk], weight=weight)
        self.install_gradients()
        return self._loss_total.clone(), self._output.clone()


def make_graphed_online_step(
    model: nn.Module,
    temporal_state,
    sample_inputs: Tensor,
    sample_targets: Tensor,
    *,
    bank_capacity: int,
    loss_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    warmup_iters: int = 2,
) -> GraphedOnlineStep:
    """Build a :class:`GraphedOnlineStep` (CUDA only)."""
    return GraphedOnlineStep(
        model, temporal_state, sample_inputs, sample_targets,
        bank_capacity=bank_capacity, loss_fn=loss_fn, warmup_iters=warmup_iters,
    )


__all__ = ["GraphedOnlineStep", "make_graphed_online_step", "make_graphed_train_callable"]
