"""CUDA-graphed online chunk step: parity with the eager online step.

Three executions of the same multi-chunk, multi-update online stream:
  eager growing bank (the default path), eager fixed-capacity bank, and the
  graphed step. Losses, last-chunk outputs, every parameter gradient (dense and
  sparse Capacity rows) and the carried state must agree. A negative control
  (the graph without its in-graph state advance) must fail the same check.
"""

from __future__ import annotations

import pytest
import torch

from dabsn import DABSNSequenceLM
from dabsn.runtime.api import _online_backward_step
from dabsn.runtime.graph import make_graphed_online_step
from dabsn.temporal_credit import _online_blocks, initial_online_temporal_state

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

VOCAB, B, CHUNK, CHUNKS, UPDATES = 64, 4, 16, 4, 2


@pytest.fixture(autouse=True)
def _cuda_backend():
    """Enable the CUDA kernels, then restore the process-wide backend selection
    so later tests in the same process can still choose their own backend."""
    import dabsn.kernels as kernels
    from dabsn.kernels import capacity as capacity_kernels

    previous = (kernels._ACTIVE_BACKEND, capacity_kernels._BACKEND)
    kernels._ACTIVE_BACKEND = "reference"  # another test may have selected cpu
    kernels.enable("cuda")
    yield
    kernels._ACTIVE_BACKEND, capacity_kernels._BACKEND = previous


def _model(layers, capacity):
    torch.manual_seed(0)
    first = int(layers.split(",")[0].split(":")[1])
    model = DABSNSequenceLM(VOCAB, first, len(layers.split(",")), layers=layers,
                            temporal_credit="online", capacity=capacity,
                            residual=True).cuda()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.05)
    return model


def _batches():
    generator = torch.Generator().manual_seed(1)
    data = torch.randint(0, VOCAB, (UPDATES, B, CHUNK * CHUNKS + 1), generator=generator).cuda()
    return [(data[u, :, :-1], data[u, :, 1:]) for u in range(UPDATES)]


def _grads(model):
    out = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            grad = parameter.grad
            out[name] = (grad.to_dense() if grad.is_sparse else grad).detach().clone()
    return out


def _state(model, policy):
    return initial_online_temporal_state(
        model, B, stream_policy=policy, stream_ids=tuple(range(B)), device="cuda",
        dtype=torch.float32, temporal_chunk_size=CHUNK)


def _eager(model, policy, fixed):
    for block in _online_blocks(model):
        if hasattr(block, "_online_bank_capacity"):
            del block._online_bank_capacity
        if fixed:
            block._online_bank_capacity = CHUNK * CHUNKS * (UPDATES if policy == "carry_lanes" else 1)
    state = _state(model, policy)
    rows = []
    for inputs, targets in _batches():
        model.zero_grad(set_to_none=True)
        loss, state, result = _online_backward_step(
            model, inputs, targets, temporal_state=state, temporal_chunk_size=CHUNK,
            stream_ids=tuple(range(B)))
        from dabsn.kernels.capacity import finalize_capacity_gradients
        finalize_capacity_gradients(model)
        rows.append((loss.detach().clone(), result.value.detach().clone(), _grads(model)))
    return rows, state


def _graphed(model, policy, *, break_state_advance=False):
    capacity = CHUNK * CHUNKS * (UPDATES if policy == "carry_lanes" else 1)
    inputs, targets = _batches()[0]
    step = make_graphed_online_step(model, _state(model, policy), inputs[:, :CHUNK],
                                    targets[:, :CHUNK], bank_capacity=capacity)
    if break_state_advance:
        # Negative control: replay the chunk but restore the carried state
        # after every chunk, as if the in-graph state advance did not exist.
        original = step.chunk_step

        def stale(chunk_inputs, chunk_targets, *, weight=1.0):
            saved = [t.clone() for t in step._state]
            loss = original(chunk_inputs, chunk_targets, weight=weight)
            for static, value in zip(step._state, saved):
                static.copy_(value)
            return loss
        step.chunk_step = stale
    rows = []
    for inputs, targets in _batches():
        model.zero_grad(set_to_none=True)
        loss, output = step.backward_step(inputs, targets)
        rows.append((loss.clone(), output.clone(), _grads(model)))
    return rows, step.state


def _max_diff(a, b):
    worst = 0.0
    for (la, oa, ga), (lb, ob, gb) in zip(a, b):
        worst = max(worst, float((la - lb).abs()), float((oa - ob).abs().max()))
        assert set(ga) == set(gb), sorted(set(ga) ^ set(gb))
        for name in ga:
            worst = max(worst, float((ga[name] - gb[name]).abs().max()))
    return worst


CONFIGS = [
    ("seq:32:32", None),
    ("seq:32:32", {"enabled": True, "mode": "sparse", "size": 64, "active_units": 8}),
    ("seq:32:32", {"enabled": True, "mode": "dense", "size": 32}),
    ("seq:32:16,seq:32:32", None),
]


@pytest.mark.parametrize("layers,capacity", CONFIGS)
@pytest.mark.parametrize("policy", ["reset_each_batch", "carry_lanes"])
def test_graphed_online_step_matches_eager(layers, capacity, policy):
    model = _model(layers, capacity)
    growing, growing_state = _eager(model, policy, fixed=False)
    fixed, fixed_state = _eager(model, policy, fixed=True)
    graphed, graphed_state = _graphed(model, policy)
    # The fixed bank is the growing bank's exact layout change.
    assert _max_diff(growing, fixed) <= 1e-5
    # The graph replays the eager fixed-bank kernels.
    assert _max_diff(fixed, graphed) <= 1e-6
    for left, right in zip(fixed_state.layers, graphed_state.layers):
        for a, b in zip(left.core_eligibility.tensors(), right.core_eligibility.tensors()):
            assert torch.allclose(a, b, atol=1e-6, rtol=0)
        assert torch.allclose(left.long_eligibility.traces, right.long_eligibility.traces,
                              atol=1e-6, rtol=0)
        for name in left.capacity_eligibility:
            assert torch.allclose(left.capacity_eligibility[name],
                                  right.capacity_eligibility[name], atol=1e-6, rtol=0)


def test_negative_control_without_state_advance_fails():
    model = _model("seq:32:32", None)
    fixed, _ = _eager(model, "reset_each_batch", fixed=True)
    broken, _ = _graphed(model, "reset_each_batch", break_state_advance=True)
    assert _max_diff(fixed, broken) > 1e-3


def test_graphed_online_step_with_capacity_of_one_chunk():
    """Bank capacity == update length == one chunk (each update fills the bank
    exactly): the build's warmups must not chain into an overflow."""
    from dabsn.runtime.graph import make_graphed_online_step

    model = _model("seq:32:32", None)
    data = torch.randint(0, VOCAB, (UPDATES, B, CHUNK + 1),
                         generator=torch.Generator().manual_seed(3)).cuda()
    step = make_graphed_online_step(model, _state(model, "reset_each_batch"),
                                    data[0, :, :CHUNK], data[0, :, 1:], bank_capacity=CHUNK)
    for update in range(UPDATES):
        model.zero_grad(set_to_none=True)
        loss, _ = step.backward_step(data[update, :, :-1], data[update, :, 1:])
        assert torch.isfinite(loss)
    torch.cuda.synchronize()


@pytest.mark.parametrize("capacity", [None, {"enabled": True, "mode": "sparse", "size": 64,
                                             "active_units": 8}])
def test_graphed_online_step_chunked_read_matches_eager(capacity, monkeypatch):
    """Wide layers on the chunked read: the graph reads the full static width
    (no host-synced bounds) and forms key/value gradients for every column;
    the fixed bank keeps only the chunk's rows. Must match eager."""
    monkeypatch.setenv("DABSN_READ_CHUNKED_MIN_PAIRS", "1")
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        model = _model("seq:512:512", capacity)
        growing, _ = _eager(model, "reset_each_batch", fixed=False)
        fixed, _ = _eager(model, "reset_each_batch", fixed=True)
        graphed, _ = _graphed(model, "reset_each_batch")
        backend = model.backbone.blocks[0].read._last_three_way_backend
        assert backend.startswith("chunked"), backend
        assert _max_diff(growing, fixed) <= 1e-4
        assert _max_diff(fixed, graphed) <= 1e-4
        broken, _ = _graphed(model, "reset_each_batch", break_state_advance=True)
        assert _max_diff(fixed, broken) > 1e-3
    finally:
        torch.set_float32_matmul_precision(precision)
