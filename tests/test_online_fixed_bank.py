"""Online Read with a fixed-capacity bank matches the growing bank exactly.

Three runs of the same online stream (several chunks, carried lanes):
  growing bank (torch.cat per chunk), fixed-capacity bank filled in place, and
  fixed-capacity bank with the static capture-width read forced on.
Logits and every parameter gradient must agree.
"""

from __future__ import annotations

import dataclasses

import torch
import torch.nn.functional as F

from dabsn import DABSNModel, parse_dabsn_layer_specs
from dabsn.runtime.api import _online_backward_step
from dabsn.temporal_credit import initial_online_temporal_state

CHUNK, CHUNKS, LANES = 32, 6, 3


def _model(capacity_cfg):
    torch.manual_seed(0)
    layers = [dataclasses.replace(s, capacity=capacity_cfg) for s in parse_dabsn_layer_specs("seq:16:16")]
    model = DABSNModel(input_dim=257, out_dim=256, layers=layers, output_adapter="byte")
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * (0.5 if p.ndim < 2 else 0.3))
    return model


def _run(model, ids, *, fixed, capture_width):
    block = model.backbone.blocks[0]
    for name in ("_online_bank_capacity", "_capture_safe_bank"):
        if hasattr(block, name):
            delattr(block, name)
        if hasattr(block.read, name):
            delattr(block.read, name)
    if fixed:
        block._online_bank_capacity = CHUNK * CHUNKS
    if capture_width:
        block.read._capture_safe_bank = True
    model.zero_grad(set_to_none=True)
    state = initial_online_temporal_state(
        model, LANES, stream_policy="carry_lanes", stream_ids=tuple(range(LANES)),
        device="cpu", dtype=torch.float32, temporal_chunk_size=CHUNK)
    outputs = []
    for chunk in range(CHUNKS):
        window = slice(chunk * CHUNK, (chunk + 1) * CHUNK)
        inputs = F.one_hot(ids[:, :-1][:, window], 257).float()
        targets = ids[:, 1:][:, window]
        _, state, result = _online_backward_step(
            model, inputs, targets, temporal_state=state,
            loss_fn=lambda logits, t: F.cross_entropy(logits.reshape(-1, 256), t.reshape(-1)),
            temporal_chunk_size=CHUNK, stream_ids=tuple(range(LANES)))
        outputs.append(result.value.detach())
    grads = {}
    for name, p in model.named_parameters():
        if p.grad is not None:
            grads[name] = (p.grad.to_dense() if p.grad.is_sparse else p.grad).clone()
    return torch.cat(outputs, dim=1), grads


def _check(capacity_cfg):
    model = _model(capacity_cfg)
    torch.manual_seed(1)
    ids = torch.randint(0, 256, (LANES, CHUNK * CHUNKS + 1))
    ids[:, 0] = 256
    base_out, base_grads = _run(model, ids, fixed=False, capture_width=False)
    for fixed, capture_width in ((True, False), (True, True)):
        out, grads = _run(model, ids, fixed=fixed, capture_width=capture_width)
        assert torch.allclose(out, base_out, atol=1e-6, rtol=0), (fixed, capture_width,
                                                                    float((out - base_out).abs().max()))
        assert set(grads) == set(base_grads)
        for name in grads:
            assert torch.allclose(grads[name], base_grads[name], atol=1e-6, rtol=1e-5), (
                fixed, capture_width, name, float((grads[name] - base_grads[name]).abs().max()))


def test_fixed_bank_matches_growing_bank():
    _check(None)


def test_fixed_bank_matches_growing_bank_with_capacity():
    _check({"enabled": True, "mode": "sparse", "size": 64, "active_units": 8})


def test_fixed_bank_overflow_is_refused():
    model = _model(None)
    model.backbone.blocks[0]._online_bank_capacity = CHUNK
    state = initial_online_temporal_state(
        model, 1, stream_policy="carry_lanes", stream_ids=(0,), device="cpu",
        dtype=torch.float32, temporal_chunk_size=CHUNK)
    ids = torch.randint(0, 256, (1, 2 * CHUNK + 1))
    inputs = F.one_hot(ids[:, :-1], 257).float()
    try:
        _online_backward_step(model, inputs, ids[:, 1:], temporal_state=state,
                              loss_fn=lambda logits, t: F.cross_entropy(logits.reshape(-1, 256), t.reshape(-1)),
                              temporal_chunk_size=CHUNK, stream_ids=(0,))
    except (ValueError, RuntimeError) as error:
        # Decided on device (torch._assert_async): no host sync, capturable.
        assert "overflow" in str(error)
    else:
        raise AssertionError("overflow was not refused")
