"""Verification suite for gated Capacity activations (swiglu, bounded_gate)."""
from __future__ import annotations

import copy

import pytest
import torch

from dabsn import (
    CapacityConfig,
    DABSNSequenceLM,
    build_dabsn,
    finalize_online_temporal_state,
    initial_online_temporal_state,
)
from dabsn.capacity import DABSNCapacitySubsystem
from dabsn.checkpoint import load_dabsn, save_dabsn
from dabsn.distributed import clip_grad_norm
from dabsn.kernels.capacity import (
    capture_capacity_rows,
    enable_capacity,
    finalize_capacity_gradients,
)
from dabsn.memory import (
    forward_with_memory,
    ingest,
    load,
    load_prepared,
    prepare_for_inference,
    save,
    save_prepared,
)
from dabsn.runtime import build_training_optimizer
from dabsn.temporal_credit import (
    _merge_online_temporal_states,
    _slice_online_temporal_state,
    load_online_temporal_state,
    online_temporal_state_dict,
    prepare_online_temporal_state,
)


def _dense(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_dense() if tensor.is_sparse else tensor


def test_capacity_activation_validation_and_shapes():
    with pytest.raises(ValueError, match="activation"):
        CapacityConfig(mode="dense", size=4, activation="relu").validate()

    for activation in ("swiglu", "bounded_gate"):
        sub = DABSNCapacitySubsystem(
            5, 4, CapacityConfig(mode="sparse", size=8, active_units=2, activation=activation)
        )
        assert sub.activation == activation
        assert sub.gate is not None and sub.gate.shape == (8, 5)
        assert any(p is sub.gate for p in sub.sparse_parameters())
        expected = 8 * (5 + 5 + 4 + 2) + 1
        assert sum(p.numel() for p in sub.parameters()) == expected

        expanded = DABSNCapacitySubsystem(
            5,
            4,
            CapacityConfig(
                mode="sparse", size=8, active_units=2, capacity_ratio=1.5, activation=activation
            ),
        )
        assert expanded.gate is not None and expanded.gate.shape == (8, 6, 5)
        assert sum(p.numel() for p in expanded.parameters()) == 8 * 6 * (5 + 5 + 4 + 2) + 1

    tanh_sub = DABSNCapacitySubsystem(5, 4, CapacityConfig(mode="sparse", size=8, active_units=2))
    assert tanh_sub.gate is None
    assert "gate" not in tanh_sub.state_dict()


@pytest.mark.parametrize("activation", ["swiglu", "bounded_gate"])
@pytest.mark.parametrize("mode", ["dense", "sparse"])
@pytest.mark.parametrize("ratio", [None, 1.5])
def test_gated_capacity_bptt_gradcheck(activation, mode, ratio):
    torch.manual_seed(1101)
    sub = DABSNCapacitySubsystem(
        3,
        2,
        CapacityConfig(mode=mode, size=4, active_units=2, capacity_ratio=ratio, activation=activation),
    ).double()
    with torch.no_grad():
        sub.value.normal_(std=0.2)
    x = torch.randn(2, 3, 3, dtype=torch.float64, requires_grad=True)
    init = torch.randn(sub.feature_shape(2), dtype=torch.float64, requires_grad=True)

    def fn(inp, state, key, gate, bias, logit, val, gain):
        orig = (sub.key, sub.gate, sub.bias, sub.retention_logit, sub.value, sub.gain)
        sub._parameters["key"] = key
        sub._parameters["gate"] = gate
        sub._parameters["bias"] = bias
        sub._parameters["retention_logit"] = logit
        sub._parameters["value"] = val
        sub._parameters["gain"] = gain
        try:
            return sub.forward_sequence(inp, initial_features=state, return_state=True)
        finally:
            for name, param in zip(
                ("key", "gate", "bias", "retention_logit", "value", "gain"), orig
            ):
                sub._parameters[name] = param

    assert torch.autograd.gradcheck(
        fn,
        (
            x,
            init,
            sub.key.detach().clone().requires_grad_(True),
            sub.gate.detach().clone().requires_grad_(True),
            sub.bias.detach().clone().requires_grad_(True),
            sub.retention_logit.detach().clone().requires_grad_(True),
            sub.value.detach().clone().requires_grad_(True),
            sub.gain.detach().clone().requires_grad_(True),
        ),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


@pytest.mark.parametrize("activation", ["swiglu", "bounded_gate"])
@pytest.mark.parametrize("mode", ["dense", "sparse"])
@pytest.mark.parametrize("ratio", [None, 1.5])
def test_gated_capacity_online_exact_matches_bptt_and_chunk_partition(activation, mode, ratio):
    torch.manual_seed(1202)
    cfg = CapacityConfig(
        mode=mode, size=8, active_units=2, capacity_ratio=ratio, activation=activation
    )
    bptt_mod = DABSNCapacitySubsystem(3, 2, cfg).double()
    with torch.no_grad():
        bptt_mod.value.normal_(std=0.2)
    online_whole = copy.deepcopy(bptt_mod)
    online_split = copy.deepcopy(bptt_mod)

    x = torch.randn(2, 7, 3, dtype=torch.float64)
    target = torch.randn(2, 7, 2, dtype=torch.float64)

    # 1. For parameter gradients on a single sequence from zero initial state,
    #    exact online RTRL (sum_t gz_t * e_t) equals exact BPTT!
    xb = x.clone().requires_grad_()
    yb = bptt_mod.forward_sequence(xb)
    (yb * target).sum().backward()

    xo = x.clone().requires_grad_()
    rec, elig = online_whole.initial_online_state(
        2, device="cpu", recurrent_dtype=torch.float64, eligibility_dtype=torch.float64
    )
    yo, rec, elig = online_whole.forward_online(xo, rec, elig)
    (yo * target).sum().backward()

    torch.testing.assert_close(yo, yb, atol=1e-11, rtol=1e-10)
    for p_b, p_o in zip(bptt_mod.parameters(), online_whole.parameters()):
        torch.testing.assert_close(_dense(p_o.grad), _dense(p_b.grad), atol=1e-10, rtol=1e-9)

    # 2. Online delayed-loss chunk partition: (7,) vs (2, 1, 4) must match exactly!
    online_whole.zero_grad(set_to_none=True)
    online_split.zero_grad(set_to_none=True)
    results = []
    for mod, lengths in ((online_whole, (7,)), (online_split, (2, 1, 4))):
        r_s, e_s = mod.initial_online_state(
            2, device="cpu", recurrent_dtype=torch.float64, eligibility_dtype=torch.float64
        )
        outs = []
        offset = 0
        for length in lengths:
            out, r_s, e_s = mod.forward_online(x[:, offset : offset + length], r_s, e_s)
            offset += length
            loss = out[:, -1].square().sum() if offset == 7 else out.sum() * 0
            loss.backward()
            outs.append(out.detach())
        results.append((torch.cat(outs, 1), r_s, e_s))
    torch.testing.assert_close(results[0][0], results[1][0])
    for left, right in zip(online_whole.parameters(), online_split.parameters()):
        torch.testing.assert_close(_dense(left.grad), _dense(right.grad), atol=1e-10, rtol=1e-9)
    for idx in (1, 2):
        for name in results[0][idx]:
            torch.testing.assert_close(results[0][idx][name], results[1][idx][name])


@pytest.mark.parametrize("activation", ["swiglu", "bounded_gate"])
def test_gated_capacity_sparse_optimizer_clip_memory_and_checkpoints(activation, tmp_path):
    torch.manual_seed(1303)
    model = DABSNSequenceLM(
        vocab=19,
        hidden_dim=4,
        capacity={
            "mode": "sparse",
            "size": 8,
            "active_units": 2,
            "capacity_ratio": 1.5,
            "activation": activation,
        },
    )
    opt = build_training_optimizer(model, lr=1e-2)
    ids = torch.randint(19, (2, 8))
    # Train 2 online steps with SparseAdam + clip_grad_norm
    state = initial_online_temporal_state(
        model, 2, device="cpu", dtype=torch.float32, stream_policy="carry_lanes", stream_ids=("a", "b")
    )
    cap = model.backbone.layer.capacity_module
    before_gate = cap.gate.detach().clone()
    for _ in range(2):
        opt.zero_grad()
        logits, state = model.forward_sequence_online(ids, state)
        logits.square().mean().backward()
        state = finalize_online_temporal_state(state)
        state.assert_checkpointable()
        assert cap.gate.grad is not None and cap.gate.grad.is_sparse
        opt.prepare_gradients()
        norm = clip_grad_norm(model, 0.5)
        assert torch.isfinite(norm)
        opt.step()
    assert not torch.equal(before_gate, cap.gate)

    # Online state slice/merge/checkpoint/reset
    left = _slice_online_temporal_state(state, 0, 1)
    right = _slice_online_temporal_state(state, 1, 2)
    merged = _merge_online_temporal_states((left, right))
    restored_state = load_online_temporal_state(model, online_temporal_state_dict(merged))
    torch.testing.assert_close(
        state.layers[0].capacity_eligibility["gate"],
        restored_state.layers[0].capacity_eligibility["gate"],
    )
    reset = prepare_online_temporal_state(
        model, restored_state, stream_ids=("a", "new"), stream_reset_mask=torch.tensor([False, True])
    )
    assert torch.count_nonzero(reset.layers[0].capacity_eligibility["gate"][1]) == 0

    # .dmem ordinary + prepared persistence
    model.eval()
    full = model.forward_sequence(ids).detach()
    mem = ingest(model, ids[:, :4], chunk_size=2)
    save(mem, tmp_path / f"{activation}.dmem")
    restored_mem = load(tmp_path / f"{activation}.dmem", model=model)
    query, _ = forward_with_memory(model, ids[:, 4:], restored_mem, chunk_size=1)
    torch.testing.assert_close(query, full[:, 4:], atol=2e-5, rtol=2e-4)

    prep = prepare_for_inference(model, mem, page_size=3)
    save_prepared(prep, tmp_path / f"{activation}_prep.dmem")
    restored_prep = load_prepared(tmp_path / f"{activation}_prep.dmem", model=model)
    q_prep, _ = forward_with_memory(model, ids[:, 4:], restored_prep, chunk_size=1)
    torch.testing.assert_close(q_prep, full[:, 4:], atol=2e-5, rtol=2e-4)

    # SafeTensors checkpoint roundtrip
    ckpt = tmp_path / f"{activation}.safetensors"
    save_dabsn(model, ckpt)
    loaded = load_dabsn(ckpt)
    assert loaded.backbone.layer.capacity_module.activation == activation
    assert loaded.backbone.layer.capacity_module.capacity_ratio == 1.5
    torch.testing.assert_close(loaded.forward_sequence(ids), full)


@pytest.mark.parametrize("activation", ["swiglu", "bounded_gate"])
@pytest.mark.parametrize("mode", ["dense", "sparse"])
@pytest.mark.parametrize("ratio", [None, 1.5])
@pytest.mark.parametrize("online", [False, True])
def test_gated_capacity_native_cpu_parity_with_reference(activation, mode, ratio, online):
    torch.manual_seed(1404)
    reference = build_dabsn(
        3,
        2,
        5,
        state_dim=4,
        read_geometry="seq",
        capacity={
            "mode": mode,
            "size": 8,
            "active_units": 2,
            "capacity_ratio": ratio,
            "activation": activation,
        },
    ).double()
    native = copy.deepcopy(reference)
    x = torch.randn(2, 5, 3, dtype=torch.float64)
    target = torch.randn(2, 5, 2, dtype=torch.float64)
    try:
        for _ in range(2):
            results = []
            for model, backend in ((reference, "reference"), (native, "cpu")):
                enable_capacity(backend, required=True)
                model.zero_grad(set_to_none=True)
                value = x.clone().requires_grad_()
                if online:
                    state = initial_online_temporal_state(
                        model,
                        2,
                        device="cpu",
                        dtype=torch.float64,
                        stream_policy="reset_each_batch",
                        stream_ids=("a", "b"),
                    )
                    output, state = model.forward_sequence_online(value, state)
                else:
                    output = model.forward_sequence(value)
                (output - target).square().mean().backward()
                if online:
                    state = finalize_online_temporal_state(state)
                    state.assert_checkpointable()
                results.append(
                    (
                        output.detach(),
                        value.grad,
                        {
                            name: _dense(p.grad).clone()
                            for name, p in model.named_parameters()
                            if p.grad is not None
                        },
                    )
                )
                torch.optim.SGD(model.parameters(), lr=0.1).step()
            for left, right in zip(results[0][:2], results[1][:2]):
                torch.testing.assert_close(left, right, atol=2e-8, rtol=2e-7)
            assert results[0][2].keys() == results[1][2].keys()
            for name, grad in results[0][2].items():
                torch.testing.assert_close(grad, results[1][2][name], atol=2e-8, rtol=2e-7)
        assert native.backbone.layer.capacity_module.last_backend == "cpu_native_cpp"
    finally:
        enable_capacity("reference", required=True)


@pytest.mark.parametrize("activation", ["swiglu", "bounded_gate"])
@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_gated_capacity_native_cpu_compile_and_deferred_capture(activation, mode):
    torch.manual_seed(1505)
    enable_capacity("cpu", required=True)
    try:
        sub = DABSNCapacitySubsystem(
            3,
            2,
            CapacityConfig(
                mode=mode, size=8, active_units=2, capacity_ratio=1.5, activation=activation
            ),
        )
        compiled = torch.compile(sub.forward_sequence, backend="aot_eager", fullgraph=True)
        x = torch.randn(2, 3, 3, requires_grad=True)
        for _ in range(2):
            sub.zero_grad(set_to_none=True)
            compiled(x).sum().backward()
            assert sub.value.grad.abs().sum() > 0
            with torch.no_grad():
                for p in sub.parameters():
                    p.add_(p.grad, alpha=-0.05)
        assert sub.key.grad.abs().sum() > 0
        assert sub.gate.grad.abs().sum() > 0

        if mode == "sparse":
            sub.zero_grad(set_to_none=True)
            rec, elig = sub.initial_online_state(
                2, device="cpu", recurrent_dtype=torch.float32, eligibility_dtype=torch.float32
            )
            with capture_capacity_rows(sub):
                out, rec, elig = sub.forward_online(x.detach(), rec, elig)
                out.square().sum().backward()
            finalize_capacity_gradients(sub)
            assert sub.gate.grad is not None and sub.gate.grad.is_sparse
            assert sub.gate.grad.shape == (8, 3, 3)
    finally:
        enable_capacity("reference", required=True)
