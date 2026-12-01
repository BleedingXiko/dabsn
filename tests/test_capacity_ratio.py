"""Verification suite for Capacity MLP-style expansion ratio (capacity_ratio)."""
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


def test_capacity_ratio_validation_and_independent_dimensions():
    for bad in (0.0, -1.0, float("nan"), float("inf"), float("-inf"), True, False, "4.0"):
        with pytest.raises(ValueError, match="capacity_ratio"):
            CapacityConfig(mode="dense", size=4, capacity_ratio=bad).validate()

    with pytest.raises(ValueError, match="too small"):
        DABSNCapacitySubsystem(
            4, 4, CapacityConfig(mode="dense", size=4, capacity_ratio=0.05)
        )

    # Core width 768: 4.0 -> 3072, 5.0 -> 3840 without changing size or active_units.
    cfg_4 = CapacityConfig(mode="sparse", size=8, active_units=2, capacity_ratio=4.0)
    cfg_5 = CapacityConfig(mode="sparse", size=8, active_units=2, capacity_ratio=5.0)
    assert cfg_4.resolve_unit_width(768) == 3072
    assert cfg_5.resolve_unit_width(768) == 3840
    assert cfg_4.active_fraction == 0.25
    assert cfg_5.active_fraction == 0.25

    # Distinct input_dim != state_dim: expansion is relative to Core width (state_dim).
    sub = DABSNCapacitySubsystem(
        5, 4, CapacityConfig(mode="sparse", size=8, active_units=2, capacity_ratio=2.5)
    )
    assert sub.size == 8
    assert sub.active_units == 2
    assert sub.num_buckets == 4
    assert sub.capacity_ratio == 2.5
    assert sub.key.shape == (8, 10, 5)
    assert sub.bias.shape == (8, 10)
    assert sub.retention_logit.shape == (8, 10)
    assert sub.value.shape == (8, 10, 4)
    assert sub.address_projection.shape[-1] == 5
    expected_params = 8 * 10 * (5 + 4 + 2) + 1
    assert sum(p.numel() for p in sub.parameters()) == expected_params


def test_capacity_ratio_omitted_preserves_legacy_shapes_and_counts():
    legacy = DABSNCapacitySubsystem(
        5, 4, CapacityConfig(mode="sparse", size=8, active_units=2)
    )
    assert legacy.capacity_ratio is None
    assert legacy.key.shape == (8, 5)
    assert legacy.bias.shape == (8,)
    assert legacy.retention_logit.shape == (8,)
    assert legacy.value.shape == (8, 4)
    rec, elig = legacy.initial_online_state(
        2, device="cpu", recurrent_dtype=torch.float32, eligibility_dtype=torch.float32
    )
    assert rec["features"].shape == (2, 8)
    assert elig["key"].shape == (2, 8, 5)
    assert elig["bias"].shape == (2, 8)
    assert elig["retention"].shape == (2, 8)


@pytest.mark.parametrize("mode", ["dense", "sparse"])
@pytest.mark.parametrize("geometry", ["seq", "field", "hybrid"])
@pytest.mark.parametrize("online", [False, True])
def test_capacity_ratio_native_whole_model_parity_all_geometries(mode, geometry, online):
    torch.manual_seed(301)
    reference = build_dabsn(
        3,
        2,
        5,
        state_dim=4,
        read_geometry=geometry,
        capacity={"mode": mode, "size": 8, "active_units": 2, "capacity_ratio": 1.5},
    ).double()
    native = copy.deepcopy(reference)
    x = torch.randn(2, 4, 3, dtype=torch.float64)
    target = torch.randn(2, 4, 2, dtype=torch.float64)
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
        if not online:
            assert native.backbone.layer.last_trace["capacity_ratio"] == 1.5
            assert "capacity_unit_width" not in native.backbone.layer.last_trace
    finally:
        enable_capacity("reference", required=True)


@pytest.mark.parametrize("mode", ["dense", "sparse"])
@pytest.mark.parametrize("backend", ["reference", "cpu"])
def test_capacity_ratio_gradcheck(mode, backend):
    torch.manual_seed(402)
    enable_capacity(backend, required=True)
    try:
        sub = DABSNCapacitySubsystem(
            3, 2, CapacityConfig(mode=mode, size=4, active_units=2, capacity_ratio=1.5)
        ).double()
        with torch.no_grad():
            sub.value.normal_(std=0.2)
        x = torch.randn(2, 3, 3, dtype=torch.float64, requires_grad=True)
        init = torch.randn(2, 4, 3, dtype=torch.float64, requires_grad=True)

        def fn(inp, state, key, bias, logit, val, gain):
            sub.key.data.copy_(key.data)
            # Use functional tensors directly via module parameters
            orig = (sub.key, sub.bias, sub.retention_logit, sub.value, sub.gain)
            sub._parameters["key"] = key
            sub._parameters["bias"] = bias
            sub._parameters["retention_logit"] = logit
            sub._parameters["value"] = val
            sub._parameters["gain"] = gain
            try:
                out, final = sub.forward_sequence(inp, initial_features=state, return_state=True)
                return out, final
            finally:
                for name, param in zip(("key", "bias", "retention_logit", "value", "gain"), orig):
                    sub._parameters[name] = param

        assert torch.autograd.gradcheck(
            fn,
            (
                x,
                init,
                sub.key.detach().clone().requires_grad_(True),
                sub.bias.detach().clone().requires_grad_(True),
                sub.retention_logit.detach().clone().requires_grad_(True),
                sub.value.detach().clone().requires_grad_(True),
                sub.gain.detach().clone().requires_grad_(True),
            ),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
    finally:
        enable_capacity("reference", required=True)


@pytest.mark.parametrize("mode", ["dense", "sparse"])
@pytest.mark.parametrize("backend", ["reference", "cpu"])
def test_capacity_ratio_online_delayed_loss_chunk_partition(mode, backend):
    torch.manual_seed(503)
    enable_capacity(backend, required=True)
    try:
        whole = DABSNCapacitySubsystem(
            3, 2, CapacityConfig(mode=mode, size=8, active_units=2, capacity_ratio=2.0)
        ).double()
        x = torch.randn(2, 7, 3, dtype=torch.float64)
        whole.forward_sequence(x).sum().backward()
        torch.optim.SGD(whole.parameters(), lr=0.05).step()
        whole.zero_grad(set_to_none=True)
        split = copy.deepcopy(whole)
        results = []
        for module, lengths in ((whole, (7,)), (split, (2, 1, 4))):
            recurrent, eligibility = module.initial_online_state(
                2, device="cpu", recurrent_dtype=torch.float64, eligibility_dtype=torch.float64
            )
            outputs = []
            offset = 0
            for length in lengths:
                output, recurrent, eligibility = module.forward_online(
                    x[:, offset : offset + length], recurrent, eligibility
                )
                offset += length
                loss = output[:, -1].square().sum() if offset == 7 else output.sum() * 0
                loss.backward()
                outputs.append(output.detach())
            results.append((torch.cat(outputs, 1), recurrent, eligibility))
        torch.testing.assert_close(results[0][0], results[1][0])
        for left, right in zip(whole.parameters(), split.parameters()):
            torch.testing.assert_close(_dense(left.grad), _dense(right.grad), atol=2e-10, rtol=2e-9)
        for index in (1, 2):
            for name in results[0][index]:
                torch.testing.assert_close(results[0][index][name], results[1][index][name])
    finally:
        enable_capacity("reference", required=True)


@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_capacity_ratio_compile_and_activation_checkpoint(mode):
    torch.manual_seed(604)
    enable_capacity("cpu", required=True)
    try:
        model = DABSNCapacitySubsystem(
            3, 2, CapacityConfig(mode=mode, size=8, active_units=2, capacity_ratio=2.0)
        )
        compiled = torch.compile(model.forward_sequence, backend="aot_eager", fullgraph=True)
        x = torch.randn(2, 3, 3, requires_grad=True)
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            compiled(x).sum().backward()
            assert model.value.grad.abs().sum() > 0
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(p.grad, alpha=-0.05)
        assert model.key.grad.abs().sum() > 0

        # Activation checkpoint parity
        ckpt_model = DABSNCapacitySubsystem(
            3, 2, CapacityConfig(mode=mode, size=8, active_units=2, capacity_ratio=2.0)
        ).double()
        xd = torch.randn(2, 4, 3, dtype=torch.float64, requires_grad=True)
        ckpt_model.forward_sequence(xd).sum().backward()
        with torch.no_grad():
            ckpt_model.value.add_(ckpt_model.value.grad, alpha=-0.05)
        pair = []
        for use_ckpt in (False, True):
            ckpt_model.zero_grad(set_to_none=True)
            xx = xd.detach().clone().requires_grad_()
            yy = (
                torch.utils.checkpoint.checkpoint(
                    ckpt_model.forward_sequence, xx, use_reentrant=False
                )
                if use_ckpt
                else ckpt_model.forward_sequence(xx)
            )
            yy.square().sum().backward()
            pair.append((yy, xx.grad, [p.grad.clone() for p in ckpt_model.parameters()]))
        for a, b in zip(pair[0][:2], pair[1][:2]):
            torch.testing.assert_close(a, b)
        for a, b in zip(pair[0][2], pair[1][2]):
            torch.testing.assert_close(a, b)
    finally:
        enable_capacity("reference", required=True)


def test_capacity_ratio_sparse_optimizer_clip_and_deferred_capture():
    torch.manual_seed(705)
    enable_capacity("cpu", required=True)
    try:
        model = build_dabsn(
            4,
            3,
            4,
            state_dim=4,
            read_geometry="seq",
            capacity={"mode": "sparse", "size": 8, "active_units": 2, "capacity_ratio": 1.5},
        )
        opt = build_training_optimizer(model, lr=1e-2)
        x = torch.randn(2, 4, 4)
        state = initial_online_temporal_state(
            model,
            2,
            device="cpu",
            dtype=torch.float32,
            stream_policy="reset_each_batch",
            stream_ids=("s0", "s1"),
        )
        # Deferred capture path (used by CUDA graph capture)
        with capture_capacity_rows(model):
            out, state = model.forward_sequence_online(x, state)
            out.square().mean().backward()
        finalize_capacity_gradients(model)
        cap = model.backbone.layer.capacity_module
        assert cap.key.grad is not None and cap.key.grad.is_sparse
        assert cap.key.grad.shape == (8, 6, 4)
        opt.prepare_gradients()
        norm = clip_grad_norm(model, 0.5)
        assert torch.isfinite(norm)
        before = cap.value.detach().clone()
        opt.step()
        assert not torch.equal(before, cap.value)
    finally:
        enable_capacity("reference", required=True)


@pytest.mark.parametrize("mode", ["dense", "sparse"])
@pytest.mark.parametrize("prepared", [False, True])
def test_capacity_ratio_memory_persistence_and_checkpoint_compat(mode, prepared, tmp_path):
    torch.manual_seed(806)
    model = DABSNSequenceLM(
        vocab=19,
        hidden_dim=4,
        capacity={"mode": mode, "size": 8, "active_units": 2, "capacity_ratio": 2.0},
    ).eval()
    ids = torch.randint(19, (2, 8))
    opt = torch.optim.SGD(model.parameters(), lr=0.2)
    for _ in range(2):
        opt.zero_grad()
        model.forward_sequence(ids).square().mean().backward()
        opt.step()

    full = model.forward_sequence(ids).detach()
    memory = ingest(model, ids[:, :4], chunk_size=2)
    assert memory.layers[0].capacity.shape == (2, 8, 8)
    if prepared:
        memory = prepare_for_inference(model, memory, page_size=3)
        save_prepared(memory, tmp_path / "memory.dmem")
        restored = load_prepared(tmp_path / "memory.dmem", model=model)
    else:
        save(memory, tmp_path / "memory.dmem")
        restored = load(tmp_path / "memory.dmem", model=model)
    query, same = forward_with_memory(model, ids[:, 4:], restored, chunk_size=1)
    assert same is restored
    torch.testing.assert_close(query, full[:, 4:], atol=2e-5, rtol=2e-4)

    # Checkpoint save & load roundtrip preserves capacity_ratio and weights.
    ckpt_path = tmp_path / "model.safetensors"
    save_dabsn(model, ckpt_path)
    loaded = load_dabsn(ckpt_path)
    assert loaded.backbone.layer.capacity_module.capacity_ratio == 2.0
    assert loaded.backbone.layer.capacity_module.key.shape == (8, 8, 4)
    torch.testing.assert_close(loaded.forward_sequence(ids), full)


def test_capacity_ratio_online_state_slice_merge_reset_and_legacy_compat(tmp_path):
    torch.manual_seed(907)
    model = build_dabsn(
        3,
        2,
        4,
        state_dim=4,
        capacity={"mode": "sparse", "size": 8, "active_units": 2, "capacity_ratio": 1.5},
    )
    state = initial_online_temporal_state(
        model, 3, device="cpu", dtype=torch.float32, stream_policy="carry_lanes", stream_ids=("a", "b", "c")
    )
    out, state = model.forward_sequence_online(torch.randn(3, 4, 3), state)
    out.square().mean().backward()
    state = finalize_online_temporal_state(state)
    left = _slice_online_temporal_state(state, 0, 1)
    right = _slice_online_temporal_state(state, 1, 3)
    merged = _merge_online_temporal_states((left, right))
    restored = load_online_temporal_state(model, online_temporal_state_dict(merged))
    torch.testing.assert_close(
        state.layers[0].capacity_recurrent["features"],
        restored.layers[0].capacity_recurrent["features"],
    )
    reset = prepare_online_temporal_state(
        model, restored, stream_ids=("a", "new", "c"), stream_reset_mask=torch.tensor([False, True, False])
    )
    assert torch.count_nonzero(reset.layers[0].capacity_recurrent["features"][1]) == 0

    # Legacy online state dict (missing capacity_ratio key) loads cleanly onto capacity_ratio=None model.
    legacy_model = build_dabsn(
        3, 2, 4, state_dim=4, capacity={"mode": "sparse", "size": 8, "active_units": 2}
    )
    legacy_state = initial_online_temporal_state(
        legacy_model,
        2,
        device="cpu",
        dtype=torch.float32,
        stream_policy="carry_lanes",
        stream_ids=("l0", "l1"),
    )
    payload = online_temporal_state_dict(legacy_state)
    payload["layers"][0]["capacity_contract"].pop("capacity_ratio", None)
    loaded_legacy = load_online_temporal_state(legacy_model, payload)
    assert loaded_legacy.layers[0].capacity_contract["capacity_ratio"] is None

    # Legacy .dmem fingerprint (missing capacity_ratio key) loads cleanly onto capacity_ratio=None LM.
    legacy_lm = DABSNSequenceLM(
        vocab=19, hidden_dim=4, capacity={"mode": "sparse", "size": 8, "active_units": 2}
    ).eval()
    mem = ingest(legacy_lm, torch.randint(19, (2, 4)))
    mem.fingerprint["layer"]["capacity"].pop("capacity_ratio", None)
    save(mem, tmp_path / "legacy.dmem")
    restored_legacy = load(tmp_path / "legacy.dmem", model=legacy_lm)
    assert restored_legacy.layers[0].capacity.shape == (2, 8)
