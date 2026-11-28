import pytest
import torch

from dabsn import (
    CapacityConfig,
    DABSNConfig,
    DABSNModel,
    DABSNPretrainConfig,
    DABSNSequenceLM,
    initial_online_temporal_state,
)
from dabsn.runtime import build_training_optimizer, train_step


@pytest.mark.parametrize(
    "build",
    [
        lambda **kwargs: DABSNModel(4, 3, **kwargs),
        lambda **kwargs: DABSNSequenceLM(11, 4, **kwargs),
        lambda **kwargs: DABSNConfig(4, 3, **kwargs),
        lambda **kwargs: DABSNPretrainConfig(corpus_bin="unused.bin", **kwargs),
    ],
)
def test_online_architecture_is_checked_at_construction(build):
    kwargs = {"temporal_credit": "online"}
    # Capacity is optional: a bare core + read layer trains online.
    for capacity in (None, {"enabled": False}, CapacityConfig(mode="dense", size=8, enabled=False)):
        build(capacity=capacity, **kwargs)
    for downstream in ({"mlp_ratio": 2.0}, {"moe": {}}):
        with pytest.raises(ValueError, match="downstream MLP and MoE require BPTT"):
            build(**downstream, **kwargs)
    with pytest.raises(ValueError, match="downstream MLP and MoE require BPTT"):
        build(capacity=CapacityConfig(mode="dense", size=8), mlp_ratio=2.0, **kwargs)
    with pytest.raises(ValueError, match="downstream MLP and MoE require BPTT"):
        build(capacity=CapacityConfig(mode="dense", size=8), moe={}, **kwargs)


def _fresh_state(model):
    return initial_online_temporal_state(
        model, 2, device="cpu", dtype=torch.float32,
        stream_policy="reset_each_batch", stream_ids=(0, 1),
    )


def test_explicit_state_cannot_bypass_online_architecture_validation():
    supported = DABSNModel(4, 3, capacity={"mode": "dense", "size": 8}, temporal_credit="online")
    invalid = DABSNModel(4, 3, capacity={"mode": "dense", "size": 8}, mlp_ratio=2.0)
    optimizer = build_training_optimizer(invalid, lr=1e-3)
    with pytest.raises(ValueError, match="downstream MLP and MoE require BPTT"):
        train_step(invalid, torch.randn(2, 3, 4), torch.randn(2, 3, 3),
                   optimizer, temporal_state=_fresh_state(supported))


@pytest.mark.parametrize(
    ("settings", "error", "message"),
    [
        (True, TypeError, "mapping with mode and size"),
        (False, TypeError, "mapping with mode and size"),
        ({}, ValueError, "explicit mode and size"),
        ({"mode": "dense"}, ValueError, "explicit mode and size"),
        ({"size": 8}, ValueError, "explicit mode and size"),
        ({"mode": "sparse", "size": 8}, ValueError, "requires capacity.active_units"),
    ],
)
def test_capacity_settings_never_choose_an_architecture(settings, error, message):
    with pytest.raises(error, match=message):
        DABSNModel(4, 3, capacity=settings)


@pytest.mark.parametrize(
    ("settings", "active_units"),
    [
        (CapacityConfig(mode="dense", size=12), 12),
        (CapacityConfig(mode="sparse", size=12, active_units=3), 3),
    ],
)
def test_capacity_uses_requested_architecture(settings, active_units):
    model = DABSNModel(4, 3, capacity=settings, temporal_credit="online")
    capacity = model.backbone.layer.capacity_module
    assert capacity.config == settings
    assert capacity.size == 12
    assert capacity.active_units == active_units


@pytest.mark.parametrize("geometry", ["seq", "field", "hybrid"])
def test_bare_layer_without_capacity_takes_one_online_update(geometry):
    model = DABSNModel(
        4, 3, hidden_dim=5, state_dim=6, read_geometry=geometry,
        output_adapter="token", temporal_credit="online",
    )
    assert model.backbone.layer.capacity_module is None
    optimizer = build_training_optimizer(model, lr=1e-3)
    core = model.backbone.layer.core
    before = core.W.weight.detach().clone()
    _, state = train_step(
        model, torch.randn(2, 3, 4), torch.randn(2, 3, 3), optimizer,
        temporal_state=_fresh_state(model),
    )
    state.assert_checkpointable()
    layer = state.layers[0]
    assert not layer.capacity_recurrent and not layer.capacity_eligibility
    assert not torch.equal(before, core.W.weight)
    assert torch.count_nonzero(layer.core_eligibility.w_budget)


@pytest.mark.parametrize("geometry", ["seq", "field", "hybrid"])
def test_native_capacity_takes_one_online_update(geometry):
    model = DABSNModel(
        4, 3, hidden_dim=5, state_dim=6, read_geometry=geometry,
        output_adapter="token", temporal_credit="online",
        capacity=CapacityConfig(mode="dense", size=8),
    )
    optimizer = build_training_optimizer(model, lr=1e-3)
    capacity = model.backbone.layer.capacity_module
    before = capacity.value.detach().clone()
    _, state = train_step(
        model, torch.randn(2, 3, 4), torch.randn(2, 3, 3), optimizer,
        temporal_state=_fresh_state(model),
    )
    state.assert_checkpointable()
    assert model.backbone.layer.read.admit_window.grad is None
    assert not torch.equal(before, capacity.value)
    assert torch.count_nonzero(state.layers[0].capacity_eligibility["key"])
