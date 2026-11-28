import json

import pytest
import torch
from safetensors.torch import save_file

from dabsn import DABSNSequenceLM, inspect_dabsn, load_dabsn, save_dabsn
from dabsn.checkpoint import CHECKPOINT_FORMAT, CHECKPOINT_VERSION


@pytest.mark.parametrize("downstream", ["none", "mlp", "moe"])
def test_single_layer_checkpoint_roundtrip(tmp_path, downstream):
    options = {}
    if downstream == "mlp":
        options["mlp_ratio"] = 2.0
    elif downstream == "moe":
        options["moe"] = {"experts": 3, "top_k": 1, "inner_dim": 8,
                          "router": "switch", "balance_coefficient": 0.01}
    model = DABSNSequenceLM(31, 6, embedding_dim=7, state_dim=5,
                            capacity={"mode": "dense", "size": 8}, residual=True, **options).eval()
    inputs = torch.randint(0, 31, (2, 7))
    path = tmp_path / "model.safetensors"
    save_dabsn(model, path, extra={"step": 7})
    details = inspect_dabsn(path)
    assert details["version"] == CHECKPOINT_VERSION
    assert details["manifest"]["construction"] == "dabsn"
    assert details["manifest"]["config_digest"]
    assert details["extra"] == {"step": 7}
    restored = load_dabsn(path).eval()
    torch.testing.assert_close(restored.forward_sequence(inputs), model.forward_sequence(inputs),
                               rtol=0, atol=0)


def test_capacity_weights_allow_online_override(tmp_path):
    model = DABSNSequenceLM(23, 6, capacity={"mode": "dense", "size": 8}).eval()
    path = tmp_path / "capacity.safetensors"
    save_dabsn(model, path)
    online = load_dabsn(path, temporal_credit="online").eval()
    assert online.temporal_credit == "online"
    inputs = torch.randint(0, 23, (2, 5))
    torch.testing.assert_close(online.forward_sequence(inputs), model.forward_sequence(inputs),
                               rtol=0, atol=0)


@pytest.mark.parametrize(("saved", "loaded"), [("bptt", "online"), ("online", "bptt")])
def test_weights_only_checkpoint_can_override_temporal_credit_mode(tmp_path, saved, loaded):
    # Temporal credit is a training policy, not architecture: a bare layer
    # (no Capacity, nothing downstream) loads in either mode with equal outputs.
    model = DABSNSequenceLM(23, 6, state_dim=5, temporal_credit=saved).eval()
    path = tmp_path / "bare.safetensors"
    save_dabsn(model, path)
    assert inspect_dabsn(path)["config"]["temporal_credit"] == saved
    restored = load_dabsn(path, temporal_credit=loaded).eval()
    assert restored.temporal_credit == loaded
    inputs = torch.randint(0, 23, (2, 5))
    torch.testing.assert_close(restored.forward_sequence(inputs), model.forward_sequence(inputs),
                               rtol=0, atol=0)


def test_checkpoint_override_still_enforces_online_architecture(tmp_path):
    model = DABSNSequenceLM(23, 6, capacity={"mode": "dense", "size": 8}, mlp_ratio=2.0)
    path = tmp_path / "downstream-mlp.safetensors"
    save_dabsn(model, path)
    with pytest.raises(ValueError, match="downstream MLP and MoE require BPTT"):
        load_dabsn(path, temporal_credit="online")


@pytest.mark.parametrize("version", [1, 2])
def test_retired_checkpoint_schema_is_rejected(tmp_path, version):
    path = tmp_path / "retired.safetensors"
    save_file({"x": torch.ones(1)}, str(path),
              metadata={"format": CHECKPOINT_FORMAT, "version": str(version)})
    with pytest.raises(ValueError, match="unsupported.*version"):
        inspect_dabsn(path)


def test_adversarial_deep_metadata_is_rejected(tmp_path):
    path = tmp_path / "deep.safetensors"
    save_file(
        {"x": torch.ones(1)}, str(path),
        metadata={
            "format": CHECKPOINT_FORMAT,
            "version": str(CHECKPOINT_VERSION),
            "config": "[" * 45 + "0" + "]" * 45,
            "manifest": json.dumps({}),
        },
    )
    with pytest.raises(ValueError, match="invalid DABSN metadata"):
        inspect_dabsn(path)
