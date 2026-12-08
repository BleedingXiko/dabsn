import subprocess
import sys

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open

from dabsn import (
    DABSNLayerSpec,
    DABSNModel,
    DABSNSequenceLM,
    DABSNTaskModel,
    prepare_distributed_model,
    save_sharded_training_checkpoint,
    setup_distributed,
)
from dabsn.adapters import register_input_adapter, register_output_head
from dabsn.checkpoint import dabsn_config_dict, load_dabsn, save_dabsn
from dabsn.cli import main as cli_main
from dabsn.memory import PreparedDABSNMemory, forward_with_memory
from dabsn.runtime import build_training_optimizer, verify_gradients


@pytest.mark.parametrize("geometry", ["seq", "field", "hybrid"])
def test_layer_gradients_and_checkpoint(tmp_path, geometry):
    model = DABSNModel(5, 3, hidden_dim=8, read_geometry=geometry, output_adapter="token")
    x = torch.randn(2, 6, 5, requires_grad=True)
    output = model.forward_sequence(x)
    output.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(block.core.W.weight.grad is not None for block in (model.backbone.layer,))
    path = tmp_path / "model.safetensors"
    save_dabsn(model, path)
    clone = load_dabsn(path)
    assert torch.equal(model.forward_sequence(x.detach()), clone.forward_sequence(x.detach()))


@pytest.mark.parametrize("geometry", ["seq", "field", "hybrid"])
def test_outer_compiled_layer_gradients(geometry):
    model = DABSNModel(4, 3, hidden_dim=7, read_geometry=geometry, output_adapter="token")
    inputs = torch.randn(2, 6, 4, requires_grad=True)
    compiled_forward = torch.compile(
        model.forward_sequence,
        backend="aot_eager",
        dynamic=False,
    )
    compiled_forward(inputs).square().mean().backward()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    for block in (model.backbone.layer,):
        for gradient in (block.core.W.weight.grad, block.read_gain.grad):
            assert gradient is not None
            assert torch.isfinite(gradient).all()
            assert float(gradient.detach().norm()) > 0.0


def test_public_gradient_preflight():
    model = DABSNModel(4, 2, DABSNLayerSpec(6, read_geometry="seq"), output_adapter="token")
    report = verify_gradients(model, torch.randn(1, 5, 4))
    assert report and all(row["ok"] for row in report)


def test_custom_adapter_checkpoint_roundtrip(tmp_path):
    class StructuredInput(nn.Module):
        def __init__(self, raw_dim, model_dim):
            super().__init__()
            self.output_dim = model_dim
            self.fusion = nn.Sequential(
                nn.LayerNorm(raw_dim),
                nn.Linear(raw_dim, model_dim),
            )

        def forward(self, inputs):
            return self.fusion(inputs.float())

    class DistributionHead(nn.Module):
        def __init__(self, hidden_dim, out_dim):
            super().__init__()
            self.norm = nn.LayerNorm(hidden_dim)
            self.projection = nn.Linear(hidden_dim, out_dim)

        def forward(self, hidden):
            return self.projection(self.norm(hidden))

    register_input_adapter("test_structured", StructuredInput)
    register_output_head("test_distribution", DistributionHead)
    model = DABSNTaskModel(
        raw_input_dim=7,
        model_input_dim=11,
        out_dim=5,
        layer=DABSNLayerSpec(13, 9, "seq"),
        input_adapter="test_structured",
        output_adapter="test_distribution",
    )
    metadata = dabsn_config_dict(model)
    assert metadata["input_dim"] == 7
    assert metadata["adapter_dim"] == 11
    assert metadata["hidden_dim"] == 13
    assert metadata["out_dim"] == 5

    inputs = torch.randn(2, 6, 7)
    path = tmp_path / "custom.safetensors"
    save_dabsn(model, path)
    restored = load_dabsn(path)
    assert torch.equal(model.forward_sequence(inputs), restored.forward_sequence(inputs))


def test_cli_help():
    result = subprocess.run(
        [sys.executable, "-m", "dabsn.cli", "--help"], text=True, capture_output=True
    )
    assert result.returncode == 0
    choices = "{kernels,doctor,component,evaluate,infer,export}"
    assert choices in result.stdout


@pytest.mark.parametrize("command", ["train", "finetune", "pretrain"])
def test_cli_rejects_removed_training_commands(command, capsys):
    with pytest.raises(SystemExit) as error:
        cli_main([command])
    assert error.value.code == 2
    assert f"invalid choice: '{command}'" in capsys.readouterr().err


@pytest.mark.parametrize("kind", ["model", "task", "sequence_lm"])
@pytest.mark.parametrize("geometry", ["seq", "field", "hybrid"])
def test_cli_infer_full_sequence_and_selected_positions(tmp_path, kind, geometry):
    inputs = torch.randn(2, 5, 4)
    if kind == "model":
        model = DABSNModel(4, 3, hidden_dim=7, state_dim=5, read_geometry=geometry, output_adapter="token")
    elif kind == "task":
        model = DABSNTaskModel(
            4, 6, 3, hidden_dim=7, state_dim=5, read_geometry=geometry,
            input_adapter="linear", output_adapter="token",
        )
    else:
        model = DABSNSequenceLM(vocab=19, hidden_dim=7, state_dim=5, read_geometry=geometry)
        inputs = torch.randint(0, model.vocab, (2, 5))
    checkpoint = tmp_path / "model.safetensors"
    data = tmp_path / "inputs.pt"
    output = tmp_path / "outputs.pt"
    save_dabsn(model.eval(), checkpoint)
    command = [
        "infer", "--checkpoint", str(checkpoint), "--data", str(data),
        "--output", str(output), "--device", "cpu", "--backend", "reference",
    ]
    with torch.no_grad():
        expected = model.forward_sequence(inputs)
    positions_by_batch = torch.tensor([[0, 3], [2, 4]])
    for positions, reference in (
        (None, expected),
        (torch.tensor([1, 4]), expected[:, [1, 4]]),
        (positions_by_batch, expected[torch.arange(2)[:, None], positions_by_batch]),
    ):
        torch.save({"inputs": inputs, "positions": positions}, data)
        assert cli_main(command) == 0
        torch.testing.assert_close(torch.load(output, weights_only=True), reference)

    if kind != "sequence_lm" or geometry != "seq":
        torch.save({"inputs": inputs}, data)
        with pytest.raises(ValueError, match="language.model"):
            cli_main([*command, "--max-new-tokens", "2"])


@pytest.mark.parametrize("capacity", [None, {"mode": "sparse", "size": 16, "active_units": 4}])
def test_cli_infer_generates_with_prepared_memory(tmp_path, monkeypatch, capacity):
    torch.manual_seed(33)
    model = DABSNSequenceLM(vocab=19, hidden_dim=8, state_dim=6, capacity=capacity).eval()
    prompt = torch.randint(0, model.vocab, (2, 7))
    checkpoint = tmp_path / "lm.safetensors"
    data = tmp_path / "prompt.pt"
    output = tmp_path / "completion.pt"
    save_dabsn(model, checkpoint)
    torch.save({"inputs": prompt}, data)
    calls = []

    def record_memory_step(model, inputs, memory=None, **kwargs):
        calls.append((inputs.shape[1], isinstance(memory, PreparedDABSNMemory), kwargs["extend"]))
        return forward_with_memory(model, inputs, memory, **kwargs)

    monkeypatch.setattr("dabsn.cli.forward_with_memory", record_memory_step)
    command = [
        "infer", "--checkpoint", str(checkpoint), "--data", str(data),
        "--output", str(output), "--device", "cpu", "--backend", "reference",
    ]
    assert cli_main([*command, "--max-new-tokens", "5"]) == 0
    assert calls == [(7, False, True)] + [(1, True, True)] * 4
    generated = torch.load(output, weights_only=True)
    assert generated.shape == (2, 5)
    with torch.no_grad():
        reference = model.forward_sequence(torch.cat((prompt, generated[:, :-1]), dim=1))
    assert torch.equal(generated, reference[:, prompt.shape[1] - 1:].argmax(dim=-1))

    # An EOS that is the first prediction for both lanes needs no decode step.
    torch.save({"inputs": prompt[:1].repeat(2, 1)}, data)
    calls.clear()
    eos = int(generated[0, 0])
    other_stop = (eos + 1) % model.vocab
    assert cli_main([
        *command, "--max-new-tokens", "5", "--eos-token-id", str(other_stop), "--eos-token-id", str(eos),
    ]) == 0
    assert calls == [(7, False, True)]
    assert torch.equal(torch.load(output, weights_only=True), torch.full((2, 1), eos))


def test_cli_infer_generates_with_native_cpu_prepared_pages(tmp_path):
    torch.manual_seed(35)
    model = DABSNSequenceLM(vocab=23, hidden_dim=19, state_dim=11).eval()
    with torch.no_grad():
        model.backbone.layer.read.admit_window.fill_(4.0)
    prompt = torch.randint(0, model.vocab, (1, 261))
    checkpoint = tmp_path / "lm.safetensors"
    data = tmp_path / "prompt.pt"
    output = tmp_path / "completion.pt"
    save_dabsn(model, checkpoint)
    torch.save({"inputs": prompt}, data)
    program = """
import sys
import torch
from dabsn import cli
from dabsn.memory import PreparedDABSNMemory

torch.set_num_threads(2)
original = cli.forward_with_memory
hits = []

def record(model, ids, memory=None, **kwargs):
    result = original(model, ids, memory, **kwargs)
    if isinstance(memory, PreparedDABSNMemory):
        assert len(memory.layers[0].bank.pages) > 1
        read = model.backbone.layer.read
        hits.append(read.last_read_contract["kernel_backend"])
    return result

cli.forward_with_memory = record
assert cli.main(sys.argv[1:]) == 0
assert hits == ["cpu_native_prepared_decode_read"] * 4
"""
    result = subprocess.run([
        sys.executable, "-c", program, "infer", "--checkpoint", str(checkpoint),
        "--data", str(data), "--output", str(output), "--device", "cpu", "--backend", "cpu",
        "--max-new-tokens", "5",
    ], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    generated = torch.load(output, weights_only=True)
    assert generated.shape == (1, 5)
    with torch.no_grad():
        teacher_forced = model.forward_sequence(torch.cat((prompt, generated[:, :-1]), dim=1))
    assert torch.equal(generated, teacher_forced[:, prompt.shape[1] - 1:].argmax(dim=-1))


@pytest.mark.parametrize("mode", ["portable", "sharded"])
def test_cli_evaluate_infer_export_lifecycle(tmp_path, mode):
    data_path = tmp_path / "data.pt"
    inference_path = tmp_path / "inference.pt"
    export_path = tmp_path / "export.safetensors"
    inputs = torch.randn(2, 5, 4)
    torch.save({"inputs": inputs, "targets": torch.randint(0, 3, (2, 5))}, data_path)
    model = DABSNModel(4, 3, DABSNLayerSpec(6, read_geometry="seq"), output_adapter="token")
    if mode == "portable":
        checkpoint_path = tmp_path / "model.safetensors"
        save_dabsn(model, checkpoint_path)
    else:
        checkpoint_path = tmp_path / "model-training"
        state = setup_distributed("none", "cpu")
        prepared = prepare_distributed_model(model, state)
        optimizer = build_training_optimizer(prepared, lr=1e-3)
        save_sharded_training_checkpoint(prepared, optimizer, checkpoint_path, state, step=0)

    checkpoint = (
        "--checkpoint", str(checkpoint_path), "--checkpoint-mode", mode,
        "--device", "cpu", "--precision", "fp32",
    )
    commands = [
        ("evaluate", *checkpoint, "--data", str(data_path)),
        ("infer", *checkpoint, "--data", str(data_path), "--output", str(inference_path)),
        ("export", *checkpoint, "--output", str(export_path)),
    ]
    for command in commands:
        result = subprocess.run(
            [sys.executable, "-m", "dabsn.cli", *command],
            text=True,
            capture_output=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    with torch.no_grad():
        expected = model.eval().forward_sequence(inputs)
        torch.testing.assert_close(torch.load(inference_path, weights_only=True), expected)
        torch.testing.assert_close(load_dabsn(export_path).eval().forward_sequence(inputs), expected)
    with safe_open(str(export_path), framework="pt") as exported:
        assert exported.metadata()["format"] == "dabsn-model"
