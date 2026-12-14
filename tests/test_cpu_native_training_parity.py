"""Compare native CPU loss and every parameter gradient against PyTorch.

The seq, field and hybrid reads span multiple query and bank tiles. Each
backend runs in a separate process. Perturbing one input token must change
the gradients beyond the parity tolerance.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch


def test_cpu_training_op_schemas():
    import dabsn.kernels.cpu  # noqa: F401

    for suffix, arguments in (("forward", "Tensor[] inputs"),
                              ("backward", "Tensor[] inputs, Tensor[] tape, Tensor[] grads")):
        name = "_cpu_core_training_" + suffix
        schema = getattr(torch.ops.dabsn, name).default._schema
        assert str(schema) == f"dabsn::{name}({arguments}) -> Tensor[]"


SCRIPT = textwrap.dedent('''
    import sys, torch
    import dabsn
    from dabsn import DABSNSequenceLM
    backend, geometry, path, poke = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    torch.set_num_threads(2)
    dabsn.kernels.enable(backend)
    torch.manual_seed(0)
    model = DABSNSequenceLM(61, 32, read_geometry=geometry)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        model.backbone.layer.read.induct_gain.zero_()
    ids = torch.randint(0, 61, (3, 138), generator=torch.Generator().manual_seed(1))
    if poke:
        ids[1, 7] = (ids[1, 7] + 5) % 61
    logits = model.forward_sequence(ids[:, :-1])
    if backend == "cpu":
        contract = model.backbone.layer.read.last_read_contract
        assert contract["kernel_backend"] == "cpu_native_cpp"
        assert not contract["dense_masks_materialized"]
        assert contract["max_admitted_bank"] > 128
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 61), ids[:, 1:].reshape(-1))
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    torch.save({"loss": loss.detach(), "grads": grads}, path)
''')


def _run(tmp_path: Path, backend: str, geometry: str, poke: int = 0):
    script = tmp_path / "run.py"
    script.write_text(SCRIPT)
    out = tmp_path / f"{backend}_{geometry}_{poke}.pt"
    root = Path(__file__).resolve().parents[1] / "src"
    env = {"PYTHONPATH": str(root), "PATH": "/usr/bin:/bin:/usr/local/bin"}
    import os

    env.update({k: v for k, v in os.environ.items() if k not in env})
    subprocess.run([sys.executable, str(script), backend, geometry, str(out), str(poke)],
                   check=True, env=env, timeout=900)
    return torch.load(out)


@pytest.mark.parametrize("geometry", ["seq", "field", "hybrid"])
def test_native_cpu_training_matches_reference(tmp_path, geometry):
    ref = _run(tmp_path, "reference", geometry)
    got = _run(tmp_path, "cpu", geometry)
    torch.testing.assert_close(got["loss"], ref["loss"], atol=1e-5, rtol=1e-5)
    assert set(got["grads"]) == set(ref["grads"])
    for name, value in ref["grads"].items():
        torch.testing.assert_close(got["grads"][name], value, atol=2e-5, rtol=2e-4, msg=name)
    poked = _run(tmp_path, "cpu", geometry, poke=1)
    worst = max(float((poked["grads"][n] - v).abs().max()) for n, v in got["grads"].items())
    assert worst > 1e-3
