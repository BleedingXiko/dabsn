"""Single-block composition, streaming state and local exports."""

import json

import pytest
import torch
from torch import nn

from dabsn import CapacityConfig, DABSNBlock, DABSNCapacitySubsystem, DABSNSequenceLM
from dabsn.runtime import build_training_optimizer, train_step
from dabsn.temporal_credit import initial_online_temporal_state


def test_standalone_core_and_host_read():
    from dabsn import DABSNCore, DABSNHostMemory

    core = DABSNCore(5, 7)
    read = DABSNHostMemory(5, kernels="reference")
    assert not any(isinstance(m, (DABSNCore, DABSNBlock)) for m in read.modules())
    x = torch.randn(2, 6, 5, requires_grad=True)
    trajectory, novelty, plasticity = core(x)
    assert trajectory.shape == (2, 6, 14)
    assert novelty.shape == plasticity.shape == (2, 6, 7)
    branch = read(x)
    assert branch.shape == x.shape
    for result in (trajectory, branch):
        gradient, = torch.autograd.grad(result.square().sum(), x)
        assert gradient.isfinite().all() and gradient.abs().sum() > 0


@pytest.mark.parametrize("geometry", ["seq", "field", "hybrid"])
@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_integrated_behind_matches_serial_gradients(geometry, mode):
    import copy

    cfg = CapacityConfig(mode, 8, active_units=2, capacity_ratio=0.5, placement="behind")
    block = DABSNBlock(5, 8, 7, geometry, residual=True, capacity=cfg)
    with torch.no_grad():
        block.capacity_module.value.normal_(std=0.03)
    standalone = copy.deepcopy(block.capacity_module)
    plain = DABSNBlock(5, 8, 7, geometry, residual=True)
    plain.load_state_dict({k: v for k, v in block.state_dict().items()
                           if not k.startswith("capacity_module.")})
    x = torch.randn(2, 6, 5, requires_grad=True)
    other = x.detach().clone().requires_grad_()
    expected = plain(other)
    expected = expected + standalone(expected)
    observed = block(x)
    torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    for out in (observed, expected):
        out.square().sum().backward()
    torch.testing.assert_close(x.grad, other.grad, atol=0, rtol=0)
    for name, parameter in block.named_parameters():
        ref = (standalone.get_parameter(name.removeprefix("capacity_module."))
               if name.startswith("capacity_module.") else plain.get_parameter(name))
        torch.testing.assert_close(parameter.grad, ref.grad, atol=0, rtol=0)


@pytest.mark.parametrize("prepared", [False, True])
def test_behind_memory_placement_and_pretrained(tmp_path, prepared):
    from dabsn.memory import ingest, forward_with_memory, prepare_for_inference

    cfg = dict(mode="dense", size=4, capacity_ratio=0.5)
    model = DABSNSequenceLM(31, 8, capacity={**cfg, "placement": "behind"}).eval()
    with torch.no_grad():
        model.backbone.layer.capacity_module.value.normal_(std=0.03)
    ids = torch.randint(31, (2, 7))
    memory = ingest(model, ids[:, :4], chunk_size=2)
    if prepared:
        memory = prepare_for_inference(model, memory, page_size=3)
    model.save_pretrained(tmp_path)
    restored = DABSNSequenceLM.from_pretrained(tmp_path).eval()
    actual, _ = forward_with_memory(restored, ids[:, 4:], memory, chunk_size=1)
    torch.testing.assert_close(actual, model.forward_sequence(ids)[:, 4:], rtol=2e-4, atol=2e-5)
    parallel = DABSNSequenceLM(31, 8, capacity=cfg).eval()
    with pytest.raises(ValueError, match="architecture"):
        forward_with_memory(parallel, ids[:, 4:], memory, chunk_size=1)


def test_legacy_single_block_conversion(tmp_path):
    from safetensors.torch import save_file
    from dabsn.checkpoint import migrate_dabsn_checkpoint

    original = DABSNSequenceLM(31, 8)
    source, dest = tmp_path / "old.safetensors", tmp_path / "new.safetensors"
    state = {k.replace("backbone.layer.", "backbone.blocks.0."): v
             for k, v in original.state_dict().items()}
    cfg = dict(model_kind="sequence_lm", vocab=31, hidden_dim=8, state_dim=None,
               grad_checkpoint=False, tie_embeddings=False, residual=False, depth=1,
               mlp_ratio=None, mlp_middle_depth=0, mlp_depth_index=0, temporal_credit="bptt",
               layers=[dict(hidden_dim=8, state_dim=None, read_geometry="seq")])
    node = dict(component_id="dabsn.0", provider_key="dabsn:block", provider_distribution="dabsn",
                component_abi_version=2, config_schema_version=1,
                config=dict(input_dim=8, hidden_dim=8, state_dim=8, read_geometry="seq", residual=False))
    manifest = dict(format="dabsn-model", schema_version=2, construction="legacy-wrapper",
                    graph=[node], dabsn_memory_owners=["dabsn.0"], tied_tensors={},
                    parameter_namespace_map={k: k for k in state})
    save_file(state, str(source), metadata=dict(format="dabsn-model", version="2",
              config=json.dumps(cfg), shared="{}", manifest=json.dumps(manifest)))
    before = source.read_bytes()
    migrate_dabsn_checkpoint(source, dest)
    restored = DABSNSequenceLM.from_pretrained(dest)
    assert source.read_bytes() == before
    torch.testing.assert_close(original.state_dict(), restored.state_dict(), rtol=0, atol=0)
    with pytest.raises(FileExistsError):
        migrate_dabsn_checkpoint(source, dest)


def test_custom_online_block_and_sharding():
    from dabsn.distributed import _component_fsdp_boundaries

    class CustomOnline(nn.Module):
        def __init__(self):
            super().__init__()
            self.world = DABSNBlock(5, 8, 7, "seq")

        def forward_sequence_online(self, x, temporal_state, *, with_terms=False):
            return self.world(x, temporal_state=temporal_state, with_terms=with_terms)

    model = CustomOnline()
    assert _component_fsdp_boundaries(model) == (model.world,)
    options = dict(device="cpu", dtype=torch.float32, stream_policy="reset_each_batch",
                   stream_ids=(0, 1))
    state = initial_online_temporal_state(model, 2, **options)
    loss, completed = train_step(
        model, torch.randn(2, 6, 5), torch.randn(2, 6, 8),
        build_training_optimizer(model, lr=1e-3), temporal_state=state, temporal_chunk_size=2,
    )
    assert torch.isfinite(torch.tensor(loss))
    completed.assert_checkpointable()
    assert completed.chunk_position == 3
    model.extra = DABSNCapacitySubsystem(8, 8, CapacityConfig(mode="dense", size=4))
    with pytest.raises(ValueError, match="cross-chunk"):
        initial_online_temporal_state(model, 2, **options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_relu2_large_index():
    from dabsn.kernels.grouped_gemm import fused_relu2, _HAS_TRITON
    if not _HAS_TRITON or torch.cuda.mem_get_info()[0] < 15 * 2**30:
        pytest.skip("requires Triton and 15 GiB free")
    boundary = 2**31
    x = torch.full((boundary + 17,), 2., device="cuda", dtype=torch.float16)
    x[boundary - 1] = -2.
    x[boundary] = 3.
    y = fused_relu2(x.requires_grad_())
    assert "FusedReLU2" in type(y.grad_fn).__name__
    dx, = torch.autograd.grad(y, x, x.detach())
    positions = [0, boundary - 1, boundary, boundary + 1, boundary + 16]
    assert y[positions].tolist() == [4., 0., 9., 4., 4.]
    assert dx[positions].tolist() == [8., 0., 18., 8., 8.]


@pytest.mark.parametrize("mode", ["dense", "sparse"])
@pytest.mark.parametrize("activation", ["tanh", "bounded_gate", "swiglu"])
def test_standalone_capacity_behind(mode, activation):
    block = DABSNBlock(5, 8, 7, "seq", residual=True)
    capacity = DABSNCapacitySubsystem(
        8, 8, CapacityConfig(mode=mode, size=8, active_units=2, capacity_ratio=1.5,
                             activation=activation),
    )
    with torch.no_grad():
        capacity.value.normal_(std=0.02)
    x = torch.randn(2, 6, 5, requires_grad=True)
    h = block(x)
    branch, state = capacity(h, return_state=True)
    reference, expected = capacity.forward_sequence(h, return_state=True)
    torch.testing.assert_close(branch, reference, rtol=0, atol=0)
    torch.testing.assert_close(state, expected, rtol=0, atol=0)
    first, carry = capacity(h[:, :3], return_state=True)
    last, final = capacity(h[:, 3:], carry, return_state=True)
    torch.testing.assert_close(torch.cat([first, last], 1), branch)
    torch.testing.assert_close(final, state)
    # Test the branch alone so the residual cannot conceal a detached input.
    branch.square().mean().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert block.core.W.weight.grad is not None


@pytest.mark.parametrize("tied", [False, True])
def test_local_pretrained_directory(tmp_path, tied):
    model = DABSNSequenceLM(31, 8, state_dim=5, tie_embeddings=tied, mlp_ratio=2.0)
    model.save_pretrained(tmp_path)
    ids = torch.randint(31, (2, 7))
    for source in (tmp_path, tmp_path / "model.safetensors"):
        loaded = DABSNSequenceLM.from_pretrained(source)
        assert (loaded.embed.weight is loaded.readout.weight) == tied
        torch.testing.assert_close(loaded.forward_sequence(ids), model.forward_sequence(ids),
                                   rtol=0, atol=0)
    with pytest.raises(FileExistsError):
        model.save_pretrained(tmp_path)
    path = tmp_path / "config.json"
    config = json.loads(path.read_text())
    config["vocab"] += 1
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="disagrees"):
        DABSNSequenceLM.from_pretrained(tmp_path)


class CustomLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(31, 5)
        self.world = DABSNBlock(5, 8, 7, "seq", residual=True)
        self.transform = nn.Sequential(nn.Linear(8, 13), nn.SiLU(), nn.Linear(13, 8))
        self.head = nn.Linear(8, 31)

    def forward(self, ids):
        return self.head(self.transform(self.world(self.embedding(ids))))

    def dabsn_checkpoint_config(self):
        return {"architecture": "custom-lm-v1", "vocab": 31, "geometry": self.world.read_geometry}


def test_custom_resume_next_update(tmp_path):
    from dabsn.distributed import (
        load_sharded_training_checkpoint, prepare_distributed_module,
        save_sharded_training_checkpoint, setup_distributed,
    )
    state = setup_distributed("none", "cpu")
    ids = torch.randint(31, (2, 7))
    model = prepare_distributed_module(CustomLM(), state)
    optimizer = build_training_optimizer(model, lr=1e-3)
    train_step(model, ids, ids.roll(-1, 1), optimizer)
    path = tmp_path / "checkpoint"
    save_sharded_training_checkpoint(model, optimizer, path, state, step=1)
    restored = prepare_distributed_module(CustomLM(), state)
    other = build_training_optimizer(restored, lr=1e-3)
    restored.body.world.read_geometry = "field"
    with pytest.raises(ValueError, match="configuration mismatch"):
        load_sharded_training_checkpoint(restored, other, path, state)
    restored.body.world.read_geometry = "seq"
    load_sharded_training_checkpoint(restored, other, path, state)
    for net, opt in ((model, optimizer), (restored, other)):
        train_step(net, ids, ids.roll(1, 1), opt)
    for a, b in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_online_credit_rejects_behind_and_keeps_parallel(mode):
    options = dict(stream_policy="carry_lanes", stream_ids=(7,), device="cpu", dtype=torch.float32)
    behind = CapacityConfig(mode, 2, active_units=2, placement="behind")
    with pytest.raises(ValueError, match="requires BPTT"):
        DABSNSequenceLM(31, 8, capacity=behind, temporal_credit="online")
    with pytest.raises(ValueError, match="requires BPTT"):
        initial_online_temporal_state(DABSNBlock(3, 4, 5, "seq", capacity=behind), 1, **options)
    block = DABSNBlock(3, 4, 5, "seq", capacity=CapacityConfig(mode, 2, active_units=2))
    state = initial_online_temporal_state(block, 1, **options)
    y, pending = block(torch.randn(1, 2, 3), temporal_state=state)
    y.sum().backward()
    assert y.isfinite().all()
    assert any(p.grad is not None for p in block.capacity_module.parameters())


def test_custom_training_and_weights(tmp_path):
    model = CustomLM()
    ids = torch.randint(31, (2, 7))
    before = model.world.core.W.weight.detach().clone()
    train_step(model, ids, ids.roll(-1, 1), build_training_optimizer(model, lr=1e-3))
    assert not torch.equal(before, model.world.core.W.weight)
    path = tmp_path / "weights.pt"
    torch.save(model.state_dict(), path)
    restored = CustomLM()
    restored.load_state_dict(torch.load(path, weights_only=True))
    torch.testing.assert_close(model(ids), restored(ids), atol=0, rtol=0)


def test_custom_loss_inside_wrapped_forward(monkeypatch):
    from dabsn.runtime import chunked_linear_cross_entropy, prepare_distributed_module, setup_distributed
    monkeypatch.delenv("DABSN_LOSS_CHUNK_SCORES", raising=False)

    class WithLoss(CustomLM):
        def forward(self, batch):
            ids, targets = batch
            h = self.transform(self.world(self.embedding(ids)))
            return chunked_linear_cross_entropy(h, self.head.weight, self.head.bias, targets,
                                                chunk_budget=62)

    model = WithLoss()
    ids = torch.randint(31, (2, 7))
    targets = ids.roll(-1, 1)
    targets[0, 1] = -100
    wrapped = prepare_distributed_module(model, setup_distributed("none", "cpu"))
    loss = wrapped((ids, targets))
    assert "ChunkedLinearCrossEntropy" in type(loss.grad_fn).__name__
    reference = nn.functional.cross_entropy(CustomLM.forward(model, ids).flatten(0, 1), targets.flatten())
    torch.testing.assert_close(loss, reference)
    params = tuple(model.parameters())
    actual = torch.autograd.grad(loss, params, allow_unused=True)
    expected = torch.autograd.grad(reference, params, allow_unused=True)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
