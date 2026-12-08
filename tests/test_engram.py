from __future__ import annotations

import math

import pytest
import torch

from dabsn import DABSNEngram, DABSNSequenceLM, EngramConfig


def _config():
    return EngramConfig((31, 37, 41, 43), embedding_dim=5, gate_dim=7, ngram_orders=(2, 4))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_engram_hash_gather_carry_and_gradients(device):
    from dabsn.engram import _hash_rows_torch

    torch.manual_seed(14)
    module = DABSNEngram(29, 19, _config()).to(device)
    module.set_token_map(torch.arange(29) // 2)
    ids = torch.randint(0, 29, (3, 22), device=device)[:, ::2]
    prefix = module.initial_suffix(3)
    addresses = _hash_rows_torch(ids, prefix, module.token_map, module.orders, module.seeds,
                                 module.sizes, module.offsets)
    assert bool((addresses >= module.offsets).all())
    assert bool((addresses < module.offsets + module.sizes).all())
    expected = module.table(addresses).flatten(2)
    torch.testing.assert_close(module.lookup(ids), expected, rtol=0, atol=0)
    chunks = []
    for start, stop in ((0, 1), (1, 3), (3, 11)):
        chunk = ids[:, start:stop]
        chunks.append(module.lookup(chunk, prefix))
        prefix = module.advance_suffix(chunk, prefix)
    torch.testing.assert_close(torch.cat(chunks, dim=1), expected, rtol=0, atol=0)
    assert torch.equal(prefix, ids[:, -3:])
    assert prefix.untyped_storage().nbytes() == 3 * 3 * prefix.element_size()

    hidden = torch.randn(3, 11, 19, device=device, requires_grad=True)
    module(hidden, ids).square().mean().backward()
    gradient = module.table.weight.grad.coalesce()
    assert gradient.is_sparse
    assert torch.equal(gradient.indices()[0], addresses.unique())
    assert gradient.values().numel() <= addresses.numel() * module.config.embedding_dim
    assert module.query.weight.grad.abs().sum() > 0
    assert module.key_value.weight.grad.abs().sum() > 0


def test_engram_bptt_and_portable_sequence_memory(tmp_path):
    from dabsn import load_dabsn, memory, save_dabsn
    from dabsn.prepared_memory import save_prepared
    from dabsn.runtime import train_step
    from dabsn.runtime.optimizer import build_training_optimizer

    model = DABSNSequenceLM(29, 19, state_dim=11, embedding_dim=13, engram=_config()).eval()
    model.engram.set_token_map(torch.arange(29) // 2)
    with pytest.raises(ValueError, match="either Capacity or Engram"):
        DABSNSequenceLM(29, 19, engram=_config(), capacity={"mode": "dense", "size": 17})
    ids = torch.randint(0, 29, (3, 9))
    before = model.engram.table.weight.detach().clone()
    opt = build_training_optimizer(model, lr=1e-2, weight_decay=0.0)
    train_step(model, ids[:, :-1], ids[:, 1:], opt)
    assert not torch.equal(model.engram.table.weight, before)
    model.eval()
    weights = tmp_path / "engram.safetensors"
    save_dabsn(model, weights)
    restored = load_dabsn(weights).eval()
    assert restored.engram.config == model.engram.config
    torch.testing.assert_close(restored.forward_sequence(ids), model.forward_sequence(ids))

    prompt = memory.ingest(model, ids[:, :3], chunk_size=1)
    raw_path = memory.save(prompt, tmp_path / "raw.dmem")
    prepared = memory.prepare_for_inference(model, prompt, page_size=4)
    prepared_path = save_prepared(prepared, tmp_path / "prepared.dmem")
    expected = model.forward_sequence(ids)[:, 3:]
    for mem in (memory.load(raw_path, model=restored), memory.load_prepared(prepared_path, model=restored)):
        logits, carried = memory.forward_with_memory(restored, ids[:, 3:], mem, chunk_size=2, extend=True)
        torch.testing.assert_close(logits, expected, atol=2e-5, rtol=2e-5)
        assert torch.equal(carried.engram_suffix, ids[:, -3:])
        _, read_only = memory.forward_with_memory(restored, ids[:, 3:], mem, chunk_size=2, extend=False)
        assert read_only is mem
        assert torch.equal(mem.engram_suffix, ids[:, :3])


def test_engram_online_credit_updates_and_restores_lane_history():
    from dabsn import (
        initial_online_temporal_state,
        load_online_temporal_state,
        load_online_training_state,
        online_temporal_state_dict,
        online_training_state_dict,
    )
    from dabsn.runtime import train_step
    from dabsn.runtime.optimizer import build_training_optimizer
    from dabsn.temporal_credit import prepare_online_temporal_state

    model = DABSNSequenceLM(29, 13, state_dim=9, temporal_credit="online", engram=_config())
    ids = torch.randint(0, 29, (3, 7))
    state = initial_online_temporal_state(
        model, 3, stream_policy="carry_lanes", stream_ids=(0, 1, 2), device="cpu", dtype=torch.float32,
    )
    before = model.engram.table.weight.detach().clone()
    loss, state = train_step(
        model, ids[:, :-1], ids[:, 1:], build_training_optimizer(model, lr=1e-2),
        temporal_state=state, temporal_chunk_size=2, stream_ids=(0, 1, 2),
        eligibility_batch_mode="lane_grouped", eligibility_lane_group_size=2,
    )
    assert math.isfinite(loss)
    assert not torch.equal(model.engram.table.weight, before)
    assert torch.equal(state.engram_suffix, ids[:, -4:-1])
    restored = load_online_temporal_state(model, online_temporal_state_dict(state))
    assert torch.equal(restored.engram_suffix, state.engram_suffix)
    payload = online_training_state_dict(model, state)
    gradient = payload["gradients"]["engram.table.weight"]
    assert gradient.is_sparse
    model.zero_grad(set_to_none=True)
    load_online_training_state(model, payload)
    torch.testing.assert_close(model.engram.table.weight.grad.coalesce(), gradient)
    reset = prepare_online_temporal_state(model, restored, stream_ids=(0, 8, 2),
                                          stream_reset_mask=torch.tensor([False, True, False]))
    assert torch.equal(reset.engram_suffix[[0, 2]], ids[[0, 2], -4:-1])
    assert torch.equal(reset.engram_suffix[1], torch.full((3,), -1, dtype=torch.long))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_engram_graphed_decode_keeps_history():
    from dabsn import memory
    from dabsn.kernels.triton import enable_triton_kernels

    enable_triton_kernels(required=True)
    model = DABSNSequenceLM(29, 32, engram=_config()).cuda().eval()
    ids = torch.randint(0, 29, (2, 6), device="cuda")
    with torch.no_grad():
        prompt = memory.ingest(model, ids[:, :3], chunk_size=1)
        graph = memory.make_graphed_decoder(model, prompt, capacity=8)
        eager = prompt
        for t in range(3, 6):
            expected, eager = memory.forward_with_memory(model, ids[:, t:t + 1], eager, extend=True)
            torch.testing.assert_close(graph.step(ids[:, t:t + 1]), expected, atol=3e-5, rtol=3e-5)
        assert torch.equal(graph.memory().engram_suffix, ids[:, -3:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_engram_cuda_backward_memory_tracks_lookups():
    module = DABSNEngram(2048, 96, EngramConfig(65521, 32, 48)).cuda()
    ids = torch.randint(0, 2048, (8, 128), device="cuda")
    context = torch.randn(8, 128, 96, device="cuda", requires_grad=True)

    def backward():
        module(context, ids).square().mean().backward()

    backward()
    module.zero_grad(set_to_none=True)
    context.grad = None
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    backward()
    torch.cuda.synchronize()
    peak_growth = torch.cuda.max_memory_allocated() - before
    gradient = module.table.weight.grad
    assert gradient.is_sparse and gradient._nnz() <= ids.numel() * 4
    assert peak_growth < module.table.weight.nbytes // 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_engram_graphed_bptt_replays_only_current_rows():
    from copy import deepcopy

    from dabsn.kernels.capacity import finalize_capacity_gradients
    from dabsn.kernels.triton import enable_triton_kernels
    from dabsn.runtime.graph import make_graphed_train_callable

    class Sequence(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm = DABSNSequenceLM(29, 32, engram=_config())

        def forward(self, ids):
            return self.lm.forward_sequence(ids)

    enable_triton_kernels(required=True)
    model = Sequence().cuda()
    reference = deepcopy(model)
    ids = torch.arange(16, device="cuda").reshape(2, 8)
    graph = make_graphed_train_callable(model, (ids,))
    for batch in (ids, ids + 12):
        model.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        expected = reference(batch)
        actual = graph(batch)
        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
        expected.square().mean().backward()
        actual.square().mean().backward()
        finalize_capacity_gradients(model)
        assert model.lm.engram.table.weight.grad.is_sparse
        torch.testing.assert_close(
            model.lm.engram.table.weight.grad.coalesce(),
            reference.lm.engram.table.weight.grad.coalesce(),
            atol=3e-5,
            rtol=5e-3,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_engram_graphed_online_carries_suffix_and_replays_gradients():
    from copy import deepcopy

    from dabsn import initial_online_temporal_state
    from dabsn.kernels.triton import enable_triton_kernels
    from dabsn.runtime.api import _online_backward_step
    from dabsn.runtime.graph import make_graphed_online_step

    enable_triton_kernels(required=True)
    model = DABSNSequenceLM(29, 32, temporal_credit="online", engram=_config()).cuda()
    reference = deepcopy(model)
    state = initial_online_temporal_state(model, 2, stream_policy="carry_lanes", stream_ids=(0, 1),
                                          device="cuda", dtype=torch.float32)
    ids = torch.randint(0, 29, (2, 5), device="cuda")
    x, targets = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
    loss, carried, _ = _online_backward_step(reference, x, targets, temporal_state=state,
                                            temporal_chunk_size=2, stream_ids=(0, 1))
    graph = make_graphed_online_step(model, state, x[:, :2].contiguous(),
                                     targets[:, :2].contiguous(), bank_capacity=8)
    graph_loss, _ = graph.backward_step(x, targets)
    torch.testing.assert_close(graph_loss, loss, atol=2e-4, rtol=2e-4)
    assert model.engram.table.weight.grad.is_sparse
    torch.testing.assert_close(model.engram.table.weight.grad.coalesce(), reference.engram.table.weight.grad.coalesce(),
                               atol=3e-5, rtol=5e-3)
    assert torch.equal(graph.state.engram_suffix, carried.engram_suffix)
    assert torch.equal(graph.state.engram_suffix, x[:, -3:])
