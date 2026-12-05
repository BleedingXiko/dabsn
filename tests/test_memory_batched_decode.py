from __future__ import annotations

import pytest
import torch

import dabsn.memory as mem
from dabsn import DABSNSequenceLM


@pytest.mark.parametrize("capacity_config", [
    None,
    {"mode": "sparse", "size": 16, "active_units": 4, "activation": "swiglu", "capacity_ratio": 2.0},
])
@torch.no_grad()
def test_batched_decode_matches_independent_prompts_with_dirty_invalid_slots(capacity_config):
    torch.manual_seed(13)
    model = DABSNSequenceLM(47, 12, embedding_dim=10, state_dim=8, capacity=capacity_config).eval()
    if capacity_config is not None:
        model.backbone.layer.capacity_module.value.normal_(std=0.025)
    lengths = (1, 17, 18, 238)
    prompts = [torch.randint(0, model.vocab, (1, length)) for length in lengths]
    prefill = [mem.forward_with_memory(model, prompt, extend=True) for prompt in prompts]
    original = [memory for _, memory in prefill]
    initial_tokens = torch.cat([logits[:, -1].argmax(-1, keepdim=True) for logits, _ in prefill])
    batched = mem._BatchedDecodeState(model, original, 246)
    dirty = mem._BatchedDecodeState(model, original, 246)
    invalid = dirty.slots[None, :] >= dirty.filled[:, None]
    for index, values in enumerate(dirty.bank.values()):
        values[invalid] = (-1 if index % 2 else 1) * 1e12

    tokens = initial_tokens
    single_memories = original
    for _ in range(6):
        expected = [mem.forward_with_memory(model, ids, memory, extend=True)
                    for ids, memory in zip(tokens.split(1), single_memories)]
        expected_logits = torch.cat([logits for logits, _ in expected])
        single_memories = [memory for _, memory in expected]
        actual = batched.advance(tokens)
        torch.testing.assert_close(actual, expected_logits, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(dirty.advance(tokens), actual, atol=0, rtol=0)
        tokens = actual[:, 0].argmax(-1, keepdim=True)
        assert torch.equal(tokens, expected_logits[:, 0].argmax(-1, keepdim=True))

    snapshots = batched.unpack(6)
    assert batched.filled.tolist() == [length + 6 for length in lengths]
    assert [memory.position for memory in original] == list(lengths)
    for actual, expected in zip(snapshots, single_memories):
        assert (actual.batch_size, actual.position) == (1, expected.position)
        left, right = actual.layers[0], expected.layers[0]
        for key in mem.BANK_FIELDS:
            torch.testing.assert_close(left.bank[key], right.bank[key], atol=1e-5, rtol=1e-4)
        if capacity_config is not None:
            torch.testing.assert_close(left.capacity, right.capacity, atol=1e-5, rtol=1e-4)


def test_batched_prompt_memory_requires_room_and_independent_lanes():
    model = DABSNSequenceLM(47, 8).eval()
    short = mem.ingest(model, torch.ones((1, 3), dtype=torch.long))
    with pytest.raises(ValueError, match="longest prompt"):
        mem._BatchedDecodeState(model, [short], 3)
    both = mem.ingest(model, torch.ones((2, 3), dtype=torch.long))
    with pytest.raises(ValueError, match="one nonempty sequence"):
        mem._BatchedDecodeState(model, [both], 4)
