"""Carried-memory bank growth: in-place appends must equal ``torch.cat``.

Token-by-token extension (autoregressive decode) appends into spare capacity
instead of rebuilding every bank. The values a read sees must be exactly the
concatenated bank, including when one memory is extended twice (branches),
queried read-only in between, and saved. Bank entries match bitwise; outputs to
FP32 summation order (a read over a strided view may sum in another order:
measured <= 2e-9). A negative control (growth without
the tip check) must fail the branching comparison.
"""

import io

import torch

import dabsn.memory as mem
from dabsn.model import DABSNLayerSpec, DABSNSequenceLM

VOCAB, BATCH = 61, 2


def _model():
    torch.manual_seed(0)
    return DABSNSequenceLM(
        vocab=VOCAB, hidden_dim=16, depth=2,
        layers=[DABSNLayerSpec(hidden_dim=16, state_dim=16, read_geometry="seq")] * 2,
    ).eval()


def _ids(seed, tokens):
    return torch.randint(0, VOCAB, (BATCH, tokens), generator=torch.Generator().manual_seed(seed))


def _cat_reference(monkeypatch):
    def cat(layer, chunk, extend):
        if layer is None or not layer.bank:
            return chunk, None
        return {k: torch.cat([layer.bank[k], chunk[k]], 1) for k in mem.BANK_FIELDS}, None

    monkeypatch.setattr(mem, "_append_bank", cat)


def _decode(model, prompt, tokens):
    memory = mem.ingest(model, prompt)
    outs = []
    for t in range(tokens.shape[1]):
        logits, memory = mem.forward_with_memory(model, tokens[:, t:t + 1], memory, extend=True)
        outs.append(logits)
    return torch.cat(outs, 1), memory


def test_decode_matches_cat(monkeypatch):
    model = _model()
    prompt, tokens = _ids(1, 20), _ids(2, 90)  # 90 > 25% headroom: several regrowths
    with torch.no_grad():
        grown, memory = _decode(model, prompt, tokens)
        assert memory.layers[0]._growth is not None
        _cat_reference(monkeypatch)
        reference, ref_memory = _decode(model, prompt, tokens)
    torch.testing.assert_close(grown, reference, atol=1e-7, rtol=1e-6)
    for key in mem.BANK_FIELDS:  # layer 0 sees identical inputs: bitwise
        assert torch.equal(memory.layers[0].bank[key], ref_memory.layers[0].bank[key])
    for left, right in zip(memory.layers, ref_memory.layers):
        for key in mem.BANK_FIELDS:
            torch.testing.assert_close(left.bank[key], right.bank[key], atol=1e-7, rtol=1e-6)


def test_branches_and_queries_match_cat(monkeypatch):
    model = _model()
    prompt, a, b, q = _ids(3, 16), _ids(4, 1), _ids(5, 1), _ids(6, 3)
    with torch.no_grad():
        warm = mem.ingest(model, prompt)
        # Make the prompt memory itself a growth tip so branches share a buffer.
        prompt_tip = mem.forward_with_memory(model, a, warm, extend=True)[1]
        got = _branches_lists(model, prompt_tip, a, b, q)
        _cat_reference(monkeypatch)
        want = _branches_lists(model, prompt_tip, a, b, q)
    for x, y in zip(got, want):
        torch.testing.assert_close(x, y, atol=1e-7, rtol=1e-6)


def _branches_lists(model, base, a, b, q):
    la, ma = mem.forward_with_memory(model, a, base, extend=True)
    query, _ = mem.forward_with_memory(model, q, base)
    lb, mb = mem.forward_with_memory(model, b, base, extend=True)
    la2, _ = mem.forward_with_memory(model, a, ma, extend=True)
    lb2, _ = mem.forward_with_memory(model, b, mb, extend=True)
    return [la, query, lb, la2, lb2]


def _sibling_bank(model, prompt, a, b):
    """Branch ``a`` off a growth tip, then extend the same parent with ``b``:
    returns branch a's layer-0 bank (must still hold a's entry, not b's)."""
    warm = mem.ingest(model, prompt)
    tip = mem.forward_with_memory(model, a, warm, extend=True)[1]
    _, ma = mem.forward_with_memory(model, a, tip, extend=True)
    mem.forward_with_memory(model, b, tip, extend=True)
    return ma.layers[0].bank["write"].clone()


def test_sibling_extension_leaves_branch_intact(monkeypatch):
    model = _model()
    prompt, a, b = _ids(3, 16), _ids(4, 1), _ids(5, 1)
    with torch.no_grad():
        got = _sibling_bank(model, prompt, a, b)
        _cat_reference(monkeypatch)
        want = _sibling_bank(model, prompt, a, b)
    assert torch.equal(got, want)


def test_negative_control_without_tip_check(monkeypatch):
    model = _model()
    prompt, a, b = _ids(3, 16), _ids(4, 1), _ids(5, 1)
    with torch.no_grad():
        _cat_reference(monkeypatch)
        want = _sibling_bank(model, prompt, a, b)
        monkeypatch.undo()
        original = mem._append_bank

        def careless(layer, chunk, extend):
            if layer is not None and layer._growth is not None:
                layer._growth.filled = layer.entries  # pretend every memory is the tip
            return original(layer, chunk, extend)

        monkeypatch.setattr(mem, "_append_bank", careless)
        got = _sibling_bank(model, prompt, a, b)
    # Real growth is bitwise equal; the careless one overwrites an O(1) share of an entry.
    assert float((got - want).abs().max()) > 0.1 * float(want.abs().max())


def test_saved_memory_holds_only_its_entries():
    model = _model()
    with torch.no_grad():
        memory = mem.ingest(model, _ids(7, 12))
        memory = mem.forward_with_memory(model, _ids(8, 1), memory, extend=True)[1]
    assert memory.layers[0]._growth.capacity > memory.entries
    payload = mem._to_payload(memory)
    write = payload["layers"][0]["bank"]["write"]
    assert write.untyped_storage().nbytes() == write.numel() * write.element_size()
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    buffer.seek(0)
    restored = mem._from_payload(torch.load(buffer, weights_only=False))
    for left, right in zip(memory.layers, restored.layers):
        assert torch.equal(left.bank["write"], right.bank["write"])
