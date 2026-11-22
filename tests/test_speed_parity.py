"""Bitwise parity for speed changes that must not change results (CPU).

Each test compares the optimized path with the path it replaced, and carries a
negative control: a deliberately broken variant that the same check rejects.
"""

from __future__ import annotations

import torch

from dabsn import DABSNSequenceLM
from dabsn import memory as dmem


def _lm(capacity=None):
    torch.manual_seed(0)
    model = DABSNSequenceLM(31, 12, 2, layers="seq:12:12,seq:12:8", capacity=capacity)
    model.eval()
    return model


def _ingest_and_query(model):
    torch.manual_seed(1)
    corpus = torch.randint(0, 31, (2, 37))
    query = torch.randint(0, 31, (2, 11))
    carried = dmem.ingest(model, corpus, chunk_size=8)
    carried = dmem.ingest(model, corpus[:, :13], carried, chunk_size=5)
    logits, _ = dmem.forward_with_memory(model, query, carried, chunk_size=4)
    return logits, carried


def _assert_same(a, b):
    logits_a, mem_a = a
    logits_b, mem_b = b
    assert torch.equal(logits_a, logits_b)
    for layer_a, layer_b in zip(mem_a.layers, mem_b.layers):
        for key in layer_a.bank:
            assert torch.equal(layer_a.bank[key], layer_b.bank[key]), key
        for x, y in zip(layer_a.core + layer_a.long, layer_b.core + layer_b.long):
            assert torch.equal(x, y)


def test_ingest_bank_store_matches_concatenation(monkeypatch):
    for capacity in (None, {"enabled": True, "mode": "sparse", "size": 16, "active_units": 4}):
        model = _lm(capacity)
        stored = _ingest_and_query(model)
        monkeypatch.setattr(dmem, "_BankStore", lambda capacity: None)
        concatenated = _ingest_and_query(model)
        monkeypatch.undo()
        _assert_same(stored, concatenated)


def test_ingest_bank_store_negative_control(monkeypatch):
    model = _lm()
    reference = _ingest_and_query(model)

    class Broken(dmem._BankStore):
        def append(self, layer, chunk):
            bank = super().append(layer, chunk)
            bank["write"][:, -1].zero_()  # loses the newest write
            return bank

    monkeypatch.setattr(dmem, "_BankStore", Broken)
    broken = _ingest_and_query(model)
    try:
        _assert_same(reference, broken)
    except AssertionError:
        return
    raise AssertionError("negative control: a store that drops a write was not detected")
