"""CPU few-row inference read by row index (no gathered bank copies) vs the
dense admitted read: decode logits token by token, selective and full
admission; negative control (causal mask off by one) must fail."""

import pytest
import torch

import dabsn.memory as mem
from dabsn import DABSNSequenceLM
from dabsn.read import _bank_read_by_rows


def _model(window):
    torch.manual_seed(0)
    model = DABSNSequenceLM(61, 32, 1, layers="seq:32:32").eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        if window is not None:
            model.backbone.blocks[0].read.admit_window.fill_(window)
    return model


def _decode(model, monkeypatch, row_read):
    monkeypatch.setenv("DABSN_CPU_ROW_READ", "1" if row_read else "0")
    # This file checks the Python row read; the native decode read is covered
    # by test_cpu_decode_read.py.
    monkeypatch.setenv("DABSN_CPU_DECODE_READ", "0")
    g = torch.Generator().manual_seed(1)
    prompt = torch.randint(0, 61, (2, 60), generator=g)
    tokens = torch.randint(0, 61, (2, 8), generator=g)
    with torch.no_grad():
        memory = mem.ingest(model, prompt)
        outs = []
        for t in range(tokens.shape[1]):
            logits, memory = mem.forward_with_memory(model, tokens[:, t:t + 1], memory,
                                                     extend=True)
            outs.append(logits)
        query, _ = mem.forward_with_memory(model, tokens[:, :5], memory)
    backend = model.backbone.blocks[0].read._last_three_way_backend
    return torch.cat(outs, 1), query, backend


@pytest.mark.parametrize("window", [None, -2.0])
def test_cpu_row_read_matches_dense_read(window, monkeypatch):
    model = _model(window)
    got, got_q, backend = _decode(model, monkeypatch, True)
    assert backend == "cpu_row_read_infer"
    ref, ref_q, _ = _decode(model, monkeypatch, False)
    torch.testing.assert_close(got, ref, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(got_q, ref_q, atol=2e-6, rtol=2e-5)


def test_row_read_negative_control():
    g = torch.Generator().manual_seed(3)
    B, Q, N, H = 2, 3, 40, 16
    q = torch.nn.functional.normalize(torch.randn(B, Q, H, generator=g), dim=-1)
    cq = torch.randn(B, Q, 4, generator=g)
    w = torch.randn(B, N, H, generator=g)
    ck = torch.randn(B, N, 4, generator=g)
    kba = torch.randn(B, N, generator=g)
    idx = torch.arange(N).expand(B, N)
    pos = idx - (N - Q)
    valid = torch.ones(B, N, dtype=torch.bool)
    one = torch.ones(1)
    args = (q, cq, w, ck, kba, torch.tensor([4.0]), idx)
    good = _bank_read_by_rows(*args, pos, valid, one, one * 0.7, one * 0.3, one * 0.9)
    bad = _bank_read_by_rows(*args, pos - 1, valid, one, one * 0.7, one * 0.3, one * 0.9)
    assert float((good - bad).abs().max()) > 1e-3
