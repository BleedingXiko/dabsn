"""Chunked-GEMM admitted read vs the framework's dense exact read (FP64, CPU).

The chunked read is plain PyTorch ops, so its math is verified here on CPU in
FP64: forward and every gradient against a direct FP64 autograd reference of the
canonical read, ``gradcheck``, and against ``dense_bmm_three_way_read_exact``
(which scores in FP32, so at FP32 tolerance), across several query blocks, seq
and field masks, invalid entries and empty rows. A negative control (the wrong
mask mode) must fail.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from dabsn.kernels.compact_admitted import dense_bmm_three_way_read_exact
from dabsn.kernels.read_chunked import _chunked_read_op, _INVALID


def _case(seed=0, B=2, T=11, N=9, H=6):
    g = torch.Generator().manual_seed(seed)
    d = torch.float64
    q = F.normalize(torch.randn(B, T, H, generator=g, dtype=d), dim=-1)
    k = F.normalize(torch.randn(B, N, H, generator=g, dtype=d), dim=-1)
    v = torch.randn(B, N, H, generator=g, dtype=d)
    vn = torch.randn(B, N, H, generator=g, dtype=d)
    cq = F.normalize(torch.randn(B, T, 4, generator=g, dtype=d), dim=-1)
    ck = F.normalize(torch.randn(B, N, 4, generator=g, dtype=d), dim=-1)
    kb = torch.randn(B, N, generator=g, dtype=d)
    idx = torch.sort(torch.randint(0, T, (B, N), generator=g), dim=1).values
    valid = torch.rand(B, N, generator=g) < 0.8
    valid[0, 0] = False
    scal = torch.tensor([2.5, 1.0, 0.7, 0.3, 0.9], dtype=d)
    return q, k, v, vn, cq, ck, kb, idx, valid, scal


def _dense(q, k, v, vn, cq, ck, kb, idx, valid, scal, mode):
    return dense_bmm_three_way_read_exact(
        q, k, v, vn, cq, ck, kb, torch.zeros_like(kb), scal[0], idx, valid, mode=mode,
        short_gain=scal[1], pad_gain=scal[2], induct_gain=scal[3], cocktail_gain=scal[4])


def _fp64(q, k, v, vn, cq, ck, kb, idx, valid, scal, mode):
    """The canonical three-way read written out directly (any dtype)."""
    T = q.shape[1]
    scale, sg, pg, ig, cg = scal[0], scal[1], scal[2], scal[3], scal[4]
    s = scale * torch.einsum("bth,bnh->btn", q, k) + kb.unsqueeze(1)
    p = s + cg * torch.einsum("btc,bnc->btn", cq, ck)
    if mode == "seq":
        t = torch.arange(T, device=q.device).view(1, T, 1)
        allow = valid.unsqueeze(1) & (idx.unsqueeze(1) <= t)
        induct = valid.unsqueeze(1) & (idx.unsqueeze(1) < t)
    else:
        allow = valid.unsqueeze(1).expand(-1, T, -1)
        induct = (valid & (idx < T - 1)).unsqueeze(1).expand(-1, T, -1)

    def read(scores, mask, values):
        weights = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
        return torch.einsum("btn,bnh->bth", torch.nan_to_num(weights, nan=0.0), values)

    return sg * read(s, allow, v) + pg * read(p, allow, v) + ig * read(s, induct, vn)


def _chunked(q, k, v, vn, cq, ck, kb, idx, valid, scal, mode):
    pos = torch.where(valid, idx, torch.full_like(idx, _INVALID))
    return _chunked_read_op(q, k, v, vn, cq, ck, kb, pos, scal, mode == "seq")[0]


@pytest.mark.parametrize("mode", ["seq", "field"])
def test_chunked_read_matches_dense_forward_and_backward(mode, monkeypatch):
    # Force several blocks along both the batch and the query rows.
    monkeypatch.setenv("DABSN_READ_CHUNK_SCORES", "1")
    monkeypatch.setenv("DABSN_READ_CHUNK_MIN_ROWS", "8")
    q, k, v, vn, cq, ck, kb, idx, valid, scal = _case(T=37)
    leaves = [t.clone().requires_grad_() for t in (q, k, v, vn, cq, ck, kb)]
    sl = scal.clone().requires_grad_()
    ref_leaves = [t.clone().requires_grad_() for t in (q, k, v, vn, cq, ck, kb)]
    rsl = scal.clone().requires_grad_()
    out = _chunked(*leaves, idx, valid, sl, mode)
    ref = _fp64(*ref_leaves, idx, valid, rsl, mode)
    torch.testing.assert_close(out, ref, atol=1e-12, rtol=1e-10)
    # The framework's dense read scores in FP32: agreement at FP32 tolerance.
    torch.testing.assert_close(out, _dense(q, k, v, vn, cq, ck, kb, idx, valid, scal, mode),
                               atol=1e-6, rtol=1e-5)
    upstream = torch.randn_like(out)
    (out * upstream).sum().backward()
    (ref * upstream).sum().backward()
    for a, b in zip(leaves + [sl], ref_leaves + [rsl]):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-10, rtol=1e-9)


@pytest.mark.parametrize("mode", ["seq", "field"])
def test_chunked_read_gradcheck(mode, monkeypatch):
    monkeypatch.setenv("DABSN_READ_CHUNK_SCORES", "1")
    monkeypatch.setenv("DABSN_READ_CHUNK_MIN_ROWS", "8")
    q, k, v, vn, cq, ck, kb, idx, valid, scal = _case(seed=3, B=2, T=19, N=7, H=4)
    pos = torch.where(valid, idx, torch.full_like(idx, _INVALID))

    def fn(q, k, v, vn, cq, ck, kb, scal):
        return _chunked_read_op(q, k, v, vn, cq, ck, kb, pos, scal, mode == "seq")[0]

    inputs = tuple(t.clone().requires_grad_() for t in (q, k, v, vn, cq, ck, kb, scal))
    assert torch.autograd.gradcheck(fn, inputs, eps=1e-6, atol=1e-9, rtol=1e-7)


def test_chunked_read_negative_control():
    q, k, v, vn, cq, ck, kb, idx, valid, scal = _case(seed=5, T=23)
    seq = _chunked(q, k, v, vn, cq, ck, kb, idx, valid, scal, "seq")
    wrong = _fp64(q, k, v, vn, cq, ck, kb, idx, valid, scal, "field")
    assert not torch.allclose(seq, wrong, atol=1e-6)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_public_chunked_read_preserves_double_precision_under_compile(device):
    from dabsn.kernels.read_chunked import admitted_three_way_read_chunked

    q, k, v, vn, cq, ck, kb, idx, valid, scal = (t.to(device) for t in _case())
    inputs = tuple(t.requires_grad_() for t in (q, k, v, vn, cq, ck, kb, scal))

    def run(q, k, v, vn, cq, ck, kb, scal):
        return admitted_three_way_read_chunked(
            q, k, v, vn, cq, ck, kb, torch.zeros_like(kb), scal[0], idx, valid, mode="seq",
            short_gain=scal[1], pad_gain=scal[2], induct_gain=scal[3], cocktail_gain=scal[4],
        )

    expected = _fp64(q, k, v, vn, cq, ck, kb, idx, valid, scal, "seq")
    actual = torch.compile(run, backend="aot_eager", fullgraph=True)(*inputs)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)
    expected_grads = torch.autograd.grad(expected.square().sum(), inputs)
    actual_grads = torch.autograd.grad(actual.square().sum(), inputs)
    for got, want in zip(actual_grads, expected_grads):
        torch.testing.assert_close(got, want, atol=1e-10, rtol=1e-9)


def _bank_case(seed=7, B=2, T=13, carried=17, H=5):
    """Raw bank of carried rows then this chunk's rows; positions relative to query 0."""
    g = torch.Generator().manual_seed(seed)
    d = torch.float64
    S = carried + T
    x = torch.randn(B, T, H, generator=g, dtype=d)
    w = torch.randn(B, S, H, generator=g, dtype=d)
    cq = F.normalize(torch.randn(B, T, 4, generator=g, dtype=d), dim=-1)
    ckb = F.normalize(torch.randn(B, S, 4, generator=g, dtype=d), dim=-1)
    kba = torch.randn(B, S, generator=g, dtype=d)
    member = torch.rand(B, S, generator=g) < 0.75
    order = torch.argsort(member.to(d), dim=1, descending=True, stable=True)
    valid = torch.arange(S).unsqueeze(0) < member.sum(1, keepdim=True)
    pos = torch.gather(torch.arange(S).expand(B, S) - carried, 1, order)
    scal = torch.tensor([2.0, 1.0, 0.6, 0.4, 0.8], dtype=d)
    return x, w, cq, ckb, kba, order, pos, valid, scal


def _bank_reference(x, w, cq, ckb, kba, order, pos, valid, scal):
    S = w.shape[1]
    rows = order.unsqueeze(-1).expand(-1, -1, w.shape[-1])
    v = torch.gather(w, 1, rows)
    vn = torch.gather(w, 1, (order + 1).clamp(max=S - 1).unsqueeze(-1).expand_as(rows))
    ck = torch.gather(ckb, 1, order.unsqueeze(-1).expand(-1, -1, 4))
    kb = torch.gather(kba, 1, order)
    return _fp64(F.normalize(x, dim=-1), F.normalize(v, dim=-1), v, vn, cq, ck, kb, pos, valid,
                 scal, "seq")


@pytest.mark.parametrize("partial", [False, True])
def test_chunked_bank_read_matches_fp64_reference(partial, monkeypatch):
    from dabsn.kernels.read_chunked import admitted_three_way_read_chunked_bank

    monkeypatch.setenv("DABSN_READ_CHUNK_SCORES", "1")
    monkeypatch.setenv("DABSN_READ_CHUNK_MIN_ROWS", "4")
    x, w, cq, ckb, kba, order, pos, valid, scal = _bank_case()
    carried = w.shape[1] - x.shape[1]
    mine = [t.clone().requires_grad_() for t in (x, w, cq, ckb, kba, scal)]
    ref = [t.clone().requires_grad_() for t in (x, w, cq, ckb, kba, scal)]
    out = admitted_three_way_read_chunked_bank(
        mine[0], mine[1], mine[2], mine[3], mine[4], mine[5][0], order, pos, valid,
        short_gain=mine[5][1], pad_gain=mine[5][2], induct_gain=mine[5][3],
        cocktail_gain=mine[5][4], grad_from_chunk=partial)
    expect = _bank_reference(ref[0], ref[1], ref[2], ref[3], ref[4], order, pos, valid, ref[5])
    torch.testing.assert_close(out, expect, atol=1e-12, rtol=1e-10)
    up = torch.randn_like(out)
    (out * up).sum().backward()
    (expect * up).sum().backward()
    for index, (a, b) in enumerate(zip(mine, ref)):
        got, want = a.grad, b.grad
        if partial and index in (1, 3):
            # Carried rows are detached in the online step: only this chunk's
            # rows of the bank write / bank cocktail must carry gradient.
            got, want = got[:, carried:], want[:, carried:]
        torch.testing.assert_close(got, want, atol=1e-10, rtol=1e-9, msg=f"leaf {index}")


def test_chunked_bank_read_gradcheck(monkeypatch):
    from dabsn.kernels.read_chunked import _chunked_bank_op

    monkeypatch.setenv("DABSN_READ_CHUNK_SCORES", "1")
    monkeypatch.setenv("DABSN_READ_CHUNK_MIN_ROWS", "4")
    x, w, cq, ckb, kba, order, pos, valid, scal = _bank_case(seed=9, B=1, T=7, carried=6, H=3)
    pos = torch.where(valid, pos, torch.full_like(pos, _INVALID))

    def fn(x, w, cq, ckb, kba, scal):
        return _chunked_bank_op(x, w, cq, ckb, kba, order, pos, scal, 0, False, False)[0]

    inputs = tuple(t.clone().requires_grad_() for t in (x, w, cq, ckb, kba, scal))
    assert torch.autograd.gradcheck(fn, inputs, eps=1e-6, atol=1e-9, rtol=1e-7)


@pytest.mark.parametrize("kind", ["tokens", "bank"])
def test_raw_chunked_reads_compile_forward_and_backward(kind):
    from dabsn.kernels.read_chunked import (
        admitted_three_way_read_chunked_bank,
        admitted_three_way_read_chunked_tokens,
    )

    x, w, cq, _, kba, order, pos, valid, scal = _bank_case(T=9, carried=0)
    inputs = [t.float().requires_grad_() for t in (x, w, cq, kba, scal)]

    def read(x, w, cocktail, bias, gains):
        kw = dict(short_gain=gains[1], pad_gain=gains[2], induct_gain=gains[3],
                  cocktail_gain=gains[4])
        if kind == "tokens":
            return admitted_three_way_read_chunked_tokens(
                x, w, cocktail, bias, gains[0], order, valid, mode="seq", **kw,
            )
        return admitted_three_way_read_chunked_bank(
            x, w, cocktail, cocktail, bias, gains[0], order, pos, valid, **kw,
        )

    expected = read(*inputs)
    actual = torch.compile(read, backend="aot_eager", fullgraph=True)(*inputs)
    torch.testing.assert_close(actual, expected)
    for got, want in zip(torch.autograd.grad(actual.square().sum(), inputs),
                         torch.autograd.grad(expected.square().sum(), inputs)):
        torch.testing.assert_close(got, want)
