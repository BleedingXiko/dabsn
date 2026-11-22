"""Fused query-bank read (rows addressed in-kernel) vs an FP64 autograd reference.

Covers carried entries (negative positions), invalid entries, the partial
gradient mode (only the current chunk's rows carry gradient), widths that take
the wide-tile configuration, and a negative control.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _reference(x, w, cq, ck, kba, scale, gains, idx, pos, valid, next_shift=1):
    """Gather the bank and run the canonical three-way seq read in FP64."""
    B, T, H = x.shape
    S = w.shape[1]
    sg, pg, ig, cg = gains
    q = F.normalize(x, dim=-1)
    rows = idx.unsqueeze(-1).expand(-1, -1, H)
    values = torch.gather(w, 1, rows)
    keys = F.normalize(values, dim=-1)
    nxt = (idx + next_shift).clamp(max=S - 1).unsqueeze(-1).expand(-1, -1, H)
    next_values = torch.gather(w, 1, nxt)
    bank_ck = torch.gather(ck, 1, idx.unsqueeze(-1).expand(-1, -1, 4))
    bank_kb = torch.gather(kba, 1, idx)
    s = scale * torch.einsum("bth,bnh->btn", q, keys) + bank_kb[:, None, :]
    p = s + cg * torch.einsum("btc,bnc->btn", cq, bank_ck)
    t = torch.arange(T, device=x.device).view(1, T, 1)
    allow = valid[:, None, :] & (pos[:, None, :] <= t)
    induct = valid[:, None, :] & (pos[:, None, :] < t)

    def read(scores, mask, vals):
        weights = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)
        return torch.einsum("btn,bnh->bth", weights, vals)

    return sg * read(s, allow, values) + pg * read(p, allow, values) + ig * read(s, induct,
                                                                                 next_values)


def _case(B, T, S, H, carried, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, T, H, generator=g)
    w = torch.randn(B, S, H, generator=g)
    cq = F.normalize(torch.randn(B, T, 4, generator=g), dim=-1)
    ck = F.normalize(torch.randn(B, S, 4, generator=g), dim=-1)
    kba = torch.randn(B, S, generator=g)
    # Bank rows 0..S-1 hold stream positions -carried..S-carried-1 relative to
    # query row 0; a random admission pattern, front-packed as the read builds it.
    member = torch.rand(B, S, generator=g) < 0.7
    order = torch.argsort(member.float(), dim=1, descending=True, stable=True)
    counts = member.sum(1)
    valid = torch.arange(S).unsqueeze(0) < counts.unsqueeze(1)
    pos = torch.gather(torch.arange(S).expand(B, S) - carried, 1, order)
    return x, w, cq, ck, kba, order, pos, valid


@pytest.mark.parametrize("H", [32, 256, 512])
@pytest.mark.parametrize("partial", [False, True])
def test_bank_read_matches_fp64_reference(H, partial):
    from dabsn.kernels.read_flash import admitted_three_way_read_bank

    torch.manual_seed(0)
    B, T, carried = 2, 24, 40
    S = carried + T
    x, w, cq, ck, kba, idx, pos, valid = _case(B, T, S, H, carried)
    scale = torch.tensor([3.0])
    gains = [torch.tensor([v]) for v in (1.0, 0.7, 0.2, 0.9)]
    leaves = [x, w, cq, ck, kba, scale, *gains]
    upstream = torch.randn(B, T, H, generator=torch.Generator().manual_seed(7))

    ref_leaves = [t.double().requires_grad_() for t in leaves]
    ref = _reference(*ref_leaves[:6], ref_leaves[6:], idx, pos, valid)
    (ref * upstream.double()).sum().backward()

    dev_leaves = [t.cuda().requires_grad_() for t in leaves]
    lo = torch.full((B,), carried, dtype=torch.int64, device="cuda") if partial else None
    out = admitted_three_way_read_bank(
        dev_leaves[0], dev_leaves[1], dev_leaves[2], dev_leaves[3], dev_leaves[4], dev_leaves[5],
        idx.cuda(), pos.cuda(), valid.cuda(), short_gain=dev_leaves[6], pad_gain=dev_leaves[7],
        induct_gain=dev_leaves[8], cocktail_gain=dev_leaves[9], grad_rows_from=lo)
    (out * upstream.cuda()).sum().backward()

    torch.testing.assert_close(out.double().cpu(), ref.detach(), atol=2e-5, rtol=2e-5)
    for index, (a, b) in enumerate(zip(dev_leaves, ref_leaves)):
        got, want = a.grad.double().cpu(), b.grad
        if index == 1 and partial:
            # Rows below the bound are carried (detached): only the chunk's rows.
            got, want = got[:, carried:], want[:, carried:]
        torch.testing.assert_close(got, want, atol=5e-5, rtol=5e-5, msg=f"leaf {index}")


def test_bank_read_negative_control():
    from dabsn.kernels.read_flash import admitted_three_way_read_bank

    B, T, carried, H = 2, 16, 20, 32
    S = carried + T
    x, w, cq, ck, kba, idx, pos, valid = _case(B, T, S, H, carried, seed=3)
    scale = torch.tensor([3.0])
    gains = [torch.tensor([v]) for v in (1.0, 0.7, 0.5, 0.9)]
    # The reference with the induction read pointed at the wrong next row.
    wrong = _reference(x.double(), w.double(), cq.double(), ck.double(), kba.double(),
                       scale.double(), [g.double() for g in gains], idx, pos, valid,
                       next_shift=2)
    out = admitted_three_way_read_bank(
        x.cuda(), w.cuda(), cq.cuda(), ck.cuda(), kba.cuda(), scale.cuda(), idx.cuda(),
        pos.cuda(), valid.cuda(), short_gain=gains[0].cuda(), pad_gain=gains[1].cuda(),
        induct_gain=gains[2].cuda(), cocktail_gain=gains[3].cuda())
    assert not torch.allclose(out.double().cpu(), wrong, atol=1e-3)
