"""CUDA checks for the chunked-GEMM read and its 16-bit GEMM.

* ``bmm16``: 16-bit operands, FP32 accumulation and FP32 result -- equal to an
  FP32 matmul of the rounded operands (to FP32 summation order), incl. strided
  (transposed) views and accumulate/alpha.
* chunked read, FP32 operands: same values and gradients as the fused token
  read (FP32 rounding only).
* chunked read, bf16 autocast: same values and gradients as the fused read at
  the bf16 operand tolerance; negative control (wrong mask) fails.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("h", [63, 257, 2048, 8192])
@pytest.mark.parametrize("choice", ["four", "eight"])
def test_bank_row_vjp(monkeypatch, h, choice):
    from dabsn.kernels import autotune, read_chunk_glue as glue, read_chunked as rc

    monkeypatch.setattr(autotune, "choose", lambda *_: choice)
    x = torch.randn(2, 7, h + 1, device="cuda")[..., :h]
    w = torch.randn(2, 19, h, device="cuda")
    x[:, 0] = 0
    w[:, 13] = 0
    rows = torch.arange(19, device="cuda").repeat(2, 1)[:, 12:]
    dq, dk, dv = torch.randn(3, 2, 7, h, device="cuda")
    expected = rc._normalize_backward(x, dq), rc._normalize_backward(w[:, 12:], dk) + dv
    got = glue.bank_row_vjp(x, dq, w, rows, dk, dv, lambda: pytest.fail("fallback"))
    torch.testing.assert_close(got, expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("h", [63, 257, 5120])
def test_fused_scatter_tail(monkeypatch, h):
    from dabsn.kernels import autotune, read_chunk_glue as glue
    monkeypatch.setattr(autotune, "choose", lambda *_: "fused")
    rows = torch.tensor([[0, 90, 91, 92, 92, 95, 96], [1, 5, 91, 94, 95, 96, 96]],
                        device="cuda")[:, 1:]
    key, nxt = torch.randn(2, 2, 6, h, device="cuda")
    ref = key.new_zeros((2, 97, h))
    ref.scatter_add_(1, rows[..., None].expand_as(key), key)
    ref.scatter_add_(1, (rows + 1).clamp_max(96)[..., None].expand_as(key), nxt)
    got = glue.scatter_tail(rows, key, nxt, 97, 5, lambda: pytest.fail("fallback"))
    torch.testing.assert_close(got, ref[:, -5:], atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize("budget", ["4096", "1048576"])
def test_appended_write_cuda(monkeypatch, amp, budget):
    from dabsn.kernels import read_chunked as rc

    monkeypatch.setenv("DABSN_READ_CHUNK_SCORES", budget)
    monkeypatch.setenv("DABSN_READ_CHUNK_MIN_ROWS", "4")
    torch.manual_seed(41)
    b, t, n, h = 3, 17, 513, 64
    def leaf(*shape):
        return torch.randn(*shape, device="cuda", requires_grad=True)

    x, tail, history = leaf(b, t, h), leaf(b, t, h), leaf(b, n - t, h).detach()
    cq, ck, kb, scal = leaf(b, t, 4), leaf(b, n, 4), leaf(b, n), leaf(5)
    order = torch.arange(n, device="cuda").expand(b, -1).contiguous()
    valid = order < torch.tensor([n, n - 3, n - t], device="cuda")[:, None]
    up = torch.randn_like(x)

    def evaluate(compact):
        with torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported()
                            else torch.float16, enabled=amp):
            y = rc.admitted_three_way_read_chunked_bank(
                x, torch.cat((history, tail), 1), cq, ck, kb, scal[0], order, order - (n - t),
                valid, short_gain=scal[1], pad_gain=scal[2], induct_gain=scal[3],
                cocktail_gain=scal[4], grad_from_chunk=True,
                appended_write=tail if compact else None)
        return y, torch.autograd.grad(y, (x, tail, cq, ck, kb, scal), up)

    torch.testing.assert_close(evaluate(True), evaluate(False), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("partial", [True, False])
@pytest.mark.parametrize("budget", ["1048576", "10000", "4096"])
def test_bank_backward_uses_forward_bounds(monkeypatch, partial, budget):
    from dabsn.kernels import read_chunked as rc

    monkeypatch.setenv("DABSN_READ_CHUNK_SCORES", budget)
    monkeypatch.setenv("DABSN_READ_CHUNK_MIN_ROWS", "4")
    torch.manual_seed(37)
    b, t, n, h = 3, 17, 513, 64
    def leaf(*shape):
        return torch.randn(*shape, device="cuda", requires_grad=True)

    x, w = leaf(b, t, h), leaf(b, n, h)
    cq, ck, kb, scal = leaf(b, t, 4), leaf(b, n, 4), leaf(b, n), leaf(5)
    order = torch.arange(n, device="cuda").expand(b, -1).contiguous()
    pos = order - (n - t)
    valid = order < torch.tensor([n - 2, n - 3, n - 4], device="cuda")[:, None]
    upstream = torch.randn_like(x)
    inputs = (x, w, cq, ck, kb, scal)

    def evaluate(check_backward=False):
        y = rc.admitted_three_way_read_chunked_bank(
            x, w, cq, ck, kb, scal[0], order, pos, valid, short_gain=scal[1],
            pad_gain=scal[2], induct_gain=scal[3], cocktail_gain=scal[4],
            grad_from_chunk=partial)
        if check_backward:
            monkeypatch.setattr(torch, "searchsorted", unexpected_scan)
        return y, torch.autograd.grad(y, inputs, upstream)

    with monkeypatch.context() as control:
        # The same visible width, with backward left to discover its own bounds.
        control.setattr(rc, "_bank_tile_plan", lambda *_: (n - 2, None))
        expected = evaluate()

    def unexpected_scan(*args, **kwargs):
        raise AssertionError("unexpected second visibility search")

    torch.testing.assert_close(evaluate(True), expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("n", [128, 193, 256])
@pytest.mark.parametrize("choice", ["single", "double"])
def test_read_tile_against_double_precision(monkeypatch, n, choice):
    from dabsn.kernels import autotune, read_chunk_glue as glue

    torch.manual_seed(123)
    b, r = 4, 4096
    def rand(*shape):
        return torch.randn(b, *shape, device="cuda")
    raw, u, un = (rand(r, n) for _ in range(3))
    pos = torch.arange(n, device="cuda", dtype=torch.int32).repeat(b, 1)
    pos[:, -1] = 1 << 30
    kb, cq, ck, scal = rand(n), rand(r, 4), rand(n, 4), rand(5)[0]
    qs, ks = rand(r), rand(n)
    scale, sg, pg, ig, cg = scal.double()
    norm = raw.double() * qs.double().unsqueeze(2) * ks.double().unsqueeze(1)
    score = norm * scale + kb.double().unsqueeze(1)
    cc = cq.double() @ ck.double().transpose(1, 2)
    t = torch.arange(r, device="cuda")[None, :, None]
    def weights(x, allowed):
        return x.masked_fill(~allowed, -torch.inf).softmax(-1).nan_to_num()
    ws = weights(score, pos[:, None] <= t)
    wp = weights(score + cg * cc, pos[:, None] <= t)
    wi = weights(score, pos[:, None] < t)
    es, ep, ei = ((w * v).sum(-1) for w, v in ((ws, u), (wp, u), (wi, un)))
    gp = pg * wp * (u - ep.unsqueeze(2))
    g = sg * ws * (u - es.unsqueeze(2)) + gp + ig * wi * (un - ei.unsqueeze(2))
    rows = torch.cat((torch.stack((es, ep, ei, (g * norm).sum(-1), (gp * cc).sum(-1)), 1),
                      (cg * (gp @ ck.double())).transpose(1, 2)), 1)
    expected = (g * ks[:, None], g * qs[:, :, None], sg * ws + pg * wp, ig * wi,
                rows, g.sum(1), (g * norm).sum(1), gp.transpose(1, 2) @ cq.double())
    monkeypatch.setattr(glue, "_tiles", lambda *_: (16, 128, 1))
    def select(key, device, candidates):
        assert key[0] == ("read_wide_single" if n > 128 else "read_single_tile")
        assert choice in candidates
        return choice
    monkeypatch.setattr(autotune, "choose", select)
    args = (kb, cq, ck, pos, scal)
    lse = glue.forward_glue(raw, *args, 0, r, True, qs=qs, ks=ks)[2]
    actual = glue.backward_glue(raw, u, un, *args, lse, 0, r, True, qs=qs, ks=ks)
    errors = [float((a.double()-z).abs().max()/z.abs().max().clamp_min(1.0))
              for a, z in zip(actual, expected)]
    print(choice, errors)
    assert max(errors) < 1e-5


@pytest.mark.parametrize("seq", [True, False])
@pytest.mark.parametrize("norms", [True, False])
def test_single_tile_glue_cuda(seq, norms, monkeypatch):
    from dabsn.kernels import autotune, read_chunk_glue as glue
    torch.manual_seed(73)
    b, r, n = 2, 13, 67
    def rand(*shape):
        return torch.randn(b, *shape, device="cuda")
    raw, u, un = (rand(r, n) for _ in range(3))
    pos = torch.arange(n, device="cuda", dtype=torch.int32).repeat(b, 1)
    pos[0].fill_(1 << 30)
    args = (rand(n), rand(r, 4), rand(n, 4), pos, rand(5)[0])
    scales = dict(qs=rand(r), ks=rand(n)) if norms else {}
    def run(choice):
        monkeypatch.setattr(autotune, "choose", lambda *_: choice)
        f = glue.forward_glue(raw, *args, 0, r, seq, **scales)
        return f, glue.backward_glue(raw, u, un, *args, f[-1], 0, r, seq, **scales)
    torch.testing.assert_close(run("single"), run("double"), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("h", [127, 512, 4096, 8192])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_normalized_bank_gather(h, dtype, monkeypatch):
    from dabsn.kernels.read_chunked import _bank_operands

    torch.manual_seed(73)
    x = torch.randn(2, 5, h, device="cuda")
    w = torch.randn(2, 21, h, device="cuda")
    w[:, 3].zero_()
    idx = torch.tensor([[3, 5, 5, 20], [7, 3, 0, 19]], device="cuda")
    ck = torch.randn(2, 21, 4, device="cuda")
    kb = torch.randn(2, 21, device="cuda")
    monkeypatch.setenv("DABSN_READ_CHUNK_GATHER", "0")
    ref = _bank_operands(x, w, ck, kb, idx, dtype)
    monkeypatch.delenv("DABSN_READ_CHUNK_GATHER")
    got = _bank_operands(x, w, ck, kb, idx, dtype)
    for i, (a, b) in enumerate(zip(got, ref)):
        torch.testing.assert_close(a, b, rtol=torch.finfo(dtype).eps if i == 1 else 0, atol=0)


@pytest.fixture(autouse=True)
def _ieee():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


@pytest.mark.parametrize("op", [torch.bfloat16, torch.float16])
def test_bmm16_matches_fp32_of_rounded_operands(op):
    from dabsn.kernels.bmm16 import bmm16

    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(3, 70, 90, device="cuda", generator=g)
    b = torch.randn(3, 45, 90, device="cuda", generator=g).transpose(1, 2)  # strided
    ref = torch.bmm(a.to(op).float(), b.to(op).float())
    torch.testing.assert_close(bmm16(a, b, op_dtype=op), ref, atol=1e-4, rtol=1e-5)
    out = torch.randn(3, 70, 45, device="cuda", generator=g)
    expect = out + 0.5 * ref
    bmm16(a, b, op_dtype=op, out=out, accumulate=True, alpha=0.5)
    torch.testing.assert_close(out, expect, atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize("op", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(3, 70, 90, 45), (2, 256, 512, 300), (5, 130, 2048, 129)])
def test_bmm16_size_rule_and_cublas_paths(op, shape, monkeypatch):
    """Every route bmm16 takes -- cuBLAS for 16-bit operands, the large and
    small Triton tiles, accumulate -- equals the FP32 product of the rounded
    operands to FP32 summation order; DABSN_BMM16_CUBLAS=0 forces Triton."""
    from dabsn.kernels.bmm16 import bmm16

    Bt, M, K, N = shape
    g = torch.Generator(device="cuda").manual_seed(2)
    a32 = torch.randn(Bt, M, K, device="cuda", generator=g)
    b32 = torch.randn(Bt, N, K, device="cuda", generator=g).transpose(1, 2)
    ref = torch.bmm(a32.to(op).float(), b32.to(op).float())
    tol = dict(atol=2e-3, rtol=1e-4)
    for cublas in ("1", "0"):
        monkeypatch.setenv("DABSN_BMM16_CUBLAS", cublas)
        torch.testing.assert_close(bmm16(a32.to(op), b32.to(op), op_dtype=op), ref, **tol)
        torch.testing.assert_close(bmm16(a32, b32, op_dtype=op), ref, **tol)
        out = torch.ones(Bt, M, N, device="cuda")
        bmm16(a32, b32.to(op), op_dtype=op, out=out, accumulate=True)
        torch.testing.assert_close(out, ref + 1.0, **tol)


def test_bmm16_tile_fallback(monkeypatch):
    """A tile the GPU cannot fit falls back to the default tile, once."""
    import dabsn.kernels.bmm16 as m

    monkeypatch.setenv("DABSN_AUTOTUNE", "0")
    monkeypatch.setattr(m, "_TILE_FAILED", set())
    original = m._bmm16_kernel
    calls = []

    class Refuse:
        def __getitem__(self, grid):
            def launch(*args, BM, **kwargs):
                calls.append(BM)
                if BM == 128:
                    raise RuntimeError("out of resources: shared memory")
                return original[grid](*args, BM=BM, **kwargs)
            return launch

    monkeypatch.setattr(m, "_bmm16_kernel", Refuse())
    a = torch.randn(2, 256, 512, device="cuda")
    b = torch.randn(2, 512, 300, device="cuda")
    ref = torch.bmm(a.bfloat16().float(), b.bfloat16().float())
    torch.testing.assert_close(m.bmm16(a, b, op_dtype=torch.bfloat16), ref, atol=2e-3, rtol=1e-4)
    torch.testing.assert_close(m.bmm16(a, b, op_dtype=torch.bfloat16), ref, atol=2e-3, rtol=1e-4)
    assert calls == [128, 64, 64]


def _inputs(B, T, H, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, T, H, generator=g).cuda().requires_grad_()
    w = torch.randn(B, T, H, generator=g).cuda().requires_grad_()
    cock = F.normalize(torch.randn(B, T, 4, generator=g), dim=-1).cuda().requires_grad_()
    kba = torch.randn(B, T, generator=g).cuda().requires_grad_()
    scale = torch.tensor([4.0], device="cuda", requires_grad=True)
    gains = [torch.tensor([v], device="cuda", requires_grad=True) for v in (1.0, 0.7, 0.3, 0.9)]
    member = torch.rand(B, T, generator=g) < 0.7
    order = torch.argsort(member.float(), dim=1, descending=True, stable=True).cuda()
    valid = (torch.arange(T).unsqueeze(0) < member.sum(1, keepdim=True)).cuda()
    return x, w, cock, kba, scale, gains, order, valid


def _flash(x, w, cock, kba, scale, gains, idx, valid, mode):
    from dabsn.kernels.read_flash import admitted_three_way_read_tokens

    return admitted_three_way_read_tokens(x, w, cock, kba, scale, idx, valid, mode=mode,
                                          short_gain=gains[0], pad_gain=gains[1],
                                          induct_gain=gains[2], cocktail_gain=gains[3])


def _chunked(x, w, cock, kba, scale, gains, idx, valid, mode):
    from dabsn.kernels.read_chunked import admitted_three_way_read_chunked

    T = x.shape[1]
    rows = idx.unsqueeze(-1).expand(-1, -1, x.shape[-1])
    values = torch.gather(w, 1, rows)
    nxt = torch.gather(w, 1, (idx + 1).clamp(max=T - 1).unsqueeze(-1).expand_as(rows))
    ck = torch.gather(cock, 1, idx.unsqueeze(-1).expand(-1, -1, 4))
    kb = torch.gather(kba, 1, idx)
    return admitted_three_way_read_chunked(
        F.normalize(x, dim=-1), F.normalize(values, dim=-1), values, nxt, cock, ck, kb,
        torch.zeros_like(kb), scale, idx, valid, mode=mode, short_gain=gains[0],
        pad_gain=gains[1], induct_gain=gains[2], cocktail_gain=gains[3])


def _run(fn, tensors, up, autocast):
    leaves = [t.detach().clone().requires_grad_() for t in tensors[:5]]
    gains = [t.detach().clone().requires_grad_() for t in tensors[5]]
    ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if autocast
           else torch.autocast("cuda", enabled=False))
    with ctx:
        out = fn(*leaves, gains, *tensors[6:])
    (out.float() * up).sum().backward()
    return out.float(), [t.grad for t in leaves + gains]


@pytest.mark.parametrize("mode", ["seq", "field"])
@pytest.mark.parametrize("autocast", [False, True])
def test_chunked_read_matches_fused_read(mode, autocast, monkeypatch):
    monkeypatch.setenv("DABSN_READ_CHUNK_SCORES", "4096")  # several query blocks
    B, T, H = 2, 96, 64
    x, w, cock, kba, scale, gains, idx, valid = _inputs(B, T, H)
    up = torch.randn(B, T, H, generator=torch.Generator().manual_seed(5)).cuda()
    tensors = (x, w, cock, kba, scale, gains, idx, valid, mode)
    out_f, grads_f = _run(_flash, tensors, up, autocast)
    out_c, grads_c = _run(_chunked, tensors, up, autocast)
    tol = dict(atol=3e-2, rtol=3e-2) if autocast else dict(atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(out_c, out_f, **tol)
    # Scalar gradients (scale, gains) are sums over B*T*N terms with heavy
    # cancellation: bounded against the scalar-gradient scale, the standard of
    # test_read_flash_cuda.py (2**-5 in bf16, 2e-5 in FP32).
    scalars = [b.float() for b in grads_f if b.numel() == 1]
    scalar_scale = max(float(s.abs()) for s in scalars)
    bound = (2 ** -5 if autocast else 2e-5) * scalar_scale
    for index, (a, b) in enumerate(zip(grads_c, grads_f)):
        if b.numel() == 1:
            assert float((a.float() - b.float()).abs()) < bound, (index, float(a), float(b))
        else:
            torch.testing.assert_close(a.float(), b.float(), **tol, msg=f"grad {index}")


def test_chunked_read_negative_control():
    B, T, H = 2, 64, 32
    x, w, cock, kba, scale, gains, idx, valid = _inputs(B, T, H, seed=2)
    with torch.no_grad():
        seq = _chunked(x, w, cock, kba, scale, gains, idx, valid, "seq")
        field = _flash(x, w, cock, kba, scale, gains, idx, valid, "field")
    assert not torch.allclose(seq, field, atol=1e-3)


def test_online_growing_bank_chunked_matches_fused(monkeypatch):
    """Online stream at H=512 (FP32): the growing bank read by the chunked bank
    op (chunk-only key/value gradients) vs the same stream on the fused path."""
    import dabsn.kernels as kernels
    from dabsn import DABSNSequenceLM
    from dabsn.kernels import capacity as capacity_kernels
    from dabsn.runtime.api import _online_backward_step
    from dabsn.temporal_credit import initial_online_temporal_state

    previous = (kernels._ACTIVE_BACKEND, capacity_kernels._BACKEND)
    kernels._ACTIVE_BACKEND = "reference"  # another test may have selected cpu
    kernels.enable("cuda")
    try:
        torch.manual_seed(0)
        model = DABSNSequenceLM(64, 512, temporal_credit="online").cuda()
        data = torch.randint(0, 64, (2, 97), generator=torch.Generator().manual_seed(1)).cuda()

        def run(chunked: str):
            monkeypatch.setenv("DABSN_READ_CHUNKED", chunked)
            monkeypatch.setenv("DABSN_READ_CHUNKED_MIN_PAIRS", "1")
            model.zero_grad(set_to_none=True)
            state = initial_online_temporal_state(
                model, 2, stream_policy="reset_each_batch", stream_ids=(0, 1), device="cuda",
                dtype=torch.float32, temporal_chunk_size=32)
            loss, _, result = _online_backward_step(model, data[:, :-1], data[:, 1:],
                                                    temporal_state=state, temporal_chunk_size=32,
                                                    stream_ids=(0, 1))
            backend = model.backbone.layer.read._last_three_way_backend
            grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            return float(loss), result.value.clone(), grads, backend

        loss_c, out_c, grads_c, backend_c = run("1")
        loss_f, out_f, grads_f, backend_f = run("0")
        assert backend_c == "chunked_gemm_bank_trainable", backend_c
        assert backend_f != backend_c
        assert abs(loss_c - loss_f) < 1e-5
        torch.testing.assert_close(out_c, out_f, atol=1e-4, rtol=1e-4)
        assert set(grads_c) == set(grads_f)
        for name in grads_c:
            torch.testing.assert_close(grads_c[name], grads_f[name], atol=1e-4, rtol=1e-3,
                                       msg=name)
    finally:
        kernels._ACTIVE_BACKEND, capacity_kernels._BACKEND = previous


@pytest.mark.parametrize("mode", ["seq", "field"])
@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("scores", ["4096", "1048576"])
@pytest.mark.parametrize("spans", ["", "3"])
def test_fused_glue_matches_torch_glue(mode, autocast, scores, spans, monkeypatch):
    """The fused Triton softmax glue vs the PyTorch glue of the same chunked read:
    values and every gradient at FP32 rounding (same GEMMs, same masks). With
    ``spans`` the columns are split and the per-span statistics combined."""
    monkeypatch.setenv("DABSN_READ_CHUNK_SCORES", scores)
    if spans:
        monkeypatch.setenv("DABSN_READ_CHUNK_GLUE_SPANS", spans)
    B, T, H = 3, 160, 64
    x, w, cock, kba, scale, gains, idx, valid = _inputs(B, T, H, seed=7)
    up = torch.randn(B, T, H, generator=torch.Generator().manual_seed(8)).cuda()
    tensors = (x, w, cock, kba, scale, gains, idx, valid, mode)
    monkeypatch.setenv("DABSN_READ_CHUNK_GLUE", "0")
    out_t, grads_t = _run(_chunked, tensors, up, autocast)
    monkeypatch.setenv("DABSN_READ_CHUNK_GLUE", "1")
    out_g, grads_g = _run(_chunked, tensors, up, autocast)
    # bf16: the weight operands round to bf16 in both paths; one-ulp flips of
    # an operand are the only allowed difference.
    tol = dict(atol=2e-2, rtol=2e-2) if autocast else dict(atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(out_g, out_t, **tol)
    scalars = [b.float() for b in grads_t if b.numel() == 1]
    bound = (2 ** -6 if autocast else 1e-5) * max(float(s.abs()) for s in scalars)
    for index, (a, b) in enumerate(zip(grads_g, grads_t)):
        if b.numel() == 1:
            assert float((a.float() - b.float()).abs()) < bound, (index, float(a), float(b))
        else:
            torch.testing.assert_close(a.float(), b.float(), **tol, msg=f"grad {index}")


@pytest.mark.parametrize("mode", ["seq", "field"])
@pytest.mark.parametrize("autocast", [False, True])
def test_long_tile_read_gradients(monkeypatch, mode, autocast):
    from dabsn.kernels import autotune, read_chunk_glue as glue
    b, t, h = 4, 1025, 64
    tensors = (*_inputs(b, t, h, seed=7), mode)
    up = torch.randn(b, t, h, generator=torch.Generator().manual_seed(8)).cuda()
    monkeypatch.setenv("DABSN_READ_CHUNK_GLUE", "1")
    monkeypatch.setenv("DABSN_READ_CHUNK_SCORES", "8388608")
    monkeypatch.setattr(glue, "_tiles", lambda *_: (16, 128, 1))
    seen = set()
    def choose(key, *_):
        if key[0] == "read_long_tile":
            seen.add(key[1])
            return "alt"
        return None
    ref = _run(_chunked, tensors, up, autocast)
    monkeypatch.setattr(autotune, "choose", choose)
    actual = _run(_chunked, tensors, up, autocast)
    assert seen == {"forward", "backward"}
    tol = dict(atol=2e-2, rtol=2e-2) if autocast else dict(atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual, ref, **tol)


def test_fused_glue_negative_control(monkeypatch):
    """Breaking the fused glue's masks (field rows read causally)
    must be caught by the same comparison."""
    import dabsn.kernels.read_chunk_glue as glue

    B, T, H = 2, 96, 32
    x, w, cock, kba, scale, gains, idx, valid = _inputs(B, T, H, seed=9)
    up = torch.randn(B, T, H, generator=torch.Generator().manual_seed(10)).cuda()
    tensors = (x, w, cock, kba, scale, gains, idx, valid, "field")
    monkeypatch.setenv("DABSN_READ_CHUNK_GLUE", "0")
    out_t, _ = _run(_chunked, tensors, up, False)
    monkeypatch.setenv("DABSN_READ_CHUNK_GLUE", "1")
    original = glue.forward_glue

    def broken(raw, kb, cq, ck, pos, scal, t0, total_rows, seq, **kwargs):
        return original(raw, kb, cq, ck, pos, scal, t0, total_rows, not seq, **kwargs)

    monkeypatch.setattr(glue, "forward_glue", broken)
    out_b, _ = _run(_chunked, tensors, up, False)
    assert not torch.allclose(out_b, out_t, atol=1e-4)


@pytest.mark.parametrize("B,Q,N,H", [(1, 1, 300, 64), (3, 5, 700, 96), (2, 64, 1100, 128),
                                     (1, 17, 4097, 512), (2, 3, 4099, 129)])
@pytest.mark.parametrize("autocast", [False, True])
def test_decode_read_matches_chunked_bank(B, Q, N, H, autocast, monkeypatch):
    """In-place inference read (scores gather-GEMV, split glue, split-K values)
    vs the chunked bank read on materialized operands; invalid entries, a
    shuffled admission order and carried (negative) positions included."""
    from dabsn.kernels.read_chunked import admitted_three_way_read_chunked_bank

    g = torch.Generator().manual_seed(11)
    S = N + 7
    x = torch.randn(B, Q, H, generator=g).cuda()
    w = torch.randn(B, S, H, generator=g).cuda()
    cq = F.normalize(torch.randn(B, Q, 4, generator=g), dim=-1).cuda()
    ck = F.normalize(torch.randn(B, S, 4, generator=g), dim=-1).cuda()
    kba = torch.randn(B, S, generator=g).cuda()
    idx = torch.stack([torch.randperm(S, generator=g)[:N].sort().values for _ in range(B)]).cuda()
    pos = idx - (S - Q)
    valid = (torch.rand(B, N, generator=g) < 0.9).cuda()
    gains = dict(short_gain=torch.tensor([1.0]).cuda(), pad_gain=torch.tensor([0.7]).cuda(),
                 induct_gain=torch.tensor([0.3]).cuda(), cocktail_gain=torch.tensor([0.9]).cuda())
    scale = torch.tensor([4.0]).cuda()
    ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if autocast
           else torch.autocast("cuda", enabled=False))

    def run(decode):
        monkeypatch.setenv("DABSN_READ_DECODE", decode)
        with torch.no_grad(), ctx:
            return admitted_three_way_read_chunked_bank(x, w, cq, ck, kba, scale, idx, pos,
                                                        valid, **gains).float()

    ref, got = run("0"), run("1")
    tol = dict(atol=2e-2, rtol=2e-2) if autocast else dict(atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(got, ref, **tol)
    # Negative control: a corrupted validity mask (every other entry dropped)
    # must be caught by the same tolerance.
    import dabsn.kernels.read_decode as dec
    if not autocast and Q <= 4 and N >= 4096:
        split = dec._split_raw_decode
        calls = []

        def tracked(*args):
            calls.append(True)
            return split(*args)

        monkeypatch.setattr(dec, "_split_raw_decode", tracked)
        monkeypatch.setenv("DABSN_READ_SPLIT_K_DECODE", "1")
        torch.testing.assert_close(run("1"), ref, **tol)
        assert calls == [True]
    with torch.no_grad(), ctx:
        bad = dec.admitted_three_way_read_decode(x, w, cq, ck, kba, scale, idx, pos,
                                                 valid & (idx % 2 == 0), **gains).float()
    assert float((bad - ref).abs().max()) > 5 * tol["atol"]


@pytest.mark.parametrize("length", [1, 257, 4099, 16384, 32769])
@pytest.mark.parametrize("choice", ["prefix", "single", "sort"])
def test_cuda_admitted_order_preserves_every_mask_and_position(monkeypatch, length, choice):
    from dabsn.kernels import autotune
    from dabsn.kernels.read_chunk_glue import admitted_order

    generator = torch.Generator(device="cuda").manual_seed(58)
    monkeypatch.setattr(autotune, "choose", lambda *_: choice)
    member = torch.rand((5, length), device="cuda", generator=generator) < 0.11
    member[0].fill_(False)
    member[1].fill_(True)
    member[2, 0] = True
    member[3, -1] = True
    count, order = torch.compile(admitted_order, backend="eager", fullgraph=True)(member)
    assert torch.equal(count, member.sum(dim=-1))
    assert torch.equal(order, torch.argsort(member.to(torch.float32), stable=True, descending=True))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("hidden", [129, 8192])
def test_cuda_fused_read_gather_uses_raw_norms_and_clamps_successor(dtype, hidden):
    from dabsn.kernels.read_chunk_glue import gather_read_rows
    from dabsn.kernels.read_chunked import _inverse_norms

    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 CUDA required")
    w = torch.randn(2, 77, hidden, device="cuda")
    w[:, 4].zero_()
    idx = torch.tensor([[42, 4, 76, 1], [0, 9, 4, 76]], device="cuda")
    cock = torch.randn(2, 77, 4, device="cuda")
    bias = torch.randn(2, 77, device="cuda")
    key, nxt, ks, kc, ck, kb = gather_read_rows(w, idx, cock, bias, dtype, norms=True)
    rows = idx.unsqueeze(-1).expand(-1, -1, hidden)
    raw = w.gather(1, rows)
    torch.testing.assert_close(key, raw.to(dtype), atol=0, rtol=0)
    torch.testing.assert_close(nxt, w.gather(1, (rows + 1).clamp_max(76)).to(dtype), atol=0, rtol=0)
    expected_ks, expected_kc = _inverse_norms(raw)
    torch.testing.assert_close(ks, expected_ks, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(kc, expected_kc, atol=1e-7, rtol=1e-6)
    assert torch.equal(ck, cock.gather(1, idx.unsqueeze(-1).expand(-1, -1, 4)))
    assert torch.equal(kb, bias.gather(1, idx))


def _chunked_tokens(x, w, cock, kba, scale, gains, idx, valid, mode, *,
                    unique_indices=False, bank_compacted=False):
    from dabsn.kernels.read_chunked import admitted_three_way_read_chunked_tokens

    return admitted_three_way_read_chunked_tokens(
        x, w, cock, kba, scale, idx, valid, mode=mode, short_gain=gains[0],
        pad_gain=gains[1], induct_gain=gains[2], cocktail_gain=gains[3],
        unique_indices=unique_indices, bank_compacted=bank_compacted)


def test_chunked_tokens_compacted_bank_matches_single_block(monkeypatch):
    from functools import partial

    import dabsn.kernels.read_chunked as rc

    monkeypatch.setenv("DABSN_READ_CHUNK_SCORES", str(1 << 20))
    B, T, H = 3, 89, 129
    x, w, cock, kba, scale, gains, idx, valid = _inputs(B, T, H, seed=52)
    size = int(valid.sum(1).max())
    up = torch.randn_like(x)
    tensors = (x, w, cock, kba, scale, gains, idx[:, :size], valid[:, :size], "seq")
    bmm = rc._mm

    def zero_and_accumulate(a, b, op, out=None, acc=False):
        if out is not None and not acc:
            out.zero_()
            acc = True
        return bmm(a, b, op, out=out, acc=acc)

    with monkeypatch.context() as reference:
        reference.setattr(rc, "_mm", zero_and_accumulate)
        ordinary, d_ordinary = _run(_chunked_tokens, tensors, up, True)
    fast, d_fast = _run(partial(_chunked_tokens, bank_compacted=True), tensors, up, True)
    torch.testing.assert_close(fast, ordinary, atol=0, rtol=0)
    for got, want in zip(d_fast, d_ordinary):
        torch.testing.assert_close(got, want, atol=5e-6, rtol=2e-6)


def test_native_read_query_preparation_preserves_operand_and_norm(monkeypatch):
    import os

    from dabsn.kernels.cuda_ext import load_cuda_ext
    from dabsn.kernels.read_chunked import _inverse_norms

    if os.environ.get("DABSN_TEST_CPP_STEPWISE") != "1":
        pytest.skip("enable the required native CUDA extension validation")
    extension = load_cuda_ext(required=True)
    query = torch.randn(9, 37, 1546, device="cuda")[..., ::2]
    query[0, 0].zero_()
    query[0, 1].mul_(1e-15)
    norm, coefficient = _inverse_norms(query)
    for dtype in (torch.float16, torch.bfloat16):
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            continue
        packed, inv, correction = extension.prepare_read_query_rows_cuda(query, dtype)
        torch.testing.assert_close(packed, query.to(dtype), atol=0, rtol=0)
        torch.testing.assert_close(inv, norm, atol=1e-7, rtol=2e-6)
        torch.testing.assert_close(correction, coefficient, atol=2e-7, rtol=2e-6)

    prod = torch.randn_like(query)
    score_sum = torch.randn_like(norm)
    scale = query.new_tensor([4.0])
    dest = query.new_empty(query.shape)
    rows = slice(2, 32)
    assert extension.read_query_vjp_cuda(prod[:, rows], query[:, rows], norm[:, rows],
                                        coefficient[:, rows], score_sum[:, rows], scale, dest[:, rows])
    expected = torch.addcmul(prod * (norm * scale).unsqueeze(-1), query,
                             (coefficient * score_sum * -scale).unsqueeze(-1))
    torch.testing.assert_close(dest[:, rows], expected[:, rows], atol=2e-6, rtol=2e-6)

    if not torch.cuda.is_bf16_supported():
        return
    native = extension.prepare_read_query_rows_cuda
    native_vjp = extension.read_query_vjp_cuda
    calls = []
    vjp_calls = []

    def tracked(*args):
        result = native(*args)
        assert len(result) == 3
        calls.append(result[0].shape)
        return result

    monkeypatch.setattr(extension, "prepare_read_query_rows_cuda", tracked)

    def tracked_vjp(product, *args):
        assert native_vjp(product, *args)
        vjp_calls.append(product.shape)
        return True

    monkeypatch.setattr(extension, "read_query_vjp_cuda", tracked_vjp)
    B, T, H = 8, 67, 257
    x, w, cock, kba, scale, gains, idx, valid = _inputs(B, T, H, seed=33)
    tensors = (x, w, cock, kba, scale, gains, idx, valid, "seq")
    up = torch.randn_like(x)
    monkeypatch.setenv("DABSN_READ_CPP_PREPARE", "0")
    reference, reference_grads = _run(_chunked_tokens, tensors, up, True)
    monkeypatch.setenv("DABSN_READ_CPP_PREPARE", "1")
    result, grads = _run(_chunked_tokens, tensors, up, True)
    assert calls == [x.shape]
    assert vjp_calls == [x.shape]
    _compare(result, grads, reference, reference_grads, True)


@pytest.mark.parametrize("mode", ["seq", "field"])
@pytest.mark.parametrize("autocast", [False, True])
def test_chunked_token_write_gradient_merge(mode, autocast, monkeypatch):
    from functools import partial

    import dabsn.kernels.read_chunk_glue as glue

    B, T, H = 3, 89, 129
    x, w, cock, kba, scale, gains, idx, valid = _inputs(B, T, H, seed=51)
    # Unequal per-lane counts with an order containing the final source row.
    idx, valid = idx[:, :71], valid[:, :71]
    up = torch.randn_like(x)
    tensors = (x, w, cock, kba, scale, gains, idx, valid, mode)
    fn = partial(_chunked_tokens, unique_indices=True)
    original = glue.merge_read_write_gradients
    calls = []

    def verify(*args):
        result = original(*args)
        assert result is not None
        calls.append(result.shape)
        return result

    monkeypatch.setattr(glue, "merge_read_write_gradients", verify)
    monkeypatch.setenv("DABSN_READ_MERGE_WRITE_GRAD", "0")
    out, grads = _run(fn, tensors, up, autocast)
    monkeypatch.setenv("DABSN_READ_MERGE_WRITE_GRAD", "1")
    merged_out, merged_grads = _run(fn, tensors, up, autocast)
    assert calls == [w.shape]
    torch.testing.assert_close(merged_out, out, atol=0, rtol=0)
    for got, want in zip(merged_grads, grads):
        torch.testing.assert_close(got, want, atol=5e-5, rtol=2e-6)


def _compare(out_a, grads_a, out_b, grads_b, autocast, fp32_tol=2e-5):
    tol = dict(atol=3e-2, rtol=3e-2) if autocast else dict(atol=fp32_tol, rtol=fp32_tol)
    torch.testing.assert_close(out_a, out_b, **tol)
    scalars = [b.float() for b in grads_b if b.numel() == 1]
    bound = (2 ** -5 if autocast else fp32_tol) * max(float(s.abs()) for s in scalars)
    for index, (a, b) in enumerate(zip(grads_a, grads_b)):
        if b.numel() == 1:
            assert float((a.float() - b.float()).abs()) < bound, (index, float(a), float(b))
        else:
            torch.testing.assert_close(a.float(), b.float(), **tol, msg=f"grad {index}")


@pytest.mark.parametrize("mode", ["seq", "field"])
@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("glue", ["1", "0"])
def test_chunked_tokens_match_fused_and_normalized_chunked(mode, autocast, glue, monkeypatch):
    """The raw-row chunked read (normalization folded into the score blocks,
    F.normalize's backward in closed form, keys and values one gathered copy)
    vs the fused token read (same ABI) and vs the chunked read on gathered,
    normalized operands: values and every gradient (x, w, cocktail, bias,
    scale, gains), several query blocks, Triton and PyTorch glue."""
    monkeypatch.setenv("DABSN_READ_CHUNK_SCORES", "4096")
    monkeypatch.setenv("DABSN_READ_CHUNK_GLUE", glue)
    B, T, H = 2, 96, 64
    x, w, cock, kba, scale, gains, idx, valid = _inputs(B, T, H, seed=11)
    up = torch.randn(B, T, H, generator=torch.Generator().manual_seed(12)).cuda()
    tensors = (x, w, cock, kba, scale, gains, idx, valid, mode)
    out_r, grads_r = _run(_chunked_tokens, tensors, up, autocast)
    out_f, grads_f = _run(_flash, tensors, up, autocast)
    _compare(out_r, grads_r, out_f, grads_f, autocast)
    out_c, grads_c = _run(_chunked, tensors, up, autocast)
    _compare(out_r, grads_r, out_c, grads_c, autocast)


@pytest.mark.parametrize("fused_gather", [False, True])
def test_chunked_tokens_negative_control(monkeypatch, fused_gather):
    """Dropping the norm term of the closed-form normalize backward must be
    caught by the same gradient comparison."""
    import dabsn.kernels.read_chunked as rc
    from dabsn.kernels import read_chunk_glue as glue

    monkeypatch.setenv("DABSN_READ_CHUNK_GATHER", "1" if fused_gather else "0")
    B, T, H = 2, 64, 32
    x, w, cock, kba, scale, gains, idx, valid = _inputs(B, T, H, seed=13)
    # Rows far from unit norm so the norm term is large.
    with torch.no_grad():
        x.mul_(3.0)
        w.mul_(0.5)
    up = torch.randn(B, T, H, generator=torch.Generator().manual_seed(14)).cuda()
    tensors = (x, w, cock, kba, scale, gains, idx, valid, "seq")
    _, grads_f = _run(_flash, tensors, up, False)
    original = rc._inverse_norms
    monkeypatch.setattr(rc, "_inverse_norms",
                        lambda t, eps=1e-12: (original(t, eps)[0], torch.zeros_like(t[..., 0])))
    gather = glue.gather_read_rows

    def broken_gather(*args, **kwargs):
        result = gather(*args, **kwargs)
        assert result is not None
        k, vn, ks, kc, ck, kb = result
        return k, vn, ks, torch.zeros_like(kc), ck, kb

    monkeypatch.setattr(glue, "gather_read_rows", broken_gather)
    _, grads_b = _run(_chunked_tokens, tensors, up, False)
    assert not torch.allclose(grads_b[0], grads_f[0], atol=1e-4, rtol=1e-3)
    assert not torch.allclose(grads_b[1], grads_f[1], atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("geometry", ["seq", "field", "hybrid"])
@pytest.mark.parametrize("autocast", [False, True])
def test_model_chunked_tokens_match_normalized_chunked(geometry, autocast, monkeypatch):
    """Whole model, one training step: the raw-row chunked read vs the chunked
    read on gathered, normalized operands (``DABSN_READ_CHUNKED_RAW=0``) --
    loss and every parameter gradient -- with the chunked route forced at a
    small shape. The backend label proves which path ran."""
    import dabsn.kernels.read_chunked as rc
    from dabsn import DABSNSequenceLM
    from dabsn.kernels.triton import enable_triton_kernels

    monkeypatch.setattr(rc, "chunked_read_supported", lambda q, k, **kwargs: True)
    monkeypatch.setenv("DABSN_READ_CHUNK_SCORES", "4096")
    enable_triton_kernels(required=True)
    ids = torch.randint(0, 61, (3, 97), generator=torch.Generator().manual_seed(3)).cuda()

    def step(raw: str):
        monkeypatch.setenv("DABSN_READ_CHUNKED_RAW", raw)
        torch.manual_seed(0)
        model = DABSNSequenceLM(61, 64, read_geometry=geometry).cuda()
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if autocast
               else torch.autocast("cuda", enabled=False))
        with ctx:
            logits = model.forward_sequence(ids[:, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, 61), ids[:, 1:].reshape(-1))
        loss.backward()
        backend = model.backbone.layer.read._last_three_way_backend
        return loss.detach(), {n: p.grad for n, p in model.named_parameters()
                               if p.grad is not None}, backend

    loss_r, grads_r, backend_r = step("1")
    loss_n, grads_n, backend_n = step("0")
    assert backend_r == "chunked_gemm_tokens_trainable", backend_r
    assert backend_n == "chunked_gemm_trainable", backend_n
    tol = dict(atol=2e-2, rtol=2e-2) if autocast else dict(atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(loss_r, loss_n, **tol)
    assert set(grads_r) == set(grads_n)
    for name, value in grads_n.items():
        scale = float(value.abs().max()) or 1.0
        err = float((grads_r[name] - value).abs().max())
        assert err <= tol["atol"] * max(1.0, scale) + tol["rtol"] * scale, (name, err, scale)
