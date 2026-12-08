"""Chunk-parallel Capacity retention scans vs the sequential kernels (CUDA).

Same grouped path, same GEMMs; only the scalar retention recurrence and its
reverse are computed in time chunks (local pass, carry pass, apply pass). The
output, the final carry and every gradient must match the sequential kernels
to FP32 rounding (sparse and dense, FP32 and bf16 operands, several chunk
counts, a nonzero initial carry). Negative control: a carry pass that drops the
inter-chunk carry must fail.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def _restore_backend():
    """Restore the process-wide backend selection (later tests choose theirs)."""
    import dabsn.kernels as kernels
    from dabsn.kernels import capacity as capacity_kernels

    previous = (kernels._ACTIVE_BACKEND, capacity_kernels._BACKEND)
    kernels._ACTIVE_BACKEND = "reference"
    yield
    kernels._ACTIVE_BACKEND, capacity_kernels._BACKEND = previous


class _Counting:
    """Wraps a Triton kernel to count launches (the chunked path must run)."""

    def __init__(self, kernel):
        self.kernel, self.calls = kernel, 0

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def run(*args, **kwargs):
            self.calls += 1
            return launch(*args, **kwargs)
        return run


def _run(mode, D, C, A, B, T, autocast, chunks, monkeypatch, seed=0, counters=None):
    import dabsn
    from dabsn.capacity import DABSNCapacitySubsystem
    from dabsn.config import CapacityConfig
    import dabsn.kernels.capacity_triton as ct

    dabsn.kernels.enable("cuda")
    if chunks:
        monkeypatch.setattr(ct, "_scan_chunks", lambda b, t, a, c, d: chunks)
        if counters is not None:
            for name in ("_cscan_local_kernel", "_crev_local_kernel"):
                wrapped = _Counting(getattr(ct, name))
                monkeypatch.setattr(ct, name, wrapped)
                counters[name] = wrapped
    else:
        monkeypatch.setenv("DABSN_CAPACITY_CHUNKED_SCAN", "0")
    torch.manual_seed(seed)
    cap = DABSNCapacitySubsystem(D, D, CapacityConfig(enabled=True, mode=mode, size=C,
                                                      active_units=A).validate()).cuda()
    with torch.no_grad():  # the value table starts at 0 (output 0): give it content
        cap.gain.fill_(0.5)
        cap.value.copy_(torch.randn(cap.value.shape, generator=torch.Generator().manual_seed(seed))
                        .mul_(0.1).to(cap.value))
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    x = torch.randn(B, T, D, device="cuda", generator=g, requires_grad=True)
    init = torch.randn(B, C, device="cuda", generator=g) * 0.3
    up = torch.randn(B, T, D, device="cuda", generator=g)
    ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if autocast
           else torch.autocast("cuda", enabled=False))
    with ctx:
        out, final = cap.forward_sequence(x, initial_features=init.clone(), return_state=True)
    loss = (out.float() * up).sum() + final.float().pow(2).sum()
    loss.backward()
    grads = [x.grad] + [p.grad for p in cap.parameters() if p.grad is not None]
    return out.detach().float(), final.detach().float(), [gr.detach().float() for gr in grads]


@pytest.mark.parametrize("mode,D,C,A", [("sparse", 64, 512, 32), ("dense", 64, 96, 96),
                                        ("sparse", 128, 2048, 64), ("dense", 128, 256, 256)])
@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("chunks", [2, 7])
def test_chunked_scan_matches_sequential(mode, D, C, A, autocast, chunks, monkeypatch):
    B, T = 3, 200
    ref = _run(mode, D, C, A, B, T, autocast, 0, monkeypatch)
    monkeypatch.undo()
    counters = {}
    got = _run(mode, D, C, A, B, T, autocast, chunks, monkeypatch, counters=counters)
    grouped = counters["_cscan_local_kernel"].calls > 0
    if mode == "dense":
        # Dense Capacity always takes the grouped path: the chunked scans must run.
        assert grouped and counters["_crev_local_kernel"].calls > 0
    # FP32: summation-order rounding only. bf16 operands: a state that lands on
    # a bf16 rounding boundary may round one ulp differently downstream.
    tol = (dict(atol=2e-3, rtol=2e-2) if autocast else dict(atol=2e-5, rtol=2e-4))
    torch.testing.assert_close(got[0], ref[0], **tol)
    torch.testing.assert_close(got[1], ref[1], **tol)
    assert len(got[2]) == len(ref[2])
    for a, b in zip(got[2], ref[2]):
        if autocast:
            # Summed parameter gradients under bf16 operands: a one-ulp operand
            # flip can land on an entry with heavy cancellation, so bound the
            # error against the tensor's scale (as the read tests do).
            assert float((a - b).abs().max()) <= 2e-2 * float(b.abs().max()) + 1e-6
        else:
            torch.testing.assert_close(a, b, atol=5e-5, rtol=5e-4)


def test_negative_control_without_carry(monkeypatch):
    import dabsn.kernels.capacity_triton as ct

    ref = _run("dense", 64, 96, 96, 3, 200, False, 0, monkeypatch)
    monkeypatch.undo()

    class NoCarry:
        def __getitem__(self, grid):
            def launch(Z, LZ, LD, ZS, *args, **kwargs):
                ZS.zero_()
            return launch

    monkeypatch.setattr(ct, "_cscan_carry_kernel", NoCarry())
    got = _run("dense", 64, 96, 96, 3, 200, False, 4, monkeypatch)
    assert float((got[0] - ref[0]).abs().max()) > 1e-3


@pytest.mark.parametrize("activation", [0, 1, 2])
@pytest.mark.parametrize("operand_mode", [0, 2])
def test_sparse_event_scan_matches_time_scan(monkeypatch, activation, operand_mode):
    pytest.importorskip("triton")
    from dabsn.kernels import capacity_triton as ct

    if operand_mode and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 CUDA required")
    b, t, d, s, groups, units, width = 3, 131, 71, 61, 127, 5, 3
    a, c = units * width, units * width * groups
    gen = torch.Generator(device="cuda").manual_seed(451)

    def rand(*shape):
        return torch.randn(shape, device="cuda", generator=gen)

    bucket = torch.randint(groups, (b, t), device="cuda", generator=gen)
    bucket[0, :87] = 0
    indices = bucket.unsqueeze(-1) * units + torch.arange(units, device="cuda")
    x, key, gate, value = rand(b, t, d), rand(c, d) * 0.1, rand(c, d) * 0.1, rand(c, s) * 0.1
    bias, logit, gain = rand(c), rand(c), rand()
    initial, dy, df = rand(b, c), rand(b, t, s), rand(b, c)

    def run():
        z = initial.clone()
        if activation:
            f = ct.grouped_gated_forward(
                x, key, gate, bias, logit, value, gain, z, indices, True, operand_mode, width, activation,
            )
            g = ct.grouped_gated_backward(
                x, key, gate, logit, value, gain, indices, *f[1:], dy, df,
                True, operand_mode, width, activation,
            )
        else:
            f = ct.grouped_forward(x, key, bias, logit, value, gain, z, indices, True, operand_mode, width)
            g = ct.grouped_backward(
                x, key, logit, value, gain, indices, *f[1:], dy, df, True, operand_mode, width,
            )
        return (z, *f, *g)

    monkeypatch.setenv("DABSN_CAPACITY_CHUNKED_SCAN", "0")
    monkeypatch.setenv("DABSN_CAPACITY_SEGMENT_SCAN", "0")
    expected = run()
    counters = {name: _Counting(getattr(ct, name))
                for name in ("_segment_scan_kernel", "_segment_reverse_kernel")}
    for name, wrapped in counters.items():
        monkeypatch.setattr(ct, name, wrapped)
    monkeypatch.setenv("DABSN_CAPACITY_SEGMENT_SCAN", "1")
    actual = run()
    assert all(counter.calls == 1 for counter in counters.values())
    tol = 2e-2 if operand_mode else 5e-5
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=tol, rtol=tol)


def test_split_k_capacity_weight_gradient_matches_unsplit(monkeypatch):
    pytest.importorskip("triton")
    from dabsn.kernels import capacity_triton as ct

    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 CUDA required")
    b, t, a, c, width = 1, 4609, 19, 76, 95
    p = torch.randn(b, t, a, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(b, t, width, device="cuda", dtype=torch.bfloat16)
    bucket = (torch.arange(t, device="cuda") % 3).view(b, t)
    indices = bucket[..., None] * a + torch.arange(a, device="cuda")
    groups = ct._groups(indices, b, t, a, c, True)
    scale = torch.tensor(0.38, device="cuda")
    expected = ct._tn(p, x, groups, scale=scale, lowp=2)
    monkeypatch.setenv("DABSN_CAPACITY_TN_SPLIT", "1")

    def choose_split(op, *args, splits=(), **kwargs):
        assert op == "tn" and 4 in splits
        return {**ct.GROUP_CONFIG[op], "SPLITS": 4}

    monkeypatch.setattr(ct, "_choose_group_cfg", choose_split)
    actual = ct._tn(p, x, groups, scale=scale, lowp=2)
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-5)
    assert torch.equal(actual, ct._tn(p, x, groups, scale=scale, lowp=2))
