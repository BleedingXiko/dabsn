"""Native CPU decode read (admission + three-way row read in one C++ call)
vs the Python read it replaces (``DABSN_CPU_DECODE_READ=0``): the read's
output, final long state and recorded bank width on crafted banks (invalid
entries, an all-invalid bank, several query rows, position gaps and a query
offset, lanes with different admitted counts), and whole decode against
carried memory. Negative control: a perturbed read temperature is caught."""

import pytest
import torch


@pytest.fixture()
def native(monkeypatch):
    from dabsn.kernels import cpu

    if not cpu.enable_native_cpu_kernels(required=False).get("three_way_read"):
        pytest.skip("native CPU extension unavailable")
    ext = cpu._load_ext()
    if ext is None or not hasattr(ext, "dabsn_bank_read_decode_cpu"):
        pytest.skip("native decode read unavailable")
    return monkeypatch


def _read_call(read, B, Q, N, H, seed, valid_mode):
    g = torch.Generator().manual_seed(seed)
    q = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    tag = lambda: torch.rand(B, N, generator=g)  # noqa: E731
    valid = torch.ones(B, N, dtype=torch.bool)
    if valid_mode == "some":
        valid = torch.rand(B, N, generator=g) > 0.3
    elif valid_mode == "none":
        valid[1] = False
    positions = torch.cumsum(torch.randint(1, 3, (B, N), generator=g), dim=1)
    start = positions[:, -1] - Q // 2
    return dict(
        y=q(B, Q, H), budget=q(B, Q, H), expression=q(B, Q, H), write=q(B, Q, H),
        novelty=torch.rand(B, Q, H, generator=g), plasticity=torch.rand(B, Q, H, generator=g),
        energy=torch.rand(B, Q, H, generator=g), saturation=torch.rand(B, Q, H, generator=g),
        bank_y=None, bank_b=None, bank_ay=None, bank_write=q(B, N, H),
        bank_novelty=tag().unsqueeze(-1).expand(-1, -1, H),
        bank_p=tag().unsqueeze(-1).expand(-1, -1, H) * 0.1,
        bank_energy=tag().unsqueeze(-1).expand(-1, -1, H),
        bank_saturation=tag().unsqueeze(-1).expand(-1, -1, H),
        query_start=start, bank_valid_mask=valid, bank_positions=positions,
        initial_long_state=None, return_long_state=True,
    )


def _run(read, kwargs, monkeypatch, on):
    monkeypatch.setenv("DABSN_CPU_DECODE_READ", "1" if on else "0")
    with torch.no_grad():
        out, state = read.forward_query_bank(**kwargs)
    return out, state, read.last_n_max, read._last_three_way_backend


@pytest.mark.parametrize("B,Q,N,H", [(3, 1, 1, 16), (3, 1, 40, 33), (2, 5, 17, 16), (4, 3, 64, 24)])
@pytest.mark.parametrize("valid_mode", ["all", "some", "none"])
def test_native_decode_read_matches_python(native, B, Q, N, H, valid_mode):
    from dabsn.read import DABSNRead

    torch.manual_seed(0)
    read = DABSNRead(H, "seq")
    with torch.no_grad():
        for p in read.parameters():
            p.add_(torch.randn_like(p) * 0.2)
    kwargs = _read_call(read, B, Q, N, H, seed=B * 100 + N, valid_mode=valid_mode)
    out_n, st_n, nmax_n, be_n = _run(read, kwargs, native, True)
    out_p, st_p, nmax_p, be_p = _run(read, kwargs, native, False)
    assert be_n == "cpu_native_decode_read" and be_p == "cpu_row_read_infer"
    torch.testing.assert_close(out_n, out_p, atol=2e-6, rtol=2e-5)
    for a, b in zip(st_n, st_p):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    if torch.is_tensor(nmax_n) or torch.is_tensor(nmax_p):
        assert torch.equal(torch.as_tensor(nmax_n), torch.as_tensor(nmax_p))
    else:
        assert nmax_n == nmax_p


def test_native_decode_read_negative_control(native):
    from dabsn.read import DABSNRead

    torch.manual_seed(1)
    read = DABSNRead(16, "seq")
    kwargs = _read_call(read, 2, 1, 30, 16, seed=7, valid_mode="all")
    out_p, *_ = _run(read, kwargs, native, False)
    original = read._cpu_decode_scalars
    native.setattr(read, "_cpu_decode_scalars",
                   lambda hidden: (original(hidden)[0] * 1.05, *original(hidden)[1:]))
    out_n, *_ = _run(read, kwargs, native, True)
    assert not torch.allclose(out_n, out_p, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("window", [None, -2.0])
def test_native_decode_matches_python_decode(native, window):
    from dabsn import DABSNSequenceLM, memory as mem

    torch.manual_seed(2)
    model = DABSNSequenceLM(61, 32, 1, layers="seq:32:32").eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        if window is not None:  # selective admission
            model.backbone.blocks[0].read.admit_window.fill_(window)
    ids = torch.randint(0, 61, (2, 53), generator=torch.Generator().manual_seed(3))

    def decode(on):
        # Teacher-forced tokens: both paths see the same inputs every step.
        native.setenv("DABSN_CPU_DECODE_READ", "1" if on else "0")
        logits_all = []
        with torch.no_grad():
            carried = mem.ingest(model, ids[:, :40])
            for step in range(12):
                tok = ids[:, 40 + step:41 + step]
                logits, carried = mem.forward_with_memory(model, tok, carried, extend=True)
                logits_all.append(logits)
        backend = model.backbone.blocks[0].read._last_three_way_backend
        return torch.cat(logits_all, dim=1), backend

    native_logits, backend_n = decode(True)
    python_logits, backend_p = decode(False)
    assert backend_n == "cpu_native_decode_read" and backend_p == "cpu_row_read_infer"
    torch.testing.assert_close(native_logits, python_logits, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("T", [1, 7])
@pytest.mark.parametrize("carried", [False, True])
@pytest.mark.parametrize("final", [False, True])
def test_native_long_scan_matches_pytorch(native, T, carried, final):
    from dabsn.kernels.long import fused_long_scan_from_state
    from dabsn.read import DABSNRead

    torch.manual_seed(4)
    read = DABSNRead(24, "seq")
    with torch.no_grad():
        for name in ("logit_retain", "logit_expect_retain", "logit_retention_decay",
                     "logit_retention_strength"):
            getattr(read, name).add_(torch.randn(()) * 0.5)
    g = torch.Generator().manual_seed(5)
    write = torch.randn(3, T, 24, generator=g)
    plast = torch.rand(3, T, 24, generator=g)
    state = tuple(torch.randn(3, 24, generator=g) * 0.3 for _ in range(3)) if carried else None

    def run(on):
        native.setenv("DABSN_CPU_LONG_NATIVE", "1" if on else "0")
        with torch.no_grad():
            out = fused_long_scan_from_state(read, write, plast, plast, initial_state=state,
                                             return_final_state=final)
        return out if final else (out, ())

    (seq_n, fin_n), backend = run(True), read._last_long_backend
    seq_p, fin_p = run(False)
    assert backend == "cpu_native_cpp_infer"
    torch.testing.assert_close(seq_n, seq_p, atol=1e-6, rtol=1e-5)
    for a, b in zip(fin_n, fin_p):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    # Negative control: a different retention must change the sequence.
    with torch.no_grad():
        read.logit_retain.add_(0.3)
    seq_bad, _ = run(True)
    assert not torch.allclose(seq_bad, seq_p, atol=1e-5)
