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
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_native_decode_read_matches_python(native, B, Q, N, H, valid_mode, dtype):
    from dabsn.read import DABSNRead

    torch.manual_seed(0)
    read = DABSNRead(H, "seq").to(dtype=dtype)
    with torch.no_grad():
        for p in read.parameters():
            p.add_(torch.randn_like(p) * 0.2)
    kwargs = _read_call(read, B, Q, N, H, seed=B * 100 + N, valid_mode=valid_mode)
    kwargs = {k: v.to(dtype) if torch.is_tensor(v) and v.is_floating_point() else v
              for k, v in kwargs.items()}
    out_n, st_n, nmax_n, be_n = _run(read, kwargs, native, True)
    out_p, st_p, nmax_p, be_p = _run(read, kwargs, native, False)
    assert be_n == "cpu_native_decode_read" and be_p == "cpu_row_read_infer"
    atol, rtol = (1e-12, 1e-12) if dtype == torch.float64 else (2e-6, 2e-5)
    torch.testing.assert_close(out_n, out_p, atol=atol, rtol=rtol)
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


@pytest.mark.parametrize("offset,expected_count", [(-1e-9, 1), (0, 2), (1e-9, 2)])
def test_native_fp64_decode_preserves_admission_at_the_window(native, offset, expected_count):
    from dabsn.read import DABSNRead

    read = DABSNRead(4, "seq").double()
    with torch.no_grad():
        for name in ("adm_p_gain", "adm_novelty_gain", "adm_saturation_gain", "adm_bias"):
            getattr(read.short_read, name).zero_()
        read.short_read.adm_energy_gain.fill_(1.)
        read.admit_window.fill_(-2.)
        floor = float(1 - torch.nn.functional.softplus(read.admit_window))

    query = torch.tensor([[[1., 0., 0., 0.]]], dtype=torch.float64)
    bank = torch.tensor([[[1., 0., 0., 0.], [0., 1., 0., 0.]]], dtype=torch.float64)
    query_zeros, bank_zeros = torch.zeros_like(query), torch.zeros_like(bank)
    energy = torch.tensor([[[1.], [floor + offset]]], dtype=torch.float64).expand_as(bank)
    kwargs = dict(
        y=query_zeros, budget=query_zeros, expression=query, write=query_zeros,
        novelty=query_zeros, plasticity=query_zeros, energy=query_zeros, saturation=query_zeros,
        bank_y=None, bank_b=None, bank_ay=None, bank_write=bank, bank_novelty=bank_zeros,
        bank_p=bank_zeros, bank_energy=energy, bank_saturation=bank_zeros, query_start=2,
        return_long_state=True,
    )
    expected, _, reference_count, _ = _run(read, kwargs, native, False)
    actual, _, native_count, backend = _run(read, kwargs, native, True)
    assert int(reference_count) == int(native_count) == expected_count
    assert backend == "cpu_native_decode_read"
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("window", [None, -2.0])
def test_native_decode_matches_python_decode(native, window):
    from dabsn import DABSNSequenceLM, memory as mem

    torch.manual_seed(2)
    model = DABSNSequenceLM(61, 32).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        if window is not None:  # selective admission
            model.backbone.layer.read.admit_window.fill_(window)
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
        backend = model.backbone.layer.read._last_three_way_backend
        return torch.cat(logits_all, dim=1), backend

    native_logits, backend_n = decode(True)
    python_logits, backend_p = decode(False)
    assert backend_n == "cpu_native_decode_read" and backend_p == "cpu_row_read_infer"
    torch.testing.assert_close(native_logits, python_logits, atol=2e-5, rtol=2e-5)


def test_native_decode_metadata_reuses_and_invalidates_a_carried_prefix(native):
    from dataclasses import replace

    from dabsn import DABSNSequenceLM, memory as mem
    from dabsn.kernels.cpu import _load_ext

    torch.manual_seed(42)
    model = DABSNSequenceLM(37, 24).eval()
    ids = torch.randint(0, 37, (2, 81))
    extension = _load_ext(required=True)
    prepare = extension.prepare_bank_decode_metadata_cpu
    prepared = []

    def track(write, *args):
        prepared.append(write.shape[1])
        return prepare(write, *args)

    native.setattr(extension, "prepare_bank_decode_metadata_cpu", track)
    with torch.no_grad():
        memory = mem.ingest(model, ids[:, :75])
        _, memory = mem.forward_with_memory(model, ids[:, 75:76], memory, extend=True)
        _, memory = mem.forward_with_memory(model, ids[:, 76:77], memory, extend=True)
        assert prepared == [76, 1]
        # The caller can edit visible bank rows. Refresh the entire cache when
        # such an edit or a change to the read parameters invalidates it.
        for step in (77, 78):
            layer = memory.layers[0]
            if step == 77:
                layer.bank["write"][:, 4].mul_(2)
            else:
                model.backbone.layer.read.short_read.p_gain.add_(0.35)
            uncached = replace(memory, layers=[replace(layer, _growth=None)])
            token = ids[:, step:step+1]
            expected, _ = mem.forward_with_memory(model, token, uncached, extend=True)
            actual, memory = mem.forward_with_memory(model, token, memory, extend=True)
            assert prepared[-2:] == [step + 1, step + 1]
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("page_size", [17, 128])
def test_cpu_prepared_decode_matches_reference_pages(native, dtype, page_size):
    from dabsn.kernels import cpu
    from dabsn.prepared_memory import prepare_admitted_bank, prepared_three_way_read
    from dabsn.read import DABSNRead

    torch.manual_seed(12)
    read = DABSNRead(33, "seq")
    with torch.no_grad():
        read.admit_window.fill_(2.0)
    tags = {f"{key}_mean": torch.rand(2, 91) for key in ("energy", "saturation", "novelty", "plasticity")}
    bank = prepare_admitted_bank(read, {"write": torch.randn(2, 91, 33), **tags},
                                 page_size=page_size, start_position=11).to(dtype=dtype)
    assert (len(bank.pages) > 1) == (page_size < 91)
    query = torch.nn.functional.normalize(torch.randn(2, 5, 33), dim=-1).to(dtype)
    cocktail = torch.nn.functional.normalize(torch.randn(2, 5, 4), dim=-1).to(dtype)
    starts = torch.tensor([2, 79])
    args = dict(scale=torch.tensor(2.5), short_gain=torch.tensor(0.25), pad_gain=torch.tensor(-0.8),
                induct_gain=torch.tensor(1.2), cocktail_gain=torch.tensor(0.6))

    native.setenv("DABSN_CPU_DECODE_READ", "0")
    expected = prepared_three_way_read(query, cocktail, bank, starts, **args)
    native.setenv("DABSN_CPU_DECODE_READ", "1")
    assert cpu.prepared_decode_cpu_supported(query, bank)
    actual = prepared_three_way_read(query, cocktail, bank, starts, **args)
    tolerance = 2e-6 if dtype == torch.float32 else torch.finfo(dtype).eps
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    assert torch.count_nonzero(actual[0]) == 0


@pytest.mark.parametrize("ordered", [True, False])
def test_native_carried_training_masks_match_reference(native, ordered):
    from dabsn.read import DABSNRead

    torch.manual_seed(16)
    read = DABSNRead(17, "seq")
    kwargs = _read_call(read, 2, 5, 133, 17, seed=18, valid_mode="some")
    if not ordered:
        kwargs["bank_positions"] = kwargs["bank_positions"].flip(1)
    variables = tuple(kwargs[name].requires_grad_() for name in ("expression", "bank_write"))

    def run(enabled):
        native.setattr(DABSNRead, "_cpu_native_read_enabled", enabled)
        output, _ = read.forward_query_bank(**kwargs)
        gradients = torch.autograd.grad(output.square().mean(), (*variables, read.short_gain))
        return output, gradients, read.last_read_contract["dense_masks_materialized"]

    expected, ref_grads, ref_dense = run(False)
    actual, native_grads, native_dense = run(True)
    assert ref_dense and native_dense == (not ordered)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    for got, want in zip(native_grads, ref_grads):
        torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("dtype,autocast", [
    (torch.float32, True), (torch.bfloat16, False), (torch.float16, False), (torch.float64, False),
])
def test_cpu_admitted_training_read_precision(native, dtype, autocast):
    from dabsn.kernels import admitted, cpu

    generator = torch.Generator().manual_seed(95)
    B, T, N, H = 2, 67, 131, 9

    def rand(*shape):
        return torch.randn(shape, generator=generator, dtype=dtype).mul_(0.3).requires_grad_()

    allow = torch.rand(B, T, N, generator=generator) > 0.25
    induct_allow = torch.rand(B, T, N, generator=generator) > 0.6
    allow[0, 1] = False
    args = (rand(B, T, H), rand(B, N, H), rand(B, N, H), rand(B, N, H),
            rand(B, T, 4), rand(B, N, 4), rand(B, N), rand(B, N), rand(),
            allow, induct_allow, allow.any(-1), induct_allow.any(-1),
            rand(), rand(), torch.zeros((), dtype=dtype, requires_grad=True), rand())
    floating = tuple(value for value in args if value.is_floating_point())
    grad_output = torch.randn((B, T, H), generator=generator, dtype=dtype)

    def run(operator):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            out = operator(*args)
        return out, torch.autograd.grad(out, floating, grad_output.to(out.dtype))

    extension = cpu._load_ext(required=True)
    calls = []
    for name in ("three_way_read_cpu", "three_way_read_bwd"):
        kernel = getattr(extension, name)

        def track(*values, name=name, kernel=kernel):
            calls.append(name)
            return kernel(*values)

        native.setattr(extension, name, track)

    expected, expected_grads = run(admitted.admitted_three_way_read)
    actual, actual_grads = run(admitted.admitted_three_way_read_native)
    assert calls == ["three_way_read_cpu", "three_way_read_bwd"]
    assert actual.dtype == (torch.bfloat16 if autocast else dtype)
    if actual.dtype == torch.float64:
        atol, rtol = 2e-12, 2e-11
    else:
        atol, rtol = 2e-4, 2 * torch.finfo(actual.dtype).eps
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    for got, want in zip(actual_grads, expected_grads):
        torch.testing.assert_close(got, want, atol=atol, rtol=rtol)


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


def test_native_long_backward_reduces_broadcast_plasticity_across_checkpoints(native):
    from dabsn.kernels.long import fused_long_scan_from_state
    from dabsn.read import DABSNRead

    torch.manual_seed(14)
    read = DABSNRead(7, "seq")
    write = torch.randn(2, 259, 7, requires_grad=True)
    plasticity = torch.rand(7, requires_grad=True)
    state = tuple(torch.randn(2, 7, requires_grad=True) for _ in range(3))
    params = (read.logit_retain, read.logit_expect_retain, read.logit_retention_decay,
              read.logit_retention_strength)

    def run(enabled):
        native.setenv("DABSN_CPU_LONG_NATIVE", str(int(enabled)))
        sequence, final = fused_long_scan_from_state(
            read, write, plasticity, plasticity, initial_state=state, return_final_state=True,
        )
        loss = sequence.square().mean() + sum(value.square().mean() for value in final)
        return (sequence, *final, *torch.autograd.grad(loss, (write, plasticity, *state, *params)))

    expected = run(False)
    actual = run(True)
    assert read._last_long_backend == "cpu_native_cpp"
    for actual_value, expected_value in zip(actual, expected):
        torch.testing.assert_close(actual_value, expected_value, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("prepared_mode", [False, True])
def test_cpu_bf16_autocast_decode_uses_native_cpp_for_raw_and_prepared(native, prepared_mode):
    from dabsn import DABSNSequenceLM, memory as mem

    torch.manual_seed(77)
    model = DABSNSequenceLM(47, 24).eval()
    with torch.no_grad():
        model.backbone.layer.read.admit_window.fill_(2.0)
    ids = torch.randint(0, 47, (2, 70), generator=torch.Generator().manual_seed(78))

    def run_decode(on: bool):
        native.setenv("DABSN_CPU_DECODE_READ", "1" if on else "0")
        outs = []
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            state = mem.ingest(model, ids[:, :64])
            if prepared_mode:
                state = mem.prepare_for_inference(model, state, page_size=16)
            for step in range(4):
                tok = ids[:, 64 + step : 65 + step]
                logits, state = mem.forward_with_memory(
                    model, tok, state, extend=not prepared_mode
                )
                outs.append(logits)
        read = model.backbone.layer.read
        backend = (
            read.last_read_contract["kernel_backend"]
            if prepared_mode
            else read._last_three_way_backend
        )
        return torch.cat(outs, dim=1), backend

    actual, backend_n = run_decode(True)
    expected, backend_p = run_decode(False)
    if prepared_mode:
        assert backend_n == "cpu_native_prepared_decode_read"
        assert backend_p == "torch_pagewise_score_once"
    else:
        assert backend_n == "cpu_native_decode_read"
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)
