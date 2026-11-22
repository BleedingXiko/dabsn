"""Measured route selection (``dabsn.kernels.autotune``): cache semantics on
CPU; on CUDA the read route is measured once per shape bucket, persisted, and
both routes stay exact against each other."""

import json

import pytest
import torch


def test_choose_picks_fastest_and_caches(tmp_path, monkeypatch):
    from dabsn.kernels import autotune

    monkeypatch.setenv("DABSN_AUTOTUNE_CACHE", str(tmp_path / "a.json"))
    autotune.reset()
    if not torch.cuda.is_available():
        assert autotune.choose("k", torch.device("cpu"), {"a": lambda: None}) is None
        return
    dev = torch.device("cuda")
    x = torch.randn(512, 512, device=dev)
    calls = {"slow": 0, "fast": 0}

    def slow():
        calls["slow"] += 1
        for _ in range(20):
            x @ x

    def fast():
        calls["fast"] += 1

    assert autotune.choose("k1", dev, {"slow": slow, "fast": fast}) == "fast"
    before = dict(calls)
    assert autotune.choose("k1", dev, {"slow": slow, "fast": fast}) == "fast"
    assert calls == before  # cached: not re-measured
    saved = json.loads((tmp_path / "a.json").read_text())
    assert any(k.endswith("|k1") and v == "fast" for k, v in saved.items())
    autotune.reset()  # new process: loaded from disk
    assert autotune.cached("k1", dev) == "fast"


def test_disabled_and_failures(tmp_path, monkeypatch):
    from dabsn.kernels import autotune

    monkeypatch.setenv("DABSN_AUTOTUNE_CACHE", str(tmp_path / "b.json"))
    autotune.reset()
    monkeypatch.setenv("DABSN_AUTOTUNE", "0")
    assert not autotune.measurable(torch.device("cpu"))
    monkeypatch.setenv("DABSN_AUTOTUNE", "1")
    if torch.cuda.is_available():
        def boom():
            raise RuntimeError("unsupported")
        assert autotune.choose("k2", torch.device("cuda"), {"x": boom}) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("grad", [False, True])
def test_read_route_measured_and_both_routes_exact(tmp_path, monkeypatch, grad):
    from dabsn.kernels import autotune
    from dabsn.kernels.read_chunked import chunked_read_supported

    monkeypatch.setenv("DABSN_AUTOTUNE_CACHE", str(tmp_path / "c.json"))
    autotune.reset()
    q = torch.randn(2, 256, 512, device="cuda")
    with torch.set_grad_enabled(grad):
        first = chunked_read_supported(q, q)
        second = chunked_read_supported(q, q)
    assert first == second
    saved = json.loads((tmp_path / "c.json").read_text())
    assert any("|token|grad" in k and "|read" in k for k in saved)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_core_route_measured_cached_and_routes_agree(tmp_path, monkeypatch):
    import dabsn
    from dabsn.core import DABSNCore
    from dabsn.kernels import autotune, core_persistent

    monkeypatch.setenv("DABSN_AUTOTUNE_CACHE", str(tmp_path / "d.json"))
    autotune.reset()
    import dabsn.kernels as kernels
    from dabsn.kernels import capacity as capacity_kernels

    previous = (kernels._ACTIVE_BACKEND, capacity_kernels._BACKEND)
    kernels._ACTIVE_BACKEND = "reference"
    dabsn.kernels.enable("cuda")
    try:
        torch.manual_seed(0)
        core = DABSNCore(32, 64).cuda().train()
        x = torch.randn(2, 40, 32, device="cuda", requires_grad=True)
        out = core(x)
        out = out[0] if isinstance(out, tuple) else out
        saved = json.loads((tmp_path / "d.json").read_text())
        assert any("|core|" in k for k in saved)
        results = {}
        for route in ("persistent", "batched"):
            core_persistent._FORCED_ROUTE = route
            try:
                xi = x.detach().requires_grad_()
                y = core(xi)
                y = y[0] if isinstance(y, tuple) else y
                y.square().sum().backward()
                results[route] = (y.detach(), xi.grad.detach())
            finally:
                core_persistent._FORCED_ROUTE = None
        torch.testing.assert_close(results["persistent"][0], results["batched"][0],
                                   atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(results["persistent"][1], results["batched"][1],
                                   atol=1e-5, rtol=1e-4)
    finally:
        kernels._ACTIVE_BACKEND, capacity_kernels._BACKEND = previous
