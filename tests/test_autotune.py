"""Measured route selection (``dabsn.kernels.autotune``): cache semantics on
CPU; on CUDA the read route is measured once per shape bucket, persisted, and
both routes stay exact against each other."""

import json

import pytest
import torch


def test_read_autotune_measures_the_geometry_it_caches(monkeypatch):
    from dabsn.kernels import autotune, read_chunked

    measurements = []
    keys = []
    monkeypatch.setattr(autotune, "cached", lambda *_: None)
    monkeypatch.setattr(autotune, "measurable", lambda *_: True)

    def candidates(*args):
        measurements.append(args[-1])
        return args[-1]

    def choose(key, device, mode):
        keys.append(key)
        return "chunked" if mode == "field" else "flash"

    monkeypatch.setattr(read_chunked, "_read_candidates", candidates)
    monkeypatch.setattr(autotune, "choose", choose)
    query = torch.randn(2, 8, 16)
    assert read_chunked._measured_route(query, query, "token", "seq") is False
    assert read_chunked._measured_route(query, query, "token", "field") is True
    assert read_chunked._measured_route(query, query, "token", "hybrid") is True
    assert measurements == ["seq", "field", "field"]
    assert keys[0] != keys[1] == keys[2]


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


def test_distributed_rank_local_shape_uses_shared_choices_only(monkeypatch, tmp_path):
    from dabsn.kernels import autotune

    monkeypatch.setenv("DABSN_AUTOTUNE_DISTRIBUTED", "1")
    cache = tmp_path / "rank.json"
    cache.write_text(json.dumps({"gpu|rank_local": "fast"}))
    monkeypatch.setenv("DABSN_AUTOTUNE_CACHE", str(cache))
    monkeypatch.setattr(autotune, "_environment", lambda _: "gpu")
    monkeypatch.setattr(autotune, "_dist_active", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)

    def fail():
        pytest.fail("A forward pass must not benchmark a rank-local shape")

    def broadcast(box, src):
        assert src == 0
        broadcasts.append(src)
        box[0] = {"gpu|shared": "fast"}

    broadcasts = []
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", broadcast)
    autotune.reset()
    try:
        device = torch.device("cuda")
        assert autotune.choose("rank_local", device, {"fast": fail}) is None
        assert broadcasts == []
        autotune.synchronize_distributed_cache()
        assert autotune.choose("shared", device, {"fast": fail}) == "fast"
        assert autotune.choose("rank_local", device, {"fast": fail}) is None
        assert broadcasts == [0]
    finally:
        autotune.reset()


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
    assert any(f"|token|seq|grad{int(grad)}|" in k and "|read" in k for k in saved)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_small_low_precision_token_read_uses_size_rule_before_tuning(monkeypatch):
    from dabsn.kernels import autotune
    from dabsn.kernels.read_chunked import chunked_read_supported

    def stale_choice(*args, **kwargs):
        pytest.fail("a cached chunked choice may bypass the size rule")

    monkeypatch.setattr(autotune, "cached", stale_choice)
    query = torch.empty(2, 512, 2048, device="cuda", requires_grad=True)
    with torch.enable_grad(), torch.autocast("cuda", dtype=torch.float16):
        assert not chunked_read_supported(query, query)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wide_bfloat16_training_read_counts_batch_lanes(monkeypatch):
    from dabsn.kernels.read_chunked import chunked_read_supported

    if not torch.cuda.is_bf16_supported():
        pytest.skip("requires BF16")
    monkeypatch.setenv("DABSN_AUTOTUNE", "0")
    query = torch.empty((1, 1, 1), device="cuda", requires_grad=True).expand(64, 256, 2048)
    with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        assert chunked_read_supported(query, query, geometry="seq")
        assert chunked_read_supported(query[:32], query[:32], geometry="seq")
        medium = query[..., :1024]
        assert chunked_read_supported(medium, medium, geometry="seq")
        assert not chunked_read_supported(medium[:32], medium[:32], geometry="seq")
        assert not chunked_read_supported(query[:2], query[:2], geometry="seq")
        assert not chunked_read_supported(query[..., :512], query[..., :512], geometry="seq")
        long = query[:1, :1, :1].expand(32, 1024, 512)
        assert chunked_read_supported(long, long, geometry="seq")
        assert not chunked_read_supported(query, query, geometry="field")
        assert not chunked_read_supported(query, query, abi="bank")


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
