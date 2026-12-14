"""Measured route selection (``dabsn.kernels.autotune``): cache semantics on
CPU; on CUDA the read route is measured once per shape bucket, persisted, and
both routes stay exact against each other."""

import json

import pytest
import torch


@pytest.mark.parametrize("steps", [1, 511, 512, 513, 32768])
def test_core_probes_bound_only_synthetic_steps(steps):
    from dabsn.kernels.core_persistent import _core_probe_shape, _core_route_key
    from dabsn.kernels.autotune import bucket

    for width in (768, 3904):
        x = torch.empty((3, steps, width), device="meta")
        assert _core_probe_shape(x.shape) == (3, min(512, steps), width)
        assert f"|T{bucket(steps)}|" in _core_route_key(x)


@pytest.mark.parametrize("steps", [127, 512, 513, 32768])
def test_both_core_selectors_allocate_bounded_inputs(monkeypatch, steps):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from dabsn.kernels import autotune, core_persistent as core

    shapes, keys = [], []

    def shape_only(width):
        return SimpleNamespace(is_cuda=True, device=torch.device("cuda"), dtype=torch.float32,
                               shape=(2, steps, width))

    for flag in ("DABSN_CORE_STEPWISE", "DABSN_CORE_PERSISTENT_MAX_BATCH",
                 "DABSN_CORE_PERSISTENT_FP32_MAX_H"):
        monkeypatch.delenv(flag, raising=False)
    for name, value in (("DABSN_CORE_ONLINE_CPP", "0"), ("DABSN_STEPWISE_CPP", "0"),
                        ("DABSN_CORE_PERSISTENT", "1"), ("DABSN_AUTOTUNE", "1")):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(core, "persistent_core_supported", lambda _: True)
    monkeypatch.setattr(core, "_ws_supported", lambda *_: False)
    monkeypatch.setattr(core, "_gemv_candidate", lambda *_: None)
    monkeypatch.setattr(autotune, "cached", lambda *_: None)
    monkeypatch.setattr(autotune, "measurable", lambda _: True)
    monkeypatch.setattr(autotune, "choose", lambda key, *_: keys.append(key))
    for name in ("Generator", "zeros", "ones"):
        monkeypatch.setattr(torch, name, MagicMock())
    monkeypatch.setattr(torch, "randn", lambda shape, **kw: shapes.append(tuple(shape)))
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: SimpleNamespace(
        expand=lambda b, t, h: shape_only(h)))
    core.measure_core_route(SimpleNamespace(hidden_dim=768), shape_only(256))
    core.online_forward_route(shape_only(768), SimpleNamespace(dtype=torch.float32), None)
    assert shapes == [(2, min(steps, 512), w) for w in (256, 768, 768)]
    assert len(keys) == 2 and all(f"|T{autotune.bucket(steps)}|" in str(k) for k in keys)


def test_source_revision_is_scoped(monkeypatch):
    from dabsn.kernels import autotune

    monkeypatch.setattr(autotune, "_environment", lambda _: "gpu")
    monkeypatch.setattr(autotune, "_revision", lambda component: component + "-rev")
    assert autotune._cache_key("read_v5", None) == "gpu|read-rev|read_v5"
    assert autotune._cache_key(("core_trace", 2), None).startswith("gpu|core-rev|")
    assert autotune._cache_key("other", None) == "gpu|other"


def test_read_runoff_balances_near_ties():
    from functools import partial

    from dabsn.kernels.autotune import _near_tie_runoff

    # flash vs chunked is the read pair; production uses margin 1.2 for it.
    _read_runoff = partial(_near_tie_runoff, margin=1.2)

    calls = []
    def measure(name):
        calls.append(name)
        if len(calls) == 2:
            return 100.0
        return 1.0 if name == "flash" else 1.1

    timings = {"flash": 1.1, "chunked": 1.0}
    _read_runoff(timings, measure)
    assert timings == {"flash": 1.0, "chunked": 1.1}
    assert sum(i for i, name in enumerate(calls) if name == "flash") == 14
    _read_runoff({"flash": 1.0, "chunked": 2.0}, measure)
    assert len(calls) == 8
    _read_runoff(timings, lambda _: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError()))
    assert timings == {"chunked": 1.1}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_amp_probe_cache_is_private(monkeypatch, tmp_path):
    from dabsn.core import DABSNCore
    from dabsn.kernels import autotune, core_persistent, read_chunked

    monkeypatch.setenv("DABSN_AUTOTUNE_CACHE", str(tmp_path / "probe.json"))
    monkeypatch.setenv("DABSN_AUTOTUNE", "1")
    autotune.reset()
    seen = []

    def observe(name, x):
        seen.append((name, torch.is_autocast_enabled("cuda"), torch.is_autocast_cache_enabled()))
        return x * 2

    monkeypatch.setattr(DABSNCore, "forward", lambda self, x, **kw: (observe("core", x),))
    monkeypatch.setattr(read_chunked, "admitted_three_way_read_chunked_bank",
                        lambda x, *args, **kw: observe("read", x))
    device = torch.device("cuda")
    try:
        core = DABSNCore(64, 64).cuda()
        x = torch.randn(16, 32, 64, device=device)
        with torch.autocast("cuda", dtype=torch.float16, cache_enabled=True):
            core_persistent.measure_core_route(core, x)
            read_chunked._read_candidates(16, 32, 32, 64, "bank", True,
                                          torch.float16, device, True, "seq")["chunked"]()
            assert torch.is_autocast_cache_enabled()
        assert set(seen) == {("core", True, False), ("read", True, False)}
    finally:
        autotune.reset()


@pytest.mark.parametrize("abi,partial", [("token", False), ("bank", False), ("bank", True)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_large_read_skips_probe_before_allocation(monkeypatch, abi, partial, dtype):
    from dabsn.kernels import _arch, autotune, read_chunked

    for name in (*read_chunked._EXPLICIT, "DABSN_READ_CHUNKED", "DABSN_READ_CHUNKED16"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(autotune, "cached", lambda *_: None)
    monkeypatch.setattr(autotune, "measurable", lambda *_: True)
    monkeypatch.setattr(_arch, "bf16_kernels_supported", lambda _: True)
    monkeypatch.setattr(_arch, "sm_count", lambda _: 132)
    monkeypatch.setattr(read_chunked, "_read_candidates",
                        lambda *_: pytest.fail("allocated oversized read probe"))
    monkeypatch.setattr(autotune, "choose", lambda *_: pytest.fail("timed oversized read"))
    # Only tensor metadata is needed to exercise the actual routing decision.
    from types import SimpleNamespace
    shape = torch.Size((1, 32768, 3904))
    q = SimpleNamespace(shape=shape, numel=shape.numel, dtype=dtype, device=torch.device("cuda"),
                        dim=lambda: 3, is_cuda=True, requires_grad=True)
    assert read_chunked.chunked_read_supported(q, q, abi, geometry="seq", partial=partial)
    monkeypatch.setattr(autotune, "cached", lambda *_: "flash")
    assert not read_chunked.chunked_read_supported(q, q, abi, geometry="seq", partial=partial)


def test_flash_nested_search_budget(monkeypatch):
    from types import SimpleNamespace
    from dabsn.kernels import autotune, read_flash

    for name in ("DABSN_READ_FLASH_CONFIG", "DABSN_READ_FLASH_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(autotune, "cached", lambda *_: None)
    monkeypatch.setattr(autotune, "measurable", lambda *_: True)
    monkeypatch.setattr(read_flash, "_WORKING", {})
    tiles = {"base": {"BH": 512}, "medium": {"BH": 256}, "small": {"BH": 128}}
    monkeypatch.setattr(read_flash, "_tile_candidates", lambda *_: tiles)
    monkeypatch.setattr(read_flash, "_config", lambda *_: tiles["base"])
    searches = []

    def choose(key, device, candidates):
        searches.append((key, set(candidates)))
        return "medium"

    monkeypatch.setattr(autotune, "choose", choose)
    q = SimpleNamespace(shape=(1, 32768, 3904), device=torch.device("cuda"), dtype=torch.float16)
    launches = []
    read_flash._launch("fwd", q, 32768, False, launches.append)
    assert launches == [tiles["base"]]
    assert read_flash._pick_flash_backend(
        "fwd", q, 32768, gather=False, norm=False, seq=True, partial=False,
        run_cuda=None, run_triton=None,
    ) == "triton"
    assert not searches
    q.shape = (1, 8192, 2048)
    read_flash._launch("fwd", q, 8192, False, launches.append)
    assert launches[-1] == tiles["medium"]
    assert len(searches) == 1 and searches[0][1] == {"base", "medium"}
    assert "|tiles=base,medium" in searches[0][0]
    # Both dimensions still round up to 8192, but all three tiles now fit.
    # A partial search must not suppress the complete one in the same process.
    q.shape = (1, 5120, 2048)
    read_flash._launch("fwd", q, 5120, False, launches.append)
    assert len(searches) == 2 and searches[-1][1] == set(tiles)
    assert "|tiles=" not in searches[-1][0]
    read_flash._launch("fwd", q, 5120, False, launches.append)
    assert len(searches) == 2


def test_read_probe_budget_counts_batch_and_bank_length(monkeypatch):
    from dabsn.kernels import autotune, read_chunked

    for name in read_chunked._EXPLICIT:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(autotune, "cached", lambda *_: None)
    monkeypatch.setattr(autotune, "measurable", lambda *_: True)
    probes = []
    monkeypatch.setattr(read_chunked, "_read_candidates", lambda *args: probes.append(args[:4]))
    monkeypatch.setattr(autotune, "choose", lambda *_: "flash")
    q = torch.empty(2, 4096, 2048, device="meta")
    bank = torch.empty(2, 16385, 2048, device="meta")
    assert read_chunked._measured_route(q[:1], bank[:1, :-1], "bank") is False
    assert read_chunked._measured_route(q[:1], bank[:1], "bank") is None
    assert read_chunked._measured_route(q, bank[:, :-1], "bank") is None
    assert probes == [(1, 4096, 16384, 2048)]


def test_read_probe_oom_preserves_default(monkeypatch):
    from dabsn.kernels import autotune, read_chunked

    def oom(*args):
        raise torch.cuda.OutOfMemoryError()

    monkeypatch.setattr(autotune, "cached", lambda *_: None)
    monkeypatch.setattr(autotune, "measurable", lambda *_: True)
    monkeypatch.setattr(read_chunked, "_read_candidates", oom)
    x = torch.empty(2, 128, 64)
    assert read_chunked._measured_route(x, x, "bank", True) is None


def test_bank_tuning_distinguishes_detached_history(monkeypatch):
    from dabsn.kernels import autotune, read_chunked

    calls = []
    monkeypatch.setattr(autotune, "cached", lambda *_: None)
    monkeypatch.setattr(autotune, "measurable", lambda *_: True)
    monkeypatch.setattr(read_chunked, "_read_candidates", lambda *args: args[-2])
    def choose(key, device, partial):
        calls.append((key, partial))
        return "chunked" if partial else "flash"
    monkeypatch.setattr(autotune, "choose", choose)
    q, bank = torch.empty(2, 5, 11), torch.empty(2, 33, 11)
    assert not read_chunked._measured_route(q, bank, "bank")
    assert read_chunked._measured_route(q, bank, "bank", partial=True)
    assert calls[0][0] != calls[1][0]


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
