"""The online core forward's measured layout (persistent vs stepwise, both
FP32 operands and tapes): the two layouts agree to FP32 summation order on
every tape, online extra and final state; a whole multi-chunk online backward
(traces carried across chunks) agrees on loss, every gradient and every
eligibility trace; the route is measured once and cached. Negative control:
stepwise without the online extras is caught."""

import json

import pytest
import torch


def _ok() -> bool:
    try:
        from dabsn.kernels.core_persistent import _PERSISTENT_TRITON_OK
    except Exception:
        return False
    return bool(_PERSISTENT_TRITON_OK)


pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.skipif(not _ok(), reason="persistent/stepwise core needs Triton >= 3.4"),
]


@pytest.fixture(autouse=True)
def _ieee():
    from dabsn.kernels.triton import enable_triton_kernels

    enable_triton_kernels(required=True)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


def _close(a, b, rel=1e-4):
    scale = max(1.0, float(b.abs().max()))
    err = float((a.double() - b.double()).abs().max())
    assert err <= rel * scale, (err, scale)


def _forward(route, B=40, T=23, H=64, extras_ok=True, monkeypatch=None):
    from dabsn.core import DABSNCore
    from dabsn.kernels import core_persistent as cp

    torch.manual_seed(0)
    core = DABSNCore(H, H).cuda()
    g = torch.Generator(device="cuda").manual_seed(1)
    wx = torch.randn(B, T, H, device="cuda", generator=g)
    wgx = torch.randn(B, T, H, device="cuda", generator=g)
    params = (core.beta, core.log_kappa, core.logit_recover, core.k_s, core.k_y, core.k_b,
              core.k_n, core.k_bias, core.r_s, core.r_y, core.r_b, core.r_n, core.r_bias,
              core.logit_saturation_decay, core.k_saturation, core.r_saturation,
              core.logit_alpha, core.log_lambda, core.logit_saturation_suppress)
    state = (torch.randn(B, H, device="cuda", generator=g) * 0.3,
             torch.rand(B, H, device="cuda", generator=g),
             torch.rand(B, H, device="cuda", generator=g))
    rec = cp.recurrent_operand(core.Ug.weight, core.A.weight, torch.float32)
    with torch.no_grad():
        return cp.persistent_forward_tapes(wx, wgx, rec, params, state, tape_dtype=torch.float32,
                                           online_extras=extras_ok, route=route)


@pytest.mark.parametrize("graph", ["0", "1"])
def test_online_native_stepwise_all_tapes(graph, monkeypatch):
    from dabsn.kernels.cuda_ext import load_cuda_ext

    ext = load_cuda_ext(torch.device("cuda"))
    if ext is None:
        pytest.skip("native extension unavailable")
    launches = []
    def track(fn):
        def wrapper(*args):
            ok = fn(*args)
            launches.append(ok)
            return ok
        return wrapper
    for suffix in ("", "_tab"):
        name = f"launch_core_stepwise_fwd{suffix}_cuda"
        monkeypatch.setattr(ext, name, track(getattr(ext, name)))
    monkeypatch.setenv("DABSN_STEPWISE_GRAPH", graph)
    monkeypatch.setenv("DABSN_STEPWISE_CPP", "auto")
    for b, h in ((3, 127), (8, 2048)):
        ref = _forward("stepwise", B=b, T=17, H=h)
        launches.clear()
        actual = _forward("stepwise_cpp", B=b, T=17, H=h)
        assert any(launches)
        assert len(actual) == len(ref) == 17
        for a, e in zip(actual, ref):
            _close(a, e, 1e-5)


@pytest.mark.parametrize("graph", ["0", "1"])
def test_gemv_all_tapes(graph, monkeypatch):
    from dabsn.kernels import core_persistent as cp
    monkeypatch.setenv("DABSN_STEPWISE_GRAPH", graph)
    monkeypatch.setenv("DABSN_STEPWISE_CPP", "auto")
    for b, h in ((3, 127), (4, 4096)):
        assert cp._gemv_candidate(b, torch.float32, torch.device("cuda")) is not None
        ref = _forward("stepwise", B=b, T=23, H=h)
        routes = ["stepwise_gemv"]
        if graph == "1":
            routes += ["stepwise_cpp_gemv", "stepwise_cpp_pipeline"]
        for route in routes:
            actual = _forward(route, B=b, T=23, H=h)
            assert len(ref) == len(actual) == 17
            for x, y in zip(actual, ref):
                _close(x, y, 1e-4)
            if route.startswith("stepwise_cpp"):
                code = 2 if route.endswith("pipeline") else 1
                assert any(key[0] == "fwd" and ("cpp", code) in key for key in cp._STEP_GRAPHS)


@pytest.mark.parametrize("graph", ["0", "1"])
def test_online_triton_tiles(monkeypatch, graph):
    from dabsn.kernels import core_persistent as cp
    monkeypatch.setenv("DABSN_STEPWISE_GRAPH", graph)
    monkeypatch.setenv("DABSN_STEPWISE_CPP", "auto")
    reference = _forward("stepwise", B=37, H=257)
    for route, tile in cp._STEPWISE_TUNED_TILES.items():
        actual = _forward(route, B=37, H=257)
        assert len(actual) == len(reference) == 17
        for x, y in zip(actual, reference):
            _close(x, y)
        if graph == "1":
            assert any(key[0] == "fwd" and ("gemm", tile) in key for key in cp._STEP_GRAPHS)


def test_online_native_batch_rows(monkeypatch):
    from dabsn.kernels import core_persistent as cp
    monkeypatch.setenv("DABSN_STEPWISE_GRAPH", "1")
    monkeypatch.setenv("DABSN_STEPWISE_CPP", "auto")
    reference = _forward("stepwise_cpp", B=37, H=257)
    for route in cp._batch_routes(37):
        actual = _forward(route, B=37, H=257)
        assert len(actual) == len(reference) == 17
        for x, y in zip(actual, reference):
            _close(x, y)


def test_online_forward_layouts_agree():
    a = _forward("persistent")
    b = _forward("stepwise")
    assert len(a) == len(b) == 17  # 8 tapes, 3 final states, 6 online extras
    for x, y in zip(a, b):
        _close(x, y, 1e-5)


def test_online_forward_negative_control():
    """Stepwise without the online extras leaves the six extra tapes unwritten."""
    a = _forward("persistent")
    b = _forward("stepwise", extras_ok=False)
    assert len(b) == 11 and len(a) == 17  # the extras are missing entirely
    with pytest.raises(AssertionError):
        _close(a[11], torch.zeros_like(a[11]), 1e-5)


def _online_backward(route, monkeypatch, shape=(64, 40, 96, 24)):
    import dabsn.kernels.core_persistent as cp
    from dabsn import DABSNSequenceLM
    from dabsn.runtime.api import _online_backward_step
    from dabsn.temporal_credit import initial_online_temporal_state

    monkeypatch.setattr(cp, "_FORCED_ROUTE", route)
    torch.manual_seed(0)
    H, B, T, Q = shape
    model = DABSNSequenceLM(53, H, temporal_credit="online").cuda()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.03)
    data = torch.randint(0, 53, (B, T + 1), device="cuda",
                         generator=torch.Generator(device="cuda").manual_seed(2))
    state = initial_online_temporal_state(model, B, stream_policy="reset_each_batch",
                                          stream_ids=tuple(range(B)), device="cuda",
                                          dtype=torch.float32, temporal_chunk_size=Q)
    initial = state.layers[0].core_eligibility.tensors()
    versions = tuple(x._version for x in initial)
    loss, done, _ = _online_backward_step(model, data[:, :-1], data[:, 1:], temporal_state=state,
                                           temporal_chunk_size=Q, stream_ids=tuple(range(B)))
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    traces = [t.clone() for layer in done.layers for t in layer.core_eligibility.tensors()]
    assert tuple(x._version for x in initial) == versions
    assert all(torch.count_nonzero(x) == 0 for x in initial)
    return loss.detach(), grads, traces


def test_private_reset_is_released_after_second_chunk(monkeypatch):
    from torch.multiprocessing.reductions import StorageWeakRef
    from dabsn.kernels import core_online_replay as replay

    monkeypatch.setenv("DABSN_CORE_TRACE_LAYOUT", "auto")
    reset, contract = replay._reset_pair, replay._contract_budget_pair
    initial = []
    expired = []

    def observe_reset(first, second, *args, **kwargs):
        initial.extend(StorageWeakRef(t.untyped_storage()) for t in (first, second))
        return reset(first, second, *args, **kwargs)

    def observe_contract(*args, **kwargs):
        expired.append(sum(ref.expired() for ref in initial))
        return contract(*args, **kwargs)

    monkeypatch.setattr(replay, "_reset_pair", observe_reset)
    monkeypatch.setattr(replay, "_contract_budget_pair", observe_contract)
    _online_backward("stepwise_cpp_rows_8", monkeypatch, (128, 16, 96, 24))
    # Chunk two consumes the reset's four matrices. Chunks three and four
    # should retain only the current boundary, even in the same update.
    assert expired == [0, 0, 4, 4, 4, 4]


def test_private_reset_trace_reuse(monkeypatch):
    from dabsn.kernels import core_online_replay as replay
    original = replay._reset_pair
    calls = []
    def check(first, second, *args, **kwargs):
        assert not torch.count_nonzero(first) and not torch.count_nonzero(second)
        result = original(first, second, *args, **kwargs)
        assert result[0] is first and result[1] is second
        calls.append(1)
        return result
    monkeypatch.setattr(replay, "_reset_pair", check)
    monkeypatch.setenv("DABSN_CORE_TRACE_LAYOUT", "fused")
    expected = _online_backward("stepwise_cpp_rows_8", monkeypatch, (128, 16, 96, 24))
    assert not calls
    monkeypatch.setenv("DABSN_CORE_TRACE_LAYOUT", "auto")
    result = _online_backward("stepwise_cpp_rows_8", monkeypatch, (128, 16, 96, 24))
    assert len(calls) == 2  # two matrix pairs and only the first of four chunks
    torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("route", ["stepwise_cpp_gemv", "stepwise_cpp_pipeline"])
def test_native_online_multichunk(route, monkeypatch):
    from dabsn.kernels import core_persistent as cp
    monkeypatch.setenv("DABSN_STEPWISE_CPP", "auto")
    monkeypatch.setenv("DABSN_STEPWISE_GRAPH", "1")
    monkeypatch.setenv("DABSN_CORE_TRACE_LAYOUT", "fused")
    shape = (256, 4, 96, 24)
    assert cp._gemv_candidate(4, torch.float32, torch.device("cuda"), 256) is not None
    loss, grads, traces = _online_backward("stepwise_gemv", monkeypatch, shape)
    actual, new_grads, new_traces = _online_backward(route, monkeypatch, shape)
    code = 2 if route.endswith("pipeline") else 1
    assert any(key[0] == "fwd" and key[2:5] == (4, 24, 256) and ("cpp", code) in key
               for key in cp._STEP_GRAPHS)
    _close(actual, loss, 1e-5)
    assert grads.keys() == new_grads.keys()
    for name in grads:
        _close(new_grads[name], grads[name])
    assert len(new_traces) == len(traces) > 0
    for a, b in zip(new_traces, traces):
        _close(a, b)


@pytest.mark.parametrize("layout", ["packed", "separate", "fused", "auto"])
def test_online_backward_routes_agree(monkeypatch, layout, tmp_path):
    if layout == "auto":
        from dabsn.kernels import autotune
        monkeypatch.setenv("DABSN_AUTOTUNE", "1")
        monkeypatch.setenv("DABSN_AUTOTUNE_CACHE", str(tmp_path / "online.json"))
        autotune.reset()
    monkeypatch.setenv("DABSN_CORE_TRACE_LAYOUT", "packed")
    la, ga, ta = _online_backward("persistent", monkeypatch)
    monkeypatch.setenv("DABSN_CORE_TRACE_LAYOUT", layout)
    lb, gb, tb = _online_backward("stepwise", monkeypatch)
    if layout == "auto":
        saved = json.loads((tmp_path / "online.json").read_text())
        autotune.reset()
        assert any("core_trace_v2" in key for key in saved)
    _close(lb, la, 1e-5)
    assert set(ga) == set(gb)
    for name in ga:
        _close(gb[name], ga[name], 1e-4)
    for x, y in zip(tb, ta):
        _close(x, y, 1e-4)


def test_online_route_measured_and_cached(tmp_path, monkeypatch):
    from dabsn.kernels import autotune
    from dabsn.kernels.core_persistent import online_forward_route, recurrent_operand
    from dabsn.core import DABSNCore

    monkeypatch.setenv("DABSN_AUTOTUNE", "1")
    monkeypatch.setenv("DABSN_AUTOTUNE_CACHE", str(tmp_path / "c.json"))
    autotune.reset()
    core = DABSNCore(64, 64).cuda()
    params = (core.beta, core.log_kappa, core.logit_recover, core.k_s, core.k_y, core.k_b,
              core.k_n, core.k_bias, core.r_s, core.r_y, core.r_b, core.r_n, core.r_bias,
              core.logit_saturation_decay, core.k_saturation, core.r_saturation,
              core.logit_alpha, core.log_lambda, core.logit_saturation_suppress)
    wx = torch.randn(40, 31, 64, device="cuda")
    rec = recurrent_operand(core.Ug.weight, core.A.weight, torch.float32)
    first = online_forward_route(wx, rec, params)
    from dabsn.kernels import core_persistent as cp
    assert first in ("persistent", "stepwise", "stepwise_cpp", *cp._batch_routes(40),
                      *cp._STEPWISE_TUNED_TILES)
    assert online_forward_route(wx, rec, params) == first
    saved = json.loads((tmp_path / "c.json").read_text())
    assert any("|('core_online_v2'," in key and route == first for key, route in saved.items())
    autotune.reset()
