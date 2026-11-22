"""The captured stepwise Core loops (one CUDA graph per shape; kernels read
per-call addresses from a device table) against the per-step launches they
replace: equal to the precision's rounding (captured GEMMs may use another
cuBLAS algorithm; tile partials combine in another fixed order) and bitwise
deterministic run to run,
across consecutive calls with fresh tensors (replays with a re-pointed table),
alternating shapes, absent output gradients, FP32 and bf16 autocast.
Negative control: a table pointing at the wrong tensor is caught."""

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
    pytest.mark.skipif(not _ok(), reason="stepwise Core needs Triton >= 3.4"),
]


@pytest.fixture(autouse=True)
def _stepwise(monkeypatch):
    from dabsn.kernels import core_persistent as cp
    from dabsn.kernels.triton import enable_triton_kernels

    enable_triton_kernels(required=True)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    monkeypatch.setattr(cp, "_FORCED_ROUTE", "stepwise")
    cp._STEP_GRAPHS.clear()
    yield
    cp._STEP_GRAPHS.clear()
    torch.set_float32_matmul_precision(previous)


def _core(H, seed=0):
    from dabsn.core import DABSNCore

    torch.manual_seed(seed)
    core = DABSNCore(H, H).cuda()
    with torch.no_grad():
        for name in ("k_s", "k_y", "k_b", "k_n", "k_bias", "r_s", "r_y", "r_b", "r_n",
                     "r_bias", "beta"):
            getattr(core, name).normal_(std=0.3)
    return core


def _step(core, x, cot, autocast, use_all):
    xi = x.detach().clone().requires_grad_()
    core.zero_grad(set_to_none=True)
    ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if autocast
           else torch.autocast("cuda", enabled=False))
    with ctx:
        out = core(xi, return_writes=True, return_cocktail=True)
    traj, nov, plas, expr, write, energy, sat = out[:7]
    loss = (traj.float() * cot).sum()
    if use_all:  # every public output carries gradient
        loss = loss + sum((t.float() * 0.1).sum() for t in (nov, plas, expr, write, energy, sat))
    loss.backward()
    grads = [xi.grad] + [p.grad for p in core.parameters()]
    return [t.detach().clone() for t in out[:7]] + [g.clone() for g in grads if g is not None]


def _run(monkeypatch, graphed, core, inputs, autocast, use_all):
    monkeypatch.setenv("DABSN_STEPWISE_GRAPH", "1" if graphed else "0")
    return [_step(core, x, cot, autocast, use_all) for x, cot in inputs]


def _assert_matches(graphed, eager, autocast=False):
    """Captured vs per-step results agree to the precision's rounding: the
    captured cuBLAS GEMMs may choose another algorithm (last-bit differences
    in the recurrent product) and parameter gradients combine tile partials in
    another fixed order. Bounds are relative to each tensor's scale; a wrong
    address or step gives O(1) errors (negative control)."""
    tol = 2e-2 if autocast else 5e-4
    for call, (a, b) in enumerate(zip(graphed, eager)):
        assert len(a) == len(b)
        for i, (x, y) in enumerate(zip(a, b)):
            scale = max(1.0, float(y.float().abs().max()))
            err = float((x.float() - y.float()).abs().max())
            assert err <= tol * scale, (call, i, err, scale)


@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("use_all", [False, True])
def test_graphed_stepwise_matches_launched_and_is_deterministic(monkeypatch, autocast, use_all):
    from dabsn.kernels import core_persistent as cp

    H = 64
    core = _core(H)
    g = torch.Generator(device="cuda").manual_seed(1)
    # Alternating shapes: two graphs per direction, each replayed with fresh tensors.
    shapes = [(40, 9), (33, 17), (40, 9), (33, 17), (40, 9)]
    inputs = [(torch.randn(B, T, H, device="cuda", generator=g),
               torch.randn(B, T, 2 * H, device="cuda", generator=g)) for B, T in shapes]
    eager = _run(monkeypatch, False, core, inputs, autocast, use_all)
    assert not cp._STEP_GRAPHS
    graphed = _run(monkeypatch, True, core, inputs, autocast, use_all)
    assert len(cp._STEP_GRAPHS) == 4  # (fwd, bwd) x two shapes, reused on replay
    _assert_matches(graphed, eager, autocast)
    # Run to run: two passes of pure replays are bitwise equal.
    again = _run(monkeypatch, True, core, inputs, autocast, use_all)
    third = _run(monkeypatch, True, core, inputs, autocast, use_all)
    for call, (a, b) in enumerate(zip(third, again)):
        for i, (x, y) in enumerate(zip(a, b)):
            assert torch.equal(x, y), ("graphed run-to-run", call, i)


def test_graphed_stepwise_negative_control(monkeypatch):
    """Replays read the table: pointing Wx's slot at Wgx must change results."""
    from dabsn.kernels import core_persistent as cp

    H = 64
    core = _core(H, seed=2)
    g = torch.Generator(device="cuda").manual_seed(3)
    inputs = [(torch.randn(24, 11, H, device="cuda", generator=g),
               torch.randn(24, 11, 2 * H, device="cuda", generator=g)) for _ in range(3)]
    eager = _run(monkeypatch, False, core, inputs, False, False)
    original = cp._point_table

    def swapped(tab, tensors):
        tensors = list(tensors)
        if tab.numel() == 16 and cp._STEP_GRAPHS:
            tensors[0] = tensors[1]
        original(tab, tensors)

    monkeypatch.setattr(cp, "_point_table", swapped)
    graphed = _run(monkeypatch, True, core, inputs, False, False)
    assert not torch.equal(graphed[-1][0], eager[-1][0])


@pytest.mark.parametrize("mode", ["capture_fails", "evict_every_call"])
def test_graphed_stepwise_fallbacks(monkeypatch, mode):
    """A failed capture falls back to launching every step; a cache of one
    graph with alternating shapes evicts and recaptures every call. Both give
    the per-step results."""
    from dabsn.kernels import core_persistent as cp

    H = 64
    core = _core(H, seed=5)
    g = torch.Generator(device="cuda").manual_seed(6)
    shapes = [(24, 7), (17, 12), (24, 7), (17, 12)]
    inputs = [(torch.randn(B, T, H, device="cuda", generator=g),
               torch.randn(B, T, 2 * H, device="cuda", generator=g)) for B, T in shapes]
    eager = _run(monkeypatch, False, core, inputs, False, True)
    if mode == "capture_fails":
        monkeypatch.setattr(cp, "_capture", lambda run: None)
    else:
        monkeypatch.setattr(cp, "_STEP_GRAPH_LIMIT", 1)
    graphed = _run(monkeypatch, True, core, inputs, False, True)
    _assert_matches(graphed, eager)
    if mode == "capture_fails":
        assert all(entry["graph"] is None for entry in cp._STEP_GRAPHS.values())
    else:
        assert len(cp._STEP_GRAPHS) == 1


def test_graphed_stepwise_two_cores_share_operand(monkeypatch):
    """Two cores of one width alternate through the shared recurrent-operand
    copy; each call must read its own core's weights."""
    H = 64
    cores = [_core(H, seed=7), _core(H, seed=8)]
    g = torch.Generator(device="cuda").manual_seed(9)
    x = torch.randn(20, 9, H, device="cuda", generator=g)
    cot = torch.randn(20, 9, 2 * H, device="cuda", generator=g)
    for core in cores:
        monkeypatch.setenv("DABSN_STEPWISE_GRAPH", "0")
        eager = [_step(core, x, cot, True, True)]
        monkeypatch.setenv("DABSN_STEPWISE_GRAPH", "1")
        core._eager = eager
    outs = {0: [], 1: []}
    for _ in range(2):
        for i, core in enumerate(cores):
            outs[i].append(_step(core, x, cot, True, True))
    for i, core in enumerate(cores):
        _assert_matches(outs[i], core._eager * 2, True)
    assert not torch.equal(outs[0][0][0], outs[1][0][0])
