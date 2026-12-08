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


def _online_backward(route, monkeypatch):
    import dabsn.kernels.core_persistent as cp
    from dabsn import DABSNSequenceLM
    from dabsn.runtime.api import _online_backward_step
    from dabsn.temporal_credit import initial_online_temporal_state

    monkeypatch.setattr(cp, "_FORCED_ROUTE", route)
    torch.manual_seed(0)
    H, B, T, Q = 64, 40, 96, 24
    model = DABSNSequenceLM(53, H, temporal_credit="online").cuda()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.03)
    data = torch.randint(0, 53, (B, T + 1), device="cuda",
                         generator=torch.Generator(device="cuda").manual_seed(2))
    state = initial_online_temporal_state(model, B, stream_policy="reset_each_batch",
                                          stream_ids=tuple(range(B)), device="cuda",
                                          dtype=torch.float32, temporal_chunk_size=Q)
    loss, done, _ = _online_backward_step(model, data[:, :-1], data[:, 1:], temporal_state=state,
                                           temporal_chunk_size=Q, stream_ids=tuple(range(B)))
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    traces = [t.clone() for layer in done.layers for t in layer.core_eligibility.tensors()]
    return loss.detach(), grads, traces


def test_online_backward_routes_agree(monkeypatch):
    la, ga, ta = _online_backward("persistent", monkeypatch)
    lb, gb, tb = _online_backward("stepwise", monkeypatch)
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
    assert first in ("persistent", "stepwise")
    assert online_forward_route(wx, rec, params) == first
    saved = json.loads((tmp_path / "c.json").read_text())
    assert any("|('core_online_v2'," in key and route == first for key, route in saved.items())
    autotune.reset()
