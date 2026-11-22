"""CPU inference reuses cat(Ug, A) across calls (decode issues one call per
token): outputs equal the gradient-enabled path's bit for bit, the operand is
reused while the weights are unchanged, and an in-place weight update or a
``.data`` swap rebuilds it (negative control: stale weights would leave the
outputs unchanged)."""

import pytest
import torch


@pytest.fixture()
def core():
    from dabsn.core import DABSNCore
    from dabsn.kernels import cpu

    if not cpu.enable_native_cpu_kernels(required=False).get("core_scan"):
        pytest.skip("native CPU extension unavailable")
    cpu._INFER_RECURRENT.clear()
    cpu._INFER_ARGS.clear()
    torch.manual_seed(0)
    return DABSNCore(16, 16)


def _outs(core, x, grad: bool):
    with torch.set_grad_enabled(grad):
        return [t.detach().clone() for t in core(x, return_writes=True, return_cocktail=True)]


def test_cached_recurrent_operand_matches_and_refreshes(core, monkeypatch):
    """The registered op's CPU kernel (direct inference path off)."""
    from dabsn.kernels import cpu

    monkeypatch.setenv("DABSN_CPU_INFER_DIRECT", "0")

    x = torch.randn(2, 5, 16, generator=torch.Generator().manual_seed(1))
    first = _outs(core, x, False)
    assert len(cpu._INFER_RECURRENT) == 1
    cached = next(iter(cpu._INFER_RECURRENT.values()))[3]
    again = _outs(core, x, False)
    assert next(iter(cpu._INFER_RECURRENT.values()))[3] is cached
    reference = _outs(core, x, True)
    for a, b, c in zip(first, again, reference):
        assert torch.equal(a, b) and torch.equal(a, c)

    with torch.no_grad():
        core.Ug.weight.add_(0.05)
    updated = _outs(core, x, False)
    assert not torch.equal(updated[0], first[0])
    for a, b in zip(updated, _outs(core, x, True)):
        assert torch.equal(a, b)

    core.A.weight.data = core.A.weight.data * 0.5
    swapped = _outs(core, x, False)
    assert not torch.equal(swapped[0], updated[0])
    for a, b in zip(swapped, _outs(core, x, True)):
        assert torch.equal(a, b)


def _state_outs(core, x, state):
    with torch.no_grad():
        result, final = core.forward_from_state(
            x, initial_state=state, return_writes=True, return_cocktail=True,
            return_final_state=True)
    return [t.clone() for t in (*result, *final)]


def test_direct_inference_equals_registered_op(core, monkeypatch):
    """Gradient-free CPU calls run the native forward directly: every output
    and the final state equal the registered op's bit for bit, with carried
    state; a parameter update reaches the direct path (negative control:
    stale cached arguments would reproduce the old outputs)."""
    from dabsn.kernels import cpu

    g = torch.Generator().manual_seed(4)
    x = torch.randn(3, 6, 16, generator=g)
    state = (torch.randn(3, 16, generator=g), torch.rand(3, 16, generator=g),
             torch.rand(3, 16, generator=g))
    direct = _state_outs(core, x, state)
    assert len(cpu._INFER_ARGS) == 1
    monkeypatch.setenv("DABSN_CPU_INFER_DIRECT", "0")
    registered = _state_outs(core, x, state)
    assert len(direct) == len(registered) == 10
    for a, b in zip(direct, registered):
        assert torch.equal(a, b)

    with torch.no_grad():
        core.k_s.add_(0.2)
    registered2 = _state_outs(core, x, state)
    monkeypatch.setenv("DABSN_CPU_INFER_DIRECT", "1")
    direct2 = _state_outs(core, x, state)
    assert not torch.equal(direct2[1], direct[1])
    for a, b in zip(direct2, registered2):
        assert torch.equal(a, b)
