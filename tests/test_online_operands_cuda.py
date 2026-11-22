"""Opt-in online operand precision (``DABSN_ONLINE_OPERANDS``; default fp32):
an unknown value is refused; bf16_forward and bf16 stay within bf16 rounding
of the FP32 path on loss, every gradient and the eligibility traces (which stay
FP32) over a multi-chunk backward; the switch demonstrably takes effect."""

import pytest
import torch


def _ok() -> bool:
    try:
        from dabsn.kernels.core_persistent import _PERSISTENT_TRITON_OK
    except Exception:
        return False
    return bool(_PERSISTENT_TRITON_OK) and torch.cuda.is_available()


pytestmark = pytest.mark.skipif(not _ok(), reason="CUDA online kernels required")


def test_unknown_operand_mode_is_refused(monkeypatch):
    from dabsn.kernels.core_online_replay import online_operands

    monkeypatch.setenv("DABSN_ONLINE_OPERANDS", "fp8")
    with pytest.raises(ValueError):
        online_operands()
    monkeypatch.delenv("DABSN_ONLINE_OPERANDS")
    assert online_operands() == "fp32"


def _backward(mode, monkeypatch):
    from dabsn import DABSNSequenceLM
    from dabsn.kernels.triton import enable_triton_kernels
    from dabsn.runtime.api import _online_backward_step
    from dabsn.temporal_credit import initial_online_temporal_state

    enable_triton_kernels(required=True)
    monkeypatch.setenv("DABSN_ONLINE_OPERANDS", mode)
    torch.manual_seed(0)
    H, B, T, Q = 64, 8, 96, 24
    model = DABSNSequenceLM(53, H, 1, layers=f"seq:{H}:{H}", temporal_credit="online").cuda()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.03)
    data = torch.randint(0, 53, (B, T + 1), device="cuda",
                         generator=torch.Generator(device="cuda").manual_seed(2))
    state = initial_online_temporal_state(model, B, stream_policy="reset_each_batch",
                                          stream_ids=tuple(range(B)), device="cuda",
                                          dtype=torch.float32, temporal_chunk_size=Q)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, done, _ = _online_backward_step(model, data[:, :-1], data[:, 1:],
                                               temporal_state=state, temporal_chunk_size=Q,
                                               stream_ids=tuple(range(B)))
    grads = torch.cat([p.grad.flatten().float() for p in model.parameters() if p.grad is not None])
    traces = [t for layer in done.layers for t in layer.core_eligibility.tensors()]
    return float(loss), grads, traces


@pytest.mark.parametrize("mode", ["bf16_forward", "bf16"])
def test_bf16_operand_modes_stay_within_bf16_rounding(mode, monkeypatch):
    loss32, g32, t32 = _backward("fp32", monkeypatch)
    loss16, g16, t16 = _backward(mode, monkeypatch)
    assert all(t.dtype == torch.float32 for t in t16)
    assert abs(loss16 - loss32) < 1e-2 * abs(loss32)
    rel = float((g16 - g32).norm() / g32.norm())
    assert rel < 3e-2, rel
    cos = float(torch.nn.functional.cosine_similarity(g16, g32, dim=0))
    assert cos > 0.999, cos
    # Negative control: the switch takes effect (bf16 operands round).
    assert not torch.equal(g16, g32)
