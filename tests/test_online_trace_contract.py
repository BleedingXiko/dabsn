"""The budget-trace contraction updates the decayed trace in place. It must
equal the original out-of-place form bit for bit (out-of-place ``baddbmm``
copies its input into the result, then runs the same beta=1 GEMM), on CPU and
CUDA, including zero and negative transitions; a wrong decay is caught."""

import pytest
import torch


def _original(initial, coefficient, inputs, weights):
    boundary_response, final_multiplier, future_response, suffix = weights
    batch, steps, state = coefficient.shape
    final = torch.baddbmm(
        initial * final_multiplier.unsqueeze(-1),
        (coefficient * suffix).transpose(1, 2),
        inputs,
    )
    gradient = torch.einsum("bs,bsi->si", boundary_response, initial)
    gradient.addmm_(
        (coefficient * future_response).reshape(batch * steps, state).T,
        inputs.reshape(batch * steps, inputs.shape[-1]),
    )
    return final.contiguous(), gradient


def _case(device, seed=0):
    g = torch.Generator().manual_seed(seed)
    B, T, S, I = 3, 37, 24, 40
    initial = torch.randn(B, S, I, generator=g)
    coefficient = torch.randn(B, T, S, generator=g)
    inputs = torch.randn(B, T, I, generator=g)
    jbb = torch.randn(B, T, S, generator=g)
    jbb[0, 3] = 0.0  # zero transitions
    from dabsn.temporal_credit import _budget_trace_weights

    weights = _budget_trace_weights(jbb.to(device), torch.randn(B, T, S, generator=g).to(device))
    return (initial.to(device), coefficient.to(device), inputs.to(device), weights)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_in_place_contraction_is_bit_identical(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from dabsn.temporal_credit import _contract_budget_trace

    initial, coefficient, inputs, weights = _case(device)
    before = initial.clone()
    new_final, new_grad = _contract_budget_trace(initial, coefficient, inputs, weights)
    old_final, old_grad = _original(initial, coefficient, inputs, weights)
    assert torch.equal(initial, before)  # the incoming trace is not mutated
    assert torch.equal(new_final, old_final)
    assert torch.equal(new_grad, old_grad)
    # Negative control: a different decay must change the trace.
    bad = (weights[0], weights[1] * 1.001, weights[2], weights[3])
    bad_final, _ = _contract_budget_trace(initial, coefficient, inputs, bad)
    assert not torch.equal(bad_final, old_final)
