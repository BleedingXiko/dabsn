"""CPU numerics tests for the chunked fused linear+cross-entropy (Phase 4).

The chunked loss must match the naive readout+F.cross_entropy in value and in
every gradient (hidden, readout weight, readout bias) within FP32 tolerance, and
be invariant to the chunk size -- otherwise the memory win would change the math.
"""

from __future__ import annotations

import pytest
import torch

from dabsn.runtime.loss import (
    chunked_cross_entropy_from_logits,
    chunked_linear_cross_entropy,
)


def _naive(hidden, weight, bias, targets, ignore_index=-100):
    import torch.nn.functional as F

    # Preserve the input precision (FP64 in these tests) so the comparison
    # against the chunked loss -- which promotes to at least FP32, i.e. keeps
    # FP64 here -- is an exactness check, not a precision-mismatch.
    logits = F.linear(hidden, weight, bias)
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=ignore_index
    )


def test_forward_matches_naive_cross_entropy():
    torch.manual_seed(0)
    B, T, H, V = 2, 6, 8, 40
    hidden = torch.randn(B, T, H, dtype=torch.float64)
    weight = torch.randn(V, H, dtype=torch.float64)
    bias = torch.randn(V, dtype=torch.float64)
    targets = torch.randint(0, V, (B, T))
    ref = _naive(hidden, weight, bias, targets)
    # Force chunking with a tiny budget.
    got = chunked_linear_cross_entropy(hidden, weight, bias, targets, chunk_budget=1)
    torch.testing.assert_close(got, ref, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("chunk_budget", [1, 7 * 40, 10_000])
def test_backward_grads_match_and_are_chunk_invariant(chunk_budget):
    torch.manual_seed(1)
    B, T, H, V = 3, 5, 7, 50
    hidden = torch.randn(B, T, H, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(V, H, dtype=torch.float64, requires_grad=True)
    bias = torch.randn(V, dtype=torch.float64, requires_grad=True)
    targets = torch.randint(0, V, (B, T))

    hidden_r = hidden.detach().clone().requires_grad_(True)
    weight_r = weight.detach().clone().requires_grad_(True)
    bias_r = bias.detach().clone().requires_grad_(True)

    loss = chunked_linear_cross_entropy(hidden, weight, bias, targets, chunk_budget=chunk_budget)
    loss.backward()
    ref = _naive(hidden_r, weight_r, bias_r, targets)
    ref.backward()

    torch.testing.assert_close(loss, ref, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(hidden.grad, hidden_r.grad, rtol=1e-8, atol=1e-8)
    torch.testing.assert_close(weight.grad, weight_r.grad, rtol=1e-8, atol=1e-8)
    torch.testing.assert_close(bias.grad, bias_r.grad, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_bf16_chunked_loss_matches_autocast_reference_and_optional_fp32_products(
    monkeypatch, weight_dtype
):
    import torch.nn.functional as F

    torch.manual_seed(12)
    hidden = torch.randn(17, 11, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(31, 11, dtype=weight_dtype, requires_grad=True)
    bias = torch.randn(31, dtype=weight_dtype, requires_grad=True)
    targets = torch.randint(weight.shape[0], (hidden.shape[0],))

    # Default under BF16 autocast: matches PyTorch's F.cross_entropy(F.linear(...).float(), y)
    # with BF16 gradient GEMMs and FP32 softmax + weight-gradient accumulation.
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ref_loss = F.cross_entropy(F.linear(hidden, weight, bias).float(), targets)
        got_loss = chunked_linear_cross_entropy(
            hidden, weight, bias, targets, chunk_budget=weight.shape[0] * 3,
        )
    torch.testing.assert_close(got_loss, ref_loss)
    ref_grads = torch.autograd.grad(ref_loss, (hidden, weight, bias))
    got_grads = torch.autograd.grad(got_loss, (hidden, weight, bias))
    for got, want in zip(got_grads, ref_grads):
        torch.testing.assert_close(got, want, atol=5e-3, rtol=2e-2)

    # Explicit opt-in FP32 gradient products still preserve exact FP32 matmul contract.
    monkeypatch.setenv("DABSN_LOSS_FP32_GRAD_PRODUCTS", "1")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected_logits = F.linear(hidden, weight, bias).float()
        loss_fp32 = chunked_linear_cross_entropy(
            hidden, weight, bias, targets, chunk_budget=weight.shape[0] * 3,
        )
    prob = torch.softmax(expected_logits.detach(), dim=-1)
    prob[torch.arange(targets.numel()), targets] -= 1
    prob.div_(targets.numel())
    expected = (prob @ weight.detach().float(), prob.t() @ hidden.detach().float(), prob.sum(0))
    for got, want in zip(torch.autograd.grad(loss_fp32, (hidden, weight, bias)), expected):
        torch.testing.assert_close(got, want.to(got.dtype), atol=1e-7, rtol=1e-6)


def test_ignore_index_masks_positions():
    torch.manual_seed(2)
    B, T, H, V = 2, 8, 6, 30
    hidden = torch.randn(B, T, H, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(V, H, dtype=torch.float64, requires_grad=True)
    bias = torch.randn(V, dtype=torch.float64, requires_grad=True)
    targets = torch.randint(0, V, (B, T))
    targets[:, ::2] = -100  # mask half the positions

    hidden_r = hidden.detach().clone().requires_grad_(True)
    weight_r = weight.detach().clone().requires_grad_(True)
    bias_r = bias.detach().clone().requires_grad_(True)

    loss = chunked_linear_cross_entropy(
        hidden, weight, bias, targets, chunk_budget=1, ignore_index=-100
    )
    loss.backward()
    ref = _naive(hidden_r, weight_r, bias_r, targets, ignore_index=-100)
    ref.backward()

    torch.testing.assert_close(loss, ref, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(hidden.grad, hidden_r.grad, rtol=1e-8, atol=1e-8)
    torch.testing.assert_close(weight.grad, weight_r.grad, rtol=1e-8, atol=1e-8)


def test_small_model_takes_exact_single_shot_path():
    # Under the budget, the exact F.cross_entropy path is used (no Function).
    torch.manual_seed(3)
    B, T, H, V = 2, 4, 5, 16
    hidden = torch.randn(B, T, H, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(V, H, dtype=torch.float64, requires_grad=True)
    bias = torch.randn(V, dtype=torch.float64, requires_grad=True)
    targets = torch.randint(0, V, (B, T))
    # Huge budget -> single shot; still must equal naive.
    got = chunked_linear_cross_entropy(hidden, weight, bias, targets, chunk_budget=1 << 30)
    ref = _naive(hidden, weight, bias, targets)
    torch.testing.assert_close(got, ref, rtol=1e-9, atol=1e-9)


def test_from_logits_variant_matches():
    torch.manual_seed(4)
    N, V = 37, 60
    logits = torch.randn(N, V, dtype=torch.float64)
    targets = torch.randint(0, V, (N,))
    import torch.nn.functional as F

    ref = F.cross_entropy(logits, targets)
    got = chunked_cross_entropy_from_logits(logits, targets, chunk_budget=1)
    torch.testing.assert_close(got, ref, rtol=1e-9, atol=1e-9)


def test_off_env_forces_exact(monkeypatch):
    monkeypatch.setenv("DABSN_LOSS_CHUNK_SCORES", "off")
    torch.manual_seed(5)
    B, T, H, V = 2, 6, 8, 40
    hidden = torch.randn(B, T, H, dtype=torch.float64)
    weight = torch.randn(V, H, dtype=torch.float64)
    bias = torch.randn(V, dtype=torch.float64)
    targets = torch.randint(0, V, (B, T))
    got = chunked_linear_cross_entropy(hidden, weight, bias, targets)
    ref = _naive(hidden, weight, bias, targets)
    torch.testing.assert_close(got, ref, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("chunk_budget", [1, 60 * 5, 60 * 36])
def test_from_logits_gradient_matches_cross_entropy(chunk_budget):
    """The chunked from-logits loss writes its gradient directly: it must equal
    F.cross_entropy's gradient (FP64, with ignored targets), at every chunking."""
    import torch.nn.functional as F

    torch.manual_seed(6)
    N, V = 37, 60
    logits = torch.randn(N, V, dtype=torch.float64, requires_grad=True)
    targets = torch.randint(0, V, (N,))
    targets[::5] = -100
    ref = F.cross_entropy(logits, targets, ignore_index=-100)
    (g_ref,) = torch.autograd.grad(ref * 1.7, logits)
    got = chunked_cross_entropy_from_logits(logits, targets, chunk_budget=chunk_budget)
    (g_got,) = torch.autograd.grad(got * 1.7, logits)
    torch.testing.assert_close(got, ref, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(g_got, g_ref, rtol=1e-12, atol=1e-12)
    small = torch.randn(7, 11, dtype=torch.float64, requires_grad=True)
    tgt = torch.randint(0, 11, (7,))
    assert torch.autograd.gradcheck(
        lambda x: chunked_cross_entropy_from_logits(x, tgt, chunk_budget=11 * 2), (small,))
    # Negative control: a gradient missing the one-hot term is caught.
    assert not torch.allclose(g_got, torch.softmax(logits, -1).detach() * 1.7 / 30, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("autocast", [False, True])
def test_cuda_fused_chunked_linear_gradient_preserves_fp32_products(monkeypatch, autocast):
    pytest.importorskip("triton")
    if autocast and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 CUDA required")
    x = torch.randn(23, 49, device="cuda").requires_grad_()
    weight = torch.randn(5003, 49, device="cuda").requires_grad_()
    bias = torch.randn(5003, device="cuda").requires_grad_()
    target = torch.randint(0, weight.shape[0], (x.shape[0],), device="cuda")
    target[::5] = -37

    def run(flag):
        monkeypatch.setenv("DABSN_FUSED_LINEAR_CE", flag)
        with torch.autocast("cuda", enabled=autocast, dtype=torch.bfloat16):
            loss = chunked_linear_cross_entropy(
                x, weight, bias, target, chunk_budget=weight.shape[0] * 4, ignore_index=-37
            )
        return loss.detach(), *torch.autograd.grad(loss, (x, weight, bias))

    for actual, expected in zip(run("1"), run("0")):
        torch.testing.assert_close(actual, expected, atol=8e-6, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_train_step_uses_chunked_lm_projection_and_updates_weights(monkeypatch):
    from copy import deepcopy

    from dabsn import DABSNSequenceLM
    from dabsn.runtime import train_step

    pytest.importorskip("triton")
    original = DABSNSequenceLM(101, hidden_dim=32).cuda()
    candidate = deepcopy(original)
    tokens = torch.randint(101, (2, 9), device="cuda")
    targets = torch.randint(101, tokens.shape, device="cuda")
    targets[:, 3] = -100
    previous = candidate.readout.weight.detach().clone()
    reference_loss = train_step(original, tokens, targets, torch.optim.SGD(original.parameters(), lr=0.1))
    monkeypatch.setenv("DABSN_FUSED_LINEAR_CE", "1")
    monkeypatch.setenv("DABSN_LOSS_CHUNK_SCORES", "505")

    import torch.nn.functional as F

    linear = F.linear
    chunk_sizes = []

    def watch_projection(hidden, weight, bias=None):
        if weight is candidate.readout.weight:
            chunk_sizes.append(hidden.shape[0])
        return linear(hidden, weight, bias)

    monkeypatch.setattr(F, "linear", watch_projection)
    loss = train_step(candidate, tokens, targets, torch.optim.SGD(candidate.parameters(), lr=0.1))
    assert loss == pytest.approx(reference_loss, abs=1e-5)
    assert chunk_sizes == [5, 5, 5, 3] * 2
    assert not torch.equal(previous, candidate.readout.weight)
    for actual, expected in zip(candidate.parameters(), original.parameters()):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
