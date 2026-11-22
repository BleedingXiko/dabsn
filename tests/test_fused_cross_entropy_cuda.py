"""Fused CUDA cross-entropy over logits vs F.cross_entropy (FP32 upcast):
loss and gradient, FP32 and bf16 logits, ignored targets, a vocab that is not
a multiple of the block; negative control (wrong target) must fail."""

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n,v", [(37, 50257), (300, 4096), (5, 9000), (8, 262144), (3, 17)])
def test_fused_ce_matches_cross_entropy(dtype, n, v):
    from dabsn.kernels.cross_entropy import FusedLogitsCrossEntropy

    g = torch.Generator(device="cuda").manual_seed(0)
    logits = (torch.randn(n, v, device="cuda", generator=g) * 3).to(dtype)
    targets = torch.randint(0, v, (n,), device="cuda", generator=g)
    targets[::4] = -100
    a = logits.clone().requires_grad_()
    ref = F.cross_entropy(a.float(), targets, ignore_index=-100)
    (ref * 1.3).backward()
    b = logits.clone().requires_grad_()
    got = FusedLogitsCrossEntropy.apply(b, targets, -100)
    (got * 1.3).backward()
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
    tol = dict(atol=1e-7, rtol=1e-4) if dtype == torch.float32 else dict(atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(b.grad.float(), a.grad.float(), **tol)
    bad = FusedLogitsCrossEntropy.apply(logits, (targets + 1) % v, -100)
    assert abs(float(bad) - float(ref)) > 1e-2


def test_training_loss_uses_fused_path_above_budget():
    from dabsn.runtime.loss import chunked_cross_entropy_from_logits

    g = torch.Generator(device="cuda").manual_seed(1)
    logits = torch.randn(64, 50257, device="cuda", generator=g, requires_grad=True)
    targets = torch.randint(0, 50257, (64,), device="cuda", generator=g)
    got = chunked_cross_entropy_from_logits(logits, targets, chunk_budget=1 << 16)
    assert got.grad_fn.__class__.__name__.startswith("FusedLogitsCrossEntropy")
    ref = F.cross_entropy(logits, targets)
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
