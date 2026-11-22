"""Fused cross-entropy over materialized logits (CUDA, Triton).

Forward: one pass per row -- online max / sum-exp in FP32 and the target logit
-> per-row log-sum-exp and loss. Backward: one pass writing
``(softmax - onehot) * valid * scale`` straight into the logits' dtype. No FP32
copy of the logits and no chunk loop (the PyTorch chunked path makes one FP32
copy per chunk plus ~6 elementwise kernels per chunk).
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only installs
    triton = None
    tl = None
    _HAS_TRITON = False

_BLOCK = 4096


if _HAS_TRITON:

    @triton.jit
    def _ce_fwd(X, TGT, LSE, LOSS, V, stride, ignore, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        base = X + row * stride
        m = tl.full((BLOCK,), float("-inf"), tl.float32)
        s = tl.zeros((BLOCK,), tl.float32)
        for v0 in range(0, V, BLOCK):
            cols = v0 + tl.arange(0, BLOCK)
            x = tl.load(base + cols, cols < V, float("-inf")).to(tl.float32)
            m_new = tl.maximum(m, x)
            safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            s = s * tl.exp(m - safe) + tl.where(x == float("-inf"), 0.0, tl.exp(x - safe))
            m = m_new
        top = tl.max(m, 0)
        total = tl.sum(s * tl.exp(m - top), 0)
        lse = top + tl.log(total)
        tgt = tl.load(TGT + row)
        valid = tgt != ignore
        safe_tgt = tl.where(valid, tgt, 0)
        picked = tl.load(base + safe_tgt).to(tl.float32)
        tl.store(LSE + row, lse)
        tl.store(LOSS + row, tl.where(valid, lse - picked, 0.0))

    @triton.jit
    def _ce_bwd(X, TGT, LSE, SCALE, G, V, stride, gstride, ignore, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        cm = cols < V
        tgt = tl.load(TGT + row)
        valid = tgt != ignore
        scale = tl.load(SCALE) * valid.to(tl.float32)
        lse = tl.load(LSE + row)
        x = tl.load(X + row * stride + cols, cm, 0.0).to(tl.float32)
        g = (tl.exp(x - lse) - (cols == tgt).to(tl.float32)) * scale
        tl.store(G + row * gstride + cols, g.to(G.dtype.element_ty), cm)


def fused_ce_supported(logits: Tensor) -> bool:
    import os

    return (_HAS_TRITON and logits.is_cuda and logits.dim() == 2
            and logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and logits.stride(1) == 1
            and os.environ.get("DABSN_FUSED_CE", "1") == "1")


class FusedLogitsCrossEntropy(torch.autograd.Function):
    """Mean cross-entropy (ignore_index masked) of ``[N, V]`` logits."""

    @staticmethod
    def forward(ctx, logits: Tensor, targets: Tensor, ignore_index: int):
        n, v = logits.shape
        targets = targets.contiguous()
        lse = torch.empty((n,), device=logits.device, dtype=torch.float32)
        loss = torch.empty((n,), device=logits.device, dtype=torch.float32)
        with torch.cuda.device(logits.device):
            _ce_fwd[(n,)](logits, targets, lse, loss, v, logits.stride(0), int(ignore_index),
                          BLOCK=_BLOCK, num_warps=8)
        count = (targets != ignore_index).sum().to(torch.float32).clamp_min(1.0)
        ctx.save_for_backward(logits, targets, lse, count)
        ctx.ignore_index = int(ignore_index)
        return loss.sum() / count

    @staticmethod
    def backward(ctx, grad_output):
        logits, targets, lse, count = ctx.saved_tensors
        n, v = logits.shape
        scale = (grad_output.to(torch.float32) / count).reshape(1)
        grad = torch.empty_like(logits)
        with torch.cuda.device(logits.device):
            _ce_bwd[(n, triton.cdiv(v, _BLOCK))](logits, targets, lse, scale, grad, v,
                                                  logits.stride(0), grad.stride(0),
                                                  ctx.ignore_index, BLOCK=_BLOCK, num_warps=8)
        return grad, None, None


__all__ = ["FusedLogitsCrossEntropy", "fused_ce_supported"]
