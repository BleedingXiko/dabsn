"""Batched GEMM with 16-bit operands, FP32 accumulation and FP32 output.

``torch.bmm`` on bf16/fp16 tensors returns a 16-bit result, which would round
read scores and value products that the fused read kernels keep in FP32. This
kernel computes ``C[b] = alpha * A[b] @ B[b] (+ C[b])`` with operands rounded to
the 16-bit dtype (the autocast operand contract) and an FP32 result. Arbitrary
strides, so transposed views need no copy. Deterministic (no atomics).
"""

from __future__ import annotations

import os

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


if _HAS_TRITON:

    @triton.jit
    def _bmm16_kernel(A, B, C, M, N, K, sab, sam, sak, sbb, sbk, sbn, scb, scm, scn, alpha,
                      ACC: tl.constexpr, OP16: tl.constexpr, BM: tl.constexpr,
                      BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr):
        pid = tl.program_id(0)
        bid = tl.program_id(1).to(tl.int64)
        nm = tl.cdiv(M, BM)
        nn = tl.cdiv(N, BN)
        # Grouped ordering for L2 reuse of B tiles.
        group = pid // (GROUP * nn)
        first = group * GROUP
        size = tl.minimum(nm - first, GROUP)
        pm = first + (pid % size)
        pn = (pid % (GROUP * nn)) // size
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        a_ptr = A + bid * sab + rm[:, None] * sam + rk[None, :] * sak
        b_ptr = B + bid * sbb + rk[:, None] * sbk + rn[None, :] * sbn
        for k0 in range(0, K, BK):
            km = (k0 + rk) < K
            a = tl.load(a_ptr, mask=(rm[:, None] < M) & km[None, :], other=0.0)
            b = tl.load(b_ptr, mask=km[:, None] & (rn[None, :] < N), other=0.0)
            acc = tl.dot(a.to(OP16), b.to(OP16), acc)
            a_ptr += BK * sak
            b_ptr += BK * sbk
        acc = acc * alpha
        c_ptr = C + bid * scb + rm[:, None] * scm + rn[None, :] * scn
        cm = (rm[:, None] < M) & (rn[None, :] < N)
        if ACC:
            acc += tl.load(c_ptr, mask=cm, other=0.0)
        tl.store(c_ptr, acc, mask=cm)


# (BM, BN, BK, warps, stages); None: the size rule in ``_tile``.
_FORCED_TILE = None


_DEFAULT_TILE = (64, 64, 32, 4, 3)
_TILE_FAILED: set = set()

_BMM16_TILE_CANDIDATES = (
    ("t128x128x64_w8_s3", (128, 128, 64, 8, 3)),
    ("t64x64x64_w4_s4", (64, 64, 64, 4, 4)),
    ("t64x128x64_w4_s3", (64, 128, 64, 4, 3)),
    ("t128x64x64_w4_s3", (128, 64, 64, 4, 3)),
    ("t64x64x32_w4_s3", (64, 64, 32, 4, 3)),
)
_BMM16_TILE_MAP = dict(_BMM16_TILE_CANDIDATES)


def _bmm16_bucket(n: int) -> int:
    if n <= 64:
        return 64
    if n <= 256:
        return 256
    if n <= 1024:
        return 1024
    return 4096


def _tile(batch: int, M: int, N: int, K: int):
    """Heuristic default tile when autotune is disabled or capturing."""
    if _FORCED_TILE is not None:
        return _FORCED_TILE
    tile = (128, 128, 64, 8, 3) if (M >= 128 and N >= 128 and K >= 256) else (64, 64, 64, 4, 4)
    return _DEFAULT_TILE if tile in _TILE_FAILED else tile


def _choose_bmm16_tile(a: Tensor, b: Tensor, out: Tensor, op_dtype: torch.dtype,
                       op, Bt: int, M: int, N: int, K: int, alpha: float, accumulate: bool):
    """Per-GPU autotuned tile for the Triton bmm16 fallback (distributed-safe)."""
    from . import autotune

    default_tile = _tile(Bt, M, N, K)
    if _FORCED_TILE is not None:
        return default_tile
    pinned = autotune.manual("bmm16")
    if pinned is not None:
        return _BMM16_TILE_MAP[pinned]
    if not autotune.enabled() or torch.cuda.is_current_stream_capturing():
        return default_tile
    key = ("bmm16_tile", str(op_dtype), _bmm16_bucket(M), _bmm16_bucket(N), _bmm16_bucket(K))
    # Use a scratch output buffer during measurement so accumulate=True never mutates caller's out.
    scratch = None

    def _measure(name: str):
        nonlocal scratch
        tile = _BMM16_TILE_MAP[name]
        if tile in _TILE_FAILED:
            raise RuntimeError("tile failed")
        if scratch is None:
            scratch = torch.empty_like(out) if accumulate else out
        BM, BN, BK, warps, stages = tile
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN), Bt)
        with torch.cuda.device(a.device):
            _bmm16_kernel[grid](
                a, b, scratch, M, N, K,
                a.stride(0), a.stride(1), a.stride(2),
                b.stride(0), b.stride(1), b.stride(2),
                scratch.stride(0), scratch.stride(1), scratch.stride(2),
                float(alpha), ACC=False, OP16=op, BM=BM, BN=BN, BK=BK,
                GROUP=8, num_warps=warps, num_stages=stages,
            )

    chosen = autotune.choose(
        key,
        a.device,
        {name: (lambda name=name: _measure(name)) for name, _ in _BMM16_TILE_CANDIDATES},
    )
    return _BMM16_TILE_MAP.get(chosen, default_tile)


def _cublas_ok(a: Tensor, b: Tensor, op_dtype: torch.dtype) -> bool:
    """16-bit operands already in the operand dtype: cuBLAS with FP32 output
    (same contract: 16-bit operands, FP32 accumulation and result)."""
    return (a.is_cuda and a.dtype == op_dtype and b.dtype == op_dtype
            and os.environ.get("DABSN_BMM16_CUBLAS", "1") == "1")


def bmm16(a: Tensor, b: Tensor, *, op_dtype: torch.dtype, out: Tensor | None = None,
          accumulate: bool = False, alpha: float = 1.0) -> Tensor:
    """FP32 ``alpha * a @ b`` (batched [B,M,K] x [B,K,N]) with 16-bit operands.

    ``out`` (FP32 [B,M,N]) receives the result, added to its contents when
    ``accumulate``. Inputs may be any float dtype and any strides."""
    if a.dim() != 3 or b.dim() != 3 or a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1]:
        raise ValueError("bmm16 expects [B,M,K] and [B,K,N]")
    if a.device != b.device or (out is not None and a.device != out.device):
        raise ValueError("bmm16 inputs and output must share a device")
    if op_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("bmm16 operands must be rounded to float16 or bfloat16")
    Bt, M, K = a.shape
    N = b.shape[2]
    if out is None:
        if accumulate:
            raise ValueError("accumulate requires out")
        out = torch.empty((Bt, M, N), device=a.device, dtype=torch.float32)
    if out.dtype != torch.float32 or tuple(out.shape) != (Bt, M, N):
        raise ValueError("bmm16 out must be FP32 [B,M,N]")
    if out.numel() == 0:
        return out
    if K == 0:
        return out if accumulate else out.zero_()
    if _cublas_ok(a, b, op_dtype):
        from .cuda_ext import load_cuda_ext

        ext = load_cuda_ext(a.device)
        if ext is not None and hasattr(ext, "bmm16_cublas_cuda"):
            if ext.bmm16_cublas_cuda(a, b, out, bool(accumulate), float(alpha)):
                return out
        if not accumulate and alpha == 1.0:
            try:
                torch.bmm(a, b, out_dtype=torch.float32, out=out)
                return out
            except (TypeError, RuntimeError):
                pass
        elif accumulate:
            try:
                torch.baddbmm(
                    out, a, b, beta=1.0, alpha=float(alpha), out_dtype=torch.float32, out=out
                )
                return out
            except (TypeError, RuntimeError):
                if K >= 128 and Bt * M * N <= (1 << 24):
                    try:
                        prod = torch.bmm(a, b, out_dtype=torch.float32)
                        out.add_(prod, alpha=float(alpha))
                        return out
                    except (TypeError, RuntimeError):
                        pass
    op = tl.bfloat16 if op_dtype == torch.bfloat16 else tl.float16
    tile = _choose_bmm16_tile(a, b, out, op_dtype, op, Bt, M, N, K, float(alpha), bool(accumulate))
    while True:
        BM, BN, BK, warps, stages = tile
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN), Bt)
        try:
            with torch.cuda.device(a.device):
                _bmm16_kernel[grid](
                    a, b, out, M, N, K,
                    a.stride(0), a.stride(1), a.stride(2),
                    b.stride(0), b.stride(1), b.stride(2),
                    out.stride(0), out.stride(1), out.stride(2),
                    float(alpha), ACC=bool(accumulate), OP16=op, BM=BM, BN=BN, BK=BK,
                    GROUP=8, num_warps=warps, num_stages=stages)
            return out
        except Exception as exc:  # shared memory / registers the GPU lacks
            if tile == _DEFAULT_TILE or "resource" not in type(exc).__name__.lower() + str(exc).lower():
                raise
            _TILE_FAILED.add(tile)
            tile = _DEFAULT_TILE


__all__ = ["bmm16"]
