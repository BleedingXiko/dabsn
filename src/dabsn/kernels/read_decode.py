"""Few-query admitted read against a long bank, inference only (CUDA, Triton).

Decode and carried-memory queries score a handful of rows against a bank that
can hold tens of thousands of entries. The training paths materialize the bank
operands (gathered values, normalized keys, next values; 16-bit copies) -- 3-5
bank-sized tensors per query, which dominates a decode step. Here the bank is
read in place by row index:

1. scores: ``raw[q, n] = <q_hat, w[krow_n]> / max(|w[krow_n]|, eps)`` -- the
   key norm accumulates in the same pass as the dot (one read of the bank);
2. the chunked read's fused softmax glue (``read_chunk_glue``), split over
   columns when the rows alone cannot fill the device;
3. values: ``out[q] = sum_n wsp[q, n] w[krow_n] + wi[q, n] w[nrow_n]`` as a
   split-K gather-GEMM (deterministic partial sums, no atomics).

Same equations and masks as ``read_chunked`` (to the rounding of normalizing
after the dot instead of before it); no autograd.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import Tensor

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only installs
    triton = None
    tl = None
    _HAS_TRITON = False

_INVALID = 1 << 30


if _HAS_TRITON:

    @triton.jit
    def _scores_kernel(Q, W, KROW, RAW, QN, N, H, s_qb, s_qr, s_wb, s_ws, s_kb, s_rb, s_rq,
                       USE16: tl.constexpr, OP: tl.constexpr, INP: tl.constexpr, BQ: tl.constexpr,
                       BN: tl.constexpr, BH: tl.constexpr):
        b = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        cm = cols < N
        krow = tl.load(KROW + b * s_kb + cols, cm, 0).to(tl.int64)
        for q0 in range(0, QN, BQ):
            qrows = q0 + tl.arange(0, BQ)
            qm = qrows < QN
            acc = tl.zeros((BQ, BN), tl.float32)
            ss = tl.zeros((BN,), tl.float32)
            for h0 in range(0, H, BH):
                hs = h0 + tl.arange(0, BH)
                hm = hs < H
                w = tl.load(W + b * s_wb + krow[:, None] * s_ws + hs[None, :],
                            cm[:, None] & hm[None, :], 0.0)
                wf = w.to(tl.float32)
                ss += tl.sum(wf * wf, 1)
                q = tl.load(Q + b * s_qb + qrows[:, None] * s_qr + hs[None, :],
                            qm[:, None] & hm[None, :], 0.0)
                if not USE16:
                    acc = tl.dot(q, tl.trans(wf), acc, input_precision=INP)
                else:
                    acc = tl.dot(q.to(OP), tl.trans(w.to(OP)), acc)
            inv = 1.0 / tl.maximum(tl.sqrt(ss), 1e-12)
            tl.store(RAW + b * s_rb + qrows[:, None] * s_rq + cols[None, :], acc * inv[None, :],
                     qm[:, None] & cm[None, :])

    @triton.jit
    def _values_kernel(WSP, WI, W, VN, KROW, NROW, PART, NB, QN, N, H, SPAN, s_wb, s_ws, s_kb,
                       s_vb, s_vs,
                       USE16: tl.constexpr, OP: tl.constexpr, INP: tl.constexpr, BQ: tl.constexpr,
                       BN: tl.constexpr, BH: tl.constexpr):
        b = tl.program_id(0).to(tl.int64)
        hs = tl.program_id(1) * BH + tl.arange(0, BH)
        hm = hs < H
        sp = tl.program_id(2)
        c_lo = sp * SPAN
        c_hi = tl.minimum(N, c_lo + SPAN)
        for q0 in range(0, QN, BQ):
            qrows = q0 + tl.arange(0, BQ)
            qm = qrows < QN
            acc = tl.zeros((BQ, BH), tl.float32)
            for n0 in range(c_lo, c_hi, BN):
                cols = n0 + tl.arange(0, BN)
                cm = cols < c_hi
                kr = tl.load(KROW + b * s_kb + cols, cm, 0).to(tl.int64)
                nr = tl.load(NROW + b * s_kb + cols, cm, 0).to(tl.int64)
                wm = qm[:, None] & cm[None, :]
                woff = (b * QN + qrows[:, None]) * N + cols[None, :]
                ws = tl.load(WSP + woff, wm, 0.0)
                wi = tl.load(WI + woff, wm, 0.0)
                vm = cm[:, None] & hm[None, :]
                v = tl.load(W + b * s_wb + kr[:, None] * s_ws + hs[None, :], vm, 0.0)
                vn = tl.load(VN + b * s_vb + nr[:, None] * s_vs + hs[None, :], vm, 0.0)
                if not USE16:
                    acc = tl.dot(ws.to(tl.float32), v.to(tl.float32), acc, input_precision=INP)
                    acc = tl.dot(wi.to(tl.float32), vn.to(tl.float32), acc, input_precision=INP)
                else:
                    acc = tl.dot(ws.to(OP), v.to(OP), acc)
                    acc = tl.dot(wi.to(OP), vn.to(OP), acc)
            out = PART + ((sp * NB + b) * QN + qrows[:, None]) * H + hs[None, :]
            tl.store(out, acc, qm[:, None] & hm[None, :])


def decode_read_supported(expression: Tensor, bank_write: Tensor) -> bool:
    """CUDA, few query rows, no gradient needed (the caller checks grad)."""
    if not (_HAS_TRITON and expression.is_cuda and bank_write.is_cuda):
        return False
    if os.environ.get("DABSN_READ_DECODE", "1") != "1":
        return False
    if torch.compiler.is_compiling():
        return False
    rows = int(expression.shape[1])
    return rows <= int(os.environ.get("DABSN_READ_DECODE_MAX_ROWS", "64"))


def _tl_op(op):
    if op is None:
        return tl.float32
    return tl.bfloat16 if op == torch.bfloat16 else tl.float16


def _input_precision() -> str:
    return "ieee" if torch.get_float32_matmul_precision() == "highest" else "tf32"


def _decode_core(q: Tensor, w: Tensor, vn: Tensor, krow: Tensor, nrow: Tensor, pos: Tensor,
                 ck: Tensor, kb: Tensor, cq: Tensor, scal: Tensor, op) -> Tensor:
    """Scores (gather-GEMV, key norm in the same pass), fused glue, split-K values.

    q [B,R,H] normalized FP32 queries; w/vn bank rows read through krow/nrow
    (vn may be w itself); pos [B,N] relative positions (INVALID = not visible);
    ck [B,N,4], kb [B,N], cq [B,R,4] FP32; scal = (scale, sg, pg, ig, cg)."""
    from ._arch import sm_count
    from .read_chunk_glue import forward_glue

    B, R, H = q.shape
    N = krow.shape[1]
    device = q.device
    top, inp = _tl_op(op), _input_precision()
    raw = torch.empty((B, R, N), device=device, dtype=torch.float32)
    BQ, BN_S, BH_S = 16, 64, 64
    with torch.cuda.device(device):
        _scores_kernel[(B, triton.cdiv(N, BN_S))](
            q, w, krow, raw, R, N, H, q.stride(0), q.stride(1), w.stride(0), w.stride(1),
            krow.stride(0), raw.stride(0), raw.stride(1), USE16=op is not None, OP=top,
            INP=inp, BQ=BQ, BN=BN_S, BH=BH_S, num_warps=4)
    wsp, wi, _ = forward_glue(raw, kb, cq, ck, pos, scal, 0, R, True, out_dtype=op)
    BH_V, BN_V = 64, 64
    target = 2 * sm_count(device)
    ht = triton.cdiv(H, BH_V)
    spans = max(1, min(triton.cdiv(N, BN_V), triton.cdiv(target, B * ht)))
    span = triton.cdiv(triton.cdiv(N, spans), BN_V) * BN_V
    spans = triton.cdiv(N, span)
    part = torch.empty((spans, B, R, H), device=device, dtype=torch.float32)
    with torch.cuda.device(device):
        _values_kernel[(B, ht, spans)](
            wsp, wi, w, vn, krow, nrow, part, B, R, N, H, span, w.stride(0), w.stride(1),
            krow.stride(0), vn.stride(0), vn.stride(1), USE16=op is not None, OP=top, INP=inp,
            BQ=BQ, BN=BN_V, BH=BH_V, num_warps=4)
    return part[0] if spans == 1 else part.sum(0)


def _scal(scale, short_gain, pad_gain, induct_gain, cocktail_gain) -> Tensor:
    return torch.cat([t.reshape(1).float() for t in (scale, short_gain, pad_gain,
                                                    induct_gain, cocktail_gain)])


@torch.no_grad()
def admitted_three_way_read_decode(
    expression: Tensor,
    bank_write: Tensor,
    query_cocktail: Tensor,
    bank_cocktail: Tensor,
    bank_key_admission: Tensor,
    scale: Tensor,
    bank_idx: Tensor,
    bank_pos: Tensor,
    bank_valid: Tensor,
    *,
    short_gain: Tensor,
    pad_gain: Tensor,
    induct_gain: Tensor,
    cocktail_gain: Tensor,
) -> Tensor:
    """The chunked bank read's ABI (seq mode), forward only, bank read in place."""
    from .read_chunked import _operand_dtype

    S = bank_write.shape[1]
    op = _operand_dtype(expression)
    # Query rows are few: normalize them in FP32 (then the 16-bit operand
    # contract applies inside the dot, as for the chunked read).
    q = F.normalize(expression.float(), dim=-1).contiguous()
    w = bank_write if bank_write.stride(-1) == 1 else bank_write.contiguous()
    krow = bank_idx.contiguous()
    nrow = (krow + 1).clamp(max=S - 1)
    pos = torch.where(bank_valid, bank_pos, torch.full_like(bank_pos, _INVALID)).contiguous()
    ck = torch.gather(bank_cocktail.float(), 1, krow.unsqueeze(-1).expand(-1, -1, 4)).contiguous()
    kb = torch.gather(bank_key_admission.float(), 1, krow).contiguous()
    out = _decode_core(q, w, w, krow, nrow, pos, ck, kb, query_cocktail.float().contiguous(),
                       _scal(scale, short_gain, pad_gain, induct_gain, cocktail_gain), op)
    return out.to(expression.dtype)


@torch.no_grad()
def prepared_read_decode(query: Tensor, query_cocktail: Tensor, query_starts: Tensor, pages,
                         entries: int, *, scale: Tensor, short_gain: Tensor, pad_gain: Tensor,
                         induct_gain: Tensor, cocktail_gain: Tensor) -> Tensor:
    """A prepared (paged, admitted) bank read in one pass: the pages' first
    ``entries`` slots are laid side by side once per query (one copy each) and
    read by the decode kernels. ``query`` is already normalized. Same equation
    as the pagewise merge (FP32 operands, as that path computes)."""
    n_pages = len(pages)

    def lay(name: str) -> Tensor:
        parts = [getattr(page, name) for page in pages]
        full = parts[0] if n_pages == 1 else torch.cat(parts, dim=1)
        return full[:, :entries].contiguous()

    w = lay("write").float()
    succ = lay("successor_write").float()
    valid = lay("valid")
    rel = lay("position") - query_starts.to(torch.int64).unsqueeze(1)
    pos = torch.where(valid, rel, torch.full_like(rel, _INVALID)).contiguous()
    ck = lay("scalar_features").float().contiguous()
    kb = (lay("key_bias").float() + lay("admission").float()).contiguous()
    B = w.shape[0]
    krow = torch.arange(entries, device=w.device, dtype=torch.int64).expand(B, -1).contiguous()
    q = query.float().contiguous()
    out = _decode_core(q, w, succ, krow, krow, pos, ck, kb, query_cocktail.float().contiguous(),
                       _scal(scale, short_gain, pad_gain, induct_gain, cocktail_gain), None)
    return out.to(query.dtype)


__all__ = ["admitted_three_way_read_decode", "decode_read_supported", "prepared_read_decode"]
