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
    def _split_update(scores, allowed, values, maximum, denominator, numerator):
        scores = tl.where(allowed, scores, -float("inf"))
        peak = tl.maximum(maximum, tl.max(scores, 0))
        safe = tl.where(peak == -float("inf"), 0.0, peak)
        carry = tl.exp(maximum - safe)
        weight = tl.exp(scores - safe)
        return peak, denominator * carry + tl.sum(weight, 0), (
            numerator * carry + tl.sum(weight[:, None] * values, 0)
        )

    @triton.jit
    def _split_raw_kernel(
        Q, W, KROW, NROW, POS, CQ, CK, KB, SCAL, STAT, PART,
        R, N, H, SHARDS, s_wb, s_wn, s_qb, s_qr, span,
        INVALID: tl.constexpr, BN: tl.constexpr, BH: tl.constexpr,
    ):
        query = tl.program_id(0).to(tl.int64)
        shard = tl.program_id(1).to(tl.int64)
        batch, row = query // R, query % R
        h = tl.arange(0, BH)
        begin = shard * span
        end = tl.minimum(begin + span, N)
        q = tl.load(Q + batch * s_qb + row * s_qr + h, h < H, 0)
        scale = tl.load(SCAL)
        cg = tl.load(SCAL + 4)
        ms, mp, mi = -float("inf"), -float("inf"), -float("inf")
        zs, zp, zi = 0.0, 0.0, 0.0
        os = tl.zeros((BH,), tl.float32)
        op = tl.zeros((BH,), tl.float32)
        oi = tl.zeros((BH,), tl.float32)
        for start in range(begin, end, BN):
            col = start + tl.arange(0, BN)
            inside = col < end
            off = batch * N + col
            pos = tl.load(POS + off, inside, INVALID)
            allow = inside & (pos != INVALID) & (pos <= row)
            induct = allow & (pos < row)
            key = tl.load(KROW + off, allow, 0)
            successor = tl.load(NROW + off, induct, 0)
            w = tl.load(W + batch * s_wb + key[:, None] * s_wn + h[None, :],
                        allow[:, None] & (h[None, :] < H), 0).to(tl.float32)
            vn = tl.load(W + batch * s_wb + successor[:, None] * s_wn + h[None, :],
                         induct[:, None] & (h[None, :] < H), 0).to(tl.float32)
            norm = tl.sqrt(tl.sum(w * w, 1))
            score = tl.sum(w * q[None, :], 1) / tl.maximum(norm, 1e-12)
            short = scale * score + tl.load(KB + off, allow, 0)
            cocktail = tl.full((BN,), 0.0, tl.float32)
            for i in tl.static_range(4):
                a = tl.load(CQ + query * 4 + i)
                b = tl.load(CK + off * 4 + i, allow, 0)
                cocktail += a * b
            ms, zs, os = _split_update(short, allow, w, ms, zs, os)
            mp, zp, op = _split_update(short + cg * cocktail, allow, w, mp, zp, op)
            mi, zi, oi = _split_update(short, induct, vn, mi, zi, oi)
        base = (query * SHARDS + shard) * 3
        tl.store(STAT + base * 2, ms)
        tl.store(STAT + base * 2 + 1, zs)
        tl.store(STAT + base * 2 + 2, mp)
        tl.store(STAT + base * 2 + 3, zp)
        tl.store(STAT + base * 2 + 4, mi)
        tl.store(STAT + base * 2 + 5, zi)
        tl.store(PART + base * H + h, os, h < H)
        tl.store(PART + (base + 1) * H + h, op, h < H)
        tl.store(PART + (base + 2) * H + h, oi, h < H)

    @triton.jit
    def _split_merge_kernel(STAT, PART, SCAL, OUT, H, SHARDS, BS: tl.constexpr, BH: tl.constexpr):
        query = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1) * BH + tl.arange(0, BH)
        shard = tl.arange(0, BS)
        base = (query * SHARDS + shard) * 3
        out = tl.zeros((BH,), tl.float32)
        for path in tl.static_range(3):
            maximum = tl.load(STAT + (base + path) * 2, shard < SHARDS, -float("inf"))
            denominator = tl.load(STAT + (base + path) * 2 + 1, shard < SHARDS, 0)
            peak = tl.max(maximum, 0)
            safe = tl.where(peak == -float("inf"), 0.0, peak)
            factor = tl.exp(maximum - safe)
            z = tl.sum(denominator * factor, 0)
            part = tl.load(PART + (base[:, None] + path) * H + h[None, :],
                           (shard[:, None] < SHARDS) & (h[None, :] < H), 0)
            numerator = tl.sum(part * factor[:, None], 0)
            result = numerator / tl.where(z > 0.0, z, 1.0)
            out += tl.load(SCAL + 1 + path) * result
        tl.store(OUT + query * H + h, out, h < H)

    @triton.jit
    def _scores_kernel(Q, W, KROW, RAW, INV, QN, N, H, s_qb, s_qr, s_wb, s_ws, s_kb, s_rb, s_rq,
                       USE16: tl.constexpr, OP: tl.constexpr, INP: tl.constexpr, BQ: tl.constexpr,
                       BN: tl.constexpr, BH: tl.constexpr, PREPARED: tl.constexpr):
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
                if not PREPARED:
                    ss += tl.sum(wf * wf, 1)
                q = tl.load(Q + b * s_qb + qrows[:, None] * s_qr + hs[None, :],
                            qm[:, None] & hm[None, :], 0.0)
                if not USE16:
                    acc = tl.dot(q, tl.trans(wf), acc, input_precision=INP)
                else:
                    acc = tl.dot(q.to(OP), tl.trans(w.to(OP)), acc)
            if PREPARED:
                inv = tl.load(INV + b * N + cols, cm, 0.0)
            else:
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

    @triton.jit
    def _paged_meta_kernel(PTRS, QSTARTS, POS, KB, CK, N, P, INVALID: tl.constexpr,
                           WT: tl.constexpr, BN: tl.constexpr):
        b = tl.program_id(0).to(tl.int64)
        pn = tl.program_id(1)
        n0 = pn * BN
        p = (n0 // P).to(tl.int64)
        s0 = n0 % P
        offs = tl.arange(0, BN)
        cols = n0 + offs
        cm = cols < N
        slot = (s0 + offs).to(tl.int64)
        idx1 = b * P + slot
        qstart = tl.load(QSTARTS + b).to(tl.int64)
        pos_ptr = tl.load(PTRS + p * 8 + 3).to(tl.pointer_type(tl.int64))
        ck_ptr = tl.load(PTRS + p * 8 + 4).to(tl.pointer_type(WT))
        kb_ptr = tl.load(PTRS + p * 8 + 5).to(tl.pointer_type(WT))
        adm_ptr = tl.load(PTRS + p * 8 + 6).to(tl.pointer_type(WT))
        val_ptr = tl.load(PTRS + p * 8 + 7).to(tl.pointer_type(tl.int8))
        vld = tl.load(val_ptr + idx1, cm, 0) != 0
        rel = tl.load(pos_ptr + idx1, cm, 0) - qstart
        tl.store(POS + b * N + cols, tl.where(vld, rel, INVALID), cm)
        kb_v = (tl.load(kb_ptr + idx1, cm, 0.0).to(tl.float32)
                + tl.load(adm_ptr + idx1, cm, 0.0).to(tl.float32))
        tl.store(KB + b * N + cols, kb_v, cm)
        for j in tl.static_range(4):
            ck_j = tl.load(ck_ptr + idx1 * 4 + j, cm, 0.0).to(tl.float32)
            tl.store(CK + (b * N + cols) * 4 + j, ck_j, cm)

    @triton.jit
    def _paged_scores_kernel(Q, PTRS, RAW, QN, N, H, P, s_qb, s_qr, s_rb, s_rq,
                             WT: tl.constexpr, INP: tl.constexpr, BQ: tl.constexpr,
                             BN: tl.constexpr, BH: tl.constexpr):
        b = tl.program_id(0).to(tl.int64)
        pn = tl.program_id(1)
        n0 = pn * BN
        p = (n0 // P).to(tl.int64)
        slot = ((n0 % P) + tl.arange(0, BN)).to(tl.int64)
        cols = n0 + tl.arange(0, BN)
        cm = cols < N
        w_ptr = tl.load(PTRS + p * 8 + 0).to(tl.pointer_type(WT))
        inv_ptr = tl.load(PTRS + p * 8 + 2).to(tl.pointer_type(tl.float32))
        inv = tl.load(inv_ptr + b * P + slot, cm, 0.0)
        for q0 in range(0, QN, BQ):
            qrows = q0 + tl.arange(0, BQ)
            qm = qrows < QN
            acc = tl.zeros((BQ, BN), tl.float32)
            for h0 in range(0, H, BH):
                hs = h0 + tl.arange(0, BH)
                hm = hs < H
                w = tl.load(w_ptr + (b * P + slot[:, None]) * H + hs[None, :],
                            cm[:, None] & hm[None, :], 0.0)
                q = tl.load(Q + b * s_qb + qrows[:, None] * s_qr + hs[None, :],
                            qm[:, None] & hm[None, :], 0.0)
                acc = tl.dot(q, tl.trans(w.to(tl.float32)), acc, input_precision=INP)
            tl.store(RAW + b * s_rb + qrows[:, None] * s_rq + cols[None, :], acc * inv[None, :],
                     qm[:, None] & cm[None, :])

    @triton.jit
    def _paged_values_kernel(WSP, WI, PTRS, PART, NB, QN, N, H, P, SPAN,
                             WT: tl.constexpr, INP: tl.constexpr, BQ: tl.constexpr,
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
                p = (n0 // P).to(tl.int64)
                slot = ((n0 % P) + tl.arange(0, BN)).to(tl.int64)
                w_ptr = tl.load(PTRS + p * 8 + 0).to(tl.pointer_type(WT))
                vn_ptr = tl.load(PTRS + p * 8 + 1).to(tl.pointer_type(WT))
                wm = qm[:, None] & cm[None, :]
                woff = (b * QN + qrows[:, None]) * N + cols[None, :]
                ws = tl.load(WSP + woff, wm, 0.0).to(tl.float32)
                wi = tl.load(WI + woff, wm, 0.0).to(tl.float32)
                vm = cm[:, None] & hm[None, :]
                v = tl.load(w_ptr + (b * P + slot[:, None]) * H + hs[None, :], vm, 0.0)
                vn = tl.load(vn_ptr + (b * P + slot[:, None]) * H + hs[None, :], vm, 0.0)
                acc = tl.dot(ws, v.to(tl.float32), acc, input_precision=INP)
                acc = tl.dot(wi, vn.to(tl.float32), acc, input_precision=INP)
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


def _split_raw_decode(q, w, krow, nrow, pos, ck, kb, cq, scal):
    """Split over admitted-bank columns and merge exact masked softmax statistics."""
    batch, rows, hidden = q.shape
    columns = krow.shape[1]
    bh = triton.next_power_of_2(hidden)
    bn = min(32, max(2, 8192 // bh))
    span = max(128, triton.cdiv(triton.cdiv(columns, 256), bn) * bn)
    shards = triton.cdiv(columns, span)
    stats = q.new_empty((batch * rows, shards, 3, 2))
    partial = q.new_empty((batch * rows, shards, 3, hidden))
    out = torch.empty_like(q)
    with torch.cuda.device(q.device):
        _split_raw_kernel[(batch * rows, shards)](
            q, w, krow, nrow, pos, cq, ck, kb, scal, stats, partial, rows, columns, hidden, shards,
            w.stride(0), w.stride(1), q.stride(0), q.stride(1), span,
            INVALID=_INVALID, BN=bn, BH=bh, num_warps=4, enable_fp_fusion=False,
        )
        _split_merge_kernel[(batch * rows, triton.cdiv(hidden, 32))](
            stats, partial, scal, out, hidden, shards, BS=triton.next_power_of_2(shards), BH=32,
            num_warps=4, enable_fp_fusion=False,
        )
    return out


def _decode_values(launch, device, b, r, n, h, bn, ht, layout):
    """Time the value product including the final reduction. Never allocate
    more partial outputs than the original two-wave schedule."""
    from . import autotune
    from ._arch import sm_count

    maximum = max(1, min(triton.cdiv(n, bn), triton.cdiv(2 * sm_count(device), b * ht)))

    def run(count):
        span = triton.cdiv(triton.cdiv(n, count), bn) * bn
        spans = triton.cdiv(n, span)
        part = torch.empty((spans, b, r, h), device=device, dtype=torch.float32)
        with torch.cuda.device(device):
            launch(part, spans, span)
        return part[0] if spans == 1 else part.sum(0)

    if maximum <= 1 or torch.compiler.is_compiling() or (
        not autotune.enabled() and autotune.manual("read_decode_values") is None
    ):
        return run(maximum)
    key = ("read_decode_values", layout, b, r, autotune.bucket(n), h, bn, maximum)
    choices = {"full": lambda: run(maximum), "single": lambda: run(1)}
    if maximum > 2:
        choices["half"] = lambda: run((maximum + 1) // 2)
    selected = autotune.choose(key, device, choices)
    return choices.get(selected, choices["full"])()


def _decode_core(q: Tensor, w: Tensor, vn: Tensor, krow: Tensor, nrow: Tensor, pos: Tensor,
                 ck: Tensor, kb: Tensor, cq: Tensor, scal: Tensor, op,
                 inverse_norm: Tensor | None = None) -> Tensor:
    """Scores (gather-GEMV, key norm in the same pass), fused glue, split-K values.

    q [B,R,H] normalized FP32 queries; w/vn bank rows read through krow/nrow
    (vn may be w itself); pos [B,N] relative positions (INVALID = not visible);
    ck [B,N,4], kb [B,N], cq [B,R,4] FP32; scal = (scale, sg, pg, ig, cg)."""
    from .read_chunk_glue import forward_glue

    B, R, H = q.shape
    N = krow.shape[1]
    device = q.device
    top, inp = _tl_op(op), _input_precision()
    if (os.environ.get("DABSN_READ_SPLIT_K_DECODE", "0") == "1" and inverse_norm is None
            and w is vn and op is None and inp == "ieee" and 1 <= R <= 4
            and 1 <= H <= 4096 and N >= 4096):
        return _split_raw_decode(q, w, krow, nrow, pos, ck, kb, cq, scal)
    raw = torch.empty((B, R, N), device=device, dtype=torch.float32)
    BQ, BN_S, BH_S = 16, 64, 64
    with torch.cuda.device(device):
        _scores_kernel[(B, triton.cdiv(N, BN_S))](
            q, w, krow, raw, q if inverse_norm is None else inverse_norm,
            R, N, H, q.stride(0), q.stride(1), w.stride(0), w.stride(1),
            krow.stride(0), raw.stride(0), raw.stride(1), USE16=op is not None, OP=top,
            INP=inp, BQ=BQ, BN=BN_S, BH=BH_S, PREPARED=inverse_norm is not None, num_warps=4)
    wsp, wi, _ = forward_glue(raw, kb, cq, ck, pos, scal, 0, R, True, out_dtype=op)
    BH_V, BN_V = 64, 64
    ht = triton.cdiv(H, BH_V)

    def launch(part, spans, span):
        _values_kernel[(B, ht, spans)](
            wsp, wi, w, vn, krow, nrow, part, B, R, N, H, span, w.stride(0), w.stride(1),
            krow.stride(0), vn.stride(0), vn.stride(1), USE16=op is not None, OP=top, INP=inp,
            BQ=BQ, BN=BN_V, BH=BH_V, num_warps=4)
    layout = ("bank", str(op), inp, str(w.dtype), w is vn, inverse_norm is not None)
    return _decode_values(launch, device, B, R, N, H, BN_V, ht, layout)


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


_PAGE_PTR_CACHE: dict = {}
_PAGE_FIELDS = ("write", "successor_write", "inverse_write_norm", "position",
                "scalar_features", "key_bias", "admission", "valid")


def paged_decode_layout_supported(pages) -> bool:
    """The device pointer kernel assumes uniform, contiguous pages and FP32 norms."""
    first = pages[0]
    return (
        first.write.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and first.write.shape[1] % 16 == 0
        and all(
            page.write.shape == first.write.shape
            and page.write.device == first.write.device
            and page.write.dtype == first.write.dtype
            and page.inverse_write_norm.dtype == torch.float32
            and all(getattr(page, name).is_contiguous() for name in _PAGE_FIELDS)
            for page in pages
        )
    )


def _page_ptrs(pages, device: torch.device) -> Tensor | None:
    """Device int64 [n_pages, 8] pointer table for zero-copy paged decode, or None."""
    if not paged_decode_layout_supported(pages):
        return None
    rows = tuple(tuple(getattr(page, name).data_ptr() for name in _PAGE_FIELDS) for page in pages)
    key = (device, rows)
    hit = _PAGE_PTR_CACHE.get(key)
    if hit is not None:
        return hit
    if torch.cuda.is_current_stream_capturing():
        return None
    if len(_PAGE_PTR_CACHE) >= 64:
        _PAGE_PTR_CACHE.clear()
    tbl = torch.tensor(rows, dtype=torch.int64, device=device)
    _PAGE_PTR_CACHE[key] = tbl
    return tbl


@torch.no_grad()
def prepared_read_decode(query: Tensor, query_cocktail: Tensor, query_starts: Tensor, pages,
                         entries: int, *, scale: Tensor, short_gain: Tensor, pad_gain: Tensor,
                         induct_gain: Tensor, cocktail_gain: Tensor,
                         workspace_bytes: int) -> Tensor | None:
    """A prepared (paged, admitted) bank read in one pass.

    When pages have 16-aligned ``page_size`` and contiguous native storage
    (``fp32``/``bf16``/``fp16``), reads pages directly in-place through a cached
    device pointer table using precomputed ``inverse_write_norm`` -- zero bank
    concatenation and zero ``.float()`` copy per decode token. Falls back to the
    contiguous gather layout only for unaligned synthetic page sizes."""
    if not _HAS_TRITON:
        return None
    with torch.cuda.device(query.device):
        ptrs = (_page_ptrs(pages, query.device)
                if os.environ.get("DABSN_PREPARED_ZERO_COPY", "1") == "1" else None)
    if ptrs is not None:
        from .read_chunk_glue import forward_glue

        P = int(pages[0].write.shape[1])
        w_dtype = pages[0].write.dtype
        wt = (tl.float32 if w_dtype == torch.float32
              else tl.bfloat16 if w_dtype == torch.bfloat16 else tl.float16)
        BN = 64 if P % 64 == 0 else (32 if P % 32 == 0 else 16)
        q = query.float().contiguous()
        cq = query_cocktail.float().contiguous()
        qs = query_starts.to(device=query.device, dtype=torch.int64).contiguous()
        B, R, H = q.shape
        N = int(entries)
        device = q.device
        inp = _input_precision()
        pos = torch.empty((B, N), device=device, dtype=torch.int64)
        kb = torch.empty((B, N), device=device, dtype=torch.float32)
        ck = torch.empty((B, N, 4), device=device, dtype=torch.float32)
        raw = torch.empty((B, R, N), device=device, dtype=torch.float32)
        BQ, BH = 16, 64
        nt = triton.cdiv(N, BN)
        with torch.cuda.device(device):
            _paged_meta_kernel[(B, nt)](
                ptrs, qs, pos, kb, ck, N, P, INVALID=_INVALID, WT=wt, BN=BN, num_warps=4)
            _paged_scores_kernel[(B, nt)](
                q, ptrs, raw, R, N, H, P, q.stride(0), q.stride(1), raw.stride(0), raw.stride(1),
                WT=wt, INP=inp, BQ=BQ, BN=BN, BH=BH, num_warps=4)
        scal = _scal(scale, short_gain, pad_gain, induct_gain, cocktail_gain)
        wsp, wi, _ = forward_glue(raw, kb, cq, ck, pos, scal, 0, R, True, out_dtype=None)
        ht = triton.cdiv(H, BH)

        def launch(part, spans, span):
            _paged_values_kernel[(B, ht, spans)](
                wsp, wi, ptrs, part, B, R, N, H, P, span, WT=wt, INP=inp, BQ=BQ, BN=BN, BH=BH,
                num_warps=4)
        layout = ("paged", P, str(w_dtype), inp)
        out = _decode_values(launch, device, B, R, N, H, BN, ht, layout)
        return out.to(query.dtype)

    batch, rows, hidden = query.shape
    # If zero-copy was unavailable (including an unwarmed graph), account for
    # both gathered value arrays and the live score/metadata tensors.
    if batch * entries * (16 * max(rows, 4) + 8 * hidden) > workspace_bytes:
        return None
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
                       _scal(scale, short_gain, pad_gain, induct_gain, cocktail_gain), None,
                       inverse_norm=lay("inverse_write_norm").float())
    return out.to(query.dtype)


__all__ = ["admitted_three_way_read_decode", "decode_read_supported", "prepared_read_decode"]
