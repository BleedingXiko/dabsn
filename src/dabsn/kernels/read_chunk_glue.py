"""Fused elementwise glue of the chunked-GEMM read (CUDA, Triton).

The chunked read (``read_chunked.py``) does its score and value products as
GEMMs over one block of (lanes x query rows x bank columns). Between them sit
the masked three-way softmax (forward) and its gradient (backward). As separate
PyTorch ops that glue re-reads and re-writes the block tens of times -- measured
the dominant cost once the GEMMs were fast. These kernels do it in two passes:

forward  -- pass 1: per-row max/sum of the three masked softmaxes (short and
            permanent over ``allow``, induction over ``induct``); pass 2: the
            exact weights from the log-sum-exps, written as the two GEMM
            operands ``sg*w_s + pg*w_p`` and ``ig*w_i``, plus the LSEs.
backward -- pass 1: the softmax-backward row terms ``e = sum(w * u)``; pass 2:
            the score gradient ``g`` and its permanent part ``gp``, the two
            weight operands again, and the per-row partials (``dscale``,
            ``dcg``, ``dcq``).

Same math, same masks, FP32 accumulation. Rows with no eligible entry get zero
weights and an LSE of +inf, exactly as the PyTorch glue.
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

_INVALID = 1 << 30
_TILE = 2048  # elements per program tile (rows x columns)


if _HAS_TRITON:

    @triton.jit
    def _cocktail4(CK, ck_base, cols, cm, cq0, cq1, cq2, cq3):
        ck0 = tl.load(CK + ck_base + cols * 4 + 0, cm, 0.0)
        ck1 = tl.load(CK + ck_base + cols * 4 + 1, cm, 0.0)
        ck2 = tl.load(CK + ck_base + cols * 4 + 2, cm, 0.0)
        ck3 = tl.load(CK + ck_base + cols * 4 + 3, cm, 0.0)
        cc = (cq0[:, None] * ck0[None, :] + cq1[:, None] * ck1[None, :]
              + cq2[:, None] * ck2[None, :] + cq3[:, None] * ck3[None, :])
        return cc, ck0, ck1, ck2, ck3

    @triton.jit
    def _masks(pos, t, rmask, cm, T, SEQ: tl.constexpr):
        valid = (pos < 1073741824) & cm
        base = rmask[:, None] & valid[None, :]
        if SEQ:
            allow = base & (pos[None, :] <= t[:, None])
            induct = base & (pos[None, :] < t[:, None])
        else:
            allow = base
            induct = base & (pos < T - 1)[None, :]
        return allow, induct

    @triton.jit
    def _online(m, l, x, mask):
        xm = tl.where(mask, x, float("-inf"))
        m_new = tl.maximum(m, tl.max(xm, 1))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        l = l * tl.exp(m - m_use) + tl.sum(tl.where(mask, tl.exp(x - m_use[:, None]), 0.0), 1)
        return m_new, l

    @triton.jit
    def _fwd_glue(RAW, KB, CQ, CK, POS, SCAL, WSP, WI, LSE, STAT, R, N, T, t0, CSPAN,
                  s_raw_b, s_raw_r, s_kb_b, s_cq_b, s_cq_r, s_ck_b, s_pos_b,
                  SEQ: tl.constexpr, PHASE: tl.constexpr, BR: tl.constexpr, BN: tl.constexpr):
        """PHASE 0: stats + weights (one column span = all of N). PHASE 1: per-span
        (max, sum) stats to STAT[b, span, 6, R]. PHASE 2: weights of one span
        from the combined LSE."""
        b = tl.program_id(0).to(tl.int64)
        rows = tl.program_id(1) * BR + tl.arange(0, BR)
        span = tl.program_id(2)
        c_lo = span * CSPAN
        c_hi = tl.minimum(N, c_lo + CSPAN)
        rmask = rows < R
        t = t0 + rows
        scale = tl.load(SCAL + 0)
        sg = tl.load(SCAL + 1)
        pg = tl.load(SCAL + 2)
        ig = tl.load(SCAL + 3)
        cg = tl.load(SCAL + 4)
        cqb = CQ + b * s_cq_b + rows * s_cq_r
        cq0 = tl.load(cqb + 0, rmask, 0.0)
        cq1 = tl.load(cqb + 1, rmask, 0.0)
        cq2 = tl.load(cqb + 2, rmask, 0.0)
        cq3 = tl.load(cqb + 3, rmask, 0.0)
        raw_base = RAW + b * s_raw_b + rows[:, None] * s_raw_r
        lb = LSE + b * 3 * R + rows
        if PHASE != 2:
            m_s = tl.full((BR,), float("-inf"), tl.float32)
            m_p = tl.full((BR,), float("-inf"), tl.float32)
            m_i = tl.full((BR,), float("-inf"), tl.float32)
            l_s = tl.zeros((BR,), tl.float32)
            l_p = tl.zeros((BR,), tl.float32)
            l_i = tl.zeros((BR,), tl.float32)
            for n0 in range(c_lo, c_hi, BN):
                cols = n0 + tl.arange(0, BN)
                cm = cols < c_hi
                raw = tl.load(raw_base + cols[None, :], rmask[:, None] & cm[None, :], 0.0)
                kb = tl.load(KB + b * s_kb_b + cols, cm, 0.0)
                pos = tl.load(POS + b * s_pos_b + cols, cm, 1073741824)
                cc, _a, _b, _c, _d = _cocktail4(CK, b * s_ck_b, cols, cm, cq0, cq1, cq2, cq3)
                s = raw * scale + kb[None, :]
                p = s + cg * cc
                allow, induct = _masks(pos, t, rmask, cm, T, SEQ)
                m_s, l_s = _online(m_s, l_s, s, allow)
                m_p, l_p = _online(m_p, l_p, p, allow)
                m_i, l_i = _online(m_i, l_i, s, induct)
            if PHASE == 1:
                sb = STAT + (b * tl.num_programs(2) + span) * 6 * R + rows
                tl.store(sb, m_s, rmask)
                tl.store(sb + R, l_s, rmask)
                tl.store(sb + 2 * R, m_p, rmask)
                tl.store(sb + 3 * R, l_p, rmask)
                tl.store(sb + 4 * R, m_i, rmask)
                tl.store(sb + 5 * R, l_i, rmask)
                return
            lse_s = tl.where(l_s > 0, m_s + tl.log(l_s), float("inf"))
            lse_p = tl.where(l_p > 0, m_p + tl.log(l_p), float("inf"))
            lse_i = tl.where(l_i > 0, m_i + tl.log(l_i), float("inf"))
            tl.store(lb, lse_s, rmask)
            tl.store(lb + R, lse_p, rmask)
            tl.store(lb + 2 * R, lse_i, rmask)
        else:
            lse_s = tl.load(lb, rmask, float("inf"))
            lse_p = tl.load(lb + R, rmask, float("inf"))
            lse_i = tl.load(lb + 2 * R, rmask, float("inf"))
        out_base = b * R * N + rows[:, None] * N
        for n0 in range(c_lo, c_hi, BN):
            cols = n0 + tl.arange(0, BN)
            cm = cols < c_hi
            om = rmask[:, None] & cm[None, :]
            raw = tl.load(raw_base + cols[None, :], om, 0.0)
            kb = tl.load(KB + b * s_kb_b + cols, cm, 0.0)
            pos = tl.load(POS + b * s_pos_b + cols, cm, 1073741824)
            cc, _a, _b, _c, _d = _cocktail4(CK, b * s_ck_b, cols, cm, cq0, cq1, cq2, cq3)
            s = raw * scale + kb[None, :]
            p = s + cg * cc
            allow, induct = _masks(pos, t, rmask, cm, T, SEQ)
            w_s = tl.where(allow, tl.exp(s - lse_s[:, None]), 0.0)
            w_p = tl.where(allow, tl.exp(p - lse_p[:, None]), 0.0)
            w_i = tl.where(induct, tl.exp(s - lse_i[:, None]), 0.0)
            tl.store(WSP + out_base + cols[None, :],
                     (sg * w_s + pg * w_p).to(WSP.dtype.element_ty), om)
            tl.store(WI + out_base + cols[None, :], (ig * w_i).to(WI.dtype.element_ty), om)

    @triton.jit
    def _bwd_glue(RAW, U, UN, KB, CQ, CK, POS, SCAL, LSE, G, GP, WSP, WI, ROWS, STAT, R, N, T,
                  t0, CSPAN, s_raw_b, s_raw_r, s_kb_b, s_cq_b, s_cq_r, s_ck_b, s_pos_b,
                  SEQ: tl.constexpr, PHASE: tl.constexpr, BR: tl.constexpr, BN: tl.constexpr):
        """PHASE 0: everything for all of N; ROWS[b, 9, R] = e_s, e_p, e_i, d_scale,
        d_cg, dcq0..3 (x cg). PHASE 1: per-span e partials to STAT[b, span, 3, R].
        PHASE 2: one span's g/gp/weights from the combined e (ROWS[:, 0:3]) and
        per-span row partials to STAT[b, span, 6, R]."""
        b = tl.program_id(0).to(tl.int64)
        rows = tl.program_id(1) * BR + tl.arange(0, BR)
        span = tl.program_id(2)
        c_lo = span * CSPAN
        c_hi = tl.minimum(N, c_lo + CSPAN)
        rmask = rows < R
        t = t0 + rows
        scale = tl.load(SCAL + 0)
        sg = tl.load(SCAL + 1)
        pg = tl.load(SCAL + 2)
        ig = tl.load(SCAL + 3)
        cg = tl.load(SCAL + 4)
        cqb = CQ + b * s_cq_b + rows * s_cq_r
        cq0 = tl.load(cqb + 0, rmask, 0.0)
        cq1 = tl.load(cqb + 1, rmask, 0.0)
        cq2 = tl.load(cqb + 2, rmask, 0.0)
        cq3 = tl.load(cqb + 3, rmask, 0.0)
        lb = LSE + b * 3 * R + rows
        lse_s = tl.load(lb, rmask, float("inf"))
        lse_p = tl.load(lb + R, rmask, float("inf"))
        lse_i = tl.load(lb + 2 * R, rmask, float("inf"))
        dense = b * R * N + rows[:, None] * N
        raw_base = RAW + b * s_raw_b + rows[:, None] * s_raw_r
        rb = ROWS + b * 9 * R + rows
        if PHASE != 2:
            e_s = tl.zeros((BR,), tl.float32)
            e_p = tl.zeros((BR,), tl.float32)
            e_i = tl.zeros((BR,), tl.float32)
            for n0 in range(c_lo, c_hi, BN):
                cols = n0 + tl.arange(0, BN)
                cm = cols < c_hi
                om = rmask[:, None] & cm[None, :]
                raw = tl.load(raw_base + cols[None, :], om, 0.0)
                u = tl.load(U + dense + cols[None, :], om, 0.0)
                un = tl.load(UN + dense + cols[None, :], om, 0.0)
                kb = tl.load(KB + b * s_kb_b + cols, cm, 0.0)
                pos = tl.load(POS + b * s_pos_b + cols, cm, 1073741824)
                cc, _a, _b, _c, _d = _cocktail4(CK, b * s_ck_b, cols, cm, cq0, cq1, cq2, cq3)
                s = raw * scale + kb[None, :]
                p = s + cg * cc
                allow, induct = _masks(pos, t, rmask, cm, T, SEQ)
                e_s += tl.sum(tl.where(allow, tl.exp(s - lse_s[:, None]), 0.0) * u, 1)
                e_p += tl.sum(tl.where(allow, tl.exp(p - lse_p[:, None]), 0.0) * u, 1)
                e_i += tl.sum(tl.where(induct, tl.exp(s - lse_i[:, None]), 0.0) * un, 1)
            if PHASE == 1:
                sb = STAT + (b * tl.num_programs(2) + span) * 6 * R + rows
                tl.store(sb, e_s, rmask)
                tl.store(sb + R, e_p, rmask)
                tl.store(sb + 2 * R, e_i, rmask)
                return
        else:
            e_s = tl.load(rb, rmask, 0.0)
            e_p = tl.load(rb + R, rmask, 0.0)
            e_i = tl.load(rb + 2 * R, rmask, 0.0)
        d_scale = tl.zeros((BR,), tl.float32)
        d_cg = tl.zeros((BR,), tl.float32)
        dcq0 = tl.zeros((BR,), tl.float32)
        dcq1 = tl.zeros((BR,), tl.float32)
        dcq2 = tl.zeros((BR,), tl.float32)
        dcq3 = tl.zeros((BR,), tl.float32)
        for n0 in range(c_lo, c_hi, BN):
            cols = n0 + tl.arange(0, BN)
            cm = cols < c_hi
            om = rmask[:, None] & cm[None, :]
            raw = tl.load(raw_base + cols[None, :], om, 0.0)
            u = tl.load(U + dense + cols[None, :], om, 0.0)
            un = tl.load(UN + dense + cols[None, :], om, 0.0)
            kb = tl.load(KB + b * s_kb_b + cols, cm, 0.0)
            pos = tl.load(POS + b * s_pos_b + cols, cm, 1073741824)
            cc, ck0, ck1, ck2, ck3 = _cocktail4(CK, b * s_ck_b, cols, cm, cq0, cq1, cq2, cq3)
            s = raw * scale + kb[None, :]
            p = s + cg * cc
            allow, induct = _masks(pos, t, rmask, cm, T, SEQ)
            w_s = tl.where(allow, tl.exp(s - lse_s[:, None]), 0.0)
            w_p = tl.where(allow, tl.exp(p - lse_p[:, None]), 0.0)
            w_i = tl.where(induct, tl.exp(s - lse_i[:, None]), 0.0)
            gp = pg * w_p * (u - e_p[:, None])
            g = sg * w_s * (u - e_s[:, None]) + gp + ig * w_i * (un - e_i[:, None])
            tl.store(G + dense + cols[None, :], g, om)
            tl.store(GP + dense + cols[None, :], gp, om)
            tl.store(WSP + dense + cols[None, :],
                     (sg * w_s + pg * w_p).to(WSP.dtype.element_ty), om)
            tl.store(WI + dense + cols[None, :], (ig * w_i).to(WI.dtype.element_ty), om)
            d_scale += tl.sum(g * raw, 1)
            d_cg += tl.sum(gp * cc, 1)
            dcq0 += tl.sum(gp * ck0[None, :], 1)
            dcq1 += tl.sum(gp * ck1[None, :], 1)
            dcq2 += tl.sum(gp * ck2[None, :], 1)
            dcq3 += tl.sum(gp * ck3[None, :], 1)
        if PHASE == 2:
            out = STAT + (b * tl.num_programs(2) + span) * 6 * R + rows
            step = R
        else:
            tl.store(rb, e_s, rmask)
            tl.store(rb + R, e_p, rmask)
            tl.store(rb + 2 * R, e_i, rmask)
            out = rb + 3 * R
            step = R
        tl.store(out, d_scale, rmask)
        tl.store(out + step, d_cg, rmask)
        tl.store(out + 2 * step, dcq0 * cg, rmask)
        tl.store(out + 3 * step, dcq1 * cg, rmask)
        tl.store(out + 4 * step, dcq2 * cg, rmask)
        tl.store(out + 5 * step, dcq3 * cg, rmask)


def glue_supported(raw: Tensor, *operands: Tensor) -> bool:
    """CUDA FP32 scores with FP32 cocktail/bias operands (the CUDA dtypes)."""
    import os

    return (_HAS_TRITON and raw.is_cuda and raw.dtype == torch.float32
            and all(t.dtype == torch.float32 for t in operands)
            and os.environ.get("DABSN_READ_CHUNK_GLUE", "1") == "1")


def _tiles(nb: int, R: int, N: int, device) -> tuple[int, int, int]:
    """(rows per program, column tile, column spans). Fewer rows per program
    when the block has too few row tiles to fill the device; when even that is
    not enough (decode: one row against a long bank) the columns are split
    into spans, combined exactly afterwards."""
    from ._arch import sm_count

    target = 2 * sm_count(device)
    br = 16
    while br > 2 and nb * triton.cdiv(R, br) < target:
        br //= 2
    bn = min(_TILE // br, max(16, triton.next_power_of_2(N)))
    programs = nb * triton.cdiv(R, br)
    spans = 1
    if programs < target:
        spans = max(1, min(triton.cdiv(N, bn), triton.cdiv(target, programs)))
    import os

    forced = os.environ.get("DABSN_READ_CHUNK_GLUE_SPANS")  # tests / tuning
    if forced:
        bn = max(16, min(bn, triton.next_power_of_2(triton.cdiv(N, int(forced)))))
        spans = max(1, min(int(forced), triton.cdiv(N, bn)))
    return br, bn, spans


def _span(N: int, spans: int, bn: int) -> int:
    return triton.cdiv(triton.cdiv(N, spans), bn) * bn


def _check(kb: Tensor, cq: Tensor, ck: Tensor, pos: Tensor) -> None:
    if kb.stride(-1) != 1 or pos.stride(-1) != 1 or cq.stride(-1) != 1:
        raise ValueError("chunk glue expects unit stride on the last dimension")
    if ck.stride(-1) != 1 or ck.stride(-2) != 4 or cq.shape[-1] != 4:
        raise ValueError("chunk glue expects a dense 4-wide cocktail")


def _combine_lse(stat: Tensor) -> Tensor:
    """stat [b, spans, 6, R] = (max, sum) x 3 per span -> LSE [b, 3, R]
    (+inf for rows with no eligible entry)."""
    nb, _, _, R = stat.shape
    m = stat[:, :, 0::2]  # [b, spans, 3, R]
    l = stat[:, :, 1::2]
    top = m.amax(1)
    safe = torch.where(torch.isneginf(top), torch.zeros_like(top), top)
    total = (l * torch.exp(m - safe.unsqueeze(1))).sum(1)
    return torch.where(total > 0, safe + torch.log(total), torch.full_like(total, float("inf")))


def forward_glue(raw: Tensor, kb: Tensor, cq: Tensor, ck: Tensor, pos: Tensor, scal: Tensor,
                 t0: int, total_rows: int, seq: bool, out_dtype=None):
    """(wsp, wi, lse[b,3,R]) for one block; raw [b,R,n] FP32 normalized-dot scores.
    ``wsp``/``wi`` are GEMM operands, written in ``out_dtype`` (default FP32)."""
    raw = raw.contiguous()
    _check(kb, cq, ck, pos)
    nb, R, N = raw.shape
    dt = out_dtype or torch.float32
    wsp = torch.empty((nb, R, N), device=raw.device, dtype=dt)
    wi = torch.empty_like(wsp)
    lse = torch.empty((nb, 3, R), device=raw.device, dtype=torch.float32)
    br, bn, spans = _tiles(nb, R, N, raw.device)
    rt = triton.cdiv(R, br)
    strides = (raw.stride(0), raw.stride(1), kb.stride(0), cq.stride(0), cq.stride(1),
               ck.stride(0), pos.stride(0))
    with torch.cuda.device(raw.device):
        if spans == 1:
            _fwd_glue[(nb, rt, 1)](raw, kb, cq, ck, pos, scal, wsp, wi, lse, lse, R, N,
                                   total_rows, t0, N, *strides, SEQ=bool(seq), PHASE=0, BR=br,
                                   BN=bn, num_warps=4)
        else:
            span = _span(N, spans, bn)
            spans = triton.cdiv(N, span)
            stat = torch.empty((nb, spans, 6, R), device=raw.device, dtype=torch.float32)
            _fwd_glue[(nb, rt, spans)](raw, kb, cq, ck, pos, scal, wsp, wi, lse, stat, R, N,
                                       total_rows, t0, span, *strides, SEQ=bool(seq), PHASE=1,
                                       BR=br, BN=bn, num_warps=4)
            lse.copy_(_combine_lse(stat))
            _fwd_glue[(nb, rt, spans)](raw, kb, cq, ck, pos, scal, wsp, wi, lse, stat, R, N,
                                       total_rows, t0, span, *strides, SEQ=bool(seq), PHASE=2,
                                       BR=br, BN=bn, num_warps=4)
    return wsp, wi, lse


def backward_glue(raw: Tensor, u: Tensor, un: Tensor, kb: Tensor, cq: Tensor, ck: Tensor,
                  pos: Tensor, scal: Tensor, lse: Tensor, t0: int, total_rows: int, seq: bool,
                  out_dtype=None):
    """(g, gp, wsp, wi, rows[b,9,R]) for one block. ``g``/``gp`` FP32; ``wsp``/``wi``
    in ``out_dtype``. ``rows``: e_s, e_p, e_i, d_scale, d_cg, dcq[0..3] (x cg)."""
    raw = raw.contiguous()
    u = u.contiguous()
    un = un.contiguous()
    lse = lse.contiguous()
    _check(kb, cq, ck, pos)
    nb, R, N = raw.shape
    dt = out_dtype or torch.float32
    g = torch.empty_like(raw)
    gp = torch.empty_like(raw)
    wsp = torch.empty((nb, R, N), device=raw.device, dtype=dt)
    wi = torch.empty_like(wsp)
    rows = torch.empty((nb, 9, R), device=raw.device, dtype=torch.float32)
    br, bn, spans = _tiles(nb, R, N, raw.device)
    rt = triton.cdiv(R, br)
    strides = (raw.stride(0), raw.stride(1), kb.stride(0), cq.stride(0), cq.stride(1),
               ck.stride(0), pos.stride(0))
    with torch.cuda.device(raw.device):
        if spans == 1:
            _bwd_glue[(nb, rt, 1)](raw, u, un, kb, cq, ck, pos, scal, lse, g, gp, wsp, wi, rows,
                                   rows, R, N, total_rows, t0, N, *strides, SEQ=bool(seq),
                                   PHASE=0, BR=br, BN=bn, num_warps=4)
        else:
            span = _span(N, spans, bn)
            spans = triton.cdiv(N, span)
            stat = torch.empty((nb, spans, 6, R), device=raw.device, dtype=torch.float32)
            _bwd_glue[(nb, rt, spans)](raw, u, un, kb, cq, ck, pos, scal, lse, g, gp, wsp, wi,
                                       rows, stat, R, N, total_rows, t0, span, *strides,
                                       SEQ=bool(seq), PHASE=1, BR=br, BN=bn, num_warps=4)
            rows[:, 0:3].copy_(stat[:, :, 0:3].sum(1))
            _bwd_glue[(nb, rt, spans)](raw, u, un, kb, cq, ck, pos, scal, lse, g, gp, wsp, wi,
                                       rows, stat, R, N, total_rows, t0, span, *strides,
                                       SEQ=bool(seq), PHASE=2, BR=br, BN=bn, num_warps=4)
            rows[:, 3:9].copy_(stat.sum(1))
    return g, gp, wsp, wi, rows


__all__ = ["backward_glue", "forward_glue", "glue_supported"]
