"""Fused elementwise glue of the chunked-GEMM read (CUDA, Triton).

The chunked read (``read_chunked.py``) does its score and value products as
GEMMs over one block of (lanes x query rows x bank columns). Between them sit
the masked three-way softmax (forward) and its gradient (backward). As separate
PyTorch ops that glue re-reads and re-writes the block tens of times -- measured
the dominant cost once the GEMMs were fast. When a bank fits one tile,
phase 3 can reuse the live scores and weights in a single pass. Otherwise:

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

_INVALID = 1 << 30
_TILE = 2048  # elements per program tile (rows x columns)
_WRITE_GRAD_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


if _HAS_TRITON:
    @triton.jit
    def _reduce_spans(STAT, OUT, R, SPANS, WIDTH: tl.constexpr, OFFSET: tl.constexpr,
                      LSE: tl.constexpr, BLOCK: tl.constexpr, TILE: tl.constexpr):
        # STAT[b, span, 6, r]. Reduce directly into the destination plane.
        task = tl.program_id(0).to(tl.int64)
        tiles = tl.cdiv(R, TILE)
        r = (task % tiles) * TILE + tl.arange(0, TILE)
        plane = (task // tiles) % WIDTH
        b = task // (tiles * WIDTH)
        i = tl.arange(0, BLOCK)[:, None]
        valid = (i < SPANS) & (r[None, :] < R)
        base = (b * SPANS + i) * 6 * R + r
        if LSE:
            base = base + 2 * plane * R
            m = tl.load(STAT + base, valid, -float("inf"))
            z = tl.load(STAT + base + R, valid, 0.)
            top = tl.max(m, 0)
            safe = tl.where(top == -float("inf"), 0., top)
            total = tl.sum(z * tl.exp(m - safe), 0)
            value = tl.where(total > 0., safe + tl.log(total), float("inf"))
            tl.store(OUT + (b * WIDTH + plane) * R + r, value, r < R)
        else:
            terms = tl.load(STAT + base + plane * R, valid, 0.)
            tl.store(OUT + (b * 9 + OFFSET + plane) * R + r, tl.sum(terms, 0), r < R)


    @triton.jit
    def _write_inverse_bank(INDICES, INVERSE, T, N, BLOCK: tl.constexpr):
        batch = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        row = tl.load(INDICES + batch * N + cols, cols < N, 0)
        tl.store(INVERSE + batch * T + row, cols, cols < N)

    @triton.jit
    def _merge_write_gradients(W, INVERSE, DK, DV, DVN, KS, KC, COL, SCALE, OUT,
                               B, T, N, H, w_b, w_t, w_h,
                               ROWS: tl.constexpr, BLOCK: tl.constexpr):
        flat = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        valid = flat < B * T
        batch = flat // T
        row = flat % T
        h = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        hm = valid[:, None] & (h[None, :] < H)
        col = tl.load(INVERSE + flat, valid, -1)
        before = tl.load(INVERSE + flat - 1, valid & (row > 0), -1)
        own = hm & (col[:, None] >= 0)
        scalar_offset = batch * N + col
        key_offset = scalar_offset[:, None] * H + h[None, :]
        v = tl.load(W + (batch * w_b + row * w_t)[:, None] + h[None, :] * w_h,
                    own, 0.0).to(tl.float32)
        correction = tl.load(KC + scalar_offset, col >= 0, 0.0)
        correction *= tl.load(COL + scalar_offset, col >= 0, 0.0)
        scale = tl.load(SCALE)
        correction *= -scale
        key_scale = tl.load(KS + scalar_offset, col >= 0, 0.0) * scale
        key_grad = tl.load(DK + key_offset, own, 0.0) * key_scale[:, None]
        grad = tl.where(own, tl.fma(v, correction[:, None], key_grad)
                        + tl.load(DV + key_offset, own, 0.0), 0.0)
        grad += tl.load(DVN + (batch * N + before)[:, None] * H + h[None, :],
                        hm & (before[:, None] >= 0), 0.0)
        # Clamping the successor of the last entry maps it to the last row.
        grad += tl.load(DVN + key_offset, own & (row[:, None] == T - 1), 0.0)
        tl.store(OUT + flat[:, None] * H + h[None, :], grad, hm)

    @triton.jit
    def _partition_lane(MEMBER, ORDER, COUNTS, LENGTH, BLOCK: tl.constexpr):
        lane = tl.program_id(0).to(tl.int64)
        row = tl.arange(0, BLOCK)
        base = lane * LENGTH
        member = tl.load(MEMBER + base + row, row < LENGTH, False)
        flags = member.to(tl.int32)
        prefix = tl.cumsum(flags, 0)
        count = tl.sum(flags, 0)
        destination = tl.where(member, prefix - 1, count + row - prefix)
        tl.store(ORDER + base + destination, row.to(tl.int64), row < LENGTH)
        tl.store(COUNTS + lane, count)

    @triton.jit
    def _write_admitted_order(MEMBER, PREFIX, ORDER, LENGTH, BLOCK: tl.constexpr):
        lane = tl.program_id(0).to(tl.int64)
        row = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        base = lane * LENGTH
        count = tl.load(PREFIX + base + LENGTH - 1)
        member = tl.load(MEMBER + base + row, row < LENGTH, False)
        prefix = tl.load(PREFIX + base + row, row < LENGTH, 0)
        destination = tl.where(member, prefix - 1, count + row - prefix)
        tl.store(ORDER + base + destination, row.to(tl.int64), row < LENGTH)

    @triton.jit
    def _scatter_tail(ROWS, KEY, NEXT, OUT, STRIDE, N, H, S, T, BLOCK: tl.constexpr):
        entry = tl.program_id(0).to(tl.int64)
        b = entry // N
        row = tl.load(ROWS + b * STRIDE + entry % N) - (S - T)
        successor = tl.minimum(row + 1, T - 1)
        h = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        # The successor of the last historical row still carries credit.
        if row >= 0:
            k = tl.load(KEY + entry * H + h, h < H, 0.)
            tl.atomic_add(OUT + (b * T + row) * H + h, k, h < H, sem="relaxed")
        if successor >= 0:
            v = tl.load(NEXT + entry * H + h, h < H, 0.)
            tl.atomic_add(OUT + (b * T + successor) * H + h, v, h < H, sem="relaxed")

    @triton.jit
    def _row_vjp(X, D, ROWS, DV, OUT, N, H, SB, SR, SI,
                 KEY: tl.constexpr, BLOCK: tl.constexpr):
        entry = tl.program_id(0).to(tl.int64)
        b, i = entry // N, entry % N
        if KEY:
            i = tl.load(ROWS + b * SI + i)
        h = tl.arange(0, BLOCK)
        x = tl.load(X + b * SB + i * SR + h, h < H, 0.).to(tl.float32)
        grad = tl.load(D + entry * H + h, h < H, 0.)
        norm = tl.sqrt(tl.sum(x * x, 0))
        safe = tl.maximum(norm, 1e-12, propagate_nan=tl.PropagateNan.ALL)
        unit = tl.div_rn(x, safe)
        tangent = grad - unit * tl.sum(unit * grad, 0)
        result = tl.div_rn(tl.where(norm >= 1e-12, tangent, grad), safe)
        if KEY:
            result += tl.load(DV + entry * H + h, h < H, 0.)
        tl.store(OUT + entry * H + h, result, h < H)

    @triton.jit
    def _gather_read_rows(W, IDX, COCK, BIAS, K, VN, KS, KC, CK, KB, S, N, H,
                          SW_B, SW_S,
                          NORMS: tl.constexpr, BLOCK: tl.constexpr, NORMALIZE: tl.constexpr = False):
        entry = tl.program_id(0).to(tl.int64)
        batch = entry // N
        row = tl.load(IDX + entry)
        nxt = tl.minimum(row + 1, S - 1)
        h = tl.arange(0, BLOCK)
        source = batch * SW_B + row * SW_S
        values = tl.load(W + source + h, h < H, 0.0)
        successor = tl.load(W + batch * SW_B + nxt * SW_S + h, h < H, 0.0)
        tl.store(K + entry * H + h, values, h < H)
        tl.store(VN + entry * H + h, successor, h < H)
        if NORMALIZE:
            f = values.to(tl.float32)
            norm = tl.sqrt(tl.sum(f * f, 0))
            denom = tl.maximum(norm, 1e-12, propagate_nan=tl.PropagateNan.ALL)
            tl.store(KS + entry * H + h, tl.div_rn(f, denom), h < H)
        elif NORMS:
            f = values.to(tl.float32)
            norm = tl.sqrt(tl.sum(f * f, 0))
            inv = tl.div_rn(1.0, tl.maximum(norm, 1e-12, propagate_nan=tl.PropagateNan.ALL))
            tl.store(KS + entry, inv)
            tl.store(KC + entry, tl.where(norm >= 1e-12, inv * inv, 0.0))
        tags = tl.arange(0, 4)
        tl.store(CK + entry * 4 + tags, tl.load(COCK + (batch * S + row) * 4 + tags))
        tl.store(KB + entry, tl.load(BIAS + batch * S + row))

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
    def _weighted_mean(total, mass):
        # Reconstructing exp(score - FP32 logsumexp) can leave a small
        # mass error. Do not amplify it in the centered softmax gradient.
        return total / tl.where(mass > 0., mass, 1.)

    @triton.jit
    def _tile_lse(x, mask):
        top = tl.max(tl.where(mask, x, float("-inf")), 1)
        safe = tl.where(top == float("-inf"), 0.0, top)
        z = tl.sum(tl.where(mask, tl.exp(x - safe[:, None]), 0.0), 1)
        return tl.where(z > 0, safe + tl.log(z), float("inf"))

    @triton.jit
    def _fwd_glue(RAW, KB, CQ, CK, POS, SCAL, QS, KS, WSP, WI, LSE, STAT, R, N, T, t0, CSPAN,
                  s_raw_b, s_raw_r, s_kb_b, s_cq_b, s_cq_r, s_ck_b, s_pos_b, s_qs_b, s_ks_b,
                  SEQ: tl.constexpr, PHASE: tl.constexpr, RAW_ROWS: tl.constexpr,
                  BR: tl.constexpr, BN: tl.constexpr):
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
        if RAW_ROWS:
            qs_r = tl.load(QS + b * s_qs_b + rows, rmask, 0.0)
        raw_base = RAW + b * s_raw_b + rows[:, None] * s_raw_r
        lb = LSE + b * 3 * R + rows
        if PHASE < 2:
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
                if RAW_ROWS:
                    ks_c = tl.load(KS + b * s_ks_b + cols, cm, 0.0)
                    raw = (raw * qs_r[:, None]) * ks_c[None, :]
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
        elif PHASE == 2:
            lse_s = tl.load(lb, rmask, float("inf"))
            lse_p = tl.load(lb + R, rmask, float("inf"))
            lse_i = tl.load(lb + 2 * R, rmask, float("inf"))
        out_base = b * R * N + rows[:, None] * N
        for n0 in range(c_lo, c_hi, BN):
            cols = n0 + tl.arange(0, BN)
            cm = cols < c_hi
            om = rmask[:, None] & cm[None, :]
            raw = tl.load(raw_base + cols[None, :], om, 0.0)
            if RAW_ROWS:
                ks_c = tl.load(KS + b * s_ks_b + cols, cm, 0.0)
                raw = (raw * qs_r[:, None]) * ks_c[None, :]
            kb = tl.load(KB + b * s_kb_b + cols, cm, 0.0)
            pos = tl.load(POS + b * s_pos_b + cols, cm, 1073741824)
            cc, _a, _b, _c, _d = _cocktail4(CK, b * s_ck_b, cols, cm, cq0, cq1, cq2, cq3)
            s = raw * scale + kb[None, :]
            p = s + cg * cc
            allow, induct = _masks(pos, t, rmask, cm, T, SEQ)
            if PHASE == 3:
                lse_s = _tile_lse(s, allow)
                lse_p = _tile_lse(p, allow)
                lse_i = _tile_lse(s, induct)
                tl.store(lb, lse_s, rmask)
                tl.store(lb + R, lse_p, rmask)
                tl.store(lb + 2 * R, lse_i, rmask)
            w_s = tl.where(allow, tl.exp(s - lse_s[:, None]), 0.0)
            w_p = tl.where(allow, tl.exp(p - lse_p[:, None]), 0.0)
            w_i = tl.where(induct, tl.exp(s - lse_i[:, None]), 0.0)
            tl.store(WSP + out_base + cols[None, :],
                     (sg * w_s + pg * w_p).to(WSP.dtype.element_ty), om)
            tl.store(WI + out_base + cols[None, :], (ig * w_i).to(WI.dtype.element_ty), om)

    @triton.jit
    def _bwd_glue(RAW, U, UN, KB, CQ, CK, POS, SCAL, LSE, QS, KS, G, GQS, WSP, WI, ROWS, STAT,
                  COL_PART, R, N, T, t0, CSPAN, RT,
                  s_raw_b, s_raw_r, s_kb_b, s_cq_b, s_cq_r, s_ck_b, s_pos_b, s_qs_b, s_ks_b,
                  SEQ: tl.constexpr, PHASE: tl.constexpr, RAW_ROWS: tl.constexpr,
                  BR: tl.constexpr, BN: tl.constexpr, CENTER: tl.constexpr = False):
        """PHASE 0: everything for all of N; ROWS[b, 9, R] = e_s, e_p, e_i, d_scale,
        d_cg, dcq0..3 (x cg), plus per-row-tile column partials COL_PART[b, rt, 6, N]
        = (dkb, col, dck0..3). PHASE 1: per-span e partials to STAT[b, span, 3, R].
        PHASE 2: one span's g/weights/column-partials from the combined e (ROWS[:, 0:3])
        and per-span row partials to STAT[b, span, 6, R]."""
        b = tl.program_id(0).to(tl.int64)
        rt_id = tl.program_id(1)
        rows = rt_id * BR + tl.arange(0, BR)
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
        if RAW_ROWS:
            qs_r = tl.load(QS + b * s_qs_b + rows, rmask, 0.0)
        if PHASE == 3:
            e_s = tl.zeros((BR,), tl.float32)
            e_p = tl.zeros((BR,), tl.float32)
            e_i = tl.zeros((BR,), tl.float32)
        elif PHASE != 2:
            e_s = tl.zeros((BR,), tl.float32)
            e_p = tl.zeros((BR,), tl.float32)
            e_i = tl.zeros((BR,), tl.float32)
            z_s = tl.zeros((BR,), tl.float32)
            z_p = tl.zeros((BR,), tl.float32)
            z_i = tl.zeros((BR,), tl.float32)
            for n0 in range(c_lo, c_hi, BN):
                cols = n0 + tl.arange(0, BN)
                cm = cols < c_hi
                om = rmask[:, None] & cm[None, :]
                raw = tl.load(raw_base + cols[None, :], om, 0.0)
                if RAW_ROWS:
                    ks_c = tl.load(KS + b * s_ks_b + cols, cm, 0.0)
                    raw = (raw * qs_r[:, None]) * ks_c[None, :]
                u = tl.load(U + dense + cols[None, :], om, 0.0)
                un = tl.load(UN + dense + cols[None, :], om, 0.0)
                kb = tl.load(KB + b * s_kb_b + cols, cm, 0.0)
                pos = tl.load(POS + b * s_pos_b + cols, cm, 1073741824)
                cc, _a, _b, _c, _d = _cocktail4(CK, b * s_ck_b, cols, cm, cq0, cq1, cq2, cq3)
                s = raw * scale + kb[None, :]
                p = s + cg * cc
                allow, induct = _masks(pos, t, rmask, cm, T, SEQ)
                w_s = tl.where(allow, tl.exp(s - lse_s[:, None]), 0.0)
                w_p = tl.where(allow, tl.exp(p - lse_p[:, None]), 0.0)
                w_i = tl.where(induct, tl.exp(s - lse_i[:, None]), 0.0)
                e_s += tl.sum(w_s * u, 1)
                e_p += tl.sum(w_p * u, 1)
                e_i += tl.sum(w_i * un, 1)
                if CENTER:
                    z_s += tl.sum(w_s, 1)
                    z_p += tl.sum(w_p, 1)
                    z_i += tl.sum(w_i, 1)
            if CENTER:
                e_s = _weighted_mean(e_s, z_s)
                e_p = _weighted_mean(e_p, z_p)
                e_i = _weighted_mean(e_i, z_i)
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
        cp_base = COL_PART + (b * RT + rt_id.to(tl.int64)) * 6 * N
        for n0 in range(c_lo, c_hi, BN):
            cols = n0 + tl.arange(0, BN)
            cm = cols < c_hi
            om = rmask[:, None] & cm[None, :]
            raw = tl.load(raw_base + cols[None, :], om, 0.0)
            if RAW_ROWS:
                ks_c = tl.load(KS + b * s_ks_b + cols, cm, 0.0)
                raw = (raw * qs_r[:, None]) * ks_c[None, :]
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
            if PHASE == 3:
                e_s = tl.sum(w_s * u, 1)
                e_p = tl.sum(w_p * u, 1)
                e_i = tl.sum(w_i * un, 1)
                if CENTER:
                    e_s = _weighted_mean(e_s, tl.sum(w_s, 1))
                    e_p = _weighted_mean(e_p, tl.sum(w_p, 1))
                    e_i = _weighted_mean(e_i, tl.sum(w_i, 1))
            gp = tl.where(om, pg * w_p * (u - e_p[:, None]), 0.0)
            g = tl.where(om, sg * w_s * (u - e_s[:, None]) + gp + ig * w_i * (un - e_i[:, None]), 0.0)
            if RAW_ROWS:
                tl.store(G + dense + cols[None, :], (g * ks_c[None, :]).to(G.dtype.element_ty), om)
                tl.store(GQS + dense + cols[None, :], (g * qs_r[:, None]).to(GQS.dtype.element_ty), om)
            else:
                tl.store(G + dense + cols[None, :], g.to(G.dtype.element_ty), om)
            tl.store(WSP + dense + cols[None, :],
                     (sg * w_s + pg * w_p).to(WSP.dtype.element_ty), om)
            tl.store(WI + dense + cols[None, :], (ig * w_i).to(WI.dtype.element_ty), om)
            tl.store(cp_base + 0 * N + cols, tl.sum(g, 0), cm)
            if RAW_ROWS:
                tl.store(cp_base + 1 * N + cols, tl.sum(g * raw, 0), cm)
            tl.store(cp_base + 2 * N + cols, tl.sum(gp * cq0[:, None], 0), cm)
            tl.store(cp_base + 3 * N + cols, tl.sum(gp * cq1[:, None], 0), cm)
            tl.store(cp_base + 4 * N + cols, tl.sum(gp * cq2[:, None], 0), cm)
            tl.store(cp_base + 5 * N + cols, tl.sum(gp * cq3[:, None], 0), cm)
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


@torch.library.custom_op("dabsn::admitted_order", mutates_args=())
def admitted_order(member: Tensor) -> tuple[Tensor, Tensor]:
    """Stable partition of a binary membership mask and its per-lane counts."""
    batch, length = member.shape
    if not (_HAS_TRITON and member.is_cuda and member.is_contiguous()
            and batch > 0 and 0 < length < (1 << 31)):
        return member.sum(dim=1), torch.argsort(
            member.to(torch.uint8), dim=1, descending=True, stable=True
        )
    from . import autotune

    def prefix_scan():
        prefix = member.cumsum(1, dtype=torch.int32)
        order = torch.empty_like(member, dtype=torch.int64)
        block = 256
        _write_admitted_order[(batch, triton.cdiv(length, block))](
            member, prefix, order, length, BLOCK=block)
        return prefix[:, -1].to(torch.int64), order

    def single():
        order = torch.empty_like(member, dtype=torch.int64)
        counts = member.new_empty((batch,), dtype=torch.int64)
        _partition_lane[(batch,)](
            member, order, counts, length, BLOCK=triton.next_power_of_2(max(32, length)),
            num_warps=4 if length <= 2048 else 8)
        return counts, order

    def sort():
        return member.sum(dim=1), torch.argsort(
            member.to(torch.uint8), dim=1, descending=True, stable=True)

    with torch.cuda.device(member.device):
        choices = {"prefix": prefix_scan, "sort": sort}
        if length <= 16384:
            choices["single"] = single
        key = ("read_membership", batch, autotune.bucket(length), length <= 2048)
        return choices.get(autotune.choose(key, member.device, choices), prefix_scan)()


@admitted_order.register_fake
def _admitted_order_fake(member):
    return member.new_empty((member.shape[0],), dtype=torch.int64), member.new_empty(
        member.shape, dtype=torch.int64
    )


def scatter_tail(rows, key, successor, length, tail, reference):
    from . import autotune

    b, n, h = key.shape
    if not (_HAS_TRITON and min(b, n, h) > 0 and rows.stride(-1) == 1
            and key.is_contiguous() and successor.is_contiguous()
            and key.dtype == successor.dtype == torch.float32
            and not torch.are_deterministic_algorithms_enabled()):
        return reference()

    def fused():
        out = key.new_zeros((b, tail, h))
        _scatter_tail[(b * n, triton.cdiv(h, 256))](
            rows, key, successor, out, rows.stride(0), n, h, length, tail, BLOCK=256)
        return out

    with torch.cuda.device(key.device):
        choices = {"compact": reference, "fused": fused}
        shape = ("read_scatter_tail", b, autotune.bucket(n), h, tail, autotune.bucket(length))
        return choices.get(autotune.choose(shape, key.device, choices), reference)()


def bank_row_vjp(x, dq, w, rows, dk, dv, reference):
    """Read original rows at full precision, including when GEMMs use rounded keys."""
    from . import autotune

    b, t, h = dq.shape
    n = dk.shape[1]
    if not (_HAS_TRITON and 0 < h <= 16384 and min(b, t, n) > 0
            and rows.stride(1) == 1
            and all(a.stride(-1) == 1 and a.dtype in _WRITE_GRAD_DTYPES for a in (x, w))
            and all(a.is_contiguous() and a.dtype == torch.float32 for a in (dq, dk, dv))):
        return reference()

    def fused(warps):
        def launch(src, grad, count, key):
            out = torch.empty_like(grad)
            _row_vjp[(b * count,)](
                src, grad, rows, dv, out, count, h, src.stride(0), src.stride(1), rows.stride(0),
                KEY=key, BLOCK=triton.next_power_of_2(max(32, h)), num_warps=warps,
                enable_fp_fusion=False)
            return out
        return launch(x, dq, t, False), launch(w, dk, n, True)

    with torch.cuda.device(x.device):
        key = ("read_bank_row_vjp", b, t, h, autotune.bucket(n), str(x.dtype), str(w.dtype),
               x.is_contiguous(), w.is_contiguous())
        choices = {"torch": reference, "four": lambda: fused(4), "eight": lambda: fused(8)}
        return choices.get(autotune.choose(key, x.device, choices), reference)()


def gather_read_rows(w, idx, cock, bias, dtype, *, norms, normalize=False):
    """Gather key, successor and metadata in one pass, casting only selected rows.

    Accepts unit-strided inner rows on ``w`` (including zero-copy prefix slices
    of a preallocated growing online bank where ``w.stride(0) > S * H``).
    """
    if not (_HAS_TRITON and w.is_cuda and w.dtype in
            (torch.float16, torch.bfloat16, torch.float32)
            and w.stride(-1) == 1
            and all(value.is_contiguous() for value in (idx, cock, bias))):
        return None
    batch, length, hidden = w.shape
    entries = idx.shape[1]
    if not (batch * entries > 0 and 0 < hidden <= (8192 if normalize or norms else 4096)):
        return None
    key = w.new_empty((batch, entries, hidden), dtype=dtype)
    successor = torch.empty_like(key)
    key_norm = w.new_empty((batch, entries), dtype=torch.float32) if norms else bias
    if normalize:
        key_norm = torch.empty_like(key)
    norm_grad = torch.empty_like(key_norm) if norms else bias
    key_cock = cock.new_empty((batch, entries, 4))
    key_bias = bias.new_empty((batch, entries))
    with torch.cuda.device(w.device):
        _gather_read_rows[(batch * entries,)](
            w, idx, cock, bias, key, successor, key_norm, norm_grad, key_cock, key_bias,
            length, entries, hidden, w.stride(0), w.stride(1),
            NORMS=norms, NORMALIZE=normalize,
            BLOCK=triton.next_power_of_2(max(32, hidden)),
            num_warps=4, enable_fp_fusion=False,
        )
    return key, successor, key_norm, norm_grad, key_cock, key_bias


def merge_read_write_gradients(w, idx, dk, dv, dvn, ks, kc, col, scal):
    """Use a distinct admitted-row index to assemble the write adjoint by row."""
    batch, length, hidden = w.shape
    entries = idx.shape[1]
    if not (_HAS_TRITON and w.is_cuda and w.dtype in _WRITE_GRAD_DTYPES
            and batch > 0 and length > 0 and hidden > 0 and entries > 0):
        return None
    inverse = idx.new_full((batch, length), -1, dtype=torch.int32)
    out = torch.empty(w.shape, device=w.device, dtype=w.dtype)
    block, rows = 256, 4
    with torch.cuda.device(w.device):
        _write_inverse_bank[(batch, triton.cdiv(entries, block))](
            idx, inverse, length, entries, BLOCK=block,
        )
        _merge_write_gradients[(triton.cdiv(batch * length, rows), triton.cdiv(hidden, block))](
            w, inverse, dk, dv, dvn, ks.contiguous(), kc.contiguous(), col, scal, out,
            batch, length, entries, hidden, *w.stride(), ROWS=rows, BLOCK=block,
        )
    return out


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


def _span_reduce_into(stat: Tensor, out: Tensor, *, lse=False, offset=0):
    """Reduce span statistics for all three reads. Called on the input device."""
    batch, spans, _, rows = stat.shape
    width = 3 if offset == 0 else 6
    def native():
        if lse:
            out.copy_(_combine_lse(stat))
        else:
            torch.sum(stat[:, :, :width], dim=1, out=out[:, offset:offset + width])

    def fused():
        block = triton.next_power_of_2(spans)
        tile = min(64, 8192 // block)
        _reduce_spans[(batch * triton.cdiv(rows, tile) * width,)](
            stat, out, rows, spans, WIDTH=width, OFFSET=offset, LSE=lse,
            BLOCK=block, TILE=tile, num_warps=1 if block <= 4 else 4)

    if spans <= 1024 and stat.is_cuda and _HAS_TRITON:
        mode = os.environ.get("DABSN_READ_FUSED_SPANS", "auto")
        if mode == "auto" and not torch.compiler.is_compiling():
            from . import autotune
            key = ("read_spans", batch, spans, rows, lse, offset)
            mode = autotune.choose(key, stat.device, {"1": fused, "0": native})
        if mode == "1":
            return fused()
    return native()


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


def _run_unsplit(launch, direction, raw, dt, seq, raw_rows, br, bn):
    # A tile-local normalization is valid only when every column participates.
    if torch.compiler.is_compiling():
        return launch(0)
    from . import autotune
    if raw.shape[-1] > bn:
        if br == 16 and bn == 128 and raw.shape[-1] <= 256:
            # Cover the entire bank in one reduction. Eight warps keep
            # the per-thread tile size equal to the two-pass schedule.
            key = ("read_wide_single", direction, tuple(raw.shape), str(raw.dtype),
                   str(dt), bool(seq), raw_rows, br, bn)
            def single():
                return launch(3, 256, 8)
            choice = autotune.choose(key, raw.device, {"double": lambda: launch(0),
                                                       "single": single})
            return single() if choice == "single" else launch(0)
        # Compare one additional schedule on long banks. Keep the row
        # grouping fixed so the column-gradient workspace can be shared.
        if br != 16 or bn != 128 or raw.shape[-1] < 512:
            return launch(0)
        key = ("read_long_tile", direction, *raw.shape[:2], autotune.bucket(raw.shape[-1]),
               str(raw.dtype), str(dt), bool(seq), raw_rows, br, bn)
        def alternate():
            return launch(0, 256, 4) if direction == "forward" else launch(0, 128, 8)
        choice = autotune.choose(key, raw.device, {"base": lambda: launch(0), "alt": alternate})
        return alternate() if choice == "alt" else launch(0)
    key = ("read_single_tile", direction, tuple(raw.shape), str(raw.dtype), str(dt),
           bool(seq), raw_rows, br, bn)
    choice = autotune.choose(key, raw.device, {"single": lambda: launch(3),
                                               "double": lambda: launch(0)})
    return launch(3 if choice == "single" else 0)


def forward_glue(raw: Tensor, kb: Tensor, cq: Tensor, ck: Tensor, pos: Tensor, scal: Tensor,
                 t0: int, total_rows: int, seq: bool, out_dtype=None,
                 qs: Tensor | None = None, ks: Tensor | None = None,
                 wsp_out: Tensor | None = None, wi_out: Tensor | None = None):
    """(wsp, wi, lse[b,3,R]) for one block; raw [b,R,n] FP32 scores (optionally
    scaled in-kernel by ``qs`` [b,R] and ``ks`` [b,n]). ``wsp``/``wi`` are GEMM
    operands, written in ``out_dtype`` (default FP32)."""
    raw = raw.contiguous()
    _check(kb, cq, ck, pos)
    nb, R, N = raw.shape
    dt = out_dtype or torch.float32
    raw_rows = qs is not None and ks is not None
    if raw_rows:
        qs_t = qs.contiguous()
        ks_t = ks.contiguous()
        s_qs_b, s_ks_b = qs_t.stride(0), ks_t.stride(0)
    else:
        qs_t = kb
        ks_t = kb
        s_qs_b, s_ks_b = 0, 0
    wsp = raw.new_empty(raw.shape, dtype=dt) if wsp_out is None else wsp_out
    wi = torch.empty_like(wsp) if wi_out is None else wi_out
    lse = torch.empty((nb, 3, R), device=raw.device, dtype=torch.float32)
    br, bn, spans = _tiles(nb, R, N, raw.device)
    rt = triton.cdiv(R, br)
    strides = (raw.stride(0), raw.stride(1), kb.stride(0), cq.stride(0), cq.stride(1),
               ck.stride(0), pos.stride(0), s_qs_b, s_ks_b)
    with torch.cuda.device(raw.device):
        if spans == 1:
            def launch(phase, columns=bn, warps=4):
                _fwd_glue[(nb, rt, 1)](raw, kb, cq, ck, pos, scal, qs_t, ks_t, wsp, wi, lse, lse,
                                       R, N, total_rows, t0, N, *strides, SEQ=bool(seq), PHASE=phase,
                                       RAW_ROWS=raw_rows, BR=br, BN=columns, num_warps=warps)
            _run_unsplit(launch, "forward", raw, dt, seq, raw_rows, br, bn)
        else:
            span = _span(N, spans, bn)
            spans = triton.cdiv(N, span)
            stat = torch.empty((nb, spans, 6, R), device=raw.device, dtype=torch.float32)
            _fwd_glue[(nb, rt, spans)](raw, kb, cq, ck, pos, scal, qs_t, ks_t, wsp, wi, lse, stat,
                                       R, N, total_rows, t0, span, *strides, SEQ=bool(seq),
                                       PHASE=1, RAW_ROWS=raw_rows, BR=br, BN=bn, num_warps=4)
            _span_reduce_into(stat, lse, lse=True)
            _fwd_glue[(nb, rt, spans)](raw, kb, cq, ck, pos, scal, qs_t, ks_t, wsp, wi, lse, stat,
                                       R, N, total_rows, t0, span, *strides, SEQ=bool(seq),
                                       PHASE=2, RAW_ROWS=raw_rows, BR=br, BN=bn, num_warps=4)
    return wsp, wi, lse


def backward_glue(raw: Tensor, u: Tensor, un: Tensor, kb: Tensor, cq: Tensor, ck: Tensor,
                  pos: Tensor, scal: Tensor, lse: Tensor, t0: int, total_rows: int, seq: bool,
                  out_dtype=None, qs: Tensor | None = None, ks: Tensor | None = None):
    """Fused backward glue with in-kernel column reductions (no ``gp`` materialization).

    Returns ``(g_out, g_qs, wsp, wi, rows, dkb_blk, col_blk, dck_blk)`` where:
    - ``g_out`` is in ``out_dtype`` (``g * ks`` when ``qs``/``ks`` provided, else ``g``);
    - ``g_qs`` is ``g * qs`` in ``out_dtype`` when ``qs``/``ks`` provided, else ``None``;
    - ``wsp``/``wi`` are in ``out_dtype``;
    - ``rows`` [b, 9, R] holds e_s, e_p, e_i, d_scale, d_cg, dcq[0..3] (x cg);
    - ``dkb_blk`` [b, N], ``col_blk`` [b, N] (valid when raw_rows), ``dck_blk`` [b, N, 4].
    """
    raw = raw.contiguous()
    u = u.contiguous()
    un = un.contiguous()
    lse = lse.contiguous()
    _check(kb, cq, ck, pos)
    nb, R, N = raw.shape
    dt = out_dtype or torch.float32
    raw_rows = qs is not None and ks is not None
    if raw_rows:
        qs_t = qs.contiguous()
        ks_t = ks.contiguous()
        s_qs_b, s_ks_b = qs_t.stride(0), ks_t.stride(0)
        g_qs = torch.empty((nb, R, N), device=raw.device, dtype=dt)
    else:
        qs_t = kb
        ks_t = kb
        s_qs_b, s_ks_b = 0, 0
        g_qs = None
    g_out = torch.empty((nb, R, N), device=raw.device, dtype=dt)
    wsp = torch.empty((nb, R, N), device=raw.device, dtype=dt)
    wi = torch.empty_like(wsp)
    rows = torch.empty((nb, 9, R), device=raw.device, dtype=torch.float32)
    br, bn, spans = _tiles(nb, R, N, raw.device)
    rt = triton.cdiv(R, br)
    col_part = torch.empty((nb, rt, 6, N), device=raw.device, dtype=torch.float32)
    strides = (raw.stride(0), raw.stride(1), kb.stride(0), cq.stride(0), cq.stride(1),
               ck.stride(0), pos.stride(0), s_qs_b, s_ks_b)
    gqs_arg = g_qs if raw_rows else g_out
    with torch.cuda.device(raw.device):
        if spans == 1:
            def launch(phase, columns=bn, warps=4):
                _bwd_glue[(nb, rt, 1)](raw, u, un, kb, cq, ck, pos, scal, lse, qs_t, ks_t,
                                       g_out, gqs_arg, wsp, wi, rows, rows, col_part,
                                       R, N, total_rows, t0, N, rt, *strides,
                                       SEQ=bool(seq), PHASE=phase, RAW_ROWS=raw_rows,
                                       CENTER=br == 16 and bn == 128 and 128 < N <= 256,
                                       BR=br, BN=columns, num_warps=warps)
            _run_unsplit(launch, "backward", raw, dt, seq, raw_rows, br, bn)
        else:
            span = _span(N, spans, bn)
            spans = triton.cdiv(N, span)
            stat = torch.empty((nb, spans, 6, R), device=raw.device, dtype=torch.float32)
            _bwd_glue[(nb, rt, spans)](raw, u, un, kb, cq, ck, pos, scal, lse, qs_t, ks_t,
                                       g_out, gqs_arg, wsp, wi, rows, stat, col_part,
                                       R, N, total_rows, t0, span, rt, *strides,
                                       SEQ=bool(seq), PHASE=1, RAW_ROWS=raw_rows,
                                       BR=br, BN=bn, num_warps=4)
            _span_reduce_into(stat, rows)
            _bwd_glue[(nb, rt, spans)](raw, u, un, kb, cq, ck, pos, scal, lse, qs_t, ks_t,
                                       g_out, gqs_arg, wsp, wi, rows, stat, col_part,
                                       R, N, total_rows, t0, span, rt, *strides,
                                       SEQ=bool(seq), PHASE=2, RAW_ROWS=raw_rows,
                                       BR=br, BN=bn, num_warps=4)
            _span_reduce_into(stat, rows, offset=3)
    cols = col_part[:, 0] if rt == 1 else col_part.sum(1)  # [nb, 6, N]
    dkb_blk = cols[:, 0]
    col_blk = cols[:, 1] if raw_rows else None
    dck_blk = cols[:, 2:6].transpose(1, 2)
    return g_out, g_qs, wsp, wi, rows, dkb_blk, col_blk, dck_blk


__all__ = ["backward_glue", "forward_glue", "glue_supported"]
