"""Fused CUDA long memory: the canonical LONG prediction-error recurrence in one pass.

Per batch row and hidden unit, exactly the reference recurrence of
``DABSNRead._long_scan_from_state``::

    pe_t  = tanh(|w_t - e_{t-1}|)
    e_t   = a_e e_{t-1} + (1 - a_e) w_t
    r_t   = a_r r_{t-1} + (1 - a_r)(1 - pe_t)
    eff_t = R + (1 - R) S r_t
    L_t   = eff_t L_{t-1} + (1 - eff_t) p_t pe_t w_t

with ``R = sigmoid(logit_retain)``, ``a_e = sigmoid(logit_expect_retain)``,
``a_r = sigmoid(logit_retention_decay)``, ``S = sigmoid(logit_retention_strength)``.

Forward saves ONLY chunk-start checkpoints ``ckpt [B, C, 3, H]`` (``CL = 64``,
eliminating ``out + eprev + rseq`` ``[B, T, H]`` saved tapes -- >50x smaller
autograd VRAM!). Backward runs chunk-parallel across ``(B * nh * C)`` warps:
using the 24 KB shared-memory CUDA C++ kernel (``dabsn_long_bwd_cuda``, zero
transient global memory) when available, or a chunk-parallel 3x3 affine costate
Triton scan otherwise. ``gout`` is read directly in its native dtype/strides.
"""

from __future__ import annotations

from typing import List, Optional

import torch
from torch import Tensor
from ._arch import on_tensor_device

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False

_BH = 32
_CHUNK = 64  # matches LONG_CL = 64 in dabsn_cuda_ext.cu


if _HAS_TRITON:

    @triton.jit
    def _tanh(x):
        e = tl.exp(-2.0 * tl.abs(x))
        y = (1.0 - e) / (1.0 + e)
        return tl.where(x >= 0, y, -y)

    @triton.jit
    def _long_fwd_kernel(W, P, L0, E0, R0, LR, LE, LD, LS, OUT, CKPT, LF, EF, RF,
                         T, H, C, CL, sw_b, sw_t, sw_h, sp_b, sp_t, sp_h,
                         SAVE: tl.constexpr, INIT: tl.constexpr, BH: tl.constexpr):
        pid = tl.program_id(0)
        nh = tl.cdiv(H, BH)
        b = (pid // nh).to(tl.int64)
        h = (pid % nh) * BH + tl.arange(0, BH)
        hm = h < H
        R = tl.sigmoid(tl.load(LR).to(tl.float32))
        ae = tl.sigmoid(tl.load(LE).to(tl.float32))
        ar = tl.sigmoid(tl.load(LD).to(tl.float32))
        S = tl.sigmoid(tl.load(LS).to(tl.float32))
        if INIT:
            L = tl.load(L0 + b * H + h, hm, 0.0)
            e = tl.load(E0 + b * H + h, hm, 0.0)
            r = tl.load(R0 + b * H + h, hm, 0.0)
        else:
            L = tl.zeros((BH,), tl.float32)
            e = tl.zeros((BH,), tl.float32)
            r = tl.full((BH,), 1.0, tl.float32)
        wb = W + b * sw_b + h * sw_h
        pb = P + b * sp_b + h * sp_h
        ob = b * T * H + h
        for t in range(0, T):
            if SAVE:
                if (t % CL) == 0:
                    ck_off = ((b * C + (t // CL)) * 3) * H + h
                    tl.store(CKPT + ck_off + 0 * H, L, hm)
                    tl.store(CKPT + ck_off + 1 * H, e, hm)
                    tl.store(CKPT + ck_off + 2 * H, r, hm)
            w = tl.load(wb + t * sw_t, hm, 0.0).to(tl.float32)
            p = tl.load(pb + t * sp_t, hm, 0.0).to(tl.float32)
            pe = _tanh(tl.abs(w - e))
            e = ae * e + (1.0 - ae) * w
            r = ar * r + (1.0 - ar) * (1.0 - pe)
            eff = R + (1.0 - R) * S * r
            L = eff * L + (1.0 - eff) * (p * pe * w)
            tl.store(OUT + ob + t * H, L.to(OUT.dtype.element_ty), hm)
        tl.store(LF + b * H + h, L, hm)
        tl.store(EF + b * H + h, e, hm)
        tl.store(RF + b * H + h, r, hm)

    @triton.jit
    def _long_chunk_kernel(W, P, LR, LE, LD, LS, CKPT, EL, RL, LL, LP, OUT,
                           T, H, C, CL, sw_b, sw_t, sw_h, sp_b, sp_t, sp_h,
                           PHASE: tl.constexpr, BH: tl.constexpr):
        # CKPT layout is [B, C, 3, H]: slot 0 = L_start, slot 1 = e_start, slot 2 = r_start.
        pid = tl.program_id(0)
        nh = tl.cdiv(H, BH)
        c = pid % C
        hb = (pid // C) % nh
        b = (pid // (C * nh)).to(tl.int64)
        h = hb * BH + tl.arange(0, BH)
        hm = h < H
        R = tl.sigmoid(tl.load(LR).to(tl.float32))
        ae = tl.sigmoid(tl.load(LE).to(tl.float32))
        ar = tl.sigmoid(tl.load(LD).to(tl.float32))
        S = tl.sigmoid(tl.load(LS).to(tl.float32))
        cb = (b * C + c) * H + h
        ck = ((b * C + c) * 3) * H + h
        if PHASE == 1:
            e = tl.zeros((BH,), tl.float32)
        else:
            e = tl.load(CKPT + ck + 1 * H, hm, 0.0)
        if PHASE >= 3:
            r = tl.load(CKPT + ck + 2 * H, hm, 0.0)
        else:
            r = tl.zeros((BH,), tl.float32)
        if PHASE == 4:
            L = tl.load(CKPT + ck + 0 * H, hm, 0.0)
        else:
            L = tl.zeros((BH,), tl.float32)
        prod = tl.full((BH,), 1.0, tl.float32)
        wb = W + b * sw_b + h * sw_h
        pb = P + b * sp_b + h * sp_h
        ob = b * T * H + h
        t0 = c * CL
        t1 = tl.minimum(T, t0 + CL)
        for t in range(t0, t1):
            w = tl.load(wb + t * sw_t, hm, 0.0).to(tl.float32)
            if PHASE == 1:
                e = ae * e + (1.0 - ae) * w
            else:
                pe = _tanh(tl.abs(w - e))
                e = ae * e + (1.0 - ae) * w
                r = ar * r + (1.0 - ar) * (1.0 - pe)
                if PHASE >= 3:
                    p = tl.load(pb + t * sp_t, hm, 0.0).to(tl.float32)
                    eff = R + (1.0 - R) * S * r
                    L = eff * L + (1.0 - eff) * (p * pe * w)
                    if PHASE == 3:
                        prod = prod * eff
                    else:
                        tl.store(OUT + ob + t * H, L.to(OUT.dtype.element_ty), hm)
        if PHASE == 1:
            tl.store(EL + cb, e, hm)
        if PHASE == 2:
            tl.store(RL + cb, r, hm)
        if PHASE == 3:
            tl.store(LL + cb, L, hm)
            tl.store(LP + cb, prod, hm)

    @triton.jit
    def _long_carry_kernel(X0, LOGIT, LOC, PROD, CKPT, FINAL, T, H, C, CL, init_value,
                           SLOT: tl.constexpr, KIND: tl.constexpr, INIT: tl.constexpr,
                           BH: tl.constexpr):
        pid = tl.program_id(0)
        nh = tl.cdiv(H, BH)
        b = (pid // nh).to(tl.int64)
        h = (pid % nh) * BH + tl.arange(0, BH)
        hm = h < H
        if INIT:
            x = tl.load(X0 + b * H + h, hm, 0.0)
        else:
            x = tl.full((BH,), init_value, tl.float32)
        log_a = tl.log(tl.sigmoid(tl.load(LOGIT).to(tl.float32)))
        for c in range(0, C):
            cb = (b * C + c) * H + h
            ck = ((b * C + c) * 3 + SLOT) * H + h
            tl.store(CKPT + ck, x, hm)
            n = tl.minimum(CL, T - c * CL).to(tl.float32)
            if KIND == 0:
                decay = tl.exp(n * log_a)
            else:
                decay = tl.load(PROD + cb, hm, 0.0)
            x = decay * x + tl.load(LOC + cb, hm, 0.0)
        tl.store(FINAL + b * H + h, x, hm)

    # Pure-Triton chunk-parallel backward fallback (when nvcc/cuda_ext is absent):
    @triton.jit
    def _long_recompute_chunk_triton(W, P, LR, LE, LD, LS, CKPT, LPREV, EPREV, RPREV,
                                     T, H, C, CL, sw_b, sw_t, sw_h, sp_b, sp_t, sp_h,
                                     BH: tl.constexpr):
        pid = tl.program_id(0)
        nh = tl.cdiv(H, BH)
        c = pid % C
        hb = (pid // C) % nh
        b = (pid // (C * nh)).to(tl.int64)
        h = hb * BH + tl.arange(0, BH)
        hm = h < H
        R = tl.sigmoid(tl.load(LR).to(tl.float32))
        ae = tl.sigmoid(tl.load(LE).to(tl.float32))
        ar = tl.sigmoid(tl.load(LD).to(tl.float32))
        S = tl.sigmoid(tl.load(LS).to(tl.float32))
        ck = ((b * C + c) * 3) * H + h
        L = tl.load(CKPT + ck + 0 * H, hm, 0.0)
        e = tl.load(CKPT + ck + 1 * H, hm, 0.0)
        r = tl.load(CKPT + ck + 2 * H, hm, 0.0)
        wb = W + b * sw_b + h * sw_h
        pb = P + b * sp_b + h * sp_h
        ob = b * T * H + h
        t0 = c * CL
        t1 = tl.minimum(T, t0 + CL)
        for t in range(t0, t1):
            tl.store(LPREV + ob + t * H, L, hm)
            tl.store(EPREV + ob + t * H, e, hm)
            tl.store(RPREV + ob + t * H, r, hm)
            w = tl.load(wb + t * sw_t, hm, 0.0).to(tl.float32)
            p = tl.load(pb + t * sp_t, hm, 0.0).to(tl.float32)
            pe = _tanh(tl.abs(w - e))
            e = ae * e + (1.0 - ae) * w
            r = ar * r + (1.0 - ar) * (1.0 - pe)
            eff = R + (1.0 - R) * S * r
            L = eff * L + (1.0 - eff) * (p * pe * w)

    @triton.jit
    def _long_bwd_local_triton(W, P, LPREV, EPREV, RPREV, GOUT, LR, LE, LD, LS, M_OUT,
                               T, H, C, CL, sw_b, sw_t, sw_h, sp_b, sp_t, sp_h,
                               sg_b, sg_t, sg_h, BH: tl.constexpr):
        pid = tl.program_id(0)
        nh = tl.cdiv(H, BH)
        c = pid % C
        hb = (pid // C) % nh
        b = (pid // (C * nh)).to(tl.int64)
        h = hb * BH + tl.arange(0, BH)
        hm = h < H
        R = tl.sigmoid(tl.load(LR).to(tl.float32))
        ae = tl.sigmoid(tl.load(LE).to(tl.float32))
        ar = tl.sigmoid(tl.load(LD).to(tl.float32))
        S = tl.sigmoid(tl.load(LS).to(tl.float32))

        M00 = tl.full((BH,), 1.0, tl.float32)
        M10 = tl.zeros((BH,), tl.float32)
        M11 = tl.full((BH,), 1.0, tl.float32)
        M20 = tl.zeros((BH,), tl.float32)
        M21 = tl.zeros((BH,), tl.float32)
        M22 = tl.full((BH,), 1.0, tl.float32)
        d0 = tl.zeros((BH,), tl.float32)
        d1 = tl.zeros((BH,), tl.float32)
        d2 = tl.zeros((BH,), tl.float32)

        wb = W + b * sw_b + h * sw_h
        pb = P + b * sp_b + h * sp_h
        gob = GOUT + b * sg_b + h * sg_h
        ob = b * T * H + h
        t0 = c * CL
        len_c = tl.minimum(CL, tl.maximum(0, T - t0))
        for k in range(0, len_c):
            t = t0 + len_c - 1 - k
            w = tl.load(wb + t * sw_t, hm, 0.0).to(tl.float32)
            p = tl.load(pb + t * sp_t, hm, 0.0).to(tl.float32)
            go = tl.load(gob + t * sg_t, hm, 0.0).to(tl.float32)
            lp = tl.load(LPREV + ob + t * H, hm, 0.0)
            ep = tl.load(EPREV + ob + t * H, hm, 0.0)
            rp = tl.load(RPREV + ob + t * H, hm, 0.0)

            diff = w - ep
            pe = _tanh(tl.abs(diff))
            rt = ar * rp + (1.0 - ar) * (1.0 - pe)
            eff = R + (1.0 - R) * S * rt
            u = p * pe * w
            sgn = tl.where(diff > 0.0, 1.0, tl.where(diff < 0.0, -1.0, 0.0))
            alpha_d = (1.0 - pe * pe) * sgn
            k_lr = (1.0 - R) * S * (lp - u)
            k_pe_L = (1.0 - eff) * p * w - (1.0 - ar) * k_lr

            m00 = eff
            m10 = ar * k_lr
            m11 = ar
            m20 = -alpha_d * k_pe_L
            m21 = alpha_d * (1.0 - ar)
            m22 = ae

            b0 = m00 * go
            b1 = m10 * go
            b2 = m20 * go

            nM00 = m00 * M00
            nd0 = m00 * d0 + b0
            nM10 = m10 * M00 + m11 * M10
            nM11 = m11 * M11
            nd1 = m10 * d0 + m11 * d1 + b1
            nM20 = m20 * M00 + m21 * M10 + m22 * M20
            nM21 = m21 * M11 + m22 * M21
            nM22 = m22 * M22
            nd2 = m20 * d0 + m21 * d1 + m22 * d2 + b2

            M00 = nM00; M10 = nM10; M11 = nM11
            M20 = nM20; M21 = nM21; M22 = nM22
            d0 = nd0; d1 = nd1; d2 = nd2

        mo = M_OUT + ((b * C + c) * 9) * H + h
        tl.store(mo + 0 * H, M00, hm)
        tl.store(mo + 1 * H, M10, hm)
        tl.store(mo + 2 * H, M11, hm)
        tl.store(mo + 3 * H, M20, hm)
        tl.store(mo + 4 * H, M21, hm)
        tl.store(mo + 5 * H, M22, hm)
        tl.store(mo + 6 * H, d0, hm)
        tl.store(mo + 7 * H, d1, hm)
        tl.store(mo + 8 * H, d2, hm)

    @triton.jit
    def _long_bwd_carry_triton(M_IN, GLF, GEF, GRF, CEND, DL0, DE0, DR0, H, C,
                               INIT: tl.constexpr, FINAL: tl.constexpr, BH: tl.constexpr):
        pid = tl.program_id(0)
        nh = tl.cdiv(H, BH)
        b = (pid // nh).to(tl.int64)
        h = (pid % nh) * BH + tl.arange(0, BH)
        hm = h < H
        if FINAL:
            cL = tl.load(GLF + b * H + h, hm, 0.0)
            cr = tl.load(GRF + b * H + h, hm, 0.0)
            ce = tl.load(GEF + b * H + h, hm, 0.0)
        else:
            cL = tl.zeros((BH,), tl.float32)
            cr = tl.zeros((BH,), tl.float32)
            ce = tl.zeros((BH,), tl.float32)
        for k in range(0, C):
            c = C - 1 - k
            ce_out = CEND + ((b * C + c) * 3) * H + h
            tl.store(ce_out + 0 * H, cL, hm)
            tl.store(ce_out + 1 * H, cr, hm)
            tl.store(ce_out + 2 * H, ce, hm)
            mi = M_IN + ((b * C + c) * 9) * H + h
            M00 = tl.load(mi + 0 * H, hm, 0.0)
            M10 = tl.load(mi + 1 * H, hm, 0.0)
            M11 = tl.load(mi + 2 * H, hm, 0.0)
            M20 = tl.load(mi + 3 * H, hm, 0.0)
            M21 = tl.load(mi + 4 * H, hm, 0.0)
            M22 = tl.load(mi + 5 * H, hm, 0.0)
            d0 = tl.load(mi + 6 * H, hm, 0.0)
            d1 = tl.load(mi + 7 * H, hm, 0.0)
            d2 = tl.load(mi + 8 * H, hm, 0.0)
            ncL = M00 * cL + d0
            ncr = M10 * cL + M11 * cr + d1
            nce = M20 * cL + M21 * cr + M22 * ce + d2
            cL = ncL; cr = ncr; ce = nce
        if INIT:
            tl.store(DL0 + b * H + h, cL, hm)
            tl.store(DR0 + b * H + h, cr, hm)
            tl.store(DE0 + b * H + h, ce, hm)

    @triton.jit
    def _long_bwd_apply_triton(W, P, LPREV, EPREV, RPREV, CEND, GOUT, LR, LE, LD, LS,
                               DW, DP, DPAR, T, H, C, CL,
                               sw_b, sw_t, sw_h, sp_b, sp_t, sp_h, sg_b, sg_t, sg_h,
                               BH: tl.constexpr):
        pid = tl.program_id(0)
        nh = tl.cdiv(H, BH)
        c = pid % C
        hb = (pid // C) % nh
        b = (pid // (C * nh)).to(tl.int64)
        h = hb * BH + tl.arange(0, BH)
        hm = h < H
        R = tl.sigmoid(tl.load(LR).to(tl.float32))
        ae = tl.sigmoid(tl.load(LE).to(tl.float32))
        ar = tl.sigmoid(tl.load(LD).to(tl.float32))
        S = tl.sigmoid(tl.load(LS).to(tl.float32))

        ce_in = CEND + ((b * C + c) * 3) * H + h
        cL = tl.load(ce_in + 0 * H, hm, 0.0)
        cr = tl.load(ce_in + 1 * H, hm, 0.0)
        ce = tl.load(ce_in + 2 * H, hm, 0.0)
        gR = tl.zeros((BH,), tl.float32)
        gS = tl.zeros((BH,), tl.float32)
        gar = tl.zeros((BH,), tl.float32)
        gae = tl.zeros((BH,), tl.float32)

        wb = W + b * sw_b + h * sw_h
        pb = P + b * sp_b + h * sp_h
        gob = GOUT + b * sg_b + h * sg_h
        ob = b * T * H + h
        t0 = c * CL
        len_c = tl.minimum(CL, tl.maximum(0, T - t0))
        for k in range(0, len_c):
            t = t0 + len_c - 1 - k
            w = tl.load(wb + t * sw_t, hm, 0.0).to(tl.float32)
            p = tl.load(pb + t * sp_t, hm, 0.0).to(tl.float32)
            go = tl.load(gob + t * sg_t, hm, 0.0).to(tl.float32)
            lp = tl.load(LPREV + ob + t * H, hm, 0.0)
            ep = tl.load(EPREV + ob + t * H, hm, 0.0)
            rp = tl.load(RPREV + ob + t * H, hm, 0.0)

            d = w - ep
            pe = _tanh(tl.abs(d))
            rt = ar * rp + (1.0 - ar) * (1.0 - pe)
            eff = R + (1.0 - R) * S * rt
            u = p * pe * w
            lam = go + cL
            g_eff = lam * (lp - u)
            g_u = lam * (1.0 - eff)
            cL = lam * eff
            gR += g_eff * (1.0 - S * rt)
            gS += g_eff * (1.0 - R) * rt
            lr_v = cr + g_eff * (1.0 - R) * S
            gar += lr_v * (rp - (1.0 - pe))
            cr = lr_v * ar
            g_pe = g_u * p * w - lr_v * (1.0 - ar)
            tl.store(DP + ob + t * H, g_u * pe * w, hm)
            sgn = tl.where(d > 0.0, 1.0, tl.where(d < 0.0, -1.0, 0.0))
            g_d = g_pe * (1.0 - pe * pe) * sgn
            gae += ce * (ep - w)
            tl.store(DW + ob + t * H, g_u * p * pe + ce * (1.0 - ae) + g_d, hm)
            ce = ce * ae - g_d

        base = DPAR + pid * 4
        tl.store(base + 0, tl.sum(tl.where(hm, gR, 0.0), 0) * R * (1.0 - R))
        tl.store(base + 1, tl.sum(tl.where(hm, gae, 0.0), 0) * ae * (1.0 - ae))
        tl.store(base + 2, tl.sum(tl.where(hm, gar, 0.0), 0) * ar * (1.0 - ar))
        tl.store(base + 3, tl.sum(tl.where(hm, gS, 0.0), 0) * S * (1.0 - S))


def _grid(B: int, H: int) -> tuple[int]:
    return (B * triton.cdiv(H, _BH),)


@torch.library.custom_op("dabsn::long_memory_fused", mutates_args=())
def _long_op(w: Tensor, p: Tensor, l0: Optional[Tensor], e0: Optional[Tensor],
             r0: Optional[Tensor],
             lr: Tensor, le: Tensor, ld: Tensor, ls: Tensor, out_dtype: torch.dtype, save: bool
             ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    B, T, H = w.shape
    CL = _CHUNK
    C = max(1, (T + CL - 1) // CL)
    f = dict(device=w.device, dtype=torch.float32)
    out = torch.empty((B, T, H), device=w.device, dtype=out_dtype)
    ckpt = torch.empty((B, C, 3, H) if save else (0,), **f)
    empty = w.new_empty((0,), dtype=torch.float32)
    lf, ef, rf = (torch.empty((B, H), **f) for _ in range(3))
    init = l0 is not None
    if B == 0 or T == 0 or H == 0:
        if B > 0 and H > 0:
            if init:
                lf.copy_(l0); ef.copy_(e0); rf.copy_(r0)
            else:
                lf.zero_(); ef.zero_(); rf.fill_(1.0)
        return out, lf, ef, rf, ckpt, empty
    if T >= 2 * CL:
        _chunked_forward(w, p, l0, e0, r0, lr, le, ld, ls, out, ckpt, lf, ef, rf, save)
        return out, lf, ef, rf, ckpt, empty
    _long_fwd_kernel[_grid(B, H)](w, p, l0 if init else w, e0 if init else w, r0 if init else w,
                                  lr, le, ld, ls, out, ckpt if save else out, lf, ef, rf,
                                  T, H, C, CL, *w.stride(), *p.stride(),
                                  SAVE=save, INIT=init, BH=_BH, num_warps=1, num_stages=3)
    return out, lf, ef, rf, ckpt, empty


@on_tensor_device
def _chunked_forward(w, p, l0, e0, r0, lr, le, ld, ls, out, ckpt, lf, ef, rf, save):
    """Long sequences: chunks run in parallel, exact affine carries written directly into ckpt."""
    B, T, H = w.shape
    CL = _CHUNK
    C = triton.cdiv(T, CL)
    f = dict(device=w.device, dtype=torch.float32)
    ck_buf = ckpt if save else torch.empty((B, C, 3, H), **f)
    el, rl, ll, lp = (torch.empty((B, C, H), **f) for _ in range(4))
    init = l0 is not None
    grid = (B * triton.cdiv(H, _BH) * C,)
    carry_grid = _grid(B, H)
    strides = (*w.stride(), *p.stride())

    def phase(k):
        _long_chunk_kernel[grid](w, p, lr, le, ld, ls, ck_buf, el, rl, ll, lp, out,
                                 T, H, C, CL, *strides, PHASE=k, BH=_BH, num_warps=1,
                                 num_stages=3)

    def carry(x0, logit, loc, prod, slot, final, init_value, kind):
        _long_carry_kernel[carry_grid](x0 if init else loc, logit, loc, prod, ck_buf, final,
                                       T, H, C, CL, init_value, SLOT=slot, KIND=kind, INIT=init,
                                       BH=_BH, num_warps=1)

    phase(1)
    carry(e0, le, el, el, 1, ef, 0.0, 0)
    phase(2)
    carry(r0, ld, rl, rl, 2, rf, 1.0, 0)
    phase(3)
    carry(l0, lr, ll, lp, 0, lf, 0.0, 1)
    phase(4)


@_long_op.register_fake
def _long_fake(w, p, l0, e0, r0, lr, le, ld, ls, out_dtype, save):
    B, T, H = w.shape
    C = max(1, (T + _CHUNK - 1) // _CHUNK)
    f = torch.float32
    ck_shape = (B, C, 3, H) if save else (0,)
    return (w.new_empty((B, T, H), dtype=out_dtype), w.new_empty((B, H), dtype=f),
            w.new_empty((B, H), dtype=f), w.new_empty((B, H), dtype=f),
            w.new_empty(ck_shape, dtype=f), w.new_empty((0,), dtype=f))


@torch.library.custom_op("dabsn::long_memory_fused_backward", mutates_args=())
def _long_backward_op(w: Tensor, p: Tensor, l0: Optional[Tensor], e0: Optional[Tensor],
                      r0: Optional[Tensor], lr: Tensor, le: Tensor, ld: Tensor, ls: Tensor,
                      out: Tensor, ckpt: Tensor, _unused_rseq: Tensor, gout: Tensor,
                      glf: Optional[Tensor], gef: Optional[Tensor], grf: Optional[Tensor]
                      ) -> List[Tensor]:
    B, T, H = w.shape
    init = l0 is not None
    final = glf is not None

    if not torch.compiler.is_compiling():
        from .cuda_ext import load_cuda_ext

        ext = load_cuda_ext(w.device)
        if ext is not None:
            return list(ext.dabsn_long_bwd_cuda(
                w, p, ckpt, gout, lr, le, ld, ls, glf, gef, grf, init
            ))

    f = dict(device=w.device, dtype=torch.float32)
    dw = torch.empty((B, T, H), device=w.device, dtype=w.dtype)
    dp = torch.empty((B, T, H), device=w.device, dtype=p.dtype)
    dl0, de0, dr0 = (torch.empty((B, H) if init else (0,), **f) for _ in range(3))
    if B == 0 or T == 0 or H == 0:
        if B > 0 and H > 0 and init:
            if final:
                dl0.copy_(glf); de0.copy_(gef); dr0.copy_(grf)
            else:
                dl0.zero_(); de0.zero_(); dr0.zero_()
        return [dw, dp, dl0, de0, dr0, torch.zeros((4,), **f)]

    CL = _CHUNK
    C = ckpt.shape[1]
    nh = triton.cdiv(H, _BH)
    chunk_grid = (B * nh * C,)
    carry_grid = (B * nh,)
    lprev = torch.empty((B, T, H), **f)
    eprev = torch.empty((B, T, H), **f)
    rprev = torch.empty((B, T, H), **f)
    m_buf = torch.empty((B, C, 9, H), **f)
    cend = torch.empty((B, C, 3, H), **f)
    dpar = torch.empty((chunk_grid[0], 4), **f)

    _long_recompute_chunk_triton[chunk_grid](
        w, p, lr, le, ld, ls, ckpt, lprev, eprev, rprev, T, H, C, CL,
        *w.stride(), *p.stride(), BH=_BH, num_warps=1, num_stages=3
    )
    _long_bwd_local_triton[chunk_grid](
        w, p, lprev, eprev, rprev, gout, lr, le, ld, ls, m_buf, T, H, C, CL,
        *w.stride(), *p.stride(), *gout.stride(), BH=_BH, num_warps=1, num_stages=3
    )
    _long_bwd_carry_triton[carry_grid](
        m_buf, glf if final else w, gef if final else w, grf if final else w,
        cend, dl0 if init else dw, de0 if init else dw, dr0 if init else dw,
        H, C, INIT=init, FINAL=final, BH=_BH, num_warps=1
    )
    _long_bwd_apply_triton[chunk_grid](
        w, p, lprev, eprev, rprev, cend, gout, lr, le, ld, ls, dw, dp, dpar,
        T, H, C, CL, *w.stride(), *p.stride(), *gout.stride(),
        BH=_BH, num_warps=1, num_stages=3
    )
    return [dw, dp, dl0, de0, dr0, dpar.reshape(B * nh, C, 4).sum(dim=(0, 1))]


@_long_backward_op.register_fake
def _long_backward_fake(w, p, l0, e0, r0, lr, le, ld, ls, out, ckpt, _unused_rseq, gout, glf, gef, grf):
    f = torch.float32
    B, T, H = w.shape
    st = (B, H) if l0 is not None else (0,)
    return [w.new_empty((B, T, H), dtype=w.dtype), w.new_empty((B, T, H), dtype=p.dtype),
            w.new_empty(st, dtype=f), w.new_empty(st, dtype=f), w.new_empty(st, dtype=f),
            w.new_empty((4,), dtype=f)]


def _long_setup(ctx, inputs, output) -> None:
    ctx.set_materialize_grads(False)
    w, p, l0, e0, r0, lr, le, ld, ls = inputs[:9]
    ctx.init = l0 is not None
    states = (l0, e0, r0) if ctx.init else ()
    ctx.save_for_backward(w, p, lr, le, ld, ls, output[4], output[5], *states)


@on_tensor_device
def _long_backward(ctx, gout, glf, gef, grf, _gckpt, _gempty):
    w, p, lr, le, ld, ls, ckpt, empty, *states = ctx.saved_tensors
    l0, e0, r0 = states if ctx.init else (None, None, None)
    B, T, H = w.shape
    if gout is None:
        gout = torch.zeros((B, T, H), device=w.device, dtype=w.dtype)
    elif gout.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        gout = gout.to(torch.float32)
    final = any(g is not None for g in (glf, gef, grf))

    def state_grad(g):
        return torch.zeros((B, H), device=w.device, dtype=torch.float32) if g is None else (
            g.to(torch.float32).contiguous())

    dw, dp, dl0, de0, dr0, dpar = _long_backward_op(
        w, p, l0, e0, r0, lr, le, ld, ls, empty, ckpt, empty, gout,
        state_grad(glf) if final else None, state_grad(gef) if final else None,
        state_grad(grf) if final else None)
    dstates = (dl0.to(l0.dtype), de0.to(e0.dtype), dr0.to(r0.dtype)) if ctx.init else (
        None, None, None)
    return (dw.to(w.dtype), dp.to(p.dtype), *dstates, dpar[0:1].to(lr.dtype).reshape(lr.shape),
            dpar[1:2].to(le.dtype).reshape(le.shape), dpar[2:3].to(ld.dtype).reshape(ld.shape),
            dpar[3:4].to(ls.dtype).reshape(ls.shape), None, None)


torch.library.register_autograd(_long_op, _long_backward, setup_context=_long_setup)


def fused_long_memory_supported(write: Tensor) -> bool:
    return (
        _HAS_TRITON
        and write.is_cuda
        and write.dim() == 3
        and write.dtype in (torch.float32, torch.float16, torch.bfloat16)
    )


@on_tensor_device
def fused_long_memory(read, write: Tensor, plasticity: Tensor, initial_state, return_final_state):
    """Drop-in for the CUDA branch of ``fused_long_scan_from_state``."""
    B, _T, H = write.shape
    out_dtype = torch.result_type(write, read.logit_retain)
    result_dtype = out_dtype
    logits = (read.logit_retain, read.logit_expect_retain, read.logit_retention_decay,
              read.logit_retention_strength)
    if torch.bfloat16 in (write.dtype, plasticity.dtype, out_dtype, *(t.dtype for t in logits)):
        from ._arch import bf16_kernels_supported

        if not bf16_kernels_supported(write.device):
            write, plasticity, out_dtype = write.float(), plasticity.float(), torch.float32
            logits = tuple(t.float() for t in logits)
    if initial_state is None:
        l0 = e0 = r0 = None
    else:
        f = dict(device=write.device, dtype=torch.float32)
        l0, e0, r0 = (s.to(**f).contiguous() for s in initial_state)
        if any(s.shape != (B, H) for s in (l0, e0, r0)):
            raise ValueError(f"initial long-scan state must have shape {(B, H)}")
    plasticity = plasticity.expand_as(write)
    save = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (write, plasticity, l0, e0, r0, *logits))
    out, lf, ef, rf, _, _ = _long_op(write, plasticity, l0, e0, r0, *logits, out_dtype, save)
    out = out.to(result_dtype)
    read._last_long_backend = "cuda_triton_fused"
    if return_final_state:
        return out, (lf, ef, rf)
    return out


__all__ = ["fused_long_memory", "fused_long_memory_supported"]
