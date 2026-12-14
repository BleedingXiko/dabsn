"""Device-scheduled Triton grouped GEMM + fused ReLU^2 MLP for MoE (CUDA).

Device offsets avoid padding and host synchronization in the steady state.
Forward fuses ``relu(X @ W1)^2`` and saves only ``relu(X @ W1)``;
backward fuses ``2 * act * (dOut @ W2^T)`` and recomputes ``hidden = act * act``
in registers for ``dW2``, eliminating two full ``[N, inner]`` HBM tensors.
"""

import os

import torch
import torch.nn.functional as F
from torch import Tensor

from ._arch import bf16_kernels_supported, on_tensor_device

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only installs
    triton = None
    tl = None
    _HAS_TRITON = False


def triton_grouped_mm_supported(inputs: Tensor, compute_dtype: torch.dtype) -> bool:
    if not (_HAS_TRITON and inputs.is_cuda):
        return False
    if os.environ.get("DABSN_MOE_TRITON", "1") != "1":
        return False
    if compute_dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return False
    if compute_dtype == torch.bfloat16:
        from ._arch import bf16_kernels_supported

        if not bf16_kernels_supported(inputs.device):
            return False
    return True


def _input_precision(dtype: torch.dtype) -> str:
    if dtype != torch.float32:
        return "ieee"
    return "ieee" if torch.get_float32_matmul_precision() == "highest" else "tf32"


if _HAS_TRITON:

    @triton.jit
    def _grouped_gemm_fwd_kernel(
        X, W, OUT, ACT,
        TILE_E, TILE_LO, TILE_HI,
        K, N,
        s_xm, s_xk, s_we, s_wk, s_wn, s_om, s_on,
        RELU2: tl.constexpr, SAVE_ACT: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        IP: tl.constexpr,
    ):
        pid = tl.program_id(0)
        nn = tl.cdiv(N, BN)
        tile = pid // nn
        pn = pid % nn
        lo = tl.load(TILE_LO + tile)
        hi = tl.load(TILE_HI + tile)
        if lo >= hi:
            return
        e = tl.load(TILE_E + tile).to(tl.int64)
        rm = lo + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        mm = rm < hi
        nm = rn < N
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        x_base = X + rm[:, None].to(tl.int64) * s_xm
        w_base = W + e * s_we + rn[None, :].to(tl.int64) * s_wn
        for k0 in range(0, K, BK):
            ks = k0 + rk
            km = ks < K
            a = tl.load(x_base + ks[None, :] * s_xk, mask=mm[:, None] & km[None, :], other=0.0)
            b = tl.load(w_base + ks[:, None] * s_wk, mask=km[:, None] & nm[None, :], other=0.0)
            acc = tl.dot(a, b, acc, input_precision=IP)
        om = mm[:, None] & nm[None, :]
        out_off = rm[:, None].to(tl.int64) * s_om + rn[None, :] * s_on
        if RELU2:
            rounded = acc.to(OUT.dtype.element_ty).to(tl.float32)
            act = tl.maximum(rounded, 0.0)
            if SAVE_ACT:
                tl.store(ACT + out_off, act.to(ACT.dtype.element_ty), mask=om)
            acc = act * act
        tl.store(OUT + out_off, acc.to(OUT.dtype.element_ty), mask=om)

    @triton.jit
    def _grouped_gemm_bwd_dx_kernel(
        DY, W, ACT, DX,
        TILE_E, TILE_LO, TILE_HI,
        K, N,
        s_ym, s_yk, s_we, s_wn, s_wk, s_xm, s_xn,
        RELU2_BWD: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        IP: tl.constexpr,
    ):
        """DX[lo:hi, :] = DY[lo:hi, :] @ W[e]^T, optionally fused with ``2 * ACT * (...)``."""
        pid = tl.program_id(0)
        nn = tl.cdiv(N, BN)
        tile = pid // nn
        pn = pid % nn
        lo = tl.load(TILE_LO + tile)
        hi = tl.load(TILE_HI + tile)
        if lo >= hi:
            return
        e = tl.load(TILE_E + tile).to(tl.int64)
        rm = lo + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        mm = rm < hi
        nm = rn < N
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        y_base = DY + rm[:, None].to(tl.int64) * s_ym
        w_base = W + e * s_we + rn[None, :].to(tl.int64) * s_wn
        for k0 in range(0, K, BK):
            ks = k0 + rk
            km = ks < K
            a = tl.load(y_base + ks[None, :] * s_yk, mask=mm[:, None] & km[None, :], other=0.0)
            b = tl.load(w_base + ks[:, None] * s_wk, mask=km[:, None] & nm[None, :], other=0.0)
            acc = tl.dot(a, b, acc, input_precision=IP)
        om = mm[:, None] & nm[None, :]
        out_off = rm[:, None].to(tl.int64) * s_xm + rn[None, :] * s_xn
        if RELU2_BWD:
            act = tl.load(ACT + out_off, mask=om, other=0.0).to(tl.float32)
            rounded = acc.to(DX.dtype.element_ty).to(tl.float32)
            twice = (2.0 * act).to(DX.dtype.element_ty).to(tl.float32)
            acc = tl.where(act > 0.0, twice * rounded, 0.0)
        tl.store(DX + out_off, acc.to(DX.dtype.element_ty), mask=om)

    @triton.jit
    def _grouped_gemm_bwd_dw_kernel(
        A, B, DW, OFF,
        E, K, N,
        s_am, s_ak, s_bm, s_bn, s_de, s_dk, s_dn,
        SQUARE_A: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        IP: tl.constexpr,
    ):
        """DW[e] = A[lo:hi]^T @ B[lo:hi] where A is [M, K] (optionally squared) and B is [M, N]."""
        pid = tl.program_id(0)
        nk = tl.cdiv(K, BM)
        nn = tl.cdiv(N, BN)
        e = (pid // (nk * nn)).to(tl.int64)
        rem = pid % (nk * nn)
        pk = rem // nn
        pn = rem % nn
        rk = pk * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        km = rk < K
        nm = rn < N
        lo = tl.load(OFF + e)
        hi = tl.load(OFF + e + 1)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for m0 in range(lo, hi, BK):
            rm = m0 + tl.arange(0, BK)
            mm = rm < hi
            a = tl.load(A + rm[:, None].to(tl.int64) * s_am + rk[None, :] * s_ak,
                        mask=mm[:, None] & km[None, :], other=0.0)
            if SQUARE_A:
                af = a.to(tl.float32)
                a = (af * af).to(B.dtype.element_ty)
            b = tl.load(B + rm[:, None].to(tl.int64) * s_bm + rn[None, :] * s_bn,
                        mask=mm[:, None] & nm[None, :], other=0.0)
            acc = tl.dot(tl.trans(a), b, acc, input_precision=IP)
        om = km[:, None] & nm[None, :]
        tl.store(DW + e * s_de + rk[:, None].to(tl.int64) * s_dk + rn[None, :] * s_dn,
                 acc.to(DW.dtype.element_ty), mask=om)


def _tile_schedule(offsets: Tensor, total_rows: int, experts: int, bm: int):
    """Static-shape device tile schedule: zero host syncs, CUDA-graph safe."""
    off = offsets.to(torch.int64)
    counts = off[1:] - off[:-1]
    tiles = (counts + (bm - 1)) // bm
    last = torch.cumsum(tiles, 0)
    n_tiles = triton.cdiv(total_rows, bm) + experts
    tile = torch.arange(n_tiles, device=offsets.device, dtype=torch.int64)
    owner = torch.searchsorted(last, tile, right=True)
    valid = owner < experts
    owner = owner.clamp(max=experts - 1)
    lo = off[owner] + (tile - (last[owner] - tiles[owner])) * bm
    hi = torch.minimum(lo + bm, off[owner + 1])
    lo = torch.where(valid, lo, 0)
    hi = torch.where(valid, hi, 0)
    return owner.contiguous(), lo.contiguous(), hi.contiguous()


def _tile_cfg(dtype: torch.dtype):
    if dtype == torch.float32:
        return 64, 64, 32, 4, 2
    return 64, 64, 64, 4, 3


@torch.library.custom_op("dabsn::grouped_relu2_forward", mutates_args=(), device_types="cuda")
@on_tensor_device
def _grouped_relu2_forward(x: Tensor, w1: Tensor, w2: Tensor, offsets: Tensor,
                           save_activation: bool) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    n_rows, hidden = x.shape
    experts, _, inner = w1.shape
    compute_dtype = x.dtype
    default = _tile_cfg(compute_dtype)
    bm = default[0]
    ip = _input_precision(compute_dtype)
    tile_e, tile_lo, tile_hi = _tile_schedule(offsets, n_rows, experts, bm)
    n_tiles = tile_e.numel()
    hidden_buf = torch.empty((n_rows, inner), device=x.device, dtype=compute_dtype)
    act = x.new_empty((n_rows, inner) if save_activation else (0,))
    out = torch.empty((n_rows, hidden), device=x.device, dtype=compute_dtype)

    def launch(tile):
        _, bn, bk, warps, stages = tile
        for lhs, rhs, target, activate in ((x, w1, hidden_buf, True), (hidden_buf, w2, out, False)):
            width = target.shape[1]
            _grouped_gemm_fwd_kernel[(n_tiles * triton.cdiv(width, bn),)](
                lhs, rhs, target, act, tile_e, tile_lo, tile_hi, lhs.shape[1], width,
                *lhs.stride(), *rhs.stride(), *target.stride(),
                RELU2=activate, SAVE_ACT=activate and save_activation,
                BM=bm, BN=bn, BK=bk, IP=ip, num_warps=warps, num_stages=stages,
            )

    from . import autotune

    candidates = {"base": default, "wide": (bm, 128, default[2], 8, 2)}
    choice = autotune.choose(
        ("grouped_relu2_v1", hidden, inner, experts, autotune.bucket(n_rows), ip,
         str(compute_dtype), save_activation),
        x.device, {name: (lambda tile=tile: launch(tile)) for name, tile in candidates.items()},
    )
    launch(candidates.get(choice, default))
    return out, act, tile_e, tile_lo, tile_hi


@_grouped_relu2_forward.register_fake
def _grouped_relu2_fake(x, w1, w2, offsets, save_activation):
    rows, hidden = x.shape
    experts, _, inner = w1.shape
    bm, *_ = _tile_cfg(x.dtype)
    tiles = (rows + bm - 1) // bm + experts
    return (
        x.new_empty((rows, hidden)),
        x.new_empty((rows, inner) if save_activation else (0,)),
        *(offsets.new_empty((tiles,), dtype=torch.int64) for _ in range(3)),
    )


@torch.library.custom_op("dabsn::grouped_relu2_backward", mutates_args=(), device_types="cuda")
@on_tensor_device
def _grouped_relu2_backward(x_c: Tensor, w1_c: Tensor, w2_c: Tensor, off: Tensor, act: Tensor,
                            tile_e: Tensor, tile_lo: Tensor, tile_hi: Tensor, grad_out: Tensor,
                            need_x: bool, need_w1: bool, need_w2: bool
                            ) -> tuple[Tensor, Tensor, Tensor]:
    from . import autotune

    default = _tile_cfg(x_c.dtype)
    bm, bn, bk, _, _ = default
    candidates = {"base": default, "compact": (bm, bn // 2, bk, 4, 2)}
    args = (x_c, w1_c, w2_c, off, act, tile_e, tile_lo, tile_hi, grad_out,
            need_x, need_w1, need_w2)
    key = ("grouped_relu2_backward_v1", w1_c.shape, autotune.bucket(x_c.shape[0]),
           str(x_c.dtype), _input_precision(x_c.dtype), need_x, need_w1, need_w2)
    choice = autotune.choose(
        key, x_c.device,
        {name: (lambda tile=tile: _grouped_relu2_reverse(*args, tile))
         for name, tile in candidates.items()},
    )
    return _grouped_relu2_reverse(*args, candidates.get(choice, default))


def _grouped_relu2_reverse(x_c, w1_c, w2_c, off, act, tile_e, tile_lo, tile_hi, grad_out,
                           need_x, need_w1, need_w2, tile):
    compute_dtype = x_c.dtype
    n_rows, hidden = x_c.shape
    experts, _, inner = w1_c.shape
    dy = grad_out.contiguous()
    bm, bn, bk, warps, stages = tile
    ip = _input_precision(compute_dtype)
    n_tiles = tile_e.numel()

    # d_first = 2 * act * (dy @ w2^T)
    if need_x or need_w1:
        d_first = torch.empty((n_rows, inner), device=dy.device, dtype=compute_dtype)
        _grouped_gemm_bwd_dx_kernel[(n_tiles * triton.cdiv(inner, bn),)](
            dy, w2_c, act, d_first,
            tile_e, tile_lo, tile_hi,
            hidden, inner,
            dy.stride(0), dy.stride(1),
            w2_c.stride(0), w2_c.stride(1), w2_c.stride(2),
            d_first.stride(0), d_first.stride(1),
            RELU2_BWD=True,
            BM=bm, BN=bn, BK=bk, IP=ip,
            num_warps=warps, num_stages=stages,
        )

    # d_x = d_first @ w1^T
    dx = x_c.new_empty((0,))
    if need_x:
        dx_c = torch.empty((n_rows, hidden), device=dy.device, dtype=compute_dtype)
        _grouped_gemm_bwd_dx_kernel[(n_tiles * triton.cdiv(hidden, bn),)](
            d_first, w1_c, d_first, dx_c,
            tile_e, tile_lo, tile_hi,
            inner, hidden,
            d_first.stride(0), d_first.stride(1),
            w1_c.stride(0), w1_c.stride(1), w1_c.stride(2),
            dx_c.stride(0), dx_c.stride(1),
            RELU2_BWD=False,
            BM=bm, BN=bn, BK=bk, IP=ip,
            num_warps=warps, num_stages=stages,
        )
        dx = dx_c

    # d_w2 = (act * act)^T @ dy  (recomputes hidden = act * act in registers)
    dw2 = w2_c.new_empty((0,))
    if need_w2:
        dw2_c = torch.empty((experts, inner, hidden), device=dy.device, dtype=compute_dtype)
        _grouped_gemm_bwd_dw_kernel[(experts * triton.cdiv(inner, bm) * triton.cdiv(hidden, bn),)](
            act, dy, dw2_c, off,
            experts, inner, hidden,
            act.stride(0), act.stride(1),
            dy.stride(0), dy.stride(1),
            dw2_c.stride(0), dw2_c.stride(1), dw2_c.stride(2),
            SQUARE_A=True,
            BM=bm, BN=bn, BK=bk, IP=ip,
            num_warps=warps, num_stages=stages,
        )
        dw2 = dw2_c

    # d_w1 = x^T @ d_first
    dw1 = w1_c.new_empty((0,))
    if need_w1:
        dw1_c = torch.empty((experts, hidden, inner), device=dy.device, dtype=compute_dtype)
        _grouped_gemm_bwd_dw_kernel[(experts * triton.cdiv(hidden, bm) * triton.cdiv(inner, bn),)](
            x_c, d_first, dw1_c, off,
            experts, hidden, inner,
            x_c.stride(0), x_c.stride(1),
            d_first.stride(0), d_first.stride(1),
            dw1_c.stride(0), dw1_c.stride(1), dw1_c.stride(2),
            SQUARE_A=False,
            BM=bm, BN=bn, BK=bk, IP=ip,
            num_warps=warps, num_stages=stages,
        )
        dw1 = dw1_c
    return dx, dw1, dw2


@_grouped_relu2_backward.register_fake
def _grouped_relu2_backward_fake(x_c, w1_c, w2_c, off, act, tile_e, tile_lo, tile_hi, grad_out,
                                 need_x, need_w1, need_w2):
    return tuple(
        tensor.new_empty(tensor.shape if needed else (0,))
        for tensor, needed in zip((x_c, w1_c, w2_c), (need_x, need_w1, need_w2))
    )


def _grouped_relu2_setup(ctx, inputs, output):
    x, w1, w2, offsets, save_activation = inputs
    _, *saved = output
    ctx.mark_non_differentiable(*saved)
    ctx.set_materialize_grads(False)
    if save_activation:
        ctx.save_for_backward(x, w1, w2, offsets, *saved)


def _grouped_relu2_grad(ctx, grad_out, *_):
    if grad_out is None:
        return None, None, None, None, None
    needed = ctx.needs_input_grad[:3]
    grads = _grouped_relu2_backward(*ctx.saved_tensors, grad_out, *needed)
    return (*(grad if need else None for grad, need in zip(grads, needed)), None, None)


_grouped_relu2_forward.register_autograd(_grouped_relu2_grad, setup_context=_grouped_relu2_setup)


def triton_grouped_relu2_mlp(
    inputs: Tensor,
    w1: Tensor,
    w2: Tensor,
    offsets: Tensor,
    compute_dtype: torch.dtype,
) -> Tensor:
    if inputs.shape[0] == 0:
        return inputs.clone()
    x, lhs, rhs = (tensor.to(compute_dtype).contiguous() for tensor in (inputs, w1, w2))
    save = torch.is_grad_enabled() and (x.requires_grad or lhs.requires_grad or rhs.requires_grad)
    out, *_ = _grouped_relu2_forward(x, lhs, rhs, offsets.to(torch.int64).contiguous(), save)
    return out.to(inputs.dtype)


if _HAS_TRITON:

    @triton.jit
    def _relu2_fwd_kernel(X, Y, N, BLOCK: tl.constexpr):
        idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N
        x = tl.load(X + idx, mask=m, other=0.0).to(tl.float32)
        a = tl.maximum(x, 0.0, propagate_nan=tl.PropagateNan.ALL)
        tl.store(Y + idx, (a * a).to(Y.dtype.element_ty), mask=m)

    @triton.jit
    def _relu2_bwd_kernel(X, DY, DX, N, BLOCK: tl.constexpr):
        idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N
        x = tl.load(X + idx, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(DY + idx, mask=m, other=0.0).to(tl.float32)
        double_x = (2.0 * x).to(X.dtype.element_ty).to(tl.float32)
        dx = tl.where(x <= 0.0, 0.0, double_x * dy)
        tl.store(DX + idx, dx, mask=m)


class _FusedReLU2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor) -> Tensor:
        xc = x.contiguous()
        y = torch.empty_like(xc)
        n = xc.numel()
        if n > 0:
            block = 1024
            _relu2_fwd_kernel[(triton.cdiv(n, block),)](xc, y, n, BLOCK=block, num_warps=4)
        ctx.save_for_backward(xc)
        return y

    @staticmethod
    def backward(ctx, dy: Tensor):
        (xc,) = ctx.saved_tensors
        dyc = dy.contiguous()
        dx = torch.empty_like(xc)
        n = xc.numel()
        if n > 0:
            block = 1024
            _relu2_bwd_kernel[(triton.cdiv(n, block),)](xc, dyc, dx, n, BLOCK=block, num_warps=4)
        return dx


def fused_relu2(x: Tensor) -> Tensor:
    """Single-pass Triton ``relu(x)^2`` on CUDA (50% less activation VRAM, 1 fewer pass)."""
    if (
        _HAS_TRITON
        and x.is_cuda
        and not torch.compiler.is_compiling()
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and (x.dtype != torch.bfloat16 or bf16_kernels_supported(x.device))
    ):
        with torch.cuda.device(x.device):
            return _FusedReLU2.apply(x)
    return F.relu(x).square()


__all__ = ["fused_relu2", "triton_grouped_mm_supported", "triton_grouped_relu2_mlp"]
