"""CUDA RMS normalization for the framework's ReLU-squared MLPs."""

import os

import torch
from torch import Tensor

from ._arch import bf16_kernels_supported, on_tensor_device

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _rms_forward(X, W, Y, INV, H, EPS, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK)
        x = tl.load(X + row * H + col, col < H, 0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 0) / H + EPS)
        normalized = (x * inv).to(X.dtype.element_ty).to(tl.float32)
        w = tl.load(W + col, col < H, 0)
        tl.store(Y + row * H + col, normalized * w, col < H)
        tl.store(INV + row, inv)

    @triton.jit
    def _rms_dx(X, W, INV, DY, DX, H, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK)
        off = row * H + col
        x = tl.load(X + off, col < H, 0).to(tl.float32)
        w = tl.load(W + col, col < H, 0)
        dy = tl.load(DY + off, col < H, 0)
        inv = tl.load(INV + row)
        du = (dy * w).to(X.dtype.element_ty).to(tl.float32)
        norm_term = tl.sum(du * x, 0) / H
        dx = du * inv - x * (norm_term * inv * inv * inv)
        tl.store(DX + off, dx, col < H)

    @triton.jit
    def _rms_dw(X, INV, DY, PART, R, H, BR: tl.constexpr, BH: tl.constexpr):
        tile = tl.program_id(0).to(tl.int64)
        row = tile * BR + tl.arange(0, BR)
        col = tl.program_id(1) * BH + tl.arange(0, BH)
        off = row[:, None] * H + col[None, :]
        valid = (row[:, None] < R) & (col[None, :] < H)
        x = tl.load(X + off, valid, 0).to(tl.float32)
        inv = tl.load(INV + row, row < R, 0)
        normalized = (x * inv[:, None]).to(X.dtype.element_ty).to(tl.float32)
        dy = tl.load(DY + off, valid, 0)
        tl.store(PART + tile * H + col, tl.sum(normalized * dy, 0), col < H)


@torch.library.custom_op("dabsn::mlp_rms_norm", mutates_args=(), device_types="cuda")
@on_tensor_device
def _rms_norm(x: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    hidden = x.shape[-1]
    rows = x.numel() // hidden
    out = torch.empty_like(x, dtype=weight.dtype)
    inverse = weight.new_empty((rows,))
    _rms_forward[(rows,)](x, weight, out, inverse, hidden, eps,
                           BLOCK=triton.next_power_of_2(max(32, hidden)), enable_fp_fusion=False)
    return out, inverse


@_rms_norm.register_fake
def _rms_norm_fake(x, weight, eps):
    return x.new_empty(x.shape, dtype=weight.dtype), weight.new_empty((x.numel() // x.shape[-1],))


@torch.library.custom_op("dabsn::mlp_rms_norm_backward", mutates_args=(), device_types="cuda")
@on_tensor_device
def _rms_norm_backward(x: Tensor, weight: Tensor, inverse: Tensor, grad_out: Tensor,
                       need_x: bool, need_weight: bool) -> tuple[Tensor, Tensor]:
    hidden, rows = x.shape[-1], inverse.numel()
    grad_out = grad_out.contiguous()
    dx = x.new_empty(x.shape if need_x else (0,))
    dw = weight.new_empty((0,))
    if need_x:
        _rms_dx[(rows,)](x, weight, inverse, grad_out, dx, hidden,
                         BLOCK=triton.next_power_of_2(max(32, hidden)), enable_fp_fusion=False)
    if need_weight:
        br, bh = 32, 128
        partial = weight.new_empty((triton.cdiv(rows, br), hidden))
        _rms_dw[(partial.shape[0], triton.cdiv(hidden, bh))](
            x, inverse, grad_out, partial, rows, hidden, BR=br, BH=bh, enable_fp_fusion=False,
        )
        dw = partial.sum(dim=0)
    return dx, dw


@_rms_norm_backward.register_fake
def _rms_norm_backward_fake(x, weight, inverse, grad_out, need_x, need_weight):
    return x.new_empty(x.shape if need_x else (0,)), weight.new_empty(weight.shape if need_weight else (0,))


def _rms_norm_setup(ctx, inputs, output):
    x, weight, _ = inputs
    _, inverse = output
    ctx.mark_non_differentiable(inverse)
    ctx.save_for_backward(x, weight, inverse)


def _rms_norm_grad(ctx, grad_out, _):
    need_x, need_weight, _ = ctx.needs_input_grad
    dx, dw = _rms_norm_backward(*ctx.saved_tensors, grad_out, need_x, need_weight)
    return dx if need_x else None, dw if need_weight else None, None


_rms_norm.register_autograd(_rms_norm_grad, setup_context=_rms_norm_setup)


def cuda_mlp_rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor | None:
    if not (triton is not None and x.is_cuda and x.is_contiguous()
            and weight.dtype == torch.float32 and weight.is_contiguous()
            and type(weight) is torch.nn.Parameter and 0 < x.shape[-1] <= 8192 and x.numel()
            and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and os.environ.get("DABSN_MLP_FUSED_NORM", "0") == "1"):
        return None
    if x.dtype == torch.bfloat16 and not torch.compiler.is_compiling() and not bf16_kernels_supported(x.device):
        return None
    return _rms_norm(x, weight, eps)[0]
