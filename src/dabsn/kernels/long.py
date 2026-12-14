"""Fused carried-state linear recurrence for canonical DABSN long memory."""

from __future__ import annotations

import os as _os
from typing import List, Tuple

import torch
from torch import Tensor
from ._arch import on_tensor_device

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
    _TRITON_IMPORT_ERROR = None
except Exception as exc:
    triton = None
    tl = None
    _HAS_TRITON = False
    _TRITON_IMPORT_ERROR = exc


def _linrec_reference(a: Tensor, g: Tensor, y_init: Tensor) -> Tensor:
    """Plain-autograd scan y_t = a_t*y_{t-1} + g_t, y_{-1}=y_init. Returns [B,T,h]."""
    b, t, h = a.shape
    y = y_init
    outs: List[Tensor] = []
    for i in range(t):
        y = a[:, i, :] * y + g[:, i, :]
        outs.append(y)
    return torch.stack(outs, dim=1)


# ---------------------------------------------------------------------------
# Torch forward/backward primitives (device-agnostic; analytic gradient).
# ---------------------------------------------------------------------------
def _linrec_forward(a: Tensor, g: Tensor, y_init: Tensor) -> Tensor:
    """Run the forward scan without building an autograd graph."""
    if a.device.type == "cpu" and a.is_floating_point():
        from .cpu import _load_ext

        ext = _load_ext()
        if ext is not None:
            product_dtype = torch.promote_types(a.dtype, y_init.dtype)
            dtype = torch.promote_types(product_dtype, g.dtype)
            if product_dtype == dtype or a.shape[1] == 0:
                return ext.linrec_forward_cpu(a.to(dtype), g.to(dtype), y_init.to(dtype))
            # The first multiply may round in the initial state's dtype before
            # adding a wider drive. The remaining carry already has that dtype.
            first = a[:, 0] * y_init + g[:, 0]
            tail = ext.linrec_forward_cpu(a[:, 1:].to(dtype), g[:, 1:].to(dtype), first)
            return torch.cat((first.unsqueeze(1), tail), dim=1)
    b, t, h = a.shape
    y = y_init
    outs: List[Tensor] = []
    for i in range(t):
        y = a[:, i, :] * y + g[:, i, :]
        outs.append(y)
    return torch.stack(outs, dim=1)


def _linrec_backward(
    a: Tensor, g: Tensor, y_init: Tensor, gy: Tensor
) -> Tuple[Tensor, Tensor, Tensor]:
    """Analytic reverse pass. gy = dL/dy [B,T,h] -> (da, dg, dy_init).

    y_t = a_t y_{t-1} + g_t is linear in y_{t-1}, so with the total adjoint
    c_t = dL/dy_t = gy_t + a_{t+1} c_{t+1}  (reverse, c_T = 0):
        dg_t     = c_t
        da_t     = c_t * y_{t-1}
        dy_init  = a_0 * c_0
    Recomputes the y_{t-1} stack forward (O(T*h) transient, freed at return).
    """
    if a.device.type == "cpu" and a.is_floating_point():
        from .cpu import _load_ext

        ext = _load_ext()
        if ext is not None:
            product_dtype = torch.promote_types(a.dtype, y_init.dtype)
            dtype = torch.promote_types(product_dtype, g.dtype)
            if product_dtype == dtype or a.shape[1] == 0:
                da, dg, dy_init = ext.linrec_backward_cpu(a.to(dtype), g.to(dtype), y_init.to(dtype), gy.to(dtype))
            else:
                first = a[:, 0] * y_init + g[:, 0]
                da_tail, dg_tail, dfirst = ext.linrec_backward_cpu(
                    a[:, 1:].to(dtype), g[:, 1:].to(dtype), first, gy[:, 1:].to(dtype),
                )
                dfirst = dfirst + gy[:, 0]
                dproduct = dfirst.to(product_dtype)
                da = torch.cat(((dproduct * y_init).to(dtype).unsqueeze(1), da_tail), dim=1)
                dg = torch.cat((dfirst.unsqueeze(1), dg_tail), dim=1)
                dy_init = dproduct * a[:, 0]
            return da.to(a.dtype), dg.to(g.dtype), dy_init.to(y_init.dtype)
    b, t, h = a.shape
    y_prev: List[Tensor] = []  # y_{t-1} for each t (y_{-1}=y_init)
    y = y_init
    for i in range(t):
        y_prev.append(y)
        y = a[:, i, :] * y + g[:, i, :]
    yprev = torch.stack(y_prev, dim=1)  # [B,T,h]

    da = torch.zeros_like(a)
    dg = torch.zeros_like(g)
    carry = torch.zeros(b, h, device=a.device, dtype=a.dtype)  # c_{t+1}
    for i in range(t - 1, -1, -1):
        a_next = a[:, i + 1, :] if i + 1 < t else torch.zeros_like(carry)
        c = gy[:, i, :] + a_next * carry  # c_t
        dg[:, i, :] = c
        da[:, i, :] = c * yprev[:, i, :]
        carry = c
    dy_init = a[:, 0, :] * carry  # carry == c_0 after the loop
    return da, dg, dy_init


# ---------------------------------------------------------------------------
# Triton fused forward (single launch over T; one program per (batch, h-block)).
# ---------------------------------------------------------------------------
if _HAS_TRITON:

    @triton.jit
    def _linrec_fwd_kernel(
        A,
        G,
        YINIT,
        OUT,
        FINAL,
        B,
        T,
        H,
        stride_ab,
        stride_at,
        stride_ah,
        stride_gb,
        stride_gt,
        stride_gh,
        stride_ob,
        stride_ot,
        stride_oh,
        stride_ib,
        stride_ih,
        stride_fb,
        stride_fh,
        BH: tl.constexpr,
    ):
        # program owns one batch and a BH-block of hidden dims; carries y in registers
        # and streams the whole sequence through the diagonal recurrence.
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        h_off = pid_h * BH + tl.arange(0, BH)
        h_mask = h_off < H
        # Carry the recurrence state in fp32 (accumulation precision). bf16/fp16 inputs
        # are cast on load so the loop-carried `y` keeps one type for the whole loop;
        # Triton rejects a loop var whose type changes between iterations.
        y = tl.load(YINIT + pid_b * stride_ib + h_off * stride_ih, mask=h_mask, other=0.0).to(
            tl.float32
        )
        for i in range(0, T):
            a_off = pid_b * stride_ab + i * stride_at + h_off * stride_ah
            g_off = pid_b * stride_gb + i * stride_gt + h_off * stride_gh
            o_off = pid_b * stride_ob + i * stride_ot + h_off * stride_oh
            a = tl.load(A + a_off, mask=h_mask, other=0.0).to(tl.float32)
            g = tl.load(G + g_off, mask=h_mask, other=0.0).to(tl.float32)
            y = a * y + g
            tl.store(OUT + o_off, y, mask=h_mask)
        tl.store(FINAL + pid_b * stride_fb + h_off * stride_fh, y, mask=h_mask)

    @triton.jit
    def _linrec_bwd_kernel(
        A,
        G,
        YINIT,
        GY,
        DA,
        DG,
        DYINIT,
        YPREV,
        B,
        T,
        H,
        stride_b,
        stride_t,
        stride_h,
        stride_ib,
        stride_ih,
        BH: tl.constexpr,
    ):
        # One program per (batch, h-block): recompute the forward y_{t-1} stack into
        # YPREV (registers carry y), then run the reverse adjoint scan in the same
        # launch. Mirrors _linrec_backward exactly:
        #   c_t = gy_t + a_{t+1} c_{t+1} (c_T=0); dg_t=c_t; da_t=c_t*y_{t-1};
        #   dy_init = a_0 * c_0.
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        h_off = pid_h * BH + tl.arange(0, BH)
        h_mask = h_off < H
        base = pid_b * stride_b + h_off * stride_h
        # forward: store y_{t-1} (the state BEFORE step t) at slot t.
        # All recurrence state in fp32 (loads cast on the way in) so the loop-carried
        # vars keep one consistent type -- Triton rejects a bf16->fp32 type change.
        y = tl.load(YINIT + pid_b * stride_ib + h_off * stride_ih, mask=h_mask, other=0.0).to(
            tl.float32
        )
        for i in range(0, T):
            off = base + i * stride_t
            tl.store(YPREV + off, y, mask=h_mask)
            a = tl.load(A + off, mask=h_mask, other=0.0).to(tl.float32)
            g = tl.load(G + off, mask=h_mask, other=0.0).to(tl.float32)
            y = a * y + g
        # reverse: total adjoint carry c_{t+1}.
        carry = tl.zeros((BH,), dtype=tl.float32)
        for ridx in range(0, T):
            i = T - 1 - ridx
            off = base + i * stride_t
            if i + 1 < T:
                a_next = tl.load(A + base + (i + 1) * stride_t, mask=h_mask, other=0.0).to(
                    tl.float32
                )
            else:
                a_next = tl.zeros((BH,), dtype=tl.float32)
            c = tl.load(GY + off, mask=h_mask, other=0.0).to(tl.float32) + a_next * carry
            tl.store(DG + off, c, mask=h_mask)
            yprev = tl.load(YPREV + off, mask=h_mask, other=0.0).to(tl.float32)
            tl.store(DA + off, c * yprev, mask=h_mask)
            carry = c
        a0 = tl.load(A + base, mask=h_mask, other=0.0).to(tl.float32)  # a_0
        tl.store(DYINIT + pid_b * stride_ib + h_off * stride_ih, a0 * carry, mask=h_mask)


@on_tensor_device
def _triton_linrec_backward_once(a: Tensor, g: Tensor, y_init: Tensor, gy: Tensor):
    """Compute ``da``, ``dg``, and ``dy_init`` in one Triton reverse scan."""
    b, t, h = a.shape
    da = torch.empty_like(a)
    dg = torch.empty_like(g)
    dy_init = torch.empty_like(y_init)
    yprev = torch.empty_like(a)  # scratch y_{t-1} stack
    BH = triton.next_power_of_2(h)
    grid = (b, triton.cdiv(h, BH))
    _linrec_bwd_kernel[grid](
        a,
        g,
        y_init,
        gy,
        da,
        dg,
        dy_init,
        yprev,
        b,
        t,
        h,
        a.stride(0),
        a.stride(1),
        a.stride(2),
        y_init.stride(0),
        y_init.stride(1),
        BH=BH,
    )
    return da, dg, dy_init


def _triton_linrec_backward(a: Tensor, g: Tensor, y_init: Tensor, gy: Tensor):
    """Triton recurrence backward, chunked over time for long-context training.

    Reverse-mode dependencies cross chunk boundaries through exactly one tensor:
    the final state of a chunk is the initial state of the next chunk. Add the
    adjoint from the next chunk to the last local output, then run the proven
    single-chunk backward and carry its dy_init to the previous chunk.
    """
    t = int(a.shape[1])
    chunk = int(_os.environ.get("DABSN_LONG_SCAN_CHUNK", "8192"))
    if chunk <= 0 or t <= chunk:
        return _triton_linrec_backward_once(a, g, y_init, gy)

    starts = list(range(0, t, chunk))
    inits: List[Tensor] = []
    carry = y_init
    for start in starts:
        end = min(start + chunk, t)
        inits.append(carry)
        out = _triton_linrec_once(a[:, start:end, :], g[:, start:end, :], carry)
        carry = out[:, -1, :].contiguous()

    da = torch.empty_like(a)
    dg = torch.empty_like(g)
    carry_grad = torch.zeros_like(y_init)
    for start, init in zip(reversed(starts), reversed(inits)):
        end = min(start + chunk, t)
        gy_chunk = gy[:, start:end, :].contiguous().clone()
        gy_chunk[:, -1, :] = gy_chunk[:, -1, :] + carry_grad
        da_chunk, dg_chunk, carry_grad = _triton_linrec_backward_once(
            a[:, start:end, :].contiguous(),
            g[:, start:end, :].contiguous(),
            init.contiguous(),
            gy_chunk,
        )
        da[:, start:end, :] = da_chunk
        dg[:, start:end, :] = dg_chunk
    return da, dg, carry_grad


@on_tensor_device
def _triton_linrec_once_with_final(a: Tensor, g: Tensor, y_init: Tensor) -> tuple[Tensor, Tensor]:
    b, t, h = a.shape
    out = torch.empty((b, t, h), device=a.device, dtype=a.dtype)
    final = torch.empty((b, h), device=a.device, dtype=torch.float32)
    BH = triton.next_power_of_2(h)
    grid = (b, triton.cdiv(h, BH))
    _linrec_fwd_kernel[grid](
        a,
        g,
        y_init,
        out,
        final,
        b,
        t,
        h,
        a.stride(0),
        a.stride(1),
        a.stride(2),
        g.stride(0),
        g.stride(1),
        g.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        y_init.stride(0),
        y_init.stride(1),
        final.stride(0),
        final.stride(1),
        BH=BH,
    )
    return out, final


def _triton_linrec_once(a: Tensor, g: Tensor, y_init: Tensor) -> Tensor:
    return _triton_linrec_once_with_final(a, g, y_init)[0]


def _triton_linrec(a: Tensor, g: Tensor, y_init: Tensor) -> Tensor:
    """Triton recurrence forward, chunked over time for very long contexts.

    A single Triton program scans the whole T axis, which is fine for shorter
    sequences but too large for long-context runs. Chunking is implementation
    tiling: each chunk runs the same recurrence, and the exact final state of one
    chunk becomes the initial state of the next.
    """
    t = int(a.shape[1])
    chunk = int(_os.environ.get("DABSN_LONG_SCAN_CHUNK", "8192"))
    if chunk <= 0 or t <= chunk:
        return _triton_linrec_once(a, g, y_init)
    outs: List[Tensor] = []
    carry = y_init
    for start in range(0, t, chunk):
        end = min(start + chunk, t)
        out, carry = _triton_linrec_once_with_final(a[:, start:end, :], g[:, start:end, :], carry)
        outs.append(out)
    return torch.cat(outs, dim=1)


def _triton_linrec_with_final(a: Tensor, g: Tensor, y_init: Tensor) -> tuple[Tensor, Tensor]:
    """Inference scan that preserves its FP32 carried state across API chunks."""
    t = int(a.shape[1])
    chunk = int(_os.environ.get("DABSN_LONG_SCAN_CHUNK", "8192"))
    if chunk <= 0 or t <= chunk:
        return _triton_linrec_once_with_final(a, g, y_init)
    outs: List[Tensor] = []
    carry = y_init
    for start in range(0, t, chunk):
        end = min(start + chunk, t)
        out, carry = _triton_linrec_once_with_final(a[:, start:end, :], g[:, start:end, :], carry)
        outs.append(out)
    return torch.cat(outs, dim=1), carry


# ---------------------------------------------------------------------------
# autograd.Function: fused forward + analytic backward.
# ---------------------------------------------------------------------------
class LinearRecurrence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: Tensor, g: Tensor, y_init: Tensor) -> Tensor:
        ctx.save_for_backward(a, g, y_init)
        if a.is_cuda:
            if not _HAS_TRITON:
                raise RuntimeError("Triton long recurrence kernel is unavailable on CUDA")
            try:
                return _triton_linrec(a.contiguous(), g.contiguous(), y_init.contiguous())
            except Exception as exc:
                raise RuntimeError(f"Triton long recurrence forward failed: {exc}") from exc
        return _linrec_forward(a, g, y_init)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        a, g, y_init = ctx.saved_tensors
        if a.is_cuda:
            if not _HAS_TRITON:
                raise RuntimeError("Triton long recurrence backward kernel is unavailable on CUDA")
            try:
                da, dg, dy_init = _triton_linrec_backward(
                    a.contiguous(), g.contiguous(), y_init.contiguous(), grad_out.contiguous()
                )
                return da, dg, dy_init
            except Exception as exc:
                raise RuntimeError(f"Triton long recurrence backward failed: {exc}") from exc
        da, dg, dy_init = _linrec_backward(a, g, y_init, grad_out.contiguous())
        return da, dg, dy_init


@torch.library.custom_op("dabsn::linear_recurrence", mutates_args=())
def _linear_recurrence_op(a: Tensor, g: Tensor, y_init: Tensor) -> Tensor:
    """Stable dispatcher boundary around the selected recurrence implementation."""

    return LinearRecurrence.apply(a, g, y_init)


@_linear_recurrence_op.register_fake
def _linear_recurrence_fake(a: Tensor, g: Tensor, y_init: Tensor) -> Tensor:
    if a.dim() != 3 or g.shape != a.shape or y_init.shape != (a.shape[0], a.shape[2]):
        raise ValueError("expected a/g [B,T,H] and y_init [B,H]")
    if a.device.type == "cpu":
        dtype = torch.promote_types(torch.promote_types(a.dtype, y_init.dtype), g.dtype)
        return torch.empty_like(g, dtype=dtype)
    return torch.empty_like(g)


def _linear_recurrence_setup(ctx, inputs, output) -> None:
    ctx.save_for_backward(*inputs)


@torch.library.custom_op("dabsn::_linrec_backward", mutates_args=())
def _linrec_bwd_op(a: Tensor, g: Tensor, y_init: Tensor, grad_out: Tensor) -> List[Tensor]:
    """Opaque backward boundary so torch.compile/AOT-autograd never traces into Triton."""
    if a.is_cuda:
        da, dg, dy = _triton_linrec_backward(a, g, y_init, grad_out)
    else:
        da, dg, dy = _linrec_backward(a, g, y_init, grad_out)
    return [da, dg, dy]


@_linrec_bwd_op.register_fake
def _linrec_bwd_op_fake(a: Tensor, g: Tensor, y_init: Tensor, grad_out: Tensor) -> List[Tensor]:
    return [torch.empty_like(a), torch.empty_like(g), torch.empty_like(y_init)]


def _linear_recurrence_registered_backward(ctx, grad_out: Tensor):
    a, g, y_init = ctx.saved_tensors
    da, dg, dy = _linrec_bwd_op(
        a.contiguous(), g.contiguous(), y_init.contiguous(), grad_out.contiguous()
    )
    return da, dg, dy


torch.library.register_autograd(
    _linear_recurrence_op,
    _linear_recurrence_registered_backward,
    setup_context=_linear_recurrence_setup,
)


@torch.library.register_vmap(_linear_recurrence_op)
def _linear_recurrence_vmap(info, in_dims, a, g, y_init):
    batch_size = info.batch_size

    def select(value, dim, index):
        return value if dim is None else value.movedim(dim, 0)[index]

    outputs = [
        _linear_recurrence_op(
            select(a, in_dims[0], index),
            select(g, in_dims[1], index),
            select(y_init, in_dims[2], index),
        )
        for index in range(batch_size)
    ]
    return torch.stack(outputs), 0


def linear_recurrence(a: Tensor, g: Tensor, y_init: Tensor) -> Tensor:
    return _linear_recurrence_op(a, g, y_init)


def _linear_recurrence_with_final(a: Tensor, g: Tensor, y_init: Tensor) -> tuple[Tensor, Tensor]:
    """No-grad recurrence plus an unrounded final state for streaming inference."""
    if torch.is_grad_enabled():
        output = linear_recurrence(a, g, y_init)
        return output, output[:, -1, :]
    if a.is_cuda:
        output, final = _triton_linrec_with_final(
            a.contiguous(), g.contiguous(), y_init.to(torch.float32).contiguous()
        )
        return output, final
    output = _linrec_forward(a, g, y_init)
    return output, output[:, -1, :]


def fused_long_scan(
    read,
    write: Tensor,
    plasticity: Tensor,
    novelty: Tensor,
) -> Tensor:
    return fused_long_scan_from_state(
        read,
        write,
        plasticity,
        novelty,
        initial_state=None,
        return_final_state=False,
    )


class _CPULongFusedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, write, plasticity, l0, e0, r0, lr, le, ld, ls):
        from .cpu import _load_ext

        ext = _load_ext(required=True)
        scalars = (
            float(torch.sigmoid(lr)),
            float(torch.sigmoid(le)),
            float(torch.sigmoid(ld)),
            float(torch.sigmoid(ls)),
        )
        wf = write.float().contiguous()
        pf = plasticity.expand_as(write).float().contiguous()
        l0f, e0f, r0f = l0.float().contiguous(), e0.float().contiguous(), r0.float().contiguous()
        out, lf, ef, rf, ckpt = ext.dabsn_long_scan_train_cpu(wf, pf, l0f, e0f, r0f, *scalars)
        ctx.save_for_backward(wf, pf, ckpt)
        ctx.scalars = scalars
        ctx.dtypes = (write.dtype, plasticity.dtype, l0.dtype, e0.dtype, r0.dtype,
                      lr.dtype, le.dtype, ld.dtype, ls.dtype)
        ctx.shapes = (plasticity.shape, lr.shape, le.shape, ld.shape, ls.shape)
        ctx.set_materialize_grads(False)
        return out.to(write.dtype), lf.to(l0.dtype), ef.to(e0.dtype), rf.to(r0.dtype)

    @staticmethod
    def backward(ctx, gout, glf, gef, grf):
        from .cpu import _load_ext

        wf, pf, ckpt = ctx.saved_tensors
        B, T, H = wf.shape
        gout_f = wf.new_zeros((B, T, H)) if gout is None else gout.float().contiguous()
        glf_f = wf.new_zeros((B, H)) if glf is None else glf.float().contiguous()
        gef_f = wf.new_zeros((B, H)) if gef is None else gef.float().contiguous()
        grf_f = wf.new_zeros((B, H)) if grf is None else grf.float().contiguous()
        ext = _load_ext(required=True)
        dw, dp, dl0, de0, dr0, dpar = ext.dabsn_long_scan_bwd_cpu(
            wf, pf, ckpt, gout_f, glf_f, gef_f, grf_f, *ctx.scalars
        )
        p_shape, lr_s, le_s, ld_s, ls_s = ctx.shapes
        dtypes = ctx.dtypes
        return (
            dw.to(dtypes[0]),
            dp.sum_to_size(p_shape).to(dtypes[1]),
            dl0.to(dtypes[2]),
            de0.to(dtypes[3]),
            dr0.to(dtypes[4]),
            dpar[0:1].reshape(lr_s).to(dtypes[5]),
            dpar[1:2].reshape(le_s).to(dtypes[6]),
            dpar[2:3].reshape(ld_s).to(dtypes[7]),
            dpar[3:4].reshape(ls_s).to(dtypes[8]),
        )


def _native_cpu_long(read, write: Tensor, plasticity: Tensor):
    """CPU FP32/BF16/FP16/FP64 inference and FP32/BF16/FP16 training: the four LONG recurrences in one native pass."""
    supported = (torch.float32, torch.bfloat16, torch.float16, torch.float64)
    if (write.device.type != "cpu" or write.dtype not in supported
            or plasticity.dtype != write.dtype or torch.compiler.is_compiling()
            or _os.environ.get("DABSN_CPU_LONG_NATIVE", "1") != "1"
            or not bool(getattr(type(read), "_cpu_native_read_enabled", False))):
        return None
    from torch._subclasses.fake_tensor import is_fake

    if is_fake(write):
        return None
    from .cpu import _load_ext

    ext = _load_ext()
    if ext is None or not hasattr(ext, "dabsn_long_scan_infer_cpu"):
        return None
    params = (read.logit_retain, read.logit_expect_retain, read.logit_retention_decay,
              read.logit_retention_strength)
    if torch.is_grad_enabled() and (not hasattr(ext, "dabsn_long_scan_train_cpu") or write.dtype == torch.float64):
        return None
    def run(l0: Tensor, e0: Tensor, r0: Tensor):
        if torch.is_grad_enabled() and any(
            t.requires_grad for t in (write, plasticity, l0, e0, r0, *params)
        ):
            out, lf, ef, rf = _CPULongFusedFn.apply(
                write, plasticity, l0, e0, r0, *params
            )
            return out, (lf, ef, rf), "cpu_native_cpp"
        stamp = tuple((p.data_ptr(), p._version) for p in params)
        cached = read.__dict__.get("_cpu_long_scalar_cache")
        if cached is None or cached[0] != stamp:
            cached = (stamp, tuple(float(torch.sigmoid(p.detach().double())) for p in params))
            read.__dict__["_cpu_long_scalar_cache"] = cached
        out, lf, ef, rf = ext.dabsn_long_scan_infer_cpu(
            write, plasticity.expand_as(write), l0, e0, r0, *cached[1])
        return out, (lf, ef, rf), "cpu_native_cpp_infer"

    return run


def fused_long_scan_from_state(
    read,
    write: Tensor,
    plasticity: Tensor,
    novelty: Tensor,
    *,
    initial_state: tuple[Tensor, Tensor, Tensor] | None = None,
    return_final_state: bool = False,
):
    del novelty
    if bool(getattr(type(read), "_long_native_required", False)) and not write.is_cuda:
        raise RuntimeError(
            "Triton/CUDA long-memory recurrence was required, but received a CPU tensor"
        )
    if write.is_cuda and _os.environ.get("DABSN_LONG_BACKEND", "fused").lower() != "linrec":
        from .long_fused import fused_long_memory, fused_long_memory_supported

        if fused_long_memory_supported(write):
            return fused_long_memory(read, write, plasticity, initial_state, return_final_state)
    batch, _seq_len, hidden = write.shape
    state_dtype = (
        torch.float32
        if return_final_state and write.is_cuda and not torch.is_grad_enabled()
        else write.dtype
    )
    zeros = torch.zeros(batch, hidden, device=write.device, dtype=state_dtype)
    ones = torch.ones(batch, hidden, device=write.device, dtype=state_dtype)
    if initial_state is None:
        long_initial, expected_initial, retention_initial = zeros, zeros, ones
    else:
        long_initial, expected_initial, retention_initial = (
            state.to(device=write.device, dtype=state_dtype) for state in initial_state
        )
        expected_shape = (batch, hidden)
        if any(
            state.shape != expected_shape
            for state in (long_initial, expected_initial, retention_initial)
        ):
            raise ValueError(f"initial long-scan state must have shape {expected_shape}")
    native = _native_cpu_long(read, write, plasticity)
    if native is not None:
        long_sequence, finals, backend_name = native(
            long_initial, expected_initial, retention_initial
        )
        read._last_long_backend = backend_name
        return (long_sequence, finals) if return_final_state else long_sequence
    retain = torch.sigmoid(read.logit_retain)

    expectation_retain = torch.sigmoid(read.logit_expect_retain)
    recurrence = _linear_recurrence_with_final if return_final_state else None
    if recurrence is None:
        expected = linear_recurrence(
            expectation_retain.expand_as(write),
            (1.0 - expectation_retain) * write,
            expected_initial,
        )
        expected_final = expected[:, -1, :]
    else:
        expected, expected_final = recurrence(
            expectation_retain.expand_as(write),
            (1.0 - expectation_retain) * write,
            expected_initial,
        )
    expected_previous = torch.cat(
        [expected_initial.to(write.dtype).unsqueeze(1), expected[:, :-1, :]],
        dim=1,
    )
    prediction_error = torch.tanh((write - expected_previous).abs())
    plastic_salience = plasticity * prediction_error

    retention_decay = torch.sigmoid(read.logit_retention_decay)
    retention_strength = torch.sigmoid(read.logit_retention_strength)
    if recurrence is None:
        retention = linear_recurrence(
            retention_decay.expand_as(write),
            (1.0 - retention_decay) * (1.0 - prediction_error),
            retention_initial,
        )
        retention_final = retention[:, -1, :]
    else:
        retention, retention_final = recurrence(
            retention_decay.expand_as(write),
            (1.0 - retention_decay) * (1.0 - prediction_error),
            retention_initial,
        )
    effective_retain = retain + (1.0 - retain) * retention_strength * retention
    long_update = (1.0 - effective_retain) * (plastic_salience * write)
    if recurrence is None:
        long_sequence = linear_recurrence(effective_retain, long_update, long_initial)
        long_final = long_sequence[:, -1, :]
    else:
        long_sequence, long_final = recurrence(effective_retain, long_update, long_initial)
    read._last_long_backend = "cuda_triton" if write.is_cuda else "cpu_native_cpp"
    if return_final_state:
        return long_sequence, (
            long_final,
            expected_final,
            retention_final,
        )
    return long_sequence


def enable_fused_long_read(*, required_cuda: bool = False) -> bool:
    from dabsn.read import DABSNRead

    if required_cuda and not (_HAS_TRITON and torch.cuda.is_available()):
        raise RuntimeError("Triton/CUDA long-memory recurrence was required but is unavailable")
    setattr(DABSNRead, "_long_native_enabled", True)
    setattr(DABSNRead, "_long_native_required", bool(required_cuda))
    return True


def long_runtime_status() -> dict[str, object]:
    from dabsn.read import DABSNRead

    return {
        "triton_available": bool(_HAS_TRITON),
        "cuda_available": torch.cuda.is_available(),
        "enabled": bool(getattr(DABSNRead, "_long_native_enabled", False)),
        "import_error": None if _TRITON_IMPORT_ERROR is None else repr(_TRITON_IMPORT_ERROR),
    }
