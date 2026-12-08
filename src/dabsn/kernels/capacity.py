"""Capacity native dispatch, opaque compiler boundaries and analytic autograd.

The native sparse tape contains selected rows only: O(B*T*A), not O(B*T*C).
Online replay updates the persistent eligibility table at selected rows only.
Ordinary BPTT materializes parameter gradients once; online returns COO rows.

Sparse parameter-gradient scratch is sized by ``capacity_gradient_layout``:
one slot per selected event (B*T*A) or one slot per Capacity row per
sequence (B*C), whichever is smaller. Event slots alone grow with sequence
length and make long-context sparse training impractical.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import torch
from torch import Tensor

_BACKEND = "reference"
_EXT = None
_ERROR = None
_CALLS = {"cpu": 0, "cuda": 0}
_DEFER_ROWS = False
_DEFER_SLOTS = {}


@contextmanager
def capture_capacity_rows(module=None):
    """Keep data-dependent COO construction outside a CUDA graph recording."""
    global _DEFER_ROWS, _DEFER_SLOTS
    if module is not None:
        from ..capacity import DABSNCapacitySubsystem
        from ..engram import DABSNEngram
        if not any(isinstance(child, DABSNEngram)
                   or (isinstance(child, DABSNCapacitySubsystem) and child.mode == "sparse")
                   for child in module.modules()):
            yield
            return
    previous = _DEFER_ROWS
    previous_slots = _DEFER_SLOTS
    _DEFER_ROWS = True
    _DEFER_SLOTS = {}
    original_forward = module.forward if module is not None else None
    owned_forward = module is not None and "forward" in module.__dict__

    @wraps(original_forward)
    def reset_slots(*args, **kwargs):
        _DEFER_SLOTS.clear()
        return original_forward(*args, **kwargs)

    # make_graphed_callables rejects module hooks. A scoped forward wrapper
    # resets slot numbering on warmup/capture without changing that contract.
    if module is not None:
        module.forward = reset_slots
    try:
        yield
    finally:
        _DEFER_ROWS = previous
        _DEFER_SLOTS = previous_slots
        # Successful graph construction installs a new forward. Preserve it;
        # on an eager/failed build, restore the original attribute ownership.
        if module is not None and module.forward is reset_slots:
            if owned_forward:
                module.forward = original_forward
            else:
                del module.forward


def reserve_captured_row_slot(parameter):
    if not _DEFER_ROWS or not parameter.is_cuda or not parameter.requires_grad:
        return None
    key = id(parameter)
    slot = _DEFER_SLOTS.get(key, 0)
    _DEFER_SLOTS[key] = slot + 1
    return slot


def stage_captured_row_gradient(parameter, slot, rows, values):
    slots = getattr(parameter, "_capacity_pending_rows", {})
    previous = slots.get(slot)
    generation = (rows.new_zeros((), dtype=torch.int64) if previous is None
                  else previous["generation"])
    generation.add_(1)
    slots[slot] = {"indices": rows, "values": values, "generation": generation,
                   "consumed": 0 if previous is None else previous["consumed"]}
    parameter._capacity_pending_rows = slots


def finalize_capacity_gradients(module):
    """Materialize pending captured row contributions once, outside capture.

    The device generation counter advances on *every replay*. Python bookkeeping
    alone would reuse stale gradients or incorrectly skip subsequent replays.
    """
    parameters = module.parameters() if hasattr(module, "parameters") else module
    for parameter in parameters:
        slots = getattr(parameter, "_capacity_pending_rows", None)
        if slots is None:
            continue
        for pending in slots.values():
            generation = int(pending["generation"].item())
            if generation == pending["consumed"]:
                continue
            indices, values = pending["indices"], pending["values"]
            if pending.get("row_totals", False):
                # Fixed-size per-row totals: keep exactly the rows this replay
                # selected, including selected rows whose gradient is zero.
                indices = _bucket_rows(torch.unique(indices, sorted=True),
                                       pending.get("bucket_width", 0))
                values = values.index_select(0, indices)
            if parameter.grad is not None:
                prior = parameter.grad
                if not prior.is_sparse:
                    raise RuntimeError("captured rows require sparse gradient accumulation")
                indices = torch.cat((prior._indices()[0], indices))
                values = torch.cat((prior._values().to(values.dtype), values))
            rows, inverse = torch.unique(indices, sorted=True, return_inverse=True)
            reduced = _row_reduce(inverse, values, rows.numel()).to(parameter.dtype)
            parameter.grad = torch.sparse_coo_tensor(rows[None], reduced,
                size=parameter.shape, device=reduced.device, is_coalesced=True,
                check_invariants=False)
            pending["consumed"] = generation


def _bucket_rows(bases, width):
    """Expand sorted unique bucket base rows into their sorted selected rows."""
    if not width:
        return bases
    return (bases[:, None] + torch.arange(width, device=bases.device)).reshape(-1)


def _load_cpu():
    global _EXT, _ERROR
    if _EXT is not None:
        return _EXT
    if _ERROR is not None:
        raise RuntimeError(f"Capacity CPU extension unavailable: {_ERROR}")
    try:
        from torch.utils.cpp_extension import load
        from .cpu import _prepare_cpp_build_env, clear_stale_build_lock, native_cflags, omp_build_flags
        _prepare_cpp_build_env()
        march, suffix = native_cflags()
        omp_cflags, omp_ldflags = omp_build_flags()
        directory = Path(os.environ["TORCH_EXTENSIONS_DIR"]) / f"dabsn_capacity_cpu{suffix}"
        directory.mkdir(parents=True, exist_ok=True)
        clear_stale_build_lock(str(directory))
        ninja_file = directory / "build.ninja"
        if omp_cflags and ninja_file.exists():
            try:
                if "fopenmp" not in ninja_file.read_text():
                    ninja_file.unlink()
            except OSError:
                pass
        _EXT = load(f"dabsn_capacity_cpu{suffix}",
                    [str(Path(__file__).with_name("capacity_cpu.cpp"))],
                    build_directory=str(directory),
                    extra_cflags=["-O3", "-std=c++17", "-ffp-contract=off", *march, *omp_cflags],
                    extra_ldflags=[*omp_ldflags],
                    verbose=False)
    except Exception as exc:
        _ERROR = f"{type(exc).__name__}: {exc}"
        raise RuntimeError(f"Capacity CPU extension unavailable: {_ERROR}") from exc
    return _EXT


def enable_capacity(backend: str, *, required: bool = False) -> bool:
    global _BACKEND
    if backend not in ("reference", "cpu", "cuda"):
        raise ValueError("Capacity backend must be reference, cpu or cuda")
    try:
        if backend == "cpu":
            _load_cpu()
        elif backend == "cuda":
            from .capacity_triton import available
            if not available():
                raise RuntimeError("Capacity Triton CUDA runtime is unavailable")
    except Exception:
        if required:
            raise
        return False
    _BACKEND = backend
    return True


def capacity_backend(x: Tensor) -> str:
    if _BACKEND == x.device.type:
        return "cpu_native_cpp" if x.device.type == "cpu" else "cuda_triton"
    return "reference"


def capacity_operand_dtype(x: Tensor) -> torch.dtype:
    if x.dtype != torch.float64 and torch.is_autocast_enabled(x.device.type):
        dtype = torch.get_autocast_dtype(x.device.type)
        if dtype == torch.bfloat16 and x.is_cuda:
            from ._arch import bf16_kernels_supported

            if not bf16_kernels_supported(x.device):
                # Pre-Ampere: no bf16 tensor cores; keep FP32 operands.
                return torch.float32
        return dtype
    if x.dtype == torch.bfloat16 and x.is_cuda:
        from ._arch import bf16_kernels_supported

        if not bf16_kernels_supported(x.device):
            return torch.float32
    return x.dtype


def capacity_gradient_slots(batch: int, steps: int, active: int, rows: int) -> dict[str, int]:
    """Parameter-gradient table rows each sparse layout needs (per parameter).

    ``event``: one slot per selected (sequence, token, active row) event.
    ``row``: one slot per Capacity row per sequence (the kernels' private-row
    accumulation), summed over sequences afterwards.
    """
    return {"event": int(batch) * int(steps) * int(active), "row": int(batch) * int(rows)}


def capacity_gradient_layout(batch: int, steps: int, active: int, rows: int) -> str:
    """Select the sparse gradient layout from shapes alone (graph-capture safe).

    Row totals are used only when strictly smaller. That condition also
    guarantees ``rows < B*T*A``, which keeps CUDA in its race-free private-row
    mode (each sequence lane owns its own row slots).
    """
    slots = capacity_gradient_slots(batch, steps, active, rows)
    return "row" if slots["row"] < slots["event"] else "event"


def capacity_runtime_status() -> dict:
    return {"backend": _BACKEND, "cpu_loaded": _EXT is not None,
            "cpu_error": _ERROR, "cpu_calls": _CALLS["cpu"], "cuda_calls": _CALLS["cuda"]}


@torch.library.custom_op("dabsn::capacity_row_reduce", mutates_args=())
def _row_reduce(indices: Tensor, values: Tensor, row_count: int) -> Tensor:
    """Reduce selected row contributions in a reproducible order."""
    if values.device.type == "cuda":
        from .capacity_triton import row_reduce
        return row_reduce(indices, values, row_count)
    return values.new_zeros((row_count, *values.shape[1:])).index_add_(0, indices, values)


@_row_reduce.register_fake
def _row_reduce_fake(indices, values, row_count):
    return values.new_empty((row_count, *values.shape[1:]))


@torch.library.custom_op("dabsn::capacity_address", mutates_args=())
def _address(x: Tensor, projection: Tensor, active: int) -> Tensor:
    if x.device.type == "cpu":
        return _load_cpu().address(x, projection, active)
    from .capacity_triton import address
    return address(x, projection, active)


@_address.register_fake
def _address_fake(x, projection, active):
    return x.new_empty((*x.shape[:2], active), dtype=torch.long)


def capacity_address(x, projection, active):
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    return _address(x.to(dtype).contiguous(), projection.to(device=x.device, dtype=dtype).contiguous(), active)


@torch.library.custom_op("dabsn::capacity_forward", mutates_args={"features"})
def _forward(x: Tensor, key: Tensor, bias: Tensor, logit: Tensor, value: Tensor,
             gain: Tensor, features: Tensor, indices: Tensor, sparse: bool,
             stable_slots: bool, operand_mode: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _CALLS[x.device.type] += 1
    with torch.autocast(device_type=x.device.type, enabled=False):
        if x.device.type == "cpu":
            return tuple(_load_cpu().forward(x, key, bias, logit, value, gain, features, indices, sparse, operand_mode))
        from .capacity_triton import forward
        return tuple(forward(x, key, bias, logit, value, gain, features, indices, sparse, stable_slots, operand_mode))


@_forward.register_fake
def _forward_fake(x, key, bias, logit, value, gain, features, indices, sparse, stable_slots, operand_mode):
    a = indices.shape[2] if sparse else key.shape[0]
    return (x.new_empty((*x.shape[:2], value.shape[1])), *(
        x.new_empty((*x.shape[:2], a)) for _ in range(3)))


@torch.library.custom_op("dabsn::capacity_backward", mutates_args={"ek", "eb", "er"})
def _backward(x: Tensor, key: Tensor, logit: Tensor, value: Tensor, gain: Tensor,
              indices: Tensor, local: Tensor, rows: int, acts: Tensor, old: Tensor,
              states: Tensor, gout: Tensor, gfinal: Tensor, ek: Tensor, eb: Tensor,
              er: Tensor, sparse: bool, online: bool, stable_slots: bool, operand_mode: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    with torch.autocast(device_type=x.device.type, enabled=False):
        if x.device.type == "cpu":
            return tuple(_load_cpu().backward(x, key, logit, value, gain, indices, local, rows,
                                       acts, old, states, gout, gfinal, ek, eb, er, sparse, online, operand_mode))
        from .capacity_triton import backward
        return tuple(backward(x, key, logit, value, gain, indices, local, rows,
                        acts, old, states, gout, gfinal, ek, eb, er, sparse, online, stable_slots, operand_mode))


@_backward.register_fake
def _backward_fake(x, key, logit, value, gain, indices, local, rows, acts, old,
                   states, gout, gfinal, ek, eb, er, sparse, online, stable_slots, operand_mode):
    return (torch.empty_like(x), x.new_empty((rows, key.shape[1])), x.new_empty((rows,)),
            x.new_empty((rows,)), x.new_empty((rows, value.shape[1])), x.new_empty(()),
            x.new_empty((0,)) if online else torch.empty_like(gfinal))


@torch.library.custom_op("dabsn::capacity_grouped_forward", mutates_args={"features"})
def _grouped_forward(x: Tensor, key: Tensor, bias: Tensor, logit: Tensor, value: Tensor,
                     gain: Tensor, features: Tensor, indices: Tensor, sparse: bool,
                     operand_mode: int, unit_width: int = 1) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _CALLS[x.device.type] += 1
    with torch.autocast(device_type=x.device.type, enabled=False):
        if x.device.type == "cpu":
            return tuple(_load_cpu().grouped_forward(x, key, bias, logit, value, gain, features,
                                                     indices, sparse, operand_mode, unit_width))
        from .capacity_triton import grouped_forward
        return tuple(grouped_forward(x, key, bias, logit, value, gain, features, indices,
                                     sparse, operand_mode, unit_width=unit_width))


@_grouped_forward.register_fake
def _grouped_forward_fake(x, key, bias, logit, value, gain, features, indices, sparse, operand_mode,
                          unit_width=1):
    a = indices.shape[2] * unit_width if sparse else key.shape[0]
    return (features.new_empty((*x.shape[:2], value.shape[1])), *(
        features.new_empty((*x.shape[:2], a)) for _ in range(3)))


@torch.library.custom_op("dabsn::capacity_grouped_backward", mutates_args=())
def _grouped_backward(x: Tensor, key: Tensor, logit: Tensor, value: Tensor, gain: Tensor,
                      indices: Tensor, acts: Tensor, old: Tensor, states: Tensor, gout: Tensor,
                      gfinal: Tensor, sparse: bool, operand_mode: int,
                      unit_width: int = 1) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    with torch.autocast(device_type=x.device.type, enabled=False):
        if x.device.type == "cpu":
            return tuple(_load_cpu().grouped_backward(x, key, logit, value, gain, indices, acts,
                                                      old, states, gout, gfinal, sparse,
                                                      operand_mode, unit_width))
        from .capacity_triton import grouped_backward
        return tuple(grouped_backward(x, key, logit, value, gain, indices, acts, old, states,
                                      gout, gfinal, sparse, operand_mode, unit_width=unit_width))


@_grouped_backward.register_fake
def _grouped_backward_fake(x, key, logit, value, gain, indices, acts, old, states, gout, gfinal,
                           sparse, operand_mode, unit_width=1):
    c = key.shape[0]
    return (states.new_empty(x.shape), states.new_empty((c, key.shape[1])), states.new_empty((c,)),
            states.new_empty((c,)), states.new_empty((c, value.shape[1])), states.new_empty(()),
            torch.empty_like(gfinal))


@torch.library.custom_op("dabsn::capacity_grouped_online_backward", mutates_args={"ek", "eb", "er"})
def _grouped_online_backward(x: Tensor, key: Tensor, logit: Tensor, value: Tensor, gain: Tensor,
                             indices: Tensor, acts: Tensor, old: Tensor, states: Tensor, gout: Tensor,
                             ek: Tensor, eb: Tensor, er: Tensor, sparse: bool,
                             operand_mode: int, unit_width: int = 1,
                             unique_bases: Tensor | None = None,
                             compact: bool = False) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    with torch.autocast(device_type=x.device.type, enabled=False):
        if x.device.type == "cpu":
            bases = indices.new_empty((0,)) if unique_bases is None else unique_bases
            return tuple(_load_cpu().grouped_online_backward(x, key, logit, value, gain, indices,
                                                             acts, old, states, gout, ek, eb, er,
                                                             sparse, operand_mode, unit_width,
                                                             bases, compact))
        from .capacity_triton import grouped_online_backward
        return tuple(grouped_online_backward(x, key, logit, value, gain, indices, acts, old, states,
                                             gout, ek, eb, er, sparse, operand_mode,
                                             unit_width=unit_width))


@_grouped_online_backward.register_fake
def _grouped_online_backward_fake(x, key, logit, value, gain, indices, acts, old, states, gout,
                                  ek, eb, er, sparse, operand_mode, unit_width=1,
                                  unique_bases=None, compact=False):
    c = (unique_bases.shape[0] * acts.shape[2]) if (compact and unique_bases is not None) else key.shape[0]
    return (states.new_empty(x.shape), states.new_empty((c, key.shape[1])), states.new_empty((c,)),
            states.new_empty((c,)), states.new_empty((c, value.shape[1])), states.new_empty(()))


class _CapacityScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, key, bias, logit, value, gain, features, indices, ek, eb, er, sparse, online,
                stable_slots, bucketed=False):
        expanded = key.ndim == 3
        unit_count = int(key.shape[0])
        unit_width = int(key.shape[1]) if expanded else 1
        ctx.expanded = expanded
        ctx.unit_count = unit_count
        ctx.unit_width = unit_width
        ctx.param_shapes = (tuple(key.shape), tuple(bias.shape), tuple(logit.shape), tuple(value.shape))
        ctx.features_shape = tuple(features.shape)
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        ctx.operand_mode = 1 if x.dtype == torch.float16 else (2 if x.dtype == torch.bfloat16 else 0)
        ctx.original_dtypes = [v.dtype for v in (x, key, bias, logit, value, gain, features)]
        xx = x.to(dtype).contiguous()
        # CUDA loads convert selected rows in the kernel: never expand an entire
        # BF16 row table to FP32 just to execute a sparse selection.
        kk, bb, rr, vv, gg = [v.contiguous() if x.is_cuda or sparse else v.to(dtype).contiguous()
                              for v in (key, bias, logit, value, gain)]
        zz = features.contiguous() if x.is_cuda else features.to(dtype).contiguous()
        if not online:
            zz = zz.clone()
        if expanded:
            cw = unit_count * unit_width
            kk_flat = kk.reshape(cw, int(key.shape[2]))
            bb_flat = bb.reshape(cw)
            rr_flat = rr.reshape(cw)
            vv_flat = vv.reshape(cw, int(value.shape[2]))
            zz_flat = zz.reshape(x.shape[0], cw)
        else:
            kk_flat, bb_flat, rr_flat, vv_flat, zz_flat = kk, bb, rr, vv, zz
        # Canonical buckets on CPU or CUDA: grouped GEMMs (dense CPU already uses
        # single-call BLAS in _forward/_backward without permutation).
        from .capacity_triton import grouped_supported
        cpu_grouped = (
            xx.device.type == "cpu"
            and bool(bucketed and sparse)
            and indices.ndim == 3
            and indices.shape[2] > 0
            and kk_flat.shape[0] % (indices.shape[2] * unit_width) == 0
        )
        ctx.grouped = bool(cpu_grouped or ((bucketed or not sparse) and grouped_supported(xx, sparse, online)))
        if ctx.grouped:
            # Grouped path reads bucket IDs directly from unit indices: never
            # allocate a B*T*(A*W) int64 channel-index tensor.
            chan_indices = indices
            if ctx.operand_mode and x.is_cuda:
                # Autocast operands stay 16-bit: the input as given, the row
                # tables cast once per call and reused by backward.
                xx = x.contiguous()
                kk_flat, vv_flat = kk_flat.to(x.dtype).contiguous(), vv_flat.to(x.dtype).contiguous()
            out, acts, old, states = _grouped_forward(xx, kk_flat, bb_flat, rr_flat, vv_flat, gg,
                                                      zz_flat, indices, sparse, ctx.operand_mode,
                                                      unit_width)
        else:
            if expanded and sparse:
                offsets = torch.arange(unit_width, device=indices.device, dtype=torch.long)
                chan_indices = (indices.unsqueeze(-1) * unit_width + offsets).reshape(
                    x.shape[0], x.shape[1], indices.shape[2] * unit_width
                ).contiguous()
            else:
                chan_indices = indices
            out, acts, old, states = _forward(xx, kk_flat, bb_flat, rr_flat, vv_flat, gg, zz_flat,
                                              chan_indices, sparse, stable_slots, ctx.operand_mode)
        if online:
            if features.data_ptr() != zz.data_ptr():
                features.copy_(zz)
            # Final recurrent carry intentionally has no online temporal VJP.
            final = features.detach()
            ctx.mark_non_differentiable(final)
        else:
            final = zz.to(features.dtype)
        ctx.sparse, ctx.online = sparse, online
        ctx.stable_slots = stable_slots
        ctx.defer_rows = bool(_DEFER_ROWS and sparse and online)
        if ctx.defer_rows:
            ctx.row_parameters = (key, bias, logit, value)
            ctx.row_slot = _DEFER_SLOTS.get(id(key), 0)
            _DEFER_SLOTS[id(key)] = ctx.row_slot + 1
        ctx.save_for_backward(xx, kk_flat, rr_flat, vv_flat, gg, indices, chan_indices,
                              acts, old, states, ek, eb, er)
        ctx.set_materialize_grads(False)
        return out.to(x.dtype), final

    @staticmethod
    def backward(ctx, gout, gfinal):
        (x, key, logit, value, gain, unit_indices, indices, acts, old, states,
         ek, eb, er) = ctx.saved_tensors
        shapes = ctx.param_shapes
        if gout is None:
            gout = states.new_zeros((*x.shape[:2], value.shape[1]))
        if gfinal is None:
            gfinal_flat = (states.new_zeros((x.shape[0], key.shape[0]))
                           if not ctx.online else states.new_empty(0))
        else:
            gfinal_flat = gfinal.reshape(x.shape[0], key.shape[0]) if not ctx.online else gfinal
        if ctx.grouped and not ctx.online:
            gout_in = gout.contiguous() if x.is_cuda else gout.to(states.dtype).contiguous()
            grads = _grouped_backward(x, key, logit, value, gain, unit_indices, acts, old, states,
                                      gout_in, gfinal_flat.to(states.dtype).contiguous(),
                                      ctx.sparse, ctx.operand_mode, ctx.unit_width)
            dtypes = ctx.original_dtypes
            return (grads[0].to(dtypes[0]),
                    grads[1].reshape(shapes[0]).to(dtypes[1]),
                    grads[2].reshape(shapes[1]).to(dtypes[2]),
                    grads[3].reshape(shapes[2]).to(dtypes[3]),
                    grads[4].reshape(shapes[3]).to(dtypes[4]),
                    grads[5].to(dtypes[5]),
                    grads[6].reshape(ctx.features_shape).to(dtypes[6]),
                    None, None, None, None, None, None, None, None)
        if ctx.grouped:
            # Online grouped credit: dense row totals; traces advance in place.
            ekc, ebc, erc = [v.to(states.dtype).contiguous() for v in (ek, eb, er)]
            if ctx.expanded:
                ekc_flat = ekc.reshape(x.shape[0], key.shape[0], key.shape[1])
                ebc_flat = ebc.reshape(x.shape[0], key.shape[0])
                erc_flat = erc.reshape(x.shape[0], key.shape[0])
            else:
                ekc_flat, ebc_flat, erc_flat = ekc, ebc, erc
            gout_in = gout.contiguous() if x.is_cuda else gout.to(states.dtype).contiguous()
            row_totals = bool(ctx.sparse and ctx.defer_rows)
            # Canonical routes select whole buckets: one base unit per token
            # identifies every selected unit, so uniqueness is over B*T bases.
            rows = unit_indices[..., 0].reshape(-1) if ctx.sparse else unit_indices
            bucket_width = unit_indices.shape[-1] if ctx.sparse else 0
            cpu_compact = bool(x.device.type == "cpu" and ctx.sparse and not ctx.defer_rows)
            unique_bases = torch.unique(rows, sorted=True) if cpu_compact else None
            grads = list(_grouped_online_backward(x, key, logit, value, gain, unit_indices, acts, old,
                                                  states, gout_in, ekc_flat, ebc_flat,
                                                  erc_flat, ctx.sparse, ctx.operand_mode,
                                                  ctx.unit_width, unique_bases, cpu_compact))
            grads.append(states.new_empty(0))
            if cpu_compact:
                assert unique_bases is not None
                rows = _bucket_rows(unique_bases, bucket_width)
                grads[1:5] = [g.reshape(rows.numel(), *shape[1:]) for g, shape in zip(grads[1:5], shapes)]
            else:
                grads[1:5] = [g.reshape(shape) for g, shape in zip(grads[1:5], shapes)]
                if ctx.sparse and not ctx.defer_rows:
                    rows = _bucket_rows(torch.unique(rows, sorted=True), bucket_width)
                    grads[1:5] = [g.index_select(0, rows) for g in grads[1:5]]
        else:
            bucket_width = 0
            row_totals = (ctx.sparse and (ctx.defer_rows or not ctx.online)
                          and capacity_gradient_layout(*indices.shape, key.shape[0]) == "row")
            if row_totals:
                # Accumulate by physical row: scratch is O(B*C*W), independent of T.
                # ``rows`` keeps the selected unit IDs for deferred finalization.
                rows = unit_indices.reshape(-1)
                local = indices
                count = key.shape[0]
            elif ctx.defer_rows or (ctx.sparse and not ctx.online):
                rows = unit_indices.reshape(-1) if ctx.defer_rows else indices.reshape(-1)
                local = torch.arange(indices.numel(), device=x.device).reshape(indices.shape)
                count = indices.numel()
            elif ctx.sparse and ctx.online:
                rows, unit_local = torch.unique(unit_indices, sorted=True, return_inverse=True)
                if ctx.expanded:
                    offsets = torch.arange(ctx.unit_width, device=x.device, dtype=torch.long)
                    local = (unit_local.unsqueeze(-1) * ctx.unit_width + offsets).reshape(
                        indices.shape
                    ).contiguous()
                    count = rows.numel() * ctx.unit_width
                else:
                    local = unit_local
                    count = rows.numel()
            else:
                rows, local = indices, indices
                count = key.shape[0]
            # Usually already FP32; FP64 is retained for the numerical oracle.
            if ctx.online:
                ekc, ebc, erc = [v.to(x.dtype).contiguous() for v in (ek, eb, er)]
            else:
                ekc, ebc, erc = [x.new_empty(0) for _ in range(3)]
            if ctx.online and ctx.expanded:
                ekc_flat = ekc.reshape(x.shape[0], key.shape[0], key.shape[1])
                ebc_flat = ebc.reshape(x.shape[0], key.shape[0])
                erc_flat = erc.reshape(x.shape[0], key.shape[0])
            else:
                ekc_flat, ebc_flat, erc_flat = ekc, ebc, erc
            grads = _backward(x, key, logit, value, gain, indices, local, count, acts, old,
                              states, gout.to(x.dtype).contiguous(),
                              gfinal_flat.to(x.dtype).contiguous(),
                              ekc_flat, ebc_flat, erc_flat, ctx.sparse, ctx.online,
                              ctx.stable_slots, ctx.operand_mode)
        if ctx.online:
            for original, updated in zip((ek, eb, er), (ekc, ebc, erc)):
                if original.data_ptr() != updated.data_ptr():
                    original.copy_(updated)
        parameter_grads = []
        for i, shape in enumerate(shapes, 1):
            grad = grads[i]
            if ctx.defer_rows:
                if not ctx.grouped:
                    if row_totals:
                        grad = grad.reshape(shape)
                    else:
                        grad = grad.reshape(unit_indices.numel(), *shape[1:])
                parameter = ctx.row_parameters[i-1]
                slots = getattr(parameter, "_capacity_pending_rows", {})
                previous = slots.get(ctx.row_slot)
                generation = (x.new_zeros((), dtype=torch.int64) if previous is None
                              else previous["generation"])
                generation.add_(1)
                slots[ctx.row_slot] = {
                    "indices": rows, "values": grad, "generation": generation,
                    "consumed": 0 if previous is None else previous["consumed"],
                    "row_totals": row_totals,
                    "bucket_width": bucket_width if ctx.grouped else 0,
                }
                parameter._capacity_pending_rows = slots
                grad = None
            elif ctx.sparse and ctx.online:
                if not ctx.grouped:
                    grad = grad.reshape(rows.numel(), *shape[1:])
                grad = torch.sparse_coo_tensor(rows[None], grad.to(ctx.original_dtypes[i]), size=shape,
                                               device=grad.device, is_coalesced=True,
                                               check_invariants=False)
            elif ctx.sparse and row_totals:
                # The kernel already summed every selected event into its row.
                grad = grad.reshape(shape).to(ctx.original_dtypes[i])
            elif ctx.sparse:
                # Ordinary autograd exposes v4's dense parameter gradients only
                # here. Native scratch contains selected event contributions.
                grad = _row_reduce(rows, grad, key.shape[0]).reshape(shape)
                grad = grad.to(ctx.original_dtypes[i])
            else:
                grad = grad.reshape(shape).to(ctx.original_dtypes[i])
            parameter_grads.append(grad)
        return (grads[0].to(ctx.original_dtypes[0]), *parameter_grads,
                grads[5].to(ctx.original_dtypes[5]),
                None if ctx.online else grads[6].reshape(ctx.features_shape).to(ctx.original_dtypes[6]),
                None, None, None, None, None, None, None, None)


def capacity_scan(x, key, bias, retention_logit, value, gain, features, indices,
                  *, eligibility=None, sparse=False, stable_slots=False, bucketed=False):
    """Native scan with explicit row IDs, also usable by row-sharded execution.

    ``bucketed=True`` promises canonical routes: every token selects one whole
    contiguous bucket, ``indices[b,t,a] == indices[b,t,0] + a`` with
    ``indices[b,t,0] % A == 0``. CUDA BPTT then runs as grouped GEMMs.

    ``features`` is consumed in online mode and immutable in ordinary BPTT.
    Explicit sparse routes must be distinct, valid rows within each token.
    ``stable_slots=True`` additionally promises row IDs modulo A equal their
    slot; canonical contiguous geometric buckets satisfy this. CUDA uses row
    parallelism only under this explicit promise (or dense execution).
    """
    if x.ndim != 3 or key.ndim not in (2, 3) or x.shape[-1] != key.shape[-1]:
        raise ValueError("Capacity expects x[B,T,D] and key[C,D] or key[C,W,D]")
    expanded = key.ndim == 3
    if expanded and key.shape[1] < 1:
        raise ValueError("Capacity unit width must be positive")
    x = x.to(capacity_operand_dtype(x))
    c = key.shape[0]
    tail = (c, key.shape[1]) if expanded else (c,)
    tensors = (key, bias, retention_logit, value, gain, features, indices)
    if any(t.device != x.device for t in tensors):
        raise ValueError("Capacity inputs, parameters, indices and state must share a device")
    if features.shape != (x.shape[0], *tail) or bias.shape != tail or retention_logit.shape != tail:
        raise ValueError("Capacity row and recurrent state shapes disagree")
    if value.ndim != key.ndim or value.shape[:-1] != tail or gain.numel() != 1:
        raise ValueError("Capacity value/gain shapes disagree")
    if sparse and (indices.dtype != torch.long or indices.ndim != 3 or indices.shape[:2] != x.shape[:2]):
        raise ValueError("Capacity sparse indices must be int64 [B,T,A]")
    if sparse:
        if indices.shape[-1] < 1:
            raise ValueError("Capacity needs at least one selected row per token")
        torch._assert_async(((indices >= 0) & (indices < c)).all(), "Capacity row index out of range")
        if stable_slots or bucketed:
            slots = torch.arange(indices.shape[-1], device=indices.device)
            torch._assert_async((indices.remainder(indices.shape[-1]) == slots).all(),
                                "Capacity stable slots must retain each row's slot")
        if bucketed:
            torch._assert_async((indices - indices[..., :1] == slots).all(),
                                "Capacity bucketed routes must select one contiguous bucket")
    if eligibility is None:
        eligibility = tuple(x.new_empty(0) for _ in range(3))
        online = False
    else:
        online = True
        if tuple(t.shape for t in eligibility) != (
            (x.shape[0], *key.shape), (x.shape[0], *tail), (x.shape[0], *tail)
        ):
            raise ValueError("Capacity eligibility shapes disagree")
        if any(t.device != x.device for t in eligibility):
            raise ValueError("Capacity eligibility must share the input device")
    return _CapacityScan.apply(x, key, bias, retention_logit, value, gain, features,
                               indices.contiguous(), *eligibility, sparse, online, stable_slots,
                               bool(bucketed and sparse))


@torch.library.custom_op("dabsn::capacity_gated_forward", mutates_args={"features"})
def _gated_forward(x: Tensor, key: Tensor, gate: Tensor, bias: Tensor, logit: Tensor,
                   value: Tensor, gain: Tensor, features: Tensor, indices: Tensor,
                   sparse: bool, operand_mode: int,
                   act_mode: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    _CALLS[x.device.type] += 1
    with torch.autocast(device_type=x.device.type, enabled=False):
        return tuple(_load_cpu().gated_forward(
            x, key, gate, bias, logit, value, gain, features, indices, sparse, operand_mode, act_mode
        ))


@_gated_forward.register_fake
def _gated_forward_fake(x, key, gate, bias, logit, value, gain, features, indices,
                        sparse, operand_mode, act_mode):
    a = indices.shape[2] if sparse else key.shape[0]
    return (x.new_empty((*x.shape[:2], value.shape[1])), *(
        x.new_empty((*x.shape[:2], a)) for _ in range(5)))


@torch.library.custom_op("dabsn::capacity_gated_backward", mutates_args={"ek", "eg", "eb", "er"})
def _gated_backward(x: Tensor, key: Tensor, gate: Tensor, logit: Tensor, value: Tensor,
                    gain: Tensor, indices: Tensor, local: Tensor, rows: int, us: Tensor,
                    gs: Tensor, acts: Tensor, old: Tensor, states: Tensor, gout: Tensor,
                    gfinal: Tensor, ek: Tensor, eg: Tensor, eb: Tensor, er: Tensor,
                    sparse: bool, online: bool, operand_mode: int,
                    act_mode: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    with torch.autocast(device_type=x.device.type, enabled=False):
        return tuple(_load_cpu().gated_backward(
            x, key, gate, logit, value, gain, indices, local, rows, us, gs, acts, old, states,
            gout, gfinal, ek, eg, eb, er, sparse, online, operand_mode, act_mode
        ))


@_gated_backward.register_fake
def _gated_backward_fake(x, key, gate, logit, value, gain, indices, local, rows, us, gs,
                         acts, old, states, gout, gfinal, ek, eg, eb, er, sparse, online,
                         operand_mode, act_mode):
    return (torch.empty_like(x), x.new_empty((rows, key.shape[1])), x.new_empty((rows, gate.shape[1])),
            x.new_empty((rows,)), x.new_empty((rows,)), x.new_empty((rows, value.shape[1])),
            x.new_empty(()), x.new_empty((0,)) if online else torch.empty_like(gfinal))


@torch.library.custom_op("dabsn::capacity_grouped_gated_forward", mutates_args={"features"})
def _grouped_gated_forward(x: Tensor, key: Tensor, gate: Tensor, bias: Tensor, logit: Tensor,
                           value: Tensor, gain: Tensor, features: Tensor, indices: Tensor,
                           sparse: bool, operand_mode: int, unit_width: int = 1,
                           act_mode: int = 1) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    _CALLS[x.device.type] += 1
    with torch.autocast(device_type=x.device.type, enabled=False):
        if x.device.type == "cpu":
            return tuple(_load_cpu().grouped_gated_forward(
                x, key, gate, bias, logit, value, gain, features, indices, sparse, operand_mode,
                unit_width, act_mode
            ))
        from .capacity_triton import grouped_gated_forward
        return tuple(grouped_gated_forward(
            x, key, gate, bias, logit, value, gain, features, indices, sparse, operand_mode,
            unit_width=unit_width, act_mode=act_mode
        ))


@_grouped_gated_forward.register_fake
def _grouped_gated_forward_fake(x, key, gate, bias, logit, value, gain, features, indices,
                                sparse, operand_mode, unit_width=1, act_mode=1):
    a = indices.shape[2] * unit_width if sparse else key.shape[0]
    return (features.new_empty((*x.shape[:2], value.shape[1])), *(
        features.new_empty((*x.shape[:2], a)) for _ in range(5)))


@torch.library.custom_op("dabsn::capacity_grouped_gated_backward", mutates_args=())
def _grouped_gated_backward(x: Tensor, key: Tensor, gate: Tensor, logit: Tensor, value: Tensor,
                            gain: Tensor, indices: Tensor, us: Tensor, gs: Tensor, acts: Tensor,
                            old: Tensor, states: Tensor, gout: Tensor, gfinal: Tensor,
                            sparse: bool, operand_mode: int, unit_width: int = 1,
                            act_mode: int = 1) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    with torch.autocast(device_type=x.device.type, enabled=False):
        if x.device.type == "cpu":
            return tuple(_load_cpu().grouped_gated_backward(
                x, key, gate, logit, value, gain, indices, us, gs, acts, old, states, gout, gfinal,
                sparse, operand_mode, unit_width, act_mode
            ))
        from .capacity_triton import grouped_gated_backward
        return tuple(grouped_gated_backward(
            x, key, gate, logit, value, gain, indices, us, gs, acts, old, states, gout, gfinal,
            sparse, operand_mode, unit_width=unit_width, act_mode=act_mode
        ))


@_grouped_gated_backward.register_fake
def _grouped_gated_backward_fake(x, key, gate, logit, value, gain, indices, us, gs, acts, old,
                                 states, gout, gfinal, sparse, operand_mode, unit_width=1, act_mode=1):
    c = key.shape[0]
    return (states.new_empty(x.shape), states.new_empty((c, key.shape[1])),
            states.new_empty((c, gate.shape[1])), states.new_empty((c,)), states.new_empty((c,)),
            states.new_empty((c, value.shape[1])), states.new_empty(()), torch.empty_like(gfinal))


@torch.library.custom_op("dabsn::capacity_grouped_gated_online_backward", mutates_args={"ek", "eg", "eb", "er"})
def _grouped_gated_online_backward(x: Tensor, key: Tensor, gate: Tensor, logit: Tensor, value: Tensor,
                                   gain: Tensor, indices: Tensor, us: Tensor, gs: Tensor, acts: Tensor,
                                   old: Tensor, states: Tensor, gout: Tensor, ek: Tensor, eg: Tensor,
                                   eb: Tensor, er: Tensor, sparse: bool, operand_mode: int,
                                   unit_width: int = 1, act_mode: int = 1,
                                   unique_bases: Tensor | None = None,
                                   compact: bool = False) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    with torch.autocast(device_type=x.device.type, enabled=False):
        if x.device.type == "cpu":
            bases = indices.new_empty((0,)) if unique_bases is None else unique_bases
            return tuple(_load_cpu().grouped_gated_online_backward(
                x, key, gate, logit, value, gain, indices, us, gs, acts, old, states, gout,
                ek, eg, eb, er, sparse, operand_mode, unit_width, act_mode, bases, compact
            ))
        from .capacity_triton import grouped_gated_online_backward
        return tuple(grouped_gated_online_backward(
            x, key, gate, logit, value, gain, indices, us, gs, acts, old, states, gout,
            ek, eg, eb, er, sparse, operand_mode, unit_width=unit_width, act_mode=act_mode
        ))


@_grouped_gated_online_backward.register_fake
def _grouped_gated_online_backward_fake(x, key, gate, logit, value, gain, indices, us, gs, acts,
                                        old, states, gout, ek, eg, eb, er, sparse, operand_mode,
                                        unit_width=1, act_mode=1, unique_bases=None, compact=False):
    c = (unique_bases.shape[0] * acts.shape[2]) if (compact and unique_bases is not None) else key.shape[0]
    return (states.new_empty(x.shape), states.new_empty((c, key.shape[1])),
            states.new_empty((c, gate.shape[1])), states.new_empty((c,)), states.new_empty((c,)),
            states.new_empty((c, value.shape[1])), states.new_empty(()))


class _GatedCapacityScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, key, gate, bias, logit, value, gain, features, indices,
                ek, eg, eb, er, sparse, online, bucketed, act_mode):
        expanded = key.ndim == 3
        unit_count = int(key.shape[0])
        unit_width = int(key.shape[1]) if expanded else 1
        ctx.expanded = expanded
        ctx.unit_count = unit_count
        ctx.unit_width = unit_width
        ctx.act_mode = act_mode
        ctx.param_shapes = (tuple(key.shape), tuple(gate.shape), tuple(bias.shape),
                            tuple(logit.shape), tuple(value.shape))
        ctx.features_shape = tuple(features.shape)
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        ctx.operand_mode = 1 if x.dtype == torch.float16 else (2 if x.dtype == torch.bfloat16 else 0)
        ctx.original_dtypes = [v.dtype for v in (x, key, gate, bias, logit, value, gain, features)]
        xx = x.to(dtype).contiguous()
        kk, gt, bb, rr, vv, gg = [v.contiguous() if x.is_cuda or sparse else v.to(dtype).contiguous()
                                  for v in (key, gate, bias, logit, value, gain)]
        zz = features.contiguous() if x.is_cuda else features.to(dtype).contiguous()
        if not online:
            zz = zz.clone()
        if expanded:
            cw = unit_count * unit_width
            kk_flat = kk.reshape(cw, int(key.shape[2]))
            gt_flat = gt.reshape(cw, int(gate.shape[2]))
            bb_flat = bb.reshape(cw)
            rr_flat = rr.reshape(cw)
            vv_flat = vv.reshape(cw, int(value.shape[2]))
            zz_flat = zz.reshape(x.shape[0], cw)
        else:
            kk_flat, gt_flat, bb_flat, rr_flat, vv_flat, zz_flat = kk, gt, bb, rr, vv, zz
        from .capacity_triton import grouped_supported
        cpu_grouped = (
            xx.device.type == "cpu"
            and bool(bucketed and sparse)
            and indices.ndim == 3
            and indices.shape[2] > 0
            and kk_flat.shape[0] % (indices.shape[2] * unit_width) == 0
        )
        ctx.grouped = bool(cpu_grouped or ((bucketed or not sparse) and grouped_supported(xx, sparse, online)))
        if ctx.grouped:
            chan_indices = indices
            if ctx.operand_mode and x.is_cuda:
                xx = x.contiguous()
                kk_flat = kk_flat.to(x.dtype).contiguous()
                gt_flat = gt_flat.to(x.dtype).contiguous()
                vv_flat = vv_flat.to(x.dtype).contiguous()
            out, us, gs, acts, old, states = _grouped_gated_forward(
                xx, kk_flat, gt_flat, bb_flat, rr_flat, vv_flat, gg, zz_flat, indices,
                sparse, ctx.operand_mode, unit_width, act_mode
            )
        else:
            if expanded and sparse:
                offsets = torch.arange(unit_width, device=indices.device, dtype=torch.long)
                chan_indices = (indices.unsqueeze(-1) * unit_width + offsets).reshape(
                    x.shape[0], x.shape[1], indices.shape[2] * unit_width
                ).contiguous()
            else:
                chan_indices = indices
            out, us, gs, acts, old, states = _gated_forward(
                xx, kk_flat, gt_flat, bb_flat, rr_flat, vv_flat, gg, zz_flat,
                chan_indices, sparse, ctx.operand_mode, act_mode
            )
        if online:
            if features.data_ptr() != zz.data_ptr():
                features.copy_(zz)
            final = features.detach()
            ctx.mark_non_differentiable(final)
        else:
            final = zz.to(features.dtype)
        ctx.sparse, ctx.online = sparse, online
        ctx.defer_rows = bool(_DEFER_ROWS and sparse and online)
        if ctx.defer_rows:
            ctx.row_parameters = (key, gate, bias, logit, value)
            ctx.row_slot = _DEFER_SLOTS.get(id(key), 0)
            _DEFER_SLOTS[id(key)] = ctx.row_slot + 1
        ctx.save_for_backward(xx, kk_flat, gt_flat, rr_flat, vv_flat, gg, indices, chan_indices,
                              us, gs, acts, old, states, ek, eg, eb, er)
        ctx.set_materialize_grads(False)
        return out.to(x.dtype), final

    @staticmethod
    def backward(ctx, gout, gfinal):
        (x, key, gate, logit, value, gain, unit_indices, indices, us, gs, acts, old, states,
         ek, eg, eb, er) = ctx.saved_tensors
        shapes = ctx.param_shapes
        if gout is None:
            gout = states.new_zeros((*x.shape[:2], value.shape[1]))
        if gfinal is None:
            gfinal_flat = (states.new_zeros((x.shape[0], key.shape[0]))
                           if not ctx.online else states.new_empty(0))
        else:
            gfinal_flat = gfinal.reshape(x.shape[0], key.shape[0]) if not ctx.online else gfinal
        if ctx.grouped and not ctx.online:
            gout_in = gout.contiguous() if x.is_cuda else gout.to(states.dtype).contiguous()
            grads = _grouped_gated_backward(
                x, key, gate, logit, value, gain, unit_indices, us, gs, acts, old, states,
                gout_in, gfinal_flat.to(states.dtype).contiguous(),
                ctx.sparse, ctx.operand_mode, ctx.unit_width, ctx.act_mode
            )
            dtypes = ctx.original_dtypes
            return (grads[0].to(dtypes[0]),
                    grads[1].reshape(shapes[0]).to(dtypes[1]),
                    grads[2].reshape(shapes[1]).to(dtypes[2]),
                    grads[3].reshape(shapes[2]).to(dtypes[3]),
                    grads[4].reshape(shapes[3]).to(dtypes[4]),
                    grads[5].reshape(shapes[4]).to(dtypes[5]),
                    grads[6].to(dtypes[6]),
                    grads[7].reshape(ctx.features_shape).to(dtypes[7]),
                    None, None, None, None, None, None, None, None, None)
        if ctx.grouped:
            ekc, egc, ebc, erc = [v.to(states.dtype).contiguous() for v in (ek, eg, eb, er)]
            if ctx.expanded:
                ekc_flat = ekc.reshape(x.shape[0], key.shape[0], key.shape[1])
                egc_flat = egc.reshape(x.shape[0], gate.shape[0], gate.shape[1])
                ebc_flat = ebc.reshape(x.shape[0], key.shape[0])
                erc_flat = erc.reshape(x.shape[0], key.shape[0])
            else:
                ekc_flat, egc_flat, ebc_flat, erc_flat = ekc, egc, ebc, erc
            gout_in = gout.contiguous() if x.is_cuda else gout.to(states.dtype).contiguous()
            row_totals = bool(ctx.sparse and ctx.defer_rows)
            rows = unit_indices[..., 0].reshape(-1) if ctx.sparse else unit_indices
            bucket_width = unit_indices.shape[-1] if ctx.sparse else 0
            cpu_compact = bool(x.device.type == "cpu" and ctx.sparse and not ctx.defer_rows)
            unique_bases = torch.unique(rows, sorted=True) if cpu_compact else None
            grads = list(_grouped_gated_online_backward(
                x, key, gate, logit, value, gain, unit_indices, us, gs, acts, old, states,
                gout_in, ekc_flat, egc_flat, ebc_flat, erc_flat,
                ctx.sparse, ctx.operand_mode, ctx.unit_width, ctx.act_mode,
                unique_bases, cpu_compact
            ))
            grads.append(states.new_empty(0))
            if cpu_compact:
                assert unique_bases is not None
                rows = _bucket_rows(unique_bases, bucket_width)
                grads[1:6] = [g.reshape(rows.numel(), *shape[1:]) for g, shape in zip(grads[1:6], shapes)]
            else:
                grads[1:6] = [g.reshape(shape) for g, shape in zip(grads[1:6], shapes)]
                if ctx.sparse and not ctx.defer_rows:
                    rows = _bucket_rows(torch.unique(rows, sorted=True), bucket_width)
                    grads[1:6] = [g.index_select(0, rows) for g in grads[1:6]]
        else:
            bucket_width = 0
            row_totals = (ctx.sparse and (ctx.defer_rows or not ctx.online)
                          and capacity_gradient_layout(*indices.shape, key.shape[0]) == "row")
            if row_totals:
                rows = unit_indices.reshape(-1)
                local = indices
                count = key.shape[0]
            elif ctx.defer_rows or (ctx.sparse and not ctx.online):
                rows = unit_indices.reshape(-1) if ctx.defer_rows else indices.reshape(-1)
                local = torch.arange(indices.numel(), device=x.device).reshape(indices.shape)
                count = indices.numel()
            elif ctx.sparse and ctx.online:
                rows, unit_local = torch.unique(unit_indices, sorted=True, return_inverse=True)
                if ctx.expanded:
                    offsets = torch.arange(ctx.unit_width, device=x.device, dtype=torch.long)
                    local = (unit_local.unsqueeze(-1) * ctx.unit_width + offsets).reshape(
                        indices.shape
                    ).contiguous()
                    count = rows.numel() * ctx.unit_width
                else:
                    local = unit_local
                    count = rows.numel()
            else:
                rows, local = indices, indices
                count = key.shape[0]
            if ctx.online:
                ekc, egc, ebc, erc = [v.to(x.dtype).contiguous() for v in (ek, eg, eb, er)]
            else:
                ekc, egc, ebc, erc = [x.new_empty(0) for _ in range(4)]
            if ctx.online and ctx.expanded:
                ekc_flat = ekc.reshape(x.shape[0], key.shape[0], key.shape[1])
                egc_flat = egc.reshape(x.shape[0], gate.shape[0], gate.shape[1])
                ebc_flat = ebc.reshape(x.shape[0], key.shape[0])
                erc_flat = erc.reshape(x.shape[0], key.shape[0])
            else:
                ekc_flat, egc_flat, ebc_flat, erc_flat = ekc, egc, ebc, erc
            grads = _gated_backward(
                x, key, gate, logit, value, gain, indices, local, count, us, gs, acts, old, states,
                gout.to(x.dtype).contiguous(), gfinal_flat.to(x.dtype).contiguous(),
                ekc_flat, egc_flat, ebc_flat, erc_flat, ctx.sparse, ctx.online,
                ctx.operand_mode, ctx.act_mode
            )
        if ctx.online:
            for original, updated in zip((ek, eg, eb, er), (ekc, egc, ebc, erc)):
                if original.data_ptr() != updated.data_ptr():
                    original.copy_(updated)
        parameter_grads = []
        for i, shape in enumerate(shapes, 1):
            grad = grads[i]
            if ctx.defer_rows:
                if not ctx.grouped:
                    if row_totals:
                        grad = grad.reshape(shape)
                    else:
                        grad = grad.reshape(unit_indices.numel(), *shape[1:])
                parameter = ctx.row_parameters[i - 1]
                slots = getattr(parameter, "_capacity_pending_rows", {})
                previous = slots.get(ctx.row_slot)
                generation = (x.new_zeros((), dtype=torch.int64) if previous is None
                              else previous["generation"])
                generation.add_(1)
                slots[ctx.row_slot] = {
                    "indices": rows, "values": grad, "generation": generation,
                    "consumed": 0 if previous is None else previous["consumed"],
                    "row_totals": row_totals,
                    "bucket_width": bucket_width if ctx.grouped else 0,
                }
                parameter._capacity_pending_rows = slots
                grad = None
            elif ctx.sparse and ctx.online:
                if not ctx.grouped:
                    grad = grad.reshape(rows.numel(), *shape[1:])
                grad = torch.sparse_coo_tensor(rows[None], grad.to(ctx.original_dtypes[i]), size=shape,
                                               device=grad.device, is_coalesced=True,
                                               check_invariants=False)
            elif ctx.sparse and row_totals:
                grad = grad.reshape(shape).to(ctx.original_dtypes[i])
            elif ctx.sparse:
                grad = _row_reduce(rows, grad, key.shape[0]).reshape(shape)
                grad = grad.to(ctx.original_dtypes[i])
            else:
                grad = grad.reshape(shape).to(ctx.original_dtypes[i])
            parameter_grads.append(grad)
        return (grads[0].to(ctx.original_dtypes[0]), *parameter_grads,
                grads[6].to(ctx.original_dtypes[6]),
                None if ctx.online else grads[7].reshape(ctx.features_shape).to(ctx.original_dtypes[7]),
                None, None, None, None, None, None, None, None, None)


def capacity_gated_scan(x, key, gate, bias, retention_logit, value, gain, features, indices,
                        *, activation="swiglu", eligibility=None, sparse=False, bucketed=False):
    """Native gated scan (SwiGLU / bounded_gate), FP32 first-class."""
    act_mode = 1 if activation == "swiglu" else (2 if activation == "bounded_gate" else 0)
    if act_mode == 0:
        raise ValueError(f"unsupported gated activation {activation!r}")
    if x.ndim != 3 or key.ndim not in (2, 3) or x.shape[-1] != key.shape[-1] or gate.shape != key.shape:
        raise ValueError("Capacity gated expects x[B,T,D] and matching key/gate shapes")
    expanded = key.ndim == 3
    if expanded and key.shape[1] < 1:
        raise ValueError("Capacity unit width must be positive")
    x = x.to(capacity_operand_dtype(x))
    c = key.shape[0]
    tail = (c, key.shape[1]) if expanded else (c,)
    tensors = (key, gate, bias, retention_logit, value, gain, features, indices)
    if any(t.device != x.device for t in tensors):
        raise ValueError("Capacity inputs, parameters, indices and state must share a device")
    if features.shape != (x.shape[0], *tail) or bias.shape != tail or retention_logit.shape != tail:
        raise ValueError("Capacity row and recurrent state shapes disagree")
    if value.ndim != key.ndim or value.shape[:-1] != tail or gain.numel() != 1:
        raise ValueError("Capacity value/gain shapes disagree")
    if sparse and (indices.dtype != torch.long or indices.ndim != 3 or indices.shape[:2] != x.shape[:2]):
        raise ValueError("Capacity sparse indices must be int64 [B,T,A]")
    if sparse:
        if indices.shape[-1] < 1:
            raise ValueError("Capacity needs at least one selected row per token")
        torch._assert_async(((indices >= 0) & (indices < c)).all(), "Capacity row index out of range")
        if bucketed:
            slots = torch.arange(indices.shape[-1], device=indices.device)
            torch._assert_async((indices.remainder(indices.shape[-1]) == slots).all(),
                                "Capacity stable slots must retain each row's slot")
            torch._assert_async((indices - indices[..., :1] == slots).all(),
                                "Capacity bucketed routes must select one contiguous bucket")
    if eligibility is None:
        eligibility = tuple(x.new_empty(0) for _ in range(4))
        online = False
    else:
        online = True
        if tuple(t.shape for t in eligibility) != (
            (x.shape[0], *key.shape), (x.shape[0], *gate.shape),
            (x.shape[0], *tail), (x.shape[0], *tail)
        ):
            raise ValueError("Capacity gated eligibility shapes disagree")
        if any(t.device != x.device for t in eligibility):
            raise ValueError("Capacity eligibility must share the input device")
    if x.is_cuda and sparse and not bucketed:
        raise ValueError("CUDA gated Capacity requires canonical bucketed routes")
    return _GatedCapacityScan.apply(x, key, gate, bias, retention_logit, value, gain, features,
                                    indices.contiguous(), *eligibility, sparse, online,
                                    bool(bucketed and sparse), act_mode)
