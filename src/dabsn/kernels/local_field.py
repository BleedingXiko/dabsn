"""Triton gather/scatter for adapter-side 2D local field patches."""

from __future__ import annotations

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

_GATHER_HITS = 0
_GATHER_FALLBACKS = 0
_CPU_NATIVE_ENABLED = False
_CPU_NATIVE_REQUIRED = False
_CPU_GATHER_HITS = 0


def enable_native_cpu_local_field(*, required: bool = False) -> bool:
    """Enable the C++/OpenMP local-field gather for CPU tensors."""

    global _CPU_NATIVE_ENABLED, _CPU_NATIVE_REQUIRED
    from .cpu import _load_ext

    extension = _load_ext(required=required)
    _CPU_NATIVE_ENABLED = extension is not None
    _CPU_NATIVE_REQUIRED = bool(required)
    return _CPU_NATIVE_ENABLED


def local_field_gather_stats() -> dict[str, object]:
    return {
        "triton_available": bool(_HAS_TRITON),
        "cpu_native_enabled": bool(_CPU_NATIVE_ENABLED),
        "cpu_hits": int(_CPU_GATHER_HITS),
        "hits": int(_GATHER_HITS),
        "fallbacks": int(_GATHER_FALLBACKS),
        "import_error": (None if _TRITON_IMPORT_ERROR is None else repr(_TRITON_IMPORT_ERROR)),
    }


if _HAS_TRITON:

    @triton.jit
    def _local_field_gather_fwd(x, patch, out, total, cells, patch_cells, k, d,
                                BLOCK: tl.constexpr):
        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < total
        feature = offsets % d
        item = offsets // d
        neighbor = item % k
        cell = (item // k) % patch_cells
        batch = item // (k * patch_cells)
        source = tl.load(patch + cell * k + neighbor, mask=mask, other=0)
        source = tl.where(source < 0, source + cells, source)
        valid = (source >= 0) & (source < cells)
        tl.device_assert(~mask | valid, "local-field patch cell is out of range")
        values = tl.load(x + (batch * cells + source) * d + feature,
                         mask=mask & valid, other=0)
        tl.store(out + offsets, values, mask=mask)


@on_tensor_device
def _cuda_local_field_gather(inputs: Tensor, patch: Tensor) -> Tensor:
    if inputs.dim() != 3 or patch.dim() != 2:
        raise ValueError("expected inputs [B,N,D] and patch [M,K]")
    if patch.device != inputs.device or patch.dtype not in (torch.int32, torch.int64):
        raise ValueError("local-field patch must contain integer indices on the input device")
    batch, cells, dim = inputs.shape
    patch_cells, neighbors = patch.shape
    total = batch * patch_cells * neighbors * dim
    output = inputs.new_empty((batch, patch_cells, neighbors, dim))
    if total:
        block = 256
        _local_field_gather_fwd[(triton.cdiv(total, block),)](
            inputs.contiguous(), patch.contiguous(), output, total, cells, patch_cells, neighbors,
            dim, BLOCK=block, debug=True,
        )
    return output


class _LocalFieldGatherCPU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs: Tensor, patch: Tensor) -> Tensor:
        from .cpu import _load_ext

        extension = _load_ext(required=_CPU_NATIVE_REQUIRED)
        if extension is None:
            raise RuntimeError("native CPU local-field gather is unavailable")
        contiguous_inputs = inputs.float().contiguous()
        contiguous_patch = patch.to(device="cpu", dtype=torch.long).contiguous()
        ctx.save_for_backward(contiguous_patch)
        ctx.cells = int(inputs.shape[1])
        ctx.input_dtype = inputs.dtype
        return extension.local_field_gather_cpu(contiguous_inputs, contiguous_patch).to(
            inputs.dtype
        )

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        from .cpu import _load_ext

        (patch,) = ctx.saved_tensors
        extension = _load_ext(required=True)
        grad = extension.local_field_gather_bwd_cpu(grad_out.float().contiguous(), patch, ctx.cells)
        return grad.to(ctx.input_dtype), None


@torch.library.custom_op("dabsn::local_field_gather", mutates_args=())
def _local_field_gather_op(inputs: Tensor, patch: Tensor) -> Tensor:
    if _HAS_TRITON and inputs.is_cuda:
        return _cuda_local_field_gather(inputs, patch)
    if _CPU_NATIVE_ENABLED and not inputs.is_cuda:
        return _LocalFieldGatherCPU.apply(inputs, patch)
    return inputs[:, patch]


@_local_field_gather_op.register_fake
def _local_field_gather_fake(inputs: Tensor, patch: Tensor) -> Tensor:
    if inputs.dim() != 3 or patch.dim() != 2:
        raise ValueError("expected inputs [B,N,D] and patch [M,K]")
    return inputs.new_empty((inputs.shape[0], patch.shape[0], patch.shape[1], inputs.shape[2]))


def _local_field_gather_setup(ctx, inputs, output) -> None:
    values, patch = inputs
    ctx.save_for_backward(patch)
    ctx.cells = values.shape[1]


def _local_field_gather_registered_backward(ctx, grad_out: Tensor):
    (patch,) = ctx.saved_tensors
    batch, patch_cells, neighbors, dim = grad_out.shape
    grad_inputs = grad_out.new_zeros((batch, ctx.cells, dim))
    patch = torch.where(patch < 0, patch + ctx.cells, patch).long()
    indices = patch.reshape(1, patch_cells * neighbors, 1).expand(batch, -1, dim)
    grad_inputs.scatter_add_(1, indices, grad_out.reshape(batch, -1, dim))
    return grad_inputs, None


torch.library.register_autograd(
    _local_field_gather_op,
    _local_field_gather_registered_backward,
    setup_context=_local_field_gather_setup,
)


@torch.library.register_vmap(_local_field_gather_op)
def _local_field_gather_vmap(info, in_dims, inputs, patch):
    input_dim, patch_dim = in_dims
    outputs = []
    for index in range(info.batch_size):
        selected_inputs = inputs if input_dim is None else inputs.movedim(input_dim, 0)[index]
        selected_patch = patch if patch_dim is None else patch.movedim(patch_dim, 0)[index]
        outputs.append(_local_field_gather_op(selected_inputs, selected_patch))
    return torch.stack(outputs), 0


def local_field_gather(inputs: Tensor, patch: Tensor) -> tuple[Tensor, str]:
    """Gather ``inputs[:, patch]`` with an explicit backend label."""

    global _GATHER_HITS, _GATHER_FALLBACKS, _CPU_GATHER_HITS
    if _HAS_TRITON and inputs.is_cuda:
        _GATHER_HITS += 1
        return (
            _local_field_gather_op(inputs, patch),
            "triton_patch_gather_then_shared_core",
        )
    if _CPU_NATIVE_ENABLED and not inputs.is_cuda:
        _CPU_GATHER_HITS += 1
        return (
            _local_field_gather_op(inputs, patch),
            "cpu_native_cpp_patch_gather_then_shared_core",
        )
    _GATHER_FALLBACKS += 1
    return _local_field_gather_op(inputs, patch), "torch_indexing_then_shared_core"
