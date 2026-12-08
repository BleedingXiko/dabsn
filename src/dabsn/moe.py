"""Native dropless sparse mixture-of-experts component."""

from __future__ import annotations

import functools
import math
from typing import NamedTuple, Sequence, cast

import torch
import torch.distributed as torch_dist
import torch.nn as nn
from torch import Tensor

from .components import ComponentOutput
from .kernels.grouped_gemm import fused_relu2
from .ops import expert_counts, stable_expert_permutation, weighted_scatter_add

VALID_EXPERT_BACKENDS = ("auto", "grouped", "bmm", "reference")


@functools.lru_cache(maxsize=None)
def _probe_grouped_mm(
    device_type: str,
    device_index: int | None,
    dtype: torch.dtype,
) -> tuple[bool, str | None]:
    """Probe whether this PyTorch runtime executes ``torch._grouped_mm`` on ``(device, dtype)``.

    Checking only dispatch-key registration is insufficient: for example, PyTorch 2.8
    registers a CUDA kernel that raises at runtime on compute capability < 9.0 (such as
    Ampere A40 sm_86). Running a tiny eager probe once per ``(device, dtype)`` catches
    architecture, runtime, and dtype rejections cleanly before training.
    """
    if not hasattr(torch, "_grouped_mm"):
        return False, "torch._grouped_mm is not available in this PyTorch build"
    if device_type == "meta":
        if dtype == torch.bfloat16:
            return True, None
        return False, f"meta torch._grouped_mm requires bfloat16, got {dtype}"
    if device_type not in {"cpu", "cuda"}:
        return False, f"torch._grouped_mm is unsupported on device type {device_type!r}"
    if device_type == "cuda":
        if not torch.cuda.is_available():
            return False, "CUDA is not available"
        device = torch.device("cuda", 0 if device_index is None else int(device_index))
    else:
        device = torch.device("cpu")
    try:
        with torch.no_grad():
            a = torch.zeros((2, 16), device=device, dtype=dtype)
            b = torch.zeros((1, 16, 16), device=device, dtype=dtype)
            offs = torch.tensor([2], device=device, dtype=torch.int32)
            torch._grouped_mm(a, b, offs=offs, out_dtype=dtype)
        return True, None
    except Exception as exc:
        return False, str(exc)


def _has_grouped_mm(
    device_type: str,
    device_index: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> bool:
    """Backward-compatible boolean wrapper over ``_probe_grouped_mm``."""
    return _probe_grouped_mm(device_type, device_index, dtype)[0]


def _is_fake_or_meta(tensor: Tensor) -> bool:
    if tensor.is_meta:
        return True
    try:
        from torch._subclasses.fake_tensor import is_fake

        return bool(is_fake(tensor))
    except Exception:
        return False

class RouterOutput(NamedTuple):
    expert_indices: Tensor
    expert_weights: Tensor
    balance_loss: Tensor
    probabilities: Tensor


class DroplessDispatch(NamedTuple):
    sorted_inputs: Tensor
    sorted_experts: Tensor
    sorted_items: Tensor
    sorted_weights: Tensor
    counts: Tensor
    offsets: Tensor
    assignments: Tensor


class SwitchTopKRouter(nn.Module):
    """Top-k softmax router with an explicit Switch-style balance term."""

    def __init__(
        self,
        hidden_dim: int,
        experts: int,
        top_k: int,
        *,
        balance_coefficient: float = 1.0,
    ) -> None:
        super().__init__()
        if not 1 <= int(top_k) <= int(experts):
            raise ValueError("top_k must be between one and experts")
        self.hidden_dim = int(hidden_dim)
        self.experts = int(experts)
        self.top_k = int(top_k)
        if float(balance_coefficient) < 0:
            raise ValueError("balance_coefficient must be non-negative")
        self.balance_coefficient = float(balance_coefficient)
        self.proj = nn.Linear(self.hidden_dim, self.experts, bias=False)
        nn.init.normal_(self.proj.weight, mean=0.0, std=self.hidden_dim**-0.5)

    def forward(self, inputs: Tensor) -> RouterOutput:
        logits = self.proj(inputs)
        probabilities = torch.softmax(logits.float(), dim=-1)
        selected_probabilities, indices = torch.topk(probabilities, self.top_k, dim=-1, sorted=True)
        weights = selected_probabilities / selected_probabilities.sum(
            dim=-1, keepdim=True
        ).clamp_min(torch.finfo(selected_probabilities.dtype).tiny)
        assignment_share = expert_counts(indices, self.experts).float() / indices.numel()
        probability_share = probabilities.mean(dim=0)
        balance = (
            self.balance_coefficient
            * self.experts
            * torch.sum(assignment_share * probability_share)
        )
        return RouterOutput(indices, weights.to(inputs.dtype), balance, probabilities)


class AuxLossFreeTopKRouter(nn.Module):
    """Top-k router whose per-expert selection bias updates after real steps."""

    def __init__(
        self,
        hidden_dim: int,
        experts: int,
        top_k: int,
        *,
        bias_update_rate: float = 1.0e-3,
    ) -> None:
        super().__init__()
        if not 1 <= int(top_k) <= int(experts):
            raise ValueError("top_k must be between one and experts")
        if float(bias_update_rate) <= 0:
            raise ValueError("bias_update_rate must be positive")
        self.hidden_dim = int(hidden_dim)
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.bias_update_rate = float(bias_update_rate)
        self.proj = nn.Linear(self.hidden_dim, self.experts, bias=False)
        nn.init.normal_(self.proj.weight, mean=0.0, std=self.hidden_dim**-0.5)
        self.selection_bias: Tensor
        self._pending_counts: Tensor
        self.register_buffer("selection_bias", torch.zeros(self.experts))
        self.register_buffer("_pending_counts", torch.zeros(self.experts))
        self.process_group: object | None = None

    def forward(self, inputs: Tensor) -> RouterOutput:
        logits = self.proj(inputs)
        probabilities = torch.softmax(logits.float(), dim=-1)
        selection_logits = logits.float() + self.selection_bias
        indices = torch.topk(selection_logits, self.top_k, dim=-1, sorted=True).indices
        selected = torch.gather(probabilities, 1, indices)
        weights = selected / selected.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(selected.dtype).tiny
        )
        counts = expert_counts(indices, self.experts).float()
        self._pending_counts.add_(counts.detach())
        # The router deliberately contributes no optimization loss. The fixed
        # zero keeps the graph's declared result arity identical across policies.
        balance = logits.new_zeros((), dtype=torch.float32)
        return RouterOutput(indices, weights.to(inputs.dtype), balance, probabilities)

    @torch.no_grad()
    def post_optimizer_step(self) -> None:
        if torch_dist.is_available() and torch_dist.is_initialized():
            torch_dist.all_reduce(
                self._pending_counts,
                op=torch_dist.ReduceOp.SUM,
                group=self.process_group,
            )
        total = self._pending_counts.sum()
        target = total / self.experts
        direction = torch.sign(target - self._pending_counts)
        self.selection_bias.add_(direction * self.bias_update_rate)
        self._pending_counts.zero_()


def dropless_dispatch(
    inputs: Tensor,
    expert_indices: Tensor,
    expert_weights: Tensor,
    experts: int,
) -> DroplessDispatch:
    """Create exactly ``N*K`` stable assignments and contiguous expert ranges."""

    if inputs.dim() != 2:
        raise ValueError("dropless dispatch inputs must be [N, H]")
    if expert_indices.shape != expert_weights.shape or expert_indices.dim() != 2:
        raise ValueError("router indices and weights must have the same [N, K] shape")
    if expert_indices.shape[0] != inputs.shape[0]:
        raise ValueError("router item count does not match inputs")
    n, k = expert_indices.shape
    assignments = torch.arange(n, device=inputs.device).repeat_interleave(k)
    flat_experts = expert_indices.reshape(-1)
    flat_weights = expert_weights.reshape(-1)
    order, counts, offsets = stable_expert_permutation(expert_indices, int(experts))
    sorted_experts = flat_experts.index_select(0, order)
    sorted_items = assignments.index_select(0, order)
    sorted_weights = flat_weights.index_select(0, order)
    sorted_inputs = inputs.index_select(0, sorted_items)
    if sorted_inputs.shape[0] != n * k:
        raise RuntimeError("dropless dispatch violated exact N*K assignment conservation")
    return DroplessDispatch(
        sorted_inputs,
        sorted_experts,
        sorted_items,
        sorted_weights,
        counts,
        offsets,
        assignments,
    )


class GenericExpertGroup(nn.Module):
    """Architecture-neutral execution of arbitrary same-shape expert modules."""

    def __init__(self, experts: Sequence[nn.Module]) -> None:
        super().__init__()
        if not experts:
            raise ValueError("GenericExpertGroup requires at least one expert")
        self.experts = nn.ModuleList(experts)
        self._last_expert_backend: str | None = None

    @property
    def last_backend(self) -> str | None:
        return self._last_expert_backend

    def forward_dispatched(
        self, inputs: Tensor, expert_ids: Tensor, offsets: Tensor | None = None
    ) -> Tensor:
        if offsets is not None:
            bounds = [int(v) for v in offsets.tolist()]
            if (
                len(bounds) == len(self.experts) + 1
                and bounds[0] == 0
                and bounds[-1] == inputs.shape[0]
            ):
                chunks: list[Tensor] = []
                for expert_index, expert in enumerate(self.experts):
                    start, stop = bounds[expert_index], bounds[expert_index + 1]
                    if stop <= start:
                        continue
                    routed = inputs[start:stop]
                    values = expert(routed)
                    if values.shape != routed.shape:
                        raise ValueError(
                            f"expert {expert_index} changed routed item shape from "
                            f"{tuple(routed.shape)} to {tuple(values.shape)}"
                        )
                    chunks.append(values.to(inputs.dtype))
                self._last_expert_backend = "generic_contiguous"
                if not chunks:
                    return inputs.new_empty(inputs.shape)
                if len(chunks) == 1:
                    return chunks[0]
                return torch.cat(chunks, dim=0)

        output = torch.zeros_like(inputs)
        for expert_index, expert in enumerate(self.experts):
            positions = torch.nonzero(expert_ids == expert_index, as_tuple=False).flatten()
            if positions.numel() == 0:
                continue
            routed = inputs.index_select(0, positions)
            values = expert(routed)
            if values.shape != routed.shape:
                raise ValueError(
                    f"expert {expert_index} changed routed item shape from "
                    f"{tuple(routed.shape)} to {tuple(values.shape)}"
                )
            # An expert is arbitrary user code and under autocast it will return
            # the autocast dtype while the routed items are still the master
            # dtype. Every expert's result lands in one buffer, so the group --
            # not the expert -- owns that conversion. This is the same contract
            # the grouped MLP path keeps with its own `.to(inputs.dtype)`.
            output.index_copy_(0, positions, values.to(output.dtype))
        self._last_expert_backend = "generic_indexed"
        return output

    def __len__(self) -> int:
        return len(self.experts)


class ReLU2MLPExpertGroup(nn.Module):
    """Grouped ReLU-squared MLP experts with runtime-aware backend dispatch.

    Supported backends:
    - ``"auto"``: selects native ``torch._grouped_mm`` when supported by the
      installed runtime, device, dtype, and tensor layout; otherwise uses
      bucketed ``torch.bmm`` when expert offsets are available; falls back to
      the deterministic ``"reference"`` path otherwise.
    - ``"grouped"``: native ``torch._grouped_mm`` (casts operands at the GEMM
      boundary when required while preserving master parameter precision).
      Fails loudly if unsupported.
    - ``"bmm"``: bucketed ``torch.bmm`` batching active experts with similar
      token counts and bounded padding waste. Works in FP32, FP16, BF16, and
      FP64 across all GPU architectures and CPU.
    - ``"reference"``: deterministic per-expert loop (correctness oracle).
    """

    def __init__(
        self,
        experts: int,
        hidden_dim: int,
        inner_dim: int,
        *,
        zero_output: bool = False,
        accumulation_dtype: torch.dtype = torch.float32,
        backend: str = "auto",
        max_pad_ratio: float = 1.5,
    ) -> None:
        super().__init__()
        if min(int(experts), int(hidden_dim), int(inner_dim)) <= 0:
            raise ValueError("experts, hidden_dim, and inner_dim must be positive")
        self.experts = int(experts)
        self.hidden_dim = int(hidden_dim)
        self.inner_dim = int(inner_dim)
        self.accumulation_dtype = accumulation_dtype
        if backend not in VALID_EXPERT_BACKENDS:
            raise ValueError(
                f"expert backend must be one of {VALID_EXPERT_BACKENDS}, got {backend!r}"
            )
        if float(max_pad_ratio) < 1.0:
            raise ValueError("max_pad_ratio must be >= 1.0")
        self.backend = backend
        self.max_pad_ratio = float(max_pad_ratio)
        self._last_expert_backend: str | None = None
        self._last_bmm_buckets: int = 0
        self._last_bmm_pad_ratio: float = 1.0
        # Native grouped-MM layout is [expert, input, output].
        self.w1 = nn.Parameter(torch.empty(self.experts, self.hidden_dim, self.inner_dim))
        self.w2 = nn.Parameter(torch.empty(self.experts, self.inner_dim, self.hidden_dim))
        nn.init.normal_(self.w1, mean=0.0, std=0.02)
        if zero_output:
            nn.init.zeros_(self.w2)
        else:
            nn.init.normal_(self.w2, mean=0.0, std=0.02)

    @property
    def last_backend(self) -> str | None:
        return self._last_expert_backend

    def _resolve_compute_dtype(
        self,
        device_type: str,
        input_dtype: torch.dtype,
    ) -> torch.dtype:
        if device_type == "cuda" and torch.is_autocast_enabled("cuda"):
            return torch.get_autocast_dtype("cuda")
        if device_type == "cpu" and torch.is_autocast_enabled("cpu"):
            return torch.get_autocast_dtype("cpu")
        return input_dtype

    def _grouped_check(
        self,
        device: torch.device,
        compute_dtype: torch.dtype,
        *,
        is_fake_or_meta: bool = False,
        inputs: Tensor | None = None,
        offsets: Tensor | None = None,
        require_offsets: bool = True,
        strict_auto: bool = False,
    ) -> tuple[bool, str | None]:
        if require_offsets and offsets is None:
            return False, "grouped expert execution requires expert offsets"
        if compute_dtype not in {torch.float32, torch.float16, torch.bfloat16}:
            return False, f"grouped expert execution does not support dtype {compute_dtype}"
        if strict_auto and compute_dtype != torch.bfloat16:
            return False, f"auto grouped selection requires bfloat16, got {compute_dtype}"
        if device.type == "cuda" and compute_dtype != torch.bfloat16:
            return False, f"CUDA grouped_mm requires bfloat16, got {compute_dtype}"
        elem_size = torch.tensor([], dtype=compute_dtype).element_size()
        if (self.hidden_dim * elem_size) % 16 != 0 or (self.inner_dim * elem_size) % 16 != 0:
            return (
                False,
                "grouped expert execution requires 16-byte aligned hidden_dim and inner_dim "
                f"(hidden_dim={self.hidden_dim}, inner_dim={self.inner_dim}, dtype={compute_dtype})",
            )
        if inputs is not None and inputs.dtype == compute_dtype:
            if (inputs.stride(-2) * elem_size) % 16 != 0:
                return False, "grouped expert execution requires 16-byte aligned input row stride"
        if self.w1.dtype == compute_dtype:
            if (self.w1.stride(-2) * elem_size) % 16 != 0:
                return False, "grouped expert execution requires 16-byte aligned w1 stride"
        if self.w2.dtype == compute_dtype:
            if (self.w2.stride(-2) * elem_size) % 16 != 0:
                return False, "grouped expert execution requires 16-byte aligned w2 stride"
        if is_fake_or_meta:
            if compute_dtype != torch.bfloat16:
                return False, f"meta/fake grouped_mm requires bfloat16, got {compute_dtype}"
            return True, None
        return _probe_grouped_mm(device.type, device.index, compute_dtype)

    def _grouped_runnable(self, inputs: Tensor, offsets: Tensor | None) -> bool:
        """Whether native ``torch._grouped_mm`` can run for ``inputs`` and ``offsets``."""
        compute_dtype = self._resolve_compute_dtype(inputs.device.type, inputs.dtype)
        ok, _ = self._grouped_check(
            inputs.device,
            compute_dtype,
            is_fake_or_meta=_is_fake_or_meta(inputs),
            inputs=inputs,
            offsets=offsets,
            require_offsets=True,
            strict_auto=False,
        )
        return ok

    def _grouped_supported(self, inputs: Tensor, offsets: Tensor | None) -> bool:
        """Whether ``backend='auto'`` may select native ``torch._grouped_mm``."""
        compute_dtype = self._resolve_compute_dtype(inputs.device.type, inputs.dtype)
        ok, _ = self._grouped_check(
            inputs.device,
            compute_dtype,
            is_fake_or_meta=_is_fake_or_meta(inputs),
            inputs=inputs,
            offsets=offsets,
            require_offsets=True,
            strict_auto=True,
        )
        return ok

    def validate_backend(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> str:
        """Validate the configured backend before training and return the resolved backend."""
        resolved_device = self.w1.device if device is None else torch.device(device)
        base_dtype = self.w1.dtype if dtype is None else dtype
        compute_dtype = self._resolve_compute_dtype(resolved_device.type, base_dtype)
        is_meta = resolved_device.type == "meta"
        if self.backend == "grouped":
            ok, reason = self._grouped_check(
                resolved_device,
                compute_dtype,
                is_fake_or_meta=is_meta,
                require_offsets=False,
                strict_auto=False,
            )
            if not ok:
                raise RuntimeError(
                    f"grouped expert execution is unsupported ({reason}); "
                    "select backend='reference', backend='bmm', or backend='auto'"
                )
            return "grouped"
        if self.backend == "bmm":
            if compute_dtype not in {torch.float32, torch.float16, torch.bfloat16, torch.float64}:
                raise RuntimeError(
                    f"bmm expert execution does not support dtype {compute_dtype}; "
                    "select backend='reference'"
                )
            return "bmm"
        if self.backend == "reference":
            return "reference"
        ok, _ = self._grouped_check(
            resolved_device,
            compute_dtype,
            is_fake_or_meta=is_meta,
            require_offsets=False,
            strict_auto=True,
        )
        if ok:
            return "grouped"
        if compute_dtype in {torch.float32, torch.float16, torch.bfloat16, torch.float64}:
            return "bmm"
        return "reference"

    def forward_expert(self, expert: int, inputs: Tensor) -> Tensor:
        compute = inputs.to(self.accumulation_dtype)
        hidden = compute @ self.w1[expert].to(self.accumulation_dtype)
        hidden = fused_relu2(hidden)
        output = hidden @ self.w2[expert].to(self.accumulation_dtype)
        return output.to(inputs.dtype)

    def forward_grouped(self, inputs: Tensor, offsets: Tensor) -> Tensor:
        compute_dtype = self._resolve_compute_dtype(inputs.device.type, inputs.dtype)
        a = inputs.to(compute_dtype)
        if not a.is_contiguous():
            a = a.contiguous()
        w1 = self.w1.to(compute_dtype)
        if not w1.is_contiguous():
            w1 = w1.contiguous()
        w2 = self.w2.to(compute_dtype)
        if not w2.is_contiguous():
            w2 = w2.contiguous()
        ends = offsets[1:].to(dtype=torch.int32)
        # CUDA grouped GEMM requires its output to match the activation dtype
        # on supported low-precision kernels; keep both GEMMs on that contract.
        output_dtype = compute_dtype if inputs.is_cuda else self.accumulation_dtype
        first = torch._grouped_mm(
            a,
            w1,
            offs=ends,
            out_dtype=output_dtype,
        )
        hidden = fused_relu2(first).to(compute_dtype)
        output = torch._grouped_mm(
            hidden,
            w2,
            offs=ends,
            out_dtype=output_dtype,
        )
        self._last_expert_backend = "grouped"
        return output.to(inputs.dtype)

    def _plan_bmm_buckets(
        self, offsets: Tensor
    ) -> list[list[tuple[int, int, int]]]:
        """Group active experts with similar token counts into padded BMM buckets.

        Each bucket is a list of ``(expert_index, start_row, token_count)`` sorted
        by ``expert_index``, with ``max_count <= ceil(min_count * max_pad_ratio)``
        so padding overhead is strictly bounded even under skewed routing.
        """
        bounds = [int(v) for v in offsets.tolist()]
        active: list[tuple[int, int, int]] = []
        for expert in range(self.experts):
            start, stop = bounds[expert], bounds[expert + 1]
            count = stop - start
            if count > 0:
                active.append((expert, start, count))
        if not active:
            return []
        active.sort(key=lambda item: item[2])
        buckets: list[list[tuple[int, int, int]]] = []
        current: list[tuple[int, int, int]] = [active[0]]
        min_count = active[0][2]
        limit = max(min_count, math.ceil(min_count * self.max_pad_ratio))
        for item in active[1:]:
            if item[2] <= limit:
                current.append(item)
            else:
                current.sort(key=lambda entry: entry[0])
                buckets.append(current)
                current = [item]
                min_count = item[2]
                limit = max(min_count, math.ceil(min_count * self.max_pad_ratio))
        current.sort(key=lambda entry: entry[0])
        buckets.append(current)
        return buckets

    def forward_bmm(self, inputs: Tensor, offsets: Tensor) -> Tensor:
        """Execute active experts in bounded-padding ``torch.bmm`` buckets."""
        if inputs.shape[0] == 0:
            self._last_expert_backend = "bmm"
            self._last_bmm_buckets = 0
            self._last_bmm_pad_ratio = 1.0
            return inputs.new_empty((0, self.hidden_dim))

        compute_dtype = self._resolve_compute_dtype(inputs.device.type, inputs.dtype)
        if inputs.is_cuda:
            from .kernels.grouped_gemm import (
                triton_grouped_mm_supported,
                triton_grouped_relu2_mlp,
            )

            if triton_grouped_mm_supported(inputs, compute_dtype):
                out = triton_grouped_relu2_mlp(inputs, self.w1, self.w2, offsets, compute_dtype)
                self._last_expert_backend = "bmm"
                self._last_bmm_buckets = 1
                self._last_bmm_pad_ratio = 1.0
                return out
        buckets = self._plan_bmm_buckets(offsets)
        if not buckets:
            self._last_expert_backend = "bmm"
            self._last_bmm_buckets = 0
            self._last_bmm_pad_ratio = 1.0
            return torch.zeros_like(inputs)

        device = inputs.device
        total_active = 0
        total_padded = 0
        output = inputs.new_zeros((inputs.shape[0], self.hidden_dim), dtype=inputs.dtype)
        single_bucket = len(buckets) == 1

        for bucket in buckets:
            k = len(bucket)
            if k == 1:
                expert, start, count = bucket[0]
                stop = start + count
                total_active += count
                total_padded += count
                rows = inputs[start:stop].to(compute_dtype)
                hidden = fused_relu2(rows @ self.w1[expert].to(compute_dtype))
                vals = (hidden @ self.w2[expert].to(compute_dtype)).to(inputs.dtype)
                if single_bucket and start == 0 and stop == inputs.shape[0]:
                    self._last_expert_backend = "bmm"
                    self._last_bmm_buckets = 1
                    self._last_bmm_pad_ratio = 1.0
                    return vals
                idx = torch.arange(start, stop, device=device, dtype=torch.long)
                output.index_copy_(0, idx, vals)
                continue

            pad_len = max(count for _, _, count in bucket)
            bucket_tokens = sum(count for _, _, count in bucket)
            total_active += bucket_tokens
            total_padded += k * pad_len

            all_in_order = k == self.experts and all(
                bucket[i][0] == i for i in range(k)
            )
            if all_in_order:
                w1_b = self.w1.to(compute_dtype)
                w2_b = self.w2.to(compute_dtype)
            else:
                expert_ids_t = torch.tensor(
                    [expert for expert, _, _ in bucket],
                    device=device,
                    dtype=torch.long,
                )
                w1_b = self.w1.index_select(0, expert_ids_t).to(compute_dtype)
                w2_b = self.w2.index_select(0, expert_ids_t).to(compute_dtype)

            uniform = all(count == pad_len for _, _, count in bucket)
            contiguous = uniform and all(
                bucket[i][1] + pad_len == bucket[i + 1][1] for i in range(k - 1)
            )
            if contiguous:
                first_start = bucket[0][1]
                last_stop = first_start + k * pad_len
                padded = (
                    inputs[first_start:last_stop]
                    .to(compute_dtype)
                    .reshape(k, pad_len, self.hidden_dim)
                )
                hidden = fused_relu2(torch.bmm(padded, w1_b))
                out_vals = torch.bmm(hidden, w2_b).reshape(k * pad_len, self.hidden_dim).to(inputs.dtype)
                if single_bucket and first_start == 0 and last_stop == inputs.shape[0]:
                    self._last_expert_backend = "bmm"
                    self._last_bmm_buckets = 1
                    self._last_bmm_pad_ratio = 1.0
                    return out_vals
                idx = torch.arange(first_start, last_stop, device=device, dtype=torch.long)
                output.index_copy_(0, idx, out_vals)
                continue

            lengths = torch.tensor(
                [count for _, _, count in bucket], device=device, dtype=torch.long
            )
            starts_t = torch.tensor(
                [start for _, start, _ in bucket], device=device, dtype=torch.long
            )
            slot_ids = torch.repeat_interleave(
                torch.arange(k, device=device, dtype=torch.long), lengths
            )
            bucket_offs = torch.cumsum(lengths, 0) - lengths
            intra = torch.arange(bucket_tokens, device=device, dtype=torch.long) - torch.repeat_interleave(
                bucket_offs, lengths
            )
            src_indices = torch.repeat_interleave(starts_t, lengths) + intra
            dst_indices = slot_ids * pad_len + intra

            gathered = inputs.index_select(0, src_indices).to(compute_dtype)
            padded = (
                inputs.new_zeros((k * pad_len, self.hidden_dim), dtype=compute_dtype)
                .index_copy(0, dst_indices, gathered)
                .view(k, pad_len, self.hidden_dim)
            )
            hidden = fused_relu2(torch.bmm(padded, w1_b))
            out_padded = torch.bmm(hidden, w2_b)
            unpacked = (
                out_padded.view(k * pad_len, self.hidden_dim)
                .index_select(0, dst_indices)
                .to(inputs.dtype)
            )
            output.index_copy_(0, src_indices, unpacked)

        self._last_expert_backend = "bmm"
        self._last_bmm_buckets = len(buckets)
        self._last_bmm_pad_ratio = total_padded / max(1, total_active)
        return output

    def forward_reference(self, inputs: Tensor, expert_ids: Tensor) -> Tensor:
        output = torch.zeros_like(inputs)
        for expert in range(self.experts):
            positions = torch.nonzero(expert_ids == expert, as_tuple=False).flatten()
            if positions.numel() == 0:
                continue
            values = self.forward_expert(expert, inputs.index_select(0, positions))
            output.index_copy_(0, positions, values)
        self._last_expert_backend = "reference"
        return output

    def forward_dispatched(
        self, inputs: Tensor, expert_ids: Tensor, offsets: Tensor | None = None
    ) -> Tensor:
        compute_dtype = self._resolve_compute_dtype(inputs.device.type, inputs.dtype)
        is_fake = _is_fake_or_meta(inputs)

        if self.backend == "grouped":
            if offsets is None:
                raise ValueError("grouped expert execution requires expert offsets")
            ok, reason = self._grouped_check(
                inputs.device,
                compute_dtype,
                is_fake_or_meta=is_fake,
                inputs=inputs,
                offsets=offsets,
                require_offsets=True,
                strict_auto=False,
            )
            if not ok:
                raise RuntimeError(
                    f"grouped expert execution is unsupported ({reason}); "
                    "select backend='reference' or backend='bmm' explicitly"
                )
            return self.forward_grouped(inputs, offsets)

        if self.backend == "bmm":
            if offsets is None:
                raise ValueError("bmm expert execution requires expert offsets")
            if compute_dtype not in {torch.float32, torch.float16, torch.bfloat16, torch.float64}:
                raise RuntimeError(
                    f"bmm expert execution does not support dtype {compute_dtype}; "
                    "select backend='reference' explicitly"
                )
            return self.forward_bmm(inputs, offsets)

        if self.backend == "reference":
            return self.forward_reference(inputs, expert_ids)

        # backend == "auto": grouped -> bmm -> reference
        if offsets is not None:
            ok, _ = self._grouped_check(
                inputs.device,
                compute_dtype,
                is_fake_or_meta=is_fake,
                inputs=inputs,
                offsets=offsets,
                require_offsets=True,
                strict_auto=True,
            )
            if ok:
                return self.forward_grouped(inputs, offsets)
            if compute_dtype in {torch.float32, torch.float16, torch.bfloat16, torch.float64}:
                return self.forward_bmm(inputs, offsets)
        return self.forward_reference(inputs, expert_ids)

    def __len__(self) -> int:
        return self.experts


class ExpertParallelExpertGroup(nn.Module):
    """Shard an ordinary expert group evenly and exchange assignments by rank.

    The wrapper is deliberately architecture-neutral: the local group may be a
    grouped MLP implementation, a generic collection, or another conforming
    expert group.  Every input assignment is returned in its original order.
    Variable all-to-all split sizes make this path incompatible with CUDA graph
    capture unless a separately proven static communication plan is supplied.
    """

    def __init__(
        self,
        local_group: GenericExpertGroup | ReLU2MLPExpertGroup,
        *,
        process_group=None,
        world_size: int | None = None,
        rank: int | None = None,
    ) -> None:
        super().__init__()
        self.local_group = local_group
        if process_group is None and torch_dist.is_initialized():
            process_group = torch_dist.group.WORLD
        self.process_group = process_group
        if world_size is None:
            if not torch_dist.is_initialized():
                raise RuntimeError("expert parallelism requires an initialized process group")
            world_size = torch_dist.get_world_size(process_group)
        if rank is None:
            if int(world_size) == 1 and not torch_dist.is_initialized():
                rank = 0
            else:
                rank = torch_dist.get_rank(process_group)
        if int(world_size) <= 0 or not 0 <= int(rank) < int(world_size):
            raise ValueError("invalid expert-parallel rank/world size")
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.local_experts = len(local_group)
        self.experts = self.local_experts * self.world_size

    def __len__(self) -> int:
        return self.experts

    @property
    def last_backend(self) -> str | None:
        return getattr(self.local_group, "last_backend", None)

    def validate_backend(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> str | None:
        validator = getattr(self.local_group, "validate_backend", None)
        if validator is None:
            return None
        return validator(device=device, dtype=dtype)

    def forward_dispatched(
        self,
        inputs: Tensor,
        expert_ids: Tensor,
        offsets: Tensor | None = None,
    ) -> Tensor:
        if expert_ids.dim() != 1 or expert_ids.shape[0] != inputs.shape[0]:
            raise ValueError("expert-parallel IDs must be one per dispatched input")
        if inputs.numel() == 0:
            return torch.empty_like(inputs)
        torch._assert_async(
            ((expert_ids >= 0) & (expert_ids < self.experts)).all(),
            "expert-parallel ID is outside the global expert range",
        )
        if self.world_size == 1:
            local_order = torch.argsort(expert_ids, stable=True)
            local_inverse = torch.empty_like(local_order)
            local_inverse.scatter_(
                0,
                local_order,
                torch.arange(local_order.numel(), device=local_order.device),
            )
            sorted_ids = expert_ids.index_select(0, local_order)
            local_offsets = torch.cat(
                [
                    sorted_ids.new_zeros(1),
                    torch.bincount(sorted_ids, minlength=self.local_experts).cumsum(0),
                ]
            )
            sorted_outputs = self.local_group.forward_dispatched(
                inputs.index_select(0, local_order), sorted_ids, local_offsets
            )
            return sorted_outputs.index_select(0, local_inverse)

        from torch.distributed import _functional_collectives as collectives

        destination = torch.div(
            expert_ids,
            self.local_experts,
            rounding_mode="floor",
        )
        order = torch.argsort(destination, stable=True)
        inverse = torch.empty_like(order)
        inverse.scatter_(0, order, torch.arange(order.numel(), device=order.device))
        send_inputs = inputs.index_select(0, order).contiguous()
        send_local_ids = torch.remainder(
            expert_ids.index_select(0, order), self.local_experts
        ).contiguous()
        send_counts = torch.bincount(destination, minlength=self.world_size).to(torch.int64)
        receive_counts = collectives.all_to_all_single(
            send_counts,
            None,
            None,
            self.process_group,
        )
        input_splits = [int(value) for value in send_counts.tolist()]
        output_splits = [int(value) for value in receive_counts.tolist()]
        # The plain collective only gained autograd support in newer Torch.
        # Floating payloads need the explicit differentiable variant on 2.6–2.10;
        # integer counts and routing IDs above/below remain ordinary exchanges.
        received_inputs = collectives.all_to_all_single_autograd(
            send_inputs,
            output_splits,
            input_splits,
            self.process_group,
        )
        received_ids = collectives.all_to_all_single(
            send_local_ids,
            output_splits,
            input_splits,
            self.process_group,
        )

        local_order = torch.argsort(received_ids, stable=True)
        local_inverse = torch.empty_like(local_order)
        local_inverse.scatter_(
            0,
            local_order,
            torch.arange(local_order.numel(), device=local_order.device),
        )
        sorted_local_ids = received_ids.index_select(0, local_order)
        local_counts = torch.bincount(sorted_local_ids, minlength=self.local_experts)
        local_offsets = torch.cat([local_counts.new_zeros(1), local_counts.cumsum(0)])
        sorted_outputs = self.local_group.forward_dispatched(
            received_inputs.index_select(0, local_order),
            sorted_local_ids,
            local_offsets,
        )
        received_outputs = sorted_outputs.index_select(0, local_inverse)
        returned = collectives.all_to_all_single_autograd(
            received_outputs,
            input_splits,
            output_splits,
            self.process_group,
        )
        return returned.index_select(0, inverse)


ROUTER_REPORT_NAMES = (
    "expert_counts",
    "expert_shares",
    "balance_entropy",
    "cold_experts",
    "busiest_share",
    "quietest_share",
    "selected_confidence",
    "output_norm_differentiation",
    "assignment_count",
    "drop_count",
)


class SparseMoEComponent(nn.Module):
    """Dropless sparse MoE over independently routed complete H-worlds."""

    def __init__(
        self,
        hidden_dim: int,
        router: nn.Module,
        expert_group: GenericExpertGroup | ReLU2MLPExpertGroup,
        *,
        residual: bool = False,
        normalization: nn.Module | None = None,
        routing_granularity: str = "individual_h",
    ) -> None:
        super().__init__()
        if routing_granularity != "individual_h":
            raise ValueError(
                "the built-in MoE supports explicit individual_h routing; "
                "structure-native routing belongs to a provider declaring that contract"
            )
        self.hidden_dim = int(hidden_dim)
        self.router = router
        self.expert_group: GenericExpertGroup | ReLU2MLPExpertGroup | ExpertParallelExpertGroup = (
            expert_group
        )
        self.experts = len(expert_group)
        self.residual = bool(residual)
        self.normalization = normalization if normalization is not None else nn.Identity()
        self.routing_granularity = routing_granularity
        self._expert_parallel_gradient_hooks: list[object] = []
        if getattr(router, "experts", None) != self.experts:
            raise ValueError("router and expert group disagree on expert count")

    def _compute(self, value: Tensor, *, compute_reports: bool = True) -> ComponentOutput:
        if value.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"SparseMoEComponent expected H={self.hidden_dim}, received {value.shape[-1]}"
            )
        original_shape = value.shape
        residual_items = value.reshape(-1, self.hidden_dim)
        items = self.normalization(residual_items)
        routed = self.router(items)
        dispatch = dropless_dispatch(
            items,
            routed.expert_indices,
            routed.expert_weights,
            self.experts,
        )
        expert_values = self.expert_group.forward_dispatched(
            dispatch.sorted_inputs, dispatch.sorted_experts, dispatch.offsets
        )
        combined = weighted_scatter_add(
            expert_values,
            dispatch.sorted_items,
            dispatch.sorted_weights,
            items.shape[0],
        )
        if self.residual:
            combined = residual_items + combined

        if not compute_reports:
            return ComponentOutput(
                combined.reshape(original_shape),
                (routed.balance_loss,),
                (),
                (),
            )

        with torch.no_grad():
            counts = dispatch.counts
            shares = counts.float() / counts.sum().clamp_min(1)
            nonzero = shares.clamp_min(torch.finfo(shares.dtype).tiny)
            entropy = (
                shares.new_ones(())
                if self.experts == 1
                else -(shares * nonzero.log()).sum() / math.log(self.experts)
            )
            cold = (counts == 0).sum()
            selected_confidence = torch.gather(
                routed.probabilities, 1, routed.expert_indices
            ).mean()
            norms = expert_values.detach().float().norm(dim=-1)
            norm_sums = torch.zeros(self.experts, device=value.device).index_add_(
                0, dispatch.sorted_experts, norms
            )
            norm_means = norm_sums / counts.clamp_min(1)
            differentiation = norm_means.std(unbiased=False) / norm_means.mean().clamp_min(
                torch.finfo(norm_means.dtype).tiny
            )
            reports = (
                counts,
                shares,
                entropy,
                cold,
                shares.max(),
                shares.min(),
                selected_confidence,
                differentiation,
                counts.sum(),
                counts.new_zeros(()),
            )
        return ComponentOutput(
            combined.reshape(original_shape),
            (routed.balance_loss,),
            reports,
            (),
        )

    def forward(self, value: Tensor, *, with_terms: bool = False):
        result = self._compute(value, compute_reports=with_terms)
        return result if with_terms else cast(Tensor, result.value)

    def forward_with_terms(self, value: Tensor) -> ComponentOutput:
        return self._compute(value)

    def post_optimizer_step(self) -> None:
        action = getattr(self.router, "post_optimizer_step", None)
        if action is not None:
            action()

    @property
    def last_backend(self) -> str | None:
        return getattr(self.expert_group, "last_backend", None)

    def validate_backend(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> str | None:
        validator = getattr(self.expert_group, "validate_backend", None)
        if validator is None:
            return None
        return validator(device=device, dtype=dtype)


__all__ = [
    "AuxLossFreeTopKRouter",
    "DroplessDispatch",
    "ExpertParallelExpertGroup",
    "GenericExpertGroup",
    "ROUTER_REPORT_NAMES",
    "ReLU2MLPExpertGroup",
    "RouterOutput",
    "SparseMoEComponent",
    "SwitchTopKRouter",
    "dropless_dispatch",
]
