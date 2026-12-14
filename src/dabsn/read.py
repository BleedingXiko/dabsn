"""Canonical admitted, permanent, induction, and long-memory read."""

from __future__ import annotations

import os
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake


def _token_read_selected(expression: Tensor, write: Tensor, geometry: str) -> bool:
    """Whether the CUDA read takes the fused per-token path (bank addressed in-kernel)."""
    env = "DABSN_TRAIN_READ_BACKEND" if torch.is_grad_enabled() else "DABSN_INFER_READ_BACKEND"
    if os.environ.get(env, "fused").lower() != "fused":
        return False
    from .kernels.read_chunked import chunked_read_supported
    from .kernels.read_flash import token_read_supported

    # FP32 operands at wide H over long banks: the chunked-GEMM read (reached
    # through the compact path) is the faster exact read there.
    if chunked_read_supported(expression, write, geometry=geometry):
        return False
    return token_read_supported(expression, write)


def _bank_read_selected(
    expression: Tensor, bank_write: Tensor, *, static_width: bool = False, partial: bool = False
) -> bool:
    """Whether the CUDA query-bank read takes the fused bank path (rows addressed
    in-kernel) rather than the chunked read; ``static_width`` banks (the
    fixed-capacity online bank, graphed decode) follow the same rule."""
    env = "DABSN_TRAIN_READ_BACKEND" if torch.is_grad_enabled() else "DABSN_INFER_READ_BACKEND"
    if os.environ.get(env, "fused").lower() != "fused":
        return False
    from .kernels.read_chunked import chunked_read_supported
    from .kernels.read_flash import bank_read_supported

    # A static-width bank while a CUDA graph captures takes the chunked read
    # too: without the host-synced column bounds it reads the full static
    # width (unfilled slots are invalid: zero weight), and its key/value
    # gradients cover every column -- a superset the fixed bank's write op cuts
    # back to the chunk's rows. Measured: the fused kernels' IEEE FP32 path at
    # long banks was the graphed online step's bottleneck.
    del static_width
    if chunked_read_supported(expression, bank_write, abi="bank", partial=partial):
        return False
    return bank_read_supported(expression, bank_write)


def _sync_free_width(batch: int, rows: int, hidden: int) -> bool:
    """Shape-only rule: take the full static bank width instead of a host sync.

    Full width visits exactly the tiles the compacted width does (entries past
    the admitted count are invalid and skipped by the loop bounds), so results
    are unchanged; it costs only backward scratch rows proportional to the full
    width. Below this element budget that scratch is small and the sync -- a
    pipeline stall per layer -- is the larger cost.
    """
    budget = int(os.environ.get("DABSN_READ_STATIC_WIDTH_MAX", str(1 << 24)))
    return int(batch) * int(rows) * int(hidden) <= budget


def _compiling() -> bool:
    return torch.compiler.is_compiling()


def _parameter(value: float) -> nn.Parameter:
    return nn.Parameter(torch.full((1,), float(value)))


def _stream_is_capturing() -> bool:
    """True only while a CUDA graph is actively being captured on the current
    stream. Unlike ``_cuda_native_enabled`` (set for the whole GPU session),
    this is the narrow window in which a host sync such as ``.item()`` is
    illegal -- so it is the correct gate for forcing a static, sync-free bank
    width. Returns False on CPU or when CUDA graphs are unavailable.
    """
    # Dynamo cannot trace `is_current_stream_capturing` -- it is a torch.* op
    # returning a bool, which has no place in an FX graph -- so asking during
    # tracing turns a whole-graph compile into a hard failure. The answer during
    # tracing is False regardless: Dynamo is symbolically walking the function,
    # not recording a stream, and Inductor's own cudagraph handling does not go
    # through this probe. Short-circuiting keeps the module compilable without
    # changing what it decides at runtime.
    if torch.compiler.is_compiling():
        return False
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # pragma: no cover - very old / exotic CUDA builds
        return False



def _bank_read_by_rows(
    query: Tensor, cocktail: Tensor, bank_write: Tensor, bank_cocktail: Tensor,
    bank_kba: Tensor, scale: Tensor, bank_idx: Tensor, rel_pos: Tensor, bank_valid: Tensor,
    short_gain: Tensor, pad_gain: Tensor, induct_gain: Tensor, cocktail_gain: Tensor,
) -> Tensor:
    """The seq three-way read of normalized ``query`` rows against bank rows
    ``bank_idx`` (relative positions ``rel_pos``), computed without gathering
    the bank: scores against the raw rows divided by their norms (``F.normalize``
    clamps at 1e-12), the three masked softmaxes on [B, Q, N], and the value and
    next-value sums as ONE product of row coefficients with the raw bank. Same
    equation as the dense admitted read (rows with no eligible entry read 0)."""
    dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    batch, rows, _ = query.shape
    stored = bank_write.shape[1]
    w = bank_write.to(dtype)
    inverse = w.norm(dim=-1).clamp_min(1.0e-12).reciprocal()
    raw = torch.bmm(query.to(dtype), w.transpose(1, 2)) * inverse.unsqueeze(1)
    index = bank_idx.unsqueeze(1).expand(-1, rows, -1)
    raw = raw.gather(2, index)
    kb = bank_kba.to(dtype).gather(1, bank_idx)
    ck = bank_cocktail.to(dtype).gather(1, bank_idx.unsqueeze(-1).expand(-1, -1, 4))
    short = raw * scale.to(dtype) + kb.unsqueeze(1)
    perm = short + torch.bmm(cocktail.to(dtype), ck.transpose(1, 2)) * cocktail_gain.to(dtype)
    t = torch.arange(rows, device=query.device).view(1, rows, 1)
    pos = rel_pos.unsqueeze(1)
    valid = bank_valid.unsqueeze(1)
    allow = valid & (pos <= t)
    induct = valid & (pos < t)

    def weights(scores: Tensor, mask: Tensor) -> Tensor:
        eligible = mask.any(dim=-1, keepdim=True)
        masked = scores.masked_fill(~mask, float("-inf")).masked_fill(~eligible, 0.0)
        return torch.where(eligible, torch.softmax(masked, dim=-1), torch.zeros_like(scores))

    sg, pg, ig = (g.to(dtype) for g in (short_gain, pad_gain, induct_gain))
    coef = torch.zeros((batch, rows, stored), device=query.device, dtype=dtype)
    coef.scatter_add_(2, index, sg * weights(short, allow) + pg * weights(perm, allow))
    following = (bank_idx + 1).clamp(max=stored - 1).unsqueeze(1).expand(-1, rows, -1)
    coef.scatter_add_(2, following, ig * weights(short, induct))
    return torch.bmm(coef, w).to(query.dtype)


class _LinearOfCat3(torch.autograd.Function):
    """Exact ``F.linear(cat([p0, p1, p2], -1), weight, bias)`` via 3-slice addmm,
    avoiding the ``[B, T, 3H]`` concatenation allocation, copy, and autograd save."""

    @staticmethod
    def forward(ctx, p0: Tensor, p1: Tensor, p2: Tensor, weight: Tensor, bias: Tensor | None):
        op_dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else weight.dtype
        )
        q0 = p0 if p0.dtype == op_dtype else p0.to(op_dtype)
        q1 = p1 if p1.dtype == op_dtype else p1.to(op_dtype)
        q2 = p2 if p2.dtype == op_dtype else p2.to(op_dtype)
        w = weight if weight.dtype == op_dtype else weight.to(op_dtype)
        d0, d1, d2 = int(q0.shape[-1]), int(q1.shape[-1]), int(q2.shape[-1])
        m = q0.numel() // max(1, d0)
        q0_2d = q0.reshape(m, d0)
        q1_2d = q1.reshape(m, d1)
        q2_2d = q2.reshape(m, d2)
        w0, w1, w2 = w[:, :d0], w[:, d0 : d0 + d1], w[:, d0 + d1 :]
        out = torch.mm(q0_2d, w0.t())
        out.addmm_(q1_2d, w1.t())
        out.addmm_(q2_2d, w2.t())
        if bias is not None:
            out.add_(bias if bias.dtype == op_dtype else bias.to(op_dtype))
        ctx.save_for_backward(q0, q1, q2, w)
        ctx.orig_dtypes = (p0.dtype, p1.dtype, p2.dtype, weight.dtype, None if bias is None else bias.dtype)
        ctx.has_bias = bias is not None
        return out.reshape(*p0.shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        q0, q1, q2, w = ctx.saved_tensors
        dt0, dt1, dt2, dtw, dtb = ctx.orig_dtypes
        d0, d1, d2 = int(q0.shape[-1]), int(q1.shape[-1]), int(q2.shape[-1])
        m = q0.numel() // max(1, d0)
        go = (grad_out if grad_out.dtype == w.dtype else grad_out.to(w.dtype)).reshape(m, w.shape[0])
        w0, w1, w2 = w[:, :d0], w[:, d0 : d0 + d1], w[:, d0 + d1 :]
        dp0 = torch.mm(go, w0).reshape(q0.shape).to(dt0) if ctx.needs_input_grad[0] else None
        dp1 = torch.mm(go, w1).reshape(q1.shape).to(dt1) if ctx.needs_input_grad[1] else None
        dp2 = torch.mm(go, w2).reshape(q2.shape).to(dt2) if ctx.needs_input_grad[2] else None
        dw = None
        if ctx.needs_input_grad[3]:
            dw = torch.empty_like(w)
            gt = go.t()
            torch.mm(gt, q0.reshape(m, d0), out=dw[:, :d0])
            torch.mm(gt, q1.reshape(m, d1), out=dw[:, d0 : d0 + d1])
            torch.mm(gt, q2.reshape(m, d2), out=dw[:, d0 + d1 :])
            if dw.dtype != dtw:
                dw = dw.to(dtw)
        db = go.sum(0).to(dtb) if (ctx.has_bias and ctx.needs_input_grad[4]) else None
        return dp0, dp1, dp2, dw, db


def _linear_of_cat(linear: nn.Linear, parts: list[Tensor]) -> Tensor:
    """``linear(cat(parts, -1))``. Under autocast the concatenation is formed in
    autocast's operand dtype: the cast is elementwise, so cat(cast(x)) is
    cast(cat(x)) exactly -- the same GEMM operand, result and gradients --
    without the FP32 concatenation and its separate cast."""
    if (
        len(parts) == 3
        and parts[0].is_cuda
        and not torch.compiler.is_compiling()
        and type(linear) is nn.Linear
        and not linear._forward_pre_hooks
        and not linear._forward_hooks
        and not linear._backward_hooks
        and type(linear.weight) is nn.Parameter
        and not hasattr(linear.weight, "_local_tensor")
        and parts[0].numel() // max(1, int(parts[0].shape[-1])) >= 256
    ):
        return _LinearOfCat3.apply(parts[0], parts[1], parts[2], linear.weight, linear.bias)
    device = parts[0].device.type
    if torch.is_autocast_enabled(device):
        dtype = torch.get_autocast_dtype(device)
        if dtype in (torch.bfloat16, torch.float16) and all(
            p.dtype in (torch.float32, dtype) for p in parts
        ):
            parts = [p if p.dtype == dtype else p.to(dtype) for p in parts]
    return linear(torch.cat(parts, dim=-1))


def _tag_mean(tape: Tensor) -> Tensor:
    """Mean over the hidden axis of a tag tape. A broadcast (stride-0) hidden
    axis holds H copies of one value -- carried memory stores each entry's tag
    mean and widens it as a view -- so that value is the mean: read it instead
    of reducing N x H copies on every query (bitwise the stored mean, which
    the H-copy reduction reproduces only to rounding)."""
    if tape.dim() and tape.shape[-1] and tape.stride(-1) == 0:
        return tape[..., 0]
    return tape.mean(dim=-1)


def _admitted_order(member: Tensor, score_dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    if member.is_cuda and os.environ.get("DABSN_READ_PARTITION", "auto") != "0":
        from .kernels.read_chunk_glue import admitted_order

        return admitted_order(member)
    return member.sum(dim=1), torch.argsort(
        member.to(score_dtype), dim=1, descending=True, stable=True
    )


class _AdmittedReadParameters(nn.Module):
    """Parameters shared by the canonical three-way admitted read."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.log_temp = _parameter(0.0)
        self.p_gain = _parameter(1.0)
        self.novelty_gain = _parameter(0.5)
        self.null_bias = _parameter(-2.0)
        self.out = nn.Linear(hidden_dim * 3, hidden_dim)
        self.adm_p_gain = _parameter(1.0)
        self.adm_novelty_gain = _parameter(0.5)
        self.adm_saturation_gain = _parameter(0.5)
        self.adm_energy_gain = _parameter(0.25)
        self.adm_bias = _parameter(-2.0)

    def admission(
        self,
        novelty: Tensor,
        plasticity: Tensor,
        energy: Tensor,
        saturation: Tensor,
    ) -> Tensor:
        hidden = plasticity.shape[-1]
        return self.admission_from_means(
            torch.log1p(_tag_mean(plasticity) * hidden),
            _tag_mean(novelty),
            _tag_mean(energy),
            _tag_mean(saturation),
        )

    def admission_from_means(
        self,
        log_plasticity: Tensor,
        novelty_mean: Tensor,
        energy_mean: Tensor,
        saturation_mean: Tensor,
    ) -> Tensor:
        """``admission`` from precomputed tag means (same terms, same order)."""
        return (
            self.adm_p_gain * log_plasticity
            + self.adm_novelty_gain * novelty_mean
            + self.adm_saturation_gain * saturation_mean
            + self.adm_energy_gain * energy_mean
            + self.adm_bias
        )


class DABSNRead(nn.Module):
    """The one canonical DABSN memory read.

    Admission, permanent memory, induction, predictive expectation, and
    retention are unconditional. Geometry selects only the eligibility mask:
    causal prefix for ``seq``, whole object for ``field``, or a learned mixture
    for ``hybrid``.
    """

    def __init__(self, hidden_dim: int, read_geometry: str = "seq") -> None:
        super().__init__()
        if read_geometry not in {"seq", "field", "hybrid"}:
            raise ValueError(f"read_geometry must be seq, field, or hybrid; got {read_geometry}")
        self.hidden_dim = hidden_dim
        self.read_geometry = read_geometry
        self.last_n_max: int | None = None
        self.last_hybrid_gate: float | None = None
        self.last_seq_norm: float | None = None
        self.last_field_norm: float | None = None
        self.last_field_neighbors: float | None = None
        self.last_admit_gate_mean: float | None = None
        self.last_long_scan_norm: float | None = None
        self.last_read_contract: dict[str, object] = {}
        self.collect_traces = os.environ.get("DABSN_COLLECT_TRACES", "0") == "1"
        self.hybrid_gate_override: float | None = None

        self.pad_gain = _parameter(1.0)
        self.short_gain = _parameter(1.0)
        self.induct_gain = _parameter(0.1)
        self.cocktail_gain = _parameter(1.0)
        if read_geometry == "hybrid":
            self.hybrid_gate = _parameter(0.0)
        self.admit_window = _parameter(4.0)
        self.short_read = _AdmittedReadParameters(hidden_dim)
        self.logit_retain = _parameter(2.2)
        self.long_gain = _parameter(0.1)
        self.logit_expect_retain = _parameter(2.2)
        self.logit_retention_decay = _parameter(2.2)
        self.logit_retention_strength = _parameter(1.4)

    def forward(
        self,
        y: Tensor,
        budget: Tensor,
        expression: Tensor,
        write: Tensor,
        novelty: Tensor,
        plasticity: Tensor,
        energy: Tensor,
        saturation: Tensor,
        field_shape: tuple[int, int] | None = None,
        *,
        temporal_credit: str = "bptt",
        initial_long_state: tuple[Tensor, Tensor, Tensor] | None = None,
        long_eligibility_state=None,
        online_long_frame=None,
        return_long_state: bool = False,
    ):
        return self._unified_forward(
            y,
            budget,
            expression,
            write,
            novelty,
            plasticity,
            energy,
            saturation,
            field_shape,
            temporal_credit=temporal_credit,
            initial_long_state=initial_long_state,
            long_eligibility_state=long_eligibility_state,
            online_long_frame=online_long_frame,
            return_long_state=return_long_state,
        )

    def _unified_forward(
        self,
        y: Tensor,
        budget: Tensor,
        expression: Tensor,
        write: Tensor,
        novelty: Tensor,
        plasticity: Tensor,
        energy: Tensor,
        saturation: Tensor,
        field_shape: tuple[int, int] | None = None,
        *,
        temporal_credit: str = "bptt",
        initial_long_state: tuple[Tensor, Tensor, Tensor] | None = None,
        long_eligibility_state=None,
        online_long_frame=None,
        return_long_state: bool = False,
    ):
        del field_shape
        read_parameters = self.short_read
        batch, seq_len, hidden = expression.shape
        compact_cuda = expression.is_cuda and bool(
            getattr(type(self), "_cuda_native_enabled", False)
        )
        # The fused CUDA read normalizes query and key rows and gathers the
        # admitted bank inside its kernels; every other path gathers here.
        token_path = compact_cuda and _token_read_selected(expression, write, self.read_geometry)
        # Where the chunked GEMM read is selected it takes the same ABI (raw
        # rows by index; normalization folded into its score blocks).
        chunk_tokens = False
        if compact_cuda and not token_path:
            from .kernels.read_chunked import chunked_tokens_supported

            chunk_tokens = chunked_tokens_supported(expression, write, geometry=self.read_geometry)
        raw_path = token_path or chunk_tokens
        query = None if raw_path else F.normalize(expression, dim=-1)
        # Keys are normalized AFTER the admitted-bank gather (see gather_bank):
        # F.normalize is row-wise and the gather selects whole rows, so
        # normalize(gather(write)) == gather(normalize(write)) exactly, but the
        # backward now only pins the [B, n_max, H] gathered keys instead of a
        # full [B, T, H] normalized-write tape.
        scale = (F.softplus(read_parameters.log_temp) + 1.0) * (hidden**0.5)
        # Each tag enters only through its mean over the hidden width; compute
        # the four means once (the reference read reduced each tag up to three
        # times). Same terms in the same order, so the values are unchanged.
        novelty_mean = novelty.mean(dim=-1)
        plasticity_mean = plasticity.mean(dim=-1)
        energy_mean = energy.mean(dim=-1)
        saturation_mean = saturation.mean(dim=-1)
        log_plasticity = torch.log1p(plasticity_mean * hidden)
        key_bias = (
            read_parameters.p_gain * log_plasticity
            + read_parameters.novelty_gain * novelty_mean
            + read_parameters.null_bias
        )
        admission = read_parameters.admission_from_means(
            log_plasticity,
            novelty_mean,
            energy_mean,
            saturation_mean,
        )
        cocktail = F.normalize(
            torch.stack(
                [energy_mean, saturation_mean, novelty_mean, plasticity_mean],
                dim=-1,
            ),
            dim=-1,
        )

        window = F.softplus(self.admit_window)
        if self.read_geometry == "seq":
            admit_floor = torch.cummax(admission, dim=1).values - window
            admission_policy = "causal_write_prefix_max"
        else:
            admit_floor = admission.max(dim=1, keepdim=True).values - window
            admission_policy = "whole_sequence_max"
        member = admission >= admit_floor
        compiling = torch.compiler.is_compiling()
        if not compiling:
            self.last_admit_gate_mean = None

        counts, order = _admitted_order(member, expression.dtype if query is None else query.dtype)
        # Bank-width policy. The read scores every query position against every
        # admitted bank entry, so the dense tensor-core path costs O(T * n_max).
        # Sizing the bank to the data-dependent admitted count
        # (``counts.max().item()``) keeps that sub-quadratic -- O(T * admitted)
        # -- which is the entire point of the sparse admitted read. The only
        # catch is that ``.item()`` is a host sync, which is illegal *while a
        # CUDA graph is being captured*.
        #
        # This used to be gated on ``_cuda_native_enabled``, which is set for
        # the whole GPU session: that forced the full-width (n_max == seq_len)
        # bank on EVERY CUDA step, silently turning the sparse read into a full
        # O(T^2) attention on all GPU training -- not just under capture. That
        # is the context-length blow-up. Gate strictly on *actual* stream
        # capture instead: ordinary GPU training (and the eager warmup steps of
        # a graphed run) sizes the bank to the admitted count and stays sparse;
        # only the narrow capture window takes a static width, and even there an
        # explicit measured cap (``_capture_bank_width``) keeps it sub-quadratic
        # when the harness provides one. ``_capture_safe_bank`` remains an
        # explicit manual override for callers that need the static path.
        capturing = expression.is_cuda and _stream_is_capturing()
        capture_safe_bank = bool(getattr(self, "_capture_safe_bank", False)) or capturing
        fake_tensor = not compiling and is_fake(expression)
        bank_compacted = False
        if compiling or fake_tensor:
            # Full-graph compilation needs a static buffer capacity. Admission
            # remains data-dependent on device through seq_valid; eager reads
            # still compact to counts.max(). Avoid unbacked item()/SymMax sizes.
            n_max = seq_len
        elif capture_safe_bank:
            cap = getattr(self, "_capture_bank_width", None)
            n_max = int(cap) if cap else seq_len
            n_max = max(1, min(n_max, seq_len))
            if n_max < seq_len:
                # A static cap must hold every admitted entry. Admission is
                # never truncated: an overflowing batch is a hard device-side
                # failure, not silently dropped entries.
                torch._assert_async(
                    counts.max() <= n_max,
                    "admitted bank exceeds the static capture width; admission "
                    "is never truncated -- recapture with a larger _capture_bank_width",
                )
        elif (
            token_path
            and self.read_geometry == "seq"
            and _sync_free_width(batch, seq_len, hidden)
        ):
            # The fused token read visits the same tiles at full width (causal
            # loop bounds skip entries past the admitted count), so skip the
            # per-layer host sync. Field/hybrid loop over every entry: compact.
            n_max = seq_len
        else:
            n_max = max(int(counts.max().item()), 1)
            bank_compacted = True
        if not compiling:
            self.last_n_max = (
                counts.clamp_min(1)
                if (n_max == seq_len and not capture_safe_bank and not fake_tensor and token_path)
                else n_max
            )
        seq_idx = order[:, :n_max]
        seq_valid = torch.arange(n_max, device=expression.device).unsqueeze(0) < counts.clamp_min(
            1
        ).unsqueeze(1)

        def gather_bank(index: Tensor):
            gather_hidden = index.unsqueeze(-1).expand(-1, -1, hidden)
            bank_writes = torch.gather(write, 1, gather_hidden)
            # Normalize the gathered writes (bit-identical to gathering a full
            # normalized-key tape, but O(n_max) not O(T) in the saved graph).
            bank_keys = F.normalize(bank_writes, dim=-1)
            bank_cocktail = torch.gather(
                cocktail,
                1,
                index.unsqueeze(-1).expand(-1, -1, cocktail.shape[-1]),
            )
            bank_key_bias = torch.gather(key_bias, 1, index)
            bank_admission = torch.gather(admission, 1, index)
            return bank_keys, bank_writes, bank_cocktail, bank_key_bias, bank_admission

        field_idx = seq_idx
        field_valid = seq_valid
        compact_cpu = self._cpu_compact_read_applies(expression)
        if not raw_path:
            seq_keys, seq_writes, seq_cocktail, seq_bias, seq_admission = gather_bank(seq_idx)
            field_keys, field_writes, field_cocktail = seq_keys, seq_writes, seq_cocktail
            field_bias, field_admission = seq_bias, seq_admission
        read_paths = 2 if self.read_geometry == "hybrid" else 1
        if not compiling:
            self.last_read_contract = {
                "read_strategy": "eager_admitted_bank",
                "exact": True,
                "approximation_reason": None,
                "bank_growth": "grows_with_T" if n_max >= seq_len else "data_dependent",
                "stored_writes_preserved": True,
                "max_admitted_bank": int(n_max),
                "estimated_read_work": int(batch) * int(seq_len) * int(n_max) * 3 * read_paths,
                "dense_masks_materialized": not compact_cpu,
                "context_parallel": False,
                "admission_policy": admission_policy,
                "kernel_backend": "eager_reference",
            }

        if compact_cuda:
            query_pos = None
            seq_allow = seq_eligible = None
            field_allow = field_eligible = None
        elif compact_cpu:
            # Stable admission puts valid, time-ordered rows first. A row's
            # exact mask is the length of its allowed prefix in that bank.
            positions = torch.where(seq_valid, seq_idx, seq_len).contiguous()
            query_pos = torch.arange(seq_len, device=expression.device).expand(batch, -1).contiguous()
            seq_allow = torch.searchsorted(positions, query_pos, right=True)
            seq_eligible = seq_allow != 0
            field_allow = counts.clamp_min(1).unsqueeze(1).expand(-1, seq_len)
            field_eligible = field_allow != 0
        else:
            query_pos = torch.arange(seq_len, device=expression.device).view(1, seq_len, 1)
            seq_allow = (seq_idx.unsqueeze(1) <= query_pos) & seq_valid.unsqueeze(1)
            seq_eligible = seq_allow.any(dim=-1)
            field_allow = field_valid.unsqueeze(1).expand(-1, seq_len, -1)
            field_eligible = field_allow.any(dim=-1)
        trace_enabled = (
            not compiling and not fake_tensor and (self.collect_traces or not expression.is_cuda)
        )
        if self.read_geometry != "seq" and trace_enabled:
            self.last_field_neighbors = float(field_valid.detach().sum(dim=1).float().mean().cpu())
        elif self.read_geometry != "seq":
            self.last_field_neighbors = None

        if not raw_path:
            next_idx = (seq_idx + 1).clamp(max=seq_len - 1)
            next_writes = torch.gather(
                write,
                1,
                next_idx.unsqueeze(-1).expand(-1, -1, hidden),
            )
        if compact_cuda:
            seq_induct_allow = seq_induct_eligible = None
            field_induct_allow = field_induct_eligible = None
        elif compact_cpu:
            seq_induct_allow = torch.searchsorted(positions, query_pos)
            seq_induct_eligible = seq_induct_allow != 0
            field_induct_allow = seq_induct_allow[:, -1:].expand(-1, seq_len)
            field_induct_eligible = field_induct_allow != 0
        else:
            assert query_pos is not None
            seq_induct_allow = (seq_idx.unsqueeze(1) < query_pos) & seq_valid.unsqueeze(1)
            field_induct_allow = (
                (field_idx.unsqueeze(1) < (seq_len - 1)) & field_valid.unsqueeze(1)
            ).expand(-1, seq_len, -1)
            seq_induct_eligible = seq_induct_allow.any(dim=-1)
            field_induct_eligible = field_induct_allow.any(dim=-1)
        next_field_writes = None
        if self.read_geometry != "seq" and not raw_path:
            next_field_writes = torch.gather(
                write,
                1,
                (field_idx + 1).clamp(max=seq_len - 1).unsqueeze(-1).expand(-1, -1, hidden),
            )

        if token_path:
            from .kernels.read_flash import admitted_three_way_read_tokens

            key_admission = key_bias + admission

            def token_read(mode: str) -> Tensor:
                return admitted_three_way_read_tokens(
                    expression,
                    write,
                    cocktail,
                    key_admission,
                    scale,
                    seq_idx,
                    seq_valid,
                    mode=mode,
                    short_gain=self.short_gain,
                    pad_gain=self.pad_gain,
                    induct_gain=self.induct_gain,
                    cocktail_gain=self.cocktail_gain,
                )

            if not compiling:
                self._last_three_way_backend = (
                    "registered_fused_tokens_trainable"
                    if torch.is_grad_enabled()
                    else "registered_fused_tokens_infer"
                )
        elif chunk_tokens:
            from .kernels.read_chunked import admitted_three_way_read_chunked_tokens

            key_admission = key_bias + admission

            def token_read(mode: str) -> Tensor:
                return admitted_three_way_read_chunked_tokens(
                    expression,
                    write,
                    cocktail,
                    key_admission,
                    scale,
                    seq_idx,
                    seq_valid,
                    mode=mode,
                    short_gain=self.short_gain,
                    pad_gain=self.pad_gain,
                    induct_gain=self.induct_gain,
                    cocktail_gain=self.cocktail_gain,
                    unique_indices=True,
                    bank_compacted=bank_compacted,
                )

            if not compiling:
                self._last_three_way_backend = (
                    "chunked_gemm_tokens_trainable"
                    if torch.is_grad_enabled()
                    else "chunked_gemm_tokens_infer"
                )
        if raw_path and self.read_geometry != "hybrid":
            retrieved = token_read(self.read_geometry)
            self.last_hybrid_gate = None
            norm = float(retrieved.detach().norm().cpu()) if trace_enabled else None
            self.last_seq_norm = norm if self.read_geometry == "seq" else None
            self.last_field_norm = norm if self.read_geometry == "field" else None
            if self.read_geometry == "seq":
                self.last_field_neighbors = None
        elif self.read_geometry == "seq":
            retrieved = self._admitted_read(
                query,
                seq_keys,
                seq_writes,
                next_writes,
                cocktail,
                seq_cocktail,
                seq_bias,
                seq_admission,
                scale,
                seq_allow,
                seq_induct_allow,
                seq_eligible,
                seq_induct_eligible,
                bank_idx=seq_idx,
                bank_valid=seq_valid,
                mode="seq",
            )
            self.last_hybrid_gate = None
            self.last_seq_norm = float(retrieved.detach().norm().cpu()) if trace_enabled else None
            self.last_field_norm = None
            self.last_field_neighbors = None
        elif self.read_geometry == "field":
            retrieved = self._admitted_read(
                query,
                field_keys,
                field_writes,
                next_field_writes,
                cocktail,
                field_cocktail,
                field_bias,
                field_admission,
                scale,
                field_allow,
                field_induct_allow,
                field_eligible,
                field_induct_eligible,
                bank_idx=field_idx,
                bank_valid=field_valid,
                mode="field",
            )
            self.last_hybrid_gate = None
            self.last_seq_norm = None
            self.last_field_norm = float(retrieved.detach().norm().cpu()) if trace_enabled else None
        else:
            if raw_path:
                seq_retrieved = token_read("seq")
                field_retrieved = token_read("field")
            else:
                seq_retrieved = self._admitted_read(
                    query,
                    seq_keys,
                    seq_writes,
                    next_writes,
                    cocktail,
                    seq_cocktail,
                    seq_bias,
                    seq_admission,
                    scale,
                    seq_allow,
                    seq_induct_allow,
                    seq_eligible,
                    seq_induct_eligible,
                    bank_idx=seq_idx,
                    bank_valid=seq_valid,
                    mode="seq",
                )
                field_retrieved = self._admitted_read(
                    query,
                    field_keys,
                    field_writes,
                    next_field_writes,
                    cocktail,
                    field_cocktail,
                    field_bias,
                    field_admission,
                    scale,
                    field_allow,
                    field_induct_allow,
                    field_eligible,
                    field_induct_eligible,
                    bank_idx=field_idx,
                    bank_valid=field_valid,
                    mode="field",
                )
            if self.hybrid_gate_override is None:
                gate = torch.sigmoid(self.hybrid_gate)
            else:
                gate = torch.as_tensor(
                    float(self.hybrid_gate_override),
                    device=expression.device,
                    dtype=expression.dtype if query is None else query.dtype,
                )
            self.last_hybrid_gate = float(gate.detach().cpu()) if trace_enabled else None
            seq_contribution = (1.0 - gate) * seq_retrieved
            field_contribution = gate * field_retrieved
            self.last_seq_norm = (
                float(seq_contribution.detach().norm().cpu()) if trace_enabled else None
            )
            self.last_field_norm = (
                float(field_contribution.detach().norm().cpu()) if trace_enabled else None
            )
            retrieved = seq_contribution + field_contribution

        if not compiling:
            self.last_read_contract.update(
                {
                    "read_strategy": (
                        "compact_flash_admitted_bank" if compact_cuda else "eager_admitted_bank"
                    ),
                    "dense_masks_materialized": not (compact_cuda or compact_cpu),
                    "kernel_backend": getattr(self, "_last_three_way_backend", "eager_reference"),
                }
            )

        output = _linear_of_cat(read_parameters.out, [y, budget, retrieved])
        if temporal_credit == "online":
            if (
                initial_long_state is None
                or long_eligibility_state is None
                or online_long_frame is None
            ):
                raise ValueError(
                    "online long read requires recurrent state, eligibility, and frame"
                )
            from .temporal_credit import long_read_online_autograd

            long, final_long_state = long_read_online_autograd(
                self,
                write,
                plasticity,
                novelty,
                initial_long_state,
                long_eligibility_state,
                online_long_frame,
            )
        elif temporal_credit == "bptt":
            if long_eligibility_state is not None or online_long_frame is not None:
                raise ValueError("BPTT long read does not accept online eligibility state")
            long_result = self._long_scan_from_state(
                write,
                plasticity,
                novelty,
                initial_state=initial_long_state,
                return_final_state=return_long_state,
            )
            if return_long_state:
                long, final_long_state = long_result
            else:
                long = long_result
                final_long_state = None
        else:
            raise ValueError("temporal_credit must be bptt or online")
        self.last_long_scan_norm = float(long.detach().norm().cpu()) if trace_enabled else None
        result = output + self.long_gain * long
        if return_long_state:
            return result, final_long_state
        return result

    def _cpu_compact_read_applies(self, expression: Tensor) -> bool:
        return (
            expression.device.type == "cpu"
            and expression.is_floating_point()
            and bool(getattr(type(self), "_cpu_native_read_enabled", False))
        )

    def _admitted_read(
        self,
        query: Tensor,
        bank_keys: Tensor,
        bank_writes: Tensor,
        next_writes: Tensor | None,
        cocktail: Tensor,
        bank_cocktail: Tensor,
        bank_key_bias: Tensor,
        bank_admission: Tensor,
        scale: Tensor,
        allow: Tensor | None,
        induct_allow: Tensor | None,
        eligible: Tensor | None,
        induct_eligible: Tensor | None,
        *,
        bank_idx: Tensor,
        bank_valid: Tensor,
        mode: str,
    ) -> Tensor:
        """Dispatch an admitted read without mutating the module or its class."""
        compact_cuda = query.is_cuda and bool(getattr(type(self), "_cuda_native_enabled", False))
        if compact_cuda:
            if next_writes is None:
                raise RuntimeError("compact admitted read requires next-write memory")
            from .kernels.triton import cuda_compact_three_way_read

            return cuda_compact_three_way_read(
                self,
                query,
                bank_keys,
                bank_writes,
                next_writes,
                cocktail,
                bank_cocktail,
                bank_key_bias,
                bank_admission,
                scale,
                bank_idx,
                bank_valid,
                mode=mode,
            )
        return self._three_way_read(
            query,
            bank_keys,
            bank_writes,
            next_writes,
            cocktail,
            bank_cocktail,
            bank_key_bias,
            bank_admission,
            scale,
            allow,
            induct_allow,
            eligible,
            induct_eligible,
        )

    def _three_way_read(
        self,
        query: Tensor,
        bank_keys: Tensor,
        bank_writes: Tensor,
        next_writes: Tensor | None,
        cocktail: Tensor,
        bank_cocktail: Tensor,
        bank_key_bias: Tensor,
        bank_admission: Tensor,
        scale: Tensor,
        allow: Tensor | None,
        induct_allow: Tensor | None,
        eligible: Tensor | None,
        induct_eligible: Tensor | None,
    ) -> Tensor:
        from .kernels.admitted import (
            admitted_three_way_read,
            admitted_three_way_read_native,
        )

        if (
            next_writes is None
            or allow is None
            or induct_allow is None
            or eligible is None
            or induct_eligible is None
        ):
            raise RuntimeError(
                "the registered dense admitted read requires explicit write and mask tensors"
            )

        read_op = admitted_three_way_read
        if query.device.type == "cpu" and bool(
            getattr(type(self), "_cpu_native_read_enabled", False)
        ):
            read_op = admitted_three_way_read_native
            if not torch.compiler.is_compiling():
                self._last_three_way_backend = "cpu_native_cpp"

        return read_op(
            query,
            bank_keys,
            bank_writes,
            next_writes,
            cocktail,
            bank_cocktail,
            bank_key_bias,
            bank_admission,
            scale,
            allow,
            induct_allow,
            eligible,
            induct_eligible,
            self.short_gain,
            self.pad_gain,
            self.induct_gain,
            self.cocktail_gain,
        )

    @property
    def last_n_max(self) -> int | None:
        """Admitted bank width of the last read (resolved lazily if recorded as counts)."""
        value = self.__dict__.get("_last_n_max_value")
        if torch.is_tensor(value):
            value = int(value.max().item())
            self.__dict__["_last_n_max_value"] = value
        return value

    @last_n_max.setter
    def last_n_max(self, value) -> None:
        self.__dict__["_last_n_max_value"] = value

    def peek_last_n_max(self) -> int | None:
        """``last_n_max`` if already known on the host, else None (never syncs)."""
        value = self.__dict__.get("_last_n_max_value")
        return None if torch.is_tensor(value) else value

    def initial_long_scan_state(
        self,
        batch_size: int,
        hidden_dim: int | None = None,
        *,
        device=None,
        dtype=None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        hidden = int(hidden_dim or self.short_read.out.out_features)
        reference = next(self.parameters())
        device = reference.device if device is None else device
        dtype = reference.dtype if dtype is None else dtype
        long = torch.zeros(batch_size, hidden, device=device, dtype=dtype)
        expected = torch.zeros_like(long)
        retention = torch.ones_like(long)
        return long, expected, retention

    def _long_scan_from_state(
        self,
        write: Tensor,
        plasticity: Tensor,
        novelty: Tensor,
        *,
        initial_state: tuple[Tensor, Tensor, Tensor] | None = None,
        return_final_state: bool = False,
    ):
        if bool(getattr(type(self), "_long_native_enabled", False)):
            from .kernels.long import fused_long_scan_from_state

            return fused_long_scan_from_state(
                self,
                write,
                plasticity,
                novelty,
                initial_state=initial_state,
                return_final_state=return_final_state,
            )
        batch, seq_len, hidden = write.shape
        retain = torch.sigmoid(self.logit_retain)
        if initial_state is None:
            long, expected, retention = self.initial_long_scan_state(
                batch,
                hidden,
                device=write.device,
                dtype=write.dtype,
            )
        else:
            long, expected, retention = initial_state
            long = long.to(device=write.device, dtype=write.dtype)
            expected = expected.to(device=write.device, dtype=write.dtype)
            retention = retention.to(device=write.device, dtype=write.dtype)
            if (
                long.shape != (batch, hidden)
                or expected.shape != (batch, hidden)
                or retention.shape != (batch, hidden)
            ):
                raise ValueError(
                    "initial long-scan state must have shape "
                    f"{(batch, hidden)}, got {tuple(long.shape)}, "
                    f"{tuple(expected.shape)}, {tuple(retention.shape)}"
                )
        expect_retain = torch.sigmoid(self.logit_expect_retain)
        retention_decay = torch.sigmoid(self.logit_retention_decay)
        retention_strength = torch.sigmoid(self.logit_retention_strength)
        outputs: list[Tensor] = []
        for step in range(seq_len):
            prediction_error = torch.tanh((write[:, step, :] - expected).abs())
            plastic_salience = plasticity[:, step, :] * prediction_error
            expected = expect_retain * expected + (1.0 - expect_retain) * write[:, step, :]
            retention = retention_decay * retention + (1.0 - retention_decay) * (
                1.0 - prediction_error
            )
            effective_retain = retain + (1.0 - retain) * retention_strength * retention
            long = effective_retain * long + (1.0 - effective_retain) * (
                plastic_salience * write[:, step, :]
            )
            outputs.append(long)
        output = torch.stack(outputs, dim=1)
        if return_final_state:
            return output, (long, expected, retention)
        return output

    def _long_scan(
        self,
        write: Tensor,
        plasticity: Tensor,
        novelty: Tensor,
    ) -> Tensor:
        return self._long_scan_from_state(write, plasticity, novelty)

    def forward_query_bank(
        self,
        y: Tensor,
        budget: Tensor,
        expression: Tensor,
        write: Tensor,
        novelty: Tensor,
        plasticity: Tensor,
        energy: Tensor,
        saturation: Tensor,
        *,
        bank_y: Tensor | None,
        bank_b: Tensor | None,
        bank_ay: Tensor | None,
        bank_write: Tensor,
        bank_novelty: Tensor,
        bank_p: Tensor,
        bank_energy: Tensor,
        bank_saturation: Tensor,
        query_start: int | Tensor,
        bank_valid_mask: Tensor | None = None,
        bank_positions: Tensor | None = None,
        initial_long_state: tuple[Tensor, Tensor, Tensor] | None = None,
        return_long_state: bool = False,
        temporal_credit: str = "bptt",
        long_eligibility_state=None,
        online_long_frame=None,
        _static_bank_width: bool = False,
        _grad_rows_from: Tensor | None = None,
        _appended_write_tail: bool = False,
        _cpu_decode_growth=None,
        _cpu_decode_query_means: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    ):
        del bank_y, bank_b, bank_ay
        if self.read_geometry != "seq":
            raise RuntimeError("query-bank read is exact only for seq geometry")
        read_parameters = self.short_read
        batch, query_len, hidden = expression.shape
        bank_len = bank_write.shape[1]
        if bank_len <= 0:
            raise RuntimeError("query-bank read requires a non-empty bank")
        if torch.is_tensor(query_start):
            query_starts = query_start.to(device=expression.device, dtype=torch.int64)
            if tuple(query_starts.shape) != (batch,):
                raise ValueError("query_start tensor must have shape [B]")
        else:
            query_starts = torch.full(
                (batch,), int(query_start), device=expression.device, dtype=torch.int64
            )
        if bank_valid_mask is None:
            bank_valid_mask = torch.ones(
                batch, bank_len, dtype=torch.bool, device=expression.device
            )
        elif bank_valid_mask.dtype != torch.bool or tuple(bank_valid_mask.shape) != (
            batch,
            bank_len,
        ):
            raise ValueError("bank_valid_mask must be bool [B,N]")
        implicit_positions = bank_positions is None
        if implicit_positions:
            bank_positions = torch.arange(
                bank_len, dtype=torch.int64, device=expression.device
            ).unsqueeze(0).expand(batch, -1)
        elif bank_positions.dtype != torch.int64 or tuple(bank_positions.shape) != (
            batch,
            bank_len,
        ):
            raise ValueError("bank_positions must be int64 [B,N]")

        if self._cpu_decode_read_applies(
            expression, bank_write, query_len, _static_bank_width, temporal_credit,
        ):
            return self._cpu_decode_read(
                y, budget, expression, write, novelty, plasticity, energy, saturation,
                bank_write, bank_novelty, bank_p, bank_energy, bank_saturation,
                bank_valid_mask, bank_positions, query_starts, batch, query_len, bank_len,
                initial_long_state=initial_long_state, return_long_state=return_long_state,
                growth=_cpu_decode_growth, query_means=_cpu_decode_query_means,
            )
        compact_cuda = expression.is_cuda and bool(
            getattr(type(self), "_cuda_native_enabled", False)
        )
        # The fused CUDA bank read addresses bank rows by index and normalizes
        # query and key rows in its kernels: no gathered or normalized copies.
        bank_path = compact_cuda and _bank_read_selected(
            expression, bank_write, static_width=_static_bank_width, partial=_grad_rows_from is not None
        )
        # FP32 at wide H over long banks (not a static-width bank): the chunked
        # GEMM read on the raw bank, rows addressed by index (no gathered copies
        # in autograd; only the online chunk's rows get key/value gradients).
        chunked_bank = False
        if compact_cuda and not bank_path:
            from .kernels.read_chunked import chunked_read_supported

            chunked_bank = chunked_read_supported(
                expression, bank_write, abi="bank", partial=_grad_rows_from is not None
            )
        query = None if (bank_path or chunked_bank) else F.normalize(expression, dim=-1)
        # Keys normalized after the gather (Phase 2c) -- see the short read: the
        # row-wise normalize commutes with the row gather bit-for-bit.
        scale = (F.softplus(read_parameters.log_temp) + 1.0) * (hidden**0.5)
        p_mean = _tag_mean(bank_p)
        novelty_mean = _tag_mean(bank_novelty)
        energy_mean = _tag_mean(bank_energy)
        saturation_mean = _tag_mean(bank_saturation)
        log_plasticity = torch.log1p(p_mean * hidden)
        key_bias = (read_parameters.p_gain * log_plasticity
                    + read_parameters.novelty_gain * novelty_mean + read_parameters.null_bias)
        log_admission_plasticity = (
            log_plasticity if bank_p.shape[-1] == hidden
            else torch.log1p(p_mean * bank_p.shape[-1])
        )
        admission = read_parameters.admission_from_means(
            log_admission_plasticity, novelty_mean, energy_mean, saturation_mean
        )
        query_cocktail = F.normalize(
            torch.stack(
                [
                    energy.mean(dim=-1),
                    saturation.mean(dim=-1),
                    novelty.mean(dim=-1),
                    plasticity.mean(dim=-1),
                ],
                dim=-1,
            ),
            dim=-1,
        )
        bank_cocktail = F.normalize(
            torch.stack(
                [
                    energy_mean,
                    saturation_mean,
                    novelty_mean,
                    p_mean,
                ],
                dim=-1,
            ),
            dim=-1,
        )

        window = F.softplus(self.admit_window)
        masked_admission = admission.masked_fill(~bank_valid_mask, -torch.inf)
        admit_floor = torch.cummax(masked_admission, dim=1).values - window
        member = (admission >= admit_floor) & bank_valid_mask
        counts, order = _admitted_order(member, expression.dtype if query is None else query.dtype)
        fake_tensor = not torch.compiler.is_compiling() and is_fake(expression)
        # Same bank-width policy as the full-sequence read (see forward above):
        # compact to the admitted count eagerly; take a static width only while
        # a CUDA graph is being captured (or when explicitly forced), where the
        # ``.item()`` host sync is illegal.
        # ``_static_bank_width`` (the fixed-capacity online bank): the full bank
        # width, never a cap -- every admitted entry is read, with no host sync.
        # Entries past the admitted count are invalid and the read's loop
        # bounds skip them, so this matches the compacted width exactly.
        capturing = expression.is_cuda and _stream_is_capturing()
        capture_safe_bank = bool(getattr(self, "_capture_safe_bank", False)) or capturing
        if torch.compiler.is_compiling() or fake_tensor or _static_bank_width:
            n_max = bank_len
        elif capture_safe_bank:
            cap = getattr(self, "_capture_bank_width", None)
            n_max = int(cap) if cap else bank_len
            n_max = max(1, min(n_max, bank_len))
            if n_max < bank_len:
                # Same guarantee as the full-sequence read: never truncate admission.
                torch._assert_async(
                    counts.max() <= n_max,
                    "admitted bank exceeds the static capture width; admission "
                    "is never truncated -- recapture with a larger _capture_bank_width",
                )
        elif chunked_bank:
            # Full width costs the chunked read nothing: its causal block bounds
            # stop at the last admitted entry any query row can see.
            n_max = bank_len
        elif bank_path and _sync_free_width(batch, bank_len, hidden):
            # Full width without the host sync. Entries past the admitted count
            # are invalid; the kernels' loop bounds skip them, so the visited
            # tiles -- and the result -- are those of the compacted width.
            n_max = bank_len
        else:
            n_max = max(int(counts.max().item()), 1)
        bank_idx = order[:, :n_max]
        bank_valid = torch.arange(n_max, device=expression.device).unsqueeze(0) < counts.clamp_min(
            1
        ).unsqueeze(1)
        selected_positions = torch.gather(bank_positions, 1, bank_idx)
        if not _compiling() and n_max == bank_len and not capture_safe_bank:
            self._last_counts = counts.clamp_min(1)

        if chunked_bank:
            from .kernels.read_chunked import admitted_three_way_read_chunked_bank

            retrieved = admitted_three_way_read_chunked_bank(
                expression,
                bank_write,
                query_cocktail,
                bank_cocktail,
                key_bias + admission,
                scale,
                bank_idx,
                selected_positions - query_starts.unsqueeze(1),
                bank_valid,
                short_gain=self.short_gain,
                pad_gain=self.pad_gain,
                induct_gain=self.induct_gain,
                cocktail_gain=self.cocktail_gain,
                grad_from_chunk=_grad_rows_from is not None,
                appended_write=write if _appended_write_tail else None,
            )
            if not _compiling():
                self._last_three_way_backend = (
                    "chunked_gemm_bank_trainable"
                    if torch.is_grad_enabled()
                    else "chunked_gemm_bank_infer"
                )
            return self._finish_query_bank(
                retrieved, y, budget, write, plasticity, novelty, n_max, bank_len, batch,
                query_len, query_starts, fake_tensor, capturing, compact_cuda,
                initial_long_state=initial_long_state, return_long_state=return_long_state,
                temporal_credit=temporal_credit, long_eligibility_state=long_eligibility_state,
                online_long_frame=online_long_frame,
            )

        if bank_path:
            from .kernels.read_flash import admitted_three_way_read_bank

            retrieved = admitted_three_way_read_bank(
                expression,
                bank_write,
                query_cocktail,
                bank_cocktail,
                key_bias + admission,
                scale,
                bank_idx,
                selected_positions - query_starts.unsqueeze(1),
                bank_valid,
                short_gain=self.short_gain,
                pad_gain=self.pad_gain,
                induct_gain=self.induct_gain,
                cocktail_gain=self.cocktail_gain,
                grad_rows_from=_grad_rows_from,
            )
            if not _compiling():
                self._last_three_way_backend = (
                    "registered_fused_bank_trainable"
                    if torch.is_grad_enabled()
                    else "registered_fused_bank_infer"
                )
            return self._finish_query_bank(
                retrieved, y, budget, write, plasticity, novelty, n_max, bank_len, batch,
                query_len, query_starts, fake_tensor, capturing, compact_cuda,
                initial_long_state=initial_long_state, return_long_state=return_long_state,
                temporal_credit=temporal_credit, long_eligibility_state=long_eligibility_state,
                online_long_frame=online_long_frame,
            )

        if (not expression.is_cuda and not torch.is_grad_enabled()
                and query_len <= int(os.environ.get("DABSN_READ_DECODE_MAX_ROWS", "64"))
                and os.environ.get("DABSN_CPU_ROW_READ", "1") == "1"
                and query is not None and not fake_tensor and not _compiling()):
            # CPU inference with few query rows (decode): read the bank by row
            # index -- no gathered, normalized or next-value copies of the bank.
            retrieved = _bank_read_by_rows(
                query, query_cocktail, bank_write, bank_cocktail, key_bias + admission, scale,
                bank_idx, selected_positions - query_starts.unsqueeze(1), bank_valid,
                self.short_gain, self.pad_gain, self.induct_gain, self.cocktail_gain,
            )
            self._last_three_way_backend = "cpu_row_read_infer"
            return self._finish_query_bank(
                retrieved, y, budget, write, plasticity, novelty, n_max, bank_len, batch,
                query_len, query_starts, fake_tensor, capturing, compact_cuda,
                initial_long_state=initial_long_state, return_long_state=return_long_state,
                temporal_credit=temporal_credit, long_eligibility_state=long_eligibility_state,
                online_long_frame=online_long_frame,
            )
        gather_hidden = bank_idx.unsqueeze(-1).expand(-1, -1, hidden)
        bank_writes = torch.gather(bank_write, 1, gather_hidden)
        bank_keys = F.normalize(bank_writes, dim=-1)
        selected_cocktail = torch.gather(
            bank_cocktail,
            1,
            bank_idx.unsqueeze(-1).expand(-1, -1, bank_cocktail.shape[-1]),
        )
        selected_bias = torch.gather(key_bias, 1, bank_idx)
        selected_admission = torch.gather(admission, 1, bank_idx)
        next_idx = (bank_idx + 1).clamp(max=bank_len - 1)
        next_writes = torch.gather(
            bank_write,
            1,
            next_idx.unsqueeze(-1).expand(-1, -1, hidden),
        )

        compact_cpu = self._cpu_compact_read_applies(expression) and (
            implicit_positions
            or (
                not _compiling() and not fake_tensor
                and bool((~bank_valid[:, 1:] | (selected_positions[:, 1:] >= selected_positions[:, :-1])).all())
            )
        )
        if compact_cuda:
            allow = induct_allow = eligible = induct_eligible = None
        elif compact_cpu:
            positions = torch.where(bank_valid, selected_positions, torch.iinfo(torch.int64).max).contiguous()
            query_pos = query_starts[:, None] + torch.arange(query_len, device=expression.device)
            valid_counts = counts.clamp_min(1).unsqueeze(1)
            allow = torch.minimum(torch.searchsorted(positions, query_pos, right=True), valid_counts)
            induct_allow = torch.searchsorted(positions, query_pos)
            eligible = allow != 0
            induct_eligible = induct_allow != 0
        else:
            query_pos = query_starts.view(batch, 1, 1) + torch.arange(
                query_len, device=expression.device
            ).view(1, query_len, 1)
            allow = (selected_positions.unsqueeze(1) <= query_pos) & bank_valid.unsqueeze(1)
            induct_allow = (selected_positions.unsqueeze(1) < query_pos) & bank_valid.unsqueeze(1)
            eligible = allow.any(dim=-1)
            induct_eligible = induct_allow.any(dim=-1)
        retrieved = self._admitted_read(
            query,
            bank_keys,
            bank_writes,
            next_writes,
            query_cocktail,
            selected_cocktail,
            selected_bias,
            selected_admission,
            scale,
            allow,
            induct_allow,
            eligible,
            induct_eligible,
            bank_idx=selected_positions - query_starts.unsqueeze(1),
            bank_valid=bank_valid,
            mode="seq",
        )
        return self._finish_query_bank(
            retrieved, y, budget, write, plasticity, novelty, n_max, bank_len, batch,
            query_len, query_starts, fake_tensor, capturing, compact_cuda,
            initial_long_state=initial_long_state, return_long_state=return_long_state,
            temporal_credit=temporal_credit, long_eligibility_state=long_eligibility_state,
            online_long_frame=online_long_frame, compact_cpu=compact_cpu,
        )

    def _cpu_decode_read_applies(self, expression, bank_write, query_len, static_width,
                                 temporal_credit) -> bool:
        """Native CPU inference for a small query against a carried bank.

        ``DABSN_CPU_DECODE_READ=0`` keeps the Python row read.
        """
        supported = (torch.float32, torch.bfloat16, torch.float16, torch.float64)
        if (expression.device.type != "cpu" or torch.is_grad_enabled() or _compiling()
                or temporal_credit != "bptt" or static_width
                or expression.dtype not in supported or bank_write.dtype not in supported
                or query_len > int(os.environ.get("DABSN_READ_DECODE_MAX_ROWS", "64"))
                or os.environ.get("DABSN_CPU_DECODE_READ", "1") != "1"
                or os.environ.get("DABSN_CPU_ROW_READ", "1") != "1"
                or bool(getattr(self, "_capture_safe_bank", False))
                or not bool(getattr(type(self), "_cpu_native_read_enabled", False))
                or is_fake(expression)):
            return False
        from .kernels.cpu import _load_ext

        ext = _load_ext()
        return ext is not None and hasattr(ext, "dabsn_bank_read_decode_cpu")

    def _cpu_decode_scalars(self, hidden: int) -> tuple[float, ...]:
        """The decode read's scalar parameters as Python floats, computed with
        the same tensor expressions as the Python read and cached until any of
        them changes (address or version)."""
        rp = self.short_read
        params = (rp.log_temp, rp.p_gain, rp.novelty_gain, rp.null_bias, rp.adm_p_gain,
                  rp.adm_novelty_gain, rp.adm_saturation_gain, rp.adm_energy_gain, rp.adm_bias,
                  self.admit_window, self.short_gain, self.pad_gain, self.induct_gain,
                  self.cocktail_gain)
        stamp = (hidden,) + tuple((p.data_ptr(), p._version) for p in params)
        cached = self.__dict__.get("_cpu_decode_scalar_cache")
        if cached is not None and cached[0] == stamp:
            return cached[1]
        scale = (F.softplus(rp.log_temp) + 1.0) * (hidden**0.5)
        values = tuple(float(v) for v in (
            scale, rp.p_gain, rp.novelty_gain, rp.null_bias, rp.adm_p_gain, rp.adm_novelty_gain,
            rp.adm_saturation_gain, rp.adm_energy_gain, rp.adm_bias,
            F.softplus(self.admit_window), self.short_gain, self.pad_gain, self.induct_gain,
            self.cocktail_gain))
        self.__dict__["_cpu_decode_scalar_cache"] = (stamp, values)
        return values

    def _cpu_decode_read(self, y, budget, expression, write, novelty, plasticity, energy,
                         saturation, bank_write, bank_novelty, bank_p, bank_energy,
                         bank_saturation, bank_valid_mask, bank_positions, query_starts,
                         batch, query_len, bank_len, *, initial_long_state, return_long_state,
                         growth, query_means):
        """Score CPU decode rows in place. Double inputs use canonical admission."""
        from .kernels.cpu import _load_ext

        hidden = int(expression.shape[-1])
        bank_fields = (bank_energy, bank_saturation, bank_novelty, bank_p)
        exact_admission = any(tensor.dtype == torch.float64 for tensor in (
            expression, bank_write, *bank_fields,
        ))
        dtype = torch.float64 if expression.dtype == torch.float64 else torch.float32
        autocast_off = torch.autocast("cpu", enabled=False) if torch.is_autocast_enabled("cpu") else nullcontext()
        with autocast_off:
            if query_means is None or any(tensor.dtype != dtype for tensor in query_means):
                query_means = tuple(tensor.to(dtype).mean(dim=-1) for tensor in (
                    energy, saturation, novelty, plasticity,
                ))
            q_tags = torch.stack(query_means, dim=-1)
            extension = _load_ext()
            scale, *bank_parameters, window, short, pad, induct, cocktail = self._cpu_decode_scalars(hidden)
            if exact_admission:
                em, sm, nm, pm = (_tag_mean(tensor) for tensor in bank_fields)
                logp = torch.log1p(pm * hidden)
                rp = self.short_read
                admission = rp.admission_from_means(logp, nm, em, sm)
                key_bias = rp.p_gain * logp + rp.novelty_gain * nm + rp.null_bias
                masked = admission.masked_fill(~bank_valid_mask, -torch.inf)
                floor = torch.cummax(masked, dim=1).values - F.softplus(self.admit_window)
                bank_valid_mask = (admission >= floor) & bank_valid_mask
                features = F.normalize(torch.stack((em, sm, nm, pm), dim=-1), dim=-1)
                inverse_norm = bank_write.to(dtype).norm(dim=-1).clamp_min(1e-12).reciprocal()
                metadata = torch.cat((
                    (key_bias + admission).unsqueeze(-1).to(dtype),
                    admission.unsqueeze(-1).to(dtype), features.to(dtype), inverse_norm.unsqueeze(-1),
                ), dim=-1)
            else:
                bank_parameters = tuple(bank_parameters)
                metadata = None if growth is None else growth.cpu_decode_metadata(extension, bank_parameters)
                if metadata is None:
                    bank_tags = torch.stack([_tag_mean(tensor).float() for tensor in bank_fields], dim=-1)
                    metadata = bank_write.new_empty((batch, bank_len, 7), dtype=torch.float32)
                    extension.prepare_bank_decode_metadata_cpu(bank_write, bank_tags, metadata, bank_parameters)
            retrieved, counts, n_max = extension.dabsn_bank_read_decode_cpu(
                expression.to(dtype), q_tags, bank_write, metadata, bank_valid_mask, bank_positions,
                query_starts, scale, window, short, pad, induct, cocktail, exact_admission,
            )
        retrieved = retrieved.to(expression.dtype)
        if n_max == bank_len:
            self._last_counts = counts
        self._last_three_way_backend = "cpu_native_decode_read"
        return self._finish_query_bank(
            retrieved, y, budget, write, plasticity, novelty, n_max, bank_len, batch,
            query_len, query_starts, False, False, False,
            initial_long_state=initial_long_state, return_long_state=return_long_state,
            temporal_credit="bptt", long_eligibility_state=None, online_long_frame=None,
        )

    def _finish_query_bank(
        self,
        retrieved: Tensor,
        y: Tensor,
        budget: Tensor,
        write: Tensor,
        plasticity: Tensor,
        novelty: Tensor,
        n_max: int,
        bank_len: int,
        batch: int,
        query_len: int,
        query_starts: Tensor,
        fake_tensor: bool,
        capturing: bool,
        compact_cuda: bool,
        *,
        initial_long_state,
        return_long_state: bool,
        temporal_credit: str,
        long_eligibility_state,
        online_long_frame,
        compact_cpu: bool = False,
    ):
        """Shared tail of the query-bank read: traces, out projection, LONG."""
        read_parameters = self.short_read
        expression_is_cuda = retrieved.is_cuda
        kernel_backend = getattr(self, "_last_three_way_backend", "eager_reference")

        compiling = torch.compiler.is_compiling()
        trace_enabled = (
            not compiling and not fake_tensor and not capturing
            and (self.collect_traces or not expression_is_cuda)
        )
        if not compiling:
            # A sync-free full-width read records the admitted counts; the
            # admitted width is resolved only if someone asks for it.
            pending = self.__dict__.pop("_last_counts", None)
            self.last_n_max = pending if pending is not None else n_max
        if not compiling and not capturing:
            self.last_hybrid_gate = None
            self.last_seq_norm = float(retrieved.detach().norm().cpu()) if trace_enabled else None
            self.last_field_norm = None
            self.last_field_neighbors = None
            self.last_read_contract = {
                "read_strategy": (
                    "query_only_compact_flash_admitted_bank"
                    if compact_cuda
                    else "query_only_eager_admitted_bank"
                ),
                "exact": True,
                "approximation_reason": None,
                "bank_growth": "grows_with_T" if n_max >= bank_len else "data_dependent",
                "stored_writes_preserved": True,
                "max_admitted_bank": int(n_max),
                "estimated_read_work": int(batch) * int(query_len) * int(n_max) * 3,
                "dense_masks_materialized": (
                    not (compact_cuda or compact_cpu) and kernel_backend != "cpu_native_decode_read"
                ),
                "context_parallel": True,
                "query_only": True,
                # Diagnostic only: resolving it is two host syncs per call, so
                # (like the other trace values) it is filled only when traces
                # are collected or on CPU.
                "query_start": (
                    (
                        int(query_starts[0].item())
                        if bool(torch.all(query_starts == query_starts[0]).item())
                        else tuple(int(value) for value in query_starts.tolist())
                    )
                    if trace_enabled
                    else None
                ),
                "bank_entries": int(bank_len),
                "admission_policy": "causal_write_prefix_max",
                "kernel_backend": kernel_backend,
            }

        short_output = _linear_of_cat(read_parameters.out, [y, budget, retrieved])
        if temporal_credit == "online":
            if (
                initial_long_state is None
                or long_eligibility_state is None
                or online_long_frame is None
            ):
                raise ValueError(
                    "online query-bank read requires recurrent state, eligibility, and frame"
                )
            from .temporal_credit import long_read_online_autograd

            long, final_long_state = long_read_online_autograd(
                self,
                write,
                plasticity,
                novelty,
                initial_long_state,
                long_eligibility_state,
                online_long_frame,
            )
        elif temporal_credit == "bptt":
            if long_eligibility_state is not None or online_long_frame is not None:
                raise ValueError("BPTT query-bank read does not accept online eligibility state")
            long_result = self._long_scan_from_state(
                write,
                plasticity,
                novelty,
                initial_state=initial_long_state,
                return_final_state=return_long_state,
            )
            if return_long_state:
                long, final_long_state = long_result
            else:
                long = long_result
                final_long_state = None
        else:
            raise ValueError("temporal_credit must be bptt or online")
        self.last_long_scan_norm = float(long.detach().norm().cpu()) if trace_enabled else None
        output = short_output + self.long_gain * long
        if return_long_state:
            return output, final_long_state
        return output

    def forward_query_prepared(
        self,
        y: Tensor,
        budget: Tensor,
        expression: Tensor,
        write: Tensor,
        novelty: Tensor,
        plasticity: Tensor,
        energy: Tensor,
        saturation: Tensor,
        *,
        bank,
        query_start: int | Tensor,
        initial_long_state: tuple[Tensor, Tensor, Tensor] | None = None,
        return_long_state: bool = False,
        temporal_credit: str = "bptt",
        long_eligibility_state=None,
        online_long_frame=None,
    ):
        """Query an already admitted paged bank without rebuilding its metadata."""
        if self.read_geometry != "seq":
            raise RuntimeError("prepared query-bank read is exact only for seq geometry")
        from .prepared_memory import (
            _fused_pages,
            prepared_three_way_read,
            read_parameter_identity,
        )
        from .kernels.cpu import prepared_decode_cpu_supported

        if bank.identity.get("read_parameters") != read_parameter_identity(self):
            raise ValueError("prepared bank read parameters do not match the current read")
        batch, query_len, hidden = expression.shape
        if torch.is_tensor(query_start):
            query_starts = query_start.to(device=expression.device, dtype=torch.int64)
            if tuple(query_starts.shape) != (batch,):
                raise ValueError("query_start tensor must have shape [B]")
        else:
            query_starts = torch.full(
                (batch,), int(query_start), device=expression.device, dtype=torch.int64
            )
        if int(bank.entries.shape[0]) != batch:
            raise ValueError("prepared bank batch does not match query batch")

        query = F.normalize(expression, dim=-1)
        query_cocktail = F.normalize(
            torch.stack(
                [
                    energy.mean(dim=-1),
                    saturation.mean(dim=-1),
                    novelty.mean(dim=-1),
                    plasticity.mean(dim=-1),
                ],
                dim=-1,
            ),
            dim=-1,
        )
        parameters = self.short_read
        scale = (F.softplus(parameters.log_temp) + 1.0) * (hidden**0.5)
        retrieved = prepared_three_way_read(
            query,
            query_cocktail,
            bank,
            query_starts,
            scale=scale,
            short_gain=self.short_gain,
            pad_gain=self.pad_gain,
            induct_gain=self.induct_gain,
            cocktail_gain=self.cocktail_gain,
        )

        compiling = torch.compiler.is_compiling()
        trace_enabled = not compiling and (self.collect_traces or not expression.is_cuda)
        if not compiling:
            # Diagnostics only. Each value below is a host sync per call, so on
            # CUDA (traces off) the admitted width is recorded lazily and the
            # per-lane fields are filled only when traces are collected.
            self.last_n_max = bank.entries
            n_max = self.last_n_max if trace_enabled else None
            self.last_hybrid_gate = None
            self.last_seq_norm = float(retrieved.detach().norm().cpu()) if trace_enabled else None
            self.last_field_norm = None
            self.last_field_neighbors = None
            self.last_read_contract = {
                "read_strategy": "prepared_paged_admitted_bank",
                "exact": True,
                "approximation_reason": None,
                "bank_growth": "data_dependent_committed_events",
                "stored_writes_preserved": True,
                "max_admitted_bank": n_max,
                "estimated_read_work": (
                    None if n_max is None else int(batch) * int(query_len) * n_max * 3
                ),
                "dense_masks_materialized": False,
                "context_parallel": True,
                "query_only": True,
                "query_start": (
                    (
                        int(query_starts[0].item())
                        if bool(torch.all(query_starts == query_starts[0]).item())
                        else tuple(int(value) for value in query_starts.tolist())
                    )
                    if trace_enabled
                    else None
                ),
                "bank_entries": (
                    tuple(int(value) for value in bank.entries.tolist()) if trace_enabled else None
                ),
                "admission_policy": "prepared_causal_write_prefix_max",
                "kernel_backend": (
                    "cuda_fused_pages_decode"
                    if expression.is_cuda and len(bank.pages) > 1
                    and _fused_pages(expression, bank) is not None
                    else "cuda_inductor_pagewise_bmm_score_once"
                    if expression.is_cuda
                    else "cpu_native_prepared_decode_read"
                    if prepared_decode_cpu_supported(query, bank)
                    else "torch_pagewise_score_once"
                ),
                "page_size": int(bank.page_size),
                "page_count": len(bank.pages),
            }

        short_output = _linear_of_cat(parameters.out, [y, budget, retrieved])
        if temporal_credit == "online":
            if (
                initial_long_state is None
                or long_eligibility_state is None
                or online_long_frame is None
            ):
                raise ValueError(
                    "online prepared read requires recurrent state, eligibility, and frame"
                )
            from .temporal_credit import long_read_online_autograd

            long, final_long_state = long_read_online_autograd(
                self,
                write,
                plasticity,
                novelty,
                initial_long_state,
                long_eligibility_state,
                online_long_frame,
            )
        elif temporal_credit == "bptt":
            if long_eligibility_state is not None or online_long_frame is not None:
                raise ValueError("BPTT prepared read does not accept online eligibility state")
            long_result = self._long_scan_from_state(
                write,
                plasticity,
                novelty,
                initial_state=initial_long_state,
                return_final_state=return_long_state,
            )
            if return_long_state:
                long, final_long_state = long_result
            else:
                long = long_result
                final_long_state = None
        else:
            raise ValueError("temporal_credit must be bptt or online")
        self.last_long_scan_norm = float(long.detach().norm().cpu()) if trace_enabled else None
        output = short_output + self.long_gain * long
        if return_long_state:
            return output, final_long_state
        return output
