"""Lazy activation hooks for the DABSN Triton/CUDA runtime."""

from __future__ import annotations

import importlib.util
import os

import torch
from torch import Tensor

_EAGER_CORE_FORWARD_FROM_STATE = None
_IMPORT_ERROR: Exception | None = None
_CORE_OP_CUDA_REGISTERED = False


def triton_available() -> bool:
    return importlib.util.find_spec("triton") is not None


_VALID_CORE_BACKENDS = {"auto", "batched", "persistent", "batched_fused"}


def select_core_backend(
    batch: int,
    hidden: int,
    *,
    requested: str = "auto",
    grad_enabled: bool = True,
    min_batch: int | None = None,
    min_work: int | None = None,
    fused_max_h: int | None = None,
) -> str:
    """Choose the core-scan kernel from the *execution shape*, not model guesses.

    Returns one of ``"persistent"``, ``"batched"``, or ``"batched_fused"``.

    The persistent scan is one program per sequence: it minimizes launch
    overhead for latency/small-batch work but turns the two recurrent matrices
    into GEMV traffic (no tensor cores). The batched scan shares each recurrent
    matrix load across the whole device batch through a real GEMM, so it wins
    whenever there is enough tensor-core work to amortize the launches.

    ``B >= 64`` alone routed large-model/small-microbatch training (a 1B model
    uses a small per-GPU microbatch with grad-accum) to the GEMV path precisely
    when ``H`` is largest -- backwards for scale. The decision here also fires
    when ``B*H`` clears a work floor, so a wide model uses tensor cores even at
    microbatch 4-16. Both thresholds are env-overridable and used only as an
    execution-shape signal, never as an architecture assumption.

    Wide cores (``H > fused_max_h``; a 1B model is H~2048) are served by the
    ``batched`` per-step GEMM scan, which is cuBLAS-optimal at that width and,
    under CUDA graphs, the transformer-competitive scale path. An experimental
    single-CTA/H-tile fused-wide kernel was evaluated but only routed if it beats
    cuBLAS by >=1.15x on the target GPU (Phase 7); at large H it does not, so the
    batched GEMM remains the wide-H path -- a recorded decision, not a gap.

    ``batched_fused`` (the single-launch tiled tensor-core scan) carries the full
    per-tile recurrent state in registers across T, so it only supports one-tile
    widths (``H <= fused_max_h``, default 256, env ``DABSN_FUSED_CORE_MAX_H``).
    ``auto`` selects it whenever it is width-safe and the work floor is cleared:
    its parity against the reference scan is a standing gate, asserted on CPU by
    the test suite and on device by ``tools/train_scale_gate.py`` (A100 bf16:
    worst grad |Δ| 1.2e-04 against a 2e-2 tolerance). An
    *explicit* ``batched_fused`` request at ``H > fused_max_h`` is routed to
    ``batched`` (with a one-time warning naming the reason) rather than sent to a
    kernel that would hard-fail -- never OOM/crash without an actionable path.
    """

    normalized = (requested or "auto").lower()
    if normalized not in _VALID_CORE_BACKENDS:
        raise ValueError(
            f"DABSN_CORE_BACKEND must be one of {sorted(_VALID_CORE_BACKENDS)}; got {requested!r}"
        )
    # The fused scan's Function stores a backward context it will never use under
    # no_grad, so prefer the plain batched GEMM there; same math, no dead tape.
    if not grad_enabled and normalized == "batched_fused":
        normalized = "batched"
    # No-grad is NOT automatically a latency workload. Routing every no-grad call
    # to the persistent GEMV scan meant batch inference, evaluation, and the
    # forward half of a benchmark ran off the tensor cores entirely -- measurably
    # slower at batch 256 than the same shapes WITH autograd, because the grad
    # path got the batched GEMM and the no-grad path did not. The work floor
    # below already distinguishes latency from throughput shapes, and it does so
    # from B and H rather than from whether gradients happen to be enabled, so
    # let it decide here too: a single sequence still gets the persistent scan.
    if fused_max_h is None:
        from .batched_runtime import _fused_max_h as _derive

        fused_max_h = _derive(None, int(batch))
    fused_ok = int(hidden) <= int(fused_max_h)
    if normalized == "batched_fused":
        if fused_ok:
            return "batched_fused"
        # Explicit request the fused kernel cannot serve: keep training alive on
        # the batched scan and say exactly why, once.
        from dabsn.runtime.dispatch import warn_routing_once

        warn_routing_once(
            "core_scan",
            "batched_fused requested but H exceeds the single-launch width; "
            "using batched (set DABSN_CORE_BACKEND=batched to silence)",
            hidden=int(hidden),
            fused_max_h=int(fused_max_h),
        )
        return "batched"
    if normalized == "batched":
        return "batched"
    if normalized == "persistent":
        return "persistent"
    # auto
    if min_batch is None:
        min_batch = int(os.environ.get("DABSN_BATCHED_CORE_MIN_BATCH", "64"))
    if min_work is None:
        min_work = int(os.environ.get("DABSN_BATCHED_CORE_MIN_WORK", "4096"))
    if int(batch) >= min_batch or int(batch) * int(hidden) >= min_work:
        # Enough tensor-core work to amortize the launches. Prefer the
        # single-launch fused scan whenever it is width-safe; otherwise the
        # batched GEMM scan (no width bound).
        if fused_ok:
            return "batched_fused"
        return "batched"
    return "persistent"


def _fused_max_h_status() -> int:
    """The fused-scan width ceiling for status reporting (device-derived)."""
    try:
        from .batched_runtime import _fused_max_h

        return int(_fused_max_h(None, 16))
    except Exception:
        return int(os.environ.get("DABSN_FUSED_CORE_MAX_H", "256"))


def _runtime():
    global _IMPORT_ERROR
    try:
        from . import triton_runtime

        return triton_runtime
    except Exception as exc:
        _IMPORT_ERROR = exc
        raise RuntimeError(
            f"DABSN Triton runtime unavailable: {type(exc).__name__}: {exc}"
        ) from exc


def cuda_core_forward(
    core,
    inputs: Tensor,
    return_writes: bool = False,
    return_cocktail: bool = False,
    *,
    initial_state=None,
    return_final_state: bool = False,
):
    if not inputs.is_cuda:
        if _EAGER_CORE_FORWARD_FROM_STATE is None:
            raise RuntimeError("DABSN eager core fallback was not installed")
        return _EAGER_CORE_FORWARD_FROM_STATE(
            core,
            inputs,
            initial_state=initial_state,
            return_writes=return_writes,
            return_cocktail=return_cocktail,
            return_final_state=return_final_state,
        )
    from dabsn.core import project_core_inputs

    runtime = _runtime()
    hidden = int(core.hidden_dim)
    logit_saturation_decay = core.logit_saturation_decay.expand(hidden).contiguous()
    projected, gate_projected = project_core_inputs(core, inputs)
    requested_backend = os.environ.get("DABSN_CORE_BACKEND", "auto").lower()
    selected = select_core_backend(
        int(inputs.shape[0]),
        hidden,
        requested=requested_backend,
        grad_enabled=bool(torch.is_grad_enabled()),
    )
    from dabsn.runtime.dispatch import log_routing_once

    log_routing_once(
        "core_scan",
        selected,
        batch=int(inputs.shape[0]),
        hidden=hidden,
        dtype=str(projected.dtype).replace("torch.", ""),
        requested=requested_backend,
        grad=bool(torch.is_grad_enabled()),
    )
    if selected in {"batched", "batched_fused"}:
        if selected == "batched_fused":
            from .batched_runtime import dabsn_core_scan_batched_fused as _scan
        else:
            from .batched_runtime import dabsn_core_scan_batched as _scan

        outputs = _scan(
            projected,
            gate_projected,
            core.Ug.weight.contiguous(),
            core.A.weight.contiguous(),
            core.beta.contiguous(),
            core.log_kappa.contiguous(),
            core.logit_recover.contiguous(),
            core.k_s.contiguous(),
            core.k_y.contiguous(),
            core.k_b.contiguous(),
            core.k_n.contiguous(),
            core.k_bias.contiguous(),
            core.r_s.contiguous(),
            core.r_y.contiguous(),
            core.r_b.contiguous(),
            core.r_n.contiguous(),
            core.r_bias.contiguous(),
            logit_saturation_decay,
            core.k_saturation.contiguous(),
            core.r_saturation.contiguous(),
            core.logit_alpha.reshape(()),
            core.log_lambda.reshape(()),
            core.logit_saturation_suppress.reshape(()),
            return_tape=return_cocktail,
            initial_state=initial_state,
            return_final_state=return_final_state,
        )
        core._last_core_backend = (
            "cuda_batched_fused" if selected == "batched_fused" else "cuda_batched_gemm"
        )
    else:
        outputs = runtime.dabsn_core_scan_trainable_fused(
            projected,
            gate_projected,
            core.Ug.weight.contiguous(),
            core.A.weight.contiguous(),
            core.beta.contiguous(),
            core.log_kappa.contiguous(),
            core.logit_recover.contiguous(),
            core.k_s.contiguous(),
            core.k_y.contiguous(),
            core.k_b.contiguous(),
            core.k_n.contiguous(),
            core.k_bias.contiguous(),
            core.r_s.contiguous(),
            core.r_y.contiguous(),
            core.r_b.contiguous(),
            core.r_n.contiguous(),
            core.r_bias.contiguous(),
            logit_saturation_decay,
            core.k_saturation.contiguous(),
            core.r_saturation.contiguous(),
            core.logit_alpha.reshape(()),
            core.log_lambda.reshape(()),
            core.logit_saturation_suppress.reshape(()),
            return_tape=return_cocktail,
            initial_state=initial_state,
            return_final_state=return_final_state,
        )
        core._last_core_backend = "cuda_triton"
    trajectory, novelty, plasticity, expression, write = outputs[:5]
    result: tuple[Tensor, ...]
    if return_cocktail:
        energy, saturation = outputs[5], outputs[6]
        result = trajectory, novelty, plasticity, expression, write, energy, saturation
        final_offset = 7
    elif return_writes:
        result = trajectory, novelty, plasticity, expression, write
        final_offset = 5
    else:
        result = trajectory, novelty, plasticity
        final_offset = 5
    if return_final_state:
        return result, tuple(outputs[final_offset : final_offset + 3])
    return result


def cuda_core_online_forward(core, inputs, initial_state, eligibility_state):
    """Build precise online tapes using the execution-shape backend policy."""

    if not inputs.is_cuda:
        raise TypeError("CUDA online core forward requires CUDA tensors")
    from dabsn.temporal_credit import CoreForwardResult, CoreOnlineTape

    from dabsn.core import project_core_inputs
    from .online_forward import validate_online_forward_dtypes

    validate_online_forward_dtypes(core, inputs, initial_state)
    compute_dtype = torch.float32
    projected, gate_projected = project_core_inputs(core, inputs)
    selected = select_core_backend(
        int(inputs.shape[0]),
        int(core.hidden_dim),
        requested=os.environ.get("DABSN_CORE_BACKEND", "auto"),
        grad_enabled=False,
    )
    from .core_persistent import persistent_core_supported, persistent_forward_tapes

    if persistent_core_supported(projected):
        # One-launch scan with FP32 operands and FP32 tapes: online replay
        # differentiates these values, so autocast must not round y or the
        # recurrent product. FP32 GEMMs follow the matmul precision policy.
        with torch.no_grad():
            from .core_persistent import online_forward_route, recurrent_operand

            from .core_online_replay import online_operands

            # Opt-in (DABSN_ONLINE_OPERANDS): bf16 recurrent operands, FP32
            # accumulation; tapes stay FP32 either way.
            operand = (torch.bfloat16 if online_operands() in ("bf16_forward", "bf16")
                       else torch.float32)
            recurrent = recurrent_operand(core.Ug.weight, core.A.weight, operand)
            params = (
                core.beta, core.log_kappa, core.logit_recover,
                core.k_s, core.k_y, core.k_b, core.k_n, core.k_bias,
                core.r_s, core.r_y, core.r_b, core.r_n, core.r_bias,
                core.logit_saturation_decay, core.k_saturation, core.r_saturation,
                core.logit_alpha, core.log_lambda, core.logit_saturation_suppress,
            )
            # Measured layout (persistent or stepwise); both FP32 operands.
            route = online_forward_route(projected, recurrent, params)
            outputs = persistent_forward_tapes(
                projected,
                gate_projected,
                recurrent,
                params,
                initial_state,
                tape_dtype=compute_dtype,
                online_extras=True,
                route=route,
            )
        selected = "persistent_single_launch"
    elif selected != "persistent":
        from .online_forward import batched_online_forward_tapes

        outputs = batched_online_forward_tapes(core, projected, gate_projected, initial_state)
    else:
        outputs = _runtime().dabsn_core_scan_triton_tape(
            projected,
            gate_projected,
            core.Ug.weight.contiguous(),
            core.A.weight.contiguous(),
            core.beta.contiguous(),
            core.log_kappa.contiguous(),
            core.logit_recover.contiguous(),
            core.k_s.contiguous(),
            core.k_y.contiguous(),
            core.k_b.contiguous(),
            core.k_n.contiguous(),
            core.k_bias.contiguous(),
            core.r_s.contiguous(),
            core.r_y.contiguous(),
            core.r_b.contiguous(),
            core.r_n.contiguous(),
            core.r_bias.contiguous(),
            core.logit_saturation_decay.expand(core.hidden_dim).contiguous(),
            core.k_saturation.contiguous(),
            core.r_saturation.contiguous(),
            logit_alpha=core.logit_alpha.reshape(()),
            log_lambda=core.log_lambda.reshape(()),
            logit_c_suppress=core.logit_saturation_suppress.reshape(()),
            tape_dtype=compute_dtype,
            initial_state=initial_state,
            return_final_state=True,
        )
    trajectory, novelty, plasticity, expression, write, energy, next_saturation, gate = outputs[:8]
    final_state = tuple(outputs[8:11])
    state = int(core.hidden_dim)
    y = trajectory[..., :state]
    next_budget = trajectory[..., state:]
    if selected == "persistent_single_launch":
        # The scan already wrote every replay value; no full-tape glue below.
        (budget, saturation, gate_preactivation, novelty_effective, write_cost,
         recovery) = outputs[11:17]
    else:
        (budget, saturation, gate_preactivation, novelty_effective, write_cost,
         recovery) = _online_tape_values(
            core, initial_state, inputs, y, next_budget, novelty, next_saturation, gate
        )
    tape = CoreOnlineTape(
        inputs=inputs.detach(),
        budget=budget.detach(),
        energy=energy.detach(),
        saturation=saturation.detach(),
        y=y.detach(),
        expression=expression.detach(),
        gate_preactivation=gate_preactivation.detach(),
        gate=gate.detach(),
        novelty=novelty.detach(),
        next_saturation=next_saturation.detach(),
        novelty_effective=novelty_effective.detach(),
        write_cost=write_cost.detach(),
        recovery=recovery.detach(),
        plasticity=plasticity.detach(),
    )
    result = CoreForwardResult(
        trajectory=trajectory.to(inputs.dtype),
        novelty=novelty.to(inputs.dtype),
        plasticity=plasticity.to(inputs.dtype),
        expression=expression.to(inputs.dtype),
        write=write.to(inputs.dtype),
        energy=energy.to(inputs.dtype),
        saturation=next_saturation.to(inputs.dtype),
        final_state=tuple(value.to(inputs.dtype) for value in final_state),
    )
    core._last_core_online_backend = {
        "persistent": "cuda_triton_forward",
        "persistent_single_launch": "cuda_persistent_fp32_forward",
    }.get(selected, "cuda_batched_fp32_forward")
    return result, tape


def _online_tape_values(core, initial_state, inputs, y, next_budget, novelty, next_saturation, gate):
    """Replay values the stepwise scans do not write, rebuilt from their tapes."""
    compute_dtype = torch.float32
    initial_budget, _initial_energy, initial_saturation = (
        value.to(device=inputs.device, dtype=compute_dtype) for value in initial_state
    )
    budget = torch.cat((initial_budget[:, None], next_budget[:, :-1]), dim=1).contiguous()
    saturation = torch.cat(
        (initial_saturation[:, None], next_saturation[:, :-1]), dim=1
    ).contiguous()
    gate_preactivation = (gate * 6.0 - 3.0).contiguous()
    suppress = torch.sigmoid(core.logit_saturation_suppress.float())
    novelty_effective = novelty * (1.0 - suppress * next_saturation)
    k_signal = (
        core.k_s.float() * gate
        + core.k_y.float() * y
        + core.k_b.float() * torch.tanh(budget)
        + core.k_n.float() * novelty_effective
        + core.k_bias.float()
        + core.k_saturation.float() * next_saturation
    )
    r_signal = (
        core.r_s.float() * gate
        + core.r_y.float() * y
        + core.r_b.float() * torch.tanh(budget)
        + core.r_n.float() * novelty_effective
        + core.r_bias.float()
        + core.r_saturation.float() * next_saturation
    )
    write_cost = torch.nn.functional.softplus(core.log_kappa.float()) * torch.exp(
        0.5 * torch.tanh(k_signal)
    )
    recovery = torch.clamp(
        torch.sigmoid(core.logit_recover.float()) * torch.exp(0.5 * torch.tanh(r_signal)),
        0.0,
        1.0,
    )
    return budget, saturation, gate_preactivation, novelty_effective, write_cost, recovery


def cuda_core_online_replay(core, tape, signals, eligibility_state):
    """Native small-state scans and chunk-contracted BLAS matrix credit."""

    if not tape.inputs.is_cuda:
        raise TypeError("CUDA online core replay requires CUDA tensors")
    from dabsn.temporal_credit import core_online_replay_contracted
    if eligibility_state.dtype != torch.float32:
        raise TypeError("native CUDA online replay requires FP32 eligibility")
    from .core_persistent import persistent_core_supported

    if persistent_core_supported(tape.y) and tape.y.dtype == torch.float32:
        from .core_online_replay import core_online_replay_fused

        result = core_online_replay_fused(core, tape, signals, eligibility_state)
        core._last_core_online_backend = "cuda_persistent_forward_fused_replay"
        return result
    result = core_online_replay_contracted(core, tape, signals, eligibility_state)
    core._last_core_online_backend = "cuda_native_forward_contracted_replay"
    return result


def cuda_long_read_online_forward(
    read, write, plasticity, novelty, initial_state, eligibility_state
):
    """Run a direct native channelwise long recurrence."""
    if not write.is_cuda:
        raise TypeError("CUDA online long-read forward requires CUDA tensors")
    from .online_long import long_online_forward
    result = long_online_forward(read, write, plasticity, novelty, initial_state, eligibility_state)
    read._last_long_online_backend = "cuda_native_long_forward"
    return result


def cuda_long_read_online_replay(read, tape, output_gradient, eligibility_state):
    """Run direct native eligibility and bounded input replay."""
    if not tape.write.is_cuda:
        raise TypeError("CUDA online long-read replay requires CUDA tensors")
    from .online_long import long_online_replay
    result = long_online_replay(read, tape, output_gradient, eligibility_state)
    read._last_long_online_backend = "cuda_native_long_forward_replay"
    return result


def _registered_cuda_core_scan(*inputs: Tensor) -> tuple[Tensor, ...]:
    """CUDA implementation for the fixed registered core-scan schema."""

    # The pointer kernels address channel parameters with +h, not tensor strides.
    # In particular the public core passes logit_saturation_decay.expand(H),
    # whose zero stride must be materialized before the Triton launch.
    # Wx and Wgx may be strided [B, T, H] views of a fused [B, T, 2*H] projection;
    # persistent_forward_tapes consumes their row stride directly without copying.
    wx, wgx = inputs[0], inputs[1]
    rest = tuple(value.contiguous() for value in inputs[2:])
    from .core_persistent import persistent_core_preferred, persistent_forward_tapes

    if persistent_core_preferred(wx):
        # One launch for the whole scan (see core_persistent). Same tapes and
        # dtypes as `_batched_forward_tapes`: activation-dtype tapes, GEMM in
        # the activation dtype, FP32 state chain.
        from .core_persistent import recurrent_operand

        recurrent = recurrent_operand(rest[0], rest[1], wx.dtype)
        outputs = persistent_forward_tapes(
            wx, wgx, recurrent, rest[2:21], rest[21:24], tape_dtype=wx.dtype
        )
        return (*outputs[:8], *(value.to(wx.dtype) for value in outputs[8:]))
    inputs = (wx.contiguous(), wgx.contiguous(), *rest)
    requested = os.environ.get("DABSN_CORE_BACKEND", "auto").lower()
    selected = select_core_backend(
        int(wx.shape[0]),
        int(wx.shape[-1]),
        requested=requested,
        grad_enabled=bool(torch.is_grad_enabled()),
    )
    from dabsn.runtime.dispatch import log_routing_once

    log_routing_once(
        "core_scan",
        selected,
        batch=int(wx.shape[0]),
        hidden=int(wx.shape[-1]),
        dtype=str(wx.dtype).replace("torch.", ""),
        requested=requested,
        grad=bool(torch.is_grad_enabled()),
    )
    if selected == "batched" or wx.dtype == torch.float64:
        from .batched_runtime import _batched_forward_tapes

        return _batched_forward_tapes(*inputs)
    runtime = _runtime()
    if selected == "batched_fused":
        return runtime.dabsn_core_scan_batched_fused_forward(*inputs)
    return runtime.dabsn_core_scan_triton_tape(
        *inputs[:20],
        logit_alpha=inputs[20],
        log_lambda=inputs[21],
        logit_c_suppress=inputs[22],
        initial_state=(inputs[23], inputs[24], inputs[25]),
        return_final_state=True,
    )


def cuda_compact_three_way_read(
    read,
    query: Tensor,
    bank_keys: Tensor,
    bank_writes: Tensor,
    next_writes: Tensor,
    cocktail: Tensor,
    bank_cocktail: Tensor,
    bank_key_bias: Tensor,
    bank_admission: Tensor,
    scale: Tensor,
    bank_idx: Tensor,
    bank_valid: Tensor,
    *,
    mode: str,
) -> Tensor:
    if not query.is_cuda:
        raise TypeError("compact CUDA admitted read requires CUDA tensors")
    if mode not in {"seq", "field"}:
        raise ValueError("compact CUDA admitted-read mode must be seq or field")
    runtime = _runtime()
    from .compact_admitted import admitted_three_way_read_compact_dense_bmm
    from .read_flash import admitted_three_way_read_flash, flash_read_supported

    gains = {
        "short_gain": read.short_gain,
        "pad_gain": read.pad_gain,
        "induct_gain": read.induct_gain,
        "cocktail_gain": read.cocktail_gain,
    }
    B, T, N = query.shape[0], query.shape[1], bank_keys.shape[1]
    dense_limit = int(os.environ.get("DABSN_TRAIN_DENSE_MAX_SCORES", "8388608"))

    # FP32 operands at wide H over long banks: cuBLAS-blocked exact read with
    # LSE-only saved state (see kernels/read_chunked.py). Same math and masks.
    from .read_chunked import admitted_three_way_read_chunked, chunked_read_supported

    if query.dtype == torch.float64 or chunked_read_supported(query, bank_keys):
        output = admitted_three_way_read_chunked(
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
            **gains,
        )
        read._last_three_way_backend = (
            "chunked_gemm_trainable" if torch.is_grad_enabled() else "chunked_gemm_infer"
        )
        return output

    if torch.is_grad_enabled():
        # At language-model training sizes the admitted bank is front-packed
        # and modest, so dense BMM does O(T*admitted) work on tensor cores in
        # BOTH forward and backward -- the compact flash forward's legacy
        # backward is one serial program per query. The old dispatch kept BMM
        # only while B*T*admitted <= 8M and fell to that serial path beyond it,
        # so long context (or larger batch) dropped OFF tensor cores exactly
        # when it hurt most. Instead, TILE the query-time axis so every tile
        # stays under the score cap: the read never leaves tensor cores at any
        # context length, and per-tile activations shrink (lower peak memory,
        # so batch can stay larger). Query rows are independent given the bank,
        # so this is bit-identical to the untiled read.
        requested = os.environ.get("DABSN_TRAIN_READ_BACKEND", "fused").lower()
        if requested not in {"fused", "dense_chunked", "dense", "flash"}:
            raise ValueError(
                "DABSN_TRAIN_READ_BACKEND must be fused, dense_chunked, dense, or flash; "
                f"got {requested!r}"
            )
        if requested == "fused" and flash_read_supported(query, bank_keys, cocktail):
            output = admitted_three_way_read_flash(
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
                **gains,
            )
            read._last_three_way_backend = "registered_fused_flash_trainable"
            return output
        if requested == "fused":
            requested = "dense_chunked"
        if requested == "flash":
            from .compact_flash import admitted_three_way_read_compact_flash

            output = admitted_three_way_read_compact_flash(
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
                **gains,
            )
            read._last_three_way_backend = "registered_compact_flash_trainable"
            return output
        score_budget = max(dense_limit, B * T * N) if requested == "dense" else dense_limit
        output = admitted_three_way_read_compact_dense_bmm(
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
            score_budget=score_budget,
            **gains,
        )
        read._last_three_way_backend = (
            "registered_dense_bmm_trainable"
            if score_budget >= B * T * N
            else "registered_dense_bmm_trainable_chunked"
        )
        return output

    # Forward-only. The density dispatcher below picks dense vs flash purely
    # on how full the bank is -- it has no notion of how BIG the resulting
    # score tensor would be. At a large batch or long context the dense
    # branch materializes [B,T,N] scores plus per-read temporaries, which is
    # how a forward pass OOMs on 4 GiB allocations while the training path
    # (which tiles) sails through the same shapes. Query rows are independent
    # given the bank, so apply the same score budget here: bit-identical
    # output, bounded peak, and inference inherits the long-context headroom
    # training already had.
    inference = os.environ.get("DABSN_INFER_READ_BACKEND", "fused").lower()
    if inference not in {"fused", "auto"}:
        raise ValueError(f"DABSN_INFER_READ_BACKEND must be fused or auto; got {inference!r}")
    if inference == "fused" and flash_read_supported(query, bank_keys, cocktail):
        output = admitted_three_way_read_flash(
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
            **gains,
        )
        read._last_three_way_backend = "registered_fused_flash_infer"
        return output
    if B * T * N > dense_limit:
        output = admitted_three_way_read_compact_dense_bmm(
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
            score_budget=dense_limit,
            **gains,
        )
        read._last_three_way_backend = "registered_dense_bmm_infer_chunked"
        return output
    density = 0.0 if N == 0 else float(bank_valid.to(torch.float32).mean().item())
    precision = os.environ.get("DABSN_FLASH_PREC", "tf32x3")
    crossover = runtime._read_crossover_for(
        query.device,
        query.dtype,
        N,
        query.shape[-1],
        precision,
        mode,
    )
    if density >= crossover:
        output = admitted_three_way_read_compact_dense_bmm(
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
            score_budget=max(dense_limit, B * T * N),
            **gains,
        )
        read._last_three_way_backend = "registered_dense_bmm_infer"
        return output
    from .compact_flash import admitted_three_way_read_compact_flash

    output = admitted_three_way_read_compact_flash(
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
        **gains,
    )
    read._last_three_way_backend = "registered_compact_flash_infer"
    return output


def enable_triton_kernels(*, required: bool = False) -> dict[str, bool]:
    global _CORE_OP_CUDA_REGISTERED
    from dabsn.core import DABSNCore
    from dabsn.read import DABSNRead

    if required and not torch.cuda.is_available():
        raise RuntimeError("CUDA was required for DABSN Triton kernels, but is unavailable")
    if required and not triton_available():
        raise RuntimeError("Triton was required for DABSN CUDA kernels, but is unavailable")
    if not triton_available():
        return {"core_scan": False, "admitted_three_way_read": False}
    _runtime()
    from .compact_flash import register_compact_flash_cuda

    register_compact_flash_cuda(_runtime())
    if not _CORE_OP_CUDA_REGISTERED:
        from .batched_runtime import _core_scan_batched_op

        _core_scan_batched_op.register_kernel("cuda")(_registered_cuda_core_scan)
        _CORE_OP_CUDA_REGISTERED = True
    setattr(DABSNCore, "_cuda_native_enabled", True)
    setattr(DABSNCore, "_cuda_native_required", bool(required))
    setattr(DABSNRead, "_cuda_native_enabled", True)
    setattr(DABSNRead, "_cuda_native_required", bool(required))
    setattr(DABSNCore, "_cuda_online_enabled", True)
    return {"core_scan": True, "admitted_three_way_read": True}


def triton_status() -> dict[str, object]:
    from dabsn.core import DABSNCore
    from dabsn.read import DABSNRead

    return {
        "cuda_available": torch.cuda.is_available(),
        "triton_available": triton_available(),
        "core_backend_policy": os.environ.get("DABSN_CORE_BACKEND", "auto"),
        "batched_core_min_batch": int(os.environ.get("DABSN_BATCHED_CORE_MIN_BATCH", "64")),
        "batched_core_min_work": int(os.environ.get("DABSN_BATCHED_CORE_MIN_WORK", "4096")),
        "fused_core_max_h": _fused_max_h_status(),
        "batched_step_compile": os.environ.get("DABSN_BATCHED_STEP_COMPILE", "1") == "1",
        "train_dense_max_scores": int(os.environ.get("DABSN_TRAIN_DENSE_MAX_SCORES", "8388608")),
        "train_read_backend": os.environ.get("DABSN_TRAIN_READ_BACKEND", "fused"),
        "infer_read_backend": os.environ.get("DABSN_INFER_READ_BACKEND", "fused"),
        "long_backend": os.environ.get("DABSN_LONG_BACKEND", "fused"),
        "core_scan_enabled": bool(getattr(DABSNCore, "_cuda_native_enabled", False)),
        "core_online_enabled": bool(getattr(DABSNCore, "_cuda_online_enabled", False)),
        "admitted_three_way_read_enabled": bool(getattr(DABSNRead, "_cuda_native_enabled", False)),
        "import_error": None if _IMPORT_ERROR is None else repr(_IMPORT_ERROR),
    }
