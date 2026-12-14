"""Task-neutral DABSN framework execution APIs."""

from __future__ import annotations

import os
from functools import wraps
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..checkpoint import save_dabsn
from ..components import ComponentOutput, ResultDeclaration
from ..distributed import clip_grad_norm as distributed_clip_grad_norm
from ..distributed import reduce_declared_results

LossFunction = Callable[[object, object], Tensor]


def _default_loss(output: object, target: object) -> Tensor:
    if not isinstance(output, Tensor) or not isinstance(target, Tensor):
        raise TypeError("structured outputs or targets require an explicit loss_fn")
    if target.dtype in {torch.int8, torch.int16, torch.int32, torch.int64}:
        # Chunk the FP32 upcast so a large [B*T, V] logits tensor never spawns a
        # second full-size FP32 copy; auto-engages only above the element budget
        # and is numerically equivalent to F.cross_entropy otherwise.
        from .loss import chunked_cross_entropy_from_logits

        return chunked_cross_entropy_from_logits(output, target)
    return F.mse_loss(output, target)


def _prepared_sequence_module(model: nn.Module):
    from ..distributed import DABSNSequenceModule
    current = model
    seen = set()
    while isinstance(current, nn.Module) and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, DABSNSequenceModule):
            return current
        current = getattr(current, "module", None)
    return None


def _sequence_forward(model: nn.Module, inputs: object) -> object:
    if _prepared_sequence_module(model) is not None:
        return model(inputs)
    forward_sequence = getattr(model, "forward_sequence", None)
    if callable(forward_sequence):
        return forward_sequence(inputs)
    return model(inputs)


def _training_forward(model: nn.Module, inputs: object) -> ComponentOutput:
    prepared = _prepared_sequence_module(model)
    if prepared is not None:
        if callable(getattr(prepared.body, "forward_with_terms", None)):
            result = model(inputs, with_terms=True)
            if not isinstance(result, ComponentOutput):
                raise TypeError("forward_with_terms must return ComponentOutput")
            return result
        return ComponentOutput(model(inputs))
    forward = getattr(model, "forward_with_terms", None)
    if callable(forward):
        result = forward(inputs)
        if not isinstance(result, ComponentOutput):
            raise TypeError("forward_with_terms must return ComponentOutput")
        return result
    return ComponentOutput(_sequence_forward(model, inputs))


def _chunked_lm_loss(model: nn.Module, inputs: object, targets: object):
    if not (
        os.environ.get("DABSN_FUSED_LINEAR_CE", "0") == "1"
        and isinstance(inputs, Tensor) and inputs.is_cuda
        and inputs.ndim == 2 and isinstance(targets, Tensor)
        and targets.device == inputs.device and targets.dtype == torch.long
        and targets.shape == inputs.shape
    ):
        return None
    from ..model import DABSNSequenceLM
    from .loss import _chunk_rows, chunked_linear_cross_entropy

    if (
        type(model) is not DABSNSequenceLM
        or "forward_with_terms" in vars(model)
        or type(model.readout) is not nn.Linear
    ):
        return None
    readout = model.readout
    if (
        "forward" in vars(readout) or readout._forward_pre_hooks or readout._forward_hooks
        or readout._backward_pre_hooks or readout._backward_hooks
    ):
        return None
    budget = os.environ.get("DABSN_LOSS_CHUNK_SCORES", "")
    if budget.lower() == "off":
        return None
    try:
        budget_value = int(budget) if budget else None
    except ValueError:
        return None
    if _chunk_rows(inputs.numel(), readout.out_features, budget_value) >= inputs.numel():
        return None
    result = model._forward_hidden_with_terms(inputs)
    loss = chunked_linear_cross_entropy(result.value, readout.weight, readout.bias, targets)
    return result, loss


def _post_optimizer_step(model: nn.Module, *, step_applied: bool) -> None:
    action = getattr(model, "post_optimizer_step", None)
    if callable(action):
        action(step_applied=step_applied)
    elif isinstance(getattr(model, "module", None), nn.Module):
        _post_optimizer_step(model.module, step_applied=step_applied)


def _result_declarations(model: nn.Module):
    current = model
    seen: set[int] = set()
    while id(current) not in seen:
        seen.add(id(current))
        if hasattr(current, "loss_declarations") and hasattr(current, "report_declarations"):
            return current.loss_declarations, current.report_declarations
        backbone = getattr(current, "backbone", None)
        if backbone is not None and hasattr(backbone, "loss_declarations"):
            return backbone.loss_declarations, backbone.report_declarations
        child = getattr(current, "module", None)
        if isinstance(child, nn.Module):
            current = child
            continue
        child = getattr(current, "body", None)
        if isinstance(child, nn.Module):
            current = child
            continue
        break
    return (), ()


def _reduced_step_metrics(
    model: nn.Module,
    primary_loss: Tensor,
    result: ComponentOutput,
    distributed_state,
) -> tuple[float, dict[str, Tensor]]:
    loss_declarations, report_declarations = _result_declarations(model)
    if len(loss_declarations) != len(result.loss_terms):
        loss_declarations = tuple(
            ResultDeclaration(f"unnamed_{index}", "mean", "framework")
            for index in range(len(result.loss_terms))
        )
    if len(report_declarations) != len(result.reports):
        report_declarations = tuple(
            ResultDeclaration(f"unnamed_{index}", "none", "none")
            for index in range(len(result.reports))
        )
    enabled = bool(distributed_state is not None and distributed_state.batch_parallel)
    group = distributed_state.data_group if enabled else None
    if enabled:
        reduced_primary = reduce_declared_results(
            (primary_loss,),
            (ResultDeclaration("primary", "mean", "framework"),),
            group=group,
        )[0]
        reduced_terms = reduce_declared_results(
            result.loss_terms,
            loss_declarations,
            group=group,
        )
        reduced_reports = reduce_declared_results(
            result.reports,
            report_declarations,
            group=group,
        )
    else:
        reduced_primary = primary_loss.detach()
        reduced_terms = tuple(term.detach() for term in result.loss_terms)
        reduced_reports = tuple(report.detach() for report in result.reports)
    reduced_total = reduced_primary + sum(
        reduced_terms,
        reduced_primary.new_zeros(()),
    )
    metrics = {"loss": reduced_total.detach()}
    metrics.update(
        {
            f"loss_term/{index}:{declaration.name}": value.detach()
            for index, (declaration, value) in enumerate(
                zip(loss_declarations, reduced_terms)
            )
        }
    )
    metrics.update(
        {
            f"report/{index}:{declaration.name}": value.detach()
            for index, (declaration, value) in enumerate(
                zip(report_declarations, reduced_reports)
            )
        }
    )
    return float(reduced_total.detach().cpu()), metrics


def apply_optimizer_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    scaler: Any | None = None,
) -> bool:
    """Apply one optimizer update and run lifecycle actions only if it happened.

    AMP scalers lower their scale when non-finite gradients cause ``step`` to be
    skipped. Comparing the scale before and after ``update`` is the supported
    device-agnostic signal used by DABSN's CLI and pretrainer. Accumulation
    callers invoke this function only at their update boundary.
    """

    prepare = getattr(optimizer, "prepare_gradients", None)
    if callable(prepare):
        prepare()
    from ..capacity_distributed import synchronize_sparse_row_gradients
    synchronize_sparse_row_gradients(model)
    if scaler is None:
        optimizer.step()
        step_applied = True
    else:
        from ..capacity_distributed import synchronize_capacity_overflow
        synchronize_capacity_overflow(model, optimizer, scaler)
        scale_before = float(scaler.get_scale())
        scaler.step(optimizer)
        scaler.update()
        step_applied = float(scaler.get_scale()) >= scale_before
    _post_optimizer_step(model, step_applied=step_applied)
    return step_applied


def train_step(
    model: nn.Module,
    inputs: object,
    targets: object,
    optimizer: torch.optim.Optimizer,
    *,
    loss_fn: LossFunction | None = None,
    clip_grad_norm: float | None = None,
    distributed_state: Any | None = None,
    metrics_callback: Callable[[dict[str, Tensor]], None] | None = None,
    temporal_state: Any | None = None,
    temporal_chunk_size: int | None = None,
    stream_ids: tuple[str | int, ...] | None = None,
    stream_reset_mask: Tensor | None = None,
    eligibility_batch_mode: str = "vectorized",
    eligibility_lane_group_size: int | None = None,
    scaler: Any | None = None,
):
    if temporal_state is not None:
        return _online_train_step(
            model,
            inputs,
            targets,
            optimizer,
            loss_fn=loss_fn,
            clip_grad_norm=clip_grad_norm,
            distributed_state=distributed_state,
            metrics_callback=metrics_callback,
            temporal_state=temporal_state,
            temporal_chunk_size=temporal_chunk_size,
            stream_ids=stream_ids,
            stream_reset_mask=stream_reset_mask,
            eligibility_batch_mode=eligibility_batch_mode,
            eligibility_lane_group_size=eligibility_lane_group_size,
            scaler=scaler,
        )
    if (
        temporal_chunk_size is not None
        or stream_ids is not None
        or stream_reset_mask is not None
        or eligibility_batch_mode != "vectorized"
        or eligibility_lane_group_size is not None
    ):
        raise ValueError("online chunk/stream arguments require temporal_state")
    from ..distributed import _model_backbone

    backbone = _model_backbone(model)
    if backbone is not None and backbone.temporal_credit == "online":
        raise ValueError("online training requires temporal_state")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    chunked = _chunked_lm_loss(model, inputs, targets) if loss_fn is None else None
    if chunked is None:
        result = _training_forward(model, inputs)
        primary_loss = (loss_fn or _default_loss)(result.value, targets)
    else:
        result, primary_loss = chunked
    loss = primary_loss
    if result.loss_terms:
        for term in result.loss_terms:
            loss = loss + term
    (loss if scaler is None else scaler.scale(loss)).backward()
    prepare = getattr(optimizer, "prepare_gradients", None)
    if callable(prepare):
        prepare()
    if scaler is not None:
        from .optimizer import unscale_training_gradients
        unscale_training_gradients(optimizer, scaler)
    if clip_grad_norm is not None:
        distributed_clip_grad_norm(model, float(clip_grad_norm))
    apply_optimizer_step(model, optimizer, scaler=scaler)
    reduced_loss, metrics = _reduced_step_metrics(
        model,
        primary_loss.detach(),
        result,
        distributed_state,
    )
    if metrics_callback is not None:
        metrics_callback(metrics)
    return reduced_loss


def _online_train_step(
    model: nn.Module,
    inputs: object,
    targets: object,
    optimizer: torch.optim.Optimizer,
    *,
    loss_fn: LossFunction | None,
    clip_grad_norm: float | None,
    distributed_state: Any | None,
    metrics_callback: Callable[[dict[str, Tensor]], None] | None,
    temporal_state,
    temporal_chunk_size: int | None,
    stream_ids: tuple[str | int, ...] | None,
    stream_reset_mask: Tensor | None,
    eligibility_batch_mode: str,
    eligibility_lane_group_size: int | None,
    scaler: Any | None = None,
):
    """Execute one bounded online-credit update using the normal optimizer."""

    from ..temporal_credit import OnlineTemporalState, _online_backbone

    _online_backbone(model).validate_online()
    if not isinstance(temporal_state, OnlineTemporalState):
        raise TypeError("temporal_state must be OnlineTemporalState")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    primary_loss, next_state, output = _online_backward_step(
        model,
        inputs,
        targets,
        loss_fn=loss_fn,
        temporal_state=temporal_state,
        temporal_chunk_size=temporal_chunk_size,
        stream_ids=stream_ids,
        stream_reset_mask=stream_reset_mask,
        eligibility_batch_mode=eligibility_batch_mode,
        eligibility_lane_group_size=eligibility_lane_group_size,
        scaler=scaler,
    )
    prepare = getattr(optimizer, "prepare_gradients", None)
    if callable(prepare):
        prepare()
    if scaler is not None:
        from .optimizer import unscale_training_gradients
        unscale_training_gradients(optimizer, scaler)
    if clip_grad_norm is not None:
        distributed_clip_grad_norm(model, float(clip_grad_norm))
    apply_optimizer_step(model, optimizer, scaler=scaler)
    result = output
    reduced_loss, metrics = _reduced_step_metrics(
        model,
        primary_loss.detach(),
        result,
        distributed_state,
    )
    if metrics_callback is not None:
        metrics_callback(metrics)
    return reduced_loss, next_state


def _online_chunked_lm_loss_eligible(model: nn.Module, inputs: Tensor, targets: Tensor) -> bool:
    if not (
        os.environ.get("DABSN_FUSED_LINEAR_CE", "0") == "1"
        and inputs.is_cuda
        and inputs.ndim == 2
        and targets.device == inputs.device
        and targets.dtype == torch.long
        and targets.shape == inputs.shape
    ):
        return False
    from ..model import DABSNSequenceLM

    if (
        type(model) is not DABSNSequenceLM
        or "forward_sequence_online" in vars(model)
        or type(model.readout) is not nn.Linear
    ):
        return False
    readout = model.readout
    if (
        "forward" in vars(readout) or readout._forward_pre_hooks or readout._forward_hooks
        or readout._backward_pre_hooks or readout._backward_hooks
    ):
        return False
    budget = os.environ.get("DABSN_LOSS_CHUNK_SCORES", "")
    return budget.lower() != "off"


def _share_online_operands(fn):
    @wraps(fn)
    def scoped(model, inputs, targets, **kwargs):
        if isinstance(inputs, Tensor) and inputs.is_cuda and not torch.compiler.is_compiling():
            from ..kernels.core_persistent import online_operand_scope
            with online_operand_scope():
                return fn(model, inputs, targets, **kwargs)
        return fn(model, inputs, targets, **kwargs)
    return scoped


@_share_online_operands
def _online_backward_step(
    model: nn.Module,
    inputs: object,
    targets: object,
    *,
    temporal_state,
    loss_fn: LossFunction | None = None,
    temporal_chunk_size: int | None = None,
    stream_ids: tuple[str | int, ...] | None = None,
    stream_reset_mask: Tensor | None = None,
    eligibility_batch_mode: str = "vectorized",
    eligibility_lane_group_size: int | None = None,
    loss_scale: float = 1.0,
    accumulation_position: int | None = None,
    scaler: Any | None = None,
):
    """Backpropagate one online microbatch without touching optimizer state."""

    from ..temporal_credit import (
        OnlineTemporalState,
        _online_backbone,
        _merge_online_temporal_states,
        _slice_online_temporal_state,
        bind_online_temporal_contract,
        finalize_online_temporal_state,
        prepare_online_temporal_state,
    )

    if not isinstance(temporal_state, OnlineTemporalState):
        raise TypeError("temporal_state must be OnlineTemporalState")
    _online_backbone(model).validate_online()
    if not isinstance(inputs, Tensor) or not isinstance(targets, Tensor):
        raise TypeError("online training currently requires tensor inputs and targets")
    if inputs.dim() < 2 or targets.shape[:2] != inputs.shape[:2]:
        raise ValueError("online inputs and targets must share [B,T]")
    batch, total_steps = int(inputs.shape[0]), int(inputs.shape[1])
    if batch != temporal_state.batch_size or total_steps <= 0:
        raise ValueError("online input shape does not match temporal state")
    chunk_size = total_steps if temporal_chunk_size is None else int(temporal_chunk_size)
    if chunk_size <= 0:
        raise ValueError("temporal_chunk_size must be positive")
    from ..temporal_credit import _online_blocks

    (layer,) = _online_blocks(model)
    if chunk_size < total_steps and layer.read_geometry != "seq":
        raise ValueError(
            "bounded multi-chunk online training requires seq read geometry; "
            "noncausal field/hybrid blocks: [0]"
        )
    if stream_ids is None:
        if temporal_state.stream_policy == "carry_lanes":
            raise ValueError("carry_lanes requires explicit stream_ids on every update")
        resolved_stream_ids = temporal_state.stream_ids
    else:
        resolved_stream_ids = tuple(stream_ids)
    prepared = prepare_online_temporal_state(
        model,
        temporal_state,
        stream_ids=resolved_stream_ids,
        stream_reset_mask=stream_reset_mask,
    )
    if eligibility_batch_mode not in {"vectorized", "lane_grouped"}:
        raise ValueError("eligibility_batch_mode must be vectorized or lane_grouped")
    if eligibility_batch_mode == "vectorized":
        if eligibility_lane_group_size is not None:
            raise ValueError("eligibility_lane_group_size requires lane_grouped mode")
        group_size = batch
    else:
        if eligibility_lane_group_size is None or int(eligibility_lane_group_size) <= 0:
            raise ValueError("lane_grouped mode requires a positive eligibility_lane_group_size")
        group_size = min(batch, int(eligibility_lane_group_size))
    prepared = bind_online_temporal_contract(
        prepared,
        temporal_chunk_size=chunk_size,
        eligibility_batch_mode=eligibility_batch_mode,
        eligibility_lane_group_size=eligibility_lane_group_size,
    )
    if not torch.isfinite(torch.tensor(float(loss_scale))) or float(loss_scale) < 0:
        raise ValueError("loss_scale must be finite and non-negative")

    forward_online = (None if _prepared_sequence_module(model) is not None
                      else getattr(model, "forward_sequence_online", None))
    loss_declarations, report_declarations = _result_declarations(model)
    with_terms = bool(loss_declarations or report_declarations)
    group_states = []
    group_outputs = []
    weighted_losses: list[Tensor] = []
    weighted_terms: list[list[Tensor]] = [[] for _ in loss_declarations]
    reports: list[list[Tensor]] = [[] for _ in report_declarations]
    for lane_start in range(0, batch, group_size):
        lane_stop = min(batch, lane_start + group_size)
        next_state = _slice_online_temporal_state(prepared, lane_start, lane_stop)
        # The final slice owns the remaining references it needs. Keeping
        # its parent here pins the initial B x S x H matrices for every chunk.
        if lane_stop == batch:
            del prepared
        reset_cache = None
        step_cache = None
        if inputs.is_cuda and not torch.compiler.is_compiling() and not torch.cuda.is_current_stream_capturing():
            from ..kernels.core_persistent import _ONLINE_OPERANDS
            step_cache = _ONLINE_OPERANDS.get()
            if step_cache is not None:
                # Preallocate growing read-bank buffer once for multi-chunk steps
                # to eliminate O(T^2 / chunk) torch.cat copies.
                if (chunk_size < total_steps and layer.read_geometry == "seq"
                        and not getattr(layer, "_online_bank_capacity", None)
                        and os.environ.get("DABSN_ONLINE_GROWING_BANK", "0") == "1"):
                    existing_bank = next_state.layers[0].read_bank
                    existing_len = int(existing_bank["write"].shape[1]) if existing_bank else 0
                    step_cache["growing_bank"] = {
                        "batch": lane_stop - lane_start,
                        "capacity": existing_len + total_steps,
                        "length": existing_len,
                        "buffers": None,
                    }
                else:
                    step_cache.pop("growing_bank", None)
        # Only this private, fresh reset is disposable. Never adopt a
        # caller's carry or a later chunk's eligibility as scratch space.
        if (step_cache is not None and next_state.stream_policy == "reset_each_batch"
                and eligibility_batch_mode == "vectorized"):
            reset_cache = step_cache
            fresh = next_state.layers[0].core_eligibility
            reset_cache["fresh_core_reset"] = (fresh, tuple(t._version for t in fresh.tensors()[:4]))
            del fresh
        use_chunked_online_ce = (
            loss_fn is None
            and _online_chunked_lm_loss_eligible(model, inputs, targets)
        )
        for start in range(0, total_steps, chunk_size):
            stop = min(total_steps, start + chunk_size)
            chunk_inputs = inputs[lane_start:lane_stop, start:stop]
            chunk_targets = targets[lane_start:lane_stop, start:stop]
            if step_cache is not None and os.environ.get("DABSN_ONLINE_INPLACE_ELIG", "1") != "0":
                # Every chunk inside _online_backward_step owns a private CoreEligibilityState
                # (freshly created by prepare_online_temporal_state or the previous chunk),
                # never aliased to caller's incoming temporal_state.
                priv = next_state.layers[0].core_eligibility
                step_cache["private_core_elig"] = (priv, tuple(t._version for t in priv.tensors()[:4]))
                del priv
            chunk_loss = None
            if use_chunked_online_ce and callable(getattr(model, "forward_hidden_online", None)):
                from .loss import chunked_linear_cross_entropy
                hidden_res, pending_state = model.forward_hidden_online(
                    chunk_inputs, next_state, with_terms=with_terms
                )
                if isinstance(hidden_res, ComponentOutput):
                    hidden_val = cast(Tensor, hidden_res.value)
                    terms = hidden_res.loss_terms
                    if len(hidden_res.reports) != len(reports):
                        raise RuntimeError("online report count changed")
                    for index, values in enumerate(reports):
                        values.append(hidden_res.reports[index].detach())
                else:
                    hidden_val = hidden_res
                    terms = ()
                if len(terms) != len(loss_declarations):
                    raise RuntimeError("online component loss-term count changed")
                chunk_loss = chunked_linear_cross_entropy(
                    hidden_val, model.readout.weight, model.readout.bias, chunk_targets
                )
                output = hidden_val
                result = hidden_res
            elif callable(forward_online):
                if with_terms:
                    result, pending_state = forward_online(
                        chunk_inputs, next_state, with_terms=True
                    )
                else:
                    result, pending_state = forward_online(chunk_inputs, next_state)
            else:
                result = model(
                    chunk_inputs,
                    temporal_state=next_state,
                    with_terms=with_terms,
                )
                if not isinstance(result, tuple) or len(result) != 2:
                    raise TypeError("prepared model did not return online output and state")
                result, pending_state = result
            if chunk_loss is None:
                if isinstance(result, ComponentOutput):
                    output = cast(Tensor, result.value)
                    terms = result.loss_terms
                    if len(result.reports) != len(reports):
                        raise RuntimeError("online report count changed")
                    for index, values in enumerate(reports):
                        values.append(result.reports[index].detach())
                else:
                    output = result
                    terms = ()
                if len(terms) != len(loss_declarations):
                    raise RuntimeError("online component loss-term count changed")
                chunk_loss = (loss_fn or _default_loss)(output, chunk_targets)
            weight = (
                float(lane_stop - lane_start)
                / float(batch)
                * float(stop - start)
                / float(total_steps)
            )
            weighted_loss = chunk_loss * weight
            weighted_aux = sum(
                (term * weight for term in terms),
                weighted_loss.new_zeros(()),
            )
            backward_loss = (weighted_loss + weighted_aux) * float(loss_scale)
            (backward_loss if scaler is None else scaler.scale(backward_loss)).backward()
            weighted_losses.append(weighted_loss.detach())
            for index, values in enumerate(weighted_terms):
                values.append(terms[index].detach() * weight)
            next_state = finalize_online_temporal_state(pending_state)
            if reset_cache is not None:
                # A fallback replay may not consume the private reset marker.
                reset_cache.pop("fresh_core_reset", None)
                reset_cache = None
            if step_cache is not None:
                step_cache.pop("private_core_elig", None)
            if stop == total_steps:
                group_outputs.append(output.detach())
            # Drop the previous frame and logits before the next forward.
            del pending_state, result, output, terms, chunk_loss, weighted_loss, weighted_aux, backward_loss
        if step_cache is not None:
            step_cache.pop("growing_bank", None)
        group_states.append(next_state)
    completed = _merge_online_temporal_states(tuple(group_states))
    if accumulation_position is not None:
        completed = OnlineTemporalState(
            layers=completed.layers,
            stream_policy=completed.stream_policy,
            stream_ids=completed.stream_ids,
            pending_reset_mask=completed.pending_reset_mask,
            engram_suffix=completed.engram_suffix,
            chunk_position=completed.chunk_position,
            accumulation_position=int(accumulation_position),
            temporal_chunk_size=completed.temporal_chunk_size,
            eligibility_batch_mode=completed.eligibility_batch_mode,
            eligibility_lane_group_size=completed.eligibility_lane_group_size,
            schema_version=completed.schema_version,
        )
    aggregate_terms = tuple(torch.stack(values).sum() for values in weighted_terms)
    # Each router report describes its own dispatch. Preserve per-dispatch
    # counts and ratios when an update contains multiple work units.
    grouped_reports = tuple(items[0] if len(items) == 1 else torch.stack(items) for items in reports)
    final_output = group_outputs[0] if len(group_outputs) == 1 else torch.cat(group_outputs, dim=0)
    result = ComponentOutput(final_output, aggregate_terms, grouped_reports)
    return torch.stack(weighted_losses).sum(), completed, result


def train(
    model: nn.Module,
    batches: Iterable[tuple[object, object]],
    optimizer: torch.optim.Optimizer,
    *,
    steps: int | None = None,
    loss_fn: LossFunction | None = None,
    clip_grad_norm: float | None = None,
    distributed_state: Any | None = None,
    metrics_callback: Callable[[dict[str, Tensor]], None] | None = None,
) -> list[float]:
    losses: list[float] = []
    for index, (inputs, targets) in enumerate(batches):
        if steps is not None and index >= int(steps):
            break
        losses.append(
            train_step(
                model,
                inputs,
                targets,
                optimizer,
                loss_fn=loss_fn,
                clip_grad_norm=clip_grad_norm,
                distributed_state=distributed_state,
                metrics_callback=metrics_callback,
            )
        )
    return losses


@torch.no_grad()
def evaluate(
    model: nn.Module,
    batches: Iterable[tuple[object, object]],
    *,
    loss_fn: LossFunction | None = None,
) -> dict[str, float | int]:
    model.eval()
    losses: list[float] = []
    for inputs, targets in batches:
        output = _sequence_forward(model, inputs)
        losses.append(float((loss_fn or _default_loss)(output, targets)))
    if not losses:
        raise ValueError("evaluate requires at least one batch")
    return {
        "loss": sum(losses) / len(losses),
        "batches": len(losses),
    }


@torch.no_grad()
def infer(
    model: nn.Module,
    inputs: object,
    *,
    positions: Tensor | None = None,
) -> object:
    model.eval()
    forward_hidden = getattr(model, "forward_hidden", None)
    if callable(forward_hidden):
        hidden = forward_hidden(inputs)
        typed_model = cast(Any, model)
        if positions is None:
            return typed_model.project_sequence(hidden)
        return typed_model.project_positions(hidden, positions)
    if positions is None:
        return model(inputs)
    return model(inputs, positions)


def export_dabsn(
    model: nn.Module,
    path: str | Path,
    *,
    sample_input: Tensor | None = None,
    format: str = "safetensors",
) -> None:
    """Export clean construction metadata and weights, or a Torch program."""

    destination = Path(path)
    normalized = format.lower()
    if normalized in {"weights", "safetensors"}:
        save_dabsn(cast(Any, model), destination)
        return
    if normalized == "torch-export":
        if sample_input is None:
            raise ValueError("torch-export requires sample_input")
        exported = torch.export.export(model, (sample_input,))
        torch.export.save(exported, destination)
        return
    raise ValueError("format must be safetensors or torch-export")


def verify_gradients(
    model: nn.Module,
    sample_input: object,
    *,
    loss_builder: Callable[[Any], Tensor] | None = None,
    compile_forward: bool = True,
    backend: str = "aot_eager",
) -> list[dict[str, object]]:
    """Fail loudly when a trainable graph stage is disconnected or non-finite."""

    model.train()
    model.zero_grad(set_to_none=True)
    forward = getattr(model, "forward_sequence", None)
    if not callable(forward):
        forward = model.forward
    if compile_forward:
        forward = torch.compile(forward, backend=backend, dynamic=False)
    output = forward(sample_input)
    if loss_builder is None:
        from torch.utils._pytree import tree_flatten

        leaves, _ = tree_flatten(output)
        tensors = [value for value in leaves if torch.is_tensor(value)]
        if not tensors:
            raise ValueError("gradient verification output PyTree has no tensors")
        loss = sum(
            (tensor.float().square().mean() for tensor in tensors),
            tensors[0].new_zeros(()),
        )
    else:
        loss = loss_builder(output)
    if loss.requires_grad:
        loss.backward()

    from ..model import DABSNBlock
    blocks = tuple(m for m in model.modules() if isinstance(m, DABSNBlock))
    if blocks:
        rows: list[dict[str, object]] = []
        failures: list[int] = []
        for index, block in enumerate(blocks):
            core_gradient = block.core.W.weight.grad
            gain_gradient = block.read_gain.grad
            core_norm = 0.0 if core_gradient is None else float(core_gradient.detach().norm())
            gain_norm = 0.0 if gain_gradient is None else float(gain_gradient.detach().abs().max())
            finite = bool(torch.isfinite(torch.tensor([core_norm, gain_norm])).all().item())
            capacity = getattr(block, "capacity_module", None)
            if capacity is not None:
                capacity_gradients = [parameter.grad for parameter in capacity.parameters() if parameter.requires_grad]
                finite = finite and all(gradient is not None and bool(torch.isfinite(
                    gradient.coalesce().values() if gradient.is_sparse else gradient).all().item())
                    for gradient in capacity_gradients)
            ok = finite and core_norm > 0.0 and gain_norm > 0.0
            rows.append(
                {
                    "kind": "dabsn_block",
                    "block": index,
                    "core_weight_grad_norm": core_norm,
                    "read_gain_grad_norm": gain_norm,
                    "finite": finite,
                    "ok": ok,
                }
            )
            if not ok:
                failures.append(index)
        if failures:
            raise RuntimeError(
                f"DABSN compiled-stack gradient preflight failed for blocks {failures}: {rows}"
            )
        return rows

    stages = (("model", model),)

    rows = []
    component_failures: list[str] = []
    for stage_name, stage in stages:
        parameters = tuple(parameter for parameter in stage.parameters() if parameter.requires_grad)
        gradients = tuple(parameter.grad.coalesce().values() if parameter.grad.is_sparse else parameter.grad
                          for parameter in parameters if parameter.grad is not None)
        finite = all(bool(torch.isfinite(gradient).all().item()) for gradient in gradients)
        if gradients:
            squared_norm = sum(
                (gradient.detach().double().square().sum() for gradient in gradients),
                gradients[0].new_zeros((), dtype=torch.float64),
            )
            gradient_norm = float(squared_norm.sqrt())
        else:
            gradient_norm = 0.0
        trainable = bool(parameters)
        ok = (not trainable) or (bool(gradients) and finite and gradient_norm > 0.0)
        rows.append(
            {
                "kind": "component",
                "component": stage_name,
                "trainable_parameters": sum(parameter.numel() for parameter in parameters),
                "parameters_with_gradients": len(gradients),
                "gradient_norm": gradient_norm,
                "finite": finite,
                "ok": ok,
            }
        )
        if not ok:
            component_failures.append(stage_name)
    if component_failures:
        raise RuntimeError(
            "compiled graph gradient preflight failed for components "
            f"{component_failures}: {rows}"
        )
    return rows
