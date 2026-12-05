"""Command-line interface for the canonical DABSN framework."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, cast

import torch
import torch.distributed as torch_dist
import torch.nn.functional as F

from . import __version__
from .checkpoint import (
    build_dabsn_from_checkpoint_config,
    load_dabsn,
)
from .config import DABSNConfig
from .conformance import check_component
from .distributed import inspect_sharded_training_checkpoint
from .kernels import enable as enable_kernels
from .kernels import status as kernel_status
from .memory import DABSNMemory, forward_with_memory, prepare_for_inference
from .model import DABSNSequenceLM, build_dabsn_from_config
from .runtime import (
    autocast_context,
    cleanup_distributed,
    export_dabsn,
    infer,
    load_sharded_model_checkpoint,
    parse_parallel_topology,
    prepare_distributed_model,
    resolve_precision,
    save_distributed_dabsn,
    setup_distributed,
    shard_batch,
    verify_gradients,
)


def _json(value) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def _read_json(path: str | Path) -> dict[str, object]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON config must be an object: {path}")
    return cast(dict[str, object], payload)


def _checkpoint_config(manifest: Mapping[str, object]) -> Mapping[str, object]:
    config = manifest.get("config")
    if not isinstance(config, Mapping):
        raise ValueError("distributed checkpoint manifest has no object-valued config")
    if not all(isinstance(key, str) for key in config):
        raise ValueError("distributed checkpoint config keys must be strings")
    return cast(Mapping[str, object], config)


def _load_config(path: str | Path) -> DABSNConfig:
    return DABSNConfig(**cast(Any, _read_json(path)))


def _build_execution_artifact(
    config: Mapping[str, object],
    *,
    device: torch.device,
    trusted_providers: tuple[str, ...],
):
    if trusted_providers:
        from .components import component_registry
        component_registry.discover()
        for key in trusted_providers:
            component_registry.authorize(key)
    if "model_kind" in config:
        return build_dabsn_from_checkpoint_config(config).to(device)
    return build_dabsn_from_config(DABSNConfig(**cast(Any, dict(config)))).to(device)


def _load_portable_artifact(
    path: str | Path,
    *,
    device: torch.device,
    trusted_providers: tuple[str, ...],
):
    return load_dabsn(
        path,
        map_location=device,
        trusted_providers=trusted_providers,
    )


def _load_data(path: str | Path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "inputs" not in payload:
        raise ValueError("data file must be a dict containing inputs and optional targets")
    return payload


def _loss(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if target.dtype in {torch.int8, torch.int16, torch.int32, torch.int64}:
        return F.cross_entropy(output.reshape(-1, output.shape[-1]), target.reshape(-1))
    return F.mse_loss(output, target)


def _activate_backend(requested: str, device: torch.device) -> dict[str, object]:
    backend = device.type if requested == "auto" else requested
    if backend not in {"reference", "cpu", "cuda"}:
        raise ValueError(f"backend {backend!r} is not supported")
    return enable_kernels(backend, required=True)


def _kernels(args) -> int:
    if args.enable is not None:
        _json(enable_kernels(args.enable, required=args.required))
    else:
        _json(kernel_status())
    return 0


def _doctor(args) -> int:
    config = (
        _load_config(args.config)
        if args.config
        else DABSNConfig(
            input_dim=5,
            out_dim=3,
            hidden_dim=7,
            state_dim=6,
        )
    )
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    backend = _activate_backend(args.backend, device)
    model = build_dabsn_from_config(config, grad_checkpoint=args.grad_checkpoint).to(device)
    sample = torch.randn(args.batch, args.steps, config.input_dim, device=device)
    rows = verify_gradients(model, sample, compile_forward=not args.no_compile)
    _json({"ok": True, "backend": backend["active_backend"], "rows": rows})
    return 0


def _load_execution_model(args, state, precision: str):
    if args.checkpoint_mode == "portable":
        raw = _load_portable_artifact(
            args.checkpoint,
            device=state.device,
            trusted_providers=tuple(args.trust_provider),
        )
        wrapped = prepare_distributed_model(raw, state, precision=precision)
        return raw, wrapped
    manifest = inspect_sharded_training_checkpoint(args.checkpoint)
    raw = _build_execution_artifact(
        _checkpoint_config(manifest),
        device=state.device,
        trusted_providers=tuple(args.trust_provider),
    )
    wrapped = prepare_distributed_model(raw, state, precision=precision)
    load_sharded_model_checkpoint(wrapped, args.checkpoint, state)
    return raw, wrapped


def _evaluate(args) -> int:
    state = setup_distributed(
        args.distributed,
        args.device,
        topology=parse_parallel_topology(args.parallel_axis),
    )
    try:
        precision = resolve_precision(args.precision, state.device)
        backend = _activate_backend(args.backend, state.device)
        _, model = _load_execution_model(args, state, precision)
        payload = _load_data(args.data)
        if "targets" not in payload:
            raise ValueError("evaluation data requires targets")
        inputs = shard_batch(payload["inputs"], state)
        targets = shard_batch(payload["targets"], state)
        model.eval()
        with torch.no_grad(), autocast_context(state.device, precision):
            loss = _loss(model(inputs), targets).detach().float()
        if state.batch_parallel:
            torch_dist.all_reduce(loss, op=torch_dist.ReduceOp.SUM, group=state.data_group)
            loss /= state.data_world_size
        if state.is_main:
            _json(
                {
                    "backend": backend["active_backend"],
                    "batches": state.data_world_size if state.batch_parallel else 1,
                    "distributed": state.report(),
                    "loss": float(loss.cpu()),
                    "precision": precision,
                }
            )
        return 0
    finally:
        cleanup_distributed(state)


def _generate_tokens(
    model: DABSNSequenceLM,
    prompt: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_token_ids: tuple[int, ...],
    temperature: float,
    seed: int,
) -> torch.Tensor:
    if model.layer_spec.read_geometry != "seq":
        raise ValueError("incremental generation requires a language model with seq read geometry")
    if prompt.ndim != 2 or prompt.numel() == 0 or prompt.dtype not in {torch.int32, torch.int64}:
        raise ValueError("generation inputs must be a nonempty [batch, tokens] integer tensor")
    if ((prompt < 0) | (prompt >= model.vocab)).any():
        raise ValueError(f"prompt token IDs must be in [0, {model.vocab})")
    if any(not 0 <= token < model.vocab for token in eos_token_ids):
        raise ValueError(f"--eos-token-id must be in [0, {model.vocab})")

    hidden, raw_memory = forward_with_memory(
        model, prompt, chunk_size=512, extend=True, return_hidden=True,
    )
    scores = model.project_sequence(hidden[:, -1:])[:, -1]
    del hidden

    generator = torch.Generator(device=prompt.device).manual_seed(seed) if temperature else None
    stop_ids = prompt.new_tensor(eos_token_ids, dtype=torch.long) if eos_token_ids else None
    stop_tokens = torch.full_like(scores[:, :1], -1, dtype=torch.long)
    tokens: list[torch.Tensor] = []
    memory = None
    for step in range(max_new_tokens):
        if generator is None:
            token = scores.argmax(dim=-1, keepdim=True)
        else:
            float_scores = scores.float()
            centered = float_scores - float_scores.amax(dim=-1, keepdim=True)
            token = torch.multinomial((centered / temperature).softmax(dim=-1), 1, generator=generator)
        if stop_ids is not None:
            token = torch.where(stop_tokens >= 0, stop_tokens, token)
            stop_tokens = torch.where(torch.isin(token, stop_ids), token, stop_tokens)
        tokens.append(token)
        if step + 1 == max_new_tokens or (stop_ids is not None and (stop_tokens >= 0).all()):
            break
        if memory is None:
            if not isinstance(raw_memory, DABSNMemory):
                raise TypeError("prompt ingestion did not return raw DABSN memory")
            memory = prepare_for_inference(model, raw_memory)
            del raw_memory
        logits, memory = forward_with_memory(model, token, memory, extend=True)
        scores = logits[:, -1]
    return torch.cat(tokens, dim=1)


def _infer(args) -> int:
    generate = args.max_new_tokens is not None
    if generate:
        if args.max_new_tokens < 1:
            raise ValueError("--max-new-tokens must be positive")
        if args.distributed != "none":
            raise ValueError("incremental generation requires --distributed none")
    elif args.eos_token_id or args.temperature != 0.0 or args.seed != 0:
        raise ValueError("--eos-token-id, --temperature and --seed require --max-new-tokens")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        raise ValueError("--temperature must be finite and nonnegative")
    state = setup_distributed(
        args.distributed,
        args.device,
        topology=parse_parallel_topology(args.parallel_axis),
    )
    try:
        precision = resolve_precision(args.precision, state.device)
        backend = _activate_backend(args.backend, state.device)
        raw_model, model = _load_execution_model(args, state, precision)
        payload = _load_data(args.data)
        inputs = shard_batch(payload["inputs"], state)
        positions = payload.get("positions")
        if positions is not None:
            if positions.dim() == 2:
                positions = shard_batch(positions, state)
            else:
                positions = positions.to(state.device)
        model.eval()
        with torch.no_grad(), autocast_context(state.device, precision):
            if generate:
                if positions is not None:
                    raise ValueError("positions are incompatible with --max-new-tokens")
                if not isinstance(raw_model, DABSNSequenceLM):
                    raise ValueError("--max-new-tokens requires a DABSN language-model checkpoint")
                local_output = _generate_tokens(
                    raw_model,
                    inputs,
                    max_new_tokens=args.max_new_tokens,
                    eos_token_ids=tuple(args.eos_token_id),
                    temperature=args.temperature,
                    seed=args.seed,
                )
            else:
                local_output = cast(torch.Tensor, infer(model, inputs, positions=positions)).detach()
        if state.batch_parallel:
            gathered = [torch.empty_like(local_output) for _ in range(state.data_world_size)]
            torch_dist.all_gather(gathered, local_output, group=state.data_group)
            output = torch.cat(gathered, dim=0).cpu()
        else:
            output = local_output.cpu()
        if state.is_main:
            torch.save(output, args.output)
            _json(
                {
                    "backend": backend["active_backend"],
                    "distributed": state.report(),
                    "output": args.output,
                    "precision": precision,
                    "shape": list(output.shape),
                }
            )
        return 0
    finally:
        cleanup_distributed(state)


def _export(args) -> int:
    if args.checkpoint_mode == "portable":
        model = _load_portable_artifact(
            args.checkpoint,
            device=torch.device("cpu"),
            trusted_providers=tuple(args.trust_provider),
        )
        sample = _load_data(args.data)["inputs"] if args.data else None
        export_dabsn(model, args.output, sample_input=sample, format=args.format)
        _json({"format": args.format, "output": args.output})
        return 0
    if args.format == "torch-export":
        raise ValueError("torch-export requires a portable checkpoint")
    state = setup_distributed(
        args.distributed,
        args.device,
        topology=parse_parallel_topology(args.parallel_axis),
    )
    try:
        precision = resolve_precision(args.precision, state.device)
        _, model = _load_execution_model(args, state, precision)
        save_distributed_dabsn(model, args.output, state)
        if state.is_main:
            _json({"format": "safetensors", "output": args.output})
        return 0
    finally:
        cleanup_distributed(state)


def _component_check(args) -> int:
    state = setup_distributed(
        args.distributed,
        args.device,
        topology=parse_parallel_topology(getattr(args, "parallel_axis", ())),
    )
    config = _read_json(args.config)
    dtype = {
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[args.dtype]
    try:
        report = check_component(
            args.provider,
            config,
            device=state.device,
            dtype=dtype,
            trust_provider=args.trust_provider,
            distributed_state=state,
        )
        if state.is_main:
            _json(report.to_dict())
        return 0 if report.passed else 1
    finally:
        cleanup_distributed(state)


def _add_execution_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--device", default="auto")
    command.add_argument("--backend", choices=("auto", "reference", "cpu", "cuda"), default="auto")
    command.add_argument("--distributed", choices=("none", "ddp", "fsdp", "fsdp2"), default="none")
    command.add_argument(
        "--parallel-axis",
        action="append",
        default=[],
        metavar="NAME=SIZE",
        help="repeatable named worker-mesh axis; products must equal the launched workers",
    )
    command.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    command.add_argument(
        "--trust-provider",
        action="append",
        default=[],
        help="authorize an installed provider key for this command; repeatable",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dabsn", description="DABSN recurrent modeling framework")
    parser.add_argument("--version", action="version", version=f"dabsn {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    kernels = commands.add_parser("kernels", help="show or enable native backends")
    kernels.add_argument("--enable", choices=("auto", "reference", "cpu", "cuda"))
    kernels.add_argument("--required", action="store_true")
    kernels.set_defaults(handler=_kernels)

    doctor = commands.add_parser("doctor", help="run compiled-stack gradient preflight")
    doctor.add_argument("--config")
    doctor.add_argument("--batch", type=int, default=2)
    doctor.add_argument("--steps", type=int, default=8)
    doctor.add_argument("--device", default="auto")
    doctor.add_argument("--backend", choices=("auto", "reference", "cpu", "cuda"), default="auto")
    doctor.add_argument("--grad-checkpoint", action="store_true")
    doctor.add_argument("--no-compile", action="store_true")
    doctor.set_defaults(handler=_doctor)

    component = commands.add_parser("component", help="component provider tooling")
    component_commands = component.add_subparsers(dest="component_command", required=True)
    component_check = component_commands.add_parser("check", help="run provider conformance")
    component_check.add_argument("provider")
    component_check.add_argument("--config", required=True)
    component_check.add_argument("--device", default="cpu")
    component_check.add_argument(
        "--distributed",
        choices=("none", "ddp", "fsdp", "fsdp2"),
        default="none",
    )
    component_check.add_argument(
        "--parallel-axis",
        action="append",
        default=[],
        metavar="NAME=SIZE",
        help="repeatable named worker-mesh axis used by provider parallel plans",
    )
    component_check.add_argument(
        "--dtype",
        choices=("fp32", "bf16", "fp16"),
        default="fp32",
    )
    component_check.add_argument(
        "--trust-provider",
        action="store_true",
        help="explicitly authorize importing and executing an installed third-party provider",
    )
    component_check.set_defaults(handler=_component_check)

    evaluate_command = commands.add_parser(
        "evaluate", help="evaluate a portable or sharded checkpoint"
    )
    evaluate_command.add_argument("--checkpoint", required=True)
    evaluate_command.add_argument(
        "--checkpoint-mode", choices=("portable", "sharded"), default="portable"
    )
    evaluate_command.add_argument("--data", required=True)
    _add_execution_arguments(evaluate_command)
    evaluate_command.set_defaults(handler=_evaluate)

    infer_command = commands.add_parser(
        "infer", help="run inference from a portable or sharded checkpoint"
    )
    infer_command.add_argument("--checkpoint", required=True)
    infer_command.add_argument(
        "--checkpoint-mode", choices=("portable", "sharded"), default="portable"
    )
    infer_command.add_argument("--data", required=True)
    infer_command.add_argument("--output", required=True)
    infer_command.add_argument(
        "--max-new-tokens", type=int,
        help="generate this many new token IDs at most from an LM prompt using carried memory",
    )
    infer_command.add_argument(
        "--eos-token-id", type=int, action="append", default=[],
        help="stop each row at this token ID (repeatable)",
    )
    infer_command.add_argument(
        "--temperature", type=float, default=0.0, help="decoding temperature (0: greedy)",
    )
    infer_command.add_argument("--seed", type=int, default=0, help="generation sampling seed")
    _add_execution_arguments(infer_command)
    infer_command.set_defaults(handler=_infer)

    export_command = commands.add_parser(
        "export", help="export SafeTensors weights or a Torch program"
    )
    export_command.add_argument("--checkpoint", required=True)
    export_command.add_argument(
        "--checkpoint-mode", choices=("portable", "sharded"), default="portable"
    )
    export_command.add_argument("--output", required=True)
    export_command.add_argument(
        "--format", choices=("safetensors", "torch-export"), default="safetensors"
    )
    export_command.add_argument("--data")
    _add_execution_arguments(export_command)
    export_command.set_defaults(handler=_export)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
