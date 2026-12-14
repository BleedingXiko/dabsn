"""Self-describing, non-pickle DABSN model checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence, TypedDict, cast

import torch
from torch import Tensor

from .config import DABSNConfig, TemporalCreditMode
from .events import EventCode, emit_event
from .model import (
    DABSNModel,
    DABSNSequenceLM,
    DABSNTaskModel,
    build_dabsn_from_config,
)

Model = DABSNModel | DABSNTaskModel | DABSNSequenceLM

CHECKPOINT_FORMAT = "dabsn-model"
CHECKPOINT_VERSION = 3
MAX_METADATA_BYTES = 1_048_576
MAX_METADATA_DEPTH = 32
MAX_METADATA_NODES = 100_000
MAX_METADATA_STRING = 65_536


class CheckpointInspection(TypedDict):
    format: str
    version: int
    config: dict[str, object]
    extra: dict[str, object]
    shared: dict[str, str]
    manifest: dict[str, object]


def _int(value: object) -> int:
    return int(cast(Any, value))


def _float(value: object) -> float:
    return float(cast(Any, value))


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return cast(Mapping[str, object], value)


def _introspect_config(model: DABSNModel | DABSNTaskModel) -> DABSNConfig:
    backbone = model.backbone
    spec = backbone.layer_spec
    task = isinstance(model, DABSNTaskModel)
    return DABSNConfig(
        input_dim=model.raw_input_dim if task else model.input_dim,
        adapter_dim=model.model_input_dim if task else None,
        hidden_dim=spec.hidden_dim,
        state_dim=spec.state_dim,
        geometry=spec.read_geometry,
        tensor_parallel_axis=spec.tensor_parallel_axis,
        capacity=spec.capacity,
        out_dim=model.out_dim,
        input_adapter=model.input_adapter_kind if task else "identity",
        output_adapter=model.output_adapter_kind,
        residual=backbone.layer.residual,
        mlp_ratio=backbone.layer.mlp_ratio,
        moe=backbone.moe_config,
        temporal_credit=model.temporal_credit,
    )


def dabsn_config_dict(model: Model) -> dict[str, object]:
    if isinstance(model, DABSNSequenceLM):
        spec = model.layer_spec
        config = {
            "model_kind": "sequence_lm",
            "vocab": model.vocab,
            "embedding_dim": model.embedding_dim,
            "hidden_dim": spec.hidden_dim,
            "state_dim": spec.state_dim,
            "read_geometry": spec.read_geometry,
            "tensor_parallel_axis": spec.tensor_parallel_axis,
            "capacity": None if spec.capacity is None else asdict(spec.capacity),
            "tie_embeddings": model.tie_embeddings,
            "residual": model.residual,
            "mlp_ratio": model.mlp_ratio,
            "moe": model.backbone.moe_config,
            "temporal_credit": model.temporal_credit,
        }
        if model.engram is not None:
            config["engram"] = model.engram.config.to_metadata()
    else:
        config = asdict(getattr(model, "_dabsn_config", None) or _introspect_config(model))
        config["model_kind"] = "task" if isinstance(model, DABSNTaskModel) else "model"
    config["grad_checkpoint"] = model.backbone.grad_checkpoint
    return config


def build_dabsn_from_checkpoint_config(config: Mapping[str, object]) -> Model:
    settings = dict(config)
    kind = settings.pop("model_kind", None)
    if kind == "sequence_lm":
        return DABSNSequenceLM(**cast(Any, settings))
    if kind not in {"model", "task"}:
        raise ValueError(f"unknown DABSN checkpoint model kind {kind!r}")
    recompute = bool(settings.pop("grad_checkpoint", False))
    return build_dabsn_from_config(DABSNConfig(**cast(Any, settings)), grad_checkpoint=recompute)


def _storage_identity(tensor: Tensor) -> tuple[int, int, tuple[int, ...], tuple[int, ...]]:
    try:
        pointer = tensor.untyped_storage().data_ptr()
    except AttributeError:
        pointer = tensor.storage().data_ptr()
    return int(pointer), int(tensor.storage_offset()), tuple(tensor.shape), tuple(tensor.stride())


def _deduplicate_state_dict(
    state_dict: Mapping[str, Tensor],
) -> tuple[dict[str, Tensor], dict[str, str]]:
    saved: dict[str, Tensor] = {}
    shared: dict[str, str] = {}
    seen: dict[tuple[int, int, tuple[int, ...], tuple[int, ...]], str] = {}
    for name, tensor in state_dict.items():
        identity = _storage_identity(tensor)
        if identity in seen:
            shared[name] = seen[identity]
        else:
            seen[identity] = name
            saved[name] = tensor.detach().cpu().contiguous()
    return saved, shared


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _validate_metadata_value(
    value: object, *, depth: int = 0, nodes: list[int] | None = None
) -> None:
    if nodes is None:
        nodes = [0]
    nodes[0] += 1
    if nodes[0] > MAX_METADATA_NODES:
        raise ValueError("DABSN metadata exceeds the node limit")
    if depth > MAX_METADATA_DEPTH:
        raise ValueError("DABSN metadata exceeds the nesting limit")
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("DABSN metadata contains a non-finite number")
        return
    if isinstance(value, str):
        if len(value.encode("utf-8")) > MAX_METADATA_STRING:
            raise ValueError("DABSN metadata string exceeds the size limit")
        return
    if isinstance(value, list):
        for item in value:
            _validate_metadata_value(item, depth=depth + 1, nodes=nodes)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("DABSN metadata object keys must be strings")
            _validate_metadata_value(key, depth=depth + 1, nodes=nodes)
            _validate_metadata_value(item, depth=depth + 1, nodes=nodes)
        return
    raise ValueError(f"DABSN metadata contains unsupported type {type(value).__name__}")


def _bounded_json_load(raw: str, label: str) -> object:
    if len(raw.encode("utf-8")) > MAX_METADATA_BYTES:
        raise ValueError(f"DABSN {label} metadata exceeds the size limit")
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid DABSN {label} JSON") from exc
    _validate_metadata_value(value)
    return value


def _manifest(config: Mapping[str, object], shared: Mapping[str, str]) -> dict[str, object]:
    return {
        "format": CHECKPOINT_FORMAT,
        "schema_version": CHECKPOINT_VERSION,
        "construction": "dabsn",
        "config_digest": hashlib.sha256(_canonical_json(config).encode("utf-8")).hexdigest(),
        "tied_tensors": dict(shared),
    }


def save_dabsn_state(
    state_dict: Mapping[str, Tensor],
    config: Mapping[str, object],
    path: str | Path,
    *,
    extra: Mapping[str, object] | None = None,
) -> None:
    """Validate, fsync, and atomically write a portable SafeTensors file."""

    from safetensors.torch import save_file

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tensors, shared = _deduplicate_state_dict(state_dict)
    for name, tensor in state_dict.items():
        if not isinstance(name, str) or not name:
            raise ValueError("checkpoint tensor names must be non-empty strings")
        if not isinstance(tensor, Tensor):
            raise TypeError(f"checkpoint value {name!r} is not a tensor")
    config_data = dict(config)
    extra_data = dict(extra or {})
    _validate_metadata_value(config_data)
    _validate_metadata_value(extra_data)
    manifest = _manifest(config_data, shared)
    metadata = {
        "format": CHECKPOINT_FORMAT,
        "version": str(CHECKPOINT_VERSION),
        "config": _canonical_json(config_data),
        "extra": _canonical_json(extra_data),
        "shared": _canonical_json(shared),
        "manifest": _canonical_json(manifest),
    }
    for label, raw in metadata.items():
        if len(raw.encode("utf-8")) > MAX_METADATA_BYTES:
            raise ValueError(f"DABSN {label} metadata exceeds the size limit")
    temporary = destination.with_name(destination.name + f".tmp.{os.getpid()}")
    try:
        emit_event(
            EventCode.CHECKPOINT_TRANSACTION,
            component_id=None,
            phase="staging",
            destination=str(destination),
            temporary=str(temporary),
        )
        save_file(tensors, str(temporary), metadata=metadata)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        try:
            directory = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except OSError:
            # Some filesystems do not support directory fsync. The file itself
            # is still flushed before atomic replacement.
            pass
        emit_event(
            EventCode.CHECKPOINT_TRANSACTION,
            component_id=None,
            phase="committed",
            destination=str(destination),
        )
    finally:
        temporary.unlink(missing_ok=True)


def save_dabsn(
    model: Model,
    path: str | Path,
    *,
    extra: Mapping[str, object] | None = None,
) -> None:
    """Save ``model`` as a self-describing SafeTensors checkpoint."""

    save_dabsn_state(
        model.state_dict(),
        dabsn_config_dict(model),
        path,
        extra=extra,
    )


def inspect_dabsn(path: str | Path) -> CheckpointInspection:
    """Read clean checkpoint metadata without allocating model tensors."""

    from safetensors import safe_open

    source = Path(path)
    try:
        with safe_open(str(source), framework="pt") as checkpoint:
            metadata = checkpoint.metadata() or {}
    except Exception as exc:
        raise ValueError(f"{source} is not a readable SafeTensors checkpoint") from exc
    if metadata.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{source} is not a {CHECKPOINT_FORMAT} checkpoint")
    version = int(metadata.get("version", "0"))
    if version != CHECKPOINT_VERSION:
        raise ValueError(f"unsupported {CHECKPOINT_FORMAT} version {version}; expected {CHECKPOINT_VERSION}")
    try:
        config = _bounded_json_load(metadata["config"], "config")
        extra = _bounded_json_load(metadata.get("extra", "{}"), "extra")
        shared = _bounded_json_load(metadata.get("shared", "{}"), "shared")
        manifest = _bounded_json_load(metadata["manifest"], "manifest")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{source} has invalid DABSN metadata") from exc
    if not isinstance(config, dict) or not isinstance(extra, dict) or not isinstance(shared, dict):
        raise ValueError(f"{source} has invalid DABSN metadata objects")
    if any(not isinstance(key, str) or not isinstance(value, str) for key, value in shared.items()):
        raise ValueError(f"{source} has invalid shared-tensor metadata")
    if not isinstance(manifest, dict):
        raise ValueError(f"{source} has invalid DABSN manifest")
    if manifest != _manifest(config, shared):
        raise ValueError("checkpoint manifest does not match its construction metadata")
    if manifest.get("schema_version") != version:
        raise ValueError(f"{source} metadata versions disagree")
    return {
        "format": CHECKPOINT_FORMAT,
        "version": version,
        "config": cast(dict[str, object], config),
        "extra": cast(dict[str, object], extra),
        "shared": cast(dict[str, str], shared),
        "manifest": cast(dict[str, object], manifest),
    }


def load_dabsn(
    path: str | Path,
    *,
    map_location: str | torch.device | None = None,
    strict: bool = True,
    trusted_providers: Sequence[str] = (),
    temporal_credit: TemporalCreditMode | None = None,
) -> Model:
    """Load only the clean DABSN SafeTensors format; no legacy pickle fallback."""

    from safetensors.torch import load_file

    source = Path(path)
    metadata = inspect_dabsn(source)
    device = torch.device("cpu" if map_location is None else map_location)
    config = dict(metadata["config"])
    if temporal_credit is not None:
        if temporal_credit not in {"bptt", "online"}:
            raise ValueError("temporal_credit must be bptt or online")
        config["temporal_credit"] = temporal_credit
    if trusted_providers:
        from .components import component_registry
        component_registry.discover()
        for key in trusted_providers:
            component_registry.authorize(key)
    model = build_dabsn_from_checkpoint_config(config).to(device)
    state_dict = load_file(str(source), device=str(device))
    for duplicate, original in metadata["shared"].items():
        if original not in state_dict:
            raise ValueError(
                f"checkpoint shared tensor {duplicate!r} refers to missing {original!r}"
            )
        state_dict[duplicate] = state_dict[original]
    model.load_state_dict(state_dict, strict=strict)
    return model


def _save_pretrained(model: DABSNSequenceLM, directory: str | os.PathLike) -> None:
    from tempfile import TemporaryDirectory

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    config = root / "config.json"
    weights = root / "model.safetensors"
    for target in (config, weights):
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
    with TemporaryDirectory(dir=root) as staging:
        staged = Path(staging) / weights.name
        save_dabsn(model, staged)
        metadata = _canonical_json(inspect_dabsn(staged)["config"])
        staged_config = Path(staging) / config.name
        staged_config.write_text(metadata, encoding="utf-8")
        # Publish only complete files. Hard links fail if a concurrent export won.
        os.link(staged_config, config)
        try:
            os.link(staged, weights)
        except OSError:
            if config.exists() and config.samefile(staged_config):
                config.unlink()
            raise


def _load_pretrained(path: str | os.PathLike, *, map_location, trusted_providers) -> DABSNSequenceLM:
    source = Path(path)
    weights = source / "model.safetensors" if source.is_dir() else source
    config = inspect_dabsn(weights)["config"]
    if config.get("model_kind") != "sequence_lm":
        raise ValueError("expected a DABSNSequenceLM checkpoint")
    if source.is_dir():
        with (source / "config.json").open("rb") as stream:
            raw = stream.read(MAX_METADATA_BYTES + 1).decode("utf-8")
        if _canonical_json(_bounded_json_load(raw, "config")) != _canonical_json(config):
            raise ValueError("config.json disagrees with model.safetensors")
    model = load_dabsn(weights, map_location=map_location, trusted_providers=trusted_providers)
    if not isinstance(model, DABSNSequenceLM):
        raise TypeError("expected a DABSNSequenceLM checkpoint")
    return model


def artifact_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _legacy_single_block_config(metadata, names):
    """Recognize the plain v2 single-Block LM, without loading arbitrary providers."""
    cfg = _bounded_json_load(metadata.get("config", "{}"), "config")
    manifest = _bounded_json_load(metadata.get("manifest", "{}"), "manifest")
    shared = _bounded_json_load(metadata.get("shared", "{}"), "shared")
    if not isinstance(cfg, dict) or not isinstance(manifest, dict) or shared != {}:
        raise ValueError("unsupported v2 checkpoint metadata or shared tensors")
    allowed = {"model_kind", "depth", "layers", "vocab", "hidden_dim", "state_dim",
               "residual", "temporal_credit", "tie_embeddings", "grad_checkpoint",
               "mlp_depth_index", "mlp_middle_depth", "mlp_ratio"}
    if (set(cfg) != allowed or cfg["model_kind"] != "sequence_lm" or cfg["depth"] != 1
            or cfg["mlp_middle_depth"] != 0 or cfg["mlp_ratio"] is not None
            or cfg["tie_embeddings"] is not False or cfg["mlp_depth_index"] != 0
            or not isinstance(cfg["layers"], list) or len(cfg["layers"]) != 1):
        raise ValueError("migration requires a plain single-Block v2 language model")
    layer = cfg["layers"][0]
    if (not isinstance(layer, dict) or set(layer) != {"hidden_dim", "state_dim", "read_geometry"}
            or layer["hidden_dim"] != cfg["hidden_dim"] or layer["state_dim"] != cfg["state_dim"]
            or layer["read_geometry"] not in ("seq", "field", "hybrid")):
        raise ValueError("inconsistent v2 layer")
    graph = manifest.get("graph")
    if (manifest.get("format") != CHECKPOINT_FORMAT or manifest.get("schema_version") != 2
            or manifest.get("construction") != "legacy-wrapper"
            or manifest.get("dabsn_memory_owners") != ["dabsn.0"]
            or manifest.get("tied_tensors") != {}
            or manifest.get("parameter_namespace_map") != {name: name for name in names}
            or not isinstance(graph, list) or len(graph) != 1 or not isinstance(graph[0], dict)):
        raise ValueError("unsupported v2 manifest")
    node = graph[0]
    expected = {"input_dim": cfg["hidden_dim"], "hidden_dim": cfg["hidden_dim"],
                "state_dim": cfg["state_dim"] or cfg["hidden_dim"],
                "read_geometry": layer["read_geometry"], "residual": cfg["residual"]}
    if (node.get("provider_key") != "dabsn:block" or node.get("provider_distribution") != "dabsn"
            or node.get("component_id") != "dabsn.0" or node.get("component_abi_version") != 2
            or node.get("config_schema_version") != 1 or node.get("config") != expected):
        raise ValueError("unsupported v2 component contract")
    return {**{k: cfg[k] for k in ("vocab", "hidden_dim", "state_dim", "residual",
                                  "grad_checkpoint", "temporal_credit", "tie_embeddings")},
            "read_geometry": layer["read_geometry"]}


def _migrate_single_block(source, destination, metadata, names):
    from tempfile import TemporaryDirectory
    from safetensors.torch import load_file

    config = _legacy_single_block_config(metadata, names)
    extra = _bounded_json_load(metadata.get("extra", "{}"), "extra")
    if not isinstance(extra, dict):
        raise ValueError("invalid v2 extra metadata")
    tensors = load_file(str(source), device="cpu")
    mapped = {}
    for key, value in tensors.items():
        if key.startswith("backbone.blocks.0."):
            key = "backbone.layer." + key.removeprefix("backbone.blocks.0.")
        elif key not in {"embed.weight", "readout.weight", "readout.bias"}:
            raise ValueError("unexpected v2 tensor namespace")
        mapped[key] = value
    # Strictly check the target schema without allocating weights from metadata.
    with torch.device("meta"):
        target = DABSNSequenceLM(**config)
    target.load_state_dict(mapped, strict=True, assign=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "converted.safetensors"
        save_dabsn(target, staged, extra=extra)
        inspect_dabsn(staged)
        os.link(staged, destination)
    return artifact_digest(destination)


def migrate_dabsn_checkpoint(
    source: str | Path,
    destination: str | Path,
    *,
    map_location: str | torch.device | None = "cpu",
    trusted_providers: Sequence[str] = (),
) -> str:
    source_path = Path(source)
    destination_path = Path(destination)
    if source_path.resolve() == destination_path.resolve():
        raise ValueError("checkpoint migration never rewrites an artifact in place")
    from safetensors import safe_open
    with safe_open(str(source_path), framework="pt", device="cpu") as handle:
        header = handle.metadata() or {}
        names = handle.keys()
    if header.get("format") == CHECKPOINT_FORMAT and header.get("version") == "2":
        return _migrate_single_block(source_path, destination_path, header, names)
    metadata = inspect_dabsn(source_path)
    model = load_dabsn(
        source_path,
        map_location=map_location,
        trusted_providers=trusted_providers,
    )
    save_dabsn(model, destination_path, extra=metadata["extra"])
    return artifact_digest(destination_path)
