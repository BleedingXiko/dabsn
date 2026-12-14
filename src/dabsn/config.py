"""Immutable public DABSN construction contracts."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal, Mapping, TypeAlias

DABSN_ARCH = "dabsn"
TemporalCreditMode: TypeAlias = Literal["bptt", "online"]
TemporalStreamPolicy: TypeAlias = Literal["reset_each_batch", "carry_lanes"]
EligibilityBatchMode: TypeAlias = Literal["vectorized", "lane_grouped"]

CapacityMode: TypeAlias = Literal["dense", "sparse"]
CapacityAddressMode: TypeAlias = Literal["auto", "flat", "product"]
CapacityActivation: TypeAlias = Literal["tanh", "swiglu", "bounded_gate"]


@dataclass(frozen=True)
class EngramConfig:
    """Size of the hashed n-gram tables and contextual gate for a sequence LM.

    A table belongs to one head of one n-gram order. Supply one row count for
    all tables, or one per table in order-major, head-minor order.
    """

    rows_per_head: int | tuple[int, ...]
    embedding_dim: int
    gate_dim: int
    ngram_orders: tuple[int, ...] = (2, 3)
    heads_per_order: int = 2
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("embedding_dim", "gate_dim", "heads_per_order"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"engram.{name} must be a positive integer")
        orders = tuple(self.ngram_orders)
        if (not orders or any(type(order) is not int or order < 2 for order in orders)
                or tuple(sorted(set(orders))) != orders):
            raise ValueError("engram.ngram_orders must contain increasing, distinct orders of at least two")
        object.__setattr__(self, "ngram_orders", orders)
        rows = self.rows_per_head
        if not isinstance(rows, int):
            rows = tuple(rows)
            object.__setattr__(self, "rows_per_head", rows)
        sizes = self.table_sizes
        if (len(sizes) != len(orders) * self.heads_per_order
                or any(type(size) is not int or not 1 <= size <= 2**32 for size in sizes)):
            raise ValueError("engram.rows_per_head must provide a valid row count for every table")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("engram.seed must be an unsigned 32-bit integer")

    @property
    def table_sizes(self) -> tuple[int, ...]:
        if isinstance(self.rows_per_head, int):
            return (self.rows_per_head,) * (len(self.ngram_orders) * self.heads_per_order)
        return self.rows_per_head

    def to_metadata(self) -> dict[str, object]:
        data = asdict(self)
        data["ngram_orders"] = list(self.ngram_orders)
        if isinstance(self.rows_per_head, tuple):
            data["rows_per_head"] = list(self.rows_per_head)
        return data


EngramOption: TypeAlias = EngramConfig | Mapping[str, object] | None


def coerce_engram_config(value: EngramOption) -> EngramConfig | None:
    if value is None or isinstance(value, EngramConfig):
        return value
    if isinstance(value, Mapping):
        return EngramConfig(**dict(value))
    raise TypeError("engram must be None, an EngramConfig, or a configuration mapping")


def _is_exact_power(n: int, base: int) -> bool:
    if n < 1:
        return False
    while n > 1 and n % base == 0:
        n //= base
    return n == 1


@dataclass(frozen=True)
class CapacityConfig:
    """Configuration for native Capacity on the DABSN layer.

    Choose the mode and the number of stored rows. Sparse mode additionally
    requires the number of rows updated per experience.
    """

    mode: CapacityMode
    size: int
    active_units: int | None = None
    capacity_ratio: float | None = None
    activation: CapacityActivation = "tanh"
    enabled: bool = True
    address_mode: CapacityAddressMode = "auto"
    address_branching: int = 4
    address_seed: int = 0
    injection_gain: float = 0.25
    initial_retention: float = 0.05
    placement: Literal["parallel", "behind"] = "parallel"

    @property
    def active_fraction(self) -> float:
        if not self.enabled:
            return 0.0
        if self.mode == "dense":
            return 1.0
        if self.active_units is None:
            raise ValueError("sparse Capacity requires capacity.active_units")
        return self.active_units / self.size

    @property
    def sparsity(self) -> float:
        return 1.0 - self.active_fraction

    def validate(self) -> "CapacityConfig":
        if self.placement not in {"parallel", "behind"}:
            raise ValueError("capacity.placement must be parallel or behind")
        if self.mode not in {"dense", "sparse"}:
            raise ValueError("capacity.mode must be dense or sparse")
        if self.activation not in {"tanh", "swiglu", "bounded_gate"}:
            raise ValueError("capacity.activation must be tanh, swiglu, or bounded_gate")
        if type(self.size) is not int or self.size <= 0:
            raise ValueError("capacity.size must be a positive integer")
        if self.capacity_ratio is not None:
            if isinstance(self.capacity_ratio, bool) or not isinstance(self.capacity_ratio, (int, float)):
                raise ValueError("capacity.capacity_ratio must be a finite positive number or None")
            ratio = float(self.capacity_ratio)
            if not math.isfinite(ratio) or ratio <= 0.0:
                raise ValueError("capacity.capacity_ratio must be a finite positive number or None")
        if not 0.0 < float(self.initial_retention) < 1.0:
            raise ValueError("capacity.initial_retention must be between zero and one")
        if self.mode == "sparse" and self.enabled:
            active_units = self.active_units
            if active_units is None:
                raise ValueError("sparse Capacity requires capacity.active_units")
            if type(active_units) is not int or not 1 <= active_units <= self.size:
                raise ValueError("capacity.active_units must be an integer in [1, size]")
            if self.size % active_units:
                raise ValueError("capacity.size must be divisible by capacity.active_units")
            if self.address_mode not in {"auto", "flat", "product"}:
                raise ValueError("capacity.address_mode must be auto, flat, or product")
            if int(self.address_branching) < 2:
                raise ValueError("capacity.address_branching must be >= 2")
        return self

    def resolve_unit_width(self, state_dim: int) -> int:
        self.validate()
        if int(state_dim) <= 0:
            raise ValueError("state_dim must be positive")
        if self.capacity_ratio is None:
            return 1
        width = int(round(float(self.capacity_ratio) * int(state_dim)))
        if width <= 0:
            raise ValueError(
                "capacity.capacity_ratio is too small to produce a non-empty Capacity unit"
            )
        return width

    def resolve_product_branching(self, num_buckets: int) -> int | None:
        self.validate()
        if self.address_mode == "flat":
            return None
        if _is_exact_power(int(num_buckets), int(self.address_branching)):
            return int(self.address_branching)
        if self.address_mode == "product":
            raise ValueError(
                f"product addressing requires num_buckets={num_buckets} to be an exact "
                f"power of address_branching={self.address_branching}"
            )
        for branching in (4, 2, 8, 16, 3, 5, 7):
            if _is_exact_power(int(num_buckets), branching):
                return branching
        return None


CapacityOption: TypeAlias = CapacityConfig | Mapping[str, object] | None


def coerce_capacity_config(
    value: CapacityOption,
) -> CapacityConfig | None:
    if value is None:
        return None
    if isinstance(value, CapacityConfig):
        cfg = value
    elif isinstance(value, Mapping):
        if value == {"enabled": False}:
            return None
        if not {"mode", "size"} <= value.keys():
            raise ValueError("Capacity requires explicit mode and size")
        cfg = CapacityConfig(**dict(value))
    else:
        raise TypeError("capacity must be None, a CapacityConfig, or a mapping with mode and size")
    cfg.validate()
    return cfg if cfg.enabled else None


def validate_training_architecture(
    temporal_credit: TemporalCreditMode,
    capacity: CapacityConfig | None,
    *,
    mlp_ratio: float | None,
    moe: Mapping[str, object] | None,
) -> None:
    if temporal_credit not in {"bptt", "online"}:
        raise ValueError("temporal_credit must be bptt or online")
    if temporal_credit == "online":
        if mlp_ratio is not None or moe is not None:
            raise ValueError("downstream MLP and MoE require BPTT")
        if capacity is not None and capacity.placement == "behind":
            # Online credit through Capacity behind the Block would carry a trace
            # over every Block parameter per Capacity feature; use BPTT.
            raise ValueError("behind Capacity requires BPTT")
    elif mlp_ratio is not None and moe is not None:
        raise ValueError("choose a downstream MLP or MoE")


def _validate_temporal_stream_policy(value: object) -> None:
    if value not in {"reset_each_batch", "carry_lanes"}:
        raise ValueError(
            "temporal_stream_policy must be reset_each_batch or carry_lanes"
        )


@dataclass(frozen=True)
class DABSNLayerSpec:
    """Width and read geometry for one canonical DABSN block."""

    hidden_dim: int
    state_dim: int | None = None
    read_geometry: str = "field"
    capacity: CapacityOption = None
    tensor_parallel_axis: str | None = None

    def __post_init__(self) -> None:
        if self.tensor_parallel_axis is not None and not self.tensor_parallel_axis.strip():
            raise ValueError("tensor_parallel_axis must name a mesh axis")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if self.state_dim is not None and self.state_dim <= 0:
            raise ValueError("state_dim must be positive")
        if self.read_geometry not in {"seq", "field", "hybrid"}:
            raise ValueError("read_geometry must be seq, field, or hybrid")
        capacity = coerce_capacity_config(self.capacity)
        object.__setattr__(self, "capacity", capacity)

    @property
    def resolved_state_dim(self) -> int:
        return self.hidden_dim if self.state_dim is None else self.state_dim

    def to_metadata(self) -> dict[str, object]:
        data = {
            "hidden_dim": int(self.hidden_dim),
            "state_dim": None if self.state_dim is None else int(self.state_dim),
            "read_geometry": self.read_geometry,
            "tensor_parallel_axis": self.tensor_parallel_axis,
        }
        if self.capacity is not None:
            data["capacity"] = asdict(self.capacity)
            if self.capacity.placement == "parallel":
                # Preserve existing layer metadata and memory fingerprints.
                data["capacity"].pop("placement")
        return data


@dataclass(frozen=True)
class DABSNConfig:
    """Complete public construction config for ordinary PyTorch DABSN."""

    input_dim: int
    out_dim: int
    hidden_dim: int = 512
    geometry: str = "seq"
    state_dim: int | None = None
    input_adapter: str = "identity"
    output_adapter: str = "field"
    task: str | None = None
    adapter_dim: int | None = None
    residual: bool = False
    mlp_ratio: float | None = None
    moe: Mapping[str, object] | None = None
    temporal_credit: TemporalCreditMode = "bptt"
    capacity: CapacityOption = None
    tensor_parallel_axis: str | None = None

    def __post_init__(self) -> None:
        if self.input_dim <= 0 or self.out_dim <= 0:
            raise ValueError("input_dim and out_dim must be positive")
        if self.adapter_dim is not None and self.adapter_dim <= 0:
            raise ValueError("adapter_dim must be positive")
        if self.geometry not in {"seq", "field", "hybrid"}:
            raise ValueError("geometry must be seq, field, or hybrid")
        if self.mlp_ratio is not None and float(self.mlp_ratio) <= 0:
            raise ValueError("mlp_ratio must be positive or None")
        capacity = coerce_capacity_config(self.capacity)
        object.__setattr__(self, "capacity", capacity)
        self.layer_spec()
        validate_training_architecture(
            self.temporal_credit, self.capacity, mlp_ratio=self.mlp_ratio, moe=self.moe,
        )

    def layer_spec(self) -> DABSNLayerSpec:
        return DABSNLayerSpec(self.hidden_dim, self.state_dim, self.geometry, self.capacity, self.tensor_parallel_axis)

    def metadata(self) -> dict[str, object]:
        data = asdict(self)
        data["arch"] = DABSN_ARCH
        return data


@dataclass(frozen=True)
class DABSNPretrainConfig:
    """Large-run next-token pretraining configuration."""

    corpus_bin: str | None = None
    corpus_text: str | None = None
    corpus_dtype: str = "uint16"
    vocab: int = 50_257
    hidden_dim: int = 512
    geometry: str = "seq"
    embedding_dim: int | None = None
    state_dim: int | None = None
    tie_embeddings: bool = True
    residual: bool = False
    mlp_ratio: float | None = None
    moe: Mapping[str, object] | None = None
    train_context: int = 2048
    eval_contexts: tuple[int, ...] = ()
    steps: int = 16_000
    token_budget: int = 0
    batch_size: int = 16
    eval_batch_size: int = 8
    val_batches: int = 8
    val_fraction: float = 0.005
    learning_rate: float = 6e-4
    warmup_steps: int = 500
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.999
    adam_eps: float = 1e-8
    clip_grad_norm: float = 1.0
    seed: int = 0
    precision: str = "auto"
    distributed: str = "fsdp"
    parallel_axes: tuple[str, ...] = ()
    grad_checkpoint: bool = True
    grad_accum_steps: int = 4
    cuda_graph: bool = False
    checkpoint_every: int = 1000
    log_every: int = 50
    val_every: int = 0
    long_scan_chunk: int = 8192
    # Element budget (rows*V) for one logit chunk in the fused linear+CE loss.
    # 0 keeps the default (2**24); the loss auto-engages chunking only above it,
    # so small models keep the exact single-shot path. Mirrors env
    # DABSN_LOSS_CHUNK_SCORES; block-time chunking (Phase 6) uses block_chunk_t.
    loss_chunk_scores: int = 0
    # Block-time activation chunking: 0 = auto (engage under memory pressure),
    # -1 = force off, >0 = explicit chunk width. Mirrors env DABSN_BLOCK_CHUNK_T.
    block_chunk_t: int = 0
    temporal_credit: TemporalCreditMode = "bptt"
    temporal_stream_policy: TemporalStreamPolicy = "reset_each_batch"
    temporal_chunk_size: int = 0
    eligibility_batch_mode: EligibilityBatchMode = "vectorized"
    eligibility_lane_group_size: int | None = None
    capacity: CapacityOption = None
    tensor_parallel_axis: str | None = None
    engram: EngramOption = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", coerce_capacity_config(self.capacity))
        object.__setattr__(self, "engram", coerce_engram_config(self.engram))
        if self.capacity is not None and self.engram is not None:
            raise ValueError("choose either Capacity or Engram for the sequence LM")
        if bool(self.corpus_bin) == bool(self.corpus_text):
            raise ValueError("set exactly one of corpus_bin or corpus_text")
        if self.corpus_dtype not in {"uint8", "uint16", "uint32", "int32", "int64"}:
            raise ValueError("corpus_dtype must be uint8, uint16, uint32, int32, or int64")
        positive = {
            "vocab": self.vocab,
            "hidden_dim": self.hidden_dim,
            "embedding_dim": self.hidden_dim if self.embedding_dim is None else self.embedding_dim,
            "train_context": self.train_context,
            "steps": self.steps,
            "batch_size": self.batch_size,
            "eval_batch_size": self.eval_batch_size,
            "grad_accum_steps": self.grad_accum_steps,
        }
        bad = [name for name, value in positive.items() if int(value) <= 0]
        if bad:
            raise ValueError(f"pretraining values must be positive: {bad}")
        if self.token_budget < 0 or self.warmup_steps < 0:
            raise ValueError("token_budget and warmup_steps must be non-negative")
        if not 0.0 <= self.val_fraction < 0.5:
            raise ValueError("val_fraction must be in [0, 0.5)")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be in [0, 1]")
        if self.distributed not in {"none", "ddp", "fsdp", "fsdp2"}:
            raise ValueError("distributed must be none, ddp, fsdp, or fsdp2")
        axis_names = []
        for declaration in self.parallel_axes:
            if not isinstance(declaration, str) or declaration.count("=") != 1:
                raise ValueError("parallel_axes entries must use name=size")
            name, raw_size = (part.strip() for part in declaration.split("=", 1))
            if not name or not raw_size:
                raise ValueError("parallel_axes entries must use name=size")
            try:
                size = int(raw_size)
            except ValueError as exc:
                raise ValueError(f"parallel axis {name!r} size must be an integer") from exc
            if size <= 0:
                raise ValueError(f"parallel axis {name!r} size must be positive")
            axis_names.append(name)
        if len(axis_names) != len(set(axis_names)):
            raise ValueError("parallel_axes names must be unique")
        if self.precision not in {"auto", "fp32", "fp16", "bf16"}:
            raise ValueError("precision must be auto, fp32, fp16, or bf16")
        if self.mlp_ratio is not None and float(self.mlp_ratio) <= 0:
            raise ValueError("mlp_ratio must be positive or None")
        _validate_temporal_stream_policy(self.temporal_stream_policy)
        if int(self.temporal_chunk_size) < 0:
            raise ValueError("temporal_chunk_size must be non-negative")
        if self.eligibility_batch_mode not in {"vectorized", "lane_grouped"}:
            raise ValueError("eligibility_batch_mode must be vectorized or lane_grouped")
        if self.eligibility_batch_mode == "vectorized":
            if self.eligibility_lane_group_size is not None:
                raise ValueError(
                    "eligibility_lane_group_size requires eligibility_batch_mode=lane_grouped"
                )
        elif (
            self.eligibility_lane_group_size is None
            or int(self.eligibility_lane_group_size) <= 0
        ):
            raise ValueError(
                "eligibility_lane_group_size must be positive for lane_grouped mode"
            )
        self.layer_spec()
        validate_training_architecture(
            self.temporal_credit, self.capacity, mlp_ratio=self.mlp_ratio, moe=self.moe,
        )
        if any(int(context) <= 0 for context in self.eval_contexts):
            raise ValueError("eval_contexts must contain positive lengths")
        if self.checkpoint_every < 0 or self.log_every < 0 or self.val_every < 0:
            raise ValueError("checkpoint_every, log_every, and val_every must be non-negative")
        if self.checkpoint_every and self.checkpoint_every % self.grad_accum_steps:
            raise ValueError(
                "checkpoint_every must be divisible by grad_accum_steps so exact resume "
                "never loses partially accumulated gradients"
            )

    def layer_spec(self) -> DABSNLayerSpec:
        return DABSNLayerSpec(self.hidden_dim, self.state_dim, self.geometry, self.capacity, self.tensor_parallel_axis)

    def metadata(self) -> dict[str, object]:
        data = asdict(self)
        if self.engram is None:
            data.pop("engram")
        elif isinstance(self.engram, EngramConfig):
            data["engram"] = self.engram.to_metadata()
        data["eval_contexts"] = list(self.eval_contexts)
        data["parallel_axes"] = list(self.parallel_axes)
        data["objective"] = "next-token"
        return data
