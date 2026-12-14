"""Scoped manual choices for the CUDA autotuner."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from threading import RLock


class KernelChoiceError(ValueError):
    """A manual selection is unknown or unavailable for the requested operation."""


# CUDA backward may dispatch on an autograd worker. Publish one immutable
# snapshot for all readers and only lock changes, never kernel launches.
_active: tuple[dict[str, str] | None, str] = (None, "")
_writer = RLock()


def _namespace() -> str:
    return _active[1]


@lru_cache(maxsize=1)
def _catalog():
    from .bmm16 import _BMM16_TILE_MAP
    from .capacity_triton import _GROUP_TILE_CANDIDATES
    from .core_persistent import _STEPWISE_ROUTES, _PRODUCT_TILES

    products = ("blas", "gemv", *(f"mma{i}" for i in (4, 8, 16, 104, 108, 204, 208, 214, 218)))
    catalog = {
        "core": ("batched", "persistent", "weight_stationary", *_STEPWISE_ROUTES),
        "online_core": ("persistent", "weight_stationary",
                        *(r for r in _STEPWISE_ROUTES if r not in _PRODUCT_TILES)),
        "product_forward": products,
        "product_reverse": products,
        "core_budget_weights": ("packed", "warp4", "block8"),
        "core_trace": ("separate", "packed", "fused"),
        "read": ("flash", "chunked"),
        "flash_fwd": ("cuda", "triton"),
        "flash_bwd": ("cuda", "triton"),
        "tile_fwd": ("base", "bm32_bh512", "bm32_bh256", "bm64_bh128",
                     "bm64_w8", "bm32_bn128", "bm64_s2"),
        "tile_query": ("base", "bm64_bh256", "bm64_bh512", "bm32_bh512",
                       "bm64_bn64", "bm32_bn64"),
        "tile_bank": ("base", "bm64_bn32_bh256", "bm32_bn32_bh512", "bm64_bn16_bh512",
                      "bm64_bn64", "bm64_bn32_w8"),
        "read_membership": ("prefix", "sort", "single"),
        "read_scatter_tail": ("compact", "fused"),
        "read_bank_row_vjp": ("torch", "four", "eight"),
        "read_spans": ("0", "1"),
        "read_query_cast": ("torch", "cuda"),
        "read_token_gather": ("torch", "fused"),
        "read_decode_values": ("full", "single", "half"),
        "bmm16": tuple(_BMM16_TILE_MAP),
        "grouped_relu2": ("base", "wide"),
        "grouped_relu2_backward": ("base", "compact"),
    }
    for direction in ("forward", "backward"):
        for family in ("read_wide_single", "read_single_tile", "read_long_tile"):
            catalog[f"{family}_{direction}"] = (
                ("base", "alt") if family == "read_long_tile" else ("single", "double")
            )
    for op, tiles in _GROUP_TILE_CANDIDATES.items():
        splits = ("split2", "split4", "split8") if op == "tn" else ()
        catalog[f"capacity_{op}"] = (*dict(tiles), "bk64", "bk64_compact", "bm16", "bm32", *splits)
    return catalog


def kernel_options() -> dict[str, tuple[str, ...]]:
    """List manual choices across devices. Availability depends on the input and GPU."""
    return {name: ("auto", *values) for name, values in _catalog().items()}


@contextmanager
def kernel_choices(**choices: str):
    """Pin process-wide decisions during this scope, including backward workers."""
    global _active
    if not _writer.acquire(blocking=False):
        raise KernelChoiceError("another thread already owns the kernel choice scope")
    previous = _active
    try:
        policy = _updated_policy(choices)
        _active = (policy, "|manual=" + repr(sorted(policy.items()))) if policy else (None, "")
        yield
    finally:
        _active = previous
        _writer.release()


def _updated_policy(choices):
    policy = dict(_active[0] or {})
    for name, value in choices.items():
        valid = _catalog().get(name)
        if valid is None:
            raise KernelChoiceError(f"Unknown kernel choice {name!r}. See kernel_options()")
        if value == "auto":
            policy.pop(name, None)
        elif value in valid:
            policy[name] = value
        else:
            raise KernelChoiceError(f"Invalid {name}={value!r}. Expected auto or one of {valid}")
    return policy


_ALIASES = {
    "core_online_v2": "online_core", "core_trace_v2": "core_trace",
    "bmm16_tile": "bmm16", "grouped_relu2_v1": "grouped_relu2",
    "grouped_relu2_backward_v1": "grouped_relu2_backward",
}


def _decision(key):
    if isinstance(key, str):
        family, _, rest = key.partition("|")
        if family.startswith("read_v5_"):
            return "read"
        if family == "read_flash_tile_v3":
            return "tile_" + rest.partition("|")[0]
        if family == "read_flash_backend_v1":
            return "flash_" + rest.partition("|")[0]
        return family
    family = key[0]
    if family == "core_product":
        return "product_" + key[4]
    if family == "cap_group_tile_v5":
        return "capacity_" + key[1]
    if family in ("read_wide_single", "read_single_tile", "read_long_tile"):
        return family + "_" + key[1]
    return _ALIASES.get(family, family)


def manual(key, candidates=None):
    policy = _active[0]
    if policy is None:
        return None
    name = _decision(key)
    value = policy.get(name)
    if value is not None and candidates is not None and value not in candidates:
        raise KernelChoiceError(f"{name}={value!r} unavailable for {key}. Choices: {tuple(candidates)}")
    return value
