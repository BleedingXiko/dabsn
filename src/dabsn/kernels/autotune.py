"""Measured backend selection, cached per GPU (like ``cudnn.benchmark``).

Some routes have more than one exact implementation whose speed depends on the
GPU, the shape and the precision (the admitted read: fused flash kernels vs
the chunked GEMM read). Fixed thresholds measured on one GPU can pick the
slower one elsewhere. Here the first call in a shape bucket times every
candidate once on synthetic inputs of that bucket's shape, dtype and precision
(forward+backward when gradients are needed, forward otherwise), keeps the
fastest, and caches the choice in memory and on disk
(``~/.cache/dabsn/autotune.json``, keyed by GPU, torch and Triton versions).

Never measures while a CUDA graph captures, under ``torch.compile``, or under
``torch.distributed`` (every rank must take the same route; the measured
thresholds apply there). ``DABSN_AUTOTUNE=0`` disables it; any explicit route
variable still wins.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Callable

import torch

_LOCK = threading.Lock()
_CACHE: dict[str, str] | None = None
_FAILED: set[str] = set()


def enabled() -> bool:
    return os.environ.get("DABSN_AUTOTUNE", "1") == "1"


def _path() -> Path:
    root = os.environ.get("DABSN_AUTOTUNE_CACHE")
    if root:
        return Path(root)
    return Path(os.path.expanduser("~")) / ".cache" / "dabsn" / "autotune.json"


def _environment(device: torch.device) -> str:
    try:
        import triton

        tv = triton.__version__
    except Exception:  # pragma: no cover
        tv = "none"
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    return f"{name}|torch{torch.__version__}|triton{tv}"


def _load() -> dict[str, str]:
    global _CACHE
    if _CACHE is None:
        try:
            _CACHE = json.loads(_path().read_text())
        except Exception:
            _CACHE = {}
    return _CACHE


def _save() -> None:
    try:
        path = _path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(_CACHE, sort_keys=True))
        tmp.replace(path)
    except Exception:  # read-only home etc.: in-memory cache only
        pass


def measurable(device: torch.device) -> bool:
    if not enabled() or device.type != "cuda":
        return False
    if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
        return False
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return False
    return True


def cached(key: str, device: torch.device) -> str | None:
    if not enabled():
        return None
    return _load().get(f"{_environment(device)}|{key}")


def choose(key: str, device: torch.device, candidates: dict[str, Callable[[], None]]) -> str | None:
    """Fastest candidate name for ``key`` (cached), or None when it cannot be
    measured now (capture, compile, distributed, a failure) and is not cached."""
    full = f"{_environment(device)}|{key}"
    with _LOCK:
        hit = _load().get(full)
    if hit is not None or not measurable(device) or full in _FAILED:
        return hit
    timings: dict[str, float] = {}
    stream = torch.cuda.current_stream(device)
    with torch.cuda.device(device):
        for name, run in candidates.items():
            try:
                run()  # compile + warm
                torch.cuda.synchronize(device)
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                best = float("inf")
                for _ in range(3):
                    start.record(stream)
                    run()
                    end.record(stream)
                    end.synchronize()
                    best = min(best, start.elapsed_time(end))
                timings[name] = best
            except Exception:  # OOM, unsupported shape: not a candidate
                torch.cuda.synchronize(device)
                continue
    if not timings:
        _FAILED.add(full)
        return None
    winner = min(timings, key=timings.get)
    with _LOCK:
        _load()[full] = winner
        _save()
    return winner


def bucket(value: int) -> int:
    """Shape bucket: the next power of two (>= 1)."""
    value = max(1, int(value))
    return 1 << (value - 1).bit_length()


def reset() -> None:
    """Forget in-memory choices (tests)."""
    global _CACHE
    _CACHE = None
    _FAILED.clear()


__all__ = ["bucket", "cached", "choose", "enabled", "measurable", "reset"]
