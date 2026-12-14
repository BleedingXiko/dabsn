"""Measured backend selection, cached per GPU (like ``cudnn.benchmark``).

Some routes have more than one exact implementation whose speed depends on the
GPU, the shape and the precision (the admitted read: fused flash kernels vs
the chunked GEMM read). Fixed thresholds measured on one GPU can pick the
slower one elsewhere. Here the first call in a shape bucket times every
candidate once on synthetic inputs of that bucket's shape, dtype and precision
(forward+backward when gradients are needed, forward otherwise), keeps the
fastest, and caches the choice in memory and on disk
(``~/.cache/dabsn/autotune.json``, keyed by GPU, torch and Triton versions).

Never measures while a CUDA graph captures, under ``torch.compile``, or in a
distributed forward. Distributed jobs use the common defaults or a cache
explicitly shared at a rendezvous before the model runs.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Callable

import torch

from .selection import KernelChoiceError, manual, _namespace

_LOCK = threading.Lock()
_CACHE: dict[str, str] | None = None
_FAILED: set[str] = set()
_DIST_CACHE: tuple[object, dict[str, str]] | None = None


def _dist_active() -> bool:
    return (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    )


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
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
        major, minor = torch.cuda.get_device_capability(device)
        arch = f"sm{major}{minor}"
        cu = torch.version.cuda or "none"
        return f"{name}|{arch}|cu{cu}|torch{torch.__version__}|triton{tv}"
    return f"cpu|torch{torch.__version__}|triton{tv}"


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
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(_CACHE, sort_keys=True))
        tmp.replace(path)
    except Exception:  # read-only home etc.: in-memory cache only
        pass


def synchronize_distributed_cache() -> None:
    """Publish rank zero's measured choices once, before running the model.

    All ranks in the default process group must call this at the same point.
    A rank visiting a new shape in forward must never initiate a collective.
    """
    global _DIST_CACHE
    if (not _dist_active() or not enabled()
            or os.environ.get("DABSN_AUTOTUNE_DISTRIBUTED", "1") != "1"):
        return
    group = torch.distributed.group.WORLD
    box = [dict(_load()) if torch.distributed.get_rank() == 0 else None]
    torch.distributed.broadcast_object_list(box, src=0)
    assert isinstance(box[0], dict)
    _DIST_CACHE = (group, box[0])


def measurable(device: torch.device) -> bool:
    if not enabled() or device.type != "cuda" or _dist_active():
        return False
    if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
        return False
    return True


@lru_cache(maxsize=2)
def _revision(component: str) -> str:
    root = Path(__file__).parent
    digest = hashlib.sha256()
    sources = [*sorted(root.glob(f"{component}*.py")), *sorted(root.glob(f"{component}*.cu")),
               root / "dabsn_cuda_ext.cu",
               root / "autotune.py", root.parent / ("temporal_credit.py" if component == "core" else "read.py")]
    if component == "core":
        sources.append(root / "online_trace.py")
    for path in sources:
        try:
            digest.update(path.read_bytes())
        except OSError:
            digest.update(b"unavailable")
    return digest.hexdigest()[:16]


def _cache_key(key, device):
    family = str(key[0] if isinstance(key, tuple) else key)
    prefix = _environment(device)
    for component in ("core", "read"):
        if family.startswith(component):
            prefix += "|" + _revision(component)
            break
    # A parent measured with a manually pinned child has a different cost.
    return f"{prefix}|{key}{_namespace()}"


def cached(key: str | tuple, device: torch.device) -> str | None:
    if device.type == "cuda" and (forced := manual(key)) is not None:
        return forced
    if not enabled() or device.type != "cuda":
        return None
    full = _cache_key(key, device)
    if _dist_active():
        shared = _DIST_CACHE
        if (shared is None or shared[0] is not torch.distributed.group.WORLD
                or os.environ.get("DABSN_AUTOTUNE_DISTRIBUTED", "1") != "1"):
            return None
        return shared[1].get(full)
    return _load().get(full)


def _near_tie_runoff(timings, measure, *, margin: float = 1.15):
    """Compare the top two candidates when within ``margin`` using balanced interleaved order."""
    if len(timings) < 2:
        return
    ranked = sorted(timings, key=timings.get)
    a, b = ranked[0], ranked[1]
    if timings[b] > margin * timings[a]:
        return
    samples = {a: [], b: []}
    for name in (a, b, b, a, b, a, a, b):
        try:
            samples[name].append(measure(name))
        except KernelChoiceError:
            raise
        except Exception:
            timings.pop(name, None)
            return
    for name, values in samples.items():
        _, lo, hi, _ = sorted(values)
        timings[name] = (lo + hi) / 2


def _measure_local(device: torch.device, candidates: dict[str, Callable[[], None]],
                   *, robust: bool = False) -> str | None:
    timings: dict[str, float] = {}
    stream = torch.cuda.current_stream(device)
    with torch.cuda.device(device):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        def measure(name):
            start.record(stream)
            candidates[name]()
            end.record(stream)
            end.synchronize()
            return start.elapsed_time(end)

        for name, run in candidates.items():
            try:
                run()  # compile + warm
                torch.cuda.synchronize(device)
                samples = []
                for _ in range(5 if robust else 3):
                    samples.append(measure(name))
                    if robust and len(samples) == 3:
                        low, middle, high = sorted(samples)
                        if high - low <= 0.1 * middle:
                            break
                # A single unusually fast sample shouldn't decide a persistent
                # Core/Read choice. Keep other components' timing policy intact.
                timings[name] = (sorted(samples)[len(samples) // 2] if robust
                                 else min(samples))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
                continue
            except KernelChoiceError:
                raise
            except Exception:  # unsupported shape: not a candidate
                torch.cuda.synchronize(device)
                continue
        if robust and len(timings) >= 2:
            margin = 1.2 if set(timings) == {"flash", "chunked"} else 1.12
            _near_tie_runoff(timings, measure, margin=margin)
    if not timings:
        return None
    return min(timings, key=timings.get)


def choose(key: str | tuple, device: torch.device,
           candidates: dict[str, Callable[[], None]]) -> str | None:
    """Fastest candidate name for ``key`` (cached), or None when it cannot be
    measured now (capture, compile, failure) and is not cached.

    Distributed callers can read a cache published before forward."""
    if device.type == "cuda" and (forced := manual(key, candidates)) is not None:
        return forced
    if not enabled() or device.type != "cuda":
        return None
    hit = cached(key, device)
    if hit in candidates:
        return hit
    if not measurable(device):
        return None
    full = _cache_key(key, device)
    if full in _FAILED:
        return None
    family = key[0] if isinstance(key, tuple) else key
    if str(family).startswith(("core", "read")):
        winner = _measure_local(device, candidates, robust=True)
    else:
        winner = _measure_local(device, candidates)
    if winner is None:
        _FAILED.add(full)
        return None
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
    global _CACHE, _DIST_CACHE
    _CACHE = None
    _FAILED.clear()
    _DIST_CACHE = None


__all__ = ["bucket", "cached", "choose", "enabled", "measurable", "reset",
           "synchronize_distributed_cache"]
