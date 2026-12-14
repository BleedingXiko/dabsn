"""Lazy JIT loader for the optional CUDA C++ extension (weight-stationary core & SMEM LONG)."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch

_BUILDS: dict[tuple[str, str | None], tuple[object | None, Exception | None]] = {}
_SOURCE = Path(__file__).with_name("dabsn_cuda_ext.cu")


def _source_digest() -> str:
    h = hashlib.sha256()
    root = _SOURCE.parent
    for ext in ("*.cu", "*.cuh", "*.h"):
        for path in sorted(root.glob(ext)):
            h.update(path.name.encode("utf-8"))
            h.update(b"\0")
            h.update(path.read_bytes())
    return h.hexdigest()[:12]


def load_cuda_ext(device: torch.device | None = None, *, required: bool = False):
    """Build the optional extension outside capture. A validation run can require it."""
    if (not torch.cuda.is_available() or torch.version.hip is not None
            or os.environ.get("DABSN_CUDA_CPP_EXT", "1") != "1"):
        if required:
            raise RuntimeError("DABSN CUDA extension requires available and enabled NVIDIA CUDA")
        return None
    if torch.compiler.is_compiling():
        if required:
            raise RuntimeError("Load the DABSN CUDA extension before compiling or capturing")
        return None
    cap = torch.cuda.get_device_capability(device)
    arch = f"{cap[0]}{cap[1]}"
    arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
    key = (arch, arch_list)
    if key in _BUILDS:
        extension, error = _BUILDS[key]
        if required and extension is None:
            raise RuntimeError(f"DABSN CUDA extension unavailable on sm_{arch}: {error}") from error
        return extension
    target = device if device is not None else torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(target):
        capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        if required:
            raise RuntimeError("Load the DABSN CUDA extension before compiling or capturing")
        return None
    try:
        from torch.utils.cpp_extension import CUDA_HOME, load
        from .cpu import clear_stale_build_lock

        nvcc_ok = bool(shutil.which("nvcc")) or (
            bool(CUDA_HOME) and os.path.exists(os.path.join(CUDA_HOME, "bin", "nvcc"))
        )
        if not nvcc_ok:
            raise FileNotFoundError("nvcc is unavailable")
        if not _SOURCE.is_file():
            raise FileNotFoundError(f"CUDA kernel source is missing from the package: {_SOURCE}")

        user = (
            os.environ.get("USER")
            or os.environ.get("USERNAME")
            or (str(os.getuid()) if hasattr(os, "getuid") else "user")
        )
        build_root = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(
            tempfile.gettempdir(), f"dabsn_torch_extensions_{user}"
        )
        arch_tag = f"sm{arch}_{_source_digest()}"
        build_dir = os.path.join(build_root, f"dabsn_cuda_ext_{arch_tag}")
        os.makedirs(build_dir, exist_ok=True)
        clear_stale_build_lock(build_dir)
        venv_bin = os.path.join(sys.prefix, "bin")
        if os.path.exists(os.path.join(venv_bin, "ninja")):
            path = os.environ.get("PATH", "")
            if venv_bin not in path.split(os.pathsep):
                os.environ["PATH"] = venv_bin + (os.pathsep + path if path else "")

        arch_flags = [] if arch_list else [f"-gencode=arch=compute_{arch},code=sm_{arch}"]
        extension = load(
            name=f"dabsn_cuda_ext_{arch_tag}",
            sources=[str(_SOURCE)],
            build_directory=build_dir,
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=["-O3", "-std=c++17", *arch_flags],
            extra_ldflags=["-lcublas"],
            verbose=False,
        )
    except Exception as error:
        _BUILDS[key] = (None, error)
        if required:
            raise RuntimeError(f"DABSN CUDA extension unavailable on sm_{arch}: {error}") from error
        return None
    _BUILDS[key] = (extension, None)
    return extension
