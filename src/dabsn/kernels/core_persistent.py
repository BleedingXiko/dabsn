"""Persistent single-launch DABSN core scans (forward and BPTT reverse).

The core recurrence is dense and nonlinear, so it cannot be scanned in parallel
over time. What it can avoid is a dozen tiny kernel launches per time step. Each
scan here is ONE launch: every program owns a tile of (batch rows, hidden units),
keeps its recurrent state private, and loops over time on chip. Per step it
computes its slice of the recurrent product on tensor cores and then the whole
pointwise step of its tile. The only cross-program dependency per step is the
vector the recurrent product consumes (``y`` forward, the ``[dgate_pre,
d_expression]`` adjoint in reverse). Programs exchange it through a
double-buffered global buffer and one grid-wide barrier per step.

Two layouts share one definition of the math (the ``_fwd_math``/``_bwd_local``
helpers):

* ``single``: one tile per program whenever every tile fits on its own SM. State,
  parameters, reverse carries and gradient accumulators live in registers for the
  whole scan, and the next step's inputs/tapes are prefetched before the barrier.
* ``general``: programs loop over several tiles with state in global memory; used
  only when the tile count exceeds the SM count.

The grid never exceeds the SM count (all programs co-resident), each tile is owned
by exactly one program, and reductions run in a fixed order, so both scans are
bitwise deterministic and use no data atomics. The math is a line-for-line
transcription of ``batched_runtime._forward_step`` and ``_backward_step``.

Precision follows the framework policy. The recurrent product takes operands in
``op_dtype`` (the activation dtype under autocast, FP32 otherwise), accumulates in
FP32, and FP32 operands follow ``torch.get_float32_matmul_precision()``. The
recurrent state chain and every pointwise operation stay FP32.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import Tensor
from ._arch import on_tensor_device

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only installs
    triton = None
    tl = None
    _HAS_TRITON = False


def _input_precision(op_dtype: torch.dtype) -> str:
    if op_dtype != torch.float32:
        return "ieee"
    return "ieee" if torch.get_float32_matmul_precision() == "highest" else "tf32"


def _triton_at_least(major: int, minor: int) -> bool:
    if not _HAS_TRITON:
        return False
    try:
        parts = triton.__version__.split("+")[0].split(".")
        return (int(parts[0]), int(parts[1])) >= (major, minor)
    except (ValueError, IndexError):
        return False


# The persistent kernels are validated on Triton 3.4. Under Triton 3.2 (the
# cuda-turing pin) they compile but return wrong gradients (measured on the
# same GPU: 3.4 passes, 3.2 fails), so older Triton keeps the batched Core.
_PERSISTENT_TRITON_OK = _triton_at_least(3, 4)

_SM_COUNT: dict[int, int] = {}


def _sm_count(device) -> int:
    index = torch.device(device).index
    index = torch.cuda.current_device() if index is None else index
    if index not in _SM_COUNT:
        _SM_COUNT[index] = int(torch.cuda.get_device_properties(index).multi_processor_count)
    return _SM_COUNT[index]


def persistent_core_supported(Wx: Tensor) -> bool:
    # A real launch needs real CUDA storage: never under tracing or fake
    # tensors (which may claim is_cuda while living on CPU/meta).
    if not (_HAS_TRITON and Wx.device.type == "cuda") or torch.compiler.is_compiling():
        return False
    from torch._subclasses.fake_tensor import is_fake

    if is_fake(Wx):
        return False
    if os.environ.get("DABSN_CORE_PERSISTENT", "1") != "1" or not _PERSISTENT_TRITON_OK:
        return False
    if Wx.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return False
    return all(size > 0 for size in Wx.shape)


_RECURRENT: dict = {}
_RECURRENT_SCOPE = 0


_ONLINE_OPERANDS = ContextVar("dabsn_online_operands", default=None)


@contextmanager
def online_operand_scope(cache=None):
    """Share packed weights only within an online backward step.

    Autograd can execute replay on a worker thread. There it attaches the
    dictionary from forward, but only the owning scope clears that dictionary.
    """
    owner = cache is None
    if owner:
        cache = {}
    token = _ONLINE_OPERANDS.set(cache)
    try:
        yield cache
    finally:
        _ONLINE_OPERANDS.reset(token)
        if owner:
            cache.clear()


@torch.no_grad()
def online_operand(first, second, dtype):
    """Detached operand for manual online gradients, ordered as supplied."""
    cache = _ONLINE_OPERANDS.get()
    if cache is None or torch.compiler.is_compiling() or (
        first.is_cuda and torch.cuda.is_current_stream_capturing()
    ):
        return recurrent_operand(first, second, dtype)
    # Cache per stream. An operand produced on a different stream may still
    # be in flight, even when the parameter version is unchanged.
    stream = torch.cuda.current_stream(first.device).cuda_stream if first.is_cuda else None
    return _packed_operand(first, second, dtype, cache, stream)


class recurrent_cache:
    """Context in which the core's ``cat(Ug, A)`` operand is built once per
    weight version. Opened only by inference capture (``GraphedDecoder``):
    there the weights are fixed and the captured graph keeps the operand alive.
    Outside it every call rebuilds the operand, as always. On exit the entries
    are dropped, so a later model can never see a stale operand."""

    def __enter__(self):
        global _RECURRENT_SCOPE
        _RECURRENT_SCOPE += 1
        return self

    def __exit__(self, *exc):
        global _RECURRENT_SCOPE
        _RECURRENT_SCOPE -= 1
        if _RECURRENT_SCOPE == 0:
            _RECURRENT.clear()
        return False


def recurrent_operand(ug: Tensor, a: Tensor, dtype: torch.dtype) -> Tensor:
    """``cat(Ug, A)`` in the GEMM operand dtype.

    Every core call concatenated and cast the two H x H recurrent matrices
    (measured at H=4096 decode: a 0.27 ms copy plus a cast per token, more than
    the recurrence itself). Inside ``recurrent_cache`` the result is reused
    while the very same weight tensors (identity, not address) keep their
    version; otherwise it is rebuilt every call."""
    return _packed_operand(ug, a, dtype, _RECURRENT if _RECURRENT_SCOPE else None)


def _packed_operand(ug, a, dtype, cache, stream=None):
    import weakref

    def build() -> Tensor:
        if (ug.dtype == a.dtype == torch.float32 and dtype in (torch.bfloat16, torch.float16)
                and not torch.is_grad_enabled() and ug.shape == a.shape and ug.device == a.device):
            # Cast straight into the GEMM operand without a [2H,H] FP32 staging
            # buffer. Keep the differentiable path for higher-order gradients.
            packed = torch.empty((2 * ug.shape[0], ug.shape[1]), dtype=dtype, device=ug.device)
            packed[:ug.shape[0]].copy_(ug)
            packed[ug.shape[0]:].copy_(a)
            return packed
        return torch.cat((ug, a), dim=0).to(dtype).contiguous()

    if cache is None or torch.compiler.is_compiling():
        return build()
    try:
        versions = (ug._version, a._version)
    except RuntimeError:  # inference tensors carry no version counter
        return build()
    key = (id(ug), id(a), dtype, stream)
    hit = cache.get(key)
    if (hit is not None and hit[0]() is ug and hit[1]() is a and hit[2] == versions):
        return hit[3]
    value = build()
    cache[key] = (weakref.ref(ug), weakref.ref(a), versions, value)
    return value


def cached_recurrent_operands() -> list[Tensor]:
    """The operands cached in the open scope (a captured graph keeps them)."""
    return [entry[3] for entry in _RECURRENT.values()]


_FORCED_ROUTE: str | None = None
_NATIVE_ROWS = {f"stepwise_cpp_rows_{rows}": rows for rows in (4, 8, 16)}
_NATIVE_ROWS_PRODUCTS = {f"{name}_products": rows for name, rows in _NATIVE_ROWS.items()}
_ALL_NATIVE_ROWS = {**_NATIVE_ROWS, **_NATIVE_ROWS_PRODUCTS}


def _batch_routes(batch):
    if batch <= 8 or os.environ.get("DABSN_STEPWISE_GRAPH", "1") != "1":
        return ()
    return tuple(name for name, rows in _NATIVE_ROWS.items() if rows < batch)


def _batch_product_routes(batch):
    return tuple(f"{name}_products" for name in _batch_routes(batch))


_STEPWISE_TUNED_TILES = {"stepwise_16": (16, 64, 8), "stepwise_channels_32": (32, 32, 8)}
_PRODUCT_TILES = {name + "_products": tile for name, tile in _STEPWISE_TUNED_TILES.items()}
_STEPWISE_ROUTES = ("stepwise", "stepwise_cpp", "stepwise_gemv", "stepwise_products",
                    "stepwise_cpp_products", "stepwise_cpp_gemv", "stepwise_cpp_pipeline",
                    *_STEPWISE_TUNED_TILES, *_PRODUCT_TILES, *_ALL_NATIVE_ROWS)


def _native_product_code(fn, route):
    if fn is None:
        return 0
    if route == "stepwise_cpp_pipeline":
        return 2
    name = getattr(fn, "product_name", None)
    return int(name[3:]) if name else 1


def _gemv_candidate(batch, dtype, device, width=None):
    if (not 1 <= batch <= 8 or _fused_stepwise_enabled()
            or dtype not in (torch.float32, torch.bfloat16, torch.float16)
            or (dtype != torch.float32 and (not width or width % 2))
            or (dtype == torch.float32 and torch.get_float32_matmul_precision() != "highest")
            or os.environ.get("DABSN_STEPWISE_CPP", "auto") != "auto"):
        return None
    from .cuda_ext import load_cuda_ext
    return getattr(load_cuda_ext(device), "core_gemv", None)


def _product_key(batch, width, dtype, reverse):
    return ("core_product", batch, width, str(dtype), "reverse" if reverse else "forward",
            os.environ.get("DABSN_STEPWISE_GRAPH", "1"))


def _mma_operand(weight, out=None):
    """Pack 16x16 tiles as [lane, four register pairs] once per scan.

    Accept the transposed reverse operand directly. A graph's static buffer
    may be filled without first materializing a contiguous transpose.
    """
    n, k = weight.shape
    tiles = weight.view(n // 16, 2, 8, k // 16, 2, 4, 2).permute(0, 3, 2, 5, 4, 1, 6)
    if out is None:
        return tiles.contiguous().view(n, k)
    out.view(tiles.shape).copy_(tiles)
    return out


def _supports_packed_mma(capability):
    # PTX built for pre-SM80 omits the MMA body even on newer hardware.
    # The default extension loader always targets the device directly.
    major, minor = capability
    if major < 8:
        return False
    targets = os.environ.get("TORCH_CUDA_ARCH_LIST")
    if not targets:
        return True
    for target in targets.replace(";", " ").split():
        arch = target.removesuffix("+PTX").split(".")
        if len(arch) != 2 or not all(part.isdecimal() for part in arch):
            continue
        sm = tuple(map(int, arch))
        if sm[0] == major and sm[1] <= minor:
            return True
        if target.endswith("+PTX") and (8, 0) <= sm <= capability:
            return True
    return False


def _product_options(batch, width, dtype, device):
    from functools import partial
    from .cuda_ext import load_cuda_ext

    simple = _gemv_candidate(batch, dtype, device, width)
    if simple is None and not (8 < batch <= 65535 * 32 and not _fused_stepwise_enabled()
                               and os.environ.get("DABSN_STEPWISE_CPP", "auto") == "auto"):
        return {}
    options = {"gemv": simple} if simple is not None else {}
    if (width % 16 == 0 and dtype in (torch.float16, torch.bfloat16)
            and _supports_packed_mma(torch.cuda.get_device_capability(device))):
        mma = getattr(load_cuda_ext(device), "core_mma", None)
        if mma is not None:
            modes = [4, 8, 16]
            if batch > 32:
                modes.extend((104, 108))
            if width % 32 == 0:
                modes.extend((204, 208))
                if batch > 32:
                    modes.extend((214, 218))
            for mode in modes:
                def apply(x, w, out, count, op=mma):
                    op(x, w, out, count)
                fn = partial(apply, count=mode)
                fn.product_name = f"mma{mode}"
                options[fn.product_name] = fn
    return options


def _selected_product(route, batch, width, dtype, device, *, reverse=False):
    if route in ("stepwise_gemv", "stepwise_cpp_gemv", "stepwise_cpp_pipeline"):
        if reverse and dtype == torch.float32:
            return None
        return _gemv_candidate(batch, dtype, device, width)
    if (route not in ("stepwise_products", "stepwise_cpp_products", *_PRODUCT_TILES,
                      *_NATIVE_ROWS_PRODUCTS) or dtype == torch.float32):
        return None
    from . import autotune

    key = _product_key(batch, width, dtype, reverse)
    name = autotune.cached(key, device)
    if name in (None, "blas"):
        return None
    options = _product_options(batch, width, dtype, device)
    if name not in options:
        autotune.manual(key, ("blas", *options))
    return options.get(name)


@torch.no_grad()
def _measure_products(batch, width, dtype, device):
    """Select forward and reverse independently, then time the complete scan.

    The reverse step already has a contiguous [H,2H] weight buffer. Its
    packing cost is included by measure_core_route in the full-step decision.
    """
    from . import autotune

    options = _product_options(batch, width, dtype, device)
    if not options:
        return False

    def measure(reverse):
        key = _product_key(batch, width, dtype, reverse)
        hit = autotune.cached(key, device)
        if hit is not None or not autotune.measurable(device):
            return hit
        k, n = (2 * width, width) if reverse else (width, 2 * width)
        generator = torch.Generator(device=device).manual_seed(0)
        w = torch.randn((n, k), device=device, dtype=dtype, generator=generator)
        x = torch.randn((batch, k), device=device, dtype=dtype, generator=generator)
        out = torch.empty((batch, n), device=device, dtype=torch.float32)
        wt = w.t()

        packed = _mma_operand(w) if "mma4" in options else None

        def runner(fn, operand):
            def once():
                fn(x, operand, out)
            if os.environ.get("DABSN_STEPWISE_GRAPH", "1") != "1":
                return once
            once()
            def repeat():
                for _ in range(8):
                    once()
            graph = _capture(repeat)
            return graph.replay if graph is not None else repeat

        candidates = {"blas": runner(lambda a, _, y: _mm32_into(a, wt, y), w)}
        for name, fn in options.items():
            candidates[name] = runner(fn, packed if name.startswith("mma") else w)
        return autotune.choose(key, device, candidates)

    try:
        with torch.cuda.device(device):
            choices = (measure(False), measure(True))
    except torch.cuda.OutOfMemoryError:
        return False
    return any(name in options for name in choices)


def _core_route_key(Wx: Tensor) -> str:
    from . import autotune

    B, T, H = (int(v) for v in Wx.shape)
    prec = str(Wx.dtype) if Wx.dtype != torch.float32 else torch.get_float32_matmul_precision()
    step = "fused" if _fused_stepwise_enabled() else os.environ.get("DABSN_STEPWISE_CPP", "auto")
    ws = os.environ.get("DABSN_CORE_WS", "auto")
    wmma = os.environ.get("DABSN_CORE_WS_TENSOR_CORES", "1")
    return (f"core|v8|{prec}|H{H}|B{B}|T{autotune.bucket(T)}|{step}|ws={ws}/{wmma}"
            f"|ext={os.environ.get('DABSN_CUDA_CPP_EXT', '1')}"
            f"|graph={os.environ.get('DABSN_STEPWISE_GRAPH', '1')}")


def _core_probe_shape(shape):
    """Bound synthetic work only. Eligibility and cache keys use the real T."""
    batch, steps, width = shape
    return batch, min(steps, 512), width


def online_forward_route(Wx: Tensor, recurrent: Tensor, params) -> str | None:
    """The online core forward's layout (FP32 operands and tapes, with the
    online extras): measured once per shape bucket between the persistent and
    stepwise layouts, forward only, on up to 512 synthetic steps, and
    cached (``kernels.autotune``). None (the default rule) where nothing may be
    measured (capture, compile, torch.distributed) and nothing is cached.
    Both layouts compute the same FP32 values up to summation order."""
    from . import autotune

    if _FORCED_ROUTE in ("persistent", *_STEPWISE_ROUTES, "weight_stationary"):
        return _FORCED_ROUTE
    if not Wx.is_cuda or (not autotune.enabled() and autotune.manual("online_core") is None):
        return None
    B, T, H = (int(v) for v in Wx.shape)
    cpp = os.environ.get("DABSN_CORE_ONLINE_CPP", "1") == "1"
    key = ("core_online_v2", _core_route_key(Wx), str(recurrent.dtype), cpp,
           torch.get_float32_matmul_precision())
    if autotune.manual(key) == "persistent" and not _persistent_grid_allowed(Wx):
        raise autotune.KernelChoiceError("online_core=persistent exceeds the cooperative grid limits")
    hit = autotune.cached(key, Wx.device)
    if hit is not None or not autotune.measurable(Wx.device):
        return hit
    def run(route):
        def go():
            with torch.no_grad():
                persistent_forward_tapes(wx, wgx, recurrent, params, state,
                                         tape_dtype=torch.float32, online_extras=True,
                                         route=route)
        return go

    candidates = {"stepwise": run("stepwise")}
    if recurrent.dtype != torch.float32 and _measure_products(B, H, recurrent.dtype, Wx.device):
        candidates["stepwise_products"] = run("stepwise_products")
        if cpp and os.environ.get("DABSN_STEPWISE_GRAPH", "1") == "1":
            candidates["stepwise_cpp_products"] = run("stepwise_cpp_products")
            candidates.update({route: run(route) for route in _batch_product_routes(B)})
    if (B >= 16 and H >= 32 and not _fused_stepwise_enabled()
            and os.environ.get("DABSN_STEPWISE_CPP", "auto") == "auto"):
        candidates.update({route: run(route) for route in _STEPWISE_TUNED_TILES})
    if cpp and _gemv_candidate(B, recurrent.dtype, Wx.device, H) is not None:
        candidates["stepwise_gemv"] = run("stepwise_gemv")
        if os.environ.get("DABSN_STEPWISE_GRAPH", "1") == "1":
            candidates["stepwise_cpp_gemv"] = run("stepwise_cpp_gemv")
            if recurrent.dtype == torch.float32 and H % 4 == 0 and H >= 256:
                candidates["stepwise_cpp_pipeline"] = run("stepwise_cpp_pipeline")
    if _persistent_grid_allowed(Wx):
        candidates["persistent"] = run("persistent")
    if (cpp and (H >= 2048 or _batch_routes(B)) and not _fused_stepwise_enabled()
            and os.environ.get("DABSN_STEPWISE_CPP", "auto") == "auto"):
        from .cuda_ext import load_cuda_ext

        ext = load_cuda_ext(Wx.device)
        if ext is not None and all(hasattr(ext, f"launch_core_stepwise_fwd{suffix}_cuda")
                                   for suffix in ("", "_tab")):
            candidates["stepwise_cpp"] = run("stepwise_cpp")
            candidates.update({route: run(route) for route in _batch_routes(B)})
    if Wx.dtype == torch.float32 and _ws_supported(B, H, recurrent.dtype, Wx.device):
        candidates["weight_stationary"] = run("weight_stationary")
    if len(candidates) == 1:
        return "stepwise"
    g = torch.Generator(device=Wx.device).manual_seed(0)
    try:
        shape = _core_probe_shape(Wx.shape)
        wx = torch.randn(shape, device=Wx.device, dtype=Wx.dtype, generator=g)
        wgx = torch.randn(shape, device=Wx.device, dtype=Wx.dtype, generator=g)
        state = (torch.zeros(B, H, device=Wx.device), torch.ones(B, H, device=Wx.device),
                 torch.zeros(B, H, device=Wx.device))
    except torch.cuda.OutOfMemoryError:
        return None
    return autotune.choose(key, Wx.device, candidates)


def measure_core_route(core, inputs: Tensor) -> None:
    """Measure the BPTT core route (persistent vs batched GEMM scan) for this
    shape bucket once, on a copy of ``core`` with synthetic inputs (forward +
    backward, under the caller's autocast), and cache it (``kernels.autotune``).
    Called before the scan, never inside it; skipped when not measurable."""
    import copy
    import os

    from . import autotune

    if (_FORCED_ROUTE is not None or not inputs.is_cuda
            or os.environ.get("DABSN_CORE_STEPWISE") == "1"
            or "DABSN_CORE_PERSISTENT_MAX_BATCH" in os.environ
            or "DABSN_CORE_PERSISTENT_FP32_MAX_H" in os.environ
            or os.environ.get("DABSN_CORE_PERSISTENT", "1") != "1"):
        return
    op_dtype = (torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda")
                else inputs.dtype)
    # Eligibility and the cache key only inspect metadata.
    probe = torch.empty((), device=inputs.device, dtype=op_dtype).expand(
        inputs.shape[0], inputs.shape[1], core.hidden_dim)
    if not persistent_core_supported(probe):
        return
    key = _core_route_key(probe)
    if autotune.manual(key) == "persistent" and not _persistent_grid_allowed(probe):
        raise autotune.KernelChoiceError("core=persistent exceeds the cooperative grid limits")
    if autotune.cached(key, inputs.device) is not None or not autotune.measurable(inputs.device):
        return
    try:
        twin = copy.deepcopy(core)
        generator = torch.Generator(device=inputs.device).manual_seed(0)
        x = torch.randn(_core_probe_shape(inputs.shape), device=inputs.device,
                        dtype=inputs.dtype, generator=generator)
    except torch.cuda.OutOfMemoryError:
        return

    def runner(route):
        def run():
            global _FORCED_ROUTE
            _FORCED_ROUTE = route
            try:
                # Each trial creates a fresh leaf. Caching casts of those
                # leaves retains one full input per trial in the outer AMP
                # context, even after the trial's backward has completed.
                with torch.enable_grad(), torch.autocast(
                    "cuda", enabled=torch.is_autocast_enabled("cuda"),
                    dtype=torch.get_autocast_dtype("cuda"), cache_enabled=False,
                ):
                    twin.zero_grad(set_to_none=True)
                    xi = x.detach().requires_grad_()
                    tapes = twin(xi, return_writes=True, return_cocktail=True)
                    sum(tape.sum(dtype=torch.float32) for tape in tapes).backward()
            finally:
                _FORCED_ROUTE = None
        return run

    candidates = {"batched": runner("batched")}
    if op_dtype != torch.float32 and _measure_products(
            inputs.shape[0], core.hidden_dim, op_dtype, inputs.device):
        candidates["stepwise_products"] = runner("stepwise_products")
        if os.environ.get("DABSN_STEPWISE_GRAPH", "1") == "1":
            candidates["stepwise_cpp_products"] = runner("stepwise_cpp_products")
            candidates.update({route: runner(route) for route in _batch_product_routes(inputs.shape[0])})
    elif op_dtype == torch.float32 and _gemv_candidate(
            inputs.shape[0], op_dtype, inputs.device, core.hidden_dim) is not None:
        candidates["stepwise_gemv"] = runner("stepwise_gemv")
        if os.environ.get("DABSN_STEPWISE_GRAPH", "1") == "1":
            candidates["stepwise_cpp_gemv"] = runner("stepwise_cpp_gemv")
            if core.hidden_dim % 4 == 0 and core.hidden_dim >= 256:
                candidates["stepwise_cpp_pipeline"] = runner("stepwise_cpp_pipeline")
    within_limits = _persistent_grid_allowed(probe)
    if within_limits:
        candidates["persistent"] = runner("persistent")
    if inputs.shape[0] >= 8 or core.hidden_dim >= 512 or not within_limits:
        candidates["stepwise"] = runner("stepwise")
    if (op_dtype == torch.bfloat16 and core.hidden_dim >= 1024 and 16 <= inputs.shape[0] <= 128
            and not _fused_stepwise_enabled() and os.environ.get("DABSN_STEPWISE_CPP") != "1"):
        candidates.update({route: runner(route) for route in _STEPWISE_TUNED_TILES})
        # A product can win only one direction. Keep the measured forward
        # and reverse choices while varying the pointwise tile independently.
        if "stepwise_products" in candidates:
            candidates.update({route: runner(route) for route in _PRODUCT_TILES})
    if ((core.hidden_dim >= 2048 or _batch_routes(inputs.shape[0])) and not _fused_stepwise_enabled()
            and os.environ.get("DABSN_STEPWISE_CPP", "auto") == "auto"):
        from .cuda_ext import load_cuda_ext

        ext = load_cuda_ext(inputs.device)
        if ext is not None and all(hasattr(ext, f"launch_core_stepwise_{direction}{suffix}")
                                   for direction in ("fwd", "bwd")
                                   for suffix in ("_cuda", "_tab_cuda")):
            candidates["stepwise_cpp"] = runner("stepwise_cpp")
            candidates.update({route: runner(route) for route in _batch_routes(inputs.shape[0])})
    if _ws_supported(int(inputs.shape[0]), int(core.hidden_dim), op_dtype, inputs.device):
        candidates["weight_stationary"] = runner("weight_stationary")
    autotune.choose(key, inputs.device, candidates)


def _ws_supported(B: int, H: int, op_dtype: torch.dtype, device: torch.device) -> bool:
    setting = os.environ.get("DABSN_CORE_WS", "auto")
    if B < 1 or B > 16 or H < 16 or setting not in ("auto", "1"):
        return False
    if setting == "auto":
        if (H < 128 or H % 16 or op_dtype not in (torch.float16, torch.bfloat16)
                or os.environ.get("DABSN_CORE_WS_TENSOR_CORES", "1") not in ("1", "required")):
            return False
        if torch.cuda.get_device_capability(device)[0] < 8:
            return False
    if op_dtype == torch.float32 and torch.get_float32_matmul_precision() != "highest":
        if B > 4:
            return False
    from .cuda_ext import load_cuda_ext

    ext = load_cuda_ext(device)
    if ext is None:
        return False
    idx = torch.cuda.current_device() if device.index is None else device.index
    return bool(ext.core_ws_supported_cuda(int(B), int(H), op_dtype, int(idx)))


def _ws_selected(shape_like: Tensor) -> bool:
    if _FORCED_ROUTE is not None:
        return _FORCED_ROUTE == "weight_stationary"
    if os.environ.get("DABSN_CORE_WS_FORCE") == "1":
        return True
    if not shape_like.is_cuda or torch.compiler.is_compiling():
        return False
    from . import autotune

    try:
        return autotune.cached(_core_route_key(shape_like), shape_like.device) == "weight_stationary"
    except Exception:
        return False


def _uniform_3d(x: Tensor) -> tuple[Tensor, int]:
    """Return (tensor, stride_t) without copying when rows are unit-strided and
    batch stride == T * stride_t (e.g. [B, T, H] views of a [B, T, 2*H] projection)."""
    if x.stride(-1) == 1 and (x.shape[0] <= 1 or x.stride(0) == x.shape[1] * x.stride(1)):
        return x, int(x.stride(1))
    x = x.contiguous()
    return x, int(x.shape[-1])


def _persistent_grid_allowed(Wx: Tensor) -> bool:
    batch, hidden = int(Wx.shape[0]), int(Wx.shape[-1])
    max_batch = int(os.environ.get("DABSN_CORE_PERSISTENT_MAX_BATCH", "1024"))
    max_fp32_hidden = int(os.environ.get("DABSN_CORE_PERSISTENT_FP32_MAX_H", "2048"))
    return batch < max_batch and (Wx.dtype != torch.float32 or hidden < max_fp32_hidden)


def persistent_core_preferred(Wx: Tensor) -> bool:
    """Supported AND the faster BPTT route at this execution shape."""
    if not persistent_core_supported(Wx):
        return False
    if _FORCED_ROUTE is not None:
        return _FORCED_ROUTE in ("persistent", "weight_stationary", *_STEPWISE_ROUTES)
    if os.environ.get("DABSN_CORE_STEPWISE") == "1":
        return True
    if Wx.is_cuda and not torch.compiler.is_compiling():
        from . import autotune

        try:
            hit = autotune.cached(_core_route_key(Wx), Wx.device)
        except Exception:
            hit = None
        if hit is not None and (hit != "persistent" or _persistent_grid_allowed(Wx)):
            return hit in ("persistent", "weight_stationary", *_STEPWISE_ROUTES)
    return True  # _stepwise_selected handles shapes outside the cooperative-grid limits.


def _tune() -> dict:
    raw = os.environ.get("DABSN_CORE_PERSIST_TUNE", "")
    return dict(item.split("=") for item in raw.split(",") if item)


_SINGLE_TILES = ((16, 16), (32, 16), (16, 32), (32, 32), (64, 16), (64, 32), (128, 16), (128, 32))


def _layout(B: int, H: int, device, op_dtype: torch.dtype) -> dict:
    """Pick the single-tile layout when it fits the SM count, else the general one."""
    sms = _sm_count(device)
    tune = _tune()
    cfg = {"BK": int(tune.get("BK", 32 if op_dtype == torch.float32 else 64)),
           "S": int(tune.get("S", 3))}
    if tune.get("MODE", "auto") != "general":
        for BN, BM in _SINGLE_TILES:
            BM = max(16, min(BM, triton.next_power_of_2(B)))
            n_units, n_batch = triton.cdiv(H, BN), triton.cdiv(B, BM)
            if n_units * n_batch <= sms:
                cfg.update(mode="single", BM=BM, BN=BN, n_units=n_units, n_batch=n_batch,
                           P=n_units * n_batch, W=int(tune.get("W", 4 if BM * BN <= 512 else 8)))
                return cfg
    BN = 16
    while triton.cdiv(H, BN) > sms and BN < 128:
        BN *= 2
    BM = min(32, max(16, triton.next_power_of_2(B)))
    n_units = triton.cdiv(H, BN)
    cfg.update(mode="general", BM=BM, BN=BN, n_units=n_units, n_batch=triton.cdiv(B, BM),
               P=min(n_units, sms), W=int(tune.get("W", 4)))
    return cfg


if _HAS_TRITON:

    @triton.jit
    def _tanh(x):
        return 2.0 * tl.sigmoid(2.0 * x) - 1.0

    @triton.jit
    def _softplus(x):
        return tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))

    @triton.jit
    def _grid_barrier(Counter, target):
        tl.debug_barrier()
        tl.atomic_add(Counter, 1, sem="release", scope="gpu")
        cur = tl.atomic_add(Counter, 0, sem="acquire", scope="gpu")
        while cur < target:
            cur = tl.atomic_add(Counter, 0, sem="acquire", scope="gpu")
        tl.debug_barrier()

    @triton.jit
    def _p(Params, idx: tl.constexpr, n, H):
        return tl.load(Params + idx * H + n, mask=n < H, other=0.0)[None, :]

    @triton.jit
    def _load_params(Params, n, H):
        """Derived per-unit parameters, [1, BN] each, in one fixed order."""
        lk = _p(Params, 1, n, H)
        lr = _p(Params, 2, n, H)
        loglam = _p(Params, 17, n, H)
        return (
            _p(Params, 0, n, H),  # beta
            _softplus(lk),  # kappa
            tl.sigmoid(lr),  # recover
            _p(Params, 3, n, H), _p(Params, 4, n, H), _p(Params, 5, n, H),
            _p(Params, 6, n, H), _p(Params, 7, n, H),  # k_s k_y k_b k_n k_bias
            _p(Params, 8, n, H), _p(Params, 9, n, H), _p(Params, 10, n, H),
            _p(Params, 11, n, H), _p(Params, 12, n, H),  # r_s r_y r_b r_n r_bias
            tl.sigmoid(_p(Params, 13, n, H)),  # decay
            _p(Params, 14, n, H), _p(Params, 15, n, H),  # k_c r_c
            tl.sigmoid(_p(Params, 16, n, H)),  # alpha
            _softplus(loglam),  # lambda
            tl.sigmoid(loglam),  # d softplus(lambda)
            tl.sigmoid(_p(Params, 18, n, H)),  # suppress
            tl.sigmoid(lk),  # d softplus(kappa)
        )

    @triton.jit
    def _fwd_math(y, acc_g, expression, b, e, c, wgx,
                  beta, kappa, recover, ks, ky, kb, kn, kbias, rs, ry, rb, rn, rbias,
                  decay, kc, rc, alpha, lam, suppress):
        gate = tl.minimum(tl.maximum(wgx + acc_g + 3.0, 0.0), 6.0) / 6.0
        novelty = _tanh(tl.abs(expression - b))
        c_new = decay * c + (1.0 - decay) * (novelty * (1.0 - e))
        neff = novelty * (1.0 - suppress * c_new)
        tb = _tanh(b)
        k_sig = ks * gate + ky * y + kb * tb + kn * neff + kbias + kc * c_new
        r_sig = rs * gate + ry * y + rb * tb + rn * neff + rbias + rc * c_new
        write_cost = kappa * tl.exp(0.5 * _tanh(k_sig))
        recovery = tl.minimum(tl.maximum(recover * tl.exp(0.5 * _tanh(r_sig)), 0.0), 1.0)
        plast = gate * e
        write = plast * expression
        nb = (1.0 - alpha) * b + beta + lam * write
        ne = tl.minimum(tl.maximum(e + recovery * (1.0 - e) - write_cost * plast, 0.0), 1.0)
        return gate, novelty, c_new, plast, write, nb, ne, neff, write_cost, recovery

    @triton.jit
    def _bwd_local(y, b_prev, c_prev, e_prev, gate, p, ay, c_t,
                   gy0, gb_new, gen, gc_new, gnov0, gp0, gay0, gwrite, ge_out,
                   beta, kappa, recover, ks, ky, kb, kn, kbias, rs, ry, rb, rn, rbias,
                   decay, kc, rc, alpha, lam, sig_lam, suppress, sig_lk):
        """Reverse step up to the recurrent product (``_backward_step`` order)."""
        diff = ay - b_prev
        nov = _tanh(tl.abs(diff))
        tanh_b = _tanh(b_prev)
        neff = nov * (1.0 - suppress * c_t)
        k_sig = ks * gate + ky * y + kb * tanh_b + kn * neff + kbias + kc * c_t
        r_sig = rs * gate + ry * y + rb * tanh_b + rn * neff + rbias + rc * c_t
        tanh_k = _tanh(k_sig)
        tanh_r = _tanh(r_sig)
        exp_k = tl.exp(0.5 * tanh_k)
        exp_r = tl.exp(0.5 * tanh_r)
        write_cost = kappa * exp_k
        recovery_pre = recover * exp_r
        recovery = tl.minimum(tl.maximum(recovery_pre, 0.0), 1.0)
        rc_grad = ((recovery_pre >= 0.0) & (recovery_pre <= 1.0)).to(tl.float32)
        energy_pre = e_prev + recovery * (1.0 - e_prev) - write_cost * p
        ge_pre = gen * ((energy_pre >= 0.0) & (energy_pre <= 1.0)).to(tl.float32)
        g_bprev_state = gb_new * (1.0 - alpha)
        g_eprev_state = ge_pre * (1.0 - recovery)
        gp = gp0 + gb_new * lam * ay - ge_pre * write_cost
        gay = gay0 + gb_new * lam * p
        g_write_cost = -ge_pre * p
        g_recovery = ge_pre * (1.0 - e_prev)
        d_expr_main = gay + gwrite * p
        gp = gp + gwrite * ay
        g_k = g_write_cost * write_cost * 0.5 * (1.0 - tanh_k * tanh_k)
        g_rpre = g_recovery * rc_grad
        g_r = g_rpre * recovery_pre * 0.5 * (1.0 - tanh_r * tanh_r)
        g_gate_energy = g_k * ks + g_r * rs
        gy_energy = g_k * ky + g_r * ry
        gb_energy = (g_k * kb + g_r * rb) * (1.0 - tanh_b * tanh_b)
        gnov_eff = g_k * kn + g_r * rn
        gc_energy = g_k * kc + g_r * rc
        gate_open = ((gate > 0.0) & (gate < 1.0)).to(tl.float32)
        dgate_pre = (gp * e_prev + g_gate_energy) * (gate_open / 6.0)
        ge_gate = gp * gate
        stress = nov * (1.0 - e_prev)
        c_new = decay * c_prev + (1.0 - decay) * stress
        g_c_new = gc_new + gc_energy - gnov_eff * nov * suppress
        g_stress = g_c_new * (1.0 - decay)
        g_nov = gnov_eff * (1.0 - suppress * c_new) + g_stress * (1.0 - e_prev)
        g_e_prev_cort = -g_stress * nov
        sgn = tl.where(diff > 0.0, 1.0, tl.where(diff < 0.0, -1.0, 0.0))
        d_nov = (gnov0 + g_nov) * (1.0 - nov * nov) * sgn
        d_expr = d_expr_main + d_nov
        return (
            dgate_pre,
            d_expr,
            gy0 + gy_energy,  # gy before the recurrent adjoint
            g_bprev_state + gb_energy - d_nov,  # next gb before the y pre-activation
            g_eprev_state + ge_gate + g_e_prev_cort + ge_out,  # next ge
            g_c_new * decay,  # next gc
            gb_new,
            g_write_cost * exp_k * sig_lk,
            g_rpre * exp_r * recover * (1.0 - recover),
            g_k * gate, g_k * y, g_k * tanh_b, g_k * neff, g_k,
            g_r * gate, g_r * y, g_r * tanh_b, g_r * neff, g_r,
            g_c_new * (c_prev - stress) * decay * (1.0 - decay),
            g_k * c_t, g_r * c_t,
            gb_new * (-b_prev) * alpha * (1.0 - alpha),
            gb_new * (p * ay) * sig_lam,
            gnov_eff * nov * (-c_new) * suppress * (1.0 - suppress),
        )

    @triton.jit
    def _fwd_product(YBuf, cur, W, m, n, B, H,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, IP: tl.constexpr):
        rk = tl.arange(0, BK)
        mmask = m < B
        nmask = n < H
        acc_g = tl.zeros((BM, BN), dtype=tl.float32)
        acc_e = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, H, BK):
            k = k0 + rk
            kmask = k < H
            ya = tl.load(YBuf + cur + m[:, None] * H + k[None, :],
                         mask=mmask[:, None] & kmask[None, :], other=0.0, cache_modifier=".cg")
            wg = tl.load(W + n[:, None] * H + k[None, :],
                         mask=nmask[:, None] & kmask[None, :], other=0.0, cache_modifier=".ca")
            wa = tl.load(W + (H + n[:, None]) * H + k[None, :],
                         mask=nmask[:, None] & kmask[None, :], other=0.0, cache_modifier=".ca")
            acc_g = tl.dot(ya, tl.trans(wg), acc_g, input_precision=IP)
            acc_e = tl.dot(ya, tl.trans(wa), acc_e, input_precision=IP)
        return acc_g, acc_e

    @triton.jit
    def _bwd_product(DBuf, dcur, Wt, m, n, B, H,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, IP: tl.constexpr):
        rk = tl.arange(0, BK)
        mmask = m < B
        nmask = n < H
        adj = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, 2 * H, BK):
            k = k0 + rk
            kmask = k < 2 * H
            d = tl.load(DBuf + dcur + m[:, None] * (2 * H) + k[None, :],
                        mask=mmask[:, None] & kmask[None, :], other=0.0, cache_modifier=".cg")
            wt = tl.load(Wt + n[:, None] * (2 * H) + k[None, :],
                         mask=nmask[:, None] & kmask[None, :], other=0.0, cache_modifier=".ca")
            adj = tl.dot(d, tl.trans(wt), adj, input_precision=IP)
        return adj

    @triton.jit
    def _bwd_load(U, ETape, CTape, GTape, Plas, Expr, B0, C0,
                  GU, GNov, GP, GAy, GWr, GEo, GCo, m, n, t, B, T, H,
                  HAS_GU: tl.constexpr, HAS_GNOV: tl.constexpr, HAS_GP: tl.constexpr,
                  HAS_GAY: tl.constexpr, HAS_GWR: tl.constexpr, HAS_GEO: tl.constexpr,
                  HAS_GCO: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
        """Every tape and output-gradient tile the reverse step ``t`` reads (t may be -1)."""
        valid = (m[:, None] < B) & (n[None, :] < H) & (t >= 0)
        ts = tl.maximum(t, 0)
        sidx = m[:, None] * H + n[None, :]
        tidx = (m[:, None] * T + ts) * H + n[None, :]
        uidx = (m[:, None] * T + ts) * (2 * H) + n[None, :]
        later = valid & (t > 0)
        first = valid & (t == 0)
        y = tl.load(U + uidx, mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
        b_prev = tl.where(t > 0, tl.load(U + uidx - H, mask=later, other=0.0, eviction_policy="evict_first").to(tl.float32),
                          tl.load(B0 + sidx, mask=first, other=0.0))
        c_prev = tl.where(t > 0, tl.load(CTape + tidx - H, mask=later, other=0.0, eviction_policy="evict_first").to(tl.float32),
                          tl.load(C0 + sidx, mask=first, other=0.0))
        e_prev = tl.load(ETape + tidx, mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
        gate = tl.load(GTape + tidx, mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
        p = tl.load(Plas + tidx, mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
        ay = tl.load(Expr + tidx, mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
        c_t = tl.load(CTape + tidx, mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
        zero = tl.zeros((BM, BN), dtype=tl.float32)
        if HAS_GU:
            gy0 = tl.load(GU + uidx, mask=valid, other=0.0).to(tl.float32)
            gbo = tl.load(GU + uidx + H, mask=valid, other=0.0).to(tl.float32)
        else:
            gy0 = zero
            gbo = zero
        gnov0 = tl.load(GNov + tidx, mask=valid, other=0.0).to(tl.float32) if HAS_GNOV else zero
        gp0 = tl.load(GP + tidx, mask=valid, other=0.0).to(tl.float32) if HAS_GP else zero
        gay0 = tl.load(GAy + tidx, mask=valid, other=0.0).to(tl.float32) if HAS_GAY else zero
        gwrite = tl.load(GWr + tidx, mask=valid, other=0.0).to(tl.float32) if HAS_GWR else zero
        ge_out = tl.load(GEo + tidx, mask=valid, other=0.0).to(tl.float32) if HAS_GEO else zero
        gco = tl.load(GCo + tidx, mask=valid, other=0.0).to(tl.float32) if HAS_GCO else zero
        return y, b_prev, c_prev, e_prev, gate, p, ay, c_t, gy0, gbo, gnov0, gp0, gay0, gwrite, ge_out, gco

    # ----------------------------------------------------------- forward, single
    @triton.jit
    def _core_fwd_single(
        Wx, Wgx, W, Params, B0, E0, C0, YBuf, Counter,
        U, Nov, Plas, Expr, Write, ETape, CTape, GTape, FB, FE, FC,
        BPrev, CPrev, GPre, NEff, WCost, Recov,
        B, T, H, P, N_UNITS, wx_st, wgx_st,
        EXTRA: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, IP: tl.constexpr,
    ):
        pid = tl.program_id(0)
        OPT = YBuf.dtype.element_ty
        TT = U.dtype.element_ty
        n = (pid % N_UNITS) * BN + tl.arange(0, BN)
        m = (pid // N_UNITS) * BM + tl.arange(0, BM)
        mask = (m[:, None] < B) & (n[None, :] < H)
        sidx = m[:, None] * H + n[None, :]
        (beta, kappa, recover, ks, ky, kb, kn, kbias, rs, ry, rb, rn, rbias,
         decay, kc, rc, alpha, lam, sig_lam, suppress, sig_lk) = _load_params(Params, n, H)
        b = tl.load(B0 + sidx, mask=mask, other=0.0)
        e = tl.load(E0 + sidx, mask=mask, other=0.0)
        c = tl.load(C0 + sidx, mask=mask, other=0.0)
        row = m[:, None] * T
        wx = tl.load(Wx + row * wx_st + n[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        wgx = tl.load(Wgx + row * wgx_st + n[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        y = _tanh(wx + b)
        tl.store(YBuf + sidx, y.to(OPT), mask=mask)
        _grid_barrier(Counter, P)
        for t in range(0, T):
            tidx = (row + t) * H + n[None, :]
            ahead = mask & (t + 1 < T)
            wx_n = tl.load(Wx + (row + t + 1) * wx_st + n[None, :], mask=ahead, other=0.0, eviction_policy="evict_first").to(tl.float32)
            wgx_n = tl.load(Wgx + (row + t + 1) * wgx_st + n[None, :], mask=ahead, other=0.0, eviction_policy="evict_first").to(tl.float32)
            acc_g, expression = _fwd_product(YBuf, (t % 2) * B * H, W, m, n, B, H, BM, BN, BK, IP)
            c_prev = c
            gate, novelty, c, plast, write, nb, ne, neff, write_cost, recovery = _fwd_math(
                y, acc_g, expression, b, e, c, wgx,
                beta, kappa, recover, ks, ky, kb, kn, kbias, rs, ry, rb, rn, rbias,
                decay, kc, rc, alpha, lam, suppress)
            y_n = _tanh(wx_n + nb)
            tl.store(YBuf + ((t + 1) % 2) * B * H + sidx, y_n.to(OPT), mask=ahead)
            uidx = (row + t) * (2 * H) + n[None, :]
            tl.store(U + uidx, y.to(TT), mask=mask, eviction_policy="evict_first")
            tl.store(U + uidx + H, nb.to(TT), mask=mask, eviction_policy="evict_first")
            tl.store(Nov + tidx, novelty.to(TT), mask=mask, eviction_policy="evict_first")
            tl.store(Plas + tidx, plast.to(TT), mask=mask, eviction_policy="evict_first")
            tl.store(Expr + tidx, expression.to(TT), mask=mask, eviction_policy="evict_first")
            tl.store(Write + tidx, write.to(TT), mask=mask, eviction_policy="evict_first")
            tl.store(ETape + tidx, e.to(TT), mask=mask, eviction_policy="evict_first")
            tl.store(CTape + tidx, c.to(TT), mask=mask, eviction_policy="evict_first")
            tl.store(GTape + tidx, gate.to(TT), mask=mask, eviction_policy="evict_first")
            if EXTRA:
                tl.store(BPrev + tidx, b, mask=mask)
                tl.store(CPrev + tidx, c_prev, mask=mask)
                tl.store(GPre + tidx, gate * 6.0 - 3.0, mask=mask)
                tl.store(NEff + tidx, neff, mask=mask)
                tl.store(WCost + tidx, write_cost, mask=mask)
                tl.store(Recov + tidx, recovery, mask=mask)
            b = nb
            e = ne
            y = y_n
            wgx = wgx_n
            if t + 1 < T:
                _grid_barrier(Counter, (t + 2) * P)
        tl.store(FB + sidx, b, mask=mask)
        tl.store(FE + sidx, e, mask=mask)
        tl.store(FC + sidx, c, mask=mask)

    # ---------------------------------------------------------- forward, general
    @triton.jit
    def _core_fwd_general(
        Wx, Wgx, W, Params, Bst, Est, Cst, YBuf, Counter,
        U, Nov, Plas, Expr, Write, ETape, CTape, GTape,
        BPrev, CPrev, GPre, NEff, WCost, Recov,
        B, T, H, P, N_UNITS, N_BATCH, wx_st, wgx_st,
        EXTRA: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, IP: tl.constexpr,
    ):
        pid = tl.program_id(0)
        OPT = YBuf.dtype.element_ty
        TT = U.dtype.element_ty
        for nt in range(pid, N_UNITS, P):
            n = nt * BN + tl.arange(0, BN)
            for mt in range(0, N_BATCH):
                m = mt * BM + tl.arange(0, BM)
                mask = (m[:, None] < B) & (n[None, :] < H)
                sidx = m[:, None] * H + n[None, :]
                b = tl.load(Bst + sidx, mask=mask, other=0.0)
                wx = tl.load(Wx + (m[:, None] * T) * wx_st + n[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                tl.store(YBuf + sidx, _tanh(wx + b).to(OPT), mask=mask)
        _grid_barrier(Counter, P)
        for t in range(0, T):
            for nt in range(pid, N_UNITS, P):
                n = nt * BN + tl.arange(0, BN)
                (beta, kappa, recover, ks, ky, kb, kn, kbias, rs, ry, rb, rn, rbias,
                 decay, kc, rc, alpha, lam, sig_lam, suppress, sig_lk) = _load_params(Params, n, H)
                for mt in range(0, N_BATCH):
                    m = mt * BM + tl.arange(0, BM)
                    mask = (m[:, None] < B) & (n[None, :] < H)
                    ahead = mask & (t + 1 < T)
                    sidx = m[:, None] * H + n[None, :]
                    row_t = m[:, None] * T + t
                    tidx = row_t * H + n[None, :]
                    acc_g, expression = _fwd_product(YBuf, (t % 2) * B * H, W, m, n, B, H, BM, BN, BK, IP)
                    b = tl.load(Bst + sidx, mask=mask, other=0.0)
                    e = tl.load(Est + sidx, mask=mask, other=0.0)
                    c = tl.load(Cst + sidx, mask=mask, other=0.0)
                    y = _tanh(tl.load(Wx + row_t * wx_st + n[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) + b)
                    wgx = tl.load(Wgx + row_t * wgx_st + n[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                    c_prev = c
                    gate, novelty, c, plast, write, nb, ne, neff, write_cost, recovery = _fwd_math(
                        y, acc_g, expression, b, e, c, wgx,
                        beta, kappa, recover, ks, ky, kb, kn, kbias, rs, ry, rb, rn, rbias,
                        decay, kc, rc, alpha, lam, suppress)
                    uidx = row_t * (2 * H) + n[None, :]
                    tl.store(U + uidx, y.to(TT), mask=mask, eviction_policy="evict_first")
                    tl.store(U + uidx + H, nb.to(TT), mask=mask, eviction_policy="evict_first")
                    tl.store(Nov + tidx, novelty.to(TT), mask=mask, eviction_policy="evict_first")
                    tl.store(Plas + tidx, plast.to(TT), mask=mask, eviction_policy="evict_first")
                    tl.store(Expr + tidx, expression.to(TT), mask=mask, eviction_policy="evict_first")
                    tl.store(Write + tidx, write.to(TT), mask=mask, eviction_policy="evict_first")
                    tl.store(ETape + tidx, e.to(TT), mask=mask, eviction_policy="evict_first")
                    tl.store(CTape + tidx, c.to(TT), mask=mask, eviction_policy="evict_first")
                    tl.store(GTape + tidx, gate.to(TT), mask=mask, eviction_policy="evict_first")
                    if EXTRA:
                        tl.store(BPrev + tidx, b, mask=mask)
                        tl.store(CPrev + tidx, c_prev, mask=mask)
                        tl.store(GPre + tidx, gate * 6.0 - 3.0, mask=mask)
                        tl.store(NEff + tidx, neff, mask=mask)
                        tl.store(WCost + tidx, write_cost, mask=mask)
                        tl.store(Recov + tidx, recovery, mask=mask)
                    tl.store(Bst + sidx, nb, mask=mask)
                    tl.store(Est + sidx, ne, mask=mask)
                    tl.store(Cst + sidx, c, mask=mask)
                    wx1 = tl.load(Wx + (row_t + 1) * wx_st + n[None, :], mask=ahead, other=0.0, eviction_policy="evict_first").to(tl.float32)
                    tl.store(YBuf + ((t + 1) % 2) * B * H + sidx, _tanh(wx1 + nb).to(OPT), mask=ahead)
            if t + 1 < T:
                _grid_barrier(Counter, (t + 2) * P)

    # ----------------------------------------------------------- reverse, single
    @triton.jit
    def _core_bwd_single(
        U, ETape, CTape, GTape, Plas, Expr, B0, C0,
        GU, GNov, GP, GAy, GWr, GEo, GCo,
        Wt, Params, GB, GE, GC, DBuf, Counter,
        GWx, GWgx, Day, PPart, SPart,
        B, T, H, P, N_UNITS, gua_st,
        HAS_GU: tl.constexpr, HAS_GNOV: tl.constexpr, HAS_GP: tl.constexpr,
        HAS_GAY: tl.constexpr, HAS_GWR: tl.constexpr, HAS_GEO: tl.constexpr,
        HAS_GCO: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, IP: tl.constexpr,
    ):
        pid = tl.program_id(0)
        OPT = DBuf.dtype.element_ty
        GT = GWx.dtype.element_ty
        mt = pid // N_UNITS
        n = (pid % N_UNITS) * BN + tl.arange(0, BN)
        m = mt * BM + tl.arange(0, BM)
        mask = (m[:, None] < B) & (n[None, :] < H)
        fm = mask.to(tl.float32)
        sidx = m[:, None] * H + n[None, :]
        didx = m[:, None] * (2 * H) + n[None, :]
        (beta, kappa, recover, ks, ky, kb, kn, kbias, rs, ry, rb, rn, rbias,
         decay, kc, rc, alpha, lam, sig_lam, suppress, sig_lk) = _load_params(Params, n, H)
        gb = tl.load(GB + sidx, mask=mask, other=0.0)
        ge = tl.load(GE + sidx, mask=mask, other=0.0)
        gc = tl.load(GC + sidx, mask=mask, other=0.0)
        a0 = tl.zeros((BN,), dtype=tl.float32)
        a1 = tl.zeros((BN,), dtype=tl.float32)
        a2 = tl.zeros((BN,), dtype=tl.float32)
        a3 = tl.zeros((BN,), dtype=tl.float32)
        a4 = tl.zeros((BN,), dtype=tl.float32)
        a5 = tl.zeros((BN,), dtype=tl.float32)
        a6 = tl.zeros((BN,), dtype=tl.float32)
        a7 = tl.zeros((BN,), dtype=tl.float32)
        a8 = tl.zeros((BN,), dtype=tl.float32)
        a9 = tl.zeros((BN,), dtype=tl.float32)
        a10 = tl.zeros((BN,), dtype=tl.float32)
        a11 = tl.zeros((BN,), dtype=tl.float32)
        a12 = tl.zeros((BN,), dtype=tl.float32)
        a13 = tl.zeros((BN,), dtype=tl.float32)
        a14 = tl.zeros((BN,), dtype=tl.float32)
        a15 = tl.zeros((BN,), dtype=tl.float32)
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        (y, b_prev, c_prev, e_prev, gate, p, ay, c_t, gy0, gbo, gnov0, gp0, gay0, gwrite, ge_out,
         gco) = _bwd_load(U, ETape, CTape, GTape, Plas, Expr, B0, C0, GU, GNov, GP, GAy, GWr, GEo,
                          GCo, m, n, T - 1, B, T, H, HAS_GU, HAS_GNOV, HAS_GP, HAS_GAY, HAS_GWR,
                          HAS_GEO, HAS_GCO, BM, BN)
        for i in range(0, T):
            t = T - 1 - i
            dcur = (t % 2) * B * (2 * H)
            tidx = (m[:, None] * T + t) * H + n[None, :]
            (dgate_pre, d_expr, gyp, gbp, ge, gc,
             p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15,
             q0, q1, q2) = _bwd_local(
                y, b_prev, c_prev, e_prev, gate, p, ay, c_t,
                gy0, gbo + gb, ge, gc + gco, gnov0, gp0, gay0, gwrite, ge_out,
                beta, kappa, recover, ks, ky, kb, kn, kbias, rs, ry, rb, rn, rbias,
                decay, kc, rc, alpha, lam, sig_lam, suppress, sig_lk)
            tl.store(DBuf + dcur + didx, dgate_pre.to(OPT), mask=mask)
            tl.store(DBuf + dcur + didx + H, d_expr.to(OPT), mask=mask)
            gidx = (m[:, None] * T + t) * gua_st + n[None, :]
            tl.store(GWgx + gidx, dgate_pre.to(GT), mask=mask, eviction_policy="evict_first")
            tl.store(Day + gidx, d_expr.to(GT), mask=mask, eviction_policy="evict_first")
            a0 += tl.sum(p0 * fm, 0)
            a1 += tl.sum(p1 * fm, 0)
            a2 += tl.sum(p2 * fm, 0)
            a3 += tl.sum(p3 * fm, 0)
            a4 += tl.sum(p4 * fm, 0)
            a5 += tl.sum(p5 * fm, 0)
            a6 += tl.sum(p6 * fm, 0)
            a7 += tl.sum(p7 * fm, 0)
            a8 += tl.sum(p8 * fm, 0)
            a9 += tl.sum(p9 * fm, 0)
            a10 += tl.sum(p10 * fm, 0)
            a11 += tl.sum(p11 * fm, 0)
            a12 += tl.sum(p12 * fm, 0)
            a13 += tl.sum(p13 * fm, 0)
            a14 += tl.sum(p14 * fm, 0)
            a15 += tl.sum(p15 * fm, 0)
            s0 += tl.sum(tl.sum(q0 * fm, 1), 0)
            s1 += tl.sum(tl.sum(q1 * fm, 1), 0)
            s2 += tl.sum(tl.sum(q2 * fm, 1), 0)
            y_t = y
            (y, b_prev, c_prev, e_prev, gate, p, ay, c_t, gy0, gbo, gnov0, gp0, gay0, gwrite,
             ge_out, gco) = _bwd_load(U, ETape, CTape, GTape, Plas, Expr, B0, C0, GU, GNov, GP,
                                      GAy, GWr, GEo, GCo, m, n, t - 1, B, T, H, HAS_GU, HAS_GNOV,
                                      HAS_GP, HAS_GAY, HAS_GWR, HAS_GEO, HAS_GCO, BM, BN)
            _grid_barrier(Counter, (i + 1) * P)
            adj = _bwd_product(DBuf, dcur, Wt, m, n, B, H, BM, BN, BK, IP)
            gpre = (gyp + adj) * (1.0 - y_t * y_t)
            gb = gbp + gpre
            tl.store(GWx + tidx, gpre.to(GT), mask=mask, eviction_policy="evict_first")
        tl.store(GB + sidx, gb, mask=mask)
        tl.store(GE + sidx, ge, mask=mask)
        tl.store(GC + sidx, gc, mask=mask)
        nmask = n < H
        base = PPart + mt * 16 * H + n
        tl.store(base + 0 * H, a0, mask=nmask)
        tl.store(base + 1 * H, a1, mask=nmask)
        tl.store(base + 2 * H, a2, mask=nmask)
        tl.store(base + 3 * H, a3, mask=nmask)
        tl.store(base + 4 * H, a4, mask=nmask)
        tl.store(base + 5 * H, a5, mask=nmask)
        tl.store(base + 6 * H, a6, mask=nmask)
        tl.store(base + 7 * H, a7, mask=nmask)
        tl.store(base + 8 * H, a8, mask=nmask)
        tl.store(base + 9 * H, a9, mask=nmask)
        tl.store(base + 10 * H, a10, mask=nmask)
        tl.store(base + 11 * H, a11, mask=nmask)
        tl.store(base + 12 * H, a12, mask=nmask)
        tl.store(base + 13 * H, a13, mask=nmask)
        tl.store(base + 14 * H, a14, mask=nmask)
        tl.store(base + 15 * H, a15, mask=nmask)
        tl.store(SPart + pid * 3 + 0, s0)
        tl.store(SPart + pid * 3 + 1, s1)
        tl.store(SPart + pid * 3 + 2, s2)

    # ---------------------------------------------------------- reverse, general
    @triton.jit
    def _core_bwd_general(
        U, ETape, CTape, GTape, Plas, Expr, B0, C0,
        GU, GNov, GP, GAy, GWr, GEo, GCo,
        Wt, Params, GB, GE, GC, GYP, GBP, DBuf, Counter,
        GWx, GWgx, Day, PAcc, SPart,
        B, T, H, P, N_UNITS, N_BATCH, gua_st,
        HAS_GU: tl.constexpr, HAS_GNOV: tl.constexpr, HAS_GP: tl.constexpr,
        HAS_GAY: tl.constexpr, HAS_GWR: tl.constexpr, HAS_GEO: tl.constexpr,
        HAS_GCO: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, IP: tl.constexpr,
    ):
        pid = tl.program_id(0)
        OPT = DBuf.dtype.element_ty
        GT = GWx.dtype.element_ty
        s_alpha = 0.0
        s_lam = 0.0
        s_sup = 0.0
        for i in range(0, T):
            t = T - 1 - i
            dcur = (t % 2) * B * (2 * H)
            for nt in range(pid, N_UNITS, P):
                n = nt * BN + tl.arange(0, BN)
                nmask = n < H
                (beta, kappa, recover, ks, ky, kb, kn, kbias, rs, ry, rb, rn, rbias,
                 decay, kc, rc, alpha, lam, sig_lam, suppress, sig_lk) = _load_params(Params, n, H)
                a0 = tl.zeros((BN,), dtype=tl.float32)
                a1 = tl.zeros((BN,), dtype=tl.float32)
                a2 = tl.zeros((BN,), dtype=tl.float32)
                a3 = tl.zeros((BN,), dtype=tl.float32)
                a4 = tl.zeros((BN,), dtype=tl.float32)
                a5 = tl.zeros((BN,), dtype=tl.float32)
                a6 = tl.zeros((BN,), dtype=tl.float32)
                a7 = tl.zeros((BN,), dtype=tl.float32)
                a8 = tl.zeros((BN,), dtype=tl.float32)
                a9 = tl.zeros((BN,), dtype=tl.float32)
                a10 = tl.zeros((BN,), dtype=tl.float32)
                a11 = tl.zeros((BN,), dtype=tl.float32)
                a12 = tl.zeros((BN,), dtype=tl.float32)
                a13 = tl.zeros((BN,), dtype=tl.float32)
                a14 = tl.zeros((BN,), dtype=tl.float32)
                a15 = tl.zeros((BN,), dtype=tl.float32)
                for mt in range(0, N_BATCH):
                    m = mt * BM + tl.arange(0, BM)
                    mask = (m[:, None] < B) & nmask[None, :]
                    fm = mask.to(tl.float32)
                    sidx = m[:, None] * H + n[None, :]
                    tidx = (m[:, None] * T + t) * H + n[None, :]
                    didx = m[:, None] * (2 * H) + n[None, :]
                    (y, b_prev, c_prev, e_prev, gate, p, ay, c_t, gy0, gbo, gnov0, gp0, gay0,
                     gwrite, ge_out, gco) = _bwd_load(
                        U, ETape, CTape, GTape, Plas, Expr, B0, C0, GU, GNov, GP, GAy, GWr, GEo,
                        GCo, m, n, t, B, T, H, HAS_GU, HAS_GNOV, HAS_GP, HAS_GAY, HAS_GWR,
                        HAS_GEO, HAS_GCO, BM, BN)
                    gb = tl.load(GB + sidx, mask=mask, other=0.0)
                    ge = tl.load(GE + sidx, mask=mask, other=0.0)
                    gc = tl.load(GC + sidx, mask=mask, other=0.0)
                    (dgate_pre, d_expr, gyp, gbp, ge, gc,
                     p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15,
                     q0, q1, q2) = _bwd_local(
                        y, b_prev, c_prev, e_prev, gate, p, ay, c_t,
                        gy0, gbo + gb, ge, gc + gco, gnov0, gp0, gay0, gwrite, ge_out,
                        beta, kappa, recover, ks, ky, kb, kn, kbias, rs, ry, rb, rn, rbias,
                        decay, kc, rc, alpha, lam, sig_lam, suppress, sig_lk)
                    tl.store(DBuf + dcur + didx, dgate_pre.to(OPT), mask=mask)
                    tl.store(DBuf + dcur + didx + H, d_expr.to(OPT), mask=mask)
                    gidx = (m[:, None] * T + t) * gua_st + n[None, :]
                    tl.store(GWgx + gidx, dgate_pre.to(GT), mask=mask, eviction_policy="evict_first")
                    tl.store(Day + gidx, d_expr.to(GT), mask=mask, eviction_policy="evict_first")
                    tl.store(GYP + sidx, gyp, mask=mask)
                    tl.store(GBP + sidx, gbp, mask=mask)
                    tl.store(GE + sidx, ge, mask=mask)
                    tl.store(GC + sidx, gc, mask=mask)
                    a0 += tl.sum(p0 * fm, 0)
                    a1 += tl.sum(p1 * fm, 0)
                    a2 += tl.sum(p2 * fm, 0)
                    a3 += tl.sum(p3 * fm, 0)
                    a4 += tl.sum(p4 * fm, 0)
                    a5 += tl.sum(p5 * fm, 0)
                    a6 += tl.sum(p6 * fm, 0)
                    a7 += tl.sum(p7 * fm, 0)
                    a8 += tl.sum(p8 * fm, 0)
                    a9 += tl.sum(p9 * fm, 0)
                    a10 += tl.sum(p10 * fm, 0)
                    a11 += tl.sum(p11 * fm, 0)
                    a12 += tl.sum(p12 * fm, 0)
                    a13 += tl.sum(p13 * fm, 0)
                    a14 += tl.sum(p14 * fm, 0)
                    a15 += tl.sum(p15 * fm, 0)
                    s_alpha += tl.sum(tl.sum(q0 * fm, 1), 0)
                    s_lam += tl.sum(tl.sum(q1 * fm, 1), 0)
                    s_sup += tl.sum(tl.sum(q2 * fm, 1), 0)
                base = PAcc + n
                tl.store(base + 0 * H, tl.load(base + 0 * H, mask=nmask, other=0.0) + a0, mask=nmask)
                tl.store(base + 1 * H, tl.load(base + 1 * H, mask=nmask, other=0.0) + a1, mask=nmask)
                tl.store(base + 2 * H, tl.load(base + 2 * H, mask=nmask, other=0.0) + a2, mask=nmask)
                tl.store(base + 3 * H, tl.load(base + 3 * H, mask=nmask, other=0.0) + a3, mask=nmask)
                tl.store(base + 4 * H, tl.load(base + 4 * H, mask=nmask, other=0.0) + a4, mask=nmask)
                tl.store(base + 5 * H, tl.load(base + 5 * H, mask=nmask, other=0.0) + a5, mask=nmask)
                tl.store(base + 6 * H, tl.load(base + 6 * H, mask=nmask, other=0.0) + a6, mask=nmask)
                tl.store(base + 7 * H, tl.load(base + 7 * H, mask=nmask, other=0.0) + a7, mask=nmask)
                tl.store(base + 8 * H, tl.load(base + 8 * H, mask=nmask, other=0.0) + a8, mask=nmask)
                tl.store(base + 9 * H, tl.load(base + 9 * H, mask=nmask, other=0.0) + a9, mask=nmask)
                tl.store(base + 10 * H, tl.load(base + 10 * H, mask=nmask, other=0.0) + a10, mask=nmask)
                tl.store(base + 11 * H, tl.load(base + 11 * H, mask=nmask, other=0.0) + a11, mask=nmask)
                tl.store(base + 12 * H, tl.load(base + 12 * H, mask=nmask, other=0.0) + a12, mask=nmask)
                tl.store(base + 13 * H, tl.load(base + 13 * H, mask=nmask, other=0.0) + a13, mask=nmask)
                tl.store(base + 14 * H, tl.load(base + 14 * H, mask=nmask, other=0.0) + a14, mask=nmask)
                tl.store(base + 15 * H, tl.load(base + 15 * H, mask=nmask, other=0.0) + a15, mask=nmask)
            _grid_barrier(Counter, (i + 1) * P)
            for nt in range(pid, N_UNITS, P):
                n = nt * BN + tl.arange(0, BN)
                for mt in range(0, N_BATCH):
                    m = mt * BM + tl.arange(0, BM)
                    mask = (m[:, None] < B) & (n[None, :] < H)
                    sidx = m[:, None] * H + n[None, :]
                    tidx = (m[:, None] * T + t) * H + n[None, :]
                    adj = _bwd_product(DBuf, dcur, Wt, m, n, B, H, BM, BN, BK, IP)
                    y = tl.load(U + (m[:, None] * T + t) * (2 * H) + n[None, :], mask=mask,
                                other=0.0).to(tl.float32)
                    gpre = (tl.load(GYP + sidx, mask=mask, other=0.0) + adj) * (1.0 - y * y)
                    tl.store(GB + sidx, tl.load(GBP + sidx, mask=mask, other=0.0) + gpre, mask=mask)
                    tl.store(GWx + tidx, gpre.to(GT), mask=mask, eviction_policy="evict_first")
        tl.store(SPart + pid * 3 + 0, s_alpha)
        tl.store(SPart + pid * 3 + 1, s_lam)
        tl.store(SPart + pid * 3 + 2, s_sup)


if _HAS_TRITON:

    # ------------------------------------------------------ stepwise layout
    @triton.jit
    def _finish_reverse(U, GYP, ADJ, GBP, GB, GWX, SIZE, H, SU, SW,
                        BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = i < SIZE
        b, h = i // H, i % H
        y = tl.load(U + b * SU + h, mask, 0.).to(tl.float32)
        dy = tl.load(GYP + i, mask, 0.) + tl.load(ADJ + i, mask, 0.)
        pre = dy * (1. - y * y)
        tl.store(GB + i, tl.load(GBP + i, mask, 0.) + pre, mask)
        tl.store(GWX + b * SW + h, pre, mask)

    def _finish_reverse_into(U, gyp, adj, gbp, gb, gWx):
        # The last adjoint belongs to the first input, whose tape is strided.
        size = gb.numel()
        with torch.cuda.device(U.device):
            _finish_reverse[(triton.cdiv(size, 256),)](
                U, gyp, adj, gbp, gb, gWx, size, gb.shape[-1], U.stride(0),
                gWx.stride(0), BLOCK=256, num_warps=4, enable_fp_fusion=False)

    # Large batches: the recurrent product of each step is ONE cuBLAS GEMM
    # (FP32 result) and the whole pointwise step ONE kernel over (batch tile,
    # unit tile) -- the same ``_fwd_math``/``_bwd_local`` as the persistent
    # layouts. Each weight is read once per step at GEMM efficiency; no grid
    # barrier (kernel boundaries order the steps). Tiles own their batch rows
    # and units, so partial sums need no atomics (deterministic).

    @triton.jit(do_not_specialize=["t"])
    def _step_fwd(
        G, Wx, Wgx, Params, Bst, Est, Cst, YNext,
        U, Nov, Plas, Expr, Write, ETape, CTape, GTape,
        BPrev, CPrev, GPre, NEff, WCost, Recov,
        B, T, H, t, wx_st, wgx_st,
        EXTRA: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
        YCurrent=None, W=None, BK: tl.constexpr = 0, IP: tl.constexpr = "ieee",
    ):
        m = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        OPT = YNext.dtype.element_ty
        TT = U.dtype.element_ty
        mask = (m[:, None] < B) & (n[None, :] < H)
        ahead = mask & (t + 1 < T)
        sidx = m[:, None] * H + n[None, :]
        row_t = m[:, None] * T + t
        tidx = row_t * H + n[None, :]
        gidx = m[:, None] * (2 * H) + n[None, :]
        (beta, kappa, recover, ks, ky, kb, kn, kbias, rs, ry, rb, rn, rbias,
         decay, kc, rc, alpha, lam, sig_lam, suppress, sig_lk) = _load_params(Params, n, H)
        if BK:
            acc_g, expression = _fwd_product(YCurrent, 0, W, m, n, B, H, BM, BN, BK, IP)
        else:
            acc_g = tl.load(G + gidx, mask=mask, other=0.0)
            expression = tl.load(G + gidx + H, mask=mask, other=0.0)
        b = tl.load(Bst + sidx, mask=mask, other=0.0)
        e = tl.load(Est + sidx, mask=mask, other=0.0)
        c = tl.load(Cst + sidx, mask=mask, other=0.0)
        y = _tanh(tl.load(Wx + row_t * wx_st + n[None, :], mask=mask, other=0.0).to(tl.float32) + b)
        wgx = tl.load(Wgx + row_t * wgx_st + n[None, :], mask=mask, other=0.0).to(tl.float32)
        c_prev = c
        gate, novelty, c, plast, write, nb, ne, neff, write_cost, recovery = _fwd_math(
            y, acc_g, expression, b, e, c, wgx,
            beta, kappa, recover, ks, ky, kb, kn, kbias, rs, ry, rb, rn, rbias,
            decay, kc, rc, alpha, lam, suppress)
        uidx = row_t * (2 * H) + n[None, :]
        tl.store(U + uidx, y.to(TT), mask=mask)
        tl.store(U + uidx + H, nb.to(TT), mask=mask)
        tl.store(Nov + tidx, novelty.to(TT), mask=mask)
        tl.store(Plas + tidx, plast.to(TT), mask=mask)
        tl.store(Expr + tidx, expression.to(TT), mask=mask)
        tl.store(Write + tidx, write.to(TT), mask=mask)
        tl.store(ETape + tidx, e.to(TT), mask=mask)
        tl.store(CTape + tidx, c.to(TT), mask=mask)
        tl.store(GTape + tidx, gate.to(TT), mask=mask)
        if EXTRA:
            tl.store(BPrev + tidx, b, mask=mask)
            tl.store(CPrev + tidx, c_prev, mask=mask)
            tl.store(GPre + tidx, gate * 6.0 - 3.0, mask=mask)
            tl.store(NEff + tidx, neff, mask=mask)
            tl.store(WCost + tidx, write_cost, mask=mask)
            tl.store(Recov + tidx, recovery, mask=mask)
        tl.store(Bst + sidx, nb, mask=mask)
        tl.store(Est + sidx, ne, mask=mask)
        tl.store(Cst + sidx, c, mask=mask)
        wx1 = tl.load(Wx + (row_t + 1) * wx_st + n[None, :], mask=ahead, other=0.0).to(tl.float32)
        tl.store(YNext + sidx, _tanh(wx1 + nb).to(OPT), mask=ahead)

    @triton.jit(do_not_specialize=["t"])
    def _step_bwd(
        U, ETape, CTape, GTape, Plas, Expr, B0, C0,
        GU, GNov, GP, GAy, GWr, GEo, GCo,
        Params, GB, GE, GC, GYP, GBP, Adj, DOut,
        GWx, GWgx, Day, PPart, SPart,
        B, T, H, t, N_UNITS, gua_st,
        HAS_GU: tl.constexpr, HAS_GNOV: tl.constexpr, HAS_GP: tl.constexpr,
        HAS_GAY: tl.constexpr, HAS_GWR: tl.constexpr, HAS_GEO: tl.constexpr,
        HAS_GCO: tl.constexpr, FINISH: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr,
        DIn=None, Wt=None, BK: tl.constexpr = 0, IP: tl.constexpr = "ieee",
    ):
        pm = tl.program_id(0)
        pn = tl.program_id(1)
        m = (pm * BM + tl.arange(0, BM)).to(tl.int64)
        n = pn * BN + tl.arange(0, BN)
        OPT = DOut.dtype.element_ty
        GT = GWx.dtype.element_ty
        nmask = n < H
        mask = (m[:, None] < B) & nmask[None, :]
        fm = mask.to(tl.float32)
        sidx = m[:, None] * H + n[None, :]
        # Finish step t+1 (its recurrent adjoint Adj = DOut_{t+1} @ [Ug; A]).
        if FINISH:
            if BK:
                adj = _bwd_product(DIn, 0, Wt, m, n, B, H, BM, BN, BK, IP)
            else:
                adj = tl.load(Adj + sidx, mask=mask, other=0.0)
            y1 = tl.load(U + (m[:, None] * T + t + 1) * (2 * H) + n[None, :], mask=mask,
                         other=0.0).to(tl.float32)
            gpre = (tl.load(GYP + sidx, mask=mask, other=0.0) + adj) * (1.0 - y1 * y1)
            gb = tl.load(GBP + sidx, mask=mask, other=0.0) + gpre
            tl.store(GWx + (m[:, None] * T + t + 1) * H + n[None, :], gpre.to(GT), mask=mask)
        else:
            gb = tl.load(GB + sidx, mask=mask, other=0.0)
        ge = tl.load(GE + sidx, mask=mask, other=0.0)
        gc = tl.load(GC + sidx, mask=mask, other=0.0)
        (beta, kappa, recover, ks, ky, kb, kn, kbias, rs, ry, rb, rn, rbias,
         decay, kc, rc, alpha, lam, sig_lam, suppress, sig_lk) = _load_params(Params, n, H)
        (y, b_prev, c_prev, e_prev, gate, p, ay, c_t, gy0, gbo, gnov0, gp0, gay0,
         gwrite, ge_out, gco) = _bwd_load(
            U, ETape, CTape, GTape, Plas, Expr, B0, C0, GU, GNov, GP, GAy, GWr, GEo,
            GCo, m, n, t, B, T, H, HAS_GU, HAS_GNOV, HAS_GP, HAS_GAY, HAS_GWR,
            HAS_GEO, HAS_GCO, BM, BN)
        (dgate_pre, d_expr, gyp, gbp, ge, gc,
         p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15,
         q0, q1, q2) = _bwd_local(
            y, b_prev, c_prev, e_prev, gate, p, ay, c_t,
            gy0, gbo + gb, ge, gc + gco, gnov0, gp0, gay0, gwrite, ge_out,
            beta, kappa, recover, ks, ky, kb, kn, kbias, rs, ry, rb, rn, rbias,
            decay, kc, rc, alpha, lam, sig_lam, suppress, sig_lk)
        gidx = (m[:, None] * T + t) * gua_st + n[None, :]
        didx = m[:, None] * (2 * H) + n[None, :]
        tl.store(DOut + didx, dgate_pre.to(OPT), mask=mask)
        tl.store(DOut + didx + H, d_expr.to(OPT), mask=mask)
        tl.store(GWgx + gidx, dgate_pre.to(GT), mask=mask)
        tl.store(Day + gidx, d_expr.to(GT), mask=mask)
        tl.store(GYP + sidx, gyp, mask=mask)
        tl.store(GBP + sidx, gbp, mask=mask)
        tl.store(GE + sidx, ge, mask=mask)
        tl.store(GC + sidx, gc, mask=mask)
        base = PPart + pm * 16 * H + n
        tl.store(base + 0 * H, tl.load(base + 0 * H, mask=nmask, other=0.0) + tl.sum(p0 * fm, 0), mask=nmask)
        tl.store(base + 1 * H, tl.load(base + 1 * H, mask=nmask, other=0.0) + tl.sum(p1 * fm, 0), mask=nmask)
        tl.store(base + 2 * H, tl.load(base + 2 * H, mask=nmask, other=0.0) + tl.sum(p2 * fm, 0), mask=nmask)
        tl.store(base + 3 * H, tl.load(base + 3 * H, mask=nmask, other=0.0) + tl.sum(p3 * fm, 0), mask=nmask)
        tl.store(base + 4 * H, tl.load(base + 4 * H, mask=nmask, other=0.0) + tl.sum(p4 * fm, 0), mask=nmask)
        tl.store(base + 5 * H, tl.load(base + 5 * H, mask=nmask, other=0.0) + tl.sum(p5 * fm, 0), mask=nmask)
        tl.store(base + 6 * H, tl.load(base + 6 * H, mask=nmask, other=0.0) + tl.sum(p6 * fm, 0), mask=nmask)
        tl.store(base + 7 * H, tl.load(base + 7 * H, mask=nmask, other=0.0) + tl.sum(p7 * fm, 0), mask=nmask)
        tl.store(base + 8 * H, tl.load(base + 8 * H, mask=nmask, other=0.0) + tl.sum(p8 * fm, 0), mask=nmask)
        tl.store(base + 9 * H, tl.load(base + 9 * H, mask=nmask, other=0.0) + tl.sum(p9 * fm, 0), mask=nmask)
        tl.store(base + 10 * H, tl.load(base + 10 * H, mask=nmask, other=0.0) + tl.sum(p10 * fm, 0), mask=nmask)
        tl.store(base + 11 * H, tl.load(base + 11 * H, mask=nmask, other=0.0) + tl.sum(p11 * fm, 0), mask=nmask)
        tl.store(base + 12 * H, tl.load(base + 12 * H, mask=nmask, other=0.0) + tl.sum(p12 * fm, 0), mask=nmask)
        tl.store(base + 13 * H, tl.load(base + 13 * H, mask=nmask, other=0.0) + tl.sum(p13 * fm, 0), mask=nmask)
        tl.store(base + 14 * H, tl.load(base + 14 * H, mask=nmask, other=0.0) + tl.sum(p14 * fm, 0), mask=nmask)
        tl.store(base + 15 * H, tl.load(base + 15 * H, mask=nmask, other=0.0) + tl.sum(p15 * fm, 0), mask=nmask)
        sp = SPart + (pm * N_UNITS + pn) * 3
        tl.store(sp + 0, tl.load(sp + 0) + tl.sum(tl.sum(q0 * fm, 1), 0))
        tl.store(sp + 1, tl.load(sp + 1) + tl.sum(tl.sum(q1 * fm, 1), 0))
        tl.store(sp + 2, tl.load(sp + 2) + tl.sum(tl.sum(q2 * fm, 1), 0))

    # Table-addressed twins of the step kernels for the captured step loops:
    # each per-call tensor's address is read from a device table (16-byte
    # aligned, checked on the host), so one captured graph serves every call
    # of its shape -- the call rewrites the table and replays.
    @triton.jit
    def _tab(Tab, i, DT: tl.constexpr, ALIGNED: tl.constexpr = True):
        pointer = tl.load(Tab + i).to(tl.pointer_type(DT))
        if ALIGNED:
            return tl.multiple_of(pointer, 16)
        return pointer

    @triton.jit(do_not_specialize=["t"])
    def _step_fwd_tab(
        Tab, Step, G, Params, Bst, Est, Cst, YNext, B, T, H, t, wx_st, wgx_st,
        XT: tl.constexpr, TT: tl.constexpr, EXTRA: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr,
        YCurrent=None, W=None, BK: tl.constexpr = 0, IP: tl.constexpr = "ieee",
    ):
        _step_fwd(
            G, _tab(Tab, 0, XT), _tab(Tab, 1, XT), Params, Bst, Est, Cst, YNext,
            _tab(Tab, 2, TT), _tab(Tab, 3, TT), _tab(Tab, 4, TT), _tab(Tab, 5, TT),
            _tab(Tab, 6, TT), _tab(Tab, 7, TT), _tab(Tab, 8, TT), _tab(Tab, 9, TT),
            _tab(Tab, 10, tl.float32), _tab(Tab, 11, tl.float32), _tab(Tab, 12, tl.float32),
            _tab(Tab, 13, tl.float32), _tab(Tab, 14, tl.float32), _tab(Tab, 15, tl.float32),
            B, T, H, t + tl.load(Step), wx_st, wgx_st, EXTRA, BM, BN, YCurrent, W, BK, IP)

    @triton.jit(do_not_specialize=["i"])
    def _step_bwd_tab(
        Tab, Step, Params, GB, GE, GC, GYP, GBP, Adj, DOut, PPart, SPart,
        B, T, H, i, N_UNITS, gua_st,
        TT: tl.constexpr, GT: tl.constexpr,
        D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
        D4: tl.constexpr, D5: tl.constexpr, D6: tl.constexpr,
        HAS_GU: tl.constexpr, HAS_GNOV: tl.constexpr, HAS_GP: tl.constexpr,
        HAS_GAY: tl.constexpr, HAS_GWR: tl.constexpr, HAS_GEO: tl.constexpr,
        HAS_GCO: tl.constexpr, FINISH: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr,
        DIn=None, Wt=None, BK: tl.constexpr = 0, IP: tl.constexpr = "ieee",
    ):
        _step_bwd(
            _tab(Tab, 0, TT), _tab(Tab, 1, TT), _tab(Tab, 2, TT), _tab(Tab, 3, TT),
            _tab(Tab, 4, TT), _tab(Tab, 5, TT), _tab(Tab, 6, tl.float32),
            _tab(Tab, 7, tl.float32),
            _tab(Tab, 8, D0), _tab(Tab, 9, D1), _tab(Tab, 10, D2), _tab(Tab, 11, D3),
            _tab(Tab, 12, D4), _tab(Tab, 13, D5), _tab(Tab, 14, D6),
            Params, GB, GE, GC, GYP, GBP, Adj, DOut,
            _tab(Tab, 15, GT), _tab(Tab, 16, GT), _tab(Tab, 17, GT, ALIGNED=False), PPart, SPart,
            B, T, H, T - 1 - (i + tl.load(Step)), N_UNITS, gua_st,
            HAS_GU, HAS_GNOV, HAS_GP, HAS_GAY, HAS_GWR, HAS_GEO,
            HAS_GCO, FINISH, BM, BN, DIn, Wt, BK, IP)


def _mm32(a: Tensor, b: Tensor) -> Tensor:
    """FP32 result of a @ b with operands in their dtype (16-bit: tensor cores,
    FP32 accumulate -- the persistent kernels' contract; FP32: matmul policy)."""
    if a.dtype == torch.float32:
        return a @ b
    try:
        return torch.mm(a, b, out_dtype=torch.float32)
    except TypeError:  # older torch: the repository's 16-bit GEMM
        from .bmm16 import bmm16

        return bmm16(a.unsqueeze(0), b.unsqueeze(0), op_dtype=a.dtype)[0]


_STEP_BM, _STEP_BN = 32, 64
# (rows, units, warps) per program of the stepwise forward / reverse kernels.
_STEP_FWD = (_STEP_BM, _STEP_BN, 8)  # 4 warps: 30 spills; 8: none (sm_89)
_STEP_BWD = (_STEP_BM, _STEP_BN, 8)  # 4 warps: 418 spills (2.5x slower, launch OOM); 8: 12
_STEP_FUSED_TILE = (16, 32, 4)


def _fused_stepwise_enabled() -> bool:
    return os.environ.get("DABSN_STEPWISE_FUSED", "0") == "1"


def _tuned_stepwise_route(shape_like: Tensor) -> str | None:
    if os.environ.get("DABSN_CORE_STEPWISE") == "1":
        return None
    if _FORCED_ROUTE is not None:
        return _FORCED_ROUTE
    if not shape_like.is_cuda or torch.compiler.is_compiling():
        return None
    from . import autotune

    try:
        return autotune.cached(_core_route_key(shape_like), shape_like.device)
    except Exception:
        return None


def _native_stepwise_selected(shape_like: Tensor, *, tuned: bool = True) -> bool:
    mode = os.environ.get("DABSN_STEPWISE_CPP", "auto")
    if mode != "auto":
        return mode == "1"
    return tuned and _tuned_stepwise_route(shape_like) == "stepwise_cpp"


def _stepwise_tile(shape_like: Tensor, default, *, tuned: bool = True, route=None):
    if _fused_stepwise_enabled():
        return _STEP_FUSED_TILE
    if route is None and tuned:
        route = _tuned_stepwise_route(shape_like)
    return _STEPWISE_TUNED_TILES.get(route, _PRODUCT_TILES.get(route, default))


def _stepwise_selected(shape_like: Tensor) -> bool:
    """The stepwise layout is taken when forced (tests), measured fastest, or
    at unmeasured large-batch shapes (e.g. under torch.distributed)."""
    if _FORCED_ROUTE is not None:
        return _FORCED_ROUTE in _STEPWISE_ROUTES or (
            _FORCED_ROUTE == "weight_stationary" and not _persistent_grid_allowed(shape_like)
        )
    if os.environ.get("DABSN_CORE_STEPWISE") == "1":
        return True
    if not shape_like.is_cuda or torch.compiler.is_compiling():
        return False
    if not _persistent_grid_allowed(shape_like):
        return True
    from . import autotune

    try:
        hit = autotune.cached(_core_route_key(shape_like), shape_like.device)
    except Exception:
        hit = None
    if hit is not None:
        return hit in _STEPWISE_ROUTES
    B, H = int(shape_like.shape[0]), int(shape_like.shape[-1])
    # Very wide operands are streamed repeatedly by the cooperative grid.
    # Measured 8K/16K BF16 scans favored one GEMM per step even at eight lanes.
    if H >= 8192 and B >= 8:
        return True
    return B >= 64 and B * H >= 32768


def _mm32_into(a: Tensor, b: Tensor, out: Tensor) -> None:
    """``out = a @ b`` (FP32 result) without allocating (graph capture)."""
    if a.dtype == torch.float32:
        torch.mm(a, b, out=out)
        return
    try:
        torch.mm(a, b, out_dtype=torch.float32, out=out)
    except (TypeError, RuntimeError):
        out.copy_(_mm32(a, b))


_TL_DTYPES = {}
if _HAS_TRITON:
    _TL_DTYPES = {torch.float32: tl.float32, torch.bfloat16: tl.bfloat16,
                  torch.float16: tl.float16}
_STEP_GRAPHS: dict = {}
_STEP_GRAPH_LIMIT = 8
_STEP_GRAPH_CHUNK = 256  # Even so forward ping-pong buffers keep their phase.
# Per device: the recurrent-operand copies the captured GEMMs read (shared by
# every captured shape of that width and dtype) and an event ordering all
# calls that touch the captured loops' static buffers, whatever their stream.
_STEP_SHARED: dict = {}
_STEP_EVENTS: dict = {}


def _step_graph_usable(*tensors: Tensor) -> bool:
    """Capture the stepwise loop for this call's shape: CUDA, not inside a
    user capture or compilation, every table address 16-byte aligned.
    ``DABSN_STEPWISE_GRAPH=0`` launches every step instead."""
    first = tensors[0]
    if not first.is_cuda or os.environ.get("DABSN_STEPWISE_GRAPH", "1") != "1":
        return False
    if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
        return False
    return all(t.data_ptr() % 16 == 0 for t in tensors)


def _point_table(tab: Tensor, tensors) -> None:
    """Write the tensors' addresses into the device table, stream-ordered and
    without blocking the host (pinned staging, recycled only once copied);
    a plain copy where pinned memory is unavailable."""
    host = torch.tensor([t.data_ptr() for t in tensors], dtype=torch.int64)
    try:
        host = host.pin_memory()
    except RuntimeError:
        tab.copy_(host)
        return
    tab.copy_(host, non_blocking=True)


def _shared_operand(dev: torch.device, shape, dtype) -> Tensor:
    """The per-device copy of the recurrent operand captured GEMMs read."""
    key = (dev.index, tuple(shape), dtype)
    buf = _STEP_SHARED.get(key)
    if buf is None:
        buf = _STEP_SHARED[key] = torch.empty(shape, device=dev, dtype=dtype)
    return buf


def _serialize_begin(dev: torch.device) -> None:
    event = _STEP_EVENTS.get(dev.index)
    if event is not None:
        torch.cuda.current_stream(dev).wait_event(event)


def _serialize_end(dev: torch.device) -> None:
    event = _STEP_EVENTS.get(dev.index)
    if event is None:
        event = _STEP_EVENTS[dev.index] = torch.cuda.Event()
    event.record(torch.cuda.current_stream(dev))


def _remember_graph(key, entry) -> None:
    if len(_STEP_GRAPHS) >= _STEP_GRAPH_LIMIT:
        # A replay of the evicted graph may still be running: drain first.
        torch.cuda.synchronize()
        _STEP_GRAPHS.pop(next(iter(_STEP_GRAPHS)))
    _STEP_GRAPHS[key] = entry


def _capture(run):
    """Capture ``run`` as a CUDA graph, or None where capture fails (the
    caller then launches every step, as without capture)."""
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            run()
    except Exception:
        torch.cuda.synchronize()
        return None
    return graph


def _replay_step_chunks(entry, begin, steps, run):
    """Record at most one full chunk and one tail for a sequence shape."""
    graphs = entry["graphs"]
    for start in range(begin, steps, _STEP_GRAPH_CHUNK):
        count = min(_STEP_GRAPH_CHUNK, steps - start)
        entry["step"].fill_(start)
        if count not in graphs:
            run(count)
            graphs[count] = _capture(lambda: run(count))
        elif graphs[count] is not None:
            graphs[count].replay()
        else:
            run(count)


def _stepwise_forward_graphed(Wx, Wgx, wx_st, wgx_st, recurrent, packed, b0, e0, c0, U, tapes, extras,
                              online_extras, native, gemv=None, route=None):
    B, T, H = Wx.shape
    dev = Wx.device
    rdt = recurrent.dtype
    from .cuda_ext import load_cuda_ext

    fused = _fused_stepwise_enabled()
    ext = load_cuda_ext(dev) if not fused and native else None
    use_cpp = ext is not None and hasattr(ext, "launch_core_stepwise_fwd_tab_cuda")
    product = _native_product_code(gemv, route)
    allow_tf32 = torch.get_float32_matmul_precision() != "highest"
    tile = _stepwise_tile(Wx, _STEP_FWD, tuned=not online_extras and not use_cpp,
                          route=route if online_extras else None)
    rows = _ALL_NATIVE_ROWS.get(route, _STEP_BM) if use_cpp else _STEP_BM
    key = ("fwd", dev.index, B, T, H, wx_st, wgx_st, Wx.dtype, U.dtype, rdt, bool(online_extras),
           rows,
           ("cpp", product) if use_cpp else ("fused" if fused else getattr(gemv, "product_name", "gemv")
                                   if gemv else "gemm", tile),
           allow_tf32 if rdt == torch.float32 else True)
    entry = _STEP_GRAPHS.get(key)
    fresh = entry is None
    if fresh:
        f32 = dict(device=dev, dtype=torch.float32)
        entry = {
            "rec": _shared_operand(dev, recurrent.shape, rdt),
            "params": torch.empty_like(packed),
            "st": [torch.empty((B, H), **f32) for _ in range(3)],
            "ybuf": [torch.empty((B, H), device=dev, dtype=rdt) for _ in range(2)],
            "g": None if fused else torch.empty((B, 2 * H), **f32),
            "tab": torch.empty(16, device=dev, dtype=torch.int64),
            "step": torch.empty((), device=dev, dtype=torch.int32),
            "graphs": {},
        }
    rec, st, ybuf, g, tab = entry["rec"], entry["st"], entry["ybuf"], entry["g"], entry["tab"]
    _serialize_begin(dev)
    if hasattr(gemv, "product_name"):
        _mma_operand(recurrent, rec)
    else:
        rec.copy_(recurrent)
    if not use_cpp and not fused:
        rt = rec.t()
    entry["params"].copy_(packed)
    for buf, value in zip(st, (b0, e0, c0)):
        buf.copy_(value)
    ybuf[0].copy_(torch.tanh(Wx[:, 0].float() + st[0]))
    _point_table(tab, (Wx, Wgx, U, *tapes, *extras))
    if use_cpp:
        def loop(count):
            if not ext.launch_core_stepwise_fwd_tab_cuda(
                tab, entry["step"], g, entry["params"], st, ybuf, rec,
                int(B), int(T), int(H), int(count), int(wx_st), int(wgx_st),
                Wx.dtype, U.dtype, bool(online_extras), bool(allow_tf32), product, rows,
            ):
                raise RuntimeError("C++ stepwise forward chunk launch failed")
    else:
        bm, bn, warps = tile
        grid = (triton.cdiv(B, bm), triton.cdiv(H, bn))
        meta = dict(XT=_TL_DTYPES[Wx.dtype], TT=_TL_DTYPES[U.dtype], EXTRA=bool(online_extras),
                    BM=bm, BN=bn, num_warps=warps)

        def loop(count):
            for t in range(count):
                if gemv is not None:
                    gemv(ybuf[t % 2], rec, g)
                elif not fused:
                    _mm32_into(ybuf[t % 2], rt, g)
                _step_fwd_tab[grid](tab, entry["step"], g, entry["params"], *st, ybuf[(t + 1) % 2],
                                    B, T, H, t, wx_st, wgx_st,
                                    YCurrent=ybuf[t % 2] if fused else None, W=rec if fused else None,
                                    BK=32 if fused else 0, IP=_input_precision(rdt), **meta)

    with torch.cuda.device(dev):
        _replay_step_chunks(entry, 0, T, loop)
        final = [value.clone() for value in st]
        _serialize_end(dev)
        if fresh:
            _remember_graph(key, entry)
    return final


def _stepwise_forward(Wx, Wgx, wx_st, wgx_st, recurrent, packed, b0, e0, c0, U, tapes, extras,
                      online_extras, route=None):
    if Wgx.data_ptr() % 16 != 0:
        Wgx = Wgx.contiguous()
        wgx_st = int(Wgx.shape[-1])
    if Wx.data_ptr() % 16 != 0:
        Wx = Wx.contiguous()
        wx_st = int(Wx.shape[-1])
    native = route == "stepwise_cpp" or _native_stepwise_selected(Wx, tuned=not online_extras)
    chosen = route if route is not None or online_extras else _tuned_stepwise_route(Wx)
    gemv = None if native else _selected_product(
        chosen, Wx.shape[0], Wx.shape[-1], recurrent.dtype, Wx.device)
    if _step_graph_usable(Wx, Wgx, U, *tapes, *extras):
        return _stepwise_forward_graphed(Wx, Wgx, wx_st, wgx_st, recurrent, packed, b0, e0, c0, U, tapes,
                                         extras, online_extras,
                                         native or chosen in _ALL_NATIVE_ROWS or chosen in ("stepwise_cpp_products", "stepwise_cpp_gemv",
                                                              "stepwise_cpp_pipeline"), gemv, chosen)
    B, T, H = Wx.shape
    fused = _fused_stepwise_enabled()
    if not fused and Wx.is_cuda and native:
        from .cuda_ext import load_cuda_ext

        ext = load_cuda_ext(Wx.device)
        if ext is not None and hasattr(ext, "launch_core_stepwise_fwd_cuda"):
            finals = [torch.empty((B, H), device=Wx.device, dtype=torch.float32) for _ in range(3)]
            allow_tf32 = torch.get_float32_matmul_precision() != "highest"
            if ext.launch_core_stepwise_fwd_cuda(
                Wx, Wgx, int(wx_st), int(wgx_st), recurrent, packed, b0, e0, c0,
                U, list(tapes), finals, list(extras), bool(online_extras), bool(allow_tf32),
            ):
                return finals
    st = [b0.clone(), e0.clone(), c0.clone()]
    # Keep the recurrent weight in the same layout as the native GEMM. A
    # materialized FP32 transpose can round a preactivation to a gate boundary.
    rt = None if fused else recurrent.t()
    if hasattr(gemv, "product_name"):
        recurrent = _mma_operand(recurrent)
    ybuf = [torch.empty((B, H), device=Wx.device, dtype=recurrent.dtype) for _ in range(2)]
    ybuf[0].copy_(torch.tanh(Wx[:, 0].float() + st[0]))
    bm, bn, warps = _stepwise_tile(Wx, _STEP_FWD, tuned=not online_extras,
                                   route=route if online_extras else None)
    precision = _input_precision(recurrent.dtype)
    grid = (triton.cdiv(B, bm), triton.cdiv(H, bn))
    with torch.cuda.device(Wx.device):
        for t in range(T):
            if gemv is not None:
                g = torch.empty((B, 2 * H), dtype=torch.float32, device=Wx.device)
                gemv(ybuf[t % 2], recurrent, g)
            else:
                g = None if fused else _mm32(ybuf[t % 2], rt)
            _step_fwd[grid](g, Wx, Wgx, packed, *st, ybuf[(t + 1) % 2], U, *tapes, *extras,
                            B, T, H, t, wx_st, wgx_st, EXTRA=bool(online_extras), BM=bm, BN=bn,
                            YCurrent=ybuf[t % 2] if fused else None, W=recurrent if fused else None,
                            BK=32 if fused else 0, IP=precision, num_warps=warps)
    return st


def _dtype_code(dt: torch.dtype) -> int:
    if dt == torch.float32:
        return 0
    if dt == torch.bfloat16:
        return 1
    if dt == torch.float16:
        return 2
    return -1


def _stepwise_backward_graphed(U, e_tape, c_tape, s_tape, plasticity, expression, initial_b,
                               initial_c, gptrs, flags, recurrent, packed, gb, ge, gc, gWx,
                               gWgx, day, gua_st):
    B, T, H = plasticity.shape
    dev = U.device
    fused = _fused_stepwise_enabled()
    gdt = tuple(value.dtype for value in gptrs)
    rdt = recurrent.dtype
    from .cuda_ext import load_cuda_ext

    route = _tuned_stepwise_route(plasticity)
    native = _native_stepwise_selected(plasticity) or route in _ALL_NATIVE_ROWS or route in (
        "stepwise_cpp_products", "stepwise_cpp_gemv", "stepwise_cpp_pipeline")
    ext = load_cuda_ext(dev) if not fused and native else None
    gemv = _selected_product(route, B, H, rdt, dev, reverse=True)
    product = _native_product_code(gemv, route)
    grad_codes = [(_dtype_code(dt) if fl else -1) for dt, fl in zip(gdt, flags)]
    use_cpp = (
        ext is not None
        and hasattr(ext, "launch_core_stepwise_bwd_tab_cuda")
        and all((not fl) or code >= 0 for fl, code in zip(flags, grad_codes))
    )
    tile = _stepwise_tile(plasticity, _STEP_BWD, tuned=not use_cpp)
    bm, bn, warps = tile
    if use_cpp:
        bm = _ALL_NATIVE_ROWS.get(route, _STEP_BM)
    nb, nu = triton.cdiv(B, bm), triton.cdiv(H, bn)
    allow_tf32 = torch.get_float32_matmul_precision() != "highest"
    key = ("bwd", dev.index, B, T, H, gua_st, U.dtype, gWx.dtype, rdt, gdt, tuple(flags),
           bm,
           ("cpp", product) if use_cpp else ("fused" if fused else getattr(gemv, "product_name", "gemv")
                                   if gemv else "gemm", tile),
           allow_tf32 if rdt == torch.float32 else True)
    entry = _STEP_GRAPHS.get(key)
    fresh = entry is None
    if fresh:
        f32 = dict(device=dev, dtype=torch.float32)
        rec_shape = recurrent.t().shape if fused else (
            recurrent.shape if (use_cpp and not product) or rdt == torch.float32 else recurrent.t().shape
        )
        entry = {
            "rec": _shared_operand(dev, rec_shape, rdt),
            "params": torch.empty_like(packed),
            "g3": [torch.empty((B, H), **f32) for _ in range(3)],
            "gyp": torch.empty((B, H), **f32),
            "gbp": torch.empty((B, H), **f32),
            "adj": torch.empty((B, H), **f32),
            "dout": torch.empty((B, 2 * H), device=dev, dtype=recurrent.dtype),
            "dout_next": torch.empty((B, 2 * H), device=dev, dtype=recurrent.dtype) if fused else None,
            "ppart": torch.empty((nb, 16, H), **f32),
            "spart": torch.empty((nb * nu, 3), **f32),
            "tab": torch.empty(18, device=dev, dtype=torch.int64),
            "step": torch.empty((), device=dev, dtype=torch.int32),
            "graphs": {},
        }
    rec, g3, tab = entry["rec"], entry["g3"], entry["tab"]
    gyp, gbp, adj, dout = entry["gyp"], entry["gbp"], entry["adj"], entry["dout"]
    ppart, spart = entry["ppart"], entry["spart"]
    _serialize_begin(dev)
    if hasattr(gemv, "product_name"):
        _mma_operand(recurrent.t(), rec)
    elif fused:
        rec.copy_(recurrent.t())
    elif use_cpp and not product:
        rec.copy_(recurrent)
    else:
        rec.copy_(recurrent if rdt == torch.float32 else recurrent.t())
        rec_mm = rec if rdt == torch.float32 else rec.t()
    entry["params"].copy_(packed)
    for buf, value in zip(g3, (gb, ge, gc)):
        buf.copy_(value)
    for buf in (gyp, gbp, adj, ppart, spart):
        buf.zero_()
    _point_table(tab, (U, e_tape, c_tape, s_tape, plasticity, expression, initial_b, initial_c,
                       *gptrs, gWx, gWgx, day))
    if use_cpp:
        def step0():
            if not ext.launch_core_stepwise_bwd_tab_cuda(
                tab, entry["step"], entry["params"], g3, gyp, gbp, adj, dout, ppart, spart, rec,
                int(B), int(T), int(H), 1, int(nu), int(gua_st),
                U.dtype, gWx.dtype, grad_codes, False, bool(allow_tf32), product, bm,
            ):
                raise RuntimeError("C++ stepwise backward initial step failed")

        def loop(count):
            if not ext.launch_core_stepwise_bwd_tab_cuda(
                tab, entry["step"], entry["params"], g3, gyp, gbp, adj, dout, ppart, spart, rec,
                int(B), int(T), int(H), int(count), int(nu), int(gua_st),
                U.dtype, gWx.dtype, grad_codes, True, bool(allow_tf32), product, bm,
            ):
                raise RuntimeError("C++ stepwise backward chunk launch failed")
    else:
        meta = dict(TT=_TL_DTYPES[U.dtype], GT=_TL_DTYPES[gWx.dtype],
                    **{f"D{i}": _TL_DTYPES[d] for i, d in enumerate(gdt)},
                    HAS_GU=flags[0], HAS_GNOV=flags[1], HAS_GP=flags[2], HAS_GAY=flags[3],
                    HAS_GWR=flags[4], HAS_GEO=flags[5], HAS_GCO=flags[6],
                    BM=bm, BN=bn, num_warps=warps)

        buffers = (dout, entry["dout_next"])
        precision = _input_precision(rdt)

        def step(i, finish):
            inbound = buffers[i % 2] if fused and finish else None
            outbound = buffers[(i + 1) % 2] if fused and finish else dout
            _step_bwd_tab[(nb, nu)](
                tab, entry["step"], entry["params"], *g3, gyp, gbp, adj, outbound, ppart, spart,
                B, T, H, i, nu, gua_st, FINISH=finish, DIn=inbound, Wt=rec if fused else None,
                BK=32 if fused else 0, IP=precision, **meta,
            )
            if gemv is not None:
                gemv(dout, rec, adj)
            elif not fused:
                _mm32_into(dout, rec_mm, adj)

        def step0():
            step(0, False)

        def loop(count):
            for i in range(count):
                step(i, True)

    with torch.cuda.device(dev):
        # The first reverse step has no previous output gradient to finish.
        entry["step"].zero_()
        step0()
        _replay_step_chunks(entry, 1, T, loop)
        if fused:
            _mm32_into(buffers[(T - 1) % 2], rec.t(), adj)
        _finish_reverse_into(U, gyp, adj, gbp, gb, gWx)
        ge.copy_(g3[1])
        gc.copy_(g3[2])
        result = ppart.sum(0), spart.sum(0)
        _serialize_end(dev)
        if fresh:
            _remember_graph(key, entry)
    return result


def _stepwise_backward(U, e_tape, c_tape, s_tape, plasticity, expression, initial_b, initial_c,
                       gptrs, flags, recurrent, packed, gb, ge, gc, gWx, gWgx, day, gua_st):
    if _step_graph_usable(U, e_tape, c_tape, s_tape, plasticity, expression, initial_b,
                          initial_c, *gptrs, gWx, gWgx):
        return _stepwise_backward_graphed(U, e_tape, c_tape, s_tape, plasticity, expression,
                                          initial_b, initial_c, gptrs, flags, recurrent, packed,
                                          gb, ge, gc, gWx, gWgx, day, gua_st)
    B, T, H = plasticity.shape
    dev = U.device
    fused = _fused_stepwise_enabled()
    if not fused and U.is_cuda and _native_stepwise_selected(plasticity):
        from .cuda_ext import load_cuda_ext

        ext = load_cuda_ext(dev)
        if ext is not None and hasattr(ext, "launch_core_stepwise_bwd_cuda"):
            pacc_out = torch.empty((16, H), device=dev, dtype=torch.float32)
            ssum_out = torch.empty((3,), device=dev, dtype=torch.float32)
            allow_tf32 = torch.get_float32_matmul_precision() != "highest"
            if ext.launch_core_stepwise_bwd_cuda(
                U, e_tape, c_tape, s_tape, plasticity, expression, initial_b, initial_c,
                list(gptrs), [bool(f) for f in flags], recurrent, packed,
                gb, ge, gc, gWx, gWgx, day, pacc_out, ssum_out,
                int(gua_st), bool(allow_tf32),
            ):
                return pacc_out, ssum_out
    bm, bn, warps = _stepwise_tile(plasticity, _STEP_BWD)
    nb, nu = triton.cdiv(B, bm), triton.cdiv(H, bn)
    gyp = torch.zeros((B, H), device=dev, dtype=torch.float32)
    gbp = torch.zeros_like(gyp)
    adj = None
    dout = torch.empty((B, 2 * H), device=dev, dtype=recurrent.dtype)
    buffers = (dout, torch.empty_like(dout) if fused else dout)
    gemv = _selected_product(_tuned_stepwise_route(plasticity), B, H, recurrent.dtype,
                             dev, reverse=True)
    if hasattr(gemv, "product_name"):
        wt = _mma_operand(recurrent.t())
    else:
        wt = recurrent.t().contiguous() if fused or recurrent.dtype != torch.float32 else None
    if gemv is not None:
        adj = torch.empty_like(gyp)
    rec_mm = recurrent if wt is None else wt.t()
    precision = _input_precision(recurrent.dtype)
    ppart = torch.zeros((nb, 16, H), device=dev, dtype=torch.float32)
    spart = torch.zeros((nb * nu, 3), device=dev, dtype=torch.float32)
    with torch.cuda.device(dev):
        for i in range(T):
            t = T - 1 - i
            _step_bwd[(nb, nu)](U, e_tape, c_tape, s_tape, plasticity, expression, initial_b,
                                initial_c, *gptrs, packed, gb, ge, gc, gyp, gbp, adj, buffers[i % 2],
                                gWx, gWgx, day, ppart, spart, B, T, H, t, nu, gua_st, *flags,
                                FINISH=i > 0, BM=bm, BN=bn,
                                DIn=buffers[(i - 1) % 2] if fused and i > 0 else None,
                                Wt=wt if fused else None, BK=32 if fused else 0, IP=precision,
                                num_warps=warps)
            if gemv is not None:
                gemv(dout, wt, adj)
            elif not fused:
                adj = _mm32(dout, rec_mm)
        if fused:
            adj = _mm32(buffers[(T - 1) % 2], rec_mm)
    _finish_reverse_into(U, gyp, adj, gbp, gb, gWx)
    return ppart.sum(0), spart.sum(0)


def pack_core_params(params) -> Tensor:
    """[19, H] FP32 in the batched-runtime parameter order (scalars broadcast).

    Reused across chunks within an ``online_operand_scope`` while every
    parameter's identity and version counter remain unchanged."""
    import weakref

    def build() -> Tensor:
        H = max(int(value.numel()) for value in params)
        return torch.stack(
            [value.detach().float().reshape(-1).expand(H) if value.numel() == 1
             else value.detach().float().reshape(H) for value in params]
        ).contiguous()

    cache = _ONLINE_OPERANDS.get()
    if cache is None or torch.compiler.is_compiling():
        return build()
    first = params[0]
    if first.is_cuda and torch.cuda.is_current_stream_capturing():
        return build()
    try:
        versions = tuple(value._version for value in params)
    except RuntimeError:
        return build()
    stream = torch.cuda.current_stream(first.device).cuda_stream if first.is_cuda else None
    key = ("pack_params", tuple(id(value) for value in params), stream)
    hit = cache.get(key)
    if hit is not None and hit[1] == versions and all(ref() is v for ref, v in zip(hit[0], params)):
        return hit[2]
    value = build()
    cache[key] = (tuple(weakref.ref(v) for v in params), versions, value)
    return value


@on_tensor_device
def persistent_forward_tapes(
    Wx: Tensor,
    Wgx: Tensor,
    recurrent: Tensor,
    params,
    state: tuple[Tensor, Tensor, Tensor],
    *,
    tape_dtype: torch.dtype,
    online_extras: bool = False,
    route: str | None = None,
):
    """One-launch forward scan. Returns (U, nov, plas, expr, write, e, c, gate, b, e, c).

    ``route`` ("persistent" | "stepwise") overrides the layout choice for this
    call (the online forward measures its own route; see
    ``online_forward_route``).

    ``recurrent`` is ``cat(Ug, A)`` already in the GEMM operand dtype. The
    returned final state is FP32. With ``online_extras`` six more FP32 tapes
    follow: (budget_prev, saturation_prev, gate_pre, novelty_effective,
    write_cost, recovery), exactly the extra values ``CoreOnlineTape`` holds,
    with ``gate_pre = 6 * gate - 3`` as the online tape defines it.
    """
    B, T, H = Wx.shape
    dev = Wx.device
    Wx, wx_st = _uniform_3d(Wx)
    Wgx, wgx_st = _uniform_3d(Wgx)
    recurrent = recurrent.contiguous()
    packed = pack_core_params(params)
    b0, e0, c0 = (value.to(device=dev, dtype=torch.float32).contiguous() for value in state)
    U = torch.empty((B, T, 2 * H), device=dev, dtype=tape_dtype)
    tapes = [torch.empty((B, T, H), device=dev, dtype=tape_dtype) for _ in range(7)]
    ybuf = torch.empty((2, B, H), device=dev, dtype=recurrent.dtype)
    if online_extras:
        extras = [torch.empty((B, T, H), device=dev, dtype=torch.float32) for _ in range(6)]
    else:
        extras = [ybuf] * 6  # never touched: EXTRA is a constexpr
    use_ws = _ws_selected(Wx) if route is None else route == "weight_stationary"
    if use_ws and Wx.dtype == tape_dtype and Wgx.dtype == tape_dtype:
        from .cuda_ext import load_cuda_ext

        ext = load_cuda_ext(dev)
        if ext is not None:
            final = [torch.empty((B, H), device=dev, dtype=torch.float32) for _ in range(3)]
            if ext.launch_core_ws_fwd_cuda(
                Wx, Wgx, recurrent, packed, b0, e0, c0, ybuf, U, tapes, final, extras,
                bool(online_extras)
            ):
                if online_extras:
                    return (U, *tapes, *final, *extras)
                return (U, *tapes, *final)
    stepwise = _stepwise_selected(Wx) if route is None else (
        route in _STEPWISE_ROUTES or (use_ws and not _persistent_grid_allowed(Wx))
    )
    if stepwise:
        final = _stepwise_forward(Wx, Wgx, wx_st, wgx_st, recurrent, packed, b0, e0, c0, U, tapes, extras,
                                  online_extras, route)
        if online_extras:
            return (U, *tapes, *final, *extras)
        return (U, *tapes, *final)
    counter = torch.zeros(1, device=dev, dtype=torch.int32)
    cfg = _layout(B, H, dev, recurrent.dtype)
    meta = dict(BM=cfg["BM"], BN=cfg["BN"], BK=cfg["BK"], IP=_input_precision(recurrent.dtype),
                EXTRA=bool(online_extras), num_warps=cfg["W"], num_stages=cfg["S"])
    if cfg["mode"] == "single":
        final = [torch.empty((B, H), device=dev, dtype=torch.float32) for _ in range(3)]
        _core_fwd_single[(cfg["P"],)](
            Wx, Wgx, recurrent, packed, b0, e0, c0, ybuf, counter,
            U, *tapes, *final, *extras,
            B, T, H, cfg["P"], cfg["n_units"], wx_st, wgx_st, **meta,
        )
    else:
        final = [b0.clone(), e0.clone(), c0.clone()]
        _core_fwd_general[(cfg["P"],)](
            Wx, Wgx, recurrent, packed, *final, ybuf, counter,
            U, *tapes, *extras,
            B, T, H, cfg["P"], cfg["n_units"], cfg["n_batch"], wx_st, wgx_st, **meta,
        )
    if online_extras:
        return (U, *tapes, *final, *extras)
    return (U, *tapes, *final)


@on_tensor_device
def persistent_backward(
    *,
    reads,
    grads,
    initial,
    final_grads,
    recurrent: Tensor,
    params,
    out_dtype: torch.dtype,
):
    """One-launch BPTT reverse. Returns gWx, gWgx, day, param_acc[16,H], scalar[3], gb, ge, gc."""
    U, e_tape, c_tape, s_tape, plasticity, expression = (value.contiguous() for value in reads)
    B, T, H = plasticity.shape
    dev = U.device
    initial_b, initial_c = (value.to(device=dev, dtype=torch.float32).contiguous() for value in initial)
    dummy = torch.empty(1, device=dev, dtype=torch.float32)
    flags, gptrs = [], []
    for value in grads:
        flags.append(value is not None)
        gptrs.append(dummy if value is None else value.contiguous())
    packed = pack_core_params(params)
    gb, ge, gc = (value.to(device=dev, dtype=torch.float32).contiguous().clone() for value in final_grads)
    gWx = torch.empty((B, T, H), device=dev, dtype=out_dtype)
    gua = torch.empty((B, T, 2 * H), device=dev, dtype=out_dtype)
    gWgx = gua[:, :, :H]
    day = gua[:, :, H:]
    gua_st = 2 * H
    if _ws_selected(plasticity):
        from .cuda_ext import load_cuda_ext

        ext = load_cuda_ext(dev)
        if ext is not None:
            recurrent_t = recurrent.t().contiguous()
            dbuf = torch.empty((2, B, 2 * H), device=dev, dtype=recurrent.dtype)
            pacc = torch.zeros((16, H), device=dev, dtype=torch.float32)
            ssum = torch.zeros((3,), device=dev, dtype=torch.float32)
            grads_f32 = [
                dummy if not f else g.to(torch.float32).contiguous()
                for f, g in zip(flags, gptrs)
            ]
            if ext.launch_core_ws_bwd_cuda(
                U, e_tape, c_tape, s_tape, plasticity, expression,
                initial_b, initial_c, grads_f32, flags, recurrent_t, packed,
                gb, ge, gc, dbuf, gWx, gua, pacc, ssum
            ):
                return gWx, gWgx, day, pacc, ssum, gb, ge, gc
    if _stepwise_selected(plasticity):
        pacc, ssum = _stepwise_backward(U, e_tape, c_tape, s_tape, plasticity, expression,
                                        initial_b, initial_c, gptrs, flags,
                                        recurrent.contiguous(), packed, gb, ge, gc, gWx, gWgx,
                                        day, gua_st)
        return gWx, gWgx, day, pacc, ssum, gb, ge, gc
    recurrent_t = recurrent.t().contiguous()  # [H, 2H]: contiguous K for the reverse product
    dbuf = torch.empty((2, B, 2 * H), device=dev, dtype=recurrent.dtype)
    counter = torch.zeros(1, device=dev, dtype=torch.int32)
    cfg = _layout(B, H, dev, recurrent.dtype)
    meta = dict(BM=cfg["BM"], BN=cfg["BN"], BK=cfg["BK"], IP=_input_precision(recurrent.dtype),
                num_warps=cfg["W"], num_stages=cfg["S"])
    spart = torch.zeros((cfg["P"], 3), device=dev, dtype=torch.float32)
    if cfg["mode"] == "single":
        ppart = torch.empty((cfg["n_batch"], 16, H), device=dev, dtype=torch.float32)
        _core_bwd_single[(cfg["P"],)](
            U, e_tape, c_tape, s_tape, plasticity, expression, initial_b, initial_c,
            *gptrs, recurrent_t, packed, gb, ge, gc, dbuf, counter,
            gWx, gWgx, day, ppart, spart,
            B, T, H, cfg["P"], cfg["n_units"], gua_st, *flags, **meta,
        )
        pacc = ppart.sum(0)
    else:
        gyp = torch.empty((B, H), device=dev, dtype=torch.float32)
        gbp = torch.empty_like(gyp)
        pacc = torch.zeros((16, H), device=dev, dtype=torch.float32)
        _core_bwd_general[(cfg["P"],)](
            U, e_tape, c_tape, s_tape, plasticity, expression, initial_b, initial_c,
            *gptrs, recurrent_t, packed, gb, ge, gc, gyp, gbp, dbuf, counter,
            gWx, gWgx, day, pacc, spart,
            B, T, H, cfg["P"], cfg["n_units"], cfg["n_batch"], gua_st, *flags, **meta,
        )
    return gWx, gWgx, day, pacc, spart.sum(0), gb, ge, gc
