"""Chunked-GEMM admitted three-way read (FP32 operands, wide H, long banks).

Exactly the canonical admitted read (``admitted.py``) on a gathered bank:

    content    = scale * q.k + key_bias + admission
    short      = softmax_allow(content)               . writes
    permanent  = softmax_allow(content + cg * cq.ck)   . writes
    induction  = softmax_induct(content)              . next_writes
    output     = short_gain*short + pad_gain*permanent + induct_gain*induction

computed one block of query rows at a time with cuBLAS GEMMs for the score and
value products. Only the three per-row log-sum-exps are saved; backward
recomputes each block's scores and weights from them, so memory is O(T + N)
plus one block, never O(T * N). Masks come from bank positions exactly as in the
fused kernels (seq: allow ``pos <= t``, induction ``pos < t``; field: allow every
valid entry, induction ``pos < T - 1``); rows with no eligible entry read zero.

Why it exists: the fused flash kernels hold every output column of a query tile
in registers, so at large H they must use small query tiles and re-stream the
bank for each one. With FP32 operands (the online-credit and IEEE policy) that
traffic bounds them; SGEMM tiles the same work far better. Admission is
untouched -- this only reads the bank admission builds.
"""

from __future__ import annotations

import os
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

_INVALID = 1 << 30
_OPERANDS = (None, torch.float16, torch.bfloat16)


_BUDGET: dict = {}


def _default_score_budget() -> int:
    """Scores per block: 32M on GPUs with >= 16 GB (measured at H2048 B4
    T16384: 11.5% faster per training step than 8M, no further gain at 128M),
    scaled down with device memory to 8M at 4 GB. A block holds ~7 FP32
    score-sized buffers, so 32M is ~0.9 GB of transient memory."""
    if not torch.cuda.is_available():
        return 1 << 23
    device = torch.cuda.current_device()
    hit = _BUDGET.get(device)
    if hit is None:
        total = torch.cuda.get_device_properties(device).total_memory
        hit = _BUDGET[device] = max(1 << 23, min(1 << 25, total // 512))
    return hit


def _blocks(batch: int, rows: int, bank: int) -> tuple[int, int]:
    """(batch lanes, query rows) per block, about ``DABSN_READ_CHUNK_SCORES`` scores.

    Tall row blocks matter: every block re-reads the whole bank, so short ones
    turn the read back into bank streaming. Rows stay >= 256 when the budget
    allows (>= ``DABSN_READ_CHUNK_MIN_ROWS``, default 64, always); the batch is
    split instead."""
    raw = os.environ.get("DABSN_READ_CHUNK_SCORES")
    budget = int(raw) if raw else _default_score_budget()
    min_rows = int(os.environ.get("DABSN_READ_CHUNK_MIN_ROWS", "64"))
    bank = max(1, bank)
    step = min(rows, max(256, budget // max(1, batch * bank)))
    step = max(min(step, budget // bank), min(rows, min_rows))
    lanes = max(1, min(batch, budget // max(1, step * bank)))
    return lanes, step


def _block_ranges(batch: int, rows: int, bank: int, pos: Tensor | None = None,
                  seq: bool = False, grad_from_chunk: bool = False, trimmed: bool = False,
                  bank_plan=None):
    """Blocks (b0, b1, t0, t1, n_hi): lanes b0:b1, query rows t0:t1, and the bank
    columns 0:n_hi that any of those rows can see.

    Seq mode bounds the columns causally with the fused kernels' rule (suffix
    minimum of positions + searchsorted, exact for any bank order), resolved in
    ONE host sync per call. Skipping them changes nothing: an entry no row can
    see has zero weight. While a CUDA graph is capturing, every block takes the
    full width. ``trimmed``: the caller already cut the bank to the last entry
    any row can see, so a single block's bound is the whole width (no sync)."""
    if bank_plan is not None:
        lanes, step = bank_plan[:2]
        cursor = 2
        for b0 in range(0, batch, lanes):
            for t0 in range(0, rows, step):
                hi, lo = bank_plan[cursor:cursor + 2]
                cursor += 2
                if not 0 <= lo <= hi <= bank:
                    raise ValueError("invalid bank tile bounds")
                yield (b0, min(batch, b0 + lanes), t0, min(rows, t0 + step),
                       hi, lo if grad_from_chunk else 0)
        return
    lanes, step = _blocks(batch, rows, bank)
    starts = [(b0, t0) for b0 in range(0, batch, lanes) for t0 in range(0, rows, step)]
    bounds = None
    grad_lo = None
    capturing = pos is not None and pos.is_cuda and torch.cuda.is_current_stream_capturing()
    single = trimmed and len(starts) == 1 and not grad_from_chunk
    if seq and pos is not None and not capturing and bank > 0 and not single:
        suffix = pos.flip(1).cummin(1).values.flip(1).contiguous()
        ends = torch.arange(step - 1, rows + step - 1, step, device=pos.device).clamp_(max=rows - 1)
        per_lane = torch.searchsorted(suffix, ends.to(suffix.dtype).expand(batch, -1).contiguous(),
                                      right=True)
        lane_blocks = per_lane.split(lanes, dim=0)
        rows_out = [blk.max(dim=0).values for blk in lane_blocks]
        if grad_from_chunk:
            # First entry with relative position >= 0 (the current chunk's
            # rows), minus one: its predecessor's next value may be the
            # chunk's first row.
            first = torch.searchsorted(
                suffix, torch.full((batch, 1), -1, device=pos.device, dtype=suffix.dtype),
                right=True).squeeze(1)
            lo = [(blk.min() - 1).clamp_min(0).reshape(1) for blk in first.split(lanes, dim=0)]
            packed = torch.cat([torch.stack(rows_out).reshape(-1), torch.cat(lo)]).tolist()
            n_rb = len(rows_out[0])
            bounds = [packed[i * n_rb:(i + 1) * n_rb] for i in range(len(rows_out))]
            grad_lo = packed[len(rows_out) * n_rb:]
        else:
            bounds = torch.stack(rows_out).tolist()
    for b0, t0 in starts:
        if bounds is None:
            n_hi = bank
        else:
            raw_hi = max(1, int(bounds[b0 // lanes][t0 // step]))
            n_hi = min(bank, (raw_hi + 7) & ~7)
        c_lo = 0 if grad_lo is None else min(int(grad_lo[b0 // lanes]), n_hi)
        yield b0, min(batch, b0 + lanes), t0, min(rows, t0 + step), n_hi, c_lo


_EXPLICIT = ("DABSN_READ_CHUNKED_MIN_H", "DABSN_READ_CHUNKED16_MIN_H", "DABSN_READ_CHUNKED_MIN_PAIRS",
             "DABSN_READ_CHUNKED_STARVED_BANK", "DABSN_READ_CHUNKED_FEW_ROWS",
             "DABSN_READ_DECODE16_MAX_LANE_ROWS")
_MIN_CHUNKED_PAIRS = 1 << 20

# Limit speculative work, not the actual read. Estimate a fully admitted
# score pass, charging a repeat per 256 output columns for wide flash tiles.
# This is a scheduling proxy, not a kernel tile setting or a time guarantee.
# Budget: one lane of 8192 x 8192 at width 2048. The 32768 x 32768,
# H=3904 probe costs 61 times that even before backward and timing repeats.
_MAX_READ_PROBE_WORK = 1 << 40


def _read_probe_fits(batch: int, rows: int, entries: int, width: int,
                     tile_width: int = 256) -> bool:
    """Bound speculative work before the first launch, including nested Flash tuning."""
    repeats = (width + tile_width - 1) // tile_width
    return batch * rows * entries * width * repeats <= _MAX_READ_PROBE_WORK


def _merge_write_enabled(w: Tensor) -> bool:
    setting = os.environ.get("DABSN_READ_MERGE_WRITE_GRAD", "auto")
    return setting == "1" or (
        setting == "auto" and w.shape[-1] >= 2048 and w.numel() >= (1 << 24)
    )


def _measured_route(query: Tensor, bank_keys: Tensor, abi: str,
                    geometry: str | None = None, partial: bool = False) -> bool | None:
    """Autotuned choice between the fused flash read and the chunked read for
    this shape bucket (``kernels.autotune``); None when not measurable/cached
    or when explicit route thresholds are set."""
    from . import autotune

    if torch.compiler.is_compiling() or any(name in os.environ for name in _EXPLICIT):
        return None
    B, T, H = (int(v) for v in query.shape)
    N = int(bank_keys.shape[1])
    grad = bool(torch.is_grad_enabled())
    if not grad and T <= int(os.environ.get("DABSN_READ_DECODE_MAX_ROWS", "64")):
        # Few-row inference (decode) is launch-bound when timed eagerly and
        # usually runs inside a CUDA graph, where it is not: an eager timing
        # picked the wrong kernel (measured 0.93 vs 0.34 ms/token, H1024 bf16
        # graphed decode). The measured thresholds decide these.
        return None
    op = _operand_dtype(query)
    if abi == "token" and grad and op is not None and B * T * N < _MIN_CHUNKED_PAIRS:
        # Token-route timing runs before admission and uses a fully admitted
        # synthetic bank. Below the chunked crossover, use the size rule.
        return None
    prec = str(op) if op is not None else torch.get_float32_matmul_precision()
    # The token ABI's chunked candidate is the raw-row read (v2) unless the
    # normalized ABI is forced; each times differently, so each has its own key.
    version = "4" if abi == "token" and os.environ.get("DABSN_READ_CHUNKED_RAW", "1") == "1" else ""
    if version and _merge_write_enabled(bank_keys):
        version += "-merge"
    if version and os.environ.get("DABSN_READ_CPP_PREPARE") == "1":
        version += "-native-query"
    mode = "field" if abi == "token" and geometry in ("field", "hybrid") else "seq"
    partial = partial and abi == "bank" and grad
    key = (f"read_v5_{version}|{abi}|{mode}|grad{int(grad)}|partial{int(partial)}|{prec}|H{H}|B{B}"
           f"|T{autotune.bucket(T)}|N{autotune.bucket(N)}"
           f"|spans={os.environ.get('DABSN_READ_FUSED_SPANS', 'auto')}"
           f"|gather={os.environ.get('DABSN_READ_CHUNK_GATHER', 'auto')}"
           f"|fc={os.environ.get('DABSN_READ_FLASH_BACKEND', os.environ.get('DABSN_READ_FLASH_CUDA', '1'))}")
    device = query.device
    hit = autotune.cached(key, device)
    if hit is None and autotune.measurable(device):
        # Check before even allocating synthetic inputs. Returning None
        # delegates to the existing precision/shape rules without caching
        # an unmeasured winner or disabling tuning for other shapes.
        if not _read_probe_fits(B, T, N, H):
            return None
        try:
            candidates = _read_candidates(B, T, N, H, abi, grad, op, device, partial, mode)
        except torch.cuda.OutOfMemoryError:
            return None
        hit = autotune.choose(key, device, candidates)
    return None if hit is None else hit == "chunked"


def _read_candidates(B, T, N, H, abi, grad, op, device, partial, mode):
    """Synthetic inputs at this shape (all entries admitted: the read's worst
    case) and a runner per backend (forward, plus backward when ``grad``)."""
    g = torch.Generator(device=device).manual_seed(0)
    dt = torch.float32

    def make(*shape, normalize=False):
        t = torch.randn(*shape, device=device, dtype=dt, generator=g)
        return F.normalize(t, dim=-1) if normalize else t

    gains = dict(short_gain=torch.tensor([1.0], device=device),
                 pad_gain=torch.tensor([0.7], device=device),
                 induct_gain=torch.tensor([0.3], device=device),
                 cocktail_gain=torch.tensor([0.9], device=device))
    scale = torch.tensor([4.0], device=device)
    # The candidate leaves are disposable. Do not keep their casts in
    # the enclosing training forward's autocast cache.
    ctx = ((lambda: torch.autocast("cuda", dtype=op, cache_enabled=False)) if op is not None
           else (lambda: torch.autocast("cuda", enabled=False)))

    def runner(fn, leaves):
        def run():
            ts = [t.detach().requires_grad_(grad) for t in leaves]
            with torch.set_grad_enabled(grad), ctx():
                out = fn(*ts)
            if grad:
                out.float().sum().backward()
        return run

    if abi == "bank":
        from .read_flash import admitted_three_way_read_bank

        x, w = make(B, T, H), make(B, N, H)
        cq, ck = make(B, T, 4, normalize=True), make(B, N, 4, normalize=True)
        kba = make(B, N)
        idx = torch.arange(N, device=device).expand(B, N).contiguous()
        pos = idx - (N - T)
        rowlo = torch.full((B,), max(0, N - T), device=device, dtype=torch.int32) if partial else None
        valid = torch.ones(B, N, dtype=torch.bool, device=device)
        return {
            "flash": runner(lambda x_, w_: admitted_three_way_read_bank(
                x_, w_, cq, ck, kba, scale, idx, pos, valid, grad_rows_from=rowlo, **gains), [x, w]),
            "chunked": runner(lambda x_, w_: admitted_three_way_read_chunked_bank(
                x_, w_, cq, ck, kba, scale, idx, pos, valid, grad_from_chunk=partial, **gains), [x, w]),
        }
    from .read_flash import admitted_three_way_read_tokens

    x, w = make(B, T, H), make(B, T, H)
    cock = make(B, T, 4, normalize=True)
    kba = make(B, T)
    idx = torch.arange(N, device=device).expand(B, N).contiguous()
    valid = torch.ones(B, N, dtype=torch.bool, device=device)

    def chunked(x_, w_):
        if os.environ.get("DABSN_READ_CHUNKED_RAW", "1") == "1" and op != torch.float16:
            return admitted_three_way_read_chunked_tokens(
                x_, w_, cock, kba, scale, idx, valid, mode=mode,
                unique_indices=True, bank_compacted=True, **gains)
        rows = idx.unsqueeze(-1).expand(-1, -1, H)
        values = torch.gather(w_, 1, rows)
        nxt = torch.gather(w_, 1, (idx + 1).clamp(max=T - 1).unsqueeze(-1).expand_as(rows))
        ck = torch.gather(cock, 1, idx.unsqueeze(-1).expand(-1, -1, 4))
        kb = torch.gather(kba, 1, idx)
        return admitted_three_way_read_chunked(
            F.normalize(x_, dim=-1), F.normalize(values, dim=-1), values, nxt, cock, ck, kb,
            torch.zeros_like(kb), scale, idx, valid, mode=mode, **gains)

    return {
        "flash": runner(lambda x_, w_: admitted_three_way_read_tokens(
            x_, w_, cock, kba, scale, idx, valid, mode=mode, **gains), [x, w]),
        "chunked": runner(chunked, [x, w]),
    }


def chunked_read_supported(query: Tensor, bank_keys: Tensor, abi: str = "token",
                           *, geometry: str | None = None, partial: bool = False) -> bool:
    """FP32 operands, CUDA, wide H (precision-dependent) and enough pairs."""
    if os.environ.get("DABSN_READ_CHUNKED", "1") != "1":
        return False
    if not (query.is_cuda and query.dim() == 3 and bank_keys.dim() == 3):
        return False
    if query.dtype == torch.float64:
        return True
    op = _operand_dtype(query)
    if op is None and query.dtype != torch.float32:
        return False
    if op == torch.bfloat16:
        from ._arch import bf16_kernels_supported

        if not bf16_kernels_supported(query.device):
            return False
    if op is not None and os.environ.get("DABSN_READ_CHUNKED16", "1") != "1":
        return False
    if not torch.compiler.is_compiling():
        from .selection import manual
        selected = manual("read")
        if selected is not None:
            return selected == "chunked"
    measured = _measured_route(query, bank_keys, abi, geometry, partial)
    if measured is not None:
        return measured
    H = int(query.shape[-1])
    if not torch.compiler.is_compiling() and _occupancy_starved(query, bank_keys):
        if op == torch.bfloat16:
            from ._arch import bf16_kernels_supported

            if not bf16_kernels_supported(query.device):
                return False
        if op is not None and not (torch.is_grad_enabled() and query.requires_grad):
            # Inference (the in-place decode read). Measured (L40, bf16, H=512):
            # wins at batch x rows <= 512 (1.7 vs 9.5 ms at B8 Q1 N32K), loses at
            # B32 Q64 (18.4 vs 14.7 ms), where the fused kernels fill the device.
            limit = int(os.environ.get("DABSN_READ_DECODE16_MAX_LANE_ROWS", "512"))
            if int(query.shape[0]) * int(query.shape[1]) > limit:
                return False
        return os.environ.get("DABSN_READ_CHUNKED16", "1") == "1" or op is None
    if op is not None:
        # 16-bit operands (bmm16: FP32 accumulate and result, the fused
        # kernels' contract). Threshold set from the measured crossover.
        if os.environ.get("DABSN_READ_CHUNKED16", "1") != "1":
            return False
        from ._arch import bf16_kernels_supported

        if op == torch.bfloat16 and not bf16_kernels_supported(query.device):
            return False
        # Measured (L40, bf16, fwd+bwd, fused glue): the crossover is set by
        # each lane's rows x bank. H=2048: 1.4x at T=512, 2x at T=1024, 0.9x at
        # T=256; H=1024: 1.2x at T=1024, 2.1x at T=2048, 0.8x at T=512; H=512:
        # 1.3x at T=8192, 1.2x at T=4096, ~1x at T=2048, 0.6x at T=512.
        min_h16 = int(os.environ.get("DABSN_READ_CHUNKED16_MIN_H", "512"))
        min_pairs = int(os.environ.get("DABSN_READ_CHUNKED_MIN_PAIRS", str(_MIN_CHUNKED_PAIRS)))
        rows, bank = int(query.shape[1]), int(bank_keys.shape[1])
        pairs = int(query.shape[0]) * rows * bank
        if H < min_h16 or pairs < min_pairs:
            return False
        lane = rows * bank
        if (abi == "token" and geometry == "seq" and op == torch.bfloat16
                and torch.is_grad_enabled() and query.requires_grad
                and not any(name in os.environ for name in _EXPLICIT)):
            # The A40 full-step crossover at 256 rows depends on the number
            # of independent batch lanes available to fill the batched GEMMs.
            B = int(query.shape[0])
            if lane >= (1 << 16) and (
                (H >= 2048 and B >= 32 and pairs >= (1 << 21))
                or (H >= 1024 and B >= 64 and pairs >= (1 << 22))
            ):
                return True
            if H >= 512 and B >= 32 and lane >= (1 << 20) and pairs >= (1 << 25):
                return True
        if H >= 2048:
            return lane >= (1 << 18)
        if H >= 1024:
            return lane >= (1 << 20)
        return lane >= (1 << 23)
    # Measured crossover vs the fused kernels (L40, fwd+bwd): IEEE FP32 wins
    # from H=512 (1.2-1.6x; 3.3x at 1024, 7-9x at 2048); with TF32 the fused
    # kernels use tensor cores and chunked wins only from H=1024 (1.7-5x).
    ieee = torch.get_float32_matmul_precision() == "highest"
    min_h = int(os.environ.get("DABSN_READ_CHUNKED_MIN_H", "512" if ieee else "1024"))
    # Measured: 7x faster at B8 T512 H2048 (2M pairs), 1.4x at B64 T256 H512.
    min_pairs = int(os.environ.get("DABSN_READ_CHUNKED_MIN_PAIRS", str(_MIN_CHUNKED_PAIRS)))
    pairs = int(query.shape[0]) * int(query.shape[1]) * int(bank_keys.shape[1])
    return H >= min_h and pairs >= min_pairs


def _occupancy_starved(query: Tensor, bank_keys: Tensor) -> bool:
    """Few query rows against a long bank (carried-memory queries, decode-like
    online chunks): the fused kernels' grid is lanes x query tiles, so a single
    lane with 64 query rows runs ~4 programs (measured 19.7 ms for 64 x 16384 at
    H=512); the chunked GEMMs parallelize over the bank instead."""
    batch, rows, bank = int(query.shape[0]), int(query.shape[1]), int(bank_keys.shape[1])
    # Measured (L40, H=512, no grad): with <= 64 query rows the fused bank op
    # runs a handful of programs whatever the row count -- 1.3 ms at 1024
    # entries, 4.9 ms at 4096, 39 ms at 32768 -- vs 0.5 / 0.5 / 1.2 ms chunked
    # (decode, carried-memory queries). With 256 rows a 2048-entry bank at
    # B=1, H=256 was slower chunked (launch overhead): long banks only there.
    few_rows = int(os.environ.get("DABSN_READ_CHUNKED_FEW_ROWS", "64"))
    min_bank = int(os.environ.get(
        "DABSN_READ_CHUNKED_STARVED_BANK", "1024" if rows <= few_rows else "8192"))
    if bank < min_bank:
        return False
    from ._arch import sm_count

    return batch * -(-rows // 16) < sm_count(query.device)


def _operand_dtype(query: Tensor):
    """16-bit operand dtype under CUDA autocast or for 16-bit inputs, else None."""
    if query.dtype == torch.float64:
        return None
    if torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
        return dtype if dtype in (torch.bfloat16, torch.float16) else None
    if query.dtype in (torch.bfloat16, torch.float16):
        return query.dtype
    return None


def _masks(pos: Tensor, t0: int, rows: int, total: int, seq: bool):
    """allow / induct masks [B, rows, N] for query rows t0..t0+rows-1."""
    valid = pos < _INVALID
    if seq:
        t = torch.arange(t0, t0 + rows, device=pos.device).view(1, rows, 1)
        allow = valid.unsqueeze(1) & (pos.unsqueeze(1) <= t)
        induct = valid.unsqueeze(1) & (pos.unsqueeze(1) < t)
    else:
        allow = valid.unsqueeze(1).expand(-1, rows, -1)
        induct = (valid & (pos < total - 1)).unsqueeze(1).expand(-1, rows, -1)
    return allow, induct


def _softmax_lse(scores: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Masked softmax weights and per-row log-sum-exp (+inf for empty rows)."""
    masked = scores.masked_fill(~mask, float("-inf"))
    lse = torch.logsumexp(masked, dim=-1)
    empty = torch.isneginf(lse)
    # Empty rows: weights exp(-inf - 0) = 0; saved LSE +inf so backward agrees.
    weights = torch.exp(masked - torch.where(empty, torch.zeros_like(lse), lse).unsqueeze(-1))
    return weights, torch.where(empty, torch.full_like(lse, float("inf")), lse)


def _weights_from_lse(scores: Tensor, mask: Tensor, lse: Tensor) -> Tensor:
    return torch.where(mask, torch.exp(scores - lse.unsqueeze(-1)), torch.zeros_like(scores))


def _bmm32(a: Tensor, b: Tensor, out: Tensor | None = None) -> Tensor:
    """The 4-wide cocktail products in the operands' own precision (FP32 under
    autocast too), as the fused kernels compute them. ``out`` accumulates."""
    with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
        if out is None:
            return torch.bmm(a, b)
        return out.baddbmm_(a, b)


def _mm(a: Tensor, b: Tensor, op, out: Tensor | None = None, acc: bool = False) -> Tensor:
    """Batched GEMM: cuBLAS for FP32/FP64 operands, ``bmm16`` (16-bit operands,
    FP32 accumulate and result) when ``op`` names a 16-bit operand dtype."""
    if op is None:
        if out is None:
            return torch.bmm(a, b)
        return out.baddbmm_(a, b) if acc else torch.bmm(a, b, out=out)
    from .bmm16 import bmm16

    return bmm16(a, b, op_dtype=op, out=out, accumulate=acc)


def _glue(q: Tensor, kb: Tensor, cq: Tensor, ck: Tensor, scal: Tensor) -> bool:
    """Fused Triton softmax glue (CUDA FP32 scores); the PyTorch glue below is
    the reference and the CPU/FP64 path. ``DABSN_READ_CHUNK_GLUE=0`` disables."""
    if not q.is_cuda or q.dtype == torch.float64:
        return False
    from .read_chunk_glue import glue_supported

    probe = q if q.dtype == torch.float32 else scal
    return glue_supported(probe, kb, cq, ck, scal)


def _workspace_tile(buffer, shape, like, dtype):
    elements = shape[0] * shape[1] * shape[2]
    if buffer is None or buffer.numel() < elements:
        buffer = like.new_empty((elements,), dtype=dtype)
    return buffer, buffer[:elements].view(shape)


def _chunked_forward(q, k, v, vn, cq, ck, kb, pos, scal, seq: bool, op, trimmed: bool = False,
                     norms=None, bank_plan=None):
    """``norms``: optional (query inverse norms [B, T], key inverse norms
    [B, N]) for raw (unnormalized) ``q``/``k`` rows -- the scores are then
    ``(q . k) / (|q| |k|)``, F.normalize folded into the score block."""
    B, T, _ = q.shape
    N = k.shape[1]
    scale, sg, pg, ig, cg = (scal[i] for i in range(5))
    acc_dtype = torch.float32 if op is not None else q.dtype
    out = torch.empty_like(q)
    lse = torch.empty((B, 3, T), device=q.device, dtype=acc_dtype)
    fused = _glue(q, kb, cq, ck, scal)
    reuse = fused and os.environ.get("DABSN_READ_CHUNK_WORKSPACE", "1") != "0"
    scores = weights_sp = weights_i = None
    if op is not None:
        q_op = q if q.dtype == op else q.to(op)
        k_op = k if k.dtype == op else k.to(op)
        v_op = k_op if v is k else (v if v.dtype == op else v.to(op))
        vn_op = vn if vn.dtype == op else vn.to(op)
    else:
        q_op, k_op, v_op, vn_op = q, k, v, vn
    for b0, b1, t0, t1, n_hi, _ in _block_ranges(
            B, T, N, pos, seq, trimmed=trimmed, bank_plan=bank_plan):
        bs, cs = slice(b0, b1), slice(0, n_hi)
        raw = wsp_out = wi_out = None
        if reuse:
            shape = (b1 - b0, t1 - t0, n_hi)
            scores, raw = _workspace_tile(scores, shape, q, acc_dtype)
            weights_sp, wsp_out = _workspace_tile(weights_sp, shape, q, op or acc_dtype)
            weights_i, wi_out = _workspace_tile(weights_i, shape, q, op or acc_dtype)
        raw = _mm(q_op[bs, t0:t1], k_op[bs, cs].transpose(1, 2), op, out=raw)
        if fused:
            from .read_chunk_glue import forward_glue

            qs_arg = None if norms is None else norms[0][bs, t0:t1]
            ks_arg = None if norms is None else norms[1][bs, cs]
            wsp, wi, lse_b = forward_glue(raw, kb[bs, cs], cq[bs, t0:t1], ck[bs, cs],
                                          pos[bs, cs], scal, t0, T, seq, out_dtype=op,
                                          qs=qs_arg, ks=ks_arg, wsp_out=wsp_out, wi_out=wi_out)
            block = _mm(wi, vn_op[bs, cs], op)
            _mm(wsp, v_op[bs, cs], op, out=block, acc=True)
            out[bs, t0:t1] = block
            lse[bs, :, t0:t1] = lse_b
            continue
        if norms is not None:
            raw.mul_(norms[0][bs, t0:t1].unsqueeze(-1)).mul_(norms[1][bs, cs].unsqueeze(1))
        s = raw * scale + kb[bs, cs].unsqueeze(1)
        p = s + cg * _bmm32(cq[bs, t0:t1], ck[bs, cs].transpose(1, 2))
        allow, induct = _masks(pos[bs, cs], t0, t1 - t0, T, seq)
        w_s, lse_s = _softmax_lse(s, allow)
        w_p, lse_p = _softmax_lse(p, allow)
        w_i, lse_i = _softmax_lse(s, induct)
        block = _mm(ig * w_i, vn_op[bs, cs], op)
        _mm(sg * w_s + pg * w_p, v_op[bs, cs], op, out=block, acc=True)
        out[bs, t0:t1] = block
        lse[bs, 0, t0:t1] = lse_s
        lse[bs, 1, t0:t1] = lse_p
        lse[bs, 2, t0:t1] = lse_i
    return out, lse


def _chunked_backward(q, k, v, vn, cq, ck, kb, pos, scal, lse, seq: bool, op, dout,
                      grad_from_chunk: bool = False, raw_rows=None, trimmed: bool = False,
                      defer_key_scale: bool = False, bank_plan=None):
    """Gradients w.r.t. (normalized q, normalized k, v, vn, cq, ck, kb, scal).

    ``grad_from_chunk``: key/value/next-value gradients only for columns from
    the first current-chunk entry (minus one); returns that column start too.

    ``raw_rows``: (x, query inverse norms, query norm-derivative coefficients,
    key inverse norms) when ``q``/``k`` are raw rows (``_chunked_forward``'s
    ``norms``). ``dq`` is then the gradient w.r.t. the raw query rows ``x``
    (F.normalize's backward in closed form); ``dk`` is returned with the key
    inverse norms and scale applied unless ``defer_key_scale`` is set. The
    per-key score sums needed for the norm term replace the column start."""
    B, T, H = q.shape
    N = k.shape[1]
    scale, sg, pg, ig, cg = (scal[i] for i in range(5))
    acc_dtype = lse.dtype
    dout = dout.to(q.dtype).contiguous()
    dq = torch.empty((B, T, H), device=q.device, dtype=acc_dtype)
    dcq = torch.empty_like(cq)
    blocks = list(_block_ranges(B, T, N, pos, seq, grad_from_chunk, trimmed, bank_plan))
    # One query tile per lane can write every gradient row directly. Split
    # tiles and cropped banks need zeroes for accumulation or unused rows.
    # Keep the predecessor needed by induction. Bounds are already computed
    # per tile above. Under capture they conservatively include the full bank.
    c_min = min((b[-1] for b in blocks), default=0) if grad_from_chunk and raw_rows is None else 0
    overwrite = bool(blocks) and all(
        t0 == 0 and t1 == T and n_hi == N and c_lo == c_min for _, _, t0, t1, n_hi, c_lo in blocks
    )
    allocate = torch.empty if overwrite else torch.zeros
    dk = allocate((B, N - c_min, H), device=q.device, dtype=acc_dtype)
    dv = allocate((B, N - c_min, H), device=q.device, dtype=acc_dtype)
    dvn = allocate((B, N - c_min, H), device=q.device, dtype=acc_dtype)
    dck = torch.zeros_like(ck)
    dkb = torch.zeros_like(kb)
    dscal = torch.zeros(5, device=q.device, dtype=acc_dtype)
    fused = _glue(q, kb, cq, ck, scal)
    query_vjp = None
    if raw_rows is not None:
        x, qs, qc, ks = raw_rows
        col = torch.zeros((B, N), device=q.device, dtype=acc_dtype)
        if (fused and op is not None and x.dtype == torch.float32
                and _native_query_selected(x, op)):
            from .cuda_ext import load_cuda_ext

            query_vjp = getattr(load_cuda_ext(x.device), "read_query_vjp_cuda", None)
    if op is not None:
        q_op = q if q.dtype == op else q.to(op)
        k_op = k if k.dtype == op else k.to(op)
        v_op = k_op if v is k else (v if v.dtype == op else v.to(op))
        vn_op = vn if vn.dtype == op else vn.to(op)
        dout_op = dout if dout.dtype == op else dout.to(op)
    else:
        q_op, k_op, v_op, vn_op, dout_op = q, k, v, vn, dout
    for b0, b1, t0, t1, n_hi, c_lo in blocks:
        dest = slice(c_lo - c_min, n_hi - c_min)
        bs, cs = slice(b0, b1), slice(0, n_hi)
        qb, cqb, dob = q_op[bs, t0:t1], cq[bs, t0:t1], dout_op[bs, t0:t1]
        raw = _mm(qb, k_op[bs, cs].transpose(1, 2), op)
        if raw_rows is not None:
            qs_b, ks_b = qs[bs, t0:t1].unsqueeze(-1), ks[bs, cs].unsqueeze(1)
            u = _mm(dob, v_op[bs, cs].transpose(1, 2), op)
            un = _mm(dob, vn_op[bs, cs].transpose(1, 2), op)
            if fused:
                from .read_chunk_glue import backward_glue

                g_ks, g_qs, wsp, wi, rows, dkb_blk, col_blk, dck_blk = backward_glue(
                    raw, u, un, kb[bs, cs], cqb, ck[bs, cs], pos[bs, cs], scal,
                    lse[bs, :, t0:t1], t0, T, seq, out_dtype=op,
                    qs=qs[bs, t0:t1], ks=ks[bs, cs])
                del u, un
                r = rows[:, 3]
                dcq[bs, t0:t1] = rows[:, 5:9].transpose(1, 2)
                sums = rows[:, 0:5].sum((0, 2))
                dscal += torch.stack((sums[3], sums[0], sums[1], sums[2], sums[4]))
                dxa = _mm(g_ks, k_op[bs, cs], op)
                del g_ks
                dx_tile = dq[bs, t0:t1]
                x_tile = x[bs, t0:t1]
                if query_vjp is None or not query_vjp(dxa, x_tile, qs[bs, t0:t1],
                                                       qc[bs, t0:t1], r, scal, dx_tile):
                    torch.addcmul(dxa * (qs_b * scale), x_tile,
                                  (qc[bs, t0:t1] * r * -scale).unsqueeze(-1), out=dx_tile)
                del dxa
                if c_lo < n_hi:
                    gs = slice(c_lo, n_hi)
                    _mm(g_qs[:, :, gs].transpose(1, 2), qb, op, out=dk[bs, gs], acc=not overwrite)
                    _mm(wsp[:, :, gs].transpose(1, 2), dob, op, out=dv[bs, gs], acc=not overwrite)
                    _mm(wi[:, :, gs].transpose(1, 2), dob, op, out=dvn[bs, gs], acc=not overwrite)
                    col[bs, gs] += col_blk[:, gs]
                del g_qs
                dkb[bs, cs] += dkb_blk
                dck[bs, cs] += dck_blk
                continue
            else:
                raw.mul_(qs_b).mul_(ks_b)
                s_ = raw * scale + kb[bs, cs].unsqueeze(1)
                cc = _bmm32(cqb, ck[bs, cs].transpose(1, 2))
                p_ = s_ + cg * cc
                allow, induct = _masks(pos[bs, cs], t0, t1 - t0, T, seq)
                w_s = _weights_from_lse(s_, allow, lse[bs, 0, t0:t1])
                w_p = _weights_from_lse(p_, allow, lse[bs, 1, t0:t1])
                w_i = _weights_from_lse(s_, induct, lse[bs, 2, t0:t1])
                e_s = (w_s * u).sum(-1, keepdim=True)
                e_p = (w_p * u).sum(-1, keepdim=True)
                e_i = (w_i * un).sum(-1, keepdim=True)
                gp = pg * w_p * (u - e_p)
                g = sg * w_s * (u - e_s) + gp + ig * w_i * (un - e_i)
                wsp, wi = sg * w_s + pg * w_p, ig * w_i
                r = (g * raw).sum(-1)
                dcq[bs, t0:t1] = _bmm32(gp, ck[bs, cs]) * cg
                dscal[0] += r.sum()
                dscal[1] += e_s.sum()
                dscal[2] += e_p.sum()
                dscal[3] += e_i.sum()
                dscal[4] += (gp * cc).sum()
            del u, un
            # Query rows: dx = |x|^-1 dq_n - x |x|^-2 (q_n . dq_n), with
            # dq_n = sum_n g k_n and q_n . dq_n = sum_n g raw_n (= r).
            g_ks = g * ks_b
            dxa = _mm(g_ks if op is None else g_ks.to(op), k_op[bs, cs], op)
            del g_ks
            dq[bs, t0:t1] = torch.addcmul(dxa * (qs_b * scale), x[bs, t0:t1],
                                          (qc[bs, t0:t1] * r * -scale).unsqueeze(-1))
            del dxa
            if c_lo < n_hi:
                gs = slice(c_lo, n_hi)
                g_qs = (g * qs_b)[:, :, gs]
                _mm((g_qs if op is None else g_qs.to(op)).transpose(1, 2), qb, op,
                    out=dk[bs, gs], acc=not overwrite)
                del g_qs
                _mm(wsp[:, :, gs].transpose(1, 2), dob, op, out=dv[bs, gs], acc=not overwrite)
                _mm(wi[:, :, gs].transpose(1, 2), dob, op, out=dvn[bs, gs], acc=not overwrite)
                col[bs, gs] += (g[:, :, gs] * raw[:, :, gs]).sum(1)
            dkb[bs, cs] += g.sum(1)
            _bmm32(gp.transpose(1, 2), cqb, out=dck[bs, cs])
            continue
        if fused:
            from .read_chunk_glue import backward_glue

            u = _mm(dob, v_op[bs, cs].transpose(1, 2), op)
            un = _mm(dob, vn_op[bs, cs].transpose(1, 2), op)
            g_op, _, wsp, wi, rows, dkb_blk, _, dck_blk = backward_glue(
                raw, u, un, kb[bs, cs], cqb, ck[bs, cs], pos[bs, cs], scal,
                lse[bs, :, t0:t1], t0, T, seq, out_dtype=op)
            del u, un
            dq[bs, t0:t1] = _mm(g_op, k_op[bs, cs], op) * scale
            if c_lo < n_hi:
                gs = slice(c_lo, n_hi)
                _mm(g_op[:, :, gs].transpose(1, 2), qb, op, out=dk[bs, dest], acc=not overwrite)
                _mm(wsp[:, :, gs].transpose(1, 2), dob, op, out=dv[bs, dest], acc=not overwrite)
                _mm(wi[:, :, gs].transpose(1, 2), dob, op, out=dvn[bs, dest], acc=not overwrite)
            del g_op
            dkb[bs, cs] += dkb_blk
            dcq[bs, t0:t1] = rows[:, 5:9].transpose(1, 2)
            dck[bs, cs] += dck_blk
            # d(scal) = (d_scale, e_s, e_p, e_i, d_cg): views + one stack, no
            # index tensor (a host-to-device copy, illegal under graph capture).
            sums = rows[:, 0:5].sum((0, 2))
            dscal += torch.stack((sums[3], sums[0], sums[1], sums[2], sums[4]))
            continue
        s = raw * scale + kb[bs, cs].unsqueeze(1)
        cc = _bmm32(cqb, ck[bs, cs].transpose(1, 2))
        p = s + cg * cc
        allow, induct = _masks(pos[bs, cs], t0, t1 - t0, T, seq)
        w_s = _weights_from_lse(s, allow, lse[bs, 0, t0:t1])
        w_p = _weights_from_lse(p, allow, lse[bs, 1, t0:t1])
        w_i = _weights_from_lse(s, induct, lse[bs, 2, t0:t1])
        u = _mm(dob, v[bs, cs].transpose(1, 2), op)
        un = _mm(dob, vn[bs, cs].transpose(1, 2), op)
        e_s = (w_s * u).sum(-1, keepdim=True)
        e_p = (w_p * u).sum(-1, keepdim=True)
        e_i = (w_i * un).sum(-1, keepdim=True)
        gp = pg * w_p * (u - e_p)
        g = sg * w_s * (u - e_s) + gp + ig * w_i * (un - e_i)
        dq[bs, t0:t1] = _mm(g, k[bs, cs], op) * scale
        if c_lo < n_hi:
            local = slice(c_lo, n_hi)
            _mm(g[:, :, local].transpose(1, 2), qb, op, out=dk[bs, dest], acc=not overwrite)
            _mm((sg * w_s + pg * w_p)[:, :, local].transpose(1, 2), dob, op, out=dv[bs, dest],
                acc=not overwrite)
            _mm((ig * w_i)[:, :, local].transpose(1, 2), dob, op, out=dvn[bs, dest], acc=not overwrite)
        dkb[bs, cs] += g.sum(1)
        dcq[bs, t0:t1] = _bmm32(gp, ck[bs, cs]) * cg
        _bmm32(gp.transpose(1, 2), cqb, out=dck[bs, cs])
        dscal[0] += (g * raw).sum()
        dscal[1] += e_s.sum()
        dscal[2] += e_p.sum()
        dscal[3] += e_i.sum()
        dscal[4] += (gp * cc).sum()
    dck.mul_(cg)
    if raw_rows is not None:
        if not defer_key_scale:
            dk.mul_(ks.unsqueeze(-1) * scale)
        return dq, dk, dv, dvn, dcq, dck, dkb, dscal, col
    dk.mul_(scale)
    return dq, dk, dv, dvn, dcq, dck, dkb, dscal, (c_min if grad_from_chunk else 0)


@torch.library.custom_op("dabsn::chunked_admitted_read", mutates_args=())
def _chunked_read_op(q: Tensor, k: Tensor, v: Tensor, vn: Tensor, cq: Tensor, ck: Tensor,
                     kb: Tensor, pos: Tensor, scal: Tensor, seq: bool
                     ) -> tuple[Tensor, Tensor]:
    op = q.dtype if q.dtype in (torch.float16, torch.bfloat16) else None
    return _chunked_forward(q, k, v, vn, cq, ck, kb, pos, scal, seq, op)


@_chunked_read_op.register_fake
def _chunked_read_fake(q, k, v, vn, cq, ck, kb, pos, scal, seq):
    batch, length, _ = q.shape
    return torch.empty_like(q), q.new_empty((batch, 3, length), dtype=scal.dtype)


@torch.library.custom_op("dabsn::chunked_admitted_read_backward", mutates_args=())
def _chunked_read_backward_op(
    q: Tensor, k: Tensor, v: Tensor, vn: Tensor, cq: Tensor, ck: Tensor, kb: Tensor,
    pos: Tensor, scal: Tensor, lse: Tensor, dout: Tensor, seq: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    op = q.dtype if q.dtype in (torch.float16, torch.bfloat16) else None
    dq, dk, dv, dvn, dcq, dck, dkb, dscal, _ = _chunked_backward(
        q, k, v, vn, cq, ck, kb, pos, scal, lse, seq, op, dout
    )
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dvn.to(vn.dtype), dcq, dck, dkb, dscal


@_chunked_read_backward_op.register_fake
def _chunked_read_backward_fake(q, k, v, vn, cq, ck, kb, pos, scal, lse, dout, seq):
    return tuple(torch.empty_like(tensor) for tensor in (q, k, v, vn, cq, ck, kb, scal))


def _chunked_read_setup(ctx, inputs, output):
    _, lse = output
    ctx.seq = inputs[-1]
    ctx.mark_non_differentiable(lse)
    ctx.save_for_backward(*inputs[:-1], lse)


def _chunked_read_grad(ctx, dout, _dlse):
    dq, dk, dv, dvn, dcq, dck, dkb, dscal = _chunked_read_backward_op(
        *ctx.saved_tensors, dout, ctx.seq
    )
    return dq, dk, dv, dvn, dcq, dck, dkb, None, dscal, None


_chunked_read_op.register_autograd(_chunked_read_grad, setup_context=_chunked_read_setup)


def _inverse_norms(t: Tensor, eps: float = 1e-12) -> tuple[Tensor, Tensor]:
    """F.normalize in closed form: per-row ``1 / max(|t|, eps)``, and the
    coefficient of its derivative's norm term (``1 / |t|^2`` where the norm is
    not clamped, else 0)."""
    n = torch.linalg.vector_norm(t, dim=-1, dtype=torch.float32)
    inv = 1.0 / n.clamp_min(eps)
    return inv, torch.where(n >= eps, inv * inv, torch.zeros_like(inv))


def _normalize_backward(rows: Tensor, grad: Tensor) -> Tensor:
    norm = rows.norm(dim=-1, keepdim=True)
    safe = norm.clamp_min(1e-12)
    unit = rows / safe
    tangent = grad - unit * (unit * grad).sum(dim=-1, keepdim=True)
    return torch.where(norm >= 1e-12, tangent, grad) / safe


def _query_key(x, dt):
    return ("read_query_cast", *x.shape, x.stride(), str(dt))


def _native_query_selected(x, dt):
    from . import autotune
    mode = os.environ.get("DABSN_READ_CPP_PREPARE", "auto")
    return mode == "1" or (mode == "auto" and autotune.cached(_query_key(x, dt), x.device) == "cuda")


def _token_query(x, op):
    dt = x.dtype if op is None else op

    def eager():
        qs, qc = _inverse_norms(x)
        return x.to(dt).contiguous(), qs, qc

    mode = os.environ.get("DABSN_READ_CPP_PREPARE", "auto")
    if x.is_cuda and op is not None and x.dtype == torch.float32 and mode in ("auto", "1"):
        from . import autotune
        from .cuda_ext import load_cuda_ext

        def native():
            fn = getattr(load_cuda_ext(x.device), "prepare_read_query_rows_cuda", None)
            if fn is None:
                raise RuntimeError("CUDA query preparation unavailable")
            return fn(x, op)

        if mode == "1" or autotune.choose(_query_key(x, dt), x.device,
                                         {"torch": eager, "cuda": native}) == "cuda":
            fn = getattr(load_cuda_ext(x.device), "prepare_read_query_rows_cuda", None)
            if fn is not None:
                prepared = fn(x, op)
                if prepared:
                    return prepared
    return eager()


@torch.library.custom_op("dabsn::chunked_admitted_token_read", mutates_args=())
def _chunked_token_op(x: Tensor, w: Tensor, cock: Tensor, kba: Tensor, idx: Tensor,
                      pos: Tensor, scal: Tensor, seq: bool, operand: int, unique_indices: bool,
                      bank_compacted: bool,
                      ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Read the sequence's raw rows by index and fold row norms into the scores."""
    op = _OPERANDS[operand]
    T = w.shape[1]
    dt = op if op is not None else w.dtype
    q, qs, qc = _token_query(x, op)

    def eager():
        ws, wc = _inverse_norms(w)
        rows = idx.unsqueeze(-1).expand(-1, -1, w.shape[-1])
        nrow = (idx + 1).clamp(max=T - 1)
        k = torch.gather(w, 1, rows).to(dt)
        vn = torch.gather(w, 1, nrow.unsqueeze(-1).expand_as(rows)).to(dt)
        ks, kc = torch.gather(ws, 1, idx), torch.gather(wc, 1, idx)
        ck = torch.gather(cock, 1, idx.unsqueeze(-1).expand(-1, -1, 4))
        kb = torch.gather(kba, 1, idx)
        return k, vn, ks, kc, ck, kb

    gathered = None
    mode = os.environ.get("DABSN_READ_CHUNK_GATHER", "auto")
    if w.is_cuda and mode in ("auto", "1") and w.shape[-1] <= 8192:
        from . import autotune
        from .read_chunk_glue import gather_read_rows

        def fused():
            return gather_read_rows(w, idx, cock, kba, dt, norms=True)

        key = ("read_token_gather", *w.shape, autotune.bucket(idx.shape[1]), str(w.dtype), str(dt))
        if mode == "1" or (all(a.is_contiguous() for a in (w, idx, cock, kba))
                           and autotune.choose(key, w.device, {"torch": eager, "fused": fused}) == "fused"):
            gathered = fused()
    k, vn, ks, kc, ck, kb = gathered if gathered is not None else eager()
    out, lse = _chunked_forward(q, k, k, vn, cock, ck, kb, pos, scal, seq, op, trimmed=bank_compacted,
                                norms=(qs, ks))
    # Custom-op outputs cannot alias inputs. Retain cast queries only when a
    # cast was needed. In otherwise identical dtype the backward uses x itself.
    saved_q = q if q.dtype != x.dtype else q.new_empty((0,))
    return out, lse, saved_q, k, vn, qs, qc, ks, kc


@_chunked_token_op.register_fake
def _chunked_token_fake(x, w, cock, kba, idx, pos, scal, seq, operand, unique_indices, bank_compacted):
    batch, length, hidden = x.shape
    entries = idx.shape[1]
    dt = _OPERANDS[operand] or w.dtype
    return (
        x.new_empty(x.shape, dtype=dt), x.new_empty((batch, 3, length), dtype=scal.dtype),
        x.new_empty(x.shape if dt != x.dtype else (0,), dtype=dt),
        w.new_empty((batch, entries, hidden), dtype=dt),
        w.new_empty((batch, entries, hidden), dtype=dt),
        *(x.new_empty((batch, length), dtype=scal.dtype) for _ in range(2)),
        *(w.new_empty((batch, entries), dtype=scal.dtype) for _ in range(2)),
    )


@torch.library.custom_op("dabsn::chunked_admitted_token_read_backward", mutates_args=())
def _chunked_token_backward_op(
    x: Tensor, w: Tensor, cock: Tensor, kba: Tensor, idx: Tensor, pos: Tensor, scal: Tensor,
    lse: Tensor, saved_q: Tensor, k: Tensor, vn: Tensor, qs: Tensor, qc: Tensor, ks: Tensor,
    kc: Tensor, dout: Tensor, seq: bool, operand: int, unique_indices: bool, bank_compacted: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    q = x.contiguous() if saved_q.numel() == 0 else saved_q
    op = _OPERANDS[operand]
    B, T, H = w.shape
    idx4 = idx.unsqueeze(-1).expand(-1, -1, 4)
    ck = torch.gather(cock, 1, idx4)
    kb = torch.gather(kba, 1, idx)
    merge = unique_indices and _merge_write_enabled(w)
    dx, dk, dv, dvn, dcq, dck, dkb, dscal, col = _chunked_backward(
        q, k, k, vn, cock, ck, kb, pos, scal, lse, seq, op, dout,
        raw_rows=(x, qs, qc, ks), trimmed=bank_compacted, defer_key_scale=merge)
    # Key rows: the norm term of F.normalize's derivative, then the value
    # gradient of the same rows.
    dw = None
    if merge:
        from .read_chunk_glue import merge_read_write_gradients

        dw = merge_read_write_gradients(w, idx, dk, dv, dvn, ks, kc, col, scal)
    if dw is None:
        if merge:
            dk.mul_(ks.unsqueeze(-1) * scal[0])
        rows = idx.unsqueeze(-1).expand(-1, -1, H)
        wk = torch.gather(w, 1, rows).to(dk.dtype)
        dk.addcmul_(wk, (kc * col * -scal[0]).unsqueeze(-1))
        del wk
        dk.add_(dv)
        del dv
        dw = torch.zeros((B, T, H), device=w.device, dtype=dk.dtype)
        dw.scatter_(1, rows, dk)
        del dk
        dw.scatter_add_(1, (idx + 1).clamp(max=T - 1).unsqueeze(-1).expand_as(rows), dvn)
    dcock = dcq.scatter_add_(1, idx4, dck)
    dkba = torch.zeros_like(kba).scatter_(1, idx, dkb.to(kba.dtype))
    return dx.to(x.dtype), dw.to(w.dtype), dcock, dkba, dscal.to(scal.dtype)


@_chunked_token_backward_op.register_fake
def _chunked_token_backward_fake(x, w, cock, kba, idx, pos, scal, lse, saved_q, k, vn, qs, qc,
                                 ks, kc, dout, seq, operand, unique_indices, bank_compacted):
    return tuple(tensor.new_empty(tensor.shape) for tensor in (x, w, cock, kba, scal))


def _chunked_token_setup(ctx, inputs, output):
    ctx.seq, ctx.operand, ctx.unique_indices, ctx.bank_compacted = inputs[-4:]
    ctx.mark_non_differentiable(*output[1:])
    ctx.save_for_backward(*inputs[:-4], *output[1:])


def _chunked_token_grad(ctx, dout, *_):
    dx, dw, dcock, dkba, dscal = _chunked_token_backward_op(
        *ctx.saved_tensors, dout, ctx.seq, ctx.operand, ctx.unique_indices, ctx.bank_compacted
    )
    return dx, dw, dcock, dkba, None, None, dscal, None, None, None, None


_chunked_token_op.register_autograd(_chunked_token_grad, setup_context=_chunked_token_setup)


def admitted_three_way_read_chunked_tokens(
    expression: Tensor,
    write: Tensor,
    cocktail: Tensor,
    key_admission: Tensor,
    scale: Tensor,
    bank_idx: Tensor,
    bank_valid: Tensor,
    *,
    mode: str,
    short_gain: Tensor,
    pad_gain: Tensor,
    induct_gain: Tensor,
    cocktail_gain: Tensor,
    unique_indices: bool = False,
    bank_compacted: bool = False,
) -> Tensor:
    """Chunked read with the fused token op's ABI (raw query and write rows,
    admitted rows by index): same math, masks and operand contract as
    ``admitted_three_way_read_chunked`` on the gathered, normalized operands."""
    if mode not in {"seq", "field"}:
        raise ValueError("chunked admitted-read mode must be 'seq' or 'field'")
    f32 = torch.float32
    op = _operand_dtype(expression) if expression.is_cuda else None
    pos = torch.where(bank_valid, bank_idx, torch.full_like(bank_idx, _INVALID))
    scal = torch.cat([t.reshape(1).to(f32) for t in (scale, short_gain, pad_gain,
                                                     induct_gain, cocktail_gain)])
    out, *_ = _chunked_token_op(
        expression, write, cocktail.to(f32).contiguous(), key_admission.to(f32).contiguous(),
        bank_idx.contiguous(), pos.contiguous(), scal, mode == "seq", _OPERANDS.index(op),
        unique_indices, bank_compacted,
    )
    return out.to(expression.dtype)


def chunked_tokens_supported(expression: Tensor, write: Tensor, *, geometry: str | None = None) -> bool:
    """The raw-row chunked read applies where the chunked read is selected,
    except FP16 operands (raw rows are not range-safe in FP16; the normalized
    ABI is used there). ``DABSN_READ_CHUNKED_RAW=0`` keeps the normalized ABI."""
    if os.environ.get("DABSN_READ_CHUNKED_RAW", "1") != "1":
        return False
    if _operand_dtype(expression) == torch.float16 or expression.dtype == torch.float64:
        return False
    return chunked_read_supported(expression, write, geometry=geometry)


def _bank_operands(x, w, ckb, kba, krow, op):
    """Normalized query, and the bank gathered by row: keys, values, next values,
    cocktail, bias+admission (the compact ABI's operands, built inside)."""
    S = w.shape[1]
    base = torch.float64 if x.dtype == torch.float64 else torch.float32
    dt = base if op is None else op
    q = F.normalize(x.to(base), dim=-1).to(dt)
    nrow = (krow + 1).clamp(max=S - 1)
    if (w.is_cuda and base == torch.float32 and w.dtype == torch.float32
            and op is not None and os.environ.get("DABSN_READ_CHUNK_GATHER", "auto") != "0"):
        from .read_chunk_glue import gather_read_rows
        gathered = gather_read_rows(w, krow, ckb, kba, dt, norms=False, normalize=True)
        if gathered is not None:
            v, vn, k, _, ck, kb = gathered
            return q, k, v, vn, ck, kb, nrow
    if w.is_cuda and w.dtype == base and os.environ.get("DABSN_READ_CHUNK_GATHER", "0") == "1":
        from .read_chunk_glue import gather_read_rows

        gathered = gather_read_rows(w, krow, ckb, kba, base, norms=False)
        if gathered is not None:
            v, vn, _, _, ck, kb = gathered
            k = F.normalize(v, dim=-1).to(dt)
            return q, k, v.to(dt), vn.to(dt), ck, kb, nrow
    rows = krow.unsqueeze(-1).expand(-1, -1, w.shape[-1])
    v = torch.gather(w, 1, rows)
    k = F.normalize(v.to(base), dim=-1).to(dt)
    vn = torch.gather(w, 1, nrow.unsqueeze(-1).expand_as(rows))
    ck = torch.gather(ckb, 1, krow.unsqueeze(-1).expand(-1, -1, 4))
    kb = torch.gather(kba, 1, krow)
    return q, k, v.to(dt), vn.to(dt), ck, kb, nrow


def _should_save_bank_operands(x: Tensor, krow: Tensor, op) -> bool:
    """Save gathered (q, k, v, vn) from forward to backward when within budget,
    avoiding a full second bank gather and row-normalization in backward."""
    if os.environ.get("DABSN_READ_BANK_SAVE_OPERANDS", "0") != "1":
        return False
    if not torch.is_grad_enabled() or not x.is_cuda:
        return False
    elem = 2 if op in (torch.float16, torch.bfloat16) else (8 if x.dtype == torch.float64 else 4)
    b, n = int(krow.shape[0]), int(krow.shape[1])
    h = int(x.shape[2])
    # 3 tensors of [B, N, H] (k, v, vn)
    est_bytes = 3 * b * n * h * elem
    limit = int(os.environ.get("DABSN_READ_BANK_SAVE_MAX_BYTES", str(512 * 1024 * 1024)))
    return est_bytes <= limit


@torch.library.custom_op("dabsn::chunked_admitted_bank_read", mutates_args=())
def _chunked_bank_op(x: Tensor, w: Tensor, cq: Tensor, ckb: Tensor, kba: Tensor,
                     krow: Tensor, pos: Tensor, scal: Tensor, operand: int, partial: bool,
                     trimmed: bool, bank_plan: Optional[List[int]] = None,
                     appended_write: Optional[Tensor] = None,
                     save_operands: bool = False,
                     ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    op = _OPERANDS[operand]
    q, k, v, vn, ck, kb, _ = _bank_operands(x, w, ckb, kba, krow, op)
    out, lse = _chunked_forward(q, k, v, vn, cq, ck, kb, pos, scal, True, op,
                                trimmed=trimmed, bank_plan=bank_plan)
    if save_operands:
        return out, lse, q, k, v, vn
    empty = q.new_empty((0,))
    return out, lse, empty, empty, empty, empty


@_chunked_bank_op.register_fake
def _chunked_bank_fake(x, w, cq, ckb, kba, krow, pos, scal, operand, partial, trimmed,
                       bank_plan=None, appended_write=None, save_operands=False):
    batch, length, hidden = x.shape
    entries = krow.shape[1]
    dtype = _OPERANDS[operand] or scal.dtype
    empty = x.new_empty((0,), dtype=dtype)
    if save_operands:
        q = x.new_empty((batch, length, hidden), dtype=dtype)
        k = x.new_empty((batch, entries, hidden), dtype=dtype)
        v = x.new_empty((batch, entries, hidden), dtype=dtype)
        vn = x.new_empty((batch, entries, hidden), dtype=dtype)
    else:
        q = k = v = vn = empty
    return (
        x.new_empty((batch, length, hidden), dtype=dtype),
        x.new_empty((batch, 3, length), dtype=scal.dtype),
        q, k, v, vn,
    )


@torch.library.custom_op("dabsn::chunked_admitted_bank_read_backward", mutates_args=())
def _chunked_bank_backward_op(
    x: Tensor, w: Tensor, cq: Tensor, ckb: Tensor, kba: Tensor, krow: Tensor, pos: Tensor,
    scal: Tensor, lse: Tensor, saved_q: Tensor, saved_k: Tensor, saved_v: Tensor,
    saved_vn: Tensor, dout: Tensor, operand: int, partial: bool,
    bank_plan: Optional[List[int]] = None,
    tail_rows: int = 0,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    op = _OPERANDS[operand]
    B, S, H = w.shape
    if saved_k.numel() > 0:
        q, k, v, vn = saved_q, saved_k, saved_v, saved_vn
        ck = torch.gather(ckb, 1, krow.unsqueeze(-1).expand(-1, -1, 4))
        kb = torch.gather(kba, 1, krow)
        nrow = (krow + 1).clamp(max=S - 1)
    else:
        q, k, v, vn, ck, kb, nrow = _bank_operands(x, w, ckb, kba, krow, op)
    dq, dk, dv, dvn, dcq, dck, dkb, dscal, c_lo = _chunked_backward(
        q, k, v, vn, cq, ck, kb, pos, scal, lse, True, op, dout,
        grad_from_chunk=partial, bank_plan=bank_plan)
    # Drop full-bank operands before allocating the dense write gradient.
    del q, k, vn, ck, kb
    # Use the clamped normalization derivative on gradient-carrying columns.
    base = torch.float64 if x.dtype == torch.float64 else torch.float32
    cols = slice(c_lo, krow.shape[1])
    rows = krow[:, cols]

    # The fallback owns its operands (bound now), so freeing them below cannot
    # leave it reading deleted names.
    def reference(v=v, dk=dk, dv=dv):
        vr = (v[:, cols] if v.dtype == base else
              torch.gather(w, 1, rows.unsqueeze(-1).expand(-1, -1, H)).to(base))
        return _normalize_backward(x.to(base), dq), _normalize_backward(vr, dk) + dv

    if x.is_cuda and base == torch.float32:
        from .read_chunk_glue import bank_row_vjp
        dx, key_grad = bank_row_vjp(x, dq, w, rows, dk, dv, reference)
    else:
        dx, key_grad = reference()
    del v, dk, dv, reference
    next_rows = nrow[:, cols]
    def scatter():
        current, successor = rows, next_rows
        # Only the appended writes have a gradient edge. Discard history
        # in a sentinel row, keeping the successor of the last carried key.
        # Index the successor independently, including final-row clamping.
        if tail_rows:
            offset = S - tail_rows - 1
            current = (rows - offset).clamp_min_(0)
            successor = (next_rows - offset).clamp_min_(0)
        out = torch.zeros((B, tail_rows + 1 if tail_rows else S, H), device=w.device, dtype=base)
        out.scatter_add_(1, current.unsqueeze(-1).expand(-1, -1, H), key_grad)
        out.scatter_add_(1, successor.unsqueeze(-1).expand(-1, -1, H), dvn)
        return out[:, 1:] if tail_rows else out

    if tail_rows and w.is_cuda:
        from .read_chunk_glue import scatter_tail
        dw = scatter_tail(rows, key_grad, dvn, S, tail_rows, scatter)
    else:
        dw = scatter()
    dckb = torch.zeros_like(ckb).scatter_add_(1, krow.unsqueeze(-1).expand(-1, -1, 4), dck)
    dkba = torch.zeros_like(kba).scatter_add_(1, krow, dkb.to(kba.dtype))
    return dx.to(x.dtype), dw.to(w.dtype), dcq, dckb, dkba, dscal.to(scal.dtype)


@_chunked_bank_backward_op.register_fake
def _chunked_bank_backward_fake(x, w, cq, ckb, kba, krow, pos, scal, lse, saved_q, saved_k,
                                saved_v, saved_vn, dout, operand, partial,
                                bank_plan=None, tail_rows=0):
    if tail_rows:
        w = w[:, -tail_rows:]
    return tuple(tensor.new_empty(tensor.shape) for tensor in (x, w, cq, ckb, kba, scal))


def _chunked_bank_setup(ctx, inputs, output):
    _, lse, saved_q, saved_k, saved_v, saved_vn = output
    ctx.operand, ctx.partial, _, ctx.bank_plan, tail, _ = inputs[-6:]
    ctx.tail_rows = 0 if tail is None else tail.shape[1]
    ctx.mark_non_differentiable(lse, saved_q, saved_k, saved_v, saved_vn)
    ctx.save_for_backward(*inputs[:-6], lse, saved_q, saved_k, saved_v, saved_vn)


def _chunked_bank_grad(ctx, dout, *_):
    dx, dw, dcq, dckb, dkba, dscal = _chunked_bank_backward_op(
        *ctx.saved_tensors, dout, ctx.operand, ctx.partial, ctx.bank_plan, ctx.tail_rows
    )
    full, tail = (None, dw) if ctx.tail_rows else (dw, None)
    return dx, full, dcq, dckb, dkba, None, None, dscal, None, None, None, None, tail, None


_chunked_bank_op.register_autograd(_chunked_bank_grad, setup_context=_chunked_bank_setup)


def _single_bank_bounds(pos: Tensor, rows: int, partial: bool) -> tuple[int, int]:
    """Resolve visible width and backward start in one host transfer."""
    columns = torch.arange(pos.shape[1], device=pos.device, dtype=torch.int64)
    used = torch.where(pos < rows, columns + 1, 0).amax().clamp_min(1)
    if not partial:
        return int(used), 0
    # Same as searchsorted(suffix_min, -1, right=True) - 1 per lane.
    # Keep the last carried entry for its next-value gradient.
    start = torch.where(pos < 0, columns, 0).amax(dim=1).amin()
    width, first = torch.stack((used, start)).tolist()
    return width, first


def _bank_tile_plan(pos: Tensor, rows: int, partial: bool):
    """Pack the tiling and (visible end, gradient start) pairs once for both passes."""
    batch, width = pos.shape
    lanes, step = _blocks(batch, rows, width)
    if step == rows and lanes == batch:
        used, start = _single_bank_bounds(pos, rows, partial)
        return used, [batch, rows, used, start]
    if step == rows:
        # One reduction per lane lets us regroup after trimming without
        # another device synchronization, even when lane lengths differ.
        cols = torch.arange(width, device=pos.device, dtype=torch.int64)
        ends = torch.where(pos < rows, cols + 1, 0).amax(1).clamp_min(1)
        if partial:
            starts = torch.where(pos < 0, cols, 0).amax(1)
            ends, starts = torch.stack((ends, starts)).tolist()
        else:
            ends = ends.tolist()
            starts = [0] * batch
        used = max(ends)
        lanes, step = _blocks(batch, rows, used)
        plan = [lanes, step]
        for b in range(0, batch, lanes):
            hi = min(used, (max(ends[b:b + lanes]) + 7) & ~7)
            plan.extend((hi, min(starts[b:b + lanes])))
        return used, plan
    # Query splitting depends on the trimmed width. Resolve the width
    # first, then share the per-query causal cutoffs with backward.
    used, _ = _single_bank_bounds(pos, rows, False)
    plan = list(_blocks(batch, rows, used))
    for *_, hi, lo in _block_ranges(batch, rows, used, pos[:, :used], True, partial, True):
        plan.extend((hi, lo))
    return used, plan


def admitted_three_way_read_chunked_bank(
    expression: Tensor,
    bank_write: Tensor,
    query_cocktail: Tensor,
    bank_cocktail: Tensor,
    bank_key_admission: Tensor,
    scale: Tensor,
    bank_idx: Tensor,
    bank_pos: Tensor,
    bank_valid: Tensor,
    *,
    short_gain: Tensor,
    pad_gain: Tensor,
    induct_gain: Tensor,
    cocktail_gain: Tensor,
    grad_from_chunk: bool = False,
    appended_write: Tensor | None = None,
) -> Tensor:
    """Seq read of query rows against a raw bank (the fused bank op's ABI).

    ``bank_pos`` are positions relative to query row 0 (carried entries are
    negative). ``grad_from_chunk``: only entries at relative position >= 0 (and
    the one before) carry key/value gradient -- the online chunk's own rows.

    Inference with few query rows (decode, carried-memory queries) reads the
    bank in place (``read_decode``) instead of materializing its operands."""
    tensors = (expression, bank_write, query_cocktail, bank_cocktail, bank_key_admission, scale,
               short_gain, pad_gain, induct_gain, cocktail_gain)
    if not (torch.is_grad_enabled() and any(t.requires_grad for t in tensors)):
        from .read_decode import admitted_three_way_read_decode, decode_read_supported

        if expression.dtype != torch.float64 and decode_read_supported(expression, bank_write):
            return admitted_three_way_read_decode(
                expression, bank_write, query_cocktail, bank_cocktail, bank_key_admission,
                scale, bank_idx, bank_pos, bank_valid, short_gain=short_gain,
                pad_gain=pad_gain, induct_gain=induct_gain, cocktail_gain=cocktail_gain)
    f32 = torch.float64 if expression.dtype == torch.float64 else torch.float32
    op = _operand_dtype(expression) if expression.is_cuda else None
    pos = torch.where(bank_valid, bank_pos, torch.full_like(bank_pos, _INVALID))
    # Eager decoding and online training can skip gathering the unused tail.
    # Compiled and captured graphs keep fixed tensor shapes and mask it.
    trimmed = (
        pos.is_cuda and not torch.compiler.is_compiling()
        and not torch.cuda.is_current_stream_capturing() and pos.shape[1] > 1
    )
    bank_plan = None
    if trimmed:
        used, bank_plan = _bank_tile_plan(pos, expression.shape[1], grad_from_chunk)
        bank_idx, pos = bank_idx[:, :used], pos[:, :used]
    scal = torch.cat([t.reshape(1).to(f32) for t in (scale, short_gain, pad_gain,
                                                     induct_gain, cocktail_gain)])
    # Only the growing online bank has this exact detached-prefix + write
    # structure. Static banks and arbitrary query banks use the general VJP.
    if (appended_write is not None and grad_from_chunk and trimmed
            and appended_write.shape == expression.shape
            and appended_write.dtype == bank_write.dtype
            and 0 < appended_write.shape[1] < bank_write.shape[1]):
        bank_write = bank_write.detach()
    else:
        appended_write = None
    save_ops = _should_save_bank_operands(expression, bank_idx, op)
    out, *_ = _chunked_bank_op(
        expression, bank_write, query_cocktail.to(f32).contiguous(),
        bank_cocktail.to(f32).contiguous(), bank_key_admission.to(f32).contiguous(),
        bank_idx.contiguous(), pos.contiguous(), scal, _OPERANDS.index(op), bool(grad_from_chunk),
        trimmed, bank_plan, appended_write, save_ops,
    )
    return out.to(expression.dtype)


def admitted_three_way_read_chunked(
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
    short_gain: Tensor,
    pad_gain: Tensor,
    induct_gain: Tensor,
    cocktail_gain: Tensor,
) -> Tensor:
    """Compact-read ABI (normalized query and keys, gathered bank).

    FP32 operands use cuBLAS; under CUDA autocast (or 16-bit inputs) the GEMM
    operands are 16-bit with FP32 accumulation and FP32 results (``bmm16``),
    the same operand contract as the fused kernels. Cocktail, bias, softmax and
    accumulators are FP32 in both."""
    if mode not in {"seq", "field"}:
        raise ValueError("chunked admitted-read mode must be 'seq' or 'field'")
    acc_dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    op = _operand_dtype(query) if query.is_cuda else None
    dt = acc_dtype if op is None else op
    pos = torch.where(bank_valid, bank_idx, torch.full_like(bank_idx, _INVALID))
    scal = torch.cat([t.reshape(1).to(acc_dtype) for t in (scale, short_gain, pad_gain,
                                                           induct_gain, cocktail_gain)])
    out, _ = _chunked_read_op(
        query.to(dt).contiguous(),
        bank_keys.to(dt).contiguous(),
        bank_writes.to(dt).contiguous(),
        next_writes.to(dt).contiguous(),
        cocktail.to(acc_dtype).contiguous(),
        bank_cocktail.to(acc_dtype).contiguous(),
        (bank_key_bias.to(acc_dtype) + bank_admission.to(acc_dtype)).contiguous(),
        pos.contiguous(),
        scal,
        mode == "seq",
    )
    return out.to(query.dtype)


__all__ = [
    "admitted_three_way_read_chunked",
    "admitted_three_way_read_chunked_bank",
    "admitted_three_way_read_chunked_tokens",
    "chunked_read_supported",
    "chunked_tokens_supported",
]
