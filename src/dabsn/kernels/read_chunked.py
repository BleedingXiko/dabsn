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

import torch
import torch.nn.functional as F
from torch import Tensor

_INVALID = 1 << 30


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
                  seq: bool = False, grad_from_chunk: bool = False, trimmed: bool = False):
    """Blocks (b0, b1, t0, t1, n_hi): lanes b0:b1, query rows t0:t1, and the bank
    columns 0:n_hi that any of those rows can see.

    Seq mode bounds the columns causally with the fused kernels' rule (suffix
    minimum of positions + searchsorted, exact for any bank order), resolved in
    ONE host sync per call. Skipping them changes nothing: an entry no row can
    see has zero weight. While a CUDA graph is capturing, every block takes the
    full width. ``trimmed``: the caller already cut the bank to the last entry
    any row can see, so a single block's bound is the whole width (no sync)."""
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
        n_hi = bank if bounds is None else max(1, int(bounds[b0 // lanes][t0 // step]))
        c_lo = 0 if grad_lo is None else min(int(grad_lo[b0 // lanes]), n_hi)
        yield b0, min(batch, b0 + lanes), t0, min(rows, t0 + step), n_hi, c_lo


_EXPLICIT = ("DABSN_READ_CHUNKED_MIN_H", "DABSN_READ_CHUNKED16_MIN_H", "DABSN_READ_CHUNKED_MIN_PAIRS",
             "DABSN_READ_CHUNKED_STARVED_BANK", "DABSN_READ_CHUNKED_FEW_ROWS",
             "DABSN_READ_DECODE16_MAX_LANE_ROWS")


def _measured_route(query: Tensor, bank_keys: Tensor, abi: str) -> bool | None:
    """Autotuned choice between the fused flash read and the chunked read for
    this shape bucket (``kernels.autotune``); None when not measurable/cached
    or when explicit route thresholds are set."""
    from . import autotune

    if any(name in os.environ for name in _EXPLICIT):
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
    prec = str(op) if op is not None else torch.get_float32_matmul_precision()
    # The token ABI's chunked candidate is the raw-row read (v2) unless the
    # normalized ABI is forced; each times differently, so each has its own key.
    version = "2" if abi == "token" and os.environ.get("DABSN_READ_CHUNKED_RAW", "1") == "1" else ""
    key = (f"read{version}|{abi}|grad{int(grad)}|{prec}|H{H}|B{autotune.bucket(B)}"
           f"|T{autotune.bucket(T)}|N{autotune.bucket(N)}")
    device = query.device
    hit = autotune.cached(key, device)
    if hit is None and autotune.measurable(device):
        hit = autotune.choose(key, device, _read_candidates(B, T, N, H, abi, grad, op, device))
    return None if hit is None else hit == "chunked"


def _read_candidates(B, T, N, H, abi, grad, op, device):
    """Synthetic inputs at this shape (all entries admitted: the read's worst
    case) and a runner per backend (forward, plus backward when ``grad``)."""
    g = torch.Generator(device="cuda").manual_seed(0)
    dt = torch.float32

    def make(*shape, normalize=False):
        t = torch.randn(*shape, device=device, dtype=dt, generator=g)
        return F.normalize(t, dim=-1) if normalize else t

    gains = dict(short_gain=torch.tensor([1.0], device=device),
                 pad_gain=torch.tensor([0.7], device=device),
                 induct_gain=torch.tensor([0.3], device=device),
                 cocktail_gain=torch.tensor([0.9], device=device))
    scale = torch.tensor([4.0], device=device)
    ctx = ((lambda: torch.autocast("cuda", dtype=op)) if op is not None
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
        valid = torch.ones(B, N, dtype=torch.bool, device=device)
        return {
            "flash": runner(lambda x_, w_: admitted_three_way_read_bank(
                x_, w_, cq, ck, kba, scale, idx, pos, valid, **gains), [x, w]),
            "chunked": runner(lambda x_, w_: admitted_three_way_read_chunked_bank(
                x_, w_, cq, ck, kba, scale, idx, pos, valid, **gains), [x, w]),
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
                x_, w_, cock, kba, scale, idx, valid, mode="seq", **gains)
        rows = idx.unsqueeze(-1).expand(-1, -1, H)
        values = torch.gather(w_, 1, rows)
        nxt = torch.gather(w_, 1, (idx + 1).clamp(max=T - 1).unsqueeze(-1).expand_as(rows))
        ck = torch.gather(cock, 1, idx.unsqueeze(-1).expand(-1, -1, 4))
        kb = torch.gather(kba, 1, idx)
        return admitted_three_way_read_chunked(
            F.normalize(x_, dim=-1), F.normalize(values, dim=-1), values, nxt, cock, ck, kb,
            torch.zeros_like(kb), scale, idx, valid, mode="seq", **gains)

    return {
        "flash": runner(lambda x_, w_: admitted_three_way_read_tokens(
            x_, w_, cock, kba, scale, idx, valid, mode="seq", **gains), [x, w]),
        "chunked": runner(chunked, [x, w]),
    }


def chunked_read_supported(query: Tensor, bank_keys: Tensor, abi: str = "token") -> bool:
    """FP32 operands, CUDA, wide H (precision-dependent) and enough pairs."""
    if os.environ.get("DABSN_READ_CHUNKED", "1") != "1":
        return False
    if not (query.is_cuda and query.dim() == 3 and bank_keys.dim() == 3):
        return False
    if torch.compiler.is_compiling():
        return False
    op = _operand_dtype(query)
    if op is None and query.dtype != torch.float32:
        return False
    if op == torch.bfloat16:
        from ._arch import bf16_kernels_supported

        if not bf16_kernels_supported(query.device):
            return False
    if op is not None and os.environ.get("DABSN_READ_CHUNKED16", "1") != "1":
        return False
    measured = _measured_route(query, bank_keys, abi)
    if measured is not None:
        return measured
    H = int(query.shape[-1])
    if _occupancy_starved(query, bank_keys):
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
        min_pairs = int(os.environ.get("DABSN_READ_CHUNKED_MIN_PAIRS", str(1 << 20)))
        rows, bank = int(query.shape[1]), int(bank_keys.shape[1])
        pairs = int(query.shape[0]) * rows * bank
        if H < min_h16 or pairs < min_pairs:
            return False
        lane = rows * bank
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
    min_pairs = int(os.environ.get("DABSN_READ_CHUNKED_MIN_PAIRS", str(1 << 20)))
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


def _chunked_forward(q, k, v, vn, cq, ck, kb, pos, scal, seq: bool, op, trimmed: bool = False,
                     norms=None):
    """``norms``: optional (query inverse norms [B, T], key inverse norms
    [B, N]) for raw (unnormalized) ``q``/``k`` rows -- the scores are then
    ``(q . k) / (|q| |k|)``, F.normalize folded into the score block."""
    B, T, H = q.shape
    N = k.shape[1]
    scale, sg, pg, ig, cg = (scal[i] for i in range(5))
    acc_dtype = torch.float32 if op is not None else q.dtype
    out = torch.empty_like(q)
    lse = torch.empty((B, 3, T), device=q.device, dtype=acc_dtype)
    fused = _glue(q, kb, cq, ck, scal)
    for b0, b1, t0, t1, n_hi, _ in _block_ranges(B, T, N, pos, seq, trimmed=trimmed):
        bs, cs = slice(b0, b1), slice(0, n_hi)
        raw = _mm(q[bs, t0:t1], k[bs, cs].transpose(1, 2), op)
        if norms is not None:
            raw.mul_(norms[0][bs, t0:t1].unsqueeze(-1)).mul_(norms[1][bs, cs].unsqueeze(1))
        if fused:
            from .read_chunk_glue import forward_glue

            wsp, wi, lse_b = forward_glue(raw, kb[bs, cs], cq[bs, t0:t1], ck[bs, cs],
                                          pos[bs, cs], scal, t0, T, seq, out_dtype=op)
            block = _mm(wi, vn[bs, cs], op)
            _mm(wsp, v[bs, cs], op, out=block, acc=True)
            out[bs, t0:t1] = block
            lse[bs, :, t0:t1] = lse_b
            continue
        s = raw * scale + kb[bs, cs].unsqueeze(1)
        p = s + cg * _bmm32(cq[bs, t0:t1], ck[bs, cs].transpose(1, 2))
        allow, induct = _masks(pos[bs, cs], t0, t1 - t0, T, seq)
        w_s, lse_s = _softmax_lse(s, allow)
        w_p, lse_p = _softmax_lse(p, allow)
        w_i, lse_i = _softmax_lse(s, induct)
        block = _mm(ig * w_i, vn[bs, cs], op)
        _mm(sg * w_s + pg * w_p, v[bs, cs], op, out=block, acc=True)
        out[bs, t0:t1] = block
        lse[bs, 0, t0:t1] = lse_s
        lse[bs, 1, t0:t1] = lse_p
        lse[bs, 2, t0:t1] = lse_i
    return out, lse


def _chunked_backward(q, k, v, vn, cq, ck, kb, pos, scal, lse, seq: bool, op, dout,
                      grad_from_chunk: bool = False, raw_rows=None):
    """Gradients w.r.t. (normalized q, normalized k, v, vn, cq, ck, kb, scal).

    ``grad_from_chunk``: key/value/next-value gradients only for columns from
    the first current-chunk entry (minus one); returns that column start too.

    ``raw_rows``: (x, query inverse norms, query norm-derivative coefficients,
    key inverse norms) when ``q``/``k`` are raw rows (``_chunked_forward``'s
    ``norms``). ``dq`` is then the gradient w.r.t. the raw query rows ``x``
    (F.normalize's backward in closed form); ``dk`` is returned with the key
    inverse norms applied but without the key norm term, and the per-key
    score sums that term needs are returned in place of the column start."""
    B, T, H = q.shape
    N = k.shape[1]
    scale, sg, pg, ig, cg = (scal[i] for i in range(5))
    acc_dtype = lse.dtype
    dout = dout.to(q.dtype).contiguous()
    dq = torch.empty((B, T, H), device=q.device, dtype=acc_dtype)
    dcq = torch.empty_like(cq)
    dk = torch.zeros((B, N, H), device=q.device, dtype=acc_dtype)
    dv = torch.zeros_like(dk)
    dvn = torch.zeros_like(dk)
    dck = torch.zeros_like(ck)
    dkb = torch.zeros_like(kb)
    dscal = torch.zeros(5, device=q.device, dtype=acc_dtype)
    c_min = N
    fused = _glue(q, kb, cq, ck, scal)
    if raw_rows is not None:
        x, qs, qc, ks = raw_rows
        col = torch.zeros((B, N), device=q.device, dtype=acc_dtype)
    for b0, b1, t0, t1, n_hi, c_lo in _block_ranges(B, T, N, pos, seq, grad_from_chunk):
        c_min = min(c_min, c_lo)
        bs, cs = slice(b0, b1), slice(0, n_hi)
        qb, cqb, dob = q[bs, t0:t1], cq[bs, t0:t1], dout[bs, t0:t1]
        raw = _mm(qb, k[bs, cs].transpose(1, 2), op)
        if raw_rows is not None:
            qs_b, ks_b = qs[bs, t0:t1].unsqueeze(-1), ks[bs, cs].unsqueeze(1)
            raw.mul_(qs_b).mul_(ks_b)
            u = _mm(dob, v[bs, cs].transpose(1, 2), op)
            un = _mm(dob, vn[bs, cs].transpose(1, 2), op)
            if fused:
                from .read_chunk_glue import backward_glue

                g, gp, wsp, wi, rows = backward_glue(
                    raw, u, un, kb[bs, cs], cqb, ck[bs, cs], pos[bs, cs], scal,
                    lse[bs, :, t0:t1], t0, T, seq, out_dtype=op)
                r = rows[:, 3]
                dcq[bs, t0:t1] = rows[:, 5:9].transpose(1, 2)
                sums = rows[:, 0:5].sum((0, 2))
                dscal += torch.stack((sums[3], sums[0], sums[1], sums[2], sums[4]))
            else:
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
            dxa = _mm(g * ks_b, k[bs, cs], op)
            dq[bs, t0:t1] = torch.addcmul(dxa * (qs_b * scale), x[bs, t0:t1],
                                          (qc[bs, t0:t1] * r * -scale).unsqueeze(-1))
            del dxa
            if c_lo < n_hi:
                gs = slice(c_lo, n_hi)
                _mm((g * qs_b)[:, :, gs].transpose(1, 2), qb, op, out=dk[bs, gs], acc=True)
                _mm(wsp[:, :, gs].transpose(1, 2), dob, op, out=dv[bs, gs], acc=True)
                _mm(wi[:, :, gs].transpose(1, 2), dob, op, out=dvn[bs, gs], acc=True)
                col[bs, gs] += (g[:, :, gs] * raw[:, :, gs]).sum(1)
            dkb[bs, cs] += g.sum(1)
            _bmm32(gp.transpose(1, 2), cqb, out=dck[bs, cs])
            continue
        if fused:
            from .read_chunk_glue import backward_glue

            u = _mm(dob, v[bs, cs].transpose(1, 2), op)
            un = _mm(dob, vn[bs, cs].transpose(1, 2), op)
            g, gp, wsp, wi, rows = backward_glue(
                raw, u, un, kb[bs, cs], cqb, ck[bs, cs], pos[bs, cs], scal,
                lse[bs, :, t0:t1], t0, T, seq, out_dtype=op)
            del u, un
            dq[bs, t0:t1] = _mm(g, k[bs, cs], op) * scale
            if c_lo < n_hi:
                gs = slice(c_lo, n_hi)
                _mm(g[:, :, gs].transpose(1, 2), qb, op, out=dk[bs, gs], acc=True)
                _mm(wsp[:, :, gs].transpose(1, 2), dob, op, out=dv[bs, gs], acc=True)
                _mm(wi[:, :, gs].transpose(1, 2), dob, op, out=dvn[bs, gs], acc=True)
            dkb[bs, cs] += g.sum(1)
            dcq[bs, t0:t1] = rows[:, 5:9].transpose(1, 2)
            _bmm32(gp.transpose(1, 2), cqb, out=dck[bs, cs])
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
            gs = slice(c_lo, n_hi)
            local = slice(c_lo, n_hi)
            _mm(g[:, :, local].transpose(1, 2), qb, op, out=dk[bs, gs], acc=True)
            _mm((sg * w_s + pg * w_p)[:, :, local].transpose(1, 2), dob, op, out=dv[bs, gs],
                acc=True)
            _mm((ig * w_i)[:, :, local].transpose(1, 2), dob, op, out=dvn[bs, gs], acc=True)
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
        dk.mul_(ks.unsqueeze(-1) * scale)
        return dq, dk, dv, dvn, dcq, dck, dkb, dscal, col
    dk.mul_(scale)
    return dq, dk, dv, dvn, dcq, dck, dkb, dscal, (c_min if grad_from_chunk else 0)


class _ChunkedRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, vn, cq, ck, kb, pos, scal, seq: bool, op=None):
        out, lse = _chunked_forward(q, k, v, vn, cq, ck, kb, pos, scal, seq, op)
        ctx.save_for_backward(q, k, v, vn, cq, ck, kb, pos, scal, lse)
        ctx.seq = bool(seq)
        ctx.op = op
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, vn, cq, ck, kb, pos, scal, lse = ctx.saved_tensors
        dq, dk, dv, dvn, dcq, dck, dkb, dscal, _ = _chunked_backward(
            q, k, v, vn, cq, ck, kb, pos, scal, lse, ctx.seq, ctx.op, dout)
        return (dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dvn.to(vn.dtype), dcq, dck, dkb,
                None, dscal.to(scal.dtype), None, None)


def _inverse_norms(t: Tensor, eps: float = 1e-12) -> tuple[Tensor, Tensor]:
    """F.normalize in closed form: per-row ``1 / max(|t|, eps)``, and the
    coefficient of its derivative's norm term (``1 / |t|^2`` where the norm is
    not clamped, else 0)."""
    n = torch.linalg.vector_norm(t, dim=-1, dtype=torch.float32)
    inv = 1.0 / n.clamp_min(eps)
    return inv, torch.where(n >= eps, inv * inv, torch.zeros_like(inv))


class _ChunkedTokenRead(torch.autograd.Function):
    """Chunked read of the sequence's own admitted rows, addressed by index
    (the fused token op's ABI): raw query rows ``x`` and raw write rows ``w``.

    Normalization is folded into the score block (``(x . w) / (|x| |w|)``) and
    its backward is the closed form of F.normalize's, so no normalized query,
    normalized key, or separate key and value copies exist; keys and values
    are the same gathered rows. Gradients reach ``x`` and ``w`` directly."""

    @staticmethod
    def forward(ctx, x, w, cock, kba, idx, pos, scal, seq: bool, op):
        T = w.shape[1]
        dt = op if op is not None else w.dtype
        qs, qc = _inverse_norms(x)
        ws, wc = _inverse_norms(w)
        q = x.to(dt).contiguous()
        wq = w.to(dt)
        rows = idx.unsqueeze(-1).expand(-1, -1, w.shape[-1])
        nrow = (idx + 1).clamp(max=T - 1)
        k = torch.gather(wq, 1, rows)
        vn = torch.gather(wq, 1, nrow.unsqueeze(-1).expand_as(rows))
        del wq
        ks, kc = torch.gather(ws, 1, idx), torch.gather(wc, 1, idx)
        ck = torch.gather(cock, 1, idx.unsqueeze(-1).expand(-1, -1, 4))
        kb = torch.gather(kba, 1, idx)
        out, lse = _chunked_forward(q, k, k, vn, cock, ck, kb, pos, scal, seq, op,
                                    norms=(qs, ks))
        ctx.save_for_backward(x, w, q, k, vn, cock, kba, idx, pos, scal, lse, qs, qc, ks, kc)
        ctx.seq = bool(seq)
        ctx.op = op
        return out

    @staticmethod
    def backward(ctx, dout):
        x, w, q, k, vn, cock, kba, idx, pos, scal, lse, qs, qc, ks, kc = ctx.saved_tensors
        B, T, H = w.shape
        idx4 = idx.unsqueeze(-1).expand(-1, -1, 4)
        ck = torch.gather(cock, 1, idx4)
        kb = torch.gather(kba, 1, idx)
        dx, dk, dv, dvn, dcq, dck, dkb, dscal, col = _chunked_backward(
            q, k, k, vn, cock, ck, kb, pos, scal, lse, ctx.seq, ctx.op, dout,
            raw_rows=(x, qs, qc, ks))
        # Key rows: the norm term of F.normalize's derivative, then the value
        # gradient of the same rows.
        rows = idx.unsqueeze(-1).expand(-1, -1, H)
        wk = torch.gather(w, 1, rows).to(dk.dtype)
        dk.addcmul_(wk, (kc * col * -scal[0]).unsqueeze(-1))
        del wk
        dk.add_(dv)
        del dv
        dw = torch.zeros((B, T, H), device=w.device, dtype=dk.dtype)
        # Admitted rows are distinct within a lane (a slice of a permutation).
        dw.scatter_(1, rows, dk)
        del dk
        dw.scatter_add_(1, (idx + 1).clamp(max=T - 1).unsqueeze(-1).expand_as(rows), dvn)
        dcock = dcq.scatter_add_(1, idx4, dck)
        dkba = torch.zeros_like(kba).scatter_(1, idx, dkb.to(kba.dtype))
        return (dx.to(x.dtype), dw.to(w.dtype), dcock, dkba, None, None,
                dscal.to(scal.dtype), None, None)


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
    return _ChunkedTokenRead.apply(
        expression, write, cocktail.to(f32).contiguous(), key_admission.to(f32).contiguous(),
        bank_idx.contiguous(), pos.contiguous(), scal, mode == "seq", op,
    ).to(expression.dtype)


def chunked_tokens_supported(expression: Tensor, write: Tensor) -> bool:
    """The raw-row chunked read applies where the chunked read is selected,
    except FP16 operands (raw rows are not range-safe in FP16; the normalized
    ABI is used there). ``DABSN_READ_CHUNKED_RAW=0`` keeps the normalized ABI."""
    if os.environ.get("DABSN_READ_CHUNKED_RAW", "1") != "1":
        return False
    if _operand_dtype(expression) == torch.float16 or expression.dtype == torch.float64:
        return False
    return chunked_read_supported(expression, write)


def _bank_operands(x, w, ckb, kba, krow, op):
    """Normalized query, and the bank gathered by row: keys, values, next values,
    cocktail, bias+admission (the compact ABI's operands, built inside)."""
    S = w.shape[1]
    base = torch.float64 if x.dtype == torch.float64 else torch.float32
    dt = base if op is None else op
    q = F.normalize(x.to(base), dim=-1).to(dt)
    rows = krow.unsqueeze(-1).expand(-1, -1, w.shape[-1])
    v = torch.gather(w, 1, rows)
    k = F.normalize(v.to(base), dim=-1).to(dt)
    nrow = (krow + 1).clamp(max=S - 1)
    vn = torch.gather(w, 1, nrow.unsqueeze(-1).expand_as(rows))
    ck = torch.gather(ckb, 1, krow.unsqueeze(-1).expand(-1, -1, 4))
    kb = torch.gather(kba, 1, krow)
    return q, k, v.to(dt), vn.to(dt), ck, kb, nrow


class _ChunkedBankRead(torch.autograd.Function):
    """Chunked read of query rows against a raw bank addressed by row index.

    No gathered or normalized bank copy is kept for autograd, and with
    ``partial`` the key/value gradients are formed only for the current chunk's
    entries (relative position >= 0) -- carried rows are detached."""

    @staticmethod
    def forward(ctx, x, w, cq, ckb, kba, krow, pos, scal, op, partial: bool):
        # Entries past the last one any query row can see (non-admitted tail,
        # unfilled fixed-bank slots) are never gathered: one host sync, skipped
        # while a CUDA graph captures (full width there).
        trimmed = False
        if pos.is_cuda and not torch.cuda.is_current_stream_capturing() and pos.shape[1] > 1:
            suffix = pos.flip(1).cummin(1).values.flip(1)
            last = torch.full((pos.shape[0], 1), x.shape[1] - 1, device=pos.device,
                              dtype=suffix.dtype)
            used = max(1, int(torch.searchsorted(suffix.contiguous(), last, right=True).max()))
            krow, pos = krow[:, :used].contiguous(), pos[:, :used].contiguous()
            trimmed = True
        q, k, v, vn, ck, kb, _ = _bank_operands(x, w, ckb, kba, krow, op)
        out, lse = _chunked_forward(q, k, v, vn, cq, ck, kb, pos, scal, True, op, trimmed)
        ctx.save_for_backward(x, w, cq, ckb, kba, krow, pos, scal, lse)
        ctx.op = op
        ctx.partial = bool(partial)
        return out

    @staticmethod
    def backward(ctx, dout):
        x, w, cq, ckb, kba, krow, pos, scal, lse = ctx.saved_tensors
        op = ctx.op
        B, S, H = w.shape
        q, k, v, vn, ck, kb, nrow = _bank_operands(x, w, ckb, kba, krow, op)
        dq, dk, dv, dvn, dcq, dck, dkb, dscal, c_lo = _chunked_backward(
            q, k, v, vn, cq, ck, kb, pos, scal, lse, True, op, dout,
            grad_from_chunk=ctx.partial)
        # Normalization backward via autograd on the exact forward ops; keys
        # only over the gradient-carrying columns.
        base = torch.float64 if x.dtype == torch.float64 else torch.float32
        with torch.enable_grad():
            xr = x.detach().to(base).requires_grad_()
            (dx,) = torch.autograd.grad(F.normalize(xr, dim=-1), xr, dq)
            cols = slice(c_lo, krow.shape[1])
            rows = krow[:, cols]
            vr = torch.gather(w.detach(), 1, rows.unsqueeze(-1).expand(-1, -1, H)).to(base)
            vr.requires_grad_()
            (dk_raw,) = torch.autograd.grad(F.normalize(vr, dim=-1), vr, dk[:, cols])
        dw = torch.zeros((B, S, H), device=w.device, dtype=base)
        dw.scatter_add_(1, rows.unsqueeze(-1).expand(-1, -1, H), dk_raw + dv[:, cols])
        dw.scatter_add_(1, nrow[:, cols].unsqueeze(-1).expand(-1, -1, H), dvn[:, cols])
        dckb = torch.zeros_like(ckb).scatter_add_(1, krow.unsqueeze(-1).expand(-1, -1, 4), dck)
        dkba = torch.zeros_like(kba).scatter_add_(1, krow, dkb.to(kba.dtype))
        return (dx.to(x.dtype), dw.to(w.dtype), dcq, dckb, dkba, None, None,
                dscal.to(scal.dtype), None, None)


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
    scal = torch.cat([t.reshape(1).to(f32) for t in (scale, short_gain, pad_gain,
                                                     induct_gain, cocktail_gain)])
    return _ChunkedBankRead.apply(
        expression, bank_write, query_cocktail.to(f32).contiguous(),
        bank_cocktail.to(f32).contiguous(), bank_key_admission.to(f32).contiguous(),
        bank_idx.contiguous(), pos.contiguous(), scal, op, bool(grad_from_chunk),
    ).to(expression.dtype)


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
    f32 = torch.float32
    op = _operand_dtype(query) if query.is_cuda else None
    dt = f32 if op is None else op
    pos = torch.where(bank_valid, bank_idx, torch.full_like(bank_idx, _INVALID))
    scal = torch.cat([t.reshape(1).to(f32) for t in (scale, short_gain, pad_gain,
                                                     induct_gain, cocktail_gain)])
    return _ChunkedRead.apply(
        query.to(dt).contiguous(),
        bank_keys.to(dt).contiguous(),
        bank_writes.to(dt).contiguous(),
        next_writes.to(dt).contiguous(),
        cocktail.to(f32).contiguous(),
        bank_cocktail.to(f32).contiguous(),
        (bank_key_bias.to(f32) + bank_admission.to(f32)).contiguous(),
        pos.contiguous(),
        scal,
        mode == "seq",
        op,
    ).to(query.dtype)


__all__ = [
    "admitted_three_way_read_chunked",
    "admitted_three_way_read_chunked_bank",
    "admitted_three_way_read_chunked_tokens",
    "chunked_read_supported",
    "chunked_tokens_supported",
]
