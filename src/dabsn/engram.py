"""Hashed n-gram memory with a context gate for DABSN sequence models."""

from __future__ import annotations

from itertools import accumulate

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import EngramConfig

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


_MASK32 = (1 << 32) - 1
_HASH_PRIME = 16777619
_MIX_PRIME = 668265263


if triton is not None:

    @triton.jit
    def _hash_suffixes(IDS, PREFIX, MAP, ORDERS, SEEDS, SIZES, OFFSETS, OUT,
                       B, T, V, stride_b, stride_t,
                       HISTORY: tl.constexpr, TABLES: tl.constexpr, BLOCK: tl.constexpr,
                       HASH_PRIME: tl.constexpr, MIX_PRIME: tl.constexpr):
        item = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        row = item // TABLES
        b, t = row // T, row % T
        table = item % TABLES
        active = b < B
        order = tl.load(ORDERS + table)
        value = tl.load(SEEDS + table).to(tl.uint32)
        valid = active
        for lag in tl.static_range(HISTORY + 1):
            pos = t - lag
            use = active & (lag < order)
            current = tl.load(IDS + b * stride_b + pos * stride_t, use & (pos >= 0), -1)
            prior = tl.load(PREFIX + b * HISTORY + HISTORY + pos, use & (pos < 0), -1)
            code = tl.where(pos >= 0, current, prior) + 1
            in_range = (code >= 0) & (code <= V)
            token = tl.load(MAP + code, use & in_range, 0).to(tl.uint32)
            valid = valid & (~use | in_range)
            value = tl.where(lag < order, (value ^ token) * HASH_PRIME, value).to(tl.uint32)
        value = ((value ^ (value >> 16)) * MIX_PRIME).to(tl.uint32)
        value = value ^ (value >> 15)
        size = tl.load(SIZES + table)
        offset = tl.load(OFFSETS + table)
        address = offset + value.to(tl.int64) % size
        tl.store(OUT + item, tl.where(valid, address, -1), active)


def _hash_rows_torch(ids, suffix, token_map, orders, seeds, sizes, offsets):
    history = suffix.shape[1]
    length = ids.shape[1]
    source = torch.cat((suffix, ids), dim=1)
    source = token_map.index_select(0, source.flatten() + 1).view_as(source)
    value = seeds
    for lag in range(history + 1):
        tokens = source[:, history - lag:history - lag + length, None]
        mixed = ((value ^ tokens) * _HASH_PRIME) & _MASK32
        value = torch.where(lag < orders, mixed, value)
    value = ((value ^ (value >> 16)) * _MIX_PRIME) & _MASK32
    return offsets + ((value ^ (value >> 15)) % sizes)


@torch.library.custom_op("dabsn::engram_hash_rows", mutates_args=())
def _hash_rows(ids: Tensor, suffix: Tensor, token_map: Tensor, orders: Tensor,
               seeds: Tensor, sizes: Tensor, offsets: Tensor) -> Tensor:
    if not ids.is_cuda or triton is None:
        return _hash_rows_torch(ids, suffix, token_map, orders, seeds, sizes, offsets)
    batch, length = ids.shape
    tables = sizes.numel()
    result = ids.new_empty((batch, length, tables), dtype=torch.long)
    if result.numel():
        block = 128
        with torch.cuda.device(ids.device):
            _hash_suffixes[(triton.cdiv(result.numel(), block),)](
                ids, suffix, token_map, orders, seeds, sizes, offsets, result,
                batch, length, token_map.numel() - 1, *ids.stride(),
                HISTORY=suffix.shape[1], TABLES=tables, BLOCK=block,
                HASH_PRIME=_HASH_PRIME, MIX_PRIME=_MIX_PRIME,
            )
    return result


@_hash_rows.register_fake
def _hash_rows_fake(ids, suffix, token_map, orders, seeds, sizes, offsets):
    return ids.new_empty((*ids.shape, sizes.numel()), dtype=torch.long)


class _CapturedLookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, rows, slot):
        ctx.save_for_backward(rows)
        ctx.weight = weight
        ctx.slot = slot
        return F.embedding(rows, weight)

    @staticmethod
    def backward(ctx, gradient):
        from .kernels.capacity import stage_captured_row_gradient

        (rows,) = ctx.saved_tensors
        stage_captured_row_gradient(ctx.weight, ctx.slot, rows.reshape(-1),
                                    gradient.reshape(rows.numel(), ctx.weight.shape[-1]))
        return None, None, None


class DABSNEngram(nn.Module):
    """Retrieve local token patterns and gate their contribution to DABSN's output.

    The table and projections learn through the current loss. Only integer token
    IDs cross chunk boundaries, so the lookup adds no recurrent weight traces.
    """

    def __init__(self, vocab: int, hidden_dim: int, config: EngramConfig):
        super().__init__()
        self.config = config
        self.history_size = config.ngram_orders[-1] - 1
        self.vocab = int(vocab)
        if self.vocab < 1 or hidden_dim < 1:
            raise ValueError("Engram needs positive vocabulary and hidden dimensions")
        sizes = config.table_sizes
        lookup_dim = len(sizes) * config.embedding_dim
        self.table = nn.Embedding(sum(sizes), config.embedding_dim, sparse=True)
        self.query = nn.Linear(hidden_dim, config.gate_dim, bias=False)
        self.key_value = nn.Linear(lookup_dim, config.gate_dim + hidden_dim, bias=False)
        nn.init.normal_(self.table.weight, std=0.02)
        # Slot zero represents the padding token -1, outside the vocabulary.
        self.register_buffer("token_map", torch.arange(self.vocab + 1), persistent=True)
        orders = [order for order in config.ngram_orders for _ in range(config.heads_per_order)]
        seeds = [(2166136261 ^ ((config.seed + i + 1) * 2654435761)) & _MASK32
                 for i in range(len(sizes))]
        self.register_buffer("orders", torch.tensor(orders), persistent=False)
        self.register_buffer("seeds", torch.tensor(seeds), persistent=False)
        self.register_buffer("sizes", torch.tensor(sizes), persistent=False)
        self.register_buffer("offsets", torch.tensor(tuple(accumulate(sizes, initial=0))[:-1]),
                             persistent=False)

    @torch.no_grad()
    def set_token_map(self, mapping: Tensor) -> None:
        """Set an optional tokenizer-derived map from raw IDs to canonical IDs."""
        if mapping.shape != (self.vocab,) or mapping.dtype not in (torch.int32, torch.int64):
            raise ValueError("Engram token mapping must contain one integer per vocabulary token")
        if int(mapping.min()) < 0 or int(mapping.max()) >= self.vocab:
            raise ValueError("Engram canonical IDs must be within the vocabulary")
        self.token_map[1:].copy_(mapping.to(self.token_map) + 1)

    def initial_suffix(self, batch_size: int, *, device=None) -> Tensor:
        return torch.full((batch_size, self.history_size), -1, dtype=torch.long,
                          device=self.table.weight.device if device is None else device)

    def validate_suffix(self, suffix: Tensor | None, batch_size: int) -> None:
        if (not isinstance(suffix, Tensor) or suffix.dtype != torch.long
                or suffix.shape != (batch_size, self.history_size)):
            raise ValueError("Engram suffix must be a batch-leading int64 token history")

    def lookup(self, ids: Tensor, suffix: Tensor | None = None) -> Tensor:
        """Look up and concatenate one row from each n-gram table per token."""
        if ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Engram expects token IDs shaped [B, T]")
        if suffix is None:
            suffix = self.initial_suffix(ids.shape[0], device=ids.device)
        self.validate_suffix(suffix, ids.shape[0])
        if suffix.device != ids.device or self.token_map.device != ids.device:
            raise ValueError("Engram, token IDs and suffix must share a device")
        index = _hash_rows(ids, suffix.contiguous(), self.token_map, self.orders, self.seeds,
                           self.sizes, self.offsets)
        return self._gather(index).flatten(2)

    def _gather(self, index: Tensor) -> Tensor:
        partition = getattr(self, "_engram_partition", None)
        if partition is not None:
            from .capacity_distributed import lookup_partitioned_rows

            return lookup_partitioned_rows(self.table.weight, index, partition)
        from .kernels.capacity import reserve_captured_row_slot

        slot = reserve_captured_row_slot(self.table.weight) if torch.is_grad_enabled() else None
        return self.table(index) if slot is None else _CapturedLookup.apply(self.table.weight, index, slot)

    def advance_suffix(self, ids: Tensor, suffix: Tensor) -> Tensor:
        if ids.shape[1] >= self.history_size:
            tail = ids[:, -self.history_size:]
        else:
            tail = torch.cat((suffix[:, ids.shape[1]:], ids), dim=1)
        # A slice of a long sequence must not pin that sequence's allocation.
        return tail.to(torch.long).clone(memory_format=torch.contiguous_format)

    def forward(self, hidden: Tensor, ids: Tensor, suffix: Tensor | None = None) -> Tensor:
        if hidden.shape[:2] != ids.shape:
            raise ValueError("Engram context and IDs must share batch and sequence dimensions")
        key, value = self.key_value(self.lookup(ids, suffix)).split(
            (self.config.gate_dim, hidden.shape[-1]), dim=-1
        )
        query = self.query(hidden)
        dtype = torch.promote_types(query.dtype, torch.float32)
        gate_shape = (self.config.gate_dim,)
        query = F.rms_norm(query.to(dtype), gate_shape, eps=1e-6)
        key = F.rms_norm(key.to(dtype), gate_shape, eps=1e-6)
        gate = ((query * key).sum(dim=-1, keepdim=True) * self.config.gate_dim**-0.5).sigmoid()
        return hidden + (value.to(dtype) * gate).to(hidden.dtype)


__all__ = ["DABSNEngram"]
