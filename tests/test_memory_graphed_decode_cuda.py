"""CUDA-graphed decode vs eager token-by-token decode against carried memory.

The graph reads a fixed-capacity bank with the unfilled tail masked invalid;
eager reads the grown bank. Logits every step and the final carried memory must
agree to FP32 summation order. Negative control: a graph whose slot counter
does not advance (every token overwrites the same entry) must fail the bank
comparison.
"""

from __future__ import annotations

import pytest
import torch

import dabsn.memory as mem
from dabsn import DABSNSequenceLM

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

VOCAB = 97


@pytest.fixture(autouse=True)
def _cuda_backend():
    import dabsn.kernels as kernels
    from dabsn.kernels import capacity as capacity_kernels

    previous = (kernels._ACTIVE_BACKEND, capacity_kernels._BACKEND)
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    kernels._ACTIVE_BACKEND = "reference"
    kernels.enable("cuda")
    yield
    kernels._ACTIVE_BACKEND, capacity_kernels._BACKEND = previous
    torch.set_float32_matmul_precision(precision)


def _model(layers, capacity=None, **kw):
    torch.manual_seed(0)
    first = int(layers.split(",")[0].split(":")[1])
    return DABSNSequenceLM(VOCAB, first, len(layers.split(",")), layers=layers,
                           capacity=capacity, **kw).cuda().eval()


def _eager(model, prompt, tokens):
    with torch.no_grad():
        memory = mem.ingest(model, prompt)
        out = []
        for t in range(tokens.shape[1]):
            logits, memory = mem.forward_with_memory(model, tokens[:, t:t + 1], memory,
                                                     extend=True)
            out.append(logits)
    return torch.cat(out, 1), memory


def _graphed(model, prompt, tokens, capacity, *, stuck=False):
    with torch.no_grad():
        memory = mem.ingest(model, prompt)
    decoder = mem.make_graphed_decoder(model, memory, capacity=capacity)
    out = []
    for t in range(tokens.shape[1]):
        if stuck:
            decoder.filled.fill_(prompt.shape[1])
        out.append(decoder.step(tokens[:, t:t + 1]).clone())
    return torch.cat(out, 1), decoder.memory()


CONFIGS = [
    ("seq:64:64", None, {}),
    ("seq:64:64,seq:64:32", None, {"residual": True}),
    ("seq:64:64", {"enabled": True, "mode": "sparse", "size": 64, "active_units": 8}, {}),
    ("seq:512:512", None, {}),  # wide: the in-place decode read
]


@pytest.mark.parametrize("layers,capacity,kw", CONFIGS)
@pytest.mark.parametrize("batch,prompt_len", [(1, 40), (3, 1100)])
def test_graphed_decode_matches_eager(layers, capacity, kw, batch, prompt_len):
    model = _model(layers, capacity, **kw)
    g = torch.Generator().manual_seed(1)
    prompt = torch.randint(0, VOCAB, (batch, prompt_len), generator=g).cuda()
    tokens = torch.randint(0, VOCAB, (batch, 12), generator=g).cuda()
    eager, eager_memory = _eager(model, prompt, tokens)
    graphed, graphed_memory = _graphed(model, prompt, tokens, prompt_len + 16)
    torch.testing.assert_close(graphed, eager, atol=1e-4, rtol=1e-4)
    assert graphed_memory.position == eager_memory.position
    for left, right in zip(graphed_memory.layers, eager_memory.layers):
        for key in mem.BANK_FIELDS:
            torch.testing.assert_close(left.bank[key], right.bank[key], atol=1e-4, rtol=1e-4)
        for a, b in zip(left.core + left.long, right.core + right.long):
            torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


def test_negative_control_stuck_slot():
    model = _model("seq:64:64")
    g = torch.Generator().manual_seed(2)
    prompt = torch.randint(0, VOCAB, (2, 40), generator=g).cuda()
    tokens = torch.randint(0, VOCAB, (2, 12), generator=g).cuda()
    _, eager_memory = _eager(model, prompt, tokens)
    _, stuck_memory = _graphed(model, prompt, tokens, 64, stuck=True)
    # At random init the logits barely depend on the read; the bank is the
    # direct witness: the generated tokens' entries are never written.
    left = stuck_memory.layers[0].bank["write"]
    right = eager_memory.layers[0].bank["write"]
    assert float((left - right).abs().max()) > 0.1 * float(right.abs().max())


@pytest.mark.parametrize("capacity", [None, {"enabled": True, "mode": "sparse", "size": 64,
                                             "active_units": 8}])
def test_graphed_decode_bf16_autocast_matches_eager(capacity):
    """Under bf16 autocast the graph pre-casts the parameters autocast only
    ever casts (identical values); eager decode under the same autocast must
    agree to bf16 rounding, and the model's parameters stay FP32 afterwards."""
    model = _model("seq:256:256", capacity)
    g = torch.Generator().manual_seed(4)
    prompt = torch.randint(0, VOCAB, (2, 300), generator=g).cuda()
    tokens = torch.randint(0, VOCAB, (2, 10), generator=g).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        eager, _ = _eager(model, prompt, tokens)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        with torch.no_grad():
            memory = mem.ingest(model, prompt)
        decoder = mem.make_graphed_decoder(model, memory, capacity=330)
        out = torch.cat([decoder.step(tokens[:, t:t + 1]).clone() for t in range(10)], 1)
    assert decoder._precast, "expected parameters pre-cast under autocast"
    assert all(p.dtype == torch.float32 for p in model.parameters())
    torch.testing.assert_close(out.float(), eager.float(), atol=3e-2, rtol=3e-2)
