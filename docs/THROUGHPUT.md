# Throughput

## Online credit vs. Transformer

A complete language-model optimizer step on one NVIDIA A40. At width 512,
batch 32, and context 2,048, DABSN trained at **133.1k tokens/s**, or **1.72×**
the eight-block Transformer, with **4.1 GiB** versus **7.9 GiB** peak allocated.

DABSN uses one block, Engram, and online temporal credit in 256-token chunks.
The Transformer uses eight pre-normalized blocks with causal SDPA, learned
position embeddings, and GELU feed-forward layers. Both use BF16 autocast,
untied embeddings, the same synthetic batches from a 50,257-token vocabulary,
and chunked linear cross-entropy. Timing includes forward, backward, gradient
clipping, and the optimizer update. Checks before and after timing verified
that every write was admitted in every lane, at each online chunk.

| DABSN width | Batch × context | DABSN online (k tokens/s) | Transformer (k tokens/s) | DABSN / Transformer |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 32 × 2,048 | 133.1 | 77.4 | 1.72× |
| 512 | 16 × 4,096 | 101.8 | 74.7 | 1.36× |
| 512 | 8 × 8,192 | 47.8 | 70.2 | 0.68× |
| 2,048 | 16 × 2,048 | 26.4 | 24.8 | 1.06× |
| 2,048 | 8 × 4,096 | 20.5 | 24.1 | 0.85× |

| DABSN width | Batch × context | DABSN params | Transformer params | DABSN peak GiB | Transformer peak GiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 32 × 2,048 | 55.60M | 53.58M | 4.1 | 7.9 |
| 512 | 16 × 4,096 | 55.60M | 54.37M | 3.0 | 7.9 |
| 512 | 8 × 8,192 | 55.60M | 55.94M | 2.6 | 8.0 |
| 2,048 | 16 × 2,048 | 252.62M | 245.68M | 12.9 | 14.1 |
| 2,048 | 8 × 4,096 | 252.62M | 248.03M | 8.9 | 14.1 |

Earlier default-admission runs at context 2,048 measured 133.7k tokens/s at
width 512 and batch 32, and 26.4k tokens/s at width 2,048 and batch 16. The
table above reports the separate sweep with verified full admission.

## BPTT vs. Transformer

Measurements use one NVIDIA A40 per run, PyTorch 2.8, CUDA 12.8, and BF16
autocast. Each step processes synthetic token IDs with a 50,257-token vocabulary
and includes embeddings, the full model, a shared chunked linear
cross-entropy implementation, backward, gradient clipping, and an optimizer
update. Each DABSN model has one Core and one Read. Admission checks before and
after timing verified that every write entered the Read bank in each batch lane.
The eight-block GPT-style Transformers use learned position embeddings,
pre-normalization, causal SDPA, and GELU feed-forward layers. Their hidden widths
are 384 and 1,088 for the two parameter ranges. Both models use untied readouts.

| DABSN width | Batch × context | DABSN (k tokens/s) | Transformer (k tokens/s) |
| ---: | ---: | ---: | ---: |
| 512 | 32 × 2,048 | 76.0 | 77.5 |
| 512 | 16 × 4,096 | 71.7 | 75.1 |
| 512 | 8 × 8,192 | 65.6 | 70.3 |
| 2,048 | 16 × 2,048 | 20.3 | 25.5 |
| 2,048 | 8 × 4,096 | 18.3 | 24.8 |

| DABSN width | Batch × context | DABSN params | Transformer params | DABSN peak GiB | Transformer peak GiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 32 × 2,048 | 53.36M | 53.58M | 5.0 | 7.9 |
| 512 | 16 × 4,096 | 53.36M | 54.37M | 5.0 | 7.9 |
| 512 | 8 × 8,192 | 53.36M | 55.94M | 5.0 | 8.0 |
| 2,048 | 16 × 2,048 | 235.30M | 225.34M | 7.6 | 13.2 |
| 2,048 | 8 × 4,096 | 235.30M | 227.57M | 9.6 | 13.3 |

## Component timings

Forward plus backward in milliseconds on an A40 in BF16 autocast. Core and
cuDNN LSTM use the same input and state widths. The standalone Read times the
query and backward with a pre-admitted bank containing every write. Full-model
timing above includes admission itself.

| Width | Batch | Context | Core | cuDNN LSTM | Read |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 32 | 4,096 | 74.9 | 102.7 | 83.8 |
| 512 | 32 | 2,048 | 61.5 | 68.9 | 38.1 |
| 512 | 16 | 8,192 | 171.9 | 176.2 | 210.6 |
| 1,024 | 16 | 4,096 | 164.0 | 244.3 | 87.0 |
| 2,048 | 16 | 2,048 | 247.9 | 340.7 | 50.9 |
| 2,048 | 8 | 4,096 | 409.2 | 632.8 | 75.0 |
| 4,096 | 8 | 2,048 | 689.3 | 1119.0 | 57.1 |
| 8,192 | 8 | 2,048 | 2348.1 | 4234.3 | 112.2 |

At width 16,384, batch 8, and context 2,048, standalone Read took 309.2 ms with
12.8 GiB peak allocated.

Sparse Capacity and top-1 ReLU² MoE have nearly equal total parameters in these
component runs. The dense residual MLP matches the active inner width of the
MoE (128 and 256 respectively). Engram uses four lookup heads with 32 values per
row and a 128-wide gate.

| Width | Batch | Context | Capacity (ms) | MoE (ms) | MLP (ms) | Engram (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 32 | 2,048 | 10.8 | 12.9 | 13.5 | 12.9 |
| 2,048 | 16 | 2,048 | 17.9 | 25.6 | 26.6 | 19.1 |

At width 512, batch 16, and context 4,096, an Engram with 8,388,572 table
rows took 12.9 ms for forward plus backward. Its coalesced gradient contained
258,112 distinct rows, 3.1% of the table.

On an AMD EPYC 7713 allocation with 8 vCPUs, PyTorch 2.8, and FP32, a full
sequence-geometry layer reached 11,698 tokens/s for inference at width 256,
batch 1, and context 1,024.

## Full language-model training with Capacity or Engram

These BPTT runs used the same full-admission check and measured the complete
optimizer step. Capacity used 2,048 rows with 128 selected per token at width
512, and 4,096 rows with 256 selected per token at width 2,048.

| Width | Batch × context | Capacity (k tokens/s) | Engram (k tokens/s) |
| ---: | ---: | ---: | ---: |
| 512 | 32 × 2,048 | 74.3 | 74.2 |
| 2,048 | 16 × 2,048 | 20.1 | 20.2 |

| Width | Capacity params | Engram params | Capacity peak GiB | Engram peak GiB |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 55.46M | 55.60M | 3.5 | 3.4 |
| 2,048 | 252.08M | 252.62M | 8.1 | 7.8 |
