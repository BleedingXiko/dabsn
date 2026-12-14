# Throughput

Training throughput of DABSN models against published EleutherAI Pythia
Transformers (`pythia-160m`, `pythia-410m`, `pythia-1b`) on one NVIDIA H100
NVL (94 GB HBM3). Every number below is a complete language-model optimizer
step: embedding, model body, readout, chunked cross-entropy loss, backward
pass, gradient clipping, and optimizer update.

DABSN is used as one layer. Stacking DABSN layers raises the language-modeling
loss, roughly linearly with depth, so every DABSN model here has depth 1: the
comparison runs DABSN as it is designed to be used, not in a shape chosen for
throughput.

## Methodology

| Setting | Value |
| --- | --- |
| Hardware | 1× NVIDIA H100 NVL (94 GB HBM3) |
| Software | PyTorch 2.8.0+cu128, CUDA 12.8 |
| Data | WikiText-103 tokenized stream (identical token stream across every arm) |
| Vocabulary | 50,304 tokens (Pythia vocabulary) for every model |
| Embedding / readout width | Matched to Pythia's hidden width (`768`, `1024`, `2048`) on every DABSN arm so vocabulary table cost is identical (`77.3M`, `103.1M`, `206.1M`) |
| Precision | BF16 autocast for every model; DABSN online temporal credit uses FP32 recurrent operands (`online_operands=fp32`, `online_chunk=2048`) |
| Loss | Chunked cross-entropy for every model (no full-logit materialization) |
| Optimizer | Fused AdamW (`lr=1e-4`, grad clip `1.0`) for dense parameters; `SparseAdam` for sparse Capacity rows and Engram's sparse table via `build_training_optimizer` |
| Baselines | HuggingFace `GPTNeoXForCausalLM` eager with FlashAttention/SDPA (`pythia_hf_auto`) and `torch.compile` (`pythia_compiled`). All DABSN arms run eager (no `torch.compile`). |
| Micro-batch sizing | Top-down search up to 262,144 tokens per micro-batch to find the highest-throughput fitting micro-batch on 94 GB HBM3 |
| Verification | Every recorded row asserts `update_verified=True` (weights change after step 1 and all gradients are finite) |

## Model Matching Contract

Every DABSN model is one layer (`depth=1`, see above) with `embedding_dim`
equal to the Pythia baseline's hidden width so vocabulary tables are never a
confound.
Both **active body parameters per token** (`act_M`) and **total body
parameters** (`tot_M`) are reported in every table.

- **Pure dense Core+Read (`dabsn_bptt_eq_vocab`, `dabsn_online_eq_vocab`)**:
  No MLP, MoE, Capacity, or Engram. `state_dim` is scaled (`3904`, `7488`,
  `12096`) so dense Core+Read body parameters match 100% of Pythia's body
  parameters. This is a fair parameter-matched comparison of the recurrence
  and read alone, not the configuration you would deploy as a language model;
  the deployable models are the role-matched arms below.
- **Role-matched scaling arms**: `Core+Read` is sized to match Pythia's total
  Attention parameter budget (~1/3 of body: `state_dim=2176`, `4160`, `6720`),
  and the remaining ~2/3 of the body is allocated to the feed-forward or memory
  module:
  - `dabsn_mlp`: 100% dense MLP (`act_M == tot_M == Pythia body`).
  - `dabsn_capacity` / `dabsn_online_capacity`: sparse Capacity (`active_units=8, size=32`), **active body matched** to Pythia (~3× total body).
  - `dabsn_moe`: sparse MoE, **active body matched** to Pythia (~3× total body).
  - `dabsn_engram` / `dabsn_online_engram`: sparse Engram, **total body matched** to Pythia (~0.34–0.36× active body per token).

### Parameter Breakdown

| Scale | Arm | Depth | `emb_dim` | `state_dim` | Vocab (M) | Active Body (M) | Total Body (M) | Total Params (M) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `160m` | `pythia_hf_auto` / `pythia_compiled` | 12 | 768 | 768 | 77.27 | 85.06 | 85.06 | 162.32 |
| `160m` | `dabsn_bptt_eq_vocab` / `dabsn_online_eq_vocab` | 1 | 768 | 3,904 | 77.32 | 85.27 | 85.27 | 162.59 |
| `160m` | `dabsn_mlp` | 1 | 768 | 2,176 | 77.32 | 85.06 | 85.06 | 162.37 |
| `160m` | `dabsn_capacity` / `dabsn_online_capacity` | 1 | 768 | 2,176 | 77.32 | 85.77 | 256.91 | 334.23 |
| `160m` | `dabsn_moe` | 1 | 768 | 2,176 | 77.32 | 84.96 | 253.65 | 330.97 |
| `160m` | `dabsn_engram` / `dabsn_online_engram` | 1 | 768 | 2,176 | 77.32 | 30.89 | 85.06 | 162.37 |
| `410m` | `pythia_hf_auto` / `pythia_compiled` | 24 | 1,024 | 1,024 | 103.02 | 302.31 | 302.31 | 405.33 |
| `410m` | `dabsn_bptt_eq_vocab` / `dabsn_online_eq_vocab` | 1 | 1,024 | 7,488 | 103.07 | 303.48 | 303.48 | 406.56 |
| `410m` | `dabsn_mlp` | 1 | 1,024 | 4,160 | 103.07 | 302.28 | 302.28 | 405.35 |
| `410m` | `dabsn_capacity` / `dabsn_online_capacity` | 1 | 1,024 | 4,160 | 103.07 | 302.87 | 913.34 | 1,016.41 |
| `410m` | `dabsn_moe` | 1 | 1,024 | 4,160 | 103.07 | 302.29 | 910.99 | 1,014.06 |
| `410m` | `dabsn_engram` / `dabsn_online_engram` | 1 | 1,024 | 4,160 | 103.07 | 102.53 | 302.31 | 405.38 |
| `1b` | `pythia_hf_auto` / `pythia_compiled` | 16 | 2,048 | 2,048 | 206.05 | 805.74 | 805.74 | 1,011.78 |
| `1b` | `dabsn_bptt_eq_vocab` / `dabsn_online_eq_vocab` | 1 | 2,048 | 12,096 | 206.10 | 806.09 | 806.09 | 1,012.19 |
| `1b` | `dabsn_mlp` | 1 | 2,048 | 6,720 | 206.10 | 805.64 | 805.64 | 1,011.74 |
| `1b` | `dabsn_capacity` / `dabsn_online_capacity` | 1 | 2,048 | 6,720 | 206.10 | 804.46 | 2,416.26 | 2,622.35 |
| `1b` | `dabsn_moe` | 1 | 2,048 | 6,720 | 206.10 | 805.66 | 2,420.99 | 2,627.09 |
| `1b` | `dabsn_engram` / `dabsn_online_engram` | 1 | 2,048 | 6,720 | 206.10 | 275.59 | 805.74 | 1,011.83 |

## Matched Timed Results (262,144 tok/step)

Every row in this section ran at an **identical 262,144 tokens per optimizer
step** (`mb × accum × T = 262,144`) using synchronized multi-step median
timing (maximum IQR across all rows: `4.2%` of median). `dabsn_mlp` is omitted
at `160m` because those rows ran on an earlier build before the `tl.int64`
indexing fix in `fused_relu2` (which artificially capped micro-batch size).

### `160m` · `T = 2,048` (262,144 tok/step)

| Arm | `mb` | `acc` | tok/s | Peak GiB | `act_M` | `tot_M` | vs HF | vs Compiled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pythia_hf_auto` | 64 | 2 | 167,690 | 47.2 | 85.1 | 85.1 | 1.00× | 0.82× |
| `pythia_compiled` | 64 | 2 | 205,272 | 47.2 | 85.1 | 85.1 | 1.22× | 1.00× |
| `dabsn_bptt_eq_vocab` | 128 | 1 | 178,059 | 62.5 | 85.3 | 85.3 | **1.06×** | 0.87× |
| `dabsn_online_eq_vocab` | 32 | 4 | 69,243 | 53.1 | 85.3 | 85.3 | 0.41× | 0.34× |
| `dabsn_capacity` | 32 | 4 | 120,885 | 53.0 | 85.8 | 256.9 | 0.72× | 0.59× |
| `dabsn_online_capacity` | 8 | 16 | 63,082 | 41.3 | 85.8 | 256.9 | 0.38× | 0.31× |
| `dabsn_moe` | 16 | 8 | 158,294 | 15.3 | 85.0 | 253.7 | 0.94× | 0.77× |
| `dabsn_engram` | 128 | 1 | 258,093 | 38.9 | 30.9 | 85.1 | **1.54×** | **1.26×** |
| `dabsn_online_engram` | 64 | 2 | 145,090 | 56.5 | 30.9 | 85.1 | 0.87× | 0.71× |

### `160m` · `T = 8,192` (262,144 tok/step)

| Arm | `mb` | `acc` | tok/s | Peak GiB | `act_M` | `tot_M` | vs HF | vs Compiled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pythia_hf_auto` | 32 | 1 | 125,710 | 90.6 | 85.1 | 85.1 | 1.00× | 0.87× |
| `pythia_compiled` | 32 | 1 | 145,024 | 91.2 | 85.1 | 85.1 | 1.15× | 1.00× |
| `dabsn_bptt_eq_vocab` | 32 | 1 | 98,212 | 61.8 | 85.3 | 85.3 | 0.78× | 0.68× |
| `dabsn_online_eq_vocab` | 32 | 1 | 62,639 | 62.6 | 85.3 | 85.3 | 0.50× | 0.43× |
| `dabsn_capacity` | 8 | 4 | 93,081 | 51.1 | 85.8 | 256.9 | 0.74× | 0.64× |
| `dabsn_online_capacity` | 16 | 2 | 66,273 | 60.2 | 85.8 | 256.9 | 0.53× | 0.46× |
| `dabsn_moe` | 4 | 8 | 79,707 | 15.3 | 85.0 | 253.7 | 0.63× | 0.55× |
| `dabsn_engram` | 32 | 1 | 171,311 | 37.5 | 30.9 | 85.1 | **1.36×** | **1.18×** |
| `dabsn_online_engram` | 32 | 1 | 117,365 | 35.5 | 30.9 | 85.1 | 0.93× | 0.81× |

## Provisional Micro-Batch Probe Results

The tables below come from the top-down micro-batch sizing probe (`fairprobe`)
rather than the fixed-`262,144` multi-step timed pass. Each row reports its
exact `tok/step` (`mb × acc × T`):

- Arms with the **same `tok/step`** (for example, `1b T=2,048` where
  `pythia_hf_auto`, `pythia_compiled`, `dabsn_bptt_eq_vocab`, and post-patch
  `dabsn_mlp` all ran at `65,536` tok/step) are directly comparable on
  optimizer-step frequency.
- Arms that fit larger micro-batches (`131,072` or `262,144` tok/step) amortize
  optimizer-step overhead over more tokens than `65,536` tok/step arms; treat
  cross-`tok/step` ratios below as provisional until re-timed at fixed
  `262,144` tok/step.
- Pre-patch `dabsn_mlp` rows (`160m` all `T`, `410m T=2,048/8,192`) are
  omitted. Every `OOM` entry ran out of memory at `mb=1` on 94 GB HBM3.

### `160m` · `T = 32,768` (Pythia `fair` timed, DABSN `probe`)

| Arm | `mb` | `tok/step` | tok/s | Peak GiB | `act_M` | `tot_M` | vs HF | vs Compiled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pythia_hf_auto` *(fair)* | 8 | 262,144 | 63,374 | 90.6 | 85.1 | 85.1 | 1.00× | 0.93× |
| `pythia_compiled` *(fair)* | 8 | 262,144 | 68,035 | 91.2 | 85.1 | 85.1 | 1.07× | 1.00× |
| `dabsn_bptt_eq_vocab` | 8 | 262,144 | 48,437 | 58.5 | 85.3 | 85.3 | 0.76× | 0.71× |
| `dabsn_online_eq_vocab` | 8 | 262,144 | 35,004 | 37.7 | 85.3 | 85.3 | 0.55× | 0.51× |
| `dabsn_capacity` | 2 | 65,536 | 40,102 | 49.2 | 85.8 | 256.9 | 0.63× | 0.59× |
| `dabsn_online_capacity` | 8 | 262,144 | 57,810 | 47.5 | 85.8 | 256.9 | 0.91× | 0.85× |
| `dabsn_moe` | 1 | 65,536 | 26,790 | 15.3 | 85.0 | 253.7 | 0.42× | 0.39× |
| `dabsn_engram` | 8 | 262,144 | 89,238 | 34.7 | 30.9 | 85.1 | **1.41×** | **1.31×** |
| `dabsn_online_engram` | 8 | 262,144 | 81,520 | 22.4 | 30.9 | 85.1 | **1.29×** | **1.20×** |

### `410m` · `T = 2,048` (`probe`)

| Arm | `mb` | `tok/step` | tok/s | Peak GiB | `act_M` | `tot_M` | vs HF | vs Compiled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pythia_hf_auto` | 32 | 65,536 | 69,266 | 63.7 | 302.3 | 302.3 | 1.00× | 0.83× |
| `pythia_compiled` | 32 | 65,536 | 83,320 | 63.7 | 302.3 | 302.3 | 1.20× | 1.00× |
| `dabsn_bptt_eq_vocab` | 64 | 131,072 | 71,712 | 63.6 | 303.5 | 303.5 | 1.04× | 0.86× |
| `dabsn_online_eq_vocab` | 16 | 65,536 | 18,586 | 61.9 | 303.5 | 303.5 | 0.27× | 0.22× |
| `dabsn_capacity` | 16 | 65,536 | 41,330 | 65.7 | 302.9 | 913.3 | 0.60× | 0.50× |
| `dabsn_online_capacity` | — | — | OOM | — | 302.9 | 913.3 | — | — |
| `dabsn_moe` | 8 | 65,536 | 43,929 | 29.3 | 302.3 | 911.0 | 0.63× | 0.53× |
| `dabsn_engram` | 128 | 262,144 | 151,038 | 66.0 | 102.5 | 302.3 | 2.18× | 1.81× |
| `dabsn_online_engram` | 32 | 65,536 | 59,840 | 60.3 | 102.5 | 302.3 | 0.86× | 0.72× |

### `410m` · `T = 8,192` (`probe`)

| Arm | `mb` | `tok/step` | tok/s | Peak GiB | `act_M` | `tot_M` | vs HF | vs Compiled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pythia_hf_auto` | 8 | 65,536 | 51,289 | 63.7 | 302.3 | 302.3 | 1.00× | 0.85× |
| `pythia_compiled` | 8 | 65,536 | 60,577 | 63.7 | 302.3 | 302.3 | 1.18× | 1.00× |
| `dabsn_bptt_eq_vocab` | 16 | 131,072 | 40,794 | 62.8 | 303.5 | 303.5 | 0.80× | 0.67× |
| `dabsn_online_eq_vocab` | 16 | 131,072 | 17,672 | 71.0 | 303.5 | 303.5 | 0.34× | 0.29× |
| `dabsn_capacity` | 4 | 65,536 | 24,632 | 65.7 | 302.9 | 913.3 | 0.48× | 0.41× |
| `dabsn_online_capacity` | — | — | OOM | — | 302.9 | 913.3 | — | — |
| `dabsn_moe` | 2 | 65,536 | 19,066 | 29.3 | 302.3 | 911.0 | 0.37× | 0.31× |
| `dabsn_engram` | 16 | 131,072 | 77,416 | 35.5 | 102.5 | 302.3 | 1.51× | 1.28× |
| `dabsn_online_engram` | 32 | 262,144 | 54,391 | 71.4 | 102.5 | 302.3 | 1.06× | 0.90× |

### `410m` · `T = 32,768` (`probe`)

| Arm | `mb` | `tok/step` | tok/s | Peak GiB | `act_M` | `tot_M` | vs HF | vs Compiled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pythia_hf_auto` | 2 | 65,536 | 24,859 | 63.7 | 302.3 | 302.3 | 1.00× | 0.92× |
| `pythia_compiled` | 2 | 65,536 | 27,026 | 63.7 | 302.3 | 302.3 | 1.09× | 1.00× |
| `dabsn_bptt_eq_vocab` | 4 | 131,072 | 14,423 | 60.7 | 303.5 | 303.5 | 0.58× | 0.53× |
| `dabsn_online_eq_vocab` | 8 | 262,144 | 12,365 | 77.0 | 303.5 | 303.5 | 0.50× | 0.46× |
| `dabsn_mlp` | 2 | 65,536 | 17,544 | 42.6 | 302.3 | 302.3 | 0.71× | 0.65× |
| `dabsn_capacity` | 1 | 65,536 | 9,270 | 66.1 | 302.9 | 913.3 | 0.37× | 0.34× |
| `dabsn_online_capacity` | — | — | OOM | — | 302.9 | 913.3 | — | — |
| `dabsn_moe` | — | — | OOM | — | 302.3 | 911.0 | — | — |
| `dabsn_engram` | 4 | 131,072 | 30,104 | 35.5 | 102.5 | 302.3 | 1.21× | 1.11× |
| `dabsn_online_engram` | 8 | 262,144 | 30,440 | 44.0 | 102.5 | 302.3 | 1.22× | 1.13× |

### `1b` · `T = 2,048` (`probe`)

| Arm | `mb` | `tok/step` | tok/s | Peak GiB | `act_M` | `tot_M` | vs HF | vs Compiled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pythia_hf_auto` | 32 | 65,536 | 34,966 | 91.5 | 805.7 | 805.7 | 1.00× | 0.88× |
| `pythia_compiled` | 16 | 65,536 | 39,754 | 56.5 | 805.7 | 805.7 | 1.14× | 1.00× |
| `dabsn_bptt_eq_vocab` | 32 | 65,536 | 26,262 | 62.1 | 806.1 | 806.1 | 0.75× | 0.66× |
| `dabsn_online_eq_vocab` | 8 | 65,536 | 5,424 | 69.8 | 806.1 | 806.1 | 0.16× | 0.14× |
| `dabsn_mlp` | 32 | 65,536 | 37,934 | 69.9 | 805.6 | 805.6 | **1.08×** | **0.95×** |
| `dabsn_capacity` | 4 | 65,536 | 11,448 | 70.5 | 804.5 | 2,416.3 | 0.33× | 0.29× |
| `dabsn_online_capacity` | — | — | OOM | — | 804.5 | 2,416.3 | — | — |
| `dabsn_moe` | 4 | 65,536 | 14,907 | 53.8 | 805.7 | 2,421.0 | 0.43× | 0.37× |
| `dabsn_engram` | 64 | 131,072 | 68,990 | 61.5 | 275.6 | 805.7 | 1.97× | 1.74× |
| `dabsn_online_engram` | 16 | 65,536 | 20,084 | 64.4 | 275.6 | 805.7 | 0.57× | 0.51× |

### `1b` · `T = 8,192` (`probe`)

| Arm | `mb` | `tok/step` | tok/s | Peak GiB | `act_M` | `tot_M` | vs HF | vs Compiled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pythia_hf_auto` | 8 | 65,536 | 27,746 | 91.5 | 805.7 | 805.7 | 1.00× | 0.88× |
| `pythia_compiled` | 4 | 65,536 | 31,586 | 56.5 | 805.7 | 805.7 | 1.14× | 1.00× |
| `dabsn_bptt_eq_vocab` | 8 | 65,536 | 11,935 | 61.1 | 806.1 | 806.1 | 0.43× | 0.38× |
| `dabsn_online_eq_vocab` | 8 | 65,536 | 5,278 | 80.4 | 806.1 | 806.1 | 0.19× | 0.17× |
| `dabsn_mlp` | 8 | 65,536 | 22,769 | 67.9 | 805.6 | 805.6 | 0.82× | 0.72× |
| `dabsn_capacity` | 1 | 65,536 | 4,717 | 69.8 | 804.5 | 2,416.3 | 0.17× | 0.15× |
| `dabsn_online_capacity` | — | — | OOM | — | 804.5 | 2,416.3 | — | — |
| `dabsn_moe` | 1 | 65,536 | 5,249 | 53.8 | 805.7 | 2,421.0 | 0.19× | 0.17× |
| `dabsn_engram` | 16 | 131,072 | 40,086 | 61.5 | 275.6 | 805.7 | 1.44× | 1.27× |
| `dabsn_online_engram` | 16 | 131,072 | 19,129 | 73.0 | 275.6 | 805.7 | 0.69× | 0.61× |

### `1b` · `T = 32,768` (`probe`)

| Arm | `mb` | `tok/step` | tok/s | Peak GiB | `act_M` | `tot_M` | vs HF | vs Compiled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pythia_hf_auto` | 2 | 65,536 | 14,909 | 91.5 | 805.7 | 805.7 | 1.00× | 0.93× |
| `pythia_compiled` | 1 | 65,536 | 16,042 | 56.5 | 805.7 | 805.7 | 1.08× | 1.00× |
| `dabsn_bptt_eq_vocab` | 2 | 65,536 | 3,735 | 59.0 | 806.1 | 806.1 | 0.25× | 0.23× |
| `dabsn_online_eq_vocab` | 4 | 131,072 | 3,969 | 77.3 | 806.1 | 806.1 | 0.27× | 0.25× |
| `dabsn_mlp` | 2 | 65,536 | 9,058 | 66.4 | 805.6 | 805.6 | 0.61× | 0.56× |
| `dabsn_capacity` | — | — | OOM | — | 804.5 | 2,416.3 | — | — |
| `dabsn_online_capacity` | — | — | OOM | — | 804.5 | 2,416.3 | — | — |
| `dabsn_moe` | — | — | OOM | — | 805.7 | 2,421.0 | — | — |
| `dabsn_engram` | 4 | 131,072 | 16,090 | 61.5 | 275.6 | 805.7 | 1.08× | 1.00× |
| `dabsn_online_engram` | 8 | 262,144 | 13,482 | 78.1 | 275.6 | 805.7 | 0.90× | 0.84× |

## Key Takeaways

- **Matched `fair` (`160m`, 262,144 tok/step):** Pure dense Core+Read (`dabsn_bptt_eq_vocab`, zero MLP) beats eager HuggingFace Pythia-160M at `T = 2,048` (**1.06×**, 178.1k tok/s). Total-body-matched `dabsn_engram` beats both eager and `torch.compile` Pythia-160M at `T = 2,048` (**1.54×** HF / **1.26×** compiled) and `T = 8,192` (**1.36×** HF / **1.18×** compiled) using less than half the VRAM at `T = 8,192` (`37.5` vs `91.2 GiB`).
- **Matched `tok/step` at `1b` (`T = 2,048`, 65,536 tok/step probe):** With equal vocabulary, equal active body parameters (`805.6M`), equal `tok/step`, and no `torch.compile`, `dabsn_mlp` reaches **37,934 tok/s** — **1.08×** eager HuggingFace Pythia-1B (`34,966 tok/s`, 21.6 GiB less VRAM) and **0.95×** `torch.compile` Pythia-1B (`39,754 tok/s`).
- **Online credit at `T = 32,768` (`160m`, 262,144 tok/step):** With FP32 recurrent operands and no `torch.compile`, `dabsn_online_engram` reaches **81,520 tok/s** at `22.4 GiB` VRAM vs. `pythia_compiled` at **68,035 tok/s** and `91.2 GiB` (**1.20×** throughput at **4.1×** lower peak memory).
- **Sparse Capacity & MoE:** Matching active body parameters to Pythia requires ~3× total body parameters (`254M–2,421M`), which limits micro-batch size on a single 94 GB GPU at `410m` and `1b`. `dabsn_online_capacity` runs out of memory at every `410m` and `1b` length, `dabsn_moe` at `410m T = 32,768`, and `dabsn_capacity` and `dabsn_moe` at `1b T = 32,768`.
