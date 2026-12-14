# DABSN

**One recurrent layer with content-addressed memory, for PyTorch.**

DABSN is a single recurrent layer: a nonlinear recurrent core, plus a memory
the layer chooses what to admit into and reads back by content. Use it as a
complete sequence model, or add its memory to an existing transformer as one
branch.

A transformer with one DABSN memory branch and no positional encoding has no
architectural context cap. Trained at 256 tokens, the paper-3 models retain
**96.9% MQAR accuracy at 64× the training length**, **100% at 8× the stored
pairs**, and **96–100% passkey digit accuracy at 1,048,576 tokens (4096×)**
across three seeds. [Results and limits](#papers).

The layer trains with ordinary backpropagation through time (BPTT) or with
online temporal credit, which carries learning state beyond the retained
computation graph. Optional **Capacity** adds a bank of learned recurrent
features, dense or sparse. Native CPU and CUDA kernels cover forward and
backward. Models are ordinary `torch.nn.Module` objects. Applications run the
training loop and choose the data, optimizer settings, and schedule.

## Install

Requires Python 3.10+ and PyTorch 2.6+. Install the PyTorch build appropriate for
your machine, then:

```bash
pip install dabsn
```

For Turing GPUs such as T4 and GTX 1660 Ti, `pip install 'dabsn[cuda-turing]'`
pins PyTorch 2.6.0 and Triton 3.2.0 on Linux. Use FP16 there; the batched core
runs in place of the persistent one. The pins and sm_75 kernel compilation were
tested; physical T4 execution was not.

## Quick start

For training, see the [training guide](docs/training.md) for optimizer setup,
memory-efficient cross-entropy, online credit, AMP, and distributed checkpoints.

### Memory for an existing transformer

```python
import torch
from dabsn import DABSNHostMemory

h = torch.randn(2, 256, 128)  # [batch, positions, host width]
norm = torch.nn.LayerNorm(128)
memory = DABSNHostMemory(dim=128)
h = h + memory(norm(h))
```

`DABSNHostMemory` is the DABSN read alone, behind two projections and four
scalar tags derived from the host's latents; it has no DABSN core. It returns
only the memory branch, so the host chooses residual, normalization, and
placement. Query and write projections start as identity maps, and the
admission window starts at 1.5. The default geometry is causal `seq`; `field`
and `hybrid` are also supported.

Admission depends on content. At fixed width, reading a sequence costs
`O(T * N)` for `T` positions and `N` admitted entries, and querying an existing
bank costs `O(N)`. The bank can grow with history; admitting a constant fraction
of positions makes sequence read work quadratic.

### A DABSN language model

```python
import torch
from dabsn import DABSNSequenceLM
from dabsn.runtime import build_training_optimizer

model = DABSNSequenceLM(vocab=256, hidden_dim=64, state_dim=48, read_geometry="seq")
optimizer = build_training_optimizer(model, lr=1e-3, weight_decay=0.0)

ids = torch.randint(0, 256, (2, 129))
logits = model.forward_sequence(ids[:, :-1])
loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
loss.backward()
optimizer.step()
```

The same constructor takes `temporal_credit="online"`, `capacity=...`,
`tie_embeddings=True`, and a downstream `mlp_ratio` or `moe`.

### A block with sparse Capacity

```python
import torch
from dabsn import CapacityConfig, build_dabsn
from dabsn.kernels import enable
from dabsn.runtime import build_training_optimizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
enable(device.type, required=True)

model = build_dabsn(
    input_dim=8,
    out_dim=3,
    hidden_dim=32,
    state_dim=24,
    read_geometry="seq",
    output_adapter="token",
    capacity=CapacityConfig(mode="sparse", size=256, active_units=16),
).to(device)

inputs = torch.randn(2, 16, 8, device=device)
targets = torch.randint(0, 3, (2, 16), device=device)
optimizer = build_training_optimizer(model, lr=1e-3, weight_decay=0.0)

optimizer.zero_grad(set_to_none=True)
logits = model.forward_sequence(inputs)
loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
loss.backward()
optimizer.step()
```

This builds one DABSN layer with 256 Capacity rows, 16 active per input, on
continuous input features. The combined optimizer prepares sparse row gradients
during `step()`. The dimensions and optimizer settings illustrate the API. See
[Capacity training](examples/capacity_train.py) and
[minimal training without Capacity](examples/minimal_train.py).

## Inside the layer

The layer has distinct input, output, and recurrent-state widths. The core
maintains baseline, energy, and saturation state. Read combines admitted content
memory, successor induction, permanent associative memory, and a recurrent
long-memory channel. Optional Capacity contributes alongside Read before the
state-to-output-width projection:

```text
input ──┬── Core ──┬── expressed state ────────────────┐
        │          └── Read (admitted + long memory) ──┼── sum → projection
        └── Capacity (dense or sparse) ────────────────┘
```

| Geometry | Read eligibility | Intended structure |
| --- | --- | --- |
| `seq` | Causal prefix | Language, events, control streams |
| `field` | Whole object | Images, boards, sets |
| `hybrid` | Learned sequence/field mixture | Structured streams |

`DABSNModel` handles continuous features, `DABSNSequenceLM` adds token
embeddings and a language-model head, and `DABSNTaskModel` uses registered
application-owned adapters. `residual=True` adds a layer residual. In BPTT,
`mlp_ratio` adds a dense MLP on the layer output, or `moe` adds sparse experts:

```python
from dabsn import DABSNModel

model = DABSNModel(
    input_dim=128, out_dim=16, hidden_dim=128, state_dim=96,
    read_geometry="seq", output_adapter="token",
    moe={"experts": 8, "top_k": 2, "inner_dim": 512,
         "router": "switch", "balance_coefficient": 0.01},
)
```

These are conveniences, not requirements. `DABSNBlock` is an ordinary
`nn.Module`, so a custom model can place it next to any MLP or MoE, its own
or a library's; see [block composition](ARCHITECTURE.md#block-composition).
The [architecture contract](ARCHITECTURE.md) describes every construction
option.

## Capacity

Capacity expands the layer's learned recurrent features without changing the
core width or the number of DABSN scans. Its keys, biases, retention parameters,
and output values are learned; each feature has a recurrent value, and selected
features update from the current input and contribute to the layer output.

| Mode | Configuration | Execution |
| --- | --- | --- |
| Dense | `CapacityConfig(mode="dense", size=4096)` | Updates and reads every unit |
| Sparse | `CapacityConfig(mode="sparse", size=4096, active_units=64)` | Updates and reads exactly 64 geometrically selected units per input |
| Expanded / gated | `CapacityConfig(mode="sparse", size=32, active_units=4, capacity_ratio=4.0, activation="swiglu")` | Expands each unit relative to Core width and optionally uses `"swiglu"` or `"bounded_gate"` |

Sparse units are chosen by fixed geometric addressing, not a learned router.
`capacity_ratio` (optional, default `None`) scales each unit's internal width
relative to the Core width without changing `size` or `active_units`;
`activation` selects `"tanh"` (default), `"swiglu"` (parameter-free RMSNorm +
SwiGLU), or `"bounded_gate"`. Parameter and state storage grow with `size`
(and `capacity_ratio` when set); sparse compute uses only the selected units.
Capacity is optional, works with all three geometries, and supports BPTT and
online credit on the reference, C++ CPU, and Triton CUDA paths. By default it
reads the layer input alongside Read; `placement="behind"` instead applies it
to the completed layer output, and trains with BPTT only. Use
`build_training_optimizer`, which gives sparse unit parameters SparseAdam and
everything else AdamW. See the [Capacity API and state contract](docs/capacity.md)
for addressing, custom AMP and clipping loops, and checkpoint contents.

## Engram token lookup

An Engram can replace Capacity in `DABSNSequenceLM`. It reads learned rows
from hashed token n-grams and gates their contribution with the current DABSN
hidden state. The lookup tables and gate have their own dimensions. [DeepSeek Engram](https://arxiv.org/abs/2601.07372)

```python
from dabsn import DABSNSequenceLM, EngramConfig

model = DABSNSequenceLM(
    vocab=50_257,
    hidden_dim=512,
    temporal_credit="online",
    engram=EngramConfig(
        ngram_orders=(2, 3),
        heads_per_order=2,
        rows_per_head=(4099, 4111, 4127, 4129),
        embedding_dim=32,
        gate_dim=128,
    ),
)
```

Each token reads one row from each table. A tokenizer-derived ID mapping can
be supplied with `model.engram.set_token_map(mapping)`. BPTT and online credit
train the lookup weights. Online chunks and streaming inference carry only
the preceding `max(ngram_orders) - 1` token IDs per lane for Engram. The
table gradients contain only retrieved rows. `build_training_optimizer`
uses SparseAdam for those rows and AdamW for the rest of the model. DDP
synchronizes touched rows between replicas. FSDP divides the table by row
and fetches the requested rows across ranks. SparseAdam keeps moment buffers
for the full local table shard.

## Training: BPTT or online credit

`temporal_credit="bptt"` is the default. `temporal_credit="online"` carries
architecture-specific eligibility across bounded autograd chunks, so learning
state does not grow with elapsed history; the separate admitted read bank still
can. Online training works with or without Capacity. Downstream MLPs and MoEs
require BPTT. This structured rule is not generic exact RTRL or full-stack BPTT
gradient equivalence. Carrying state between batches requires stable stream
identities and explicit lane resets.

Prepared inference memory computes historical admission once, then supports
queries and extensions over exact admitted-event pages, with no fixed top-k,
eviction, or lossy compression. This `.dmem` path currently supports
incremental queries with seq Read.

See [online training and inference state](docs/online-temporal-credit-and-prepared-memory.md)
for executable examples and state ownership.

### Command-line inference

`dabsn infer --checkpoint model.safetensors --data inputs.pt --output outputs.pt`
runs a forward pass on the `inputs` tensor in a PyTorch data file. The output
is a tensor. A sequence input can also supply a `positions` tensor shaped
`[positions]` or `[batch, positions]` to project selected positions.

For a language model with `seq` Read, pass a nonempty `[batch, tokens]`
integer `inputs` tensor and request generation on one device:

```bash
dabsn infer --checkpoint lm.safetensors --data prompts.pt --output completions.pt \
  --max-new-tokens 64
```

The CLI ingests the prompt once, then advances the inference state with one
token at a time. That state includes the recurrent state, any Capacity state,
and the prepared admitted memory bank. The output contains only new token IDs.
Decoding is greedy by default. Use `--temperature` and `--seed` for sampling. Repeat
`--eos-token-id` for each stop token. Finished rows repeat their own stop
token as padding until the batch stops. Use the tokenizer
associated with the checkpoint to encode prompts and decode the result.

For Python applications decoding prompts of different lengths together, see
[variable-length CUDA decoding](docs/online-temporal-credit-and-prepared-memory.md#variable-length-cuda-decoding).

## Native execution and speed

```python
from dabsn.kernels import enable, status

enable("cuda", required=True)   # Triton/CUDA
# enable("cpu", required=True)  # C++/OpenMP
# enable("reference")          # PyTorch reference
print(status())
```

Backend activation is process-wide, and required native execution raises
rather than silently switching runtime families. Where several exact CUDA
routes exist for a shape, the faster one is measured on first use and cached
per GPU; nothing needs to be configured. To skip measurement or choose a
route by hand, pin individual decisions with `dabsn.kernels.kernel_choices`;
`kernel_options()` lists them. See [manual kernel selection](ARCHITECTURE.md#manual-kernel-selection).
Kernel coverage, precision, and the override variables are in the
[runtime contract](ARCHITECTURE.md#runtime-contract).

See [throughput benchmarks](docs/THROUGHPUT.md) for full language-model training,
Core and Read timings, and the Capacity, MoE, MLP, and Engram comparisons.

## Checkpoints and distributed execution

```python
from dabsn import load_dabsn, save_dabsn

save_dabsn(model, "model.safetensors")
restored = load_dabsn("model.safetensors", map_location="cpu")
```

Atomic SafeTensors checkpoints preserve the layer configuration and weights.
A ready-made language model can also use `model.save_pretrained(directory)`
and `DABSNSequenceLM.from_pretrained(directory)`; custom models save an
ordinary PyTorch state dict with their construction settings.
Registered external experts require explicit trust when loading. Optimizer and
carried training state are stored separately.

Distributed support includes DDP, FSDP and FSDP2 sharding at the DABSN block, tensor
parallelism over recurrent state units, and expert parallelism. Pipeline and
context parallelism do not ship. DABSN runs a one-element all-reduce before
building the topology, including when wrapping an externally initialized
process group. A stuck collective raises `DistributedPreflightError` after the
startup deadline (120 seconds by default). On a cloud PCIe host with a broken
peer-to-peer path, `NCCL_P2P_DISABLE=1` can restore communication. Keep
peer-to-peer enabled on NVLink nodes.

Use the Python APIs in the [training guide](docs/training.md) for training and
the [persistence contract](ARCHITECTURE.md#persistence-contract) for checkpoint
formats. The CLI supports inference, evaluation, export, and diagnostics.

## Papers

### 3. Attention is My Memory

**Positional Encoding-free Length Invariance in Transformers**

One memory branch gives a transformer content-addressed retrieval without
positional encoding. Main synthetic models use width 128 and four layers; the
branch adds 82,839 parameters, 2.9% of the base model.

| MQAR evaluation | NoPE + memory, front | RoPE + YaRN, fine-tuned |
| --- | ---: | ---: |
| Distance: 16,384 tokens, 64× training length | 96.9 ± 2.8% | 94.9 ± 5.7% |
| Load: 512 pairs, 8× largest training load | 100.0 ± 0.0% | 37.9 ± 10.9% |

Results are means ± standard deviations over three seeds. Memory models train
at 256 tokens; the YaRN baseline receives additional fine-tuning at 1024.
Extreme passkey evaluation reaches 100%, 96%, and 100% digit accuracy at
1,048,576 tokens over ten prompts per seed; plain NoPE scores 10% on its
evaluated seed.

The 459-run protocol includes learning-rate selection, larger models, and
enwik8. At the training length, position-free language modelling reaches
1.444 bits per character (RoPE: 1.450; ALiBi: 1.426); loss rises beyond it.
Retrieval generalization does not establish general length invariance on
copying or natural text, or constant compute and memory cost.

[Paper](https://doi.org/10.5281/zenodo.24268811) · [PDF](paper3/main.pdf) · [Source and results](paper3/) ·
[Reproduction](paper3/reproduce/README.md)

### 2. Experience as a Persistent Object

**Online Temporal Credit in DABSN**

The paper specifies `E`, proves partition composition at fixed parameters and
an exact identity for omitted influence, and constructs histories separating
`E` from the full terminal state–parameter Jacobian in both directions.
Experiments test delayed learning, causal edits with forward computation held
fixed, objectives selected after experience, and direct parameter action.

Online credit and full BPTT both reach 100% temporal-order accuracy at lengths
128, 512, and 2048; at 4096 their means are 84.8% and 85.9%. A core driven by
`E` for credit, direction, and pace, without core optimizer state, matches the
AdamW comparisons on copy, MQAR, and key–value recall. Online credit loses
BPTT's exact A5/60 length generalization, and 64-step truncated BPTT remains
much stronger on the uninterrupted-stream tasks.

[Paper](https://doi.org/10.5281/zenodo.24268687) · [PDF](paper2/main.pdf) · [Source, proofs, and results](paper2/) ·
[Reproduction](paper2/README.md)

### 1. One Layer, Both Gaps

**A Persistent-Modulation Recurrence that Generalizes Copy and Tracks Non-Solvable Group State**

One architecture, trained separately per task, tests copying and non-solvable
group-state tracking with causal ablations of its state and read pathways.

| Task | Train length | Evaluation length | Result |
| --- | ---: | ---: | ---: |
| Copy, vocabulary 64 | 64 | 3,200 (50×) | 0.961 ± 0.035, three seeds |
| A5/60 word problem | 256 | 16,384 (64×) | 1.000, two seeds |

[Paper](paper1/main.pdf) · [Source, results, and reproduction](paper1/)

## Citation

Cite the papers relevant to the architecture, online credit, or host memory:

```bibtex
@misc{rosdahl2026attentionmemory,
  title  = {Attention is My Memory: Positional Encoding-free Length Invariance
            in Transformers},
  author = {Rosdahl, Nicholas},
  year   = {2026},
  doi    = {10.5281/zenodo.24268811},
  url    = {https://doi.org/10.5281/zenodo.24268811}
}

@misc{rosdahl2026experience,
  title  = {Experience as a Persistent Object: Online Temporal Credit in DABSN},
  author = {Rosdahl, Nicholas},
  year   = {2026},
  doi    = {10.5281/zenodo.24268687},
  url    = {https://doi.org/10.5281/zenodo.24268687}
}

@misc{rosdahl2026onelayer,
  title  = {One Layer, Both Gaps: A Persistent-Modulation Recurrence that
            Generalizes Copy and Tracks Non-Solvable Group State},
  author = {Rosdahl, Nicholas},
  year   = {2026},
  doi    = {10.5281/zenodo.21391204},
  url    = {https://github.com/BleedingXiko/dabsn}
}
```

[CITATION.cff](CITATION.cff) contains software metadata, paper 1's preferred
citation, and references to papers 2 and 3. DABSN is released under the
[Apache License 2.0](LICENSE).
