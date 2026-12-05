# Online temporal credit and prepared inference memory

## Online training

`temporal_credit="online"` selects the supplied DABSN-specific hybrid eligibility
rule. `"bptt"` remains the default. This is not generic exact RTRL or a claim of
full-stack BPTT gradient equivalence. The core uses budget-only matrix traces and
channel-local three-state traces. Long-read recurrent-parameter credit is exact
for its four parameters; current-chunk input credit is retained, while historical
cross-core and historical upstream write credit is not claimed exact.

Online temporal credit trains the DABSN layer with or without native Capacity.
Downstream MLP and MoE require BPTT. Input and output adapters keep their
existing autograd behavior. To add Capacity, choose its mode and size in
`CapacityConfig`; sparse mode also requires `active_units`, and optional
`capacity_ratio` and `activation` (`"tanh"`, `"swiglu"`, or `"bounded_gate"`)
preserve row-local online eligibility traces.

```python
import torch
from dabsn import CapacityConfig, DABSNSequenceLM, initial_online_temporal_state
from dabsn.runtime import build_training_optimizer, train_step

model = DABSNSequenceLM(
    vocab=257, hidden_dim=64, state_dim=48,
    temporal_credit="online",
    capacity=CapacityConfig(mode="sparse", size=64, active_units=8),
)
optimizer = build_training_optimizer(model, lr=1e-4)
state = initial_online_temporal_state(
    model, 2, device="cpu", dtype=torch.float32,
    stream_policy="reset_each_batch", stream_ids=(0, 1),
    temporal_chunk_size=16,
)
ids = torch.randint(0, model.vocab, (2, 65))
loss, state = train_step(model, ids[:, :-1], ids[:, 1:], optimizer,
                         temporal_state=state, temporal_chunk_size=16)
state.assert_checkpointable()
```

Field and hybrid online training use one chunk per completed field. Read uses
all positions in the field for admission.

The example uses synthetic token IDs. See the [training guide](training.md)
for optimizer groups, accumulation, and optional gradient clipping.

`reset_each_batch` is for independent shuffled windows. `carry_lanes` requires
stable stream IDs and explicit resets when a lane changes stream. Eligibility
memory scales with batch lanes and core parameters (`O(B*P)`), not elapsed
context: for batch size `B`, input width `I`, and state width `S`, the core's
carried learning object `E` holds exactly `B * (2*S*I + 2*S² + 60*S)` scalars. This does **not** mean total training memory is context-independent:
the read bank and read work still grow with retained history. No automatic
batch-capacity or throughput improvement is asserted.

Weights-only checkpoints can initialize either mode. Exact training resume also
needs optimizer, accumulated gradients, recurrent/eligibility state, stream IDs,
chunk settings, and accumulation position. Use `online_training_state_dict` and
`load_online_training_state` from `dabsn.temporal_credit` when writing a custom
trainer. Checkpointing pending replay is rejected.

Native CPU core replay is C++ with BLAS. CUDA uses precise native forward tapes,
direct Triton small-state scans, and chunk-level BLAS contractions for matrix
eligibility. The CUDA long-read recurrence also uses direct Triton scans. These
online paths do not use Dynamo/Inductor compilation. Performance depends on model
dimensions, chunk size, precision, and hardware; no universal speedup is claimed.
Native CUDA online credit requires native hardware support for its storage
dtype. BF16 requires compute capability 8.0 or newer; GPUs such as T4 must use
FP32 or FP16. BF16 emulation is not treated as a native compiled backend.

`initial_online_temporal_state(dtype=...)` specifies recurrent storage precision.
Eligibility defaults to `torch.promote_types(dtype, torch.float32)`; an independent
`eligibility_dtype` override is available for reference execution. Native replay
requires FP32 eligibility and rejects incompatible precision rather than silently
narrowing it. Resets and checkpoint restore preserve each layer's eligibility
dtype. Reassociating matrix-trace sums can change floating-point rounding, not
the structured credit rule.

## Prepared carried-memory inference

```python
import torch

from dabsn import DABSNSequenceLM
from dabsn.memory import forward_with_memory, ingest, load_prepared, prepare_for_inference, save_prepared

model = DABSNSequenceLM(vocab=257, hidden_dim=64, state_dim=48).eval()
ids = torch.randint(0, model.vocab, (2, 16))
with torch.no_grad():
    raw_memory = ingest(model, ids[:, :-1])
    prepared = prepare_for_inference(model, raw_memory, page_size=256)
    logits, unchanged = forward_with_memory(model, ids[:, -1:], prepared)
    assert unchanged is prepared  # default extend=False
    logits, extended = forward_with_memory(model, ids[:, -1:], prepared, extend=True)
save_prepared(extended, "prepared.dmem")
restored = load_prepared("prepared.dmem", model=model)
```

Prepared carried memory uses seq Read for incremental queries.

Preparation computes the unchanged causal-prefix admission equation once.
Queries do not rescore admission across the historical bank. Pages retain exact
committed writes, chronological successor writes (even if that successor was
not admitted), original int64 positions, and scalar metadata. Append copies
only touched pages; non-extending queries preserve the input memory.

Each page computes the query/content score once and reuses it for the short,
permanent, and induction reads. Stable softmax merging and query tiling bound
score workspace. The registered inference operator is
`dabsn::prepared_admitted_page`; it has a FakeTensor implementation and is
inference-only. A read over `T` query positions and `N` admitted entries has
work proportional to `T × N`. The bank retains all admitted entries exactly.

Prepared memory is detached inference state. Its baked admission/read-parameter
identity must match the model. Normal parameter updates invalidate that identity;
do not mutate parameters through `.data`, which bypasses PyTorch version tracking.
Use `dabsn.memory.load` for raw `dabsn_memory_v1` and `dabsn_memory_v2` state.
Use `load_prepared` for `dabsn_prepared_memory_v2` and
`dabsn_prepared_memory_v3`. The newer version in each pair carries Capacity
features. `save_prepared` atomically refuses an existing destination unless
`overwrite=True` is explicitly passed.

Capacity is real, not a kernel setting: at width 4096, 1,048,576 committed events
require over 16 GiB for two FP16 value vectors per event plus metadata, before
preparation/query workspace. That all-admitted case cannot fit a 16-GiB T4.
Sparse admission can fit a million-event history with fewer committed events;
that is a different capacity measurement, not evidence for the dense worst case.

## Variable-length CUDA decoding

Use `make_batched_graphed_decoder` for a fixed batch of sequence-language-model
prompts with different lengths. Process each `[1, tokens]` prompt independently
and keep its raw `DABSNMemory`. The decoder copies each bank into fixed-width
storage, tracks a write position per lane, and masks unused slots. `step`
advances all lanes with one CUDA graph replay. The recurrent state, long-read
state, and optional Capacity features all stay per lane.

```python
import torch

from dabsn.memory import forward_with_memory, make_batched_graphed_decoder


@torch.no_grad()
def generate_batch(model, prompts, max_new_tokens):
    # Use a seq language model in eval mode and nonempty int64 prompts on its CUDA device.
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    prefill = [forward_with_memory(model, ids, extend=True, return_hidden=True) for ids in prompts]
    first_scores = torch.cat([model.project_sequence(hidden[:, -1:]) for hidden, _ in prefill])
    token = first_scores[:, 0].argmax(dim=-1, keepdim=True)
    decoder = make_batched_graphed_decoder(
        model, [memory for _, memory in prefill],
        capacity=max(ids.shape[1] for ids in prompts) + max_new_tokens,
    )
    generated = [token]
    for _ in range(max_new_tokens - 1):
        token = decoder.step(token)[:, 0].argmax(dim=-1, keepdim=True)
        generated.append(token)
    return torch.cat(generated, dim=1)
```

The graph takes `[batch, 1]` int64 token IDs on the model's CUDA device.
The bank capacity is the maximum slots per lane, including the prompt and
every token fed into `step`. The longest lane determines the available number
of steps. The output is reused by the next replay. Clone it to retain logits.
`memories()` returns independent, unpadded batch-1 snapshots for the tokens
already fed into the decoder. Use `make_graphed_decoder` for an existing
equal-length batched memory. The application controls lane membership,
sampling, and stopping. [Architecture contract](../ARCHITECTURE.md#carried-state)
