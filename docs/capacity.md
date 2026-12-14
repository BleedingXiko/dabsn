# Optional native Capacity

Capacity is a native branch of the DABSN layer. It sees the same experience as
Core and adds its output alongside Read before the state-to-hidden projection.

```text
state_to_hidden(core_state + read_gain * read + capacity(input))
```

Capacity is optional in both BPTT and online temporal credit. A downstream MLP
or MoE consumes the completed layer output and requires BPTT.

This is the default, parallel placement. With
`CapacityConfig(..., placement="behind")`, Capacity instead reads the completed
layer output and adds its contribution to it, before an optional MLP or MoE.
Behind placement trains with BPTT only; online credit rejects it with an error.
Ordinary and prepared memory record the placement. See
[block composition](../ARCHITECTURE.md#block-composition).

## Construction

```python
from dabsn import CapacityConfig, DABSNModel

model = DABSNModel(
    input_dim=8, out_dim=3, hidden_dim=12, state_dim=10,
    read_geometry="seq", output_adapter="token",
    temporal_credit="online",
    capacity=CapacityConfig(mode="sparse", size=64, active_units=8),
)
```

Pass a `CapacityConfig` or a mapping with `mode` and `size`. Sparse mode
also requires `active_units`. The same settings apply in the LM constructor,
pretraining config, and JSON configs. Capacity runs with seq, field, and
hybrid Read. For BPTT without Capacity, omit the `capacity` argument.

### Expansion ratio and gated activations

- `capacity_ratio` (default `None`): optional MLP-style internal expansion
  ratio per Capacity unit relative to the Core width (`state_dim`). For
  example, with `input_dim=state_dim=768`, `capacity_ratio=4.0` gives each unit an
  internal transformation of `768 -> 3072 -> 768` (`5.0` gives
  `768 -> 3840 -> 768`) without changing `size`, `active_units`, or sparse
  bucket addressing. Omitting `capacity_ratio` preserves existing scalar-unit
  parameter and state shapes.
- `activation` (default `"tanh"`): chooses the unit input nonlinearity:
  - `"tanh"`: standard `tanh(key(x) + bias)` activation.
  - `"swiglu"`: parameter-free RMSNorm on the input followed by
    `silu(gate(x_norm)) * (key(x_norm) + bias)`, preserving exact row-local
    online temporal credit.
  - `"bounded_gate"`: `sigmoid(gate(x)) * tanh(key(x) + bias)`, adding a
    multiplicative write gate. From zero initialization, the recurrent features
    remain bounded by the activation range.

Output weights and bias start at zero. Keys and optional gate weights use a
normal initialization with standard deviation 0.10. Dense mode updates every unit. Sparse mode
uses fixed geometric addressing, with reproducible `address_seed`, flat or
product addressing, and exactly `active_units` selected units per experience.
Unselected recurrent features and eligibility entries retain their state. There
is no learned router.

## Training and state

See the [training guide](training.md) for the complete update sequence and
cross-entropy options.

Use `dabsn.runtime.build_training_optimizer(model, ...)` with normal AdamW
options. With sparse Capacity, it owns SparseAdam for Capacity's unit-indexed
row parameters (`key`, optional `gate`, `bias`, `retention_logit`, and `value`)
and AdamW for other parameters, including the gain. Sparse rows have zero
weight decay. Without sparse Capacity it returns ordinary AdamW. The combined
optimizer exposes parameter groups, scheduler access, zeroing, stepping, and
state serialization.

Ordinary backpropagation keeps ordinary gradient behavior. The optimizer's
`prepare_gradients()` converts Capacity rows to coalesced COO at the explicit
optimizer boundary. Call it after accumulation and before AMP unscaling or
optional clipping in custom training loops. Framework training handles this
boundary. Online temporal credit returns sparse row contributions directly and
carries recurrence and eligibility through the existing online state API.
The ordinary backward and online current-step input credit remain distinct.

`dabsn.runtime.train_step(..., scaler=scaler)` handles AMP scaling, gradient
preparation, unscaling, and the coordinated optimizer update. Custom distributed
AMP loops use `dabsn.runtime.optimizer.unscale_training_gradients(optimizer,
scaler)` after preparation and before optional clipping; it supports FSDP2's
mixture of distributed tensors and provider-owned Capacity rows.

DDP synchronizes coalesced sparse row contributions at the optimizer boundary.
FSDP, FSDP2, and tensor-parallel providers assign complete Capacity rows to their
owners and keep SparseAdam state with those rows. Recurrent features and
eligibility remain local to each stream. Use the framework's distributed
gradient verification and optional clipping helpers with this optimizer; they
operate on sparse values without converting the gradient to a dense tensor.

Model checkpoints include configuration, addressing buffers, and
parameters. Online checkpoints also record the Capacity contract and carried
state; a different addressing configuration is rejected. Ordinary and prepared
memory carry Capacity features through prompt ingestion and generation.
Read-only queries leave the supplied memory unchanged. Memory payloads containing
Capacity recurrent state use a new version so an older reader cannot silently discard these features;
existing memory files without Capacity remain supported.

## Execution and verification

Reference, native C++ CPU, and Triton CUDA implementations share the same
addressing and recurrence contracts. Native sparse execution selects rows before
key and output projection. Backend selection and observed execution are exposed
through the kernel controls. Check the observed backend for the actual dtype
and configuration. Gated CUDA Capacity uses the reference path for FP64 input.

Native mixed precision retains FP32 accumulation and eligibility, with FP16 or
BF16 projection operands where supported. FP64 remains available for numerical
reference comparisons. Each Capacity subsystem exposes `last_backend` and
`last_precision` after execution so callers can inspect the selected path.

For CUDA graph training, use `make_graphed_train_callable` and the framework
gradient accumulator or optimizer. Sparse replay writes fixed-size row
contributions; gradient finalization coalesces them outside capture. Carried
state must be supplied as tensor arguments or registered module buffers so graph
preparation can restore it after warmup. Actual replay advances that state once.

CUDA correctness, supported mixed precision, multi-GPU behavior, capture, and
performance require execution on the corresponding hardware. A reduced active
row count describes computation, not a measured speedup. Compare warmed
execution separately from compilation, and report optimizer cost and memory
alongside kernel timing.

## Empirical pilot reference (non-default)

To provide concrete context for `activation` and `capacity_ratio` relative to
built-in sparse MoE, the table below summarizes a matched 200-step
early-training pilot (13.1M tokens per arm) on one NVIDIA A40 (48 GB, `sm_86`,
PyTorch 2.8, BF16 autocast). This is a short pilot measuring throughput, peak
VRAM, and validation cross-entropy only—not a full-horizon generation
evaluation—and does not change any framework default (`activation="tanh"`,
`capacity_ratio=None`).

- **Base model:** single-layer `DABSNSequenceLM(vocab=8192, hidden_dim=768, state_dim=768, read_geometry="seq", residual=True)`
- **Matched budget & objective:** `batch=16`, `accum=2`, `context=2048` (65,536 tokens/update), 200 optimizer steps, `lr=3e-4` (50-step linear warmup, cosine decay to `0.1x`), `weight_decay=0.1` on dense body matrices, `clip=1.0`, seed `42`, joint text/dialogue corpus with 80/20 text/assistant loss weighting, and ~167.3M–167.9M total parameters. Each arm selects one sixth of its Capacity units or experts per token.

| Arm | Configuration | Params / Active | Backend | Throughput | Peak VRAM | Val Text CE (200) | Val Chat CE (200) |
|---|---|---|---|---|---|---|---|
| `cap_swiglu` | `size=65280`, `active_units=10880`, `activation="swiglu"` | 167.3M / 41.8M | `cuda_triton` | 71,924 tok/s | 18.46 GB | **5.364** | **5.170** |
| `moe_auto_bmm` | `experts=30`, `top_k=5`, `inner_dim=3280`, `aux_loss_free`, `rmsnorm`, `backend="auto"` | 167.9M / 41.9M | `bmm` | **75,401 tok/s** | **13.16 GB** | 5.438 | 5.242 |
| `cap_tanh` | `size=98304`, `active_units=16384`, `activation="tanh"` | 167.9M / 41.9M | `cuda_triton` | 63,751 tok/s | 22.06 GB | 6.207 | 6.007 |
| `cap_ratio_4p25_tanh` | `size=30`, `active_units=5`, `capacity_ratio=4.25`, `activation="tanh"` | 167.3M / 41.8M | `cuda_triton` | 75,122 tok/s | 16.53 GB | 6.208 | 6.029 |
| `cap_bounded_gate` | `size=65280`, `active_units=10880`, `activation="bounded_gate"` | 167.3M / 41.8M | `cuda_triton` | 72,502 tok/s | 18.37 GB | 6.419 | 6.248 |

Observed takeaways at this 200-step horizon:

- **`activation="swiglu"`** achieved the lowest validation text and chat CE at matched parameter count and 1/6 sparsity (−0.84 nats vs. `tanh`, −0.07 nats vs. `moe_auto_bmm`) while running 12.8% faster and using 3.6 GB less VRAM than `cap_tanh`.
- **`capacity_ratio=4.25`** with `tanh` differed from `cap_tanh` by +0.001 text CE and +0.022 chat CE. It increased throughput by 17.8% and reduced peak VRAM by 5.5 GB.
- **`activation="bounded_gate"`** trailed both `swiglu` and `tanh` on validation CE at 200 steps.
