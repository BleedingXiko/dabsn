# DABSN architecture contract

## Tensor shapes

- Sequence input: `[batch, steps, input_dim]`.
- Flat field input: `[batch, cells, input_dim]`.
- Spatial field input: `[batch, height, width, input_dim]`.
- Spatial-temporal field input:
  `[batch, height, width, steps, input_dim]`.
- A block returns one hidden vector per input position. Spatial inputs are
  restored to their spatial layout after the backbone.

Task-specific input adapters transform raw tensors into one of these layouts.
Output heads transform the final hidden width into task predictions.

## Block composition

Use `DABSNCore` for recurrence alone, `DABSNHostMemory` for standalone Read
on host latents, or `DABSNBlock` for Core and Read together. For example,
to put Capacity behind the completed Block in a custom PyTorch model:

```python
from dabsn import CapacityConfig, DABSNBlock, DABSNCapacitySubsystem

cfg = CapacityConfig(mode="sparse", size=128, active_units=4, capacity_ratio=0.5)
block = DABSNBlock(64, 96, 80, "seq")
capacity = DABSNCapacitySubsystem(96, 96, cfg)
h = block(x)
out = h + capacity(h)
```

Here Capacity uses the 96-wide hidden output, giving 48 features per unit.
For parallel placement use `DABSNBlock(64, 96, 80, "seq", capacity=cfg)`
alone. Capacity then reads the original input and uses the 80-wide state,
giving 40 features per unit. For standalone recurrence, pass the state from
`branch, state = capacity(h, return_state=True)` as `initial_features` on
the next chunk.

For integrated behind placement pass `placement="behind"` in the
`CapacityConfig` supplied to the Block or ready-made LM. This applies the
same residual addition before an optional MLP or MoE. Both ordinary and
prepared memory record placement. Older configurations default to parallel.

Behind placement trains with BPTT only. Online credit accepts parallel
Capacity and rejects behind placement with an error.

In a custom model, call `block(x, temporal_state=state)` from
`forward_sequence_online` and return the transformed output and pending state.
The online training runtime performs backward and finalizes the state for the
next chunk. For an ordinary linear head, custom models can compute
`chunked_linear_cross_entropy(h, head.weight, head.bias, targets)` from
`dabsn.runtime` inside their own forward. This reads the weights directly.
Use the head's normal forward when it has hooks or custom projection logic.

Custom models can save a PyTorch state dict with their construction settings.
For a ready-made LM use `model.save_pretrained(directory)` on a local filesystem
supporting hard links, then `DABSNSequenceLM.from_pretrained(directory)`.
This saves model configuration and weights only. Existing files are protected.
For a custom sharded training checkpoint, define `dabsn_checkpoint_config()`
returning a nonempty JSON object identifying the architecture, dimensions,
placements and version. Restore builds on the user's live model and checks
this object before applying tensors. No custom class is imported from the file.
For an untied, plain single-Block v2 LM, use
`migrate_dabsn_checkpoint(source, new_path)` before loading the v3 file.

Each `DABSNBlock` contains:

1. `DABSNCore`, a recurrent novelty-budget-plasticity system.
2. `DABSNRead`, an admitted read over committed writes and carried memory.
3. A learned read gain and an optional state-width projection.
4. An optional layer residual and optional post-DABSN residual MLP.

The core emits the recurrent trajectory `cat[y, budget]` together with novelty,
plasticity, expression, committed write, energy, and saturation signals. The
read combines admitted short memory, successor induction, permanent associative
memory, predictive expectation, and recurrent long memory.

With optional Capacity, let
`d = state_to_hidden(y + read_gain * read + capacity(input))`; the Capacity term
is absent when disabled. See [Capacity](docs/capacity.md) for dense and sparse
recurrence, initialization, training, and state contracts. With both optional additions
enabled, a block returns:

```text
h   = skip(x) + d
out = h + fc2(relu(fc1(mlp_rmsnorm(h))) ** 2)
```

`skip` is identity at equal widths and a bias-free learned projection when a
block changes width. `mlp_rmsnorm` normalizes only the MLP input. `fc2` is
zero-initialized, so the MLP contributes zero at initialization.
`mlp_ratio=None` omits the MLP and its normalization parameters. With
`residual=True`, the block returns `skip(x) + dabsn(x)` before any downstream MoE.

Each model owns one DABSN layer. In BPTT, `mlp_ratio` selects a dense MLP or
`moe` selects sparse experts. Both use the layer's output. Online temporal
credit trains the layer itself, with or without native Capacity inside it.

## Read geometry

Geometry changes memory eligibility, not the core recurrence:

- `seq`: each position can read its causal prefix.
- `field`: each position can read the complete object or field.
- `hybrid`: a learned gate mixes sequence and field reads.

Admission, induction, permanent memory, predictive expectation, retention, and
long memory are shared across all three geometries.

## Carried state

- `DABSNCore.forward_from_state` accepts and returns budget, energy, and
  saturation. The reference, native CPU, and native CUDA core scans propagate
  gradients through that boundary.
- For sequence language-model inference, `dabsn.memory.forward_with_memory`
  accepts explicit carried state. The state includes write history or the
  prepared admitted bank, core and long-read recurrence, and optional Capacity
  features. Ordinary model forwards start with fresh state. The
  [inference state guide](docs/online-temporal-credit-and-prepared-memory.md#prepared-carried-memory-inference)
  covers serialization, independent queries, incremental decode, and CUDA
  batches with distinct prompt lengths.
- Online training uses explicit `OnlineTemporalState` for recurrent state,
  eligibility, and stream identity. See the [training guide](docs/training.md).

## Provider contracts

A registered provider declares:

- Input and output `ValueContract` objects that describe named axes with fixed
  or dynamic extents. For example, the sparse MoE builder checks that a registered
  expert accepts and returns one hidden vector per routed item.
- `ComponentCapabilities` — `eager`, `compile_fullgraph`, `dynamic_shapes`,
  `export`, `cuda_graph`, `activation_checkpoint`, `amp_fp32`, `amp_bf16`,
  `amp_fp16`, `distributed`, `streaming_state`, `world_builder`,
  `dabsn_memory_owner`, `deterministic`, `parallel_plan`. The conformance kit
  checks the applicable declarations for the selected device and execution mode.
- explicit training results — loss terms, reports, and carried state are
  returned through `ComponentOutput` and declared by arity. The conformance
  check fails if the returned loss, report, or state counts differ from the
  declarations. `train_step` adds the returned auxiliary losses to the objective.

Components are produced by registered providers. A provider owns config
validation, the contract it implies, construction, and config-schema migration.
`ComponentSpec` (`component_id`, `provider_key`, `config`, ABI version, schema
version, distribution, version) is the complete portable description of one
component. Component ABI version is 2.

The language-model wrapper sends embeddings through the DABSN layer before any
optional downstream transformation. The layer owns the carried `.dmem` state.

## Conformance

A provider's declared capabilities are verified by a fixed matrix rather than
trusted: `config-schema-and-build`, `dynamic-axis-contract`, `compile-fullgraph`,
`torch-export`, `amp-bf16`, `amp-fp16`, `streaming-state-carry`,
`determinism-declaration`, `fsdp-wrapping`, and the fake-tensor and CUDA-graph
checks. Hardware-dependent checks report a skip when the required execution
environment is unavailable. Sparse MoE routing uses expert counts known at
runtime and declares whole-graph tracing unsupported.

## Runtime contract

The public model API is identical across three runtime families:

- `reference`: eager PyTorch.
- `cpu`: C++/OpenMP core, admitted-read, long-memory, permanent-memory, and
  local-field kernels with backward support.
- `cuda`: Triton core, admitted-read, long-memory, permanent-memory, and local
  field kernels with backward support.

Call `dabsn.kernels.enable(backend, required=True)` before model execution to
require a native runtime. Backend selection is process-wide because activation
installs dispatch hooks on the core and read classes. Required native execution
raises rather than silently switching runtime families.

CUDA paths include a persistent core scan and BPTT reverse, fused online replay,
a fused three-way admitted read, coupled long-memory scans, and grouped Capacity
GEMMs. Read backward recomputes scores without materializing a full `[B,T,N]`
score tensor. On supported configurations, fused kernels use deterministic
reductions without data atomics and support CUDA-graph capture. BPTT core GEMMs,
fused reads, and grouped Capacity GEMMs use 16-bit operands under FP16/BF16
autocast with FP32 accumulation. The online core retains FP32 operands and
tapes. FP32 GEMMs follow `torch.get_float32_matmul_precision()`.

See the [training guide](docs/training.md) for sparse-aware optimizer setup,
both cross-entropy paths, precision, gradient accumulation, and update order.

### Route selection and overrides

Where several exact CUDA routes exist for a shape (core scan layouts; fused or
chunked read), the faster one is measured on first use per shape bucket and
cached per GPU in `~/.cache/dabsn/autotune.json`, the way cuDNN benchmark mode
picks convolution algorithms. Nothing is measured during CUDA-graph capture,
compilation or `torch.distributed` runs. The large-batch core layout replays its
timestep loop as one CUDA graph per shape, so its speed does not depend on the
host's kernel-launch rate. Under `torch.distributed`, ranks read the cached
routes but never measure (every rank must take the same route), so for
multi-GPU training run one single-process step of the same shapes first to fill
the cache.

### Manual kernel selection

Core timing trials use at most 512 synthetic steps for BPTT and online
credit. Eligibility and the cache key still use the workload's sequence
length. The best route on a shortened trial can differ from the best route
on a full sequence.

Automatic selection is the default. Inspect the available names and pin just
the decisions you want for a complete forward and backward pass.

```python
from dabsn.kernels import kernel_choices, kernel_options

print(kernel_options())  # decision names and possible values
with kernel_choices(read="chunked", core="stepwise"):
    loss = training_loss(model, batch)
    loss.backward()

with kernel_choices(read="flash", flash_fwd="triton", flash_bwd="triton"):
    output = model(inputs)
```

Choices apply process-wide, including PyTorch backward workers. Avoid overlapping
independent jobs in one process. The context restores previous choices on exit,
including exceptions. A nested
`read="auto"` clears an outer Read choice. Pins bypass measurement and cached
winners for that decision. Automatically tuned dependencies keep separate cache
keys under each policy. No cache editing is required.

The catalog spans devices and shapes. A decision only applies when execution
reaches it. For example, Flash tiles apply to Triton Flash, and grouped ReLU²
tiles apply to the corresponding expert implementation. Shape-specific candidate
checks can raise `KernelChoiceError`. Hardware support, explicit backend flags
and execution guards still apply. Keep environment overrides unset when using
the API. Set the same choices on every distributed rank and before graph capture.
Rebuild captured graphs to change recorded choices. Compiled regions can bypass
eager tuning decisions.

### Environment overrides

```bash
export DABSN_TRAIN_READ_BACKEND=fused    # fused | dense_chunked | dense | flash
export DABSN_INFER_READ_BACKEND=fused    # fused | auto
export DABSN_LONG_BACKEND=fused          # fused | linrec
export DABSN_CORE_PERSISTENT=1           # 0 restores earlier core routes
export DABSN_AUTOTUNE=1                  # 0: fixed thresholds instead of measured routes
export DABSN_STEPWISE_GRAPH=1            # 0: launch every core timestep
export DABSN_READ_CHUNKED_RAW=1          # 0: chunked read on normalized copies
export DABSN_CPU_INFER_DIRECT=1          # 0: CPU inference through the registered op
export DABSN_CPU_DECODE_READ=1           # 0: CPU decode read in PyTorch ops
export DABSN_CPU_LONG_NATIVE=1           # 0: CPU long-memory inference scan in PyTorch ops
export DABSN_ONLINE_OPERANDS=fp32         # bf16_forward | bf16: online core products with bf16 operands (opt-in)
export DABSN_READ_CHUNK_SCORES=33554432  # scores per chunked-read block (default sized to GPU memory)
export DABSN_DISTRIBUTED_PREFLIGHT_TIMEOUT=120  # seconds for the startup all-reduce; 0 skips
```

## Persistence contract

A DABSN SafeTensors checkpoint stores weights, the single-layer model
configuration, a configuration digest, and shared tensor names. Metadata is
canonical JSON under explicit size, nesting, and value limits.

Saving validates the schema, checks tensor and metadata consistency, writes to a
temporary file, flushes and synchronizes it, and atomically replaces the target.

The loader checks the v3 manifest and reconstructs the model from its saved
configuration. Third-party expert providers require explicit trust or direct
registration.

## Package map

- `dabsn.config`: layer specifications and model configuration.
- `dabsn.adapters`: built-in adapters and registration APIs.
- `dabsn.core`: recurrence, carried-state execution, and the tensor-parallel core.
- `dabsn.read`: admitted, permanent, long, unified, and local-field reads.
- `dabsn.memory`: carried `.dmem` state and bank replay across calls.
- `dabsn.model`: blocks, backbones, task models, and language models.
- `dabsn.components`: the component ABI — value contracts, capabilities,
  declared results, specs, bindings, the provider registry, and parallel plans.
- `dabsn.providers`: the built-in providers (`dabsn:block`,
  `dabsn:residual_mlp`, `dabsn:sparse_moe`).
- `dabsn.moe`: routers, expert groups, dropless dispatch, and the sparse MoE
  component.
- `dabsn.ops`: registered custom operators used by dispatch.
- `dabsn.conformance`: the public capability conformance matrix.
- `dabsn.events`: structured observability and strict fallback semantics.
- `dabsn.benchmarking`: hardware fingerprints, timed reports with confidence
  intervals, and operator traces.
- `dabsn.checkpoint`: self-describing SafeTensors save, load, and migration.
- `dabsn.kernels`: runtime selection, native primitives, and status reporting.
- `dabsn.runtime`: training steps, optimizer and cross-entropy APIs, gradient
  accumulation and checks, evaluation, inference, export, and CUDA-graph capture.
- `dabsn.distributed`: DDP/FSDP setup, DABSN-block sharding, tensor and expert
  parallelism, mixed precision, gradient accumulation, portable SafeTensors
  export, and reshardable distributed training checkpoints.
- `dabsn.pretrain`: mmap-backed next-token pretraining and exact corpus-stream
  resume.

## Distributed execution

Four parallelism kinds ship, and they answer different questions.

**FSDP** runs under `torchrun` with `FULL_SHARD`, `use_orig_params=True`, and an
auto-wrap policy over `DABSNBlock`. It shards parameters, gradients, and
optimizer state while distributing independent batch examples across workers.
**FSDP2** uses composable `fully_shard` on the component boundaries and root
module. **DDP**
replicates the model and reduces gradients across batch shards.

Distributed startup runs a one-element all-reduce before building the parallel
topology. This applies both to `setup_distributed` and when DABSN wraps a model
using an externally initialized process group. The deadline covers collective
launch, completion, and GPU result readback. Set
`DABSN_DISTRIBUTED_PREFLIGHT_TIMEOUT` in seconds (120 by default, `0` to skip).
A probe that misses the deadline or returns the wrong sum attempts to abort the
process group and raises `DistributedPreflightError` with backend-specific
diagnostics.

**Tensor parallelism** splits the recurrent hidden dimension itself:
`TensorParallelDABSNCore` gives each worker a contiguous set of state units and
the matching rows of the recurrent matrix. Because a unit's next state depends on
*every* unit's current state, the recurrence gathers the full activation at every
step; that per-step collective is required by the mathematics, not an
implementation choice. The gather and the recurrent product are one autograd
node, dispatching to a fused symmetric-memory collective where the interconnect
supports it and to an explicit gather-then-matmul everywhere else — the same
arithmetic either way. The backward is a reduce-scatter: every worker holds a
partial gradient for every unit, so omitting it yields a forward that matches
exactly and gradients that are quietly incomplete.

**Expert parallelism** distributes MoE experts across workers and exchanges
assignments by rank, returning every assignment in its original order. Variable
all-to-all split sizes make this path incompatible with CUDA-graph capture
unless a separately proven static communication plan is supplied.

Pipeline and context parallelism do not ship.

Portable save collectively materializes the full model and optimizer on rank
zero. Sharded save uses PyTorch Distributed Checkpoint so model and optimizer
state remain distributed and may be resharded at load. Consolidating that state
to one SafeTensors file still requires enough rank-zero host memory for the
complete model.
