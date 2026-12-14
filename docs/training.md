# Training DABSN

Use DABSN models in your application's PyTorch training loop. The framework
supplies the model, training step, sparse-aware optimizer, cross-entropy
implementations, gradient handling, distributed wrappers, and checkpoint APIs.
The application chooses the dataset, objective, optimizer settings, schedule,
and checkpoint cadence.

For scripts that used `dabsn train`, use `train_step` as shown below. For
fine-tuning, load existing weights with `load_dabsn` and create a fresh optimizer.
For the memory-mapped next-token loop previously exposed as `dabsn pretrain`,
call `dabsn.pretrain.pretrain_next_token` with a `DABSNPretrainConfig`.

## Choose an update path

| Workload | Use |
| --- | --- |
| Continuous features or an application-specific task | `DABSNModel` or `DABSNTaskModel` with `dabsn.runtime.train_step` and a task loss |
| Next-token language modeling with BPTT | `DABSNSequenceLM`, `forward_hidden`, and `chunked_linear_cross_entropy` to combine readout and loss |
| A downstream MLP or a sparse MoE | BPTT. `train_step` adds declared auxiliary loss terms and runs model hooks after an applied update |
| Bounded chunks with online temporal credit | `temporal_credit="online"`, `initial_online_temporal_state`, and `train_step(..., temporal_state=state)` |
| Any model with sparse Capacity | `build_training_optimizer` routes Capacity rows to SparseAdam and other parameters to AdamW |

## Supervised BPTT

`train_step` runs a complete update. Supply class IDs as `torch.long` for
cross-entropy or floating-point targets for mean squared error. Pass
`loss_fn(output, targets)` for a custom objective. Use `metrics_callback` to
receive declared component losses and reports.

```python
import torch

from dabsn import DABSNModel
from dabsn.runtime import build_training_optimizer, train_step

model = DABSNModel(
    input_dim=8, out_dim=3, hidden_dim=12, state_dim=10,
    read_geometry="seq", output_adapter="token",
)
optimizer = build_training_optimizer(model, lr=1e-3, weight_decay=0.0)
inputs = torch.randn(2, 16, 8)
targets = torch.randint(0, 3, (2, 16))
loss = train_step(model, inputs, targets, optimizer)
```

For a custom BPTT loop with component auxiliary losses, use
`model.forward_with_terms(inputs)` or the prepared distributed module's
`with_terms=True` forward, and add `result.loss_terms` to the primary loss.
`apply_optimizer_step` runs component lifecycle hooks after successful updates,
including the router update for auxiliary-loss-free MoE. See the
[component ABI](dabsn-2.0/component-abi.md) and [native MoE guide](dabsn-2.0/native-moe.md).

## Language modeling and cross-entropy

Use `chunked_linear_cross_entropy` when you have hidden activations and the
linear readout weights. When chunking is active, it projects and scores a
bounded group of token positions at a time, then recomputes those logits in
backward. This avoids allocating the full batch-by-sequence-by-vocabulary
logit tensor. Prepare shifted targets in the caller and set ignored target
positions to `-100` or pass a different `ignore_index`.

```python
import torch

from dabsn import DABSNSequenceLM
from dabsn.runtime import (
    apply_optimizer_step,
    build_training_optimizer,
    chunked_linear_cross_entropy,
)

model = DABSNSequenceLM(vocab=256, hidden_dim=64, state_dim=48)
optimizer = build_training_optimizer(model, lr=1e-3, weight_decay=0.0)
ids = torch.randint(0, model.vocab, (2, 65))

optimizer.zero_grad(set_to_none=True)
hidden = model.forward_hidden(ids[:, :-1])
loss = chunked_linear_cross_entropy(
    hidden, model.readout.weight, model.readout.bias, ids[:, 1:],
)
loss.backward()
apply_optimizer_step(model, optimizer)
```

When logits already exist, use `chunked_cross_entropy_from_logits`. This is
the default classification loss path in `train_step`. For large logits, it
automatically selects the fused Triton kernel on supported CUDA tensors with
contiguous vocabulary rows and FP32, BF16, or FP16 dtype. The fused kernel
operates on the existing logits without allocating a full FP32 copy. The
chunked PyTorch path bounds the temporary upcast on other configurations.

Both helpers use a default budget of `2**24` logit elements and use a
single-shot PyTorch loss when the logits fit within the budget. Set an explicit
`chunk_budget` per call or set `DABSN_LOSS_CHUNK_SCORES` process-wide. The value
`off` selects the single-shot path. `DABSN_FUSED_CE=0` disables the Triton
kernel and leaves the chunked PyTorch route available. The hidden-to-loss
helper and the Triton kernel over existing logits are separate optimizations.

## Online temporal credit and Capacity

Choose `temporal_credit="online"` to carry DABSN recurrent and eligibility
state across bounded training chunks. Use the returned state on the next call.
Use `reset_each_batch` for independent batches or `carry_lanes` with stable
stream IDs and explicit resets when a lane changes streams. Use one completed
field per chunk for field and hybrid Read. Choose BPTT for downstream MLPs and
MoEs. The [online training reference](online-temporal-credit-and-prepared-memory.md#online-training)
has an executable state initialization and update example.

`build_training_optimizer` accepts ordinary AdamW options and caller-supplied
parameter groups. For sparse Capacity it applies SparseAdam to unit-indexed
rows with zero weight decay and AdamW to remaining parameters. For ordinary
decay/no-decay grouping, pass `dabsn_adamw_param_groups(model, weight_decay)`
as `params`. See the [Capacity optimizer and state contract](capacity.md#training-and-state).

## Precision, accumulation, and distributed execution

- Use `dabsn.kernels.enable("cpu", required=True)` or `enable("cuda", required=True)`
  to require a native backend. `dabsn.kernels.status()` reports activation.
  See the [runtime contract](../ARCHITECTURE.md#runtime-contract) for dispatch,
  precision, and supported routes.
- Where several CUDA routes exist, DABSN times them on first use and caches the
  winner. To skip that measurement or override a choice, pin decisions for the
  forward and backward pass with `kernel_choices`; `kernel_options()` lists the
  names and values. Set the same choices on every distributed rank and before
  graph capture. See [manual kernel selection](../ARCHITECTURE.md#manual-kernel-selection).

  ```python
  from dabsn.kernels import kernel_choices

  with kernel_choices(read="chunked", core="persistent"):
      loss = train_step(model, inputs, targets, optimizer)
  ```
- Use `autocast_context` for the forward and loss. `make_grad_scaler` provides
  a scaler for supported FP16 CUDA execution. `train_step` accepts `scaler`
  and optional `clip_grad_norm` and coordinates the update.
- In an application-owned accumulation loop, clear gradients once per update,
  weight microbatch losses for the intended objective, and backpropagate each
  contribution. After accumulation, call the optimizer's `prepare_gradients()`
  when present. With AMP scaling, call
  `dabsn.runtime.optimizer.unscale_training_gradients` before optional
  `dabsn.runtime.clip_grad_norm`. Finish with `apply_optimizer_step` and reset
  gradients for the next update. Use `no_sync_context` for accumulation on
  supported distributed wrappers.
- For fixed-shape CUDA graph training, pair `make_graphed_train_callable` with
  `ManualGradientAccumulator` to combine independent replay gradients. Install
  the accumulated gradients before unscaling or clipping and reset after the
  update. `dabsn.runtime.graph.make_graphed_online_step` supports a fixed-shape
  online CUDA path with vectorized eligibility and an explicit bank capacity.
  Use each capture mode within its supported model and parallelism contract.
- Use `setup_distributed` and `prepare_distributed_model` for DDP or CUDA
  FSDP/FSDP2 and declared model-parallel axes. Configure the wrapper before
  constructing its optimizer. The [distributed contract](../ARCHITECTURE.md#distributed-execution)
  covers tensor and expert parallelism, parameter placement, and preflight.

This BPTT update function accepts an application loss callback. Supply each
microbatch with its contribution to the update mean. For token losses, weight
each microbatch by its number of supervised tokens divided by the update's
total supervised tokens. With data-parallel gradient averaging, account for
the size of the data group when deriving weights for unequal token counts.

```python
from dabsn.runtime import (
    apply_optimizer_step, autocast_context, clip_grad_norm, no_sync_context,
)
from dabsn.runtime.optimizer import unscale_training_gradients


def accumulated_update(model, optimizer, microbatches, loss_for_batch, device,
                       *, precision="fp32", scaler=None, max_grad_norm=None):
    if not microbatches:
        raise ValueError("an update needs at least one microbatch")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for index, (batch, weight) in enumerate(microbatches):
        with no_sync_context(model, synchronize=index == len(microbatches) - 1):
            with autocast_context(device, precision):
                loss = loss_for_batch(model, batch) * weight
            (scaler.scale(loss) if scaler is not None else loss).backward()
    prepare = getattr(optimizer, "prepare_gradients", None)
    if callable(prepare):
        prepare()
    if scaler is not None:
        unscale_training_gradients(optimizer, scaler)
    if max_grad_norm is not None:
        clip_grad_norm(model, max_grad_norm)
    return apply_optimizer_step(model, optimizer, scaler=scaler)
```

Use the boolean result to advance an update-based scheduler after an applied
update. For activation recomputation, `grad_checkpoint=True` applies to the
plain BPTT backbone forward. Component-term forwards and CUDA graph capture
use the corresponding capture-safe execution paths.

## Verify and save

Use `verify_gradients` on a representative batch to check gradient connectivity
and finiteness. Verify a real update when changing precision, clipping,
accumulation, or optimizer behavior. For a registered provider, use
`check_component` to verify its declared capabilities. Native MoE also exposes
`validate_backend` and `last_backend` for expert dispatch.

- **Model weights** use `save_dabsn` and `load_dabsn` with a self-describing
  SafeTensors file. This is also the route for weights-only initialization.
- **Training resume** uses `save_sharded_training_checkpoint` and
  `load_sharded_training_checkpoint`, or `save_distributed_dabsn` with an
  optimizer sidecar where the topology supports it. Restore the sidecar with
  `load_distributed_optimizer`, which returns the saved step or `None` if the
  sidecar is missing. Preserve the optimizer,
  update position, data order, random number generator state, and any scheduler
  or scaler state your loop uses. Save at an update boundary unless the
  checkpoint also preserves pending accumulated gradients.
- **Online training resume** also preserves the recurrent and eligibility
  state, stream IDs, and chunk settings. Use `online_training_state_dict` and
  `load_online_training_state` with your training checkpoint. Serialize after
  the replay has completed. See the [persistence contract](../ARCHITECTURE.md#persistence-contract).

## Evaluate and deploy

`dabsn.runtime.evaluate` runs no-grad forwards over `(inputs, targets)` batches
and averages the batch losses. For a token-weighted corpus metric, accumulate
the token loss sum and the supervised token count. For an autoregressive model,
evaluate generation separately using the same tokenization, prompt format,
and inference state as deployment.

Use `dabsn.runtime.export_dabsn` for SafeTensors weights or `torch-export`
where the model's operators support export. Reload the exported weights and
check representative outputs through the intended inference entry point. See
the [inference state guide](online-temporal-credit-and-prepared-memory.md#prepared-carried-memory-inference)
for incremental execution.

Use `dabsn.benchmark_callable` to measure warmed update time, throughput, and
CUDA peak memory. Time representative updates with forward, backward, and the
optimizer step to measure the complete update. Record configuration, precision,
and actual kernel selection alongside the result.
