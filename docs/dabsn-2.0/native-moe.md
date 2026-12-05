# Native sparse MoE

`SparseMoEComponent` is an ordinary component, not a branch in `DABSNBlock`.
Its production dispatch is dropless: N routed items with top-k K always produce
exactly N×K assignments. Assignments are stably grouped by expert, executed,
weighted, and scattered back to their original items. There is no implicit
capacity factor or token-dropping fallback.

The built-in fast expert group stores weights as `[expert,input,output]` and
supports four execution backends:

- `auto` (default): probes the installed PyTorch runtime, device capability,
  dtype, and tensor alignment to select native `torch._grouped_mm` (`grouped`)
  when supported, otherwise bounded-padding bucketed `torch.bmm` (`bmm`) when
  expert offsets are provided, and `reference` as fallback.
- `grouped`: native `torch._grouped_mm`, casting operands at the GEMM boundary
  under autocast while preserving master parameter precision. Fails loudly
  at backend validation or dispatch if the runtime, device, dtype, or alignment
  cannot run it.
- `bmm`: bucketed `torch.bmm` batching active experts with similar token counts
  and bounded padding waste. The implementation accepts FP32, FP16, BF16, and
  FP64. Execution uses the installed PyTorch device's `torch.bmm` support.
- `reference`: per-expert loop for comparison with the grouped implementations.

Call `validate_backend(device=..., dtype=...)` before training to resolve or
reject the configured backend early, and inspect `last_backend` after a forward
pass to verify which backend actually executed.

The provider config controls:

- router policy (`switch` or `aux_loss_free`);
- top-k and expert count;
- balance coefficient for Switch routing;
- normalization (`none` or `rmsnorm`);
- residual behavior;
- routing granularity;
- built-in grouped ReLU² experts or registered `expert_specs`.

Registered expert specs make attention, a whole H-native transformer, CNN,
SSM/RWKV, another MoE, or future modules portable without DABSN source edits.
Nested configs are bounded before provider code executes.

Use BPTT for downstream MoE. For examples of including declared routing losses
and applying post-update router hooks, see the [training guide](../training.md).

`ExpertParallelExpertGroup` shards any ordinary expert group evenly across a
process group. Its differentiable all-to-all exchange preserves every
assignment and restores original order. Variable split sizes mean this path
does not claim CUDA-graph compatibility; a static distributed capture path must
be proven separately before such a capability is advertised.
