# Component ABI

The component ABI describes registered providers and their tensor and PyTree
contracts. Provider lookup, schema migration, and contract validation happen
during construction.

A portable provider defines a stable namespaced key, component ABI version,
configuration schema version, validation, an immutable input/output contract,
a builder, and named schema migrations. Installed providers use the
`dabsn.components.v2` entry-point group. Installed code is indexed without
being imported; execution requires explicit trust or direct registration.

In the language-model wrapper, the token embedding feeds the single DABSN layer.
An optional downstream MLP or MoE receives the layer's output.

The framework recognizes distinct native regimes through contracts rather than
architecture names:

- individual-H routing exposes a complete H-world as each routing item;
- H-native components may make H their internal sequence axis;
- structure-native components retain declared temporal, spatial, node, or item
  axes such as `[B,T,H]`, `[B,Y,X,H]`, or `[B,N,H]`.

Modules own their internal reshaping, masks, state, causality, and kernels.
DABSN neither creates a universal attention mask nor converts layouts at a
component boundary.

Models with auxiliary terms expose `forward_with_terms()` and a fixed `ComponentOutput`. Providers
statically declare auxiliary loss and report names/reductions. Lifecycle hooks
run only after a real optimizer step, excluding accumulation microbatches and
AMP-skipped updates when the caller uses `dabsn.runtime.apply_optimizer_step`
or `train_step`. See the [training guide](../training.md).

Use:

```shell
dabsn component check acme.component --config component.json --trust-provider
```

The trust flag authorizes that installed provider for the process. It does not
grant arbitrary import paths, execute checkpoint metadata, or weaken canonical
configuration limits.
