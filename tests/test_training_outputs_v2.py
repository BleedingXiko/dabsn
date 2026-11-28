import pytest
import torch
import torch.nn as nn

from dabsn import (
    ComponentOutput,
    DABSNSequenceLM,
    DistributedState,
    ParallelAxis,
    ParallelExecutionContext,
    ParallelExecutionReceipt,
    ParallelTopology,
    ResultDeclaration,
)
from dabsn.distributed import DABSNSequenceModule, clip_grad_norm, reduce_declared_results
from dabsn.runtime import ManualGradientAccumulator
from dabsn.runtime.api import apply_optimizer_step, train_step, verify_gradients


def _model():
    model = DABSNSequenceLM(
        19, 6, moe={"experts": 3, "top_k": 1, "inner_dim": 8,
                     "router": "switch", "balance_coefficient": 0.1},
    )
    module = model.backbone.moe
    module.lifecycle_calls = 0
    original = module.post_optimizer_step

    def on_step():
        module.lifecycle_calls += 1
        original()

    module.post_optimizer_step = on_step
    return model, module


def test_all_public_model_wrappers_return_fixed_component_output():
    model, _ = _model()
    result = model.forward_with_terms(torch.randint(0, 19, (2, 4)))
    assert isinstance(result, ComponentOutput)
    assert result.value.shape == (2, 4, 19)
    assert len(result.loss_terms) == 1
    assert len(result.reports) == 10
    assert result.next_state == ()


def test_generic_trainer_adds_auxiliary_loss_and_runs_lifecycle_after_step():
    torch.manual_seed(9)
    model, component = _model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    inputs = torch.randint(0, 19, (2, 4))
    targets = torch.randn(2, 4, 19)
    before = component.router.proj.weight.detach().clone()
    observed = train_step(
        model,
        inputs,
        targets,
        optimizer,
        loss_fn=lambda output, target: (output - target).square().mean(),
        clip_grad_norm=1.0,
    )
    assert observed > 0
    assert not torch.equal(component.router.proj.weight, before)
    assert component.lifecycle_calls == 1


def test_gradient_preflight_rejects_a_disconnected_trainable_component():
    class DetachedComponent(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(6))

        def forward(self, value):
            return value + self.weight.detach()

    with pytest.raises(RuntimeError, match="model"):
        verify_gradients(DetachedComponent(), torch.randn(2, 4, 6), compile_forward=False)


def test_task_neutral_runtime_preserves_structured_values_for_user_loss():
    class StructuredComponent(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(3, 2)

        def forward(self, value):
            return {"prediction": self.projection(value["observations"])}

    graph = StructuredComponent()
    optimizer = torch.optim.SGD(graph.parameters(), lr=0.05)
    inputs = {"observations": torch.randn(2, 4, 3)}
    targets = {"actions": torch.randn(2, 4, 2)}

    loss = train_step(
        graph,
        inputs,
        targets,
        optimizer,
        loss_fn=lambda output, target: (
            output["prediction"] - target["actions"]
        ).square().mean(),
    )
    assert loss > 0.0
    rows = verify_gradients(graph, inputs, compile_forward=False)
    assert rows[0]["component"] == "model"
    assert rows[0]["ok"] is True


def test_unaugmented_model_training_output_has_empty_static_terms():
    model = DABSNSequenceLM(vocab=19, hidden_dim=6)
    result = model.forward_with_terms(torch.randint(0, 19, (2, 4)))
    assert result.value.shape == (2, 4, 19)
    assert result.loss_terms == ()


def test_distributed_sequence_wrapper_returns_terms_through_normal_forward():
    model, component = _model()
    wrapped = DABSNSequenceModule(model)
    result = wrapped(torch.randint(0, 19, (2, 4)), with_terms=True)
    assert isinstance(result, ComponentOutput)
    assert len(result.loss_terms) == 1
    wrapped.post_optimizer_step(step_applied=False)
    assert component.lifecycle_calls == 0
    wrapped.post_optimizer_step(step_applied=True)
    assert component.lifecycle_calls == 1


def test_declared_distributed_report_reductions_are_owned_and_exact(monkeypatch):
    monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda group=None: 2)
    calls = []

    def all_reduce(value, *, op, group=None):
        calls.append(op)
        value.mul_(2)

    monkeypatch.setattr("torch.distributed.all_reduce", all_reduce)
    values = tuple(torch.tensor(float(index + 1)) for index in range(4))
    declarations = (
        ResultDeclaration("mean", "mean", "framework"),
        ResultDeclaration("sum", "sum", "framework"),
        ResultDeclaration("none", "none", "framework"),
        ResultDeclaration("component", "sum", "component"),
    )
    reduced = reduce_declared_results(values, declarations)
    torch.testing.assert_close(reduced[0], values[0])
    torch.testing.assert_close(reduced[1], values[1] * 2)
    assert reduced[2] is values[2]
    assert reduced[3] is values[3]
    assert calls == [torch.distributed.ReduceOp.SUM, torch.distributed.ReduceOp.SUM]


def test_provider_shard_clipping_counts_unique_parameters_once(monkeypatch):
    from types import SimpleNamespace

    module = nn.Linear(1, 1)
    receipt = ParallelExecutionReceipt(
        ("fixture.distribute",),
        parameter_sharding={"weight": ("tensor",), "bias": ()},
    )
    binding = SimpleNamespace(module=module, parallel_execution_receipt=receipt,
                              parallelized_topology="test",
                              capabilities=SimpleNamespace(parallel_plan=SimpleNamespace(directives=(1,))))
    graph = nn.Module()
    graph.backbone = nn.Module()
    graph.backbone.module = module
    graph.backbone._parallel_bindings = (binding,)
    context = ParallelExecutionContext(
        topology=ParallelTopology((ParallelAxis("tensor", 2),)),
        rank=0,
        device=torch.device("cpu"),
        coordinate={"tensor": 0},
        groups={"tensor": None},
        group_ranks={"tensor": (0, 1)},
    )
    object.__setattr__(graph, "_dabsn_parallel_context", context)
    module.weight.grad = torch.tensor([[3.0]])
    module.bias.grad = torch.tensor([4.0])
    monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)

    def add_remote_contribution(value, *, op):
        assert op is torch.distributed.ReduceOp.SUM
        # Remote unique weight shard: 12^2. Replicated bias contributes 4^2/2.
        value.add_(144.0 + 8.0)

    monkeypatch.setattr("torch.distributed.all_reduce", add_remote_contribution)
    norm = clip_grad_norm(graph, 6.5)
    # FP32, matching the gradients and matching what the unsharded branch of the
    # same function returns. The cross-rank sum of squares is still accumulated
    # in FP64 internally -- that precision is the reason the value below is
    # exact -- but the dtype must not depend on whether the model is sharded, or
    # a sharded run cannot be compared against a single-process one.
    torch.testing.assert_close(norm, torch.tensor(13.0, dtype=torch.float32))
    torch.testing.assert_close(module.weight.grad, torch.tensor([[1.5]]), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(module.bias.grad, torch.tensor([2.0]), rtol=1e-5, atol=1e-6)


def test_generic_trainer_reduces_declared_metrics_only_over_data_axis(monkeypatch):
    class MetricsComponent(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(2, 2)

        def forward(self, value):
            return self.proj(value)

        def forward_with_terms(self, value):
            output = self.proj(value)
            return ComponentOutput(
                output,
                (self.proj.weight.square().mean(),),
                (output.detach().new_tensor(3.0),),
            )

    graph = MetricsComponent()
    graph.loss_declarations = (ResultDeclaration("regularizer", "mean", "framework"),)
    graph.report_declarations = (ResultDeclaration("items", "sum", "framework"),)
    optimizer = torch.optim.SGD(graph.parameters(), lr=0.01)
    state = DistributedState(
        kind="ddp",
        world_size=2,
        topology=ParallelTopology((ParallelAxis("data", 2),)),
    )
    calls = []

    def all_reduce(value, *, op, group=None):
        calls.append(group)
        value.mul_(2)

    monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda group=None: 2)
    monkeypatch.setattr("torch.distributed.all_reduce", all_reduce)
    captured = []
    observed = train_step(
        graph,
        torch.randn(2, 3, 2),
        torch.randn(2, 3, 2),
        optimizer,
        distributed_state=state,
        metrics_callback=captured.append,
    )
    assert observed == float(captured[0]["loss"])
    torch.testing.assert_close(captured[0]["report/0:items"], torch.tensor(6.0))
    assert len(calls) == 3


class _FakeScaler:
    def __init__(self, *, skip: bool):
        self.skip = skip
        self.scale = 8.0

    def get_scale(self):
        return self.scale

    def step(self, optimizer):
        if not self.skip:
            optimizer.step()

    def update(self):
        if self.skip:
            self.scale /= 2.0


def _parameters(component):
    # Which parameters a first step moves depends on the MoE's initialization
    # (zero output projection, top-1 switch router trained by its balance
    # loss); the lifecycle contract is about the step as a whole.
    return [parameter.detach().clone() for parameter in component.parameters()]


def test_amp_skipped_step_runs_no_component_lifecycle_action():
    model, component = _model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    model.forward_with_terms(torch.randint(0, 19, (2, 4))).value.square().mean().backward()
    before = _parameters(component)
    applied = apply_optimizer_step(model, optimizer, scaler=_FakeScaler(skip=True))
    assert applied is False
    assert all(torch.equal(a, b) for a, b in zip(before, _parameters(component)))
    assert component.lifecycle_calls == 0


def test_successful_scaled_step_runs_lifecycle_exactly_once():
    model, component = _model()
    # At the default 0.02 embedding scale the expert gradients are ~1e-15, so an
    # SGD step is below float32 resolution; unit-scale inputs make it visible.
    with torch.no_grad():
        model.embed.weight.normal_(0.0, 1.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    model.forward_with_terms(torch.randint(0, 19, (2, 4))).value.square().mean().backward()
    before = _parameters(component)
    applied = apply_optimizer_step(model, optimizer, scaler=_FakeScaler(skip=False))
    assert applied is True
    assert any(not torch.equal(a, b) for a, b in zip(before, _parameters(component)))
    assert component.lifecycle_calls == 1


def test_accumulation_microbatches_run_no_lifecycle_until_update_boundary():
    model, component = _model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    accumulator = ManualGradientAccumulator(model)
    for _ in range(2):
        accumulator.begin_microbatch()
        model.forward_with_terms(torch.randint(0, 19, (2, 4))).value.square().mean().div(
            2
        ).backward()
        accumulator.add_microbatch()
        assert component.lifecycle_calls == 0
    accumulator.install()
    assert apply_optimizer_step(model, optimizer) is True
    assert component.lifecycle_calls == 1
    accumulator.reset()
