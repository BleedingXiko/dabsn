import pytest
import torch
import torch.nn as nn

from dabsn import (
    ComponentCapabilities,
    DABSNSequenceLM,
    ParallelAxis,
    ParallelExecutionContext,
    ParallelExecutionReceipt,
    ParallelPlan,
    ParallelTopology,
)
from dabsn.config import DABSNPretrainConfig
from dabsn.distributed import (
    DABSNSequenceModule,
    DistributedState,
    no_sync_context,
    state_dict_digest,
    wrap_distributed,
)


def test_distributed_state_reports_fsdp2_sharding_truthfully():
    state = DistributedState(kind="fsdp2", world_size=2)
    assert state.parameter_sharded
    assert state.gradient_sharded
    assert state.optimizer_sharded
    assert state.batch_parallel
    assert state.report()["kind"] == "fsdp2"


def test_pretrain_config_accepts_explicit_fsdp2_backend(tmp_path):
    corpus = tmp_path / "tokens.bin"
    corpus.write_bytes(bytes(range(16)))
    config = DABSNPretrainConfig(
        corpus_bin=str(corpus),
        corpus_dtype="uint8",
        vocab=16,
        hidden_dim=4,
        train_context=4,
        steps=1,
        batch_size=1,
        eval_batch_size=1,
        distributed="fsdp2",
    )
    assert config.distributed == "fsdp2"


def test_fsdp2_wrap_is_bottom_up_then_root(monkeypatch):
    model = DABSNSequenceLM(
        vocab=19,
        hidden_dim=6,
        state_dim=7,
        mlp_ratio=2.0,
    )
    sequence = DABSNSequenceModule(model)
    calls = []

    def fake_fully_shard(module, **kwargs):
        calls.append(module)
        return module

    monkeypatch.setattr("torch.distributed.fsdp.fully_shard", fake_fully_shard)
    state = DistributedState(kind="fsdp2", world_size=2, device=torch.device("cpu"))
    assert wrap_distributed(sequence, state, precision="fp32") is sequence
    assert calls[-1] is sequence
    assert calls[:-1] == [model.backbone.layer]


def test_named_parallel_topology_has_deterministic_coordinates():
    topology = ParallelTopology(
        (ParallelAxis("data", 2), ParallelAxis("tensor", 2), ParallelAxis("expert", 2))
    )
    assert topology.world_size == 8
    assert dict(topology.coordinate(0)) == {"data": 0, "tensor": 0, "expert": 0}
    assert dict(topology.coordinate(5)) == {"data": 1, "tensor": 0, "expert": 1}
    assert topology.axis_size("expert") == 2
    assert topology.fingerprint() == topology.fingerprint()


def test_single_worker_data_axis_does_not_install_a_useless_data_wrapper(monkeypatch):
    sequence = DABSNSequenceModule(nn.Linear(6, 6))
    state = DistributedState(kind="ddp", world_size=1, device=torch.device("cpu"))
    monkeypatch.setattr(
        "torch.nn.parallel.DistributedDataParallel",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("DDP must not install")),
    )
    assert wrap_distributed(sequence, state) is sequence


# --- provider parallel plans on the model's own tensor-parallel layer ---------


def _context(topology, coordinate, group_ranks):
    return ParallelExecutionContext(
        topology=topology,
        rank=0,
        device=torch.device("cpu"),
        coordinate=coordinate,
        groups={name: None for name in coordinate},
        group_ranks=group_ranks,
    )


def _tensor_context(workers=1):
    return _context(
        ParallelTopology((ParallelAxis("tensor", workers),)),
        {"tensor": 0},
        {"tensor": tuple(range(workers))},
    )


def _tensor_parallel_model():
    return DABSNSequenceLM(vocab=19, hidden_dim=6, state_dim=8, tensor_parallel_axis="tensor")


def _bound_tensor_layer(model, context, executor):
    from dabsn.distributed import _bind_parallel_owners, _parallel_bindings

    _bind_parallel_owners(model, context)
    (binding,) = _parallel_bindings(model)
    assert binding.capabilities.parallel_plan is not None
    assert binding.capabilities.parallel_plan.directives
    binding.parallel_executor = executor
    return binding


def _complete_receipt(module, plan):
    return ParallelExecutionReceipt(
        tuple(directive.directive_id for directive in plan.directives),
        parameter_sharding={name: () for name, _ in module.named_parameters()},
    )


def test_parallel_plan_rejects_undeclared_distributed_or_checkpoint_support():
    with pytest.raises(ValueError, match="requires distributed=True"):
        ComponentCapabilities(parallel_plan=ParallelPlan())
    with pytest.raises(ValueError, match="requires activation_checkpoint=True"):
        ComponentCapabilities(
            distributed=True,
            parallel_plan=ParallelPlan(activation_checkpoint_boundary=True),
        )


def test_provider_parallel_executor_consumes_every_directive_exactly_once():
    from dabsn.distributed import _execute_component_parallel_plans

    calls = []

    def executor(module, config, plan, context):
        calls.append((module, context.rank))
        return _complete_receipt(module, plan)

    model = _tensor_parallel_model()
    context = _tensor_context()
    binding = _bound_tensor_layer(model, context, executor)
    _execute_component_parallel_plans(model, context)
    _execute_component_parallel_plans(model, context)
    assert calls == [(model.backbone.layer, 0)]
    assert binding.parallelized_topology == context.topology.fingerprint()
    assert binding.parallel_execution_receipt is not None


def test_provider_parallel_executor_partial_receipt_is_rejected():
    from dabsn.distributed import _execute_component_parallel_plans

    model = _tensor_parallel_model()
    context = _tensor_context()
    _bound_tensor_layer(
        model, context,
        lambda module, config, plan, context: ParallelExecutionReceipt(()),
    )
    with pytest.raises(RuntimeError, match="unconsumed"):
        _execute_component_parallel_plans(model, context)


def test_provider_parallel_plan_without_an_executor_is_rejected():
    from dabsn.distributed import _execute_component_parallel_plans

    model = _tensor_parallel_model()
    context = _tensor_context()
    _bound_tensor_layer(model, context, None)
    with pytest.raises(RuntimeError, match="installed no parallel executor"):
        _execute_component_parallel_plans(model, context)


def test_provider_parallel_plan_rejects_a_topology_missing_its_axis():
    from dabsn.distributed import _execute_component_parallel_plans

    model = _tensor_parallel_model()
    context = _context(ParallelTopology((ParallelAxis("data", 1),)), {"data": 0}, {"data": (0,)})
    _bound_tensor_layer(model, context, lambda *args: pytest.fail("executor must not run"))
    with pytest.raises(RuntimeError, match="missing axes"):
        _execute_component_parallel_plans(model, context)


def test_fsdp_boundaries_leave_provider_parallel_layers_to_their_executor():
    from dabsn.distributed import _component_fsdp_boundaries

    plain = DABSNSequenceLM(vocab=19, hidden_dim=6)
    assert _component_fsdp_boundaries(plain) == (plain.backbone.layer,)
    tensor = _tensor_parallel_model()
    assert _component_fsdp_boundaries(tensor) == ()
    moe = {"experts": 2, "top_k": 1, "inner_dim": 4, "router": "switch",
           "balance_coefficient": 0.0}
    with_moe = DABSNSequenceLM(vocab=19, hidden_dim=6, moe=moe)
    assert _component_fsdp_boundaries(with_moe) == (with_moe.backbone.layer, with_moe.backbone.moe)
    expert_parallel = DABSNSequenceLM(vocab=19, hidden_dim=6,
                                      moe={**moe, "expert_parallel_axis": "expert"})
    assert _component_fsdp_boundaries(expert_parallel) == (expert_parallel.backbone.layer,)


def test_single_worker_data_axis_beside_a_provider_axis_installs_no_data_wrapper(monkeypatch):
    model = _tensor_parallel_model()
    sequence = DABSNSequenceModule(model)
    topology = ParallelTopology((ParallelAxis("data", 1), ParallelAxis("tensor", 2)))
    context = _context(topology, {"data": 0, "tensor": 0}, {"data": (0,), "tensor": (0, 1)})
    binding = _bound_tensor_layer(
        model, context, lambda module, config, plan, context: _complete_receipt(module, plan)
    )
    state = DistributedState(
        kind="ddp", rank=0, world_size=2, device=torch.device("cpu"),
        topology=topology, parallel_context=context,
    )
    monkeypatch.setattr(
        "torch.nn.parallel.DistributedDataParallel",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("DDP must not install")),
    )
    assert wrap_distributed(sequence, state) is sequence
    assert binding.parallelized_topology == topology.fingerprint()


def test_provider_owned_topology_does_not_require_a_dummy_data_axis(monkeypatch):
    model = _tensor_parallel_model()
    sequence = DABSNSequenceModule(model)
    context = _tensor_context(workers=2)
    _bound_tensor_layer(
        model, context, lambda module, config, plan, context: _complete_receipt(module, plan)
    )
    state = DistributedState(
        kind="ddp", rank=0, world_size=2, device=torch.device("cpu"),
        topology=context.topology, parallel_context=context,
    )
    monkeypatch.setattr(
        "torch.nn.parallel.DistributedDataParallel",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("DDP must not install")),
    )
    assert wrap_distributed(sequence, state) is sequence


def test_topology_without_data_or_provider_ownership_is_rejected():
    sequence = DABSNSequenceModule(nn.Linear(6, 6))
    topology = ParallelTopology((ParallelAxis("unowned", 2),))
    context = ParallelExecutionContext(
        topology=topology,
        rank=0,
        device=torch.device("cpu"),
        coordinate={"unowned": 0},
        groups={"unowned": None},
        group_ranks={"unowned": (0, 1)},
    )
    state = DistributedState(
        kind="ddp",
        rank=0,
        world_size=2,
        device=torch.device("cpu"),
        topology=topology,
        parallel_context=context,
    )
    with pytest.raises(ValueError, match="provider parallel plan"):
        wrap_distributed(sequence, state)


def test_fsdp2_accumulation_uses_explicit_gradient_sync_control():
    class Fake:
        def __init__(self):
            self.calls = []

        def set_requires_gradient_sync(self, value):
            self.calls.append(value)

    model = Fake()
    with no_sync_context(model, synchronize=False):
        assert model.calls == [False]
    assert model.calls == [False, True]


def test_fsdp2_portable_export_uses_dcp_full_cpu_state(monkeypatch):
    from dabsn.distributed import full_model_state_dict

    calls = []

    def fake_get_model_state_dict(model, *, options):
        calls.append(options)
        return {"weight": torch.ones(2, 2), "metadata": "ignored"}

    monkeypatch.setattr(
        "torch.distributed.checkpoint.state_dict.get_model_state_dict",
        fake_get_model_state_dict,
    )
    result = full_model_state_dict(
        torch.nn.Linear(2, 2), DistributedState(kind="fsdp2", world_size=2)
    )
    assert list(result) == ["weight"]
    assert calls[0].full_state_dict is True
    assert calls[0].cpu_offload is True
    assert calls[0].strict is True


def test_training_state_digest_is_order_independent_and_tensor_sensitive():
    first = {"b": [1, torch.tensor([2.0])], "a": {"x": True}}
    reordered = {"a": {"x": True}, "b": [1, torch.tensor([2.0])]}
    changed = {"a": {"x": True}, "b": [1, torch.tensor([3.0])]}
    assert state_dict_digest(first) == state_dict_digest(reordered)
    assert state_dict_digest(first) != state_dict_digest(changed)
