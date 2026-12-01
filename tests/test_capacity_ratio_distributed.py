"""Multi-rank distributed tests for capacity_ratio and gated Capacity activations."""
from __future__ import annotations

import copy
import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from dabsn.capacity import DABSNCapacitySubsystem
from dabsn.capacity_distributed import checkpoint_capacity_state, shard_capacity_rows
from dabsn.config import CapacityConfig
from dabsn.distributed import DistributedState, clip_grad_norm, wrap_distributed
from dabsn.kernels.capacity import enable_capacity
from dabsn.runtime import build_training_optimizer


def _exit_worker() -> None:
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


class _SparseExpandedModel(nn.Module):
    def __init__(self, activation: str) -> None:
        super().__init__()
        self.capacity = DABSNCapacitySubsystem(
            3,
            4,
            CapacityConfig(
                mode="sparse",
                size=8,
                active_units=2,
                capacity_ratio=1.5,
                activation=activation,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rec, elig = self.capacity.initial_online_state(
            x.shape[0], device=x.device, recurrent_dtype=x.dtype, eligibility_dtype=x.dtype
        )
        return self.capacity.forward_online(x, rec, elig)[0]


def _sharded_worker(rank: int, path: str, activation: str) -> None:
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank, world_size=2)
    try:
        for backend in ("reference", "cpu"):
            enable_capacity(backend, required=True)
            torch.manual_seed(3101)
            reference = _SparseExpandedModel(activation)
            with torch.no_grad():
                reference.capacity.value.normal_(std=0.1)
            model = copy.deepcopy(reference)
            shard_capacity_rows(model.capacity, dist.group.WORLD, axis="data")
            # Whole expanded units remain intact on each rank: [4, 6, 3]
            assert model.capacity.key.shape == (4, 6, 3)
            if activation != "tanh":
                assert model.capacity.gate.shape == (4, 6, 3)

            x = torch.randn(2, 4, 3) + rank
            # 1. BPTT forward_sequence + backward parity
            ref_out, ref_state = reference.capacity.forward_sequence(x, return_state=True)
            act_out, act_state = model.capacity.forward_sequence(x, return_state=True)
            torch.testing.assert_close(act_out, ref_out, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(act_state, ref_state, atol=1e-5, rtol=1e-4)
            act_out.square().sum().backward()
            ref_out.square().sum().backward()
            for p, ref_p in zip(model.capacity.sparse_parameters(), reference.capacity.sparse_parameters()):
                exp_grad = ref_p.grad.clone()
                dist.all_reduce(exp_grad)
                exp_grad.div_(2)
                torch.testing.assert_close(
                    p.grad, exp_grad[rank * 4 : (rank + 1) * 4], atol=1e-5, rtol=1e-4
                )

            # 2. Online forward_online + backward parity + SparseAdam step
            model.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            exp_online = reference(x)
            act_online = model(x)
            torch.testing.assert_close(act_online, exp_online, atol=1e-5, rtol=1e-4)
            act_online.square().sum().backward()
            exp_online.square().sum().backward()
            for p, ref_p in zip(model.capacity.sparse_parameters(), reference.capacity.sparse_parameters()):
                exp_grad = ref_p.grad.to_dense()
                dist.all_reduce(exp_grad)
                exp_grad.div_(2)
                assert p.grad.is_sparse
                torch.testing.assert_close(
                    p.grad.to_dense(), exp_grad[rank * 4 : (rank + 1) * 4], atol=1e-5, rtol=1e-4
                )
            opt = build_training_optimizer(model, lr=0.01)
            before = model.capacity.value.detach().clone()
            opt.step()
            assert not torch.equal(before, model.capacity.value)

            # 3. Full checkpoint gather reconstructs complete [8, 6, ...] parameters
            full_state, _ = checkpoint_capacity_state(model, dict(model.state_dict()), full=True)
            assert full_state["capacity.key"].shape == (8, 6, 3)
            if activation != "tanh":
                assert full_state["capacity.gate"].shape == (8, 6, 3)
        enable_capacity("reference", required=True)
        dist.barrier()
        dist.destroy_process_group()
        _exit_worker()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _ddp_worker(rank: int, path: str, activation: str) -> None:
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank, world_size=2)
    try:
        torch.manual_seed(3202)
        model = _SparseExpandedModel(activation)
        with torch.no_grad():
            model.capacity.value.normal_(std=0.1)
        wrapped = wrap_distributed(model, DistributedState(kind="ddp", rank=rank, world_size=2))
        opt = build_training_optimizer(wrapped, lr=0.01)
        x = torch.randn(2, 4, 3) + rank
        (wrapped(x) - 1.0).square().sum().backward()
        opt.prepare_gradients()
        clip_grad_norm(wrapped, 0.5)
        opt.step()
        for param in model.capacity.sparse_parameters():
            gathered = [torch.empty_like(param) for _ in range(2)]
            dist.all_gather(gathered, param)
            torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
        dist.barrier()
        dist.destroy_process_group()
        _exit_worker()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("activation", ["tanh", "swiglu", "bounded_gate"])
def test_sharded_expanded_capacity_bptt_online_and_checkpoint(tmp_path, activation):
    mp.spawn(_sharded_worker, args=(str(tmp_path / f"sharded_{activation}"), activation), nprocs=2, join=True)


@pytest.mark.parametrize("activation", ["tanh", "swiglu", "bounded_gate"])
def test_ddp_replicated_expanded_capacity_sync(tmp_path, activation):
    mp.spawn(_ddp_worker, args=(str(tmp_path / f"ddp_{activation}"), activation), nprocs=2, join=True)
