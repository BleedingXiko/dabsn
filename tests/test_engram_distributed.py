from __future__ import annotations

from copy import deepcopy
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dabsn import DABSNSequenceLM, EngramConfig, load_dabsn
from dabsn.capacity_distributed import shard_engram_rows
from dabsn.distributed import (
    DistributedState,
    load_sharded_training_checkpoint,
    prepare_distributed_model,
    save_distributed_dabsn,
    save_sharded_training_checkpoint,
)
from dabsn.runtime import build_training_optimizer, clip_grad_norm


def _engram_worker(rank, path, checkpoint, kind, backend):
    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        from dabsn.kernels.triton import enable_triton_kernels

        enable_triton_kernels(required=True)
    torch.set_num_threads(1)
    dist.init_process_group(backend, init_method="file://" + path, rank=rank, world_size=2,
                            timeout=timedelta(seconds=75))
    try:
        torch.manual_seed(44)
        settings = EngramConfig((31, 37, 41, 44), embedding_dim=5, gate_dim=7)
        original = DABSNSequenceLM(29, 16, state_dim=11, engram=settings).to(device)
        reference = deepcopy(original)
        ids = torch.randint(0, 29, (4, 9), device=device)
        if backend == "nccl":
            dist.broadcast(ids, src=0)
        state = DistributedState(kind="ddp" if kind == "rows" else kind, rank=rank,
                                 world_size=2, local_rank=rank, device=device)

        def prepare(model):
            if kind == "rows":  # exercise the same row route with CPU collectives
                shard_engram_rows(model.engram, dist.group.WORLD)
                return model
            return prepare_distributed_model(model, state)

        model = prepare(original)
        optimizer = build_training_optimizer(model, lr=0.01)
        parameter = original.engram.table.weight
        partition = getattr(original.engram, "_engram_partition", None)
        lane = slice(rank * 2, (rank + 1) * 2)

        def update(train_model, table, opt, batch):
            opt.zero_grad(set_to_none=True)
            if kind == "rows":
                output = train_model.forward_sequence(batch)
            else:
                output = train_model(batch)
            output.float().square().mean().backward()
            if kind == "rows":
                for p in train_model.parameters():
                    if p is not table and p.grad is not None:
                        dist.all_reduce(p.grad)
                        p.grad.div_(2)
            opt.prepare_gradients()
            assert table.grad.is_sparse
            return output

        expected = reference.forward_sequence(ids)
        expected.float().square().mean().backward()
        ref_optimizer = build_training_optimizer(reference, lr=0.01)
        actual = update(model, parameter, optimizer, ids[lane])
        torch.testing.assert_close(actual, expected.detach()[lane], atol=2e-5, rtol=2e-5)
        wanted = reference.engram.table.weight.grad.to_dense()
        if partition is not None:
            assert parameter.shape[0] == partition.stop - partition.start
            wanted = wanted[partition.start:partition.stop]
        torch.testing.assert_close(parameter.grad.to_dense(), wanted, atol=2e-6, rtol=2e-5)
        if kind != "rows":
            norm = clip_grad_norm(model, 0.1)
            ref_norm = clip_grad_norm(reference, 0.1)
            torch.testing.assert_close(norm, ref_norm, atol=3e-6, rtol=3e-5)
        optimizer.step()
        ref_optimizer.step()
        wanted = reference.engram.table.weight.detach()
        if partition is not None:
            wanted = wanted[partition.start:partition.stop]
        torch.testing.assert_close(parameter, wanted, atol=5e-6, rtol=2e-5)

        save_sharded_training_checkpoint(model, optimizer, checkpoint, state, step=1)
        export_path = checkpoint + ".safetensors"
        save_distributed_dabsn(model, export_path, state)
        exported = load_dabsn(export_path, map_location=device)
        torch.testing.assert_close(exported.engram.table.weight, reference.engram.table.weight,
                                   atol=5e-6, rtol=2e-5)

        fresh = prepare(DABSNSequenceLM(29, 16, state_dim=11, engram=settings).to(device))
        fresh_optimizer = build_training_optimizer(fresh, lr=0.01)
        load_sharded_training_checkpoint(fresh, fresh_optimizer, checkpoint, state)
        suffix = next(p for n, p in fresh.named_parameters() if n.endswith("engram.table.weight"))
        update(model, parameter, optimizer, ids[lane].flip(1))
        optimizer.step()
        update(fresh, suffix, fresh_optimizer, ids[lane].flip(1))
        fresh_optimizer.step()
        torch.testing.assert_close(suffix, parameter, atol=5e-7, rtol=5e-6)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("kind", ["ddp", "rows"])
def test_two_cpu_ranks_train_and_resume_engram(kind, tmp_path):
    mp.spawn(_engram_worker, args=(str(tmp_path / "init"), str(tmp_path / "checkpoint"), kind, "gloo"),
             nprocs=2, join=True)


@pytest.mark.skipif(torch.cuda.device_count() < 2 or not dist.is_nccl_available(), reason="Two NCCL GPUs required")
@pytest.mark.parametrize("kind", ["ddp", "fsdp2"])
def test_two_cuda_ranks_train_and_resume_engram(kind, tmp_path):
    mp.spawn(_engram_worker, args=(str(tmp_path / "init"), str(tmp_path / "checkpoint"), kind, "nccl"),
             nprocs=2, join=True)
