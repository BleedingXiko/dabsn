"""``cleanup_distributed`` on gloo: ranks meet at a monitored barrier before
the group is destroyed (a rank tearing down while its peer finishes the last
exchange can abort the peer's gloo thread at exit), and a peer that is gone
delays teardown by at most the timeout instead of hanging it."""

import os
import time

import torch.distributed as dist
import torch.multiprocessing as mp


def _late_peer(rank, path):
    from dabsn.distributed import DistributedState, cleanup_distributed

    dist.init_process_group("gloo", init_method="file://" + path, rank=rank, world_size=2)
    state = DistributedState(kind="ddp", rank=rank, world_size=2)
    value = __import__("torch").ones(4) * (rank + 1)
    dist.all_reduce(value)
    if rank == 1:
        time.sleep(1.0)  # arrives late at teardown
    cleanup_distributed(state)
    assert not dist.is_initialized()


def test_cleanup_waits_for_a_late_peer(tmp_path):
    mp.spawn(_late_peer, args=(str(tmp_path / "rv"),), nprocs=2, join=True)


def _dead_peer(rank, path, flag):
    from dabsn.distributed import DistributedState, cleanup_distributed

    dist.init_process_group("gloo", init_method="file://" + path, rank=rank, world_size=2)
    if rank == 1:
        os._exit(0)  # gone without teardown
    state = DistributedState(kind="ddp", rank=rank, world_size=2)
    start = time.monotonic()
    cleanup_distributed(state, barrier_timeout_s=3.0)
    elapsed = time.monotonic() - start
    assert not dist.is_initialized()
    with open(flag, "w") as handle:
        handle.write(f"{elapsed:.3f}")


def test_cleanup_does_not_hang_on_a_dead_peer(tmp_path):
    flag = str(tmp_path / "done")
    context = mp.start_processes(_dead_peer, args=(str(tmp_path / "rv"), flag), nprocs=2,
                                 join=False, start_method="spawn")
    deadline = time.monotonic() + 60
    while not os.path.exists(flag) and time.monotonic() < deadline:
        time.sleep(0.2)
    for process in context.processes:
        process.join(timeout=10)
        if process.is_alive():
            process.kill()
    assert os.path.exists(flag), "cleanup hung on a dead peer"
    assert float(open(flag).read()) < 30.0
