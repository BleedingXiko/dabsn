"""Startup preflight in ``setup_distributed``: one tiny all-reduce under a
deadline, so a host whose workers cannot reach each other fails at startup with
a named cause instead of hanging at the first training step."""

import os
import threading
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dabsn.distributed import (
    DEFAULT_PREFLIGHT_TIMEOUT_S,
    PREFLIGHT_TIMEOUT_ENV,
    DistributedPreflightError,
    DistributedState,
    _preflight_collective,
    _preflight_timeout,
)
from dabsn.events import EventCode, add_event_listener, remove_event_listener


class _Work:
    def __init__(self, done: bool) -> None:
        self.done = done
        self.waited = False

    def is_completed(self) -> bool:
        return self.done

    def wait(self) -> bool:
        self.waited = True
        return True


def _summing(world_size):
    def reduce(tensor):
        tensor.fill_(float(world_size))
        return _Work(done=True)

    return reduce


def test_completed_probe_passes_and_reports_the_elapsed_time():
    events = []
    add_event_listener(events.append)
    try:
        elapsed = _preflight_collective(torch.device("cpu"), 4, 5.0, "gloo", all_reduce=_summing(4))
    finally:
        remove_event_listener(events.append)
    assert elapsed is not None and 0.0 <= elapsed < 5.0
    (event,) = [e for e in events if e.fields.get("kind") == "preflight"]
    assert event.code is EventCode.DISTRIBUTED_PLACEMENT
    assert event.fields["world_size"] == 4 and event.fields["backend"] == "gloo"


@pytest.mark.parametrize("backend", ["nccl", "gloo"])
def test_collective_that_never_finishes_fails_within_the_deadline(backend):
    start = time.monotonic()
    with pytest.raises(DistributedPreflightError) as raised:
        _preflight_collective(torch.device("cpu"), 2, 0.3, backend,
                              all_reduce=lambda tensor: _Work(done=False))
    assert time.monotonic() - start < 5.0
    message = str(raised.value)
    assert f"first {backend} collective across 2 workers did not finish within 0.3 s" in message
    if backend == "nccl":
        assert "NCCL_P2P_DISABLE=1" in message and "NVLink" in message
    else:
        assert "NCCL_P2P_DISABLE" not in message and "MASTER_ADDR" in message


def test_launch_that_blocks_forever_fails_within_the_deadline():
    # A communicator that cannot be built blocks the launching call itself.
    release = threading.Event()

    def blocked(tensor):
        release.wait(60)
        return _Work(done=True)

    start = time.monotonic()
    try:
        with pytest.raises(DistributedPreflightError, match="did not finish within 0.3 s"):
            _preflight_collective(torch.device("cpu"), 2, 0.3, "nccl", all_reduce=blocked)
        assert time.monotonic() - start < 5.0
    finally:
        release.set()


def test_launch_error_is_reported_as_the_cause():
    def broken(tensor):
        raise RuntimeError("socket refused")

    with pytest.raises(DistributedPreflightError, match="socket refused") as raised:
        _preflight_collective(torch.device("cpu"), 2, 5.0, "gloo", all_reduce=broken)
    assert isinstance(raised.value.__cause__, RuntimeError)


@pytest.mark.parametrize("method", ["is_completed", "wait"])
def test_blocked_work_method_is_covered_by_the_deadline(method):
    release = threading.Event()
    work = _Work(done=True)

    def blocked():
        return release.wait(30)

    setattr(work, method, blocked)
    try:
        with pytest.raises(DistributedPreflightError, match="did not finish within 0.2 s"):
            _preflight_collective(torch.device("cpu"), 2, 0.2, "nccl", all_reduce=lambda _: work)
    finally:
        release.set()


def test_wrapping_an_external_group_probes_before_building_topology(monkeypatch):
    import dabsn.distributed as distributed

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda: "nccl")
    state = DistributedState(kind="ddp", world_size=2, device=torch.device("cuda", 0))

    def probe(device, world_size, timeout, backend):
        assert (device, world_size, timeout, backend) == (state.device, 2, None, "nccl")
        raise DistributedPreflightError("transport timed out")

    def unexpected_topology(*args, **kwargs):
        pytest.fail("topology setup would start before the health check")

    monkeypatch.setattr(distributed, "_preflight_collective", probe)
    monkeypatch.setattr(distributed, "_build_parallel_execution_context", unexpected_topology)
    with pytest.raises(DistributedPreflightError, match="transport timed out"):
        distributed.wrap_distributed(torch.nn.Identity(), state)


def test_wrong_sum_is_rejected():
    with pytest.raises(DistributedPreflightError, match="returned 3 instead of 2"):
        _preflight_collective(torch.device("cpu"), 2, 5.0, "nccl", all_reduce=_summing(3))


def test_zero_timeout_and_single_worker_skip_the_probe():
    def never_called(tensor):
        raise AssertionError("the probe must not run")

    assert _preflight_collective(torch.device("cpu"), 2, 0, "nccl", all_reduce=never_called) is None
    assert _preflight_collective(torch.device("cpu"), 1, 5.0, "nccl", all_reduce=never_called) is None


def test_timeout_comes_from_the_argument_then_the_environment(monkeypatch):
    monkeypatch.delenv(PREFLIGHT_TIMEOUT_ENV, raising=False)
    assert _preflight_timeout(None) == DEFAULT_PREFLIGHT_TIMEOUT_S
    monkeypatch.setenv(PREFLIGHT_TIMEOUT_ENV, "7.5")
    assert _preflight_timeout(None) == 7.5
    assert _preflight_timeout(2.0) == 2.0
    monkeypatch.setenv(PREFLIGHT_TIMEOUT_ENV, "0")
    assert _preflight_timeout(None) == 0.0
    monkeypatch.setenv(PREFLIGHT_TIMEOUT_ENV, "soon")
    with pytest.raises(ValueError, match=PREFLIGHT_TIMEOUT_ENV):
        _preflight_timeout(None)
    for bad in (-1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="finite number of seconds"):
            _preflight_timeout(bad)


def _absent_peer(rank, path, flag):
    os.environ.update({"WORLD_SIZE": "2", "RANK": str(rank), "LOCAL_RANK": str(rank)})
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank, world_size=2)
    if rank == 1:
        time.sleep(30)  # joined the group, never reaches setup_distributed
        os._exit(0)
    from dabsn.distributed import DistributedPreflightError, setup_distributed

    start = time.monotonic()
    try:
        setup_distributed("ddp", "cpu", backend="gloo", preflight_timeout_s=2.0)
    except DistributedPreflightError as error:
        with open(flag, "w") as handle:
            handle.write(f"{time.monotonic() - start:.3f}\n{error}")
    # Returns normally: the process must also be able to exit while its peer
    # is still alive, which needs the stuck communicator released.


def test_worker_that_never_joins_fails_startup_instead_of_hanging(tmp_path):
    flag = str(tmp_path / "done")
    context = mp.start_processes(_absent_peer, args=(str(tmp_path / "rv"), flag), nprocs=2,
                                 join=False, start_method="spawn")
    deadline = time.monotonic() + 60
    while not os.path.exists(flag) and time.monotonic() < deadline:
        time.sleep(0.2)
    first = context.processes[0]
    first.join(timeout=15)
    exited = not first.is_alive()
    for process in context.processes:
        if process.is_alive():
            process.kill()
        process.join(timeout=5)
    assert os.path.exists(flag), "setup_distributed hung on a worker that never joined"
    elapsed, message = open(flag).read().split("\n", 1)
    assert float(elapsed) < 15.0
    assert "first gloo collective across 2 workers did not finish within 2 s" in message
    assert exited, "the failed worker could not exit while its peer was alive"


def _both_join(rank, path, flag):
    os.environ.update({"WORLD_SIZE": "2", "RANK": str(rank), "LOCAL_RANK": str(rank)})
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank, world_size=2)
    from dabsn.distributed import cleanup_distributed, setup_distributed

    state = setup_distributed("ddp", "cpu", backend="gloo", preflight_timeout_s=30.0)
    assert state.world_size == 2 and state.rank == rank
    cleanup_distributed(state)
    if rank == 0:
        with open(flag, "w") as handle:
            handle.write("ok")


def test_two_workers_pass_the_preflight(tmp_path):
    flag = str(tmp_path / "done")
    mp.spawn(_both_join, args=(str(tmp_path / "rv"), flag), nprocs=2, join=True)
    assert open(flag).read() == "ok"
