"""The core's cached ``cat(Ug, A)`` operand: reused only inside the capture
scope, only for the very same weight tensors at the same version, and never
handed to a different tensor that reuses a freed address."""

import gc
from concurrent.futures import ThreadPoolExecutor

import pytest

import torch

from dabsn.kernels.core_persistent import recurrent_cache, recurrent_operand


@torch.no_grad()
def test_online_reuse_worker_and_version():
    from dabsn.kernels.core_persistent import online_operand, online_operand_scope

    u, a = torch.randn(2, 7, 13).unbind()
    with online_operand_scope() as cache:
        packed = online_operand(u, a, torch.float32)
        def replay():
            with online_operand_scope(cache), torch.no_grad():
                return online_operand(u, a, torch.float32)
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(replay).result() is packed
        assert online_operand(u, a, torch.float32) is packed
        assert online_operand(u, a, torch.bfloat16).dtype == torch.bfloat16
        a.add_(3)
        fresh = online_operand(u, a, torch.float32)
        assert fresh is not packed
        torch.testing.assert_close(fresh, torch.cat((u, a)))
    assert not cache
    with online_operand_scope():
        assert online_operand(u, a, torch.float32) is not fresh


def test_online_exception_drops_detached_weights():
    from dabsn.kernels.core_persistent import online_operand, online_operand_scope

    a = torch.nn.Parameter(torch.randn(4, 2))
    b = torch.nn.Parameter(torch.randn(4, 2))
    with pytest.raises(RuntimeError, match="abort"):
        with online_operand_scope() as cache:
            packed = online_operand(a, b, torch.float32)
            assert not packed.requires_grad
            raise RuntimeError("abort")
    assert not cache
    assert online_operand(a, b, torch.float32) is not packed


def test_outside_scope_always_rebuilds():
    u, a = torch.randn(4, 4), torch.randn(4, 4)
    assert recurrent_operand(u, a, torch.float32) is not recurrent_operand(u, a, torch.float32)


def test_inside_scope_reuses_and_tracks_versions_and_identity():
    with recurrent_cache():
        u, a = torch.randn(4, 4), torch.randn(4, 4)
        first = recurrent_operand(u, a, torch.float32)
        assert recurrent_operand(u, a, torch.float32) is first
        u.add_(1.0)  # in-place update: version bump -> rebuilt with new values
        second = recurrent_operand(u, a, torch.float32)
        assert second is not first and torch.equal(second[:4], u)
        old_value = second.clone()
        del u, a, first, second
        gc.collect()
        # New tensors (possibly at the freed addresses, version 0 again).
        u2, a2 = torch.zeros(4, 4), torch.zeros(4, 4)
        fresh = recurrent_operand(u2, a2, torch.float32)
        assert torch.equal(fresh, torch.zeros(8, 4))
        assert not torch.equal(fresh, old_value)


def test_scope_exit_drops_entries():
    from dabsn.kernels import core_persistent

    with recurrent_cache():
        recurrent_operand(torch.randn(2, 2), torch.randn(2, 2), torch.float32)
        assert core_persistent._RECURRENT
    assert not core_persistent._RECURRENT
