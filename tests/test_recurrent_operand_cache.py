"""The core's cached ``cat(Ug, A)`` operand: reused only inside the capture
scope, only for the very same weight tensors at the same version, and never
handed to a different tensor that reuses a freed address."""

import gc

import torch

from dabsn.kernels.core_persistent import recurrent_cache, recurrent_operand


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
