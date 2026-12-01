"""CUDA Triton verification for capacity_ratio, gated activations, and Phase 3 online speedups."""
from __future__ import annotations

import copy
import os

import pytest
import torch

from dabsn import CapacityConfig
from dabsn.capacity import DABSNCapacitySubsystem
from dabsn.kernels._arch import bf16_kernels_supported
from dabsn.kernels.capacity import (
    capture_capacity_rows,
    enable_capacity,
    finalize_capacity_gradients,
)
from dabsn.kernels.capacity_triton import available as triton_cuda_available

pytestmark = pytest.mark.skipif(
    not triton_cuda_available(), reason="Triton CUDA runtime is required"
)


def _dense(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_dense() if tensor.is_sparse else tensor


def _supported_autocast_dtypes(device: torch.device) -> list[torch.dtype | None]:
    dtypes: list[torch.dtype | None] = [None, torch.float16]
    if bf16_kernels_supported(device):
        dtypes.append(torch.bfloat16)
    return dtypes


@pytest.mark.parametrize("activation", ["tanh", "swiglu", "bounded_gate"])
@pytest.mark.parametrize("mode", ["dense", "sparse"])
@pytest.mark.parametrize("ratio", [None, 1.5])
@pytest.mark.parametrize("online", [False, True])
def test_cuda_triton_fp32_parity_all_modes(activation, mode, ratio, online):
    torch.manual_seed(2101)
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    cfg = CapacityConfig(
        mode=mode, size=16, active_units=4, capacity_ratio=ratio, activation=activation
    )
    ref = DABSNCapacitySubsystem(16, 12, cfg).cuda()
    with torch.no_grad():
        ref.value.normal_(std=0.1)
    triton_mod = copy.deepcopy(ref)
    x = torch.randn(2, 24, 16, device="cuda", dtype=torch.float32)
    target = torch.randn(2, 24, 12, device="cuda", dtype=torch.float32)
    try:
        results = []
        for mod, backend in ((ref, "reference"), (triton_mod, "cuda")):
            enable_capacity(backend, required=True)
            mod.zero_grad(set_to_none=True)
            xx = x.clone().requires_grad_()
            if online:
                rec, elig = mod.initial_online_state(
                    2, device="cuda", recurrent_dtype=torch.float32, eligibility_dtype=torch.float32
                )
                out, rec, elig = mod.forward_online(xx, rec, elig)
            else:
                out, final = mod.forward_sequence(xx, return_state=True)
            (out * target).sum().backward()
            results.append(
                (
                    out.detach(),
                    xx.grad.clone(),
                    [(_dense(p.grad).clone()) for p in mod.parameters()],
                    rec["features"].clone() if online else final.detach().clone(),
                    {k: v.clone() for k, v in elig.items()} if online else {},
                )
            )
        assert triton_mod.last_backend == "cuda_triton"
        torch.testing.assert_close(results[0][0], results[1][0], atol=2e-4, rtol=2e-3)
        torch.testing.assert_close(results[0][1], results[1][1], atol=2e-4, rtol=2e-3)
        for g_ref, g_tri in zip(results[0][2], results[1][2]):
            torch.testing.assert_close(g_ref, g_tri, atol=5e-4, rtol=5e-3)
        torch.testing.assert_close(results[0][3], results[1][3], atol=2e-4, rtol=2e-3)
        for name in results[0][4]:
            torch.testing.assert_close(results[0][4][name], results[1][4][name], atol=5e-4, rtol=5e-3)
    finally:
        enable_capacity("reference", required=True)
        torch.set_float32_matmul_precision(prev_prec)


@pytest.mark.parametrize("activation", ["tanh", "swiglu", "bounded_gate"])
@pytest.mark.parametrize("online", [False, True])
def test_cuda_triton_autocast_and_turing_guard(activation, online):
    torch.manual_seed(2202)
    device = torch.device("cuda")
    cfg = CapacityConfig(
        mode="sparse", size=16, active_units=4, capacity_ratio=1.5, activation=activation
    )
    mod = DABSNCapacitySubsystem(16, 12, cfg).cuda()
    with torch.no_grad():
        mod.value.normal_(std=0.1)
    x = torch.randn(2, 16, 16, device=device, dtype=torch.float32)
    enable_capacity("cuda", required=True)
    try:
        for ac_dtype in _supported_autocast_dtypes(device):
            mod.zero_grad(set_to_none=True)
            xx = x.clone().requires_grad_()
            ctx = (
                torch.autocast("cuda", dtype=ac_dtype)
                if ac_dtype is not None
                else torch.autocast("cuda", enabled=False)
            )
            with ctx:
                if online:
                    rec, elig = mod.initial_online_state(
                        2, device=device, recurrent_dtype=torch.float32, eligibility_dtype=torch.float32
                    )
                    out, rec, elig = mod.forward_online(xx, rec, elig)
                else:
                    out = mod.forward_sequence(xx)
                out.float().square().mean().backward()
            assert mod.last_backend == "cuda_triton"
            assert torch.isfinite(out).all()
            assert torch.isfinite(xx.grad).all()
            for p in mod.parameters():
                assert p.grad is not None and torch.isfinite(_dense(p.grad)).all()
    finally:
        enable_capacity("reference", required=True)


@pytest.mark.parametrize("activation", ["tanh", "swiglu", "bounded_gate"])
@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_cuda_phase3_chunked_online_scan_and_zero_carry_skip(activation, mode):
    """Verify chunk-parallel online reverse scan + zero-carry skip match sequential exactly."""
    torch.manual_seed(2303)
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    prev_chunk = os.environ.get("DABSN_CAPACITY_CHUNKED_SCAN")
    cfg = CapacityConfig(
        mode=mode,
        size=32,
        active_units=8,
        capacity_ratio=1.5,
        activation=activation,
        # Very low initial retention so rho^n -> 0 within T=128 exercises zero-carry/zero-decay skip!
        initial_retention=0.01,
    )
    base = DABSNCapacitySubsystem(16, 12, cfg).cuda()
    with torch.no_grad():
        base.value.normal_(std=0.1)
    x = torch.randn(2, 128, 16, device="cuda", dtype=torch.float32)
    target = torch.randn(2, 128, 12, device="cuda", dtype=torch.float32)
    enable_capacity("cuda", required=True)
    try:
        _, init_elig = base.initial_online_state(
            2, device="cuda", recurrent_dtype=torch.float32, eligibility_dtype=torch.float32
        )
        # Pre-fill incoming traces once so chunked=0 and chunked=1 start from identical state.
        for v in init_elig.values():
            v.normal_(std=0.1)
        runs = []
        for chunked in ("0", "1"):
            os.environ["DABSN_CAPACITY_CHUNKED_SCAN"] = chunked
            mod = copy.deepcopy(base)
            rec, _ = mod.initial_online_state(
                2, device="cuda", recurrent_dtype=torch.float32, eligibility_dtype=torch.float32
            )
            elig = {k: v.clone() for k, v in init_elig.items()}
            xx = x.clone().requires_grad_()
            out, rec, elig = mod.forward_online(xx, rec, elig)
            (out * target).sum().backward()
            runs.append(
                (
                    out.detach(),
                    xx.grad.clone(),
                    [_dense(p.grad).clone() for p in mod.parameters()],
                    rec["features"].clone(),
                    {k: v.clone() for k, v in elig.items()},
                )
            )
        torch.testing.assert_close(runs[0][0], runs[1][0], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(runs[0][1], runs[1][1], atol=1e-5, rtol=1e-4)
        for a, b in zip(runs[0][2], runs[1][2]):
            torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-3)
        torch.testing.assert_close(runs[0][3], runs[1][3], atol=1e-5, rtol=1e-4)
        for k in runs[0][4]:
            torch.testing.assert_close(runs[0][4][k], runs[1][4][k], atol=2e-4, rtol=2e-3)
    finally:
        if prev_chunk is None:
            os.environ.pop("DABSN_CAPACITY_CHUNKED_SCAN", None)
        else:
            os.environ["DABSN_CAPACITY_CHUNKED_SCAN"] = prev_chunk
        enable_capacity("reference", required=True)
        torch.set_float32_matmul_precision(prev_prec)


@pytest.mark.parametrize("activation", ["tanh", "swiglu", "bounded_gate"])
def test_cuda_triton_determinism_and_deferred_capture(activation):
    torch.manual_seed(2404)
    cfg = CapacityConfig(
        mode="sparse", size=16, active_units=4, capacity_ratio=1.5, activation=activation
    )
    base = DABSNCapacitySubsystem(16, 12, cfg).cuda()
    with torch.no_grad():
        base.value.normal_(std=0.1)
    x = torch.randn(2, 16, 16, device="cuda", dtype=torch.float32)
    enable_capacity("cuda", required=True)
    try:
        snapshots = []
        for _ in range(2):
            mod = copy.deepcopy(base)
            rec, elig = mod.initial_online_state(
                2, device="cuda", recurrent_dtype=torch.float32, eligibility_dtype=torch.float32
            )
            with capture_capacity_rows(mod):
                out, rec, elig = mod.forward_online(x, rec, elig)
                out.square().sum().backward()
            finalize_capacity_gradients(mod)
            assert mod.key.grad is not None and mod.key.grad.is_sparse
            assert mod.key.grad.shape == (16, 18, 16)
            snapshots.append((out.detach(), [_dense(p.grad).clone() for p in mod.parameters()]))
        assert torch.equal(snapshots[0][0], snapshots[1][0])
        for a, b in zip(snapshots[0][1], snapshots[1][1]):
            assert torch.equal(a, b)
    finally:
        enable_capacity("reference", required=True)
