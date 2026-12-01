"""CUDA verification suite for MoE backend dispatch (grouped, bmm, auto, reference)."""

from __future__ import annotations

import pytest
import torch

from dabsn import (
    DABSNSequenceLM,
    ReLU2MLPExpertGroup,
    dropless_dispatch,
    load_dabsn,
    save_dabsn,
)
from dabsn.moe import _probe_grouped_mm

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA device required for MoE CUDA backend verification",
)


def _cuda_dispatch(items: int, hidden: int, experts: int, top_k: int, dtype: torch.dtype):
    device = torch.device("cuda")
    inputs = torch.randn(items, hidden, device=device, dtype=dtype)
    indices = torch.randint(0, experts, (items, top_k), device=device)
    weights = torch.softmax(torch.randn(items, top_k, device=device, dtype=dtype), dim=-1)
    return dropless_dispatch(inputs, indices, weights, experts)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cuda_bmm_matches_reference_forward_backward_and_step(dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unsupported on this CUDA GPU")
    torch.manual_seed(41)
    device = torch.device("cuda")
    ref = ReLU2MLPExpertGroup(8, 64, 128, backend="reference").to(device=device)
    bmm = ReLU2MLPExpertGroup(8, 64, 128, backend="bmm").to(device=device)
    bmm.load_state_dict(ref.state_dict())

    ref_opt = torch.optim.AdamW(ref.parameters(), lr=1e-2)
    bmm_opt = torch.optim.AdamW(bmm.parameters(), lr=1e-2)

    # Skewed + empty experts (expert 3 and 7 unused)
    inputs = torch.randn(40, 64, device=device, dtype=torch.float32)
    ids = torch.tensor(
        [0] * 20 + [1] * 2 + [2] * 3 + [4] * 10 + [5] * 4 + [6] * 1,
        device=device,
        dtype=torch.long,
    ).unsqueeze(1)
    weights = torch.ones_like(ids, dtype=torch.float32)
    dispatch = dropless_dispatch(inputs, ids, weights, 8)

    rx = dispatch.sorted_inputs.detach().clone().requires_grad_(True)
    bx = dispatch.sorted_inputs.detach().clone().requires_grad_(True)

    ctx = torch.autocast("cuda", dtype=dtype) if dtype != torch.float32 else torch.amp.autocast("cuda", enabled=False)
    with ctx:
        ro = ref.forward_dispatched(rx, dispatch.sorted_experts, dispatch.offsets)
        bo = bmm.forward_dispatched(bx, dispatch.sorted_experts, dispatch.offsets)

    atol = 1e-4 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(bo, ro, atol=atol, rtol=rtol)
    assert bmm.last_backend == "bmm"

    ro.float().square().mean().backward()
    bo.float().square().mean().backward()

    torch.testing.assert_close(bx.grad, rx.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(bmm.w1.grad, ref.w1.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(bmm.w2.grad, ref.w2.grad, atol=atol, rtol=rtol)
    assert torch.count_nonzero(bmm.w1.grad[3]) == 0
    assert torch.count_nonzero(bmm.w2.grad[7]) == 0

    ref_opt.step()
    bmm_opt.step()
    assert bmm.w1.dtype == torch.float32 and bmm.w2.dtype == torch.float32


def test_cuda_auto_and_explicit_grouped_respect_device_capability():
    device = torch.device("cuda")
    group_auto = ReLU2MLPExpertGroup(8, 64, 128, backend="auto").to(device)
    group_grouped = ReLU2MLPExpertGroup(8, 64, 128, backend="grouped").to(device)

    can_grouped, _ = _probe_grouped_mm("cuda", device.index, torch.bfloat16)
    dispatch = _cuda_dispatch(32, 64, 8, 2, torch.float32)

    if torch.cuda.is_bf16_supported():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            resolved = group_auto.validate_backend(device=device)
            out = group_auto.forward_dispatched(
                dispatch.sorted_inputs, dispatch.sorted_experts, dispatch.offsets
            )
            assert out.shape == dispatch.sorted_inputs.shape
            if can_grouped:
                assert resolved == "grouped"
                assert group_auto.last_backend == "grouped"
                assert group_grouped.validate_backend(device=device) == "grouped"
            else:
                assert resolved == "bmm"
                assert group_auto.last_backend == "bmm"
                with pytest.raises(RuntimeError, match="grouped expert execution is unsupported"):
                    group_grouped.validate_backend(device=device)

    # Pure FP32 on CUDA must always auto-select bmm (never crash trying grouped_mm)
    assert group_auto.validate_backend(device=device, dtype=torch.float32) == "bmm"
    out_fp32 = group_auto.forward_dispatched(
        dispatch.sorted_inputs, dispatch.sorted_experts, dispatch.offsets
    )
    assert out_fp32.dtype == torch.float32
    assert group_auto.last_backend == "bmm"


def test_cuda_moe_checkpoint_roundtrip(tmp_path):
    device = torch.device("cuda")
    model = DABSNSequenceLM(
        vocab=128,
        hidden_dim=64,
        state_dim=64,
        read_geometry="seq",
        moe={
            "experts": 6,
            "top_k": 2,
            "inner_dim": 128,
            "router": "aux_loss_free",
            "normalization": "rmsnorm",
            "backend": "auto",
            "residual": True,
        },
    ).to(device)
    tokens = torch.randint(0, 128, (2, 16), device=device)
    expected = model(tokens)
    assert model.backbone.moe.last_backend in {"grouped", "bmm"}

    path = tmp_path / "cuda_moe.safetensors"
    save_dabsn(model, path)
    loaded = load_dabsn(path, map_location=device)
    actual = loaded(tokens)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
