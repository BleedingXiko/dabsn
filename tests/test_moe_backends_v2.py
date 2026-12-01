"""Tests for MoE backend selection, bucketed BMM, runtime probing, and parity."""

from __future__ import annotations

import pytest
import torch

import dabsn.moe as moe_mod
from dabsn import (
    ComponentSpec,
    DABSNSequenceLM,
    ExpertParallelExpertGroup,
    ReLU2MLPExpertGroup,
    SparseMoEComponent,
    SwitchTopKRouter,
    component_registry,
    dropless_dispatch,
    load_dabsn,
    save_dabsn,
)


def _dispatch_from_indices(inputs: torch.Tensor, indices: torch.Tensor, experts: int):
    weights = torch.softmax(torch.randn(indices.shape, dtype=inputs.dtype), dim=-1)
    return dropless_dispatch(inputs, indices, weights, experts)


def _compare_against_reference(
    backend: str,
    inputs: torch.Tensor,
    indices: torch.Tensor,
    *,
    experts: int,
    hidden: int,
    inner: int,
    atol: float = 1e-5,
    rtol: float = 1e-5,
):
    torch.manual_seed(123)
    ref = ReLU2MLPExpertGroup(experts, hidden, inner, backend="reference")
    cand = ReLU2MLPExpertGroup(experts, hidden, inner, backend=backend)
    cand.load_state_dict(ref.state_dict())

    ref_opt = torch.optim.AdamW(ref.parameters(), lr=1e-2)
    cand_opt = torch.optim.AdamW(cand.parameters(), lr=1e-2)

    dispatch = _dispatch_from_indices(inputs, indices, experts)
    ref_x = dispatch.sorted_inputs.detach().clone().requires_grad_(True)
    cand_x = dispatch.sorted_inputs.detach().clone().requires_grad_(True)

    ref_out = ref.forward_dispatched(ref_x, dispatch.sorted_experts, dispatch.offsets)
    cand_out = cand.forward_dispatched(cand_x, dispatch.sorted_experts, dispatch.offsets)

    torch.testing.assert_close(cand_out, ref_out, atol=atol, rtol=rtol)

    ref_out.square().mean().backward()
    cand_out.square().mean().backward()

    torch.testing.assert_close(cand_x.grad, ref_x.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(cand.w1.grad, ref.w1.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(cand.w2.grad, ref.w2.grad, atol=atol, rtol=rtol)

    ref_opt.step()
    cand_opt.step()
    torch.testing.assert_close(cand.w1, ref.w1, atol=atol, rtol=rtol)
    torch.testing.assert_close(cand.w2, ref.w2, atol=atol, rtol=rtol)
    return ref, cand


def test_bmm_matches_reference_forward_backward_and_optimizer_step():
    torch.manual_seed(11)
    inputs = torch.randn(19, 16)
    indices = torch.randint(0, 6, (19, 2))
    _, cand = _compare_against_reference(
        "bmm", inputs, indices, experts=6, hidden=16, inner=32
    )
    assert cand.last_backend == "bmm"


def test_bmm_handles_empty_experts_and_zero_weight_grads():
    torch.manual_seed(12)
    # Experts 1 and 4 receive zero tokens.
    inputs = torch.randn(12, 16)
    indices = torch.tensor(
        [[0, 2], [2, 3], [0, 5], [3, 5], [0, 2], [5, 0],
         [2, 3], [3, 0], [5, 2], [0, 3], [2, 5], [3, 2]],
        dtype=torch.long,
    )
    _, cand = _compare_against_reference(
        "bmm", inputs, indices, experts=6, hidden=16, inner=32
    )
    assert cand.last_backend == "bmm"
    assert torch.count_nonzero(cand.w1.grad[1]) == 0
    assert torch.count_nonzero(cand.w2.grad[1]) == 0
    assert torch.count_nonzero(cand.w1.grad[4]) == 0
    assert torch.count_nonzero(cand.w2.grad[4]) == 0
    assert torch.count_nonzero(cand.w1.grad[0]) > 0
    assert torch.count_nonzero(cand.w2.grad[0]) > 0


def test_bmm_handles_heavily_skewed_assignments_and_bounds_padding():
    torch.manual_seed(13)
    # Expert 0 gets 90 tokens, experts 1..5 get 2-3 tokens, expert 6 gets 0, expert 7 gets 1.
    ids = [0] * 90 + [1] * 2 + [2] * 3 + [3] * 2 + [4] * 3 + [5] * 2 + [7] * 1
    inputs = torch.randn(len(ids), 16)
    indices = torch.tensor(ids, dtype=torch.long).unsqueeze(1)
    _, cand = _compare_against_reference(
        "bmm", inputs, indices, experts=8, hidden=16, inner=24
    )
    assert cand.last_backend == "bmm"
    assert cand._last_bmm_buckets >= 2
    assert cand._last_bmm_pad_ratio <= cand.max_pad_ratio


def test_bmm_handles_uniform_single_expert_and_empty_input():
    torch.manual_seed(14)
    # Uniform counts (hits zero-copy contiguous reshape path)
    inputs = torch.randn(16, 16)
    indices = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]).unsqueeze(1)
    _, cand = _compare_against_reference(
        "bmm", inputs, indices, experts=4, hidden=16, inner=24
    )
    assert cand._last_bmm_buckets == 1
    assert cand._last_bmm_pad_ratio == 1.0

    # Single active expert
    single_indices = torch.full((7, 1), 2, dtype=torch.long)
    _, cand_single = _compare_against_reference(
        "bmm", torch.randn(7, 16), single_indices, experts=4, hidden=16, inner=24
    )
    assert cand_single.last_backend == "bmm"
    assert cand_single._last_bmm_buckets == 1

    # Zero tokens
    empty_out = cand.forward_dispatched(
        torch.empty(0, 16),
        torch.empty(0, dtype=torch.long),
        torch.zeros(5, dtype=torch.long),
    )
    assert empty_out.shape == (0, 16)
    assert cand.last_backend == "bmm"


def test_auto_selects_bmm_when_grouped_probe_rejects_runtime(monkeypatch):
    monkeypatch.setattr(
        moe_mod,
        "_probe_grouped_mm",
        lambda device_type, device_index, dtype: (
            False,
            "torch._grouped_mm is only supported on CUDA devices with compute capability = 9.0",
        ),
    )
    group = ReLU2MLPExpertGroup(4, 16, 32, backend="auto")
    assert group.validate_backend(device="cpu", dtype=torch.bfloat16) == "bmm"

    dispatch = _dispatch_from_indices(
        torch.randn(10, 16, dtype=torch.bfloat16),
        torch.randint(0, 4, (10, 2)),
        4,
    )
    out = group.forward_dispatched(
        dispatch.sorted_inputs, dispatch.sorted_experts, dispatch.offsets
    )
    assert out.shape == dispatch.sorted_inputs.shape
    assert group.last_backend == "bmm"


def test_explicit_grouped_fails_loudly_before_training_when_probe_rejects(monkeypatch):
    monkeypatch.setattr(
        moe_mod,
        "_probe_grouped_mm",
        lambda device_type, device_index, dtype: (
            False,
            "torch._grouped_mm is only supported on CUDA devices with compute capability = 9.0",
        ),
    )
    group = ReLU2MLPExpertGroup(4, 16, 32, backend="grouped")
    with pytest.raises(RuntimeError, match="compute capability = 9.0"):
        group.validate_backend(device="cpu", dtype=torch.bfloat16)

    dispatch = _dispatch_from_indices(
        torch.randn(8, 16, dtype=torch.bfloat16),
        torch.randint(0, 4, (8, 2)),
        4,
    )
    with pytest.raises(RuntimeError, match="compute capability = 9.0"):
        group.forward_dispatched(
            dispatch.sorted_inputs, dispatch.sorted_experts, dispatch.offsets
        )


def test_boundary_cast_under_cpu_autocast_preserves_fp32_master_weights():
    torch.manual_seed(15)
    group = ReLU2MLPExpertGroup(4, 16, 32, backend="bmm")
    opt = torch.optim.AdamW(group.parameters(), lr=1e-2)
    dispatch = _dispatch_from_indices(
        torch.randn(10, 16, dtype=torch.float32),
        torch.randint(0, 4, (10, 2)),
        4,
    )
    x = dispatch.sorted_inputs.detach().clone().requires_grad_(True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = group.forward_dispatched(x, dispatch.sorted_experts, dispatch.offsets)
    assert out.dtype == torch.float32
    assert group.w1.dtype == torch.float32
    assert group.w2.dtype == torch.float32
    out.square().mean().backward()
    assert group.w1.grad is not None and group.w1.grad.dtype == torch.float32
    assert group.w2.grad is not None and group.w2.grad.dtype == torch.float32
    assert torch.isfinite(group.w1.grad).all() and torch.isfinite(group.w2.grad).all()
    opt.step()
    assert group.w1.dtype == torch.float32 and group.w2.dtype == torch.float32


def test_sparse_moe_and_ep_expose_last_backend_and_validate_backend():
    torch.manual_seed(16)
    group = ReLU2MLPExpertGroup(4, 16, 32, backend="bmm")
    ep = ExpertParallelExpertGroup(group, world_size=1, rank=0)
    moe = SparseMoEComponent(16, SwitchTopKRouter(16, 4, 2), ep)
    assert moe.validate_backend() == "bmm"
    out = moe(torch.randn(2, 5, 16))
    assert out.shape == (2, 5, 16)
    assert moe.last_backend == "bmm"
    assert ep.last_backend == "bmm"
    assert group.last_backend == "bmm"


def test_moe_backend_checkpoint_round_trip(tmp_path):
    torch.manual_seed(17)
    model = DABSNSequenceLM(
        vocab=64,
        hidden_dim=16,
        state_dim=16,
        read_geometry="seq",
        moe={
            "experts": 4,
            "top_k": 2,
            "inner_dim": 32,
            "router": "aux_loss_free",
            "normalization": "rmsnorm",
            "backend": "bmm",
            "residual": True,
        },
    )
    tokens = torch.randint(0, 64, (2, 6))
    expected = model(tokens)
    assert model.backbone.moe.last_backend == "bmm"

    path = tmp_path / "moe_bmm.safetensors"
    save_dabsn(model, path)
    loaded = load_dabsn(path)
    actual = loaded(tokens)
    torch.testing.assert_close(actual, expected)
    assert loaded.backbone.moe.expert_group.backend == "bmm"
    assert loaded.backbone.moe.last_backend == "bmm"


def test_generic_expert_group_contiguous_offsets_matches_indexed_with_empty_experts():
    torch.manual_seed(18)
    experts = [torch.nn.Linear(16, 16, bias=False) for _ in range(5)]
    group = moe_mod.GenericExpertGroup(experts)
    # Experts 1 and 3 are empty.
    inputs = torch.randn(10, 16)
    indices = torch.tensor([0, 2, 4, 0, 2, 4, 0, 2, 4, 0], dtype=torch.long).unsqueeze(1)
    dispatch = _dispatch_from_indices(inputs, indices, 5)

    x_indexed = dispatch.sorted_inputs.detach().clone().requires_grad_(True)
    x_contig = dispatch.sorted_inputs.detach().clone().requires_grad_(True)

    out_indexed = group.forward_dispatched(x_indexed, dispatch.sorted_experts, offsets=None)
    assert group.last_backend == "generic_indexed"
    out_contig = group.forward_dispatched(x_contig, dispatch.sorted_experts, offsets=dispatch.offsets)
    assert group.last_backend == "generic_contiguous"

    torch.testing.assert_close(out_contig, out_indexed, atol=0, rtol=0)
    out_indexed.square().mean().backward()
    grad_indexed = x_indexed.grad.clone()
    w_grads_indexed = [e.weight.grad.clone() if e.weight.grad is not None else None for e in experts]
    for e in experts:
        e.weight.grad = None

    out_contig.square().mean().backward()
    torch.testing.assert_close(x_contig.grad, grad_indexed, atol=0, rtol=0)
    for i, e in enumerate(experts):
        if i in (1, 3):
            assert e.weight.grad is None
        else:
            torch.testing.assert_close(e.weight.grad, w_grads_indexed[i], atol=0, rtol=0)


def test_provider_validates_bmm_backend():
    binding = component_registry.build(
        ComponentSpec(
            "moe.bmm",
            "dabsn:sparse_moe",
            {
                "hidden_dim": 16,
                "experts": 4,
                "top_k": 2,
                "inner_dim": 32,
                "router": "switch",
                "balance_coefficient": 0.01,
                "backend": "bmm",
            },
        )
    )
    assert binding.module.validate_backend() == "bmm"
    with pytest.raises(ValueError, match="backend must be"):
        component_registry.build(
            ComponentSpec(
                "moe.bad",
                "dabsn:sparse_moe",
                {
                    "hidden_dim": 16,
                    "experts": 4,
                    "top_k": 2,
                    "inner_dim": 32,
                    "router": "switch",
                    "balance_coefficient": 0.01,
                    "backend": "bogus",
                },
            )
        )
