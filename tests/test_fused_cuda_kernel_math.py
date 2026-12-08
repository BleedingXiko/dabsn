"""Local equation and indexing checks for the opt-in CUDA kernels."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from triton_cpu_emulator import load_kernel_bodies

KERNELS = Path(__file__).resolve().parents[1] / "src" / "dabsn" / "kernels"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_core_step_matches_separate_product_in_both_directions(dtype):
    names = {
        "_p", "_tanh", "_softplus", "_load_params", "_fwd_math", "_fwd_product",
        "_bwd_product", "_bwd_load", "_bwd_local", "_step_fwd", "_step_bwd",
    }
    code, tl, ptr = load_kernel_bodies(KERNELS / "core_persistent.py", names)
    torch.manual_seed(281)
    b, t, h = 3, 5, 37
    bm, bn, bk = 2, 16, 16
    nb, nu = (b + bm - 1) // bm, (h + bn - 1) // bn
    wx, wgx = (torch.randn(b, t, h).to(dtype) for _ in range(2))
    recurrent = torch.randn(2 * h, h).mul_(0.1).to(dtype)
    params = torch.randn(19, h).mul_(0.15)
    initial = torch.randn(b, h) * 0.15, torch.rand(b, h), torch.rand(b, h) * 0.15
    final_grads = tuple(torch.randn_like(state) for state in initial)
    grads = [torch.randn(b, t, 2 * h).to(dtype)]
    grads.extend(torch.randn_like(wx) for _ in range(6))
    flags = (True, False, True, True, True, False, True)

    def run(fused):
        carry = tuple(state.clone() for state in initial)
        trajectory = torch.empty((b, t, h * 2), dtype=dtype)
        tapes = tuple(torch.empty_like(wx) for _ in range(7))
        extras = tuple(torch.empty_like(wx, dtype=torch.float32) for _ in range(6))
        y = torch.tanh(wx[:, 0].float() + carry[0]).to(dtype)
        for step in range(t):
            next_y = torch.empty_like(y)
            product = None if fused else ptr(y.float() @ recurrent.float().T)
            for lane in range(nb):
                for unit in range(nu):
                    tl.program = lane, unit
                    code["_step_fwd"](
                        product, ptr(wx), ptr(wgx), ptr(params), *map(ptr, carry), ptr(next_y),
                        ptr(trajectory), *map(ptr, tapes), *map(ptr, extras), b, t, h, step,
                        h, h, True, bm, bn, ptr(y), ptr(recurrent), bk if fused else 0,
                    )
            y = next_y

        _nov, plas, expr, _write, energy, sat, gate = tapes
        gb, ge, gc = (grad.clone() for grad in final_grads)
        gyp, gbp = torch.empty_like(gb), torch.empty_like(gb)
        gwx, gwgx, day = (torch.empty_like(wx) for _ in range(3))
        ppart, spart = torch.zeros(nb, 16, h), torch.zeros(nb * nu, 3)
        prev = None
        adj = None
        for step in reversed(range(t)):
            dout = torch.empty((b, 2 * h), dtype=dtype)
            for lane in range(nb):
                for unit in range(nu):
                    tl.program = lane, unit
                    code["_step_bwd"](
                        *map(ptr, (trajectory, energy, sat, gate, plas, expr, initial[0], initial[2])),
                        *map(ptr, grads), *map(ptr, (params, gb, ge, gc, gyp, gbp)),
                        None if adj is None else ptr(adj),
                        *map(ptr, (dout, gwx, gwgx, day, ppart, spart)), b, t, h, step, nu, h,
                        *flags, step < t - 1, bm, bn, None if prev is None else ptr(prev),
                        ptr(recurrent.T.contiguous()), bk if fused else 0,
                    )
            prev = dout
            adj = None if fused else dout.float() @ recurrent.float()
        gpre = (gyp + prev.float() @ recurrent.float()) * (1 - trajectory[:, 0, :h].float().square())
        gwx[:, 0] = gpre
        return (*carry, trajectory, *tapes, *extras, gbp + gpre, ge, gc, gwx, gwgx, day, ppart, spart)

    for actual, expected in zip(run(True), run(False)):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("activation", [0, 1, 2])
@pytest.mark.parametrize("feature_dtype", [torch.float32, torch.bfloat16])
def test_segment_capacity_preserves_event_order_and_carry_rounding(activation, feature_dtype):
    names = {
        "_operand", "_segment_scan_kernel", "_segment_reverse_kernel",
        "_grouped_scan_kernel", "_grouped_reverse_kernel", "_grouped_gated_scan_kernel",
        "_grouped_gated_reverse_kernel",
    }
    code, tl, ptr = load_kernel_bodies(KERNELS / "capacity_triton.py", names)
    code["libdevice"] = SimpleNamespace(exp=torch.exp, tanh=torch.tanh)
    torch.manual_seed(73)
    b, t, a, groups, ba = 2, 7, 35, 5, 32
    c = groups * a
    bucket = torch.tensor([[4, 0, 0, 4, 1, 0, 4], [1, 1, 2, 1, 2, 4, 2]])
    lane = torch.arange(b).repeat_interleave(t)
    ordered, perm = torch.sort(bucket.flatten() * b + lane, stable=True)
    expected_off = torch.searchsorted(ordered, torch.arange(groups * b + 1))
    from dabsn.kernels import capacity_triton

    width = 5
    units = torch.arange(a // width)
    indices = bucket.unsqueeze(-1) * (a // width) + units
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DABSN_CAPACITY_SEGMENT_SCAN", "1")
        grouped = capacity_triton._groups(indices, b, t, a, c, True, unit_width=width)
    off = grouped["segment_off"]
    assert torch.equal(off, expected_off)
    assert torch.equal(grouped["perm"], perm)
    for block in (16, 32, 128):
        owner, low, high = capacity_triton._group_tiles(grouped, block)
        for g in range(groups):
            spans = [(start, stop) for start, stop in zip(low[owner == g], high[owner == g])
                     if start < stop]
            positions = [pos for start, stop in spans for pos in range(start, stop)]
            assert positions == list(range(off[g * b], off[(g + 1) * b]))
    pre, gate, cot = (torch.randn(b, t, a) for _ in range(3))
    bias, logit = torch.randn(c), torch.randn(c)
    initial, final_grad = (torch.randn(b, c).to(feature_dtype) for _ in range(2))
    gain = torch.tensor(0.67)

    def run(segmented):
        carry, adjoint = initial.clone(), final_grad.clone()
        us, act, old, states, dk, dg, dr = (pre.new_empty(pre.shape, dtype=feature_dtype) for _ in range(7))
        for segment in range(b * groups if segmented else b):
            for block in range((a + ba - 1) // ba):
                tl.program = segment, block
                if segmented:
                    code["_segment_scan_kernel"](
                        *map(ptr, (perm, off, pre, gate, bias, logit, carry, us, act, old, states)),
                        b, c, a, ba, 0, activation,
                    )
                    code["_segment_reverse_kernel"](
                        *map(ptr, (perm, off, cot, gain, logit, us, gate, act, old, adjoint, dk, dg, dr)),
                        b, c, a, ba, activation,
                    )
                elif activation:
                    code["_grouped_gated_scan_kernel"](
                        *map(ptr, (pre, gate, bucket, bias, logit, carry, us, act, old, states)),
                        t, c, a, ba, 0, activation,
                    )
                    code["_grouped_gated_reverse_kernel"](
                        *map(ptr, (cot, gain, bucket, logit, us, gate, act, old, adjoint, dk, dg, dr)),
                        t, c, a, ba, activation,
                    )
                else:
                    code["_grouped_scan_kernel"](
                        *map(ptr, (pre, bucket, bias, logit, carry, act, old, states)), t, c, a, ba, 0,
                    )
                    code["_grouped_reverse_kernel"](
                        *map(ptr, (cot, gain, bucket, logit, act, old, adjoint, dk, dr)), t, c, a, ba,
                    )
        return (carry, adjoint, act, old, states, dk, dr, us, dg) if activation else (
            carry, adjoint, act, old, states, dk, dr,
        )

    for actual, expected in zip(run(True), run(False)):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_capacity_split_k_handles_empty_buckets_and_tail_tiles():
    code, tl, ptr = load_kernel_bodies(
        KERNELS / "capacity_triton.py", {"_operand", "_grouped_tn_kernel"},
    )
    torch.manual_seed(64)
    a, width, groups = 19, 29, 4
    bm, bn, bk, splits = 16, 16, 8, 4
    counts = [1, 73, 0, 17]
    offsets = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()])
    perm = torch.randperm(sum(counts))
    p = torch.randn(sum(counts), a).bfloat16()
    x = torch.randn(sum(counts), width).bfloat16()
    partial = torch.full((splits, groups * a, width), float("nan"))
    tiles = groups * ((a + bm - 1) // bm) * ((width + bn - 1) // bn)
    for split in range(splits):
        for tile in range(tiles):
            tl.program = tile, split
            code["_grouped_tn_kernel"](
                ptr(p), ptr(x), ptr(perm), ptr(offsets), ptr(partial), None, None, None,
                a, width, bm, bn, bk, 0, False, 0, groups * a, 2, "ieee", splits,
            )
    expected = torch.cat([
        p[perm[lo:hi]].float().T @ x[perm[lo:hi]].float()
        for lo, hi in zip(offsets[:-1], offsets[1:])
    ])
    torch.testing.assert_close(partial.sum(0), expected, atol=2e-5, rtol=2e-5)
