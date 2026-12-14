"""CPU coverage for the math and addressing of Core and Read candidates."""
import pytest
import torch

from dabsn.kernels import core_persistent, read_chunk_glue
from triton_cpu_emulator import load_kernel_bodies


def test_native_product_dispatch(monkeypatch):
    from types import SimpleNamespace
    from dabsn.kernels import autotune
    cp = core_persistent
    options = {"gemv": object(), "mma8": SimpleNamespace(product_name="mma8")}
    monkeypatch.setattr(cp, "_gemv_candidate", lambda *_: options["gemv"])
    monkeypatch.setattr(cp, "_product_options", lambda *_: options)
    monkeypatch.setattr(autotune, "cached", lambda key, _: "mma8" if key[4] == "reverse" else "gemv")
    for route, dtype, codes in (("stepwise_cpp_products", torch.bfloat16, (1, 8)),
                                ("stepwise_cpp_pipeline", torch.float32, (2, 0)),
                                ("stepwise_cpp_gemv", torch.float32, (1, 0)),
                                ("stepwise_cpp", torch.float16, (0, 0))):
        for reverse, expected in zip((False, True), codes):
            fn = cp._selected_product(route, 4, 512, dtype, torch.device("cuda"), reverse=reverse)
            assert cp._native_product_code(fn, route) == expected


@pytest.mark.parametrize("seq", [True, False])
@pytest.mark.parametrize("norms", [True, False])
def test_single_tile_read_bodies(seq, norms):
    kernels, tl, ptr = load_kernel_bodies(read_chunk_glue.__file__, {
        "_cocktail4", "_masks", "_online", "_tile_lse", "_fwd_glue", "_bwd_glue"})
    tl.max = torch.amax
    tl.program = (0, 0, 0)
    r, n = 5, 11
    raw, u, un = torch.randn(3, r, n).unbind()
    pos = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1 << 30])
    args = list(map(ptr, (torch.randn(n), torch.randn(r, 4), torch.randn(n, 4),
                          pos, torch.randn(5))))
    scales = [ptr(torch.rand(r)), ptr(torch.rand(n))]
    strides = (r*n, n, n, r*4, 4, n*4, n, r, n)

    def run(phase):
        wsp, wi, g, gqs, bwsp, bwi = torch.zeros(6, r, n).unbind()
        lse, rows, cols = torch.empty(3, r), torch.empty(9, r), torch.zeros(6, n)
        meta = (*strides, seq, phase, norms, 8, 16)
        kernels["_fwd_glue"](ptr(raw), *args, *scales, ptr(wsp), ptr(wi), ptr(lse),
                             ptr(lse), r, n, r, 0, n, *meta)
        kernels["_bwd_glue"](ptr(raw), ptr(u), ptr(un), *args, ptr(lse), *scales,
                             ptr(g), ptr(gqs), ptr(bwsp), ptr(bwi), ptr(rows), ptr(rows),
                             ptr(cols), r, n, r, 0, n, 1, *meta)
        if seq:
            assert torch.isposinf(lse[:, 0]).all() and not wsp[0].any() and not wi[0].any()
        return wsp, wi, lse, rows, cols, g, gqs, bwsp, bwi

    torch.testing.assert_close(run(3), run(0))


def test_long_read_schedule_is_directional(monkeypatch):
    from dabsn.kernels import autotune
    raw = torch.empty(1, 17, 1025)
    def launch(phase, columns=128, warps=4):
        return phase, columns, warps
    for mode in ("alt", "base", None):
        monkeypatch.setattr(autotune, "choose", lambda *_: mode)
        for direction in ("forward", "backward"):
            result = read_chunk_glue._run_unsplit(launch, direction, raw, raw.dtype, True, True, 16, 128)
            alt = (0, 256, 4) if direction == "forward" else (0, 128, 8)
            assert result == (alt if mode == "alt" else (0, 128, 4))


def test_read_never_normalizes_a_partial_tile(monkeypatch):
    from dabsn.kernels import autotune
    monkeypatch.setattr(autotune, "choose", lambda *_: "single")
    for n, expected in [(15, 3), (16, 3), (17, 0)]:
        raw = torch.empty(1, 3, n)
        assert read_chunk_glue._run_unsplit(int, "forward", raw, raw.dtype, True, False, 4, 16) == expected


@pytest.mark.parametrize("cap,targets,allowed", [
    ((7, 5), "", False), ((8, 6), "", True),
    ((8, 6), "7.5+PTX", False), ((8, 6), "7.5+PTX;8.0", True),
    ((9, 0), "7.5+PTX 8.6", False), ((9, 0), "8.6+PTX", True),
])
def test_packed_mma_build_targets(monkeypatch, cap, targets, allowed):
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", targets)
    assert core_persistent._supports_packed_mma(cap) is allowed


@pytest.mark.parametrize("n,k", [(16, 16), (64, 32), (32, 64), (48, 80)])
@pytest.mark.parametrize("transpose", [False, True])
def test_packed_mma_lane_registers(n, k, transpose):
    # A lane in group g owns rows g and g+8. Within each row the
    # instruction consumes its pair and the pair eight columns later.
    values = torch.arange(n * k, dtype=torch.int32)
    matrix = values.view(k, n).T if transpose else values.view(n, k)
    dest = torch.empty(n, k, dtype=values.dtype)
    out = core_persistent._mma_operand(matrix, dest)
    assert out is dest
    assert torch.equal(out, core_persistent._mma_operand(matrix))
    reg = out.view(n // 16, k // 16, 32, 4, 2)
    for lane in range(32):
        for r in range(4):
            row = lane // 4 + 8 * (r % 2)
            col = 2 * (lane % 4) + 8 * (r // 2)
            expected = torch.stack((matrix[row::16, col::16], matrix[row::16, col+1::16]), -1)
            assert torch.equal(reg[:, :, lane, r], expected)


@pytest.mark.parametrize("b,t,h", [(1, 1, 1), (7, 5, 79)])
def test_finish_reverse_body(b, t, h):
    kernels, language, ptr = load_kernel_bodies(core_persistent.__file__, {"_finish_reverse"})
    u = torch.randn(b, t, 2 * h).half()
    gyp, adj, gbp = torch.randn(3, b, h).unbind()
    gb = torch.empty_like(gbp)
    gwx = torch.full((b, t, h), -7., dtype=torch.bfloat16)
    for task in range((b * h + 255) // 256):
        language.program = task
        kernels["_finish_reverse"](ptr(u), ptr(gyp), ptr(adj), ptr(gbp), ptr(gb), ptr(gwx),
                                   b * h, h, u.stride(0), gwx.stride(0), 256)
    expected = (gyp + adj) * (1 - u[:, 0, :h].float().square())
    torch.testing.assert_close(gb, gbp + expected)
    torch.testing.assert_close(gwx[:, 0], expected.bfloat16())
    assert (gwx[:, 1:] == -7).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width", [1, 17, 64])
def test_recurrent_pack_direct_cast(dtype, width):
    x, y = torch.randn(2, width, width).unbind()
    y = y.T
    with torch.no_grad():
        got = core_persistent.recurrent_operand(x, y, dtype)
    assert got.is_contiguous()
    assert torch.equal(got, torch.cat((x, y)).to(dtype))
    x.requires_grad_()
    core_persistent.recurrent_operand(x, y, dtype).float().sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


@pytest.mark.parametrize("b,s,i", [(1, 1, 1), (7, 9, 37), (128, 3, 29)])
def test_boundary_body(b, s, i):
    from pathlib import Path
    path = Path(core_persistent.__file__).with_name("core_online_replay.py")
    kernels, language, ptr = load_kernel_bodies(path, {"_trace_boundary"})
    x = torch.randn(b, s, i)
    response, decay = torch.randn(2, b, s).unbind()
    final, grad = torch.empty_like(x), torch.empty(s, i)
    for program in range((s * i + 63) // 64):
        language.program = program
        kernels["_trace_boundary"](ptr(x), ptr(response), ptr(decay), ptr(final), ptr(grad),
                                   b, s, i, 1 << (b - 1).bit_length(), 64)
    torch.testing.assert_close(final, x * decay[..., None])
    torch.testing.assert_close(grad, (x * response[..., None]).sum(0))


@pytest.mark.parametrize("n,r", [(1, 1), (3, 73), (17, 3), (129, 2)])
def test_span_reduction_body(n, r):
    kernels, language, ptr = load_kernel_bodies(read_chunk_glue.__file__, {"_reduce_spans"})
    language.max = torch.amax
    stat = torch.randn(2, n, 6, r, generator=torch.Generator().manual_seed(79))
    stat[:, :, 1::2].abs_()
    stat[0, :, 4, 0] = -torch.inf
    stat[0, :, 5, 0] = 0
    for lse, offset, width in ((True, 0, 3), (False, 0, 3), (False, 3, 6)):
        if not lse:
            stat.nan_to_num_(neginf=-10)
        actual = torch.full((2, 3 if lse else 9, r), -123.)
        expected = actual.clone()
        read_chunk_glue._span_reduce_into(stat, expected, lse=lse, offset=offset)
        for task in range(2 * ((r + 63) // 64) * width):
            language.program = task
            kernels["_reduce_spans"](ptr(stat), ptr(actual), r, n, width, offset,
                                     lse, 1 << (n - 1).bit_length(), 64)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        if lse:
            assert actual[0, 2, 0] == torch.inf
