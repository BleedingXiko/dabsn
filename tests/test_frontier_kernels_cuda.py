"""Correctness tests for Frontier kernel optimizations:
- Multi-tile core_mma (modes 4, 8, 16, 104, 108, 204, 208)
- Weight-stationary PTX mma.sync forward + 8-warp parallel backward (including BN=8)
- Online growing-bank zero-copy append + saved bank operands + in-place eligibility + fused CE
- Unequal input_dim != state_dim and partial final chunks
"""

from __future__ import annotations

import os
import pytest
import torch

import dabsn
from dabsn.kernels import core_persistent as cp
from dabsn.runtime import train_step
from dabsn.temporal_credit import initial_online_temporal_state


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("batch,k,n", [(1, 256, 512), (8, 256, 512), (17, 512, 1024), (48, 512, 1024), (64, 1024, 2048), (128, 512, 1024)])
def test_core_mma_all_modes_parity(dtype, batch, k, n):
    dev = torch.device("cuda", 0)
    if torch.cuda.get_device_capability(dev)[0] < 8:
        pytest.skip("SM80+ required for mma.sync")
    from dabsn.kernels.cuda_ext import load_cuda_ext

    ext = load_cuda_ext(dev)
    assert ext is not None and hasattr(ext, "core_mma")
    torch.manual_seed(11)
    x = torch.randn((batch, k), device=dev, dtype=dtype)
    w = torch.randn((n, k), device=dev, dtype=dtype)
    ref = torch.mm(x.float(), w.float().t())
    packed = cp._mma_operand(w)

    modes = [4, 8, 16, 104, 108]
    if n % 32 == 0:
        modes.extend([204, 208, 214, 218])
    for mode in modes:
        out = torch.empty((batch, n), device=dev, dtype=torch.float32)
        ext.core_mma(x, packed, out, mode)
        torch.cuda.synchronize()
        max_err = (out - ref).abs().max().item()
        assert max_err < 2e-3, f"mode={mode} dtype={dtype} shape=({batch},{k},{n}) err={max_err}"


@pytest.mark.parametrize("route", ["stepwise_cpp_rows_8_products", "stepwise_cpp_rows_16_products"])
@pytest.mark.parametrize("batch,steps,hidden", [(32, 12, 256), (64, 8, 256)])
def test_stepwise_cpp_rows_products_parity(route, batch, steps, hidden):
    dev = torch.device("cuda", 0)
    if torch.cuda.get_device_capability(dev)[0] < 8:
        pytest.skip("SM80+ required for core_mma stepwise routes")
    dabsn.kernels.enable("cuda")

    def run_route(target_route):
        torch.manual_seed(31)
        core = dabsn.DABSNCore(hidden, hidden).to(dev)
        x = torch.randn((batch, steps, hidden), device=dev, dtype=torch.float32, requires_grad=True)
        prev = cp._FORCED_ROUTE
        cp._FORCED_ROUTE = target_route
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outs = core(x, return_writes=True, return_cocktail=True)
                loss = sum((o.float() * torch.linspace(0.5, 1.5, o.numel(), device=dev).view_as(o)).mean() for o in outs)
            loss.backward()
        finally:
            cp._FORCED_ROUTE = prev
        return [o.detach().float() for o in outs], x.grad.detach().float(), {
            n: p.grad.detach().float() for n, p in core.named_parameters() if p.grad is not None
        }

    ref_outs, ref_xg, ref_pg = run_route("stepwise")
    cand_outs, cand_xg, cand_pg = run_route(route)
    for i, (r, c) in enumerate(zip(ref_outs, cand_outs)):
        assert (r - c).abs().max().item() < 5e-2, f"{route} fwd[{i}] mismatch"
    assert (ref_xg - cand_xg).abs().max().item() < 5e-2, f"{route} x.grad mismatch"
    for name in ref_pg:
        err = (ref_pg[name] - cand_pg[name]).abs().max().item()
        denom = max(1.0, ref_pg[name].abs().max().item())
        assert err / denom < 5e-2, f"{route} param {name} grad mismatch: {err} / {denom}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("batch,steps,hidden", [(1, 16, 256), (5, 24, 256), (8, 32, 256), (16, 20, 512)])
def test_weight_stationary_ptx_fwd_bwd_parity(dtype, batch, steps, hidden):
    dev = torch.device("cuda", 0)
    if torch.cuda.get_device_capability(dev)[0] < 8:
        pytest.skip("SM80+ required for WS PTX MMA")
    dabsn.kernels.enable("cuda")
    torch.manual_seed(23)

    def run_route(route):
        torch.manual_seed(23)
        core = dabsn.DABSNCore(hidden, hidden).to(dev)
        x = torch.randn((batch, steps, hidden), device=dev, dtype=torch.float32, requires_grad=True)
        prev = cp._FORCED_ROUTE
        cp._FORCED_ROUTE = route
        try:
            with torch.autocast("cuda", dtype=dtype):
                outs = core(x, return_writes=True, return_cocktail=True)
                loss = sum((o.float() * torch.linspace(0.5, 1.5, o.numel(), device=dev).view_as(o)).mean() for o in outs)
            loss.backward()
        finally:
            cp._FORCED_ROUTE = prev
        return [o.detach().float() for o in outs], x.grad.detach().float(), {
            n: p.grad.detach().float() for n, p in core.named_parameters() if p.grad is not None
        }

    ref_outs, ref_xg, ref_pg = run_route("stepwise")
    ws_outs, ws_xg, ws_pg = run_route("weight_stationary")

    tol_fwd = 5e-2 if dtype == torch.bfloat16 else 2e-2
    tol_bwd = 5e-2 if dtype == torch.bfloat16 else 2e-2
    for i, (r, w) in enumerate(zip(ref_outs, ws_outs)):
        err = (r - w).abs().max().item()
        assert err < tol_fwd, f"fwd out[{i}] mismatch: {err}"
    assert (ref_xg - ws_xg).abs().max().item() < tol_bwd, "x.grad mismatch"
    for name in ref_pg:
        err = (ref_pg[name] - ws_pg[name]).abs().max().item()
        denom = max(1.0, ref_pg[name].abs().max().item())
        assert err / denom < tol_bwd, f"param {name} grad mismatch: {err} / {denom}"


@pytest.mark.parametrize("stream_policy", ["reset_each_batch", "carry_lanes"])
@pytest.mark.parametrize("input_dim,state_dim,batch,steps,chunk", [
    (128, 128, 4, 300, 128),
    (128, 256, 3, 193, 64),
    (256, 128, 4, 257, 96),
])
def test_online_growing_bank_inplace_elig_and_saved_bank_parity(
    stream_policy, input_dim, state_dim, batch, steps, chunk
):
    dev = torch.device("cuda", 0)
    dabsn.kernels.enable("cuda")

    def run(fast: bool):
        env_backup = {
            k: os.environ.get(k)
            for k in (
                "DABSN_ONLINE_GROWING_BANK",
                "DABSN_ONLINE_INPLACE_ELIG",
                "DABSN_READ_BANK_SAVE_OPERANDS",
                "DABSN_FUSED_LINEAR_CE",
            )
        }
        os.environ["DABSN_ONLINE_GROWING_BANK"] = "1" if fast else "0"
        os.environ["DABSN_ONLINE_INPLACE_ELIG"] = "1" if fast else "0"
        os.environ["DABSN_READ_BANK_SAVE_OPERANDS"] = "1" if fast else "0"
        os.environ["DABSN_FUSED_LINEAR_CE"] = "1" if fast else "0"
        try:
            torch.manual_seed(41)
            model = dabsn.DABSNSequenceLM(256, input_dim, state_dim=state_dim, temporal_credit="online").to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            streams = tuple(range(batch))
            state = initial_online_temporal_state(
                model, batch, stream_policy=stream_policy, stream_ids=streams,
                device=dev, dtype=torch.float32, temporal_chunk_size=chunk,
            )
            losses = []
            for s in range(2):
                x = torch.randint(0, 256, (batch, steps), device=dev)
                y = torch.randint(0, 256, (batch, steps), device=dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, state = train_step(
                        model, x, y, opt, temporal_state=state,
                        temporal_chunk_size=chunk, stream_ids=streams, clip_grad_norm=1.0,
                    )
                losses.append(float(loss))
            return losses, {n: p.detach().float().clone() for n, p in model.named_parameters()}, state
        finally:
            for k, v in env_backup.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    ref_losses, ref_params, ref_state = run(False)
    fast_losses, fast_params, fast_state = run(True)

    for i, (rl, fl) in enumerate(zip(ref_losses, fast_losses)):
        assert abs(rl - fl) < 1e-4, f"step {i} loss mismatch: {rl} vs {fl}"
    for name in ref_params:
        err = (ref_params[name] - fast_params[name]).abs().max().item()
        assert err < 2e-4, f"param {name} drift: {err}"
    for t_ref, t_fast in zip(ref_state.layers[0].core_eligibility.tensors(), fast_state.layers[0].core_eligibility.tensors()):
        assert (t_ref - t_fast).abs().max().item() < 2e-4
    for k in ref_state.layers[0].read_bank:
        a = ref_state.layers[0].read_bank[k]
        b = fast_state.layers[0].read_bank[k]
        assert a.shape == b.shape
        if a.is_floating_point():
            assert (a - b).abs().max().item() < 1e-4
        else:
            assert torch.equal(a, b)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("mode", ["seq", "field"])
@pytest.mark.parametrize("H", [63, 128, 256, 384, 512, 769])
def test_flash3_cuda_tokens_parity(dtype, mode, H):
    dev = torch.device("cuda", 0)
    if torch.cuda.get_device_capability(dev)[0] < 8:
        pytest.skip("SM80+ required for Flash-3 CUDA PTX MMA")
    from dabsn.kernels.read_flash import admitted_three_way_read_tokens, _flash3_cuda_ext

    if _flash3_cuda_ext(torch.empty((1, 1, H), device=dev, dtype=dtype), backward=True) is None:
        pytest.skip("Flash-3 CUDA extension unavailable or insufficient opt-in SMEM")

    B, T, N = 2, 73, 55
    torch.manual_seed(101 + H)
    expr0 = torch.randn((B, T, H), device=dev, dtype=torch.float32)
    write0 = torch.randn((B, T, H), device=dev, dtype=torch.float32)
    cock0 = torch.nn.functional.normalize(torch.randn((B, T, 4), device=dev, dtype=torch.float32), dim=-1)
    kba0 = torch.randn((B, T), device=dev, dtype=torch.float32) * 0.2
    # Non-trivial sparse front-packed bank with distinct indices (admitted_order contract)
    # and invalid tail slots; lane 0 starts at pos=3 so rows 0..2 are empty.
    idx = torch.arange(T - N, T, device=dev, dtype=torch.long).unsqueeze(0).expand(B, N).clone()
    valid = torch.zeros((B, N), device=dev, dtype=torch.bool)
    lane0 = torch.arange(3, T, 2, device=dev, dtype=torch.long)[:40]
    idx[0, : lane0.numel()] = lane0
    valid[0, : lane0.numel()] = True
    # Fill remaining invalid tail slots on lane 0 with unused indices (0, 1, 2, ... not in lane0)
    used0 = set(lane0.tolist())
    rem0 = [i for i in range(T) if i not in used0][: N - lane0.numel()]
    idx[0, lane0.numel() :] = torch.tensor(rem0, device=dev, dtype=torch.long)
    idx[1, :N] = torch.arange(0, N, device=dev, dtype=torch.long)
    valid[1, :50] = True
    grad_out = torch.randn((B, T, H), device=dev, dtype=torch.float32)

    def run(backend: str):
        prev = os.environ.get("DABSN_READ_FLASH_BACKEND")
        os.environ["DABSN_READ_FLASH_BACKEND"] = backend
        try:
            expr = expr0.clone().requires_grad_(True)
            write = write0.clone().requires_grad_(True)
            cock = cock0.clone().requires_grad_(True)
            kba = kba0.clone().requires_grad_(True)
            scale = torch.tensor([3.5], device=dev, requires_grad=True)
            sg = torch.tensor([1.0], device=dev, requires_grad=True)
            pg = torch.tensor([0.7], device=dev, requires_grad=True)
            ig = torch.tensor([0.35], device=dev, requires_grad=True)
            cg = torch.tensor([0.8], device=dev, requires_grad=True)
            with torch.autocast("cuda", dtype=dtype):
                out = admitted_three_way_read_tokens(
                    expr, write, cock, kba, scale, idx, valid, mode=mode,
                    short_gain=sg, pad_gain=pg, induct_gain=ig, cocktail_gain=cg,
                )
            (out.float() * grad_out).sum().backward()
            return (
                out.detach().float(),
                [t.grad.detach().float() for t in (expr, write, cock, kba, scale, sg, pg, ig, cg)],
            )
        finally:
            if prev is None:
                os.environ.pop("DABSN_READ_FLASH_BACKEND", None)
            else:
                os.environ["DABSN_READ_FLASH_BACKEND"] = prev

    ref_out, ref_grads = run("triton")
    cu_out, cu_grads = run("cuda")
    tol = 3e-2 if dtype == torch.bfloat16 else 1e-2
    assert (ref_out - cu_out).abs().max().item() < tol, f"fwd mismatch H={H} mode={mode} dtype={dtype}"
    names = ("expr", "write", "cock", "kba", "scale", "sg", "pg", "ig", "cg")
    for name, rg, cg_ in zip(names, ref_grads, cu_grads):
        err = (rg - cg_).abs().max().item()
        denom = max(1.0, rg.abs().max().item())
        assert err / denom < tol, f"grad {name} mismatch H={H} mode={mode} dtype={dtype}: {err}/{denom}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("partial", [False, True])
def test_flash3_cuda_gathered_and_bank_parity(dtype, partial):
    dev = torch.device("cuda", 0)
    if torch.cuda.get_device_capability(dev)[0] < 8:
        pytest.skip("SM80+ required for Flash-3 CUDA PTX MMA")
    from dabsn.kernels.read_flash import (
        admitted_three_way_read_bank,
        admitted_three_way_read_flash,
        _flash3_cuda_ext,
    )

    if _flash3_cuda_ext(torch.empty((1, 1, 256), device=dev, dtype=dtype), backward=True) is None:
        pytest.skip("Flash-3 CUDA extension unavailable")

    B, T, S, N, H = 2, 41, 77, 68, 300
    torch.manual_seed(202)
    q0 = torch.nn.functional.normalize(torch.randn((B, T, H), device=dev), dim=-1)
    k0 = torch.nn.functional.normalize(torch.randn((B, N, H), device=dev), dim=-1)
    v0 = torch.randn((B, N, H), device=dev)
    vn0 = torch.randn((B, N, H), device=dev)
    cq0 = torch.nn.functional.normalize(torch.randn((B, T, 4), device=dev), dim=-1)
    ck0 = torch.nn.functional.normalize(torch.randn((B, N, 4), device=dev), dim=-1)
    kb0 = torch.randn((B, N), device=dev) * 0.2
    adm0 = torch.randn((B, N), device=dev) * 0.2
    idx_g = torch.arange(N, device=dev).unsqueeze(0).expand(B, N) - (N - T)
    valid_g = torch.ones((B, N), device=dev, dtype=torch.bool)
    valid_g[0, -5:] = False
    go = torch.randn((B, T, H), device=dev)

    def run_gathered(backend: str):
        prev = os.environ.get("DABSN_READ_FLASH_BACKEND")
        os.environ["DABSN_READ_FLASH_BACKEND"] = backend
        try:
            q = q0.clone().requires_grad_(True)
            k = k0.clone().requires_grad_(True)
            v = v0.clone().requires_grad_(True)
            vn = vn0.clone().requires_grad_(True)
            cq = cq0.clone().requires_grad_(True)
            ck = ck0.clone().requires_grad_(True)
            kb = kb0.clone().requires_grad_(True)
            adm = adm0.clone().requires_grad_(True)
            scale = torch.tensor([4.0], device=dev, requires_grad=True)
            sg = torch.tensor([1.0], device=dev, requires_grad=True)
            pg = torch.tensor([0.6], device=dev, requires_grad=True)
            ig = torch.tensor([0.4], device=dev, requires_grad=True)
            cg = torch.tensor([0.9], device=dev, requires_grad=True)
            with torch.autocast("cuda", dtype=dtype):
                out = admitted_three_way_read_flash(
                    q, k, v, vn, cq, ck, kb, adm, scale, idx_g, valid_g, mode="seq",
                    short_gain=sg, pad_gain=pg, induct_gain=ig, cocktail_gain=cg,
                )
            (out.float() * go).sum().backward()
            return out.detach().float(), [t.grad.detach().float() for t in (q, k, v, vn, cq, ck, kb, scale, sg, pg, ig, cg)]
        finally:
            if prev is None:
                os.environ.pop("DABSN_READ_FLASH_BACKEND", None)
            else:
                os.environ["DABSN_READ_FLASH_BACKEND"] = prev

    if not partial:
        r_out, r_gs = run_gathered("triton")
        c_out, c_gs = run_gathered("cuda")
        tol = 3e-2 if dtype == torch.bfloat16 else 1e-2
        assert (r_out - c_out).abs().max().item() < tol
        for rg, cg_ in zip(r_gs, c_gs):
            assert (rg - cg_).abs().max().item() / max(1.0, rg.abs().max().item()) < tol

    # ABI 3: bank read with carried negative positions and optional PARTIAL grad_rows_from
    w_src0 = torch.randn((B, S, H), device=dev)
    ck_src0 = torch.nn.functional.normalize(torch.randn((B, S, 4), device=dev), dim=-1)
    kba_src0 = torch.randn((B, S), device=dev) * 0.2
    b_idx = torch.arange(N, device=dev).unsqueeze(0).expand(B, N)
    b_pos = b_idx - (S - T)
    b_valid = torch.ones((B, N), device=dev, dtype=torch.bool)
    b_valid[1, -3:] = False
    rowlo = torch.full((B,), S - T, device=dev, dtype=torch.int32) if partial else None

    def run_bank(backend: str):
        prev = os.environ.get("DABSN_READ_FLASH_BACKEND")
        os.environ["DABSN_READ_FLASH_BACKEND"] = backend
        try:
            q = q0.clone().requires_grad_(True)
            w = w_src0.clone().requires_grad_(True)
            cq = cq0.clone().requires_grad_(True)
            ck = ck_src0.clone().requires_grad_(True)
            kba = kba_src0.clone().requires_grad_(True)
            scale = torch.tensor([4.0], device=dev, requires_grad=True)
            sg = torch.tensor([1.0], device=dev, requires_grad=True)
            pg = torch.tensor([0.6], device=dev, requires_grad=True)
            ig = torch.tensor([0.4], device=dev, requires_grad=True)
            cg = torch.tensor([0.9], device=dev, requires_grad=True)
            with torch.autocast("cuda", dtype=dtype):
                out = admitted_three_way_read_bank(
                    q, w, cq, ck, kba, scale, b_idx, b_pos, b_valid,
                    short_gain=sg, pad_gain=pg, induct_gain=ig, cocktail_gain=cg,
                    grad_rows_from=rowlo,
                )
            (out.float() * go).sum().backward()
            return out.detach().float(), [t.grad.detach().float() for t in (q, w, cq, ck, kba, scale, sg, pg, ig, cg)]
        finally:
            if prev is None:
                os.environ.pop("DABSN_READ_FLASH_BACKEND", None)
            else:
                os.environ["DABSN_READ_FLASH_BACKEND"] = prev

    rb_out, rb_gs = run_bank("triton")
    cb_out, cb_gs = run_bank("cuda")
    tol = 3e-2 if dtype == torch.bfloat16 else 1e-2
    assert (rb_out - cb_out).abs().max().item() < tol
    for idx_g_i, (rg, cg_) in enumerate(zip(rb_gs, cb_gs)):
        if partial and idx_g_i == 1:
            # Only current chunk rows (>= S - T) carry write gradient in PARTIAL mode.
            rg = rg[:, S - T:]
            cg_ = cg_[:, S - T:]
        assert (rg - cg_).abs().max().item() / max(1.0, rg.abs().max().item()) < tol


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_chunked_linear_ce_cuda_autocast_parity(dtype):
    from dabsn.runtime.loss import chunked_linear_cross_entropy

    dev = torch.device("cuda", 0)
    torch.manual_seed(303)
    B, T, H, V = 4, 64, 256, 1024
    h0 = torch.randn((B, T, H), device=dev, dtype=torch.float32)
    w0 = torch.randn((V, H), device=dev, dtype=torch.float32) * 0.05
    b0 = torch.randn((V,), device=dev, dtype=torch.float32) * 0.05
    y = torch.randint(0, V, (B, T), device=dev)

    # Reference: PyTorch autocast F.linear -> FP32 cross_entropy
    hr, wr, br = (t.clone().requires_grad_(True) for t in (h0, w0, b0))
    with torch.autocast("cuda", dtype=dtype):
        logits = torch.nn.functional.linear(hr, wr, br)
    loss_ref = torch.nn.functional.cross_entropy(logits.float().reshape(-1, V), y.reshape(-1))
    loss_ref.backward()

    # Default autocast-faithful chunked linear CE
    hc, wc, bc = (t.clone().requires_grad_(True) for t in (h0, w0, b0))
    with torch.autocast("cuda", dtype=dtype):
        loss_c = chunked_linear_cross_entropy(hc, wc, bc, y, chunk_budget=4096)
    loss_c.backward()

    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    assert abs(float(loss_ref) - float(loss_c)) < 5e-3
    assert (hr.grad - hc.grad).abs().max().item() < tol
    assert (wr.grad - wc.grad).abs().max().item() < tol
    assert (br.grad - bc.grad).abs().max().item() < 5e-4
