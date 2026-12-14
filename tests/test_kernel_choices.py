"""Public dispatch controls, with no GPU allocation."""

from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from dabsn.kernels import KernelChoiceError, autotune, kernel_choices, kernel_options
from dabsn.kernels import read_chunked, read_flash


def test_backward_thread_sees_pins_and_restoration(monkeypatch):
    monkeypatch.setenv("DABSN_AUTOTUNE", "0")
    key = "read_flash_backend_v1|bwd|H512"
    dev = torch.device("cuda")
    with ThreadPoolExecutor(max_workers=1) as worker:
        assert worker.submit(autotune.cached, key, dev).result() is None
        with kernel_choices(flash_bwd="triton"):
            assert worker.submit(autotune.cached, key, dev).result() == "triton"
        assert worker.submit(autotune.cached, key, dev).result() is None


def test_catalog_dispatch(monkeypatch):
    device = torch.device("cuda")
    monkeypatch.setenv("DABSN_AUTOTUNE", "1")
    monkeypatch.setattr(autotune, "_load", lambda: pytest.fail("read cache"))
    monkeypatch.setattr(autotune, "_save", lambda: pytest.fail("wrote cache"))
    keys = {
        "core": "core|v8|bf16", "online_core": ("core_online_v2", "key"),
        "core_trace": ("core_trace_v2",), "read": "read_v5_4-merge|token|seq",
        "bmm16": ("bmm16_tile",), "grouped_relu2": ("grouped_relu2_v1",),
        "grouped_relu2_backward": ("grouped_relu2_backward_v1",),
    }
    for op in ("tn", "nn", "nt"):
        keys["capacity_" + op] = ("cap_group_tile_v5", op)
    for kind in ("fwd", "bwd"):
        keys["flash_" + kind] = "read_flash_backend_v1|" + kind + "|H512"
    for kind in ("fwd", "query", "bank"):
        keys["tile_" + kind] = "read_flash_tile_v3|" + kind + "|H512"
    for direction in ("forward", "reverse"):
        keys["product_" + direction] = ("core_product", 1, 64, "bf16", direction)
    for direction in ("forward", "backward"):
        for prefix in ("read_wide_single", "read_single_tile", "read_long_tile"):
            keys[prefix + "_" + direction] = (prefix, direction)
    for name, values in kernel_options().items():
        key = keys.get(name, (name,))
        assert values[0] == "auto"
        for value in values[1:]:
            with kernel_choices(**{name: value}):
                assert autotune.cached(key, device) == value
                assert autotune.choose(key, device, {value: lambda: pytest.fail("ran probe")}) == value


def test_nested_choices_and_validation(monkeypatch):
    dev = torch.device("cuda")
    monkeypatch.setenv("DABSN_AUTOTUNE", "0")
    with pytest.raises(KernelChoiceError), kernel_choices(bogus="auto"):
        pass
    with pytest.raises(KernelChoiceError), kernel_choices(read="typo"):
        pass
    with kernel_choices(read="flash", read_membership="single"):
        with pytest.raises(KernelChoiceError):
            autotune.choose(("read_membership",), dev, {"sort": lambda: None})
        with pytest.raises(RuntimeError), kernel_choices(read="auto"):
            assert autotune.cached("read_v5_|bank", dev) is None
            raise RuntimeError
        assert autotune.cached("read_v5_|bank", dev) == "flash"
    assert autotune.cached("read_v5_|bank", dev) is None


def test_manual_read_and_tile_ignore_warm_cache(monkeypatch):
    q = SimpleNamespace(shape=(1, 128, 512), dtype=torch.float16, device=torch.device("cuda"),
                        is_cuda=True, dim=lambda: 3)
    monkeypatch.setenv("DABSN_READ_CHUNKED", "1")
    monkeypatch.setenv("DABSN_READ_CHUNKED16", "1")
    monkeypatch.setattr(read_flash, "_WORKING", {})
    monkeypatch.setattr(read_flash, "_tile_candidates", lambda *_: {"base": {"BH": 512}})
    for route in ("flash", "chunked"):
        with kernel_choices(read=route):
            assert read_chunked.chunked_read_supported(q, q) == (route == "chunked")
    calls = []
    with kernel_choices(tile_fwd="base"):
        read_flash._launch("fwd", q, 128, False, calls.append)
    assert calls == [{"BH": 512}]
    assert not read_flash._WORKING
