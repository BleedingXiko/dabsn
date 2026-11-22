"""``check_component``'s direct-versus-composed smoke check compares the
fastest per-call times: a constant composition overhead on every call fails it,
while host stalls (GC, CPU-quota throttling) on some calls do not."""

import importlib
import sys
import time
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures/dabsn_external_fixture/src"


@pytest.fixture()
def scale_key():
    from dabsn import component_registry

    sys.path.insert(0, str(FIXTURE))
    try:
        package = importlib.import_module("dabsn_external_fixture")
    finally:
        sys.path.remove(str(FIXTURE))
    key = "fixture.scale"
    if key not in component_registry.keys():
        component_registry.register(package.ScaleProvider(), distribution="dabsn-external-fixture",
                                    version="1.0.0")
    return key


def _smoke(key):
    from dabsn.conformance import check_component

    report = check_component(key, {"width": 8, "scale": 1.5}, device="cpu")
    return [c for c in report.checks if c.name == "direct-versus-composed-smoke"][0]


def test_constant_overhead_fails(scale_key, monkeypatch):
    from dabsn.graph import DABSNGraph

    original = DABSNGraph.forward_sequence

    def slow(self, value):
        time.sleep(0.002)
        return original(self, value)

    monkeypatch.setattr(DABSNGraph, "forward_sequence", slow)
    assert _smoke(scale_key).status == "fail"


def test_isolated_stalls_do_not_fail(scale_key, monkeypatch):
    from dabsn.graph import DABSNGraph

    original = DABSNGraph.forward_sequence
    calls = {"n": 0}

    def stalling(self, value):
        calls["n"] += 1
        if calls["n"] % 10 == 0:  # isolated ~100 ms stalls: at most 3 of the 21 timed calls
            time.sleep(0.1)
        return original(self, value)

    monkeypatch.setattr(DABSNGraph, "forward_sequence", stalling)
    assert _smoke(scale_key).status == "pass"
