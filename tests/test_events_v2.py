import pytest
import torch
import torch.nn as nn

from dabsn import (
    EventCode,
    StrictFallbackError,
    add_event_listener,
    emit_event,
    remove_event_listener,
    strict_events,
)
from dabsn.distributed import DistributedState, wrap_distributed
from dabsn.runtime.dispatch import (
    log_routing_once,
    reset_routing_log,
    warn_routing_once,
)


def test_fallback_events_require_every_corrective_field():
    with pytest.raises(ValueError, match="corrective_action"):
        emit_event(
            EventCode.PERFORMANCE_FALLBACK,
            fallback=True,
            reason="fixture",
            requested_path="fast",
            selected_path="slow",
        )


def test_strict_mode_turns_fallback_into_exception():
    with strict_events():
        with pytest.raises(StrictFallbackError, match="corrective action"):
            emit_event(
                EventCode.PERFORMANCE_FALLBACK,
                fallback=True,
                reason="fixture",
                requested_path="fast",
                selected_path="slow",
                corrective_action="install the fast backend",
            )


def test_legacy_dispatch_routes_emit_stable_structured_events():
    reset_routing_log()
    events = []
    add_event_listener(events.append)
    try:
        log_routing_once("core", "triton", shape=(2, 8, 16))
        warn_routing_once(
            "read",
            "requested compact kernel is unavailable",
            requested_path="compact-triton",
            selected_path="eager-reference",
            corrective_action="install a supported Triton build",
        )
    finally:
        remove_event_listener(events.append)
    assert [event.code for event in events] == [
        EventCode.KERNEL_SELECTION,
        EventCode.PERFORMANCE_FALLBACK,
    ]
    assert events[1].fallback is True
    assert events[1].fields["requested_path"] == "compact-triton"


def test_non_distributed_placement_is_still_observable():
    events = []
    add_event_listener(events.append)
    try:
        module = torch.nn.Linear(2, 2)
        assert wrap_distributed(module, DistributedState()) is module
    finally:
        remove_event_listener(events.append)
    placement = next(event for event in events if event.code == EventCode.DISTRIBUTED_PLACEMENT)
    assert placement.fields["kind"] == "none"
