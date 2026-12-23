"""OperationHandles: an operation is a state that ends once (ADR-0066).

Covers token minting, the one-time end every reader shares, cancel as a request,
and the bounded history of ended operations.
"""

from __future__ import annotations

import gc
import threading
import weakref

import pytest
from zcu_tools.gui.event_bus import EventOrigin
from zcu_tools.gui.session.operation_handles import CancelHook, OperationOutcome
from zcu_tools.gui.session.operation_handles import (
    OperationHandles as _OperationHandles,
)

from tests.gui._lifecycle_waits import running, waiting_call

_USER_ORIGIN = EventOrigin(kind="user")
_FINISHED = OperationOutcome("finished")


class OperationHandles(_OperationHandles):
    """Lifecycle tests use a fixed explicit origin fixture."""

    def create(
        self,
        cancel_hook: CancelHook | None = None,
        *,
        origin: EventOrigin = _USER_ORIGIN,
        kind: str = "test",
        note: str = "test operation",
        tab: str | None = None,
    ) -> int:
        return super().create(cancel_hook, origin=origin, kind=kind, note=note, tab=tab)


@pytest.mark.parametrize("message", [None, ""])
def test_failed_outcome_requires_message(message: str | None) -> None:
    """Reject a missing diagnostic when constructing a failed operation result."""
    with pytest.raises(
        ValueError, match="failed operation requires a non-empty error message"
    ):
        OperationOutcome("failed", message)


def test_create_mints_unique_increasing_tokens() -> None:
    handles = OperationHandles()
    assert [handles.create() for _ in range(3)] == [1, 2, 3]


def test_event_origin_is_retained_after_the_end() -> None:
    handles = OperationHandles()
    token = handles.create(origin=EventOrigin(kind="agent", client_id="client-a"))
    expected = EventOrigin(kind="agent", client_id="client-a", operation_id=str(token))

    assert handles.event_origin(token) == expected
    handles.settle(token, _FINISHED)
    assert handles.event_origin(token) == expected


# ---------------------------------------------------------------------------
# The end: set once, the same for every reader
# ---------------------------------------------------------------------------


def test_outcome_is_none_until_the_operation_ends() -> None:
    handles = OperationHandles()
    token = handles.create()
    assert handles.outcome(token) is None
    handles.settle(token, _FINISHED)
    assert handles.outcome(token) == _FINISHED
    assert handles.outcome(token) == _FINISHED


def test_first_end_wins() -> None:
    handles = OperationHandles()
    token = handles.create()
    handles.settle(token, OperationOutcome("cancelled"))
    handles.settle(token, _FINISHED)
    assert handles.outcome(token) == OperationOutcome("cancelled")


def test_wait_wakes_when_the_operation_ends(monkeypatch) -> None:
    handles = OperationHandles()
    token = handles.create()
    ended = OperationOutcome("failed", "boom")

    with waiting_call(monkeypatch, lambda: handles.wait(token)) as (arrived, result):
        try:
            assert arrived.wait(30)
            assert handles.outcome(token) is None
        finally:
            handles.settle(token, ended)
    assert result.result() == ended


def test_wait_returns_at_once_after_the_end() -> None:
    handles = OperationHandles()
    token = handles.create()
    handles.settle(token, _FINISHED)
    assert handles.wait(token) == _FINISHED


def test_a_constant_reader_does_not_keep_the_end_from_waiters(monkeypatch) -> None:
    """The startup script waits while an agent keeps asking about the same connection."""
    handles = OperationHandles()
    token = handles.create()
    ended = OperationOutcome("failed", "no route")
    reading = threading.Event()
    stop_reading = threading.Event()

    def wait() -> OperationOutcome:
        return handles.wait(token)

    def read() -> OperationOutcome | None:
        while not stop_reading.is_set():
            handles.outcome(token)
            reading.set()
        return handles.outcome(token)

    with (
        waiting_call(monkeypatch, wait) as (first_arrived, first),
        waiting_call(monkeypatch, wait) as (second_arrived, second),
        waiting_call(monkeypatch, wait) as (third_arrived, third),
        waiting_call(monkeypatch, wait) as (fourth_arrived, fourth),
        running(read) as reader,
    ):
        try:
            for arrived in (
                first_arrived,
                second_arrived,
                third_arrived,
                fourth_arrived,
                reading,
            ):
                assert arrived.wait(30)
            handles.settle(token, ended)
            # The end reaches every waiter; 30 s only guards against a hang.
            ends = [w.result(30) for w in (first, second, third, fourth)]
            assert ends == [ended] * 4
        finally:
            handles.settle(token, ended)
            stop_reading.set()
    assert reader.result() == ended


def test_unknown_operation_is_an_error_for_every_reader() -> None:
    handles = OperationHandles()
    for read in (handles.outcome, handles.wait, handles.cancel, handles.event_origin):
        with pytest.raises(KeyError, match="unknown or evicted"):
            read(999)


def test_old_ended_operations_are_dropped_but_running_ones_are_kept() -> None:
    handles = OperationHandles()
    running_token = handles.create()
    ended = [handles.create() for _ in range(40)]
    for token in ended:
        handles.settle(token, _FINISHED)

    with pytest.raises(KeyError, match="unknown or evicted"):
        handles.outcome(ended[0])
    assert handles.outcome(ended[-1]) == _FINISHED
    assert handles.outcome(running_token) is None


# ---------------------------------------------------------------------------
# cancel: a request, not an end
# ---------------------------------------------------------------------------


def test_cancel_calls_the_hook_and_leaves_the_operation_running() -> None:
    called: list[bool] = []
    handles = OperationHandles()
    token = handles.create(lambda: called.append(True))

    assert handles.cancel(token) is True
    assert called == [True]
    assert handles.outcome(token) is None


def test_cancel_reports_an_operation_that_cannot_be_cancelled() -> None:
    handles = OperationHandles()
    token = handles.create()
    assert handles.cancel(token) is False
    assert handles.outcome(token) is None


def test_cancel_after_the_end_does_not_call_the_hook() -> None:
    called: list[bool] = []
    handles = OperationHandles()
    token = handles.create(lambda: called.append(True))
    handles.settle(token, _FINISHED)
    assert handles.cancel(token) is False
    assert called == []


def test_the_end_releases_what_the_hook_holds() -> None:
    class Work:
        def stop(self) -> None:
            raise AssertionError("an ended operation must not be asked to stop")

    work = Work()
    held = weakref.ref(work)
    handles = OperationHandles()
    token = handles.create(work.stop)
    del work
    gc.collect()
    assert held() is not None

    handles.settle(token, _FINISHED)
    gc.collect()
    assert held() is None
    assert handles.outcome(token) == _FINISHED
    assert handles.event_origin(token).kind == "user"
    assert handles.elapsed_seconds(token) is not None
    assert handles.cancel(token) is False


def test_cancel_hook_may_end_the_operation_itself() -> None:
    handles = OperationHandles()
    token = handles.create(
        lambda: handles.settle(token, OperationOutcome("cancelled")),
    )
    assert handles.cancel(token) is True
    assert handles.outcome(token) == OperationOutcome("cancelled")


def test_cancel_all_asks_every_running_operation_despite_a_failing_hook(caplog) -> None:
    calls: list[str] = []

    def bad_hook() -> None:
        calls.append("bad")
        raise RuntimeError("hook boom")

    handles = OperationHandles()
    ended = handles.create(lambda: calls.append("ended"))
    handles.settle(ended, _FINISHED)
    bad = handles.create(bad_hook)
    good = handles.create(lambda: calls.append("good"))
    connect = handles.create()

    with caplog.at_level("ERROR"):
        assert handles.cancel_all() == [bad, good, connect]

    assert calls == ["bad", "good"]
    assert "operation cancel hook failed" in caplog.text


def test_cancel_all_goes_on_when_a_hook_ends_many_other_operations() -> None:
    """A dropped token must not keep later operations from being asked to stop."""
    handles = OperationHandles()
    others: list[int] = []
    asked: list[str] = []

    def end_others() -> None:
        for token in others:
            handles.settle(token, OperationOutcome("cancelled"))

    first = handles.create(end_others)
    others.extend(handles.create() for _ in range(40))
    last = handles.create(lambda: asked.append("last"))

    assert handles.cancel_all() == [first, *others, last]
    assert asked == ["last"]


def test_live_count_tracks_running_operations() -> None:
    handles = OperationHandles()
    first, second = handles.create(), handles.create()
    assert handles.live_count() == 2
    handles.settle(first, _FINISHED)
    assert handles.live_count() == 1
    handles.settle(second, _FINISHED)
    assert handles.live_count() == 0
