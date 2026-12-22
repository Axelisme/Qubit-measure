"""OperationControlFacet public contract tests."""

from __future__ import annotations

import pytest
from zcu_tools.gui.app.measure.services.operation_control import OperationControlFacet
from zcu_tools.gui.event_bus import EventOrigin
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.session.operation_handles import (
    OperationHandles,
    OperationOutcome,
)
from zcu_tools.gui.session.pbar_host import ProgressBarModel
from zcu_tools.gui.session.services.progress import ProgressService

from tests.gui._control_fakes import CallLog, call


class RecordingHandles(OperationHandles):
    def __init__(self, log: CallLog) -> None:
        self._log = log
        self.result = OperationOutcome("cancelled")

    def outcome(self, token: int) -> OperationOutcome | None:
        self._log.add("handles", "outcome", token)
        return self.result

    def elapsed_seconds(self, token: int) -> float:
        self._log.add("handles", "elapsed_seconds", token)
        return 0.5

    def cancel(self, token: int) -> bool:
        raise AssertionError(f"unexpected cancel: {token}")


class RecordingProgress(ProgressService):
    def __init__(self, log: CallLog) -> None:
        self._log = log
        self.bars = ((1, ProgressBarModel(label="bar", total=10, start_time=0.0)),)

    def bars_for_operation(
        self, operation_id: int
    ) -> tuple[tuple[int, ProgressBarModel], ...]:
        self._log.add("progress", "bars_for_operation", operation_id)
        return self.bars


def test_operation_control_routes_outcome_and_elapsed_to_handles() -> None:
    log = CallLog()
    handles = RecordingHandles(log)
    facet = OperationControlFacet(
        handles=handles,
        progress=RecordingProgress(log),
    )

    assert facet.operation_outcome(7) is handles.result
    assert facet.elapsed_seconds(7) == 0.5
    assert log.calls == [
        call("handles", "outcome", 7),
        call("handles", "elapsed_seconds", 7),
    ]


def test_cancel_dispatches_a_live_handle_without_a_domain_owner() -> None:
    handles = OperationHandles()
    stopped: list[str] = []
    token = handles.create(
        cancel_hook=lambda: stopped.append("workflow"),
        origin=EventOrigin(kind="agent"),
        kind="workflow",
        note="workflow test",
    )
    handles.create(
        cancel_hook=lambda: stopped.append("device"),
        origin=EventOrigin(kind="user"),
        kind="device",
        note="setup device",
    )
    facet = OperationControlFacet(
        handles=handles,
        progress=RecordingProgress(CallLog()),
    )
    assert facet.cancel_operation(token) == "cancelling"
    assert stopped == ["workflow"]
    handles.settle(token, OperationOutcome("cancelled"))
    assert facet.cancel_operation(token) == "cancelled"
    with pytest.raises(KeyError, match="unknown"):
        facet.cancel_operation(999)


def test_cancel_does_not_report_a_failed_operation_as_finished() -> None:
    handles = OperationHandles()
    token = handles.create(
        origin=EventOrigin(kind="user"), kind="device", note="setup device"
    )
    handles.settle(token, OperationOutcome("failed", error="ramp failed"))
    facet = OperationControlFacet(
        handles=handles,
        progress=RecordingProgress(CallLog()),
    )

    with pytest.raises(FailedPreconditionError, match="ramp failed") as exc_info:
        facet.cancel_operation(token)
    assert exc_info.value.reason_code == "operation_failed"
    assert handles.outcome(token) == OperationOutcome("failed", error="ramp failed")


def test_operation_control_routes_progress_to_progress_service() -> None:
    log = CallLog()
    progress = RecordingProgress(log)
    facet = OperationControlFacet(
        handles=RecordingHandles(log),
        progress=progress,
    )

    assert facet.get_operation_progress(9) is progress.bars

    assert log.calls == [call("progress", "bars_for_operation", 9)]
