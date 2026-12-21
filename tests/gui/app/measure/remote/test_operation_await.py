"""operation.await dispatch handler.

The handler answers at once from the IO worker, so it never waits there. It reads
operation_control.operation_result(operation_id) and shapes the AwaitResult into
a wire result (ADR-0066):
  - completed/cancelled → structured {reason:'completed', status:'cancelled',
    feedback?} (NOT a raise; feedback present only when a Stop reason was latched).
  - completed/failed → structured failed/error, not a failed tool call.
  - still running → {reason:'pending'}.
  - completed/finished → {reason:'completed', status:'finished'}.
"""

from __future__ import annotations

import json
import socket
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from zcu_tools.experiment.context import RunContext
from zcu_tools.gui.app.measure.adapter import Adapter
from zcu_tools.gui.app.measure.remote.dispatch import METHOD_REGISTRY
from zcu_tools.gui.app.measure.services.operation_control import OperationControlFacet
from zcu_tools.gui.event_bus import EventOrigin
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError
from zcu_tools.gui.session.operation_handles import (
    AwaitResult,
    OperationHandles,
    OperationOutcome,
)
from zcu_tools.gui.session.services.progress import ProgressService

from tests.gui._progress_fakes import DirectProgressTransport
from tests.gui._qt_waits import qt_until
from tests.gui.app.measure._synthetic import SampleAdapter, SampleCfg

from ._helpers import Fixture, await_operation, call, open_client, send


def _HANDLER(ctrl, params):
    # Generic operation handlers must not require the giant ctrl surface.
    adapter = SimpleNamespace(operation_control=ctrl)
    return METHOD_REGISTRY["operation.await"].handler(adapter, params)


def _ctrl(result: AwaitResult | None) -> MagicMock:
    ctrl = MagicMock()
    ctrl.operation_result.return_value = result
    return ctrl


def test_pending_question_occupies_neither_the_connection_nor_the_owner(
    tmp_path, qapp
) -> None:
    entered = threading.Event()
    release = threading.Event()

    def run(inp: SampleCfg, *, context: RunContext):
        entered.set()
        # The finally cleanup also releases this admitted adapter call.
        assert release.wait(30), "Run collaborator was not released"
        return SampleAdapter.run(inp, context=context)

    fixture = Fixture(project_root=str(tmp_path / "project"))
    fixture.registry.register(
        "held",
        Adapter(
            spec=SampleAdapter.spec,
            make_form=SampleAdapter.make_form,
            run=run,
            guide=None,
        ),
    )
    fixture.start()
    try:
        with (
            open_client(fixture.service.port) as client,
            open_client(fixture.service.port) as other,
        ):
            tab_id = call(client, "tab.new", {"adapter_name": "held"})["result"][
                "tab_id"
            ]
            token = call(client, "tab.run_start", {"tab_id": tab_id})["result"][
                "operation_id"
            ]
            qt_until(entered.is_set, label="admitted adapter Run")

            # Plain socket reads leave the owner thread stuck here, so only the
            # IO worker can answer, on both connections.
            for sock in (client, other):
                send(
                    sock,
                    {
                        "id": "ask",
                        "method": "operation.await",
                        "params": {"operation_id": token},
                    },
                )
            for sock in (client, other):
                assert _read_reply(sock, "ask") == {"reason": "pending"}

            release.set()
            assert await_operation(other, token)["result"] == {
                "reason": "completed",
                "status": "finished",
            }
    finally:
        release.set()
        # These public lifecycles join the endpoint and Run worker/owner deliveries.
        fixture.stop()


def _read_reply(sock: socket.socket, rid: str) -> object:
    """Read frames without running the Qt loop until the reply to rid arrives."""
    sock.setblocking(True)
    sock.settimeout(30)
    pending = b""
    while True:
        chunk = sock.recv(65536)
        assert chunk, "connection closed before the reply"
        *lines, pending = (pending + chunk).split(b"\n")
        for message in map(json.loads, lines):
            if message.get("id") == rid:
                return message["result"]


# ---------------------------------------------------------------------------
# completed path
# ---------------------------------------------------------------------------


def test_unknown_and_evicted_handle_do_not_become_finished():
    handles = OperationHandles()
    control = OperationControlFacet(
        handles=handles,
        progress=ProgressService(DirectProgressTransport()),
    )
    for op in (777,):
        with pytest.raises(RemoteError) as exc_info:
            _HANDLER(control, {"operation_id": op})
        assert exc_info.value.code == ErrorCode.INVALID_PARAMS
        assert exc_info.value.reason == "unknown_op"

    first = handles.create(
        origin=EventOrigin(kind="user"), kind="test", note="test operation"
    )
    handles.settle(first, OperationOutcome("failed", "original failure"))
    for _ in range(40):
        op = handles.create(
            origin=EventOrigin(kind="user"), kind="test", note="test operation"
        )
        handles.settle(op, OperationOutcome("finished"))
    with pytest.raises(RemoteError) as exc_info:
        _HANDLER(control, {"operation_id": first})
    assert exc_info.value.reason == "unknown_op"


def test_finished_returns_reason_and_status():
    ctrl = _ctrl(AwaitResult(reason="completed", outcome=OperationOutcome("finished")))
    out = _HANDLER(ctrl, {"operation_id": 7})
    assert out == {"reason": "completed", "status": "finished"}
    ctrl.operation_result.assert_called_once_with(7)


def test_failed_returns_status_and_original_error():
    ctrl = _ctrl(
        AwaitResult(
            reason="completed",
            outcome=OperationOutcome("failed", "hardware boom"),
        )
    )
    assert _HANDLER(ctrl, {"operation_id": 7}) == {
        "reason": "completed",
        "status": "failed",
        "error": {"reason": "failed", "message": "hardware boom"},
    }


# ---------------------------------------------------------------------------
# cancelled path (ADR-0066) — structured result, NOT a raise
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reason", [None, "", "stop reason from user"])
@pytest.mark.parametrize("settle_in_hook", [False, True])
def test_cancelled_stop_reason_reaches_wire(
    reason: str | None, settle_in_hook: bool
) -> None:
    handles = OperationHandles()

    def cancel_hook() -> None:
        if settle_in_hook:
            handles.settle(token, OperationOutcome("cancelled"))

    token = handles.create(
        cancel_hook, origin=EventOrigin(kind="user"), kind="test", note="test operation"
    )
    control = OperationControlFacet(
        handles=handles,
        progress=ProgressService(DirectProgressTransport()),
    )
    handles.stop(token, reason)
    params = {"operation_id": token}
    if not settle_in_hook:
        assert _HANDLER(control, params) == {"reason": "pending"}
        handles.settle(token, OperationOutcome("cancelled"))

    expected = {"reason": "completed", "status": "cancelled"}
    if reason:
        expected["feedback"] = reason
    assert _HANDLER(control, params) == expected
    assert _HANDLER(control, params) == expected


def test_cancelled_without_feedback_no_raise():
    # Plain cancel (no Stop reason): status='cancelled', no feedback key.
    ctrl = _ctrl(
        AwaitResult(
            reason="completed",
            outcome=OperationOutcome("cancelled"),
            feedback=None,
        )
    )
    out = _HANDLER(ctrl, {"operation_id": 7})
    assert out["reason"] == "completed"
    assert out["status"] == "cancelled"
    assert "feedback" not in out


def test_cancelled_does_not_raise():
    # Regression guard: a cancelled outcome must never raise (pre-fix behavior).
    ctrl = _ctrl(
        AwaitResult(
            reason="completed",
            outcome=OperationOutcome("cancelled"),
            feedback=None,
        )
    )
    out = _HANDLER(ctrl, {"operation_id": 7})  # must not raise
    assert out["status"] == "cancelled"


# ---------------------------------------------------------------------------
# non-regression: finished / failed still work as before
# ---------------------------------------------------------------------------


def test_finished_not_affected_by_cancelled_change():
    ctrl = _ctrl(AwaitResult(reason="completed", outcome=OperationOutcome("finished")))
    out = _HANDLER(ctrl, {"operation_id": 42})
    assert out["status"] == "finished"
    assert "feedback" not in out


def test_failed_after_another_completed_read_stays_structured():
    ctrl = _ctrl(
        AwaitResult(reason="completed", outcome=OperationOutcome("failed", "boom"))
    )
    assert _HANDLER(ctrl, {"operation_id": 42})["status"] == "failed"
