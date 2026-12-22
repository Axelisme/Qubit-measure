"""operation.await dispatch handler.

The handler answers at once from the IO worker, so it never waits there. It reads
operation_control.operation_outcome(operation_id) and shapes it into a wire reply
(ADR-0066):
  - still running → {reason:'pending'}.
  - finished or cancelled → {reason:'completed', status}.
  - failed → the same plus a structured error, not a failed tool call.
"""

from __future__ import annotations

import json
import socket
import threading
from types import SimpleNamespace

import pytest
from zcu_tools.experiment.context import RunContext
from zcu_tools.gui.app.measure.adapter import Adapter
from zcu_tools.gui.app.measure.remote.dispatch import METHOD_REGISTRY
from zcu_tools.gui.app.measure.services.operation_control import OperationControlFacet
from zcu_tools.gui.event_bus import EventOrigin
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError
from zcu_tools.gui.session.operation_handles import (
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


def _control(handles: OperationHandles) -> OperationControlFacet:
    return OperationControlFacet(
        handles=handles, progress=ProgressService(DirectProgressTransport())
    )


def _create(handles: OperationHandles) -> int:
    return handles.create(
        origin=EventOrigin(kind="user"), kind="test", note="test operation"
    )


def test_unknown_and_evicted_handle_do_not_become_finished():
    handles = OperationHandles()
    control = _control(handles)
    first = _create(handles)
    handles.settle(first, OperationOutcome("failed", "original failure"))
    for _ in range(40):
        handles.settle(_create(handles), OperationOutcome("finished"))

    for op in (777, first):
        with pytest.raises(RemoteError) as exc_info:
            _HANDLER(control, {"operation_id": op})
        assert exc_info.value.code == ErrorCode.INVALID_PARAMS
        assert exc_info.value.reason == "unknown_op"


@pytest.mark.parametrize(
    ("outcome", "reply"),
    [
        (OperationOutcome("finished"), {"status": "finished"}),
        (OperationOutcome("cancelled"), {"status": "cancelled"}),
        (
            OperationOutcome("failed", "hardware boom"),
            {
                "status": "failed",
                "error": {"reason": "failed", "message": "hardware boom"},
            },
        ),
    ],
    ids=["finished", "cancelled", "failed"],
)
def test_every_read_after_the_end_gets_the_same_reply(outcome, reply) -> None:
    """A failed or cancelled operation is data for the client, not a failed call."""
    handles = OperationHandles()
    control = _control(handles)
    token = _create(handles)
    assert _HANDLER(control, {"operation_id": token}) == {"reason": "pending"}

    handles.settle(token, outcome)
    for _ in range(2):
        assert _HANDLER(control, {"operation_id": token}) == {
            "reason": "completed",
            **reply,
        }
