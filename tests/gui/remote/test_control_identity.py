"""Control authority through public RPC with a synthetic application's handlers."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Event
from types import SimpleNamespace

import pytest
from qtpy.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox
from zcu_tools.gui.control_identity import ControlIdentity
from zcu_tools.gui.event_bus import BaseEventBus, EventOrigin
from zcu_tools.gui.remote.control_service import RemoteAppSpec, RemoteControlServiceBase
from zcu_tools.gui.remote.method_spec import MethodSpec, build_method_registry
from zcu_tools.gui.remote.rpc_endpoint import ClientLink, ControlOptions
from zcu_tools.gui.remote.wire import Request
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler
from zcu_tools.gui.session.operation_handles import OperationHandles, OperationOutcome
from zcu_tools.gui.session.ports import OwnerScheduler

from tests.gui._remote_fakes import ImmediateOwnerScheduler, RouteReply


class _ModalControlService(RemoteControlServiceBase):
    def _local_modal_open(self) -> bool:
        return QApplication.activeModalWidget() is not None


@dataclass
class _Route:
    service: RemoteControlServiceBase
    identity: ControlIdentity
    links: list[ClientLink] = field(default_factory=list)

    def client(self) -> ClientLink:
        """Open an uninitialized client link without a socket."""
        link = ClientLink("control-test", token_required=False)
        self.service.on_client_open(link)
        self.links.append(link)
        return link

    def request(self, link: ClientLink, method: str, **params: object) -> RouteReply:
        """Route one request per opened link at a time and return the decoded reply."""
        self.service.route(link, Request("control-test", method, params))
        reply: RouteReply = json.loads(link.outbound.get_nowait())
        assert reply["id"] == "control-test"
        return reply

    def disconnect(self, link: ClientLink) -> None:
        """Disconnect an open link on the owner thread; reject unknown links."""
        self.links.remove(link)
        self.service.on_client_close(link, on_owner_thread=True)

    def close(self) -> None:
        """Disconnect the remaining client links on the owner thread."""
        for link in self.links.copy():
            self.disconnect(link)


def _control_route(scheduler: OwnerScheduler) -> _Route:
    identity = ControlIdentity()
    value = "initial"

    def read(_adapter: object, _params: Mapping[str, object]) -> dict[str, object]:
        return {"value": value}

    def write(_adapter: object, _params: Mapping[str, object]) -> dict[str, object]:
        nonlocal value
        value = "updated"
        return {"value": value}

    service = _ModalControlService(
        SimpleNamespace(bus=BaseEventBus()),
        ControlOptions(port=0),
        owner_scheduler=scheduler,
        control_identity=identity,
        app=RemoteAppSpec(
            wire_version=1,
            gui_version=1,
            server_name="ControlIdentityTest",
            method_registry=build_method_registry(
                {"test.read": read, "test.write": write},
                {
                    "test.read": MethodSpec(30, "Read value", readonly=True),
                    "test.write": MethodSpec(30, "Update value"),
                },
            ),
        ),
    )
    return _Route(service, identity)


def result(reply: RouteReply) -> dict[str, object]:
    assert reply["ok"] is True, reply
    return reply["result"]


def reason(reply: RouteReply, expected: str) -> None:
    assert reply["ok"] is False, reply
    assert reply["error"].get("reason") == expected


@pytest.fixture
def control_rpc() -> Iterator[_Route]:
    route = _control_route(ImmediateOwnerScheduler())
    try:
        yield route
    finally:
        route.close()


def test_uninitialized_socket_reads_but_cannot_write_or_manage_control(control_rpc):
    h = control_rpc
    assert result(h.request(h.client(), "control.status")) == {
        "holder": "gui",
        "locked": False,
        "online": True,
        "me": False,
    }
    link = h.client()
    original = result(h.request(link, "test.read"))
    reply = h.request(link, "test.write")
    reason(reply, "not_holder")
    assert not reply["ok"]
    assert reply["error"]["data"] == {"holder": "gui", "locked": False, "online": True}
    assert result(h.request(link, "test.read")) == original
    for method in ("control.acquire", "control.release"):
        reason(h.request(link, method), "readonly_connection")


@pytest.mark.parametrize("dialog_type", [QDialog, QFileDialog, QMessageBox])
@pytest.mark.parametrize("command", ["connect", "acquire"])
def test_local_modal_refuses_owner_until_closed(
    control_rpc, qapp, dialog_type, command
):
    h = control_rpc
    link = h.client()
    original = result(h.request(link, "test.read"))
    if command == "acquire":
        result(h.request(link, "control.connect", label="writer"))
        result(h.request(link, "control.release"))
    dialog = dialog_type()
    if isinstance(dialog, QFileDialog):
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog)
    dialog.setModal(True)
    dialog.show()
    try:
        assert QApplication.activeModalWidget() is dialog
        params = {"label": "writer"} if command == "connect" else {}
        reply = h.request(link, f"control.{command}", **params)
        reason(reply, "local_busy")
        assert reply["error"]["message"] == "Local 使用中"
        assert result(h.request(link, "control.status"))["holder"] == "gui"
        reason(
            h.request(link, "test.write"),
            "not_holder",
        )
        assert result(h.request(link, "test.read")) == original
        reader = h.client()
        assert (
            result(h.request(reader, "control.connect", mode="readonly"))["holder"]
            == "gui"
        )
        reason(h.request(reader, "control.acquire"), "readonly_connection")
    finally:
        dialog.reject()
    assert QApplication.activeModalWidget() is None
    if command == "connect":
        result(h.request(link, "control.connect", label="writer"))
    else:
        result(h.request(link, "control.acquire"))
    result(h.request(link, "test.write"))
    assert result(h.request(link, "test.read")) == {"value": "updated"}


def test_remote_modal_allows_same_holder_reconnect_and_queries(control_rpc, qapp):
    h = control_rpc
    link = h.client()
    result(h.request(link, "control.connect", label="same"))
    dialog = QDialog()
    dialog.setModal(True)
    dialog.show()
    try:
        assert result(h.request(link, "control.connect", label="same"))["me"] is True
        reconnect = h.client()
        assert (
            result(h.request(reconnect, "control.connect", label="same"))["me"] is True
        )
        assert result(h.request(reconnect, "control.acquire"))["me"] is True
        assert result(h.request(h.client(), "control.status"))["holder"] == "rpc:same"
    finally:
        dialog.reject()


def test_holder_writes_without_reading_business_state(control_rpc):
    h = control_rpc
    link = h.client()
    assert result(h.request(link, "control.connect", label="writer"))["me"] is True
    result(h.request(link, "test.write"))
    assert result(h.request(link, "test.read")) == {"value": "updated"}


def test_connect_defaults_fixed_identity_and_idempotency(control_rpc):
    h = control_rpc
    assert result(h.request(h.client(), "control.status")) == {
        "holder": "gui",
        "locked": False,
        "online": True,
        "me": False,
    }
    link = h.client()
    remote = {"holder": "rpc:agent", "locked": False, "online": True, "me": True}
    assert result(h.request(link, "control.connect")) == remote
    assert (
        result(h.request(link, "control.connect", label="agent", mode="owner"))
        == remote
    )
    for params in ({"label": "other"}, {"mode": "readonly"}):
        reply = h.request(link, "control.connect", **params)
        assert not reply["ok"]
        assert reply["error"]["code"] == "invalid_params"
        assert result(h.request(link, "control.status")) == remote
    result(h.request(link, "control.release"))
    # An idempotent initialization must not reacquire after release.
    assert result(h.request(link, "control.connect"))["holder"] == "gui"


def test_online_holder_same_label_and_offline_takeover(control_rpc):
    h = control_rpc
    assert result(h.request(h.client(), "control.status")) == {
        "holder": "gui",
        "locked": False,
        "online": True,
        "me": False,
    }
    a, same, b = h.client(), h.client(), h.client()
    result(h.request(a, "control.connect", label="A"))
    assert result(h.request(same, "control.connect", label="A"))["me"] is True
    assert result(h.request(b, "control.connect", label="B"))["me"] is False
    reason(h.request(b, "control.acquire"), "control_held")
    reason(h.request(b, "control.release"), "not_holder")
    h.disconnect(a)
    assert result(h.request(b, "control.status"))["online"] is True
    h.disconnect(same)
    assert result(h.request(b, "control.status")) == {
        "holder": "rpc:A",
        "locked": False,
        "online": False,
        "me": False,
    }
    assert result(h.request(b, "control.acquire"))["holder"] == "rpc:B"
    h.disconnect(b)
    reconnect = h.client()
    assert result(h.request(reconnect, "control.connect", label="B"))["me"] is True
    assert result(h.request(reconnect, "control.release")) == {
        "holder": "gui",
        "locked": False,
        "online": True,
        "me": False,
    }


def test_gui_lock_reclaim_unlock_and_watch_share_rpc_projection(control_rpc):
    h = control_rpc
    assert result(h.request(h.client(), "control.status")) == {
        "holder": "gui",
        "locked": False,
        "online": True,
        "me": False,
    }
    a, b = h.client(), h.client()
    owner = h.identity
    observed = []
    dispose = owner.watch(observed.append)
    owner.toggle_local()
    assert result(h.request(a, "control.connect", label="A"))["locked"] is True
    reason(h.request(a, "control.acquire"), "control_locked")
    owner.toggle_local()
    result(h.request(a, "control.acquire"))
    owner.reclaim_local()
    reason(h.request(a, "control.acquire"), "control_locked")
    assert result(h.request(b, "control.status"))["holder"] == "gui"
    assert observed[-1] == owner.status()
    dispose()
    count = len(observed)
    owner.toggle_local()
    assert len(observed) == count
    assert result(h.request(b, "control.status"))["locked"] is False


def test_readonly_same_label_never_writes_or_acquires(control_rpc):
    h = control_rpc
    assert result(h.request(h.client(), "control.status")) == {
        "holder": "gui",
        "locked": False,
        "online": True,
        "me": False,
    }
    a, reader = h.client(), h.client()
    result(h.request(a, "control.connect", label="same"))
    assert (
        result(h.request(reader, "control.connect", label="same", mode="readonly"))[
            "me"
        ]
        is False
    )
    original = result(h.request(reader, "test.read"))
    reason(
        h.request(reader, "test.write"),
        "not_holder",
    )
    assert result(h.request(reader, "test.read")) == original
    for method in ("control.acquire", "control.release"):
        reason(h.request(reader, method), "readonly_connection")


class _QueuedOwner(ManualOwnerScheduler):
    def __init__(self) -> None:
        super().__init__()
        self.posted = Event()

    def post(self, callback: Callable[[], None]) -> None:
        """Run owner posts inline; signal when a worker has queued a callback."""
        if self.is_owner_thread():
            callback()
        else:
            super().post(callback)
            self.posted.set()


def test_queued_write_checks_current_holder_at_execution():
    owner = _QueuedOwner()
    h = _control_route(owner)
    try:
        link = h.client()
        result(h.request(link, "control.connect"))
        original = result(h.request(link, "test.read"))
        with ThreadPoolExecutor(max_workers=1) as io:
            pending = io.submit(h.request, link, "test.write")
            try:
                # Dispatch must queue the write; this timeout only guards a broken handoff.
                assert owner.posted.wait(timeout=30)
                h.identity.reclaim_local()
            finally:
                owner.pump_all()
            reason(pending.result(), "not_holder")
        assert result(h.request(link, "test.read")) == original
    finally:
        h.close()


def test_accepted_operation_survives_transfer_and_disconnect_new_holder_cancels():
    handles = OperationHandles()
    token = 0

    def start(_adapter: object, _params: Mapping[str, object]) -> dict[str, object]:
        nonlocal token
        token = handles.create(
            cancel_hook=lambda: handles.settle(token, OperationOutcome("cancelled")),
            origin=EventOrigin(kind="user"),
            kind="test",
            note="test operation",
        )
        return {"token": token}

    def cancel(_adapter: object, _params: Mapping[str, object]) -> dict[str, object]:
        handles.cancel(token)
        return {}

    def wait(_adapter: object, _params: Mapping[str, object]) -> dict[str, object]:
        outcome = handles.await_known_outcome(token, 0)
        return {
            "reason": outcome.reason,
            "status": outcome.outcome.status if outcome.outcome else None,
        }

    service = RemoteControlServiceBase(
        SimpleNamespace(bus=BaseEventBus()),
        ControlOptions(port=0),
        app=RemoteAppSpec(
            wire_version=1,
            gui_version=1,
            server_name="ControlOperationTest",
            method_registry=build_method_registry(
                {
                    "operation.start": start,
                    "operation.cancel": cancel,
                    "operation.await": wait,
                },
                {
                    "operation.start": MethodSpec(1, "Start accepted operation"),
                    "operation.cancel": MethodSpec(1, "Cancel accepted operation"),
                    "operation.await": MethodSpec(
                        1, "Wait", readonly=True, off_main_thread=True
                    ),
                },
            ),
        ),
        owner_scheduler=ImmediateOwnerScheduler(),
        control_identity=ControlIdentity(),
    )
    a, b, reader = [ClientLink("operation", token_required=False) for _ in range(3)]
    for link in (a, b, reader):
        service.on_client_open(link)

    def rpc(link, method, **params):
        service.route(link, Request("op", method, params))
        return json.loads(link.outbound.get_nowait())

    assert rpc(a, "control.connect", label="A")["ok"]
    assert rpc(a, "operation.start")["ok"]
    assert rpc(a, "control.release")["ok"]
    assert rpc(reader, "operation.await")["result"]["reason"] == "timeout"
    service.on_client_close(a, on_owner_thread=True)
    assert rpc(reader, "operation.await")["result"]["reason"] == "timeout"
    assert rpc(b, "control.connect", label="B")["ok"]
    assert rpc(b, "operation.cancel")["ok"]
    assert rpc(reader, "operation.await")["result"] == {
        "reason": "completed",
        "status": "cancelled",
    }
    for link in (b, reader):
        service.on_client_close(link, on_owner_thread=True)
