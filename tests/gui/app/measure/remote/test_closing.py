"""Closing a tab or the whole application, and the diagnostics it pushes."""

import os
import queue
from contextlib import suppress
from socket import socket
from threading import Event

import pytest

from tests.gui._qt_waits import qt_until

from ._helpers import await_operation, recv_push, recv_response, send
from ._point_application import PaneTab, PointApplication

DISCARD: dict[str, object] = {"discard_unsaved": True}


def unsaved(*tabs: str) -> dict[str, object]:
    return {"unsaved": [{"tab": tab, "artifacts": ["data"]} for tab in tabs]}


def test_unsaved_data_keeps_the_tab_open_unless_it_is_given_up(
    ready_tab: PaneTab,
) -> None:
    ready_tab.finish("tab.run_start")
    error = ready_tab.refusal("tab.close")
    assert (error["code"], error["reason"]) == ("precondition_failed", "unsaved")
    assert error["data"] == unsaved(ready_tab.id)
    tabs = ready_tab.app.controller.tab_control
    assert tabs.has_tab(ready_tab.id)

    ready_tab.result("tab.close", **DISCARD)
    assert not tabs.has_tab(ready_tab.id)


def test_saved_data_is_enough_to_close_without_saving_the_analysis(
    ready_tab: PaneTab,
) -> None:
    ready_tab.finish("tab.run_start")
    ready_tab.finish("tab.analyze")
    run = ready_tab.snapshot()["raw_data"]
    assert run["run_id"] and run["saved"] is False
    ready_tab.result("tab.save_artifacts", artifacts=["data"])
    assert ready_tab.snapshot()["raw_data"] == {**run, "saved": True}
    artifacts = ready_tab.snapshot()["artifacts"]
    status = {name: artifact["status"] for name, artifact in artifacts.items()}
    assert status == {"data": "Saved", "analysis": "Not saved"}

    ready_tab.result("tab.close")
    assert not ready_tab.app.controller.tab_control.has_tab(ready_tab.id)


def test_shutdown_names_running_work_first_and_then_every_unsaved_tab(
    ready_tab: PaneTab,
) -> None:
    app, running = ready_tab.app, ready_tab
    finished = PaneTab(app, app.open_tab("panes"), ready_tab.run)
    unused = app.open_tab("panes")
    finished.finish("tab.run_start")
    ready_tab.run.release.clear()
    operation_id = running.start("tab.run_start")

    busy = {"operations": [{"tab": running.id, "kind": "run"}]}
    for params in ({}, DISCARD):
        for error in (
            app.refusal("app.shutdown", params),
            running.refusal("tab.close", **params),
        ):
            assert (error["code"], error["reason"]) == ("precondition_failed", "busy")
            assert error["data"] == busy
    app.result("tab.close", {"tab_id": unused})
    ready_tab.run.release.set()
    await_operation(app.client, operation_id)

    error = app.refusal("app.shutdown", {})
    assert error["reason"] == "unsaved"
    assert error["data"] == unsaved(running.id, finished.id)
    app.view.request_shutdown.assert_not_called()

    accepted = app.result("app.shutdown", DISCARD)
    assert accepted == {"shutting_down": True, "pid": os.getpid()}
    qt_until(lambda: app.view.request_shutdown.called, label="the window's close")
    app.view.request_shutdown.assert_called_once_with()


@pytest.mark.parametrize("ending", ["sent", "send fails", "client leaves", "no room"])
def test_window_closes_only_after_the_receipt_was_sent_or_lost(
    application: PointApplication, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    client, owner = application.client, application.controller.owner_scheduler
    reached, release = Event(), Event()
    closed: list[tuple[bool, bool]] = []
    application.view.request_shutdown.side_effect = lambda: closed.append(
        (owner.is_owner_thread(), reached.is_set())
    )
    real_send, real_put = socket.send, queue.Queue.put_nowait

    def send_receipt(sock: socket, data: bytes, flags: int = 0) -> int:
        if b'"shutting_down"' in bytes(data):
            reached.set()
            assert release.wait(30), "the test did not release the receipt"
            if ending == "send fails":
                raise OSError("connection lost")
        return real_send(sock, data, flags)

    def put_receipt(outbound: queue.Queue[bytes], line: bytes) -> None:
        if ending == "no room" and b'"shutting_down"' in line:
            reached.set()
            raise queue.Full
        real_put(outbound, line)

    monkeypatch.setattr(socket, "send", send_receipt)
    monkeypatch.setattr(queue.Queue, "put_nowait", put_receipt)
    try:
        send(client, {"id": "bye", "method": "app.shutdown", "params": {}})
        qt_until(reached.is_set, label="the receipt")
        if ending in ("sent", "send fails"):
            assert closed == [], "the window closed while its receipt was still queued"
        if ending == "client leaves":
            client.close()
            qt_until(lambda: closed, label="close after the client left")
        release.set()
        if ending == "sent":
            assert recv_response(client, "bye")["result"]["shutting_down"] is True
        qt_until(lambda: closed, label="the window's close")
        assert closed == [(True, True)]
    finally:
        release.set()


def test_stopping_the_service_disconnects_its_clients(
    application: PointApplication,
) -> None:
    application.remote.stop()
    application.client.setblocking(True)
    application.client.settimeout(30)
    # A reset is the other way the peer learns that the socket is gone.
    with suppress(ConnectionError):
        assert application.client.recv(4096) == b""


@pytest.mark.parametrize(
    ("driver", "payload"),
    [
        (
            "FakeDevice",
            {"severity": "info", "title": "", "message": "Device connected: probe"},
        ),
        (
            "NoSuchDevice",
            {"severity": "error", "title": "Device operation failed: probe"},
        ),
    ],
)
def test_diagnostics_reach_a_client_that_subscribed_to_nothing(
    application: PointApplication, driver: str, payload: dict[str, str]
) -> None:
    application.result("state.readiness", {})
    application.controller.session_services.device.remember_device(
        "probe", driver, "offline"
    )
    application.controller.device_control.start_reconnect_device("probe")
    pushed = recv_push(application.client, "diagnostic")["payload"]
    assert payload.items() <= pushed.items()
    assert pushed["message"]
