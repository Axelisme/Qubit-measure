"""Asking about, listing and cancelling operations over RPC."""

import json
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from socket import socket
from unittest.mock import MagicMock

import pytest
import zcu_tools.qick_remote as qick_remote
from zcu_tools.device import FakeDevice
from zcu_tools.device.fake import FakeDeviceInfo
from zcu_tools.gui.session.device_models import SetupDeviceRequest
from zcu_tools.gui.session.operation_handles import OperationOutcome
from zcu_tools.gui.session.pbar_host import ProgressBar
from zcu_tools.gui.session.services.connection import ConnectRemoteRequest

from tests.gui._qt_waits import qt_until
from tests.gui.app.measure._live_form import other_hardware_operation
from tests.gui.app.measure._synthetic import SampleParams
from tests.program._profiles import load_soccfg

from ._form_rpc import FormRpc
from ._helpers import Fixture, await_operation, open_client, send
from ._point_application import PaneTab, PointApplication


def read_reply_while_the_owner_is_stuck(client: socket) -> object:
    """Read frames on this, the owner, thread without letting Qt run."""
    client.setblocking(True)
    client.settimeout(30)
    with client.makefile("rb") as frames:
        for frame in frames:
            message = json.loads(frame)
            if message.get("id") == "ask":
                return message["result"]
    raise AssertionError("connection closed before the reply")


def test_question_is_answered_on_every_connection_while_the_owner_is_stuck(
    ready_tab: PaneTab,
) -> None:
    ready_tab.run.release.clear()
    operation_id = ready_tab.start("tab.run_start")
    with open_client(ready_tab.app.remote.port) as other:
        params = {"operation_id": operation_id}
        for client in (ready_tab.app.client, other):
            send(client, {"id": "ask", "method": "operation.await", "params": params})
            assert read_reply_while_the_owner_is_stuck(client) == {"reason": "pending"}

        ready_tab.run.release.set()
        ended = await_operation(other, operation_id)["result"]
        assert ended == {"reason": "completed", "status": "finished"}


def test_ended_operation_keeps_its_answer_until_it_is_forgotten(
    application: PointApplication,
) -> None:
    runner = application.controller.session_services.runner

    def end(outcome: OperationOutcome) -> dict[str, object]:
        with runner.inline(other_hardware_operation("device")) as lease:
            params: dict[str, object] = {"operation_id": lease.token}
            pending = application.result("operation.await", params)
            assert pending == {"reason": "pending"}
            lease.settle(outcome)
        return params

    failure = {"reason": "failed", "message": "hardware boom"}
    for outcome, reply in (
        (OperationOutcome("finished"), {"status": "finished"}),
        (OperationOutcome("cancelled"), {"status": "cancelled"}),
        (
            OperationOutcome("failed", "hardware boom"),
            {"status": "failed", "error": failure},
        ),
    ):
        ended = end(outcome)
        for _ in range(2):
            answer = application.result("operation.await", ended)
            assert answer == {"reason": "completed", **reply}
        if outcome.status == "failed":
            late = application.refusal("operation.cancel", ended)
            assert late["reason"] == "operation_failed"
        else:
            late = application.result("operation.cancel", ended)
            assert late == {"status": outcome.status}

    for _ in range(40):
        end(OperationOutcome("finished"))
    for forgotten in (ended, {"operation_id": 777_777}):
        for method in ("operation.await", "operation.cancel"):
            error = application.refusal(method, forgotten)
            assert (error["code"], error["reason"]) == ("invalid_params", "unknown_op")


def test_each_kind_of_work_is_listed_and_says_whether_it_can_be_cancelled(
    form_rpc: tuple[Fixture, str, FormRpc],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # form_rpc answers without running Qt, so no work ends before it is listed.
    fixture, tab, rpc = form_rpc
    control = fixture.ctrl.run_analyze_control
    session = fixture.ctrl.session_services
    session.device.register_device("bias", FakeDevice(fast_mode=True))
    setup = SetupDeviceRequest("bias", FakeDeviceInfo(address="none", value=0.1))
    script = tmp_path / "offline.py"
    script.write_text("def startup(ctx):\n    pass\n")
    board = (MagicMock(), load_soccfg())
    monkeypatch.setattr(qick_remote, "make_soc_proxy", lambda *_: board)
    monkeypatch.setattr(qick_remote, "release_soc_proxy", lambda _: None)
    remote = ConnectRemoteRequest("offline", 1234)
    work: list[tuple[Callable[[], int], str, str | None, str, str, bool]] = [
        (lambda: control.start_run(tab), "run", tab, "user", "fake", True),
        (
            lambda: control.analyze(tab, SampleParams()),
            "analyze",
            tab,
            "user",
            "tab",
            False,
        ),
        (
            lambda: fixture.ctrl.device_control.start_setup_device(setup),
            "device",
            None,
            "user",
            "bias",
            True,
        ),
        (
            lambda: fixture.ctrl.start_startup(script),
            "startup",
            None,
            "system",
            "offline.py",
            False,
        ),
        (
            lambda: session.soc_connection.start_connect(remote),
            "soc",
            None,
            "user",
            "SoC",
            False,
        ),
    ]
    for start, kind, owner_tab, by, subject, cancellable in work:
        operation_id = start()
        [listed] = rpc.call("operation.active", {})["result"]["operations"]
        assert subject in listed.pop("doing"), kind
        assert listed.pop("elapsed_s") >= 0
        assert listed == {"op": operation_id, "tab": owner_tab, "kind": kind, "by": by}

        receipt = rpc.call("operation.cancel", {"operation_id": operation_id})
        if cancellable:
            assert receipt["result"] == {"status": "cancelling"}
        else:
            assert receipt["error"]["reason"] == "not_cancellable"
        qt_until(lambda: fixture.ctrl.active_operation_count() == 0, label=kind)
        assert rpc.call("operation.active", {})["result"] == {"operations": []}


def test_all_work_in_progress_is_listed_together(application: PointApplication) -> None:
    runner = application.controller.session_services.runner
    with (
        runner.inline(other_hardware_operation("device")) as device,
        runner.inline(other_hardware_operation("soc")) as soc,
    ):
        listed = application.result("operation.active", {})["operations"]
        assert isinstance(listed, list)
        assert {(row["op"], row["kind"]) for row in listed} == {
            (device.token, "device"),
            (soc.token, "soc"),
        }


def test_progress_reports_every_bar_and_the_age_of_the_operation(
    application: PointApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = application.controller.session_services.runner
    spec = replace(other_hardware_operation("device"), wants_progress=True)
    clock = time.monotonic
    with runner.inline(spec) as lease:
        params = {"operation_id": lease.token}
        idle = application.result("operation.progress", params)
        assert (idle["active"], idle["bars"]) == (False, [])

        monkeypatch.setattr(time, "monotonic", lambda: clock() + 100)
        make_bar = lease.progress_factory
        assert make_bar is not None
        rounds = make_bar(desc="Rounds", total=100)
        assert isinstance(rounds, ProgressBar)
        rounds.update(23)
        make_bar(desc="Search")

        progress = application.result("operation.progress", params)
        # The bars are new; the operation is what has run for 100 seconds.
        assert isinstance(progress["elapsed_s"], float) and progress["elapsed_s"] >= 100
        assert progress["active"] is True and isinstance(progress["bars"], list)
        known, unknown = progress["bars"]
        assert (known["n"], known["total"], known["percent"]) == (23, 100, 23.0)
        assert "Rounds" in known["format"] and known["eta_s"] >= 0
        assert (unknown["total"], unknown["percent"]) == (None, None)
        assert known["token"] != unknown["token"]
    assert application.result("operation.progress", {"operation_id": 777_777}) == {
        "active": False,
        "bars": [],
        "elapsed_s": None,
    }


def test_part_of_a_run_is_cancelled_only_when_named_without_doubt(
    ready_tab: PaneTab,
) -> None:
    app, run = ready_tab.app, ready_tab.run
    run.release.clear()
    operation = {"operation_id": ready_tab.start("tab.run_start")}
    qt_until(run.entered.is_set, label="the Run's two scopes")
    paths = ["run/schedule#1", "run/schedule#2"]

    assert app.result("operation.status_scope", operation) == {"live_paths": paths}
    for scope, accepted, candidates in (
        ("schedule", False, paths),
        (paths[1], True, []),
    ):
        receipt = app.result("operation.cancel_scope", {**operation, "scope": scope})
        assert receipt["accepted"] is accepted
        assert receipt["candidates"] == candidates
        assert accepted or receipt["reason"] == "ambiguous"
    malformed = app.refusal("operation.cancel_scope", {**operation, "scope": ""})
    assert malformed["code"] == "invalid_params"

    run.release.set()
    await_operation(app.client, operation["operation_id"])
    assert app.result("operation.status_scope", operation) == {"live_paths": []}
