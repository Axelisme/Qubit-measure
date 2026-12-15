"""Owner-thread noninteractive close policy through the real GUI socket."""

import os
from collections.abc import Generator
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from qtpy.QtWidgets import QApplication
from zcu_tools import qick_remote
from zcu_tools.device.fake import FakeDevice, FakeDeviceInfo
from zcu_tools.experiment.artifacts import ArtifactRef
from zcu_tools.gui.app.measure.artifacts import (
    ArtifactSectionSnapshot,
    ArtifactSnapshot,
    SaveStatus,
)
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.remote import ControlOptions, RemoteControlAdapter
from zcu_tools.gui.session.device_models import SetupDeviceRequest
from zcu_tools.gui.session.operation_handles import ActiveOperation
from zcu_tools.gui.session.services.connection import ConnectRemoteRequest

from tests.gui._qt_waits import qt_until
from tests.gui.app.measure._native_save_support import (
    AnalysisSavingAdapter,
    native_save_session,
)
from tests.gui.app.measure._synthetic import SampleParams
from tests.program._profiles import load_soccfg

from ._form_rpc import FormRpc, ImmediateScheduler
from ._helpers import Fixture, call, make_view, open_client


@pytest.fixture()
def fx(
    tmp_path: Path, qapp: QApplication
) -> Generator[tuple[Controller, RemoteControlAdapter, MagicMock]]:
    """Serve real tab controls over loopback with a native captured storage context."""
    with native_save_session(tmp_path, qapp) as session:
        # Retire the helper's figure-free seed before Controller owns new tabs.
        session.state.remove_tab("tab")
        registry = Registry()
        registry.register("saving", AnalysisSavingAdapter)
        view = make_view()
        ctrl = Controller(
            state=session.state, registry=registry, bus=session.bus, view=view
        )
        service = RemoteControlAdapter(
            ctrl, ControlOptions(port=0), ctrl.owner_scheduler, render_view=view
        )
        service.start()
        try:
            yield ctrl, service, view
        finally:
            service.stop()
            closed: list[bool] = []
            ctrl.begin_shutdown(lambda: closed.append(True))
            assert closed == [True]
            qapp.processEvents()


def _artifact(section: str, status: SaveStatus) -> ArtifactSectionSnapshot:
    name = "measurement_data" if section == "run" else "results"
    return ArtifactSectionSnapshot(
        section, (ArtifactSnapshot(ArtifactRef(section, name), (), status),)
    )


@pytest.mark.parametrize("method", ["tab.close", "app.shutdown"])
@pytest.mark.parametrize("section", ["run", "analysis", "post_analysis"])
@pytest.mark.parametrize("status", list(SaveStatus))
def test_remote_close_only_requires_saved_measurement_data(fx, method, section, status):
    ctrl, service, view = fx
    tab_id = ctrl.tab_control.new_tab("saving")
    params = {"tab_id": tab_id} if method == "tab.close" else {}
    snapshot = service.tab_control.get_tab_snapshot(tab_id)
    artifacts = replace(snapshot, artifacts=(_artifact(section, status),))
    sock = open_client(service.port)
    try:
        assert call(sock, "tab.snapshot", {"tab_id": tab_id})["ok"]
        with patch.object(
            service.tab_control, "get_tab_snapshot", return_value=artifacts
        ):
            reply = call(sock, method, params)
            if section == "run" and status is not SaveStatus.SAVED:
                assert reply["error"]["reason"] == "unsaved"
                assert reply["error"]["data"]["unsaved"] == [
                    {"tab": tab_id, "artifacts": ["run/measurement_data"]}
                ]
                assert ctrl.tab_control.has_tab(tab_id)
                view.request_shutdown.assert_not_called()
                reply = call(sock, method, {**params, "discard_unsaved": True})
            assert reply["ok"] is True
            if method == "app.shutdown":
                qt_until(
                    lambda: view.request_shutdown.called,
                    label="accepted shutdown owner continuation",
                )
                view.request_shutdown.assert_called_once()
                assert reply["result"]["pid"] == os.getpid()
            else:
                assert not ctrl.tab_control.has_tab(tab_id)
    finally:
        sock.close()


@pytest.fixture
def operation_rpc(tmp_path, qapp):
    session = Fixture(project_root=str(tmp_path))
    view = session.view
    assert view is not None
    remote = RemoteControlAdapter(
        session.ctrl, ControlOptions(port=0), ImmediateScheduler(), render_view=view
    )
    rpc = FormRpc(remote)
    try:
        yield session, rpc
    finally:
        session.ctrl.finish_close()
        remote.on_client_close(rpc.link, on_owner_thread=True)
        qapp.processEvents()


@pytest.mark.parametrize(
    ("kind", "origin", "subject", "cancellable"),
    [
        ("run", "user", "fake", True),
        ("analyze", "user", "tab", False),
        ("device", "user", "bias", True),
        ("startup", "system", "offline.py", False),
        ("soc", "user", "SoC", False),
    ],
)
def test_live_operation_status_cancel_and_close(
    operation_rpc, tmp_path, monkeypatch, kind, origin, subject, cancellable
):
    session, rpc = operation_rpc
    ctrl = session.ctrl
    tab = ctrl.tab_control.new_tab("fake")
    op_tab = tab if kind in {"run", "analyze"} else None
    if kind == "run":
        token = ctrl.run_analyze_control.start_run(tab)
    elif kind == "analyze":
        prerequisite = ctrl.run_analyze_control.start_run(tab)
        qt_until(
            lambda: (
                ctrl.operation_control.await_operation(prerequisite, 0).reason
                == "completed"
            ),
            label="synthetic acquisition delivery before analysis",
        )
        token = ctrl.run_analyze_control.analyze(tab, SampleParams())
    elif kind == "device":
        ctrl.session_services.device.register_device("bias", FakeDevice(fast_mode=True))
        token = ctrl.device_control.start_setup_device(
            SetupDeviceRequest("bias", FakeDeviceInfo(address="none", value=0.1))
        )
    elif kind == "startup":
        path = tmp_path / "offline.py"
        path.write_text("def startup(ctx):\n    pass\n")
        token = ctrl.start_startup(path)
    else:
        # The connect command selects its own connector; replace it and release to avoid network I/O.
        monkeypatch.setattr(
            qick_remote, "make_soc_proxy", lambda *_: (MagicMock(), load_soccfg())
        )
        monkeypatch.setattr(qick_remote, "release_soc_proxy", lambda _: None)
        token = ctrl.session_services.soc_connection.start_connect(
            ConnectRemoteRequest("offline", 1234)
        )

    # Worker completion is queued to Qt. Inline RPC dispatch observes the live
    # handle before the owner thread delivers that terminal callback.
    assert ctrl.active_operation_count() == 1
    for discard in (False, True):
        reply = rpc.call("app.shutdown", {"discard_unsaved": discard})
        assert reply.get("error", {}).get("reason") == "busy", reply
    listed = rpc.call("operation.active", {})["result"]["operations"]
    assert len(listed) == 1
    (operation,) = listed
    elapsed_s = operation.pop("elapsed_s")
    assert elapsed_s >= 0 and elapsed_s == round(elapsed_s, 2)
    assert subject in operation.pop("doing")
    assert operation == {"op": token, "tab": op_tab, "kind": kind, "by": origin}
    other = ctrl.tab_control.new_tab("fake")
    assert rpc.call("tab.close", {"tab_id": other})["ok"]
    if op_tab is not None:
        closing = rpc.call("tab.close", {"tab_id": tab, "discard_unsaved": True})
        assert closing["error"]["reason"] == "busy"
    receipt = rpc.call("operation.cancel", {"operation_id": token})
    if cancellable:
        assert receipt["result"] == {"status": "cancelling"}
    else:
        assert receipt["error"]["reason"] == "not_cancellable"
    qt_until(
        lambda: ctrl.active_operation_count() == 0, label="owner terminal delivery"
    )
    assert (
        rpc.call("operation.await", {"operation_id": token, "timeout": 0})["result"][
            "reason"
        ]
        == "completed"
    )
    assert rpc.call("operation.active", {})["result"] == {"operations": []}


def test_shutdown_collects_all_unsaved_tabs_and_checks_busy_first(fx):
    ctrl, service, view = fx
    first = ctrl.tab_control.new_tab("saving")
    second = ctrl.tab_control.new_tab("saving")
    third = ctrl.tab_control.new_tab("saving")
    snapshots = {
        tab: replace(
            service.tab_control.get_tab_snapshot(tab),
            artifacts=tuple(_artifact(section, status) for section, status in states),
        )
        for tab, states in (
            (first, [("run", SaveStatus.NOT_SAVED)]),
            (
                second,
                [
                    ("run", SaveStatus.SAVED),
                    ("analysis", SaveStatus.UNSAVED_CHANGES),
                    ("post_analysis", SaveStatus.NOT_SAVED),
                ],
            ),
            (third, [("run", SaveStatus.PARTIALLY_SAVED)]),
        )
    }
    sock = open_client(service.port)
    try:
        with (
            patch.object(
                service.tab_control,
                "get_tab_snapshot",
                side_effect=snapshots.__getitem__,
            ),
            patch.object(
                service.operation_control,
                "active_operations",
                return_value=(
                    ActiveOperation(71, second, "run", "user", "run saving", 0.0),
                ),
            ) as active,
        ):
            busy = call(sock, "app.shutdown", {})
            assert busy["error"]["reason"] == "busy"
            active.return_value = ()
            unsaved = call(sock, "app.shutdown", {})
            assert unsaved["error"]["reason"] == "unsaved"
            assert unsaved["error"]["data"]["unsaved"] == [
                {"tab": first, "artifacts": ["run/measurement_data"]},
                {"tab": third, "artifacts": ["run/measurement_data"]},
            ]
            view.request_shutdown.assert_not_called()
            assert (
                ctrl.tab_control.has_tab(first)
                and ctrl.tab_control.has_tab(second)
                and ctrl.tab_control.has_tab(third)
            )
    finally:
        sock.close()
