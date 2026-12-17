"""Measure workflow terminal readback through a registered synthetic workflow."""

from collections.abc import Iterator
from pathlib import Path
from threading import Event, get_ident

import pytest
from qtpy.QtWidgets import QApplication
from zcu_tools.device import DeviceManager
from zcu_tools.experiment.workflows import Live, WorkflowEnv, workflow
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.services.app_services import (
    AppServices,
    build_app_services,
)
from zcu_tools.gui.app.measure.services.workflow_attachment import WorkflowAttachment
from zcu_tools.gui.app.measure.state import SessionEnv, State
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.session.adapters.qt_owner_scheduler import QtOwnerScheduler
from zcu_tools.gui.session.ui.device_dialog import DeviceDialog
from zcu_tools.resources.entry import ResultEntry
from zcu_tools.simulators.environment import white_noise

from tests.device._snapshot_fakes import SnapshotDevice
from tests.gui._progress_fakes import DirectProgressTransport
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._workflow_ask import Choose, Native, Values
from tests.program._profiles import load_soccfg

RUN_ID = "21ed5156dc9b441a8b5cda3cf26633f7"


@pytest.fixture
def workflow_session(
    qapp: QApplication, tmp_path: Path
) -> Iterator[tuple[AppServices, SnapshotDevice, SnapshotDevice]]:
    manager = DeviceManager()
    good, bad = SnapshotDevice(), SnapshotDevice()
    good.set_value(0.25)
    bad.set_value(0.6)
    manager.register_device("good", good)
    manager.register_device("bad", bad)
    services = build_app_services(
        state=State(SessionEnv(parameters=None, soc=None, soccfg=None)),
        bus=BaseEventBus(),
        registry=Registry(),
        progress_transport=DirectProgressTransport(),
        resource_versions=lambda: {},
        render_host=lambda: None,
        owner_scheduler=QtOwnerScheduler(),
        project_root=str(tmp_path),
        device_registry=manager,
    )
    try:
        entry = ResultEntry.create(
            "synthetic",
            result_root=tmp_path / "result",
            database_root=tmp_path / "database",
        )
        entry.new_point("source", description="synthetic")
        services.session.context.install_entry(entry)
        services.session.context.use_point("source")
        board = white_noise(load_soccfg(), std_adc=1.0, seed=None, routes=((0, 0),))
        services.session.soc_connection.install_soc(board.soc, board.soccfg)
        yield services, good, bad
    finally:
        services.background.stop_accepting()
        assert services.background.quiesce(timeout_ms=30_000)
        manager.close_all_devices()


def _assert_device_dialog(
    qapp: QApplication, services: AppServices, screenshot: Path
) -> None:
    dialog = DeviceDialog(
        services.session.device_control, parameter_provider=lambda: None
    )
    try:
        dialog.show()
        qapp.processEvents()
        driver = ComponentDriver(dialog)
        driver.select_list_row(
            next(row.text for row in driver.list_rows() if "good (" in row.text)
        )
        assert any(widget.text == "0.75" for widget in driver.visible().widgets)
        driver.screenshot(screenshot)
        driver.click("Close")
    finally:
        dialog.close()
        dialog.deleteLater()


def _register_workflow(
    services: AppServices, good: SnapshotDevice, bad: SnapshotDevice, *, fails: bool
) -> None:
    @workflow("readback", "Synthetic device write and terminal readback")
    async def script(env: WorkflowEnv[None], plan: Native, tun: Live[Native]) -> None:
        env.commit(Native(value=17))
        good.set_value(0.75)
        bad.set_value(0.9)
        bad.read_failure = OSError("device readback failed")
        await env.ask(Choose())
        if fails:
            raise OSError("workflow failed after device write")

    services.workflow.configure(
        (
            WorkflowAttachment(
                script=script,
                plan_model=Values,
                knobs_model=Values,
                plan_to_cfg=lambda form, env, snapshot: Native(value=form.value),
                knobs_to_cfg=lambda form: Native(value=form.value),
                seed=lambda plan, form: None,
            ),
        )
    )


def _observe_reads(
    good: SnapshotDevice, bad: SnapshotDevice, release: Event
) -> list[tuple[str, int]]:
    owner = get_ident()
    reads: list[tuple[str, int]] = []

    def read_good() -> None:
        reads.append(("good", get_ident()))
        # The owner releases this read only after observing the terminal and free gate.
        if get_ident() != owner and not release.wait(30):
            raise TimeoutError("Owner did not release readback")

    good.before_read = read_good
    bad.before_read = lambda: reads.append(("bad", get_ident()))
    return reads


def _deliver_terminal(services: AppServices, terminal: str) -> None:
    control = services.workflow
    qt_until(lambda: control.pending_question(RUN_ID) is not None, label="workflow Ask")
    question = control.pending_question(RUN_ID)
    assert question is not None
    if terminal == "closing":
        services.background.stop_accepting()
    if terminal in {"cancelled", "closing"}:
        control.stop(RUN_ID)
    else:
        control.answer(RUN_ID, {"value": 1}, request_id=question["request_id"])
    qt_until(lambda: not control.tabs()[0].busy, label="workflow terminal delivery")


@pytest.mark.parametrize("terminal", ["done", "failed", "cancelled", "closing"])
def test_workflow_terminal_reads_back_without_holding_hardware(
    qapp: QApplication,
    tmp_path: Path,
    workflow_session: tuple[AppServices, SnapshotDevice, SnapshotDevice],
    terminal: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    services, good, bad = workflow_session
    control = services.workflow
    _register_workflow(services, good, bad, fails=terminal == "failed")
    release = Event()
    reads = _observe_reads(good, bad, release)
    tab = control.open("readback")
    token = control.start(tab, RUN_ID)
    assert isinstance(token, int)
    try:
        _deliver_terminal(services, terminal)
        assert not services.operation_gate.has_active("workflow")
        outcome = services.handles.known_outcome(token)
        expected = "cancelled" if terminal == "closing" else terminal
        status = control.status(RUN_ID)
        assert status is not None and status.lifecycle == expected
        assert outcome is not None and outcome.status == (
            "finished" if expected == "done" else expected
        )
        tab_error = control.tabs()[0].error
        if terminal == "failed":
            assert status.reason is not None
            assert "workflow failed after device write" in status.reason
            assert outcome.error == status.reason
        (journal,) = (tmp_path / "result").rglob("journal.jsonl")
        saved = journal.read_bytes()
    finally:
        release.set()
        if control.tabs()[0].busy:
            control.stop(RUN_ID)
        assert services.background.quiesce(timeout_ms=30_000)

    assert services.handles.known_outcome(token) == outcome
    assert control.status(RUN_ID) == status
    assert control.tabs()[0].error == tab_error
    assert control.records(RUN_ID)[0].encoded_record.value == {"value": 17}
    assert journal.read_bytes() == saved
    assert control.form_env(tab, "plan").devices["good"].model_dump()["value"] == 0.25
    devices = services.session.device_control
    snapshot = devices.get_device_snapshot("good")
    assert snapshot is not None and snapshot.info is not None
    if terminal == "closing":
        assert all(record.exc_info is None for record in caplog.records)
        assert reads == []
        assert snapshot.info.model_dump()["value"] == 0.25
    else:
        assert sorted(name for name, _ in reads) == ["bad", "good"]
        assert all(thread != get_ident() for _, thread in reads)
        assert snapshot.info.model_dump()["value"] == 0.75
        assert devices.get_cached_device_value("bad") == 0.6
        if terminal == "done":
            _assert_device_dialog(qapp, services, tmp_path / "workflow-readback.png")
    assert control.close(tab)
