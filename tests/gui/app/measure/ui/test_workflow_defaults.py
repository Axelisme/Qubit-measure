"""Workflow Defaults confirmation and feedback through real offscreen Qt input."""

from uuid import uuid4

import pytest
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.state import State
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.session.types import SessionEnv
from zcu_tools.gui.widgets.dialog_presenter import QtDialogPresenter

from tests.device._snapshot_fakes import SnapshotDevice
from tests.gui._progress_fakes import DirectProgressTransport
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._workflow_window import host_window, toggle_tab_family


@pytest.fixture
def defaults_window(qapp, tmp_path):
    ctrl = Controller(
        State(SessionEnv(parameters=None, soc=None, soccfg=None)),
        Registry(),
        None,
        BaseEventBus(),
        project_root=str(tmp_path),
        progress_transport=DirectProgressTransport(),
    )
    bias = SnapshotDevice()
    ctrl.session_services.device.register_device("bias", bias)
    for _, window in host_window(qapp, ctrl, dialog_presenter=QtDialogPresenter()):
        yield ctrl, window, bias


@pytest.mark.parametrize("decision", ["confirm", "cancel", "failure"])
def test_workflow_defaults_confirmation_and_atomic_feedback(
    defaults_window, tmp_path, decision
):
    _, window, bias = defaults_window
    driver = ComponentDriver(window)
    toggle_tab_family(driver)
    driver.select_menu("New Tab ▾", ("synthetic",))
    buttons = [driver.observe(title) for title in ("Refresh", "Defaults", "Start")]
    assert all(button.visible and button.enabled for button in buttons)
    positions = [button.bounds[0] for button in buttons if button.bounds is not None]
    assert len(positions) == 3 and positions[0] < positions[1] < positions[2]
    driver.enter_text(value="7", object_name="form.input.cycles")
    driver.select_tab("Tunables")
    driver.enter_text(value="(", object_name="form.input.gain")
    driver.screenshot(tmp_path / "01-before-defaults.png")
    reads = bias.events.count("read")
    if decision == "failure":
        bias.read_failure = OSError("synthetic bias read timeout")

    driver.click("Defaults")
    prompt = driver.dialog("Reset config")
    prompt.screenshot(tmp_path / "02-confirmation.png")
    assert bias.events.count("read") == reads
    prompt.click("&No" if decision == "cancel" else "&Yes")

    driver.screenshot(tmp_path / "03-tunables.png")
    assert driver.observe(object_name="form.input.gain").text == (
        "0.25" if decision == "confirm" else "("
    )
    assert bias.events.count("read") == reads + (decision != "cancel")
    message = driver.observe(object_name="workflow.message").text
    if decision == "failure":
        assert message == "Device 'bias' read failed: synthetic bias read timeout"
    else:
        assert not message
    driver.select_tab("Plan")
    driver.screenshot(tmp_path / "04-plan.png")
    assert driver.observe(object_name="form.input.cycles").text == (
        "1" if decision == "confirm" else "7"
    )


def test_terminal_failure_replaces_earlier_refresh_error(defaults_window, tmp_path):
    ctrl, window, bias = defaults_window
    context = ctrl.context_control
    storage = context.read_context(
        point=context.current_point_label()
    ).capture_storage()
    # Block native startup before acceptance, so the worker delivers its error.
    (storage.result_path / "workflows").touch()
    driver = ComponentDriver(window)
    toggle_tab_family(driver)
    control = ctrl.workflow_control()
    tab_id = control.open("synthetic")
    driver.screenshot(tmp_path / "01-open.png")

    bias.read_failure = OSError("synthetic refresh failure")
    driver.click("Refresh")
    driver.screenshot(tmp_path / "02-refresh-failed.png")
    assert driver.observe(object_name="workflow.message").text == (
        "Device 'bias' read failed: synthetic refresh failure"
    )
    bias.read_failure = None

    # Start from the shared external seam: clicking Start here would clear
    # this pane's Refresh failure before the worker delivers its terminal error.
    control.start(tab_id, uuid4().hex)
    qt_until(
        lambda: any(
            w.text == "Refresh" and w.enabled for w in driver.visible().widgets
        ),
        label="external startup failure settled and Refresh re-enabled",
    )
    driver.screenshot(tmp_path / "03-workflow-failed.png")
    assert "Not a directory" in driver.observe(object_name="workflow.message").text


def test_successful_form_commands_restore_terminal_failure(defaults_window, tmp_path):
    ctrl, window, bias = defaults_window
    context = ctrl.context_control
    storage = context.read_context(
        point=context.current_point_label()
    ).capture_storage()
    # Block creation of the native run directory so Start fails on the worker.
    (storage.result_path / "workflows").touch()
    driver = ComponentDriver(window)
    toggle_tab_family(driver)
    driver.select_menu("New Tab ▾", ("synthetic",))
    driver.screenshot(tmp_path / "01-open.png")
    driver.click("Start")
    qt_until(
        lambda: (
            any(
                item.text == "Refresh" and item.enabled
                for item in driver.visible().widgets
            )
            and "workflows" in driver.observe(object_name="workflow.message").text
        ),
        label="workflow startup failure delivered",
    )
    terminal_reason = driver.observe(object_name="workflow.message").text
    driver.screenshot(tmp_path / "02-workflow-failed.png")

    bias.read_failure = OSError("synthetic command failure")
    driver.click("Refresh")
    assert (
        "synthetic command failure"
        in driver.observe(object_name="workflow.message").text
    )
    driver.screenshot(tmp_path / "03-refresh-failed.png")
    bias.read_failure = None
    driver.click("Refresh")
    after_refresh = driver.observe(object_name="workflow.message").text
    driver.screenshot(tmp_path / "04-refreshed.png")

    driver.click("Defaults")
    prompt = driver.dialog("Reset config")
    prompt.screenshot(tmp_path / "05-confirmation.png")
    prompt.click("&Yes")
    after_defaults = driver.observe(object_name="workflow.message").text
    driver.screenshot(tmp_path / "06-defaults.png")
    assert (after_refresh, after_defaults) == (terminal_reason, terminal_reason)
