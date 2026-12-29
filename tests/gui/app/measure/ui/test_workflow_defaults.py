"""Workflow Defaults confirmation and feedback through real offscreen Qt input."""

import pytest
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.state import State
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.session.types import SessionEnv
from zcu_tools.gui.widgets.dialog_presenter import (
    DialogRefStore,
    QtDialogPresenter,
)

from tests.device._snapshot_fakes import SnapshotDevice
from tests.gui._progress_fakes import DirectProgressTransport
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._workflow_ask import AskAuthor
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
    # The same non-blocking dialogs as the application window.
    presenter = QtDialogPresenter(DialogRefStore(), non_modal_notifications=True)
    for _, window in host_window(qapp, ctrl, dialog_presenter=presenter):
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
    assert not driver.observe(object_name="workflow.message").text
    if decision == "failure":
        failed = driver.dialog("Reset config failed")
        failed.screenshot(tmp_path / "03-failure.png")
        reason = "Device 'bias' read failed: synthetic bias read timeout"
        assert any(w.text == reason for w in failed.visible().widgets)
        failed.click("OK")
    driver.select_tab("Plan")
    driver.screenshot(tmp_path / "04-plan.png")
    assert driver.observe(object_name="form.input.cycles").text == (
        "1" if decision == "confirm" else "7"
    )


def test_terminal_failure_replaces_an_earlier_answer_error(defaults_window, tmp_path):
    ctrl, window, _bias = defaults_window

    def fail() -> None:
        raise RuntimeError("synthetic author failure")

    control = ctrl.workflow_control()
    control.configure((AskAuthor(on_finish=fail).attachment(),))
    driver = ComponentDriver(window)
    toggle_tab_family(driver)
    driver.select_menu("New Tab ▾", ("asking",))
    driver.click("Start")
    qt_until(
        lambda: any(w.text == "Answer" for w in driver.visible().widgets),
        label="author Ask shown",
    )
    driver.enter_text(value="[]", object_name="workflow.answer")
    driver.click("Answer")
    driver.screenshot(tmp_path / "01-answer-refused.png")
    assert "JSON object" in driver.observe(object_name="workflow.message").text

    # An outside answer lets the author fail without clearing this pane's error.
    (tab,) = control.tabs()
    assert tab.run_id is not None and tab.pending_question is not None
    request_id = tab.pending_question["request_id"]
    control.answer(tab.run_id, {"value": 1}, request_id=request_id)
    qt_until(lambda: not control.tabs()[0].busy, label="author failure delivered")
    driver.screenshot(tmp_path / "02-workflow-failed.png")
    message = driver.observe(object_name="workflow.message").text
    assert "synthetic author failure" in message


def test_idle_tab_stays_usable_while_another_workflow_runs(defaults_window, tmp_path):
    _ctrl, window, _bias = defaults_window
    driver = ComponentDriver(window)
    toggle_tab_family(driver)
    driver.select_menu("New Tab ▾", ("synthetic",))
    driver.click("Start")
    driver.select_menu("New Tab ▾", ("synthetic",))
    driver.enter_text(value="7", object_name="form.input.cycles")
    driver.screenshot(tmp_path / "01-idle-tab.png")
    start = driver.observe("Start")
    assert (start.enabled, start.tooltip) == (False, "Another tab is running")

    driver.click("Refresh")
    refused = driver.dialog("Refresh sources failed")
    refused.screenshot(tmp_path / "02-device-busy.png")
    assert any("workflow is active" in w.text for w in refused.visible().widgets)
    refused.click("OK")
    assert driver.observe(object_name="form.input.cycles").text == "7"


def test_form_commands_keep_the_terminal_failure_visible(defaults_window, tmp_path):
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
    failed = driver.dialog("Refresh sources failed")
    failed.screenshot(tmp_path / "03-refresh-failed.png")
    failed.click("OK")
    after_failure = driver.observe(object_name="workflow.message").text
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
    assert {after_failure, after_refresh, after_defaults} == {terminal_reason}
