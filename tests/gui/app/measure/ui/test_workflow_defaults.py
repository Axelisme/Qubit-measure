"""Workflow Defaults confirmation and feedback through real offscreen Qt input."""

import pytest
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.state import State
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.session.types import SessionEnv
from zcu_tools.gui.widgets.dialog_presenter import QtDialogPresenter

from tests.device._snapshot_fakes import SnapshotDevice
from tests.gui._progress_fakes import DirectProgressTransport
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
        yield window, bias


@pytest.mark.parametrize("decision", ["confirm", "cancel", "failure"])
def test_workflow_defaults_confirmation_and_atomic_feedback(
    defaults_window, tmp_path, decision
):
    window, bias = defaults_window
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
    assert any(
        widget.text
        == "Reset config to defaults? This discards the current configuration."
        for widget in prompt.visible().widgets
    )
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
