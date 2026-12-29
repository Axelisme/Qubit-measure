"""Workflow tabs behave like experiment tabs: Start availability and view following."""

from zcu_tools.gui.app.measure.remote import ControlOptions, RemoteControlAdapter

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._workflow_window import toggle_tab_family
from tests.gui.app.measure.remote._form_rpc import FormRpc, ImmediateScheduler


def test_start_is_disabled_with_the_reason_beside_it(workflow_window, tmp_path):
    ctrl, window = workflow_window
    driver = ComponentDriver(window)
    toggle_tab_family(driver)
    driver.select_menu("New Tab ▾", ("synthetic",))
    driver.screenshot(tmp_path / "01-valid.png")
    assert driver.observe("Start").enabled
    driver.enter_text(value="(", object_name="form.input.cycles")
    driver.select_tab("Tunables")
    driver.enter_text(value="(", object_name="form.input.gain")
    driver.screenshot(tmp_path / "02-invalid.png")
    start = driver.observe("Start")
    assert (start.enabled, start.tooltip) == (
        False,
        "See the configuration form for errors",
    )
    assert (
        driver.observe(object_name="workflow.cfg_error").text
        == "Config invalid: 2 fields"
    )
    driver.enter_text(value="0.5", object_name="form.input.gain")
    assert (
        driver.observe(object_name="workflow.cfg_error").text
        == "Config invalid: 1 field"
    )
    driver.select_tab("Plan")
    driver.enter_text(value="2", object_name="form.input.cycles")
    assert driver.observe("Start").enabled

    ctrl.session_services.soc_connection.uninstall_soc()
    qt_until(lambda: not driver.observe("Start").enabled, label="Start without a SoC")
    driver.screenshot(tmp_path / "03-no-soc.png")
    assert "requires connected SoC" in driver.observe("Start").tooltip


def test_remote_commands_show_the_form_they_used(workflow_window, tmp_path):
    ctrl, window = workflow_window
    driver = ComponentDriver(window)
    remote = RemoteControlAdapter(
        ctrl, ControlOptions(port=0), ImmediateScheduler(), render_view=window
    )
    rpc = FormRpc(remote)

    def call(method: str, **params: object) -> dict[str, object]:
        reply = rpc.call(method, params)
        assert reply["ok"], reply
        return reply["result"]

    def shown() -> str | None:
        names = {w.object_name for w in driver.visible().widgets}
        if "workflow.status" not in names:
            return None
        return "plan" if "form.input.cycles" in names else "tunables"

    try:
        ctrl.tab_control.new_tab("experiment")
        tab = call("workflow.open", name="synthetic")["tab_id"]
        call("workflow.open", name="synthetic")
        toggle_tab_family(driver)
        driver.screenshot(tmp_path / "01-experiments.png")
        target = {"kind": "workflow", "tab_id": tab, "form": "tunables"}
        same = [{"path": ["gain"], "value": 0.25}]
        call("draft.edit", target=target, ops=same)
        assert shown() is None, "An edit that changes nothing leaves the view alone"
        call("draft.edit", target=target, ops=[{"path": ["gain"], "value": 0.5}])
        driver.screenshot(tmp_path / "02-edited-tunables.png")
        assert shown() == "tunables"
        assert driver.tabs("synthetic (1)").current == "synthetic (1)"
        call("workflow.refresh_sources", tab_id=tab)
        assert shown() == "plan"
        driver.select_tab("Tunables")
        call("workflow.reset_cfg", tab_id=tab)
        assert shown() == "plan"
        driver.select_tab("Tunables")
        run_id = call("workflow.start", tab_id=tab)["run_id"]
        driver.screenshot(tmp_path / "03-started.png")
        assert shown() == "plan"
        assert call("workflow.status", run_id=run_id)["tab_id"] == tab

        experiment = {"kind": "tab", "tab_id": ctrl.tab_control.list_tab_ids()[0]}
        call("draft.edit", target=experiment, ops=[{"path": ["gain"], "value": 0.2}])
        driver.screenshot(tmp_path / "04-edited-experiment.png")
        assert shown() is None
        assert driver.observe("Run").text == "Run"
    finally:
        remote.on_client_close(rpc.link, on_owner_thread=True)
