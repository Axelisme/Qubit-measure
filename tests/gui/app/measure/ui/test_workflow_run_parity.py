"""Workflow tabs behave like experiment tabs: Start availability and view following."""

from zcu_tools.gui.app.measure.remote import ControlOptions, RemoteControlAdapter
from zcu_tools.gui.app.measure.ui.main_window import MainWindow
from zcu_tools.gui.form_adapter import LogicalEdit
from zcu_tools.gui.session.operation_handles import OperationOutcome
from zcu_tools.gui.session.operation_runner import ExclusionRequest, OperationSpec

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
    startup = ctrl.session_services.runner.open_lease(
        OperationSpec("startup", "startup", ExclusionRequest(), "startup", False, None)
    )
    start = driver.observe("Start")
    assert (start.enabled, start.tooltip) == (False, "Startup script is running")
    startup.settle(OperationOutcome("finished"))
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
    driver.enter_text(value="(", object_name="form.input.cycles")
    assert driver.observe("Start").tooltip == "See the configuration form for errors"


def test_remote_commands_show_the_form_they_used(
    workflow_window, tmp_path, monkeypatch
):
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
        experiment = ctrl.tab_control.new_tab("experiment")
        tab = call("workflow.open", name="synthetic")["tab_id"]
        call("workflow.open", name="synthetic")
        toggle_tab_family(driver)
        driver.screenshot(tmp_path / "01-experiments.png")
        target = {"kind": "workflow", "tab_id": tab, "form": "tunables"}
        call("draft.edit", target=target, ops=[{"path": ["gain"], "value": 0.25}])
        assert shown() is None, "An edit that changes nothing leaves the view alone"
        call("draft.edit", target=target, ops=[{"path": ["gain"], "value": 0.5}])
        driver.screenshot(tmp_path / "02-edited-tunables.png")
        # The other tab still shows its Plan, so this is the edited one.
        assert shown() == "tunables"
        for method in ("workflow.refresh_sources", "workflow.reset_cfg"):
            driver.select_tab("Tunables")
            call(method, tab_id=tab)
            assert shown() == "plan", method
        control = ctrl.workflow_control()
        control.edit_draft(tab, "plan", [LogicalEdit(("cycles",), "bad")])
        driver.select_tab("Tunables")
        assert "error" in rpc.call("workflow.start", {"tab_id": tab})
        assert shown() == "tunables", "Invalid forms are refused before the switch"
        control.edit_draft(tab, "plan", [LogicalEdit(("cycles",), 1)])
        with monkeypatch.context() as patch:
            patch.delattr(MainWindow, "select_workflow_form")
            assert "error" in rpc.call("workflow.start", {"tab_id": tab})
        assert control.tabs()[0].run_id is None, "A failed switch starts nothing"
        run_id = call("workflow.start", tab_id=tab)["run_id"]
        driver.screenshot(tmp_path / "03-started.png")
        assert shown() == "plan"
        qt_until(
            lambda: call("workflow.status", run_id=run_id)["status"] is not None,
            label="accepted run",
        )
        call("workflow.tunables", run_id=run_id, batch=[])
        assert shown() == "tunables"

        target = {"kind": "tab", "tab_id": experiment}
        call("draft.edit", target=target, ops=[{"path": ["gain"], "value": 0.2}])
        driver.screenshot(tmp_path / "04-edited-experiment.png")
        assert shown() is None
        assert driver.observe("Run").text == "Run"
    finally:
        remote.on_client_close(rpc.link, on_owner_thread=True)
