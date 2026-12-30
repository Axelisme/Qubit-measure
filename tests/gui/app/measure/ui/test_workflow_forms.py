"""Workflow forms: why Start is refused, what a refusal keeps, and who moves the view."""

from collections.abc import Iterator
from typing import Annotated

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict, Field
from zcu_tools.experiment.workflows import Live, WorkflowEnv, workflow
from zcu_tools.gui.app.measure.remote import ControlOptions, RemoteControlAdapter
from zcu_tools.gui.app.measure.services.workflow_attachment import WorkflowAttachment
from zcu_tools.gui.app.measure.ui.main_window import MainWindow
from zcu_tools.gui.form import Display, FormModel
from zcu_tools.gui.form_adapter import SweepInput
from zcu_tools.gui.remote.errors import RemoteError
from zcu_tools.gui.session.operation_handles import OperationOutcome
from zcu_tools.gui.session.operation_runner import (
    ExclusionRequest,
    OperationLease,
    OperationSpec,
)

from tests._plotting import create_trace
from tests.device._snapshot_fakes import SnapshotDevice
from tests.gui._qt_waits import qt_until
from tests.gui.app.measure._workflow_ask import Native, Values
from tests.gui.app.measure._workflow_window import WorkflowWindow
from tests.gui.app.measure.remote._form_rpc import FormRpc, ImmediateScheduler


def _hold_board(ui: WorkflowWindow, kind: str) -> OperationLease:
    """Occupy the hardware as another operation of this kind would."""
    spec = OperationSpec(kind, kind, ExclusionRequest(), kind, False, None)
    return ui.ctrl.session_services.runner.open_lease(spec)


def test_start_is_disabled_for_the_same_reasons_in_the_same_order_as_run(
    workflow_window: WorkflowWindow,
) -> None:
    ui = workflow_window
    session = ui.ctrl.session_services

    def refusal() -> str:
        qt_until(lambda: not ui.observe("Start").enabled, label="Start disabled")
        return ui.observe("Start").tooltip

    ui.open("asking")
    assert ui.observe("Start").enabled
    startup = _hold_board(ui, "startup")
    assert refusal() == "Startup script is running"
    startup.settle(OperationOutcome("finished"))
    session.soc_connection.uninstall_soc()
    assert "requires connected SoC" in refusal()

    ui.enter_value("(")
    ui.select_tab("Tunables")
    ui.enter_value("(")
    assert refusal() == "See the configuration form for errors"
    assert ui.text("workflow.cfg_error") == "Config invalid: 2 fields"
    ui.enter_value("5")
    assert ui.text("workflow.cfg_error") == "Config invalid: 1 field"
    session.context.clear_context()
    ui.click("Refresh")
    assert "without an active" in refusal()


class SweepPlan(FormModel):
    fluxes: Annotated[SweepInput, Display(label="Fluxes")] = Field(
        description="Ordered absolute device setpoints"
    )


class NativeSweep(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    fluxes: list[float]


@workflow("sweep", "Plot the planned fluxes")
async def _sweep(env: WorkflowEnv[None], plan: NativeSweep, tun: Live[Native]) -> None:
    show = create_trace(env.plots, "sweep", "Flux", f"fluxes={plan.fluxes}")
    show((np.asarray(plan.fluxes), np.asarray(plan.fluxes)))


def test_a_sweep_is_corrected_run_and_kept_when_the_next_start_is_refused(
    workflow_window: WorkflowWindow,
) -> None:
    ui = workflow_window
    ui.control.configure(
        (
            WorkflowAttachment(
                script=_sweep,
                plan_model=SweepPlan,
                knobs_model=Values,
                plan_to_cfg=lambda form, env, snapshot: NativeSweep(
                    fluxes=np.linspace(
                        form.fluxes.start, form.fluxes.stop, form.fluxes.n
                    ).tolist()
                ),
                knobs_to_cfg=lambda form: Native(value=form.value),
                seed=lambda plan, form: None,
            ),
        )
    )
    ui.open("sweep")
    assert ui.text("workflow.cfg_error") == "Config invalid: 3 fields"
    for field, value in (("start", "0.1"), ("stop", "0.3"), ("n", "0")):
        ui.enter_text(object_name=f"form.input.fluxes.{field}", value=value)
    assert ui.text("workflow.cfg_error") == "Config invalid: 1 field"
    ui.click(object_name="form.fold.fluxes")
    folded = ui.text("form.error.summary") or ""
    assert "greater than or equal to 1" in folded, "Folding must not hide the reason"
    assert not ui.observe("Start").enabled
    ui.click(object_name="form.fold.fluxes")
    ui.enter_text(object_name="form.input.fluxes.n", value="3")
    ui.click(object_name="form.fold.fluxes")
    ui.start("done")
    qt_until(lambda: len(ui.plots().axes) == 1, label="the run's figure")
    assert ui.plots().axes[0].ylabel == "fluxes=[0.1, 0.2, 0.3]"

    ui.click(object_name="form.fold.fluxes")
    ui.enter_text(object_name="form.input.fluxes.n", value="2")
    ui.click(object_name="form.fold.fluxes")
    device = _hold_board(ui, "device")
    ui.click("Start")
    refused = ui.dialog("Start failed")
    assert any("device is active" in w.text for w in refused.visible().widgets)
    refused.click("OK")
    assert ui.plots().axes[0].ylabel == "fluxes=[0.1, 0.2, 0.3]"
    assert ui.text("workflow.status") == "done"

    device.settle(OperationOutcome("finished"))
    ui.click("Start")
    qt_until(
        lambda: [a.ylabel for a in ui.plots().axes] == ["fluxes=[0.1, 0.3]"],
        label="the next run's figure",
    )


def test_refresh_keeps_unsent_text_and_defaults_ask_before_replacing_it(
    workflow_window: WorkflowWindow,
) -> None:
    ui = workflow_window
    bias = SnapshotDevice()
    ui.ctrl.session_services.device.register_device("bias", bias)
    ui.open("asking")
    ui.enter_value("7(")
    ui.select_tab("Tunables")
    ui.enter_value("(")

    def drafts() -> tuple[str | None, str | None]:
        ui.select_tab("Plan")
        plan = ui.value()
        ui.select_tab("Tunables")
        return plan, ui.value()

    def reads() -> int:
        return bias.events.count("read")

    before = reads()
    ui.click("Refresh")
    assert (drafts(), reads()) == (("7(", "("), before + 1)

    ui.click("Defaults")
    ui.dialog("Reset config").click("&No")
    assert (drafts(), reads()) == (("7(", "("), before + 1)

    bias.read_failure = OSError("synthetic timeout")
    for command, title in (
        ("Refresh", "Refresh sources failed"),
        ("Defaults", "Reset config failed"),
    ):
        ui.click(command)
        if command == "Defaults":
            ui.dialog("Reset config").click("&Yes")
        failed = ui.dialog(title)
        reason = "Device 'bias' read failed: synthetic timeout"
        assert any(widget.text == reason for widget in failed.visible().widgets)
        failed.click("OK")
        assert drafts() == ("7(", "(")

    bias.read_failure = None
    ui.click("Defaults")
    ui.dialog("Reset config").click("&Yes")
    assert drafts() == ("1", "1")


@pytest.fixture
def rpc(workflow_window: WorkflowWindow) -> Iterator[FormRpc]:
    """A controlling client whose commands show their work in the window."""
    remote = RemoteControlAdapter(
        workflow_window.ctrl,
        ControlOptions(port=0),
        ImmediateScheduler(),
        render_view=workflow_window.window,
    )
    client = FormRpc(remote)
    yield client
    remote.on_client_close(client.link, on_owner_thread=True)


def test_remote_commands_show_the_form_they_used_only_when_they_succeed(
    workflow_window: WorkflowWindow, rpc: FormRpc, monkeypatch: pytest.MonkeyPatch
) -> None:
    ui = workflow_window
    tab = rpc.result("workflow.open", name="timed")["tab_id"]
    rpc.result("workflow.open", name="timed")
    ui.switch_family()

    def shown() -> tuple[str, str] | None:
        if ui.text("workflow.status") is None:
            return None
        return ui.tabs("timed (1)").current, ui.tabs("Plan").current

    def edit(value: object, **target: str) -> None:
        ops = [{"path": ["value"], "value": value}]
        rpc.result("draft.edit", target=target, ops=ops)

    plan = {"kind": "workflow", "tab_id": tab, "form": "plan"}
    edit(1, **{**plan, "form": "tunables"})
    assert shown() is None, "An edit that changes nothing leaves the view alone"
    edit(5, **{**plan, "form": "tunables"})
    assert shown() == ("timed (1)", "Tunables")
    for method in ("workflow.refresh_sources", "workflow.reset_cfg"):
        ui.select_tab("Tunables")
        rpc.result(method, tab_id=tab)
        assert shown() == ("timed (1)", "Plan")

    def refused_start() -> None:
        ui.select_tab("Tunables")
        with pytest.raises(RemoteError):
            rpc.result("workflow.start", tab_id=tab)
        assert ui.control.tabs()[0].run_id is None
        assert shown() == ("timed (1)", "Tunables"), "A refused start moves nothing"

    edit("bad", **plan)
    refused_start()
    edit(1, **plan)
    busy = _hold_board(ui, "run")
    refused_start()
    busy.settle(OperationOutcome("finished"))
    with monkeypatch.context() as patch:
        patch.delattr(MainWindow, "select_workflow_form")
        refused_start()

    run_id = rpc.result("workflow.start", tab_id=tab)["run_id"]
    assert shown() == ("timed (1)", "Plan")
    ui.wait("running")
    rpc.result("workflow.tunables", run_id=run_id, batch=[])
    assert shown() == ("timed (1)", "Tunables")

    experiment = rpc.result("tab.new", adapter_name="experiment")["tab_id"]
    assert shown() is None
    ui.switch_family()
    ops = [{"path": ["gain"], "value": 0.2}]
    rpc.result("draft.edit", target={"kind": "tab", "tab_id": experiment}, ops=ops)
    assert shown() is None
