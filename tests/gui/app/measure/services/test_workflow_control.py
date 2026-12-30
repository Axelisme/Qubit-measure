"""Headless workflow hosting through synthetic registrations and shared session."""

import pytest
from pydantic import BaseModel, ConfigDict, JsonValue
from zcu_tools.experiment.metadata import RunSnapshot
from zcu_tools.experiment.workflows import (
    Actor,
    InvalidRunState,
    Live,
    RunMismatch,
    WorkflowEnv,
    workflow,
)
from zcu_tools.gui.app.measure.services import app_services
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.form import FormEnv, FormErrors, FormModel
from zcu_tools.gui.form_adapter import LogicalEdit, LogicalEditError
from zcu_tools.gui.session.context_types import (
    CommandOrigin,
    PointCreateRequest,
)
from zcu_tools.gui.session.ports import OperationConflictError
from zcu_tools.plotting.plots import NonPresentingHost
from zcu_tools.resources.entry import ResultEntry
from zcu_tools.simulators.environment import white_noise

from tests.device._snapshot_fakes import SnapshotDevice
from tests.gui._context_reads import capture_focus
from tests.program._profiles import load_soccfg

from ._workflow_harness import StartHarness, start_run


class Values(FormModel):
    value: int = 3


class Native(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    value: int = 3


class DeviceDefaults(Values):
    @classmethod
    def defaults(cls, env: FormEnv) -> dict[str, JsonValue]:
        device = env.devices.get("bias")
        if device is None:
            return super().defaults(env)
        value = float(device.model_dump()["value"])
        if value < 0:
            raise ValueError("Synthetic default unavailable")
        return {"value": round(value * 100)}


def make_control(
    tmp_path,
    *,
    snapshots: list[RunSnapshot] | None = None,
    knobs_model: type[Values] = Values,
):
    facet_type = app_services.WorkflowControlFacet
    from zcu_tools.gui.app.measure.services.workflow_attachment import (
        WorkflowAttachment,
    )

    harness = StartHarness()
    entry = ResultEntry.create(
        "synthetic",
        result_root=tmp_path / "result",
        database_root=tmp_path / "database",
    )
    entry.new_point("source", description="synthetic")
    harness.services.context.install_entry(entry)
    harness.services.context.use_point("source")

    board = white_noise(load_soccfg(), std_adc=1.0, seed=None, routes=((0, 0),))
    harness.services.soc_connection.install_soc(board.soc, board.soccfg)
    control = facet_type(harness.state, harness.services)

    @workflow("synthetic", "Synthetic form and record hosting")
    async def script(env: WorkflowEnv[None], plan: Native, tun: Live[Native]) -> None:
        env.plots.subplots(num="trend")
        await env.wait_until(env.started_at)
        env.commit(Native(value=tun.current.value))

    def plan_to_cfg(form: Values, env: FormEnv, snapshot: RunSnapshot) -> Native:
        if snapshots is not None:
            # A plan that appends samples needs the point the run records.
            assert env.parameters is not None
            assert env.parameters.capture_storage().point == snapshot.point
            snapshots.append(snapshot)
        return Native(value=form.value)

    attachment = WorkflowAttachment(
        script=script,
        plan_model=Values,
        knobs_model=knobs_model,
        plan_to_cfg=plan_to_cfg,
        knobs_to_cfg=lambda form: Native(value=form.value),
        seed=lambda plan, form: None,
    )
    control.configure((attachment,))
    return control, harness


def test_same_name_tabs_keep_independent_drafts_and_close_without_session_shutdown(
    tmp_path,
):
    control, harness = make_control(tmp_path)
    one = control.open("synthetic")
    two = control.open("synthetic")
    assert one != two
    assert [tab.name for tab in control.tabs()] == ["synthetic", "synthetic"]
    control.edit_draft(one, "plan", [LogicalEdit(("value",), 7)])
    assert control.form_state(one, "plan").input.data["value"] == 7
    assert control.form_state(two, "plan").input.data["value"] == 3
    assert control.close(one)
    assert control.close(two)
    assert control.tabs() == ()
    assert harness.state.session_env.soc is not None
    assert capture_focus(harness.services.context).capture_storage().point == "source"
    # Closing the last borrower does not stop admission on the session runner.
    third = control.open("synthetic")
    _, token = start_run(control, third)
    harness.complete_segment()
    assert harness.handles.outcome(token) is not None


def test_start_runs_the_draft_with_the_sources_the_tab_already_holds(tmp_path):
    snapshots: list[RunSnapshot] = []
    control, harness = make_control(tmp_path, snapshots=snapshots)
    harness.services.context.apply_aliases(
        {"drive": "Q1", "participants": ["Q2", "Q1"]},
        point="source",
    )
    tab = control.open("synthetic")
    control.edit_draft(tab, "tunables", [LogicalEdit(("value",), 11)])
    held = control.form_env(tab, "tunables")
    harness.services.context.new_point(
        PointCreateRequest("next", description="", origin=CommandOrigin("gui"))
    )
    harness.services.context.apply_aliases({"drive": "Q3"}, point="next")
    run_id, token = start_run(control, tab)
    assert control.form_env(tab, "tunables") is held
    assert token > 0
    harness.complete_segment()
    status = control.status(run_id)
    assert status is not None and status.lifecycle == "done"
    assert control.tunables(run_id).values == {"value": 11}
    assert snapshots == [
        RunSnapshot(
            entry_name="synthetic",
            point="source",
            roles={"drive": "Q1", "participants": ["Q2", "Q1"]},
        )
    ]
    assert len(control.records(run_id)) == 1
    assert control.figures(run_id) == ("trend",)
    assert control.pending_question(run_id) is None
    with pytest.raises(RunMismatch):
        control.stop("not-this-run")
    assert control.close(tab)


def test_start_uses_the_open_point_when_the_tab_was_opened_without_any(tmp_path):
    snapshots: list[RunSnapshot] = []
    control, harness = make_control(tmp_path, snapshots=snapshots)
    context = harness.services.context
    context.clear_context()
    tab = control.open("synthetic")
    database = tmp_path / "database"
    context.install_entry(
        ResultEntry.open(
            "synthetic", result_root=tmp_path / "result", database_root=database
        )
    )
    context.use_point("source")
    run_id, _ = start_run(control, tab)
    harness.complete_segment()
    status = control.status(run_id)
    assert status is not None and status.lifecycle == "done"
    assert [(item.entry_name, item.point) for item in snapshots] == [
        ("synthetic", "source")
    ]
    assert list((database / "synthetic").rglob(f"*{run_id}*"))


def test_pending_run_retains_global_lease_and_rejects_tab_close(tmp_path):
    control, harness = make_control(tmp_path)
    tab = control.open("synthetic")
    other = control.open("synthetic")
    first, _ = start_run(control, tab)
    assert not control.close(tab)
    with pytest.raises(OperationConflictError):
        control.start(other)
    harness.background.execute()
    # Producer return is not owner delivery: close and competing Run still reject.
    assert not control.close(tab)
    harness.background.deliver()
    assert control.close(tab)
    second, _ = start_run(control, other)
    assert second != first
    harness.complete_segment()
    status = control.status(second)
    assert status is not None and status.lifecycle == "done"


def test_ended_script_reads_finishing_until_its_tab_is_released(tmp_path):
    control, harness = make_control(tmp_path)
    tab = control.open("synthetic")
    run_id, _ = start_run(control, tab)
    harness.background.execute()
    # The script has returned; the owner still holds the lease and the tab.
    for status in (control.status(run_id), control.stop(run_id)):
        assert status is not None and status.lifecycle == "finishing"
    assert not control.close(tab)
    for command in (
        lambda: control.start(tab),
        lambda: control.apply_tunables(run_id, (), actor=Actor("agent", "test")),
    ):
        with pytest.raises(InvalidRunState, match="while workflow is finishing"):
            command()
    harness.background.deliver()
    status = control.status(run_id)
    assert status is not None and status.lifecycle == "done"
    assert control.close(tab)


def test_prepare_forms_recaptures_after_terminal_without_losing_authored_draft(
    tmp_path,
):
    control, harness = make_control(tmp_path)
    tab = control.open("synthetic")
    run_id, _ = start_run(control, tab)
    harness.complete_segment()
    control.edit_draft(tab, "tunables", [LogicalEdit(("value",), 19)])
    old = control.form_env(tab, "tunables")
    harness.services.context.new_point(
        PointCreateRequest(
            "next", description="new source", origin=CommandOrigin("gui")
        )
    )
    harness.services.context.use_point("next")
    assert control.form_env(tab, "tunables") is old
    control.prepare_forms(tab)
    refreshed = control.form_env(tab, "tunables")
    assert refreshed is not old
    assert refreshed.parameters is not None
    assert refreshed.parameters.capture_storage().point == "next"
    assert control.form_state(tab, "tunables").input.data["value"] == 19
    assert control.tunables(run_id).values == {"value": 3}


def _connect_bias(harness: StartHarness) -> SnapshotDevice:
    device = SnapshotDevice()
    device.set_value(0.25)
    harness.devices.register_device("bias", device)
    harness.services.device.publish_initial_devices()
    return device


@pytest.mark.parametrize("with_context", [True, False])
def test_prepare_forms_reads_live_devices_and_preserves_drafts(tmp_path, with_context):
    control, harness = make_control(tmp_path)
    if not with_context:
        harness.services.context.clear_context()
    device = _connect_bias(harness)
    tab = control.open("synthetic")
    control.edit_draft(tab, "plan", [LogicalEdit(("value",), 17)])
    control.edit_draft(tab, "tunables", [LogicalEdit(("value",), 19)])
    device.set_value(0.75)
    reads = []
    device.before_read = lambda: reads.append("bias")

    control.prepare_forms(tab)

    assert reads == ["bias"]
    for env in (control.form_env(tab, "plan"), control.form_env(tab, "tunables")):
        assert (env.parameters is not None) == with_context
        assert env.devices["bias"].model_dump()["value"] == 0.75
    assert control.form_state(tab, "plan").input.data["value"] == 17
    assert control.form_state(tab, "tunables").input.data["value"] == 19
    if not with_context:
        with pytest.raises(FailedPreconditionError) as no_context:
            control.start(tab)
        assert no_context.value.reason_code == "no_active_context"
        harness.services.context.install_entry(
            ResultEntry.open(
                "synthetic",
                result_root=tmp_path / "result",
                database_root=tmp_path / "database",
            )
        )
        harness.services.context.use_point("source")
        assert control.start_admission(tab).allowed
        assert reads == ["bias"]


def test_start_admission_names_the_reason_start_gives(tmp_path):
    control, harness = make_control(tmp_path)
    ready = control.open("synthetic")
    services = harness.services
    services.context.clear_context()
    no_entry = control.open("synthetic")

    def refused(tab: str) -> str | None:
        decision = control.start_admission(tab)
        with pytest.raises(FailedPreconditionError) as start:
            control.start(tab)
        assert (start.value.reason_code, str(start.value)) == (
            decision.reason,
            decision.message,
        )
        return decision.reason

    assert refused(ready) == "no_active_context"
    services.context.install_entry(
        ResultEntry.open(
            "synthetic",
            result_root=tmp_path / "result",
            database_root=tmp_path / "database",
        )
    )
    assert control.start_admission(no_entry).allowed
    services.soc_connection.uninstall_soc()
    assert refused(ready) == "no_soc"
    control.edit_draft(ready, "plan", [LogicalEdit(("value",), "bad")])
    assert isinstance(control.start(ready), FormErrors), "Run names form errors first"
    control.edit_draft(ready, "plan", [LogicalEdit(("value",), 3)])
    board = white_noise(load_soccfg(), std_adc=1.0, seed=None, routes=((0, 0),))
    services.soc_connection.install_soc(board.soc, board.soccfg)
    assert control.start_admission(ready).allowed
    start_run(control, ready)
    assert control.start_admission(ready).reason == "tab_busy"
    harness.complete_segment()


@pytest.mark.parametrize("refusal", ["busy", "submit"])
def test_refused_start_keeps_the_last_run_and_newer_drafts(tmp_path, refusal):
    control, harness = make_control(tmp_path)
    tab = control.open("synthetic")
    run_id, _ = start_run(control, tab)
    harness.complete_segment()
    control.edit_draft(tab, "tunables", [LogicalEdit(("value",), 19)])
    if refusal == "busy":
        start_run(control, control.open("synthetic"))
    harness.background.fail_submit = refusal == "submit"
    with pytest.raises((OperationConflictError, OSError)):
        control.start(tab)
    assert control.form_state(tab, "tunables").input.data["value"] == 19
    status = control.status(run_id)
    assert status is not None and status.lifecycle == "done"
    if refusal == "busy":
        assert control.figures(run_id) == ("trend",)
        harness.complete_segment()


@pytest.mark.parametrize("after_run", [False, True])
def test_reset_forms_rebuilds_both_drafts_without_touching_run(tmp_path, after_run):
    run_id = ""
    control, harness = make_control(tmp_path, knobs_model=DeviceDefaults)
    device = _connect_bias(harness)
    if not after_run:
        harness.services.context.clear_context()
    tab = control.open("synthetic")
    control.edit_draft(tab, "plan", [LogicalEdit(("value",), 17)])
    control.edit_draft(tab, "tunables", [LogicalEdit(("value",), 19)])
    if after_run:
        reads_before_start = device.events.count("read")
        run_id, _ = start_run(control, tab)
        assert device.events.count("read") == reads_before_start
        harness.complete_segment()
        harness.complete_segment()  # Terminal device readback.
    device.set_value(0.75)
    reads = []
    device.before_read = lambda: reads.append("bias")

    control.reset_forms(tab)

    assert reads == ["bias"]
    assert control.form_state(tab, "plan").input.data["value"] == 3
    assert control.form_state(tab, "tunables").input.data["value"] == 75
    assert (control.form_env(tab, "plan").parameters is not None) == after_run
    if after_run:
        assert control.tunables(run_id).values == {"value": 19}


def test_reset_forms_keeps_both_drafts_if_second_default_fails(tmp_path):
    control, harness = make_control(tmp_path, knobs_model=DeviceDefaults)
    device = _connect_bias(harness)
    tab = control.open("synthetic")
    control.edit_draft(tab, "plan", [LogicalEdit(("value",), 17)])
    control.edit_draft(tab, "tunables", [LogicalEdit(("value",), 19)])
    old = control.form_env(tab, "plan")
    device.set_value(-0.5)

    with pytest.raises(ValueError, match="Synthetic default unavailable"):
        control.reset_forms(tab)

    assert control.form_env(tab, "plan") is old
    assert control.form_env(tab, "tunables") is old
    assert control.form_state(tab, "plan").input.data["value"] == 17
    assert control.form_state(tab, "tunables").input.data["value"] == 19


def test_busy_workflow_names_each_refused_tab_action(tmp_path):
    control, harness = make_control(tmp_path)
    tab = control.open("synthetic")
    start_run(control, tab)
    try:
        for action, command in (
            ("refresh sources", lambda: control.prepare_forms(tab)),
            ("reset defaults", lambda: control.reset_forms(tab)),
            ("set plot host", lambda: control.set_plot_host(tab, NonPresentingHost())),
        ):
            with pytest.raises(
                InvalidRunState, match=f"Cannot {action} while workflow"
            ):
                command()
    finally:
        harness.complete_segment()


@pytest.mark.parametrize("command", ["prepare_forms", "reset_forms"])
@pytest.mark.parametrize("blocked_by_workflow", [False, True])
def test_device_refusal_keeps_both_workflow_drafts(
    tmp_path, command, blocked_by_workflow
):
    control, harness = make_control(tmp_path)
    device = _connect_bias(harness)
    tab = control.open("synthetic")
    control.edit_draft(tab, "plan", [LogicalEdit(("value",), 17)])
    control.edit_draft(tab, "tunables", [LogicalEdit(("value",), 19)])
    old = control.form_env(tab, "plan")
    reads = device.events.count("read")
    if blocked_by_workflow:
        start_run(control, control.open("synthetic"))
        error_type = OperationConflictError
        reason = "device_busy"
        message = "workflow is active"
    else:
        device.read_failure = OSError("bias timed out")
        error_type = FailedPreconditionError
        reason = "device_read_failed"
        message = "Device 'bias' read failed: bias timed out"

    apply = control.prepare_forms if command == "prepare_forms" else control.reset_forms
    with pytest.raises(error_type, match=message) as refused:
        apply(tab)

    assert refused.value.reason_code == reason
    assert device.events.count("read") == reads + (not blocked_by_workflow)
    assert control.form_env(tab, "plan") is old
    assert control.form_env(tab, "tunables") is old
    assert control.form_state(tab, "plan").input.data["value"] == 17
    assert control.form_state(tab, "tunables").input.data["value"] == 19
    if blocked_by_workflow:
        harness.complete_segment()
        harness.complete_segment()


@pytest.mark.parametrize("form", ["plan", "tunables"])
def test_refused_draft_edit_keeps_and_announces_earlier_ones(tmp_path, form):
    control, _ = make_control(tmp_path)
    tab = control.open("synthetic")
    announced = []
    control.subscribe(
        lambda: announced.append(control.form_state(tab, form).input.data["value"])
    )
    values = [LogicalEdit(("value",), value) for value in (17, 18)]
    with pytest.raises(LogicalEditError, match=r"ops\[1\]"):
        control.edit_draft(
            tab, form, [values[0], LogicalEdit(("unknown",), 1), values[1]]
        )
    assert announced == [17]
