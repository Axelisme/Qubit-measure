"""What a workflow tab promises without a window: sources, drafts and ownership."""

from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import JsonValue
from zcu_tools.experiment.metadata import RunSnapshot
from zcu_tools.experiment.workflows import (
    Actor,
    InvalidRunState,
    Live,
    RunMismatch,
    WorkflowEnv,
    workflow,
)
from zcu_tools.gui.app.measure.services.workflow_control import WorkflowControlFacet
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.form import FormEnv, FormErrors
from zcu_tools.gui.form_adapter import LogicalEdit
from zcu_tools.gui.session.context_types import CommandOrigin, PointCreateRequest
from zcu_tools.gui.session.ports import OperationConflictError
from zcu_tools.plotting.plots import NonPresentingHost

from tests.device._snapshot_fakes import SnapshotDevice
from tests.gui.app.measure._workflow_ask import (
    Native,
    Values,
    asking,
    connect_board,
    open_entry,
    prepare_session,
    registration,
)

from ._workflow_harness import StartHarness, asking_run, run_tab, start_run


class DeviceDefaults(Values):
    """Tunables that start from the bias device, which must not be negative."""

    @classmethod
    def defaults(cls, env: FormEnv) -> dict[str, JsonValue]:
        if "bias" not in env.devices:
            return super().defaults(env)
        value = float(env.devices["bias"].model_dump()["value"])
        if value < 0:
            raise ValueError("Synthetic default unavailable")
        return {"value": round(value * 100)}


@workflow("quick", "Plot and commit both drafts")
async def quick(env: WorkflowEnv[None], plan: Native, tun: Live[Native]) -> None:
    env.plots.subplots(num="trend")
    env.commit(Native(value=100 * plan.value + tun.current.value))


@pytest.fixture
def harness(tmp_path: Path) -> StartHarness:
    harness = StartHarness()
    prepare_session(harness.services, tmp_path)
    return harness


def _host(
    harness: StartHarness,
    on_start: Callable[[FormEnv, RunSnapshot], None] = lambda env, snapshot: None,
) -> WorkflowControlFacet:
    control = WorkflowControlFacet(harness.state, harness.services)
    control.configure(
        (registration(quick, knobs_model=DeviceDefaults, on_start=on_start),)
    )
    return control


def _connect_bias(harness: StartHarness) -> SnapshotDevice:
    device = SnapshotDevice()
    device.set_value(0.25)
    harness.devices.register_device("bias", device)
    harness.services.device.publish_initial_devices()
    return device


def _edit(control: WorkflowControlFacet, tab: str, plan: int, tunables: int) -> None:
    control.edit_draft(tab, "plan", [LogicalEdit(("value",), plan)])
    control.edit_draft(tab, "tunables", [LogicalEdit(("value",), tunables)])


def _drafts(control: WorkflowControlFacet, tab: str) -> tuple[object, object]:
    plan, tunables = (
        control.form_state(tab, "plan"),
        control.form_state(tab, "tunables"),
    )
    return plan.input.data["value"], tunables.input.data["value"]


def _new_point(harness: StartHarness, label: str) -> None:
    origin = CommandOrigin("gui")
    harness.services.context.new_point(PointCreateRequest(label, "", origin))
    harness.services.context.use_point(label)


def _lifecycle(control: WorkflowControlFacet, run_id: str) -> str:
    return run_tab(control, run_id).status.lifecycle


def test_start_runs_both_drafts_with_the_sources_the_tab_holds(harness) -> None:
    seen: list[RunSnapshot] = []

    def on_start(env: FormEnv, snapshot: RunSnapshot) -> None:
        # A plan that appends samples needs the point the run records.
        assert env.parameters is not None
        assert env.parameters.capture_storage().point == snapshot.point
        seen.append(snapshot)

    control = _host(harness, on_start)
    context = harness.services.context
    roles = {"drive": "Q1", "participants": ["Q2", "Q1"]}
    context.apply_aliases(roles, point="source")
    tab = control.open("quick")
    _edit(control, tab, 5, 11)
    _new_point(harness, "next")
    context.apply_aliases({"drive": "Q3"}, point="next")

    run_id, _ = start_run(control, tab)
    harness.complete_segment()

    assert seen == [RunSnapshot(entry_name="synthetic", point="source", roles=roles)]
    (record,) = control.records(run_id)
    assert record.encoded_record.value == {"value": 511}
    assert control.figures(run_id) == ("trend",)
    with pytest.raises(RunMismatch):
        control.stop("not-this-run")


def test_start_reports_its_first_blocker_in_the_order_run_uses(
    harness, tmp_path
) -> None:
    services = harness.services
    services.context.clear_context()
    services.soc_connection.uninstall_soc()
    control = _host(harness)
    tab = control.open("quick")
    control.edit_draft(tab, "plan", [LogicalEdit(("value",), "bad")])

    def refused() -> str | None:
        decision = control.start_admission(tab)
        with pytest.raises(FailedPreconditionError) as start:
            control.start(tab)
        assert (start.value.reason_code, str(start.value)) == (
            decision.reason,
            decision.message,
        )
        return decision.reason

    control.prepare_forms(tab)  # Refresh itself needs no entry.
    assert refused() == "no_active_context"
    open_entry(services, tmp_path)
    assert isinstance(control.start(tab), FormErrors), "Form errors precede the board"
    control.edit_draft(tab, "plan", [LogicalEdit(("value",), 2)])
    assert refused() == "no_soc"
    connect_board(services)
    assert control.start_admission(tab).allowed

    run_id, _ = start_run(control, tab)
    assert control.start_admission(tab).reason == "tab_busy"
    harness.complete_segment()
    # The tab was opened without a point, so its run uses the one open now.
    assert list((tmp_path / "database/synthetic").rglob(f"*{run_id}*"))


def test_an_ended_script_keeps_its_tab_until_the_owner_releases_it(harness) -> None:
    control = _host(harness)
    tab, other = control.open("quick"), control.open("quick")
    run_id, _ = start_run(control, tab)
    harness.background.execute()

    assert _lifecycle(control, run_id) == "finishing"
    for command in (
        lambda: control.start(tab),
        lambda: control.apply_tunables(run_id, (), actor=Actor("agent", "test")),
        lambda: control.prepare_forms(tab),
        lambda: control.reset_forms(tab),
        lambda: control.set_plot_host(tab, NonPresentingHost()),
    ):
        with pytest.raises(InvalidRunState, match="while workflow is finishing"):
            command()
    with pytest.raises(OperationConflictError):
        control.start(other)
    assert not control.close(tab)

    harness.background.deliver()
    assert _lifecycle(control, run_id) == "done"
    assert control.close(tab)
    replacement, _ = start_run(control, other)
    harness.complete_segment()
    assert _lifecycle(control, replacement) == "done"


@pytest.mark.parametrize("refusal", ["busy", "submit"])
def test_a_refused_start_keeps_the_last_run_and_newer_drafts(harness, refusal) -> None:
    control = _host(harness)
    tab = control.open("quick")
    run_id, _ = start_run(control, tab)
    harness.complete_segment()
    _edit(control, tab, 17, 19)
    if refusal == "busy":
        start_run(control, control.open("quick"))
    harness.background.fail_submit = refusal == "submit"

    with pytest.raises((OperationConflictError, OSError)):
        control.start(tab)

    assert _drafts(control, tab) == (17, 19)
    assert _lifecycle(control, run_id) == "done" and control.records(run_id)
    if refusal == "busy":
        assert control.figures(run_id) == ("trend",)
        harness.complete_segment()


@pytest.mark.parametrize(
    ("command", "drafts"), [("prepare_forms", (17, 19)), ("reset_forms", (1, 75))]
)
def test_refresh_and_defaults_reread_the_sources_after_a_run(
    harness, command, drafts
) -> None:
    device = _connect_bias(harness)
    control = _host(harness)
    tab = control.open("quick")
    run_id, _ = start_run(control, tab)
    harness.complete_segment()
    harness.complete_segment()  # Terminal device readback.
    _edit(control, tab, 17, 19)
    _new_point(harness, "next")
    device.set_value(0.75)
    reads = device.events.count("read")

    getattr(control, command)(tab)

    assert device.events.count("read") == reads + 1
    late = [LogicalEdit(("value",), 3)]
    with pytest.raises(InvalidRunState):
        control.apply_tunables(run_id, late, actor=Actor("agent", "test"))
    assert _drafts(control, tab) == drafts, "The ended run cannot reach them"
    env = control.form_env(tab, "tunables")
    assert env.parameters is not None
    assert env.parameters.capture_storage().point == "next"
    assert env.devices["bias"].model_dump()["value"] == 0.75
    assert _lifecycle(control, run_id) == "done"


@pytest.mark.parametrize(
    ("command", "failure", "reason"),
    [
        ("prepare_forms", "busy", "workflow is active"),
        ("prepare_forms", "read", "Device 'bias' read failed: bias timed out"),
        ("reset_forms", "busy", "workflow is active"),
        ("reset_forms", "read", "Device 'bias' read failed: bias timed out"),
        ("reset_forms", "default", "Synthetic default unavailable"),
    ],
)
def test_a_failed_refresh_or_defaults_changes_neither_draft(
    harness, command, failure, reason
) -> None:
    device = _connect_bias(harness)
    control = _host(harness)
    tab = control.open("quick")
    _edit(control, tab, 17, 19)
    held = control.form_env(tab, "plan")
    if failure == "busy":
        start_run(control, control.open("quick"))
    elif failure == "read":
        device.read_failure = OSError("bias timed out")
    else:
        device.set_value(-0.5)

    with pytest.raises(Exception, match=reason):
        getattr(control, command)(tab)

    assert _drafts(control, tab) == (17, 19)
    assert control.form_env(tab, "plan") is held
    if failure == "busy":
        harness.complete_segment()


@pytest.mark.parametrize("ending", ["done", "failed", "cancelled"])
def test_devices_are_read_back_only_after_the_board_is_free(harness, ending) -> None:
    device = _connect_bias(harness)

    def on_finish() -> None:
        device.set_value(0.75)
        if ending == "failed":
            raise OSError("workflow failed after device write")

    control = WorkflowControlFacet(harness.state, harness.services)
    control.configure((asking(on_finish),))
    board_held: list[bool] = []
    with asking_run(harness, control, control.open("asking")) as (run_id, _):
        if ending == "cancelled":
            control.stop(run_id)
        else:
            question = run_tab(control, run_id).pending_question
            control.answer(run_id, {"value": 1}, request_id=question["request_id"])
        reads = device.events.count("read")
        harness.background.on_submit = lambda: board_held.append(
            harness.gate.has_active("workflow")
        )
        harness.finish_worker()

    ended = run_tab(control, run_id)
    assert ended.status.lifecycle == ending
    assert device.events.count("read") == reads, "The owner only schedules the read"
    harness.complete_segment()
    assert board_held == [False]
    assert harness.services.device.get_cached_device_value("bias") == 0.75
    assert run_tab(control, run_id) == ended
