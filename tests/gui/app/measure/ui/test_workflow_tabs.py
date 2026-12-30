"""Workflow tabs in the main window: which run is where, and what it lets you do."""

from collections.abc import Callable, Iterator
from pathlib import Path
from threading import Event

import pytest
from zcu_tools.experiment.workflows import Live, WorkflowEnv, workflow
from zcu_tools.gui.app.measure.services.workflow_control import WorkflowControlFacet

from tests.gui._qt_waits import qt_until
from tests.gui.app.measure._workflow_ask import Choose, Native, asking, registration
from tests.gui.app.measure._workflow_window import WorkflowWindow


def test_same_name_tabs_are_numbered_and_keep_their_own_drafts(
    workflow_window: WorkflowWindow,
) -> None:
    ui = workflow_window
    ui.open("asking")
    ui.enter_value("7")
    ui.control.open("asking")  # A remote client's tab is shown as well.
    assert ui.tabs("asking (2)").captions == ("asking (1)", "asking (2)")
    assert ui.tabs("asking (2)").current == "asking (2)"
    assert ui.value() == "1"
    ui.select_tab("asking (1)")
    assert ui.value() == "7"
    ui.click_tooltip("Close asking (1)")
    ui.open("asking")
    assert ui.tabs("asking (3)").captions == ("asking (2)", "asking (3)")

    assert ui.switch_family() == "Experiment tabs"
    assert ui.text("workflow.status") is None
    assert ui.observe(object_name="empty_tabs_hint").visible
    assert ui.switch_family() == "Workflow tabs"
    assert ui.text("workflow.status") == "idle"


@pytest.fixture
def held_ending(workflow_window: WorkflowWindow) -> Iterator[Event]:
    """Offer an asking workflow whose author cannot end before the event is set."""
    release = Event()

    def on_finish() -> None:
        assert release.wait(30)

    workflow_window.control.configure((asking(on_finish),))
    yield release
    release.set()


def test_a_running_tab_locks_its_plan_and_applies_or_discards_tunables(
    workflow_window: WorkflowWindow,
) -> None:
    ui = workflow_window
    ui.open("timed")
    assert ui.commands() == {"Refresh": True, "Defaults": True, "Start": True}
    ui.start("running")
    assert ui.commands() == {"Stop": True}
    ui.enter_value("7")
    assert ui.value() == "1", "The plan of a running workflow cannot change"

    ui.select_tab("Tunables")
    assert not ui.observe("Discard").enabled
    ui.enter_value("5")
    ui.click("Apply")
    assert ui.text("workflow.message") == "Applied revision 1"
    assert not ui.observe("Discard").enabled
    for unsent in ("6", "not-a-number"):
        ui.enter_value(unsent)
        ui.click("Discard")
        assert ui.value() == "5"


def test_a_stopping_tab_locks_everything_until_its_author_has_ended(
    workflow_window: WorkflowWindow, held_ending: Event
) -> None:
    ui = workflow_window
    ui.open("asking")
    ui.start("waiting")
    ui.select_tab("Tunables")
    ui.enter_value("5")
    ui.click("Stop")
    ui.wait("stopping")
    for form, kept in (("Plan", "1"), ("Tunables", "5")):
        ui.select_tab(form)
        ui.enter_value("6")
        assert ui.value() == kept
    assert not ui.observe("Apply").enabled
    assert not ui.observe("Discard").enabled
    assert ui.commands() == {"Stop": True}
    ui.click_tooltip("Close asking (1)")
    assert ui.text("workflow.status") == "stopping"

    held_ending.set()
    ui.wait("cancelled")
    assert ui.commands() == {"Refresh": True, "Defaults": True, "Start": True}
    ui.click_tooltip("Close asking (1)")
    assert ui.text("workflow.status") is None


def test_other_tabs_wait_for_the_running_one_and_the_badge_leads_back(
    workflow_window: WorkflowWindow,
) -> None:
    ui = workflow_window
    ui.open("timed")
    ui.start("running")
    ui.open("timed")
    ui.enter_value("7")
    assert ui.value() == "7"
    assert ui.commands() == {"Refresh": True, "Defaults": True, "Start": False}
    assert ui.observe("Start").tooltip == "Another tab is running"
    ui.switch_family()
    ui.open("experiment")
    run = ui.observe("Run")
    assert (run.enabled, run.tooltip) == (False, "Another tab is running")
    assert ui.text("workflow.badge") == "timed (1): running"

    ui.click(object_name="workflow.badge")
    assert ui.tabs("timed (1)").current == "timed (1)"
    ui.click("Stop")
    ui.wait("cancelled")
    assert ui.text("workflow.badge") is None
    ui.select_tab("timed (2)")
    assert ui.commands()["Start"]


def test_stop_works_under_remote_control_and_takes_control_back(
    workflow_window: WorkflowWindow, held_ending: Event
) -> None:
    ui = workflow_window
    ui.open("asking")
    ui.start("waiting")
    ui.wait_question(1)
    ui.ctrl.control_identity.connect("client", "agent", "owner")
    assert ui.text("control_indicator") == "Remote · agent · online"
    assert ui.commands() == {"Stop": True}
    assert not ui.observe("Answer").enabled
    ui.select_tab("Tunables")
    assert not ui.observe("Apply").enabled
    assert ui.text_input(object_name="form.input.value").read_only

    ui.click("Stop")
    assert ui.text("control_indicator") == "Local locked"
    held_ending.set()
    ui.wait("cancelled")
    ui.select_tab("Ask")
    assert ui.text("workflow.answer_status") == "提問已取消"
    assert not ui.observe("Answer").enabled
    assert ui.commands()["Start"]


def test_live_paths_show_one_line_per_branch(workflow_window: WorkflowWindow) -> None:
    ui = workflow_window
    ui.open("timed")
    assert ui.text("workflow.live_paths") is None
    ui.start("running")
    branches = ("left#1", "right#1", "operation#1")
    qt_until(
        lambda: (
            ui.text("workflow.live_paths")
            == "\n".join(f"workflow:timed/{branch}" for branch in branches)
        ),
        label="every branch on its own line",
    )
    ui.click("Stop")
    ui.wait("cancelled")
    assert ui.text("workflow.live_paths") == "workflow:timed"


def test_a_failure_stays_on_screen_until_the_next_start(
    workflow_window: WorkflowWindow, tmp_path: Path
) -> None:
    @workflow("endings", "Fail, finish, then wait at a question")
    async def endings(env: WorkflowEnv[None], plan: Native, tun: Live[Native]) -> None:
        if plan.value == 1:
            await env.ask(Choose())
            raise ValueError("Q1 line not found between 4.1 and 4.3 GHz")
        if plan.value == 3:
            await env.ask(Choose())

    ui = workflow_window
    ui.control.configure((registration(endings),))
    ui.open("endings")
    # A file where the run directory belongs makes the run fail before its author.
    blocked = tmp_path / "result/synthetic/workflows"
    blocked.touch()
    ui.click("Start")
    qt_until(
        lambda: "workflows" in (ui.text("workflow.message") or ""),
        label="reason the run could not begin",
    )
    blocked.unlink()
    ui.start("waiting")
    ui.wait_question(1)
    assert not ui.text("workflow.message")
    ui.enter_text(object_name="workflow.answer", value="[]")
    ui.click("Answer")
    assert "JSON object" in (ui.text("workflow.message") or "")
    (tab,) = ui.control.tabs()
    assert tab.run_id is not None and tab.pending_question is not None
    # An answer from elsewhere ends the run; its failure replaces the answer error.
    request_id = tab.pending_question["request_id"]
    ui.control.answer(tab.run_id, {"value": 1}, request_id=request_id)
    ui.wait("failed")
    reason = "ValueError: Q1 line not found between 4.1 and 4.3 GHz"
    assert ui.text("workflow.message") == reason
    ui.click("Refresh")
    ui.click("Defaults")
    ui.dialog("Reset config").click("&Yes")
    assert ui.text("workflow.message") == reason

    ui.select_tab("Plan")
    ui.enter_value("2")
    ui.start("done")
    assert not ui.text("workflow.message")
    ui.enter_value("3")
    ui.start("waiting")
    ui.click("Stop")
    ui.wait("cancelled")
    assert not ui.text("workflow.message")


def _log_unsubscribes(monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], list[bool]]:
    """Log each view's unsubscribe; fail the coming ones the second list marks."""
    log: list[str] = []
    failing: list[bool] = []
    subscribe = WorkflowControlFacet.subscribe

    def logged(
        control: WorkflowControlFacet, listener: Callable[[], None]
    ) -> Callable[[], None]:
        unsubscribe = subscribe(control, listener)

        def release() -> None:
            if failing and failing.pop(0):
                log.append("failed")
                raise RuntimeError("subscription release failed")
            unsubscribe()
            log.append("released")

        return release

    monkeypatch.setattr(WorkflowControlFacet, "subscribe", logged)
    return log, failing


def test_a_failed_cleanup_is_retried_without_repeating_the_finished_ones(
    workflow_window: WorkflowWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    ui = workflow_window
    log, failing = _log_unsubscribes(monkeypatch)
    ui.open("timed")
    failing.append(True)
    ui.click_tooltip("Close timed (1)")
    assert ui.control.tabs() == ()
    assert ui.tabs("timed (1)").captions == ("timed (1)",), "Kept for another try"
    ui.click_tooltip("Close timed (1)")
    assert ui.text("workflow.status") is None
    assert log == ["failed", "released"]

    ui.open("timed")
    ui.open("timed")
    failing.extend((False, True))
    destroyed = Event()
    ui.window.destroyed.connect(destroyed.set)
    with pytest.raises(RuntimeError, match="subscription release failed"):
        ui.window.dispose()
    assert not destroyed.is_set()
    ui.window.dispose()
    assert destroyed.is_set()
    assert log[2:] == ["released", "failed", "released"]
