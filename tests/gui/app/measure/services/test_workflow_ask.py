"""A question and its run hold the board until the owner delivers the ending."""

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from zcu_tools.experiment.workflows import QuestionMismatch, RunMismatch
from zcu_tools.gui.app.measure.services.workflow_control import WorkflowControlFacet
from zcu_tools.gui.session.ports import OperationConflictError

from tests._filesystem import DIRECTORY_OPEN_ERROR
from tests.gui.app.measure._workflow_ask import asking, prepare_session

from ._workflow_harness import StartHarness, run_tab, start_asking


@pytest.fixture
def asked(tmp_path: Path) -> Iterator[SimpleNamespace]:
    """A run waiting at its only question. Clear cleanup to hold the author's end."""
    harness = StartHarness()
    prepare_session(harness.services, tmp_path)
    cleanup, ending = Event(), Event()
    cleanup.set()

    def on_finish() -> None:
        ending.set()
        assert cleanup.wait(30)

    control = WorkflowControlFacet(harness.state, harness.services)
    control.configure((asking(on_finish),))
    tab, other = control.open("asking"), control.open("asking")
    run_id, token = start_asking(harness, control, tab)

    def held() -> bool:
        """Read whether the run still owns its operation, tab and board."""
        with pytest.raises(OperationConflictError):
            control.start(other)
        unsettled = harness.handles.outcome(token) is None
        return unsettled and not control.close(tab)

    yield SimpleNamespace(
        harness=harness,
        control=control,
        tab=tab,
        run_id=run_id,
        token=token,
        held=held,
        cleanup=cleanup,
        ending=ending,
    )
    cleanup.set()
    if harness.background.worker is not None:
        control.stop(run_id)
        harness.finish_worker()


def test_only_a_valid_answer_ends_the_question_and_delivery_frees_the_board(
    asked,
) -> None:
    control, run_id = asked.control, asked.run_id
    question = run_tab(control, run_id).pending_question
    request_id = question["request_id"]
    for error, run, answer, request in (
        (RunMismatch, "stale", {"value": 8}, request_id),
        (QuestionMismatch, run_id, {"value": 8}, "stale"),
        (ValidationError, run_id, {"value": "bad"}, request_id),
    ):
        with pytest.raises(error):
            control.answer(run, answer, request_id=request)
        assert run_tab(control, run_id).pending_question == question
        assert asked.held()

    assert control.answer(run_id, {"value": 8}, request_id=request_id) == asked.token
    asked.harness.wait_for(
        asked.harness.background.completed.is_set, label="answered worker return"
    )
    assert asked.held(), "The author returned, but the owner has not delivered it"
    exchange = run_tab(control, run_id).last_exchange
    assert (exchange.state, exchange.answer) == ("answered", {"value": 8})
    with pytest.raises(QuestionMismatch):
        control.answer(run_id, {"value": 9}, request_id=request_id)

    asked.harness.finish_worker()
    assert asked.harness.handles.outcome(asked.token).status == "finished"
    assert control.records(run_id)[0].encoded_record.value == {"value": 8}
    assert control.close(asked.tab)


@contextmanager
def _failing_journal(root: Path) -> Generator[None]:
    """Make journal appends fail at the filesystem boundary, then restore it."""
    journal = next(root.rglob("journal.jsonl"))
    contents = journal.read_bytes()
    journal.unlink()
    journal.mkdir()
    try:
        yield
    finally:
        journal.rmdir()
        journal.write_bytes(contents)


@pytest.mark.parametrize("ending", ["cancelled", "failed"])
def test_stop_holds_the_board_until_the_author_has_cleaned_up(
    asked, tmp_path, ending
) -> None:
    control, run_id = asked.control, asked.run_id
    asked.cleanup.clear()
    if ending == "failed":
        with _failing_journal(tmp_path), pytest.raises(DIRECTORY_OPEN_ERROR):
            control.stop(run_id)
    else:
        assert control.stop(run_id).lifecycle == "stopping"
    assert asked.ending.wait(5), "Stop must reach the author even if its record failed"
    assert asked.held()

    asked.cleanup.set()
    asked.harness.finish_worker()
    assert run_tab(control, run_id).status.lifecycle == ending
    assert asked.harness.handles.outcome(asked.token).status == ending
    assert run_tab(control, run_id).last_exchange.state == "cancelled"
    assert control.close(asked.tab)
