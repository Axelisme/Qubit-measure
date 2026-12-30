"""The Ask page: a question appears, is answered and stays readable."""

from tests.gui.app.measure._workflow_window import WorkflowWindow


def _answer(ui: WorkflowWindow, text: str) -> str:
    """Send text as the answer; return the message shown under the forms."""
    ui.enter_text(object_name="workflow.answer", value=text)
    ui.click("Answer")
    return ui.text("workflow.message") or ""


def _exchange(ui: WorkflowWindow) -> tuple[str | None, str | None, bool]:
    """Read the answer field, its status and whether an answer can be sent."""
    can_answer = ui.observe("Answer").enabled
    return ui.text("workflow.answer"), ui.text("workflow.answer_status"), can_answer


def test_each_question_opens_its_page_until_a_run_without_questions(
    workflow_window: WorkflowWindow,
) -> None:
    ui = workflow_window
    ui.open("asking")
    assert ui.tabs("Plan").captions == ("Plan", "Tunables")
    ui.enter_value("2")
    ui.start("waiting")
    ui.wait_question(1)
    assert ui.tabs("Ask").current == "Ask"
    assert "authored evidence" in (ui.text("workflow.ask") or "")
    assert '"value"' in (ui.text("workflow.answer_schema") or "")
    assert _exchange(ui) == ("{}", "等待回答", True)
    ui.select_tab("Tunables")
    ui.switch_family()
    assert ui.text("workflow.badge") == "asking (1): 等待回答"
    ui.click(object_name="workflow.badge")
    assert ui.tabs("Ask").current == "Ask"

    assert "JSON" in _answer(ui, '{"value": ')
    assert "valid integer" in _answer(ui, '{"value": "bad"}')
    assert _exchange(ui) == ('{"value": "bad"}', "等待回答", True)

    # Answered from elsewhere while the user reads the plan: question 2 takes over.
    ui.select_tab("Plan")
    (tab,) = ui.control.tabs()
    assert tab.run_id is not None and tab.pending_question is not None
    request_id = tab.pending_question["request_id"]
    ui.control.answer(tab.run_id, {"value": 1}, request_id=request_id)
    ui.wait_question(2)
    assert ui.tabs("Ask").current == "Ask"
    assert _exchange(ui) == ("{}", "等待回答", True)

    assert _answer(ui, '{"value":17}') == ""
    ui.wait("done")
    assert '"point": 2' in (ui.text("workflow.ask") or "")
    # The accepted answer is shown, not the text that was typed.
    assert _exchange(ui) == ('{"value": 17}', "已回答", False)

    ui.select_tab("Plan")
    ui.enter_value("0")
    ui.start("done")
    assert ui.tabs("Plan").captions == ("Plan", "Tunables")
    assert ui.text("workflow.ask") is None
