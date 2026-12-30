"""The sweep title's right-click menu lists its four forms and switches the draft."""

from pathlib import Path

import pytest
from zcu_tools.cfg_model import ConfigBase, Range
from zcu_tools.gui.form import FormEnv, FormState
from zcu_tools.gui.form_adapter import Form
from zcu_tools.gui.widgets.form import FormEditor
from zcu_tools.program.v2.sweep import SweepCfg

from tests.gui._user_input import ComponentDriver

TITLE = "form.fold.sweep"
RANGE_EXPTS = "Start / Stop / Expts"
CENTER_EXPTS = "Center / Span / Expts"
RANGE_STEP = "Start / Stop / Step"
CENTER_STEP = "Center / Span / Step"


class SweepPlan(ConfigBase):
    sweep: SweepCfg
    other: float = 1


@pytest.fixture
def sweep_editor(qapp):
    env = FormEnv()
    form = Form(SweepPlan, {"sweep": Range(10.0, 4.0, 4)})
    editor = FormEditor(FormState(form.default_input(env)), env)
    editor.resize(720, 420)
    editor.show()
    qapp.processEvents()
    try:
        driver = ComponentDriver(editor)
        driver.click(object_name=TITLE)
        yield editor, driver
    finally:
        editor.close()
        editor.deleteLater()
        qapp.processEvents()


def text(driver: ComponentDriver, name: str) -> str:
    return driver.observe(object_name=f"form.input.sweep.{name}").text


def test_menu_lists_four_forms_checks_the_current_one_and_switches(
    sweep_editor, tmp_path: Path
):
    _, driver = sweep_editor
    labels = [RANGE_EXPTS, CENTER_EXPTS, RANGE_STEP, CENTER_STEP]
    shown = {
        RANGE_EXPTS: {"start": "10.0", "stop": "4.0", "n": "4"},
        CENTER_EXPTS: {"center": "7.0", "span": "-6.0", "n": "4"},
        RANGE_STEP: {"start": "10.0", "stop": "4.0", "step": "-2.0"},
        CENTER_STEP: {"center": "7.0", "span": "-6.0", "step": "-2.0"},
    }
    for index, label in enumerate([*labels, CENTER_STEP]):
        # The last round picks the checked entry again, which changes nothing.
        driver.invoke_context_action(object_name=TITLE, action=label)
        driver.screenshot(tmp_path / f"{index}-form.png")
        actions = driver.context_actions(
            object_name=TITLE, evidence=tmp_path / f"{index}-menu.png"
        )
        assert [item.text for item in actions] == labels
        assert [item.text for item in actions if item.checked] == [label]
        assert {name: text(driver, name) for name in shown[label]} == shown[label]


def test_switch_computes_expressions_and_drops_text_the_draft_never_accepted(
    sweep_editor, tmp_path: Path
):
    _, driver = sweep_editor
    driver.invoke_context_action(
        object_name="form.input.sweep.start", action="Expression"
    )
    driver.enter_text(object_name="form.input.sweep.start", value="5 + 5")
    driver.enter_text(object_name="form.input.sweep.stop", value="abc")
    driver.enter_text(object_name="form.input.other", value="unfinished")
    driver.screenshot(tmp_path / "01-unaccepted.png")
    driver.invoke_context_action(object_name=TITLE, action=CENTER_EXPTS)
    driver.screenshot(tmp_path / "02-center.png")
    assert (text(driver, "center"), text(driver, "span")) == ("7.0", "-6.0")
    assert driver.observe(object_name="form.input.other").text == "unfinished"
    driver.invoke_context_action(
        object_name="form.input.sweep.span", action="Expression"
    )
    driver.enter_text(object_name="form.input.sweep.span", value="1 / 0")
    driver.invoke_context_action(object_name=TITLE, action=RANGE_EXPTS)
    driver.screenshot(tmp_path / "03-empty-range.png")
    assert (text(driver, "start"), text(driver, "stop")) == ("", "")
    assert text(driver, "n") == "4"


def test_step_shows_the_scanned_end_beside_the_typed_one(sweep_editor, tmp_path: Path):
    _, driver = sweep_editor
    driver.enter_text(object_name="form.input.sweep.start", value="0")
    driver.enter_text(object_name="form.input.sweep.stop", value="10")
    driver.invoke_context_action(object_name=TITLE, action=RANGE_STEP)
    driver.enter_text(object_name="form.input.sweep.step", value="3")
    driver.screenshot(tmp_path / "01-range-step.png")
    assert text(driver, "stop") == "10.0"
    assert driver.observe(object_name="form.value.sweep.stop").text == "Effective: 9.0"
    driver.invoke_context_action(object_name=TITLE, action=CENTER_EXPTS)
    driver.screenshot(tmp_path / "02-center-expts.png")
    assert [text(driver, name) for name in ("center", "span", "n")] == [
        "4.5",
        "9.0",
        "4",
    ]


def test_readonly_menu_cannot_switch_or_drop_local_text(sweep_editor, tmp_path: Path):
    editor, driver = sweep_editor
    driver.enter_text(object_name="form.input.sweep.n", value="unfinished")
    editor.set_editing_enabled(enabled=False)
    actions = driver.context_actions(
        object_name=TITLE, evidence=tmp_path / "01-readonly-menu.png"
    )
    assert len(actions) == 4 and not any(item.enabled for item in actions)
    driver.invoke_context_action(object_name=TITLE, action=CENTER_EXPTS)
    driver.screenshot(tmp_path / "02-readonly-range.png")
    assert text(driver, "start") == "10.0"
    assert text(driver, "n") == "unfinished"
