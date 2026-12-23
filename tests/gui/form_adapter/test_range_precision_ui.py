"""Range and log-sweep fields display the author's endpoint precision and errors."""

from pathlib import Path
from typing import Annotated

import pytest
from qtpy.QtWidgets import QApplication
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.gui.form import FormEnv, FormErrors, FormState
from zcu_tools.gui.form_adapter import Form
from zcu_tools.gui.widgets.form import FormEditor, FormHostFeedback
from zcu_tools.program.v2.sweep import LogSweepCfg, RangeCfg

from tests.gui._user_input import ComponentDriver


class SearchPlan(ConfigBase):
    bounds: Annotated[RangeCfg, FieldMeta(label="Search bounds", decimals=3)]


def test_range_editor_rounds_the_displayed_endpoint_text(
    qapp: QApplication, tmp_path: Path
) -> None:
    env = FormEnv()
    form = Form(SearchPlan, {"bounds": {"start": 0.12345, "stop": 0.98765}})
    editor = FormEditor(FormState(form.default_input(env)), env)
    editor.resize(560, 300)
    editor.show()
    qapp.processEvents()
    driver = ComponentDriver(editor)
    try:
        driver.click(object_name="form.fold.bounds")
        driver.screenshot(tmp_path / "01-expanded-bounds.png")
        start = driver.observe(object_name="form.input.bounds.start")
        stop = driver.observe(object_name="form.input.bounds.stop")
        assert start.fully_visible and start.text == "0.123"
        assert stop.fully_visible and stop.text == "0.988"
    finally:
        editor.close()
        editor.deleteLater()
        qapp.processEvents()


class WindowScan(ConfigBase):
    window: Annotated[
        LogSweepCfg, FieldMeta(label="Window (log)", unit="µs", decimals=3)
    ]


def test_log_sweep_editor_reports_zero_endpoint_until_corrected(
    qapp: QApplication, tmp_path: Path
) -> None:
    env = FormEnv()
    form = Form(WindowScan, {"window": {"start": 0.12345, "stop": 8.0, "expts": 31}})
    state = FormState(form.default_input(env))

    def cfg_errors() -> FormErrors | None:
        value = state.result(env)
        cfg = value if isinstance(value, FormErrors) else form.to_cfg(value, env)
        return cfg if isinstance(cfg, FormErrors) else None

    editor = FormEditor(
        state,
        env,
        feedback=FormHostFeedback(
            validation_errors=cfg_errors, report_rejection=pytest.fail
        ),
    )
    editor.resize(560, 300)
    editor.show()
    qapp.processEvents()
    driver = ComponentDriver(editor)
    start = "form.input.window.start"
    problem = "form.error.summary"
    try:
        driver.click(object_name="form.fold.window")
        driver.screenshot(tmp_path / "01-expanded-window.png")
        assert driver.observe(object_name=start).text == "0.123"
        assert driver.observe(object_name="form.input.window.expts").fully_visible
        assert not driver.observe(object_name=problem).visible
        driver.enter_text(object_name=start, value="0")
        driver.screenshot(tmp_path / "02-zero-start.png")
        error = driver.observe(object_name=problem)
        assert error.visible and "nonzero and have the same sign" in error.text
        driver.enter_text(object_name=start, value="0.5")
        driver.screenshot(tmp_path / "03-corrected.png")
        assert not driver.observe(object_name=problem).visible
    finally:
        editor.close()
        editor.deleteLater()
        qapp.processEvents()
