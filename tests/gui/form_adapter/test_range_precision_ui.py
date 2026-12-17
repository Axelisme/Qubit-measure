"""Generated continuous-range fields display the author's endpoint precision."""

from pathlib import Path
from typing import Annotated

from qtpy.QtWidgets import QApplication
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.gui.form import FormEnv, FormState
from zcu_tools.gui.form_adapter import Form
from zcu_tools.gui.widgets.form import FormEditor
from zcu_tools.program.v2.sweep import RangeCfg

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
