"""Display working units in the Writeback ledger and scalar editor."""

import json
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from qtpy.QtCore import QCoreApplication, QEvent
from qtpy.QtWidgets import QApplication
from zcu_tools.gui.app.measure.adapter import AdapterCapabilities, AdapterGuide
from zcu_tools.gui.app.measure.ui.exp_tab_widget import ExpTabWidget
from zcu_tools.gui.app.measure.writeback import (
    ParameterWriteback,
    WritebackItem,
    WritebackValues,
)
from zcu_tools.gui.app.measure.writeback.widget import WritebackWidget

from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._form_fakes import configure_form_lookup


@pytest.mark.parametrize(
    "caption", ["Analysis", "Post-Analysis"], ids=["analysis", "post_analysis"]
)
def test_static_units_display_once_after_stderr_without_converting_values(
    qapp: QApplication, tmp_path: Path, caption: str
) -> None:
    rows = [
        ("Q1.duration", 0.125, 0.25, 0.015, "us"),
        ("Q1.delay", None, 0.4, None, "us"),
        ("Q1.optional_duration", 0.5, None, None, "us"),
        ("Q1.frequency", 19.8, 20.09, 0.18, "MHz"),
        ("general.ext.value", 7.0, 9.0, None, None),
    ]
    items: list[WritebackItem] = []
    facts: dict[str, WritebackValues] = {}
    for path, current, proposed, stderr, unit in rows:
        item = ParameterWriteback(path, path, proposed_value=proposed, stderr=stderr)
        item.session_id = path
        items.append(item)
        facts[path] = WritebackValues(path, current, proposed, unit)

    ctrl = MagicMock()
    configure_form_lookup(ctrl)
    ctrl.get_left_panel_width.return_value = 650
    ctrl.progress_control.attach_progress.return_value = lambda: None
    ctrl.progress_control.progress_bars.return_value = []
    ctrl.tab_control.get_tab_adapter_name.return_value = "synthetic"
    ctrl.get_adapter_guide.return_value = AdapterGuide(markdown="", resource_dir=None)
    ctrl.writeback_control.get_writeback_applied_for_pane.return_value = {}
    ctrl.writeback_control.get_writeback_values_for_pane.return_value = facts
    tab = ExpTabWidget("captured", ctrl, AdapterCapabilities(post_analysis=True))
    try:
        tab.update_writeback_items(items)
        tab.update_post_writeback_items(items)
        tab.resize(790, 690)
        tab.show()
        driver = ComponentDriver(tab)
        driver.select_tab(caption)
        assert driver.tabs(caption).current == caption
        evidence = Path(os.environ.get("WRITEBACK_UNIT_EVIDENCE", str(tmp_path)))
        snapshot = driver.visible()
        driver.screenshot(evidence / f"{caption.lower()}.png")
        observed = {
            name: [
                (widget.text, widget.tooltip)
                for widget in snapshot.widgets
                if widget.object_name == name
            ]
            for name in ("writebackCurrent", "writebackProposed")
        }
        (evidence / f"{caption.lower()}.json").write_text(
            json.dumps(observed, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        assert observed["writebackCurrent"] == [
            (text, text) for text in ("0.125 µs", "—", "0.5 µs", "19.8 MHz", "7.0")
        ]
        assert observed["writebackProposed"] == [
            (text, text)
            for text in ("0.25 ± 0.015 µs", "0.4 µs", "None", "20.09 ± 0.18 MHz", "9.0")
        ]
    finally:
        tab.detach()
        tab.close()
        tab.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        qapp.processEvents()


def test_scalar_duration_editor_displays_microseconds_without_converting_input(
    qapp: QApplication, tmp_path: Path
) -> None:
    item = ParameterWriteback("Q1.duration", "Duration", 0.25, stderr=0.015)
    item.session_id = "param-1"
    facts = WritebackValues("Q1.duration", 0.125, 0.25, "us")
    ctrl = MagicMock()
    ctrl.writeback_control.get_writeback_applied_for_pane.return_value = {}
    ctrl.writeback_control.get_writeback_values_for_pane.side_effect = (
        lambda *_args, **_kwargs: {
            item.session_id: WritebackValues(
                facts.actual_path, facts.current, item.proposed_value, facts.unit
            )
        }
    )
    widget = WritebackWidget(ctrl, tab_id="captured", pane="analysis")
    try:
        widget.populate([item], {item.session_id: facts})
        widget.resize(620, 320)
        widget.show()
        driver = ComponentDriver(widget)
        driver.click("Edit")
        dialog = driver.dialog("Edit value — Q1.duration")
        evidence = Path(os.environ.get("WRITEBACK_UNIT_EVIDENCE", str(tmp_path)))
        dialog.screenshot(evidence / "scalar-editor.png")
        texts = [w.text for w in dialog.visible().widgets if w.text]
        (evidence / "scalar-editor.json").write_text(
            json.dumps(texts, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        assert dialog.observe(object_name="writebackCurrentReadonly").text == "0.125 µs"
        assert dialog.text_input(object_name="writebackValue").text == "0.25"
        assert "µs" in texts
        assert "± 0.015 µs (fit stderr)" in texts

        dialog.enter_text(value="0.375 us", object_name="writebackValue", commit=False)
        dialog.screenshot(evidence / "scalar-editor-input.png")
        assert dialog.text_input(object_name="writebackValue").text == "0.375 us"
        assert dialog.observe("Save").enabled
        dialog.click("Save")
        driver.screenshot(evidence / "scalar-editor-saved.png")
        assert not driver.dialogs()
        assert (
            driver.observe(object_name="writebackProposed").text == "0.375 ± 0.015 µs"
        )
    finally:
        widget.detach()
        widget.close()
        widget.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        qapp.processEvents()
