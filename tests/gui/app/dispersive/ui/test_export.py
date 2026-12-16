"""Visible path-first export, with a synthetic accepted tuning and Result entry."""

import os
from pathlib import Path

from zcu_tools.gui.app.dispersive.controller import Controller
from zcu_tools.gui.app.dispersive.state import DispersiveState
from zcu_tools.gui.app.dispersive.ui.main_window import MainWindow

from tests.gui._user_input import ComponentDriver

OUTPUT = "dispersive.output_path"
BROWSE = "dispersive.output_browse"
MESSAGE = "dispersive.export_message"
ENTRY = "analysis.export.entry_path"
QUBIT = "analysis.export.qubit"


def test_export_fields_gate_and_remember_optional_writeback(
    qapp, tmp_path, analysis_entry, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    evidence = Path(os.environ.get("DISPERSIVE_EXPORT_EVIDENCE", str(tmp_path)))
    ctrl = Controller(DispersiveState())
    ctrl.set_manual_fit(0.068, 5.35)
    window = MainWindow(ctrl)
    window.show()
    driver = ComponentDriver(window)
    output = tmp_path / "existing.json"
    output.write_text(
        '{"format":"zcu.dispersive","version":1,"params":{}}', encoding="utf-8"
    )
    try:
        assert driver.text_input(object_name=OUTPUT).text == ""
        assert driver.text_input(object_name=ENTRY).text == ""
        assert not driver.observe("Export").enabled
        assert "output path" in driver.observe(object_name=MESSAGE).text
        driver.screenshot(evidence / "01-empty.png")

        for action in ("Cancel", "Replace"):
            driver.click(object_name=BROWSE)
            chooser = driver.dialog("Save dispersive output")
            assert chooser.observe(object_name="lookInCombo").text == str(tmp_path)
            chooser.enter_text(
                value=output.name, object_name="fileNameEdit", commit=False
            )
            chooser.click("&Save")
            prompt = driver.dialog("Replace output?")
            driver.screenshot(evidence / f"02-{action.lower()}.png")
            prompt.click(action)
            assert driver.text_input(object_name=OUTPUT).text == (
                "" if action == "Cancel" else str(output)
            )

        driver.enter_text(value=str(analysis_entry.result_path), object_name=ENTRY)
        assert driver.observe(object_name=QUBIT).text == "Q2"
        driver.choose_option(value="", object_name=QUBIT)
        assert not driver.observe("Export").enabled
        assert "Select a qubit" in driver.observe(object_name=MESSAGE).text
        driver.screenshot(evidence / "03-entry-only.png")
        driver.choose_option(value="Q1", object_name=QUBIT)
        driver.click("Export")
        assert (
            "Component 'Q1' global: Updated ext.g, ext.bare_rf."
            in driver.observe(object_name=MESSAGE).text
        )
        assert driver.text_input(object_name=OUTPUT).text == str(output)
        assert driver.text_input(object_name=ENTRY).text == str(
            analysis_entry.result_path
        )
        assert driver.observe(object_name=QUBIT).text == "Q1"
        driver.screenshot(evidence / "04-exported.png")

        driver.enter_text(value="", object_name=ENTRY)
        assert not driver.observe("Export").enabled
        assert "Enter an entry" in driver.observe(object_name=MESSAGE).text
        driver.screenshot(evidence / "05-qubit-only.png")
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()
