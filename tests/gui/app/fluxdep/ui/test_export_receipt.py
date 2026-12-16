"""J4 predictor export through visible controls, with Search inputs locked."""

from dataclasses import replace
from pathlib import Path

import pytest
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.ui.analyze_panel import AnalyzePanelWidget

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._export import aligned_export_state

PATH = "fluxdep.fit.predictor_path"
EXPORT = "fluxdep.fit.export_params"
MESSAGE = "fluxdep.fit.export_message"
BROWSE = "fluxdep.fit.predictor_browse"


def _choose_existing_predictor(
    driver: ComponentDriver, path: Path, evidence: Path
) -> None:
    for action in ("Cancel", "Replace"):
        driver.click(object_name=BROWSE)
        chooser = driver.dialog("Save predictor")
        assert chooser.observe(object_name="lookInCombo").text == str(path.parent)
        chooser.enter_text(value=path.name, object_name="fileNameEdit", commit=False)
        chooser.click("&Save")
        prompt = driver.dialog("Replace predictor?")
        if action == "Cancel":
            assert path.read_text() == "old predictor"
            driver.screenshot(evidence / "02-confirm-overwrite.png")
        prompt.click(action)
        if action == "Cancel":
            assert driver.observe(object_name=PATH).text == ""


def test_predictor_export_when_search_inputs_are_locked(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    state = aligned_export_state()
    coil = state.get_spectrum("aligned")
    state.put_spectrum(
        replace(coil, name="local scan", device="local", unit="V", region_mask=None)
    )
    ctrl = Controller(state)
    panel = AnalyzePanelWidget(ctrl)
    panel.resize(1280, 950)
    panel.show()
    try:
        driver = ComponentDriver(panel)
        driver.click(object_name="fluxdep.fit.stage.search")
        assert driver.observe(object_name=PATH).text == ""
        assert not driver.observe(object_name="fluxdep.fit.search_db").enabled
        assert not driver.observe(object_name=EXPORT).enabled
        assert "predictor path" in driver.observe(object_name=MESSAGE).text.lower()
        driver.screenshot(tmp_path / "01-empty.png")

        path = tmp_path / "existing.json"
        path.write_text("old predictor")
        _choose_existing_predictor(driver, path, tmp_path)
        assert driver.observe(object_name=PATH).text == str(path)
        assert path.read_text() == "old predictor"
        driver.screenshot(tmp_path / "03-ready.png")
        assert driver.observe(object_name=EXPORT).enabled
        driver.click(object_name=EXPORT)

        qt_until(
            lambda: driver.observe(object_name=MESSAGE).caption_fits,
            label="export diagnostics laid out",
        )
        receipt = driver.observe(object_name=MESSAGE)
        assert "Offset:" in receipt.text
        assert "unnamed_device: +2 native" in receipt.text
        assert "local: +2 V" in receipt.text
        assert "2 aligned spectra" in receipt.text
        assert "No snapshots available" in receipt.text
        assert "guessing positive relative directions" in receipt.text
        assert receipt.visible and receipt.caption_fits
        assert driver.observe(object_name=PATH).text == str(path)
        driver.screenshot(tmp_path / "04-exported.png")
        assert path.read_text() != "old predictor"
    finally:
        panel.quiesce()
        panel.dispose()
        panel.close()
        panel.deleteLater()
        ctrl.interactive.dispose()
