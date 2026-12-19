"""J4 predictor export through visible controls, including locked Search inputs."""

import os
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication
from zcu_tools.analysis.fluxdep.flux_frame import DerivedFluxFrame
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.core import ComponentExportPlan
from zcu_tools.gui.app.fluxdep.ui.analyze_panel import AnalyzePanelWidget
from zcu_tools.resources.entry import ResultEntry, component_registry
from zcu_tools.resources.entry.aliases import EntryAliases
from zcu_tools.resources.entry.schema import ComponentSchema
from zcu_tools.resources.fluxdep_session_file import (
    FluxdepFit,
    FluxdepSession,
    load_fluxdep_session,
    save_fluxdep_session,
)

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._export import aligned_export_state
from tests.gui.app.fluxdep.ui._session_driver import session_window

PATH = "fluxdep.fit.predictor_path"
EXPORT = "fluxdep.fit.export_params"
MESSAGE = "fluxdep.fit.export_message"
BROWSE = "fluxdep.fit.predictor_browse"
ENTRY = "analysis.export.entry_path"
ENTRY_BROWSE = "analysis.export.entry_browse"
ENTRY_ERROR = "analysis.export.entry_error"
QUBIT = "analysis.export.qubit"


class ExportQubit(ComponentSchema):
    spans: dict[str, float] = {}


def _plan_qubit(
    model: ComponentSchema, derived: DerivedFluxFrame
) -> ComponentExportPlan:
    return ComponentExportPlan(
        {
            f"spans.{name}": device.period
            for name, device in derived.frame.devices.items()
        },
        ("Planner warning from the synthetic lab.",),
    )


@pytest.fixture
def export_ui(
    qapp, tmp_path: Path, request: pytest.FixtureRequest
) -> Iterator[tuple[ComponentDriver, ResultEntry]]:
    with ExitStack() as cleanup:
        for kind in ("qubit/fluxonium", "resonator"):
            component_registry.register(kind, ExportQubit)
            cleanup.callback(component_registry.unregister, kind)
        entry = ResultEntry.create(
            "offline",
            result_root=tmp_path / "result",
            database_root=tmp_path / "Database",
        )
        params = entry.parameters()
        params.add_component(
            "Q1", kind="qubit/fluxonium", spans={"unnamed_device": -1.5}
        )
        params.add_component("Q2", kind="qubit/fluxonium")
        params.add_component("R1", kind="resonator")
        if request.param is not None:
            entry.aliases().save(EntryAliases(aliases={"qubit": request.param}))
        ctrl = Controller(aligned_export_state(), export_planner=_plan_qubit)
        panel = AnalyzePanelWidget(ctrl)
        panel.resize(1130, 900)
        panel.show()
        driver = ComponentDriver(panel)
        try:
            driver.click(object_name="fluxdep.fit.stage.search")
            driver.enter_text(value=str(tmp_path / "predictor.json"), object_name=PATH)
            yield driver, entry
        finally:
            panel.quiesce()
            panel.dispose()
            panel.close()
            panel.deleteLater()
            ctrl.interactive.dispose()


@pytest.mark.parametrize("export_ui", ["Q1"], indirect=True)
def test_entry_browse_uses_cwd_and_qubit_alias_then_reports_component_periods(
    export_ui: tuple[ComponentDriver, ResultEntry],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    driver, entry = export_ui
    monkeypatch.chdir(tmp_path)
    assert driver.observe(object_name=ENTRY).text == ""
    assert driver.observe(object_name=QUBIT).text == ""
    assert driver.observe(object_name=EXPORT).enabled
    driver.screenshot(tmp_path / "entry-01-empty.png")

    driver.enter_text(value=str(tmp_path), object_name=ENTRY)
    assert not driver.observe(object_name=EXPORT).enabled
    assert "not an entry directory" in driver.observe(object_name=ENTRY_ERROR).text
    driver.screenshot(tmp_path / "entry-02-invalid.png")
    driver.enter_text(value="", object_name=ENTRY)

    driver.click(object_name=ENTRY_BROWSE)
    chooser = driver.dialog("Select entry directory")
    assert chooser.observe(object_name="lookInCombo").text == str(tmp_path)
    chooser.screenshot(tmp_path / "entry-03-browse.png")
    try:
        chooser.enter_text(
            value=str(entry.result_path), object_name="fileNameEdit", commit=False
        )
        chooser.click("Choose")
    finally:
        if any(dialog.title == "Select entry directory" for dialog in driver.dialogs()):
            chooser.click("Cancel")
    assert driver.observe(object_name=ENTRY).text == str(entry.result_path)
    assert driver.observe(object_name=QUBIT).text == "Q1"
    assert driver.observe(object_name=EXPORT).enabled
    driver.screenshot(tmp_path / "entry-04-selected.png")
    driver.click(object_name=EXPORT)
    qt_until(
        lambda: driver.observe(object_name=MESSAGE).caption_fits,
        label="writeback receipt layout",
    )
    message = driver.observe(object_name=MESSAGE).text
    assert "Updated component 'Q1'" in message
    assert "unnamed_device: -1.5 → +2" in message
    assert "Planner warning from the synthetic lab." in message
    driver.screenshot(tmp_path / "entry-05-written.png")

    driver.enter_text(value="", object_name=ENTRY)
    assert driver.observe(object_name=QUBIT).text == "Q1"
    assert not driver.observe(object_name=EXPORT).enabled
    assert "enter an entry" in driver.observe(object_name=MESSAGE).text.lower()
    driver.screenshot(tmp_path / "entry-06-qubit-only.png")


@pytest.mark.parametrize("export_ui", ["Q1"], indirect=True)
def test_entry_from_home_path_sets_qubit_and_browse_location(
    export_ui: tuple[ComponentDriver, ResultEntry],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    driver, entry = export_ui
    working = tmp_path / "working"
    working.mkdir()
    monkeypatch.chdir(working)
    monkeypatch.setenv("HOME", str(tmp_path))
    driver.enter_text(
        value=f"~/{entry.result_path.relative_to(tmp_path)}", object_name=ENTRY
    )
    driver.click(object_name=ENTRY_BROWSE)
    chooser = driver.dialog("Select entry directory")
    try:
        assert chooser.observe(object_name="lookInCombo").text == str(entry.result_path)
    finally:
        chooser.click("Cancel")
    assert driver.observe(object_name=QUBIT).text == "Q1"
    assert driver.observe(object_name=EXPORT).enabled


@pytest.mark.parametrize("action", ["browse", "export"])
@pytest.mark.parametrize("export_ui", [None], indirect=True)
def test_predictor_path_accepts_home_directory(
    export_ui: tuple[ComponentDriver, ResultEntry],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    driver, _ = export_ui
    working = tmp_path / "working"
    working.mkdir()
    monkeypatch.chdir(working)
    monkeypatch.setenv("HOME", str(tmp_path))
    output = tmp_path / "predictors"
    output.mkdir()
    driver.enter_text(value="~/predictors/fit.json", object_name=PATH)
    if action == "browse":
        driver.click(object_name=BROWSE)
        chooser = driver.dialog("Save predictor")
        try:
            assert chooser.observe(object_name="lookInCombo").text == str(output)
        finally:
            chooser.click("Cancel")
    else:
        driver.click(object_name=EXPORT)
        assert "Predictor written" in driver.observe(object_name=MESSAGE).text
        assert (output / "fit.json").is_file()


@pytest.mark.parametrize("export_ui", [None, "R1", "missing"], indirect=True)
def test_entry_without_valid_alias_requires_manual_fluxonium_selection(
    export_ui: tuple[ComponentDriver, ResultEntry], tmp_path: Path
) -> None:
    driver, entry = export_ui
    driver.enter_text(value=str(entry.result_path), object_name=ENTRY)
    assert driver.observe(object_name=QUBIT).text == ""
    assert not driver.observe(object_name=EXPORT).enabled
    assert "select a qubit" in driver.observe(object_name=MESSAGE).text.lower()
    driver.screenshot(tmp_path / "qubit-01-required.png")
    with pytest.raises(LookupError):
        driver.choose_option(object_name=QUBIT, value="R1")
    driver.choose_option(object_name=QUBIT, value="Q2")
    assert driver.observe(object_name=EXPORT).enabled
    driver.click(object_name=EXPORT)
    assert "unnamed_device: +2 (new)" in driver.observe(object_name=MESSAGE).text
    driver.screenshot(tmp_path / "qubit-02-explicit.png")


@pytest.mark.parametrize("export_ui", [None], indirect=True)
def test_predictor_browse_confirms_dangling_symlink(
    export_ui: tuple[ComponentDriver, ResultEntry], tmp_path: Path
) -> None:
    driver, _ = export_ui
    link = tmp_path / "dangling.json"
    link.symlink_to(tmp_path / "missing.json")
    driver.click(object_name=BROWSE)
    chooser = driver.dialog("Save predictor")
    chooser.enter_text(value=link.name, object_name="fileNameEdit", commit=False)
    chooser.click("&Save")
    prompt = driver.dialog("Replace predictor?")
    assert any(str(link) in widget.text for widget in prompt.visible().widgets)
    driver.screenshot(tmp_path / "dangling-overwrite.png")
    prompt.click("Cancel")
    assert driver.observe(object_name=PATH).text == str(tmp_path / "predictor.json")
    assert link.is_symlink()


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


def _assert_predictor_suggestion(
    driver: ComponentDriver, expected: str, screenshot: Path
) -> None:
    driver.click(object_name=BROWSE)
    chooser = driver.dialog("Save predictor")
    try:
        chooser.screenshot(screenshot)
        assert chooser.text_input(object_name="fileNameEdit").text == expected
    finally:
        chooser.click("Cancel")


def test_scroll_export_warning_without_moving_search_parameters(
    qapp: QApplication, notebook_work: Path, tmp_path: Path, evidence: Path
) -> None:
    scan = next(iter(load_fluxdep_session(str(notebook_work)).spectrums.values()))
    work = FluxdepSession(
        spectrums={f"s{i}.h5": replace(scan, device=f"coil{i}") for i in range(2)},
        fit=FluxdepFit(params=(5.0, 1.0, 0.5)),
    )
    path = tmp_path / "work.h5"
    save_fluxdep_session(str(path), work)
    with session_window(qapp, work_path=path) as driver:
        driver.resize_window(1100, 600)
        driver.select_tab("Fit")
        driver.screenshot(evidence / "receipt-01-fit.png")
        driver.click(object_name="fluxdep.fit.stage.search")
        driver.screenshot(evidence / "receipt-02-search.png")
        driver.enter_text(value=str(tmp_path / "predictor.json"), object_name=PATH)
        driver.screenshot(evidence / "receipt-03-ready.png")
        driver.click(object_name=EXPORT)
        driver.screenshot(evidence / "receipt-04-top.png")

        receipt = driver.observe(object_name=MESSAGE)
        assert "guessing positive relative directions" in receipt.text
        assert receipt.text.endswith("'coil1'.")
        assert receipt.caption_fits and receipt.bounds is not None
        search_db = driver.observe(object_name="fluxdep.fit.search_db")
        assert search_db.fully_visible

        # The initial focus depends on the preceding UI interactions. Reach
        # Export by keyboard, then follow its Tab stop into the receipt.
        for _ in driver.visible().widgets:
            if driver.focused_input().object_name == EXPORT:
                break
            driver.press_key(
                Qt.Key.Key_Backtab, modifiers=Qt.KeyboardModifier.ShiftModifier
            )
        assert driver.focused_input().object_name == EXPORT
        driver.press_key(Qt.Key.Key_Tab)
        viewport = driver.focused_input().bounds
        assert viewport is not None
        x, y, width, height = viewport
        assert receipt.bounds[1] == y
        pages = receipt.bounds[3] // height
        for _ in range(pages):
            driver.press_key(Qt.Key.Key_PageDown)
        driver.screenshot(evidence / "receipt-05-bottom.png")
        bottom = driver.observe(object_name=MESSAGE).bounds
        assert bottom is not None and bottom[1] < y
        assert bottom[1] + bottom[3] <= y + height
        assert driver.observe(object_name="fluxdep.fit.search_db") == search_db

        # Aim at the scrollbar between the label and the edge of the viewport.
        bar_x = x + (receipt.bounds[2] + width) // 2
        for _ in range(pages):
            driver.wheel_at((bar_x, y + height // 2), steps=12)
        driver.screenshot(evidence / "receipt-06-back.png")
        assert driver.observe(object_name=MESSAGE).bounds == receipt.bounds
        assert driver.observe(object_name="fluxdep.fit.search_db") == search_db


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

        evidence = Path(os.environ.get("FLUXDEP_DEFAULTS_EVIDENCE", str(tmp_path)))
        _assert_predictor_suggestion(
            driver, "aligned_predictor.json", evidence / "06-first-predictor.png"
        )
        assert driver.text_input(object_name=PATH).text == ""

        path = tmp_path / "existing.json"
        path.write_text("old predictor")
        _choose_existing_predictor(driver, path, tmp_path)
        assert driver.observe(object_name=PATH).text == str(path)
        assert path.read_text() == "old predictor"
        _assert_predictor_suggestion(
            driver, path.name, evidence / "07-existing-predictor.png"
        )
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
