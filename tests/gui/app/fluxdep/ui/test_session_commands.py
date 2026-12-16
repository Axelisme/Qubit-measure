"""Offline user scenarios for the Fluxdep v3 commands and reopened editors."""

import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from typing import Literal

import numpy as np
import pytest
from qtpy.QtCore import QMimeData, Qt
from qtpy.QtWidgets import QApplication
from zcu_tools.analysis.fluxdep.models import NativePoints, TransitionDict
from zcu_tools.analysis.fluxdep.onetone import OneTonePickState
from zcu_tools.analysis.fluxdep.search import (
    ParamBounds,
    SearchQuality,
    TransitionResidual,
)
from zcu_tools.analysis.fluxdep.twotone_detect import (
    MergeParams,
    SourcePoints,
    TwoToneDetection,
    TwoToneDetectorParams,
    TwoToneInputs,
    detect_twotone,
)
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.search import FluxDepSearchRuntime
from zcu_tools.gui.app.fluxdep.state import FluxDepState
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow
from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner
from zcu_tools.gui.session.adapters.qt_owner_scheduler import QtOwnerScheduler
from zcu_tools.gui.session.adapters.qt_progress_transport import QtProgressTransport
from zcu_tools.gui.session.ports import BackgroundError
from zcu_tools.gui.session.services.progress import ProgressService
from zcu_tools.resources.entry import ResultEntry, component_registry
from zcu_tools.resources.entry.aliases import EntryAliases
from zcu_tools.resources.entry.schema import ComponentSchema
from zcu_tools.resources.fluxdep_session_file import (
    FluxdepAlignment,
    FluxdepFit,
    FluxdepSearchSettings,
    FluxdepSession,
    FluxdepSpectrum,
    FluxdepTwoTonePick,
    load_fluxdep_session,
    save_fluxdep_session,
)

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._interactive_runtime import InteractiveQueue
from tests.gui.app.fluxdep._search_result import perfect_fit_result
from tests.gui.app.fluxdep._window import close_discarding_changes

_FILE_FIELD = "fileNameEdit"
_SPECTRUM = "fluxdep.spectrum.select"
_STATUS = "fluxdep.picker.status"
_UNDO = "fluxdep.picker.undo"


@contextmanager
def _window(
    qapp: QApplication,
    *,
    interactive_jobs: InteractiveQueue | None = None,
    work_path: Path | None = None,
) -> Generator[ComponentDriver]:
    runner = BackgroundRunner()
    search_runner = BackgroundRunner()

    def submit(
        work: Callable[[], object],
        done: Callable[[object], None],
        failed: Callable[[BackgroundError], None],
    ) -> None:
        runner.submit(work, on_done=done, on_error=failed)

    ctrl = Controller(
        FluxDepState(),
        interactive_owner=QtOwnerScheduler(),
        interactive_background=(
            submit if interactive_jobs is None else interactive_jobs.submit
        ),
        search_runtime=FluxDepSearchRuntime(
            search_runner, ProgressService(QtProgressTransport())
        ),
    )
    if work_path is not None:
        ctrl.open_session(str(work_path))
    view = MainWindow(ctrl, interactive_runner=runner, search_runner=search_runner)
    view.show()
    try:
        yield ComponentDriver(view)
    finally:
        assert runner.quiesce(timeout_ms=30_000)
        assert search_runner.quiesce(timeout_ms=30_000)
        close_discarding_changes(view)
        view.deleteLater()
        qapp.processEvents()


@pytest.fixture
def evidence(tmp_path: Path) -> Path:
    return Path(os.environ.get("FLUXDEP_SESSION_EVIDENCE", str(tmp_path)))


@pytest.fixture
def notebook_work(tmp_path: Path) -> Path:
    dev = np.linspace(0.0, 3.0, 7)
    freq = np.linspace(4.0, 4.8, 41)
    ii, jj = np.meshgrid(dev, freq, indexing="ij")
    signals = np.exp(-(((jj - 4.2 - ii * 0.1) / 0.045) ** 2)) * (1.0 + 1j)
    picker = np.ones(signals.shape, dtype=np.bool_)
    picker[0, :2] = False
    region = np.ones(signals.shape, dtype=np.bool_)
    region[4, 30:36] = False
    scan = FluxdepSpectrum(
        spec_type="TwoTone",
        device="coil",
        unit="mA",
        dev_values=dev,
        freqs_ghz=freq,
        signals=signals,
        alignment=FluxdepAlignment(half=1.0, integer=0.0, period=2.0),
        points=NativePoints(
            dev_values=np.array([1.0, 2.0]), freqs=np.array([4.2, 4.66])
        ),
        twotone=FluxdepTwoTonePick(
            params=TwoToneDetectorParams(merge=MergeParams(min_spacing_mhz=27.0)),
            mask=picker,
        ),
        region_mask=region,
    )
    limited = FluxdepSpectrum(
        spec_type="OneTone",
        device="coil",
        unit="mA",
        dev_values=np.array([1.0]),
        freqs_ghz=freq,
        signals=np.full((1, freq.size), np.nan, dtype=np.complex128),
        alignment=FluxdepAlignment(half=1.0, integer=0.0, period=2.0),
        points=NativePoints(dev_values=np.array([]), freqs=np.array([])),
    )
    path = tmp_path / "Notebook.h5"
    save_fluxdep_session(
        str(path),
        FluxdepSession(
            spectrums={
                "/offline/a/R38/data.h5": scan,
                "/offline/b/R38/data.h5": limited,
            },
            min_distance=0.015,
        ),
    )
    return path


@pytest.fixture
def limited_work(tmp_path: Path) -> Path:
    scan = FluxdepSpectrum(
        spec_type="OneTone",
        device="coil",
        unit="mA",
        dev_values=np.array([1.0]),
        freqs_ghz=np.array([4.0, 5.0]),
        signals=np.full((1, 2), np.nan, dtype=complex),
        points=NativePoints(dev_values=np.array([1.0]), freqs=np.array([4.5])),
    )
    path = tmp_path / "limited.h5"
    save_fluxdep_session(str(path), FluxdepSession(spectrums={"single-row.h5": scan}))
    return path


def _pick_path(dialog: ComponentDriver, path: Path, action: str) -> None:
    clipboard = QApplication.clipboard()
    assert clipboard is not None
    previous = clipboard.mimeData()
    saved = QMimeData()
    if previous is not None:
        for mime_type in previous.formats():
            saved.setData(mime_type, previous.data(mime_type))

    def paste(text: str) -> None:
        clipboard.setText(text)
        ctrl = Qt.KeyboardModifier.ControlModifier
        dialog.press_key(Qt.Key.Key_A, object_name=_FILE_FIELD, modifiers=ctrl)
        dialog.press_key(Qt.Key.Key_V, object_name=_FILE_FIELD, modifiers=ctrl)
        assert dialog.text_input(object_name=_FILE_FIELD).text == text

    try:
        # Enter the directory before pasting the basename. An absolute filename
        # under a hidden basetemp can leave Open disabled from another directory.
        directory = str(path.parent)
        if dialog.observe(object_name="lookInCombo").text != directory:
            paste(directory)
            dialog.press_key(Qt.Key.Key_Return, object_name=_FILE_FIELD)
            assert dialog.observe(object_name="lookInCombo").text == directory
        paste(path.name)
    finally:
        if saved.formats():
            clipboard.setMimeData(saved)
        else:
            clipboard.clear()
    assert dialog.observe(action).enabled
    dialog.click(action)


def test_save_without_project_and_ask_before_replacing(
    qapp: QApplication,
    tmp_path: Path,
    evidence: Path,
) -> None:
    path = tmp_path / "new.h5"
    images = evidence / "save"
    with _window(qapp) as driver:
        driver.click("Save…")
        dialog = driver.dialog("Save Fluxdep session")
        assert dialog.text_input(object_name=_FILE_FIELD).text == ""
        dialog.screenshot(images / "01-blank-first-path.png")
        _pick_path(dialog, path, "&Save")
        assert driver.status().text == f"Saved {path}"
        driver.screenshot(images / "02-saved-without-project.png")

        driver.click("Save…")
        dialog = driver.dialog("Save Fluxdep session")
        assert dialog.text_input(object_name=_FILE_FIELD).text == path.name
        dialog.screenshot(images / "03-last-successful-path.png")
        dialog.click("&Save")
        prompt = driver.dialog("Replace session?")
        prompt.screenshot(images / "04-confirm-replacement.png")
        prompt.click("Cancel")
        assert driver.observe("Save…").enabled

        driver.click("Save…")
        driver.dialog("Save Fluxdep session").click("&Save")
        driver.dialog("Replace session?").click("Replace")
        assert driver.status().text == f"Saved {path}"
        driver.screenshot(images / "05-replaced.png")


def test_open_notebook_in_new_window_and_resume_published_editors(
    qapp: QApplication,
    notebook_work: Path,
    tmp_path: Path,
    evidence: Path,
) -> None:
    images = evidence / "reopen"
    copy = tmp_path / "copied.h5"
    with _window(qapp) as first:
        first.click("Open…")
        chooser = first.dialog("Open Fluxdep session")
        chooser.screenshot(images / "01-open-notebook.png")
        _pick_path(chooser, notebook_work, "&Open")
        assert first.status().text == f"Opened {notebook_work}"
        first.click("Save…")
        dialog = first.dialog("Save Fluxdep session")
        assert dialog.text_input(object_name=_FILE_FIELD).text == notebook_work.name
        dialog.screenshot(images / "02-save-as-from-open-path.png")
        _pick_path(dialog, copy, "&Save")

    with _window(qapp) as second:
        second.click("Open…")
        _pick_path(second.dialog("Open Fluxdep session"), copy, "&Open")
        assert "2 pts · 1 excluded" in second.observe(object_name=_SPECTRUM).text
        second.screenshot(images / "03-reopened-points.png")
        second.click(object_name="fluxdep.stage.sample")
        qt_until(
            lambda: second.observe(object_name=_STATUS).text.endswith(
                "Sources not recorded"
            ),
            label="saved TwoTone points and background",
        )
        assert "Erased cells: 2" in second.observe(object_name=_STATUS).text
        assert (
            second.text_input(object_name="fluxdep.picker.min_spacing_mhz").text == "27"
        )
        assert second.plot_marker_count(object_name="fluxdep.picker.spectrum") == 2
        assert not second.observe(object_name=_UNDO).enabled
        second.screenshot(images / "04-reopened-sample.png")

        second.select_tab("Fit")
        qt_until(
            lambda: "Selected 1/2" in second.observe(object_name=_STATUS).text,
            label="reopened Filter result",
        )
        assert not second.observe(object_name=_UNDO).enabled
        second.click("Erased area")
        second.screenshot(images / "05-reopened-filter.png")
        second.click("Erase all")
        qt_until(
            lambda: "Selected 0/2" in second.observe(object_name=_STATUS).text,
            label="published Filter edit",
        )
        assert second.observe(object_name=_UNDO).enabled
        second.screenshot(images / "06-resumed-filter-edit.png")

        second.select_tab("Spectra")
        second.select_combo(
            "2/2 · R38/data.h5 — OneTone · sampled · 0 pts", object_name=_SPECTRUM
        )
        assert (
            "incomplete trace"
            in second.observe(object_name="fluxdep.spectrum.grid_notice").text
        )
        assert not second.observe(object_name="fluxdep.stage.sample").enabled
        assert second.observe("Save…").enabled
        second.screenshot(images / "07-limited-grid.png")


def _cancel_save_before_open(driver: ComponentDriver) -> None:
    driver.dialog("Unsaved changes").click("Save")
    driver.dialog("Save Fluxdep session").click("Cancel")
    assert not driver.dialogs()

    driver.click("Open…")
    driver.dialog("Unsaved changes").click("Save")
    driver.dialog("Save Fluxdep session").click("&Save")
    driver.dialog("Replace session?").click("Cancel")
    assert not driver.dialogs()


def test_editing_reopened_search_database_preserves_exact_bounds(
    qapp: QApplication, notebook_work: Path, tmp_path: Path, evidence: Path
) -> None:
    bounds = ParamBounds(EJ=(2.0004, 1001.0), EC=(0.2, 2.0), EL=(0.1, 2.0))
    settings = FluxdepSearchSettings(
        database=str(tmp_path / "first-db.h5"),
        bounds=bounds,
        transitions=TransitionDict(transitions=[(0, 1)]),
    )
    original = tmp_path / "precise-bounds.h5"
    copy = tmp_path / "changed-database.h5"
    replacement_db = tmp_path / "second-db.h5"
    save_fluxdep_session(
        str(original),
        replace(load_fluxdep_session(str(notebook_work)), search_settings=settings),
    )

    with _window(qapp) as driver:
        driver.click("Open…")
        _pick_path(driver.dialog("Open Fluxdep session"), original, "&Open")
        driver.select_tab("Fit")
        driver.click(object_name="fluxdep.fit.stage.search")
        driver.screenshot(evidence / "01-exact-search-bounds.png")
        driver.enter_text(
            value=str(replacement_db), object_name="fluxdep.fit.search_db"
        )
        driver.screenshot(evidence / "02-only-database-changed.png")
        driver.click("Save…")
        _pick_path(driver.dialog("Save Fluxdep session"), copy, "&Save")
        assert driver.status().text == f"Saved {copy}"

    assert load_fluxdep_session(str(copy)).search_settings == replace(
        settings, database=str(replacement_db)
    )


def test_open_saves_unsearched_form_only_after_save_succeeds(
    qapp: QApplication,
    notebook_work: Path,
    limited_work: Path,
    tmp_path: Path,
    evidence: Path,
) -> None:
    images = evidence / "save-before-open"
    db = tmp_path / "missing.h5"
    copied = tmp_path / "with-form.h5"
    db_field = "fluxdep.fit.search_db"
    preset = "fluxdep.fit.bounds_preset"
    search = "fluxdep.fit.search"
    status = "fluxdep.fit.status"
    with _window(qapp) as first:
        first.click("Open…")
        _pick_path(first.dialog("Open Fluxdep session"), notebook_work, "&Open")
        first.select_tab("Fit")
        first.click(object_name="fluxdep.fit.stage.search")
        first.select_combo("integer", object_name=preset)
        first.enter_text("Direct (f)", "(0,2)")
        first.enter_text("Mirror (sample_f − f)", "(0,1)")
        first.enter_text(value="6.75", object_name="fluxdep.fit.sample_f")
        first.enter_text(value=str(db), object_name=db_field)
        assert first.observe(object_name=search).enabled
        first.click("Open…")
        prompt = first.dialog("Unsaved changes")
        prompt.screenshot(images / "01-unsaved-open.png")
        _cancel_save_before_open(first)
        assert first.text_input(object_name=db_field).text == str(db)

        first.click("Open…")
        first.dialog("Unsaved changes").click("Save")
        _pick_path(first.dialog("Save Fluxdep session"), copied, "&Save")
        assert first.status().text == f"Saved {copied}"
        assert first.observe(object_name=status).text == ""
        chooser = first.dialog("Open Fluxdep session")
        chooser.screenshot(images / "02-open-after-save.png")
        _pick_path(chooser, limited_work, "&Open")
        assert first.status().text == f"Opened {limited_work}"

    with _window(qapp) as second:
        second.click("Open…")
        _pick_path(second.dialog("Open Fluxdep session"), copied, "&Open")
        assert second.status().text == f"Opened {copied}"
        second.select_tab("Fit")
        second.click(object_name="fluxdep.fit.stage.search")
        assert second.text_input(object_name=db_field).text == str(db)
        assert second.observe(object_name=preset).text == "integer"
        assert (
            second.text_input(object_name="fluxdep.fit.transitions.transitions").text
            == "(0,2)"
        )
        assert (
            second.text_input(object_name="fluxdep.fit.transitions.mirror").text
            == "(0,1)"
        )
        assert second.text_input(object_name="fluxdep.fit.sample_f").text == "6.75"
        second.screenshot(images / "03-restored-form.png")
        second.click(object_name=search)
        assert second.observe(object_name=status).text == f"Search DB not found: {db}"
        second.screenshot(images / "04-search-reports-missing-database.png")


@pytest.mark.parametrize(
    ("percent", "fraction"), [("25", 0.25), ("250.12345", 2.5012345)]
)
def test_save_open_reprojects_exact_filter_distance(
    qapp: QApplication,
    notebook_work: Path,
    tmp_path: Path,
    percent: str,
    fraction: float,
) -> None:
    field = "fluxdep.picker.min_distance_percent"
    saved = tmp_path / "filter-distance.h5"

    with _window(qapp, work_path=notebook_work) as driver:
        driver.select_tab("Fit")
        assert driver.text_input(object_name=field).text == "1.5"
        driver.enter_text(value=percent, object_name=field)
        driver.screenshot(tmp_path / "01-before-save.png")
        driver.click("Save…")
        _pick_path(driver.dialog("Save Fluxdep session"), saved, "&Save")

    assert load_fluxdep_session(str(saved)).min_distance == fraction

    with _window(qapp) as reopened:
        reopened.click("Open…")
        _pick_path(reopened.dialog("Open Fluxdep session"), saved, "&Open")
        reopened.select_tab("Fit")
        assert reopened.text_input(object_name=field).text == percent
        reopened.screenshot(tmp_path / "02-reopened.png")


def test_close_cancel_preserves_filter_edit_and_discard_keeps_saved_work(
    qapp: QApplication, notebook_work: Path, evidence: Path
) -> None:
    images = evidence / "discard-before-close"
    with _window(qapp) as driver:
        driver.click("Open…")
        _pick_path(driver.dialog("Open Fluxdep session"), notebook_work, "&Open")
        driver.select_tab("Fit")
        qt_until(
            lambda: "Selected 1/2" in driver.observe(object_name=_STATUS).text,
            label="restored Filter preview",
        )
        driver.click("Erased area")
        driver.click(object_name="fluxdep.picker.select")
        driver.select_tab("Spectra")
        driver.select_tab("Fit")
        driver.click("Open…")
        driver.dialog("Open Fluxdep session").click("Cancel")

        driver.click("Erase all")
        qt_until(
            lambda: "Selected 0/2" in driver.observe(object_name=_STATUS).text,
            label="Filter edit published",
        )
        driver.close_window()
        prompt = driver.dialog("Unsaved changes")
        prompt.screenshot(images / "01-unsaved-close.png")
        prompt.press_key(Qt.Key.Key_Escape)
        assert not driver.dialogs()
        assert "Selected 0/2" in driver.observe(object_name=_STATUS).text
        assert driver.observe("Erase all").enabled
        driver.screenshot(images / "02-cancelled-close.png")

        driver.close_window()
        driver.dialog("Unsaved changes").click("Don't save")
        assert not driver.visible().widgets

    with _window(qapp) as reopened:
        reopened.click("Open…")
        _pick_path(reopened.dialog("Open Fluxdep session"), notebook_work, "&Open")
        reopened.select_tab("Fit")
        qt_until(
            lambda: "Selected 1/2" in reopened.observe(object_name=_STATUS).text,
            label="saved Filter result unaffected by discard",
        )
        reopened.screenshot(images / "03-reopened-without-discarded-edit.png")


def _install_synthetic_search(monkeypatch: pytest.MonkeyPatch) -> None:
    def search(fluxs, freqs, _database, _transitions, bounds, **_execution):
        result = perfect_fit_result(fluxs % 1, freqs, bounds)
        return replace(
            result,
            best_distance=0.125,
            predicted_freqs=freqs - 0.125,
            residuals=np.full(freqs.shape, 0.125),
            quality=SearchQuality(
                0.125,
                0,
                0.2,
                (TransitionResidual("transitions 0-1", freqs.size, 0.125, 0.125),),
            ),
        )

    # The executor receives only an opaque thunk, not the Search inputs used by this result.
    monkeypatch.setattr(
        "zcu_tools.gui.app.fluxdep.services.fit.search_database", search
    )
    # Show has no model port; a deterministic curve keeps the test focused on restored inputs.
    monkeypatch.setattr(
        "zcu_tools.gui.app.fluxdep.services.viz.fit_model_energies",
        lambda _params, fluxs, _transitions: np.tile(
            [0.0, 4.5, 5.0, 6.0], (fluxs.size, 1)
        ),
    )


_RESUME_FILTER_STAGE = "fluxdep.fit.stage.filter"
_RESUME_SEARCH_STAGE = "fluxdep.fit.stage.search"
_RESUME_SHOW_STAGE = "fluxdep.fit.stage.show"
_RESUME_SEARCH = "fluxdep.fit.search"
_RESUME_STATUS = "fluxdep.fit.status"
_RESUME_PARAMS = "EJ=5.000  EC=1.000  EL=0.500"
_RESUME_PRESET = "fluxdep.fit.bounds_preset"
_RESUME_SPACING = "fluxdep.picker.min_spacing_mhz"


def _save_edited_fit(
    first: ComponentDriver,
    notebook_work: Path,
    search_database_hdf5: str,
    path: Path,
    images: Path,
) -> None:
    first.click("Open…")
    _pick_path(first.dialog("Open Fluxdep session"), notebook_work, "&Open")
    first.click(object_name="fluxdep.stage.sample")
    assert first.text_input(object_name=_RESUME_SPACING).text == "27"
    first.enter_text(value="29", object_name=_RESUME_SPACING)
    qt_until(
        lambda: first.observe("Save…").enabled,
        label="synthetic J3 publication re-enabled Save",
    )
    assert "2 pts" in first.observe(object_name=_SPECTRUM).text
    qt_until(
        lambda: first.plot_marker_count(object_name="fluxdep.picker.spectrum") == 2,
        label="synthetic detector preview shows both points",
    )
    first.screenshot(images / "00-j3-after-parameter-edit.png")
    first.select_tab("Fit")
    first.click("Restore all")
    qt_until(
        lambda: "Selected 2/2" in first.observe(object_name=_STATUS).text,
        label="Filter kept both points",
    )
    first.screenshot(images / "01-filter-two-points.png")
    first.click(object_name=_RESUME_SEARCH_STAGE)
    first.enter_text(value=search_database_hdf5, object_name="fluxdep.fit.search_db")
    first.enter_text("Direct (f)", "(0,1)")
    first.click(object_name=_RESUME_SEARCH)
    qt_until(
        lambda: first.observe(object_name=_RESUME_STATUS).text == _RESUME_PARAMS,
        label="synthetic search finished",
    )
    assert len(first.plots().axes) > 1
    first.screenshot(images / "02-original-search-diagnostics.png")

    first.click(object_name=_RESUME_FILTER_STAGE)
    canvas = "fluxdep.picker.spectrum"
    first.click_at(*first.plot_point(0.5, 4.2, object_name=canvas))
    qt_until(
        lambda: "Selected 1/2" in first.observe(object_name=_STATUS).text,
        label="Filter excluded one point",
    )
    first.screenshot(images / "03-filter-one-point.png")
    first.click(object_name=_RESUME_SEARCH_STAGE)
    first.select_combo("all", object_name=_RESUME_PRESET)
    assert (
        "Outdated: filter changed"
        in first.observe(object_name="fluxdep.fit.freshness").text
    )
    first.enter_text(
        value=str(path.with_suffix(".json")), object_name="fluxdep.fit.predictor_path"
    )
    first.click(object_name="fluxdep.fit.export_params")
    assert (
        "Predictor written"
        in first.observe(object_name="fluxdep.fit.export_message").text
    )
    first.screenshot(images / "04-export-existing-fit.png")
    first.click("Save…")
    _pick_path(first.dialog("Save Fluxdep session"), path, "&Save")
    assert first.status().text == f"Saved {path}"
    first.screenshot(images / "05-saved-existing-fit.png")


def _install_synthetic_picker(monkeypatch: pytest.MonkeyPatch) -> None:
    def detect(
        inputs: TwoToneInputs, params: TwoToneDetectorParams
    ) -> TwoToneDetection:
        detection = detect_twotone(inputs, params)
        trace, freq = np.array([2, 4]), np.array([10, 33])
        points = SourcePoints(
            trace, freq, inputs.spectrum.dev_values[trace], inputs.spectrum.freqs[freq]
        )
        empty = SourcePoints(
            trace[:0], freq[:0], points.dev_values[:0], points.freqs[:0]
        )
        return replace(
            detection,
            source1=replace(detection.source1, points=points),
            source2=replace(detection.source2, points=empty),
            source1_candidates=points,
            source2_candidates=empty,
            points=(points.dev_values, points.freqs),
        )

    # The publication executor cannot inject detector output for the committed grid.
    monkeypatch.setattr("zcu_tools.analysis.fluxdep.twotone.detect_twotone", detect)
    # MainWindow owns the editor and cannot inject a detector for its independent preview.
    monkeypatch.setattr(
        "zcu_tools.gui.app.fluxdep.ui.interactive._twotone_preview.detect_twotone",
        detect,
    )


def test_search_save_reopen_show_and_resume_after_filter_edit(
    qapp: QApplication,
    notebook_work: Path,
    search_database_hdf5: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evidence: Path,
) -> None:
    _install_synthetic_search(monkeypatch)
    _install_synthetic_picker(monkeypatch)
    images = evidence / "resume-fit"
    path = tmp_path / "fit-session.h5"
    with _window(qapp) as first:
        _save_edited_fit(first, notebook_work, search_database_hdf5, path, images)

    with _window(qapp) as second:
        second.click("Open…")
        _pick_path(second.dialog("Open Fluxdep session"), path, "&Open")
        assert second.status().text == f"Opened {path}"
        second.click(object_name="fluxdep.stage.sample")
        assert second.text_input(object_name=_RESUME_SPACING).text == "29"
        assert second.plot_marker_count(object_name="fluxdep.picker.spectrum") == 2
        second.screenshot(images / "06a-restored-j3.png")
        second.select_tab("Fit")
        qt_until(
            lambda: "Selected 1/2" in second.observe(object_name=_STATUS).text,
            label="restored Filter result",
        )
        second.screenshot(images / "06-restored-filter.png")
        second.click(object_name=_RESUME_SEARCH_STAGE)
        assert second.observe(object_name=_RESUME_PRESET).text == "all"
        assert _RESUME_PARAMS in second.observe(object_name=_RESUME_STATUS).text
        saved = second.observe(object_name="fluxdep.fit.diagnostic_placeholder")
        assert "Mean absolute residual: 0.125 GHz" in saved.text
        assert "Outliers: 0 above 0.2 GHz" in saved.text
        assert second.observe(object_name="fluxdep.fit.freshness").text == ""
        assert not second.plots().axes
        second.screenshot(images / "07-restored-summary-no-diagnostic.png")
        second.click(object_name=_RESUME_SHOW_STAGE)
        (ax,) = second.plots().axes
        assert "EJ/EC/EL = (5.00, 1.00, 0.50)" in ax.title
        assert "Outdated" not in ax.title
        assert ax.visible_curves == 1
        assert second.plot_marker_count(object_name="fluxdep.show.canvas") == 1
        assert (
            "current spectra and selected points"
            in second.observe(object_name="fluxdep.show.status").text
        )
        second.screenshot(images / "08-restored-model-with-current-selection.png")
        second.click(object_name=_RESUME_SEARCH_STAGE)
        second.click(object_name=_RESUME_SEARCH)
        qt_until(
            lambda: second.observe(object_name=_RESUME_STATUS).text == _RESUME_PARAMS,
            label="search resumed",
        )
        assert len(second.plots().axes) > 1
        second.screenshot(images / "09-searched-again.png")


@pytest.mark.parametrize("with_settings", [False, True])
def test_undo_before_republication_keeps_the_saved_points_on_screen_and_in_filter(
    qapp: QApplication,
    notebook_work: Path,
    tmp_path: Path,
    evidence: Path,
    with_settings: bool,
) -> None:
    images = evidence / f"undo-saved-points-{with_settings}"
    work = load_fluxdep_session(str(notebook_work))
    scan = next(iter(work.spectrums.values()))
    if not with_settings:
        scan = replace(scan, twotone=None)
    path = tmp_path / "saved-points.h5"
    save_fluxdep_session(str(path), FluxdepSession(spectrums={"saved": scan}))
    jobs = InteractiveQueue()
    with _window(qapp, interactive_jobs=jobs, work_path=path) as driver:
        driver.click(object_name="fluxdep.stage.sample")
        # The visible page submits its saved-point background after debounce.
        qt_until(lambda: bool(jobs.jobs), label="initial J3 background submitted")
        jobs.jobs.pop(0).complete()
        assert driver.plot_marker_count(object_name="fluxdep.picker.spectrum") == 2
        driver.screenshot(images / "01-saved-display.png")

        driver.click("Erase all")
        assert jobs.jobs
        erase_job = jobs.jobs.pop(0)
        assert not driver.observe("Save…").enabled
        driver.screenshot(images / "02-erased-while-working.png")
        driver.click(object_name=_UNDO)
        assert driver.observe("Save…").enabled
        erase_job.complete()
        driver.screenshot(images / "03-undo-after-late-erase.png")
        assert driver.observe(object_name=_STATUS).text.startswith("Saved points: 2")
        assert driver.plot_marker_count(object_name="fluxdep.picker.spectrum") == 2

        driver.select_tab("Fit")
        qt_until(
            lambda: "Selected 1/2" in driver.observe(object_name=_STATUS).text,
            label="Filter reads the saved points after Undo",
        )
        driver.screenshot(images / "04-filter-reads-same-points.png")


def test_failed_republication_remount_does_not_use_file_points_for_the_edit(
    qapp: QApplication,
    notebook_work: Path,
    evidence: Path,
) -> None:
    images = evidence / "failed-republication"
    jobs = InteractiveQueue()
    with _window(qapp, interactive_jobs=jobs, work_path=notebook_work) as driver:
        sample = "fluxdep.stage.sample"
        driver.click(object_name=sample)
        qt_until(lambda: bool(jobs.jobs), label="initial J3 background submitted")
        jobs.jobs.pop(0).complete()
        assert driver.plot_marker_count(object_name="fluxdep.picker.spectrum") == 2

        driver.click("Erase all")
        jobs.jobs.pop(0).on_error(RuntimeError("detection failed"))
        assert "unpublished" in driver.observe(object_name=sample).text
        assert "2 pts" in driver.observe(object_name=_SPECTRUM).text
        driver.click(object_name="fluxdep.stage.align")
        driver.click(object_name=sample)
        driver.screenshot(images / "01-remounted-edited-sample.png")
        assert not driver.observe(object_name=_STATUS).text.startswith("Saved points")
        assert driver.plot_marker_count(object_name="fluxdep.picker.spectrum") == 0


def test_undo_after_republication_runs_detection_instead_of_restoring_file_points(
    qapp: QApplication,
    notebook_work: Path,
    evidence: Path,
) -> None:
    images = evidence / "undo-published-points"
    jobs = InteractiveQueue()
    with _window(qapp, interactive_jobs=jobs, work_path=notebook_work) as driver:
        driver.click(object_name="fluxdep.stage.sample")
        qt_until(lambda: bool(jobs.jobs), label="initial J3 background submitted")
        jobs.jobs.pop(0).complete()
        assert driver.plot_marker_count(object_name="fluxdep.picker.spectrum") == 2
        driver.screenshot(images / "01-saved-display.png")

        driver.click("Erase all")
        jobs.jobs.pop(0).complete()
        assert "0 pts" in driver.observe(object_name=_SPECTRUM).text
        assert driver.observe("Save…").enabled
        driver.screenshot(images / "02-published-erase.png")

        # Older display preview jobs can be queued ahead of the new publication.
        next_job = len(jobs.jobs)
        driver.click(object_name=_UNDO)
        assert not driver.observe("Save…").enabled
        assert not driver.observe(object_name=_STATUS).text.startswith("Saved points")
        driver.screenshot(images / "03-undo-recomputing.png")
        jobs.jobs.pop(next_job).complete()
        assert driver.observe("Save…").enabled
        assert not driver.observe(object_name=_STATUS).text.startswith("Saved points")
        driver.screenshot(images / "04-undo-published.png")


@pytest.mark.parametrize("spec_type", ["OneTone", "TwoTone"])
def test_first_sample_publishes_from_saved_picker_without_points(
    qapp: QApplication,
    notebook_work: Path,
    tmp_path: Path,
    evidence: Path,
    spec_type: Literal["OneTone", "TwoTone"],
) -> None:
    images = evidence / f"settings-without-points-{spec_type}"
    work = load_fluxdep_session(str(notebook_work))
    scan = next(iter(work.spectrums.values()))
    if spec_type == "OneTone":
        scan = replace(
            scan,
            spec_type="OneTone",
            twotone=None,
            onetone=OneTonePickState(threshold=0.02, peak_indices=(1, 3)),
        )
    path = tmp_path / "settings-without-points.h5"
    save_fluxdep_session(
        str(path),
        FluxdepSession(
            spectrums={"saved": replace(scan, points=None, region_mask=None)}
        ),
    )
    with _window(qapp, work_path=path) as driver:
        driver.screenshot(images / "01-unsampled.png")
        sample = "fluxdep.stage.sample"
        assert "✓" not in driver.observe(object_name=sample).text
        driver.click(object_name=sample)
        initial = driver.observe(object_name=sample).text
        driver.screenshot(images / "02-first-sample.png")
        assert "✓" in initial or "computing" in initial.lower()
        qt_until(
            lambda: "✓" in driver.observe(object_name=sample).text,
            label="first Sample publication",
        )
        driver.screenshot(images / "03-sampled.png")
        driver.click("Save…")
        copy = tmp_path / "sampled.h5"
        _pick_path(driver.dialog("Save Fluxdep session"), copy, "&Save")
    sampled = load_fluxdep_session(str(copy)).spectrums["saved"]
    assert sampled.points is not None
    if spec_type == "OneTone":
        assert scan.onetone is not None and sampled.onetone is not None
        assert sampled.onetone == scan.onetone
        np.testing.assert_array_equal(sampled.points["dev_values"], [0.5, 1.5])
    else:
        assert scan.twotone is not None and sampled.twotone is not None
        assert sampled.twotone.params == scan.twotone.params
        np.testing.assert_array_equal(sampled.twotone.mask, scan.twotone.mask)


@pytest.mark.parametrize(
    "blocker", ["no-points", "unusable-grid", "unaligned-points", "no-alignment"]
)
def test_reopened_fit_with_search_inputs_locked(
    qapp: QApplication,
    notebook_work: Path,
    limited_work: Path,
    tmp_path: Path,
    evidence: Path,
    blocker: str,
) -> None:
    images = evidence / blocker
    scan = next(iter(load_fluxdep_session(str(notebook_work)).spectrums.values()))
    match blocker:
        case "no-points":
            spectrums = {"aligned.h5": replace(scan, points=None, region_mask=None)}
        case "unusable-grid":
            single_row = next(
                iter(load_fluxdep_session(str(limited_work)).spectrums.values())
            )
            spectrums = {
                "single-row.h5": replace(
                    single_row,
                    alignment=scan.alignment,
                    region_mask=np.ones(single_row.signals.shape, dtype=bool),
                )
            }
        case "unaligned-points":
            spectrums = {
                "aligned.h5": scan,
                "unaligned.h5": replace(scan, alignment=None),
            }
        case "no-alignment":
            spectrums = {"unaligned.h5": replace(scan, alignment=None)}
        case _:
            raise ValueError(f"Unknown search blocker: {blocker}")
    path = tmp_path / f"{blocker}.h5"
    save_fluxdep_session(
        str(path),
        FluxdepSession(spectrums=spectrums, fit=FluxdepFit(params=(5.0, 1.0, 0.5))),
    )
    with _window(qapp) as driver:
        driver.click("Open…")
        _pick_path(driver.dialog("Open Fluxdep session"), path, "&Open")
        assert driver.status().text == f"Opened {path}"
        driver.screenshot(images / "01-opened.png")

        driver.select_tab("Fit")
        driver.screenshot(images / "02-fit-stages.png")
        search_stage = "fluxdep.fit.stage.search"
        if blocker != "no-points":
            assert not driver.observe(object_name="fluxdep.fit.stage.filter").enabled
        if blocker == "no-alignment":
            assert not driver.observe(object_name=search_stage).enabled
            return

        assert driver.observe(object_name=search_stage).enabled
        driver.click(object_name=search_stage)
        driver.screenshot(images / "03-export-ready.png")
        assert not driver.observe(object_name="fluxdep.fit.search").enabled
        assert not driver.observe(object_name="fluxdep.fit.search_db").enabled
        assert not driver.observe(object_name="fluxdep.fit.bounds_preset").enabled
        output = path.with_suffix(".json")
        driver.enter_text(value=str(output), object_name="fluxdep.fit.predictor_path")
        assert driver.observe(object_name="fluxdep.fit.export_params").enabled
        driver.click(object_name="fluxdep.fit.export_params")
        assert (
            "Predictor written"
            in driver.observe(object_name="fluxdep.fit.export_message").text
        )
        assert output.is_file()
        driver.screenshot(images / "04-exported.png")


@pytest.fixture
def export_entry(tmp_path: Path) -> Generator[ResultEntry]:
    kind = "qubit/fluxonium"
    component_registry.register(kind, ComponentSchema)
    try:
        entry = ResultEntry.create(
            "entry", result_root=tmp_path, database_root=tmp_path
        )
        params = entry.parameters()
        params.add_component("Q1", kind=kind)
        params.add_component("Q2", kind=kind)
        entry.aliases().save(EntryAliases(aliases={"qubit": "Q1"}))
        yield entry
    finally:
        component_registry.unregister(kind)


def test_export_selections_stay_in_this_window_when_opening_other_work(
    qapp: QApplication, notebook_work: Path, tmp_path: Path, export_entry: ResultEntry
) -> None:
    predictor = str(tmp_path / "predictor.json")
    predictor_field = "fluxdep.fit.predictor_path"
    entry_field = "analysis.export.entry_path"
    qubit_field = "analysis.export.qubit"
    other_work = copyfile(notebook_work, tmp_path / "other.h5")
    with _window(qapp, work_path=notebook_work) as driver:
        driver.select_tab("Fit")
        driver.click(object_name="fluxdep.fit.stage.search")
        driver.enter_text(value=predictor, object_name=predictor_field)
        driver.enter_text(value=str(export_entry.result_path), object_name=entry_field)
        driver.choose_option(object_name=qubit_field, value="Q2")
        driver.click("Open…")
        _pick_path(driver.dialog("Open Fluxdep session"), other_work, "&Open")
        assert driver.status().text == f"Opened {other_work}"
        driver.select_tab("Fit")
        driver.click(object_name="fluxdep.fit.stage.search")
        assert driver.text_input(object_name=predictor_field).text == predictor
        assert driver.text_input(object_name=entry_field).text == str(
            export_entry.result_path
        )
        assert driver.observe(object_name=qubit_field).text == "Q2"
        driver.screenshot(tmp_path / "01-reopened-work.png")

    with _window(qapp, work_path=notebook_work) as driver:
        driver.select_tab("Fit")
        driver.click(object_name="fluxdep.fit.stage.search")
        assert driver.text_input(object_name=predictor_field).text == ""
        assert driver.text_input(object_name=entry_field).text == ""
        assert driver.observe(object_name=qubit_field).text == ""
        driver.screenshot(tmp_path / "02-new-window.png")


def test_open_without_a_usable_grid_still_shows_and_saves_native_points(
    qapp: QApplication,
    limited_work: Path,
    tmp_path: Path,
    evidence: Path,
) -> None:
    path = tmp_path / "rescued.h5"
    images = evidence / "native"
    with _window(qapp) as driver:
        driver.click("Open…")
        _pick_path(driver.dialog("Open Fluxdep session"), limited_work, "&Open")
        assert driver.status().text == f"Opened {limited_work}"
        assert not driver.observe(object_name="fluxdep.stage.sample").enabled
        assert driver.plot_marker_count(object_name="fluxdep.spectrum.preview") == 1
        driver.screenshot(images / "01-native-point-without-grid.png")
        driver.click("Save…")
        _pick_path(driver.dialog("Save Fluxdep session"), path, "&Save")
        assert driver.status().text == f"Saved {path}"
        driver.screenshot(images / "02-saved-native-point.png")
