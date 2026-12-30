from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication, QMessageBox, QWidget
from zcu_tools.analysis.fluxdep.models import NativePoints
from zcu_tools.analysis.fluxdep.search import ExplainedPoints, TransitionPoints
from zcu_tools.resources import fluxdep_session_file
from zcu_tools.resources.entry import ResultEntry
from zcu_tools.resources.fluxdep_session_file import (
    FluxdepFit,
    FluxdepSession,
    load_fluxdep_session,
    save_fluxdep_session,
)

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.analysis_project._native import native_spectrum_file
from tests.gui.app.fluxdep._interactive_runtime import InteractiveQueue
from tests.gui.app.fluxdep._window import SPECTRUM_CHOICE
from tests.gui.app.fluxdep.ui._export_fields import ENTRY, PREDICTOR, QUBIT
from tests.gui.app.fluxdep.ui._session_driver import pick_session_path, session_window

_OPEN = "Open Fluxdep session"
_SAVE = "Save Fluxdep session"
_PREVIEW = "fluxdep.spectrum.preview"
_SAMPLE = "fluxdep.stage.sample"
_STATUS = "fluxdep.picker.status"
_UNDO = "fluxdep.picker.undo"
_DB = "fluxdep.fit.search_db"
_SEARCH_STAGE = "fluxdep.fit.stage.search"
_SHOW_STAGE = "fluxdep.fit.stage.show"
_RESULT = "fluxdep.show.result"
_RESULT_SCROLL = "fluxdep.show.result_scroll"


@pytest.fixture(autouse=True)
def work_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def nonblocking_file_error(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    messages: list[QMessageBox] = []

    def present(
        parent: QWidget, title: str, message: str
    ) -> QMessageBox.StandardButton:
        # Present the same real modal without a nested event loop so the driver can answer it.
        box = QMessageBox(
            QMessageBox.Icon.Critical,
            title,
            message,
            QMessageBox.StandardButton.Ok,
            parent,
        )
        messages.append(box)
        box.open()
        return QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QMessageBox, "critical", present)
    yield
    for box in messages:
        box.close()
        box.deleteLater()


def _open_from_chooser(driver: ComponentDriver, path: Path) -> None:
    pick_session_path(driver.dialog(_OPEN), path, "&Open")
    assert driver.status().text == f"Opened {path}"
    assert driver.tabs("Spectra").current == "Spectra"
    assert driver.observe(object_name=_PREVIEW).visible


def _open(driver: ComponentDriver, path: Path) -> None:
    driver.click("Open…")
    _open_from_chooser(driver, path)


def _fit_stage(driver: ComponentDriver, stage: str) -> None:
    driver.click(object_name=stage)
    assert driver.observe(object_name=stage).checked


def _fit(driver: ComponentDriver, stage: str) -> None:
    driver.select_tab("Fit")
    assert driver.tabs("Fit").current == "Fit"
    _fit_stage(driver, stage)


def _dirty_settings(driver: ComponentDriver, database: str) -> None:
    _fit(driver, _SEARCH_STAGE)
    driver.enter_text(value=database, object_name=_DB, commit=False)
    assert driver.text_input(object_name=_DB).text == database


def _unsaved(driver: ComponentDriver) -> ComponentDriver:
    prompt = driver.dialog("Unsaved changes")
    for choice in ("Save", "Don't save", "Cancel"):
        assert prompt.observe(choice).enabled
    return prompt


def _disk_full(*args, **kwargs) -> None:
    raise OSError("no space for work file")


def _accept_replace(driver: ComponentDriver, path: Path, decision: str) -> None:
    assert any(
        str(path) in text
        for item in driver.dialogs()
        if item.title == "Replace session?"
        for text in item.texts
    )
    driver.dialog("Replace session?").click(decision)


def _close_save_error(driver: ComponentDriver) -> None:
    assert any(
        "no space for work file" in text
        for item in driver.dialogs()
        if item.title == "Save failed"
        for text in item.texts
    )
    driver.dialog("Save failed").click("OK")
    assert driver.dialogs() == ()


def test_save_suggests_source_then_recalls_last_success_and_protects_occupied_file(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    nonblocking_file_error: None,
) -> None:
    native_spectrum_file(tmp_path / "scan.h5", None)
    previous = tmp_path / "my-analysis.h5"
    existing = tmp_path / "occupied.h5"
    existing.write_bytes(b"previous user file")
    with session_window(qapp) as driver:
        driver.click("Add spectrum…")
        load = driver.dialog("Load spectrum")
        load.choose_file("File…", Path("scan.h5"), chooser_title="Load spectrum")
        assert load.observe("OK").enabled
        load.click("OK")
        assert driver.observe(object_name=SPECTRUM_CHOICE).text.startswith(
            f"1/1 · {tmp_path.name}/scan.h5"
        )

        driver.click("Save…")
        chooser = driver.dialog(_SAVE)
        assert (
            chooser.text_input(object_name="fileNameEdit").text == "scan_fluxdep.hdf5"
        )
        pick_session_path(chooser, previous, "&Save")
        assert driver.status().text == f"Saved {previous}"

        driver.click("Save…")
        chooser = driver.dialog(_SAVE)
        assert chooser.text_input(object_name="fileNameEdit").text == previous.name
        pick_session_path(chooser, existing, "&Save")
        _accept_replace(driver, existing, "Cancel")
        assert driver.dialogs() == () and existing.read_bytes() == b"previous user file"

        driver.click("Save…")
        pick_session_path(driver.dialog(_SAVE), existing, "&Save")
        # Only the final file replacement can fail like a full disk.
        with monkeypatch.context() as patch:
            patch.setattr(fluxdep_session_file, "atomic_replace", _disk_full)
            _accept_replace(driver, existing, "Replace")
        _close_save_error(driver)
        assert existing.read_bytes() == b"previous user file"

        driver.click("Save…")
        chooser = driver.dialog(_SAVE)
        assert chooser.text_input(object_name="fileNameEdit").text == previous.name
        pick_session_path(chooser, existing, "&Save")
        _accept_replace(driver, existing, "Replace")
        assert driver.status().text == f"Saved {existing}"


def _observe_long_result(driver: ComponentDriver) -> None:
    result = driver.observe(object_name=_RESULT)
    lines = result.text.splitlines()
    assert lines[:3] == [
        "EJ=5.000  EC=1.000  EL=0.500 GHz",
        "Explained 1 of 2 points",
        "    transitions 0-1    1",
    ]
    assert len(lines) == 38 and lines[-1] == "    transitions 0-36    0"
    area = driver.observe(object_name=_RESULT_SCROLL).bounds
    assert area is not None and result.bounds is not None
    assert driver.scroll_area(object_name=_RESULT_SCROLL).vertical_scrollable
    limits = driver.observe("y limits")
    for _ in range(9):
        driver.press_key(Qt.Key.Key_PageDown, object_name=_RESULT_SCROLL)
    last = driver.observe(object_name=_RESULT).bounds
    assert last is not None and last[1] < result.bounds[1]
    assert last[1] + last[3] <= area[1] + area[3]
    assert driver.observe("y limits") == limits


def _write_legacy_and_detailed_work(
    notebook_work: Path, tmp_path: Path
) -> tuple[Path, Path]:
    work = load_fluxdep_session(str(notebook_work))
    valid, limited = work.spectrums.values()
    limited = replace(
        limited,
        dev_values=np.array([0.0, 1.0]),
        signals=np.full((2, limited.freqs_ghz.size), np.nan, dtype=complex),
        points=NativePoints(dev_values=np.array([1.0]), freqs=np.array([4.5])),
        region_mask=np.zeros((2, limited.freqs_ghz.size), dtype=bool),
    )
    old = tmp_path / "old.h5"
    legacy = FluxdepFit(params=(3.0, 1.1, 0.4))
    save_fluxdep_session(
        str(old), FluxdepSession(spectrums={"previous.h5": valid}, fit=legacy)
    )
    updated = tmp_path / "updated.h5"
    detailed = FluxdepFit(
        params=(5.0, 1.0, 0.5),
        explained=ExplainedPoints(
            1,
            2,
            tuple(
                TransitionPoints(f"transitions 0-{level}", int(level == 1))
                for level in range(1, 37)
            ),
        ),
    )
    save_fluxdep_session(
        str(updated),
        replace(
            work,
            spectrums={"/archive/active/data.h5": valid, "limited.h5": limited},
            fit=detailed,
        ),
    )
    return old, updated


def _observe_restored_sample_and_filter(driver: ComponentDriver) -> None:
    assert driver.plot_marker_count(object_name=_PREVIEW) == 2
    assert not driver.observe(object_name=_SAMPLE).checked
    driver.click(object_name=_SAMPLE)
    assert driver.observe(object_name=_SAMPLE).checked
    assert driver.text_input(object_name="fluxdep.picker.min_spacing_mhz").text == "27"
    assert driver.plot_marker_count(object_name="fluxdep.picker.spectrum") == 2
    assert not driver.observe(object_name=_UNDO).enabled
    _fit(driver, "fluxdep.fit.stage.filter")
    assert "Points: 1/3" in driver.observe(object_name=_STATUS).text
    assert not driver.observe(object_name=_UNDO).enabled


def test_open_replaces_work_restores_published_editors_and_keeps_export_fields_local(
    qapp: QApplication,
    notebook_work: Path,
    tmp_path: Path,
    export_entry: ResultEntry,
) -> None:
    old, updated = _write_legacy_and_detailed_work(notebook_work, tmp_path)
    destination = str(tmp_path / "my-predictor.json")
    entry = str(export_entry.result_path)
    with session_window(qapp) as driver:
        _open(driver, old)
        _fit(driver, _SHOW_STAGE)
        assert (
            driver.observe(object_name=_RESULT).text
            == "EJ=3.000  EC=1.100  EL=0.400 GHz"
        )
        _fit_stage(driver, _SEARCH_STAGE)
        driver.enter_text(value=destination, object_name=PREDICTOR)
        assert driver.text_input(object_name=PREDICTOR).text == destination
        driver.enter_text(value=entry, object_name=ENTRY)
        assert driver.text_input(object_name=ENTRY).text == entry
        driver.choose_option(value="Q1", object_name=QUBIT)
        assert driver.observe(object_name=QUBIT).text == "Q1"

        _open(driver, updated)
        assert (
            driver.observe(object_name=SPECTRUM_CHOICE).text
            == "1/2 · active/data.h5 — TwoTone · sampled · 2 pts · 1 excluded"
        )
        _observe_restored_sample_and_filter(driver)
        _fit_stage(driver, _SHOW_STAGE)
        _observe_long_result(driver)
        _fit_stage(driver, _SEARCH_STAGE)
        assert driver.text_input(object_name=PREDICTOR).text == destination
        assert driver.text_input(object_name=ENTRY).text == entry
        assert driver.observe(object_name=QUBIT).text == "Q1"
        driver.select_tab("Spectra")
        assert driver.tabs("Spectra").current == "Spectra"
        limited_caption = "2/2 · limited.h5 — OneTone · sampled · 1 pts · 1 excluded"
        driver.select_combo(limited_caption, object_name=SPECTRUM_CHOICE)
        assert driver.observe(object_name=SPECTRUM_CHOICE).text == limited_caption
        assert (
            "incomplete trace"
            in driver.observe(object_name="fluxdep.spectrum.grid_notice").text
        )
        assert not driver.observe(object_name=_SAMPLE).enabled
        assert driver.plot_marker_count(object_name=_PREVIEW) == 1

    with session_window(qapp, work_path=updated) as other:
        _fit(other, _SEARCH_STAGE)
        assert other.text_input(object_name=PREDICTOR).text == ""
        assert other.text_input(object_name=ENTRY).text == ""
        assert other.observe(object_name=QUBIT).text == ""


def test_open_checks_unsaved_work_and_aborts_on_save_failure(
    qapp: QApplication,
    notebook_work: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    nonblocking_file_error: None,
) -> None:
    destination = tmp_path / "next.h5"
    current = load_fluxdep_session(str(notebook_work))
    save_fluxdep_session(
        str(destination),
        replace(
            current, spectrums={"next-scan": next(iter(current.spectrums.values()))}
        ),
    )
    database = str(tmp_path / "unsaved.h5")
    with session_window(qapp, work_path=notebook_work) as driver:
        _dirty_settings(driver, database)
        driver.click("Open…")
        _unsaved(driver).click("Cancel")
        assert driver.dialogs() == ()
        assert driver.text_input(object_name=_DB).text == database

        driver.click("Open…")
        _unsaved(driver).click("Save")
        pick_session_path(driver.dialog(_SAVE), notebook_work, "&Save")
        # Only the final file replacement can fail like a full disk.
        with monkeypatch.context() as patch:
            patch.setattr(fluxdep_session_file, "atomic_replace", _disk_full)
            _accept_replace(driver, notebook_work, "Replace")
        _close_save_error(driver)
        assert driver.tabs("Fit").current == "Fit"
        assert driver.text_input(object_name=_DB).text == database

        driver.click("Open…")
        _unsaved(driver).click("Don't save")
        _open_from_chooser(driver, destination)
        assert driver.observe(object_name=SPECTRUM_CHOICE).text.startswith(
            "1/1 · next-scan"
        )
        _dirty_settings(driver, database)
        driver.click("Open…")
        _unsaved(driver).click("Save")
        copy = tmp_path / "saved-draft.h5"
        pick_session_path(driver.dialog(_SAVE), copy, "&Save")
        _open_from_chooser(driver, notebook_work)
        assert driver.observe(object_name=SPECTRUM_CHOICE).text.startswith("1/2 · ")
        _open(driver, copy)
        _fit(driver, _SEARCH_STAGE)
        assert driver.text_input(object_name=_DB).text == database


def test_close_cancel_and_failed_save_leave_the_window_open_until_save_succeeds(
    qapp: QApplication,
    notebook_work: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    nonblocking_file_error: None,
) -> None:
    database = str(tmp_path / "saved-setting.h5")
    with session_window(qapp, work_path=notebook_work) as driver:
        _dirty_settings(driver, database)
        driver.close_window()
        _unsaved(driver).click("Cancel")
        assert driver.dialogs() == ()
        assert driver.text_input(object_name=_DB).text == database

        driver.close_window()
        _unsaved(driver).click("Save")
        pick_session_path(driver.dialog(_SAVE), notebook_work, "&Save")
        # Only the final file replacement can fail like a full disk.
        with monkeypatch.context() as patch:
            patch.setattr(fluxdep_session_file, "atomic_replace", _disk_full)
            _accept_replace(driver, notebook_work, "Replace")
        _close_save_error(driver)
        assert driver.text_input(object_name=_DB).text == database
        assert driver.observe("Open…").enabled

        driver.close_window()
        _unsaved(driver).click("Save")
        pick_session_path(driver.dialog(_SAVE), notebook_work, "&Save")
        _accept_replace(driver, notebook_work, "Replace")
        assert driver.visible().widgets == () and driver.dialogs() == ()

    with session_window(qapp, work_path=notebook_work) as reopened:
        _fit(reopened, _SEARCH_STAGE)
        assert reopened.text_input(object_name=_DB).text == database


def test_reopened_sample_undo_recovers_saved_points_but_failed_edit_is_not_saved_preview(
    qapp: QApplication,
    notebook_work: Path,
) -> None:
    jobs = InteractiveQueue()
    with session_window(qapp, interactive_jobs=jobs) as driver:
        _open(driver, notebook_work)
        driver.click(object_name=_SAMPLE)
        assert driver.observe(object_name=_SAMPLE).checked
        qt_until(lambda: bool(jobs.jobs), label="background for reopened Sample queued")
        jobs.jobs.pop(0).complete()
        canvas = "fluxdep.picker.spectrum"
        assert driver.plot_marker_count(object_name=canvas) == 2
        driver.click("Erase all")
        assert not driver.observe("Save…").enabled
        assert driver.plot_marker_count(object_name=canvas) == 0
        erase = jobs.jobs.pop(0)
        driver.click(object_name=_UNDO)
        assert driver.observe("Save…").enabled
        assert driver.observe(object_name=_STATUS).text.startswith("Saved points: 2")
        assert driver.plot_marker_count(object_name=canvas) == 2
        erase.complete()
        assert driver.plot_marker_count(object_name=canvas) == 2
        _fit(driver, "fluxdep.fit.stage.filter")
        assert "Points: 1/2" in driver.observe(object_name=_STATUS).text
        driver.select_tab("Spectra")
        assert driver.observe(object_name=_SAMPLE).checked
        index = len(jobs.jobs)
        driver.click("Erase all")
        assert not driver.observe("Save…").enabled
        jobs.jobs.pop(index).on_error(RuntimeError("detection failed"))
        sample = driver.observe(object_name=_SAMPLE)
        assert "unpublished" in sample.text and "detection failed" in sample.tooltip
        assert "2 pts · 1 excluded" in driver.observe(object_name=SPECTRUM_CHOICE).text
        driver.click(object_name="fluxdep.stage.align")
        assert driver.observe(object_name="fluxdep.stage.align").checked
        driver.click(object_name=_SAMPLE)
        assert driver.observe(object_name=_SAMPLE).checked
        assert not driver.observe(object_name=_STATUS).text.startswith("Saved points")
        assert driver.plot_marker_count(object_name=canvas) == 0
