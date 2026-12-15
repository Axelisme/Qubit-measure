"""Offline user scenarios for the Fluxdep v3 commands and reopened editors."""

import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from qtpy.QtWidgets import QApplication
from zcu_tools.analysis.fluxdep.models import NativePoints
from zcu_tools.analysis.fluxdep.twotone_detect import MergeParams, TwoToneDetectorParams
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.state import FluxDepState
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow
from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner
from zcu_tools.gui.session.adapters.qt_owner_scheduler import QtOwnerScheduler
from zcu_tools.gui.session.ports import BackgroundError
from zcu_tools.resources.fluxdep_session_file import (
    FluxdepAlignment,
    FluxdepSession,
    FluxdepSpectrum,
    FluxdepTwoTonePick,
    save_fluxdep_session,
)

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver

_FILE_FIELD = "fileNameEdit"
_SPECTRUM = "fluxdep.spectrum.select"
_STATUS = "fluxdep.picker.status"
_UNDO = "fluxdep.picker.undo"


@contextmanager
def _window(qapp: QApplication) -> Generator[ComponentDriver]:
    runner = BackgroundRunner()

    def submit(
        work: Callable[[], object],
        done: Callable[[object], None],
        failed: Callable[[BackgroundError], None],
    ) -> None:
        runner.submit(work, on_done=done, on_error=failed)

    ctrl = Controller(
        FluxDepState(),
        interactive_owner=QtOwnerScheduler(),
        interactive_background=submit,
    )
    view = MainWindow(ctrl, interactive_runner=runner)
    view.show()
    try:
        yield ComponentDriver(view)
    finally:
        assert runner.quiesce(timeout_ms=30_000)
        view.close()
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
    dialog.enter_text(value=str(path), object_name=_FILE_FIELD, commit=False)
    assert dialog.text_input(object_name=_FILE_FIELD).text == str(path)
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
            "R38/data.h5 — OneTone · sampled · 0 pts", object_name=_SPECTRUM
        )
        assert (
            "incomplete trace"
            in second.observe(object_name="fluxdep.spectrum.grid_notice").text
        )
        assert not second.observe(object_name="fluxdep.stage.sample").enabled
        assert second.observe("Save…").enabled
        second.screenshot(images / "07-limited-grid.png")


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
