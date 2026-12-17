"""Offline Show-stage summaries through the Search, Open and Save controls."""

from dataclasses import replace
from pathlib import Path

import h5py
import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication
from zcu_tools.analysis.fluxdep.search import (
    ExplainedPoints,
    FitCandidate,
    TransitionPoints,
)
from zcu_tools.resources.fluxdep_session_file import (
    FluxdepFit,
    load_fluxdep_session,
    save_fluxdep_session,
)

from tests.gui._qt_waits import qt_until
from tests.gui.app.fluxdep.ui._session_driver import (
    install_synthetic_search,
    pick_session_path,
    session_window,
)

_FILTER_STATUS = "fluxdep.picker.status"
_SEARCH_STAGE = "fluxdep.fit.stage.search"
_SHOW_STAGE = "fluxdep.fit.stage.show"
_SEARCH = "fluxdep.fit.search"
_SEARCH_STATUS = "fluxdep.fit.status"
_PARAMS = "EJ=5.000  EC=1.000  EL=0.500"

_SHOW_RESULT = "fluxdep.show.result"
_SHOW_RESULT_SCROLL = "fluxdep.show.result_scroll"
_SHOW_PARAMS = f"{_PARAMS} GHz"
_SHOW_COUNTS = (
    "Explained 2 of 2 points",
    "    transitions 0-1    2",
    "    transitions 0-2    0",
)


@pytest.mark.parametrize(
    "runner_up", [False, True], ids=["winner-only", "with-runner-up"]
)
def test_show_search_result_and_reopen_saved_counts(
    qapp: QApplication,
    notebook_work: Path,
    search_database_hdf5: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evidence: Path,
    runner_up: bool,
) -> None:
    candidate = FitCandidate((4.7, 1.1, 0.6), 0.205) if runner_up else None
    install_synthetic_search(monkeypatch, zero_point_line=True, next_best=candidate)
    path = tmp_path / "result.h5"
    with session_window(qapp) as driver:
        driver.resize_window(1300, 850)
        driver.click("Open…")
        pick_session_path(driver.dialog("Open Fluxdep session"), notebook_work, "&Open")
        driver.select_tab("Fit")
        driver.click("Restore all")
        qt_until(
            lambda: (
                "Points: 2/2 kept" in driver.observe(object_name=_FILTER_STATUS).text
            ),
            label="Filter kept both points",
        )
        driver.click(object_name=_SEARCH_STAGE)
        driver.enter_text(
            value=search_database_hdf5, object_name="fluxdep.fit.search_db"
        )
        driver.enter_text("Direct (f)", "(0,1),(0,2)")
        driver.click(object_name=_SEARCH)
        qt_until(
            lambda: driver.observe(object_name=_SEARCH_STATUS).text == _PARAMS,
            label="synthetic search finished",
        )
        driver.click(object_name=_SHOW_STAGE)
        runner_line = (
            ("Next best: (4.700, 1.100, 0.600), 82% of this score",)
            if runner_up
            else ()
        )
        result = driver.observe(object_name=_SHOW_RESULT)
        assert result.text.splitlines() == [_SHOW_PARAMS, *runner_line, *_SHOW_COUNTS]
        assert result.caption_fits
        image = "result-with-runner-up.png" if runner_up else "result-winner-only.png"
        driver.screenshot(evidence / image)
        if not runner_up:
            return

        driver.click("Save…")
        pick_session_path(driver.dialog("Save Fluxdep session"), path, "&Save")
        assert driver.status().text == f"Saved {path}"
        driver.screenshot(evidence / "result-saved.png")

    with session_window(qapp) as driver:
        driver.resize_window(1300, 850)
        driver.click("Open…")
        pick_session_path(driver.dialog("Open Fluxdep session"), path, "&Open")
        assert driver.status().text == f"Opened {path}"
        driver.select_tab("Fit")
        driver.click(object_name=_SHOW_STAGE)
        result = driver.observe(object_name=_SHOW_RESULT)
        assert result.text.splitlines() == [_SHOW_PARAMS, *_SHOW_COUNTS]
        driver.screenshot(evidence / "result-reopened.png")


@pytest.mark.parametrize("long_result", [False, True], ids=["legacy", "70-transitions"])
def test_show_existing_fit_result(
    qapp: QApplication,
    notebook_work: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evidence: Path,
    long_result: bool,
) -> None:
    install_synthetic_search(monkeypatch)
    path = tmp_path / "existing.h5"
    work = load_fluxdep_session(str(notebook_work))
    transitions = (
        tuple(
            TransitionPoints(f"transitions 0-{level}", 2 if level == 1 else 0)
            for level in range(1, 71)
        )
        if long_result
        else ()
    )
    fit = FluxdepFit(
        params=(5.0, 1.0, 0.5),
        explained=ExplainedPoints(2, 2, transitions) if long_result else None,
    )
    save_fluxdep_session(str(path), replace(work, fit=fit))
    if not long_result:
        with h5py.File(path, "r+") as stored:
            old_fit = stored["fit"]
            assert isinstance(old_fit, h5py.Group)
            old_fit.attrs["best_distance"] = 0.05
            # Load must ignore even the contents of the old diagnostics group.
            old_fit.create_group("quality")

    with session_window(qapp) as driver:
        driver.resize_window(1300, 850)
        driver.click("Open…")
        pick_session_path(driver.dialog("Open Fluxdep session"), path, "&Open")
        assert driver.status().text == f"Opened {path}"
        driver.select_tab("Fit")
        driver.click(object_name=_SHOW_STAGE)
        result = driver.observe(object_name=_SHOW_RESULT)
        if not long_result:
            assert result.text == _SHOW_PARAMS
            driver.screenshot(evidence / "result-legacy.png")
            return

        lines = result.text.splitlines()
        assert lines[:3] == [_SHOW_PARAMS, *_SHOW_COUNTS[:2]]
        assert len(lines) == 72
        assert lines[-1] == "    transitions 0-70    0"
        assert driver.scroll_area(object_name=_SHOW_RESULT_SCROLL).vertical_scrollable
        driver.screenshot(evidence / "result-many-top.png")

        controls = (
            driver.observe("x limits"),
            driver.observe("y limits"),
            driver.observe(object_name="fluxdep.show.transitions.transitions"),
        )
        assert all(control.fully_visible for control in controls)
        area = driver.observe(object_name=_SHOW_RESULT_SCROLL).bounds
        assert area is not None and result.bounds is not None
        _, y, _, height = area
        # The driver sends key events to the scroll area without stealing focus.
        for _ in range(12):
            driver.press_key(Qt.Key.Key_PageDown, object_name=_SHOW_RESULT_SCROLL)
        scrolled = driver.observe(object_name=_SHOW_RESULT).bounds
        assert scrolled is not None and scrolled[1] < result.bounds[1]
        assert scrolled[1] + scrolled[3] <= y + height
        assert controls == (
            driver.observe("x limits"),
            driver.observe("y limits"),
            driver.observe(object_name="fluxdep.show.transitions.transitions"),
        )
        driver.screenshot(evidence / "result-many-bottom.png")
