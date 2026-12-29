from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from qtpy.QtWidgets import QGroupBox, QProgressBar
from zcu_tools.analysis.fluxdep.search import DatabaseSearchResult, SearchCancelled
from zcu_tools.gui.app.fluxdep.services.fit import FitService, PbarFactory, SearchInput
from zcu_tools.gui.widgets.spinbox import FiniteFloatSpinBox

from tests.gui._qt_waits import qt_until
from tests.gui.app.fluxdep._search_result import perfect_fit_for_capture
from tests.gui.app.fluxdep.ui._fit_window import (
    CAPTION,
    SEARCH,
    SEARCH_STAGE,
    SHOW_STAGE,
    STATUS,
    FitWindow,
)
from tests.gui.app.fluxdep.ui._fit_window import (
    fit_window as fit_window,
)

_DB = "fluxdep.fit.search_db"
_PRESET = "fluxdep.fit.bounds_preset"
_CANCEL = "fluxdep.fit.cancel"
_DIRECT = "fluxdep.fit.transitions.transitions"
_MIRROR = "fluxdep.fit.transitions.mirror"
_SAMPLE_F = "fluxdep.fit.sample_f"


def _bounds(host: FitWindow) -> list[float]:
    # Anonymous spinboxes have no selector and the driver exposes no numeric value for them.
    form = next(
        box
        for box in host.view.findChildren(QGroupBox)
        if box.title() == "Search parameters"
    )
    return [
        float(box.text())
        for box in form.findChildren(FiniteFloatSpinBox)
        if box.isVisible()
    ]


def _synthetic_kernel(
    service: FitService,
    inputs: SearchInput,
    *,
    pbar_factory: PbarFactory | None = None,
    cancel_requested=None,
) -> DatabaseSearchResult:
    assert pbar_factory is not None
    progress = pbar_factory(total=10, desc="Database")
    progress.update(3)
    return perfect_fit_for_capture(inputs)


def test_fill_search_and_preset_then_see_diagnostics_and_overlay(
    fit_window: FitWindow,
    search_database_hdf5: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = fit_window
    driver = host.driver
    draft = str(tmp_path / "draft.h5")
    driver.enter_text(value=draft, object_name=_DB, commit=False)
    assert driver.text_input(object_name=_DB).text == draft
    driver.click(object_name="fluxdep.fit.search_db_browse")
    chooser = driver.dialog("Select search DB")
    chooser.click("Cancel")
    assert driver.text_input(object_name=_DB).text == draft
    driver.click(object_name="fluxdep.fit.search_db_browse")
    chooser = driver.dialog("Select search DB")
    chooser.enter_text(
        value=search_database_hdf5, object_name="fileNameEdit", commit=False
    )
    assert chooser.text_input(object_name="fileNameEdit").text == search_database_hdf5
    chooser.click("&Open")
    assert driver.text_input(object_name=_DB).text == search_database_hdf5

    driver.choose_option(value="integer", object_name=_PRESET)
    assert driver.observe(object_name=_PRESET).text == "integer"
    assert _bounds(host) == [3.0, 6.0, 0.8, 2.0, 0.08, 0.2]
    box = next(w for w in driver.visible().widgets if w.kind == "FiniteFloatSpinBox")
    assert box.bounds is not None
    x, y, w, _ = box.bounds
    driver.click_at(x + w - 8, y + 4)  # EJ lower bound's up arrow.
    assert _bounds(host) == pytest.approx([3.1, 6.0, 0.8, 2.0, 0.08, 0.2])
    assert driver.observe(object_name=_PRESET).text == "custom"
    driver.enter_text(value="(0,1),(0,2)", object_name=_DIRECT, commit=False)
    assert driver.text_input(object_name=_DIRECT).text == "(0,1),(0,2)"
    # Replace the numeric kernel, not the form/capture/publication. Diagnostics
    # use the entered bounds delivered to this worker.
    monkeypatch.setattr(FitService, "compute_search", _synthetic_kernel)
    host.start_search()
    assert driver.observe(object_name=_CANCEL).enabled
    work = host.background.work
    assert work is not None
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(work).result()
    # The unnamed Qt progress bar's numeric value has no driver snapshot.
    bar = next(bar for bar in host.view.findChildren(QProgressBar) if bar.isVisible())
    qt_until(lambda: bar.value() == 3, label="Search progress delivered")
    assert bar.maximum() == 10
    host.background.deliver(result)
    assert driver.observe(object_name=STATUS).text == CAPTION
    assert driver.observe(object_name=SEARCH_STAGE).checked
    assert not any(w.kind == "QProgressBar" for w in driver.visible().widgets)
    diagnostic = driver.plots().axes
    assert [axes.xlabel for axes in diagnostic] == [
        "Flux",
        "EJ (GHz)",
        "EC (GHz)",
        "EL (GHz)",
    ]
    assert diagnostic[1].xlim == pytest.approx((3.1, 6.0))
    assert not driver.observe(object_name=_CANCEL).enabled
    assert driver.observe(object_name=SEARCH).enabled
    host.stage(SHOW_STAGE)
    assert driver.observe(object_name="fluxdep.show.result").text == (
        f"{CAPTION} GHz\nExplained 4 of 4 points\n    transitions 0-1    4"
    )
    assert driver.plot_marker_count(object_name="fluxdep.show.canvas") >= 2
    assert "0 -> 1" in driver.legends().texts
    assert driver.plots().axes[0].visible_curves >= 1


def test_search_explains_and_waits_for_required_frequency(
    fit_window: FitWindow,
) -> None:
    driver = fit_window.driver
    assert driver.observe(object_name=SEARCH).enabled
    driver.enter_text(value="(0,1)", object_name=_MIRROR, commit=False)
    assert driver.text_input(object_name=_MIRROR).text == "(0,1)"
    assert driver.observe(object_name=f"{_SAMPLE_F}.required").visible
    assert not driver.observe(object_name=SEARCH).enabled
    driver.enter_text(value="9.0", object_name=_SAMPLE_F, commit=False)
    assert float(driver.text_input(object_name=_SAMPLE_F).text) == 9.0
    assert not driver.observe(object_name=f"{_SAMPLE_F}.required").visible
    assert driver.observe(object_name=SEARCH).enabled


def test_cancel_discards_previous_fit_and_allows_another_search(
    fit_window: FitWindow,
) -> None:
    host = fit_window
    driver = host.driver
    host.start_search()
    host.finish_search()
    host.start_search()
    assert not driver.observe(object_name=SHOW_STAGE).enabled
    driver.click(object_name=_CANCEL)
    # Run the real cancelled worker, rather than assuming that the button sends a cancellation.
    work = host.background.work
    assert work is not None
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        pytest.raises(SearchCancelled) as error,
    ):
        pool.submit(work).result()
    host.background.fail(error.value)
    qt_until(
        lambda: driver.observe(object_name=STATUS).text == "Search cancelled.",
        label="Search cancellation",
    )
    assert not driver.observe(object_name=_CANCEL).enabled
    assert not driver.observe(object_name=SHOW_STAGE).enabled
    assert driver.observe(object_name=SEARCH).enabled
    host.start_search()
    host.finish_search(ej=6.0)


def test_rejected_input_keeps_fit_but_started_failure_does_not(
    fit_window: FitWindow, search_database_hdf5: str, tmp_path: Path
) -> None:
    host = fit_window
    driver = host.driver
    host.start_search()
    host.finish_search()
    missing = str(tmp_path / "missing-db.h5")
    driver.enter_text(value=missing, object_name=_DB, commit=False)
    assert driver.text_input(object_name=_DB).text == missing
    driver.click(object_name=SEARCH)
    assert driver.observe(object_name=STATUS).text == f"Search DB not found: {missing}"
    host.stage(SHOW_STAGE)
    assert driver.observe(object_name="fluxdep.show.result").text.startswith(CAPTION)
    host.stage(SEARCH_STAGE)
    driver.enter_text(value=search_database_hdf5, object_name=_DB, commit=False)
    assert driver.text_input(object_name=_DB).text == search_database_hdf5
    host.start_search()
    assert not driver.observe(object_name=SHOW_STAGE).enabled
    host.background.fail(RuntimeError("No valid candidate found in database"))
    status = driver.observe(object_name=STATUS).text
    assert "No match found" in status and "Widen" in status
    assert not driver.observe(object_name=SHOW_STAGE).enabled
    assert not driver.observe(object_name=_CANCEL).enabled
    assert driver.observe(object_name=SEARCH).enabled
    host.start_search()
    host.finish_search(ej=6.0)
