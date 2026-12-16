"""Verify the fluxdep MainWindow shell and its stage-driven editor."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.text import Text
from PyQt6 import sip
from qtpy.QtCore import QCoreApplication, QEvent, Qt
from zcu_tools.analysis.fluxdep.models import TransitionDict
from zcu_tools.analysis.fluxdep.search import ParamBounds
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.event_bus import InteractiveChangedPayload
from zcu_tools.gui.app.fluxdep.lab import SpectrumLoadLab
from zcu_tools.gui.app.fluxdep.state import FluxDepState
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow

from tests._lab import synthetic_lab
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.analysis_project._native import native_spectrum_file
from tests.gui.app.fluxdep._interactive_runtime import InteractiveQueue
from tests.gui.app.fluxdep._points import synthetic_pick_state
from tests.gui.app.fluxdep._regions import full_regions
from tests.gui.app.fluxdep._search_result import (
    perfect_fit_result,
    synthetic_search_input,
)
from tests.gui.app.fluxdep._window import (
    SPECTRUM_CHOICE,
    close_discarding_changes,
    command,
    current_page,
    editor,
    fit_panel,
    pages,
    show_page,
    stage_button,
)


@pytest.fixture
def interactive_queue() -> InteractiveQueue:
    return InteractiveQueue()


@pytest.fixture
def ctrl(interactive_queue: InteractiveQueue):
    """The Controller the window fixture drives."""
    return Controller(FluxDepState(), interactive_background=interactive_queue.submit)


@pytest.fixture
def window(qapp, ctrl):
    lab = synthetic_lab()
    load_lab = SpectrumLoadLab(lab.fluxdep_experiment_types, lab.recorded_flux_device)
    win = MainWindow(ctrl, load_lab=load_lab)
    yield win
    close_discarding_changes(win)
    win.deleteLater()


_REMOVE = "fluxdep.spectrum.remove"
_ALIGN = "fluxdep.stage.align"
_SAMPLE = "fluxdep.stage.sample"
_CTRL = Qt.KeyboardModifier.ControlModifier


@pytest.fixture
def driver(window, qapp):
    window.show()
    qapp.processEvents()
    return ComponentDriver(window)


@pytest.fixture
def spectrum_evidence(tmp_path):
    return Path(os.environ.get("FLUXDEP_SPECTRUM_EVIDENCE", str(tmp_path)))


def _add_spectrum(driver: ComponentDriver, path: Path, kind: str, evidence: Path):
    driver.click("Add spectrum…")
    dialog = driver.dialog("Load spectrum")
    try:
        dialog.screenshot(evidence / "load-dialog.png")
        dialog.enter_text(value=str(path), object_name="load.file", commit=False)
        dialog.press_key(Qt.Key.Key_Tab, object_name="load.file")
        dialog.select_combo(kind, object_name="load.type")
        dialog.screenshot(evidence / "load-preview.png")
        assert dialog.observe("OK").enabled
    except Exception:
        dialog.click("Cancel")
        raise
    dialog.click("OK")


def test_load_reopens_at_the_folder_cursor_after_accept_and_cancel(
    driver, tmp_path: Path, spectrum_evidence: Path
):
    runs = tmp_path / "runs"
    runs.mkdir()
    native_spectrum_file(
        runs / "a.h5", None, experiment="synthetic/one-old", device_points=6
    )
    outside_filter = native_spectrum_file(runs / "b.h5", None, experiment="T1")
    native_spectrum_file(runs / "c.h5", None, experiment="synthetic/two")
    evidence = spectrum_evidence / "load-location"

    try:
        driver.click("Add spectrum…")
        dialog = driver.dialog("Load spectrum")
        dialog.enter_text(value=str(runs), object_name="load.file", commit=False)
        dialog.press_key(Qt.Key.Key_Tab, object_name="load.file")
        assert dialog.observe(object_name="load.position").text == "1 / 3"
        assert dialog.observe(object_name="load.type").text == "OneTone"
        dialog.screenshot(evidence / "01-first-one-tone.png")
        dialog.click("OK")

        driver.click("Add spectrum…")
        dialog = driver.dialog("Load spectrum")
        dialog.screenshot(evidence / "02-after-ok.png")
        assert dialog.observe(object_name="load.position").text == "1 / 3"
        assert "▶ to continue" in dialog.observe(object_name="load.info").text
        assert not dialog.observe("OK").enabled
        dialog.click("Skip other experiments")
        dialog.click("▶")
        assert dialog.text_input(object_name="load.file").text == str(outside_filter)
        assert dialog.observe(object_name="load.type").text == "OneTone"
        dialog.screenshot(evidence / "03-last-accepted-type.png")
        dialog.select_combo("TwoTone", object_name="load.type")
        dialog.click("Cancel")

        driver.click("Add spectrum…")
        dialog = driver.dialog("Load spectrum")
        dialog.screenshot(evidence / "04-after-cancel.png")
        assert dialog.observe(object_name="load.position").text == "2 / 3"
        assert dialog.observe(object_name="load.type").text == "OneTone"
        dialog.click("▶")
        dialog.screenshot(evidence / "05-resumed-two-tone.png")
        assert dialog.observe(object_name="load.position").text == "3 / 3"
        assert dialog.observe(object_name="load.type").text == "TwoTone"
    finally:
        if any(item.title == "Load spectrum" for item in driver.dialogs()):
            driver.dialog("Load spectrum").click("Cancel")


def test_device_suggestions_follow_loaded_spectra_without_project(
    driver, spectrum_hdf5, tmp_path, spectrum_evidence
):
    evidence = spectrum_evidence / "device-suggestions"
    native = [
        native_spectrum_file(tmp_path / f"scan-{i}.h5", None, device_points=6)
        for i in range(3)
    ]

    def preview(path):
        driver.click("Add spectrum…")
        dialog = driver.dialog("Load spectrum")
        dialog.enter_text(value=str(path), object_name="load.file", commit=False)
        dialog.press_key(Qt.Key.Key_Tab, object_name="load.file")
        return dialog

    try:
        dialog = preview(spectrum_hdf5[0])
        assert dialog.observe(object_name="native_device").text == "unnamed_device"
        dialog.screenshot(evidence / "01-first-labber.png")
        dialog.enter_text(value="   ", object_name="load.device.text", commit=False)
        assert not dialog.observe("OK").enabled
        assert (
            "Enter a device name"
            in dialog.observe(object_name="native_input_error").text
        )
        dialog.screenshot(evidence / "02-blank-device.png")
        dialog.enter_text(value=" bias ", object_name="load.device.text", commit=False)
        assert dialog.observe("OK").enabled
        dialog.screenshot(evidence / "03-typed-device.png")
        dialog.click("OK")

        dialog = preview(native[0])
        assert dialog.observe(object_name="native_device").text == "bias"
        dialog.enter_text(value="coil", object_name="load.device.text", commit=False)
        dialog.screenshot(evidence / "04-native-new-device.png")
        dialog.click("OK")

        dialog = preview(native[1])
        assert dialog.observe(object_name="native_device").text == "coil"
        dialog.choose_option(value="bias", object_name="native_device")
        assert dialog.observe(object_name="native_device").text == "bias"
        dialog.screenshot(evidence / "05-reused-device.png")
        dialog.click("OK")

        dialog = preview(native[2])
        assert dialog.observe(object_name="native_device").text == "bias"
        # The driver requires a unique matching dropdown item.
        dialog.choose_option(value="bias", object_name="native_device")
        dialog.press_key(Qt.Key.Key_Down, object_name="native_device")
        assert dialog.observe(object_name="native_device").text == "coil"
        dialog.screenshot(evidence / "06-deduplicated-options.png")
    finally:
        if any(item.title == "Load spectrum" for item in driver.dialogs()):
            driver.dialog("Load spectrum").click("Cancel")


def _assert_editor_layout(driver: ComponentDriver) -> None:
    editor_bounds = driver.observe(object_name="fluxdep.editor").bounds
    assert editor_bounds is not None
    assert driver.window_size().width() == 1100
    assert 1070 <= editor_bounds[2] <= 1100
    previous_x = -1
    for name in (SPECTRUM_CHOICE, _REMOVE, _ALIGN, _SAMPLE):
        bounds = driver.observe(object_name=name).bounds
        assert bounds is not None
        x, y, width, height = bounds
        assert x > previous_x and y + height <= editor_bounds[1]
        previous_x = x + width


@pytest.fixture
def same_named_sources(spectrum_hdf5, twotone_hdf5, tmp_path):
    one, two = tmp_path / "one-run/data.h5", tmp_path / "two-run/data.h5"
    for source, destination in [(spectrum_hdf5[0], one), (twotone_hdf5, two)]:
        destination.parent.mkdir()
        copyfile(source, destination)
    return one, two


@pytest.mark.parametrize("kind", ["OneTone", "TwoTone"])
def test_sample_opens_before_alignment(
    driver, ctrl, same_named_sources, spectrum_evidence, kind, interactive_queue
):
    evidence = spectrum_evidence / f"unaligned-{kind}"
    path = same_named_sources[0 if kind == "OneTone" else 1]
    name = ctrl.load_spectrum(str(path), kind, "bias")
    ctrl.set_active_spectrum(name)
    assert driver.observe(object_name=_SAMPLE).enabled
    driver.screenshot(evidence / "01-align.png")
    driver.click(object_name=_SAMPLE)
    assert driver.observe(object_name=_ALIGN).text == "1 Align"
    assert driver.observe(object_name=_SAMPLE).text == (
        "2 Sample ✓" if kind == "OneTone" else "2 Sample · computing"
    )
    if kind == "OneTone":
        assert [axes.visible_curves for axes in driver.plots().axes] == [1, 1]
    else:
        interactive_queue.jobs.pop(0).complete()
        assert driver.observe(object_name=_SAMPLE).text == "2 Sample ✓"
        qt_until(
            lambda: bool(interactive_queue.jobs), label="TwoTone preview submitted"
        )
        interactive_queue.jobs.pop(0).complete()
    driver.screenshot(evidence / "02-sample.png")


def _load_spectra_through_dialogs(
    driver: ComponentDriver, one: Path, two: Path, evidence: Path
) -> None:
    """Open Align via each Load dialog and verify the published spectrum captions."""
    assert driver.observe(object_name=SPECTRUM_CHOICE).visible
    remove = driver.observe(object_name=_REMOVE)
    assert remove.visible and not remove.enabled
    assert not driver.observe(object_name=_ALIGN).visible
    assert not driver.observe(object_name=_SAMPLE).visible
    driver.screenshot(evidence / "01-empty.png")

    _add_spectrum(driver, one, "OneTone", evidence / "02-add-one")
    assert driver.observe(object_name=SPECTRUM_CHOICE).text == (
        "one-run/data.h5 — OneTone · aligned · 0 pts"
    )
    assert driver.observe(object_name=_ALIGN).text == "1 Align ✓"
    assert driver.observe(object_name=_SAMPLE).enabled
    _assert_editor_layout(driver)
    driver.screenshot(evidence / "03-one-align.png")

    _add_spectrum(driver, two, "TwoTone", evidence / "04-add-two")
    choice = driver.observe(object_name=SPECTRUM_CHOICE)
    assert (choice.text, choice.tooltip) == (
        "two-run/data.h5 — TwoTone · aligned · 0 pts",
        str(two.resolve()),
    )
    assert driver.observe("Conjugate Line").visible
    driver.screenshot(evidence / "05-two-align.png")


def test_spectrum_dropdown_loads_switches_and_removes_spectra(
    driver, same_named_sources, spectrum_evidence, interactive_queue
):
    evidence = spectrum_evidence / "workflow"
    one, two = same_named_sources
    _load_spectra_through_dialogs(driver, one, two, evidence)
    one_aligned = "one-run/data.h5 — OneTone · aligned · 0 pts"
    driver.click(object_name=_SAMPLE)
    interactive_queue.jobs.pop(0).complete()
    two_sampled = driver.observe(object_name=SPECTRUM_CHOICE).text
    assert two_sampled.startswith("two-run/data.h5 — TwoTone · sampled")
    assert driver.observe(object_name=_SAMPLE).text == "2 Sample ✓"
    _assert_editor_layout(driver)
    driver.screenshot(evidence / "06-two-sample.png")

    driver.click(object_name=SPECTRUM_CHOICE)
    driver.screenshot(evidence / "07-spectrum-options.png")
    driver.press_key(Qt.Key.Key_Escape)
    driver.select_combo(one_aligned, object_name=SPECTRUM_CHOICE)
    choice = driver.observe(object_name=SPECTRUM_CHOICE)
    assert (choice.text, choice.tooltip) == (one_aligned, str(one.resolve()))
    assert driver.observe("Conjugate Line").visible
    driver.screenshot(evidence / "08-resume-one-align.png")

    driver.click("Remove")
    assert driver.observe(object_name=SPECTRUM_CHOICE).text == two_sampled
    assert driver.observe(object_name=_SAMPLE).text == "2 Sample ✓"
    assert driver.observe(object_name=_SAMPLE).checked
    driver.screenshot(evidence / "09-remove-one-resume-two.png")

    driver.click("Remove")
    assert not driver.observe(object_name=_REMOVE).enabled
    assert driver.observe(object_name=SPECTRUM_CHOICE).visible
    assert not driver.observe(object_name=_SAMPLE).visible
    driver.screenshot(evidence / "11-remove-last.png")


def test_interactive_delivery_skips_window_closed_during_emit(qapp, ctrl, caplog):
    def close_window(_payload: InteractiveChangedPayload) -> None:
        assert win.close()
        win.deleteLater()
        QCoreApplication.sendPostedEvents(win, QEvent.Type.DeferredDelete.value)

    # Close from an earlier subscriber while the same event is still in flight.
    subscription = ctrl.bus.subscribe(InteractiveChangedPayload, close_window)
    win = MainWindow(ctrl)
    try:
        ctrl.bus.emit(InteractiveChangedPayload(1, "line", "a", "opened"))
        assert sip.isdeleted(win)
        assert not [
            record
            for record in caplog.records
            if record.name == "zcu_tools.gui.event_bus" and record.exc_info is not None
        ]
    finally:
        subscription.unsubscribe()
        if not sip.isdeleted(win):
            close_discarding_changes(win)
            win.deleteLater()


def test_shell_exposes_top_bar_commands_and_two_pages(window):
    for name in (
        "fluxdep.spectrum.add",
        "fluxdep.session.open",
        "fluxdep.session.save",
        "fluxdep.spectrum.remove",
    ):
        command(window, name)
    tabs = pages(window)
    assert [tabs.tabText(i) for i in range(tabs.count())] == ["Spectra", "Fit"]
    assert current_page(window) == "spectra"


_LONG_NAME = "measurement_start_" + "long_directory_" * 8 + "flux_1534.hdf5"


def test_spectrum_choices_keep_selection_through_edit_and_filter_events(
    qapp, cross_controller, spectrum_evidence
):
    ctrl = cross_controller
    entry = ctrl.state.spectrums["b"]
    ctrl.remove_spectrum("b")
    ctrl.state.put_spectrum(replace(entry, name=_LONG_NAME))
    ctrl.set_active_spectrum(None)
    win = MainWindow(ctrl)
    win.show()
    driver = ComponentDriver(win)
    evidence = spectrum_evidence / "captions"
    long_caption = f"{_LONG_NAME} — TwoTone · sampled · 1 pts"
    try:
        assert driver.observe(object_name=SPECTRUM_CHOICE).enabled
        assert not driver.observe(object_name=_ALIGN).visible
        assert not driver.observe(object_name=_REMOVE).enabled
        driver.screenshot(evidence / "01-unselected.png")

        driver.click(object_name=SPECTRUM_CHOICE)
        driver.screenshot(evidence / "02-long-name-option.png")
        driver.press_key(Qt.Key.Key_Escape)
        driver.select_combo(long_caption, object_name=SPECTRUM_CHOICE)
        assert driver.observe(object_name=SPECTRUM_CHOICE).tooltip == _LONG_NAME
        assert driver.observe(object_name=_ALIGN).checked is False
        assert driver.observe(object_name=_SAMPLE).checked is False
        driver.screenshot(evidence / "03-long-name-selected.png")

        driver.click(object_name=_ALIGN)
        assert driver.observe(object_name=SPECTRUM_CHOICE).text == (long_caption)
        driver.screenshot(evidence / "04-align.png")

        # Publish a Filter result through its app seam while Spectra is visible.
        # The joint cloud is a (3 points), empty, then the long name (1 point).
        ctrl.set_selection(full_regions(ctrl.state, erased={"a": [(2, 1)]}), 0.0)
        assert driver.observe(object_name=SPECTRUM_CHOICE).text == (long_caption)
        driver.select_combo(
            "a — TwoTone · sampled · 3 pts · 1 excluded",
            object_name=SPECTRUM_CHOICE,
        )
        assert driver.observe(object_name=SPECTRUM_CHOICE).text == (
            "a — TwoTone · sampled · 3 pts · 1 excluded"
        )
        driver.screenshot(evidence / "05-filter-excluded.png")

        aligned_caption = long_caption
        driver.select_combo(aligned_caption, object_name=SPECTRUM_CHOICE)
        assert driver.observe(object_name=SPECTRUM_CHOICE).text == aligned_caption
        driver.screenshot(evidence / "06-align-reopened.png")
    finally:
        close_discarding_changes(win)
        win.deleteLater()
        qapp.processEvents()


def test_alignment_display_and_undo_survive_switching_spectra(
    driver, ctrl, same_named_sources, spectrum_evidence
):
    one, two = same_named_sources
    ctrl.load_spectrum(str(one), "OneTone", "bias")
    second = ctrl.load_spectrum(str(two), "TwoTone", "bias")
    ctrl.set_active_spectrum(second)
    driver.click(object_name=_ALIGN)
    driver.click("Swap Lines")
    driver.click("Magnitude only")
    assert driver.observe("Undo").enabled
    driver.screenshot(spectrum_evidence / "align/01-edited.png")

    driver.select_combo(
        "one-run/data.h5 — OneTone · loaded · 0 pts", object_name=SPECTRUM_CHOICE
    )
    driver.screenshot(spectrum_evidence / "align/02-other-spectrum.png")
    driver.select_combo(
        "two-run/data.h5 — TwoTone · aligned · 0 pts", object_name=SPECTRUM_CHOICE
    )
    assert driver.observe("Magnitude only").checked
    assert driver.observe("Undo").enabled
    driver.click("Undo")
    assert driver.observe("Magnitude only").checked
    driver.screenshot(spectrum_evidence / "align/03-undone.png")


def test_onetone_threshold_and_undo_survive_return_from_align(
    qapp, onetone_controller, tmp_path
):
    view = MainWindow(onetone_controller)
    view.show()
    driver = ComponentDriver(view)
    threshold = "fluxdep.picker.threshold"
    status = "fluxdep.picker.status"
    try:
        align = editor(view)
        driver.click(object_name=_SAMPLE)
        sample = editor(view)
        before = driver.observe(object_name=status).text
        assert before == "Threshold: 1, points: 2"
        driver.screenshot(tmp_path / "01-sample-open.png")
        driver.press_key(Qt.Key.Key_End, object_name=threshold)
        assert driver.observe(object_name=status).text == "Threshold: 100, points: 0"
        driver.screenshot(tmp_path / "02-threshold.png")

        driver.click(object_name=_ALIGN)
        assert editor(view) is align
        driver.screenshot(tmp_path / "03-onetone-align.png")
        driver.click(object_name=_SAMPLE)
        assert editor(view) is sample
        assert driver.observe(object_name=status).text == "Threshold: 100, points: 0"
        assert driver.observe("Undo").enabled
        driver.click("Undo")
        assert driver.observe(object_name=status).text == before
        driver.screenshot(tmp_path / "04-undo.png")
    finally:
        close_discarding_changes(view)
        view.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize(
    ("stage", "write", "label"),
    [
        (_ALIGN, "set_alignment", "1 Align"),
        (_SAMPLE, "set_points", "2 Sample"),
        ("fluxdep.fit.stage.filter", "set_selection", "1 Filter"),
    ],
)
def test_stage_shows_write_failure_until_next_publication(
    qapp,
    onetone_controller,
    cross_controller,
    monkeypatch,
    spectrum_evidence,
    stage,
    write,
    label,
):
    ctrl = cross_controller if write == "set_selection" else onetone_controller
    win = MainWindow(ctrl)
    win.resize(1100, 750)
    win.show()
    driver = ComponentDriver(win)

    def unavailable(*_args, **_kwargs):
        raise ValueError("State rejected the result")

    try:
        if write == "set_selection":
            driver.select_tab("Fit")
        else:
            driver.click(object_name=stage)

        def commit(*, retry: bool) -> None:
            if write == "set_alignment":
                driver.enter_text(
                    object_name="fluxdep.picker.half", value="0.3" if retry else "0.4"
                )
            elif write == "set_points":
                driver.press_key(
                    Qt.Key.Key_Home if retry else Qt.Key.Key_End,
                    object_name="fluxdep.picker.threshold",
                )
            else:
                if retry:
                    driver.press_key(
                        Qt.Key.Key_End, object_name="fluxdep.picker.min_distance"
                    )
                else:
                    driver.click("Erase all")

        # MainWindow borrows Controller's owner; it has no injectable publication port.
        with monkeypatch.context() as rejected:
            rejected.setattr(ctrl.state, write, unavailable)
            commit(retry=False)
            status = driver.observe(object_name=stage)
            assert status.text == f"{label} · unpublished"
            assert status.tooltip == "State rejected the result"
            driver.screenshot(spectrum_evidence / f"{write}-unpublished.png")

        commit(retry=True)
        assert driver.observe(object_name=stage).text == f"{label} ✓"
    finally:
        close_discarding_changes(win)
        win.deleteLater()
        qapp.processEvents()


def test_twotone_publication_blocks_navigation_and_exports(
    qapp, twotone_controller, spectrum_evidence
):
    queue = InteractiveQueue()
    ctrl = Controller(twotone_controller.state, interactive_background=queue.submit)
    win = MainWindow(ctrl)
    win.show()
    driver = ComponentDriver(win)
    evidence = spectrum_evidence / "twotone-publication"
    try:
        driver.click(object_name=_SAMPLE)
        assert not driver.observe(object_name=_ALIGN).enabled
        assert driver.observe(object_name=_SAMPLE).text == "2 Sample · computing"
        assert not driver.observe(object_name=_SAMPLE).enabled
        assert not driver.observe(object_name=SPECTRUM_CHOICE).enabled
        assert not driver.observe("Open…").enabled
        assert not driver.observe("Save…").enabled
        driver.screenshot(evidence / "01-computing.png")

        driver.select_tab("Fit")
        assert driver.tabs("Fit").current == "Spectra"
        driver.press_key(Qt.Key.Key_Tab, object_name="fluxdep.pages", modifiers=_CTRL)
        assert driver.tabs("Fit").current == "Spectra"
        driver.screenshot(evidence / "02-fit-tab-blocked.png")

        queue.jobs[0].on_error(RuntimeError("detector ran out of memory"))
        failed = driver.observe(object_name=_SAMPLE)
        assert failed.text == "2 Sample · unpublished"
        assert failed.tooltip == "detector ran out of memory"
        assert driver.observe(object_name=_ALIGN).enabled
        assert driver.observe(object_name=SPECTRUM_CHOICE).enabled
        assert driver.observe("Open…").enabled
        assert driver.observe("Save…").enabled
        driver.screenshot(evidence / "03-unpublished.png")

        # The debounced preview shares this queue; let it enter before the edit
        # so the newest job is the publication.
        qt_until(lambda: len(queue.jobs) == 2, label="TwoTone preview request")
        driver.click("Erase all")
        queue.jobs[-1].complete()
        assert driver.observe(object_name=_SAMPLE).text == "2 Sample ✓"
        assert (
            driver.observe(object_name=SPECTRUM_CHOICE).text
            == "two — TwoTone · sampled · 0 pts"
        )
        driver.screenshot(evidence / "04-published.png")
        driver.press_key(Qt.Key.Key_Tab, object_name="fluxdep.pages", modifiers=_CTRL)
        assert driver.tabs("Fit").current == "Fit"
        driver.screenshot(evidence / "05-fit-after-publication.png")
    finally:
        close_discarding_changes(win)
        win.deleteLater()
        qapp.processEvents()


def test_twotone_width_previews_during_drag_and_publishes_on_release(
    qapp, twotone_controller, spectrum_evidence
):
    queue = InteractiveQueue()
    ctrl = Controller(twotone_controller.state, interactive_background=queue.submit)
    win = MainWindow(ctrl)
    win.show()
    driver = ComponentDriver(win)
    slider = "fluxdep.picker.brush_width"
    radius = "fluxdep.picker.brush_radius"
    evidence = spectrum_evidence / "twotone-width"
    try:
        driver.click(object_name=_SAMPLE)
        queue.jobs.pop(0).complete()
        driver.press_key(Qt.Key.Key_Home, object_name=slider)
        assert driver.observe(object_name=radius).text == "0 MHz"

        bounds = driver.observe(object_name=slider).bounds
        assert bounds is not None
        x, y, width, height = bounds
        start = (x + 7, y + height // 2)
        with driver.hold_at(*start) as move:
            move((x + width // 2, start[1]))
            preview_radius = driver.observe(object_name=radius).text
            assert preview_radius != "0 MHz"
            driver.screenshot(evidence / "01-width-preview.png")

        assert driver.observe(object_name=radius).text == preview_radius
        assert driver.observe(object_name=_SAMPLE).text == "2 Sample ✓"
        driver.screenshot(evidence / "02-width-published.png")
    finally:
        close_discarding_changes(win)
        win.deleteLater()
        qapp.processEvents()


def test_j3_failure_reopens_fit_with_the_last_published_result(
    qapp, twotone_controller, spectrum_evidence
):
    queue = InteractiveQueue()
    ctrl = Controller(twotone_controller.state, interactive_background=queue.submit)
    ctrl.interactive.begin_twotone_pick("two")
    queue.jobs.pop().complete()
    ctrl.set_selection(full_regions(ctrl.state), 0.0)
    ctrl.state.set_fit_result((5.0, 1.0, 0.5))
    win = MainWindow(ctrl)
    win.show()
    driver = ComponentDriver(win)
    search = "fluxdep.fit.search"
    export = "fluxdep.fit.export_params"
    evidence = spectrum_evidence / "twotone-export"
    try:
        driver.select_tab("Fit")
        driver.click(object_name="fluxdep.fit.stage.search")
        assert driver.observe(object_name=search).enabled
        driver.enter_text(
            value="predictor.json", object_name="fluxdep.fit.predictor_path"
        )
        assert driver.observe(object_name=export).enabled
        driver.screenshot(evidence / "01-fresh-fit.png")
        driver.select_tab("Spectra")
        driver.click(object_name=_SAMPLE)
        # The debounced preview shares this queue; let it enter before the edit
        # so the newest job is the publication.
        qt_until(lambda: len(queue.jobs) == 1, label="TwoTone preview request")
        driver.click("Erase all")
        publication = queue.jobs[-1]
        driver.select_tab("Fit")
        assert driver.tabs("Fit").current == "Spectra"
        driver.screenshot(evidence / "02-fit-tab-blocked.png")
        publication.on_error(MemoryError("insufficient memory"))
        driver.select_tab("Fit")
        assert driver.tabs("Fit").current == "Fit"
        assert driver.observe(object_name=search).enabled
        assert driver.observe(object_name=export).enabled
        driver.screenshot(evidence / "03-export-restored.png")
    finally:
        close_discarding_changes(win)
        win.deleteLater()
        qapp.processEvents()


def test_twotone_reopen_keeps_tab_gray_range_and_brush(
    qapp, twotone_controller, spectrum_evidence
):
    queue = InteractiveQueue()
    ctrl = Controller(twotone_controller.state, interactive_background=queue.submit)
    win = MainWindow(ctrl)
    win.show()
    driver = ComponentDriver(win)
    evidence = spectrum_evidence / "twotone-reopen"
    try:
        driver.click(object_name=_SAMPLE)
        queue.jobs[0].complete()
        driver.click("Select (S)")
        driver.press_key(Qt.Key.Key_Right, object_name="fluxdep.picker.brush_width")
        radius = driver.observe(object_name="fluxdep.picker.brush_radius").text
        driver.click("Erased area")
        driver.click(object_name="fluxdep.picker.display_background_mag")
        driver.enter_text(value="-0.5", object_name="fluxdep.picker.gray_lower")
        driver.select_tab("Signal")
        driver.screenshot(evidence / "01-before-leaving.png")

        driver.click(object_name=_ALIGN)
        driver.screenshot(evidence / "02-align.png")
        driver.click(object_name=_SAMPLE)
        assert driver.tabs("Signal").current == "Signal"
        assert driver.observe("Erased area").checked
        driver.select_tab("Display")
        assert driver.observe(
            object_name="fluxdep.picker.display_background_mag"
        ).checked
        assert driver.text_input(object_name="fluxdep.picker.gray_lower").text == "-0.5"
        assert driver.observe("Select (S)").checked
        assert driver.observe(object_name="fluxdep.picker.brush_radius").text == radius
        driver.screenshot(evidence / "03-reopened.png")
    finally:
        close_discarding_changes(win)
        win.deleteLater()
        qapp.processEvents()


def test_aligned_onetone_shows_onetone_widget(window, ctrl, spectrum_hdf5):
    from zcu_tools.gui.app.fluxdep.ui.interactive.onetone import OneToneWidget

    filepath, *_ = spectrum_hdf5
    name = ctrl.load_spectrum(filepath, "OneTone", "bias")
    ctrl.set_active_spectrum(name)
    ctrl.set_alignment(name, flux_half=0.0, flux_int=1.0)
    stage_button(window, "sample").click()
    assert isinstance(editor(window), OneToneWidget)


def test_aligned_twotone_shows_find_points_widget(window, ctrl, twotone_hdf5):
    from zcu_tools.gui.app.fluxdep.ui.interactive.find_points import FindPointsWidget

    name = ctrl.load_spectrum(twotone_hdf5, "TwoTone", "bias")
    ctrl.set_active_spectrum(name)
    ctrl.set_alignment(name, flux_half=0.0, flux_int=1.0)
    stage_button(window, "sample").click()
    assert isinstance(editor(window), FindPointsWidget)


def test_selected_shows_result_preview(window, ctrl, spectrum_hdf5):
    from zcu_tools.gui.app.fluxdep.ui.interactive.result_preview import (
        ResultPreviewWidget,
    )

    filepath, *_ = spectrum_hdf5
    name = ctrl.load_spectrum(filepath, "OneTone", "bias")
    ctrl.set_active_spectrum(name)
    ctrl.set_alignment(name, flux_half=0.0, flux_int=1.0)
    ctrl.set_points(
        name,
        np.array([0.0, 1.0]),
        np.array([5.0, 5.1]),
        synthetic_pick_state(ctrl.state, name),
    )
    # finished → a read-only result preview (not the placeholder)
    assert isinstance(editor(window), ResultPreviewWidget)


def _sampled_onetone(ctrl, spectrum_hdf5) -> str:
    filepath, *_ = spectrum_hdf5
    name = ctrl.load_spectrum(filepath, "OneTone", "bias")
    ctrl.set_active_spectrum(name)
    ctrl.set_alignment(name, flux_half=0.0, flux_int=1.0)
    ctrl.set_points(
        name,
        np.array([0.0, 1.0]),
        np.array([5.0, 5.1]),
        synthetic_pick_state(ctrl.state, name),
    )
    return name


def test_unaligned_spectrum_opens_only_the_align_stage(window, ctrl, spectrum_hdf5):
    from zcu_tools.gui.app.fluxdep.ui.interactive.line_picker import LinePickerWidget
    from zcu_tools.gui.app.fluxdep.ui.interactive.result_preview import (
        ResultPreviewWidget,
    )

    filepath, *_ = spectrum_hdf5
    name = ctrl.load_spectrum(filepath, "OneTone", "bias")
    # A display change alone shows the published spectrum without input.
    ctrl.set_active_spectrum(name)
    assert isinstance(editor(window), ResultPreviewWidget)
    assert ctrl.interactive.inspect(name) is None
    stage_button(window, "align").click()
    assert isinstance(editor(window), LinePickerWidget)
    assert ctrl.interactive.current_line_pick(name) is not None


def test_stage_realign_reopens_editor_without_unpublishing(
    window, driver, ctrl, spectrum_hdf5
):
    from zcu_tools.gui.app.fluxdep.ui.interactive.line_picker import LinePickerWidget

    name = _sampled_onetone(ctrl, spectrum_hdf5)
    stage_button(window, "align").click()
    picker = editor(window)
    assert isinstance(picker, LinePickerWidget)
    entry = ctrl.state.spectrums[name]
    assert entry.aligned and entry.points_completed and entry.point_count == 2
    assert driver.observe(object_name=SPECTRUM_CHOICE).text == (
        f"{Path(name).parent.name}/Q1_flux_1.hdf5 — OneTone · sampled · 2 pts"
    )
    # Re-aligning an aligned spectrum can still move on to sampling.
    assert stage_button(window, "sample").isEnabled()


def test_stage_sample_reopens_published_onetone_points(
    window, driver, ctrl, spectrum_hdf5
):
    from zcu_tools.gui.app.fluxdep.ui.interactive.onetone import OneToneWidget

    name = _sampled_onetone(ctrl, spectrum_hdf5)
    stage_button(window, "sample").click()
    assert isinstance(editor(window), OneToneWidget)
    entry = ctrl.state.spectrums[name]
    assert entry.points_completed and entry.point_count == 2
    assert driver.observe(object_name=SPECTRUM_CHOICE).text == (
        f"{Path(name).parent.name}/Q1_flux_1.hdf5 — OneTone · sampled · 2 pts"
    )


def test_remove_focuses_next_spectrum(window, ctrl, spectrum_hdf5, tmp_path):
    filepath, *_ = spectrum_hdf5
    a = ctrl.load_spectrum(filepath, "OneTone", "bias")
    # Load a second source so removal can move focus to it.
    import shutil

    second_path = str(tmp_path / "other.hdf5")
    shutil.copy(filepath, second_path)
    b = ctrl.load_spectrum(second_path, "OneTone", "bias")
    ctrl.set_active_spectrum(a)
    command(window, "fluxdep.spectrum.remove").click()  # remove a → focus b
    assert ctrl.state.active_spectrum == b


def test_fit_page_without_points_opens_no_filter_input(window, ctrl, spectrum_hdf5):
    filepath, *_ = spectrum_hdf5
    name = ctrl.load_spectrum(filepath, "OneTone", "bias")
    ctrl.set_alignment(name, 0.0, 1.0)
    ctrl.set_points(
        name, np.empty(0), np.empty(0), synthetic_pick_state(ctrl.state, name)
    )
    show_page(window, "fit")
    panel = fit_panel(window)
    assert panel is not None and panel.current_tab == "filter"
    assert ctrl.interactive.current_cross_selection() is None


def _record_fit(ctrl: Controller, search_db: str) -> None:
    ctrl.set_fit_params(
        search_db,
        ParamBounds(EJ=(3.0, 12.0), EC=(0.3, 1.5), EL=(0.2, 1.2)),
        TransitionDict({"transitions": [(0, 1)]}),
        None,
        None,
    )
    bounds = ParamBounds(EJ=(3.0, 12.0), EC=(0.3, 1.5), EL=(0.2, 1.2))
    fluxs, freqs = ctrl.selected_pointcloud()
    ctrl.record_search_result(
        perfect_fit_result(fluxs, freqs, bounds),
        synthetic_search_input(ctrl.state, fluxs, freqs, bounds),
    )


def _show_canvas(window: MainWindow) -> FigureCanvasQTAgg:
    panel = fit_panel(window)
    assert panel is not None
    return next(
        canvas
        for canvas in panel.findChildren(FigureCanvasQTAgg)
        if canvas.figure.axes
        and canvas.figure.axes[0].get_title().startswith("EJ/EC/EL")
    )


def _figure_labels(canvas: FigureCanvasQTAgg) -> list[Text]:
    """Titles and axis labels of every axes, including secondary axes."""
    texts: list[Text] = []
    for axes in canvas.figure.axes:
        for owner in (axes, *axes.child_axes):
            texts += [owner.title, owner.xaxis.label, owner.yaxis.label]
    return [text for text in texts if text.get_text()]


def test_show_keeps_title_and_axis_labels_inside_a_1200x800_window(
    qapp, cross_controller, search_database_hdf5, spectrum_evidence
):
    ctrl = cross_controller
    identity = (
        "/datasets/entry/long-parent-directory/" + "archive/" * 8 + "fit-run/data.h5"
    )
    entry = ctrl.state.get_spectrum("a")
    ctrl.remove_spectrum("a")
    ctrl.state.put_spectrum(replace(entry, name=identity))
    ctrl.set_active_spectrum(identity)
    ctrl.set_selection(full_regions(ctrl.state), 0.0)
    _record_fit(ctrl, search_database_hdf5)
    win = MainWindow(ctrl)
    win.resize(1600, 1000)
    win.show()
    try:
        driver = ComponentDriver(win)
        driver.select_tab("Fit")
        driver.click(object_name="fluxdep.fit.stage.show")
        driver.select_tab("Spectra")
        driver.click(object_name=_ALIGN)
        driver.click("Magnitude only")
        driver.select_tab("Fit")
        assert "Outdated:" not in driver.plots().axes[0].title
        driver.screenshot(spectrum_evidence / "fresh-show.png")
        driver.select_tab("Spectra")
        driver.click("Swap Lines")
        driver.select_tab("Fit")
        driver.resize_window(1200, 800)
        title = driver.plots().axes[0].title
        assert "Outdated: fit-run/data.h5 re-aligned" in title
        assert identity not in title
        driver.screenshot(spectrum_evidence / "outdated-show.png")
        canvas = _show_canvas(win)
        canvas.draw()
        renderer = canvas.get_renderer()
        frame = canvas.figure.bbox
        labels = _figure_labels(canvas)
        assert any("Outdated" in text.get_text() for text in labels)
        for text in labels:
            box = text.get_window_extent(renderer)
            inside = (
                box.x0 >= frame.x0
                and box.x1 <= frame.x1
                and box.y0 >= frame.y0
                and box.y1 <= frame.y1
            )
            assert inside, f"{text.get_text()!r} is clipped by the canvas"
    finally:
        close_discarding_changes(win)
        win.deleteLater()
        qapp.processEvents()


def test_spectrum_work_does_not_replace_the_fit_page(
    qapp, cross_controller, search_database_hdf5
):
    ctrl = cross_controller
    _record_fit(ctrl, search_database_hdf5)
    win = MainWindow(ctrl)
    win.show()
    try:
        show_page(win, "fit")
        panel = fit_panel(win)
        assert panel is not None
        panel.show_tab("search")
        # Display and stage changes of the active spectrum keep Fit on screen.
        ctrl.set_active_spectrum("b")
        ctrl.set_alignment("b", 0.2, 0.9)
        assert current_page(win) == "fit"
        assert fit_panel(win) is panel and panel.current_tab == "search"

        show_page(win, "spectra")
        driver = ComponentDriver(win)
        caption = "a — TwoTone · sampled · 3 pts"
        driver.select_combo(caption, object_name=SPECTRUM_CHOICE)
        assert driver.observe(object_name=SPECTRUM_CHOICE).text == caption
        assert fit_panel(win) is panel
        show_page(win, "fit")
        assert fit_panel(win) is panel and panel.current_tab == "search"
        assert ctrl.state.fit.has_result
    finally:
        close_discarding_changes(win)
        win.deleteLater()
        qapp.processEvents()


def test_display_selection_alone_keeps_the_users_page(qapp, cross_controller):
    from zcu_tools.gui.app.fluxdep.ui.interactive.result_preview import (
        ResultPreviewWidget,
    )

    ctrl = cross_controller
    win = MainWindow(ctrl)
    try:
        show_page(win, "fit")
        before = editor(win)
        ctrl.set_active_spectrum("b")
        assert current_page(win) == "fit"
        shown = editor(win)
        assert isinstance(shown, ResultPreviewWidget) and shown is not before
        assert ctrl.state.active_spectrum == "b"
    finally:
        close_discarding_changes(win)
        win.deleteLater()
        qapp.processEvents()
