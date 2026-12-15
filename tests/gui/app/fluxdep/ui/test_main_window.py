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
from zcu_tools.gui.app.fluxdep.state import FluxDepState
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow

from tests._lab import synthetic_lab
from tests.gui._dialog_fakes import RecordingDialogPresenter
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.analysis_project._native import native_spectrum_file
from tests.gui.app.fluxdep._regions import full_regions
from tests.gui.app.fluxdep._search_result import (
    perfect_fit_result,
    synthetic_search_input,
)
from tests.gui.app.fluxdep._window import (
    SPECTRUM_CHOICE,
    command,
    current_page,
    current_stage,
    editor,
    fit_panel,
    pages,
    picker_button,
    project_label,
    show_page,
    stage_button,
    stage_status,
)


@pytest.fixture
def ctrl():
    """The Controller the window fixture drives."""
    return Controller(FluxDepState())


@pytest.fixture
def window(qapp, ctrl):
    win = MainWindow(ctrl, experiment_types=synthetic_lab().fluxdep_experiment_types)
    yield win
    win.close()
    win.deleteLater()


_REMOVE = "fluxdep.spectrum.remove"
_ALIGN = "fluxdep.stage.align"
_SAMPLE = "fluxdep.stage.sample"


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
    driver, same_named_sources, spectrum_evidence, kind
):
    evidence = spectrum_evidence / f"unaligned-{kind}"
    path = same_named_sources[0 if kind == "OneTone" else 1]
    _add_spectrum(driver, path, kind, evidence)
    assert driver.observe(object_name=_SAMPLE).enabled
    driver.screenshot(evidence / "01-align.png")
    driver.click(object_name=_SAMPLE)
    dialog = driver.dialog("Discard the align draft?")
    dialog.click("Discard and sample")
    assert driver.observe(object_name=_ALIGN).text == "1 Align"
    assert driver.observe(object_name=_SAMPLE).text == "2 Sample · draft"
    if kind == "OneTone":
        assert [axes.visible_curves for axes in driver.plots().axes] == [1, 1]
    else:
        qt_until(
            lambda: driver.observe(object_name="fluxdep.picker.finish").enabled,
            label="TwoTone preview from an unaligned spectrum",
        )
    driver.screenshot(evidence / "02-sample.png")


def test_spectrum_dropdown_loads_switches_and_removes_spectra(
    driver, same_named_sources, spectrum_evidence
):
    evidence = spectrum_evidence / "workflow"
    one, two = same_named_sources
    one_draft = "one-run/data.h5 — OneTone · loaded · 0 pts · align draft"
    two_draft = "two-run/data.h5 — TwoTone · aligned · 0 pts · sample draft"
    assert driver.observe(object_name=SPECTRUM_CHOICE).visible
    remove = driver.observe(object_name=_REMOVE)
    assert remove.visible and not remove.enabled
    assert not driver.observe(object_name=_ALIGN).visible
    assert not driver.observe(object_name=_SAMPLE).visible
    driver.screenshot(evidence / "01-empty.png")

    _add_spectrum(driver, one, "OneTone", evidence / "02-add-one")
    assert driver.observe(object_name=SPECTRUM_CHOICE).text == one_draft
    assert driver.observe(object_name=_ALIGN).text == "1 Align · draft"
    assert driver.observe(object_name=_SAMPLE).enabled
    _assert_editor_layout(driver)
    driver.screenshot(evidence / "03-one-align.png")

    _add_spectrum(driver, two, "TwoTone", evidence / "04-add-two")
    choice = driver.observe(object_name=SPECTRUM_CHOICE)
    assert (choice.text, choice.tooltip) == (
        "two-run/data.h5 — TwoTone · loaded · 0 pts · align draft",
        str(two.resolve()),
    )
    assert driver.observe("Conjugate Line").visible
    driver.screenshot(evidence / "05-two-align.png")

    driver.click("Finish")
    finish = "fluxdep.picker.finish"
    qt_until(lambda: driver.observe(object_name=finish).enabled, label="TwoTone ready")
    assert driver.observe(object_name=SPECTRUM_CHOICE).text == two_draft
    assert driver.observe(object_name=_SAMPLE).text == "2 Sample · draft"
    _assert_editor_layout(driver)
    driver.screenshot(evidence / "06-two-sample.png")

    driver.click(object_name=SPECTRUM_CHOICE)
    driver.screenshot(evidence / "07-spectrum-options.png")
    driver.press_key(Qt.Key.Key_Escape)
    driver.select_combo(one_draft, object_name=SPECTRUM_CHOICE)
    choice = driver.observe(object_name=SPECTRUM_CHOICE)
    assert (choice.text, choice.tooltip) == (one_draft, str(one.resolve()))
    assert driver.observe("Conjugate Line").visible
    driver.screenshot(evidence / "08-resume-one-align.png")

    driver.click("Remove")
    assert driver.observe(object_name=SPECTRUM_CHOICE).text == two_draft
    assert driver.observe(object_name=_SAMPLE).text == "2 Sample · draft"
    qt_until(
        lambda: driver.observe(object_name=finish).enabled,
        label="Resumed TwoTone ready",
    )
    driver.screenshot(evidence / "09-remove-one-resume-two.png")

    driver.click(object_name=finish)
    title = driver.plots().axes[0].title
    assert title.startswith("two-run/data.h5  (")
    driver.screenshot(evidence / "10-two-result-preview.png")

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
            win.close()
            win.deleteLater()


def test_shell_exposes_top_bar_commands_and_two_pages(window):
    for name in (
        "fluxdep.project",
        "fluxdep.spectrum.add",
        "fluxdep.spectra.restore",
        "fluxdep.spectra.export",
        "fluxdep.spectrum.remove",
    ):
        command(window, name)
    tabs = pages(window)
    assert [tabs.tabText(i) for i in range(tabs.count())] == ["Spectra", "Fit"]
    assert current_page(window) == "spectra"


def test_project_label_names_the_project_after_setup(window, ctrl, fluxonium_entry):
    assert "Q5_2D" not in project_label(window).text()
    ctrl.setup_project(str(fluxonium_entry.result_path.parent.parent), "synthetic")
    assert project_label(window).text() == "Entry: synthetic / Q2"


_LONG_NAME = "measurement_start_" + "long_directory_" * 8 + "flux_1534.hdf5"


def test_spectrum_choices_keep_selection_through_draft_and_filter_events(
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
        assert driver.observe(object_name=SPECTRUM_CHOICE).text == (
            f"{long_caption} · align draft"
        )
        driver.screenshot(evidence / "04-align-draft.png")

        # Publish a Filter result through its app seam while Spectra is visible.
        # The joint cloud is a (3 points), empty, then the long name (1 point).
        ctrl.set_selection(full_regions(ctrl.state, erased={"a": [(2, 1)]}), 0.0)
        assert driver.observe(object_name=SPECTRUM_CHOICE).text == (
            f"{long_caption} · align draft"
        )
        driver.select_combo(
            "a — TwoTone · sampled · 3 pts · 1 excluded",
            object_name=SPECTRUM_CHOICE,
        )
        assert driver.observe(object_name=SPECTRUM_CHOICE).text == (
            "a — TwoTone · sampled · 3 pts · 1 excluded"
        )
        driver.screenshot(evidence / "05-filter-excluded.png")

        draft_caption = f"{long_caption} · align draft"
        driver.select_combo(draft_caption, object_name=SPECTRUM_CHOICE)
        assert driver.observe(object_name=SPECTRUM_CHOICE).text == draft_caption
        driver.screenshot(evidence / "06-draft-reopened.png")
        driver.click("Finish")
        assert driver.observe(object_name=SPECTRUM_CHOICE).text == long_caption
        driver.screenshot(evidence / "07-draft-finished.png")
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()


def test_global_filter_draft_does_not_mark_spectrum_named_selection(
    qapp, cross_controller
):
    ctrl = cross_controller
    entry = ctrl.state.spectrums["b"]
    ctrl.remove_spectrum("b")
    ctrl.state.put_spectrum(replace(entry, name="selection"))
    ctrl.set_active_spectrum("selection")
    win = MainWindow(ctrl)
    win.show()
    try:
        driver = ComponentDriver(win)
        ctrl.interactive.begin_cross_selection()
        assert driver.observe(object_name=SPECTRUM_CHOICE).text == (
            "selection — TwoTone · sampled · 1 pts"
        )
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()


def test_stage_bar_marks_open_done_and_draft_stages(window, ctrl, spectrum_hdf5):
    filepath, *_ = spectrum_hdf5
    name = ctrl.load_spectrum(filepath, "OneTone", "bias")
    ctrl.set_active_spectrum(name)
    # Publishing the alignment opens the sampling draft.
    ctrl.set_alignment(name, flux_half=0.0, flux_int=1.0)
    assert stage_status(window, "align") == "done"
    assert stage_status(window, "sample") == "draft"
    assert current_stage(window) == "sample"
    ctrl.interactive.cancel(name)
    # Aligned without a draft: both stages can be opened.
    assert stage_status(window, "align") == "done"
    assert stage_status(window, "sample") == "open"
    assert stage_button(window, "align").isEnabled()
    assert stage_button(window, "sample").isEnabled()
    assert current_stage(window) is None

    ctrl.set_points(name, np.array([0.0, 1.0]), np.array([5.0, 5.1]))
    # Sampled: both stages are done and either can be reopened.
    assert stage_status(window, "align") == "done"
    assert stage_status(window, "sample") == "done"
    assert stage_button(window, "align").isEnabled()
    assert stage_button(window, "sample").isEnabled()

    stage_button(window, "align").click()
    assert stage_status(window, "align") == "draft"
    assert stage_status(window, "sample") == "done"
    assert current_stage(window) == "align"


def test_aligned_onetone_shows_onetone_widget(window, ctrl, spectrum_hdf5):
    from zcu_tools.gui.app.fluxdep.ui.interactive.onetone import OneToneWidget

    filepath, *_ = spectrum_hdf5
    name = ctrl.load_spectrum(filepath, "OneTone", "bias")
    ctrl.set_active_spectrum(name)
    ctrl.set_alignment(name, flux_half=0.0, flux_int=1.0)
    assert isinstance(editor(window), OneToneWidget)


def test_aligned_twotone_shows_find_points_widget(window, ctrl, twotone_hdf5):
    from zcu_tools.gui.app.fluxdep.ui.interactive.find_points import FindPointsWidget

    name = ctrl.load_spectrum(twotone_hdf5, "TwoTone", "bias")
    ctrl.set_active_spectrum(name)
    ctrl.set_alignment(name, flux_half=0.0, flux_int=1.0)
    assert isinstance(editor(window), FindPointsWidget)


def test_selected_shows_result_preview(window, ctrl, spectrum_hdf5):
    from zcu_tools.gui.app.fluxdep.ui.interactive.result_preview import (
        ResultPreviewWidget,
    )

    filepath, *_ = spectrum_hdf5
    name = ctrl.load_spectrum(filepath, "OneTone", "bias")
    ctrl.set_active_spectrum(name)
    ctrl.set_alignment(name, flux_half=0.0, flux_int=1.0)
    ctrl.set_points(name, np.array([0.0, 1.0]), np.array([5.0, 5.1]))
    # finished → a read-only result preview (not the placeholder)
    assert isinstance(editor(window), ResultPreviewWidget)


def _sampled_onetone(ctrl, spectrum_hdf5) -> str:
    filepath, *_ = spectrum_hdf5
    name = ctrl.load_spectrum(filepath, "OneTone", "bias")
    ctrl.set_active_spectrum(name)
    ctrl.set_alignment(name, flux_half=0.0, flux_int=1.0)
    ctrl.set_points(name, np.array([0.0, 1.0]), np.array([5.0, 5.1]))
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


def test_stage_realign_opens_a_draft_without_unpublishing(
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
        f"{Path(name).parent.name}/Q1_flux_1.hdf5 — OneTone · sampled · 2 pts · align draft"
    )
    # Re-aligning an aligned spectrum can still move on to sampling.
    assert stage_button(window, "sample").isEnabled()


def test_stage_sample_opens_sampling_and_keeps_points_until_finish(
    window, driver, ctrl, spectrum_hdf5
):
    from zcu_tools.gui.app.fluxdep.ui.interactive.onetone import OneToneWidget

    name = _sampled_onetone(ctrl, spectrum_hdf5)
    stage_button(window, "sample").click()
    assert isinstance(editor(window), OneToneWidget)
    entry = ctrl.state.spectrums[name]
    assert entry.points_completed and entry.point_count == 2
    assert driver.observe(object_name=SPECTRUM_CHOICE).text == (
        f"{Path(name).parent.name}/Q1_flux_1.hdf5 — OneTone · sampled · 2 pts · sample draft"
    )


def test_realign_from_sample_draft_confirms_and_cancel_keeps_draft(
    qapp, onetone_controller
):
    from zcu_tools.gui.app.fluxdep.ui.interactive.line_picker import LinePickerWidget
    from zcu_tools.gui.app.fluxdep.ui.interactive.onetone import OneToneWidget

    ctrl = onetone_controller
    dialogs = RecordingDialogPresenter(destructive_answers=[False, True])
    win = MainWindow(ctrl, dialog_presenter=dialogs)
    try:
        sampler = editor(win)
        assert isinstance(sampler, OneToneWidget)
        draft = ctrl.interactive.inspect("one")
        assert draft is not None and draft.kind == "onetone"
        draft.context.plugin.set_threshold.execute(draft.context.session, 0.1)

        stage_button(win, "align").click()
        assert [call.kind for call in dialogs.calls] == ["destructive_confirm"]
        assert ctrl.interactive.inspect("one") == draft
        assert editor(win) is sampler
        assert draft.context.session.snapshot().threshold == 0.1

        stage_button(win, "align").click()
        assert len(dialogs.calls) == 2
        assert isinstance(editor(win), LinePickerWidget)
        replaced = ctrl.interactive.inspect("one")
        assert replaced is not None and replaced.kind == "line"
        assert ctrl.state.spectrums["one"].aligned
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()


def test_stage_switch_confirms_and_cancel_keeps_the_other_draft(qapp, cross_controller):
    from zcu_tools.gui.app.fluxdep.ui.interactive.find_points import FindPointsWidget
    from zcu_tools.gui.app.fluxdep.ui.interactive.line_picker import LinePickerWidget

    ctrl = cross_controller
    dialogs = RecordingDialogPresenter(destructive_answers=[False, True, False])
    win = MainWindow(ctrl, dialog_presenter=dialogs)
    try:
        stage_button(win, "align").click()
        aligner = editor(win)
        assert isinstance(aligner, LinePickerWidget)
        draft = ctrl.interactive.inspect("a")
        assert draft is not None and draft.kind == "line"
        # Reopening the stage that holds the draft asks nothing and keeps it.
        stage_button(win, "align").click()
        assert dialogs.calls == []
        assert ctrl.interactive.inspect("a") == draft
        aligner = editor(win)
        assert isinstance(aligner, LinePickerWidget)

        # Declining keeps the align draft, its picker and the stage marks.
        stage_button(win, "sample").click()
        assert [call.kind for call in dialogs.calls] == ["destructive_confirm"]
        assert ctrl.interactive.inspect("a") == draft
        assert editor(win) is aligner
        assert stage_status(win, "align") == "draft"
        assert current_stage(win) == "align"

        # Confirming discards it and opens sampling; published points remain.
        stage_button(win, "sample").click()
        assert [call.kind for call in dialogs.calls] == ["destructive_confirm"] * 2
        assert isinstance(editor(win), FindPointsWidget)
        replaced = ctrl.interactive.inspect("a")
        assert replaced is not None and replaced.kind == "twotone"
        assert stage_status(win, "align") == "done"
        assert stage_status(win, "sample") == "draft"
        assert current_stage(win) == "sample"
        assert ctrl.state.spectrums["a"].point_count == 3

        # Going back to Align asks again; declining keeps the sampling draft.
        stage_button(win, "align").click()
        assert len(dialogs.calls) == 3
        assert ctrl.interactive.inspect("a") == replaced
        assert isinstance(editor(win), FindPointsWidget)
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize("kind", ["OneTone", "TwoTone"])
def test_empty_finish_advances_preview_and_reselect_can_finish_again(
    qapp, onetone_controller, twotone_controller, kind
):
    from zcu_tools.gui.app.fluxdep.ui.interactive.line_picker import LinePickerWidget
    from zcu_tools.gui.app.fluxdep.ui.interactive.result_preview import (
        ResultPreviewWidget,
    )

    ctrl = onetone_controller if kind == "OneTone" else twotone_controller
    name = "one" if kind == "OneTone" else "two"
    win = MainWindow(ctrl)
    win.show()
    driver = ComponentDriver(win)
    caption = f"{name} — {kind} · sampled · 0 pts"
    try:
        for attempt in range(2):
            shown = editor(win)
            if kind == "OneTone":
                context = ctrl.interactive.current_onetone_pick()
            else:
                context = ctrl.interactive.current_twotone_pick()
            assert context is not None
            if kind == "OneTone":
                context.plugin.set_threshold.execute(context.session, 5.0)
            else:
                context.plugin.erase_all.execute(context.session, None)
            finish = picker_button(shown, "finish")
            if kind == "TwoTone":
                qt_until(finish.isEnabled, label="latest TwoTone preview")
            finish.click()
            entry = ctrl.state.spectrums[name]
            assert entry.points_completed and entry.point_count == 0
            preview = editor(win)
            assert isinstance(preview, ResultPreviewWidget)
            assert driver.observe(object_name=SPECTRUM_CHOICE).text == caption
            if attempt == 0:
                stage_button(win, "sample").click()
                assert ctrl.state.spectrums[name].points_completed
                assert driver.observe(object_name=SPECTRUM_CHOICE).text == (
                    f"{caption} · sample draft"
                )
                assert not isinstance(editor(win), ResultPreviewWidget)
        preview = editor(win)
        assert isinstance(preview, ResultPreviewWidget)
        stage_button(win, "align").click()
        assert isinstance(editor(win), LinePickerWidget)
        assert ctrl.state.spectrums[name].aligned
        assert ctrl.state.spectrums[name].points_completed
        assert driver.observe(object_name=SPECTRUM_CHOICE).text == (
            f"{caption} · align draft"
        )
        picker_button(editor(win), "finish").click()
        assert isinstance(editor(win), ResultPreviewWidget)
        assert ctrl.state.spectrums[name].point_count == 0
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()


def test_empty_preview_reselect_can_commit_nonempty_points(qapp, onetone_controller):
    from zcu_tools.gui.app.fluxdep.ui.interactive.result_preview import (
        ResultPreviewWidget,
    )

    ctrl = onetone_controller
    ctrl.set_points("one", np.empty(0), np.empty(0))
    win = MainWindow(ctrl)
    try:
        preview = editor(win)
        assert isinstance(preview, ResultPreviewWidget)
        stage_button(win, "sample").click()
        context = ctrl.interactive.current_onetone_pick()
        assert context is not None
        context.plugin.set_threshold.execute(context.session, 0.1)
        picker_button(editor(win), "finish").click()
        assert isinstance(editor(win), ResultPreviewWidget)
        assert ctrl.state.spectrums["one"].points_completed
        assert ctrl.state.spectrums["one"].point_count == 2
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()


def test_remove_focuses_next_spectrum(window, ctrl, spectrum_hdf5, tmp_path):
    filepath, *_ = spectrum_hdf5
    a = ctrl.load_spectrum(filepath, "OneTone", "bias")
    # Load a second source so there are two drafts to switch between.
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
    ctrl.set_points(name, np.empty(0), np.empty(0))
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
        driver.click("Finish")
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
        win.close()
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
        ctrl.reset_points("b")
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
        win.close()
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
        win.close()
        win.deleteLater()
        qapp.processEvents()


def test_cancel_of_the_shown_draft_shows_the_published_preview(qapp, cross_controller):
    from zcu_tools.gui.app.fluxdep.ui.interactive.line_picker import LinePickerWidget
    from zcu_tools.gui.app.fluxdep.ui.interactive.result_preview import (
        ResultPreviewWidget,
    )

    ctrl = cross_controller
    win = MainWindow(ctrl)
    win.show()
    try:
        stage_button(win, "align").click()
        assert isinstance(editor(win), LinePickerWidget)
        ctrl.interactive.cancel("a")
        qapp.processEvents()
        qapp.processEvents()
        # Cancelling restores the published preview without opening a new picker.
        assert isinstance(editor(win), ResultPreviewWidget)
        assert current_page(win) == "spectra"
        assert ctrl.interactive.inspect("a") is None
        assert stage_status(win, "align") == "done"
        assert current_stage(win) is None
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()
