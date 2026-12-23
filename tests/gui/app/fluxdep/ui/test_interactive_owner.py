"""Exercise production interactive contexts and owner-loop delivery."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path
from shutil import copyfile
from typing import Literal

import numpy as np
import pytest
from qtpy.QtCore import Qt
from zcu_tools.analysis.fluxdep.search import ParamBounds
from zcu_tools.gui.app.fluxdep.app import FluxDepGuiBehavior
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.event_bus import (
    FluxJumpChangedPayload,
    SpectrumChangedPayload,
)
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow
from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner

from tests._lab import synthetic_lab
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._interactive_runtime import InteractiveQueue
from tests.gui.app.fluxdep._points import synthetic_pick_state
from tests.gui.app.fluxdep._regions import full_regions
from tests.gui.app.fluxdep._window import (
    SPECTRUM_CHOICE,
    close_discarding_changes,
    editor,
    stage_button,
)


@pytest.fixture
def composition(qapp, tmp_path):
    assembly = FluxDepGuiBehavior(synthetic_lab(), tmp_path).assemble(None)
    assert isinstance(assembly.controller, Controller)
    assert isinstance(assembly.window, MainWindow)
    yield assembly.controller, assembly.window
    runners = assembly.window.findChildren(BackgroundRunner)
    qt_until(
        lambda: all(runner.quiesce(timeout_ms=0) for runner in runners),
        label="composition background delivery before disposing Qt runners",
    )
    close_discarding_changes(assembly.window)
    assembly.window.deleteLater()
    qapp.processEvents()


@pytest.fixture
def alignment_source_view(composition, twotone_hdf5, tmp_path):
    ctrl, window = composition
    source_path = Path(twotone_hdf5)
    target_path = tmp_path / "target.hdf5"
    copyfile(source_path, target_path)
    source = ctrl.load_spectrum(str(source_path), "TwoTone", "source_bias")
    target = ctrl.load_spectrum(str(target_path), "TwoTone", "other_bias")
    ctrl.set_alignment(source, 0.25, 0.7500000000001)
    ctrl.set_alignment(target, -0.5, 0.0)
    ctrl.set_active_spectrum(target)
    window.resize(1120, 800)
    window.show()

    driver = ComponentDriver(window)
    driver.click(object_name="fluxdep.stage.align")
    return (
        driver,
        f"{source_path.parent.name}/{source_path.name}",
        f"{target_path.parent.name}/{target_path.name}",
    )


def test_alignment_source_follows_external_edits_and_line_edits_detach(
    alignment_source_view, tmp_path
):
    driver, source_caption, target_caption = alignment_source_view
    evidence = Path(os.environ.get("FLUXDEP_SPECTRUM_EVIDENCE", str(tmp_path)))
    picker_source = "fluxdep.picker.alignment_source"
    status = "fluxdep.picker.status"
    align = "fluxdep.stage.align"
    assert driver.observe("Alignment source:").visible
    assert driver.observe(object_name=picker_source).text == "None"
    driver.screenshot(evidence / "j2-source-none.png")
    with pytest.raises(LookupError):
        driver.choose_option(object_name=picker_source, value=target_caption)

    driver.choose_option(object_name=picker_source, value=source_caption)
    assert driver.observe(object_name=picker_source).text == source_caption
    assert "half flux: 0.25" in driver.observe(object_name=status).text
    assert driver.observe("Undo").enabled
    driver.screenshot(evidence / "j2-source-linked.png")

    driver.click("Conjugate Line")
    driver.click("Magnitude only")
    assert driver.observe(object_name=picker_source).text == source_caption
    driver.screenshot(evidence / "j2-source-display.png")

    driver.choose_option(
        object_name=SPECTRUM_CHOICE,
        value=f"1/2 · {source_caption} — TwoTone · aligned · 0 pts",
    )
    driver.click(object_name=align)
    driver.click("Swap Lines")
    driver.screenshot(evidence / "j2-source-edited.png")
    driver.choose_option(
        object_name=SPECTRUM_CHOICE,
        value=f"2/2 · {target_caption} — TwoTone · aligned · 0 pts",
    )
    assert driver.observe(object_name=picker_source).text == source_caption
    assert "half flux: 0.75" in driver.observe(object_name=status).text
    assert not driver.observe("Undo").enabled
    assert driver.observe("Magnitude only").checked
    half = "fluxdep.picker.half"
    assert driver.text_input(object_name=half).text == "0.75"
    assert driver.text_input(object_name="fluxdep.picker.integer").text == "0.25"
    driver.screenshot(evidence / "j2-source-followed.png")

    # The displayed Half is rounded. Neither leaving it nor Enter may edit it.
    driver.click(object_name=half)
    driver.press_key(Qt.Key.Key_Tab, object_name=half)
    driver.click(object_name=half)
    driver.press_key(Qt.Key.Key_Return, object_name=half)
    assert driver.observe(object_name=picker_source).text == source_caption
    assert not driver.observe("Undo").enabled

    driver.click("Swap Lines")
    assert driver.observe(object_name=picker_source).text == "None"
    driver.screenshot(evidence / "j2-source-detached.png")


def test_numeric_line_edit_publishes_and_undo_restores_both_lines(
    alignment_source_view, tmp_path: Path
) -> None:
    driver, source_caption, _ = alignment_source_view
    evidence = Path(os.environ.get("FLUX_PICK_EVIDENCE", str(tmp_path)))
    source = "fluxdep.picker.alignment_source"
    half = "fluxdep.picker.half"
    integer = "fluxdep.picker.integer"
    assert driver.observe("Half:").visible
    assert driver.observe("Integer:").visible
    driver.choose_option(object_name=source, value=source_caption)
    assert driver.text_input(object_name=half).text == "0.25"
    assert driver.text_input(object_name=integer).text == "0.75"
    driver.screenshot(evidence / "j2-values-linked.png")

    driver.enter_text(object_name=integer, value="0.25")
    rejection = driver.observe(object_name=integer).tooltip
    assert "must remain separated" in rejection
    assert driver.observe(object_name="fluxdep.picker.status").text == rejection
    assert driver.text_input(object_name=integer).text == "0.25"
    assert driver.observe(object_name=source).text == source_caption
    driver.screenshot(evidence / "j2-values-rejected.png")

    driver.click("Conjugate Line")
    driver.enter_text(object_name=integer, value="1", commit=False)
    driver.click("Magnitude only")
    assert driver.text_input(object_name=integer).text == "1"
    driver.click(object_name=integer)
    driver.press_key(Qt.Key.Key_Return, object_name=integer)
    assert driver.observe(object_name=source).text == "None"
    assert driver.text_input(object_name=half).text == "0.5"
    assert driver.text_input(object_name=integer).text == "1"
    assert "Press Enter" in driver.observe(object_name=integer).tooltip
    driver.screenshot(evidence / "j2-values-final.png")

    driver.click("Undo")
    assert driver.text_input(object_name=half).text == "0.25"
    assert driver.text_input(object_name=integer).text == "0.75"
    assert driver.observe("Undo").enabled
    driver.screenshot(evidence / "j2-values-undo.png")


def test_align_replays_lines_without_replaying_magnitude(
    alignment_source_view, tmp_path: Path
) -> None:
    driver, _, _ = alignment_source_view
    evidence = Path(os.environ.get("FLUXDEP_HISTORY_EVIDENCE", str(tmp_path)))
    half = "fluxdep.picker.half"
    integer = "fluxdep.picker.integer"
    assert not driver.observe("Undo").enabled
    assert not driver.observe("Redo").enabled
    driver.screenshot(evidence / "align-01-initial.png")

    driver.enter_text(object_name=half, value="0.25")
    driver.screenshot(evidence / "align-02-half.png")
    driver.enter_text(object_name=integer, value="0.75")
    driver.screenshot(evidence / "align-03-integer.png")
    driver.click("Magnitude only")
    driver.screenshot(evidence / "align-04-magnitude.png")

    for step, button, expected_half, expected_integer in (
        (5, "Undo", "0.25", "0"),
        (6, "Undo", "-0.5", "0"),
        (7, "Redo", "0.25", "0"),
        (8, "Redo", "0.25", "0.75"),
    ):
        driver.click(button)
        assert driver.observe("Magnitude only").checked
        assert driver.text_input(object_name=half).text == expected_half
        assert driver.text_input(object_name=integer).text == expected_integer
        assert driver.observe("Undo").enabled == (step != 6)
        assert driver.observe("Redo").enabled == (step != 8)
        driver.screenshot(evidence / f"align-{step:02}-{button.lower()}.png")


def test_align_history_publishes_each_line_change_once(
    alignment_source_view, composition
) -> None:
    driver, _, _ = alignment_source_view
    ctrl, _ = composition
    driver.enter_text(object_name="fluxdep.picker.half", value="0.25")
    driver.enter_text(object_name="fluxdep.picker.integer", value="0.75")
    driver.click("Magnitude only")

    published: list[SpectrumChangedPayload] = []
    subscription = ctrl.bus.subscribe(SpectrumChangedPayload, published.append)
    try:
        for expected, button in enumerate(("Undo", "Undo", "Redo", "Redo"), start=1):
            driver.click(button)
            assert len(published) == expected
    finally:
        subscription.unsubscribe()


@pytest.fixture
def flux_jump_view(composition, spectrum_hdf5, twotone_hdf5, search_database_hdf5):
    ctrl, window = composition
    first = ctrl.load_spectrum(spectrum_hdf5[0], "OneTone", "bias")
    ctrl.set_alignment(first, 0.25, 0.75)
    second = ctrl.load_spectrum(twotone_hdf5, "TwoTone", "bias", alignment_source=first)
    ctrl.set_points(
        second,
        np.array([0.0]),
        np.array([5.0]),
        synthetic_pick_state(ctrl.state, second),
    )
    ctrl.set_selection(full_regions(ctrl.state))
    ctrl.set_fit_params(
        search_database_hdf5,
        ParamBounds(EJ=(3.0, 12.0), EC=(0.3, 1.5), EL=(0.2, 1.2)),
        {"transitions": [(0, 1)]},
        None,
        None,
    )
    ctrl.state.set_fit_result((5.0, 1.0, 0.5))
    ctrl.set_active_spectrum(first)
    window.show()
    return ComponentDriver(window), ctrl, first, second


def _spectrum_caption(path: str) -> str:
    source = Path(path)
    return f"{source.parent.name}/{source.name}"


def test_flux_jump_marks_second_spectrum_without_changing_fit_or_undo(
    flux_jump_view, tmp_path
):
    driver, _, first_name, second_name = flux_jump_view
    evidence = Path(os.environ.get("FLUXDEP_SPECTRUM_EVIDENCE", str(tmp_path)))
    checkbox = "Flux jump before this spectrum"
    marker = "fluxdep.picker.flux_jump"
    source = "fluxdep.picker.alignment_source"
    search = "fluxdep.fit.search"
    export = "fluxdep.fit.export_params"
    driver.click(object_name="fluxdep.stage.align")
    first = driver.observe(checkbox)
    assert first.visible and not first.enabled and not first.checked
    assert "first spectrum" in first.tooltip
    driver.screenshot(evidence / "flux-jump-first.png")
    driver.select_combo(
        f"2/2 · {_spectrum_caption(second_name)} — TwoTone · sampled · 1 pts",
        object_name=SPECTRUM_CHOICE,
    )
    driver.click(object_name="fluxdep.stage.align")
    driver.select_tab("Fit")
    driver.click(object_name="fluxdep.fit.stage.search")
    assert driver.observe(object_name=search).enabled
    driver.enter_text(value="predictor.json", object_name="fluxdep.fit.predictor_path")
    assert driver.observe(object_name=export).enabled
    driver.select_tab("Spectra")
    assert driver.observe(object_name=marker).enabled
    assert not driver.observe("Undo").enabled
    driver.click(checkbox)
    assert driver.observe(object_name=marker).checked
    assert driver.observe(object_name=source).text == _spectrum_caption(first_name)
    assert not driver.observe("Undo").enabled
    driver.screenshot(evidence / "flux-jump-second.png")
    driver.select_tab("Fit")
    assert driver.observe(object_name=search).enabled
    assert driver.observe(object_name=export).enabled

    driver.select_tab("Spectra")
    driver.click("Swap Lines")
    driver.click(object_name=marker)
    assert driver.observe("Undo").enabled
    driver.click("Undo")
    assert driver.text_input(object_name="fluxdep.picker.half").text == "0.25"
    assert not driver.observe(object_name=marker).checked
    assert not driver.observe("Undo").enabled


def test_flux_jump_updates_from_controller_and_stays_checked_when_first(flux_jump_view):
    driver, ctrl, first, second = flux_jump_view
    marker = "fluxdep.picker.flux_jump"
    driver.select_combo(
        f"2/2 · {_spectrum_caption(second)} — TwoTone · sampled · 1 pts",
        object_name=SPECTRUM_CHOICE,
    )
    driver.click(object_name="fluxdep.stage.align")
    seen: list[FluxJumpChangedPayload] = []
    subscription = ctrl.bus.subscribe(FluxJumpChangedPayload, seen.append)
    try:
        ctrl.set_flux_jump(second, flux_jump=True)
        assert driver.observe(object_name=marker).checked
        assert seen == [FluxJumpChangedPayload(name=second, flux_jump=True)]
    finally:
        subscription.unsubscribe()

    ctrl.remove_spectrum(first)
    only = driver.observe(object_name=marker)
    assert only.visible and not only.enabled and only.checked
    assert "first spectrum" in only.tooltip
    assert ctrl.state.get_spectrum(second).flux_jump


@pytest.mark.parametrize("spec_type", ["OneTone", "TwoTone"])
def test_local_reopens_completed_point_picker_and_gui_uses_same_session(
    composition, spectrum_hdf5, twotone_hdf5, spec_type
):
    from zcu_tools.gui.app.fluxdep.ui.interactive.find_points import FindPointsWidget
    from zcu_tools.gui.app.fluxdep.ui.interactive.onetone import OneToneWidget

    ctrl, window = composition
    path = spectrum_hdf5[0] if spec_type == "OneTone" else twotone_hdf5
    name = ctrl.load_spectrum(path, spec_type, "bias")
    ctrl.set_active_spectrum(name)
    ctrl.set_alignment(name, 0.0, 1.0)
    ctrl.set_points(
        name, np.array([0.0]), np.array([5.0]), synthetic_pick_state(ctrl.state, name)
    )
    stage_button(window, "sample").click()
    if spec_type == "OneTone":
        context = ctrl.interactive.begin_onetone_pick(name)
        context.plugin.set_threshold.execute(context.session, 0.5)
    else:
        context = ctrl.interactive.begin_twotone_pick(name)
        context.plugin.erase_all.execute(context.session, None)
    widget = editor(window)
    if spec_type == "OneTone":
        assert isinstance(widget, OneToneWidget)
    else:
        assert isinstance(widget, FindPointsWidget)
    active = ctrl.interactive.inspect()
    assert active is not None and active.context is context
    if isinstance(widget, OneToneWidget):
        expected = widget.get_result()
        np.testing.assert_array_equal(
            ctrl.state.spectrums[name].points["dev_values"], expected[0]
        )
    else:
        qt_until(lambda: not ctrl.interactive.computing(), label="published erase")
        assert ctrl.interactive.page_status(name).unpublished_reason is None
        assert ctrl.state.spectrums[name].point_count == 0
    assert context.session.can_undo()
    assert ctrl.state.spectrums[name].points_completed


def test_production_twotone_publication_reaches_state_from_qt_worker(
    composition, twotone_hdf5
):
    ctrl, window = composition
    name = ctrl.load_spectrum(twotone_hdf5, "TwoTone", "bias")
    ctrl.set_active_spectrum(name)
    ctrl.set_alignment(name, 0.0, 1.0)
    stage_button(window, "sample").click()
    qt_until(
        lambda: not ctrl.interactive.computing(), label="first TwoTone publication"
    )
    entry = ctrl.state.get_spectrum(name)
    assert entry.points_completed
    assert entry.point_count > 0
    assert entry.twotone_state is not None
    assert ctrl.interactive.current_twotone_pick() is not None


def test_shown_twotone_pages_display_stages_and_publish_edits(
    composition, twotone_hdf5: Path, tmp_path: Path
) -> None:
    ctrl, window = composition
    name = ctrl.load_spectrum(twotone_hdf5, "TwoTone", "bias")
    ctrl.set_active_spectrum(name)
    ctrl.set_alignment(name, 0.0, 1.0)
    window.resize(1240, 760)
    window.show()
    picker = ComponentDriver(window)
    prefix = "fluxdep.picker."
    picker.click(object_name="fluxdep.stage.sample")

    def capture(filename: str) -> None:
        qt_until(
            lambda: picker.observe(object_name=prefix + "status").text.startswith(
                "Points:"
            ),
            label=filename,
        )
        picker.screenshot(tmp_path / f"{filename}.png")

    capture("01-display-z")
    assert picker.tabs("Display").current == "Display"
    assert picker.plot_marker_count(object_name=prefix + "spectrum") > 0

    picker.select_tab("Signal")
    capture("02-signal-z")
    assert picker.plot_marker_count(object_name=prefix + "spectrum") == 0
    picker.click(object_name=prefix + "signal_background_mag")
    capture("03-signal-mag")
    assert any(axis.xlabel == "Mag (a.u.)" for axis in picker.plots().axes)
    picker.enter_text(value="35", object_name=prefix + "sg_window_mhz")
    capture("04-signal-mag-edited")
    assert picker.text_input(object_name=prefix + "sg_window_mhz").text == "35"
    picker.click(object_name=prefix + "signal_background_s")
    capture("05-signal-s")
    assert any(axis.xlabel == "S (σ)" for axis in picker.plots().axes)

    picker.select_tab("Source 1")
    capture("06-source-1")
    assert any(axis.xlabel == "|z| (σ)" for axis in picker.plots().axes)
    picker.select_tab("Source 2")
    capture("07-source-2")
    assert any(axis.xlabel == "S (σ)" for axis in picker.plots().axes)
    sigma = prefix + "smoothing_sigma_mhz"
    picker.enter_text(value="8", object_name=sigma)
    capture("08-source-2-edited")
    assert picker.text_input(object_name=sigma).text == "8"
    picker.click("Reset source 2")
    capture("09-source-2-reset")
    assert float(picker.text_input(object_name=sigma).text) != 8.0
    qt_until(
        lambda: picker.observe(object_name="fluxdep.stage.sample").text.endswith(
            "Sample ✓"
        ),
        label="latest points published",
    )
    picker.screenshot(tmp_path / "10-published.png")


def test_sample_twotone_erase_and_undo_publish(
    qapp, twotone_controller: Controller, tmp_path: Path
) -> None:
    queue = InteractiveQueue()
    ctrl = Controller(twotone_controller.state, interactive_background=queue.submit)
    ctrl.set_active_spectrum(None)
    window = MainWindow(ctrl)
    window.show()
    driver = ComponentDriver(window)

    def status() -> str:
        return driver.observe(object_name="fluxdep.picker.status").text

    def counts() -> tuple[int, int, int] | None:
        match = re.search(
            r"Points: (\d+) · Hidden: (\d+) · Erased cells: (\d+)", status()
        )
        if match is None:
            return None
        return int(match[1]), int(match[2]), int(match[3])

    try:
        driver.resize_window(1280, 900)
        driver.screenshot(tmp_path / "01-before-open.png")

        driver.select_combo(
            "1/1 · two — TwoTone · aligned · 0 pts", object_name=SPECTRUM_CHOICE
        )
        driver.click(object_name="fluxdep.stage.sample")
        queue.jobs.pop(0).complete()
        qt_until(lambda: bool(queue.jobs), label="TwoTone preview submitted")
        queue.jobs.pop(0).complete()
        initial = counts()
        assert initial is not None
        assert initial[0] > 0 and initial[1:] == (0, 0)
        assert driver.observe("Erase (E)").checked
        assert "S1: threshold" in status() and "S2: threshold" in status()
        driver.screenshot(tmp_path / "02-auto-points.png")

        driver.click("Erased area")
        assert driver.observe("Erased area").checked
        canvas = "fluxdep.picker.spectrum"
        driver.drag_at(
            driver.plot_point(-0.75, 4.575, object_name=canvas),
            driver.plot_point(-0.25, 4.725, object_name=canvas),
        )
        assert driver.observe("Undo (Ctrl+Z)").enabled, status()
        queue.jobs.pop(0).complete()
        erased = counts()
        assert erased is not None
        assert driver.observe(object_name=SPECTRUM_CHOICE).text == (
            f"1/1 · two — TwoTone · sampled · {erased[0]} pts"
        )
        assert erased[0] < initial[0]
        assert erased[1] == initial[0] - erased[0]
        assert erased[2] > 0
        driver.screenshot(tmp_path / "03-erased.png")

        driver.click("Undo (Ctrl+Z)")
        queue.jobs.pop(0).complete()
        assert counts() == initial
        assert driver.observe(object_name=SPECTRUM_CHOICE).text == (
            f"1/1 · two — TwoTone · sampled · {initial[0]} pts"
        )
        driver.screenshot(tmp_path / "04-undone.png")
    finally:
        close_discarding_changes(window)
        window.deleteLater()
        qapp.processEvents()


@pytest.fixture
def detection_host(
    qapp, twotone_controller: Controller, twotone_hdf5: str
) -> Iterator[tuple[ComponentDriver, str, InteractiveQueue]]:
    queue = InteractiveQueue()
    ctrl = Controller(twotone_controller.state, interactive_background=queue.submit)
    ctrl.load_spectrum(twotone_hdf5, "TwoTone", "bias")
    other = "/".join(Path(twotone_hdf5).parts[-2:])
    ctrl.set_active_spectrum("two")
    with_published_points = ctrl.interactive.begin_twotone_pick("two")
    queue.jobs.pop().complete()
    ctrl.interactive.begin_line_pick(with_published_points.spectrum_name)
    window = MainWindow(ctrl)
    window.resize(1100, 700)
    window.show()
    try:
        yield (
            ComponentDriver(window),
            f"2/2 · {other} — TwoTone · loaded · 0 pts",
            queue,
        )
    finally:
        close_discarding_changes(window)
        window.deleteLater()
        qapp.processEvents()


def test_sample_brush_settings_survive_switching_spectra(
    detection_host: tuple[ComponentDriver, str, InteractiveQueue], tmp_path: Path
) -> None:
    driver, other, queue = detection_host
    stage = "fluxdep.stage.sample"
    canvas = "fluxdep.picker.spectrum"
    radius = "fluxdep.picker.brush_radius"
    first = driver.observe(object_name=SPECTRUM_CHOICE).text
    driver.resize_window(1250, 820)
    driver.click(object_name=stage)
    qt_until(lambda: bool(queue.jobs), label="initial preview submitted")
    queue.jobs.pop().complete()
    driver.screenshot(tmp_path / "01-first-default.png")
    assert driver.observe(object_name=radius).text == "14 px"

    driver.press_key(Qt.Key.Key_S, object_name=canvas)
    driver.press_key(Qt.Key.Key_BracketRight, object_name=canvas)
    driver.screenshot(tmp_path / "02-first-tools.png")
    assert driver.observe("Select (S)").checked
    assert driver.observe(object_name=radius).text == "16 px"
    assert not driver.observe("Undo (Ctrl+Z)").enabled
    assert not queue.jobs
    assert driver.observe(object_name=SPECTRUM_CHOICE).text == first

    driver.select_combo(other, object_name=SPECTRUM_CHOICE)
    driver.click(object_name=stage)
    qt_until(
        lambda: len(queue.jobs) == 2, label="second publication and preview submitted"
    )
    for job in queue.jobs[:]:
        job.complete()
    queue.jobs.clear()
    driver.screenshot(tmp_path / "03-second-default.png")
    assert driver.observe("Erase (E)").checked
    assert driver.observe(object_name=radius).text == "14 px"
    driver.press_key(Qt.Key.Key_BracketLeft, object_name=canvas)
    driver.screenshot(tmp_path / "04-second-tools.png")
    assert driver.observe(object_name=radius).text == "12 px"
    assert not queue.jobs

    driver.select_combo(first, object_name=SPECTRUM_CHOICE)
    driver.click(object_name=stage)
    qt_until(lambda: bool(queue.jobs), label="return preview submitted")
    queue.jobs.pop().complete()
    driver.screenshot(tmp_path / "05-first-restored.png")
    assert driver.observe("Select (S)").checked
    assert driver.observe(object_name=radius).text == "16 px"


@pytest.mark.parametrize("leave", ["spectrum", "stage", "fit", "window"])
def test_leaving_twotone_editor_closes_floating_detection(
    detection_host: tuple[ComponentDriver, str, InteractiveQueue],
    leave: Literal["spectrum", "stage", "fit", "window"],
    tmp_path: Path,
) -> None:
    driver, other, queue = detection_host
    dock = "fluxdep.picker.detection"
    driver.screenshot(tmp_path / "01-spectrum.png")
    driver.click(object_name="fluxdep.stage.sample")
    driver.screenshot(tmp_path / "02-docked.png")
    assert driver.observe(object_name=dock).visible
    assert not driver.observe(object_name=dock).top_level

    driver.click(object_name="qt_dockwidget_floatbutton")
    driver.screenshot(tmp_path / "03-floating.png")
    assert driver.observe(object_name=dock).top_level
    # The app executor, not the dock, owns the outstanding preview.
    qt_until(lambda: bool(queue.jobs), label="app accepted the preview")
    pending = queue.jobs.pop()

    match leave:
        case "spectrum":
            driver.select_combo(other, object_name=SPECTRUM_CHOICE)
            driver.screenshot(tmp_path / "04-other-spectrum.png")
            assert driver.observe(object_name=SPECTRUM_CHOICE).text == other
        case "stage":
            driver.click(object_name="fluxdep.stage.align")
            driver.screenshot(tmp_path / "04-align.png")
            assert driver.observe(object_name="fluxdep.stage.align").checked
        case "fit":
            driver.select_tab("Fit")
            driver.screenshot(tmp_path / "04-fit.png")
        case "window":
            driver.close_window()
            driver.dialog("Unsaved changes").click("Don't save")
            # There is nothing left to capture once the last window closes.
            assert not driver.visible().widgets
    pending.complete()
    assert not any(widget.object_name == dock for widget in driver.visible().widgets)


def test_production_background_delivery_and_gui_edits_publish_same_session(
    composition, write_spectrum, evidence
):
    ctrl, window = composition
    # The dip is mirrored about 38 (half) and 74 (integer) on a 0–80 mA scan.
    freqs = 4.0 + np.arange(41)
    centre = 24 + 12 * np.cos(2 * np.pi * (np.arange(81)[:, None] - 38) / 72)
    signals = 1 - 0.7 / (1 + ((freqs - centre) / 2) ** 2) + 0j
    path = write_spectrum("Q1_flux_1", signals, "labber")
    name = ctrl.load_spectrum(str(path), "OneTone", "bias")
    window.show()
    driver = ComponentDriver(window)
    # Selecting the spectrum shows its preview; Align opens the line picker.
    caption = (
        f"1/1 · {Path(name).parent.name}/Q1_flux_1.hdf5 — OneTone · loaded · 0 pts"
    )
    driver.select_combo(caption, object_name=SPECTRUM_CHOICE)
    assert driver.observe(object_name=SPECTRUM_CHOICE).text == caption
    driver.click(object_name="fluxdep.stage.align")
    context = ctrl.interactive.current_line_pick()
    assert context is not None
    initial = ctrl.state.get_spectrum(name)
    assert initial.aligned
    driver.screenshot(evidence / "01-before-align.png")
    driver.click("Auto Align")
    qt_until(lambda: driver.observe("Undo").enabled, label="alignment delivered")
    aligned = context.session.snapshot()
    assert aligned.flux_half == pytest.approx(38, abs=0.5)
    assert aligned.flux_int == pytest.approx(74, abs=0.5)
    driver.screenshot(evidence / "02-aligned.png")
    entry = ctrl.state.get_spectrum(name)
    assert (entry.flux_half, entry.flux_int) == (aligned.flux_half, aligned.flux_int)
    driver.click("Undo")
    restored = ctrl.state.get_spectrum(name)
    assert (restored.flux_half, restored.flux_int) == (
        initial.flux_half,
        initial.flux_int,
    )

    driver.click("Swap Lines")
    swapped = ctrl.state.get_spectrum(name)
    assert (swapped.flux_half, swapped.flux_int) == (
        initial.flux_int,
        initial.flux_half,
    )
    assert ctrl.interactive.current_line_pick() is context
    driver.screenshot(evidence / "03-swapped.png")
