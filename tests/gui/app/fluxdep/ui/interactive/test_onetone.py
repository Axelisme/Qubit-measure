"""One-tone Qt controls operate on the app-owned committed Session."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QSlider
from zcu_tools.gui.app.fluxdep.state import spectrum_version_key
from zcu_tools.gui.app.fluxdep.ui.interactive.onetone import OneToneWidget
from zcu_tools.gui.app.fluxdep.ui.interactive.result_preview import ResultPreviewWidget

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._window import (
    picker_button,
)


@pytest.fixture
def widget(qapp, onetone_controller):
    context = onetone_controller.interactive.begin_onetone_pick("one")
    view = OneToneWidget(context)
    yield view, context
    view.teardown()
    view.close()
    view.deleteLater()
    qapp.processEvents()


def test_controls_action_and_undo_share_committed_points(widget):
    view, context = widget
    slider = view.findChildren(QSlider)[0]
    slider.setValue(10)
    low = context.session.snapshot()
    assert low.threshold == 0.1
    low_points = view.get_result()
    assert low_points[0].size == 2
    context.plugin.set_threshold.execute(context.session, 5.0)
    assert slider.value() == 500
    assert view.get_result()[0].size == 0
    picker_button(view, "undo").click()
    assert context.session.snapshot() == low
    assert slider.value() == 10
    np.testing.assert_array_equal(view.get_result()[0], low_points[0])


def _has_visible_peaks(driver: ComponentDriver) -> bool:
    try:
        driver.colour_bounds("#E69F00", object_name="fluxdep.picker.spectrum")
    except LookupError:
        return False
    return True


def test_threshold_history_replays_visible_peaks(widget, tmp_path: Path) -> None:
    view, _ = widget
    view.resize(1000, 700)
    view.show()
    driver = ComponentDriver(view)
    evidence = Path(os.environ.get("FLUXDEP_HISTORY_EVIDENCE", str(tmp_path)))
    slider = "fluxdep.picker.threshold"
    status = "fluxdep.picker.status"
    initial = driver.observe(object_name=status).text
    assert not driver.observe("Undo").enabled
    assert not driver.observe("Redo").enabled

    def visible_peaks() -> tuple[float, float, float, float] | None:
        try:
            return driver.colour_bounds(
                "#E69F00", object_name="fluxdep.picker.spectrum"
            )
        except LookupError:
            return None

    qt_until(lambda: visible_peaks() is not None, label="Initial peaks painted")
    initial_peaks = visible_peaks()
    driver.screenshot(evidence / "onetone-01-initial.png")

    driver.press_key(Qt.Key.Key_Home, object_name=slider)
    low = driver.observe(object_name=status).text
    qt_until(
        lambda: (bounds := visible_peaks()) is not None and bounds != initial_peaks,
        label="Low threshold paints extra peaks",
    )
    low_peaks = visible_peaks()
    driver.screenshot(evidence / "onetone-02-low.png")

    driver.press_key(Qt.Key.Key_End, object_name=slider)
    high = driver.observe(object_name=status).text
    qt_until(lambda: not _has_visible_peaks(driver), label="High threshold hides peaks")
    driver.screenshot(evidence / "onetone-03-high.png")

    for step, button, expected_status, peaks in (
        (4, "Undo", low, low_peaks),
        (5, "Undo", initial, initial_peaks),
        (6, "Redo", low, low_peaks),
        (7, "Redo", high, None),
    ):
        driver.click(button)
        assert driver.observe(object_name=status).text == expected_status
        assert driver.observe("Undo").enabled == (step != 5)
        assert driver.observe("Redo").enabled == (step != 7)
        qt_until(lambda peaks=peaks: visible_peaks() == peaks, label=expected_status)
        driver.screenshot(evidence / f"onetone-{step:02}-{button.lower()}.png")


def test_threshold_control_can_exceed_the_old_limit(widget, tmp_path: Path) -> None:
    view, _ = widget
    view.resize(1000, 700)
    view.show()
    driver = ComponentDriver(view)
    slider = "fluxdep.picker.threshold"
    status = "fluxdep.picker.status"

    driver.press_key(Qt.Key.Key_Home, object_name=slider)
    assert driver.observe(object_name=status).text.startswith("Threshold: 0,")
    qt_until(lambda: _has_visible_peaks(driver), label="OneTone points painted")
    driver.screenshot(tmp_path / "01-threshold-low.png")
    driver.press_key(Qt.Key.Key_End, object_name=slider)
    visible_threshold, _, peak_count = driver.observe(
        object_name=status
    ).text.partition(", points: ")
    assert float(visible_threshold.removeprefix("Threshold: ")) > 5
    assert peak_count == "0"
    qt_until(
        lambda: not _has_visible_peaks(driver), label="OneTone points removed from plot"
    )
    driver.screenshot(tmp_path / "02-threshold-high.png")


def test_threshold_drag_previews_until_release_and_undo_restores_start(
    widget, tmp_path: Path
) -> None:
    view, _ = widget
    view.resize(1000, 700)
    view.show()
    driver = ComponentDriver(view)
    slider = "fluxdep.picker.threshold"
    status = "fluxdep.picker.status"
    driver.press_key(Qt.Key.Key_Home, object_name=slider)
    initial_status = driver.observe(object_name=status).text
    qt_until(lambda: _has_visible_peaks(driver), label="committed peaks painted")
    driver.screenshot(tmp_path / "01-threshold-before-drag.png")

    bounds = driver.observe(object_name=slider).bounds
    assert bounds is not None
    x, y, width, height = bounds
    start = (x + 7, y + height // 2)
    end = (x + width // 2, start[1])
    with driver.hold_at(*start) as move:
        move((x + width // 4, start[1]))
        move(end)
        preview_status = driver.observe(object_name=status).text
        assert preview_status.endswith("points: 0")
        qt_until(lambda: not _has_visible_peaks(driver), label="preview removes peaks")
        driver.screenshot(tmp_path / "02-threshold-held-preview.png")

    assert driver.observe(object_name=status).text == preview_status
    driver.screenshot(tmp_path / "03-threshold-released.png")
    driver.click("Undo")
    assert driver.observe(object_name=status).text == initial_status
    qt_until(lambda: _has_visible_peaks(driver), label="Undo restores peaks")
    driver.screenshot(tmp_path / "04-threshold-undone.png")


def test_threshold_drag_is_discarded_if_input_closes(widget, onetone_controller):
    view, context = widget
    view.resize(1000, 700)
    view.show()
    driver = ComponentDriver(view)
    slider = "fluxdep.picker.threshold"
    status = "fluxdep.picker.status"
    driver.press_key(Qt.Key.Key_Home, object_name=slider)
    initial_status = driver.observe(object_name=status).text
    before = context.session.snapshot()
    state = onetone_controller.state
    key = spectrum_version_key("one")
    version = state.version.get(key)
    bounds = driver.observe(object_name=slider).bounds
    assert bounds is not None
    x, y, width, height = bounds

    with driver.hold_at(x + 7, y + height // 2) as move:
        move((x + width // 2, y + height // 2))
        assert driver.observe(object_name=status).text.endswith("points: 0")
        context.session.close_input()

    assert context.session.snapshot() == before
    assert state.version.get(key) == version
    assert driver.observe(object_name=status).text == initial_status


def test_detach_remount_retains_domain_and_undo(widget, onetone_controller, qapp):
    view, context = widget
    seed = context.session.snapshot()
    context.plugin.set_threshold.execute(context.session, 0.1)
    committed = context.session.snapshot()
    view.teardown()
    view.teardown()
    view.findChildren(QSlider)[0].setValue(500)
    assert context.session.snapshot() == committed
    assert onetone_controller.interactive.current_onetone_pick() is context
    replacement = OneToneWidget(context)
    try:
        assert replacement.findChildren(QSlider)[0].value() == 10
        picker_button(replacement, "undo").click()
        assert context.session.snapshot() == seed
    finally:
        replacement.teardown()
        replacement.deleteLater()
        qapp.processEvents()


def test_background_matches_the_preview_and_draws_the_dip_dark(
    widget, onetone_controller
):
    view, _context = widget
    entry = onetone_controller.state.spectrums["one"]
    preview = ResultPreviewWidget(entry)
    try:
        canvas = preview.findChild(FigureCanvasQTAgg)
        assert canvas is not None
        shown = canvas.figure.axes[0].get_images()[0]
        picked = view.figure.axes[0].get_images()[0]
        picked_values, shown_values = picked.get_array(), shown.get_array()
        assert picked_values is not None and shown_values is not None
        # The sample picker and the preview normalize the spectrum the same way.
        np.testing.assert_allclose(picked_values, shown_values)
        assert picked.get_clim() == pytest.approx(shown.get_clim())
        # Under gray_r the resonator dip is dark on a light background.
        signals = np.abs(entry.raw["signals"])
        dev, freq = np.unravel_index(np.argmin(signals), signals.shape)
        level = np.asarray(picked.norm(picked_values))
        assert level[freq, dev] > 0.9
        assert np.median(level) < 0.5
    finally:
        preview.deleteLater()
