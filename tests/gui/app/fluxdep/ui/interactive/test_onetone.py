"""One-tone Qt controls operate on the app-owned committed Session."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QSlider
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


def test_threshold_control_can_exceed_the_old_limit(widget, tmp_path: Path) -> None:
    view, _ = widget
    view.resize(1000, 700)
    view.show()
    driver = ComponentDriver(view)
    slider = "fluxdep.picker.threshold"
    status = "fluxdep.picker.status"
    spectrum = "fluxdep.picker.spectrum"

    def has_points() -> bool:
        try:
            driver.colour_bounds("#E69F00", object_name=spectrum)
        except LookupError:
            return False
        return True

    driver.press_key(Qt.Key.Key_Home, object_name=slider)
    assert driver.observe(object_name=status).text.startswith("Threshold: 0,")
    qt_until(has_points, label="OneTone points painted")
    driver.screenshot(tmp_path / "01-threshold-low.png")
    driver.press_key(Qt.Key.Key_End, object_name=slider)
    visible_threshold, _, peak_count = driver.observe(
        object_name=status
    ).text.partition(", points: ")
    assert float(visible_threshold.removeprefix("Threshold: ")) > 5
    assert peak_count == "0"
    qt_until(lambda: not has_points(), label="OneTone points removed from plot")
    driver.screenshot(tmp_path / "02-threshold-high.png")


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
