from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.state import FluxDepState, SpectrumEntry
from zcu_tools.gui.app.fluxdep.ui.interactive.line_picker import LinePickerWidget
from zcu_tools.gui.widgets.input_feedback import RejectionLineEdit

from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._window import SPECTRUM_CHOICE, picker_control
from tests.gui.app.fluxdep.ui.interactive._picker_window import (
    picker_view,
    picker_window,
    spectrum_point,
)

HALF = "fluxdep.picker.half"
INTEGER = "fluxdep.picker.integer"
STATUS = "fluxdep.picker.status"
SOURCE = "fluxdep.picker.alignment_source"
ALIGN = "fluxdep.stage.align"
SIGNAL = "fluxdep.picker.align_signal"


@pytest.fixture
def align_controller() -> Iterator[Controller]:
    dev, freq = np.linspace(-5.0, 5.0, 60), np.linspace(4.0, 5.0, 24)
    amplitude = np.exp(-(dev[:, None] ** 2)) * np.linspace(0.8, 1.2, freq.size)
    inputs = FluxPickInputs(amplitude * (1 + 0.1j * dev[:, None]), dev, freq)
    target = SpectrumEntry(
        name="target.h5",
        spec_type="TwoTone",
        raw={"signals": inputs.signals, "dev_values": dev, "fluxs": dev, "freqs": freq},
        points={"dev_values": np.empty(0), "freqs": np.empty(0)},
    )
    state = FluxDepState()
    state.put_spectrum(replace(target, name="source.h5"))
    state.put_spectrum(target)
    controller = Controller(state)
    controller.set_alignment("source.h5", 0.25, 0.7500000000001)
    controller.set_alignment("target.h5", 0, 2)
    controller.set_active_spectrum("target.h5")
    yield controller
    controller.interactive.dispose()


@pytest.fixture
def line_view(
    qapp: QApplication, align_controller: Controller
) -> Iterator[LinePickerWidget]:
    context = align_controller.interactive.begin_line_pick("target.h5")
    context.plugin.bind_background(lambda compute, done, error: done(compute()))
    view = LinePickerWidget(context, onetone=False)
    try:
        with picker_view(view):
            yield view
    finally:
        view.teardown()
        view.deleteLater()
        qapp.processEvents()


def _lines(ui: ComponentDriver) -> tuple[float, float]:
    return (
        float(ui.text_input(object_name=HALF).text),
        float(ui.text_input(object_name=INTEGER).text),
    )


def test_align_drag_previews_then_undo_redo_and_swap_both_lines(
    line_view: LinePickerWidget,
):
    ui = ComponentDriver(line_view)
    assert _lines(ui) == (0, 2)
    with ui.hold_at(*spectrum_point(line_view.canvas, 0, 4.5)) as move:
        move(spectrum_point(line_view.canvas, 1.95, 4.5))
        assert _lines(ui) == (1.9, 2)
        assert not ui.observe("Undo").enabled
    assert _lines(ui) == (1.9, 2)
    assert ui.observe("Undo").enabled

    ui.click("Undo")
    assert _lines(ui) == (0, 2)
    ui.click("Redo")
    assert _lines(ui) == (1.9, 2)
    ui.click("Swap Lines")
    assert _lines(ui) == (2, 1.9)
    ui.click("Undo")
    assert _lines(ui) == (1.9, 2)

    ui.drag_at(
        spectrum_point(line_view.canvas, 2, 4.5),
        spectrum_point(line_view.canvas, 4, 4.5),
    )
    half, integer = _lines(ui)
    assert half == 1.9 and integer == pytest.approx(4, abs=0.1)
    ui.click("Undo")
    assert _lines(ui) == (1.9, 2)


def test_align_enter_preserves_other_fields_rejection_and_equal_value_history(
    line_view: LinePickerWidget,
):
    ui = ComponentDriver(line_view)
    field = picker_control(line_view, "half", RejectionLineEdit)
    normal_style = field.styleSheet()
    ui.enter_text(object_name=HALF, value="2")
    reason = ui.observe(object_name=HALF).tooltip
    assert "must remain separated" in reason
    assert ui.text_input(object_name=HALF).text == "2"
    assert ui.observe(object_name=STATUS).text == reason
    assert "border: 1px solid" in field.styleSheet()
    assert not ui.observe("Undo").enabled

    ui.enter_text(object_name=INTEGER, value="3")
    assert ui.text_input(object_name=INTEGER).text == "3"
    assert ui.text_input(object_name=HALF).text == "2"
    assert ui.observe(object_name=HALF).tooltip == reason
    assert ui.observe(object_name=STATUS).text == reason
    assert "border: 1px solid" in field.styleSheet()

    ui.enter_text(object_name=HALF, value="0.0")
    assert _lines(ui) == (0, 3)
    assert "Press Enter" in ui.observe(object_name=HALF).tooltip
    assert field.styleSheet() == normal_style
    ui.click("Undo")
    assert _lines(ui) == (0, 2)
    assert not ui.observe("Undo").enabled


def test_auto_align_explains_unchanged_line_and_display_controls_keep_line_history(
    line_view: LinePickerWidget,
):
    ui = ComponentDriver(line_view)
    ui.enter_text(object_name=HALF, value="0.2")
    assert _lines(ui) == (0.2, 2)
    ui.click("Auto Align")
    # The real solver moves only the near-symmetric line on this scan.
    reason = ui.observe(object_name=STATUS).text
    assert "no clear mirror symmetry" in reason
    half, integer = _lines(ui)
    assert half == pytest.approx(0, abs=0.1)
    assert integer == 2
    assert "integer flux" in ui.observe(object_name=STATUS).text

    def image(axes: int) -> np.ndarray:
        return np.asarray(
            line_view.figure.axes[axes].get_images()[0].get_array()
        ).copy()

    iq, loss = image(0), image(1)
    ui.select_combo("Magnitude", object_name=SIGNAL)
    assert ui.observe(object_name=SIGNAL).text == "Magnitude"
    np.testing.assert_array_equal(image(0), iq)
    assert not np.array_equal(image(1), loss)
    ui.click("Magnitude only")
    assert ui.observe("Magnitude only").checked is True
    assert not np.array_equal(image(0), iq)
    ui.click("Undo")
    assert _lines(ui) == (0.2, 2)
    assert ui.observe("Magnitude only").checked is True
    assert ui.observe(object_name=SIGNAL).text == "Magnitude"
    ui.click("Conjugate Line")
    assert ui.observe("Conjugate Line").checked is True
    assert _lines(ui) == (0.2, 2)
    ui.enter_text(object_name=HALF, value="0.5")
    assert _lines(ui) == (0.5, 2.3)


def test_alignment_source_tracks_source_then_detaches_on_numeric_edit(
    qapp, align_controller: Controller
):
    with picker_window(align_controller) as ui:
        ui.click(object_name=ALIGN)
        assert _lines(ui) == (0, 2)
        ui.choose_option(object_name=SOURCE, value="source.h5")
        assert ui.observe(object_name=SOURCE).text == "source.h5"
        assert _lines(ui) == (0.25, 0.75)
        ui.choose_option(
            object_name=SPECTRUM_CHOICE,
            value="1/2 · source.h5 — TwoTone · aligned · 0 pts",
        )
        assert "source.h5" in ui.observe(object_name=SPECTRUM_CHOICE).text
        ui.click(object_name=ALIGN)
        assert _lines(ui) == (0.25, 0.75)
        ui.click("Swap Lines")
        assert _lines(ui) == (0.75, 0.25)
        ui.choose_option(
            object_name=SPECTRUM_CHOICE,
            value="2/2 · target.h5 — TwoTone · aligned · 0 pts",
        )
        assert _lines(ui) == (0.75, 0.25)
        assert ui.observe(object_name=SOURCE).text == "source.h5"
        assert not ui.observe("Undo").enabled
        ui.press_key(Qt.Key.Key_Return, object_name=HALF)
        assert ui.observe(object_name=SOURCE).text == "source.h5"
        assert not ui.observe("Undo").enabled
        ui.enter_text(object_name=HALF, value="1")
        assert ui.observe(object_name=SOURCE).text == "None"
        assert _lines(ui) == (1, 0.25)
        ui.click("Undo")
        assert _lines(ui) == (0.75, 0.25)
        assert ui.observe(object_name=SOURCE).text == "None"
