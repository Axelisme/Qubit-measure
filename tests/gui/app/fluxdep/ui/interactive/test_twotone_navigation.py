import numpy as np
import pytest
from qtpy.QtCore import Qt
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.twotone.detect import TwoToneInputs

from tests.gui._observations import PlotAxesObservation
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._window import COLD_COMPILE_MS

SPECTRUM = "fluxdep.picker.spectrum"
CTRL = Qt.KeyboardModifier.ControlModifier


@pytest.fixture
def picker_inputs() -> TwoToneInputs:
    traces, bins = np.arange(32.0), np.arange(241.0)
    rng = np.random.default_rng(42)
    signals = rng.normal(size=(32, 241)) + 1j * rng.normal(size=(32, 241))
    signals += (14 + 10j) * np.exp(-0.5 * ((bins - 120) / 2) ** 2)
    return TwoToneInputs(FluxPickInputs(signals, traces, 4 + bins / 1000))


def _spectrum(ui: ComponentDriver) -> PlotAxesObservation:
    (axes,) = [a for a in ui.plots().axes if a.ylabel == "Frequency (GHz)"]
    return axes


def test_brush_size_inputs_and_navigation_preserve_selection(
    shown_picker: ComponentDriver,
):
    ui = shown_picker
    status = "fluxdep.picker.status"
    qt_until(
        lambda: ui.observe(object_name=status).text.startswith("Points:"),
        label="initial navigation scan ready",
        watchdog_ms=COLD_COMPILE_MS,
    )
    selection = ui.observe(object_name=status).text.splitlines()[0]
    whole = _spectrum(ui)
    _change_brush_width(ui)
    assert _spectrum(ui) == whole
    _navigate(ui, whole)
    assert ui.observe(object_name=status).text.splitlines()[0] == selection
    assert not ui.observe("Undo (Ctrl+Z)").enabled


def _change_brush_width(ui: ComponentDriver) -> None:
    def radius() -> str:
        return ui.observe(object_name="fluxdep.picker.brush_radius").text

    assert radius() == "14 px"
    bounds = ui.observe(object_name="fluxdep.picker.brush_width").bounds
    assert bounds is not None
    x, y, width, height = bounds
    mid = y + height // 2
    ui.drag_at((x + 8 + round((width - 16) * 12 / 78), mid), (x + width // 2, mid))
    assert int(radius().removesuffix(" px")) == pytest.approx(41, abs=2)
    anchor = ui.plot_point(15, 4.12, object_name=SPECTRUM)
    ui.wheel_at(anchor, steps=100, modifiers=CTRL)
    assert radius() == "80 px"
    ui.press_key(Qt.Key.Key_BracketLeft, object_name=SPECTRUM)
    assert radius() == "78 px"
    ui.press_key(Qt.Key.Key_BracketRight, object_name=SPECTRUM)
    assert radius() == "80 px"
    ui.wheel_at(anchor, steps=-100, modifiers=CTRL)
    assert radius() == "2 px"
    ui.press_key(Qt.Key.Key_BracketRight, object_name=SPECTRUM)
    assert radius() == "4 px"


def _navigate(ui: ComponentDriver, whole: PlotAxesObservation) -> None:
    def point(x: float, y: float) -> tuple[int, int]:
        return ui.plot_point(x, y, object_name=SPECTRUM)

    def mhz_radius() -> float:
        return float(
            ui.observe(object_name="fluxdep.picker.brush_status")
            .text.removeprefix("Radius: ")
            .removesuffix(" MHz")
        )

    radius = mhz_radius()
    anchor = point(15, 4.12)
    ui.wheel_at(anchor, steps=3)
    zoomed = _spectrum(ui)
    assert zoomed.xlim[1] - zoomed.xlim[0] < whole.xlim[1] - whole.xlim[0]
    assert point(15, 4.12) == pytest.approx(anchor, abs=1)
    assert mhz_radius() < radius
    assert ui.observe(object_name="fluxdep.picker.brush_radius").text == "4 px"
    ui.drag_at(point(14, 4.12), point(18, 4.10), button=Qt.MouseButton.MiddleButton)
    shifted = _spectrum(ui)
    assert shifted.xlim == pytest.approx(tuple(x - 4 for x in zoomed.xlim), abs=0.1)
    assert shifted.ylim == pytest.approx(
        tuple(y + 0.02 for y in zoomed.ylim), abs=0.001
    )
    ui.press_key(Qt.Key.Key_P, object_name=SPECTRUM)
    assert ui.observe("Pan (P)").checked
    ui.drag_at(point(10, 4.12), point(11, 4.12))
    assert _spectrum(ui).xlim == pytest.approx(
        tuple(x - 1 for x in shifted.xlim), abs=0.1
    )
    ui.press_key(Qt.Key.Key_Home, object_name=SPECTRUM)
    assert _spectrum(ui) == whole
    ui.press_key(Qt.Key.Key_Z, object_name=SPECTRUM)
    assert ui.observe("Zoom (Z)").checked
    ui.drag_at(point(6, 4.065), point(23, 4.19))
    rectangle = _spectrum(ui)
    assert rectangle.xlim == pytest.approx((6, 23), abs=0.08)
    assert rectangle.ylim == pytest.approx((4.065, 4.19), abs=0.0007)
    ui.select_tab("Signal")
    assert ui.tabs("Display").current == "Signal"
    assert _spectrum(ui).xlim == rectangle.xlim
    ui.select_tab("Display")
    assert ui.tabs("Display").current == "Display"
    assert _spectrum(ui).xlim == rectangle.xlim
    ui.click("Reset view (Home)")
    assert _spectrum(ui) == whole
