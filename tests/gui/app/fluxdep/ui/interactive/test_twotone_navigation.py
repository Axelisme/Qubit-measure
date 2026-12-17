"""Navigate a shown J3 spectrum through real Qt gestures and shortcut keys."""

import os
from pathlib import Path

import numpy as np
import pytest
from qtpy.QtCore import Qt
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.twotone_detect import TwoToneInputs

from tests.gui._observations import PlotAxesObservation
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver

_SPECTRUM = "fluxdep.picker.spectrum"
_CTRL = Qt.KeyboardModifier.ControlModifier


@pytest.fixture
def picker_inputs() -> TwoToneInputs:
    traces = np.arange(32, dtype=float)
    bins = np.arange(241, dtype=float)
    rng = np.random.default_rng(42)
    signals = rng.normal(size=(32, 241)) + 1j * rng.normal(size=(32, 241))
    signals += (14.0 + 10.0j) * np.exp(-0.5 * ((bins - 120) / 2) ** 2)
    return TwoToneInputs(FluxPickInputs(signals, traces, 4 + bins / 1000))


@pytest.fixture
def picker(shown_picker: ComponentDriver) -> ComponentDriver:
    _ready(shown_picker)
    return shown_picker


def _ready(picker: ComponentDriver) -> None:
    qt_until(
        lambda: picker.observe(object_name="fluxdep.picker.status").text.startswith(
            "Points:"
        ),
        label="J3 projection",
    )


def _spectrum(picker: ComponentDriver) -> PlotAxesObservation:
    (axes,) = [a for a in picker.plots().axes if a.ylabel == "Frequency (GHz)"]
    return axes


def _point(picker: ComponentDriver, x: float, y: float) -> tuple[int, int]:
    return picker.plot_point(x, y, object_name=_SPECTRUM)


def test_twotone_history_replays_points_and_lists_shortcuts(
    picker: ComponentDriver, tmp_path: Path
) -> None:
    evidence = Path(os.environ.get("FLUXDEP_HISTORY_EVIDENCE", str(tmp_path)))
    prefix = "fluxdep.picker."
    status = prefix + "status"
    initial = picker.observe(object_name=status).text.splitlines()[0]
    assert not initial.startswith("Points: 0")

    def check(step: int, expected: str, *, undo: bool, redo: bool) -> None:
        qt_until(
            lambda: picker.observe(object_name=status).text.startswith(expected),
            label=expected,
        )
        assert picker.observe(object_name=prefix + "undo").enabled == undo
        assert picker.observe(object_name=prefix + "redo").enabled == redo
        picker.screenshot(evidence / f"twotone-{step:02}.png")

    check(1, initial, undo=False, redo=False)
    picker.click("Erase all")
    check(2, "Points: 0", undo=True, redo=False)
    picker.click("Restore all")
    check(3, initial, undo=True, redo=False)

    picker.press_key(Qt.Key.Key_Z, modifiers=_CTRL, object_name=_SPECTRUM)
    check(4, "Points: 0", undo=True, redo=True)
    picker.click(object_name=prefix + "undo")
    check(5, initial, undo=False, redo=True)
    picker.press_key(
        Qt.Key.Key_Z,
        modifiers=_CTRL | Qt.KeyboardModifier.ShiftModifier,
        object_name=_SPECTRUM,
    )
    check(6, "Points: 0", undo=True, redo=True)
    picker.click(object_name=prefix + "redo")
    check(7, initial, undo=True, redo=False)
    picker.press_key(Qt.Key.Key_F1, object_name=_SPECTRUM)
    hints = picker.observe(object_name=prefix + "key_hints")
    assert hints.visible and "Ctrl+Z" in hints.text and "Ctrl+Shift+Z" in hints.text
    picker.screenshot(evidence / "twotone-08-keys.png")


def test_brush_width_control_can_exceed_the_old_limit(
    picker: ComponentDriver, tmp_path: Path
) -> None:
    radius_name = "fluxdep.picker.brush_radius"
    default_radius = picker.observe(object_name=radius_name).text
    picker.screenshot(tmp_path / "01-j3-default-width.png")
    picker.press_key(Qt.Key.Key_End, object_name="fluxdep.picker.brush_width")
    wide_radius = picker.observe(object_name=radius_name).text
    assert float(wide_radius.removesuffix(" MHz")) > 2 * float(
        default_radius.removesuffix(" MHz")
    )
    picker.screenshot(tmp_path / "02-j3-wide-brush.png")


def test_wheel_zooms_at_the_pointer_without_stealing_ctrl_wheel(
    picker: ComponentDriver, tmp_path: Path
) -> None:
    whole = _spectrum(picker)
    pointer = _point(picker, 8.0, 4.085)
    picker.screenshot(tmp_path / "01-full-spectrum.png")

    picker.wheel_at(pointer, steps=1, modifiers=_CTRL)
    picker.screenshot(tmp_path / "02-ctrl-wheel-keeps-view.png")
    assert _spectrum(picker) == whole

    picker.wheel_at(pointer, steps=1)
    picker.screenshot(tmp_path / "03-wheel-zoom.png")
    zoomed = _spectrum(picker)
    assert whole.xlim[0] < zoomed.xlim[0] < zoomed.xlim[1] < whole.xlim[1]
    assert whole.ylim[0] < zoomed.ylim[0] < zoomed.ylim[1] < whole.ylim[1]
    x, y = picker.plot_pointer_at(pointer, object_name=_SPECTRUM)
    assert x == pytest.approx(8.0, abs=0.03)
    assert y == pytest.approx(4.085, abs=0.00025)
    assert _point(picker, 8.0, 4.085) == pytest.approx(pointer, abs=1)

    # The inverse gesture cannot zoom out beyond the original view.
    picker.wheel_at(pointer, steps=-20)
    picker.screenshot(tmp_path / "04-wheel-clamped.png")
    assert _spectrum(picker) == whole


def test_rectangle_zoom_does_not_brush_and_both_reset_controls_restore_the_view(
    picker: ComponentDriver, tmp_path: Path
) -> None:
    whole = _spectrum(picker)
    start, end = _point(picker, 6, 4.065), _point(picker, 23, 4.19)
    picker.press_key(Qt.Key.Key_Z, object_name=_SPECTRUM)
    picker.screenshot(tmp_path / "01-zoom-selected.png")
    assert picker.observe("Zoom (Z)").checked
    assert not picker.observe("Erase (E)").checked

    picker.drag_at(end, start)
    picker.screenshot(tmp_path / "02-left-rectangle.png")
    rectangle = _spectrum(picker)
    assert rectangle.xlim == pytest.approx((6, 23), abs=0.06)
    assert rectangle.ylim == pytest.approx((4.065, 4.19), abs=0.0005)
    assert not picker.observe("Undo (Ctrl+Z)").enabled

    picker.click("Reset view (Home)")
    picker.screenshot(tmp_path / "03-reset-button.png")
    assert _spectrum(picker) == whole
    assert picker.observe("Zoom (Z)").checked

    picker.press_key(Qt.Key.Key_E, object_name=_SPECTRUM)
    picker.screenshot(tmp_path / "04-erase-selected.png")
    assert picker.observe("Erase (E)").checked
    picker.drag_at(start, end, button=Qt.MouseButton.MiddleButton, modifiers=_CTRL)
    picker.screenshot(tmp_path / "05-middle-rectangle.png")
    assert _spectrum(picker) == rectangle
    assert picker.observe("Erase (E)").checked
    assert not picker.observe("Undo (Ctrl+Z)").enabled

    picker.press_key(Qt.Key.Key_Home, object_name=_SPECTRUM)
    picker.screenshot(tmp_path / "06-home.png")
    assert _spectrum(picker) == whole


def test_pan_clamps_and_the_view_survives_tabs_detector_edits_and_undo(
    picker: ComponentDriver, tmp_path: Path
) -> None:
    whole = _spectrum(picker)
    status_name = "fluxdep.picker.status"
    initial_status = picker.observe(object_name=status_name).text
    picker.wheel_at(_point(picker, 15, 4.12), steps=3)
    picker.screenshot(tmp_path / "01-zoomed.png")
    zoomed = _spectrum(picker)

    picker.drag_at(
        _point(picker, 14, 4.12),
        _point(picker, 20, 4.10),
        button=Qt.MouseButton.MiddleButton,
    )
    picker.screenshot(tmp_path / "02-middle-pan.png")
    shifted = _spectrum(picker)
    assert shifted.xlim == pytest.approx(tuple(x - 6 for x in zoomed.xlim), abs=0.06)
    assert shifted.ylim == pytest.approx(
        tuple(y + 0.02 for y in zoomed.ylim), abs=0.0005
    )
    assert picker.observe("Erase (E)").checked

    picker.press_key(Qt.Key.Key_P, object_name=_SPECTRUM)
    picker.screenshot(tmp_path / "03-pan-selected.png")
    assert picker.observe("Pan (P)").checked
    assert not picker.observe("Erase (E)").checked
    picker.drag_at(_point(picker, 2, 4.13), _point(picker, 14, 4.13))
    picker.screenshot(tmp_path / "04-left-pan-clamped.png")
    clamped = _spectrum(picker)
    assert clamped.xlim[0] == whole.xlim[0]
    assert clamped.xlim[1] - clamped.xlim[0] == pytest.approx(
        shifted.xlim[1] - shifted.xlim[0]
    )
    assert picker.observe(object_name=status_name).text == initial_status
    assert not picker.observe("Undo (Ctrl+Z)").enabled

    picker.select_tab("Signal")
    picker.screenshot(tmp_path / "05-signal.png")
    assert _spectrum(picker) == clamped
    assert picker.observe("Zoom (Z)").enabled and picker.observe("Pan (P)").checked
    assert not picker.observe("Erase (E)").enabled

    picker.select_tab("Source 1")
    picker.screenshot(tmp_path / "06-source1.png")
    assert _spectrum(picker) == clamped
    source_status = picker.observe(object_name=status_name).text
    _edit_and_undo_without_moving_the_view(picker, tmp_path, clamped)
    _resume_brush_after_panning(picker, tmp_path, clamped, source_status)

    picker.press_key(Qt.Key.Key_F1, object_name=_SPECTRUM)
    picker.screenshot(tmp_path / "13-keys.png")
    assert picker.observe(object_name="fluxdep.picker.key_hints").fully_visible


def _edit_and_undo_without_moving_the_view(
    picker: ComponentDriver, tmp_path: Path, view: PlotAxesObservation
) -> None:
    prominence = "fluxdep.picker.source1_prominence"
    original_prominence = float(picker.text_input(object_name=prominence).text)
    new_prominence = original_prominence + 1.0
    picker.enter_text(value=str(new_prominence), object_name=prominence)
    _ready(picker)
    picker.screenshot(tmp_path / "07-recomputed.png")
    assert float(picker.text_input(object_name=prominence).text) == pytest.approx(
        new_prominence
    )
    assert _spectrum(picker) == view
    assert picker.observe("Pan (P)").checked

    picker.press_key(Qt.Key.Key_Z, object_name=_SPECTRUM, modifiers=_CTRL)
    _ready(picker)
    picker.screenshot(tmp_path / "08-undo.png")
    assert float(picker.text_input(object_name=prominence).text) == original_prominence
    assert _spectrum(picker) == view
    assert picker.observe("Pan (P)").checked


def _resume_brush_after_panning(
    picker: ComponentDriver,
    tmp_path: Path,
    view: PlotAxesObservation,
    initial_status: str,
) -> None:
    status_name = "fluxdep.picker.status"
    picker.click("Erase (E)")
    picker.screenshot(tmp_path / "09-back-to-erase.png")
    picker.drag_at(_point(picker, 6, 4.105), _point(picker, 12, 4.125))
    _ready(picker)
    picker.screenshot(tmp_path / "10-erase-after-zoom.png")
    assert picker.observe("Erase (E)").checked
    assert "Erased cells: 0" not in picker.observe(object_name=status_name).text
    assert _spectrum(picker) == view

    picker.click("Select (S)")
    picker.screenshot(tmp_path / "11-back-to-select.png")
    picker.drag_at(_point(picker, 6, 4.105), _point(picker, 12, 4.125))
    _ready(picker)
    picker.screenshot(tmp_path / "12-select-after-zoom.png")
    assert picker.observe("Select (S)").checked
    assert picker.observe(object_name=status_name).text == initial_status
    assert _spectrum(picker) == view
