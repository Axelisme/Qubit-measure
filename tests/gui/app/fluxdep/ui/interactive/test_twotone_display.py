"""J3 display controls exercised through a shown picker and synthetic spectrum."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QDockWidget
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.twotone_detect import TwoToneInputs
from zcu_tools.gui.app.fluxdep.ui.interactive.find_points import FindPointsWidget

from tests.gui._observations import PlotAxesObservation
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver

_PREFIX = "fluxdep.picker."
_SPECTRUM = _PREFIX + "spectrum"
_HISTOGRAM = _PREFIX + "display_histogram"


@pytest.fixture
def picker_inputs() -> TwoToneInputs:
    traces = np.arange(32, dtype=float)
    bins = np.arange(241, dtype=float)
    rng = np.random.default_rng(42)
    signals = rng.normal(size=(32, 241)) + 1j * rng.normal(size=(32, 241))
    signals += 2.1 * (0.8 + 0.6j) * np.exp(-0.5 * ((bins - 120) / 2.0) ** 2)
    signals[:8] += (14.0 + 10.0j) * np.exp(-0.5 * ((bins - 60) / 2.0) ** 2)
    return TwoToneInputs(FluxPickInputs(signals, traces, 4 + bins / 1000))


def test_source2_shows_candidates_but_display_toggle_shows_merged_points(
    shown_picker: ComponentDriver, tmp_path: Path
) -> None:
    picker = shown_picker
    _ready(picker)
    picker.select_tab("Source 2")
    _ready(picker)
    picker.screenshot(tmp_path / "01-source2-candidates.png")
    candidates = picker.plot_marker_count(object_name=_SPECTRUM)

    picker.select_tab("Display")
    _ready(picker)
    picker.click(object_name=_PREFIX + "show_source1")
    picker.screenshot(tmp_path / "02-display-merged-source2.png")
    # Overlapping lines yield fewer source-2 marks after merge, but some survive.
    assert 0 < picker.plot_marker_count(object_name=_SPECTRUM) < candidates
    picker.click(object_name=_PREFIX + "show_source2")
    picker.screenshot(tmp_path / "03-display-no-sources.png")
    assert picker.plot_marker_count(object_name=_SPECTRUM) == 0


def test_source_tabs_share_one_brush_selection(
    shown_picker: ComponentDriver, tmp_path: Path
) -> None:
    picker = shown_picker
    _ready(picker)
    picker.select_tab("Source 2")
    original = picker.plot_marker_count(object_name=_SPECTRUM)
    assert original > 0
    picker.screenshot(tmp_path / "01-source2.png")

    picker.select_tab("Source 1")
    start = picker.plot_point(0.5, 4.12, object_name=_SPECTRUM)
    end = picker.plot_point(30.5, 4.12, object_name=_SPECTRUM)
    picker.screenshot(tmp_path / "02-source1.png")
    picker.drag_at(start, end)
    _ready(picker)
    picker.screenshot(tmp_path / "03-erased-on-source1.png")

    picker.select_tab("Source 2")
    erased = picker.plot_marker_count(object_name=_SPECTRUM)
    picker.screenshot(tmp_path / "04-source2-after-erase.png")
    assert erased < original

    picker.press_key(Qt.Key.Key_S, object_name=_SPECTRUM)
    start = picker.plot_point(0.5, 4.12, object_name=_SPECTRUM)
    end = picker.plot_point(30.5, 4.12, object_name=_SPECTRUM)
    picker.screenshot(tmp_path / "05-select-tool.png")
    with picker.hold_at(*end) as move:
        move(start)
        picker.screenshot(tmp_path / "06-restoring.png")
        assert picker.plot_marker_count(object_name=_SPECTRUM) > erased
    _ready(picker)
    picker.screenshot(tmp_path / "07-source2-restored.png")
    assert picker.plot_marker_count(object_name=_SPECTRUM) == original


def test_display_controls(shown_picker: ComponentDriver, tmp_path: Path) -> None:
    picker = shown_picker

    def ready() -> None:
        qt_until(
            lambda: picker.observe(object_name=_PREFIX + "status").text.startswith(
                "Points:"
            ),
            label="J3 projection",
        )

    def lower() -> float:
        return float(picker.text_input(object_name=_PREFIX + "gray_lower").text)

    ready()
    picker.screenshot(tmp_path / "01-default-z.png")
    assert picker.observe(object_name=_PREFIX + "display_background_z").checked
    assert picker.observe(object_name=_PREFIX + "show_erased").fully_visible
    spot = picker.plot_point(2.0, 4.060, object_name=_SPECTRUM)

    picker.click(object_name=_PREFIX + "display_background_s")
    picker.screenshot(tmp_path / "02-s.png")
    assert picker.observe(object_name=_PREFIX + "display_background_s").checked
    assert any(axis.xlabel == "S (σ)" for axis in picker.plots().axes)
    assert picker.plot_point(2.0, 4.060, object_name=_SPECTRUM) == spot

    start = lower()
    picker.drag_at(
        picker.plot_point(start, 2, object_name=_HISTOGRAM),
        picker.plot_point(start - 1.0, 2, object_name=_HISTOGRAM),
    )
    picker.screenshot(tmp_path / "03-drag-lower-cut.png")
    assert lower() == pytest.approx(start - 1.0, abs=0.15)

    picker.click(object_name=_PREFIX + "show_source2")
    picker.screenshot(tmp_path / "04-source-2-off.png")
    assert picker.observe(object_name=_PREFIX + "show_source2").checked is False

    assert picker.plot_point(2.0, 4.060, object_name=_SPECTRUM) == spot
    with picker.hold_at(*spot, button=Qt.MouseButton.RightButton):
        picker.screenshot(tmp_path / "05-right-held.png")
        assert not picker.observe(object_name=_PREFIX + "undo").enabled
    picker.screenshot(tmp_path / "06-right-released.png")
    assert picker.observe(object_name=_PREFIX + "show_source2").checked is False

    picker.click_at(*spot)
    ready()
    picker.screenshot(tmp_path / "07-erase-on-spectrum.png")
    status = picker.observe(object_name=_PREFIX + "status").text
    assert "Hidden: 3 · Erased cells:" in status
    # One boundary cell can fall either side of the radius after pixel rounding.
    erased = status.split("Erased cells: ", 1)[1].split()[0]
    assert int(erased) > 0

    picker.click(object_name=_PREFIX + "show_erased")
    picker.screenshot(tmp_path / "08-erased-overlay.png")
    assert picker.observe(object_name=_PREFIX + "show_erased").checked is True
    assert picker.observe(object_name=_PREFIX + "status").text == status


@pytest.mark.parametrize("focus", ["tab", "toolbar", "background"])
def test_tab_and_background_shortcuts_follow_editor_focus(
    shown_picker: ComponentDriver, tmp_path: Path, focus: str
) -> None:
    picker = shown_picker
    _ready(picker)
    focus_kind, focus_name = {
        "tab": ("QTabBar", ""),
        "toolbar": ("QPushButton", _PREFIX + "reset_view"),
        "background": ("QPushButton", _PREFIX + "display_background_mag"),
    }[focus]

    def reached_control() -> bool:
        focused = picker.focused_input()
        return focused.kind == focus_kind and (
            not focus_name or focused.object_name == focus_name
        )

    _tab_to(picker, reached_control, focus)
    picker.screenshot(tmp_path / "01-focused.png")

    picker.press_key(Qt.Key.Key_V)
    picker.screenshot(tmp_path / "02-next-background.png")
    switched = picker.observe(object_name=_PREFIX + "display_background_s").checked
    for key, caption in (
        (Qt.Key.Key_1, "Signal"),
        (Qt.Key.Key_2, "Source 1"),
        (Qt.Key.Key_3, "Source 2"),
        (Qt.Key.Key_4, "Display"),
    ):
        if focus == "background" and key != Qt.Key.Key_1:
            # The original button becomes hidden after switching away from Display.
            _tab_to(picker, lambda: picker.focused_input().kind == "QTabBar", "tab bar")
        picker.press_key(key)
        picker.screenshot(tmp_path / f"tab-{caption}.png")
        assert picker.tabs("Display").current == caption
    assert switched

    field = _PREFIX + "gray_upper"
    _tab_to(picker, lambda: picker.text_input(object_name=field).focused, "gray upper")
    picker.press_key(Qt.Key.Key_A, modifiers=Qt.KeyboardModifier.ControlModifier)
    picker.type_text("2v")
    picker.screenshot(tmp_path / "03-text-keeps-keys.png")
    assert picker.text_input(object_name=field).text == "2v"
    assert picker.tabs("Display").current == "Display"
    assert picker.observe(object_name=_PREFIX + "display_background_s").checked


@pytest.fixture
def floating_picker(shown_picker_widget: FindPointsWidget, qapp) -> ComponentDriver:
    picker = ComponentDriver(shown_picker_widget)
    _ready(picker)
    picker.click(object_name="qt_dockwidget_floatbutton")
    dock = shown_picker_widget.findChild(QDockWidget, _PREFIX + "detection")
    assert dock is not None
    # The offscreen platform cannot transfer OS activation to a floating tool.
    dock.activateWindow()
    qapp.processEvents()
    return ComponentDriver(dock)


def test_tab_and_background_shortcuts_also_reach_the_floating_dock(
    floating_picker: ComponentDriver, tmp_path: Path
) -> None:
    picker = floating_picker
    _tab_to(
        picker, lambda: picker.focused_input().kind == "QTabBar", "floating tab bar"
    )
    picker.screenshot(tmp_path / "01-floating-tab-bar.png")
    picker.press_key(Qt.Key.Key_V)
    picker.screenshot(tmp_path / "02-floating-next-background.png")
    assert picker.observe(object_name=_PREFIX + "display_background_s").checked
    picker.press_key(Qt.Key.Key_1)
    picker.screenshot(tmp_path / "03-floating-signal.png")
    assert picker.tabs("Display").current == "Signal"


def test_shared_background_cycles_and_remembers_mag(
    shown_picker: ComponentDriver, tmp_path: Path
) -> None:
    picker = shown_picker
    _check_default_display(picker, tmp_path)
    upper = _PREFIX + "gray_upper"
    z_upper = picker.text_input(object_name=upper).text
    _tab_key(picker, Qt.Key.Key_V)
    picker.screenshot(tmp_path / "02-display-s.png")
    assert picker.observe(object_name=_PREFIX + "display_background_s").checked
    assert any(axis.xlabel == "S (σ)" for axis in picker.plots().axes)
    s_upper = picker.text_input(object_name=upper).text

    _tab_key(picker, Qt.Key.Key_V)
    picker.screenshot(tmp_path / "03-display-mag.png")
    assert picker.observe(object_name=_PREFIX + "display_background_mag").checked
    assert any(axis.xlabel == "Mag (a.u.)" for axis in picker.plots().axes)
    assert picker.text_input(object_name=upper).text not in {z_upper, s_upper}

    picker.enter_text(value="2.5", object_name=upper)
    picker.screenshot(tmp_path / "04-mag-gray-range.png")
    assert picker.text_input(object_name=upper).text == "2.5"
    picker.click(object_name=_PREFIX + "show_source2")
    picker.screenshot(tmp_path / "05-display-mag-source1.png")
    assert not picker.observe(object_name=_PREFIX + "show_source2").checked

    _check_fixed_source_tabs_and_change_threshold(picker, tmp_path)
    _tab_key(picker, Qt.Key.Key_1)
    picker.screenshot(tmp_path / "10-signal-mag.png")
    assert picker.tabs("Display").current == "Signal"
    assert picker.observe(object_name=_PREFIX + "signal_background_mag").checked
    assert not picker.observe("Erase (E)").enabled
    assert not picker.observe("Select (S)").enabled
    assert not picker.observe(object_name=_PREFIX + "brush_width").enabled

    _tab_key(picker, Qt.Key.Key_V)
    picker.screenshot(tmp_path / "11-signal-z.png")
    assert picker.observe(object_name=_PREFIX + "signal_background_z").checked
    _tab_key(picker, Qt.Key.Key_4)
    picker.screenshot(tmp_path / "12-display-z.png")
    assert picker.observe(object_name=_PREFIX + "display_background_z").checked

    picker.select_tab("Signal")
    picker.screenshot(tmp_path / "13-signal-z.png")
    picker.click(object_name=_PREFIX + "signal_background_mag")
    picker.screenshot(tmp_path / "14-signal-mag-via-button.png")
    assert picker.observe(object_name=_PREFIX + "signal_background_mag").checked
    picker.select_tab("Display")
    picker.screenshot(tmp_path / "15-display-mag-retained.png")
    assert picker.tabs("Display").current == "Display"
    assert picker.observe(object_name=_PREFIX + "display_background_mag").checked
    assert picker.text_input(object_name=upper).text == "2.5"
    assert picker.observe(object_name=_PREFIX + "show_source1").checked
    assert not picker.observe(object_name=_PREFIX + "show_source2").checked


def _check_default_display(picker: ComponentDriver, tmp_path: Path) -> None:
    _ready(picker)
    picker.screenshot(tmp_path / "01-display.png")
    tabs = picker.tabs("Display")
    assert tabs.current == "Display"
    assert tabs.captions == ("Signal", "Source 1", "Source 2", "Display")
    assert picker.observe(object_name=_PREFIX + "display_background_z").checked
    assert not picker.legends().texts
    bounds = picker.observe(object_name=_SPECTRUM).bounds
    assert bounds is not None and 680 <= bounds[2] <= 770
    assert picker.observe(object_name=_PREFIX + "status").caption_fits


def _check_fixed_source_tabs_and_change_threshold(
    picker: ComponentDriver, tmp_path: Path
) -> None:
    _tab_key(picker, Qt.Key.Key_2)
    picker.screenshot(tmp_path / "06-source1.png")
    assert picker.tabs("Display").current == "Source 1"
    threshold = _PREFIX + "source1_threshold"
    assert picker.observe(object_name=threshold).fully_visible
    _tab_key(picker, Qt.Key.Key_V)
    picker.screenshot(tmp_path / "07-source1-v-is-ignored.png")
    picker.enter_text(value="7", object_name=threshold)
    _ready(picker)
    picker.screenshot(tmp_path / "08-source1-threshold.png")
    assert float(picker.text_input(object_name=threshold).text) == 7.0

    _tab_key(picker, Qt.Key.Key_3)
    picker.screenshot(tmp_path / "09-source2.png")
    assert picker.tabs("Display").current == "Source 2"
    assert picker.observe(object_name=_PREFIX + "clip").fully_visible


def test_shortcuts_leave_text_input_alone_and_keys_toggle(
    shown_picker: ComponentDriver, tmp_path: Path
) -> None:
    picker = shown_picker
    _ready(picker)
    _tab_key(picker, Qt.Key.Key_F1)
    picker.screenshot(tmp_path / "01-keys.png")
    hints = picker.observe(object_name=_PREFIX + "key_hints").text
    for hint in ("Ctrl+Z", "F1", "1–4", "Right", "Left", "Switch background"):
        assert hint in hints
    _tab_key(picker, Qt.Key.Key_F1)
    picker.screenshot(tmp_path / "02-keys-closed.png")
    assert not picker.observe(object_name=_PREFIX + "key_hints").visible

    field = _PREFIX + "gray_lower"
    for _ in range(24):
        if picker.text_input(object_name=field).focused:
            break
        picker.press_key(Qt.Key.Key_Tab)
    assert picker.text_input(object_name=field).focused
    picker.type_text("s")
    picker.screenshot(tmp_path / "03-editing.png")
    assert "s" in picker.text_input(object_name=field).text
    assert picker.observe("Erase (E)").checked

    picker.click_at(
        *picker.plot_point(2, 4.060, object_name=_SPECTRUM),
        button=Qt.MouseButton.RightButton,
    )
    picker.press_key(Qt.Key.Key_S)
    picker.screenshot(tmp_path / "04-select.png")
    assert picker.observe("Select (S)").checked


def test_erase_and_restore_all_each_offer_undo(
    shown_picker: ComponentDriver, tmp_path: Path
) -> None:
    picker = shown_picker
    _ready(picker)
    initial = picker.observe(object_name=_PREFIX + "status").text
    assert not initial.startswith("Points: 0")
    picker.screenshot(tmp_path / "01-initial.png")

    picker.click("Erase all")
    _ready(picker)
    erased = picker.observe(object_name=_PREFIX + "status").text
    assert erased.startswith("Points: 0 · Hidden:")
    picker.screenshot(tmp_path / "02-erased.png")

    picker.press_key(
        Qt.Key.Key_Z,
        object_name=_SPECTRUM,
        modifiers=Qt.KeyboardModifier.ControlModifier,
    )
    _ready(picker)
    assert picker.observe(object_name=_PREFIX + "status").text == initial
    picker.screenshot(tmp_path / "03-undo-erase.png")

    picker.click("Erase all")
    _ready(picker)
    picker.screenshot(tmp_path / "04-erased-again.png")
    picker.click("Restore all")
    _ready(picker)
    assert picker.observe(object_name=_PREFIX + "status").text == initial
    picker.screenshot(tmp_path / "05-restored.png")

    picker.click("Undo (Ctrl+Z)")
    _ready(picker)
    assert picker.observe(object_name=_PREFIX + "status").text == erased
    picker.screenshot(tmp_path / "06-undo-restore.png")


def test_source_histogram_drag_separates_gray_and_detection(
    shown_picker: ComponentDriver, tmp_path: Path
) -> None:
    picker = shown_picker
    _ready(picker)
    picker.select_tab("Source 1")
    picker.screenshot(tmp_path / "01-source-default.png")
    band = _gray(picker)
    assert band[1] == pytest.approx(_value(picker, "source1_threshold"))
    assert _histogram(picker, "|z|").visible_curves == 4
    initial = _status(picker)

    def at(x: float, *, top: bool = False) -> tuple[int, int]:
        return _histogram_point(picker, "source1", "|z|", x, top=top)

    with picker.hold_at(*at(band[0])) as move:
        move(at(1.5))
        picker.screenshot(tmp_path / "02-lower-held.png")
        assert _gray(picker) == pytest.approx((1.5, band[1]), abs=0.15)
        assert _status(picker) == initial
    picker.screenshot(tmp_path / "03-lower-released.png")
    picker.drag_at(at(band[1]), at(5.0))
    picker.screenshot(tmp_path / "04-overlap-bottom-drag.png")
    adjusted = _gray(picker)
    assert adjusted == pytest.approx((1.5, 5.0), abs=0.15)
    assert _status(picker) == initial
    assert not picker.observe("Undo (Ctrl+Z)").enabled

    noise = float(initial.split("noise ", 1)[1].split()[0])
    picker.drag_at(at(noise, top=True), at(noise + 1.0, top=True))
    picker.screenshot(tmp_path / "05-noise-not-draggable.png")
    assert _gray(picker) == adjusted
    assert _status(picker) == initial

    with picker.hold_at(*at(band[1], top=True)) as move:
        move(at(5.5, top=True))
        picker.screenshot(tmp_path / "06-threshold-held.png")
        assert _status(picker) == initial
        assert _value(picker, "source1_threshold") == pytest.approx(band[1])
        assert _gray(picker) == adjusted
    _ready(picker)
    picker.screenshot(tmp_path / "07-threshold-committed.png")
    assert _value(picker, "source1_threshold") == pytest.approx(5.5, abs=0.15)
    assert _status(picker).split(" · ", 1)[0] != initial.split(" · ", 1)[0]
    assert _gray(picker) == adjusted

    picker.enter_text(value="2", object_name=_PREFIX + "source1_prominence")
    _ready(picker)
    picker.screenshot(tmp_path / "08-manual-prominence.png")
    assert _gray(picker) == adjusted


def test_histogram_focuses_on_typical_values_but_keeps_explicit_limits_visible(
    shown_picker: ComponentDriver, tmp_path: Path
) -> None:
    picker = shown_picker
    _ready(picker)
    picker.screenshot(tmp_path / "01-focused-display.png")
    assert _histogram(picker, "|z|").xlim[1] < 10

    picker.enter_text(value="25", object_name=_PREFIX + "gray_upper")
    picker.screenshot(tmp_path / "02-display-expanded-to-gray-limit.png")
    assert _histogram(picker, "|z|").xlim[1] >= 25
    assert _gray(picker)[1] == 25

    picker.select_tab("Source 1")
    picker.screenshot(tmp_path / "03-source-shared-expanded-range.png")
    assert _histogram(picker, "|z|").xlim[1] >= 25
    picker.enter_text(value="15", object_name=_PREFIX + "source1_threshold")
    _ready(picker)
    picker.screenshot(tmp_path / "04-source-expanded-past-gray-limit.png")
    assert _histogram(picker, "|z|").xlim[1] >= 30
    assert _gray(picker)[1] == 25


def _histogram_point(
    picker: ComponentDriver, page: str, signal: str, x: float, *, top: bool = False
) -> tuple[int, int]:
    low, high = _histogram(picker, signal).ylim
    y = low * (high / low) ** (0.8 if top else 0.2)
    return picker.plot_point(x, y, object_name=_PREFIX + page + "_histogram")


def test_source_reset_uses_group_defaults_but_gray_stays_outside_undo(
    shown_picker: ComponentDriver, tmp_path: Path
) -> None:
    picker = shown_picker
    _ready(picker)
    default_gray = _gray(picker)
    picker.select_tab("Source 1")
    picker.screenshot(tmp_path / "01-overlapping-default.png")
    default_prominence = _value(picker, "source1_prominence")
    picker.drag_at(
        _histogram_point(picker, "source1", "|z|", default_gray[1], top=True),
        _histogram_point(picker, "source1", "|z|", 5.5, top=True),
    )
    _ready(picker)
    picker.screenshot(tmp_path / "02-overlap-top-drag.png")
    assert _value(picker, "source1_threshold") == pytest.approx(5.5, abs=0.15)
    assert _gray(picker) == default_gray
    picker.enter_text(value="2", object_name=_PREFIX + "source1_prominence")
    _ready(picker)
    picker.screenshot(tmp_path / "03-prominence-override.png")
    picker.select_tab("Display")
    picker.screenshot(tmp_path / "04-display-before-edit.png")
    picker.enter_text(value="1.5", object_name=_PREFIX + "gray_lower")
    picker.screenshot(tmp_path / "05-display-gray-edited.png")
    picker.select_tab("Source 1")
    picker.screenshot(tmp_path / "06-source-shared-gray.png")
    assert _gray(picker) == (1.5, default_gray[1])

    picker.click("Reset source 1")
    _ready(picker)
    picker.screenshot(tmp_path / "07-source-reset.png")
    assert _gray(picker) == default_gray
    assert _value(picker, "source1_threshold") == pytest.approx(default_gray[1])
    assert _value(picker, "source1_prominence") == default_prominence
    picker.click("Undo (Ctrl+Z)")
    _ready(picker)
    picker.screenshot(tmp_path / "08-source-undo-gray-retained.png")
    assert _gray(picker) == default_gray
    assert _value(picker, "source1_threshold") == pytest.approx(5.5, abs=0.15)
    assert _value(picker, "source1_prominence") == 2


def test_signal_and_display_histograms_share_current_background(
    shown_picker: ComponentDriver, tmp_path: Path
) -> None:
    picker = shown_picker
    _ready(picker)
    start = _gray(picker)
    assert _histogram(picker, "|z|").visible_curves == 2
    picker.screenshot(tmp_path / "01-display-z.png")
    picker.select_tab("Signal")
    picker.screenshot(tmp_path / "02-signal-z.png")
    assert _histogram(picker, "|z|").visible_curves == 2
    picker.drag_at(
        _histogram_point(picker, "signal", "|z|", start[0]),
        _histogram_point(picker, "signal", "|z|", 1.5),
    )
    picker.screenshot(tmp_path / "03-signal-z-drag.png")
    adjusted = _gray(picker)
    assert adjusted == pytest.approx((1.5, start[1]), abs=0.15)
    picker.click(object_name=_PREFIX + "signal_background_mag")
    picker.screenshot(tmp_path / "04-signal-mag.png")
    mag = _gray(picker)
    assert mag != adjusted
    assert _histogram(picker, "Mag").visible_curves == 2
    picker.select_tab("Display")
    picker.screenshot(tmp_path / "05-display-mag.png")
    assert _gray(picker) == mag
    assert _histogram(picker, "Mag").visible_curves == 2
    picker.click(object_name=_PREFIX + "display_background_z")
    picker.screenshot(tmp_path / "06-display-z-shared-range.png")
    assert _gray(picker) == adjusted
    assert _value(picker, "gray_lower") == pytest.approx(adjusted[0])
    assert not picker.observe("Undo (Ctrl+Z)").enabled

    picker.select_tab("Source 1")
    picker.screenshot(tmp_path / "07-source1-before-gray-only-reset.png")
    picker.click("Reset source 1")
    picker.screenshot(tmp_path / "08-gray-only-reset.png")
    assert _gray(picker) == start
    assert not picker.observe("Undo (Ctrl+Z)").enabled


def _histogram(picker: ComponentDriver, signal: str) -> PlotAxesObservation:
    return next(ax for ax in picker.plots().axes if ax.xlabel.startswith(signal + " ("))


def _gray(picker: ComponentDriver) -> tuple[float, float]:
    ((lower, upper),) = next(
        ax.image_limits for ax in picker.plots().axes if ax.image_limits
    )
    assert lower is not None and upper is not None
    return lower, upper


def _value(picker: ComponentDriver, name: str) -> float:
    return float(picker.text_input(object_name=_PREFIX + name).text)


def _status(picker: ComponentDriver) -> str:
    return picker.observe(object_name=_PREFIX + "status").text


def _ready(picker: ComponentDriver) -> None:
    qt_until(
        lambda: picker.observe(object_name=_PREFIX + "status").text.startswith(
            "Points:"
        ),
        label="J3 projection",
    )


def _tab_to(picker: ComponentDriver, reached: Callable[[], bool], label: str) -> None:
    for _ in picker.visible().widgets:
        if reached():
            return
        picker.press_key(Qt.Key.Key_Tab)
    pytest.fail(f"Tab traversal did not reach {label}")


def _tab_key(picker: ComponentDriver, key: Qt.Key) -> None:
    picker.press_key(key, object_name=_SPECTRUM)
