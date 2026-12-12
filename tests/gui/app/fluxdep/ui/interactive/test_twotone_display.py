"""J3 display controls exercised through a shown picker and synthetic spectrum."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from qtpy.QtCore import Qt
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.twotone_detect import TwoToneInputs
from zcu_tools.gui.app.fluxdep.interactive import TwoTonePickContext
from zcu_tools.gui.app.fluxdep.twotone import TwoTonePickPlugin
from zcu_tools.gui.app.fluxdep.ui.interactive.find_points import FindPointsWidget
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver

_PREFIX = "fluxdep.picker."
_SPECTRUM = _PREFIX + "spectrum"
_HISTOGRAM = _PREFIX + "display_histogram"


@pytest.fixture
def shown_picker(qapp) -> Iterator[ComponentDriver]:
    traces = np.arange(32, dtype=float)
    bins = np.arange(241, dtype=float)
    rng = np.random.default_rng(42)
    signals = rng.normal(size=(32, 241)) + 1j * rng.normal(size=(32, 241))
    signals += 2.1 * (0.8 + 0.6j) * np.exp(-0.5 * ((bins - 120) / 2.0) ** 2)
    signals[:8] += (14.0 + 10.0j) * np.exp(-0.5 * ((bins - 60) / 2.0) ** 2)
    plugin = TwoTonePickPlugin(
        TwoToneInputs(FluxPickInputs(signals, traces, 4 + bins / 1000))
    )
    session = plugin.open(ManualOwnerScheduler())
    widget = FindPointsWidget(
        TwoTonePickContext("two-lines", plugin, session, 0.5, 0.0)
    )
    widget.resize(1100, 700)
    widget.show()
    try:
        yield ComponentDriver(widget)
    finally:
        widget.teardown()
        widget.close()
        widget.deleteLater()
        session.dispose()
        qapp.processEvents()


def test_display_controls(shown_picker: ComponentDriver, tmp_path: Path) -> None:
    picker = shown_picker

    def ready() -> None:
        qt_until(
            lambda: picker.observe(object_name=_PREFIX + "finish").enabled,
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
    assert int(erased) in {62, 63}

    picker.click(object_name=_PREFIX + "show_erased")
    picker.screenshot(tmp_path / "08-erased-overlay.png")
    assert picker.observe(object_name=_PREFIX + "show_erased").checked is True
    assert picker.observe(object_name=_PREFIX + "status").text == status


def test_detection_tabs_follow_sources_and_remember_display(
    shown_picker: ComponentDriver, tmp_path: Path
) -> None:
    picker = shown_picker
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

    picker.click(object_name=_PREFIX + "display_background_s")
    picker.click(object_name=_PREFIX + "show_source2")
    picker.screenshot(tmp_path / "02-display-s-source1.png")
    _tab_key(picker, Qt.Key.Key_2)
    picker.screenshot(tmp_path / "03-source1.png")
    assert picker.tabs("Display").current == "Source 1"
    assert picker.observe(object_name=_PREFIX + "source1_threshold").fully_visible

    _tab_key(picker, Qt.Key.Key_3)
    picker.screenshot(tmp_path / "04-source2.png")
    assert picker.tabs("Display").current == "Source 2"
    assert picker.observe(object_name=_PREFIX + "clip").fully_visible

    _tab_key(picker, Qt.Key.Key_1)
    picker.screenshot(tmp_path / "05-signal-s.png")
    assert picker.tabs("Display").current == "Signal"
    assert picker.observe(object_name=_PREFIX + "signal_background_s").checked
    assert not picker.observe("Erase (E)").enabled
    assert not picker.observe("Select (S)").enabled
    assert not picker.observe(object_name=_PREFIX + "brush_width").enabled
    _tab_key(picker, Qt.Key.Key_V)
    picker.screenshot(tmp_path / "06-signal-z.png")
    assert picker.observe(object_name=_PREFIX + "signal_background_z").checked

    _tab_key(picker, Qt.Key.Key_4)
    picker.screenshot(tmp_path / "07-display-z-source1.png")
    assert picker.tabs("Display").current == "Display"
    assert picker.observe(object_name=_PREFIX + "display_background_z").checked
    assert picker.observe(object_name=_PREFIX + "show_source1").checked
    assert not picker.observe(object_name=_PREFIX + "show_source2").checked


def test_shortcuts_leave_text_input_alone_and_keys_toggle(
    shown_picker: ComponentDriver, tmp_path: Path
) -> None:
    picker = shown_picker
    _ready(picker)
    _tab_key(picker, Qt.Key.Key_F1)
    picker.screenshot(tmp_path / "01-keys.png")
    hints = picker.observe(object_name=_PREFIX + "key_hints").text
    for hint in ("Ctrl+Z", "F1", "1–4", "Right", "Left"):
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


def _ready(picker: ComponentDriver) -> None:
    qt_until(lambda: picker.observe("Finish").enabled, label="J3 projection")


def _tab_key(picker: ComponentDriver, key: Qt.Key) -> None:
    picker.press_key(key, object_name=_SPECTRUM)
