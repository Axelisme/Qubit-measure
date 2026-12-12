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
def zoomed_picker(qapp) -> Iterator[ComponentDriver]:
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
    # Start already zoomed: the picker has no zoom toolbar of its own.
    widget.figure.axes[0].set(xlim=(-0.5, 16.0), ylim=(4.035, 4.149))
    widget.resize(1100, 900)
    widget.show()
    try:
        yield ComponentDriver(widget)
    finally:
        widget.teardown()
        widget.close()
        widget.deleteLater()
        session.dispose()
        qapp.processEvents()


def test_display_controls_on_a_zoomed_spectrum(
    zoomed_picker: ComponentDriver, tmp_path: Path
) -> None:
    picker = zoomed_picker

    def ready() -> None:
        qt_until(
            lambda: picker.observe(object_name=_PREFIX + "finish").enabled,
            label="J3 projection",
        )

    def lower() -> float:
        return float(picker.text_input(object_name=_PREFIX + "gray_lower").text)

    ready()
    for _ in range(2):
        picker.press_key(Qt.Key.Key_PageDown, object_name=_PREFIX + "parameters")
    picker.screenshot(tmp_path / "01-default-z.png")
    assert picker.observe(object_name=_PREFIX + "display_signal").text == "|z|"
    assert picker.observe(object_name=_PREFIX + "show_erased").fully_visible
    spot = picker.plot_point(2.0, 4.060, object_name=_SPECTRUM)

    picker.select_combo("S", object_name=_PREFIX + "display_signal")
    picker.screenshot(tmp_path / "02-s.png")
    assert picker.observe(object_name=_PREFIX + "display_signal").text == "S"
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
    picker.screenshot(tmp_path / "07-erase-on-zoomed-spectrum.png")
    status = picker.observe(object_name=_PREFIX + "status").text
    assert "Hidden: 3\n" in status
    # One boundary cell can fall either side of the radius after pixel rounding.
    assert status.splitlines()[1] in {"Erased cells: 62", "Erased cells: 63"}

    picker.click(object_name=_PREFIX + "show_changes")
    picker.screenshot(tmp_path / "08-changes-off.png")
    assert picker.observe(object_name=_PREFIX + "show_changes").checked is False

    picker.click(object_name=_PREFIX + "show_erased")
    picker.screenshot(tmp_path / "09-erased-overlay.png")
    assert picker.observe(object_name=_PREFIX + "show_erased").checked is True
    assert picker.observe(object_name=_PREFIX + "status").text == status
