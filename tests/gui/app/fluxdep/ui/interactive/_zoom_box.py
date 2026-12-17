"""Drive the shared spectrum navigation contract on either picker page."""

import os
from pathlib import Path

from qtpy.QtCore import Qt

from tests.gui._user_input import ComponentDriver

_SPECTRUM = "fluxdep.picker.spectrum"


def check_zoom_box(
    driver: ComponentDriver, draws: list[bool], page: str, tmp_path: Path
) -> None:
    """Check overlay-only motion, cancellation, and full frames for viewport edits."""
    evidence = Path(os.environ.get("FLUXDEP_REVIEW_EVIDENCE", str(tmp_path)))

    def limits():
        axes = driver.plots().axes[0]
        return axes.xlim, axes.ylim

    def point(fraction: float) -> tuple[int, int]:
        xlim, ylim = limits()
        return driver.plot_point(
            xlim[0] + fraction * (xlim[1] - xlim[0]),
            ylim[0] + fraction * (ylim[1] - ylim[0]),
            object_name=_SPECTRUM,
        )

    def screenshot(step: str) -> None:
        driver.screenshot(evidence / f"{page}-{step}.png")

    native = limits()
    start, mid, end = point(0.25), point(0.6), point(0.75)
    driver.click("Zoom (Z)")
    screenshot("01-zoom-tool")
    draws.clear()
    with driver.hold_at(*start) as move:
        for position, step in ((mid, "02-box-held"), (end, "03-box-moved")):
            move(position)
            screenshot(step)
            assert limits() == native
            assert not draws
    zoomed = limits()
    assert draws and zoomed != native
    screenshot("04-zoom-released")
    driver.click("Reset view (Home)")
    assert limits() == native
    screenshot("05-reset")

    draws.clear()
    with driver.hold_at(*start) as move:
        move(end)
        screenshot("06-box-before-cancel")
        driver.press_key(Qt.Key.Key_E, object_name=_SPECTRUM)
        assert driver.observe("Erase (E)").checked
        assert not draws
        screenshot("07-cancel-with-button-held")
    assert limits() == native
    assert not draws
    screenshot("08-cancel-released")

    driver.drag_at(
        start,
        end,
        button=Qt.MouseButton.MiddleButton,
        modifiers=Qt.KeyboardModifier.ControlModifier,
    )
    assert limits() == zoomed
    screenshot("09-middle-zoom-released")
    driver.click("Pan (P)")
    start_pan, end_pan = point(0.4), point(0.6)
    draws.clear()
    with driver.hold_at(*start_pan) as move:
        move(end_pan)
        assert draws
        assert limits() != zoomed
        screenshot("10-pan-held")
    driver.click("Reset view (Home)")
    assert limits() == native
    screenshot("11-reset-after-middle-zoom-and-pan")
