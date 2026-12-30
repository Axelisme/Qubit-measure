import pytest
from zcu_tools.gui.app.fluxdep.controller import Controller

from tests.gui.app.fluxdep._window import SPECTRUM_CHOICE
from tests.gui.app.fluxdep.ui.interactive._picker_window import picker_window


def test_threshold_drag_previews_then_publishes_and_replays_peaks(
    qapp, onetone_controller: Controller
):
    status = "fluxdep.picker.status"
    slider = "fluxdep.picker.threshold"
    with picker_window(onetone_controller) as ui:
        ui.click(object_name="fluxdep.stage.sample")
        initial = ui.observe(object_name=status).text
        caption = ui.observe(object_name=SPECTRUM_CHOICE).text
        assert initial == "Threshold: 1, points: 2"
        assert caption.endswith("sampled · 2 pts")
        assert not ui.observe("Undo").enabled
        bounds = ui.observe(object_name=slider).bounds
        assert bounds is not None
        x, y, width, height = bounds
        center = y + height // 2
        with ui.hold_at(x + 8 + round(0.01 * (width - 16)), center) as move:
            move((x + width // 2, center))
            preview = ui.observe(object_name=status).text
            threshold, _, count = preview.partition(", points: ")
            assert float(threshold.removeprefix("Threshold: ")) == pytest.approx(
                50, abs=2
            )
            assert count == "0"
            assert ui.observe(object_name=SPECTRUM_CHOICE).text == caption
            assert not ui.observe("Undo").enabled
        assert ui.observe(object_name=status).text == preview
        assert ui.observe(object_name=SPECTRUM_CHOICE).text.endswith("sampled · 0 pts")
        ui.click("Undo")
        assert ui.observe(object_name=status).text == initial
        assert ui.observe(object_name=SPECTRUM_CHOICE).text == caption
        assert not ui.observe("Undo").enabled
        ui.click("Redo")
        assert ui.observe(object_name=status).text == preview
        assert ui.observe(object_name=SPECTRUM_CHOICE).text.endswith("sampled · 0 pts")
        assert not ui.observe("Redo").enabled
