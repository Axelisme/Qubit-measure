import numpy as np
import pytest
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from qtpy.QtCore import Qt
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.twotone.detect import TwoToneInputs
from zcu_tools.gui.app.fluxdep.ui.interactive.find_points import FindPointsWidget
from zcu_tools.gui.widgets.input_feedback import RejectionLineEdit

from tests.gui._observations import PlotAxesObservation
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._window import COLD_COMPILE_MS, picker_control
from tests.gui.app.fluxdep.ui.interactive._picker_window import full_draws

PICKER = "fluxdep.picker."
SPECTRUM = PICKER + "spectrum"
STATUS = PICKER + "status"
CTRL = Qt.KeyboardModifier.ControlModifier


@pytest.fixture
def picker_inputs() -> TwoToneInputs:
    traces, bins = np.arange(32.0), np.arange(241.0)
    rng = np.random.default_rng(42)
    signals = rng.normal(size=(32, 241)) + 1j * rng.normal(size=(32, 241))
    signals += (1.68 + 1.26j) * np.exp(-0.5 * ((bins - 120) / 2) ** 2)
    signals[:8] += (14 + 10j) * np.exp(-0.5 * ((bins - 60) / 2) ** 2)
    return TwoToneInputs(FluxPickInputs(signals, traces, 4 + bins / 1000))


def _ready(ui: ComponentDriver) -> None:
    qt_until(
        lambda: ui.observe(object_name=STATUS).text.startswith("Points:"),
        label="TwoTone preview delivered",
        watchdog_ms=COLD_COMPILE_MS,
    )


def _tab(ui: ComponentDriver, caption: str, *, key: Qt.Key | None = None) -> None:
    if key is None:
        ui.select_tab(caption)
    else:
        ui.press_key(key, object_name=SPECTRUM)
    assert ui.tabs("Display").current == caption
    _ready(ui)


def _marks(ui: ComponentDriver) -> int:
    return ui.plot_marker_count(object_name=SPECTRUM)


def _spectrum(ui: ComponentDriver) -> PlotAxesObservation:
    (axes,) = [axes for axes in ui.plots().axes if axes.ylabel == "Frequency (GHz)"]
    return axes


def _point(ui: ComponentDriver, x: float, y: float) -> tuple[int, int]:
    return ui.plot_point(x, y, object_name=SPECTRUM)


def test_detection_tabs_background_text_focus_and_help(shown_picker: ComponentDriver):
    ui = shown_picker
    _ready(ui)
    merged = _marks(ui)
    assert merged > 0
    assert ui.tabs("Display").current == "Display"
    _tab(ui, "Signal", key=Qt.Key.Key_1)
    assert _marks(ui) == 0
    ui.press_key(Qt.Key.Key_V, object_name=SPECTRUM)
    _ready(ui)
    assert ui.observe(object_name=PICKER + "signal_background_s").checked
    _tab(ui, "Source 1", key=Qt.Key.Key_2)
    source1 = _marks(ui)
    assert source1 > 0
    _tab(ui, "Source 2", key=Qt.Key.Key_3)
    source2 = _marks(ui)
    assert source2 > 0
    _tab(ui, "Display", key=Qt.Key.Key_4)
    assert ui.observe(object_name=PICKER + "display_background_s").checked
    assert merged < source1 + source2
    assert _marks(ui) == merged
    ui.click(object_name=PICKER + "display_background_mag")
    assert ui.observe(object_name=PICKER + "display_background_mag").checked
    assert any(ax.xlabel == "Mag (a.u.)" for ax in ui.plots().axes)
    gray = PICKER + "gray_upper"
    ui.enter_text(object_name=gray, value="2v14", commit=False)
    assert ui.text_input(object_name=gray).text == "2v14"
    assert ui.tabs("Display").current == "Display"
    assert ui.observe(object_name=PICKER + "display_background_mag").checked
    ui.press_key(Qt.Key.Key_F1, object_name=SPECTRUM)
    hints = ui.observe(object_name=PICKER + "key_hints")
    assert hints.visible
    assert all(
        text in hints.text
        for text in ("Ctrl+Z", "Ctrl+Shift+Z", "1–4", "Switch background")
    )
    ui.press_key(Qt.Key.Key_F1, object_name=SPECTRUM)
    assert not ui.observe(object_name=PICKER + "key_hints").visible
    _tab(ui, "Source 1")
    assert _marks(ui) == source1
    ui.drag_at(_point(ui, 0.5, 4.120), _point(ui, 30.5, 4.120))
    assert "Erased cells: 0" not in ui.observe(object_name=STATUS).text
    _tab(ui, "Source 2")
    assert 0 < _marks(ui) < source2
    ui.click("Undo (Ctrl+Z)")
    assert _marks(ui) == source2


def test_detector_edit_rejection_and_each_reset_button(
    shown_picker_widget: FindPointsWidget,
):
    ui = ComponentDriver(shown_picker_widget)
    _ready(ui)
    for tab, name, changed, reset in (
        ("Signal", "sg_window_mhz", "35", "Reset signal processing"),
        ("Source 1", "source1_max_fwhm_mhz", "31", "Reset source 1"),
        ("Source 2", "min_cell_amplitude", "100", "Reset source 2"),
        ("Display", "min_spacing_mhz", "25", "Reset merge"),
    ):
        _tab(ui, tab)
        field = PICKER + name
        default = ui.text_input(object_name=field).text
        source2_marks = _marks(ui) if tab == "Source 2" else None
        if source2_marks is not None:
            assert source2_marks > 0
        if tab == "Signal":
            _invalid_parameter(ui, shown_picker_widget)
        ui.enter_text(object_name=field, value=changed)
        _ready(ui)
        assert ui.text_input(object_name=field).text == changed != default
        if source2_marks is not None:
            assert _marks(ui) == 0
        assert ui.observe("Undo (Ctrl+Z)").enabled
        ui.click(reset)
        _ready(ui)
        assert ui.text_input(object_name=field).text == default
        if source2_marks is not None:
            assert _marks(ui) == source2_marks
        ui.click("Undo (Ctrl+Z)")
        _ready(ui)
        assert ui.text_input(object_name=field).text == changed
        if source2_marks is not None:
            assert _marks(ui) == 0


def _invalid_parameter(ui: ComponentDriver, widget: FindPointsWidget) -> None:
    field = PICKER + "sg_window_mhz"
    ui.enter_text(object_name=field, value="-1")
    reason = ui.observe(object_name=field).tooltip
    assert ui.text_input(object_name=field).text == "-1"
    assert reason and reason in ui.observe(object_name=STATUS).text
    control = picker_control(widget, "sg_window_mhz", RejectionLineEdit)
    assert "border: 1px solid" in control.styleSheet()
    assert not ui.observe("Undo (Ctrl+Z)").enabled


def test_histogram_gray_moves_live_and_threshold_commits_on_release(
    shown_picker: ComponentDriver,
):
    ui = shown_picker
    _tab(ui, "Source 1")
    (band,) = _spectrum(ui).image_limits
    assert band[0] is not None and band[1] is not None
    threshold = PICKER + "source1_threshold"
    assert float(ui.text_input(object_name=threshold).text) == pytest.approx(band[1])
    (hist,) = [a for a in ui.plots().axes if a.xlabel == "|z| (σ)"]

    def at(value: float, height: float) -> tuple[int, int]:
        y0, y1 = hist.ylim
        return ui.plot_point(
            value, y0 + height * (y1 - y0), object_name=PICKER + "source1_histogram"
        )

    initial = ui.observe(object_name=STATUS).text
    with ui.hold_at(*at(band[0], 0.2)) as move:
        move(at(1.5, 0.2))
        assert _spectrum(ui).image_limits[0] == pytest.approx((1.5, band[1]), abs=0.15)
        assert ui.observe(object_name=STATUS).text == initial
    (adjusted,) = _spectrum(ui).image_limits
    assert adjusted == pytest.approx((1.5, band[1]), abs=0.15)
    assert not ui.observe("Undo (Ctrl+Z)").enabled
    with ui.hold_at(*at(band[1], 0.8)) as move:
        move(at(5.5, 0.8))
        assert float(ui.text_input(object_name=threshold).text) == pytest.approx(
            band[1]
        )
        assert ui.observe(object_name=STATUS).text == initial
        assert not ui.observe("Undo (Ctrl+Z)").enabled
    _ready(ui)
    assert float(ui.text_input(object_name=threshold).text) == pytest.approx(
        5.5, abs=0.15
    )
    assert ui.observe("Undo (Ctrl+Z)").enabled
    assert _spectrum(ui).image_limits == (adjusted,)


def test_brush_updates_live_then_records_one_step_and_display_toggles(
    shown_picker_widget: FindPointsWidget,
):
    ui = ComponentDriver(shown_picker_widget)
    _ready(ui)
    canvas = picker_control(shown_picker_widget, "spectrum", FigureCanvasQTAgg)
    before = _marks(ui)
    start, middle, end = (_point(ui, x, 4.060) for x in (1, 3, 6))
    with full_draws(canvas) as draws:
        ui.plot_pointer_at(start, object_name=SPECTRUM)
        assert draws == [] and _marks(ui) == before
        with ui.hold_at(*start) as move:
            pressed = _marks(ui)
            move(middle)
            halfway = _marks(ui)
            move(end)
            erased = _marks(ui)
            assert before > pressed > halfway > erased
            assert not ui.observe("Undo (Ctrl+Z)").enabled
            assert draws == []
    assert _marks(ui) == erased
    assert ui.observe("Undo (Ctrl+Z)").enabled
    _check_display_only(ui, canvas, end, erased)
    ui.press_key(Qt.Key.Key_S, object_name=SPECTRUM)
    assert ui.observe("Select (S)").checked
    with ui.hold_at(*end) as move:
        move(start)
        assert _marks(ui) == before
    assert _marks(ui) == before
    _check_bulk_history(ui, before, erased)


def _check_display_only(
    ui: ComponentDriver, canvas: FigureCanvasQTAgg, point: tuple[int, int], erased: int
) -> None:
    ax = canvas.figure.axes[0]
    before = np.isfinite(np.asarray(ax.get_images()[0].get_array())).sum()
    ui.click("Origin")
    assert not ui.observe("Origin").checked
    assert np.isfinite(np.asarray(ax.get_images()[0].get_array())).sum() < before
    ui.click("Erased area")
    assert len(_spectrum(ui).image_limits) == 2
    ui.click("Erased area")
    assert len(_spectrum(ui).image_limits) == 1
    with ui.hold_at(*point, button=Qt.MouseButton.RightButton):
        assert _marks(ui) == 0
    assert _marks(ui) == erased
    for source in ("show_source1", "show_source2"):
        previous = _marks(ui)
        ui.click(object_name=PICKER + source)
        assert not ui.observe(object_name=PICKER + source).checked
        assert _marks(ui) < previous
    assert _marks(ui) == 0
    for source in ("show_source1", "show_source2"):
        ui.click(object_name=PICKER + source)
        assert ui.observe(object_name=PICKER + source).checked
    assert _marks(ui) == erased


def _check_bulk_history(ui: ComponentDriver, before: int, erased: int) -> None:
    for button, count in (
        ("Undo (Ctrl+Z)", erased),
        ("Undo (Ctrl+Z)", before),
        ("Erase all", 0),
        ("Restore all", before),
        ("Undo (Ctrl+Z)", 0),
        ("redo", before),
    ):
        if button == "redo":
            ui.click(object_name=PICKER + button)
        else:
            ui.click(button)
        assert _marks(ui) == count
    assert not ui.observe(object_name=PICKER + "redo").enabled


def test_signal_disables_brush_and_discards_unreleased_stroke(
    shown_picker: ComponentDriver,
):
    ui = shown_picker
    _ready(ui)
    start, end = _point(ui, 1, 4.060), _point(ui, 6, 4.060)
    before = _marks(ui)
    with ui.hold_at(*start) as move:
        move(end)
        assert _marks(ui) < before
        _tab(ui, "Signal", key=Qt.Key.Key_1)
        assert _marks(ui) == 0
        for tool in ("Erase (E)", "Select (S)"):
            assert not ui.observe(tool).enabled
        assert not ui.observe(object_name=PICKER + "brush_width").enabled
    ui.drag_at(start, end)
    assert not ui.observe("Undo (Ctrl+Z)").enabled
    _tab(ui, "Display", key=Qt.Key.Key_4)
    assert _marks(ui) == before
    assert "Erased cells: 0" in ui.observe(object_name=STATUS).text
    assert ui.observe(object_name=PICKER + "brush_width").enabled
