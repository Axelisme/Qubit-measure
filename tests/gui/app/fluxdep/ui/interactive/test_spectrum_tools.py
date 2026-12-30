from collections.abc import Callable, Iterator

import pytest
from matplotlib.backend_bases import MouseButton, MouseEvent
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from qtpy.QtCore import QEvent, Qt
from qtpy.QtGui import QKeyEvent
from qtpy.QtWidgets import QApplication, QLabel, QLineEdit, QWidget
from zcu_tools.gui.app.fluxdep.ui.interactive._plot_layers import PlotLayers
from zcu_tools.gui.app.fluxdep.ui.interactive._spectrum_keys import SpectrumKeys
from zcu_tools.gui.app.fluxdep.ui.interactive._spectrum_toolbar import (
    SpectrumToolActions,
    SpectrumToolbar,
)
from zcu_tools.gui.app.fluxdep.ui.interactive._spectrum_view import SpectrumView
from zcu_tools.gui.lifetime import LifetimeScope

from tests.gui.app.fluxdep._window import picker_control


@pytest.fixture
def canvas(qapp) -> Iterator[FigureCanvasQTAgg]:
    canvas = FigureCanvasQTAgg(Figure())
    canvas.figure.add_axes((0.25, 0.25, 0.5, 0.5), xlim=(0, 12), ylim=(4, 10))
    yield canvas
    canvas.close()
    canvas.deleteLater()
    qapp.processEvents()


def _mouse(
    canvas: FigureCanvasQTAgg,
    name: str,
    x: float,
    y: float,
    *,
    button: MouseButton = MouseButton.LEFT,
    step: int = 0,
) -> MouseEvent:
    px, py = canvas.figure.axes[0].transData.transform((x, y))
    return MouseEvent(name, canvas, px, py, button=button, step=step)


def test_zoom_anchors_pointer_and_clamps_zoom_out(canvas: FigureCanvasQTAgg):
    (axes,) = canvas.figure.axes
    view = SpectrumView(canvas.figure)
    event = _mouse(canvas, "scroll_event", 3, 6, step=1)
    view.zoom_at_pointer(event)
    assert axes.get_xlim() == pytest.approx((0.5, 10.5))
    assert axes.get_ylim() == pytest.approx((4 + 1 / 3, 9 + 1 / 3), abs=0.01)
    assert view.data_at_pixel(view.pointer_pixel(event)) == pytest.approx(
        (3, 6), abs=0.02
    )
    view.zoom_at_pointer(_mouse(canvas, "scroll_event", 3, 6, step=-10))
    assert view.at_full_view()
    assert axes.get_xlim() == (0, 12)
    assert axes.get_ylim() == (4, 10)


@pytest.mark.parametrize(
    ("end", "xlim", "ylim"),
    [((2000, -1000), (0, 10), (5, 10)), ((-2000, 1000), (2, 12), (4, 9))],
)
def test_pan_clamps_to_whole_spectrum_edges(
    canvas: FigureCanvasQTAgg,
    end: tuple[int, int],
    xlim: tuple[int, int],
    ylim: tuple[int, int],
):
    (axes,) = canvas.figure.axes
    view = SpectrumView(canvas.figure)
    view.zoom_at_pointer(_mouse(canvas, "scroll_event", 6, 7, step=1))
    assert view.start_drag(
        _mouse(canvas, "button_press_event", 6, 7, button=MouseButton.MIDDLE), None
    )
    assert view.finish_drag(
        MouseEvent("button_release_event", canvas, *end, button=MouseButton.MIDDLE)
    )
    assert axes.get_xlim() == pytest.approx(xlim)
    assert axes.get_ylim() == pytest.approx(ylim)


def test_zoom_rectangle_refreshes_overlay_without_redrawing_background(
    canvas: FigureCanvasQTAgg, qapp
):
    view = SpectrumView(canvas.figure)
    scope = LifetimeScope()
    layers = PlotLayers(scope, canvas, [view.zoom_box])
    draws: list[bool] = []
    cid = canvas.mpl_connect("draw_event", lambda _: draws.append(True))
    try:
        canvas.draw()
        assert draws == [True]
        assert view.start_drag(_mouse(canvas, "button_press_event", 3, 6), "zoom")
        for x, y in ((6, 7), (9, 8)):
            assert view.move_drag(_mouse(canvas, "motion_notify_event", x, y))
            layers.refresh()
            qapp.processEvents()
            assert view.zoom_box.get_visible()
            assert view.zoom_box.get_bbox().bounds == pytest.approx(
                (3, 6, x - 3, y - 6), abs=0.04
            )
            assert draws == [True]
        assert view.finish_drag(_mouse(canvas, "button_release_event", 9, 8))
        assert not view.zoom_box.get_visible()
        assert not view.at_full_view()
        qapp.processEvents()
        assert draws == [True, True]
    finally:
        canvas.mpl_disconnect(cid)
        scope.close()


def test_spectrum_bracket_keys_route_from_canvas_not_text_and_clamp_brush_width(qapp):
    editor = QWidget()
    canvas = QWidget(editor)
    field = QLineEdit(editor)
    scope = LifetimeScope(editor)
    keys = SpectrumKeys(scope, editor, canvas)
    widths: list[int] = []

    def noop() -> None:
        pass

    def execute(run: Callable[[], object]) -> None:
        run()

    toolbar = SpectrumToolbar(
        scope,
        keys,
        SpectrumToolActions(
            execute,
            lambda _: None,
            lambda _: None,
            noop,
            noop,
            noop,
            noop,
            noop,
            widths.append,
        ),
    )
    try:
        toolbar.project("erase", 14, navigating=False, can_undo=False, can_redo=False)
        radius = picker_control(toolbar, "brush_radius", QLabel)
        toolbar.step_width(1000)
        assert radius.text() == "80 px"
        toolbar.step_width(-1000)
        assert radius.text() == "2 px"
        right = Qt.Key.Key_BracketRight
        for widget in (field, canvas):
            QApplication.sendEvent(
                widget,
                QKeyEvent(
                    QEvent.Type.KeyPress, right, Qt.KeyboardModifier.NoModifier, "]"
                ),
            )
        assert field.text() == "]"
        assert radius.text() == "4 px"
        assert widths == [80, 2, 4]
        toolbar.set_brush_enabled(enabled=False)
        toolbar.step_width(1)
        assert widths == [80, 2, 4]
    finally:
        scope.close()
        toolbar.deleteLater()
        editor.deleteLater()
        qapp.processEvents()
