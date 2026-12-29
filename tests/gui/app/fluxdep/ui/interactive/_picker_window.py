from collections.abc import Generator
from contextlib import contextmanager

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from qtpy.QtCore import QPoint
from qtpy.QtWidgets import QApplication, QWidget
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow

from tests.gui._observations import PlotAxesObservation
from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._window import COLD_COMPILE_MS, close_discarding_changes


@contextmanager
def picker_window(controller: Controller) -> Generator[ComponentDriver]:
    """Mount an analysis window; use the driver for interaction and observations."""
    with analysis_window(controller) as window:
        yield ComponentDriver(window)


@contextmanager
def analysis_window(controller: Controller) -> Generator[MainWindow]:
    """Own the shown analysis window and its lifecycle."""
    window = MainWindow(controller, close_timeout_ms=COLD_COMPILE_MS)
    window.resize(1120, 800)
    window.show()
    try:
        yield window
    finally:
        close_discarding_changes(window)
        window.deleteLater()
        QApplication.processEvents()


@contextmanager
def picker_view(widget: QWidget) -> Generator[ComponentDriver]:
    """Present one editor supplied and disposed by the caller."""
    widget.resize(1120, 800)
    widget.show()
    try:
        yield ComponentDriver(widget)
    finally:
        widget.close()


@contextmanager
def full_draws(canvas: FigureCanvasQTAgg) -> Generator[list[bool]]:
    """Record public full-frame events, not updates to blitted overlays."""
    QApplication.processEvents()
    draws: list[bool] = []
    cid = canvas.mpl_connect("draw_event", lambda _: draws.append(True))
    try:
        yield draws
    finally:
        canvas.mpl_disconnect(cid)


def spectrum_axes(ui: ComponentDriver) -> PlotAxesObservation:
    """The one visible spectrum plot, whatever histograms are shown beside it."""
    (axes,) = [a for a in ui.plots().axes if a.ylabel == "Frequency (GHz)"]
    return axes


def spectrum_point(canvas: FigureCanvasQTAgg, x: float, y: float) -> tuple[int, int]:
    """Locate a data point in the spectrum axes of a multi-axes editor."""
    # ComponentDriver.plot_point requires a canvas with only one visible axes.
    px, py = canvas.figure.axes[0].transData.transform((x, y))
    scale = canvas.device_pixel_ratio
    point = canvas.mapToGlobal(
        QPoint(round(px / scale), round((canvas.figure.bbox.height - py) / scale))
    )
    return point.x(), point.y()
