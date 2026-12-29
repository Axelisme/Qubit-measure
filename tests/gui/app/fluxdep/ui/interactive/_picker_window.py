from collections.abc import Generator
from contextlib import contextmanager

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from qtpy.QtCore import QPoint
from qtpy.QtWidgets import QApplication, QWidget
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow

from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._window import close_discarding_changes


@contextmanager
def picker_window(controller: Controller) -> Generator[ComponentDriver]:
    """Mount an analysis window; use the driver for interaction and observations."""
    window = MainWindow(controller)
    window.resize(1120, 800)
    window.show()
    try:
        yield ComponentDriver(window)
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


def spectrum_point(canvas: FigureCanvasQTAgg, x: float, y: float) -> tuple[int, int]:
    """Locate a data point in the spectrum axes of a multi-axes editor."""
    # ComponentDriver.plot_point requires a canvas with only one visible axes.
    px, py = canvas.figure.axes[0].transData.transform((x, y))
    scale = canvas.device_pixel_ratio
    point = canvas.mapToGlobal(
        QPoint(round(px / scale), round((canvas.figure.bbox.height - py) / scale))
    )
    return point.x(), point.y()
