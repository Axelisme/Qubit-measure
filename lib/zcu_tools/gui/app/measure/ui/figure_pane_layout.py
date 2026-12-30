"""Tile small figure sets without changing FigureContainer stack membership."""

from typing import NamedTuple

from PyQt6.QtCore import pyqtSignal
from qtpy.QtCore import QEvent, QObject, QRect, QSize
from qtpy.QtGui import QResizeEvent, QShowEvent
from qtpy.QtWidgets import QStackedWidget, QWidget

from zcu_tools.gui.plotting.container import FigureContainer

from .figure_tile import FigureTileCanvas

MAX_TILED_FIGURES = 4


class _Page(NamedTuple):
    """The tile grid of the current page; start is its first stack index."""

    start: int
    columns: int
    rows: int


class FigurePaneLayout(QStackedWidget):
    """Tile named canvases in pages of four.

    Page zero is the placeholder. Canvases remain direct stack members so the
    existing FigureContainer retains attachment, cleanup and current-page rules.
    Call set_tiled after changing membership on the Qt owner thread. _arrange
    owns member geometry in both tiled and single-page modes. No Figures are
    owned here.
    presentationChanged fires after selection, membership removal or mode changes
    so the shared pager can refresh its count and button availability.
    """

    def __init__(self) -> None:
        super().__init__()
        layout = self.layout()
        if layout is None:
            raise RuntimeError("FigurePaneLayout requires the native stack layout")
        # Keep stack membership and selection without letting Qt resize members.
        layout.setEnabled(False)
        self._tiled = False
        self.currentChanged.connect(self._presentation_changed)
        self.widgetRemoved.connect(self._presentation_changed)

    presentationChanged = pyqtSignal()

    def figure_container(self, placeholder: QWidget) -> FigureContainer:
        """Return a container that uses fixed-geometry canvases on later attachments.

        Add ``placeholder`` as page zero before calling on the Qt owner thread.
        This call wraps the existing pane; it does not attach a Figure. Attaching
        one later leaves the selected canvas alone.
        """
        return FigureContainer(
            self, placeholder, canvas_type=FigureTileCanvas, select_attached=False
        )

    def set_tiled(self, *, tiled: bool) -> None:
        """Enable paged tiling, or show only the current page when tiled is False."""
        self._tiled = tiled
        for index in range(1, self.count()):
            widget = self.widget(index)
            if widget is not None:
                widget.installEventFilter(self)
        self._presentation_changed()

    def page_count(self) -> int:
        """Return the number of tiled pages, or zero when tiling is off."""
        return (
            (self.count() - 1 + MAX_TILED_FIGURES - 1) // MAX_TILED_FIGURES
            if self._tiled
            else 0
        )

    def current_page(self) -> int:
        """Return the zero-based page of the current canvas, or zero when empty."""
        return max(0, self.currentIndex() - 1) // MAX_TILED_FIGURES

    def set_page(self, index: int) -> None:
        """Select a zero-based page and its first canvas; reject invalid indices."""
        if not 0 <= index < self.page_count():
            raise IndexError(f"Figure page {index} out of range")
        self.setCurrentIndex(1 + index * MAX_TILED_FIGURES)

    def eventFilter(self, a0: QObject | None, a1: QEvent | None) -> bool:
        if a1 is not None and isinstance(a0, QWidget) and self.indexOf(a0) > 0:
            if a1.type() == QEvent.Type.LayoutRequest:
                # A disabled native layout will not propagate a changed tile hint.
                self.updateGeometry()
            elif self._tiled and a1.type() == QEvent.Type.MouseButtonPress:
                self.setCurrentWidget(a0)
        return super().eventFilter(a0, a1)

    def _presentation_changed(self) -> None:
        self._arrange()
        self.updateGeometry()
        self.presentationChanged.emit()

    def setCurrentWidget(self, w: QWidget | None) -> None:
        super().setCurrentWidget(w)
        self._arrange()

    def minimumSizeHint(self) -> QSize:
        """Give every visible row the height its tallest tile needs."""
        hint = super().minimumSizeHint()
        page = self._page()
        return hint if page is None else QSize(hint.width(), hint.height() * page.rows)

    def _page(self) -> _Page | None:
        """Return the current page's grid, or None when one widget fills the pane."""
        count = self.count() - 1
        if not (self._tiled and count > 0 and self.currentIndex() > 0):
            return None
        start = 1 + self.current_page() * MAX_TILED_FIGURES
        page_size = min(MAX_TILED_FIGURES, count - start + 1)
        columns = 2 if page_size > 1 else 1
        return _Page(start, columns, (page_size + columns - 1) // columns)

    def _arrange(self) -> None:
        page = self._page()
        for index in range(self.count()):
            widget = self.widget(index)
            if widget is None:
                continue
            if page is None:
                shown = index == self.currentIndex()
                widget.setVisible(shown)
                if shown:
                    widget.setGeometry(self.rect())
                continue
            row, column = divmod(index - page.start, page.columns)
            shown = 0 <= row < page.rows
            widget.setVisible(shown)
            if shown:
                x0 = column * self.width() // page.columns
                x1 = (column + 1) * self.width() // page.columns
                y0 = row * self.height() // page.rows
                y1 = (row + 1) * self.height() // page.rows
                widget.setGeometry(QRect(x0, y0, x1 - x0, y1 - y0))
                # Stack selection raises one child; restore visual reading order
                # for Qt accessibility traversal when all pages are peers.
                widget.raise_()

    def resizeEvent(self, a0: QResizeEvent | None) -> None:
        super().resizeEvent(a0)
        self._arrange()

    def showEvent(self, a0: QShowEvent | None) -> None:
        super().showEvent(a0)
        self._arrange()
