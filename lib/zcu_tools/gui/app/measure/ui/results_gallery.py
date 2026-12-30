"""Saved PNG previews: a gallery that decodes what is on screen, and one image."""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
from functools import lru_cache
from pathlib import Path

from PyQt6.QtCore import pyqtSignal
from qtpy.QtCore import QAbstractListModel, QModelIndex, QPoint, QSize, Qt
from qtpy.QtGui import QKeyEvent, QMouseEvent, QPixmap, QResizeEvent
from qtpy.QtWidgets import (
    QAbstractItemView,
    QAbstractScrollArea,
    QLabel,
    QListView,
    QMenu,
    QSizePolicy,
    QStyleOptionViewItem,
    QWidget,
)

from zcu_tools.gui.app.measure.services.results_index import ResultRun, ResultsIndex
from zcu_tools.gui.local_time import local_time


class ResultImageAction(Enum):
    """Saved-image commands; each value is its menu caption.

    COPY_PATH copies the exact member path; ADD_TO_COMPARISON pins its run and
    reveals that PNG row; COPY_IMAGE copies decoded PNG pixels to the clipboard.
    """

    COPY_PATH = "Copy path"
    ADD_TO_COMPARISON = "Add to comparison"
    COPY_IMAGE = "Copy image"


def read_raster(index: ResultsIndex, key: str, name: str) -> QPixmap:
    """Decode an indexed PNG at full size.

    Failures of ResultsIndex.read_figure propagate; bytes that are not a PNG
    raise ValueError.
    """
    raster = QPixmap()
    if not raster.loadFromData(index.read_figure(key, name)):
        raise ValueError("Cannot decode saved PNG")
    return raster


class ResultImage(QLabel):
    """One nonempty raster, scaled to the widget; activated emits on left click."""

    activated = pyqtSignal()

    def __init__(self, raster: QPixmap, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image = raster
        self.setMinimumWidth(180)
        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def original_pixmap(self) -> QPixmap:
        """Return an implicitly shared copy of the unscaled decoded raster."""
        return QPixmap(self._image)

    def mousePressEvent(self, ev: QMouseEvent | None) -> None:
        if ev is not None and ev.button() == Qt.MouseButton.LeftButton:
            self.activated.emit()
        super().mousePressEvent(ev)

    def heightForWidth(self, a0: int) -> int:
        """Return the saved raster's aspect-preserving height at width pixels."""
        return round(a0 * self._image.height() / self._image.width())

    def sizeHint(self) -> QSize:
        """Prefer a small initial preview; layouts grow it with the available width."""
        return QSize(180, self.heightForWidth(180))

    def resizeEvent(self, a0: QResizeEvent | None) -> None:
        super().resizeEvent(a0)
        self.setPixmap(_fitted(self._image, self.size()))


def _fitted(raster: QPixmap, size: QSize) -> QPixmap:
    return raster.scaled(
        size,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


class _Figures(QAbstractListModel):
    """One row per (run, PNG path). Previews are read only when a view asks."""

    def __init__(self, index: ResultsIndex, parent: QWidget) -> None:
        super().__init__(parent)
        self.index_of_runs = index
        self.members: tuple[tuple[ResultRun, Path], ...] = ()
        self.named_by_file = False
        self.card = QSize()
        self.preview = QSize()
        # Two screens of the smallest cards. A changed file has a new signature.
        self._previews = lru_cache(maxsize=24)(self._read_preview)

    def show(
        self, members: tuple[tuple[ResultRun, Path], ...], *, named_by_file: bool
    ) -> None:
        self.beginResetModel()
        self.members, self.named_by_file = members, named_by_file
        self.endResetModel()

    def rowCount(self, parent: QModelIndex | None = None) -> int:
        return 0 if parent is not None and parent.isValid() else len(self.members)

    def data(self, index: QModelIndex, role: int = 0) -> object:
        run, path = self.members[index.row()]
        experiment = run.experiment or "Unknown experiment"
        place = f"{run.entry} / {run.point or 'Global / unknown'}"
        time = local_time(run.at, "Unknown time")
        if role == Qt.ItemDataRole.SizeHintRole:
            return self.card
        if role == Qt.ItemDataRole.ToolTipRole:
            return "\n".join((place, experiment, run.run_path.name, time, str(path)))
        if role not in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.DecorationRole):
            return None
        preview = self.preview_or_error(index.row())
        failed = isinstance(preview, str)
        if role == Qt.ItemDataRole.DecorationRole:
            return None if failed else preview
        if failed or self.named_by_file:
            return f"{path.name}\n{preview}" if failed else path.name
        return f"{experiment} · {run.run_path.name[-6:]}\n{place} · {time}"

    def preview_or_error(self, row: int) -> QPixmap | str:
        """Return the row's scaled PNG, or why it cannot be shown now."""
        run, path = self.members[row]
        try:
            # ADR-0092: recheck the bound source and indexed member on every use.
            stat = self.index_of_runs.stat_figure(run.key, path.name)
            signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            size = (self.preview.width(), self.preview.height())
            return self._previews(
                run.key, path.name, (*signature, stat.st_ctime_ns), size
            )
        except (OSError, ValueError, KeyError) as error:
            return str(error)

    def _read_preview(
        self, key: str, name: str, _signature: tuple[int, ...], size: tuple[int, int]
    ) -> QPixmap:
        return _fitted(read_raster(self.index_of_runs, key, name), QSize(*size))


class ResultsGallery(QListView):
    """Tile saved previews in two equal columns, or one when there is one PNG.

    Only cards on screen are read, and few decoded previews are kept, so cost
    does not grow with the number of runs. A PNG replaced on disk is read again
    at the next paint. An unreadable one shows its name and error, and neither
    clicks nor its context menu act on it.
    """

    def __init__(self, index: ResultsIndex, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._figures = _Figures(index, self)
        self.setModel(self._figures)
        self.setObjectName("results.gallery")
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setMovement(QListView.Movement.Static)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setUniformItemSizes(True)
        # A caption line starts with the experiment and ends with the run id.
        self.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._context_menu)
        self.clicked.connect(self._click)
        font = self.font()
        font.setBold(True)
        self.setFont(font)
        self._empty = QLabel("No figures in this selection", self)
        self._empty.move(12, 12)

    def replace_index(self, index: ResultsIndex) -> None:
        """Use a newer snapshot of the same scan for later reads."""
        self._figures.index_of_runs = index

    def present(
        self,
        runs: tuple[ResultRun, ...],
        activate: Callable[[ResultRun, str], None],
        action: Callable[[ResultRun, str, ResultImageAction], None],
        *,
        all_figures: bool = False,
    ) -> None:
        """Show each run's first PNG, or every PNG when all_figures.

        runs must come from this gallery's ResultsIndex; runs without PNGs have
        no card. A left click calls activate(run, name) and a context-menu choice
        calls action(run, name, command), where name is the exact indexed PNG
        basename. Both run on the Qt owner thread and may present again; their
        exceptions are not caught. Showing the same PNGs keeps the scroll position.
        """
        self._activate, self._action = activate, action
        members = tuple(
            (run, path)
            for run in runs
            for path in (run.figure_paths if all_figures else run.figure_paths[:1])
        )
        if (members, all_figures) != (
            self._figures.members,
            self._figures.named_by_file,
        ):
            self._figures.show(members, named_by_file=all_figures)
            self._fit_cards()
        self._empty.setVisible(not members)

    def keyPressEvent(self, e: QKeyEvent | None) -> None:
        """Scroll as a page: no card has a cursor, and typing would read every PNG."""
        QAbstractScrollArea.keyPressEvent(self, e)

    def initViewItemOption(self, option: QStyleOptionViewItem | None) -> None:
        super().initViewItemOption(option)
        assert option is not None
        option.decorationPosition = QStyleOptionViewItem.Position.Bottom

    def resizeEvent(self, e: QResizeEvent | None) -> None:
        self._fit_cards()
        super().resizeEvent(e)

    def _fit_cards(self) -> None:
        bar = self.verticalScrollBar()
        assert bar is not None
        # Keep the bar's room free even when hidden, so showing it moves no card.
        # Qt reserves a few pixels more, and a wider card would leave one column.
        width = self.maximumViewportSize().width() - bar.sizeHint().width() - 8
        width //= 2 if len(self._figures.members) > 1 else 1
        # Saved figures are 4:3; others fit inside. The caption has two lines.
        preview = QSize(max(width - 24, 1), max((width - 24) * 3 // 4, 1))
        height = preview.height() + 2 * self.fontMetrics().lineSpacing() + 24
        self._figures.preview = preview
        self._figures.card = QSize(width, height)
        self.setGridSize(self._figures.card)

    def _viewport(self) -> QWidget:
        viewport = self.viewport()
        assert viewport is not None
        return viewport

    def _usable(self, row: int) -> bool:
        if not isinstance(self._figures.preview_or_error(row), str):
            return True
        self._viewport().update()  # The painted card may still show the lost PNG.
        return False

    def _click(self, index: QModelIndex) -> None:
        if self._usable(index.row()):
            run, path = self._figures.members[index.row()]
            self._activate(run, path.name)

    def _context_menu(self, point: QPoint) -> None:
        row = self.indexAt(point).row()
        if row < 0 or not self._usable(row):
            return
        run, path = self._figures.members[row]
        menu = QMenu(self)
        for command in ResultImageAction:
            menu.addAction(command.value)
        selected = menu.exec(self._viewport().mapToGlobal(point))
        if selected is not None:
            self._action(run, path.name, ResultImageAction(selected.text()))
        menu.deleteLater()
