"""Read-only PNG previews of every stage's named figures, for the Data page.

The gallery keeps pixmaps and names only. ExperimentFigureArea owns the Figures
and canvases and refreshes this widget when Data opens or a visible stage changes.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from qtpy.QtCore import QEvent, QObject, QSize, Qt
from qtpy.QtGui import QHideEvent, QPixmap, QResizeEvent, QShowEvent
from qtpy.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from zcu_tools.gui.app.measure.adapter import AnalysisMode
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.widgets import secondary_colour, set_foreground
from zcu_tools.gui.widgets.selectable_text import make_label_selectable

from ..figure_export import render_figure_preview_png
from .data_figure_reading import DataFigureReading
from .figure_caption import FigureCaption
from .figure_pager import FigurePager
from .figure_pane_layout import FigurePaneLayout
from .figure_tile import FigureTileRaster

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from zcu_tools.gui.app.measure.adapter import AdapterCapabilities
    from zcu_tools.plotting.figures import FigureCollection

logger = logging.getLogger(__name__)

MIN_CARD_WIDTH = 220
LAYOUT_SPACING = 10
OUTER_MARGIN = 6
WIDE_THRESHOLD = 2 * MIN_CARD_WIDTH + LAYOUT_SPACING

_MESSAGE_STYLE = "padding:12px 8px; border-radius:6px; font-size:11px;"

type FigureStage = Literal["run", "analysis", "post_analysis"]


@dataclass(frozen=True)
class _ReadingRequest:
    stage: FigureStage
    button: QPushButton


def _title(widget: QLabel, key: str) -> QLabel:
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setObjectName(f"previewTitle_{key}")
    widget.setToolTip(widget.text())
    return widget


def _message_page(kind: str, key: str, text: str, colours: str) -> QWidget:
    """Return a page holding one centred, wrapping message."""
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(8, 12, 8, 12)
    layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label = QLabel(text)
    label.setObjectName(f"preview{kind}_{key}")
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setWordWrap(True)
    label.setStyleSheet(colours + _MESSAGE_STYLE)
    layout.addWidget(label)
    if kind == "Error":
        make_label_selectable(label)
    return page


class _FigureCard(QWidget):
    """One named figure: its name, View figure, and its picture or failure."""

    def __init__(self, key: str, name: str, view_name: str) -> None:
        super().__init__()
        self.name = name
        self._key = key
        self.setObjectName(f"previewCard_{key}")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addWidget(_title(FigureCaption(name), key))
        # On a narrow two-column card, a button beside the title clips its name.
        self.view = QPushButton("View figure")
        self.view.setObjectName(f"dataFigureView/{view_name}/{name}")
        self.view.setAccessibleName(f"View figure: {view_name} {name}")
        layout.addWidget(self.view, alignment=Qt.AlignmentFlag.AlignLeft)
        self._body = layout

    def show_image(self, pixmap: QPixmap) -> None:
        image = FigureTileRaster()
        # Shorter groups can have taller tiles; keep the spare height below the image.
        image.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        image.setObjectName(f"previewImage_{self._key}")
        image.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        image.setMinimumHeight(72)
        image.present(pixmap)
        self._body.addWidget(image, stretch=1)

    def show_unavailable(self, reason: str) -> None:
        self._body.addWidget(
            _message_page(
                "Error",
                self._key,
                f"{self.name} — — Preview unavailable\n{reason}",
                "color:#842029; border:1px solid #f5c2c7; background:#f8d7da; ",
            ),
            stretch=1,
        )


class _StageCard(QWidget):
    """One stage: its title over a paged group of figure cards or an empty note."""

    def __init__(self, stage: FigureStage, key: str, title: str) -> None:
        super().__init__()
        self.title = title
        self._stage: FigureStage = stage
        self._key = key
        self.setObjectName(f"previewCard_{key}")
        self.setStyleSheet(
            f"QWidget#previewCard_{key} "
            "{ border:1px solid #dee2e6; border-radius:6px; background:white; }"
        )
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(MIN_CARD_WIDTH)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addWidget(_title(QLabel(title), key))

        self._pages = QStackedWidget()
        # The title already names the source, so the placeholder does not.
        self._empty = _message_page(
            "Empty",
            key,
            "No figure yet",
            "color:#6c757d; border:1px dashed #adb5bd; background:#f8f9fa; ",
        )
        self._pages.addWidget(self._empty)
        self._group = QWidget()
        group = QVBoxLayout(self._group)
        group.setContentsMargins(0, 0, 0, 0)
        self._figures = FigurePaneLayout()
        self._figures.addWidget(QLabel("No figure yet"))
        group.addWidget(FigurePager(self._figures, f"data.{key}"))
        group.addWidget(self._figures, stretch=1)
        self._pages.addWidget(self._group)
        layout.addWidget(self._pages, stretch=1)
        self._scope = LifetimeScope(self)
        self._group_height = 0

    def minimumSizeHint(self) -> QSize:
        """Keep room for readable previews, or more when captions wrap."""
        return super().minimumSizeHint().expandedTo(QSize(0, self._group_height))

    def retire(self) -> None:
        """Disconnect the figure buttons before Qt deletes the card."""
        self._scope.close()

    def show_figures(
        self,
        figures: FigureCollection | None,
        render: Callable[[Figure], bytes],
        read: Callable[[FigureStage, str, QPushButton], None],
    ) -> None:
        """Replace the group, keeping the selected name when it is still present."""
        self._scope.close()
        self._scope = LifetimeScope(self)
        current = self._figures.currentWidget()
        selected = current.name if isinstance(current, _FigureCard) else ""
        while self._figures.count() > 1:
            card = self._figures.widget(1)
            assert card is not None
            self._figures.removeWidget(card)
            card.deleteLater()
        if not figures:
            self._group_height = 0
            self._pages.setCurrentWidget(self._empty)
            return
        for name, figure in figures.items():
            self._add_card(name, figure, render, read)
        names = list(figures)
        self._figures.setCurrentIndex(
            names.index(selected) + 1 if selected in names else 1
        )
        self._figures.set_tiled(tiled=True)
        self._group_height = 360 if len(names) > 2 else 260
        self._pages.setCurrentWidget(self._group)

    def _add_card(
        self,
        name: str,
        figure: Figure,
        render: Callable[[Figure], bytes],
        read: Callable[[FigureStage, str, QPushButton], None],
    ) -> None:
        card = _FigureCard(f"{self._key}_member", name, self._stage)
        try:
            pixmap = QPixmap()
            if not pixmap.loadFromData(render(figure), "PNG"):
                raise ValueError("Figure preview renderer returned invalid PNG")
        # tolerated: Open draw callbacks can fail; keep the failure on its own card.
        except Exception as exc:  # noqa: BLE001
            logger.warning("preview render failed: %s", exc, exc_info=True)
            card.show_unavailable(type(exc).__name__)
        else:
            card.show_image(pixmap)
        self._figures.addWidget(card)

        def open_reading() -> None:
            self._figures.setCurrentWidget(card)
            read(self._stage, name, card.view)

        self._scope.connect(card.view.clicked, open_reading)


class DataFigurePreviewGallery(QWidget):
    """Scrollable stage cards that open one figure at reading size in place.

    A viewport that fits two cards shows them side by side; with three, Run takes
    the left column. Narrower viewports use one column. A figure that cannot be
    drawn shows its failure on its own card. Call on the Qt owner thread.
    """

    def __init__(
        self,
        capabilities: AdapterCapabilities,
        *,
        renderer: Callable[[Figure], bytes] | None = None,
        read_png: Callable[[FigureStage, str], bytes],
    ) -> None:
        """Build one card per supported stage without drawing anything.

        renderer turns a Figure into the preview PNG; None uses the fixed-size
        production renderer. read_png returns the reading-size PNG of a stage's
        named figure on the calling Qt thread, or raises.
        """
        super().__init__()
        self._renderer = render_figure_preview_png if renderer is None else renderer
        self._read_png = read_png
        self._scope = LifetimeScope(self)
        self._reading_request: _ReadingRequest | None = None
        self.setObjectName("dataFigurePreviewGallery")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._cards: dict[FigureStage, _StageCard] = {
            "run": _StageCard("run", "run", "Run")
        }
        if capabilities.analysis is not AnalysisMode.NONE:
            self._cards["analysis"] = _StageCard("analysis", "analysis", "Analysis")
        if capabilities.post_analysis:
            self._cards["post_analysis"] = _StageCard(
                "post_analysis", "post", "Post-Analysis"
            )

        self._pages = QStackedWidget()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._pages)
        self._overview = self._build_overview()
        self._pages.addWidget(self._overview)
        self._reading = DataFigureReading(self._scope, self._return_to_preview)
        self._pages.addWidget(self._reading)
        self._scope.add_cleanup(self.dismiss_reading)
        for card in self._cards.values():
            self._scope.add_cleanup(card.retire)
        self.refresh_layout()

    def _build_overview(self) -> QWidget:
        overview = QWidget()
        outer = QVBoxLayout(overview)
        outer.setContentsMargins(OUTER_MARGIN, OUTER_MARGIN, OUTER_MARGIN, OUTER_MARGIN)
        outer.setSpacing(6)
        header = QLabel(
            f"<b>Figure previews</b> <span style='color:{secondary_colour(self).name()}; font-weight:normal;'>(read-only)</span>"
        )
        header.setTextFormat(Qt.TextFormat.RichText)
        header.setObjectName("previewGalleryHeader")
        outer.addWidget(header)
        hint = QLabel(
            "Choose View figure to read the selected figure here without saving."
        )
        hint.setWordWrap(True)
        font = hint.font()
        font.setPixelSize(11)
        hint.setFont(font)
        set_foreground(hint, secondary_colour(self))
        hint.setObjectName("previewGalleryHint")
        outer.addWidget(hint)

        self._scroll = QScrollArea()
        self._scroll.setObjectName("previewGalleryScroll")
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        inner = QWidget()
        inner.setObjectName("previewGalleryInner")
        self._grid = QGridLayout(inner)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(LAYOUT_SPACING)
        self._grid.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._scroll.setWidget(inner)
        viewport = self._scroll.viewport()
        assert viewport is not None
        self._viewport = viewport
        # The viewport can resize after the gallery itself has been laid out.
        self._scope.install_event_filter(viewport, self._on_viewport_event)
        outer.addWidget(self._scroll, stretch=1)
        return overview

    def show_figures(self, figures: Mapping[str, FigureCollection]) -> None:
        """Draw each supported stage's figures once; a stage without any is empty."""
        self.dismiss_reading()
        for stage, card in self._cards.items():
            card.show_figures(figures.get(stage), self._renderer, self._open_reading)
        self.refresh_layout()

    def _open_reading(
        self, stage: FigureStage, member: str, button: QPushButton
    ) -> None:
        caption = f"{self._cards[stage].title} — {member}"
        request = _ReadingRequest(stage, button)
        self._reading_request = request
        try:
            png = self._read_png(stage, member)
            pixmap = QPixmap()
            if not pixmap.loadFromData(png, "PNG"):
                raise ValueError("Figure reading renderer returned invalid PNG")
        # tolerated: Open draw callbacks and PNG decoding can fail independently of Save.
        except Exception:
            pixmap = None
            logger.exception("Could not render Data figure %s", caption)

        # ADR-0067: a synchronous draw can reenter the owner, close this
        # scope, dismiss reading, or start a new request from the same button.
        if self._scope.closed or self._reading_request is not request:
            return
        self._reading.show_figure(caption, pixmap)
        self._pages.setCurrentWidget(self._reading)
        self._reading.focus_back()

    def _return_to_preview(self) -> None:
        request = self._reading_request
        self.dismiss_reading()
        if request is not None:
            request.button.setFocus()

    def dismiss_reading(self) -> None:
        """Clear the reading raster and return to the overview without moving focus."""
        if self._reading_request is not None:
            self._reading_request = None
            self._reading.clear()
            self._pages.setCurrentWidget(self._overview)

    def clear_run_preview(self) -> None:
        """Clear the Run card and only a reading request borrowed from Run."""
        if self._reading_request is not None and self._reading_request.stage == "run":
            self.dismiss_reading()
        self._cards["run"].show_figures(None, self._renderer, self._open_reading)

    def retire_reading(self) -> None:
        """Disconnect reading controls and drop their raster before tab teardown."""
        self._scope.close()

    def refresh_layout(self) -> None:
        """Place the cards for the current viewport width.

        Call after showing the containing page too: a hidden page may not have
        received its final width.
        """
        cards = list(self._cards.values())
        for card in cards:
            self._grid.removeWidget(card)
        wide = self._viewport.width() >= WIDE_THRESHOLD and len(cards) > 1
        mosaic = wide and len(cards) == 3
        for index, card in enumerate(cards):
            if mosaic:
                row, column, rows = [(0, 0, 2), (0, 1, 1), (1, 1, 1)][index]
                self._grid.addWidget(card, row, column, rows, 1)
            else:
                self._grid.addWidget(card, *((0, index) if wide else (index, 0)))
        # Run is the larger column of the three-card mosaic.
        self._grid.setColumnStretch(0, 2 if mosaic else 1)
        self._grid.setColumnStretch(1, 1 if wide else 0)
        self._grid.setRowStretch(0, 1 if wide else 0)
        self._grid.setRowStretch(1, 1 if mosaic else 0)

    def resizeEvent(self, a0: QResizeEvent | None) -> None:
        super().resizeEvent(a0)
        self.refresh_layout()

    def hideEvent(self, a0: QHideEvent | None) -> None:
        self.dismiss_reading()
        super().hideEvent(a0)

    def showEvent(self, a0: QShowEvent | None) -> None:
        super().showEvent(a0)
        self.refresh_layout()

    def _on_viewport_event(self, _watched: QObject | None, a1: QEvent | None) -> bool:
        if a1 is not None and a1.type() == QEvent.Type.Resize:
            self.refresh_layout()
        return False
