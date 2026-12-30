"""Qt-owned experiment canvases, paged tiles and Data previews."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

from qtpy.QtWidgets import QStackedWidget, QVBoxLayout, QWidget

from zcu_tools.gui.app.measure.adapter import AdapterCapabilities, AnalysisMode
from zcu_tools.gui.plotting import FigureContainer, attach_existing_figure_to_container

from ..figure_export import render_figure_reading_png
from .data_figure_preview_gallery import DataFigurePreviewGallery, FigureStage
from .named_figure_pane import NamedFigurePane
from .schematic_view import SchematicView

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.figure import Figure

    from zcu_tools.plotting.figures import FigureCollection


class ExperimentFigureArea(QWidget):
    """Own the right-side widgets and their presentation state on the Qt owner thread.

    The containing experiment tab retains commands, subscriptions, progress and
    State projections. This widget owns one figure pane per supported stage, the
    borrowed collection each one shows, and the raster gallery, not results or
    saving. Clearing presentation retires Qt canvases but keeps caller-retained
    Figures saveable. All public calls are synchronous and require the Qt owner.

    Every pane argument is run, analysis or post_analysis. An unknown name raises
    ValueError and a stage this experiment does not support raises RuntimeError.
    """

    def __init__(
        self,
        tab_id: str,
        capabilities: AdapterCapabilities,
        *,
        preview_renderer: Callable[[Figure], bytes] | None = None,
        schematic: Path | None,
    ) -> None:
        """Build panes for the tab's fixed capabilities without reading figures.

        tab_id identifies invariant errors. preview_renderer follows the gallery's
        Figure-to-PNG contract; None uses its production renderer, and rendering
        failures stay local to the affected card. schematic is the adapter's
        declared Guide image or None; SchematicView reads it once here and never
        raises for it. The splitter takes Qt ownership of this widget.
        """
        super().__init__()
        self.tab_id = tab_id
        self._panes: dict[str, NamedFigurePane] = {
            "run": NamedFigurePane("run", "(no plot yet)")
        }
        if capabilities.analysis is not AnalysisMode.NONE:
            self._panes["analysis"] = NamedFigurePane("analysis", "(no plot yet)")
        if capabilities.post_analysis:
            self._panes["post_analysis"] = NamedFigurePane(
                "post_analysis", "(no plot yet)"
            )
        self._figures: dict[str, FigureCollection] = {}
        self._data_gallery = DataFigurePreviewGallery(
            capabilities, renderer=preview_renderer, read_png=self._render_data_figure
        )
        self._guide_schematic = SchematicView(schematic)

        self._pages = QStackedWidget()
        for page in (*self._panes.values(), self._data_gallery, self._guide_schematic):
            self._pages.addWidget(page)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._pages, stretch=1)

    def _pane(self, pane: str) -> NamedFigurePane:
        if pane not in ("run", "analysis", "post_analysis"):
            raise ValueError(f"unknown pane {pane!r}")
        if pane not in self._panes:
            raise RuntimeError(f"tab {self.tab_id!r} does not support {pane}")
        return self._panes[pane]

    def select_pane(
        self, pane: Literal["run", "analysis", "post_analysis", "data", "guide"]
    ) -> None:
        """Present a figure pane, the Guide schematic or a freshly rendered Data gallery.

        Data renders the current figures before switching the page, then reflows the
        visible gallery. This changes presentation only, never app state.
        """
        if pane != "data":
            self._data_gallery.dismiss_reading()
        if pane == "guide":
            self._pages.setCurrentWidget(self._guide_schematic)
        elif pane == "data":
            self._data_gallery.show_figures(self._figures)
            self._pages.setCurrentWidget(self._data_gallery)
            # Reflow after switching: hidden pages may not yet have their final width.
            self._data_gallery.refresh_layout()
        else:
            self._pages.setCurrentWidget(self._pane(pane))

    def figure_container(self, pane: str) -> FigureContainer:
        """Borrow pane's stable container for an explicit plot host."""
        return self._pane(pane).container

    def prepare_container(self, pane: str) -> FigureContainer:
        """Clear pane for a new operation and return its container.

        A new Run also clears every downstream stage.
        """
        target = self._pane(pane)
        if pane == "run":
            self.clear_all_figures()
        else:
            self._clear(pane)
            self._refresh_visible_data()
        return target.container

    def get_current_figure_for_pane(self, pane: str) -> Figure | None:
        """Borrow the selected Figure of pane without rendering it, or None if empty.

        Paging selects the first Figure on that page; canvas clicks select a tile.
        """
        return self._pane(pane).current_figure()

    def clear_run_preview(self) -> None:
        """Forget a failed Run after its plot host has released its canvases."""
        self._figures.pop("run", None)
        self._data_gallery.clear_run_preview()

    def clear_all_figures(self) -> None:
        """Clear every figure pane, for Load and the start of a Run."""
        for pane in self._panes:
            self._clear(pane)
        self._refresh_visible_data()

    def show_figures(self, pane: str, figures: FigureCollection | None) -> None:
        """Attach and draw borrowed named Figures in pane; None or empty clears it.

        Showing the same collection again keeps the selected Figure; another
        collection starts at its first. Attach and draw failures propagate.
        """
        target = self._pane(pane)
        # A failed draw leaves canvases without a recorded collection.
        if not figures or figures is not self._figures.get(pane):
            self._clear(pane)
        for figure in () if figures is None else figures.values():
            canvas = attach_existing_figure_to_container(figure, target.container)
            draw = getattr(canvas, "draw", None)
            if not callable(draw):
                raise RuntimeError("Attached figure canvas does not support draw()")
            draw()
        self._present(pane, figures)

    def present_figures(self, pane: str, figures: FigureCollection) -> None:
        """Arrange Figures a plot host has already attached to pane's container.

        figures is the operation's own collection, borrowed until the pane is
        cleared or replaced. Members that are not attached yet have no tile, but
        Data previews them.
        """
        self._pane(pane)
        self._present(pane, figures)

    def _present(self, pane: str, figures: FigureCollection | None) -> None:
        if figures:
            self._figures[pane] = figures
        self._panes[pane].arrange()
        self._refresh_visible_data()

    def _clear(self, pane: str) -> None:
        self._figures.pop(pane, None)
        self._panes[pane].clear()

    def retire_data_reading(self) -> None:
        """Release the reading raster and retire its controls on tab detach."""
        self._data_gallery.retire_reading()

    def _render_data_figure(self, stage: FigureStage, member: str) -> bytes:
        return render_figure_reading_png(self._figures[stage][member])

    def _refresh_visible_data(self) -> None:
        if self._pages.currentWidget() is self._data_gallery:
            self._data_gallery.show_figures(self._figures)
