"""Qt-owned experiment canvases, paged tiles, interactive views and Data previews."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

from qtpy.QtCore import Qt
from qtpy.QtWidgets import QComboBox, QLabel, QStackedWidget, QVBoxLayout, QWidget

from zcu_tools.gui.app.measure.adapter import AdapterCapabilities, AnalysisMode
from zcu_tools.gui.plotting import FigureContainer, attach_existing_figure_to_container

from ..figure_export import render_figure_reading_png
from .data_figure_preview_gallery import DataFigurePreviewGallery, FigureStage
from .figure_pager import FigurePager
from .figure_pane_layout import FigurePaneLayout
from .interactive_frontend import InteractiveFrontend
from .named_figure_presentation import present_named_figure_tiles, sync_figure_selection
from .schematic_view import SchematicView

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.figure import Figure

    from zcu_tools.plotting.figures import FigureCollection

logger = logging.getLogger(__name__)


class ExperimentFigureArea(QWidget):
    """Own the right-side widgets and their presentation state on the Qt owner thread.

    The containing experiment tab retains commands, subscriptions, progress and
    State projections. This widget owns canvas mounting, selection/cache identity,
    interactive child membership and the raster gallery, not results or saving.
    Clearing presentation retires Qt canvases but keeps caller-retained Figures
    saveable. All public calls are synchronous and require the Qt owner thread.
    """

    def __init__(
        self,
        tab_id: str,
        capabilities: AdapterCapabilities,
        read_figure: Callable[[str], Figure | None],
        *,
        preview_renderer: Callable[[Figure], bytes] | None = None,
        schematic: Path | None,
    ) -> None:
        """Build panes for the tab's fixed capabilities without reading figures.

        tab_id identifies invariant errors. read_figure borrows the containing
        tab's public pane reader (run/analysis/post_analysis) at each Data refresh;
        it transfers no Figure ownership. Arbitrary synchronous reader failures
        leave only that preview empty. preview_renderer follows the gallery's
        Figure-to-PNG contract; None uses its production renderer. Invalid
        renderers fail in gallery construction, and rendering failures stay local
        to the affected card. schematic is the adapter's declared Guide image
        or None; SchematicView reads it once here and never raises for it.
        The splitter takes Qt ownership of this widget.
        """
        super().__init__()
        self.tab_id = tab_id
        self._has_analysis = capabilities.analysis is not AnalysisMode.NONE
        self._has_post = bool(capabilities.post_analysis)
        self._capabilities = capabilities
        self._read_figure = read_figure
        self._preview_renderer = preview_renderer
        self._data_active = False
        self._build_plot_area(schematic)

    def _build_analysis_figure_pane(self) -> None:
        # Analysis figure pane (only when analysis present)
        if self._has_analysis:
            self._analysis_stack = FigurePaneLayout()
            self._analysis_placeholder = QLabel("(no plot yet)")
            self._analysis_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._analysis_stack.addWidget(self._analysis_placeholder)
            self._analysis_container = self._analysis_stack.figure_container(
                self._analysis_placeholder
            )
            self._analysis_figures: FigureCollection | None = None
            self._analysis_panel_right = QWidget()
            analysis_right = QVBoxLayout(self._analysis_panel_right)
            analysis_right.setContentsMargins(0, 0, 0, 0)
            self._analysis_selection_model = QComboBox()
            self._analysis_selection_model.setAccessibleName("Analysis figure")
            self._analysis_selection_model.hide()
            self._analysis_stack.currentChanged.connect(
                lambda index: sync_figure_selection(
                    self._analysis_selection_model, index
                )
            )
            analysis_right.addWidget(self._analysis_selection_model)
            analysis_right.addWidget(FigurePager(self._analysis_stack, "analysis"))
            analysis_right.addWidget(self._analysis_stack, stretch=1)

    def _build_post_figure_pane(self) -> None:
        # Post figure pane (only when post present)
        if self._has_post:
            self._post_stack = FigurePaneLayout()
            self._post_placeholder = QLabel("(no plot yet)")
            self._post_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._post_stack.addWidget(self._post_placeholder)
            self._post_container = self._post_stack.figure_container(
                self._post_placeholder
            )
            self._post_figures: FigureCollection | None = None
            self._post_panel_right = QWidget()
            post_right = QVBoxLayout(self._post_panel_right)
            post_right.setContentsMargins(0, 0, 0, 0)
            self._post_selection_model = QComboBox()
            self._post_selection_model.setAccessibleName("Post-analysis figure")
            self._post_selection_model.hide()
            self._post_stack.currentChanged.connect(
                lambda index: sync_figure_selection(self._post_selection_model, index)
            )
            post_right.addWidget(self._post_selection_model)
            post_right.addWidget(FigurePager(self._post_stack, "post_analysis"))
            post_right.addWidget(self._post_stack, stretch=1)

    def _build_plot_area(self, schematic: Path | None) -> None:
        # ── Right pane: per-pane figure containers ────────────────
        self._plot_layout = QVBoxLayout(self)
        self._plot_layout.setContentsMargins(0, 0, 0, 0)
        self._right_stack = QStackedWidget()

        # Run figure pane (always)
        self._run_stack = FigurePaneLayout()
        self._run_placeholder = QLabel("(no plot yet)")
        self._run_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._run_stack.addWidget(self._run_placeholder)
        self._run_container = self._run_stack.figure_container(self._run_placeholder)
        self._run_figures: FigureCollection | None = None
        self._run_panel_right = QWidget()
        run_right = QVBoxLayout(self._run_panel_right)
        run_right.setContentsMargins(0, 0, 0, 0)
        self._run_selection_model = QComboBox()
        self._run_selection_model.setAccessibleName("Run figure")
        self._run_selection_model.hide()
        self._run_stack.currentChanged.connect(
            lambda index: sync_figure_selection(self._run_selection_model, index)
        )
        run_right.addWidget(self._run_selection_model)
        run_right.addWidget(FigurePager(self._run_stack, "run"))
        run_right.addWidget(self._run_stack, stretch=1)

        self._build_analysis_figure_pane()
        self._build_post_figure_pane()

        # Data preview gallery — Variant A stacked rail (S1, S3)
        self._data_gallery = DataFigurePreviewGallery(
            self._capabilities,
            renderer=self._preview_renderer,
            read_png=self._render_data_figure,
        )

        self._guide_schematic = SchematicView(schematic)

        self._right_stack.addWidget(self._run_panel_right)
        if self._has_analysis:
            self._right_stack.addWidget(self._analysis_panel_right)
        if self._has_post:
            self._right_stack.addWidget(self._post_panel_right)
        self._right_stack.addWidget(self._data_gallery)
        self._right_stack.addWidget(self._guide_schematic)

        self._plot_layout.addWidget(self._right_stack, stretch=1)

    def _require_analysis(self) -> None:
        if not self._has_analysis:
            raise RuntimeError(f"tab {self.tab_id!r} does not support analysis")

    def _require_post(self) -> None:
        if not self._has_post:
            raise RuntimeError(f"tab {self.tab_id!r} does not support post-analysis")

    def select_pane(
        self, pane: Literal["run", "analysis", "post_analysis", "data", "guide"]
    ) -> None:
        """Present a source pane, Guide schematic or freshly rendered Data gallery.

        Data activation reads current figures synchronously before switching the
        page, then reflows the visible gallery. Reader/render failures are isolated
        per preview; reflow failures do not prevent activation. Unsupported source
        panes raise RuntimeError. This changes presentation only, never app state.
        """
        self._data_active = pane == "data"
        if not self._data_active:
            self._data_gallery.dismiss_reading()
        if pane == "run":
            self._right_stack.setCurrentWidget(self._run_panel_right)
        elif pane == "analysis":
            self._require_analysis()
            self._right_stack.setCurrentWidget(self._analysis_panel_right)
        elif pane == "post_analysis":
            self._require_post()
            self._right_stack.setCurrentWidget(self._post_panel_right)
        elif pane == "data":
            self._refresh_data_gallery()
            self._right_stack.setCurrentWidget(self._data_gallery)
            # Reflow after switching: hidden pages may not yet have their final width.
            # tolerated: suppress(Exception) splits mixed BaseExceptionGroup; preserve the original group.
            try:  # noqa: SIM105
                self._data_gallery.refresh_layout()
            # tolerated: Data activation must survive arbitrary public reflow/presentation failures.
            except Exception:  # noqa: BLE001
                pass
        elif pane == "guide":
            self._right_stack.setCurrentWidget(self._guide_schematic)
        else:
            raise ValueError(f"unknown pane {pane!r}")

    def set_writable(self, *, writable: bool) -> None:
        """Apply Local availability to mounted frontends, not deferred-deleted children."""
        if self._has_analysis:
            # Removed widgets remain QObject children until DeferredDelete; only
            # stack membership owns mounted presentations.
            for index in range(self._analysis_stack.count()):
                frontend = self._analysis_stack.widget(index)
                if isinstance(frontend, InteractiveFrontend):
                    frontend.set_read_only(read_only=not writable)

    def get_run_container(self) -> FigureContainer:
        """Return the stable Run container borrowed by the explicit plot host."""
        return self._run_container

    def get_analysis_container(self) -> FigureContainer:
        """Borrow Analysis's stable container; raise RuntimeError if unsupported."""
        self._require_analysis()
        return self._analysis_container

    def get_post_container(self) -> FigureContainer:
        """Borrow Post's stable container; raise RuntimeError if unsupported."""
        self._require_post()
        return self._post_container

    def prepare_run_container(self) -> FigureContainer:
        """Clear Run and every downstream presentation for a new run."""
        self.clear_all_figures()
        return self._run_container

    def prepare_analysis_container(self) -> FigureContainer:
        """Clear Analysis canvases and return its stable borrowed container.

        Refresh Data only when active. Unsupported Analysis raises RuntimeError.
        """
        self._require_analysis()
        self._analysis_container.clear_dynamic_canvases()
        self._refresh_data_gallery()
        return self._analysis_container

    def prepare_post_container(self) -> FigureContainer:
        """Clear Post canvases and return its stable borrowed container.

        Refresh Data only when active. Unsupported Post raises RuntimeError.
        """
        self.clear_post_figure()
        return self._post_container

    def clear_post_figure(self) -> None:
        """Clear only Post canvases and refresh active Data; retain cached Figures.

        Unsupported Post raises RuntimeError. Caller-retained Figures stay saveable.
        """
        self._require_post()
        self._post_container.clear_dynamic_canvases()
        self._refresh_data_gallery()

    def mount_interactive_widget(self, widget: QWidget) -> None:
        """Take Qt ownership of widget and present it in Analysis without paging.

        Unsupported Analysis raises RuntimeError. Other mounted children remain;
        unmount_interactive_widgets retires children matching the supplied type.
        Mounting changes the right page, not the containing tab's left selection.
        """
        self._require_analysis()
        self._analysis_selection_model.hide()
        self._analysis_stack.set_tiled(tiled=False)
        self._analysis_stack.addWidget(widget)
        self._analysis_stack.setCurrentWidget(widget)
        self._right_stack.setCurrentWidget(self._analysis_panel_right)

    def interactive_frontend(self) -> InteractiveFrontend | None:
        """Return only the currently mounted interactive analysis presentation."""
        current = self._analysis_stack.currentWidget()
        return current if isinstance(current, InteractiveFrontend) else None

    def unmount_interactive_widgets(self, widget_type: type[QWidget]) -> None:
        """Remove matching Analysis children with deleteLater and show its placeholder.

        widget_type is a QWidget subclass, including its subclasses when matching.
        Unsupported Analysis raises RuntimeError. Unrelated children stay mounted
        but inactive. This does not stop frontend work; the caller owns teardown.
        """
        self._require_analysis()
        for index in reversed(range(self._analysis_stack.count())):
            widget = self._analysis_stack.widget(index)
            if isinstance(widget, widget_type):
                self._analysis_stack.removeWidget(widget)
                widget.deleteLater()
        self._analysis_stack.setCurrentWidget(self._analysis_placeholder)

    def get_current_figure_for_pane(self, pane: str) -> Figure | None:
        """Borrow the presented Figure for run, analysis or post_analysis, or None.

        Paging selects the first Figure on that page; canvas clicks select a tile.
        Empty/placeholder panes return None. Unknown names raise ValueError;
        unsupported panes or a mounted canvas without a Figure raise RuntimeError.
        This neither renders nor transfers ownership of the Figure.
        """
        from matplotlib.figure import Figure

        if pane == "run":
            stack = self._run_stack
            placeholder = self._run_placeholder
        elif pane == "analysis":
            self._require_analysis()
            stack = self._analysis_stack
            placeholder = self._analysis_placeholder
        elif pane == "post_analysis":
            self._require_post()
            stack = self._post_stack
            placeholder = self._post_placeholder
        else:
            raise ValueError(f"unknown pane {pane!r}")
        canvas = stack.currentWidget()
        if canvas is None or canvas is placeholder:
            return None
        figure = getattr(canvas, "figure", None)
        if not isinstance(figure, Figure):
            raise RuntimeError(f"tab {self.tab_id!r} canvas has no matplotlib figure")
        return figure

    def clear_run_preview(self) -> None:
        """Forget a failed Run after its plot host has released its canvases."""
        self._run_figures = None
        self._data_gallery.clear_run_preview()

    def clear_all_figures(self) -> None:
        """Clear all figure panes (used for LoadData and Run start invalidation)."""
        self._run_container.clear_dynamic_canvases()
        self._run_figures = None
        self._run_selection_model.blockSignals(True)
        self._run_selection_model.clear()
        self._run_selection_model.blockSignals(False)
        self._run_selection_model.hide()
        if self._has_analysis:
            self._analysis_container.clear_dynamic_canvases()
            self._analysis_figures = None
            self._analysis_selection_model.blockSignals(True)
            self._analysis_selection_model.clear()
            self._analysis_selection_model.blockSignals(False)
            self._analysis_selection_model.hide()
        if self._has_post:
            self._post_container.clear_dynamic_canvases()
            self._post_figures = None
            self._post_selection_model.blockSignals(True)
            self._post_selection_model.clear()
            self._post_selection_model.blockSignals(False)
            self._post_selection_model.hide()
        self._refresh_data_gallery()

    def show_run_figure(self, fig: Figure) -> None:
        """Embed a matplotlib Figure in the Run pane."""
        canvas = attach_existing_figure_to_container(fig, self._run_container)
        draw = getattr(canvas, "draw", None)
        if not callable(draw):
            raise RuntimeError("Attached run canvas does not support draw()")
        draw()
        logger.debug("show_run_figure: tab_id=%r canvas set", self.tab_id)
        self._refresh_data_gallery()

    def show_analysis_figures(self, figures: FigureCollection | None) -> None:
        """Draw borrowed named Figures in Analysis, or clear for None/empty input.

        Preserve the selected name for the same collection identity. Replacing the
        collection rebuilds the name model with signals blocked. Unsupported Analysis,
        a missing selected name or a nondrawable canvas raises RuntimeError; other
        attach/draw failures propagate. Refresh only an active Data gallery.
        """
        self._require_analysis()
        self._show_named_figures("analysis", figures)

    def show_post_analysis_figures(self, figures: FigureCollection | None) -> None:
        """Present Post Figures using the same identity/draw contract as Analysis.

        None/empty clears presentation. Unsupported Post raises RuntimeError.
        """
        self._require_post()
        self._show_named_figures("post_analysis", figures)

    def present_figures(self, pane: str, figures: FigureCollection) -> None:
        """Borrow original names after attachment, synchronously on the Qt owner.

        Only already attached Figures become visible. This never presents an
        undrawn Figure, copies a collection, or changes its ownership. Unknown
        panes raise ValueError. Clear/replacement ends these presentation borrows.
        """
        self._show_named_figures(pane, figures, attach=False)

    def _show_named_figures(
        self,
        pane: str,
        figures: FigureCollection | None,
        *,
        attach: bool = True,
    ) -> None:
        if pane == "run":
            selection_model, container, stack = (
                self._run_selection_model,
                self._run_container,
                self._run_stack,
            )
            previous = self._run_figures
            self._run_figures = figures
        elif pane == "analysis":
            self._require_analysis()
            selection_model, container, stack = (
                self._analysis_selection_model,
                self._analysis_container,
                self._analysis_stack,
            )
            previous = self._analysis_figures
            self._analysis_figures = figures
        elif pane == "post_analysis":
            self._require_post()
            selection_model, container, stack = (
                self._post_selection_model,
                self._post_container,
                self._post_stack,
            )
            previous = self._post_figures
            self._post_figures = figures
        else:
            raise ValueError(f"unknown pane {pane!r}")
        selected = selection_model.currentText() if figures is previous else ""
        if attach and figures is not previous:
            container.clear_dynamic_canvases()
        names = (
            []
            if figures is None
            else [
                name
                for name, figure in figures.items()
                if attach or container.contains_figure(figure)
            ]
        )
        if not names and attach:
            container.clear_dynamic_canvases()
        elif figures is not None and names and attach:
            self._draw_named_figures(figures, container, names)
        present_named_figure_tiles(
            stack, selection_model, names, selected=selected, pane=pane
        )
        self._refresh_data_gallery()

    @staticmethod
    def _draw_named_figures(
        figures: FigureCollection, container: FigureContainer, names: list[str]
    ) -> None:
        for name in names:
            canvas = attach_existing_figure_to_container(figures[name], container)
            draw = getattr(canvas, "draw", None)
            if not callable(draw):
                raise RuntimeError("Attached figure canvas does not support draw()")
            draw()

    def retire_data_reading(self) -> None:
        """Release the reading raster and retire its controls on tab detach."""
        self._data_gallery.retire_reading()

    def _render_data_figure(self, stage: FigureStage, member: str | None) -> bytes:
        if not self._data_active:
            raise RuntimeError("Data figure reading requires the active Data pane")
        current = self._read_figure(stage)
        if current is None:
            raise LookupError(f"No current figure for {stage}")
        if member is None:
            return render_figure_reading_png(current)
        collection = self._data_named_figures(stage, current)
        if collection is None:
            raise LookupError(f"No named figures for {stage}")
        return render_figure_reading_png(collection[member])

    def _data_named_figures(
        self, stage: FigureStage, current: Figure | None
    ) -> FigureCollection | None:
        if current is None:
            return None
        collection = {
            "run": self._run_figures,
            "analysis": self._analysis_figures if self._has_analysis else None,
            "post_analysis": self._post_figures if self._has_post else None,
        }[stage]
        # A public pane reader can supply a Figure outside the last named group.
        if collection is not None and any(
            fig is current for _, fig in collection.items()
        ):
            return collection
        return None

    def _refresh_data_gallery(self) -> None:
        """Refresh Data gallery from current pane figures when Data is visible (S2)."""
        if not self._data_active:
            return
        try:
            run_fig = self._read_figure("run")
        # tolerated: The pane reader is overridable; a failed run lookup leaves only its preview empty.
        except Exception:  # noqa: BLE001
            run_fig = None
        if self._has_analysis:
            try:
                ana_fig = self._read_figure("analysis")
            # tolerated: An arbitrary analysis pane-reader failure must not block the other previews.
            except Exception:  # noqa: BLE001
                ana_fig = None
        else:
            ana_fig = None
        if self._has_post:
            try:
                post_fig = self._read_figure("post_analysis")
            # tolerated: An arbitrary post pane-reader failure must not block the other previews.
            except Exception:  # noqa: BLE001
                post_fig = None
        else:
            post_fig = None
        try:
            self._data_gallery.update_figures(run_fig, ana_fig, post_fig)
            self._data_gallery.update_collections(
                self._data_named_figures("run", run_fig),
                self._data_named_figures("analysis", ana_fig),
                self._data_named_figures("post_analysis", post_fig),
            )
        except Exception:
            logger.exception("failed to refresh data gallery")
