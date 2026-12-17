"""AnalyzePanelWidget — the v2 analysis panel: Filter -> Search -> Show stages.

One panel (a MainWindow singleton) gathers the three post-selection analysis
steps under a stage bar ``1 Filter -> 2 Search -> 3 Show``. A stage is locked
until the earlier ones are done: Search until every sampled spectrum has a
published Filter mask, Show until Search is unlocked and a search result
exists. A running search's Cancel
ignores the locks.

- **Filter**: the live cross-spectrum selector over the joint point cloud
  (``FilterStage``), with each changed selection published on commit.
- **Search**: the database-search form + the search's native diagnostic figure.
- **Show**: the fit visualisation (background / simulation lines / points /
  constant-freq lines), with display tools — y/x axis limits (default matching
  the notebook's ``auto_derive_limits``), r_f / sample_f reference-line toggles,
  and a transition display subset.

The search runs on a worker thread. After recording its numeric result, the main
thread renders its diagnostic figure into a FigureContainer. Plot failures are
reported separately and do not invalidate the fit. Search problems (a missing
database, a rejected search) go to the Search status line and Show drawing
problems to the Show status line; neither opens a modal.

Public Qt seams (objectName): the stage buttons ``fluxdep.fit.stage.filter`` /
``search`` / ``show``, ``fluxdep.fit.search_db``, ``fluxdep.fit.bounds_preset``,
``fluxdep.fit.r_f`` / ``fluxdep.fit.sample_f`` with their ``.required`` marks,
``fluxdep.fit.search`` / ``cancel`` / ``export_params``, ``fluxdep.fit.status``,
``fluxdep.fit.predictor_path`` / ``predictor_browse`` / ``export_message``,
``fluxdep.fit.freshness``; ``fluxdep.show.apply`` / ``auto_limits``,
``fluxdep.show.status`` / ``result`` / ``result_scroll``, the Show canvas ``fluxdep.show.canvas`` and its
navigation ``fluxdep.show.toolbar``.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from matplotlib.backend_bases import Event
from matplotlib.backends.backend_qt import NavigationToolbar2QT
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from qtpy.QtCore import Qt
from qtpy.QtGui import QShowEvent
from qtpy.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QLabel,
    QLayout,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from zcu_tools.analysis.fluxdep.models import TransitionDict
from zcu_tools.analysis.fluxdep.search import DatabaseSearchResult
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.event_bus import (
    FitChangedPayload,
    InteractiveChangedPayload,
    SearchChangedPayload,
    SelectionChangedPayload,
    SpectrumAddedPayload,
    SpectrumChangedPayload,
    SpectrumRemovedPayload,
)
from zcu_tools.gui.app.fluxdep.search import SEARCH_OWNER_ID
from zcu_tools.gui.app.fluxdep.services.viz import FitDisplay, format_stale_reasons
from zcu_tools.gui.app.fluxdep.state import (
    FIT_VERSION_KEY,
    FitState,
    transitions_need_r_f,
    transitions_need_sample_f,
)
from zcu_tools.gui.app.fluxdep.ui.filter_stage import FilterStage
from zcu_tools.gui.app.fluxdep.ui.stage_bar import StageBar, stage_status
from zcu_tools.gui.event_bus import EventSubscriptions
from zcu_tools.gui.expected_error import InvalidInputError
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.plotting import FigureContainer
from zcu_tools.gui.plotting.explicit import QtPlotHost
from zcu_tools.gui.session.adapters.qt_owner_scheduler import QtOwnerScheduler
from zcu_tools.gui.widgets.selectable_text import make_label_selectable
from zcu_tools.plotting.figures import NamedFigures
from zcu_tools.plotting.fluxdep import make_search_diagnostic_figure
from zcu_tools.plotting.plots import Plots

from ._predictor_export import PredictorExportBox
from ._search_form import SearchSettingsForm, bound_row, bound_spinbox
from .error_messages import friendly_fit_message
from .transitions_form import TransitionsForm

if TYPE_CHECKING:
    from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner

logger = logging.getLogger(__name__)

AnalyzeTab = Literal["filter", "search", "show"]
_ANALYZE_TABS: tuple[AnalyzeTab, ...] = ("filter", "search", "show")

# One Show drawing: the fit result version, every published source/graph
# version the renderer reads (stale reasons derive from them), and the
# applied display choices. Pending control edits are not part of it.
_ShowKey = tuple[int, tuple[tuple[str, int], ...], FitDisplay]


class _ShowToolbar(NavigationToolbar2QT):
    """Matplotlib's Qt toolbar with only the view-navigation tools.

    Subplots, Customize and Save open blocking dialogs, which fluxdep dialogs
    avoid; matplotlib chooses the buttons from this class attribute.
    """

    toolitems = [
        item
        for item in NavigationToolbar2QT.toolitems
        if item[0] in {"Home", "Back", "Forward", "Pan", "Zoom"}
    ]


def _message_label(accessible_name: str, object_name: str) -> QLabel:
    """A selectable, wrapping message label that never widens the form (Ignored horizontal)."""
    label = QLabel("")
    make_label_selectable(label)
    label.setAccessibleName(accessible_name)
    label.setObjectName(object_name)
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    label.setWordWrap(True)
    return label


def _param_caption(params: tuple[float, float, float]) -> str:
    ej, ec, el = params
    return f"EJ={ej:.3f}  EC={ec:.3f}  EL={el:.3f}"


def _result_caption(fit: FitState) -> str:
    if fit.params is None:
        return ""
    lines = [f"{_param_caption(fit.params)} GHz"]
    result = fit.result
    if result is not None and result.next_best is not None:
        ej, ec, el = result.next_best.params
        ratio = result.next_best.score / result.score
        lines.append(
            f"Next best: ({ej:.3f}, {ec:.3f}, {el:.3f}), {ratio:.0%} of this score"
        )
    if fit.explained is not None:
        explained = fit.explained
        lines.append(f"Explained {explained.points} of {explained.total} points")
        lines.extend(
            f"    {row.transition}    {row.points}" for row in explained.per_transition
        )
    return "\n".join(lines)


def _control_column(*widgets: QWidget) -> QWidget:
    """Stack widgets at the top of a column; spare height stays below them."""
    column = QWidget()
    layout = QVBoxLayout(column)
    layout.setContentsMargins(0, 0, 0, 0)
    for widget in widgets:
        layout.addWidget(widget)
    layout.addStretch(1)
    column.setMaximumWidth(380)
    return column


def _published_inputs(
    fit: FitState,
) -> tuple[
    str,
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    TransitionDict,
    float | None,
    float | None,
]:
    """The search inputs the forms display, detached from results and captures.

    Result publication changes params, counts, the recorded cloud and the
    captured graph, none of which is an input the user edits here.
    """
    return (
        fit.search_db,
        fit.EJb,
        fit.ECb,
        fit.ELb,
        deepcopy(fit.transitions),
        fit.r_f,
        fit.sample_f,
    )


class AnalyzePanelWidget(QWidget):
    """Filter -> Search -> Show stages over the selected joint point cloud."""

    def __init__(
        self,
        ctrl: Controller,
        parent: QWidget | None = None,
        *,
        preview_runner: BackgroundRunner | None = None,
        export_box: PredictorExportBox | None = None,
    ) -> None:
        """Mount Fit stages on the Qt owner, borrowing preview_runner for Filter.

        With no runner, Filter owns its standalone preview worker. Search always
        uses the controller's app-owned search runtime. If supplied, export_box
        is borrowed from its widget parent and returned there on dispose; it
        keeps export selections across work files. Otherwise this panel owns it.
        """
        super().__init__(parent)
        self._ctrl = ctrl
        self._bus_subs = EventSubscriptions()
        self._form_scope = LifetimeScope(self)
        self._shown_token: int | None = None
        self._tab: AnalyzeTab = "filter"
        self._search_locked = True
        self._shown_fit: _ShowKey | None = None
        # Display choices taken by Apply; the controls may hold pending edits.
        self._applied_display = FitDisplay()

        self._export_box_home = (
            export_box.parentWidget() if export_box is not None else None
        )
        self._predictor_export = (
            export_box if export_box is not None else PredictorExportBox(ctrl)
        )
        self._build_ui(preview_runner)
        self._predictor_export.show()
        self._plot_host = QtPlotHost(self._diag_container, QtOwnerScheduler())
        self._diagnostics = Plots(self._plot_host)
        self._load_from_state()
        self._bus_subs.subscribe(ctrl.bus, FitChangedPayload, self._on_fit_changed)
        self._bus_subs.subscribe(
            ctrl.bus, SearchChangedPayload, self._on_search_changed
        )
        # Every fit upstream: spectrum collection, alignment/points, Filter masks.
        for upstream in (
            SpectrumAddedPayload,
            SpectrumRemovedPayload,
            SpectrumChangedPayload,
            SelectionChangedPayload,
        ):
            self._bus_subs.subscribe(ctrl.bus, upstream, self._on_upstream_changed)
        self._bus_subs.subscribe(
            ctrl.bus, InteractiveChangedPayload, self._on_interactive_changed
        )
        progress = ctrl.search.progress_control
        self._progress_dispose = (
            progress.attach_progress(SEARCH_OWNER_ID, self._refresh_progress)
            if progress is not None
            else None
        )
        fit = self._ctrl.state.fit
        if fit.restored and fit.params is not None:
            self._status.setText(f"Saved fit: {_param_caption(fit.params)}")
        self._refresh_search()
        if fit.has_result and not fit.restored:
            self._apply_auto_limits()
            self._apply_limit_boxes()
        self._refresh_show()
        self._refresh_stages()

    # --- construction ----------------------------------------------------

    @property
    def figures(self) -> Mapping[str, Figure]:
        """Current diagnostic figures, independent of their Qt presentation."""
        return NamedFigures(self._diagnostics)

    def release_figures(self) -> None:
        """Detach presentation while keeping retained figures saveable."""
        self._diagnostics.finish(present=False)
        self._diagnostics.release()

    def _build_ui(self, preview_runner: BackgroundRunner | None) -> None:
        root = QVBoxLayout(self)
        # Clicks reach only unlocked stages; StageBar disables locked buttons.
        self._stages: StageBar[AnalyzeTab] = StageBar(
            "fluxdep.fit.stage",
            (("filter", "Filter"), ("search", "Search"), ("show", "Show")),
            on_click=self.show_tab,
        )
        root.addWidget(self._stages)
        self._filter = FilterStage(self._ctrl, preview_runner=preview_runner)
        self._stage_pages: dict[AnalyzeTab, QWidget] = {
            "search": self._build_search_tab(),
            "show": self._build_show_tab(),
            "filter": self._filter,
        }
        self._pages = QStackedWidget()
        for stage_page in self._stage_pages.values():
            self._pages.addWidget(stage_page)
        self._pages.setCurrentWidget(self._filter)
        root.addWidget(self._pages, stretch=1)

    def _refresh_stages(self) -> None:
        """Gate search inputs on complete Filter masks and Show on a fit.

        Export uses an existing fit and an aligned spectrum, so incomplete
        search inputs need not prevent visiting Search to export. Search Cancel
        and Show navigation remain independent.
        """
        state = self._ctrl.state
        sampled = [e for e in state.spectrums.values() if e.point_count > 0]
        filtered = bool(sampled) and all(e.region_mask is not None for e in sampled)
        has_result = state.fit.has_result
        grid_issue = state.filter_grid_issue
        filter_locked = state.has_unaligned_points or grid_issue is not None
        self._search_locked = filter_locked or not filtered
        filter_reason = self._ctrl.interactive.page_status(
            None, page="filter"
        ).unpublished_reason
        filter_status = stage_status(
            done=filtered,
            locked=filter_locked,
            computing=False,
            unpublished=filter_reason is not None,
        )
        can_visit_search_to_export = has_result and any(
            e.aligned for e in state.spectrums.values()
        )
        search_status = stage_status(
            done=has_result,
            locked=self._search_locked and not can_visit_search_to_export,
            computing=False,
            unpublished=False,
        )
        show_locked = not has_result or (self._search_locked and not state.fit.restored)
        show_status = "locked" if show_locked else "open"
        self._stages.setEnabled(not self._ctrl.interactive.computing())
        self._stages.set_status(
            "filter", filter_status, reason=grid_issue or filter_reason
        )
        self._stages.set_status("search", search_status)
        self._stages.set_status("show", show_status)
        self._stages.set_current(self._tab)
        self._search_form.set_inputs_enabled(enabled=not self._search_locked)
        self._refresh_search_button()
        self._display_box.setEnabled(show_status != "locked")

    # --- Search tab ------------------------------------------------------

    def _build_search_tab(self) -> QWidget:
        self._search_form = SearchSettingsForm(self._ctrl)
        self._form_scope.connect(
            self._search_form.readiness_changed, self._refresh_search_button
        )
        self._add_search_actions()
        # Cancel sits outside the form, so the Search stage lock that disables
        # the form never reaches it; _refresh_cancel_button gates it instead.
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setObjectName("fluxdep.fit.cancel")
        self._cancel_btn.clicked.connect(self._on_cancel_search)
        self._cancel_btn.setEnabled(False)
        self._status = _message_label("Status", "fluxdep.fit.status")
        # Outdated-fit line with its root-change reasons; blank while fresh.
        self._freshness = _message_label("Freshness", "fluxdep.fit.freshness")

        # Right: the search's native diagnostic figure, explicitly presented.
        self._diag_stack = QStackedWidget()
        self._diag_placeholder = _message_label(
            "Search diagnostics", "fluxdep.fit.diagnostic_placeholder"
        )
        self._diag_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._diag_stack.addWidget(self._diag_placeholder)
        self._diag_container = FigureContainer(self._diag_stack, self._diag_placeholder)

        # Keep the transition fields reachable when the export receipt takes up
        # the remaining height on a short display. Export stays outside the scroll.
        search_scroll = QScrollArea()
        search_scroll.setFrameShape(QFrame.Shape.NoFrame)
        search_scroll.setWidgetResizable(True)
        search_scroll.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum
        )
        search_scroll.setWidget(_control_column(self._search_form))
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(
            _control_column(
                search_scroll,
                self._search_btn,
                self._progress,
                self._cancel_btn,
                self._status,
                self._freshness,
                self._predictor_export,
            )
        )
        splitter.addWidget(self._diag_stack)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([360, 640])
        holder = QWidget()
        QVBoxLayout(holder).addWidget(splitter)
        return holder

    def _add_search_actions(self) -> None:
        """Create Search and progress controls that stay outside the scroll."""
        self._search_btn = QPushButton("Search")
        self._search_btn.setObjectName("fluxdep.fit.search")
        self._search_btn.clicked.connect(self._on_search)

        self._progress = QProgressBar()
        self._progress.setVisible(False)

    # --- Show tab --------------------------------------------------------

    def _build_show_tab(self) -> QWidget:
        tools_box = QGroupBox("Display")
        self._display_box = tools_box
        tools = QFormLayout(tools_box)

        self._x_lo, self._x_hi = bound_spinbox(0.0), bound_spinbox(1.0)
        self._y_lo, self._y_hi = bound_spinbox(0.0), bound_spinbox(10.0)
        tools.addRow("x limits", bound_row(self._x_lo, self._x_hi))
        tools.addRow("y limits", bound_row(self._y_lo, self._y_hi))
        auto_btn = QPushButton("Auto limits")
        auto_btn.setObjectName("fluxdep.show.auto_limits")
        auto_btn.clicked.connect(self._apply_auto_limits)
        tools.addRow(auto_btn)

        self._show_const_freq = QCheckBox("r_f / sample_f reference lines")
        self._show_const_freq.setChecked(True)
        tools.addRow(self._show_const_freq)

        self._transitions_show = TransitionsForm(name_prefix="fluxdep.show.transitions")
        tools.addRow(QLabel("Transitions to show"))
        tools.addRow(self._transitions_show)

        redraw = QPushButton("Apply")
        redraw.setObjectName("fluxdep.show.apply")
        redraw.clicked.connect(self._apply_display)
        tools.addRow(redraw)

        # Show's drawing problems; the Search status line stays Search's.
        self._show_status = _message_label("Show status", "fluxdep.show.status")
        self._build_show_result()

        self._fit_figure = Figure(figsize=(6, 4))
        self._fit_canvas = FigureCanvasQTAgg(self._fit_figure)
        self._fit_canvas.setObjectName("fluxdep.show.canvas")
        # Show lays out once per draw; re-fit on resize so the title and axis
        # labels stay inside the canvas Qt actually gives the figure.
        self._fit_canvas.mpl_connect("resize_event", self._fit_show_layout)
        self._fit_toolbar = _ShowToolbar(self._fit_canvas, None)
        self._fit_toolbar.setObjectName("fluxdep.show.toolbar")
        plot = QWidget()
        plot_layout = QVBoxLayout(plot)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.addWidget(self._fit_toolbar)
        plot_layout.addWidget(self._fit_canvas, stretch=1)

        column = QWidget()
        column.setMaximumWidth(380)
        column_layout = QVBoxLayout(column)
        column_layout.setContentsMargins(0, 0, 0, 0)
        column_layout.addWidget(tools_box)
        column_layout.addWidget(self._result_box, stretch=1)
        column_layout.addWidget(self._show_status)
        column_layout.addStretch()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(column)
        splitter.addWidget(plot)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([360, 640])
        holder = QWidget()
        QVBoxLayout(holder).addWidget(splitter)
        return holder

    def _build_show_result(self) -> None:
        """Keep long result captions scrollable without resizing Display."""
        self._result_box = QGroupBox("Result")
        result_layout = QVBoxLayout(self._result_box)
        result_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinAndMaxSize)
        self._result_scroll = QScrollArea()
        self._result_scroll.setObjectName("fluxdep.show.result_scroll")
        self._result_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._result_scroll.setWidgetResizable(True)
        self._result_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._show_result = _message_label("Result", "fluxdep.show.result")
        self._show_result.setTextFormat(Qt.TextFormat.PlainText)
        self._show_result.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._result_scroll.setWidget(self._show_result)
        result_layout.addWidget(self._result_scroll)

    # --- helpers ---------------------------------------------------------

    def _load_from_state(self) -> None:
        fit = self._ctrl.state.fit
        self._search_form.load_fit(fit)
        self._transitions_show.set_transitions(fit.transitions)
        self._applied_display = self._display_from_controls()
        # Compare published inputs, not results, to preserve local display edits.
        self._loaded_fit_inputs = _published_inputs(fit)

    def _on_fit_changed(self, payload: FitChangedPayload) -> None:
        del payload
        if _published_inputs(self._ctrl.state.fit) != self._loaded_fit_inputs:
            self._load_from_state()
        self._refresh_search()
        self._refresh_show()
        self._refresh_stages()

    def _on_interactive_changed(self, payload: InteractiveChangedPayload) -> None:
        if payload.kind == "twotone":
            self._refresh_search()
        if payload.kind in ("twotone", "selection"):
            self._refresh_stages()

    def _on_upstream_changed(self, payload: object) -> None:
        """Re-read freshness and stage locks after a publication fit depends on."""
        del payload
        self._refresh_search()
        self._refresh_show()
        self._refresh_stages()

    @property
    def current_tab(self) -> AnalyzeTab:
        """Current stage: filter, search, or show, on the State owner."""
        self._ctrl.state.assert_owner_thread()
        return self._tab

    def show_tab(self, tab: AnalyzeTab) -> None:
        """Show and refresh a stage on the State-owner Qt thread.

        Locks gate the stage bar's clicks; this entry still shows a locked
        stage with its inputs disabled when returning to Fit. Opening Filter
        publishes missing masks and keeps its view, input and Undo. Search/Show
        pause Filter previews without retiring the view. Search forms/progress refresh
        from the app owner. Invalid tab raises ValueError; foreign-thread
        access raises RuntimeError.
        This does not raise or activate the top-level window.
        """
        self._ctrl.state.assert_owner_thread()
        if tab not in _ANALYZE_TABS:
            raise ValueError(f"unknown analyze tab {tab!r}")
        self._tab = tab
        self._pages.setCurrentWidget(self._stage_pages[tab])
        if tab == "filter":
            self._filter.attach()
        else:
            self._filter.detach()
        self._refresh_stages()
        self._refresh_search()
        if tab == "show":
            self._refresh_show()

    def activate(self) -> None:
        """Resume the current stage and read the latest app state on the Qt owner."""
        self.show_tab(self._tab)

    def showEvent(self, a0: QShowEvent | None) -> None:
        """Refresh the retained Show figure when Qt makes Fit visible again."""
        super().showEvent(a0)
        self._refresh_show()

    def detach(self) -> None:
        """Pause Filter previews when leaving Fit; retain all stages and input."""
        self._filter.detach()

    # --- Search actions --------------------------------------------------

    @staticmethod
    def _show_subset_notice(
        transitions: TransitionDict,
        r_f: float | None,
        sample_f: float | None,
    ) -> str | None:
        """The Show notice when the chosen subset needs an unset r_f/sample_f.

        None when the subset can be drawn with the recorded frequencies;
        otherwise Show draws the fit transitions and reports this notice.
        """
        fallback = "Showing the fit transitions instead."
        if transitions_need_r_f(transitions) and r_f is None:
            return (
                "The transitions include a blue/red-side or mirror category, "
                f"which needs r_f. {fallback}"
            )
        if transitions_need_sample_f(transitions) and sample_f is None:
            return (
                "The transitions include a mirror category, which needs "
                f"sample_f. {fallback}"
            )
        return None

    def _refresh_search_button(self) -> None:
        """Allow starting a search once points and required frequencies are ready."""
        pending = self._ctrl.search.active_token is not None
        self._search_btn.setEnabled(
            not self._search_locked
            and not pending
            and self._search_form.frequencies_ready
            and not self._ctrl.interactive.computing()
        )

    def _refresh_cancel_button(self) -> None:
        """Enable Cancel during a pending search, regardless of stage locks."""
        activity = self._ctrl.search.current
        pending = activity is not None and activity.status == "pending"
        self._cancel_btn.setEnabled(pending)

    def _on_search(self) -> None:
        db_path = self._search_form.database
        if not db_path:
            self._status.setText("Select a search DB first.")
            return
        if not os.path.isfile(db_path):
            self._status.setText(f"Search DB not found: {db_path}")
            return
        # Search is disabled while a needed r_f / sample_f is blank; any other
        # rejection comes from the Controller and the status line reports it.
        try:
            self._search_form.submit_inputs()
        except (ValueError, InvalidInputError, OSError) as exc:
            self._status.setText(f"Invalid parameters: {exc}")
            return
        previous = self._ctrl.search.current
        try:
            self._ctrl.search.start()
        except Exception as exc:
            logger.exception("search start failed")
            self._refresh_search()
            # An opened failure already set the status from its activity.
            if self._ctrl.search.current == previous:
                self._status.setText(friendly_fit_message("Search", exc))

    def _on_cancel_search(self) -> None:
        token = self._ctrl.search.active_token
        if token is not None:
            self._ctrl.search.cancel(token)

    def _on_search_changed(self, payload: SearchChangedPayload) -> None:
        del payload
        self._refresh_search()

    def _refresh_search(self) -> None:
        activity = self._ctrl.search.current
        pending = activity is not None and activity.status == "pending"
        self._refresh_search_button()
        self._refresh_cancel_button()
        self._progress.setVisible(pending)
        fit = self._ctrl.state.fit
        placeholder = "Search to see the diagnostic plot."
        if fit.restored and fit.params is not None:
            placeholder = f"{_param_caption(fit.params)} GHz\n\n{placeholder}"
        self._diag_placeholder.setText(placeholder)
        stale_reasons = self._stale_reasons()
        self._freshness.setText(format_stale_reasons(stale_reasons))
        self._predictor_export.refresh()
        if pending:
            self._status.setText("Searching…")
            self._refresh_progress()
        elif activity is not None:
            if activity.status == "finished":
                result = self._ctrl.search.result
                if result is not None and activity.token != self._shown_token:
                    self._shown_token = activity.token
                    self._present_search_result(result)
            elif activity.status == "failed":
                self._status.setText(
                    friendly_fit_message("Search", activity.error)
                    if activity.error is not None
                    else "Search failed."
                )
            else:
                self._status.setText("Search cancelled.")

    def _refresh_progress(self) -> None:
        progress = self._ctrl.search.progress_control
        bars = progress.progress_bars(SEARCH_OWNER_ID) if progress is not None else ()
        if bars:
            _bar_id, model = bars[-1]
            self._progress.setRange(0, model.qt_maximum())
            self._progress.setValue(model.qt_value())
            self._progress.setFormat(model.format())
        else:
            self._progress.setRange(0, 0)

    def _present_search_result(self, result: DatabaseSearchResult) -> None:
        self._status.setText(_param_caption(result.params))
        try:
            self.release_figures()
            self._diagnostics = Plots(self._plot_host)
            self._diagnostics.adopt("diagnostic", make_search_diagnostic_figure(result))
            self._diagnostics.finish()
        except Exception as exc:
            logger.exception("Search diagnostic rendering failed")
            self._show_message(
                "Diagnostic plot failed",
                f"Search result retained; export is available.\n{exc}",
            )
        self._apply_auto_limits()
        self._apply_limit_boxes()
        self._refresh_show()
        # Stay on Search with its diagnostic; draw the overlay when Show is visible.

    def quiesce(self) -> None:
        """Drain the embedded selector only; search belongs to the app runner.

        The host must drain its search runner before disposing this panel.
        Hiding or detaching this view does not cancel app-owned search.
        """
        self._filter.quiesce()

    def stop_input(self) -> None:
        """Stop automatic Filter previews while retaining Fit presentation."""
        self._filter.stop_input()

    def dispose(self) -> None:
        """Release subscriptions and presentation; do not wait for borrowed work."""
        self._form_scope.close()
        self._search_form.dispose()
        if self._export_box_home is None:
            self._predictor_export.dispose()
        else:
            self._predictor_export.hide()
            self._predictor_export.setParent(self._export_box_home)
        self._bus_subs.unsubscribe_all()
        self._filter.dispose()
        if self._progress_dispose is not None:
            self._progress_dispose()
            self._progress_dispose = None
        self.release_figures()

    def _show_message(self, title: str, message: str) -> None:
        from qtpy.QtWidgets import QMessageBox

        QMessageBox.warning(self, title, message)

    # --- Show actions ----------------------------------------------------

    def _apply_auto_limits(self) -> None:
        """Set the x/y limit boxes to the Controller's Show auto limits."""
        (x_lo, x_hi), (y_lo, y_hi) = self._ctrl.fit_auto_limits()
        self._x_lo.setValue(x_lo)
        self._x_hi.setValue(x_hi)
        self._y_lo.setValue(y_lo)
        self._y_hi.setValue(y_hi)

    def _stale_reasons(self) -> tuple[str, ...]:
        """State's root-change reasons for the stored result; empty while fresh."""
        return tuple(self._ctrl.state.fit_stale_reasons)

    def _display_from_controls(self) -> FitDisplay:
        """Snapshot every Show control as detached display choices."""
        return FitDisplay(
            xlim=(self._x_lo.value(), self._x_hi.value()),
            ylim=(self._y_lo.value(), self._y_hi.value()),
            show_const_freq=self._show_const_freq.isChecked(),
            plot_transitions=deepcopy(self._transitions_show.get_transitions()),
        )

    def _apply_display(self) -> None:
        """Apply: take every pending Show control and redraw with it."""
        self._applied_display = self._display_from_controls()
        self._redraw_show()

    def _apply_limit_boxes(self) -> None:
        """Take only the limit boxes (e.g. auto limits); other edits stay pending."""
        boxes = self._display_from_controls()
        self._applied_display = replace(
            self._applied_display, xlim=boxes.xlim, ylim=boxes.ylim
        )

    def _show_key(self) -> _ShowKey:
        state = self._ctrl.state
        return (
            state.version.get(FIT_VERSION_KEY),
            tuple((stage.name, stage.version) for stage in state.pipeline_snapshot()),
            self._applied_display,
        )

    def _refresh_show(self) -> None:
        """Redraw visible Show when the result, sources or applied choices change.

        Pending control edits (transition subset, reference lines, limits) stay
        in the controls until Apply.
        """
        fit = self._ctrl.state.fit
        caption = _result_caption(fit)
        if caption != self._show_result.text():
            self._show_result.setText(caption)
            # Short summaries stay compact; long summaries can fill the remaining column.
            line_height = self._show_result.fontMetrics().lineSpacing()
            self._result_scroll.setMaximumHeight(
                (caption.count("\n") + 2) * line_height
            )
            scroll_bar = self._result_scroll.verticalScrollBar()
            assert scroll_bar is not None
            scroll_bar.setValue(0)
        self._result_box.setVisible(bool(caption))
        if fit.params is None or self._tab != "show" or not self.isVisible():
            return
        if self._show_key() != self._shown_fit:
            self._redraw_show()

    def _fit_show_layout(self, _event: Event) -> None:
        self._fit_figure.tight_layout()

    def _redraw_show(self) -> None:
        """Render the fit visualisation with the applied display choices."""
        fit = self._ctrl.state.fit
        if fit.params is None:
            return
        # The show-transitions subset may need an r_f/sample_f that's unset;
        # check before drawing so it surfaces a friendly message, not a crash.
        show_transitions = (
            self._applied_display.plot_transitions
            if self._applied_display.plot_transitions is not None
            else fit.transitions
        )
        notice = self._show_subset_notice(show_transitions, fit.r_f, fit.sample_f)
        if notice is not None:
            show_transitions = fit.transitions

        try:
            if fit.restored and self._shown_fit is None:
                self._apply_auto_limits()
                self._apply_limit_boxes()
            display = self._applied_display
            self._ctrl.render_fit(
                self._fit_figure,
                xlim=display.xlim,
                ylim=display.ylim,
                show_const_freq=display.show_const_freq,
                plot_transitions=show_transitions,
            )
        except Exception as exc:
            logger.exception("render_fit_figure failed")
            self._show_status.setText(f"Could not draw: {exc}")
            return
        if fit.restored:
            overlay_note = "Overlay uses current spectra and selected points, not search attribution."
            notice = f"{overlay_note}\n{notice}" if notice else overlay_note
        self._show_status.setText(notice or "")
        self._shown_fit = self._show_key()
        # A new drawing starts a new navigation history: Home returns to it.
        self._fit_toolbar.update()
        self._fit_canvas.draw_idle()
