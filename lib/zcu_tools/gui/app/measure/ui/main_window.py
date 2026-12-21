# tolerated(file-size): MainWindowToolbar, MainDialogRegistry,
# MainWindowEventCoordinator and ExpTabWidget own toolbar, dialogs, events and tabs.
# This window root coordinates tab mounting, window commands, diagnostic/screenshot
# projections, control watches and close/drain. Moving these callbacks into wrappers
# or mixins would split one view lifecycle without giving a separate set of widgets
# and local state its own owner.
"""MainWindow — the top-level View for the v2_gui framework.

Implements ViewProtocol; all state lives in Controller/State, never here.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal

from qtpy.QtCore import QCoreApplication, QEvent, QSize, Qt, QTimer
from qtpy.QtGui import QCloseEvent, QCursor, QResizeEvent
from qtpy.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QSizePolicy,
    QStackedWidget,
    QStatusBar,
    QTabWidget,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from zcu_tools.experiment.artifacts import ArtifactRef
from zcu_tools.gui.app.measure.adapter import AnalysisMode
from zcu_tools.gui.app.measure.events.completion import SaveDataFinishedPayload
from zcu_tools.gui.app.measure.events.startup import StartupChangedPayload
from zcu_tools.gui.app.measure.remote.dialogs import DialogName
from zcu_tools.gui.app.measure.services.experiment_reload import ReloadReport
from zcu_tools.gui.app.measure.services.load import LoadDataError
from zcu_tools.gui.control_identity import ControlStatus
from zcu_tools.gui.expected_error import ExpectedError, FailedPreconditionError
from zcu_tools.gui.session.context_types import CommandOrigin
from zcu_tools.gui.widgets import (
    DialogPresenter,
    DialogRefStore,
    QtDialogPresenter,
    reset_foreground,
    secondary_colour,
    set_foreground,
    warning_colour,
)
from zcu_tools.gui.widgets.control_indicator import ControlIndicator
from zcu_tools.gui.widgets.dialog_presenter import DestructiveConfirmation
from zcu_tools.gui.widgets.file_dialog import nearest_existing
from zcu_tools.gui.widgets.selectable_text import make_label_selectable
from zcu_tools.resources.entry import RoleResolutionError

from .diagnostic_notice import DiagnosticNotice
from .exp_tab_widget import ExpTabWidget, TabActions
from .main_dialog_registry import MainDialogRegistry
from .main_window_activity import tab_header_presentation
from .main_window_events import MainWindowEventCoordinator
from .main_window_tab_list import configure_tab_bar
from .main_window_toolbar import MainWindowToolbar
from .results_browser import ResultsBrowserWindow
from .run_load_dialog import RunLoadDialog
from .workflow_tabs import WorkflowTabs

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from zcu_tools.cfg_model import TemplateDef
    from zcu_tools.gui.app.measure.controller import Controller, ViewSnapshot
    from zcu_tools.gui.app.measure.remote import RemoteControlAdapter
    from zcu_tools.gui.app.measure.services import RunPaneSnapshot, TabSnapshot
    from zcu_tools.gui.app.measure.writeback import WritebackPane
    from zcu_tools.plotting.figures import FigureCollection


# ---------------------------------------------------------------------------
# MainWindow — implements ViewProtocol
# ---------------------------------------------------------------------------


class _StatusLabel(QLabel):
    """Give QStatusBar a wrapped height at the allocated message width."""

    def sizeHint(self) -> QSize:
        """Use current width, not QLabel's unconstrained wrapping estimate."""
        hint = super().sizeHint()
        hint.setHeight(self.heightForWidth(max(1, self.width())))
        return hint

    def resizeEvent(self, a0: QResizeEvent | None) -> None:
        """Recompute the status bar's height when message width changes."""
        super().resizeEvent(a0)
        if a0 is not None and a0.size().width() != a0.oldSize().width():
            self.updateGeometry()


class _MainWindowTabActions:
    """Adapt the tab action port to MainWindow's commands."""

    def __init__(self, window: MainWindow) -> None:
        self._window = window

    def refresh_interaction(self, tab_id: str) -> None:
        self._window.refresh_tab_interaction(tab_id)

    def show_status_message(self, message: str) -> None:
        self._window.show_status_message(message)

    def run_or_stop(self, tab_id: str) -> None:
        self._window.run_or_stop_tab(tab_id)

    def load_data(self, tab_id: str) -> None:
        self._window.load_tab_data_dialog(tab_id)

    def analyze(self, tab_id: str) -> None:
        self._window.analyze_tab(tab_id)

    def post_analyze(self, tab_id: str) -> None:
        self._window.post_analyze_tab(tab_id)

    def apply_writeback(self, tab_id: str) -> None:
        self._window.apply_tab_writeback(tab_id, pane="analysis")

    def apply_post_writeback(self, tab_id: str) -> None:
        self._window.apply_tab_writeback(tab_id, pane="post_analysis")

    def save_artifact(self, tab_id: str, ref: ArtifactRef) -> None:
        if ref == ArtifactRef("run", "measurement_data"):
            self._window.save_tab_data(tab_id)
        else:
            self._window.save_tab_artifact(tab_id, ref)

    def save_all(self, tab_id: str) -> None:
        self._window.save_tab_artifacts(tab_id)


class MainWindow(QMainWindow):
    """Present current session sources and pane-owned historical results.

    templates returns the composition's current template catalog, read
    whenever Inspect opens. dialog_presenter shows the window's and Inspect's
    questions and messages; None uses Qt message boxes.
    """

    def __init__(
        self,
        controller: Controller,
        *,
        templates: Callable[[], Mapping[str, TemplateDef]],
        dialog_presenter: DialogPresenter | None = None,
    ) -> None:
        super().__init__()
        self._ctrl = controller
        self._results_browser: ResultsBrowserWindow | None = None
        self._workflow_mode = False
        self._workflow_busy = False
        self._writable = True
        self._tab_widgets: dict[str, ExpTabWidget] = {}
        self._tab_actions: TabActions = _MainWindowTabActions(self)
        self._dialog_refs = DialogRefStore()
        self._dialog_presenter = dialog_presenter or QtDialogPresenter(
            self._dialog_refs, non_modal_notifications=True
        )
        self._dialog_registry = MainDialogRegistry(
            self._ctrl,
            parent=self,
            dialog_refs=self._dialog_refs,
            templates=templates,
            dialog_presenter=self._dialog_presenter,
        )
        self._events = MainWindowEventCoordinator(self._ctrl, host=self)
        self._initialize_close_state()
        self._reload_prompt_open = False
        self.remote_control_service: RemoteControlAdapter | None = None
        self._disposed = False
        self._delete_scheduled = False
        self._dispose_control: Callable[[], None] = lambda: None
        self._shutdown_application: QApplication | None = None
        self._control_disposed = False
        try:
            self._initialize_widgets()
        except Exception:
            # No workers can use a view whose construction has not returned.
            self.dispose()
            raise

    def _initialize_widgets(self) -> None:
        self.setWindowTitle("ZCU Qubit Measure — v2 GUI")
        self.resize(1280, 750)

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(4, 4, 4, 4)

        # --- toolbar ---
        self._toolbar = MainWindowToolbar(self, parent=self)
        main_layout.addLayout(self._toolbar.layout)

        # --- entry / point status bar ---
        main_layout.addLayout(self._build_context_bar())

        self._diagnostic_notice = DiagnosticNotice(
            self, dialog_presenter=self._dialog_presenter
        )
        main_layout.addWidget(self._diagnostic_notice)

        # --- tab widget ---
        self._tabs = self._build_experiment_tabs()
        # While no experiment tab is open, the area tells the user the next step.
        self._empty_hint = QLabel("")
        self._empty_hint.setObjectName("empty_tabs_hint")
        self._empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        set_foreground(self._empty_hint, secondary_colour(self))
        self._tab_area = QStackedWidget()
        self._tab_area.addWidget(self._empty_hint)
        self._tab_area.addWidget(self._tabs)
        main_layout.addWidget(self._tab_area, stretch=1)
        self._refresh_empty_hint()

        # --- status bar ---
        self._status_bar = self._build_status_bar()
        self.setStatusBar(self._status_bar)
        self._install_workflow_views()

        self._events.bind(self._ctrl.get_bus())
        self._control_indicator = ControlIndicator(self._ctrl.control_identity, self)
        self._status_bar.addPermanentWidget(self._control_indicator)
        self._dispose_control = self._ctrl.control_identity.watch(self._refresh_control)

        # Cleanup on destroy
        self.destroyed.connect(self._cleanup_bus_subscriptions)

    def _initialize_close_state(self) -> None:
        """Initialize cancellation, drain and decision guards for final teardown."""
        # Only final teardown permits the second closeEvent to pass straight through.
        self._closing = False
        self._close_prompt_open = False
        self._shutdown_requested = False
        self._programmatic_shutdown_requested = False
        self._post_shutdown_prompt_open = False
        self._draining_close = False
        self._drain_prompt_open = False
        self._pending_tab_closes: set[str] = set()

    def watch_application_shutdown(self, application: QApplication) -> None:
        """Retire this app's views on normal Qt exit, before adapter shutdown.

        The app composition calls this once on the owner thread before remote
        control starts. Retiring the window also disconnects this app signal.
        """
        if self._shutdown_application is not None or self._control_disposed:
            raise RuntimeError("window shutdown projection is already bound or retired")
        self._shutdown_application = application
        application.aboutToQuit.connect(self.dispose_control_watches)

    def dispose_control_watches(self) -> None:
        """Idempotently retire authority projections before owner-thread teardown.

        This only releases view watches; it does not cancel domain operations.
        Workflow cleanup failures propagate without retiring the window, so the
        caller can retry before scheduling Qt deletion.
        """
        if self._control_disposed:
            return
        self._workflow_tabs.dispose()
        self._diagnostic_notice.dispose()
        if self._results_browser is not None:
            self._results_browser.dispose()
        self._dispose_control()
        if self._shutdown_application is not None:
            self._shutdown_application.aboutToQuit.disconnect(
                self.dispose_control_watches
            )
            self._shutdown_application = None
        self._control_disposed = True

    def dispose(self) -> None:
        """Release view subscriptions and destroy this window and its children.

        Owner-thread only, after the caller has drained background work and run
        close callbacks/hardware cleanup. This does not perform domain shutdown
        or ask close-policy questions. It also works before show or after exec;
        targeted DeferredDelete delivery cannot rely on another event-loop turn.
        Cleanup failures propagate; retain the window and retry disposal.
        Completed workflow cleanup callbacks are not repeated on retry.
        Successful disposal is idempotent, including later deleteLater calls.
        """
        if self._disposed:
            return
        self.dispose_control_watches()
        for dialog in self.findChildren(RunLoadDialog):
            dialog.reject()
        self._cleanup_bus_subscriptions()
        self._dialog_registry.dispose()
        for tab in self._tab_widgets.values():
            tab.detach()
        self._tab_widgets.clear()
        remote = self.remote_control_service
        if remote is not None:
            remote.stop()
            self.remote_control_service = None
        self.deleteLater()
        QCoreApplication.sendPostedEvents(self, QEvent.Type.DeferredDelete)
        self._disposed = True

    def deleteLater(self) -> None:
        """Retire watches before scheduling deletion, including repeated calls."""
        if self._delete_scheduled:
            return
        self._delete_scheduled = True
        self._toolbar.dispose()
        self.dispose_control_watches()
        super().deleteLater()

    def _refresh_control(self, status: ControlStatus) -> None:
        self._control_indicator.set_status(status)
        self.set_writable(writable=status.holder == "gui")

    def set_writable(self, *, writable: bool) -> None:
        """Project Local write availability to this window and all mounted views."""
        self._writable = writable
        self._toolbar.set_writable(writable=writable)
        if self._results_browser is not None:
            self._results_browser.set_writable(writable=writable)
        self._workflow_tabs.set_writable(writable=writable)
        workflow_busy = any(s.busy for s in self._ctrl.workflow_control().tabs())
        self._dialog_registry.set_running(
            running=self._ctrl.tab_control.get_running_tab_id() is not None
            or workflow_busy
        )
        self._dialog_registry.set_writable(writable=writable)
        self._tabs.setTabsClosable(writable)
        self._tabs.setMovable(writable)
        for tab in self._tab_widgets.values():
            tab.set_writable(writable=writable and not workflow_busy)

    def _build_status_bar(self) -> QStatusBar:
        """Create the status bar and its selectable message label (``Ready``)."""
        status_bar = QStatusBar()
        # A label, not showMessage(): QStatusBar paints its own message text,
        # which users cannot select or copy.
        self._status_label = _StatusLabel("Ready")
        self._status_label.setWordWrap(True)
        self._status_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum
        )
        make_label_selectable(self._status_label)
        status_bar.addWidget(self._status_label, 1)
        return status_bar

    def _build_context_bar(self) -> QHBoxLayout:
        """Assemble the persistent entry/point controls."""
        ctx_bar = QHBoxLayout()
        ctx_bar.addWidget(QLabel("Entry:"))
        self._entry_label = QLabel("No entry open")
        make_label_selectable(self._entry_label)
        self._entry_label.setObjectName("current_entry")
        ctx_bar.addWidget(self._entry_label)
        ctx_bar.addWidget(QLabel("Point:"))
        self._point_label = QLabel("No point selected")
        make_label_selectable(self._point_label)
        self._point_label.setObjectName("current_point")
        ctx_bar.addWidget(self._point_label)
        ctx_bar.addStretch()
        return ctx_bar

    def _cleanup_bus_subscriptions(self, *_args: object) -> None:
        self._events.close()

    def add_tab_widget(self, tab_id: str, adapter_name: str) -> None:
        logger.info("_on_bus_tab_added: tab_id=%r adapter=%r", tab_id, adapter_name)
        if tab_id in self._tab_widgets:
            return

        # Construct the tab from the same immutable capabilities snapshot used
        # for its initial attach, so optional panes never need dynamic rebuilds.
        snapshot = self._ctrl.tab_control.get_tab_snapshot(tab_id)
        tab_label = adapter_name
        caps = snapshot.capabilities
        if caps is None:
            raise RuntimeError(
                f"render snapshot for tab {tab_id!r} has no capabilities"
            )
        tab_w = ExpTabWidget(
            tab_id, self._ctrl, caps, dialog_presenter=self._dialog_presenter
        )
        # Attach before currentChanged projects the displayed cfg diagnostic.
        tab_w.set_writable(
            writable=self._ctrl.control_identity.status().holder == "gui"
            and not any(s.busy for s in self._ctrl.workflow_control().tabs())
        )
        tab_w.attach(snapshot, self._tab_actions)
        self._tab_widgets[tab_id] = tab_w
        self._tabs.addTab(tab_w, tab_label)
        self._tabs.setCurrentWidget(tab_w)
        self._refresh_empty_hint()

        self._toolbar.set_new_tab_enabled(enabled=True)
        # A tab can be added while another tab is running. Project the current
        # State-owned running identity immediately instead of waiting for a new
        # lifecycle event.
        self._render_tab_header(
            tab_w,
            active=self._ctrl.tab_control.get_running_tab_id() == tab_id,
            run=snapshot.run,
        )

    def remove_tab_widget(self, tab_id: str) -> None:
        logger.info("_on_bus_tab_closed: tab_id=%r", tab_id)
        self._pending_tab_closes.discard(tab_id)
        tab_w = self._tab_widgets.pop(tab_id, None)
        if tab_w is not None:
            tab_w.detach()
            index = self._tabs.indexOf(tab_w)
            if index >= 0:
                self._tabs.removeTab(index)
            tab_w.deleteLater()
        self._refresh_empty_hint()

    def select_tab_widget(self, tab_id: str) -> None:
        self._tabs.setCurrentWidget(self._tab_widgets[tab_id])

    def select_tab_pane(
        self, tab_id: str, pane: Literal["run", "analysis", "post_analysis", "data"]
    ) -> None:
        """Follow an explicit command, including on the already active tab."""
        widget = self._tab_widgets[tab_id]
        widget.select_pane(pane)
        self._tabs.setCurrentWidget(widget)

    def has_tab_widget(self, tab_id: str) -> bool:
        return tab_id in self._tab_widgets

    def view_tab_ids(self) -> list[str]:
        return list(self._tab_widgets)

    def focus_run_result_panel(self, tab_id: str) -> None:
        tab_w = self._tab_widgets.get(tab_id)
        if tab_w is None:
            return
        snapshot = self._ctrl.tab_control.get_tab_snapshot(tab_id)
        assert snapshot.interaction is not None  # render snapshot fills live fields
        if snapshot.interaction.has_run_result:
            tab_w.focus_result_panel()

    # ------------------------------------------------------------------
    # ViewProtocol implementation
    # ------------------------------------------------------------------

    def refresh_tab_analyze_form(
        self, tab_id: str, snapshot: TabSnapshot | None = None
    ) -> None:
        tab_w = self._tab_widgets.get(tab_id)
        if tab_w is None:
            return
        current = snapshot or self._ctrl.tab_control.get_tab_snapshot(tab_id)
        assert current.interaction is not None  # render snapshot fills live fields
        assert current.capabilities is not None  # render snapshot fills live fields
        # Branch from declared capabilities and never touch absent controls.
        if current.capabilities.analysis is AnalysisMode.NONE:
            return
        if not current.interaction.has_run_result:
            tab_w.analyze_form.clear()
            return
        if current.analysis is None:
            raise RuntimeError("Run result has no initialized analyze parameters")
        tab_w.analyze_form.sync(current.analysis.params)

    def refresh_tab_post_analyze_form(
        self, tab_id: str, snapshot: TabSnapshot | None = None
    ) -> None:
        tab_w = self._tab_widgets.get(tab_id)
        if tab_w is None:
            return
        current = snapshot or self._ctrl.tab_control.get_tab_snapshot(tab_id)
        assert current.capabilities is not None  # render snapshot fills live fields
        # Branch from capabilities; never touch absent post controls.
        if not current.capabilities.post_analysis:
            return
        if current.post_analysis is None or current.post_analysis.params is None:
            tab_w.sync_post_analyze_params(None)
            return
        tab_w.sync_post_analyze_params(current.post_analysis.params)

    def refresh_tab_writeback(
        self, tab_id: str, snapshot: TabSnapshot | None = None
    ) -> None:
        tab_w = self._tab_widgets.get(tab_id)
        if tab_w is None:
            return
        current = snapshot or self._ctrl.tab_control.get_tab_snapshot(tab_id)
        assert current.analysis is not None
        assert current.post_analysis is not None
        assert current.capabilities is not None
        # Pane-qualified: only touch present panes.
        if current.capabilities.analysis is not AnalysisMode.NONE:
            tab_w.update_writeback_items(list(current.analysis.writeback_items))
        if current.capabilities.post_analysis:
            tab_w.update_post_writeback_items(
                list(current.post_analysis.writeback_items)
            )

    def refresh_tab_figure(
        self, tab_id: str, snapshot: TabSnapshot | None = None
    ) -> None:
        tab_w = self._tab_widgets.get(tab_id)
        if tab_w is None:
            return
        current = snapshot or self._ctrl.tab_control.get_tab_snapshot(tab_id)
        assert current.analysis is not None
        assert current.capabilities is not None
        if current.capabilities.analysis is AnalysisMode.NONE:
            return
        tab_w.show_analysis_figures(current.analysis.figures)

    def refresh_tab_post_figure(
        self, tab_id: str, snapshot: TabSnapshot | None = None
    ) -> None:
        tab_w = self._tab_widgets.get(tab_id)
        if tab_w is None:
            return
        current = snapshot or self._ctrl.tab_control.get_tab_snapshot(tab_id)
        assert current.post_analysis is not None
        assert current.capabilities is not None
        if not current.capabilities.post_analysis:
            return
        tab_w.show_post_analysis_figures(current.post_analysis.figures)

    def clear_tab_plot(self, tab_id: str) -> None:
        """Clear stale canvases after loading content with no analysis figure."""
        tab_w = self._tab_widgets.get(tab_id)
        if tab_w is not None:
            tab_w.clear_all_figures()

    def clear_tab_run_preview(self, tab_id: str) -> None:
        """Clear the Data preview for a failed Run whose canvases were released."""
        tab_w = self._tab_widgets.get(tab_id)
        if tab_w is not None:
            tab_w.clear_run_preview()

    def _render_tab_header(
        self, tab_w: ExpTabWidget, *, active: bool, run: RunPaneSnapshot | None
    ) -> None:
        """Project both Run activity and source through one tooltip writer."""
        index = self._tabs.indexOf(tab_w)
        if index < 0:
            return

        tab_bar = self._tabs.tabBar()
        assert tab_bar is not None
        header = tab_header_presentation(
            self._tabs.tabText(index), active=active, run=run, tab_identity=id(tab_w)
        )
        self._tabs.setTabText(index, header.caption)
        tab_bar.setTabTextColor(index, header.color)
        previous = tab_bar.tabToolTip(index)
        if previous == header.tooltip:
            return
        tab_bar.setTabToolTip(index, header.tooltip)

        if QToolTip.isVisible() and QToolTip.text() == previous:
            position = QCursor.pos()
            if (
                QApplication.widgetAt(position) is tab_bar
                and tab_bar.tabAt(tab_bar.mapFromGlobal(position)) == index
            ):
                QToolTip.showText(
                    position, header.tooltip, tab_bar, tab_bar.tabRect(index)
                )
            else:
                QToolTip.hideText()

    def refresh_run_lock(self, running_tab_id: str | None) -> None:
        logger.debug("refresh_run_lock: running_tab_id=%r", running_tab_id)
        workflow_busy = any(s.busy for s in self._ctrl.workflow_control().tabs())
        self._dialog_registry.set_running(
            running=running_tab_id is not None or workflow_busy
        )
        self._toolbar.set_new_tab_enabled(enabled=True)
        for tab_id, tab_w in self._tab_widgets.items():
            if self._ctrl.tab_control.has_tab(tab_id):
                snapshot = self._ctrl.tab_control.get_tab_snapshot(tab_id)
                self._render_tab_header(
                    tab_w, active=tab_id == running_tab_id, run=snapshot.run
                )
                tab_w.update_interaction_state(snapshot)
        # Progress no longer cleared here — ProgressService.discard_operation on
        # the run's terminal path drops the container and notifies the tab's
        # listener, which re-renders to empty.

    def refresh_tab_interaction(
        self, tab_id: str, snapshot: TabSnapshot | None = None
    ) -> None:
        tab_w = self._tab_widgets.get(tab_id)
        if tab_w is None or not self._ctrl.tab_control.has_tab(tab_id):
            return
        current = snapshot or self._ctrl.tab_control.get_tab_snapshot(tab_id)
        assert current.interaction is not None
        self._render_tab_header(
            tab_w, active=current.interaction.is_running, run=current.run
        )
        tab_w.update_interaction_state(current)

    def refresh_context_panel(self) -> None:
        """Project current entry and point without submitting source commands.

        Show the point name, "Global" for entry scope, or "No point selected".
        Refresh tab interaction state without changing titles or result panes.
        """
        entry = self._ctrl.context_control.get_entry_info()
        self._dialog_registry.refresh_fast_drag_storage()
        parameters = self._ctrl.get_session_env().parameters
        target = parameters.target if parameters is not None else None
        if entry is None:
            self._entry_label.setText("No entry open")
            set_foreground(self._entry_label, secondary_colour(self))
        else:
            self._entry_label.setText(entry.name)
            reset_foreground(self._entry_label)
        if target is not None:
            self._point_label.setText(
                target.point if target.point is not None else "Global"
            )
            reset_foreground(self._point_label)
        else:
            self._point_label.setText("No point selected")
            set_foreground(
                self._point_label,
                warning_colour(self) if entry else secondary_colour(self),
            )
        for tab_id, tab_w in self._tab_widgets.items():
            if self._ctrl.tab_control.has_tab(tab_id):
                tab_w.update_interaction_state(
                    self._ctrl.tab_control.get_tab_snapshot(tab_id)
                )
        self._refresh_empty_hint()

    def _refresh_empty_hint(self) -> None:
        if self._workflow_mode:
            self._tab_area.setCurrentWidget(self._workflow_tabs)
            return
        if self._tabs.count() > 0:
            self._tab_area.setCurrentWidget(self._tabs)
            return
        if self._ctrl.context_control.get_entry_info() is None:
            self._empty_hint.setText("Open or create an entry in Entry… to begin.")
        else:
            self._empty_hint.setText("Use New Tab to start an experiment.")
        self._tab_area.setCurrentWidget(self._empty_hint)

    def make_run_container(self, tab_id: str) -> Any:
        tab_w = self._tab_widgets.get(tab_id)
        if tab_w is None:
            return None
        return tab_w.prepare_run_container()

    def make_analysis_container(self, tab_id: str) -> Any:
        tab_w = self._tab_widgets.get(tab_id)
        if tab_w is None:
            return None
        return tab_w.prepare_analysis_container()

    def make_post_analysis_container(self, tab_id: str) -> Any:
        tab_w = self._tab_widgets.get(tab_id)
        if tab_w is None:
            return None
        return tab_w.prepare_post_container()

    def present_figures(
        self, tab_id: str, pane: str, figures: FigureCollection
    ) -> None:
        """Update named presentation on the owner; closed tabs are ignored."""
        tab_w = self._tab_widgets.get(tab_id)
        if tab_w is not None:
            tab_w.present_figures(pane, figures)

    def get_figure_container(self, tab_id: str, pane: str) -> Any:
        tab_w = self._tab_widgets.get(tab_id)
        if tab_w is None:
            return None
        if pane == "run":
            return tab_w.get_run_container()
        if pane == "analysis":
            return tab_w.get_analysis_container()
        if pane == "post_analysis":
            return tab_w.get_post_container()
        raise ValueError(f"unknown pane {pane!r}")

    def mount_interactive_analysis(
        self,
        tab_id: str,
        frontend_factory: Callable[[Any], Any],
    ) -> None:
        """Mount the plugin's Qt widget without owning its interaction policy."""
        from zcu_tools.gui.app.measure.ui.interactive_frontend import (
            InteractiveFrontend,
        )

        tab_w = self._tab_widgets.get(tab_id)
        if tab_w is None:
            raise FailedPreconditionError(f"interactive tab {tab_id!r} is not mounted")
        tab_w.prepare_analysis_container()
        widget = frontend_factory(self._ctrl)
        if not isinstance(widget, InteractiveFrontend):
            raise TypeError("interactive frontend must be an InteractiveFrontend")
        widget.set_read_only(read_only=not self._writable)
        try:
            tab_w.mount_interactive_widget(widget)
        except Exception:
            widget.teardown()
            widget.deleteLater()
            raise

    def interactive_presentation(self, tab_id: str) -> tuple[Figure, bool] | None:
        """Read the mounted frontend's figure and local preview metadata."""
        tab_w = self._tab_widgets.get(tab_id)
        widget = tab_w.interactive_frontend() if tab_w is not None else None
        if widget is None:
            return None
        return widget.figure, widget.preview_active

    def present_committed_interactive_frame(self, tab_id: str) -> None:
        """Let the mounted frontend publish its frame after a remote command."""
        tab_w = self._tab_widgets.get(tab_id)
        widget = tab_w.interactive_frontend() if tab_w is not None else None
        if widget is not None:
            widget.present_committed_frame()

    def discard_interactive_preview(self, tab_id: str) -> None:
        tab_w = self._tab_widgets.get(tab_id)
        widget = tab_w.interactive_frontend() if tab_w is not None else None
        if widget is not None:
            widget.cancel_preview()

    def unmount_interactive_analysis(
        self, tab_id: str, *, restore_result: bool = False
    ) -> None:
        """Stop subscriptions/timers, remove widget, optionally show committed figure."""
        from zcu_tools.gui.app.measure.ui.interactive_frontend import (
            InteractiveFrontend,
        )

        tab_w = self._tab_widgets.get(tab_id)
        if tab_w is None:
            return
        for widget in tab_w.findChildren(InteractiveFrontend):
            widget.teardown()
        tab_w.unmount_interactive_widgets(InteractiveFrontend)
        if restore_result:
            self.refresh_tab_figure(tab_id)

    def current_window_size(self) -> tuple[int, int]:
        """Return this caller-owned window's width and height on the Qt thread."""
        return self.width(), self.height()

    def resize_window(self, width: int, height: int) -> None:
        """Resize to positive Qt logical-pixel dimensions on the owner thread.

        Raises ValueError for nonpositive dimensions. Qt retains window ownership.
        """
        if width <= 0 or height <= 0:
            raise ValueError("Window dimensions must be positive")
        self.resize(width, height)

    def current_left_panel_width(self) -> int:
        """Return active-tab panel width in logical pixels on the Qt thread.

        Without an open tab use the remembered pure-layout width.
        """
        current = self._tabs.currentWidget()
        if isinstance(current, ExpTabWidget):
            return current.left_panel_width()
        return self._ctrl.get_left_panel_width()

    def notify_diagnostic(self, severity: str, title: str, message: str) -> None:
        """Render a diagnostic on the Qt owner thread (ADR-0068).

        Error severity uses an eight-second summary and full error log when the
        Remote holder is online, otherwise a manual non-modal report. Empty
        titles become Error. Other severities show message in the status bar.
        """
        if severity == "error":
            status = self._ctrl.control_identity.status()
            title = title or "Error"
            if status.holder.startswith("rpc:") and status.online:
                logger.error("%s\n%s", title, message)
                self._diagnostic_notice.present(title, message)
            else:
                self.show_error_dialog(title, message)
        else:
            self.show_status_message(message)

    def refresh_startup(self, payload: StartupChangedPayload) -> None:
        """Render owner-published script progress and failure, without losing tabs.

        payload includes final path/line diagnostics on error. Run availability
        follows the current startup lease; errors use a non-modal notification.
        Call on the Qt owner thread only.
        """
        self.refresh_run_lock(self._ctrl.tab_control.get_running_tab_id())
        self.show_status_message(payload.message)
        if payload.error is not None:
            self._dialog_presenter.critical(
                self, "Startup script failed", payload.error
            )

    def show_status_message(self, message: str) -> None:
        logger.info("status: %s", message)
        self._status_label.setText(message)
        self._status_label.setToolTip(message)

    def show_error_dialog(self, title: str, message: str) -> None:
        self._dialog_presenter.critical(self, title, message)

    # ------------------------------------------------------------------
    # Internal event handlers
    # ------------------------------------------------------------------

    def _build_experiment_tabs(self) -> QTabWidget:
        tabs = QTabWidget()
        tabs.setObjectName("experiment.tabs")
        configure_tab_bar(tabs)
        tab_bar = tabs.tabBar()
        assert tab_bar is not None
        tab_bar.tabMoved.connect(self._on_tab_moved)
        tabs.tabCloseRequested.connect(self._on_tab_close_requested)
        tabs.currentChanged.connect(self._on_current_tab_changed)
        return tabs

    def _install_workflow_views(self) -> None:
        self._workflow_tabs = self._build_workflow_tabs()
        self._workflow_tabs.synchronize()

    def _build_workflow_tabs(self) -> WorkflowTabs:
        tabs = WorkflowTabs(
            self._ctrl,
            self._show_workflows,
            self._refresh_workflow_lock,
            self._tab_area,
            dialog_presenter=self._dialog_presenter,
        )
        self._tab_area.addWidget(tabs)
        self._status_bar.addPermanentWidget(tabs.badge)
        return tabs

    def toggle_workflows(self) -> None:
        """Switch the visible tab family without changing either family's tabs."""
        self._workflow_mode = not self._workflow_mode
        self._toolbar.set_workflow_mode(workflow=self._workflow_mode)
        self._refresh_empty_hint()

    def _show_workflows(self) -> None:
        if not self._workflow_mode:
            self.toggle_workflows()

    def _refresh_workflow_lock(self) -> None:
        busy = any(s.busy for s in self._ctrl.workflow_control().tabs())
        if busy != self._workflow_busy:
            self._workflow_busy = busy
            for tab in self._tab_widgets.values():
                tab.set_writable(writable=self._writable and not busy)
        self._dialog_registry.set_running(
            running=self._ctrl.tab_control.get_running_tab_id() is not None or busy
        )

    def open_results_browser(self) -> None:
        """Show or raise the independent results window without changing session context."""
        if self._results_browser is None:
            try:
                self._results_browser = ResultsBrowserWindow(self._ctrl, self)
            except Exception as error:
                logger.exception("Cannot open results browser")
                self.show_error_dialog("Results browser failed", str(error))
                return
        self._results_browser.set_writable(writable=self._writable)
        self._results_browser.show()
        self._results_browser.raise_()
        self._results_browser.activateWindow()

    def list_adapter_names(self) -> list[str]:
        if self._workflow_mode:
            return list(self._ctrl.workflow_control().names())
        return self._ctrl.get_adapter_names()

    def create_tab(self, adapter_name: str) -> None:
        """Create a registered adapter tab using current global aliases.

        Unbound aliases permit creation with Invalid cfg. Role resolution
        failures are shown through the presenter; other failures propagate.
        """
        if self._workflow_mode:
            try:
                self._ctrl.workflow_control().open(adapter_name)
            except Exception as error:
                logger.exception("Cannot open workflow tab: %s", adapter_name)
                self.show_error_dialog("Cannot create workflow tab", str(error))
            return
        try:
            self._ctrl.tab_control.new_tab(adapter_name)
        except RoleResolutionError as exc:
            self.show_error_dialog("Cannot create tab", str(exc))

    def reload_experiments(self) -> None:
        if (
            self._reload_prompt_open
            or self._close_prompt_open
            or self._pending_tab_closes
            or self._shutdown_requested
            or self._closing
        ):
            return
        try:
            if self._ctrl.can_retry_experiment_reload():
                self._present_reload_report(self._ctrl.retry_experiment_reload())
                return
            preview = self._ctrl.prepare_experiment_reload()
        except Exception as exc:
            logger.exception("experiment reload preparation/retry failed")
            self.show_error_dialog("Experiment reload failed", str(exc))
            return
        names = "\n".join(name for _, name in preview.tabs)
        unsaved = sum(
            widget.has_unsaved_data() for widget in self._tab_widgets.values()
        )
        message = (
            f"Rebuild all {len(preview.tabs)} experiment tabs using the latest code?\n\n"
            "Only configuration and tab order are restored. Results, figures, analysis "
            "parameters and save-path overrides are discarded.\n"
            f"Tabs with unsaved measurement data: {unsaved}.\n\n{names}"
        )
        if preview.skipped_count:
            message += f"\n\nDiscard {preview.skipped_count} previously skipped tab configurations from RAM?"
        self._reload_prompt_open = True

        # tolerated: Reload presenter invokes Callable[[bool], None] positionally.
        def on_decision(confirmed: bool) -> None:  # noqa: FBT001
            self._reload_prompt_open = False
            if not confirmed or self._shutdown_requested or self._closing:
                return
            try:
                self._present_reload_report(self._ctrl.reload_experiments(preview))
            except Exception as exc:
                logger.exception("confirmed experiment reload failed")
                self.show_error_dialog("Experiment reload failed", str(exc))

        self._dialog_presenter.destructive_confirm(
            self,
            DestructiveConfirmation(
                title="Reload experiments",
                message=message,
                action_text="Discard Results and Reload",
                default=False,
            ),
            on_decision=on_decision,
        )

    def retry_skipped_experiment_tabs(self) -> None:
        if (
            self._reload_prompt_open
            or self._close_prompt_open
            or self._shutdown_requested
            or self._closing
        ):
            return
        try:
            self._present_reload_report(self._ctrl.retry_skipped_experiment_tabs())
        except Exception as exc:
            logger.exception("skipped-tab recovery failed")
            self.show_error_dialog("Tab recovery failed", str(exc))

    def _present_reload_report(self, report: ReloadReport) -> None:
        # Tabs mount while catalog switching still blocks admission. Reproject
        # only after the reload service has released that gate.
        for tab_id in self._tab_widgets:
            self.refresh_tab_interaction(tab_id)
        self._toolbar.set_reload_recovery(
            retry_catalog=self._ctrl.can_retry_experiment_reload(),
            skipped_count=self._ctrl.skipped_experiment_tab_count(),
        )
        active = self._ctrl.tab_control.get_active_tab_id()
        if active is not None and active in self._tab_widgets:
            self._tabs.setCurrentWidget(self._tab_widgets[active])
        if report.catalog_error:
            action = (
                "Restart is required; the RAM snapshot will be lost."
                if report.restart_required
                else "Fix the source and use Retry reload. Tab configurations remain in RAM."
            )
            self.show_error_dialog(
                "Experiment reload failed", f"{report.catalog_error}\n\n{action}"
            )
        elif report.rejected_tabs:
            issues = "\n".join(
                f"{item.subject}: {item.message}" for item in report.rejected_tabs
            )
            self.show_error_dialog("Some tabs were not restored", issues)
        else:
            self.show_status_message(f"Restored {report.restored_tabs} experiment tabs")

    def _on_tab_close_requested(self, index: int) -> None:
        if self._ctrl.control_identity.status().holder != "gui":
            return
        tab_w = self._tabs.widget(index)
        if not isinstance(tab_w, ExpTabWidget):
            return
        tab_id = tab_w.tab_id
        if (
            self._pending_tab_closes
            or self._close_prompt_open
            or self._shutdown_requested
            or self._closing
        ):
            return

        if not tab_w.has_unsaved_data():
            logger.info("_on_tab_close_requested: tab_id=%r", tab_id)
            self._ctrl.tab_control.close_tab(tab_id)
            return

        self._pending_tab_closes.add(tab_id)

        # tolerated: Tab-close presenter invokes Callable[[bool], None] positionally.
        def _on_decision(confirmed: bool) -> None:  # noqa: FBT001
            self._pending_tab_closes.discard(tab_id)
            if not confirmed or self._shutdown_requested or self._closing:
                return
            if self._tab_widgets.get(
                tab_id
            ) is tab_w and self._ctrl.tab_control.has_tab(tab_id):
                logger.info("_on_tab_close_requested confirmed: tab_id=%r", tab_id)
                self._ctrl.tab_control.close_tab(tab_id)

        self._dialog_presenter.destructive_confirm(
            self,
            DestructiveConfirmation(
                title="Unsaved measurement data",
                message="Measurement data in this tab has not been saved. Discard unsaved data and close tab?",
                action_text="Discard and Close",
                default=False,
            ),
            on_decision=_on_decision,
        )

    def _on_tab_moved(self, from_index: int, to_index: int) -> None:
        if self._ctrl.control_identity.status().holder != "gui":
            return
        logger.debug("_on_tab_moved: from=%d to=%d", from_index, to_index)
        tab_ids: list[str] = []
        for index in range(self._tabs.count()):
            widget = self._tabs.widget(index)
            if isinstance(widget, ExpTabWidget) and self._ctrl.tab_control.has_tab(
                widget.tab_id
            ):
                tab_ids.append(widget.tab_id)
        self._ctrl.tab_control.reorder_tabs(tab_ids)

    def _on_current_tab_changed(self, index: int) -> None:
        widget = self._tabs.widget(index)
        if not isinstance(widget, ExpTabWidget):
            return
        if not self._ctrl.tab_control.has_tab(widget.tab_id):
            return
        if self._ctrl.control_identity.status().holder == "gui":
            self._ctrl.tab_control.set_active_tab(widget.tab_id)

    def _resolve_tab_widget(self, tab_id: str, action: str) -> ExpTabWidget | None:
        """Look up the widget; log + bail if tab_id is unknown to the controller."""
        if not self._ctrl.tab_control.has_tab(tab_id):
            logger.warning("%s: unknown tab_id=%r — ignoring", action, tab_id)
            return None
        tab_w = self._tab_widgets.get(tab_id)
        if tab_w is None:
            logger.warning(
                "%s: tab_id=%r missing in view registry — ignoring", action, tab_id
            )
            return None
        return tab_w

    def run_or_stop_tab(self, tab_id: str) -> None:
        tab_w = self._resolve_tab_widget(tab_id, "run_or_stop_tab")
        if tab_w is None:
            return
        interaction = self._ctrl.tab_control.get_tab_snapshot(tab_id).interaction
        assert interaction is not None  # render snapshot fills live fields
        if interaction.is_running:
            logger.info("run_or_stop_tab: stop requested tab_id=%r", tab_id)
            if self._ctrl.control_identity.status().holder != "gui":
                self._ctrl.control_identity.reclaim_local()
            self._ctrl.run_analyze_control.cancel_run()
            return
        logger.info("run_or_stop_tab: run requested tab_id=%r", tab_id)
        reason = tab_w.cfg_invalid_reason()
        if reason is not None:
            msg = f"Config invalid: {reason}"
            logger.warning("run_or_stop_tab: blocked — %s", msg)
            return
        self._ctrl.run_analyze_control.start_run(tab_id)

    def analyze_tab(self, tab_id: str) -> None:
        logger.info("analyze_tab: tab_id=%r", tab_id)
        tab_w = self._resolve_tab_widget(tab_id, "analyze_tab")
        if tab_w is None:
            return
        self._ctrl.run_analyze_control.analyze(tab_id, tab_w.read_analyze_params())

    def _load_data_dialog_start_dir(self) -> str:
        return nearest_existing(self._ctrl.get_session_env().database_path)

    def load_tab_data_dialog(self, tab_id: str) -> None:
        logger.info("load_tab_data_dialog: tab_id=%r", tab_id)
        if (
            not self._writable
            or self._resolve_tab_widget(tab_id, "load_tab_data_dialog") is None
        ):
            return
        try:
            runs = self._ctrl.save_control.list_saved_runs()
        except Exception as exc:
            logger.exception("Native run listing failed: tab_id=%r", tab_id)
            self.show_error_dialog("Load data failed", str(exc))
            return
        dialog = RunLoadDialog(
            runs,
            initial_point=self._ctrl.get_session_env().active_label or "",
            initial_experiment=self._ctrl.tab_control.get_tab_snapshot(
                tab_id
            ).adapter_name,
            start_directory=self._load_data_dialog_start_dir(),
            parent=self,
        )
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            path = dialog.selected_path()
        finally:
            dialog.deleteLater()
        if path is None:
            raise RuntimeError("Accepted Load Data dialog did not select a path")
        try:
            outcome = self._ctrl.run_analyze_control.load_tab_result(tab_id, path)
        except LoadDataError as exc:
            logger.warning(
                "load_tab_data_dialog rejected data file: tab_id=%r path=%r reason=%s",
                tab_id,
                path,
                exc.reason_code,
            )
            self.show_error_dialog("Load data failed", str(exc))
            return
        except Exception as exc:
            logger.exception("load_tab_data_dialog failed: tab_id=%r", tab_id)
            self.show_error_dialog("Load data failed", str(exc))
            return
        self.show_status_message(f"Loaded data from {path}")
        if outcome.analysis_error is not None:
            self._dialog_presenter.warning(
                self,
                "Analysis preparation failed",
                f"Data loaded successfully. Analysis preparation failed: {outcome.analysis_error}",
            )

    def post_analyze_tab(self, tab_id: str) -> None:
        logger.info("post_analyze_tab: tab_id=%r", tab_id)
        tab_w = self._resolve_tab_widget(tab_id, "post_analyze_tab")
        if tab_w is None:
            return
        self._ctrl.run_analyze_control.start_post_analyze(
            tab_id, tab_w.read_post_analyze_params()
        )

    def apply_tab_writeback(
        self, tab_id: str, pane: WritebackPane = "analysis"
    ) -> None:
        """Apply this pane's draft, presenting failures without escaping Qt.

        An unknown tab is ignored. Guard/input refusals and unexpected Apply
        exceptions use the error presenter; unexpected failures are also logged
        with their traceback. A failed item stays selected and editable. Accepted
        evidence and any successful prefix remain under the writeback policy;
        this boundary neither rolls them back nor reports failure as success.
        """
        logger.info("apply_tab_writeback: tab_id=%r pane=%r", tab_id, pane)
        if not self._ctrl.tab_control.has_tab(tab_id):
            logger.warning("apply_tab_writeback: unknown tab_id=%r — ignoring", tab_id)
            return
        try:
            result = self._ctrl.writeback_control.apply_writeback_for_pane(tab_id, pane)
        except ExpectedError as error:
            self.show_error_dialog("Writeback failed", str(error))
            return
        except Exception as error:
            logger.exception("Writeback failed: tab_id=%r pane=%r", tab_id, pane)
            self.show_error_dialog("Writeback failed", str(error))
            return
        applied_ids = result.get("applied_ids", [])
        if applied_ids:
            self.show_status_message(f"Writeback applied: {', '.join(applied_ids)}")

    # -- centralized save dispatch (S2) --------------------------

    def _dispatch_artifact_save(
        self, tab_w: ExpTabWidget, save_call: Callable[[], object]
    ) -> None:
        """Present synchronous Save errors and refresh the committed output state."""
        try:
            save_call()
        except Exception as exc:
            logger.exception("Synchronous Save failed for tab %r", tab_w.tab_id)
            self.refresh_tab_interaction(tab_w.tab_id)
            self.show_error_dialog("Save failed", str(exc))
            return
        self.refresh_tab_interaction(tab_w.tab_id)

    def save_tab_data(self, tab_id: str) -> None:
        """Execute synchronous native data Save using the displayed annotation and GUI origin.

        Unknown tab IDs leave the UI unchanged. Guard/submission failures use
        the existing save feedback path; the Save report is complete on return.
        """
        logger.info("save_tab_data: tab_id=%r", tab_id)
        tab_w = self._resolve_tab_widget(tab_id, "save_tab_data")
        if tab_w is None:
            return
        comment = tab_w.get_comment()
        self._dispatch_artifact_save(
            tab_w,
            lambda: self._ctrl.save_control.save_data(
                tab_id, comment=comment, origin=CommandOrigin("gui")
            ),
        )

    def save_tab_artifact(self, tab_id: str, ref: ArtifactRef) -> None:
        """Submit every member of a declared artifact with GUI attribution."""
        tab_w = self._resolve_tab_widget(tab_id, "save_tab_artifact")
        if tab_w is None:
            return
        self._dispatch_artifact_save(
            tab_w,
            lambda: self._ctrl.save_control.save_artifacts(
                tab_id, artifacts=(ref,), origin=CommandOrigin("gui")
            ),
        )

    def save_tab_artifacts(self, tab_id: str) -> None:
        logger.info("save_tab_artifacts: tab_id=%r", tab_id)
        tab_w = self._resolve_tab_widget(tab_id, "save_tab_artifacts")
        if tab_w is None:
            return
        self._dispatch_artifact_save(
            tab_w,
            lambda: self._ctrl.save_control.save_artifacts(
                tab_id, comment=tab_w.get_comment(), origin=CommandOrigin("gui")
            ),
        )

    def handle_save_data_finished(self, payload: SaveDataFinishedPayload) -> None:
        tab_id = payload.tab_id
        self.refresh_tab_interaction(tab_id)

    # ------------------------------------------------------------------
    # Dialog API — single entry point shared by UI clicks and remote control
    # ------------------------------------------------------------------

    def open_dialog(self, name: DialogName) -> None:
        """Open the named non-modal dialog, or raise it if already open.

        Idempotent: a second ``open_dialog(name)`` while the dialog exists
        raises it if visible, or shows a hidden persistent instance.
        """
        self._dialog_registry.set_running(
            running=self._ctrl.tab_control.get_running_tab_id() is not None
            or any(s.busy for s in self._ctrl.workflow_control().tabs())
        )
        self._dialog_registry.open(name, writable=self._writable)

    def close_dialog(self, name: DialogName) -> None:
        """Close or hide the named dialog if it is currently open."""
        self._dialog_registry.close(name)

    def list_open_dialogs(self) -> list[DialogName]:
        """Return dialogs that are currently visible on screen."""
        return self._dialog_registry.visible_names()

    # ------------------------------------------------------------------
    # Remote view query helpers
    # ------------------------------------------------------------------

    def get_view_snapshot(self) -> ViewSnapshot:
        """Read visible labels, status and dialogs as a JSON-friendly ViewSnapshot.

        Entry and Point text comes directly from the persistent visible labels.
        tab_ids and active_tab_id are sourced from State via ctrl.tab_control
        rather than _tab_widgets, so ghost widget entries that have diverged from
        State never leak into the projection (ADR-0068 view = second SSOT reader).
        """
        # State.tabs is the single SSOT for which tabs exist.
        state_tab_ids: list[str] = self._ctrl.tab_control.list_tab_ids()
        state_tab_id_set = set(state_tab_ids)

        # Resolve the active tab through the widget hierarchy but only accept it
        # when the corresponding id is also known to State.
        active_id: str | None = None
        if self._tabs.count() > 0:
            current = self._tabs.currentWidget()
            for tid, tab_w in self._tab_widgets.items():
                if tab_w is current and tid in state_tab_id_set:
                    active_id = tid
                    break

        return {
            "active_tab_id": active_id,
            "tab_ids": state_tab_ids,
            "entry_label": self._entry_label.text(),
            "point_label": self._point_label.text(),
            "status": self._status_label.text(),
            "open_dialogs": [name.value for name in self.list_open_dialogs()],
        }

    def take_figure_screenshot_for_subtab(self, tab_id: str, subtab_id: str) -> bytes:
        """Render the pane's selected figure (run|analysis|post_analysis) for reading."""
        from zcu_tools.gui.app.measure.adapter import AnalysisMode
        from zcu_tools.gui.app.measure.figure_export import render_figure_reading_png

        tab_w = self._tab_widgets.get(tab_id)
        if tab_w is None:
            raise FailedPreconditionError(f"unknown tab_id: {tab_id!r}")
        if subtab_id not in {"run", "analysis", "post_analysis"}:
            raise FailedPreconditionError(f"invalid subtab_id {subtab_id!r}")
        if subtab_id == "run":
            fig = tab_w.get_current_figure_for_pane("run")
            if fig is None:
                raise FailedPreconditionError(
                    f"tab {tab_id!r} run pane has no figure yet"
                )
            return render_figure_reading_png(fig)
        snap = self._ctrl.tab_control.get_tab_snapshot(tab_id)
        if snap.capabilities is None:
            raise FailedPreconditionError("snapshot has no capabilities")
        if subtab_id == "analysis":
            if snap.capabilities.analysis is AnalysisMode.NONE:
                raise FailedPreconditionError(
                    f"tab {tab_id!r} does not support analysis"
                )
            fig = tab_w.get_current_figure_for_pane("analysis")
            if fig is None:
                raise FailedPreconditionError(
                    f"tab {tab_id!r} analysis has no selected figure yet"
                )
            return render_figure_reading_png(fig)
        # post_analysis
        if not snap.capabilities.post_analysis:
            raise FailedPreconditionError(
                f"tab {tab_id!r} does not support post_analysis"
            )
        fig = tab_w.get_current_figure_for_pane("post_analysis")
        if fig is None:
            raise FailedPreconditionError(
                f"tab {tab_id!r} post_analysis has no selected figure yet"
            )
        return render_figure_reading_png(fig)

    def take_dialog_screenshot(self, dialog_name: DialogName) -> bytes:
        """Grab a currently-open dialog and return raw PNG bytes."""
        return self._dialog_registry.take_screenshot(dialog_name)

    def take_window_screenshot(self) -> bytes:
        """Grab the WHOLE main window (client area + child widgets) as PNG bytes.

        ``self.grab()`` renders this QMainWindow and its child widgets, so it
        captures the client area using the same main-thread Qt path as
        take_dialog_screenshot.
        """
        from zcu_tools.gui.widgets import widget_to_png_bytes

        return widget_to_png_bytes(self, subject="main window")

    def request_shutdown(self) -> None:
        """Programmatic close (the app.shutdown RPC). Runs on the Qt main thread
        via the remote dispatch marshal. Does the same work as a user's
        window-close — cancel every live operation, wait for them to stop,
        persist session, tear down remote, quit — without the initial interactive
        confirmation. A background drain timeout still requires a local decision.
        An accepted request does not mean cleanup has completed.

        The remote adapter calls this only after its accepted reply reaches
        terminal send (success or failure). The deferred owner turn below avoids
        reentrant window close; it is not a socket delivery fence."""
        if self._closing:
            return
        self._programmatic_shutdown_requested = True
        if self._shutdown_requested:
            if self._post_shutdown_prompt_open:
                self._post_shutdown_prompt_open = False
                self._close_prompt_open = False
                QTimer.singleShot(0, self._perform_close)
            return
        self._close_prompt_open = False
        self._schedule_shutdown(self._perform_close)

    def _current_close_risks(self) -> tuple[bool, int]:
        has_unsaved = any(tab.has_unsaved_data() for tab in self._tab_widgets.values())
        return has_unsaved, self._ctrl.active_operation_count()

    def _schedule_shutdown(self, on_closed: Callable[[], None]) -> None:
        if self._closing or self._shutdown_requested:
            return
        self._shutdown_requested = True

        def _begin_shutdown() -> None:
            try:
                self._ctrl.begin_shutdown(on_closed)
            except Exception:
                self._shutdown_requested = False
                self._programmatic_shutdown_requested = False
                raise

        QTimer.singleShot(0, _begin_shutdown)

    def _finish_user_shutdown(self, *, unsaved_warning_accepted: bool) -> None:
        """Recheck data after cancelled operations settle, then close or ask again."""
        if self._programmatic_shutdown_requested:
            self._perform_close()
            return

        has_unsaved, _active = self._current_close_risks()
        if unsaved_warning_accepted or not has_unsaved:
            self._perform_close()
            return

        self._close_prompt_open = True
        self._post_shutdown_prompt_open = True

        # tolerated: Final-unsaved callback implements positional Callable[[bool], None].
        def _on_decision(confirmed: bool) -> None:  # noqa: FBT001
            self._close_prompt_open = False
            self._post_shutdown_prompt_open = False
            if self._programmatic_shutdown_requested or self._closing:
                return
            if confirmed:
                self._perform_close()
                return
            self._ctrl.abort_shutdown()
            self._shutdown_requested = False

        self._dialog_presenter.destructive_confirm(
            self,
            DestructiveConfirmation(
                title="Unsaved measurement data",
                message="An operation completed with unsaved measurement data while the app "
                "was closing. Discard unsaved data and close?",
                action_text="Discard and Close",
                default=False,
            ),
            on_decision=_on_decision,
        )

    def _present_app_close_confirmation(
        self, *, has_unsaved: bool, active: int
    ) -> None:
        self._close_prompt_open = True

        # tolerated: Both app-close presenters call Callable[[bool], None] positionally.
        def _on_decision(confirmed: bool) -> None:  # noqa: FBT001
            if not confirmed or self._shutdown_requested or self._closing:
                self._close_prompt_open = False
                return

            current_unsaved, current_active = self._current_close_risks()
            uncovered_unsaved = current_unsaved and not has_unsaved
            uncovered_active = current_active > 0 and active == 0
            if uncovered_unsaved or uncovered_active:
                self._present_app_close_confirmation(
                    has_unsaved=current_unsaved, active=current_active
                )
                return

            self._close_prompt_open = False
            self._schedule_shutdown(
                lambda: self._finish_user_shutdown(unsaved_warning_accepted=has_unsaved)
            )

        if has_unsaved and active > 0:
            self._dialog_presenter.destructive_confirm(
                self,
                DestructiveConfirmation(
                    title="Unsaved data and operations in progress",
                    message=f"There is unsaved measurement data and {active} operation(s) "
                    "in progress. Discard unsaved data, cancel active operation(s), "
                    "and close?",
                    action_text="Discard and Close",
                    default=False,
                ),
                on_decision=_on_decision,
            )
        elif has_unsaved:
            self._dialog_presenter.destructive_confirm(
                self,
                DestructiveConfirmation(
                    title="Unsaved measurement data",
                    message="There is unsaved measurement data. Discard unsaved data and close?",
                    action_text="Discard and Close",
                    default=False,
                ),
                on_decision=_on_decision,
            )
        else:
            self._dialog_presenter.confirm_async(
                self,
                "Operations in progress",
                f"Cancel {active} operation(s) in progress and close once they stop?",
                on_decision=_on_decision,
                default=False,
            )

    def _perform_close(self, a0: QCloseEvent | None = None) -> None:
        """Drain accepted background work before any irreversible View teardown."""
        if self._closing or self._draining_close or self._drain_prompt_open:
            return
        self._draining_close = True
        try:
            self._ctrl.finish_close()
        except TimeoutError:
            self._present_drain_timeout()
            return
        finally:
            self._draining_close = False
        self._teardown(a0)

    def _present_drain_timeout(self) -> None:
        """Keep the View and remote alive until a retry or explicit force choice."""
        self._drain_prompt_open = True

        self._dialog_presenter.destructive_confirm(
            self,
            DestructiveConfirmation(
                title="背景工作仍在執行",
                message="背景工作仍在執行。再等一下會重試收尾；強制關閉可能讓晚到的 callback "
                "觸及已釋放的視窗，並不代表儀器已斷線或 RF 已關閉。",
                action_text="強制關閉",
                cancel_text="再等一下",
            ),
            on_decision=lambda force: self._on_drain_decision(force=force),
        )

    def _on_drain_decision(self, *, force: bool) -> None:
        """Schedule the explicit force choice, or retry without recursive draining."""
        if not self._drain_prompt_open or self._closing:
            return
        self._drain_prompt_open = False
        QTimer.singleShot(0, self._teardown if force else self._perform_close)

    def _teardown(self, a0: QCloseEvent | None = None) -> None:
        """Persist and release the View after drain, or an explicit unsafe force."""
        if self._closing:
            return
        self._closing = True
        self.dispose_control_watches()
        # A nested Load exec/chooser may still be running during RPC shutdown.
        # Finish its input interaction before deleting the window's children.
        for dialog in self.findChildren(RunLoadDialog):
            dialog.reject()
        self._cleanup_bus_subscriptions()
        self._ctrl.persist_all()
        # The application marks the plot host shutting down on aboutToQuit,
        # not when one window closes while the Qt event loop remains available.
        # Tear down remote control before the Qt main loop exits so any in-flight
        # RPC sees a clean shutdown (timeout / EPIPE) rather than a dead Controller.
        remote = getattr(self, "remote_control_service", None)
        if remote is not None:
            remote.stop()
            self.remote_control_service = None
        if a0 is not None:
            super().closeEvent(a0)
        else:
            self.close()

    def _present_remote_close_confirmation(self) -> None:
        holder = self._ctrl.control_identity.status().holder.removeprefix("rpc:")
        self._close_prompt_open = True

        self._dialog_presenter.confirm_async(
            self,
            "Remote control",
            f"{holder} holds remote control. Close the application?",
            on_decision=lambda confirmed: self._on_remote_close_decision(
                confirmed=confirmed
            ),
            default=False,
        )

    def _on_remote_close_decision(self, *, confirmed: bool) -> None:
        self._close_prompt_open = False
        if not confirmed or self._shutdown_requested or self._closing:
            return
        has_unsaved, active = self._current_close_risks()
        if has_unsaved or active:
            self._present_app_close_confirmation(has_unsaved=has_unsaved, active=active)
        else:
            self._schedule_shutdown(
                lambda: self._finish_user_shutdown(unsaved_warning_accepted=False)
            )

    def closeEvent(self, a0: QCloseEvent | None) -> None:
        # Second pass: _perform_close → self.close() re-enters here once teardown
        # has begun; accept it straight through.
        if self._closing:
            if a0 is not None:
                super().closeEvent(a0)
            return

        if a0 is not None:
            a0.ignore()

        if (
            self._close_prompt_open
            or self._shutdown_requested
            or self._pending_tab_closes
        ):
            return

        has_unsaved, active = self._current_close_risks()
        if self._ctrl.control_identity.status().holder != "gui":
            self._present_remote_close_confirmation()
            return

        if not has_unsaved and active == 0:
            self._schedule_shutdown(
                lambda: self._finish_user_shutdown(unsaved_warning_accepted=False)
            )
            return

        self._present_app_close_confirmation(has_unsaved=has_unsaved, active=active)
