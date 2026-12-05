# tolerated(file-size): Services and control facets own domain work. This owner
# keeps app composition, diagnostic/render-host wiring, the application facade,
# and drain -> script callbacks -> hardware close ordering together. Another
# facade/mixin or moving view protocols would hide no new behavior and only
# scatter the same composition contract.

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict

from pydantic import JsonValue
from pydantic_core import PydanticCustomError

from zcu_tools.cfg_model import Template, TemplateDef
from zcu_tools.gui.app.measure.catalog import ExperimentCatalogLoader
from zcu_tools.gui.app.measure.events.startup import STARTUP_ORIGIN
from zcu_tools.gui.app.measure.services.experiment_reload import (
    ReloadPreview,
    ReloadReport,
)
from zcu_tools.gui.control_identity import ControlIdentity
from zcu_tools.gui.event_bus import BaseEventBus as EventBus
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.form import (
    FormCommandError,
    FormErrors,
    FormInputRejected,
    FormPathError,
    FormWritePath,
    StructureError,
)
from zcu_tools.gui.plotting import FigureContainer
from zcu_tools.gui.session.aliases import scalar_alias_bindings
from zcu_tools.gui.session.events import (
    DeviceOperationFinishedPayload,
    DeviceSetupFinishedPayload,
    GatePresence,
)
from zcu_tools.gui.session.library_entry import (
    LibraryEntryInvalid,
    LibraryKind,
    ModuleEntryForm,
    WaveformEntryForm,
    new_library_entry,
    open_library_entry,
)
from zcu_tools.gui.session.ports import BackgroundError
from zcu_tools.gui.session.services.connection import (
    ConnectRequest,
    SoCConnectionService,
)
from zcu_tools.resources.context.library import library_key_kind

from .adapter import AdapterGuide, SessionEnv
from .adapter.hooks import InteractiveFrontendEnv
from .events.completion import (
    AnalyzeFailedPayload,
    SaveArtifactsFinishedPayload,
    SaveDataFinishedPayload,
)
from .events.run import RunFinishedPayload
from .events.tab import (
    TabContentChangedPayload,
    TabContentFact,
    TabInteractionChangedPayload,
    TabInteractionFact,
)
from .registry import ExperimentResolution, Registry
from .remote.dialogs import DialogName
from .services import (
    AdmissionDecision,
    AppPersistedState,
    PersistenceError,
    TabAction,
    build_app_services,
)
from .services.results_index import ResultsIndex, scan_results
from .services.results_index_owner import ResultsScanState
from .state import State

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from zcu_tools.device.base import BaseDevice, BaseDeviceInfo
    from zcu_tools.experiment.artifacts import SaveReport
    from zcu_tools.gui.session.adapters.file_watcher import FileWatcher
    from zcu_tools.gui.session.adapters.qt_shutdown_driver import QtShutdownDriver
    from zcu_tools.gui.session.arb_waveform import ArbWaveformPort
    from zcu_tools.gui.session.context_control import ContextControlPort
    from zcu_tools.gui.session.device_control import DeviceControlPort
    from zcu_tools.gui.session.entry_control import EntryControlPort
    from zcu_tools.gui.session.persistence import SingleFileCaretaker
    from zcu_tools.gui.session.ports import (
        DeviceRegistryPort,
        DriverFactoryPort,
        OwnerScheduler,
        ProgressTransport,
    )
    from zcu_tools.gui.session.predictor_control import PredictorControlPort
    from zcu_tools.gui.session.progress_control import ProgressControlPort
    from zcu_tools.gui.session.services.build import SessionServices
    from zcu_tools.gui.session.soc_control import SocControlPort
    from zcu_tools.plotting.figures import FigureCollection

    from .artifacts import SaveControlPort
    from .services import AppServices
    from .services.operation_control import OperationControlPort
    from .services.run_analyze_control import RunAnalyzeControlPort
    from .services.tab_control import TabControlPort
    from .services.tab_form import TabFormResources
    from .services.workflow_control import WorkflowControlFacet
    from .writeback import WritebackControlPort


logger = logging.getLogger(__name__)


class TemplateMetadata(TypedDict):
    """Discovery fields: unique role_id, dropdown label, family and name suggestion.

    item_kind is module or waveform. default_name is an authored suggestion,
    potentially containing component placeholders, or empty for no suggestion.
    """

    role_id: str
    label: str
    item_kind: LibraryKind
    default_name: str


# A View has two distinct down-channels from the Controller (ADR-0068):
#   - diagnostics (error / info) — fanned out to *every* attached View;
#   - render help (pbar / live container) — pulled from the *one* View that has
#     a real canvas.
# So the interface splits by channel, not lumped into a single "View".
# Render/snapshot/dialog *queries* are pulled by the RemoteControlAdapter
# through its own ``render_view`` (see RenderView), not by the Controller.

Severity = Literal["error", "info"]


class DiagnosticSink(Protocol):
    """A View that can receive a Controller diagnostic (error / info).

    Fanned out to every attached sink. Each View renders it its own way — the
    Qt window pops a dialog (error) or status bar (info); the remote adapter
    enqueues a diagnostic line. Diagnostics never go through EventBus (a channel
    that reports a fault must not be the faulty channel — ADR-0068).
    """

    def notify_diagnostic(
        self, severity: Severity, title: str, message: str
    ) -> None: ...


class RenderHost(Protocol):
    """Canvas-bearing View for run/analyze figure routing (ADR-0067).

    Each (tab_id, subtab) pane owns a stable FigureContainer for its lifetime (S2).
    The worker captures the pane's container at start; switching the visible pane
    does not change the routing target. Save/Guide have no container (placeholder).
    """

    def present_figures(
        self, tab_id: str, pane: str, figures: FigureCollection
    ) -> None:
        """Borrow original names on the Qt owner after attachment; errors propagate.

        Presentation references end at clear/replacement; Figures remain owned
        by their operation. A closed tab is a no-op.
        """
        ...

    def make_run_container(self, tab_id: str) -> FigureContainer | None:
        """Run pane FigureContainer (live plot, view-only)."""
        ...

    def make_analysis_container(self, tab_id: str) -> FigureContainer | None:
        """Analysis pane FigureContainer (canonical)."""
        ...

    def make_post_analysis_container(self, tab_id: str) -> FigureContainer | None:
        """Post-Analysis pane FigureContainer (canonical)."""
        ...

    def get_figure_container(self, tab_id: str, pane: str) -> FigureContainer | None:
        """Pane-aware container access (pane in run|analysis|post_analysis)."""
        ...

    def mount_interactive_analysis(
        self,
        tab_id: str,
        frontend_factory: Callable[[InteractiveFrontendEnv], object],
    ) -> None:
        """Mount one plugin frontend; the service retains its committed session."""
        ...

    def unmount_interactive_analysis(
        self, tab_id: str, *, restore_result: bool = False
    ) -> None:
        """Remove the plugin widget; completed analysis may restore its figure."""
        ...

    def interactive_presentation(self, tab_id: str) -> tuple[Figure, bool] | None: ...
    def discard_interactive_preview(self, tab_id: str) -> None: ...

    # Pure Qt appearance is captured from the View at layout flush time.
    def current_left_panel_width(self) -> int: ...

    def current_window_size(self) -> tuple[int, int]:
        """Return current width and height in Qt logical pixels on the owner thread."""
        ...

    def resize_window(self, width: int, height: int) -> None:
        """Resize the caller-owned window to positive logical-pixel dimensions."""
        ...


class ViewSnapshot(TypedDict):
    """Visible measure-window facts exposed to remote readers.

    active_tab_id is the focused State-owned tab ID, or None.
    tab_ids lists State-owned IDs in State order, excluding ghost widgets.
    entry_label is the visible entry name, or "No entry open".
    point_label is the visible DocumentSetRef label, "Draft (in-memory)", or
    "No point selected". It never derives from component focus.
    status is the visible status-bar text.
    open_dialogs lists the named dialogs currently open, using wire names.
    """

    active_tab_id: str | None
    tab_ids: list[str]
    entry_label: str
    point_label: str
    status: str
    open_dialogs: list[str]


class RenderView(Protocol):
    """View reads and explicit presentation commands for RemoteControlAdapter.

    Held by the adapter, not the Controller. Domain completion events do not
    select panes; agent follow uses the explicit selection command.
    """

    def select_tab_pane(
        self, tab_id: str, pane: Literal["run", "analysis", "post_analysis", "data"]
    ) -> None: ...

    def get_view_snapshot(self) -> ViewSnapshot:
        """Read visible entry/point and State-owned tab facts without mutation."""
        ...

    def interactive_presentation(self, tab_id: str) -> tuple[Figure, bool] | None:
        """Read an active frontend's figure and preview flag, if mounted."""
        ...

    def present_committed_interactive_frame(self, tab_id: str) -> None:
        """Publish the opted-in frontend's frame after an owner-thread command."""
        ...

    def take_figure_screenshot_for_subtab(self, tab_id: str, subtab_id: str) -> bytes:
        """Pane-qualified figure screenshot (run|analysis|post_analysis).

        Run reads the live FigureContainer (view-only); analysis/post read
        canonical State figures. Explicit subtab routing avoids visible-tab
        inference.
        """
        ...

    def take_dialog_screenshot(self, dialog_name: DialogName) -> bytes:
        """Grab the visible named window without focusing it; fail if not visible."""
        ...

    def take_window_screenshot(self) -> bytes: ...
    def open_dialog(self, name: DialogName) -> None:
        """Show or focus the named non-modal window under current host policy."""
        ...

    def close_dialog(self, name: DialogName) -> None: ...

    def list_open_dialogs(self) -> list[DialogName]:
        """List the named windows currently visible in Qt."""
        ...

    def request_shutdown(self) -> None: ...


class ViewProtocol(DiagnosticSink, RenderHost, RenderView, Protocol):
    """A full Qt View (``MainWindow``) implements all three channels."""


def _save_summary(report: SaveReport) -> str:
    """One status line per Save: file counts and run id; paths stay in the Data tab."""
    total = len(report.outputs)
    failed = sum(item.status == "failed" for item in report.outputs)
    if failed:
        return (
            f"Saved {total - failed} of {total} files; {failed} failed "
            f"for run {report.run_id}"
        )
    return f"Saved {total} files for run {report.run_id}"


class Controller:
    """Façade for the GUI application. Delegates to domain services.

    Shared entry, context / inspect, and value-source consumers use their own
    control facets instead of this facade.
    """

    # tolerated: View/state wiring and storage, reload, predictor and device injections have distinct owners; no shared input bundle.
    def __init__(  # noqa: PLR0913
        self,
        state: State,
        registry: Registry,
        view: ViewProtocol | None,
        bus: EventBus,
        progress_transport: ProgressTransport | None = None,
        project_root: str | None = None,
        catalog_loader: ExperimentCatalogLoader | None = None,
        owner_scheduler: OwnerScheduler | None = None,
        *,
        device_registry: DeviceRegistryPort | None = None,
        driver_factory: DriverFactoryPort | None = None,
    ) -> None:
        """Compose services for state/registry with an optional view and adapters.

        driver_factory creates device drivers; None selects the real hardware
        factory. Tests may inject a hardware-free constructor. device_registry
        supplies registered drivers, which close_hardware eventually closes.

        Aliases are file-backed. Startup scripts open an entry, then call
        ctx.context.apply_alias_rows to initialize global aliases, or pass the focused point label.
        """
        self.control_identity = ControlIdentity()
        self._state = state
        # Base directory the default per-qubit result/database paths are anchored
        # under. The entry script injects the repo root (Path(__file__).parent...)
        # so a .bat launcher that cd's into scripts/ does not scope defaults under
        # scripts/. None falls back to cwd — fine for tests / direct `python -m`
        # runs from the repo root, where cwd already IS the repo root.
        import os

        self._project_root = project_root if project_root is not None else os.getcwd()
        # Views attached as diagnostic sinks (fan-out target). A full Qt View is
        # also the single RenderHost (run/analyze Qt artefacts). The remote
        # adapter is a diagnostic-only View — it holds its own RenderView.
        self._diag_sinks: list[DiagnosticSink] = []
        self._render_host: RenderHost | None = None
        if view is not None:
            self.add_view(view)
        self._bus = bus
        self._registry = registry

        # Construct and wire every domain service into an immutable bundle, then
        # alias them onto self for the façade's call sites.
        # The progress transport is the Qt marshal (a driven adapter). Default to
        # the Qt one so GUI/agent processes (which run a Qt event loop) work
        # without the entry point wiring it; tests inject a synchronous fake.
        transport = progress_transport
        if transport is None:
            from zcu_tools.gui.session.adapters.qt_progress_transport import (
                QtProgressTransport,
            )

            transport = QtProgressTransport()
        if owner_scheduler is None:
            from zcu_tools.gui.session.adapters.qt_owner_scheduler import (
                QtOwnerScheduler,
            )

            owner_scheduler = QtOwnerScheduler()
        self.owner_scheduler = owner_scheduler
        services = build_app_services(
            state=state,
            bus=bus,
            registry=registry,
            progress_transport=transport,
            resource_versions=self.resources_versions,
            render_host=lambda: self._render_host,
            owner_scheduler=owner_scheduler,
            project_root=self._project_root,
            catalog_loader=catalog_loader,
            device_registry=device_registry,
            driver_factory=driver_factory,
        )
        self._bind_services(services)
        # App-level PersistenceCaretaker, injected by runtime behavior via
        # attach_caretaker (None in bare-Controller tests that don't exercise
        # persistence).
        self._caretaker: SingleFileCaretaker[AppPersistedState, None] | None = None
        # Lazily built on first begin_shutdown so the Controller stays importable
        # without a Qt event loop (tests construct a bare Controller). The driver
        # is a Qt adapter owning the QTimer that pumps the Qt-free coordinator.
        self._shutdown_driver: QtShutdownDriver | None = None
        self._file_watcher: FileWatcher | None = None
        self._stop_file_authority_watch: Callable[[], None] | None = None
        self._hardware_close_attempted = False
        bus.subscribe(RunFinishedPayload, self._on_run_finished)
        bus.subscribe(TabInteractionChangedPayload, self._on_tab_interaction_changed)
        bus.subscribe(AnalyzeFailedPayload, self._on_analyze_failed)
        bus.subscribe(SaveDataFinishedPayload, self._on_save_data_finished)
        bus.subscribe(SaveArtifactsFinishedPayload, self._on_save_artifacts_finished)
        bus.subscribe(DeviceSetupFinishedPayload, self._on_device_setup_finished)
        bus.subscribe(
            DeviceOperationFinishedPayload, self._on_device_operation_finished
        )

    def _bind_services(self, services: AppServices) -> None:
        """Retain the bundle and name the service instances used by the facade."""
        self._services = services
        self._operation_gate = services.operation_gate
        self._operation_control = services.operation_control
        self._operation_handles = services.handles
        # ADR-0066: cross-thread interaction now uses per-op OperationChannel;
        # FeedbackInbox and set_feedback_inbox are removed.
        self._background_svc = services.background
        self._progress_svc = services.session.progress
        self._guard_svc = services.guard
        self._dev_svc = services.session.device
        self._device_control = services.session.device_control
        self._soc_svc: SoCConnectionService = services.session.soc_connection
        self._predictor_control = services.session.predictor_control
        self._progress_control = services.session.progress_control
        self._ctx_svc = services.session.context
        self._context_control = services.session.context_control
        self._entry_control = services.session.entry_control
        self._soc_control = services.session.soc_control
        self._tab_forms = services.tab_forms
        self._tab_svc = services.tab
        self._tab_control = services.tab_control
        self._run_analyze_control = services.run_analyze_control
        self._load_svc = services.load
        self._run_svc = services.run
        self._analyze_svc = services.analyze
        self._post_analyze_svc = services.post_analyze
        self._save_svc = services.save
        self._save_control = services.save_control
        self._writeback_svc = services.writeback
        self._writeback_control = services.writeback_control
        self._workspace_svc = services.workspace
        self._settings_svc = services.session.settings
        self._arb_waveform_svc = services.session.arb_waveform

    def add_view(self, view: ViewProtocol) -> None:
        """Attach a full Qt View. It is a diagnostic sink (fan-out target) and
        the single RenderHost / RenderView (run/analyze Qt artefacts + pure-read
        render queries). Attaching a second replaces the render role (last
        writer wins); diagnostic sinks accumulate."""
        if view not in self._diag_sinks:
            self._diag_sinks.append(view)
        self._render_host = view

    def add_diagnostic_sink(self, sink: DiagnosticSink) -> None:
        """Attach a diagnostic-only View (e.g. the remote adapter): it receives
        error/info fan-out but is not a RenderHost."""
        if sink not in self._diag_sinks:
            self._diag_sinks.append(sink)

    def remove_diagnostic_sink(self, sink: DiagnosticSink) -> None:
        if sink in self._diag_sinks:
            self._diag_sinks.remove(sink)

    def _notify(self, severity: Severity, title: str, message: str) -> None:
        """Fan a diagnostic out to every attached View (ADR-0068). Never via
        EventBus — diagnostics must not depend on the channel they report on."""
        for sink in list(self._diag_sinks):
            sink.notify_diagnostic(severity, title, message)

    def _info(self, message: str) -> None:
        """Transient status diagnostic (no title) — Qt status bar / wire line."""
        self._notify("info", "", message)

    def _report_persistence_error(self, title: str, error: Exception) -> None:
        self._notify("error", title, str(error))

    def _on_run_finished(self, payload: RunFinishedPayload) -> None:
        if payload.outcome == "failed":
            self._notify("error", "Run failed", payload.error_message or "Run failed")
            return
        tab_id = payload.tab_id
        if (
            payload.outcome == "cancelled"
            and self._state.get_tab(tab_id).run.result is None
        ):
            return
        preparation = self._tab_svc.prepare_result_analysis(tab_id)
        self._bus.emit(
            TabContentChangedPayload(
                tab_id=tab_id,
                fact=TabContentFact.RUN_RESULT_COMMITTED,
            )
        )
        if preparation.error is not None:
            self._notify(
                "error",
                "Analysis preparation failed",
                f"Run result retained. Analysis preparation failed: {preparation.error}",
            )

    def _on_analyze_finished(self, tab_id: str) -> None:
        # A fresh primary analyze result seeds the post-analysis params (mirrors
        # how a finished run seeds the analyze params). Only adapters declaring
        # post_analysis are routed there; the base get_post_analyze_params is a
        # Fast-Fail guard. The primary result is already in State (AnalyzeService).
        if self._state.get_tab(tab_id).adapter.capabilities.post_analysis:
            self._tab_svc.initialize_tab_post_analyze_params(tab_id)
        self._bus.emit(
            TabContentChangedPayload(
                tab_id=tab_id,
                fact=TabContentFact.PRIMARY_ANALYSIS_COMMITTED,
            )
        )

    def _on_post_analyze_finished(self, tab_id: str) -> None:
        # The post result + figure are already in State (PostAnalyzeService);
        # emit the content event so the View refreshes the Post sub-tab.
        self._bus.emit(
            TabContentChangedPayload(
                tab_id=tab_id,
                fact=TabContentFact.POST_ANALYSIS_COMMITTED,
            )
        )

    def _on_tab_interaction_changed(
        self, payload: TabInteractionChangedPayload
    ) -> None:
        if payload.fact is TabInteractionFact.PRIMARY_ANALYZE_SUCCEEDED:
            self._on_analyze_finished(payload.tab_id)
        elif payload.fact is TabInteractionFact.POST_ANALYZE_SUCCEEDED:
            self._on_post_analyze_finished(payload.tab_id)

    def _on_analyze_failed(self, payload: AnalyzeFailedPayload) -> None:
        title = (
            "Analyze failed" if payload.stage == "primary" else "Post-analysis failed"
        )
        self._notify("error", title, payload.error_message)

    def _on_save_artifacts_finished(
        self, outcome: SaveArtifactsFinishedPayload
    ) -> None:
        if outcome.report is not None:
            self._info(_save_summary(outcome.report))
        if outcome.error is not None:
            detail = ""
            if outcome.report is not None:
                detail = "\n".join(
                    f"{item.output.path}: {item.status}"
                    + (f" ({item.error})" if item.error is not None else "")
                    for item in outcome.report.outputs
                )
            self._notify("error", "Save failed", detail or outcome.error)

    def _on_save_data_finished(self, outcome: SaveDataFinishedPayload) -> None:
        if outcome.report is not None:
            self._info(_save_summary(outcome.report))
        if outcome.error is not None:
            self._notify("error", "Save data failed", outcome.error)

    def _on_device_setup_finished(self, payload: DeviceSetupFinishedPayload) -> None:
        if payload.outcome == "finished":
            self._info(f"Device setup completed: {payload.name}")
        elif payload.outcome == "cancelled":
            self._info(f"Device setup cancelled: {payload.name}")
        else:
            self._notify(
                "error",
                f"Device setup failed: {payload.name}",
                payload.error_message or "Device setup failed",
            )

    def _on_device_operation_finished(
        self, payload: DeviceOperationFinishedPayload
    ) -> None:
        if payload.success:
            self._info(f"Device {payload.action}ed: {payload.name}")
            return
        origin = self._bus.current_origin
        if (origin.kind, origin.client_id) == (
            STARTUP_ORIGIN.kind,
            STARTUP_ORIGIN.client_id,
        ):
            # The script owns per-item logs and its final status summary. Keep
            # the terminal fact/failed handle; do not duplicate it as a dialog.
            return
        self._notify(
            "error",
            f"Device operation failed: {payload.name}",
            payload.error_message or "Device operation failed",
        )

    def get_bus(self) -> EventBus:
        return self._bus

    def admit(self, tab_id: str, action: TabAction) -> AdmissionDecision:
        """Return the guard decision for a tab action without changing state.

        Call on the owner thread with a tab identifier and a TabAction member.
        Missing tabs and unmet domain prerequisites return a denied decision;
        hardware exclusion is checked separately when the operation starts.
        """
        return self._guard_svc.admit(tab_id, action)

    def get_hardware_gate_presence(self) -> tuple[GatePresence, ...]:
        return self._operation_gate.snapshot()

    @property
    def device_control(self) -> DeviceControlPort:
        return self._device_control

    @property
    def predictor_control(self) -> PredictorControlPort:
        return self._predictor_control

    @property
    def progress_control(self) -> ProgressControlPort:
        return self._progress_control

    @property
    def context_control(self) -> ContextControlPort:
        return self._context_control

    @property
    def entry_control(self) -> EntryControlPort:
        return self._entry_control

    @property
    def soc_control(self) -> SocControlPort:
        """Return the session's owner-thread SoC dialog command/query facet."""
        return self._soc_control

    @property
    def cfg_resources(self) -> TabFormResources:
        """Return the tab Form owner pool; lookup rejects retired tab identities."""
        return self._tab_forms

    @property
    def session_services(self) -> SessionServices:
        """Borrow the existing session bundle on the owner thread; never drain it."""
        return self._services.session

    def workflow_control(self) -> WorkflowControlFacet:
        """Return the shared headless workflow commands and tab/query registry."""
        return self._services.workflow

    @property
    def tab_control(self) -> TabControlPort:
        return self._tab_control

    @property
    def run_analyze_control(self) -> RunAnalyzeControlPort:
        return self._run_analyze_control

    @property
    def operation_control(self) -> OperationControlPort:
        return self._operation_control

    @property
    def save_control(self) -> SaveControlPort:
        return self._save_control

    @property
    def writeback_control(self) -> WritebackControlPort:
        return self._writeback_control

    def attach_caretaker(
        self, caretaker: SingleFileCaretaker[AppPersistedState, None]
    ) -> None:
        """Wire the app-level PersistenceCaretaker.

        The Controller is the Memento Originator; the Caretaker owns disk I/O.
        """
        self._caretaker = caretaker

    # -- Layout SnapshotOriginator -----------------------------------------

    def capture_persisted_state(self) -> AppPersistedState:
        """Capture only Qt appearance on the owner thread, without disk I/O.

        The returned dimensions and panel width are detached values. Without a
        view use default window dimensions. Session resources and drafts have
        their own live owners and are not part of this layout snapshot.
        """
        width, height = (
            (1280, 750)
            if self._render_host is None
            else self._render_host.current_window_size()
        )
        return AppPersistedState(
            window_width=width,
            window_height=height,
            left_panel_width=self._capture_left_panel_width(),
        )

    def restore_persisted_state(self, state: AppPersistedState) -> None:
        """Apply a layout-only snapshot on the owner thread, without disk I/O.

        state supplies positive Qt logical-pixel dimensions. Panel width seeds
        subsequently created tabs; an attached render host resizes immediately.
        This method does not create tabs, connect drivers or change sources.
        The caller retains ownership of the snapshot. Host failures propagate.
        """
        self._settings_svc.restore_left_panel_width(state.left_panel_width)
        if self._render_host is not None:
            self._render_host.resize_window(state.window_width, state.window_height)

    def restore_all(self, *, load: bool = True) -> None:
        """Load pure Qt appearance on the owner thread using the attached caretaker.

        load=False uses fresh default dimensions without reading disk. Present
        load/codec errors through diagnostic sinks; unexpected failures propagate.
        No domain session state is restored. Attach a caretaker before calling.
        """
        assert self._caretaker is not None, "caretaker not attached"
        outcome = self._caretaker.restore_all(load=load)
        if outcome.load_error is not None:
            self._report_persistence_error(
                "Settings restore failed", outcome.load_error
            )

    def persist_all(self) -> None:
        assert self._caretaker is not None, "caretaker not attached"
        try:
            self._caretaker.flush()
        except PersistenceError as exc:
            self._report_persistence_error("Settings save failed", exc)

    def _capture_left_panel_width(self) -> int:
        from .services.persistence_types import DEFAULT_LEFT_PANEL_WIDTH

        host = self._render_host
        if host is None:
            return DEFAULT_LEFT_PANEL_WIDTH
        return host.current_left_panel_width()

    # ------------------------------------------------------------------
    # Run flow (RunService & ContextService)
    # ------------------------------------------------------------------

    def has_project(self) -> bool:
        return self._ctx_svc.get_entry_info() is not None

    def has_context(self) -> bool:
        return self._ctx_svc.has_context()

    def has_active_context(self) -> bool:
        return self._ctx_svc.is_active_context()

    def has_soc(self) -> bool:
        return self._soc_svc.has_soc()

    def get_soc_info(self, *, include_cfg: bool = False) -> dict[str, object]:
        """Read the connected board's GUI-owned compact or full hardware view."""
        from .soc_view import project_soc_info

        return project_soc_info(
            self._soc_svc.get_soccfg(),
            endpoint=self._soc_svc.connected_endpoint(),
            include_cfg=include_cfg,
        )

    def resources_versions(self) -> dict[str, int]:
        """Full resource-version snapshot (the resources.versions RPC payload)."""
        return self._state.version.snapshot()

    # ------------------------------------------------------------------
    # Shutdown coordination (cancel-all + wait, ADR-0066)
    # ------------------------------------------------------------------

    def prepare_experiment_reload(self) -> ReloadPreview:
        return self._services.experiment_reload.prepare_reload()

    def reload_experiments(self, preview: ReloadPreview) -> ReloadReport:
        return self._services.experiment_reload.reload_confirmed(preview)

    def retry_experiment_reload(self) -> ReloadReport:
        return self._services.experiment_reload.retry_failed_reload()

    def retry_skipped_experiment_tabs(self) -> ReloadReport:
        return self._services.experiment_reload.retry_skipped_tabs()

    def can_retry_experiment_reload(self) -> bool:
        return self._services.experiment_reload.can_retry_reload

    def skipped_experiment_tab_count(self) -> int:
        return self._services.experiment_reload.skipped_count

    def active_operation_count(self) -> int:
        """How many operations (run / device / connect) are live right now.

        The View reads this before closing to decide whether to confirm with the
        user (a non-zero count means closing will cancel work in progress).
        Counts all live operations (run / device / connect AND analyze /
        interactive) — Handles owns the lifecycle (ADR-0066)."""
        return self._operation_handles.live_count()

    def close(self, timeout_ms: int = 5000) -> None:
        """Permanently stop background admission and drain workers and deliveries.

        Call on the Qt owner thread before releasing this Controller or its View.
        ``timeout_ms`` is the drain wait in milliseconds. A failed drain raises
        TimeoutError and leaves admission closed; retain the owner and retry close.
        Successful repeated calls are harmless. This requests cancellation of the
        read-only results index before draining. It does not cancel operations,
        decide whether to discard data, disconnect devices, or establish RF safety;
        use begin_shutdown for operation cancellation before final teardown.
        """
        if self._stop_file_authority_watch is not None:
            self._stop_file_authority_watch()
            self._stop_file_authority_watch = None
        if self._file_watcher is not None:
            self._file_watcher.close()
        self._background_svc.stop_accepting()
        self._services.results_index.cancel()
        if not self._background_svc.quiesce(timeout_ms):
            raise TimeoutError("Controller background work did not drain in time")

    def start_file_sync(self) -> None:
        """Attach installed-file watching once after Qt assembly; close owns its teardown.

        Remote holder admits automatic reload; Local only publishes pending
        observations. Authority changes retry pending files on the owner loop.
        """
        if self._file_watcher is not None:
            return
        from zcu_tools.gui.session.adapters.file_watcher import FileWatcher

        watcher = FileWatcher(
            self._ctx_svc,
            self._bus,
            admit_reload=lambda: self.control_identity.status().holder != "gui",
        )
        self._file_watcher = watcher
        self._stop_file_authority_watch = self.control_identity.watch(
            lambda _status: watcher.flush()
        )

    def register_device[Info: BaseDeviceInfo](
        self, name: str, driver: BaseDevice[Info]
    ) -> None:
        """Adopt a constructed driver through DeviceService on the owner thread.

        ``name`` is a nonblank session name and ``driver`` supplies its own info.
        Replaces an idle remembered row or adds a nonremembered connected row.
        Run/mutation conflicts, duplicate live names and driver/registry failures
        propagate without publishing a candidate. Ownership transfers only on
        success; GUI teardown closes registered drivers after drain and callbacks.
        """
        if self._hardware_close_attempted:
            raise FailedPreconditionError("GUI hardware has already closed")
        self._dev_svc.register_device(name, driver)

    def start_startup(self, path: Path) -> int:
        """Run trusted path's startup(ctx) off-owner after the Qt loop starts.

        Owner-only; returns an operation token. Script failures publish a
        path/line diagnostic and retain earlier commands. Repeated start raises
        RuntimeError. The shared background drain includes this work.
        """
        return self._services.startup.start(path, self._services.startup_context)

    def finish_close(self, timeout_ms: int = 5000) -> None:
        """Drain, run script callbacks in reverse order, then close managed hardware.

        Owner-only. timeout_ms bounds the normal drain; TimeoutError propagates
        without callbacks or hardware cleanup, allowing a later retry. Each
        callback/driver failure is logged and isolated. Successful repeated calls
        do not repeat callbacks or driver close attempts. A caller-installed SoC
        remains caller-owned; a service-connected board is released.
        """
        self.close(timeout_ms)
        self._services.startup.close_callbacks()
        self.close_hardware()

    def close_hardware(self) -> None:
        """Close managed drivers once, then unpublish the installed SoC.

        Call on the Qt owner thread only after successful close() drain and any
        caller on-close callbacks. Every driver gets one attempt; successful rows
        become MEMORY_ONLY and failed rows stay CONNECTED with error. Aggregate
        close errors are logged, not raised, so they cannot block GUI teardown.
        Unpublishing releases a board the connection service itself connected;
        a caller-installed SoC stays with its creator for external cleanup.
        Repeated calls do not retry failed driver closes or emit duplicate facts.
        """
        if self._hardware_close_attempted:
            return
        self._hardware_close_attempted = True
        try:
            self._dev_svc.close_all_devices()
        except ExceptionGroup:
            logger.exception("Failed to close GUI-managed devices")
        finally:
            self._soc_svc.uninstall_soc()

    def begin_shutdown(self, on_closed: Callable[[], None]) -> None:
        """Cancel every live operation, wait (with a timeout) for them to stop,
        then run ``on_closed`` — the View's actual teardown.

        Qt-free façade: the QTimer-driven coordinator lives in a driving adapter
        (ADR-0067), built lazily here so the Controller stays importable without
        a Qt loop. ``on_closed`` always runs on the main thread."""
        access = self._services.experiment_access
        was_shutting_down = access.shutting_down
        access.shutting_down = True
        try:
            if self._shutdown_driver is None:
                from zcu_tools.gui.session.adapters.qt_shutdown_driver import (
                    QtShutdownDriver,
                )

                self._shutdown_driver = QtShutdownDriver(self._operation_handles)
            self._shutdown_driver.begin(on_closed)
        except Exception:
            access.shutting_down = was_shutting_down
            raise

    def abort_shutdown(self) -> None:
        """Resume entry points after the settled close confirmation is declined.

        This does not restart cancelled operations or reopen a failed catalog.
        """
        self._services.experiment_access.shutting_down = False

    # ------------------------------------------------------------------
    # Post-analysis flow (second layer; PostAnalyzeService)
    # ------------------------------------------------------------------

    def update_tab_post_analyze_param_instance(
        self, tab_id: str, instance: object
    ) -> None:
        self._tab_svc.update_tab_post_analyze_param_instance(tab_id, instance)
        self._bus.emit(
            TabInteractionChangedPayload(
                tab_id=tab_id,
                fact=TabInteractionFact.POST_ANALYZE_PARAMS_CHANGED,
            )
        )

    def run_background(
        self,
        compute: Callable[[], object],
        on_done: Callable[[object], None],
        on_error: Callable[[BackgroundError], None],
    ) -> None:
        """Run captured interactive computation off-main; deliver on the owner loop."""
        self._background_svc.submit(
            compute,
            run_in_pool=True,
            on_done=on_done,
            on_error=on_error,
        )

    # ------------------------------------------------------------------
    # Arbitrary waveform assets (qubit-scoped repository)
    # ------------------------------------------------------------------

    @property
    def arb_waveforms(self) -> ArbWaveformPort:
        return self._arb_waveform_svc

    # ------------------------------------------------------------------
    # Templates: one-shot create for context.ml_create_from_role.
    # ------------------------------------------------------------------

    def get_template(self, template_id: str) -> TemplateDef:
        """Return the Registry definition; an unknown ID raises KeyError."""
        return self._registry.templates[template_id]

    def template_kind(self, template_id: str) -> LibraryKind:
        """Return the definition's library family; an unknown ID raises KeyError."""
        definition = self.get_template(template_id)
        return "module" if "type" in definition.module.model_fields else "waveform"

    def list_templates(self) -> list[TemplateMetadata]:
        """Return ordered discovery metadata with unchanged wire field names.

        default_name is the authored suggestion, including component
        placeholders; UI callers expand it against their selected capture.
        An empty Registry catalog returns an empty list.
        """
        return [
            {
                "role_id": template_id,
                "label": definition.label,
                "item_kind": self.template_kind(template_id),
                "default_name": definition.default_name,
            }
            for template_id, definition in self._registry.templates.items()
        ]

    def get_session_env(self) -> SessionEnv:
        return self._ctx_svc.get_session_env()

    def create_from_template(
        self,
        item_kind: str,
        template_id: str,
        name: str,
        *,
        edits: Mapping[FormWritePath, JsonValue] | None = None,
    ) -> None:
        """Create a library root from a template using one fixed parameter capture.

        item_kind is 'module' or 'waveform' and must match the template. name
        is an unused '<component>.<partition>.<entry>' root in that family. Template, capture, Form validation,
        conflict and I/O failures propagate without a write. Placeholders bind
        to resolved same-named aliases, never the component in name. Missing
        aliases raise InvalidInputError naming the required bindings. Expr seeds
        use the fixed alias-aware capture, and bound Slots keep child library keys.
        The new state uses template_input's specialized model. Optional edits
        map model-field paths to Form input JSON. For modules, ("metadata",)
        replaces the metadata mapping and ("metadata", key) sets one literal key.
        All edits are staged before validation and a single write. Invalid edits
        or Form results raise LibraryEntryInvalid with field errors and leave
        the library unchanged.
        """
        if not name:
            raise FailedPreconditionError("Entry name must not be empty.")
        template_kind = self.template_kind(template_id)
        if item_kind != "module" and item_kind != "waveform":
            raise FailedPreconditionError(f"Unknown library kind: {item_kind!r}")
        if template_kind != item_kind:
            raise FailedPreconditionError(
                f"Template {template_id!r} is a {template_kind}, not a {item_kind}."
            )
        try:
            name_kind = library_key_kind(name)
        except ValueError as exc:
            raise InvalidInputError(
                f"Invalid library name {name!r}; use component.partition.name. "
                "Module partitions: pulses, readout, reset; waveform partition: waveforms."
            ) from exc
        if name_kind != item_kind:
            raise InvalidInputError(
                f"Name {name!r} must use component.partition.name for {item_kind}. "
                "Module partitions: pulses, readout, reset; waveform partition: waveforms."
            )
        parameters = self._context_control.read_context(
            point=self._context_control.current_point_label()
        )
        keys = (
            parameters.library.module_keys()
            if item_kind == "module"
            else parameters.library.waveform_keys()
        )
        if name in keys:
            raise FailedPreconditionError(
                f"A {item_kind} named {name!r} already exists."
            )
        bindings = scalar_alias_bindings(
            parameters.resolved_aliases(),
            self.get_template(template_id).placeholder_names(),
            missing_message=lambda missing: (
                f"Template {template_id!r} requires resolved aliases "
                f"{', '.join(f'${alias}' for alias in sorted(missing))}. "
                "Bind these names in Aliases before creating the entry."
            ),
        )
        entry = new_library_entry(
            parameters,
            Template(template_id, bindings=bindings),
            self._registry.templates,
            arb_names=self._arb_waveform_svc.list_data_keys(),
        )
        if edits is not None:
            try:
                self._write_library_edits(entry, edits)
            except (
                FormPathError,
                FormInputRejected,
                FormCommandError,
                StructureError,
            ) as exc:
                path = () if isinstance(exc, FormCommandError) else exc.path
                raise LibraryEntryInvalid(
                    entry.kind, FormErrors({path: str(exc)})
                ) from exc
        self._context_control.apply_library_change(parameters, entry.put(name))

    # ------------------------------------------------------------------
    # Library entry editing through the shared Form entry
    # ------------------------------------------------------------------

    def _open_library_entry(
        self, item_kind: LibraryKind, name: str
    ) -> ModuleEntryForm | WaveformEntryForm:
        """Open a selected library root as a Form at one fixed capture.

        The capture is read once from the selected point; the form evaluates
        expressions against it and submissions target it. Arb waveform data
        options are the asset keys listed now. Child library keys stay keys.
        No selection, an unknown kind or a missing root raises an ExpectedError.
        The caller owns the returned form; writing and discarding it need no
        controller call.
        """
        return open_library_entry(
            self._context_control.read_context(
                point=self._context_control.current_point_label()
            ),
            item_kind,
            name,
            arb_names=self._arb_waveform_svc.list_data_keys(),
        )

    def _write_library_edits(
        self,
        entry: ModuleEntryForm | WaveformEntryForm,
        batch: Mapping[FormWritePath, JsonValue],
    ) -> None:
        """Stage edits on a disposable entry; mixed batches report errors by path."""
        form_edits = {
            path: value for path, value in batch.items() if path[:1] != ("metadata",)
        }
        if len(form_edits) == len(batch):
            entry.state.write(batch, entry.env)
            return

        errors = self._stage_metadata_edits(
            entry,
            {path: value for path, value in batch.items() if path not in form_edits},
        )
        try:
            if form_edits:
                entry.state.write(form_edits, entry.env)
        except (FormPathError, FormInputRejected, StructureError) as exc:
            errors[exc.path] = str(exc)
        except FormCommandError as exc:
            errors[()] = str(exc)
        except PydanticCustomError as exc:
            if exc.type != "form_field" or exc.context is None:
                raise
            errors[exc.context["path"]] = exc.context["message"]
        else:
            if errors:
                result = entry.result()
                if isinstance(result, FormErrors):
                    errors.update(result.messages)
        if errors:
            raise LibraryEntryInvalid(entry.kind, FormErrors(errors))

    def _stage_metadata_edits(
        self,
        entry: ModuleEntryForm | WaveformEntryForm,
        edits: Mapping[FormWritePath, JsonValue],
    ) -> dict[FormWritePath, str]:
        """Apply metadata edits in request order and collect rejections by path."""
        errors: dict[FormWritePath, str] = {}
        for path, value in edits.items():
            try:
                self._write_metadata_edit(entry, path, value)
            except ValueError as exc:
                errors[path] = str(exc)
        return errors

    @staticmethod
    def _write_metadata_edit(
        entry: ModuleEntryForm | WaveformEntryForm,
        path: FormWritePath,
        value: JsonValue,
    ) -> None:
        if not isinstance(entry, ModuleEntryForm):
            raise ValueError("metadata is only supported on modules")
        if path == ("metadata",):
            if not isinstance(value, dict):
                raise ValueError("metadata replacement must be a mapping")
            entry.replace_metadata(value)
        elif len(path) == 2 and isinstance(path[1], str):
            entry.set_metadata_key(path[1], value)
        else:
            raise ValueError("expected ['metadata'] or ['metadata', '<key>']")

    def edit_library_entry(
        self,
        item_kind: LibraryKind,
        name: str,
        batch: Mapping[FormWritePath, JsonValue],
        *,
        save_as: str | None = None,
    ) -> FormErrors | None:
        """Validate one library-entry edit batch and write it if valid.

        The root opens at one fixed selected-point capture. batch maps model-field
        paths to Form input JSON, e.g. {"expr": text} for an expression or a
        plain string for a child library key. For modules, ("metadata",) replaces
        the metadata mapping and ("metadata", key) sets one literal key.
        A valid result is written once at name or at the unused save_as root
        of this kind; save_as leaves name unchanged. Returns None after the
        write, or FormErrors for invalid input with the library unchanged.
        With metadata edits, path and structural/owner refusals also return
        FormErrors; otherwise they raise InvalidInputError with reason_code
        form_errors. An existing save_as, unknown kind or missing root raises
        InvalidInputError. Provider, target, conflict and I/O failures propagate.
        """
        entry = self._open_library_entry(item_kind, name)
        if save_as is not None:
            library = entry.parameters.library
            keys = (
                library.module_keys()
                if item_kind == "module"
                else library.waveform_keys()
            )
            if save_as in keys:
                raise InvalidInputError(
                    f"{item_kind} destination already exists: {save_as!r}"
                )
        try:
            self._write_library_edits(entry, batch)
        except LibraryEntryInvalid as exc:
            return exc.errors
        except (
            FormPathError,
            FormInputRejected,
            FormCommandError,
            StructureError,
        ) as exc:
            raise InvalidInputError(str(exc), reason_code="form_errors") from exc
        except PydanticCustomError as exc:
            if exc.type != "form_field":
                raise
            raise InvalidInputError(str(exc), reason_code="form_errors") from exc
        try:
            change = (
                entry.replace(name, name)
                if save_as is None and isinstance(entry, ModuleEntryForm)
                else entry.put(name if save_as is None else save_as)
            )
            self._context_control.apply_library_change(entry.parameters, change)
        except LibraryEntryInvalid as exc:
            return exc.errors
        return None

    # ------------------------------------------------------------------
    # Project root and settings
    # ------------------------------------------------------------------

    def resolve_experiment(self, experiment: str | None) -> ExperimentResolution:
        """Resolve historical identity through the live catalog, without mutation.

        Exact registered names win; otherwise a unique load-capable tag owner is
        returned. Unknown/missing/ambiguous identities carry a rejection reason.
        """
        return self._registry.resolve_experiment(experiment)

    def watch_results_index(
        self, listener: Callable[[ResultsScanState], None]
    ) -> Callable[[], None]:
        """Start the retained browser scan on first watch; return its unsubscribe.

        Call on the owner thread. listener receives the current state before this
        call returns and further updates on the owner. Unsubscribe on view
        teardown, not hide; it does not cancel the scan. After close, new
        subscriptions raise BackgroundAdmissionClosedError.
        """
        return self._services.results_index.watch(listener)

    def query_results(self) -> ResultsIndex:
        """Synchronously return a fresh, complete, detached RPC query snapshot.

        The browser's background scan does not supply or cache this query.
        Read Database and result without changing the opened entry/point or
        creating files/locks. A missing Database returns an empty snapshot;
        unreadable items and documents retain scanner diagnostics.
        """
        return scan_results(Path(self.get_project_root()))

    def get_left_panel_width(self) -> int:
        """Return the remembered left-panel width in logical pixels for new tabs."""
        return self._settings_svc.get_left_panel_width()

    def get_project_root(self) -> str:
        """Return the injected base directory for result and Database roots.

        Session composition passes its explicit roots to the entry owner;
        opening an entry never derives chip/qubit identity from the current cwd.
        """
        return self._project_root

    # ------------------------------------------------------------------
    # Connection and predictor operations via SoCConnectionService and PredictorService
    # ------------------------------------------------------------------

    def connect_sync(self, req: ConnectRequest) -> None:
        """Connect the SoC synchronously (blocks until connected + side effects
        applied). The wire ``soc.connect`` path uses this so the handler can return
        the SoC summary directly; the GUI's connect button keeps using the async
        start_connect + completion facts. Both install the new board, bump the
        SoC version and publish SocChangedPayload before reporting success.
        A failed connection leaves the currently installed board unchanged.
        """
        self._soc_svc.connect_sync(req)

    # ------------------------------------------------------------------
    # Analysis parameter updates and adapter discovery
    # ------------------------------------------------------------------

    def update_tab_analyze_param_instance(self, tab_id: str, instance: object) -> None:
        self._tab_svc.update_tab_analyze_param_instance(tab_id, instance)
        self._bus.emit(
            TabInteractionChangedPayload(
                tab_id=tab_id,
                fact=TabInteractionFact.ANALYZE_PARAMS_CHANGED,
            ),
        )

    def get_adapter_names(self) -> list[str]:
        return self._tab_svc.list_adapter_names()

    def get_adapter_guide(self, adapter_name: str) -> AdapterGuide:
        """Read Markdown and resource directory for a registered adapter name.

        No tab is needed. Unknown names raise KeyError; adapter construction,
        guide I/O and decoding errors propagate unchanged.
        """
        return self._tab_svc.adapter_guide(adapter_name)
