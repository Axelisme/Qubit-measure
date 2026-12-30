"""App-facing run/analyze control facet for driving adapters."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, Protocol

from zcu_tools.experiment.stop_signal import CancelResult
from zcu_tools.gui.app.measure.events.tab import (
    TabContentChangedPayload,
    TabContentFact,
)
from zcu_tools.gui.app.measure.figure_export import render_figure_reading_png
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.plotting.explicit import QtPlotHost
from zcu_tools.gui.session.context_types import CommandOrigin

from .guard import TabAction

_GUI_ORIGIN = CommandOrigin("gui")

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from zcu_tools.gui.app.measure.state import PaneTransitionPreview, State
    from zcu_tools.gui.event_bus import BaseEventBus as EventBus
    from zcu_tools.gui.plotting import FigureContainer
    from zcu_tools.gui.session.ports import OwnerScheduler
    from zcu_tools.plotting.figures import FigureCollection
    from zcu_tools.plotting.plots import Plots

    from .analyze import AnalyzeService
    from .guard import GuardService
    from .load import LoadService, LoadTabResultOutcome
    from .ports import TabSnapshot
    from .post_analyze import PostAnalyzeService
    from .run import RunService
    from .tab import TabService


class RunAnalyzeRenderHost(Protocol):
    """Render surface needed by run/analyze operations (per-pane, S2)."""

    def present_figures(
        self, tab_id: str, pane: str, figures: FigureCollection
    ) -> None:
        """On the Qt owner, borrow original names after each canvas attachment.

        Keep only presentation references until pane clear/replacement. Do not
        change collection membership or release Figures. Presentation failures
        propagate to the producer; a closed tab is a no-op.
        """
        ...

    def make_run_container(self, tab_id: str) -> FigureContainer | None: ...

    def make_analysis_container(self, tab_id: str) -> FigureContainer | None: ...

    def make_post_analysis_container(self, tab_id: str) -> FigureContainer | None: ...


class RunAnalyzeControlPort(Protocol):
    """App-facing run/load/analyze operation surface for driving adapters."""

    def get_running_tab_id(self) -> str | None: ...
    def get_tab_snapshot(self, tab_id: str) -> TabSnapshot: ...

    def preview_pane_transition(
        self, tab_id: str, stage: Literal["analysis", "post_analysis"]
    ) -> PaneTransitionPreview:
        """Read State's retirement facts on-owner without changing the tab."""
        ...

    def analysis_result_read_timeout_seconds(self, tab_id: str) -> float:
        """Return the fixed 60-second budget for reading analysis results."""
        ...

    def start_run(
        self,
        tab_id: str,
        *,
        origin: CommandOrigin = _GUI_ORIGIN,
        before_submit: Callable[[], None] | None = None,
    ) -> int:
        """Start displayed inputs using the tab's fixed source capture.

        See RunAnalyzeControlFacet.start_run for guards and terminal semantics.
        """
        ...

    def load_tab_result(self, tab_id: str, data_path: str) -> LoadTabResultOutcome: ...
    def cancel_run(self) -> bool: ...
    def live_paths_scope(self, operation_id: int) -> list[str]: ...
    def cancel_scope(
        self, operation_id: int, scope: str, *, expected: int | None = None
    ) -> CancelResult: ...

    def get_tab_analyze_result(self, tab_id: str) -> object | None: ...
    def analyze(
        self,
        tab_id: str,
        analyze_params_instance: object,
        *,
        run_operation_id: int | None = None,
    ) -> int: ...
    def require_run_operation(self, tab_id: str, operation_id: int) -> None: ...
    def require_analysis_operation(
        self,
        tab_id: str,
        subtab_id: Literal["analysis", "post_analysis"],
        operation_id: int,
    ) -> None: ...
    def analysis_artifacts(self, tab_id: str, operation_id: int) -> tuple[str, ...]:
        """Name the artifacts one Analysis or Post operation can save.

        The caller must be on the owner thread. Unknown tabs raise KeyError.
        Replaced operations raise FailedPreconditionError.
        """
        ...

    def analysis_figure_png(
        self,
        tab_id: str,
        subtab_id: Literal["analysis", "post_analysis"],
        operation_id: int,
        name: str,
    ) -> bytes:
        """Render a named figure from a committed analysis without changing the view.

        The caller must be on the owner thread. Unknown tabs raise KeyError.
        Replaced operations and missing names raise FailedPreconditionError.
        Rendering errors propagate.
        """
        ...

    def start_post_analyze(
        self,
        tab_id: str,
        post_analyze_params_instance: object,
        *,
        operation_id: int | None = None,
        run_operation_id: int | None = None,
    ) -> int: ...
    def get_post_analyze_result(self, tab_id: str) -> object | None: ...


class RunAnalyzeControlFacet:
    """Composite adapter over run/load/analyze services."""

    # tolerated: Independent workflow services and render/owner/background ports are assembled before AppServices; no existing multi-owner bundle.
    def __init__(  # noqa: PLR0913
        self,
        *,
        state: State,
        bus: EventBus,
        guard: GuardService,
        tab: TabService,
        load: LoadService,
        run: RunService,
        analyze: AnalyzeService,
        post_analyze: PostAnalyzeService,
        render_host: Callable[[], RunAnalyzeRenderHost | None],
        owner_scheduler: OwnerScheduler,
    ) -> None:
        self._state = state
        self._bus = bus
        self._guard = guard
        self._tab = tab
        self._load = load
        self._run = run
        self._analyze = analyze
        self._post_analyze = post_analyze
        self._render_host = render_host
        self._owner_scheduler = owner_scheduler

    def get_running_tab_id(self) -> str | None:
        return self._state.running_tab_id

    def get_tab_snapshot(self, tab_id: str) -> TabSnapshot:
        return self._tab.get_snapshot(tab_id)

    def preview_pane_transition(
        self, tab_id: str, stage: Literal["analysis", "post_analysis"]
    ) -> PaneTransitionPreview:
        """Forward the owner's read-only preview; State access errors propagate."""
        return self._tab.preview_pane_transition(tab_id, stage)

    def analysis_result_read_timeout_seconds(self, tab_id: str) -> float:
        """Use the fixed MCP result-read budget; unknown tabs raise KeyError."""
        self._state.get_tab(tab_id)
        return 60.0

    def start_run(
        self,
        tab_id: str,
        *,
        origin: CommandOrigin = _GUI_ORIGIN,
        before_submit: Callable[[], None] | None = None,
    ) -> int:
        """Start tab_id's current inputs and return an asynchronous token.

        Unavailable/busy tabs raise before start, then busy hardware raises
        OperationConflictError. before_submit runs once nothing refuses the run,
        and its failure prevents it. All of these keep the last run and its view.
        Accept the current Valid publication using the tab's fixed source capture.
        Neither global aliases nor cfg inputs/publication change. The accepted
        values and Run evidence share that capture. origin identifies the
        initiating gui/mcp frontend for
        acquired. Native terminal ledger failures settle failed on that token
        with ERROR diagnostics, retaining the published result for Save.
        No refresh, focus substitution, Save or automatic retry occurs.
        """
        inputs = self._guard.capture_run_inputs(tab_id)
        self._run.ensure_can_start()
        if before_submit is not None:
            before_submit()
        host = self._render_host()
        live_container = host.make_run_container(tab_id) if host is not None else None
        return self._run.start_run(
            inputs,
            plots=self._new_plots(live_container, tab_id=tab_id, pane="run"),
            origin=origin,
        )

    def load_tab_result(self, tab_id: str, data_path: str) -> LoadTabResultOutcome:
        self._guard.require_admission(tab_id, TabAction.LOAD)
        outcome = self._load.load_result(tab_id, data_path)
        self._run.release_view_plots(tab_id)
        preparation = self._tab.prepare_result_analysis(tab_id)
        self._bus.emit(
            TabContentChangedPayload(
                tab_id=tab_id,
                fact=TabContentFact.LOADED_RESULT_COMMITTED,
            )
        )
        return replace(
            outcome,
            has_analyze_params=preparation.has_params,
            analysis_error=preparation.error,
        )

    def live_paths_scope(self, operation_id: int) -> list[str]:
        """Read all active Run leaf paths; stale handles return an empty list."""
        return self._run.live_paths_scope(operation_id)

    def cancel_scope(
        self, operation_id: int, scope: str, *, expected: int | None = None
    ) -> CancelResult:
        """Match and stop a scope in this exact GUI Run, without owner Stop."""
        return self._run.cancel_scope(operation_id, scope, expected=expected)

    def cancel_run(self) -> bool:
        return self._run.cancel_run()

    def get_tab_analyze_result(self, tab_id: str) -> object | None:
        return self._tab.get_tab_analyze_result(tab_id)

    def require_run_operation(self, tab_id: str, operation_id: int) -> None:
        self._state.require_run_operation(tab_id, operation_id)

    def require_analysis_operation(
        self,
        tab_id: str,
        subtab_id: Literal["analysis", "post_analysis"],
        operation_id: int,
    ) -> None:
        self._state.require_analysis_operation(tab_id, subtab_id, operation_id)

    def analysis_artifacts(self, tab_id: str, operation_id: int) -> tuple[str, ...]:
        """Implement the owner-thread artifact lookup."""
        return self._state.analysis_artifacts(tab_id, operation_id)

    def analysis_figure_png(
        self,
        tab_id: str,
        subtab_id: Literal["analysis", "post_analysis"],
        operation_id: int,
        name: str,
    ) -> bytes:
        """Implement the owner-thread named-figure read."""
        self.require_analysis_operation(tab_id, subtab_id, operation_id)
        tab = self._state.get_tab(tab_id)
        pane = tab.analysis if subtab_id == "analysis" else tab.post_analysis
        if pane.plots is None or name not in pane.plots:
            raise FailedPreconditionError(f"{subtab_id} has no figure named {name!r}")
        return render_figure_reading_png(pane.plots[name])

    def analyze(
        self,
        tab_id: str,
        analyze_params_instance: object,
        *,
        run_operation_id: int | None = None,
    ) -> int:
        self._guard.require_admission(tab_id, TabAction.ANALYZE)
        if run_operation_id is not None:
            self._state.require_run_operation(tab_id, run_operation_id)
        host = self._render_host()
        figure_container = (
            host.make_analysis_container(tab_id) if host is not None else None
        )
        return self._analyze.start_analyze(
            tab_id,
            analyze_params_instance,
            plots=self._new_plots(figure_container, tab_id=tab_id, pane="analysis"),
        )

    def start_post_analyze(
        self,
        tab_id: str,
        post_analyze_params_instance: object,
        *,
        operation_id: int | None = None,
        run_operation_id: int | None = None,
    ) -> int:
        self._guard.require_admission(tab_id, TabAction.POST_ANALYZE)
        if operation_id is not None:
            self._state.require_analysis_operation(tab_id, "analysis", operation_id)
        if run_operation_id is not None:
            self._state.require_run_operation(tab_id, run_operation_id)
        host = self._render_host()
        figure_container = (
            host.make_post_analysis_container(tab_id) if host is not None else None
        )
        return self._post_analyze.start_post_analyze(
            tab_id,
            post_analyze_params_instance,
            plots=self._new_plots(
                figure_container, tab_id=tab_id, pane="post_analysis"
            ),
        )

    def _new_plots(
        self,
        container: FigureContainer | None,
        *,
        tab_id: str = "",
        pane: str = "",
    ) -> Plots:
        from zcu_tools.plotting.plots import NonPresentingHost, Plots

        view = self._render_host()
        if container is None or view is None:
            return Plots(NonPresentingHost())
        plots = Plots(
            MeasurePlotHost(
                container,
                self._owner_scheduler,
                lambda: view.present_figures(tab_id, pane, plots),
            )
        )
        return plots

    def get_post_analyze_result(self, tab_id: str) -> object | None:
        return self._tab.get_tab_post_analyze_result(tab_id)


class MeasurePlotHost(QtPlotHost):
    """Keep QtPlotHost rendering and publish its changed membership on the owner.

    The callback reads the operation's original named collection, not a copied
    registry. It runs synchronously after attachment; failures propagate to the
    producer just like attachment errors. Release remains QtPlotHost's job.
    """

    def __init__(
        self,
        container: FigureContainer,
        owner: OwnerScheduler,
        on_present: Callable[[], None],
    ) -> None:
        super().__init__(container, owner)
        self._on_present = on_present

    def present(self, figure: Figure) -> None:
        super().present(figure)
        self._on_present()
