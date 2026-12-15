from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from zcu_tools.cfg_model import ConfigBase
from zcu_tools.experiment.metadata import RunMetadataContent
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import AnalyzeRequest, WritebackRequest
from zcu_tools.gui.app.measure.events.completion import AnalyzeFailedPayload
from zcu_tools.gui.app.measure.events.tab import (
    TabInteractionChangedPayload,
    TabInteractionFact,
)
from zcu_tools.gui.app.measure.services.pane_commit import commit_analysis
from zcu_tools.gui.app.measure.state import AnalysisPaneState
from zcu_tools.gui.app.measure.summary import summarize_analysis
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.interactive import PluginDefinition, Session
from zcu_tools.gui.session.operation_handles import OperationHandles, OperationOutcome
from zcu_tools.gui.session.operation_runner import OperationRunner
from zcu_tools.resources.entry.ledger_models import JsonObject

from .pane_commit import discard_unpublished_plots
from .staged_analyze import StagedAnalyzeService

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from zcu_tools.gui.app.measure.registry import RegisteredAdapter
    from zcu_tools.gui.event_bus import BaseEventBus as EventBus
    from zcu_tools.gui.session.ports import OwnerScheduler
    from zcu_tools.gui.session.types import SessionEnv
    from zcu_tools.plotting.plots import Plots

    from ..artifacts import LayoutPlanner
    from ..state import State
    from ..writeback import WritebackService


@dataclass(frozen=True, slots=True)
class _AnalyzeCapture:
    run_result: RunRecord[ConfigBase, object]
    run_id: str | None
    experiment_name: str
    device_snapshot: Callable[[], Mapping[str, JsonObject] | None]
    context: SessionEnv
    adapter: RegisteredAdapter
    params: object | None
    plots: Plots


@dataclass(frozen=True, slots=True)
class ActiveInteractive:
    """The service-owned plugin and committed session for one active tab.

    The service takes unmount_on_cancel from the caller's InteractiveMount.
    On cancellation it removes the mounted frontend and restores the committed
    result before the service disposes the session. None means no frontend was
    supplied and the service only tears down its own resources.
    """

    plugin: PluginDefinition[Any, Any]
    session: Session[Any]
    plots: Plots
    unmount_on_cancel: Callable[[], None] | None = None


@dataclass(frozen=True, slots=True)
class InteractiveMount[S]:
    """An open session paired with its frontend's cancellation teardown.

    unmount_on_cancel removes the frontend and restores the committed result
    on the owner thread. The service disposes session after the unmount attempt.
    """

    session: Session[S]
    unmount_on_cancel: Callable[[], None]


class AnalyzeService(StagedAnalyzeService):
    FAILURE_STAGE = "primary"
    STARTED_FACT = TabInteractionFact.PRIMARY_ANALYZE_STARTED
    SUCCEEDED_FACT = TabInteractionFact.PRIMARY_ANALYZE_SUCCEEDED
    FAILED_FACT = TabInteractionFact.PRIMARY_ANALYZE_FAILED
    START_REJECTED_FACT = TabInteractionFact.PRIMARY_ANALYZE_START_REJECTED

    def __init__(
        self,
        state: State,
        runner: OperationRunner,
        bus: EventBus,
        writeback: WritebackService,
        handles: OperationHandles,
        *,
        plan_layout: LayoutPlanner | None = None,
    ) -> None:
        """Borrow operation/WB owners; plan_layout=None leaves outputs unplanned."""
        # FIT analyze runs off-main with explicit operation plots (no progress
        # or cancellation scope). It takes **only a Handle, no exclusion**
        # (ADR-0066): analyze never conflicts with hardware, so it no longer fakes
        # an exclusion lease just to obtain the async handle (operation_id + await).
        # The handle is settled exactly once on the terminal slot (_finish /
        # _fail), the per-tab token map of which lives in the base.
        super().__init__(state, runner, bus, handles, plan_layout=plan_layout)
        self._writeback = writeback
        # Tabs whose active token is an INTERACTIVE picker (no worker; settles only
        # on Done / cancel). FIT analyze shares the base's per-tab token map but is
        # NOT tracked here, so cancel_interactive cannot reach into a worker-backed
        # analyze (which would settle the handle while the worker callback is still
        # in flight). Entries are removed by every interactive terminal path.
        self._interactive_tabs: set[str] = set()
        self._interactive_instances: dict[str, ActiveInteractive] = {}
        # Captured at operation start so proposal generation cannot accidentally
        # consume a context or run result replaced while the worker was running.
        self._captured_inputs: dict[str, _AnalyzeCapture] = {}

    def start_analyze(
        self,
        tab_id: str,
        analyze_params_instance: object,
        *,
        plots: Plots,
    ) -> int:
        """Start Primary analysis and return its asynchronous operation token.

        tab_id identifies an existing tab; analyze_params_instance is the
        adapter's parameter instance and plots is the operation-owned host.
        Call after GuardService.check_analyze in the same owner-thread command.
        Capture the historical Run source, not current tab bindings. Busy or
        submission failures raise; worker failures settle the returned token.
        """
        if self._state.is_tab_busy(tab_id):
            raise FailedPreconditionError(f"Tab {tab_id!r} is busy")

        tab = self._state.get_tab(tab_id)
        source = tab.run.result
        if source is None:
            raise FailedPreconditionError(
                f"Tab {tab_id!r} has no run result to analyze"
            )
        metadata = deepcopy(source.metadata)
        ctx = replace(self._state.session_env, parameters=tab.run.parameters)
        req = AnalyzeRequest(
            run_result=source,
            analyze_params=analyze_params_instance,
            parameters=ctx.parameters,
        )
        logger.info(
            "start_analyze: tab_id=%r analyze_params_type=%s",
            tab_id,
            type(analyze_params_instance).__name__,
        )
        adapter = tab.adapter
        captured_inputs = _AnalyzeCapture(
            run_result=req.run_result,
            run_id=RunMetadataContent(metadata).run_id
            if "run_id" in metadata
            else None,
            experiment_name=RunMetadataContent(metadata).experiment
            if "experiment" in metadata
            else tab.adapter_name,
            device_snapshot=lambda: RunMetadataContent(metadata).device_snapshot,
            context=ctx,
            adapter=adapter,
            params=analyze_params_instance,
            plots=plots,
        )
        self._captured_inputs[tab_id] = captured_inputs

        def work(_factory: Any) -> Any:  # factory is None (wants_progress=False)
            return adapter.analyze(req, plots=plots)

        def discard() -> None:
            self._captured_inputs.pop(tab_id, None)
            discard_unpublished_plots(plots)

        try:
            return self._submit_with_runner(
                tab_id,
                work,
                lambda record_tab_id, result: self._record(
                    record_tab_id, result, captured_inputs=captured_inputs
                ),
                discard,
                "analyze failed to start",
            )
        except Exception:
            try:
                discard()
            except Exception:
                logger.exception("Unpublished analysis plot cleanup failed")
            raise

    def start_plugin[S, A](
        self,
        tab_id: str,
        plugin: PluginDefinition[S, A],
        owner: OwnerScheduler,
        *,
        analyze_params_instance: object,
        plots: Plots,
        mount: InteractiveMount[S] | None = None,
    ) -> int:
        """Open plugin and return its service-owned interactive operation token.

        tab_id identifies an existing tab checked by GuardService.check_analyze
        in the same owner-thread command. plugin is its adapter's definition;
        owner schedules commits, analyze_params_instance supplies parameters and
        plots is its owned host. mount supplies the open session paired with
        frontend teardown; without it the service opens a session here. After
        admission this service owns session disposal on every terminal path.
        Capture the historical Run source once. Busy or missing Run rejects
        before adopting a supplied session. Opening or handle admission failures
        raise without a live service-owned session.
        """
        if self._state.is_tab_busy(tab_id):
            raise FailedPreconditionError(f"Tab {tab_id!r} is busy")
        tab = self._state.get_tab(tab_id)
        source = tab.run.result
        if source is None:
            raise FailedPreconditionError(
                f"Tab {tab_id!r} has no run result to analyze"
            )
        metadata = deepcopy(source.metadata)
        ctx = replace(self._state.session_env, parameters=tab.run.parameters)
        captured = _AnalyzeCapture(
            run_result=source,
            run_id=RunMetadataContent(metadata).run_id
            if "run_id" in metadata
            else None,
            experiment_name=RunMetadataContent(metadata).experiment
            if "experiment" in metadata
            else tab.adapter_name,
            device_snapshot=lambda: RunMetadataContent(metadata).device_snapshot,
            context=ctx,
            adapter=tab.adapter,
            params=analyze_params_instance,
            plots=plots,
        )
        session = plugin.open(owner) if mount is None else mount.session

        def cancel() -> None:
            self.cancel_interactive(tab_id)

        try:
            token = self._open_token(tab_id, cancel_hook=cancel)
        except Exception:
            session.dispose()
            try:
                discard_unpublished_plots(plots)
            except Exception:
                logger.exception(
                    "interactive start plot cleanup failed: tab_id=%r", tab_id
                )
            self._bus.emit(
                TabInteractionChangedPayload(
                    tab_id=tab_id,
                    fact=TabInteractionFact.PRIMARY_ANALYZE_START_REJECTED,
                )
            )
            raise
        self._captured_inputs[tab_id] = captured
        self._interactive_instances[tab_id] = ActiveInteractive(
            plugin,
            session,
            plots,
            mount.unmount_on_cancel if mount is not None else None,
        )
        self._interactive_tabs.add(tab_id)
        self._begin(tab_id)
        return token

    def get_interactive(self, tab_id: str) -> ActiveInteractive | None:
        """Read the active plugin and session; never return a retired binding."""
        return self._interactive_instances.get(tab_id)

    def get_interactive_operation(self, tab_id: str) -> int | None:
        """Return the token for this tab's active interactive binding."""
        if tab_id not in self._interactive_instances:
            return None
        return self._active_tokens[tab_id]

    def finish_plugin(self, tab_id: str) -> bool:
        """Finish from the committed snapshot; validation errors leave it editable."""
        active = self._interactive_instances.get(tab_id)
        if active is None:
            return False
        try:
            result = active.plugin.finish(active.session)
        except Exception as exc:
            try:
                active.session.ensure_input_open()
            except FailedPreconditionError:
                lease = self._interactive_leases[tab_id]
                with self._bus.origin(lease.origin):
                    self._interactive_instances.pop(tab_id)
                    active.session.dispose()
                    self._interactive_tabs.discard(tab_id)
                    self._captured_inputs.pop(tab_id, None)
                    try:
                        discard_unpublished_plots(active.plots)
                    except Exception:
                        logger.exception(
                            "interactive plot cleanup failed: tab_id=%r", tab_id
                        )
                    logger.exception(
                        "interactive result construction failed: tab_id=%r", tab_id
                    )
                    self._state.set_tab_analyzing(tab_id, analyzing=False)
                    self._release(tab_id, OperationOutcome.from_exception(exc))
                    self._bus.emit(
                        TabInteractionChangedPayload(
                            tab_id=tab_id,
                            fact=TabInteractionFact.PRIMARY_ANALYZE_FAILED,
                        )
                    )
                    self._bus.emit(
                        AnalyzeFailedPayload(
                            tab_id=tab_id, stage="primary", error_message=str(exc)
                        )
                    )
                return True
            raise
        lease = self._interactive_leases[tab_id]
        captured = self._captured_inputs[tab_id]
        with self._bus.origin(lease.origin):
            self._interactive_instances.pop(tab_id)
            active.session.dispose()
            self._interactive_tabs.discard(tab_id)
            self._on_analyze_finished(tab_id, result, captured_inputs=captured)
        return True

    def is_interactive_active(self, tab_id: str) -> bool:
        """Whether this tab owns an in-flight plugin session."""
        return tab_id in self._interactive_tabs

    def cancel_interactive(self, tab_id: str) -> bool:
        """On the owner thread, unmount, dispose and settle as cancelled.

        Return False when this tab has no live interactive analysis. Log frontend
        unmount errors and continue disposing and settling. Cancellation does not
        emit an AnalyzeFailed diagnostic.
        """
        active = self._interactive_instances.get(tab_id)
        if active is None:
            return False
        lease = self._interactive_leases[tab_id]
        with self._bus.origin(lease.origin):
            if active.unmount_on_cancel is not None:
                try:
                    active.unmount_on_cancel()
                except Exception:
                    logger.exception(
                        "cancelled interactive frontend cleanup failed: tab_id=%r",
                        tab_id,
                    )
            self._interactive_tabs.discard(tab_id)
            self._interactive_instances.pop(tab_id)
            active.session.dispose()
            self._captured_inputs.pop(tab_id, None)
            try:
                discard_unpublished_plots(active.plots)
            except Exception:
                logger.exception(
                    "cancelled interactive plot cleanup failed: tab_id=%r", tab_id
                )
            logger.info("cancel_interactive: tab_id=%r", tab_id)
            self._state.set_tab_analyzing(tab_id, analyzing=False)
            self._release(tab_id, OperationOutcome("cancelled"))
            self._bus.emit(
                TabInteractionChangedPayload(
                    tab_id=tab_id,
                    fact=TabInteractionFact.PRIMARY_ANALYZE_CANCELLED,
                )
            )
        return True

    def _on_analyze_finished(
        self,
        tab_id: str,
        analyze_result: Any,
        *,
        captured_inputs: _AnalyzeCapture,
    ) -> None:
        """Terminal path used by finish_plugin (interactive → same FIT terminal).

        FIT analyze uses _submit_with_runner's internal _finish directly.
        Interactive calls here, which runs record + clears analyzing + settles
        via _release.
        """
        logger.info(
            "_on_analyze_finished: tab_id=%r result_type=%s",
            tab_id,
            type(analyze_result).__name__,
        )
        # Commit the domain result before _release settles the retained lease.
        try:
            self._record(tab_id, analyze_result, captured_inputs=captured_inputs)
        except Exception as exc:
            logger.exception("%s finished post-processing failed: %r", tab_id, exc)
            try:
                discard_unpublished_plots(captured_inputs.plots)
            except Exception:
                logger.exception(
                    "interactive record plot cleanup failed: tab_id=%r", tab_id
                )
            self._state.set_tab_analyzing(tab_id, analyzing=False)
            self._release(tab_id, OperationOutcome.from_exception(exc))
            self._bus.emit(
                TabInteractionChangedPayload(
                    tab_id=tab_id,
                    fact=TabInteractionFact.PRIMARY_ANALYZE_FAILED,
                )
            )
            self._bus.emit(
                AnalyzeFailedPayload(
                    tab_id=tab_id,
                    stage="primary",
                    error_message=str(exc),
                )
            )
            return
        self._state.set_tab_analyzing(tab_id, analyzing=False)
        self._release(tab_id, OperationOutcome("finished"))
        self._bus.emit(
            TabInteractionChangedPayload(
                tab_id=tab_id,
                fact=TabInteractionFact.PRIMARY_ANALYZE_SUCCEEDED,
            )
        )

    def _record(
        self,
        tab_id: str,
        analyze_result: Any,
        *,
        captured_inputs: _AnalyzeCapture,
    ) -> None:
        # Every terminal receives the operation-start snapshot explicitly; the
        # mutable active context and pane inputs are never terminal fallbacks.
        self._captured_inputs.pop(tab_id, None)
        run_result = captured_inputs.run_result
        ctx = captured_inputs.context
        adapter = captured_inputs.adapter
        analyze_params = captured_inputs.params
        plots = captured_inputs.plots
        summary_lines = adapter.get_analysis_summary_lines(run_result)

        proposal_items: list[Any] = []
        if analyze_result is not None:
            summarize_analysis(analyze_result)
            proposal_items = list(
                adapter.get_writeback_items(
                    WritebackRequest(
                        run_result=run_result,
                        analyze_result=analyze_result,
                        ctx=ctx,
                    )
                )
            )

        draft: Any | None = None
        try:
            draft = self._writeback.create_draft(
                proposal_items,
                parameters=ctx.parameters,
                run_id=captured_inputs.run_id,
                experiment_name=captured_inputs.experiment_name,
                device_snapshot=captured_inputs.device_snapshot,
            )
            plots.finish()
            pane = AnalysisPaneState(
                result=analyze_result,
                plots=plots,
                params=analyze_params,
                writeback_draft=draft,
                source_operation_id=self._active_tokens[tab_id],
                summary_lines=summary_lines,
            )
            self._publish_with_preview(
                tab_id,
                lambda planner: commit_analysis(
                    self._state, tab_id, pane, plan_layout=planner
                ),
            )
        except BaseException:
            if draft is not None:
                try:
                    draft.teardown()
                except Exception:
                    logger.exception("new analyze draft teardown failed")
            raise
