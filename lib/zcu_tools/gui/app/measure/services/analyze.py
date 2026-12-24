from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from zcu_tools.cfg_model import ConfigBase
from zcu_tools.experiment.metadata import RunMetadataContent
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import AnalyzeRequest, WritebackRequest
from zcu_tools.gui.app.measure.events.tab import TabInteractionFact
from zcu_tools.gui.app.measure.services.pane_commit import commit_analysis
from zcu_tools.gui.app.measure.state import AnalysisPaneState
from zcu_tools.gui.app.measure.summary import summarize_analysis
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.session.operation_handles import OperationHandles
from zcu_tools.gui.session.operation_runner import OperationRunner
from zcu_tools.resources.entry.ledger_models import JsonObject

from .pane_commit import discard_unpublished_plots
from .staged_analyze import StagedAnalyzeService

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from zcu_tools.gui.app.measure.registry import RegisteredAdapter
    from zcu_tools.gui.event_bus import BaseEventBus as EventBus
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
        # Captured at operation start so proposal generation cannot accidentally
        # consume a context or run result replaced while the worker was running.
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

        def work(_factory: Any) -> Any:  # factory is None (wants_progress=False)
            return adapter.analyze(req, plots=plots)

        def discard() -> None:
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

    def _record(
        self,
        tab_id: str,
        analyze_result: Any,
        *,
        captured_inputs: _AnalyzeCapture,
    ) -> None:
        # Every terminal receives the operation-start snapshot explicitly; the
        # mutable active context and pane inputs are never terminal fallbacks.
        run_result = captured_inputs.run_result
        ctx = captured_inputs.context
        adapter = captured_inputs.adapter
        analyze_params = captured_inputs.params
        plots = captured_inputs.plots
        summary_lines = adapter.get_analysis_summary_lines(run_result)

        if analyze_result is not None:
            summarize_analysis(analyze_result)

        def proposals() -> Iterator[Any]:
            # Lazy: create_draft keeps the analysis when the captured library is
            # too old for the adapter to read.
            if analyze_result is not None:
                yield from adapter.get_writeback_items(
                    WritebackRequest(
                        run_result=run_result, analyze_result=analyze_result, ctx=ctx
                    )
                )

        draft: Any | None = None
        try:
            draft = self._writeback.create_draft(
                proposals(),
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
