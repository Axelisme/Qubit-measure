"""Unit tests for PostAnalyzeService.

Mirrors tests/gui/app/measure/services/test_analyze.py: a real State + real EventBus, with
BackgroundRunner mocked. Covers the gate (no primary analyze result), the
submit-to-bg path, and the finished/failed terminal paths.

Stage 2c: PostAnalyzeService uses _submit_with_runner. Tests drive terminal
paths via bg.last_on_done / on_error (same pattern as test_analyze.py).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock

import pytest
from matplotlib.figure import Figure
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import ContextReadiness
from zcu_tools.gui.app.measure.events.tab import (
    TabInteractionChangedPayload,
    TabInteractionFact,
)
from zcu_tools.gui.app.measure.services.pane_commit import (
    commit_analysis,
    commit_post_analysis,
    commit_run,
)
from zcu_tools.gui.app.measure.services.post_analyze import PostAnalyzeService
from zcu_tools.gui.app.measure.state import (
    AnalysisPaneState,
    PostAnalysisPaneState,
    RunPaneState,
    Session,
    SessionEnv,
    State,
)
from zcu_tools.gui.event_bus import BaseEventBus as EventBus
from zcu_tools.gui.expected_error import (
    ExpectedErrorCategory,
    FailedPreconditionError,
)
from zcu_tools.gui.session.operation_handles import OperationHandles
from zcu_tools.gui.session.operation_runner import OperationRunner
from zcu_tools.gui.session.services.progress import ProgressService
from zcu_tools.plotting.plots import NonPresentingHost, Plots

from tests.gui._completion_helpers import on_post_analyze_failed
from tests.gui._progress_fakes import DirectProgressTransport
from tests.gui.app.measure.services._analyze_support import consume_proposals


def _plots(figure: Figure | None = None) -> Plots:
    plots = Plots(NonPresentingHost())
    if figure is not None:
        plots.adopt("fit", figure)
    return plots


def _make_state(tab_id: str = "tab1", *, with_analyze: bool = True) -> State:
    ctx = SessionEnv(
        parameters=None,
        soc=MagicMock(),
        soccfg=MagicMock(),
        result_dir="/tmp",
        readiness=ContextReadiness.POINT,
    )
    state = State(ctx)
    state.add_tab(
        tab_id,
        Session(adapter_name="fake", adapter=MagicMock(), cfg=MagicMock()),
    )
    commit_run(state, tab_id, RunPaneState(result=RunRecord(None, object())))
    if with_analyze:
        commit_analysis(
            state,
            tab_id,
            AnalysisPaneState(
                result=object(),
                plots=None,
                params=state.get_tab(tab_id).analysis.params,
            ),
        )
    return state


class _FakeBg:
    """Synchronous background executor stub: captures callbacks for per-test driving."""

    def __init__(self, *, fail_submit: bool = False) -> None:
        self._fail_submit = fail_submit
        self.last_work: Callable[[], Any] | None = None
        self.last_on_done: Callable[[Any], None] | None = None
        self.last_on_error: Callable[[Exception], None] | None = None
        self.submit_count = 0

    def submit(
        self,
        work: Callable[[], Any],
        *,
        run_in_pool: bool,
        on_done: Callable[[Any], None],
        on_error: Callable[[Exception], None],
    ) -> None:
        if self._fail_submit:
            raise RuntimeError("submit boom")
        self.submit_count += 1
        self.last_work = work
        self.last_on_done = on_done
        self.last_on_error = on_error


def _make_service(
    state: State,
    bus: EventBus,
    *,
    fail_submit: bool = False,
    handles: OperationHandles | None = None,
    writeback: MagicMock | None = None,
) -> tuple[PostAnalyzeService, _FakeBg]:
    bg = _FakeBg(fail_submit=fail_submit)
    handles = handles if handles is not None else OperationHandles()
    progress = ProgressService(DirectProgressTransport())
    runner = OperationRunner(MagicMock(), handles, progress, bg, bus)
    writeback = writeback if writeback is not None else MagicMock()
    writeback.create_draft.return_value = None
    writeback.create_draft.side_effect = consume_proposals
    svc = PostAnalyzeService(state, runner, bus, handles, writeback)
    return svc, bg


def _make_two_tab_state() -> State:
    state = _make_state("tab1")
    state.add_tab(
        "tab2",
        Session(adapter_name="fake", adapter=MagicMock(), cfg=MagicMock()),
    )
    commit_run(state, "tab2", RunPaneState(result=RunRecord(None, object())))
    commit_analysis(
        state,
        "tab2",
        AnalysisPaneState(
            result=object(), plots=None, params=state.get_tab("tab2").analysis.params
        ),
    )
    return state


def test_oversized_post_analysis_fails_before_replacing_previous_result(qapp):
    state = _make_state()
    previous = {"frequency": 1.0}
    commit_post_analysis(state, "tab1", PostAnalysisPaneState(result=previous))
    adapter = MagicMock()
    adapter.post_analyze.return_value = {"gg": {"excitation": list(range(65))}}
    state.get_tab("tab1").adapter = adapter
    handles = OperationHandles()
    svc, bg = _make_service(state, EventBus(), handles=handles)
    failed: list[tuple[str, str]] = []
    on_post_analyze_failed(svc, lambda tid, err: failed.append((tid, err)))

    plots = _plots()
    token = svc.start_post_analyze("tab1", None, plots=plots)
    assert bg.last_work is not None and bg.last_on_done is not None
    bg.last_on_done(bg.last_work())

    outcome = handles.outcome(token)
    assert outcome is not None and outcome.status == "failed"
    assert outcome.error is not None and "summary.gg.excitation" in outcome.error
    assert len(failed) == 1 and "summary.gg.excitation" in failed[0][1]
    with pytest.raises(RuntimeError, match="Plot operation has finished"):
        plots.ensure_active()
    assert state.get_tab("tab1").post_analysis.result is previous
    assert not state.get_tab("tab1").is_analyzing
    assert handles.live_count() == 0


def test_start_post_analyze_submits_to_bg(qapp):
    state = _make_state()
    svc, bg = _make_service(state, EventBus())

    svc.start_post_analyze(
        "tab1", post_analyze_params_instance=object(), plots=_plots()
    )

    assert bg.submit_count == 1
    assert state.get_tab("tab1").is_analyzing is True


def test_start_post_analyze_emits_interaction_event(qapp):
    state = _make_state()
    bus = EventBus()
    received: list[TabInteractionFact] = []
    bus.subscribe(TabInteractionChangedPayload, lambda p: received.append(p.fact))

    svc, _ = _make_service(state, bus)
    svc.start_post_analyze(
        "tab1", post_analyze_params_instance=object(), plots=_plots()
    )

    assert received == [TabInteractionFact.POST_ANALYZE_STARTED]


def test_start_post_analyze_submit_rejection_preserves_figures(qapp):
    state = _make_state()
    old_primary = _plots(Figure())
    old_primary.finish()
    old_post = _plots(Figure())
    old_post.finish()
    commit_analysis(
        state,
        "tab1",
        AnalysisPaneState(
            result=object(),
            plots=old_primary,
            params=state.get_tab("tab1").analysis.params,
        ),
    )
    commit_post_analysis(
        state,
        "tab1",
        PostAnalysisPaneState(
            result=object(),
            plots=old_post,
            params=state.get_tab("tab1").post_analysis.params,
        ),
    )
    tab = state.get_tab("tab1")
    bus = EventBus()
    received: list[TabInteractionFact] = []
    bus.subscribe(TabInteractionChangedPayload, lambda p: received.append(p.fact))
    svc, _ = _make_service(state, bus, fail_submit=True)

    with pytest.raises(RuntimeError, match="submit boom"):
        svc.start_post_analyze(
            "tab1", post_analyze_params_instance=object(), plots=_plots()
        )

    assert received == [TabInteractionFact.POST_ANALYZE_START_REJECTED]
    assert tab.analysis.plots is old_primary
    assert tab.post_analysis.plots is old_post
    assert tab.is_analyzing is False


def test_start_post_analyze_gates_on_missing_primary_result(qapp):
    state = _make_state(with_analyze=False)
    svc, bg = _make_service(state, EventBus())

    with pytest.raises(
        FailedPreconditionError, match="no primary analyze result"
    ) as exc_info:
        svc.start_post_analyze(
            "tab1", post_analyze_params_instance=object(), plots=_plots()
        )
    assert exc_info.value.category is ExpectedErrorCategory.FAILED_PRECONDITION
    assert exc_info.value.reason_code == ""
    assert bg.submit_count == 0


def test_start_post_analyze_rejects_busy_tab(qapp):
    state = _make_state()
    state.set_tab_running("tab1", running=True)
    svc, _ = _make_service(state, EventBus())

    with pytest.raises(FailedPreconditionError, match="busy") as exc_info:
        svc.start_post_analyze(
            "tab1", post_analyze_params_instance=object(), plots=_plots()
        )

    assert exc_info.value.category is ExpectedErrorCategory.FAILED_PRECONDITION
    assert exc_info.value.reason_code == ""


def test_post_worker_receives_explicit_operation_plots(qapp):
    state = _make_state()
    svc, bg = _make_service(state, EventBus())
    plots = _plots()

    svc.start_post_analyze("tab1", post_analyze_params_instance=object(), plots=plots)

    assert bg.submit_count == 1
    assert bg.last_work is not None
    result = bg.last_work()
    adapter = state.get_tab("tab1").adapter
    assert isinstance(adapter, MagicMock)
    adapter.post_analyze.assert_called_once()
    assert adapter.post_analyze.call_args.kwargs == {"plots": plots}
    assert result is adapter.post_analyze.return_value


def test_finished_post_analysis_keeps_captured_inputs_across_later_edits(qapp):
    state = _make_state()
    svc, bg = _make_service(state, EventBus())
    supplied = {"threshold": 0.3}
    token = svc.start_post_analyze(
        "tab1", post_analyze_params_instance=supplied, plots=Plots(NonPresentingHost())
    )
    state.update_tab_post_analyze_param_instance("tab1", {"threshold": 0.7})
    result = {}
    assert bg.last_on_done is not None
    bg.last_on_done(result)
    supplied["threshold"] = 0.5
    state.update_tab_post_analyze_param_instance("tab1", {"threshold": 0.9})
    pane = state.get_tab("tab1").post_analysis
    assert pane.result is result
    assert pane.source_operation_id == token
    assert pane.result_params == {"threshold": 0.3}
    assert pane.params == {"threshold": 0.9}


def test_on_post_analyze_finished_updates_state(qapp):
    state = _make_state()
    bus = EventBus()
    received: list[TabInteractionFact] = []
    bus.subscribe(TabInteractionChangedPayload, lambda p: received.append(p.fact))
    handles = OperationHandles()
    svc, bg = _make_service(state, bus, handles=handles)

    figure = Figure()
    plots = _plots(figure)
    token = svc.start_post_analyze(
        "tab1", post_analyze_params_instance=object(), plots=plots
    )

    post_result = {}

    finished: list[tuple[str, object]] = []
    bus.subscribe(
        TabInteractionChangedPayload,
        lambda payload: (
            finished.append(
                (payload.tab_id, state.get_tab(payload.tab_id).post_analysis.result)
            )
            if payload.fact is TabInteractionFact.POST_ANALYZE_SUCCEEDED
            else None
        ),
    )

    assert bg.last_on_done is not None
    bg.last_on_done(post_result)

    tab = state.get_tab("tab1")
    assert tab.post_analysis.result is post_result
    assert tab.post_analysis.source_operation_id == token
    assert tab.post_analysis.plots is not None
    assert tab.post_analysis.plots is plots
    assert tab.post_analysis.plots["fit"] is figure
    assert tab.is_analyzing is False
    assert finished == [("tab1", post_result)]
    outcome = handles.outcome(token)
    assert outcome is not None and outcome.status == "finished"
    assert received == [
        TabInteractionFact.POST_ANALYZE_STARTED,
        TabInteractionFact.POST_ANALYZE_SUCCEEDED,
    ]


def test_on_post_analyze_failed_resets_state(qapp):
    state = _make_state()
    previous = MagicMock(figure=None)
    commit_post_analysis(
        state,
        "tab1",
        PostAnalysisPaneState(
            result=previous,
            plots=None,
            params=state.get_tab("tab1").post_analysis.params,
            source_operation_id=900,
        ),
    )
    bus = EventBus()
    received: list[TabInteractionFact] = []
    bus.subscribe(TabInteractionChangedPayload, lambda p: received.append(p.fact))
    handles = OperationHandles()
    svc, bg = _make_service(state, bus, handles=handles)

    token = svc.start_post_analyze(
        "tab1", post_analyze_params_instance=object(), plots=_plots()
    )

    failed: list[tuple[str, str]] = []
    on_post_analyze_failed(svc, lambda tid, err: failed.append((tid, err)))

    error = RuntimeError("post analysis failed")
    assert bg.last_on_error is not None
    bg.last_on_error(error)

    assert state.get_tab("tab1").is_analyzing is False
    assert state.get_tab("tab1").post_analysis.result is previous
    assert state.get_tab("tab1").post_analysis.source_operation_id == 900
    assert len(failed) == 1
    outcome = handles.outcome(token)
    assert outcome is not None and outcome.status == "failed"
    assert received == [
        TabInteractionFact.POST_ANALYZE_STARTED,
        TabInteractionFact.POST_ANALYZE_FAILED,
    ]


# ---------------------------------------------------------------------------
# Concurrent tabs — no exclusion gate (ADR-0066): each settles its own token
# ---------------------------------------------------------------------------


def test_two_tabs_settle_their_own_tokens(qapp):
    state = _make_two_tab_state()
    handles = OperationHandles()
    svc, bg = _make_service(state, EventBus(), handles=handles)

    token1 = svc.start_post_analyze(
        "tab1", post_analyze_params_instance=object(), plots=_plots()
    )
    on_done_1 = bg.last_on_done

    token2 = svc.start_post_analyze(
        "tab2", post_analyze_params_instance=object(), plots=_plots()
    )
    on_done_2 = bg.last_on_done

    assert token1 != token2
    assert handles.outcome(token1) is None
    assert handles.outcome(token2) is None
    assert handles.live_count() == 2

    r1 = {}
    assert on_done_1 is not None
    on_done_1(r1)

    outcome1 = handles.outcome(token1)
    assert outcome1 is not None and outcome1.status == "finished"
    assert handles.outcome(token2) is None  # tab2 untouched
    assert state.get_tab("tab1").is_analyzing is False
    assert state.get_tab("tab2").is_analyzing is True
    assert handles.live_count() == 1

    r2 = {}
    assert on_done_2 is not None
    on_done_2(r2)

    outcome2 = handles.outcome(token2)
    assert outcome2 is not None and outcome2.status == "finished"
    assert handles.live_count() == 0


# ---------------------------------------------------------------------------
# Terminal slot post-processing raises — tab cleared, handle settled failed
# ---------------------------------------------------------------------------


def test_on_post_analyze_finished_post_processing_raise_settles_failed(qapp):
    state = _make_state()
    handles = OperationHandles()
    svc, bg = _make_service(state, EventBus(), handles=handles)

    token = svc.start_post_analyze(
        "tab1", post_analyze_params_instance=object(), plots=_plots()
    )

    # The primary result vanished while the Post worker was running.
    commit_run(state, "tab1", RunPaneState())
    boom = RuntimeError(
        "Cannot record post-analysis for tab 'tab1': no primary analyze result"
    )

    failed: list[tuple[str, str]] = []
    on_post_analyze_failed(svc, lambda tid, err: failed.append((tid, err)))

    post_result = {}
    # Must not raise out of the slot (would crash Qt).
    assert bg.last_on_done is not None
    bg.last_on_done(post_result)

    assert state.get_tab("tab1").is_analyzing is False
    outcome = handles.outcome(token)
    assert outcome is not None
    assert outcome.status == "failed"
    assert outcome.error == repr(boom)
    assert failed == [("tab1", str(boom))]
    assert handles.live_count() == 0
