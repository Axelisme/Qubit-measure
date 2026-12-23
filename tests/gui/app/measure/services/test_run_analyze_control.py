"""RunAnalyzeControlFacet public contract tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
from zcu_tools.gui.app.measure.events.tab import (
    TabContentChangedPayload,
    TabContentFact,
)
from zcu_tools.gui.app.measure.services.guard import (
    AdmissionDecision,
    GuardError,
    TabAction,
)
from zcu_tools.gui.app.measure.services.load import LoadTabResultOutcome
from zcu_tools.gui.app.measure.services.run_analyze_control import (
    RunAnalyzeControlFacet,
)
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler
from zcu_tools.gui.session.context_types import CommandOrigin
from zcu_tools.plotting.figures import FigureCollection
from zcu_tools.plotting.plots import Plots

from tests.gui._control_fakes import CallLog, call


class RecordingState:
    def __init__(
        self,
        log: CallLog,
        *,
        busy: bool = False,
    ) -> None:
        self._log = log
        self._busy = busy
        self.running_tab_id: str | None = "running-tab"
        self.session_env = SimpleNamespace(predictor="predictor")
        self.tab = SimpleNamespace(
            parameters=None,
            run=SimpleNamespace(result="run-result", parameters=None),
        )

    def has_tab(self, tab_id: str) -> bool:
        self._log.add("state", "has_tab", tab_id)
        return tab_id == "tab-1"

    def get_tab(self, tab_id: str) -> object:
        self._log.add("state", "get_tab", tab_id)
        return self.tab

    def is_tab_busy(self, tab_id: str) -> bool:
        self._log.add("state", "is_tab_busy", tab_id)
        return self._busy


class RecordingGuard:
    def __init__(self, log: CallLog, decision: AdmissionDecision) -> None:
        self._log = log
        self.decision = decision

    def admit(self, tab_id: str, action: TabAction) -> AdmissionDecision:
        self._log.add("guard", "admit", tab_id, action)
        return self.decision

    def require_admission(self, tab_id: str, action: TabAction) -> None:
        decision = self.admit(tab_id, action)
        if not decision.allowed:
            raise GuardError(decision.message, reason_code=decision.reason or "")

    def capture_run_inputs(
        self,
        tab_id: str,
    ) -> object:
        self._log.add("guard", "capture_run_inputs", tab_id)
        if not self.decision.allowed:
            raise GuardError(
                self.decision.message, reason_code=self.decision.reason or ""
            )
        return "run-inputs"

    def check_load(self, tab_id: str) -> None:
        self._log.add("guard", "check_load", tab_id)

    def check_analyze(self, tab_id: str) -> None:
        self._log.add("guard", "check_analyze", tab_id)


class RecordingRun:
    def __init__(self, log: CallLog) -> None:
        self._log = log

    def start_run(self, inputs: object, *, plots: Plots, origin: CommandOrigin) -> int:
        self._log.add("run", "start_run", inputs, plots)
        return 11

    def release_view_plots(self, tab_id: str) -> None:
        self._log.add("run", "release_view_plots", tab_id)

    def cancel_run(self) -> bool:
        self._log.add("run", "cancel_run")
        return True


class RecordingLoad:
    def __init__(self, log: CallLog) -> None:
        self._log = log

    def load_result(self, tab_id: str, data_path: str) -> LoadTabResultOutcome:
        self._log.add("load", "load_result", tab_id, data_path)
        return LoadTabResultOutcome(
            tab_id="tab-1",
            data_path=data_path,
            result_type="Result",
            cfg_issue=None,
            has_analyze_params=False,
        )


class RecordingAnalyze:
    def __init__(self, log: CallLog) -> None:
        self._log = log

    def start_analyze(
        self, tab_id: str, analyze_params_instance: object, *, plots: Plots
    ) -> int:
        self._log.add(
            "analyze", "start_analyze", tab_id, analyze_params_instance, plots
        )
        return 22


class RecordingPostAnalyze:
    def __init__(self, log: CallLog) -> None:
        self._log = log

    def start_post_analyze(
        self,
        tab_id: str,
        post_analyze_params_instance: object,
        *,
        plots: Plots,
    ) -> int:
        self._log.add(
            "post_analyze",
            "start_post_analyze",
            tab_id,
            post_analyze_params_instance,
            plots,
        )
        return 33


class RecordingTab:
    def __init__(self, log: CallLog) -> None:
        self._log = log
        self.snapshot = object()
        self.analysis = SimpleNamespace(result=object())
        self.post_analysis = SimpleNamespace(result=object())

    def get_snapshot(self, tab_id: str) -> object:
        self._log.add("tab", "get_snapshot", tab_id)
        return self.snapshot

    def prepare_result_analysis(self, tab_id: str):
        from zcu_tools.gui.app.measure.services.tab import AnalysisPreparation

        self._log.add("tab", "prepare_result_analysis", tab_id)
        return AnalysisPreparation(has_params=True)

    def update_tab_analyze_param_instance(self, tab_id: str, instance: object) -> None:
        self._log.add("tab", "update_tab_analyze_param_instance", tab_id, instance)

    def get_tab_analyze_result(self, tab_id: str) -> object:
        self._log.add("tab", "get_tab_analyze_result", tab_id)
        return self.analysis.result

    def get_tab_post_analyze_result(self, tab_id: str) -> object:
        self._log.add("tab", "get_tab_post_analyze_result", tab_id)
        return self.post_analysis.result


class RecordingBus:
    def __init__(self, log: CallLog) -> None:
        self._log = log
        self.payloads: list[object] = []

    def emit(self, payload: object) -> None:
        self._log.add("bus", "emit", type(payload).__name__)
        self.payloads.append(payload)


class RecordingRenderHost:
    def present_figures(
        self, tab_id: str, pane: str, figures: FigureCollection
    ) -> None:
        self._log.add("host", "present_figures", tab_id, pane, figures)

    def __init__(self, log: CallLog) -> None:
        self._log = log

    def make_run_container(self, tab_id: str) -> Any:
        self._log.add("host", "make_run_container", tab_id)
        return "figure-container"

    def make_analysis_container(self, tab_id: str) -> Any:
        self._log.add("host", "make_analysis_container", tab_id)
        return "figure-container"

    def make_post_analysis_container(self, tab_id: str) -> Any:
        self._log.add("host", "make_post_analysis_container", tab_id)
        return "figure-container"


def _facet(
    *,
    busy: bool = False,
    decision: AdmissionDecision | None = None,
) -> tuple[RunAnalyzeControlFacet, CallLog, RecordingState, RecordingBus]:
    log = CallLog()
    state = RecordingState(log, busy=busy)
    bus = RecordingBus(log)
    host = RecordingRenderHost(log)
    return (
        RunAnalyzeControlFacet(
            # tolerated(cast): RecordingState logs tab access; State is concrete.
            state=cast(Any, state),
            # tolerated(cast): RecordingBus logs payloads; EventBus is concrete.
            bus=cast(Any, bus),
            # tolerated(cast): RecordingGuard logs checks; GuardService is concrete.
            guard=cast(
                Any,
                RecordingGuard(
                    log,
                    decision
                    or (
                        AdmissionDecision(False, "tab_busy", "Tab is busy")
                        if busy
                        else AdmissionDecision(True, None, "")
                    ),
                ),
            ),
            # tolerated(cast): RecordingTab logs preparation; TabService is concrete.
            tab=cast(Any, RecordingTab(log)),
            # tolerated(cast): RecordingLoad logs result loading; LoadService is concrete.
            load=cast(Any, RecordingLoad(log)),
            # tolerated(cast): RecordingRun logs run delegation; RunService is concrete.
            run=cast(Any, RecordingRun(log)),
            # tolerated(cast): RecordingAnalyze logs stages; AnalyzeService is concrete.
            analyze=cast(Any, RecordingAnalyze(log)),
            # tolerated(cast): RecordingPostAnalyze logs stages; PostAnalyzeService is concrete.
            post_analyze=cast(Any, RecordingPostAnalyze(log)),
            render_host=lambda: host,
            owner_scheduler=ManualOwnerScheduler(),
        ),
        log,
        state,
        bus,
    )


@pytest.mark.parametrize(
    "action", [TabAction.LOAD, TabAction.ANALYZE, TabAction.POST_ANALYZE]
)
def test_rejected_admission_does_not_touch_services_or_presentation(
    action: TabAction,
) -> None:
    decision = AdmissionDecision(False, "no_analysis", "Analysis is unavailable")
    facet, log, _state, _bus = _facet(decision=decision)
    commands = {
        TabAction.LOAD: lambda: facet.load_tab_result("tab-1", "unused.h5"),
        TabAction.ANALYZE: lambda: facet.analyze("tab-1", None),
        TabAction.POST_ANALYZE: lambda: facet.start_post_analyze("tab-1", None),
    }
    with pytest.raises(GuardError) as caught:
        commands[action]()
    assert caught.value.reason_code == decision.reason
    assert str(caught.value) == decision.message
    assert log.calls == [call("guard", "admit", "tab-1", action)]


def test_run_control_starts_with_guard_and_live_container() -> None:
    facet, log, _state, _bus = _facet()

    assert facet.start_run("tab-1") == 11

    assert log.calls[:2] == [
        call("guard", "capture_run_inputs", "tab-1"),
        call("host", "make_run_container", "tab-1"),
    ]
    assert log.calls[2].target == "run"
    assert log.calls[2].method == "start_run"
    assert log.calls[2].args[0] == "run-inputs"
    assert isinstance(log.calls[2].args[1], Plots)


def test_load_result_initializes_analyze_params_and_emits_content_changed() -> None:
    facet, log, _state, bus = _facet()

    outcome = facet.load_tab_result("tab-1", "/tmp/result.hdf5")

    assert outcome.has_analyze_params is True
    assert log.calls == [
        call("guard", "admit", "tab-1", TabAction.LOAD),
        call("load", "load_result", "tab-1", "/tmp/result.hdf5"),
        call("run", "release_view_plots", "tab-1"),
        call("tab", "prepare_result_analysis", "tab-1"),
        call("bus", "emit", "TabContentChangedPayload"),
    ]
    payload = bus.payloads[0]
    assert isinstance(payload, TabContentChangedPayload)
    content_payload = payload
    assert content_payload.fact is TabContentFact.LOADED_RESULT_COMMITTED


def test_fit_analyze_uses_worker_service_and_live_container() -> None:
    facet, log, _state, _bus = _facet()
    params = object()

    assert facet.analyze("tab-1", params) == 22

    assert log.calls[:2] == [
        call("guard", "admit", "tab-1", TabAction.ANALYZE),
        call("host", "make_analysis_container", "tab-1"),
    ]
    assert log.calls[2].method == "start_analyze"
    assert log.calls[2].args[:2] == ("tab-1", params)
    assert isinstance(log.calls[2].args[2], Plots)


def test_post_analyze_uses_shared_live_container() -> None:
    facet, log, _state, _bus = _facet()

    assert facet.start_post_analyze("tab-1", "post-params") == 33

    assert log.calls[:2] == [
        call("guard", "admit", "tab-1", TabAction.POST_ANALYZE),
        call("host", "make_post_analysis_container", "tab-1"),
    ]
    assert log.calls[2].method == "start_post_analyze"
    assert log.calls[2].args[:2] == ("tab-1", "post-params")
    assert isinstance(log.calls[2].args[2], Plots)


@pytest.mark.parametrize(
    ("operation", "forbidden_host_call"),
    [
        (
            lambda facet: facet.start_run("tab-1"),
            "make_run_container",
        ),
        (lambda facet: facet.analyze("tab-1", object()), "make_analysis_container"),
        (
            lambda facet: facet.start_post_analyze("tab-1", object()),
            "make_post_analysis_container",
        ),
    ],
)
def test_busy_invocation_rejects_before_clearing_presentation(
    operation, forbidden_host_call: str
) -> None:
    facet, log, _state, _bus = _facet(busy=True)

    with pytest.raises(RuntimeError, match="busy"):
        operation(facet)

    assert all(entry.method != forbidden_host_call for entry in log.calls)
