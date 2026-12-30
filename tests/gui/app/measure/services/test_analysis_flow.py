"""Primary and Post analysis from start to publication, without a window.

The State, services, adapter and drafts are real; the test decides when the
background work finishes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import pytest
from matplotlib.figure import Figure
from zcu_tools.gui.app.measure.adapter import (
    Analysis,
    ContextReadiness,
    ParameterWriteback,
    PostAnalysis,
    SessionEnv,
)
from zcu_tools.gui.app.measure.events.completion import AnalyzeFailedPayload
from zcu_tools.gui.app.measure.events.tab import (
    TabInteractionChangedPayload,
    TabInteractionFact,
)
from zcu_tools.gui.app.measure.services.analyze import AnalyzeService
from zcu_tools.gui.app.measure.services.pane_commit import commit_run
from zcu_tools.gui.app.measure.services.post_analyze import PostAnalyzeService
from zcu_tools.gui.app.measure.state import RunPaneState, Session, State
from zcu_tools.gui.app.measure.writeback import WritebackService
from zcu_tools.gui.event_bus import BaseEventBus, EventOrigin
from zcu_tools.gui.session.operation_handles import OperationHandles
from zcu_tools.gui.session.operation_runner import OperationRunner
from zcu_tools.gui.session.parameters import DocumentSetCapture
from zcu_tools.plotting.plots import NonPresentingHost, Plots

from tests.gui.app.measure._native_save_support import (
    NativeSaveSession,
    native_save_session,
)
from tests.gui.app.measure._offline_app import experiment
from tests.gui.app.measure.services._tab_support import make_tab_service

Stage = Literal["analysis", "post_analysis"]
STAGES: tuple[Stage, ...] = ("analysis", "post_analysis")
RATE = "$source_qubit.rate"
Fact = TabInteractionFact


class _Host(NonPresentingHost):
    def __init__(self) -> None:
        self.released: list[Figure] = []
        self.broken = False

    def refresh(self, figure: Figure, *, final: bool = False) -> None:
        if self.broken:
            raise RuntimeError("the last draw failed")

    def release(self, figure: Figure) -> None:
        self.released.append(figure)


class _Worker:
    """Background work that runs only when the test finishes it."""

    def __init__(self) -> None:
        self.jobs: list[tuple[Any, Any, Any]] = []
        self.refuse = False

    def submit(
        self, work: Any, *, run_in_pool: bool, on_done: Any, on_error: Any
    ) -> None:
        if self.refuse:
            raise RuntimeError("the executor is closing")
        self.jobs.append((work, on_done, on_error))

    def finish(self) -> None:
        """Run the oldest job and deliver its result or its error."""
        work, on_done, on_error = self.jobs.pop(0)
        try:
            result = work()
        except ValueError as exc:
            on_error(exc)
        else:
            on_done(result)


@dataclass(frozen=True)
class _Options:
    gain: float | None = None


def _rate(parameters: DocumentSetCapture | None) -> Any:
    return None if parameters is None else parameters.value(RATE)


@dataclass
class _Bench:
    """One experiment tab whose analysis functions return or raise answer."""

    answer: object = field(default_factory=lambda: {"mean": 3.0})
    seen: list[tuple[object, ...]] = field(default_factory=list)
    drawn: list[Figure] = field(default_factory=list)
    generated: list[Stage] = field(default_factory=list)
    option_error: Exception | None = None
    worker: _Worker = field(default_factory=_Worker)
    handles: OperationHandles = field(default_factory=OperationHandles)
    host: _Host = field(default_factory=_Host)
    state: State = field(init=False)
    bus: BaseEventBus = field(init=False)
    run_id: str = field(init=False)
    record: Any = field(init=False)
    services: dict[Stage, Callable[[str, object, Plots], int]] = field(init=False)
    facts: list[tuple[Fact, EventOrigin, object]] = field(default_factory=list)
    failures: list[AnalyzeFailedPayload] = field(default_factory=list)

    def adapter(self) -> Any:
        def analyze(req: Any, *, plots: Plots) -> object:
            return self._work(plots, req.analyze_params, req.parameters)

        def post(req: Any, *, plots: Plots) -> object:
            return self._work(
                plots, req.post_analyze_params, req.parameters, req.analyze_result
            )

        def propose(req: Any) -> list[ParameterWriteback]:
            return [ParameterWriteback(RATE, "Rate", _rate(req.ctx.parameters))]

        return experiment(
            analysis=Analysis(
                fn=analyze,
                options=lambda source, env: self._options("analysis", env),
                writeback=propose,
            ),
            post_analysis=PostAnalysis(
                fn=post,
                options=lambda source, result, env: self._options("post_analysis", env),
                writeback=propose,
            ),
        )

    def _options(self, stage: Stage, env: SessionEnv) -> _Options:
        self.generated.append(stage)
        if self.option_error is not None:
            raise self.option_error
        return _Options(_rate(env.parameters))

    def _work(self, plots: Plots, params: object, parameters: Any, *more: Any) -> Any:
        figure, _ = plots.subplots(num="fit")
        figure.show()
        self.drawn.append(figure)
        self.seen.append((params, _rate(parameters), *more))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def attach(self, session: NativeSaveSession) -> None:
        self.state = session.state
        self.run_id = session.metadata.run_id
        self.bus = bus = session.bus
        runner = OperationRunner(None, self.handles, None, self.worker, bus)
        drafts = WritebackService(session.context, arb_names=lambda: ())
        primary = AnalyzeService(self.state, runner, bus, drafts, self.handles)
        post = PostAnalyzeService(self.state, runner, bus, self.handles, drafts)
        self.services = {
            "analysis": lambda tab, params, plots: primary.start_analyze(
                tab, params, plots=plots
            ),
            "post_analysis": lambda tab, params, plots: post.start_post_analyze(
                tab, params, plots=plots
            ),
        }
        bus.subscribe_with_meta(
            TabInteractionChangedPayload,
            lambda payload, meta: self.facts.append(
                (payload.fact, meta.origin, self.pane(self._stage(payload.fact)).result)
            ),
        )
        bus.subscribe(AnalyzeFailedPayload, self.failures.append)

    @staticmethod
    def _stage(fact: Fact) -> Stage:
        return "post_analysis" if fact.name.startswith("POST") else "analysis"

    def pane(self, stage: Stage) -> Any:
        return getattr(self.state.get_tab("tab"), stage)

    def status(self, token: int) -> str | None:
        outcome = self.handles.outcome(token)
        return None if outcome is None else outcome.status

    def assert_usable(self, kept: dict[Stage, Any]) -> None:
        """Require the kept panes with their numbers, figures and editable drafts."""
        assert not self.state.get_tab("tab").is_analyzing
        for stage, pane in kept.items():
            assert self.pane(stage) is pane
            assert pane.result == {"mean": 3.0}
            assert not set(pane.plots.values()) & set(self.host.released)
            [item] = pane.writeback_draft.items
            pane.writeback_draft.edit(item.session_id, proposed_value=5.0)
            assert pane.writeback_draft.items[0].proposed_value == 5.0

    def take_run(self, parameters: DocumentSetCapture | None) -> None:
        """Replace the Run by one measured on parameters."""
        storage = None if parameters is None else parameters.storage
        run = RunPaneState(result=self.record, parameters=parameters, storage=storage)
        commit_run(self.state, "tab", run)

    def use(self, parameters: DocumentSetCapture | None) -> None:
        """Make parameters the point and bindings currently selected."""
        env = replace(
            self.state.session_env,
            parameters=parameters,
            readiness=ContextReadiness.POINT,
        )
        self.state.set_context(env)

    def start(self, stage: Stage, params: object = None, tab: str = "tab") -> int:
        params = _Options() if params is None else params
        return self.services[stage](tab, params, Plots(self.host))

    def publish(self, stage: Stage) -> Any:
        self.start(stage)
        self.worker.finish()
        return self.pane(stage)

    def publish_both(self) -> dict[Stage, Any]:
        return {stage: self.publish(stage) for stage in STAGES}


@pytest.fixture
def bench(qapp, tmp_path, result_sources) -> Iterator[_Bench]:
    """A tab whose Run was taken on Q1, where the rate is 1."""
    value = _Bench()
    with native_save_session(tmp_path, qapp, adapter=value.adapter()) as session:
        value.attach(session)
        source, _ = result_sources
        value.record = value.state.get_tab("tab").run.result
        value.take_run(source)
        yield value


@pytest.mark.parametrize("stage", STAGES)
def test_a_result_is_in_place_before_it_is_announced(
    bench: _Bench, stage: Stage
) -> None:
    primary = bench.publish_both()["analysis"]
    bench.facts.clear()
    bench.answer = {"mean": 4.0}
    agent = EventOrigin(kind="agent", client_id="a")
    with bench.bus.origin(agent):
        token = bench.start(stage)
    assert bench.state.get_tab("tab").is_analyzing
    assert bench.handles.outcome(token) is None
    bench.worker.finish()

    pane = bench.pane(stage)
    assert pane.source_operation_id == token
    assert list(pane.plots.values()) == bench.drawn[2:]
    assert not bench.state.get_tab("tab").is_analyzing
    assert bench.status(token) == "finished"
    prefix = "PRIMARY" if stage == "analysis" else "POST"
    origin = replace(agent, operation_id=str(token))
    assert bench.facts == [
        (Fact[f"{prefix}_ANALYZE_STARTED"], origin, {"mean": 3.0}),
        (Fact[f"{prefix}_ANALYZE_SUCCEEDED"], origin, {"mean": 4.0}),
    ]
    if stage == "analysis":
        assert bench.pane("post_analysis").result is None
        assert bench.host.released == bench.drawn[:2]
    else:
        assert bench.pane("analysis") is primary
        assert bench.host.released == bench.drawn[1:2]


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        (ValueError("no resonance found"), "no resonance found"),
        ({"trace": list(range(65))}, "summary.trace"),
        ({"trace": object()}, "summary.trace: unsupported value type object"),
    ],
    ids=["raised", "oversized", "unsupported"],
)
def test_a_failed_analysis_leaves_both_earlier_stages_usable(
    bench: _Bench, stage: Stage, answer: object, reason: str
) -> None:
    kept = bench.publish_both()
    bench.facts.clear()
    bench.answer = answer
    token = bench.start(stage)
    bench.worker.finish()

    bench.assert_usable(kept)
    assert bench.host.released == bench.drawn[2:]
    assert bench.status(token) == "failed"
    [failure] = bench.failures
    assert failure.stage == ("primary" if stage == "analysis" else "post")
    assert reason in failure.error_message
    prefix = "PRIMARY" if stage == "analysis" else "POST"
    assert bench.facts[-1][0] is Fact[f"{prefix}_ANALYZE_FAILED"]


@pytest.mark.parametrize("stage", STAGES)
def test_a_refused_start_leaves_both_earlier_stages_usable(
    bench: _Bench, stage: Stage
) -> None:
    kept = bench.publish_both()
    bench.facts.clear()
    bench.worker.refuse = True
    with pytest.raises(RuntimeError, match="the executor is closing"):
        bench.start(stage)
    bench.assert_usable(kept)
    # The window needs this fact to put the earlier figures back.
    prefix = "PRIMARY" if stage == "analysis" else "POST"
    assert [fact for fact, *_ in bench.facts] == [
        Fact[f"{prefix}_ANALYZE_START_REJECTED"]
    ]


@pytest.mark.parametrize("recorded", [True, False], ids=["recorded", "unrecorded"])
def test_an_analysis_uses_what_its_run_and_its_start_recorded(
    bench: _Bench, result_sources, recorded: bool
) -> None:
    source, selected = result_sources
    if not recorded:
        bench.take_run(None)
    rate = 1.0 if recorded else None
    bench.use(selected)
    options = make_tab_service(bench.state)
    options.prepare_result_analysis("tab")
    assert bench.pane("analysis").params == _Options(rate)

    bench.start("analysis", _Options(0.3))
    bench.state.update_tab_analyze_param_instance("tab", _Options(0.7))
    bench.use(None)
    bench.worker.finish()
    primary = bench.pane("analysis")
    assert bench.seen == [(_Options(0.3), rate)]
    assert primary.result_params == _Options(0.3)

    bench.use(selected)
    options.prepare_post_analysis("tab")
    assert bench.pane("post_analysis").params == _Options(rate)
    bench.start("post_analysis", _Options(0.4))
    bench.use(None)
    bench.worker.finish()
    assert bench.seen[1:] == [(_Options(0.4), rate, primary.result)]

    for stage in STAGES:
        draft = bench.pane(stage).writeback_draft
        assert draft.parameters is (source if recorded else None)
        assert draft.run_id == bench.run_id
        assert [item.proposed_value for item in draft.items] == [rate]


@pytest.mark.parametrize("stage", STAGES)
def test_a_failed_cleanup_still_ends_the_analysis_and_releases_its_figure(
    bench: _Bench, stage: Stage
) -> None:
    bench.publish_both()
    bench.host.released.clear()
    bench.host.broken = True
    bench.answer = ValueError("fit did not converge")
    token = bench.start(stage)
    bench.worker.finish()
    assert bench.status(token) == "failed"
    assert bench.failures[-1].error_message == "fit did not converge"
    assert not bench.state.get_tab("tab").is_analyzing
    assert bench.host.released == bench.drawn[-1:]


@pytest.mark.parametrize(
    ("error", "reason"),
    [(ValueError("no trace"), "no trace"), (ValueError(), "ValueError()")],
)
def test_failed_options_always_keep_a_reason(
    bench: _Bench, error: Exception, reason: str
) -> None:
    options = make_tab_service(bench.state)
    bench.option_error = error
    assert options.prepare_result_analysis("tab").error == reason
    assert bench.pane("analysis").options_error == reason


def test_options_are_generated_once_for_each_result(bench: _Bench) -> None:
    options = make_tab_service(bench.state)
    for runs in (1, 2):
        bench.take_run(None)
        options.prepare_result_analysis("tab")
        bench.publish("analysis")
        options.prepare_post_analysis("tab")
        for stage in ("primary", "post") * 2:
            [described] = options.analyze_param_definitions("tab", stage=stage)
            assert described["name"] == "gain"
        assert bench.generated == ["analysis", "post_analysis"] * runs


def test_two_tabs_finish_their_own_analysis(bench: _Bench) -> None:
    first = bench.state.get_tab("tab")
    second = Session(adapter_name="saving", adapter=first.adapter, cfg=first.cfg)
    bench.state.add_tab("other", second)
    commit_run(bench.state, "other", RunPaneState(result=first.run.result))
    tokens = [bench.start("analysis", tab=name) for name in ("tab", "other")]
    bench.worker.finish()
    assert [bench.status(token) for token in tokens] == ["finished", None]
    assert not first.is_analyzing and second.is_analyzing
    bench.worker.finish()
    assert bench.status(tokens[1]) == "finished"
    assert not second.is_analyzing
    assert second.analysis.source_operation_id == tokens[1]
