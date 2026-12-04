"""Cooperative async operations and request-bound Ask contracts."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from threading import Event, Thread, Timer

import pytest
from pydantic import BaseModel, ConfigDict
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.core.script_protocol import Answer, Question
from zcu_tools.experiment import workflows as w
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.metadata import SoftwareProvenance
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.run_core import run_core
from zcu_tools.plotting.plots import NonPresentingHost
from zcu_tools.simulators.environment import white_noise

from tests.program._profiles import load_soccfg

from ._engine_ports import ManualClock, RecordingBar, RecordingDevices


class Plan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Tunables(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: int = 3


class Summary(BaseModel):
    value: int


class Reply(Answer):
    approved: bool


class Approval(Question[Reply]):
    label: str


class Cfg(ConfigBase):
    value: int = 3


type Rig = tuple[w.Engine[int], w.RunPaths, RecordingDevices]


@pytest.fixture
def rig(tmp_path: Path) -> Iterator[Rig]:
    plots = w.WorkflowPlots(NonPresentingHost())
    devices = RecordingDevices()
    board = white_noise(load_soccfg(), std_adc=1.0, seed=None, routes=((0, 0),))
    engine = w.Engine(
        w.EnginePorts(
            plots,
            RecordingBar,
            ManualClock(),
            context=7,
            devices=devices,
            soc=board.soc,
            soccfg=board.soccfg,
        )
    )
    paths = w.RunPaths(tmp_path / "metadata", tmp_path / "data")
    yield engine, paths, devices
    plots.finish()
    plots.release()


def start(
    engine: w.Engine[int],
    paths: w.RunPaths,
    script: w.WorkflowScript[Plan, Tunables, Summary | None, int],
) -> None:
    engine.start(
        script,
        plan=Plan(),
        tunables=Tunables(),
        paths=paths,
        identity=w.RunIdentity(
            "run",
            SoftwareProvenance(
                software_versions={},
                git_commit=None,
                git_dirty=None,
                qick_version=None,
                soc_fingerprint=None,
                hostname="offline",
            ),
        ),
    )


def worker(engine: w.Engine[int], ready: Event) -> tuple[Thread, list[w.RunStatus]]:
    statuses: list[w.RunStatus] = []

    def execute() -> None:
        try:
            statuses.append(engine.execute("run"))
        finally:
            ready.set()

    thread = Thread(target=execute)
    thread.start()
    return thread, statuses


def until(predicate: Callable[[], bool], label: str) -> None:
    # Only a public terminal/pending condition succeeds; this timer is a deadlock watchdog.
    expired = Event()
    timer = Timer(30, expired.set)
    timer.start()
    try:
        while not predicate():
            assert not expired.is_set(), f"Timed out awaiting {label}"
            expired.wait(0.001)
    finally:
        timer.cancel()
        timer.join()


def test_answers_are_bound_to_the_original_request_id(rig: Rig) -> None:
    engine, paths, _devices = rig
    ready = Event()
    answers: list[Reply | None] = []

    @w.workflow("questions", "Require an explicit answer for each question")
    async def script(
        env: w.WorkflowEnv[int], plan: Plan, tun: w.Live[Tunables]
    ) -> None:
        answers.append(await env.ask(Approval(label="first")))
        answers.append(await env.ask(Approval(label="second")))

    start(engine, paths, script)
    thread, statuses = worker(engine, ready)
    try:
        until(
            lambda: engine.pending_question("run") is not None or bool(statuses),
            "first question",
        )
        first = engine.pending_question("run")
        assert first is not None, statuses
        before = engine.status()
        with pytest.raises(w.QuestionMismatch) as rejected:
            engine.answer("run", Reply(approved=True), request_id="stale")
        assert rejected.value.pending_request_id == first.request_id
        assert engine.status() == before
        with pytest.raises(w.QuestionMismatch) as stale_parse:
            engine.parse_answer("run", {"approved": "invalid"}, request_id="stale")
        assert stale_parse.value.pending_request_id == first.request_id
        parsed = engine.parse_answer(
            "run", {"approved": True}, request_id=first.request_id
        )
        assert parsed == Reply(approved=True)
        assert engine.status() == before
        engine.answer("run", Reply(approved=True), request_id=first.request_id)
        until(
            lambda: (
                (pending := engine.pending_question("run")) is not None
                and pending.request_id != first.request_id
            ),
            "second question",
        )
        second = engine.pending_question("run")
        assert second is not None
        with pytest.raises(w.QuestionMismatch) as duplicate:
            engine.answer("run", Reply(approved=False), request_id=first.request_id)
        assert duplicate.value.pending_request_id == second.request_id
        assert engine.pending_question("run") == second
        engine.answer("run", Reply(approved=False), request_id=second.request_id)
        thread.join(30)
    finally:
        if thread.is_alive():
            engine.stop("run")
            thread.join(30)
    assert not thread.is_alive()
    assert statuses[-1].lifecycle == "done"
    assert answers == [Reply(approved=True), Reply(approved=False)]
    with pytest.raises(w.QuestionMismatch) as terminal:
        engine.answer("run", Reply(approved=True), request_id=second.request_id)
    assert terminal.value.pending_request_id is None


def test_caught_run_exception_does_not_poison_the_next_operation(
    rig: Rig,
) -> None:
    engine, paths, _devices = rig
    outcomes: list[w.Completed[RunRecord[Cfg, int]]] = []
    tokens: list[bool] = []
    cause = OSError("first acquire failed")
    caught: list[OSError] = []

    def acquire(cfg: Cfg, *, context: RunContext) -> int:
        tokens.append(context.scope.stop.is_set())
        if len(tokens) == 1:
            raise cause
        return 42

    @w.workflow("recover", "A recoverable acquire failure permits an authored retry")
    async def script(
        env: w.WorkflowEnv[int], plan: Plan, tun: w.Live[Tunables]
    ) -> None:
        iterations = env.iterations()
        try:
            iteration = next(iterations)
            try:
                await run_core(iteration, acquire, Cfg())
            except OSError as error:
                caught.append(error)
            outcomes.append(await run_core(iteration, acquire, Cfg()))
        finally:
            iterations.close()

    start(engine, paths, script)
    final = engine.execute("run")
    assert final.lifecycle == "done", final.reason
    assert caught == [cause]
    assert caught[0] is cause
    assert outcomes[0].value.result == 42
    assert tokens == [False, False]


def test_run_sugar_captures_devices_and_returns_the_modified_cfg_record(
    rig: Rig,
) -> None:
    engine, paths, devices = rig
    records: list[tuple[int, int]] = []
    cfg = Cfg(value=3)

    @w.workflow("experiment", "Return a native RunRecord from async run")
    async def script(
        env: w.WorkflowEnv[int], plan: Plan, tun: w.Live[Tunables]
    ) -> None:
        iterations = env.iterations()
        try:
            iteration = next(iterations)

            def experiment(cfg: Cfg, *, context: RunContext) -> int:
                assert context.plots is not env.plots
                assert not context.scope.stop.is_set()
                cfg.value = 8
                return cfg.value + 1

            outcome = await run_core(iteration, experiment, cfg)
            assert isinstance(outcome, w.Completed)
            assert outcome.value.cfg is not None
            records.append((outcome.value.cfg.value, outcome.value.result))
        finally:
            iterations.close()

    start(engine, paths, script)
    final = engine.execute("run")
    assert final.lifecycle == "done", final.reason
    assert records == [(8, 9)]
    assert cfg.value == 3
    assert devices.captures == 1
