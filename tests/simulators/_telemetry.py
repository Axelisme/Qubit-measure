"""Shared routing checks, synthetic elapsed work and prescribed Engine answers."""

import json
from collections.abc import Callable, Collection, Sequence
from dataclasses import replace
from pathlib import Path
from typing import override

from zcu_tools.program.v2.simulation import AcquireOutcome
from zcu_tools.simulate.boundary import CancellationQuery
from zcu_tools.simulate.evolution import (
    CaptureBuffer,
    EvolutionResult,
    FamilyRouting,
    ModelSource,
    PathDiagnostics,
    SampledRWAProbeMemo,
    TimelineBatch,
)

from tests.simulators._engine import EngineDouble


def check_zero_round_row(directory: Path, outcome: AcquireOutcome) -> None:
    """Require one routing row in directory matching a zero-round outcome.

    Compilation was timed, but model building, evolution, readout and raw
    materialization never started. Fail on a missing, extra or mismatched row.
    """
    (record,) = [
        json.loads(line)
        for path in directory.glob("routing-*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert record["acquire_id"] == outcome.acquire_id
    assert record["complete"] is outcome.complete

    unentered = 0.0 if outcome.complete else None
    expected_numbers = {
        "points": 0,
        "rounds": 0,
        "wall_s": outcome.wall_s,
        "compile_wall_s": outcome.compile_wall_s,
        "model_wall_s": unentered,
        "evolve_wall_s": unentered,
        "readout_wall_s": unentered,
        "materialize_wall_s": unentered,
    }
    for field, expected in expected_numbers.items():
        actual = record[field]
        # Python considers JSON false equal to numeric zero.
        assert not isinstance(actual, bool), (field, actual)
        assert actual == expected, (field, actual, expected)


class WorkClock:
    """Advance only for named collaborators, including their failing calls.

    now is elapsed synthetic seconds. calls counts invocations by function name.
    fail/fail_on select an optional post-work RuntimeError at a one-based call.
    """

    def __init__(self) -> None:
        self.now = 0.0
        self.calls: dict[str, int] = {}
        self.fail: str | None = None
        self.fail_on = 1

    def observe[**P, T](
        self, method: Callable[P, T], seconds: float, *, label: str | None = None
    ) -> Callable[P, T]:
        """Charge prescribed seconds and count calls under label or the function name."""
        name = method.__name__ if label is None else label

        def run(*args: P.args, **kwargs: P.kwargs) -> T:
            self.calls[name] = self.calls.get(name, 0) + 1
            try:
                result = method(*args, **kwargs)
                if self.fail == name and self.calls[name] == self.fail_on:
                    raise RuntimeError("synthetic numeric failure")
                return result
            finally:
                self.now += seconds

        return run


class TelemetryEngine(EngineDouble):
    """Prescribe identity densities and one explicit fixture routing row per call.

    This delegates only to the non-evolving EngineDouble, not the real solver.
    Its input-density answer also preserves projected continuation states.
    """

    @override
    def route(
        self,
        source: ModelSource,
        batches: Sequence[TimelineBatch],
        *,
        families: Collection[str] | None = None,
        budget: float = 1e-3,
        cancel: CancellationQuery | None = None,
        telemetry: bool = False,
        capture: CaptureBuffer | None = None,
        probe_memo: SampledRWAProbeMemo | None = None,
    ) -> EvolutionResult:
        result = super().route(
            source,
            batches,
            families=families,
            budget=budget,
            cancel=cancel,
            telemetry=telemetry,
            capture=capture,
            probe_memo=probe_memo,
        )
        return replace(
            result,
            paths=PathDiagnostics(
                routing={"fixture": FamilyRouting(rows=1)},
                segments_by_kernel={"fixture": 1},
                duration_ns_by_kernel={"fixture": 1.0},
            ),
        )
