"""Public CPU DOP853 tableau selection and scheduling costs."""

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.simulate import routing as segment_routing
from zcu_tools.simulate.evolution import (
    Engine,
    EvolutionResult,
    SegmentShift,
    TimelineBatch,
    merge_path_diagnostics,
)

from .accuracy_cases import accuracy_case


@pytest.mark.parametrize(
    ("duration", "budget", "dp54"),
    [
        pytest.param(10_000.0, 1e-3, True, id="inclusive-duration-and-budget"),
        pytest.param(10_001.0, 1e-3, False, id="over-duration"),
        pytest.param(100.0, 0.999e-3, False, id="under-budget"),
    ],
)
def test_cpu_dop853_selects_tableau_by_row_duration_and_budget(
    duration: float, budget: float, dp54: bool
) -> None:
    case = accuracy_case("sampled_gaussian_9")
    end = np.full_like(case.batch.end_ns, duration)
    batch = replace(
        case.batch,
        end_ns=end,
        tracks=tuple(
            replace(
                track,
                duration_ns=end,
                envelopes=tuple(
                    replace(env, sample_ns=env.sample_ns * (duration / 100.0))
                    for env in track.envelopes
                ),
            )
            for track in case.batch.tracks
        ),
    )
    with closing(Engine(1, backend="cpu")) as engine:
        paths = segment_routing.evolve(
            engine,
            case.source,
            (batch,),
            budget=budget,
            telemetry=True,
            families=case.families,
        ).paths

    assert paths.segments_by_kernel == {"dop853": len(batch.points)}
    report = paths.routing["dop853"]
    assert report.dp54_rows == (len(batch.points) if dp54 else 0)
    assert report.dop853_rows == (0 if dp54 else len(batch.points))
    merged = merge_path_diagnostics((paths, paths)).routing["dop853"]
    assert merged.dp54_rows == 2 * report.dp54_rows
    assert merged.dop853_rows == 2 * report.dop853_rows
    reused = paths.for_reuse(telemetry=True).routing["dop853"]
    assert (reused.dp54_rows, reused.dop853_rows) == (0, 0)


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("budget", [1e-3, 1e-4])
def test_independent_cpu_endpoints_share_only_exact_inputs(
    workers: int, budget: float
) -> None:
    case = accuracy_case("sampled_gaussian_9")
    initial = np.stack([case.source.initial_density] * 2)
    batch = replace(case.batch, start_ns=np.zeros(2), initial_densities=initial)
    changed = initial.copy()
    changed[0] = np.diag([0.0, 1.0, 0.0])
    other = replace(batch, points=batch.points + 2, initial_densities=changed)
    repeat = replace(batch, points=batch.points + 4)
    with closing(case.source), closing(Engine(workers, backend="cpu")) as engine:

        def solve(*batches: TimelineBatch) -> EvolutionResult:
            return segment_routing.evolve(
                engine,
                case.source,
                batches,
                budget=budget,
                telemetry=True,
                families=case.families,
            )

        original = solve(batch)
        modified = solve(other)
        combined = solve(batch, other, repeat)
        reordered = solve(repeat, other, batch)
        again = solve(batch)

    expected = np.concatenate(
        [original.densities, modified.densities, original.densities]
    )
    for result in (combined, reordered):
        np.testing.assert_array_equal(result.densities, expected)
        report = result.paths.routing["dop853"]
        assert report.rows == 6
        assert (report.dp54_rows, report.dop853_rows) == (
            (3, 0) if budget == 1e-3 else (0, 3)
        )
        assert report.cache_hits == 0
    assert (
        again.paths.routing["dop853"].dp54_rows
        + again.paths.routing["dop853"].dop853_rows
        == 2
    )


def test_independent_cpu_rows_keep_distinct_model_shifts() -> None:
    case = accuracy_case("sampled_gaussian_9")
    batch = case.batch
    shift = SegmentShift(
        0.0, float(batch.end_ns[0]), np.array([0.0, 0.001, 0.0]), np.zeros((3, 3))
    )
    shifted = replace(
        batch, points=batch.points + 2, segment_shifts=((shift,), (shift,))
    )
    with closing(case.source), closing(Engine(1, backend="cpu")) as engine:
        separate = [
            segment_routing.evolve(engine, case.source, (item,), families=case.families)
            for item in (batch, shifted)
        ]
        combined = segment_routing.evolve(
            engine, case.source, (batch, shifted), families=case.families
        )
    assert not np.array_equal(separate[0].densities, separate[1].densities)
    np.testing.assert_array_equal(
        combined.densities, np.concatenate([result.densities for result in separate])
    )


def test_dispatch_prices_the_short_cpu_tableau_below_dop853() -> None:
    case = accuracy_case("sampled_gaussian_9")
    with (
        closing(case.source),
        closing(Engine(1, backend="cpu")) as engine,
    ):
        tight = segment_routing.inspect_dispatch(
            engine, case.source, (case.batch,), budget=0.999e-3, families=case.families
        )
        loose = segment_routing.inspect_dispatch(
            engine, case.source, (case.batch,), budget=1e-3, families=case.families
        )
        result = segment_routing.evolve(
            engine,
            case.source,
            (case.batch,),
            budget=1e-3,
            telemetry=True,
            families=case.families,
        )

    costs = []
    for inspection in (tight, loose):
        prices = [
            candidate.scheduling_cost
            for row in inspection.rows
            for candidate in row.candidates
            if row.family == candidate.family == "dop853"
        ]
        assert len(prices) == len(case.batch.points)
        costs.append(sum(price for price in prices if price is not None))
    assert 0 < costs[1] < costs[0]
    routing = result.paths.routing["dop853"]
    assert routing.dp54_rows == len(case.batch.points)
    assert routing.estimated_cost == pytest.approx(costs[1])
