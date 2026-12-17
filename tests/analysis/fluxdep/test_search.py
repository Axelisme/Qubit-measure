"""Observable contracts of the fluxonium database search."""

from pathlib import Path
from threading import Event

import h5py
import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis.fluxdep.models import (
    TransitionDict,
    energy2transition,
    fit_model_energies,
)
from zcu_tools.analysis.fluxdep.search import (
    ParamBounds,
    SearchCancelled,
    SearchExecution,
    SpectrumPoints,
    search_database,
)
from zcu_tools.progress_bar import use_pbar_factory
from zcu_tools.progress_bar.backend.tqdm import TQDMProgressBar

_WINNER = (3.6, 0.95, 0.57)
_RUNNER = (5.2, 0.95, 0.57)
_BOUNDS = ParamBounds((3.6, 5.2), (0.95, 0.95), (0.57, 0.57))
_LINES: TransitionDict = {"transitions": [(0, 1)]}


def _frequencies(params: tuple[float, float, float], fluxs: NDArray[np.float64]):
    energies = fit_model_energies(params, np.mod(fluxs, 1.0), [_LINES])
    return energy2transition(energies, _LINES)[0][:, 0]


def _database(path: Path, params: list[tuple[float, float, float]]) -> str:
    grid = np.linspace(0, 1, 201)
    with h5py.File(path, "w") as file:
        file.create_dataset("fluxs", data=grid)
        file.create_dataset("params", data=params)
        file.create_dataset(
            "energies", data=[fit_model_energies(p, grid, [_LINES]) for p in params]
        )
    return str(path)


def _group(params: tuple[float, float, float], n: int, *, shift: int = 0):
    fluxs = np.linspace(0.18, 0.30, n) + shift
    return SpectrumPoints(fluxs, _frequencies(params, fluxs), 0.01, (0.0, 20.0))


@pytest.fixture
def database(tmp_path: Path):
    return _database(tmp_path / "spectra.h5", [_WINNER, _RUNNER, (4.0, 0.95, 0.9)])


def test_unused_lines_do_not_reorder_models_and_winner_explains_only_its_points(
    database: str,
):
    matching = _group(_WINNER, 8, shift=1)
    runner_points = _group(_RUNNER, 5)
    noise = SpectrumPoints(
        np.array([1.18, 1.24]), np.array([16.0, 17.0]), 0.01, (0.0, 20.0)
    )
    points = (matching, runner_points, noise)
    baseline = search_database(points, database, _LINES, _BOUNDS)
    more_lines: TransitionDict = {"transitions": [(0, 1), (0, 3), (0, 4)]}
    result = search_database(points, database, more_lines, _BOUNDS)
    assert result.params == baseline.params == _WINNER
    assert result.score == baseline.score > 0.0
    assert result.next_best is not None
    assert result.next_best.params == _RUNNER
    assert 0 < result.next_best.score < result.score
    assert result.explained.points == 8
    assert result.explained.total == 15
    assert [
        (line.transition, line.points) for line in result.explained.per_transition
    ] == [("transitions 0-1", 8), ("transitions 0-3", 0), ("transitions 0-4", 0)]
    np.testing.assert_array_equal(
        result.fluxs, np.concatenate([p.fluxs for p in points])
    )
    np.testing.assert_allclose(result.predicted_freqs[:8], matching.freqs, atol=0.001)
    np.testing.assert_array_equal(result.transition_indices, [0] * 8 + [-1] * 7)
    np.testing.assert_allclose(result.entry_params, [_WINNER, _RUNNER, [np.nan] * 3])
    assert result.entry_scores[0] > result.entry_scores[1] > 0
    assert np.isnan(result.entry_scores[2])


def test_nearby_candidates_do_not_make_a_runner_up(tmp_path: Path):
    near = (3.61, 0.95, 0.57)
    db = _database(tmp_path / "near.h5", [_WINNER, near])
    result = search_database([_group(_WINNER, 8)], db, _LINES, _BOUNDS)
    assert result.params == _WINNER
    assert result.next_best is None


def test_rescan_uses_full_cloud_and_refines_the_coarse_parameters(tmp_path: Path):
    # EC and EL fix the common scale; only refinement can move EJ off the entry.
    db = _database(tmp_path / "refine.h5", [(3.64, 0.95, 0.57)])
    points = _group((3.65, 0.95, 0.57), 1201)
    result = search_database([points], db, _LINES, _BOUNDS)
    assert result.entry_params[0, 0] == 3.64
    assert result.params[0] == pytest.approx(3.65, abs=0.002)
    assert result.explained.points == points.fluxs.size


def test_search_rejects_empty_cloud_before_loading_database():
    with pytest.raises(ValueError, match="No points selected"):
        search_database([], "missing.h5", _LINES, _BOUNDS)


def test_no_explained_points_raise_runtime_error(database: str):
    group = _group(_WINNER, 8)
    noise = SpectrumPoints(
        group.fluxs, np.full_like(group.fluxs, 19.0), 0.01, group.freq_range
    )
    with pytest.raises(RuntimeError, match="No parameters.*explain"):
        search_database([noise], database, _LINES, _BOUNDS)


def test_infeasible_bounds_raise_runtime_error(database: str):
    with pytest.raises(RuntimeError, match="No valid candidate"):
        search_database(
            [_group(_WINNER, 8)],
            database,
            _LINES,
            ParamBounds((100, 101), (100, 101), (100, 101)),
        )


def test_more_threads_than_numba_allows_gives_the_same_fit(database: str):
    points = [_group(_WINNER, 8)]
    single = search_database(points, database, _LINES, _BOUNDS)
    many = search_database(
        points, database, _LINES, _BOUNDS, execution=SearchExecution(n_jobs=100_000)
    )
    assert many.params == single.params
    assert many.score == single.score


def test_pre_cancel_does_not_load_database():
    with pytest.raises(SearchCancelled):
        search_database(
            [_group(_WINNER, 8)],
            "missing.h5",
            _LINES,
            _BOUNDS,
            execution=SearchExecution(cancel_requested=lambda: True),
        )


@pytest.mark.parametrize("interrupt", [False, True])
def test_stopping_after_progress_closes_bar_without_a_partial_result(
    database: str, interrupt: bool
):
    progressed = Event()
    closed = Event()

    class StoppingProgress(TQDMProgressBar):
        def update(self, value=1):
            progressed.set()
            if interrupt:
                raise KeyboardInterrupt
            super().update(value)

        def close(self):
            super().close()
            closed.set()

    expected = KeyboardInterrupt if interrupt else SearchCancelled
    with use_pbar_factory(StoppingProgress), pytest.raises(expected):
        search_database(
            [_group(_WINNER, 8)],
            database,
            _LINES,
            _BOUNDS,
            execution=SearchExecution(cancel_requested=progressed.is_set),
        )
    assert progressed.is_set()
    assert closed.is_set()


def test_cancel_predicate_failure_propagates(database: str):
    def broken_predicate() -> bool:
        raise LookupError("stop source failed")

    with pytest.raises(LookupError, match="stop source failed"):
        search_database(
            [_group(_WINNER, 8)],
            database,
            _LINES,
            _BOUNDS,
            execution=SearchExecution(cancel_requested=broken_predicate),
        )
