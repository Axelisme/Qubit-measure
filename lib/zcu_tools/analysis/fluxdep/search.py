"""Fluxonium database search, robust refinement, and cached database loading."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from h5py import File
from numba import config, get_num_threads, set_num_threads
from numpy.typing import NDArray
from scipy.optimize import least_squares

from zcu_tools.analysis.fluxdep.models import (
    TransitionDict,
    energy2linearform,
    fit_model_energies,
)
from zcu_tools.progress_bar import make_pbar

from ._search_scan import interpolation_weights, scan_batch
from ._search_score import PreparedPoints, prepare_points, score_lines
from ._search_score import SpectrumPoints as SpectrumPoints
from ._search_score import spectrum_points as spectrum_points
from .search_models import compile_transitions, count_max_evals, transition_labels


class SearchCancelled(RuntimeError):
    """A supplied cancellation predicate stopped search without a partial result."""


@dataclass(frozen=True)
class SearchExecution:
    """Caller-owned worker policy shared by GUI and Notebook search callers.

    n_jobs: Numba thread count; <=0 selects the configured maximum, default is 1.
    cancel_requested: Optional quick, worker-safe predicate. True at a search
    checkpoint raises SearchCancelled without returning partial results.
    Predicate exceptions propagate; None disables cooperative cancellation.
    """

    n_jobs: int = 1
    cancel_requested: Callable[[], bool] | None = None


@dataclass(frozen=True)
class ParamBounds:
    """EJ, EC and EL search intervals in GHz."""

    EJ: tuple[float, float]
    EC: tuple[float, float]
    EL: tuple[float, float]


@dataclass(frozen=True)
class FitCandidate:
    """One model and its excess explained flux length.

    params: (EJ, EC, EL) in GHz, within the supplied bounds.
    score: Nonnegative sum of above-chance transition gains, in Φ/Φ0.
    """

    params: tuple[float, float, float]
    score: float


@dataclass(frozen=True)
class TransitionResidual:
    """Absolute GHz residuals for one compiled transition.

    transition: Label ``category i-j``; duplicates remain separate entries.
    points: Number of input points attributed to this transition, including zero.
    mean, max: Mean and maximum absolute residual in GHz, or None for zero points.
    """

    transition: str
    points: int
    mean: float | None
    max: float | None


@dataclass(frozen=True)
class SearchQuality:
    """Quality of the winning candidate, without per-point arrays.

    mean: Mean absolute residual in GHz over all input points.
    outliers: Count of points with residual strictly above outlier_threshold.
    outlier_threshold: Three times mean, in GHz.
    per_transition: All compiled transitions in column order, even unused ones.
    """

    mean: float
    outliers: int
    outlier_threshold: float
    per_transition: tuple[TransitionResidual, ...]


@dataclass(frozen=True)
class TransitionPoints:
    """Attribution count for one transition slot.

    transition: Compiled label ``category i-j``; duplicates have separate slots.
    points: Number of observations explained by this transition, possibly zero.
    """

    transition: str
    points: int


@dataclass(frozen=True)
class ExplainedPoints:
    """Point counts for an above-chance fit.

    points: Number of explained observations, between zero and total.
    total: Number of input observations, including unexplained points.
    per_transition: Counts in compilation order, including zero-point transitions.
    """

    points: int
    total: int
    per_transition: tuple[TransitionPoints, ...]


@dataclass(frozen=True)
class DatabaseSearchResult:
    """Refined winner, point attribution, and coarse database diagnostics.

    params: Refined winning (EJ, EC, EL) in GHz.
    score: Sum of above-chance transition gains, in Φ/Φ0.
    next_best: Highest-scoring refined alternative at least 5% away on one
        parameter, or None if there is no such alternative.
    explained: Counts for the winner and every requested transition.
    fluxs, freqs: All input points in order, in unfolded Φ/Φ0 and GHz.
    predicted_freqs: Nearest predicted line's frequency for each point, in GHz.
    transition_indices: Explained line index into explained.per_transition per
        point, or -1 if unexplained. The nearest line may differ from this line.
    entry_params, entry_scores: Coarse-search scaled parameters (N, 3) in GHz
        and corresponding scores (N,) in Φ/Φ0, NaN for infeasible entries.
    bounds: Supplied limits in GHz.
    """

    params: tuple[float, float, float]
    score: float
    next_best: FitCandidate | None
    explained: ExplainedPoints
    fluxs: NDArray[np.float64]
    freqs: NDArray[np.float64]
    predicted_freqs: NDArray[np.float64]
    transition_indices: NDArray[np.int64]
    entry_params: NDArray[np.float64]
    entry_scores: NDArray[np.float64]
    bounds: ParamBounds


@lru_cache(maxsize=4)
def _load_database_cached(
    datapath: str, _mtime: float, _size: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Load (fluxs, params, energies) from a fluxonium database, cached on the file.

    The database file (~290 MB for the full grid) is re-read on every search; the
    GUI re-runs the search against the *same* database many times (each parameter
    tweak), so reading it once and serving the cached arrays cuts ~0.13 s off every
    repeat call. The cache key includes the file's mtime and size, so editing or
    regenerating the database invalidates the entry rather than serving stale data.
    The returned arrays are the cache's own copies — callers must NOT mutate them.
    """
    with File(datapath, "r") as file:
        if "fluxs" in file:
            # tolerated: Database schema makes fluxs a (P,) Dataset; h5py lookup also types Datatype.
            f_fluxs = file["fluxs"][:]  # pyright: ignore[reportIndexIssue]
        elif "flxs" in file:  # accepted misspelling in existing database files
            # tolerated: Legacy flxs is the same (P,) Dataset; h5py lookup also types Datatype.
            f_fluxs = file["flxs"][:]  # pyright: ignore[reportIndexIssue]
        else:
            raise KeyError("Database file must contain 'fluxs' or 'flxs' dataset.")
        # tolerated: Database params is an (N, 3) Dataset; h5py lookup also types Datatype.
        f_params = file["params"][:]  # pyright: ignore[reportIndexIssue]
        # tolerated: Database energies is an (N, P, M) Dataset; h5py lookup also types Datatype.
        f_energies = file["energies"][:]  # pyright: ignore[reportIndexIssue]
    assert isinstance(f_fluxs, np.ndarray)
    assert isinstance(f_params, np.ndarray)
    assert isinstance(f_energies, np.ndarray)
    return (
        np.ascontiguousarray(f_fluxs, dtype=np.float64),
        np.ascontiguousarray(f_params, dtype=np.float64),
        np.ascontiguousarray(f_energies, dtype=np.float64),
    )


def load_database(
    datapath: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Load (f_fluxs, f_params, f_energies) from a fluxonium database, file-cached.

    Stats the file for its (mtime, size) and serves a cached load when unchanged
    (see ``_load_database_cached``). Returns float64 C-contiguous arrays shared with
    the cache — treat them as read-only.
    """
    stat = os.stat(datapath)
    return _load_database_cached(datapath, stat.st_mtime, stat.st_size)


@dataclass(frozen=True)
class _RefinedFit:
    # Retain final predictions so database diagnostics don't simulate the model again.
    candidate: FitCandidate
    predictions: NDArray[np.float64]
    assigned: NDArray[np.int64]


def _check_cancellation(cancel_requested: Callable[[], bool] | None) -> None:
    if cancel_requested is not None and cancel_requested():
        raise SearchCancelled("database search cancelled")


def _project_refinement_lines(
    fluxs: NDArray[np.float64],
    grid: NDArray[np.float64],
    signed_lines: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Interpolate periodic lines before taking magnitudes, preserving offset cusps."""
    folded = np.mod(fluxs, 1.0)
    return np.abs(
        np.stack([np.interp(folded, grid, line) for line in signed_lines.T], axis=1)
    )


def refine_params(
    points: Sequence[SpectrumPoints],
    params: tuple[float, float, float],
    transitions: TransitionDict,
    bounds: ParamBounds,
    *,
    cancel_requested: Callable[[], bool] | None = None,
) -> FitCandidate:
    """Refine a nearby GHz (EJ, EC, EL) guess using only above-chance assignments.

    Supply selected points grouped by spectrum and at least one valid transition.
    bounds supplies finite, nonnegative GHz intervals; equal endpoints fix a
    parameter. The finite positive initial guess must be inside those intervals.
    Reassign points before each robust least-squares pass and stop at the current
    value when fewer than ten points are explained. Return the final model and
    score (zero if nothing is explained). Invalid inputs raise ValueError.
    Call the optional quick cancellation predicate before simulating energies;
    True raises SearchCancelled. KeyboardInterrupt propagates without a result.
    """
    _check_cancellation(cancel_requested)
    initial = np.array(params, dtype=np.float64)
    lower, upper = np.array([bounds.EJ, bounds.EC, bounds.EL], dtype=np.float64).T
    if not (
        np.isfinite(initial).all()
        and np.all(initial > 0)
        and np.isfinite(lower).all()
        and np.isfinite(upper).all()
        and np.all((lower >= 0) & (lower <= initial) & (initial <= upper))
    ):
        raise ValueError(
            "initial params must be positive and within finite nonnegative bounds"
        )
    if compile_transitions(transitions, count_max_evals(transitions))[0].size == 0:
        raise ValueError("refinement requires at least one transition")
    prepared = prepare_points(points)
    if prepared.fluxs.size == 0:
        return FitCandidate(params, 0.0)
    return _refine_prepared(
        prepared, initial, transitions, bounds, cancel_requested
    ).candidate


def _refine_prepared(
    prepared: PreparedPoints,
    initial: NDArray[np.float64],
    transitions: TransitionDict,
    bounds: ParamBounds,
    cancel_requested: Callable[[], bool] | None,
) -> _RefinedFit:
    lower, upper = np.array([bounds.EJ, bounds.EC, bounds.EL], dtype=np.float64).T
    grid = np.linspace(0.0, 1.0, 201)

    def curves(p: NDArray[np.float64]) -> NDArray[np.float64]:
        _check_cancellation(cancel_requested)
        energies = fit_model_energies(
            (float(p[0]), float(p[1]), float(p[2])), grid, [transitions]
        )
        linear, offsets = energy2linearform(energies, transitions)
        return linear + offsets

    def assign(p: NDArray[np.float64]):
        signed = curves(p)
        step = 0.001
        forward = _project_refinement_lines(prepared.fluxs + step, grid, signed)
        backward = _project_refinement_lines(prepared.fluxs - step, grid, signed)
        predicted = _project_refinement_lines(prepared.fluxs, grid, signed)
        score, assigned = score_lines(
            prepared, predicted, (forward - backward) / (2 * step)
        )
        return score, assigned, predicted

    free = lower < upper

    def fit_assigned(
        start: NDArray[np.float64],
        assignments: NDArray[np.int64],
        width: float,
    ) -> NDArray[np.float64]:
        explained = assignments >= 0
        fluxs, freqs = prepared.fluxs[explained], prepared.freqs[explained]
        lines = assignments[explained]
        rows = np.arange(lines.size)

        def residuals(p: NDArray[np.float64]) -> NDArray[np.float64]:
            full = start.copy()
            full[free] = p
            predicted = _project_refinement_lines(fluxs, grid, curves(full))
            return predicted[rows, lines] - freqs

        result = least_squares(
            residuals,
            start[free],
            bounds=(lower[free], upper[free]),
            loss="cauchy",
            f_scale=width,
            x_scale=start[free],
            diff_step=1e-4,
        )
        fitted = start.copy()
        fitted[free] = result.x
        return fitted

    estimate = initial
    score, assigned, predictions = assign(estimate)
    for width in (0.030, 0.010, 0.004):
        if np.count_nonzero(assigned >= 0) < 10 or not free.any():
            break
        estimate = fit_assigned(estimate, assigned, width)
        score, assigned, predictions = assign(estimate)
    _check_cancellation(cancel_requested)
    return _RefinedFit(FitCandidate(_params(estimate), score), predictions, assigned)


def _params(values: NDArray[np.float64]) -> tuple[float, float, float]:
    return float(values[0]), float(values[1]), float(values[2])


def _coarse_points(points: PreparedPoints) -> PreparedPoints:
    size = points.fluxs.size
    keep = max(size // 8, 1000)
    if size <= keep:
        return points
    idx = np.linspace(0, size - 1, keep, dtype=np.int64)
    factor = size / keep
    return PreparedPoints(
        points.fluxs[idx],
        points.freqs[idx],
        points.slopes[idx],
        points.weights[idx] * factor,
        points.freq_lows[idx],
        points.freq_highs[idx],
        points.chance_mean[idx] * factor,
        points.chance_variance[idx] * factor**2,
    )


@dataclass(frozen=True)
class _ScaleScan:
    """Share the grid and compiled transitions across both passes of the scan."""

    grid: NDArray[np.float64]
    grid_indices: NDArray[np.int64]
    energies: NDArray[np.float64]
    transitions: tuple[NDArray[np.int32], NDArray[np.float64], NDArray[np.float64]]

    def score_entries(
        self,
        points: PreparedPoints,
        entries: NDArray[np.int64],
        intervals: NDArray[np.float64],
        advance: Callable[[int], None],
    ) -> NDArray[np.float64]:
        # Index only one batch, keeping flux-grid energies and slopes bounded.
        projection = interpolation_weights(points.fluxs, self.grid)
        scoring = (
            points.freqs,
            points.slopes,
            points.weights,
            points.freq_lows,
            points.freq_highs,
            points.chance_mean,
            points.chance_variance,
        )
        out = np.empty((entries.size, 2))
        for start in range(0, entries.size, 64):
            stop = min(start + 64, entries.size)
            batch = self.energies[entries[start:stop, None], self.grid_indices]
            gradients = np.gradient(batch, self.grid, axis=1)
            out[start:stop] = scan_batch(
                (batch, gradients),
                intervals[start:stop],
                self.transitions,
                projection,
                scoring,
            )
            advance(stop - start)
        return out


def _feasible_scales(params: NDArray[np.float64], bounds: ParamBounds):
    lower, upper = np.array([bounds.EJ, bounds.EC, bounds.EL], dtype=np.float64).T
    if not np.isfinite([lower, upper]).all():
        raise ValueError("parameter bounds must be finite")
    if not np.isfinite(params).all() or (params <= 0).any():
        raise ValueError("database parameters must be finite and positive")
    hi = np.min(upper / params, axis=1)
    # A logarithmic grid cannot start at zero. When no lower bound is
    # positive, start at floating-point precision relative to the upper scale.
    lo = np.maximum(np.max(lower / params, axis=1), hi * np.finfo(float).eps)
    entries = np.flatnonzero((lo > 0) & (lo <= hi) & np.all(lower <= upper))
    if not entries.size:
        raise RuntimeError(
            "No valid candidate found in database (all parameter bounds infeasible)."
        )
    return entries, np.column_stack((lo[entries], hi[entries]))


def _scan_passes(
    scan: _ScaleScan,
    points: PreparedPoints,
    entries: NDArray[np.int64],
    intervals: NDArray[np.float64],
    execution: SearchExecution,
):
    coarse = _coarse_points(points)
    retained = min(300, entries.size)
    rescan = coarse is not points
    bar = make_pbar(
        total=entries.size + (retained if rescan else 0), desc="Searching..."
    )
    previous_threads = get_num_threads()

    def advance(count: int) -> None:
        bar.update(count)
        _check_cancellation(execution.cancel_requested)

    try:
        # Numba loads the configured maximum dynamically at import time.
        maximum = int(vars(config)["NUMBA_NUM_THREADS"])
        set_num_threads(execution.n_jobs if execution.n_jobs > 0 else maximum)
        _check_cancellation(execution.cancel_requested)
        all_coarse = scan.score_entries(coarse, entries, intervals, advance)
        keep = np.argsort(-all_coarse[:, 0], kind="stable")[:retained]
        if not rescan:
            return all_coarse, keep, all_coarse[keep]
        bar.set_description("Rescoring...")
        scale = all_coarse[keep, 1]
        close = np.column_stack((scale * 0.97, scale * 1.03))
        close[:, 0] = np.maximum(close[:, 0], intervals[keep, 0])
        close[:, 1] = np.minimum(close[:, 1], intervals[keep, 1])
        full = scan.score_entries(points, entries[keep], close, advance)
        return all_coarse, keep, full
    finally:
        set_num_threads(previous_threads)
        bar.close()


def _distinct(params, other) -> bool:
    return any(abs(p / q - 1.0) >= 0.05 for p, q in zip(params, other, strict=True))


def _refine_finalists(points, params, scores, transitions, bounds, cancel_requested):
    seeds = []
    for idx in np.argsort(-scores, kind="stable"):
        seed = params[idx]
        if all(_distinct(seed, old) for old in seeds):
            seeds.append(seed)
            if len(seeds) == 3:
                break
    return sorted(
        (
            _refine_prepared(points, seed, transitions, bounds, cancel_requested)
            for seed in seeds
        ),
        key=lambda fit: -fit.candidate.score,
    )


def _winning_result(
    finalists: Sequence[_RefinedFit],
    points: PreparedPoints,
    labels: tuple[str, ...],
    coarse: tuple[NDArray[np.float64], NDArray[np.float64]],
    bounds: ParamBounds,
) -> DatabaseSearchResult:
    best = finalists[0]
    if best.candidate.score <= 0.0:
        raise RuntimeError("No parameters within the bounds explain these points.")
    best_params = best.candidate.params
    next_best = next(
        (
            fit.candidate
            for fit in finalists[1:]
            if _distinct(fit.candidate.params, best_params)
        ),
        None,
    )
    explained = best.assigned >= 0
    counts = np.bincount(best.assigned[explained], minlength=len(labels))
    nearest = np.argmin(np.abs(best.predictions - points.freqs[:, None]), axis=1)
    return DatabaseSearchResult(
        params=best_params,
        score=best.candidate.score,
        next_best=next_best,
        explained=ExplainedPoints(
            int(np.count_nonzero(explained)),
            points.freqs.size,
            tuple(
                TransitionPoints(label, int(n))
                for label, n in zip(labels, counts, strict=True)
            ),
        ),
        fluxs=points.fluxs,
        freqs=points.freqs,
        predicted_freqs=best.predictions[np.arange(nearest.size), nearest],
        transition_indices=best.assigned,
        entry_params=coarse[0],
        entry_scores=coarse[1],
        bounds=bounds,
    )


def search_database(
    points: Sequence[SpectrumPoints],
    datapath: str,
    transitions: TransitionDict,
    bounds: ParamBounds,
    *,
    execution: SearchExecution | None = None,
) -> DatabaseSearchResult:
    """Find and refine models from a fluxonium HDF5 database at datapath.

    Group picked points by spectrum to preserve each scan's spacing and window.
    Supply transitions in their named categories and EJ/EC/EL bounds in GHz.
    Empty points raise ValueError; infeasible bounds or no model explaining the
    data raise RuntimeError. File, transition, and numerical failures propagate.
    The execution policy sets Numba threads (default one) and a stop predicate.
    Cancellation between scan batches or model evaluations raises SearchCancelled;
    KeyboardInterrupt also propagates, never returning a partial result.
    """
    execution = SearchExecution() if execution is None else execution
    _check_cancellation(execution.cancel_requested)
    if not any(group.fluxs.size for group in points):
        raise ValueError("No points selected for database search.")
    prepared = prepare_points(points)
    flux_grid, entry_params, energies = load_database(datapath)
    _check_cancellation(execution.cancel_requested)
    entries, intervals = _feasible_scales(entry_params, bounds)
    levels = energies.shape[2]
    compiled = compile_transitions(transitions, levels)
    if not compiled[0].size:
        raise RuntimeError(
            "No parameters within the bounds explain these points (no transitions)."
        )
    grid, grid_indices = np.unique(flux_grid, return_index=True)
    if grid.size < 2:
        raise ValueError("database requires at least two distinct flux grid values")
    scan = _ScaleScan(grid, grid_indices, energies, compiled)
    coarse, keep, full = _scan_passes(scan, prepared, entries, intervals, execution)
    if not np.any(full[:, 0] > 0):
        raise RuntimeError("No parameters within the bounds explain these points.")
    lower, upper = np.array([bounds.EJ, bounds.EC, bounds.EL], dtype=np.float64).T
    scaled = np.clip(entry_params[entries[keep]] * full[:, 1:2], lower, upper)
    finalists = _refine_finalists(
        prepared, scaled, full[:, 0], transitions, bounds, execution.cancel_requested
    )
    coarse_params, coarse_scores = (
        np.full_like(entry_params, np.nan),
        np.full(entry_params.shape[0], np.nan),
    )
    coarse_params[entries] = np.clip(
        entry_params[entries] * coarse[:, 1:2], lower, upper
    )
    coarse_scores[entries] = coarse[:, 0]
    _check_cancellation(execution.cancel_requested)
    return _winning_result(
        finalists,
        prepared,
        transition_labels(transitions, levels),
        (coarse_params, coarse_scores),
        bounds,
    )
