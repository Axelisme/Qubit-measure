"""Exact fluxonium database search and cached database loading."""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from h5py import File
from numba import set_num_threads
from numpy.typing import NDArray
from scipy.optimize import least_squares

from zcu_tools.analysis.fluxdep.models import (
    TransitionDict,
    energy2linearform,
    fit_model_energies,
)
from zcu_tools.progress_bar import make_pbar

from ._search_score import SpectrumPoints as SpectrumPoints
from ._search_score import prepare_points, score_lines
from ._search_score import spectrum_points as spectrum_points
from .search_models import compile_transitions, count_max_evals, transition_labels


class SearchCancelled(RuntimeError):
    """A supplied cancellation predicate stopped search without a partial result."""


@dataclass(frozen=True)
class SearchExecution:
    """Caller-owned worker policy shared by GUI and Notebook search callers.

    n_jobs: Numba thread count; <=0 selects available CPUs, default is 1.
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
class DatabaseSearchResult:
    """Best fit and per-entry diagnostics; arrays are shared, not copied.

    params: Winning (EJ, EC, EL) in GHz, after applying best_scale.
    best_distance: Search objective, the mean absolute GHz residual.
    best_scale, best_index: Winning scale and zero-based database entry index.
    entry_results: (entries, 2) distance/scale diagnostics; pruned entries retain
        a distance lower bound and NaN scale.
    entry_params: Unscaled database parameters, shape (entries, 3), in GHz.
    fluxs, freqs: Paired input points (flux modulo one and frequency in GHz).
    predicted_freqs: Nearest predicted transition frequency per point, in GHz.
    bounds: Supplied parameter bounds in GHz.
    transition_indices: Per-point zero-based indices into quality.per_transition;
        equal-distance ties select the first compiled transition.
    residuals: Per-point absolute frequency residuals, in GHz.
    outlier_mask: Per-point residual > quality.outlier_threshold.
    quality: Compact residual summary of the winning model.
    """

    params: tuple[float, float, float]
    best_distance: float
    best_scale: float
    best_index: int
    entry_results: NDArray[np.float64]
    entry_params: NDArray[np.float64]
    fluxs: NDArray[np.float64]
    freqs: NDArray[np.float64]
    predicted_freqs: NDArray[np.float64]
    bounds: ParamBounds
    transition_indices: NDArray[np.int64]
    residuals: NDArray[np.float64]
    outlier_mask: NDArray[np.bool_]
    quality: SearchQuality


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
class _PreparedSearch:
    fluxs: NDArray[np.float64]
    params: NDArray[np.float64]
    energies: NDArray[np.float64]
    pairs: NDArray[np.int32]
    coeffs: NDArray[np.float64]
    offsets: NDArray[np.float64]
    idxs: NDArray[np.int64]
    ws: NDArray[np.float64]
    interpolated: NDArray[np.float64]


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

    grid = np.linspace(0.0, 1.0, 201)

    def curves(p: NDArray[np.float64]) -> NDArray[np.float64]:
        _check_cancellation(cancel_requested)
        energies = fit_model_energies(
            (float(p[0]), float(p[1]), float(p[2])), grid, [transitions]
        )
        linear, offsets = energy2linearform(energies, transitions)
        return linear + offsets

    def assign(p: NDArray[np.float64]) -> tuple[float, NDArray[np.int64]]:
        signed = curves(p)
        step = 0.001
        forward = _project_refinement_lines(prepared.fluxs + step, grid, signed)
        backward = _project_refinement_lines(prepared.fluxs - step, grid, signed)
        predicted = _project_refinement_lines(prepared.fluxs, grid, signed)
        return score_lines(prepared, predicted, (forward - backward) / (2 * step))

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
    score, assigned = assign(estimate)
    for width in (0.030, 0.010, 0.004):
        if np.count_nonzero(assigned >= 0) < 10 or not free.any():
            break
        estimate = fit_assigned(estimate, assigned, width)
        score, assigned = assign(estimate)
    _check_cancellation(cancel_requested)
    return FitCandidate(
        (float(estimate[0]), float(estimate[1]), float(estimate[2])), score
    )


def _prepare_search(
    fluxs: NDArray[np.float64],
    datapath: str,
    transitions: TransitionDict,
    cancel_requested: Callable[[], bool] | None,
) -> _PreparedSearch:
    """Load and interpolate only levels referenced by compiled transitions."""
    from .search_njit import _apply_interp, _interp_weights

    # Load the database (file-cached: the GUI re-runs the search against the same
    # database on every parameter tweak, so the ~290 MB read is amortised).
    f_fluxs, f_params, f_energies = load_database(datapath)
    _check_cancellation(cancel_requested)
    M = f_energies.shape[2]

    # Pre-compile transitions once so the hot loop calls only nogil njit code.
    tr_pairs, tr_coeffs, tr_offsets = compile_transitions(transitions, M)

    # Only the energy levels actually referenced by the transitions enter the
    # linear form, so interpolate (and carry into the parallel kernel) just those
    # levels instead of all M. This shrinks the interpolated array — for the usual
    # 0->1/0->2/1->2 set that is 3 of 15 levels, a ~5x smaller working set — which
    # both speeds the interpolation and lets the bandwidth-bound parallel kernel
    # scale better. The transition pairs are remapped to the reduced level index
    # space so the linear form is numerically identical.
    used_levels = np.unique(tr_pairs.reshape(-1)) if tr_pairs.size else np.arange(M)
    level_pos = np.full(M, -1, dtype=np.int64)
    level_pos[used_levels] = np.arange(used_levels.shape[0])
    tr_pairs_reduced = level_pos[tr_pairs].astype(np.int32)

    # Interpolate points. f_fluxs is strictly increasing and shared across all
    # entries, so precompute (idx, w) once then apply with a parallel njit
    # kernel — avoids N*M Python-level np.interp calls.
    fluxs = np.mod(fluxs, 1.0)
    fluxs_c = np.ascontiguousarray(fluxs, dtype=np.float64)
    idxs, ws = _interp_weights(fluxs_c, f_fluxs)
    energies_used = np.ascontiguousarray(f_energies[:, :, used_levels])
    sf_energies = _apply_interp(energies_used, idxs, ws)
    _check_cancellation(cancel_requested)

    return _PreparedSearch(
        fluxs,
        f_params,
        f_energies,
        tr_pairs_reduced,
        tr_coeffs,
        tr_offsets,
        idxs,
        ws,
        sf_energies,
    )


def _scan_candidates(
    prepared: _PreparedSearch,
    freqs: NDArray[np.float64],
    bounds: ParamBounds,
    n_jobs: int,
    cancel_requested: Callable[[], bool] | None,
) -> tuple[int, float, float, NDArray[np.float64], NDArray[np.float64], bool]:
    """Scan feasible entries while keeping the progress and interruption behavior."""
    from .search_njit import _lower_bound_kernel, search_one_entry

    f_params, sf_energies = prepared.params, prepared.interpolated
    tr_pairs_reduced, tr_coeffs, tr_offsets = (
        prepared.pairs,
        prepared.coeffs,
        prepared.offsets,
    )
    EJb, ECb, ELb = bounds.EJ, bounds.EC, bounds.EL
    # Initialize variables
    best_idx, best_scale, best_dist = 0, 1.0, np.inf
    best_params = np.full(3, np.nan)
    # results[i] = (mean distance, scale) per entry. The exact path fills only the
    # entries it actually searches (the prune skips provably-worse ones); the rest
    # keep their lower bound (a valid distance floor) for the diagnostic scatter.
    results = np.full((f_params.shape[0], 2), np.nan)

    # Ensure contiguous float64 for njit signature.
    sf_energies_c = np.ascontiguousarray(sf_energies, dtype=np.float64)
    f_params_c = np.ascontiguousarray(f_params, dtype=np.float64)
    freqs_c = np.ascontiguousarray(freqs, dtype=np.float64)

    set_num_threads(n_jobs if n_jobs > 0 else (os.cpu_count() or 1))

    # Exact search with a lower-bound prune. The objective per entry is
    # F(a) = mean_i min_j |A_i - |a*B_ij + C_ij||; ``entry_lower_bound`` gives a
    # valid floor LB(entry) <= min_a F(a) in O(N*K²). Searching entries in
    # increasing-LB order while tracking the incumbent best distance lets us STOP
    # once LB > incumbent — every remaining entry provably cannot beat it, so the
    # winner is IDENTICAL to scanning all entries, but typically only a tiny
    # fraction are fully searched (the true match sorts to the front and drives
    # the incumbent to ~0). The parallel LB pass is cheap; the exact per-entry
    # ``candidate_breakpoint_search`` is the part we avoid for pruned entries.
    lbs = _lower_bound_kernel(
        sf_energies_c,
        f_params_c,
        tr_pairs_reduced,
        tr_coeffs,
        tr_offsets,
        freqs_c,
        EJb[0],
        EJb[1],
        ECb[0],
        ECb[1],
        ELb[0],
        ELb[1],
    )
    _check_cancellation(cancel_requested)
    results[:, 0] = lbs  # unsearched entries keep their LB for the scatter
    order = np.argsort(lbs)
    idx_bar = make_pbar(total=f_params.shape[0], desc="Searching...")
    searched = 0
    interrupted = False
    # Retain scan/progress interrupts, but let a predicate's interrupt propagate.
    checking_cancellation = False
    try:
        for oi in order:
            checking_cancellation = cancel_requested is not None
            _check_cancellation(cancel_requested)
            checking_cancellation = False
            oi = int(oi)
            lb = lbs[oi]
            if not np.isfinite(lb) or lb > best_dist:
                break  # all remaining entries have LB >= this -> cannot win
            p0, p1, p2 = f_params[oi]
            a_min = max(EJb[0] / p0, ECb[0] / p1, ELb[0] / p2)
            a_max = min(EJb[1] / p0, ECb[1] / p1, ELb[1] / p2)
            d, a = search_one_entry(
                sf_energies_c[oi],
                tr_pairs_reduced,
                tr_coeffs,
                tr_offsets,
                freqs_c,
                a_min,
                a_max,
            )
            results[oi] = d, a
            searched += 1
            if searched % 64 == 0:
                idx_bar.update(64)
            if d < best_dist:
                best_dist, best_scale, best_idx = d, a, oi
                best_params = f_params[oi] * a
            checking_cancellation = cancel_requested is not None
            _check_cancellation(cancel_requested)
            checking_cancellation = False
        idx_bar.set_description("Done! ")
    except KeyboardInterrupt:
        if checking_cancellation:
            raise
        interrupted = True
    finally:
        idx_bar.close()

    return best_idx, best_scale, best_dist, best_params, results, interrupted


def _attribute_points(
    freqs: NDArray[np.float64],
    energies: NDArray[np.float64],
    scale: float,
    transitions: TransitionDict,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    Bs, Cs = energy2linearform(energies, transitions)
    fs = np.abs(scale * Bs + Cs)
    dists = np.abs(fs - freqs[:, None])
    indices = np.argmin(dists, axis=1).astype(np.int64)
    return fs[np.arange(len(freqs)), indices], indices


def _summarize_residuals(
    residuals: NDArray[np.float64],
    indices: NDArray[np.int64],
    labels: tuple[str, ...],
) -> tuple[SearchQuality, NDArray[np.bool_]]:
    mean = float(np.mean(residuals))
    threshold = 3.0 * mean
    outlier_mask = residuals > threshold
    summaries = []
    for index, label in enumerate(labels):
        assigned = residuals[indices == index]
        summaries.append(
            TransitionResidual(
                transition=label,
                points=int(assigned.size),
                mean=float(np.mean(assigned)) if assigned.size else None,
                max=float(np.max(assigned)) if assigned.size else None,
            )
        )
    return (
        SearchQuality(
            mean, int(np.count_nonzero(outlier_mask)), threshold, tuple(summaries)
        ),
        outlier_mask,
    )


def search_database(
    fluxs: NDArray[np.float64],
    freqs: NDArray[np.float64],
    datapath: str,
    transitions: TransitionDict,
    bounds: ParamBounds,
    *,
    execution: SearchExecution | None = None,
) -> DatabaseSearchResult:
    """Search a fluxonium HDF5 database for exact scale candidates.

    fluxs and freqs are paired one-dimensional flux/GHz arrays. transitions
    describes allowed level pairs; bounds supplies EJ/EC/EL intervals in GHz.
    execution supplies the Numba thread count and optional stop predicate.
    None uses one Numba thread without cooperative cancellation.
    Return the best candidate and numeric diagnostics; infeasible bounds raise
    RuntimeError. File, transition, and numerical failures propagate.

    execution.cancel_requested is a quick worker-safe predicate owned by the caller.
    True at a checkpoint raises SearchCancelled, never a partial result.
    Predicate exceptions propagate. Checks surround preparation, lower-bound
    scanning, exact-entry work and diagnostic reconstruction; an in-flight
    HDF5/Numba call must return first, so cancellation has no fixed latency.
    None disables cooperative cancellation. KeyboardInterrupt during exact
    scanning still returns the best-so-far result with a RuntimeWarning.
    """
    from .search_njit import _apply_interp

    execution = SearchExecution() if execution is None else execution
    cancel_requested = execution.cancel_requested
    _check_cancellation(cancel_requested)
    prepared = _prepare_search(fluxs, datapath, transitions, cancel_requested)
    fluxs = prepared.fluxs
    f_params, f_energies = prepared.params, prepared.energies
    idxs, ws = prepared.idxs, prepared.ws

    best_idx, best_scale, best_dist, best_params, results, interrupted = (
        _scan_candidates(prepared, freqs, bounds, execution.n_jobs, cancel_requested)
    )

    if not np.isfinite(best_dist):
        raise RuntimeError(
            "No valid candidate found in database (all parameter bounds infeasible)."
        )
    if interrupted:
        warnings.warn(
            "Database search was interrupted; returning the best-so-far partial result.",
            RuntimeWarning,
            stacklevel=2,
        )

    # Reconstruct the full transition prediction for the diagnostic builder.
    best_full = _apply_interp(
        np.ascontiguousarray(f_energies[best_idx : best_idx + 1]), idxs, ws
    )[0]
    p_freqs, transition_indices = _attribute_points(
        freqs, best_full, best_scale, transitions
    )
    residuals = np.abs(p_freqs - freqs)
    quality, outlier_mask = _summarize_residuals(
        residuals,
        transition_indices,
        transition_labels(transitions, best_full.shape[1]),
    )
    _check_cancellation(cancel_requested)
    return DatabaseSearchResult(
        params=(float(best_params[0]), float(best_params[1]), float(best_params[2])),
        best_distance=float(best_dist),
        best_scale=float(best_scale),
        best_index=best_idx,
        entry_results=results,
        entry_params=f_params,
        fluxs=fluxs,
        freqs=freqs,
        predicted_freqs=p_freqs,
        bounds=bounds,
        transition_indices=transition_indices,
        residuals=residuals,
        outlier_mask=outlier_mask,
        quality=quality,
    )
