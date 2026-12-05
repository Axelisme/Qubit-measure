"""Bounded, centered variable projection for the free-delay hanger model."""

from dataclasses import dataclass
from itertools import product
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.signal import find_peaks, savgol_filter

from ._delay import is_uniform_frequency_grid, max_grid_offset_error
from .base import validate_complex_fit_inputs

_DELAY_LOCAL_TURNS = 1.05
_MAX_LOG_AMPLITUDE_SLOPE = 5.0
_MAX_DELAY_SEARCH_TURNS = 1200
_MAX_DEFAULT_SEARCH_RADIUS = 100.0
_MAX_REFINEMENTS = 4
_CLOSE_FIT_EVIDENCE = 10.0


@dataclass(frozen=True)
class HangerDelayDiagnostics:
    """Delay evidence from a projected hanger fit, in inverse frequency units.

    ``status`` distinguishes a uniform-grid alias, an inconclusive search
    (including a proven gapped-grid alias), and a resolved searched branch.
    ``alias_period`` is the spacing of equivalent delays on a uniform grid, or
    None. ``prior_conflict`` means the supplied prior is outside the local
    refinement interval of the returned representative; False if no prior.
    """

    status: Literal[
        "uniform_alias", "ambiguous_searched_branches", "best_searched_branch"
    ]
    alias_period: float | None
    prior_conflict: bool

    @property
    def identifiable(self) -> bool:
        """Whether the trace supports a delay branch compatible with the prior."""
        return self.status == "best_searched_branch" and not self.prior_conflict


@dataclass(frozen=True)
class _Sweep:
    freqs: NDArray[np.float64]
    span: float
    reference: float
    amplitude: float
    x: NDArray[np.float64]
    y: NDArray[np.complex128]

    @classmethod
    def from_iq(
        cls, freqs: NDArray[np.float64], signals: NDArray[np.complex128]
    ) -> "_Sweep":
        span = validate_complex_fit_inputs(freqs, signals)
        if len(freqs) < 9:
            raise ValueError("projected hanger fit needs at least nine IQ samples")
        if freqs[0] > freqs[-1]:
            freqs, signals = freqs[::-1], signals[::-1]
        if not np.isfinite(span) or np.any(np.diff(freqs) <= 0):
            raise ValueError(
                "projected hanger fit requires a finite strictly monotonic frequency grid"
            )
        reference = float(freqs[0] + 0.5 * span)
        amplitude = float(np.sqrt(np.mean(np.abs(signals) ** 2)))
        if not np.isfinite(amplitude) or amplitude == 0.0:
            raise ValueError("projected hanger fit requires nonzero finite IQ power")
        return cls(
            freqs,
            span,
            reference,
            amplitude,
            (freqs - reference) / span,
            signals / amplitude,
        )

    def project(
        self, coordinates: NDArray[np.float64]
    ) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]]:
        """Solve the two complex coefficients, broadcasting over coordinate rows."""
        center, log_width, delay_turns, slope = np.moveaxis(coordinates, -1, 0)[
            ..., None
        ]
        envelope = np.exp((slope - 2j * np.pi * delay_turns) * self.x)
        pole = 1 / (1 + 2j * (self.x - center) / np.exp(log_width))
        weight = np.abs(envelope) ** 2
        weight_sum = np.sum(weight, axis=-1, keepdims=True)
        # Orthogonalize the pole column against the envelope before the solve.
        mean_pole = np.sum(weight * pole, axis=-1, keepdims=True) / weight_sum
        centered_pole = envelope * (pole - mean_pole)
        background_mean = (
            np.sum(envelope.conj() * self.y, axis=-1, keepdims=True) / weight_sum
        )
        b = np.sum(centered_pole.conj() * self.y, axis=-1, keepdims=True) / np.sum(
            np.abs(centered_pole) ** 2, axis=-1, keepdims=True
        )
        a = background_mean - mean_pole * b
        residual = envelope * background_mean + centered_pole * b - self.y
        return residual, a[..., 0], b[..., 0]

    def shape_starts(self) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
        mag = np.log(np.maximum(np.abs(self.y), 1e-8))
        outer = np.abs(self.x) >= 0.32
        z = self.x[outer] - np.mean(self.x[outer])
        slope = float(np.clip(np.dot(z, mag[outer]) / np.dot(z, z), -4, 4))
        trace = mag - slope * self.x
        smooth = np.asarray(savgol_filter(trace, 7, 2), dtype=np.float64)
        high, low = float(self.x[np.argmax(smooth)]), float(self.x[np.argmin(smooth)])
        contrast = np.abs(smooth - np.median(smooth))
        peaks, _ = find_peaks(contrast, distance=max(3, len(self.x) // 30))
        centers = [
            high,
            low,
            (high + low) / 2,
            float(self.x[np.argmax(trace)]),
            float(self.x[np.argmin(trace)]),
            0.0,
        ]
        centers.extend(map(float, self.x[peaks[np.argsort(contrast[peaks])[-3:]]]))
        min_width = max(2 * float(np.min(np.diff(self.x))), 0.004)
        widths = np.geomspace(min_width, 0.55, 7)
        return np.unique(np.clip(centers, -0.49, 0.49)), np.log(widths), slope


@dataclass(frozen=True)
class _DelayStarts:
    turns: list[float]
    alias_period_turns: float | None = None
    at_search_edge: bool = False


def _uniform_delay_starts(sweep: _Sweep, unit: NDArray[np.complex128]) -> _DelayStarts:
    gaps = np.diff(sweep.x)
    period = 1.0 / float(np.median(gaps))
    # Off-resonance phase differences mostly measure cable phase.
    outer = np.abs((sweep.x[1:] + sweep.x[:-1]) / 2) > 0.26
    around = (
        -np.angle(np.sum(unit[outer] if np.any(outer) else unit)) * period / (2 * np.pi)
    )
    delta = (
        -np.median(np.angle(unit * np.exp(2j * np.pi * around * gaps)))
        * period
        / (2 * np.pi)
    )
    return _DelayStarts(
        [float(around + delta), float(around)], alias_period_turns=period
    )


def _search_delay_starts(
    sweep: _Sweep, unit: NDArray[np.complex128], radius_cap: float
) -> _DelayStarts:
    gaps = np.diff(sweep.x)
    rough = float(np.median(-np.angle(unit) / (2 * np.pi * gaps)))
    # Limit both the radius and the number of phase-coherence grid points.
    radius = min(2 * len(sweep.x), _MAX_DELAY_SEARCH_TURNS, radius_cap * sweep.span)
    steps = int(np.ceil(8 * radius))
    turns = rough + np.linspace(-radius, radius, 2 * steps + 1)
    scores = np.empty(len(turns))
    batch_size = min(256, max(1, 262_144 // len(gaps)))
    for i in range(0, len(turns), batch_size):
        batch = turns[i : i + batch_size, None]
        scores[i : i + len(batch)] = np.einsum(
            "ij,j->i",
            np.exp(2j * np.pi * batch * gaps),
            unit,
        ).real / len(gaps)
    peaks, _ = find_peaks(scores, distance=8)
    best = int(np.argmax(scores))
    edge = best in (0, len(turns) - 1)
    branches = [float(turns[i]) for i in peaks[np.argsort(scores[peaks])[-4:][::-1]]]
    if edge:
        branches = [float(turns[best]), *branches[:3]]
    if all(abs(rough - branch) > 0.6 for branch in branches):
        branches.append(rough)
    return _DelayStarts(branches, at_search_edge=edge)


def _delay_starts(
    sweep: _Sweep, prior: float | None, radius_cap: float
) -> _DelayStarts:
    pairs = sweep.y[1:] * sweep.y[:-1].conj()
    unit = pairs / np.maximum(np.abs(pairs), np.finfo(float).tiny)
    if is_uniform_frequency_grid(np.diff(sweep.freqs)):
        return _uniform_delay_starts(sweep, unit)
    seeds = _search_delay_starts(sweep, unit, radius_cap)
    if prior is not None:
        turns = prior * sweep.span
        # Allow one independent prior start without an unbounded phase excursion.
        if abs(prior) <= radius_cap and all(abs(turns - t) > 0.6 for t in seeds.turns):
            seeds.turns.append(turns)
    return seeds


def _has_gapped_grid_alias(sweep: _Sweep, radius_cap: float) -> bool:
    # This only suppresses delay writeback within the legacy search range.
    # Retain its RF tolerance and bounded search over rounded gapped grids;
    # unlike Two poles it neither chooses a canonical delay nor rotates gains.
    offsets = sweep.freqs - sweep.freqs[0]
    shortest_gap = float(np.min(np.diff(sweep.freqs)))
    max_shift = min(radius_cap, _MAX_DELAY_SEARCH_TURNS / sweep.span)
    tolerance = 4 * np.spacing(np.max(np.abs(sweep.freqs)))
    for turns in range(1, int((shortest_gap + tolerance) * max_shift) + 1):
        ticks = np.rint(offsets * (turns / shortest_gap))
        # The full span estimates the lattice step without amplifying roundoff
        # in the shortest gap. Verify the reconstructed frequencies themselves.
        step = sweep.span / ticks[-1]
        if (
            1 / step <= max_shift
            and max_grid_offset_error(offsets, ticks * step) <= tolerance
        ):
            return True
    return False


@dataclass(frozen=True)
class _Start:
    coordinates: NDArray[np.float64]
    branch: float
    sse: float

    def overlaps(self, other: "_Start") -> bool:
        # Several nearby coarse widths and centers can mean the same restart.
        f, w, t, _ = self.coordinates
        f_other, w_other, t_other, _ = other.coordinates
        return bool(
            abs(t - t_other) < 0.4
            and abs(f - f_other) < 0.6 * np.exp(max(w, w_other))
            and abs(w - w_other) < 0.9
        )


@dataclass(frozen=True)
class _Refinement:
    coordinates: NDArray[np.float64]
    a: complex
    coupling: complex
    sse: float
    converged: bool

    def linewidth_problem(self, sweep: _Sweep) -> str | None:
        center, log_width, _, _ = self.coordinates
        half_width = np.exp(log_width) / 2
        left, right = center - half_width, center + half_width
        if left < sweep.x[0] or right > sweep.x[-1]:
            return "linewidth extends beyond the sampled flanks"
        covers_linewidth = (sweep.x[:-1] < right) & (sweep.x[1:] > left)
        if np.any(np.diff(sweep.x)[covers_linewidth] > half_width):
            return "linewidth is undersampled"
        return None

    def viable(self, sweep: _Sweep) -> bool:
        center, log_width, _, slope = self.coordinates
        ql = (sweep.reference + sweep.span * center) / (sweep.span * np.exp(log_width))
        return bool(
            self.converged
            and self.coupling.real > 0
            and 1.0 < ql < 1e9
            and 1.0 < ql / abs(self.coupling) < 1e9
            and abs(np.angle(self.coupling)) < np.pi / 2 - 1e-7
            and abs(self.a) * np.exp(slope * center) < 1e3
        )


def _rank_starts(sweep: _Sweep, delays: list[float]) -> list[_Start]:
    centers, widths, slope = sweep.shape_starts()
    rows = np.asarray(
        [
            (f, w, branch + offset, slope, branch)
            for branch, f, w, offset in product(
                delays, centers, widths, (-0.24, 0.0, 0.24)
            )
        ]
    )
    ranked: list[tuple[_Start, bool]] = []
    # Bound temporary candidate-by-sample arrays independently of trace length.
    batch_size = max(1, 262_144 // len(sweep.x))
    for batch in np.array_split(rows, (len(rows) + batch_size - 1) // batch_size):
        residual, a, b = sweep.project(batch[:, :4])
        scores = np.sum(np.abs(residual) ** 2, axis=1)
        for row, score, aa, bb in zip(batch, scores, a, b, strict=True):
            ranked.append(
                (
                    _Start(row[:4], float(row[4]), float(score)),
                    bool((bb * aa.conj()).real < 0),
                )
            )
    preferred = [start for start, physical in ranked if physical]
    return sorted(
        preferred or [start for start, _ in ranked], key=lambda start: start.sse
    )


def _refine(sweep: _Sweep, start: _Start) -> _Refinement:
    def residual(coordinates: NDArray[np.float64]) -> NDArray[np.float64]:
        error, _, _ = sweep.project(coordinates)
        return np.concatenate((error.real, error.imag))

    min_width = float(np.min(np.diff(sweep.x))) / 4
    branch = start.branch
    lower = [
        -0.5,
        np.log(min_width),
        branch - _DELAY_LOCAL_TURNS,
        -_MAX_LOG_AMPLITUDE_SLOPE,
    ]
    upper = [0.5, np.log(2.0), branch + _DELAY_LOCAL_TURNS, _MAX_LOG_AMPLITUDE_SLOPE]
    result = least_squares(
        residual,
        start.coordinates,
        bounds=(lower, upper),
        ftol=1e-9,
        xtol=1e-9,
        gtol=1e-9,
        max_nfev=80,
    )
    coordinates = np.asarray(result.x, dtype=np.float64)
    error, a, b = sweep.project(coordinates)
    return _Refinement(
        coordinates,
        complex(a),
        -complex(b) / complex(a) if a != 0 else 0j,
        float(np.vdot(error, error).real),
        bool(result.success and not np.any(result.active_mask)),
    )


def _competing_delay_starts(
    sweep: _Sweep, first: _Start, initial: _Refinement, delays: _DelayStarts
) -> list[_Start]:
    if delays.alias_period_turns is not None:
        return []
    # Reuse the refined resonance shape to screen other branches: a coarse
    # width grid can otherwise hide almost equivalent nonuniform delays.
    starts = []
    for branch in delays.turns:
        if abs(branch - first.branch) <= 0.85:
            continue
        coordinates = initial.coordinates.copy()
        coordinates[2] += branch - first.branch
        error, _, _ = sweep.project(coordinates)
        starts.append(_Start(coordinates, branch, float(np.vdot(error, error).real)))
    return starts


def _choose_refinements(
    sweep: _Sweep, ranked: list[_Start], delays: _DelayStarts
) -> tuple[list[tuple[_Start, _Refinement]], list[_Start]]:
    first = ranked[0]
    initial = _refine(sweep, first)
    alternatives = _competing_delay_starts(sweep, first, initial, delays)
    pool = ranked[1:] + alternatives
    if initial.viable(sweep) and initial.linewidth_problem(sweep) is None:
        # Screen with the same complex residual evidence as the final comparison.
        pool = [start for start in pool if _close_loss(sweep, start.sse, initial.sse)]
    selected = [first]
    unresolved = []
    for start in sorted(pool, key=lambda item: item.sse):
        if any(start.overlaps(old) for old in selected):
            continue
        if len(selected) < _MAX_REFINEMENTS:
            selected.append(start)
        else:
            unresolved.append(start)
    refined = [(first, initial)]
    refined.extend((start, _refine(sweep, start)) for start in selected[1:])
    unresolved.extend(start for start, fit in refined if not fit.converged)
    return refined, unresolved


def _background_loss(sweep: _Sweep, fit: _Refinement) -> float:
    _, _, delay, slope = fit.coordinates

    def residual(coordinates: NDArray[np.float64]) -> NDArray[np.float64]:
        turns, g = coordinates
        env = np.exp((g - 2j * np.pi * turns) * sweep.x)
        error = env * (np.vdot(env, sweep.y) / np.vdot(env, env)) - sweep.y
        return np.concatenate((error.real, error.imag))

    result = least_squares(
        residual,
        [delay, slope],
        bounds=(
            [delay - _DELAY_LOCAL_TURNS, -_MAX_LOG_AMPLITUDE_SLOPE],
            [delay + _DELAY_LOCAL_TURNS, _MAX_LOG_AMPLITUDE_SLOPE],
        ),
        ftol=1e-7,
        max_nfev=30,
    )
    if not result.success:
        raise ValueError(
            f"projected hanger fit: background fit did not converge: {result.message}"
        )
    return float(np.dot(result.fun, result.fun))


def _has_structured_residual(sweep: _Sweep, fit: _Refinement) -> bool:
    error, _, _ = sweep.project(fit.coordinates)
    _, _, turns, slope = fit.coordinates
    envelope = np.exp((slope - 2j * np.pi * turns) * sweep.x)
    corrected = error / envelope
    lag_norm = np.linalg.norm(corrected[:-1]) * np.linalg.norm(corrected[1:])
    lag1 = float(np.vdot(corrected[:-1], corrected[1:]).real) / max(
        float(lag_norm), _sse_floor(sweep)
    )
    prediction = sweep.y + error
    pole = prediction - envelope * (
        np.vdot(envelope, prediction) / np.vdot(envelope, envelope)
    )
    pole_sse = max(float(np.vdot(pole, pole).real), _sse_floor(sweep))
    # A coherent leftover with energy comparable to the pole is not evidence
    # for a trustworthy single pole, even if it improves on background alone.
    return max(lag1, 0.0) * fit.sse > 0.5 * pole_sse


def _sse_floor(sweep: _Sweep) -> float:
    return len(sweep.x) * float(np.finfo(float).eps) ** 2


def _close_loss(sweep: _Sweep, candidate: float, reference: float) -> bool:
    # Each complex sample contributes two real quadratures to the likelihood.
    floor = _sse_floor(sweep)
    gain = 2 * len(sweep.x) * np.log(max(candidate, floor) / max(reference, floor))
    return bool(gain < _CLOSE_FIT_EVIDENCE)


def _validate_resonance(
    sweep: _Sweep, best: _Refinement, close: list[_Refinement]
) -> None:
    # The pole adds four real degrees of freedom to the complex background fit.
    n = 2 * len(sweep.x)
    floor = _sse_floor(sweep)
    gain = n * np.log(max(_background_loss(sweep, best), floor) / max(best.sse, floor))
    if gain - 4 * np.log(n) < _CLOSE_FIT_EVIDENCE:
        raise ValueError(
            "projected hanger fit: pole is not distinguished from background"
        )
    if problem := best.linewidth_problem(sweep):
        raise ValueError(f"projected hanger fit: {problem}")
    center, log_width, _, _ = best.coordinates
    if any(
        abs(other.coordinates[0] - center) > 0.2 * np.exp(log_width)
        or abs(other.coordinates[1] - log_width) > 0.25
        for other in close
    ):
        raise ValueError("projected hanger fit: competing resonance shapes")
    if _has_structured_residual(sweep, best):
        raise ValueError(
            "projected hanger fit: structured residual is inconsistent with a single pole"
        )


@dataclass(frozen=True)
class ProjectedPole:
    """Internal handoff of a fitted pole and resonance-centered raw-IQ scale."""

    freq: float
    fwhm: float
    coupling: complex
    a0: complex
    edelay: float
    slope: float
    delay: HangerDelayDiagnostics


def _restore_units(
    sweep: _Sweep,
    fit: _Refinement,
    starts: _DelayStarts,
    prior: float | None,
    *,
    delay_ambiguous: bool,
) -> ProjectedPole:
    center, log_width, turns, scaled_slope = map(float, fit.coordinates)
    period = starts.alias_period_turns
    period_us = period / sweep.span if period is not None else None
    fitted_delay = turns / sweep.span
    delay = fitted_delay
    if period_us is not None:
        anchor = (
            prior
            if prior is not None
            and abs(prior) <= max(_MAX_DEFAULT_SEARCH_RADIUS, period_us)
            else 0.0
        )
        shift = period_us * round((anchor - delay) / period_us)
        # Aliases agree on the grid up to a constant phase at its first sample,
        # not necessarily at the midpoint (e.g. an even number of points).
        delay += shift
    phase_turns = sweep.reference * fitted_delay + float(sweep.freqs[0]) * (
        delay - fitted_delay
    )
    a0 = (
        sweep.amplitude
        * fit.a
        * np.exp(scaled_slope * center + 2j * np.pi * (phase_turns % 1.0))
    )
    if period is not None:
        status = "uniform_alias"
    elif starts.at_search_edge or delay_ambiguous:
        status = "ambiguous_searched_branches"
    else:
        status = "best_searched_branch"
    return ProjectedPole(
        freq=sweep.reference + sweep.span * center,
        fwhm=sweep.span * float(np.exp(log_width)),
        coupling=fit.coupling,
        a0=complex(a0),
        edelay=delay,
        slope=scaled_slope / sweep.span,
        delay=HangerDelayDiagnostics(
            status=status,
            alias_period=period_us,
            prior_conflict=prior is not None
            and abs(prior - delay) * sweep.span > _DELAY_LOCAL_TURNS,
        ),
    )


def solve_projected_pole(
    freqs: NDArray[np.float64],
    signals: NDArray[np.complex128],
    *,
    prior: float | None,
    max_search_radius: float | None,
) -> ProjectedPole:
    """Fit a bounded single pole without a circle initializer."""
    sweep = _Sweep.from_iq(freqs, signals)
    radius_cap = max_search_radius or _MAX_DEFAULT_SEARCH_RADIUS
    starts = _delay_starts(sweep, prior, radius_cap)
    ranked = _rank_starts(sweep, starts.turns)
    refinements, unresolved = _choose_refinements(sweep, ranked, starts)
    viable = sorted(
        ((start, fit) for start, fit in refinements if fit.viable(sweep)),
        key=lambda pair: pair[1].sse,
    )
    if not viable:
        raise ValueError("projected hanger fit did not converge to a physical pole")
    best_start, best = viable[0]
    close = [fit for _, fit in viable[1:] if _close_loss(sweep, fit.sse, best.sse)]
    _validate_resonance(sweep, best, close)
    delay_ambiguous = starts.alias_period_turns is None and (
        any(abs(other.coordinates[2] - best.coordinates[2]) > 0.5 for other in close)
        or any(
            start.branch != best_start.branch
            and abs(start.coordinates[2] - best.coordinates[2]) > 0.5
            and _close_loss(sweep, start.sse, best.sse)
            for start in unresolved
        )
        or _has_gapped_grid_alias(sweep, radius_cap)
    )
    return _restore_units(sweep, best, starts, prior, delay_ambiguous=delay_ambiguous)
