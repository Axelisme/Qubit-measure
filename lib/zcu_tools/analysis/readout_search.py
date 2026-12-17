"""Search physical readout settings from batches of measured ln scores."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from itertools import product
from math import ceil, floor, isfinite, log

import numpy as np
from numpy.typing import NDArray

Point = tuple[float, float, float]
"""A physical point: frequency in MHz, signed gain in a.u., length in µs."""

_HALF_WIDTH = np.array([0.14, 0.14, log(2.0)])
_NAN_POINT: Point = (np.nan, np.nan, np.nan)
_EDGE_TOL = 1e-9
_COARSE_SWITCH_SIGMAS = (
    2.69  # One-sided 1% comparison of a three-point mean with a single point.
)
_MAX_REFINES = 2  # Two halvings bound the displacement from steep-side curvature.
_TRIAL_SIGMAS = (
    1.58  # Keeps false rejection at or below 5% for the centered, full design.
)
_SLOPE_CHI2_95 = (3.841, 5.991, 7.815)


def _basis(z: NDArray[np.float64]) -> NDArray[np.float64]:
    u, v, w = z.T
    return np.stack(
        (np.ones_like(u), u, v, w, u * u, v * v, w * w, u * v, u * w, v * w), axis=-1
    )


def _to_search(
    space: ReadoutSearchSpace, points: NDArray[np.float64]
) -> NDArray[np.float64]:
    coordinates = points.copy()
    coordinates[..., 0] /= space.kappa
    coordinates[..., 1] = np.log(np.abs(coordinates[..., 1]))
    coordinates[..., 2] = np.log(coordinates[..., 2])
    return coordinates


def _physical_bounds(space: ReadoutSearchSpace) -> NDArray[np.float64]:
    return np.array([space.freq, space.gain, space.length], dtype=np.float64).T


def _bounds(space: ReadoutSearchSpace) -> NDArray[np.float64]:
    return _to_search(space, _physical_bounds(space))


def _box_width(scale: float, span: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.minimum(scale * _HALF_WIDTH, span / 2)


def _to_physical(
    space: ReadoutSearchSpace, coordinates: NDArray[np.float64]
) -> NDArray[np.float64]:
    points = coordinates.copy()
    points[..., 0] *= space.kappa
    points[..., 1] = np.copysign(np.exp(points[..., 1]), space.gain[0])
    points[..., 2] = np.exp(points[..., 2])
    return points


def _point(values: NDArray[np.float64]) -> Point:
    return float(values[0]), float(values[1]), float(values[2])


def _best_coarse_window(
    grid: NDArray[np.float64], scores: NDArray[np.float64]
) -> tuple[NDArray[np.float64] | None, float]:
    """Return the center and ln-score mean of the best valid three-gain window."""
    # Order windows by frequency, gain magnitude, then length; prefer higher indices on a tie.
    scores = scores.transpose(1, 2, 0)
    windows = (
        np.lib.stride_tricks.sliding_window_view(scores, 3, axis=1)
        if scores.shape[1] >= 3
        else None
    )
    if windows is None:
        return None, np.nan
    valid = np.isfinite(windows).all(axis=-1)
    if not valid.any():
        return None, np.nan
    means = np.where(
        valid, np.where(np.isfinite(windows), windows, 0).mean(axis=-1), -np.inf
    )
    best = means.size - 1 - int(np.argmax(means.ravel()[::-1]))
    freq, gain, length = np.unravel_index(best, means.shape)
    return grid[length, freq, gain + 1], float(means[freq, gain, length])


def _batch_grid(
    us: NDArray[np.float64], vs: NDArray[np.float64], ws: NDArray[np.float64]
) -> NDArray[np.float64]:
    return np.array([(u, v, w) for w, u, v in product(ws, us, vs)])


_TICKS = np.array([-1.0, 0.0, 1.0])
_ROUND_GRID = _batch_grid(_TICKS, _TICKS, _TICKS)
_ROUND_BASIS = _basis(_ROUND_GRID)
# On a tie, take the first maximum in ascending frequency, gain magnitude, and length order.
_DENSE_GRID = np.array(list(product(np.linspace(-1.0, 1.0, 21), repeat=3)))
_DENSE_BASIS = _basis(_DENSE_GRID)


@dataclass(frozen=True)
class ReadoutSearchSpace:
    """Physical search bounds and linewidth. Raises ValueError for invalid bounds or linewidth.

    freq: Finite (lower, upper) in MHz, lower < upper.
    gain: (lower, upper) in a.u., same sign and ordered by 0 < |lower| < |upper| <= 1.
    length: Finite (lower, upper) readout window in µs, 0 < lower < upper.
    kappa: Finite positive resonator linewidth in MHz. The full-size frequency half-width is .14 kappa.
    """

    freq: tuple[float, float]
    gain: tuple[float, float]
    length: tuple[float, float]
    kappa: float

    def __post_init__(self) -> None:
        f1, f2 = self.freq
        if not (isfinite(f1) and isfinite(f2) and f1 < f2):
            raise ValueError("Frequency bounds must be finite and increasing")
        g1, g2 = self.gain
        if not (0 < abs(g1) < abs(g2) <= 1 and np.sign(g1) == np.sign(g2)):
            raise ValueError(
                "Gain bounds must be nonzero, the same sign, and increasing in magnitude up to 1"
            )
        t1, t2 = self.length
        if not (0 < t1 < t2 and isfinite(t2)):
            raise ValueError("Length bounds must be finite, positive, and increasing")
        if not (isfinite(self.kappa) and self.kappa > 0):
            raise ValueError("Kappa must be finite and positive")


@dataclass(frozen=True)
class CoarseLook:
    """The starting-point decision from the coarse look.

    best_window: Center of the best three-gain window in physical units, or None if no window is valid.
    best_window_mean: Mean ln score of that window, or nan if no window is valid.
    current_score: Measured ln score at the current setting, or nan if absent or invalid.
    switched: Whether the coarse look called for a different start. True if there is no
        current setting or a switch is required but no window is valid. A later restart
        after too few points does not change this field.
    """

    best_window: Point | None
    best_window_mean: float
    current_score: float
    switched: bool

    def as_row(self) -> NDArray[np.float64]:
        """Encode six columns: window center (0–2), mean (3), current score (4), switched (5, 0 or 1).

        A missing window center is three nan values. Point order is frequency, gain, length.
        """
        window = _NAN_POINT if self.best_window is None else self.best_window
        return np.array(
            [*window, self.best_window_mean, self.current_score, self.switched],
            dtype=np.float64,
        )

    @classmethod
    def from_row(cls, row: NDArray[np.float64]) -> CoarseLook:
        """Decode a row in as_row order. Raises ValueError unless shape is (6,)."""
        if row.shape != (6,):
            raise ValueError("Expected a coarse row with 6 columns")
        window = None if np.isnan(row[:3]).all() else _point(row[:3])
        return cls(window, float(row[3]), float(row[4]), bool(row[5]))


class RoundOutcome(StrEnum):
    """A round's decision, not the termination status of the whole search.

    TRIAL proposes a move to test on the next round. SLOPE moves without a test.
    REFINE moves and halves the box. STOP accepts the maximum and finishes.
    REJECTED discards the current fit's move and returns to the previous start.
    TOO_FEW means the valid points cannot identify a quadratic.
    """

    TRIAL = "trial"
    SLOPE = "slope"
    REFINE = "refine"
    STOP = "stop"
    REJECTED = "rejected"
    TOO_FEW = "too_few"


_OUTCOME_CODES = (
    RoundOutcome.TRIAL,
    RoundOutcome.SLOPE,
    RoundOutcome.REFINE,
    RoundOutcome.STOP,
    RoundOutcome.REJECTED,
    RoundOutcome.TOO_FEW,
)


@dataclass(frozen=True)
class SearchRound:
    """A fit and decision for one box.

    iteration: Round number starting at 1 after the coarse look.
    outcome: This round's decision, including rejection or failure to fit.
    start: Physical point that entered the round.
    center: Physical center of the in-range box, which may differ from start.
    scale: Dimensionless half-width multiplier r used in this round, at most 1.
        A narrow search range can clip a half-width further.
    coefficients: Ten ln-score coefficients in dimensionless box coordinates (u, v, w),
        ordered as 1, u, v, w, u², v², w², uv, uw, vw. All nan for TOO_FEW.
    model_max: Physical point maximizing the model on the dense grid, or three nan
        values for REJECTED or TOO_FEW.
    predicted_rise: Model ln-score gain from start to model_max, or nan if no maximum.
    trial_ratio: Dimensionless actual/predicted gain for the previous round's trial,
        or nan when there was no trial or this round could not fit a model.
    """

    iteration: int
    outcome: RoundOutcome
    start: Point
    center: Point
    scale: float
    coefficients: tuple[float, ...]
    model_max: Point
    predicted_rise: float
    trial_ratio: float

    def as_row(self) -> NDArray[np.float64]:
        """Encode 24 columns: iteration (0), outcome (1), start (2–4), center (5–7),
        scale (8), coefficients (9–18), model_max (19–21), predicted_rise (22), trial_ratio (23).

        Outcome codes: TRIAL=0, SLOPE=1, REFINE=2, STOP=3, REJECTED=4, TOO_FEW=5.
        Point order is frequency, gain, length.
        """
        return np.array(
            [
                self.iteration,
                _OUTCOME_CODES.index(self.outcome),
                *self.start,
                *self.center,
                self.scale,
                *self.coefficients,
                *self.model_max,
                self.predicted_rise,
                self.trial_ratio,
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_row(cls, row: NDArray[np.float64]) -> SearchRound:
        """Decode a row in as_row order. Raises ValueError for the wrong shape or an unknown outcome code."""
        if row.shape != (24,):
            raise ValueError("Expected a round row with 24 columns")
        if row[1] not in range(len(_OUTCOME_CODES)):
            raise ValueError("Unknown round outcome code")
        return cls(
            int(row[0]),
            _OUTCOME_CODES[int(row[1])],
            _point(row[2:5]),
            _point(row[5:8]),
            float(row[8]),
            tuple(float(value) for value in row[9:19]),
            _point(row[19:22]),
            float(row[22]),
            float(row[23]),
        )

    def predict(
        self, space: ReadoutSearchSpace, points: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Evaluate this fit at physical points of shape (n, 3), returning n ln scores.

        Use the same search space that produced the round and points with its gain sign
        and positive length. Raises ValueError for an incorrect point shape or a TOO_FEW round.
        """
        if self.outcome == RoundOutcome.TOO_FEW:
            raise ValueError("This round has no fitted model")
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Expected points of shape (n, 3)")
        lo, hi = _bounds(space)
        center = _to_search(space, np.array(self.center))
        z = (_to_search(space, points) - center) / _box_width(self.scale, hi - lo)
        return _basis(z) @ np.array(self.coefficients)


@dataclass(frozen=True)
class ReadoutSearchResult:
    """An immutable snapshot, independent of later ask/tell calls.

    coarse: The coarse decision, or None before the coarse batch has been told.
    rounds: Round records in measurement order, excluding the coarse look.
    finished: Whether the search has no remaining batches.
    endpoint: Final physical point, or None if unfinished or no endpoint could be chosen.
    position: Next physical starting point, or endpoint once finished. None before the coarse
        look is told or if the search finishes without an endpoint.
    iteration_capped: Whether the search stopped because it ran out of rounds.
    """

    coarse: CoarseLook | None
    rounds: tuple[SearchRound, ...]
    finished: bool
    endpoint: Point | None
    position: Point | None
    iteration_capped: bool


@dataclass(frozen=True)
class _Trial:
    start: NDArray[np.float64]
    scale: float
    baseline: float
    rise: float
    can_expand: bool


class ReadoutSearch:
    """Ask/tell response-surface search (Box and Wilson) with trust-region trial checks.

    Fit a quadratic on each three-level design, then use ridge analysis (Hoerl) to
    choose its maximum on a 21³ grid. The full half-widths .14κ, .14 ln |gain| units,
    and ln 2 ln-length units keep the quadratic approximation local: the gain width
    comes from observed peaks, the frequency width limits lateral motion of the steep
    edge, and the length width limits curvature error along the photon-number axis.

    The coarse switch threshold (2.69σ) compares a three-point mean with one point
    at a one-sided 1% level. The trial threshold (1.58σ) bounds false rejection at
    5% for an exact model and a full centered design; the same cutoff is used for
    shifted or incomplete designs. The slope test uses the 95% chi-square cutoffs
    and the linear terms' full-design standard error σ/√18.

    Trust-region ratios below 1/4 reject and halve the trial's box. Ratios of at
    least 3/4 after a step to a free face permit doubling, up to full size. A
    refinement halves the current box instead, overriding any scheduled doubling.
    Two refinements limit displacement from the steep edge's curvature. Width
    changes always affect the next batch, not the model that triggered them.
    """

    def __init__(
        self,
        space: ReadoutSearchSpace,
        *,
        current: Point | None,
        sigma: float,
        max_iterations: int,
    ) -> None:
        """Start within space, using current (a physical setting) when eligible.

        Use None if no current setting is available. A zero gain or a setting outside
        the range is treated as absent. Pass the caller's per-point ln-score noise
        bound sigma at its repetition count and a positive integer round limit.
        Raises ValueError unless sigma is finite and positive and max_iterations >= 1.
        """
        if not (isfinite(sigma) and sigma > 0):
            raise ValueError("Sigma must be finite and positive")
        if max_iterations < 1:
            raise ValueError("Max iterations must be at least 1")
        self._space = space
        physical_bounds = _physical_bounds(space)
        self._physical_lo, self._physical_hi = physical_bounds
        self._lo, self._hi = _to_search(space, physical_bounds)
        self._current = self._in_range_current(current)
        self._sigma = sigma
        self._max_iterations = max_iterations
        self._pending_points: NDArray[np.float64] | None = None
        self._coarse: CoarseLook | None = None
        self._best_window: NDArray[np.float64] | None = None
        self._position: NDArray[np.float64] | None = None
        self._finished = False
        self._iteration_capped = False
        self._rounds: list[SearchRound] = []
        self._scale = 1.0
        self._refines = 0
        self._trial: _Trial | None = None

    def _in_range_current(self, current: Point | None) -> NDArray[np.float64] | None:
        if current is None or not all(isfinite(value) for value in current):
            return None
        if not (np.sign(current[1]) == np.sign(self._space.gain[0]) and current[2] > 0):
            return None
        coordinates = _to_search(self._space, np.array(current, dtype=np.float64))
        if np.any(coordinates < self._lo - _EDGE_TOL) or np.any(
            coordinates > self._hi + _EDGE_TOL
        ):
            return None
        return coordinates.clip(self._lo, self._hi)

    def _coarse_points(self) -> NDArray[np.float64]:
        u_lo, v_lo, w_lo = self._lo
        u_hi, v_hi, w_hi = self._hi
        gain_step = _HALF_WIDTH[1]
        if self._current is None:
            u_mid, w_mid = (u_lo + u_hi) / 2, (w_lo + w_hi) / 2
            vs = np.linspace(v_lo, v_hi, ceil((v_hi - v_lo) / gain_step) + 1)
        else:
            u_mid, v_mid, w_mid = self._current
            first = ceil((v_lo - v_mid) / gain_step - _EDGE_TOL)
            last = floor((v_hi - v_mid) / gain_step + _EDGE_TOL)
            vs = (v_mid + gain_step * np.arange(first, last + 1)).clip(v_lo, v_hi)
        return _batch_grid(
            np.array([u_lo, u_mid, u_hi]), vs, np.array([w_lo, w_mid, w_hi])
        )

    def next_points(self) -> NDArray[np.float64] | None:
        """Return the coarse batch first, then 27 points per round, or None once finished.

        Each batch is a full length × frequency × gain grid, length outermost and gain innermost.
        Shape is (n, 3), with each row in physical units. Calling again before tell returns
        the same batch of points.
        """
        if self._finished:
            return None
        if self._pending_points is None:
            if self._coarse is None:
                self._pending_points = self._coarse_points()
            else:
                assert self._position is not None
                center, half_width = self._box(self._position)
                self._pending_points = center + half_width * _ROUND_GRID
        return self._physical_points(self._pending_points)

    def tell(self, ln_scores: NDArray[np.float64]) -> None:
        """Advance the search with ln scores of the pending batch in its returned order.

        Nonfinite scores mark invalid points. Raises ValueError unless ln_scores is a
        one-dimensional array with one entry per point, and RuntimeError if no batch is pending.
        """
        points = self._pending_points
        if points is None:
            raise RuntimeError("No batch is pending")
        if ln_scores.shape != (len(points),):
            raise ValueError("Expected one ln score per point in the pending batch")
        if self._coarse is None:
            self._tell_coarse(points.reshape(3, 3, -1, 3), ln_scores.reshape(3, 3, -1))
        else:
            self._tell_round(ln_scores)
        self._pending_points = None

    def _tell_coarse(
        self, grid: NDArray[np.float64], scores: NDArray[np.float64]
    ) -> None:
        best, mean = _best_coarse_window(grid, scores)
        current_score = np.nan
        if self._current is not None:
            current_gain = int(np.argmin(np.abs(grid[1, 1, :, 1] - self._current[1])))
            measured = scores[1, 1, current_gain]
            if np.isfinite(measured):
                current_score = float(measured)
        switched = (
            not isfinite(current_score)
            or mean - current_score >= _COARSE_SWITCH_SIGMAS * self._sigma
        )
        self._coarse = CoarseLook(
            self._physical_point(best), mean, current_score, switched
        )
        self._best_window = best
        self._position = best if switched else self._current
        self._finished = self._position is None

    def _box(
        self, start: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        half_width = _box_width(self._scale, self._hi - self._lo)
        return start.clip(self._lo + half_width, self._hi - half_width), half_width

    def _tell_round(self, scores: NDArray[np.float64]) -> None:
        start = self._position
        assert start is not None
        center, half_width = self._box(start)
        valid = np.isfinite(scores)
        design = _ROUND_BASIS[valid]
        if len(design) < 10 or np.linalg.matrix_rank(design) < 10:
            self._tell_too_few(center)
            return
        solution, _, _, _ = np.linalg.lstsq(design, scores[valid], rcond=None)
        beta = np.asarray(solution, dtype=np.float64)
        scale_next = self._scale
        model_at_start = float(_basis((start - center) / half_width) @ beta)
        ratio = np.nan
        if (trial := self._trial) is not None:
            self._trial = None
            ratio = (model_at_start - trial.baseline) / trial.rise
            if ratio < 0.25:
                self._record_round(
                    RoundOutcome.REJECTED, center, beta, None, np.nan, ratio
                )
                self._position, self._scale = trial.start, trial.scale / 2
                self._check_cap()
                return
            if ratio >= 0.75 and trial.can_expand:
                scale_next = min(2 * self._scale, 1.0)

        values = _DENSE_BASIS @ beta
        best = int(np.argmax(values))
        z = _DENSE_GRID[best]
        maximum = center + half_width * z
        rise = float(values[best] - model_at_start)
        upper_face = (z == 1) & (center + half_width < self._hi - _EDGE_TOL)
        lower_face = (z == -1) & (center - half_width > self._lo + _EDGE_TOL)
        if rise >= _TRIAL_SIGMAS * self._sigma:
            outcome = RoundOutcome.TRIAL
            self._trial = _Trial(
                start,
                self._scale,
                model_at_start,
                rise,
                bool(np.any(upper_face | lower_face)),
            )
        elif self._significant_slope(beta[1:4], upper_face, lower_face):
            outcome = RoundOutcome.SLOPE
        elif self._refines < _MAX_REFINES:
            outcome = RoundOutcome.REFINE
            scale_next = self._scale / 2
            self._refines += 1
        else:
            outcome = RoundOutcome.STOP
            self._finished = True

        self._record_round(outcome, center, beta, maximum, rise, ratio)
        self._position, self._scale = maximum, scale_next
        self._check_cap()

    def _tell_too_few(self, center: NDArray[np.float64]) -> None:
        assert self._coarse is not None
        self._record_round(
            RoundOutcome.TOO_FEW, center, np.full(10, np.nan), None, np.nan, np.nan
        )
        if (
            len(self._rounds) == 1
            and not self._coarse.switched
            and self._best_window is not None
        ):
            self._position = self._best_window
            self._check_cap()
            return
        if self._trial is not None:
            self._position = self._trial.start
            self._trial = None
        self._finished = True

    def _significant_slope(
        self,
        linear: NDArray[np.float64],
        upper_face: NDArray[np.bool_],
        lower_face: NDArray[np.bool_],
    ) -> bool:
        active = linear[(upper_face & (linear > 0)) | (lower_face & (linear < 0))]
        statistic = float(np.sum((active / self._sigma) ** 2)) * 18
        return len(active) > 0 and statistic >= _SLOPE_CHI2_95[len(active) - 1]

    def _record_round(
        self,
        outcome: RoundOutcome,
        center: NDArray[np.float64],
        beta: NDArray[np.float64],
        maximum: NDArray[np.float64] | None,
        rise: float,
        ratio: float,
    ) -> None:
        """Record the box and decision before advancing the position or scale."""
        assert self._position is not None
        self._rounds.append(
            SearchRound(
                len(self._rounds) + 1,
                outcome,
                _point(self._physical_points(self._position)),
                _point(self._physical_points(center)),
                self._scale,
                tuple(float(value) for value in beta),
                _NAN_POINT
                if maximum is None
                else _point(self._physical_points(maximum)),
                rise,
                ratio,
            )
        )

    def _check_cap(self) -> None:
        if not self._finished and len(self._rounds) >= self._max_iterations:
            self._iteration_capped = self._finished = True

    def _physical_points(self, coordinates: NDArray[np.float64]) -> NDArray[np.float64]:
        points = _to_physical(self._space, coordinates)
        # Inverse transforms do not round-trip exactly; keep sampled range edges exact.
        points = np.where(coordinates <= self._lo, self._physical_lo, points)
        return np.where(coordinates >= self._hi, self._physical_hi, points)

    def _physical_point(self, coordinates: NDArray[np.float64] | None) -> Point | None:
        return (
            None if coordinates is None else _point(self._physical_points(coordinates))
        )

    @property
    def result(self) -> ReadoutSearchResult:
        """Return the current position, decisions, and termination status without advancing."""
        position = self._physical_point(self._position)
        return ReadoutSearchResult(
            coarse=self._coarse,
            rounds=tuple(self._rounds),
            finished=self._finished,
            endpoint=position if self._finished else None,
            position=position,
            iteration_capped=self._iteration_capped,
        )
