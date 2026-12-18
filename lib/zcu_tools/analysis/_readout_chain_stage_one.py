"""Stage one: fit free transitions and shared readout to finite-chain sums."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm
from scipy.stats import chi2

from ._readout_chain_gmm import (
    FIT_MOMENTS,
    Box,
    MomentCriterion,
    Real,
    average_covariances,
    feasible_start,
    gauss_newton,
    segment_factor,
    whitening,
)
from ._readout_chain_model import (
    BlockOperators,
    ReadoutDifferentials,
    ReadoutParameters,
    ReadoutSchedule,
    SegmentJacobian,
    finite_covariance,
    pair_moments,
    readout_operators,
    require_schedule_probabilities,
    round_lengths,
    sweep_from_blocks,
)
from .readout_chain_stats import (
    READOUT_CHAIN_STATISTICS,
    ReadoutChainSums,
    complex_statistic,
)

_READOUT_FLIP_FLOOR = 1e-12


def off_diagonal(states: int) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Return the row-major off-diagonal indices of a square state matrix."""
    rows, cols = np.nonzero(~np.eye(states, dtype=bool))
    return rows, cols


def _rate_directions(states: int) -> Real:
    i, j = off_diagonal(states)
    directions = np.zeros((i.size, states, states))
    directions[np.arange(i.size), i, j] = 1
    directions[np.arange(i.size), i, i] = -1
    return directions


@dataclass(frozen=True)
class _IQBox:
    """Moment-based center of the IQ box, trace variance and reference axis noise."""

    mean: complex
    variance: float
    sigma: float

    def bounds(self, states: int) -> Box:
        """Pack the parameter box around the measured IQ mean."""
        middle = np.tile([self.mean.real, self.mean.imag], states)
        half_width = 10 * np.sqrt(self.variance)
        rates = states * (states - 1)
        lower = np.r_[
            middle - half_width,
            np.zeros(rates),
            np.full(rates, _READOUT_FLIP_FLOOR),
        ]
        upper = np.r_[
            middle + half_width,
            np.full(rates, 5.0),
            np.full(rates, 0.45),
        ]
        return lower, upper


def _iq_box(last: Real) -> _IQBox:
    a, b = complex(complex_statistic(last, 36)), complex(complex_statistic(last, 40))
    variance = float(last[44] / 2 + last[20] - (abs(a) ** 2 + abs(b) ** 2) / 2)
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("The longest wait must have positive, finite IQ variance")
    second = (
        complex(
            complex_statistic(last, 38) + complex_statistic(last, 42) - a * a - b * b
        )
        / 2
    )
    sigma = float(np.sqrt(max((variance - abs(second)) / 2, 1e-6 * variance)))
    return _IQBox((a + b) / 2, variance, sigma)


def _pair_powers(means: Real) -> NDArray[np.complex128]:
    """Return holomorphic powers of the pair average, from degree 0 to 4."""
    a, a2, b, b2 = (complex_statistic(means, col) for col in (36, 38, 40, 42))
    return np.column_stack(
        (
            np.ones(len(means), dtype=np.complex128),
            (a + b) / 2,
            (a2 + 2 * complex_statistic(means, 22) + b2) / 4,
            complex_statistic(means, 0),
            complex_statistic(means, 2),
        )
    )


def _cold_centers(means: Real, states: int) -> NDArray[np.complex128]:
    powers = _pair_powers(means)
    if states == 2:
        _, m1, m2, m3, _ = powers.mean(axis=0)
        lhs, rhs = np.array([[1, m1], [m1, m2]]), np.array([m2, m3])
    else:
        # Instrument the annihilating cubic with the previous pair and its conjugate.
        first = powers[:, 1]
        lhs = np.vstack(
            (
                powers[:, :3],
                powers[:, 1:4],
                np.column_stack(
                    (first, complex_statistic(means, 6), complex_statistic(means, 10))
                ),
                np.column_stack(
                    (first, complex_statistic(means, 4), complex_statistic(means, 8))
                ).conj(),
            )
        )
        rhs = np.concatenate(
            (
                powers[:, 3],
                powers[:, 4],
                complex_statistic(means, 47),
                complex_statistic(means, 45).conj(),
            )
        )
    coef, _, rank, _ = np.linalg.lstsq(lhs, -rhs, rcond=None)
    roots = np.asarray(np.roots(np.r_[1, coef[::-1]]), dtype=np.complex128)
    if rank != states or np.unique(roots).size != states:
        raise ArithmeticError(
            f"Prony equations do not identify {states} distinct readout centers"
        )
    return roots


def _pair_table(means: Real, centers: NDArray[np.complex128], *, across: bool) -> Real:
    """Convert moments to a joint table via the Lagrange polynomials of the centers."""
    states = centers.size
    inv = np.linalg.inv(centers[None, :] ** np.arange(states)[:, None])
    moments = np.ones((len(means), states, states), dtype=np.complex128)
    if across:
        moments[:, 1:, 0] = moments[:, 0, 1:] = _pair_powers(means)[:, 1:states]
    else:
        moments[:, 1:, 0] = np.column_stack(
            (complex_statistic(means, 36), complex_statistic(means, 38))
        )[:, : states - 1]
        moments[:, 0, 1:] = np.column_stack(
            (complex_statistic(means, 40), complex_statistic(means, 42))
        )[:, : states - 1]
    conjugate = moments.copy()
    conjugate[:, 0, 1:] = moments[:, 0, 1:].conj()
    for i in range(1, states):
        for j in range(1, states):
            index = (4 if across else 20) + 4 * (2 * (i - 1) + j - 1)
            moments[:, i, j] = complex_statistic(means, index + 2)
            conjugate[:, i, j] = complex_statistic(means, index)
    direct = (inv @ moments @ inv.T).real
    if across:
        return direct
    # Re(L) Re(R) = Re(L R + L conj(R)) / 2.
    return (direct + (inv @ conjugate @ inv.conj().T).real) / 2


def _project_simplex(rows: Real) -> Real:
    """Project each row to the nearest nonnegative unit-sum row."""
    ordered = np.sort(rows, axis=1)[:, ::-1]
    shifts = (np.cumsum(ordered, axis=1) - 1) / np.arange(1, rows.shape[1] + 1)
    threshold = shifts[np.arange(len(rows)), (ordered > shifts).sum(axis=1) - 1]
    return np.maximum(rows - threshold[:, None], 0)


def _decode_readout(x: Real, states: int, noise_power: float) -> ReadoutParameters:
    """Decode the centers, during-window generator and after-window probabilities."""
    rates = _rate_directions(states)
    end_iq = 2 * states
    end_generator = end_iq + len(rates)
    return ReadoutParameters(
        x[:end_iq:2] + 1j * x[1:end_iq:2],
        np.einsum("i,ijk->jk", x[end_iq:end_generator], rates),
        np.eye(states)
        + np.einsum("i,ijk->jk", x[end_generator : 2 * states**2], rates),
        noise_power,
    )


@dataclass
class _FreeTransitions:
    """Moment model with readout, per-point off-diagonals, then round-start probabilities."""

    sums: ReadoutChainSums
    states: int
    exposure: tuple[int, NDArray[np.int64]]
    _readout_key: Real | None = None
    _primal_blocks: BlockOperators | None = None
    _jet_blocks: BlockOperators | None = None

    @property
    def readout_size(self) -> int:
        return 2 * self.states**2

    @property
    def transitions_end(self) -> int:
        return self.readout_size + len(self.sums.sums) * self.states * (self.states - 1)

    @cached_property
    def _readout_directions(self) -> ReadoutDifferentials:
        n = self.states
        end_iq, end_readout = 2 * n, 2 * n**2
        rates = _rate_directions(n)
        dc = np.zeros((end_readout, n), dtype=np.complex128)
        dc[:end_iq:2], dc[1:end_iq:2] = np.eye(n), 1j * np.eye(n)
        dg = np.zeros((end_readout, n, n))
        df = np.zeros_like(dg)
        dg[end_iq : end_iq + len(rates)] = rates
        df[end_iq + len(rates) :] = rates
        return ReadoutDifferentials(dc, dg, df)

    def _blocks(self, x: Real, *, differentiate: bool) -> BlockOperators:
        # The cached operators depend only on the readout coordinates, not on
        # the waits. Copy the key because solvers can reuse coordinate buffers.
        prefix = x[: 2 * self.states**2]
        if self._readout_key is None or not np.array_equal(prefix, self._readout_key):
            self._readout_key = prefix.copy()
            self._primal_blocks = self._jet_blocks = None
        saved = self._jet_blocks if differentiate else self._primal_blocks
        if saved is None:
            readout = _decode_readout(x, self.states, 0.0)
            directions = self._readout_directions if differentiate else None
            saved = readout_operators(readout, directions)
            if differentiate:
                self._jet_blocks = saved
            else:
                self._primal_blocks = saved
        return saved

    @cached_property
    def schedule_directions(self) -> tuple[Real, Real]:
        n = self.states
        dt = _rate_directions(n)[:, None]
        dp = np.zeros((self.transitions_end + n - 1, n))
        dp[self.transitions_end :] = np.eye(n)[1:] - np.eye(n)[0]
        return dt, dp

    def schedule(self, x: Real) -> ReadoutSchedule:
        n = self.states
        off = off_diagonal(n)
        diagonal = np.arange(n)
        matrices = np.zeros((len(self.sums.sums), n, n))
        matrices[:, off[0], off[1]] = x[
            self.readout_size : self.transitions_end
        ].reshape(len(matrices), -1)
        matrices[:, diagonal, diagonal] = 1 - matrices.sum(axis=-1)
        initial = x[self.transitions_end :]
        schedule = ReadoutSchedule(
            matrices,
            np.r_[1 - initial.sum(), initial],
            self.sums.block_counts,
            self.sums.pair_counts,
        )
        require_schedule_probabilities(schedule, n)
        return schedule

    def model_sums(self, x: Real) -> Real:
        return self.scheduled_sums(x, self.schedule(x))

    def scheduled_sums(self, x: Real, schedule: ReadoutSchedule) -> Real:
        return sweep_from_blocks(
            self._blocks(x, differentiate=False), schedule, self.exposure, None, None
        ).sums

    def model_jacobian(self, x: Real) -> SegmentJacobian:
        dt, dp = self.schedule_directions
        return sweep_from_blocks(
            self._blocks(x, differentiate=True),
            self.schedule(x),
            self.exposure,
            dt,
            dp,
        ).segments


def _conditional(table: Real) -> Real:
    n = table.shape[-1]
    mass = table.sum(axis=-1, keepdims=True)
    ratio = np.divide(table, mass, out=np.full_like(table, 1 / n), where=mass > 0)
    return _project_simplex(ratio.reshape(-1, n)).reshape(table.shape)


def _cold_start(means: Real, states: int) -> Real:
    centers = np.sort_complex(_cold_centers(means, states))
    i, j = off_diagonal(states)
    flips = _conditional(_pair_table(means, centers, across=False).mean(axis=0))
    transitions = _conditional(_pair_table(means, centers, across=True))
    return np.r_[
        np.column_stack((centers.real, centers.imag)).ravel(),
        np.zeros(len(i)),
        flips[i, j],
        transitions[:, i, j].ravel(),
        np.full(states - 1, 1 / states),
    ]


def _noise_power(excess: Real, box: _IQBox, blocks: NDArray[np.int64]) -> float:
    power = excess.sum() / (2 * blocks.sum())
    return float(np.clip(power, 2 * (0.1 * box.sigma) ** 2, 2 * (3 * box.sigma) ** 2))


def segment_covariances(readout: ReadoutParameters, schedule: ReadoutSchedule) -> Real:
    """Return finite covariances per block, advancing the start law in acquisition order.

    Pass the common readout and validated schedule with at least two blocks per
    segment per round. Returns (points, 49, 49) for scaling to mean covariances.
    """
    _, lengths = round_lengths(
        schedule.block_counts, schedule.pair_counts, len(schedule.between_pairs)
    )
    read = expm(readout.generator) @ readout.flip
    pair = read @ read
    start = schedule.initial
    covariances = []
    for transition, length in zip(schedule.between_pairs, lengths, strict=True):
        covariances.append(
            finite_covariance(readout, transition, start, int(length)) / length
        )
        start = start @ np.linalg.matrix_power(transition @ pair, int(length))
        # Roundoff from long powers can take an otherwise valid law off unit mass.
        start /= start.sum()
    return np.stack(covariances)


@dataclass(frozen=True)
class TransitionFit:
    """Free stage-one transitions and the linearization needed by curve fitting."""

    schedule: ReadoutSchedule
    """Free fitted transitions in acquisition order and the fitted round start."""
    _x: Real
    counts: Real
    """Positive term counts for each statistic at each point."""
    _factor: Callable[[Real], Real]
    readout_at: Callable[[Real, ReadoutSchedule], ReadoutParameters]
    """Decode the result of move_shared and estimate noise on the supplied schedule."""
    j: float
    """Squared norm of the last weighted moment residual."""
    converged: bool
    """Whether both stage-one solves converged."""

    @property
    def entries(self) -> Real:
        """Free off-diagonal probabilities flattened in point, row, column order."""
        matrices = self.schedule.between_pairs
        i, j = off_diagonal(matrices.shape[-1])
        return matrices[:, i, j].ravel()

    @property
    def transition_columns(self) -> slice:
        """Select transition entries in the fitted Jacobian's coordinate order."""
        points, n, _ = self.schedule.between_pairs.shape
        start = 2 * n**2
        return slice(start, start + points * n * (n - 1))

    @property
    def moment_rows(self) -> int:
        """Number of weighted moment residuals before pointwise elimination."""
        return len(self.schedule.between_pairs) * int(np.count_nonzero(FIT_MOMENTS))

    def fitted_factor(self) -> Real:
        """Return a square root of the fixed-weight information at the free fit."""
        return self._factor(self._x)

    def curve_factor(self, entries: Real) -> tuple[Real, Real]:
        """At flattened curve entries, return a square root split into shared and local columns."""
        n = self.schedule.initial.size
        columns = self.transition_columns
        rows = entries.reshape(-1, n, n - 1)
        total = rows.sum(axis=-1, keepdims=True)
        # Full exchange can round a stochastic row above one.
        rows = np.where(total > 1, rows * (1 - 1e-15) / np.maximum(total, 1), rows)
        point = self._x.copy()
        point[columns] = rows.ravel()
        jac = self._factor(point)
        return np.column_stack((jac[:, : columns.start], jac[:, columns.stop :])), jac[
            :, columns
        ]

    @property
    def _readout_rates(self) -> slice:
        return slice(2 * self.schedule.initial.size, self.transition_columns.start)

    def shared_lower_bounds(self, scale: Real) -> Real:
        """Bound scaled shared updates so readout rates and flips stay nonnegative."""
        rates = self._readout_rates
        lower = np.full_like(scale, -np.inf)
        lower[rates] = -self._x[rates] * scale[rates] - 1e-12
        return lower

    def move_shared(self, move: Real) -> Real:
        """Apply an unscaled shared update in Jacobian column order for readout_at."""
        columns = self.transition_columns
        rates = self._readout_rates
        x = self._x.copy()
        x[: columns.start] += move[: columns.start]
        x[rates] = np.maximum(x[rates], 0)
        x[columns.stop :] += move[columns.start :]
        return x


def _validated_counts(
    sums: ReadoutChainSums,
) -> tuple[Real, tuple[int, NDArray[np.int64]]]:
    if sums.sums.ndim != 2 or sums.sums.shape[1] != READOUT_CHAIN_STATISTICS:
        raise ValueError("Expected one row of 49 readout-chain sums per point")
    exposure = round_lengths(sums.block_counts, sums.pair_counts, len(sums.sums))
    if np.any(sums.pair_counts == 0):
        raise ValueError("Each fitted wait needs at least one adjacent pair")
    if not np.isfinite(sums.sums).all():
        raise ValueError("Expected 49 finite sums at every fitted wait")
    counts = np.where(
        pair_moments(), sums.pair_counts[:, None], sums.block_counts[:, None]
    )
    return counts.astype(np.float64), exposure


def fit_transitions(
    sums: ReadoutChainSums, states: int, reference_point: int
) -> TransitionFit:
    """Fit two or three states with free transition probabilities at each point.

    Pass sums in acquisition order and the index of the point supplying the
    IQ scale. Reweight once with finite segment covariance. Invalid data
    raises ValueError, and numerical failures from the solves propagate.
    """
    counts, exposure = _validated_counts(sums)
    means = sums.sums / counts
    box = _iq_box(means[reference_point])
    model = _FreeTransitions(sums, states, exposure)
    try:
        return _solve_transitions(model, counts, means, box)
    except ValueError as exc:
        # From here on, probability and covariance checks see model output, not input.
        raise ArithmeticError(str(exc)) from exc


def _solve_transitions(
    model: _FreeTransitions, counts: Real, means: Real, box: _IQBox
) -> TransitionFit:
    sums, states = model.sums, model.states
    lo, hi = box.bounds(states)
    width = states - 1
    tail = model.transitions_end - model.readout_size + width
    bounds = np.r_[lo, np.zeros(tail)], np.r_[hi, np.ones(tail)]
    sum_groups = tuple(
        slice(i, i + width)
        for i in range(model.readout_size, model.transitions_end + width, width)
    )
    # The first weights decode this start, so repair its roundoff before the solve.
    start = feasible_start(
        np.clip(_cold_start(means, states), *bounds), bounds, sum_groups
    )

    def readout_at(x: Real, schedule: ReadoutSchedule) -> ReadoutParameters:
        expected = model.scheduled_sums(x, schedule)
        noise = _noise_power(sums.sums[:, 44] - expected[:, 44], box, sums.block_counts)
        return _decode_readout(x, states, noise)

    def weighted_criterion(x: Real) -> MomentCriterion:
        schedule = model.schedule(x)
        readout = readout_at(x, schedule)
        per_block = segment_covariances(readout, schedule)
        cov = average_covariances(
            per_block, counts, sums.block_counts.astype(np.float64)
        )
        return MomentCriterion(sums.sums, counts, whitening(cov))

    first = weighted_criterion(start)
    coarse = gauss_newton(
        lambda x: first.residual(model.model_sums(x)),
        lambda x: first.jacobian(model.model_jacobian(x)),
        start,
        bounds,
        sum_groups,
    )
    criterion = weighted_criterion(coarse.x)

    def jacobian(x: Real) -> SegmentJacobian:
        return criterion.jacobian(model.model_jacobian(x))

    def factor(x: Real) -> Real:
        return segment_factor(jacobian(x), model.schedule_directions[1][:, 1:])

    refined = gauss_newton(
        lambda x: criterion.residual(model.model_sums(x)),
        jacobian,
        coarse.x,
        bounds,
        sum_groups,
    )
    return TransitionFit(
        model.schedule(refined.x),
        refined.x,
        counts,
        factor,
        readout_at,
        refined.j,
        coarse.converged and refined.converged,
    )


def detection_line(points: int) -> float:
    """Return the 0.001 upper-tail threshold for the two-state stage-one J."""
    return float(chi2.isf(0.001, 48 * points - (8 + 2 * points + 1)))
