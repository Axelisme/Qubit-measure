"""T1 cold start and two-step GMM on the finite readout-chain sums."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import logm
from scipy.special import expit

from ._profile_subproblem import Box
from ._readout_chain_gmm import (
    DEGREES,
    FIT_MOMENTS,
    GaussNewtonFit,
    MomentCriterion,
    Real,
    average_covariances,
    gauss_newton,
    whitening,
)
from ._readout_chain_model import (
    BlockOperators,
    ReadoutCovarianceUnavailable,
    ReadoutDifferentials,
    ReadoutParameters,
    ReadoutSchedule,
    finite_covariance,
    long_run_covariances,
    pair_moments,
    readout_operators,
    require_schedule_probabilities,
    round_lengths,
    sweep_from_blocks,
)
from ._readout_chain_t1_wait import (
    LOG_ODDS_FLOOR,
    PROBABILITY_FLOOR,
    RATE_CAP,
    WaitDynamics,
    decode_wait,
)
from .failure import AnalysisFailed
from .readout_chain_stats import READOUT_CHAIN_STATISTICS, ReadoutChainSums

NUMERICAL_FAILURES = (
    ArithmeticError,
    np.linalg.LinAlgError,
    ReadoutCovarianceUnavailable,
)


def _off_diagonal(states: int) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Read transitions are packed in row order with the diagonal omitted."""
    rows, cols = np.nonzero(~np.eye(states, dtype=bool))
    return rows, cols


def _rate_directions(states: int) -> Real:
    i, j = _off_diagonal(states)
    directions = np.zeros((i.size, states, states))
    directions[np.arange(i.size), i, j] = 1
    directions[np.arange(i.size), i, i] = -1
    return directions


def _z(rows: Real, index: int) -> NDArray[np.complex128]:
    return rows[..., index] + 1j * rows[..., index + 1]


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
            np.full(rates, PROBABILITY_FLOOR),
            np.full(states - 1, LOG_ODDS_FLOOR),
            np.full(rates // 2, PROBABILITY_FLOOR),
        ]
        upper = np.r_[
            middle + half_width,
            np.full(rates, 5.0),
            np.full(rates, 0.45),
            np.full(states - 1, -LOG_ODDS_FLOOR),
            np.ones(rates // 2),
        ]
        return lower, upper


def _iq_box(last: Real) -> _IQBox:
    a, b = complex(_z(last, 36)), complex(_z(last, 40))
    variance = float(last[44] / 2 + last[20] - (abs(a) ** 2 + abs(b) ** 2) / 2)
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("The final wait must have positive, finite IQ variance")
    second = complex(_z(last, 38) + _z(last, 42) - a * a - b * b) / 2
    sigma = float(np.sqrt(max((variance - abs(second)) / 2, 1e-6 * variance)))
    return _IQBox((a + b) / 2, variance, sigma)


def _pair_powers(means: Real) -> NDArray[np.complex128]:
    """Return holomorphic powers of the pair average, from degree 0 to 4."""
    a, a2, b, b2 = (_z(means, col) for col in (36, 38, 40, 42))
    return np.column_stack(
        (
            np.ones(len(means), dtype=np.complex128),
            (a + b) / 2,
            (a2 + 2 * _z(means, 22) + b2) / 4,
            _z(means, 0),
            _z(means, 2),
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
                np.column_stack((first, _z(means, 6), _z(means, 10))),
                np.column_stack((first, _z(means, 4), _z(means, 8))).conj(),
            )
        )
        rhs = np.concatenate(
            (powers[:, 3], powers[:, 4], _z(means, 47), _z(means, 45).conj())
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
        moments[:, 1:, 0] = np.column_stack((_z(means, 36), _z(means, 38)))[
            :, : states - 1
        ]
        moments[:, 0, 1:] = np.column_stack((_z(means, 40), _z(means, 42)))[
            :, : states - 1
        ]
    conjugate = moments.copy()
    conjugate[:, 0, 1:] = moments[:, 0, 1:].conj()
    for i in range(1, states):
        for j in range(1, states):
            index = (4 if across else 20) + 4 * (2 * (i - 1) + j - 1)
            moments[:, i, j] = _z(means, index + 2)
            conjugate[:, i, j] = _z(means, index)
    direct = (inv @ moments @ inv.T).real
    if across:
        return direct
    # Re(L) Re(R) = Re(L R + L conj(R)) / 2.
    return (direct + (inv @ conjugate @ inv.conj().T).real) / 2


def _conditional(table: Real) -> Real:
    mass = table.sum(axis=-1, keepdims=True)
    threshold = np.finfo(float).eps * np.maximum(
        1, np.abs(table).sum(axis=-1, keepdims=True)
    )
    if np.any(np.abs(mass) <= threshold):
        raise ArithmeticError("A readout transition table row has no identified mass")
    return table / mass


def _project_simplex(rows: Real) -> Real:
    """Project each row to the nearest nonnegative unit-sum row."""
    ordered = np.sort(rows, axis=1)[:, ::-1]
    shifts = (np.cumsum(ordered, axis=1) - 1) / np.arange(1, rows.shape[1] + 1)
    threshold = shifts[np.arange(len(rows)), (ordered > shifts).sum(axis=1) - 1]
    return np.maximum(rows - threshold[:, None], 0)


def _wait_seed(mass: Real, step: Real, spacing: float) -> Real:
    if mass.size == 2:
        rho = np.clip(np.trace(step) - 1, PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
        return np.array([-np.log(rho) / (spacing * RATE_CAP)])
    q = np.asarray(logm(step), dtype=np.complex128).real / spacing
    if not np.isfinite(q).all():
        raise ArithmeticError("Nonfinite matrix logarithm in the three-state wait seed")
    p = mass / mass.sum()
    flux = p[:, None] * q
    i, j = np.triu_indices(3, k=1)
    symmetric_flux = (flux[i, j] + flux[j, i]) / 2
    cap = RATE_CAP * p[i] * p[j] / (p[i] + p[j])
    return symmetric_flux / cap


def _cold_start(waits: Real, means: Real, bounds: Box, states: int) -> Real:
    centers = _cold_centers(means, states)
    across = _pair_table(means, centers, across=True)
    mass = across[-1].sum(axis=1)
    order = np.argsort(-mass)
    centers = centers[order]
    mass = np.maximum(mass[order], PROBABILITY_FLOOR)
    inside = _conditional(_pair_table(means, centers, across=False).mean(axis=0))
    flips = _project_simplex(inside)[_off_diagonal(states)]
    transitions = _conditional(across[waits > 0][:, order][:, :, order])
    step = np.linalg.lstsq(
        transitions[:-1].reshape(-1, states),
        transitions[1:].reshape(-1, states),
        rcond=None,
    )[0]
    fractions = _wait_seed(
        mass, np.asarray(step, dtype=np.float64), float(waits[1] - waits[0])
    )
    return np.clip(
        np.r_[
            np.column_stack((centers.real, centers.imag)).ravel(),
            np.zeros_like(flips),
            flips,
            np.log(mass[1:] / mass[0]),
            fractions,
        ],
        *bounds,
    )


def population(x: Real) -> Real:
    """Return both thermal populations in fit-coordinate order."""
    return np.asarray(expit(np.array([-x[8], x[8]])), dtype=np.float64)


def relaxation_rate(x: Real) -> float:
    """Return the two-state relaxation rate in inverse µs."""
    return RATE_CAP * float(x[9])


def decay_time(x: Real) -> float:
    """Lifetime in µs of the single nonstationary wait mode."""
    return 1 / relaxation_rate(x)


def decay_time_gradient(x: Real) -> Real:
    """Differentiate the lifetime in the fit coordinates."""
    gradient = np.zeros_like(x)
    gradient[9] = -RATE_CAP * decay_time(x) ** 2
    return gradient


def decode_readout(x: Real, states: int, noise_power: float) -> ReadoutParameters:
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
class _SweepModel:
    """Convert optimizer coordinates to finite-sweep moments and derivatives."""

    waits: Real
    sums: ReadoutChainSums
    states: Literal[2, 3]
    _readout_key: Real | None = field(default=None, init=False)
    _primal_blocks: BlockOperators | None = field(default=None, init=False)
    _jet_blocks: BlockOperators | None = field(default=None, init=False)
    _wait_key: Real | None = field(default=None, init=False)
    _schedule: ReadoutSchedule | None = field(default=None, init=False)
    _wait_dynamics: WaitDynamics | None = field(default=None, init=False)

    @cached_property
    def _exposure(self) -> tuple[int, NDArray[np.int64]]:
        return round_lengths(
            self.sums.block_counts, self.sums.pair_counts, len(self.waits)
        )

    @property
    def first_segment_length(self) -> int:
        """Return the number of blocks per round at the first wait point."""
        return int(self._exposure[1][0])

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
        return ReadoutDifferentials(dc, dg, df, np.zeros(end_readout))

    def _blocks(self, x: Real, *, differentiate: bool) -> BlockOperators:
        # The cached operators depend only on the readout coordinates, not on
        # the waits. Copy the key because solvers can reuse coordinate buffers.
        prefix = x[: 2 * self.states**2]
        if self._readout_key is None or not np.array_equal(prefix, self._readout_key):
            self._readout_key = prefix.copy()
            self._primal_blocks = self._jet_blocks = None
        saved = self._jet_blocks if differentiate else self._primal_blocks
        if saved is None:
            readout = decode_readout(x, self.states, 0.0)
            directions = self._readout_directions if differentiate else None
            saved = readout_operators(readout, directions)
            if differentiate:
                self._jet_blocks = saved
            else:
                self._primal_blocks = saved
        return saved

    def schedule(self, x: Real) -> ReadoutSchedule:
        """Return the initial thermal population and one transition per wait."""
        tail = x[2 * self.states**2 :]
        if (
            self._schedule is not None
            and self._wait_key is not None
            and np.array_equal(tail, self._wait_key)
        ):
            return self._schedule
        wait = decode_wait(x, 3) if self.states == 3 else None
        if wait is None:
            p = population(x)
            mixed = -np.expm1(-relaxation_rate(x) * self.waits)
            transitions = np.eye(2) + mixed[:, None, None] * (p - np.eye(2))
        else:
            p, transitions = wait.p, wait.transitions(self.waits)
        schedule = ReadoutSchedule(
            transitions, p, self.sums.block_counts, self.sums.pair_counts
        )
        # These probabilities come from the model, not from the input sweep.
        try:
            require_schedule_probabilities(schedule, self.states)
        except ValueError as exc:
            raise ArithmeticError(f"Invalid fitted wait probabilities: {exc}") from exc
        self._wait_key = tail.copy()
        self._schedule = schedule
        self._wait_dynamics = wait
        return schedule

    def model_sums(self, x: Real) -> Real:
        """Return noise-free sums; only the omitted noise moment needs noise power."""
        return sweep_from_blocks(
            self._blocks(x, differentiate=False),
            self.schedule(x),
            self._exposure,
            None,
            None,
        ).sums

    def _wait_directions(self, x: Real, schedule: ReadoutSchedule) -> tuple[Real, Real]:
        wait = self._wait_dynamics
        if wait is not None:
            return wait.transition_jacobian(self.waits), wait.dp
        p = schedule.initial
        rate = relaxation_rate(x)
        dp = np.array([p[0] * p[1] * np.array([-1.0, 1.0]), [0.0, 0.0]])
        dt = np.stack(
            (
                -np.expm1(-rate * self.waits)[:, None, None]
                * np.broadcast_to(dp[0], (2, 2)),
                (RATE_CAP * self.waits * np.exp(-rate * self.waits))[:, None, None]
                * (p - np.eye(2)),
            )
        )
        return dt, dp

    def model_jacobian(self, x: Real) -> Real:
        """Differentiate the same finite-sweep expectation as model_sums."""
        schedule = self.schedule(x)
        dt, d_thermal = self._wait_directions(x, schedule)
        if not np.isfinite(dt).all() or not np.isfinite(d_thermal).all():
            raise ArithmeticError("Nonfinite fitted wait derivatives")
        dp = np.zeros((x.size, self.states))
        dp[2 * self.states**2 :] = d_thermal
        return sweep_from_blocks(
            self._blocks(x, differentiate=True),
            schedule,
            self._exposure,
            dt,
            dp,
            separate_directions=True,
        ).jacobian

    def noise_power(self, x: Real, counts: Real, box: _IQBox) -> float:
        """Estimate circular read noise from the squared difference moment."""
        excess = self.sums.sums[:, 44] - self.model_sums(x)[:, 44]
        power = excess.sum() / (2 * counts[:, 44].sum())
        return float(
            np.clip(power, 2 * (0.1 * box.sigma) ** 2, 2 * (3 * box.sigma) ** 2)
        )


@dataclass(frozen=True)
class StateFit:
    """Two-step optimum, fixed criterion for profiles, and model for plotting."""

    x: Real
    bounds: Box
    j: float
    converged: bool
    residual: Callable[[Real], Real]
    jacobian: Callable[[Real], Real]
    readout: ReadoutParameters
    schedule: ReadoutSchedule
    counts: Real
    first_converged: bool
    decode_model: Callable[[Real], tuple[ReadoutParameters, ReadoutSchedule]]

    def refit(self, start: Real, check_time: Callable[[], None]) -> "StateFit":
        """Refine a new start using this fit's second-step weights and bounds."""

        def residual(point: Real) -> Real:
            check_time()
            return self.residual(point)

        def jacobian(point: Real) -> Real:
            check_time()
            return self.jacobian(point)

        refined = gauss_newton(residual, jacobian, start, self.bounds)
        readout, schedule = self.decode_model(refined.x)
        check_time()
        return replace(
            self,
            x=refined.x,
            j=refined.j,
            converged=self.first_converged and refined.converged,
            readout=readout,
            schedule=schedule,
        )


def _validated_means(waits: Real, sums: ReadoutChainSums) -> tuple[Real, Real]:
    """Return each point's statistic means and their denominators."""
    if waits.ndim != 1 or not np.isfinite(waits).all():
        raise ValueError("Expected a one-dimensional sweep of finite waits in µs")
    if np.count_nonzero(waits > 0) < 3:
        raise ValueError("Readout-chain T1 needs at least three positive waits")
    if np.any(waits < 0):
        raise ValueError("Readout-chain T1 waits must be nonnegative")
    spacing = np.diff(waits)
    if spacing[0] <= 0 or not np.allclose(spacing, spacing[0], rtol=1e-10, atol=0):
        raise ValueError("Readout-chain T1 waits must be increasing and evenly spaced")
    if sums.sums.shape != (len(waits), READOUT_CHAIN_STATISTICS):
        raise ValueError("Expected one row of 49 readout-chain sums per wait")
    round_lengths(sums.block_counts, sums.pair_counts, len(waits))
    if np.any(sums.pair_counts == 0):
        raise ValueError("Each fitted wait needs at least one adjacent pair")
    counts = np.where(
        pair_moments(), sums.pair_counts[:, None], sums.block_counts[:, None]
    ).astype(np.float64)
    means = sums.sums / counts
    if not np.isfinite(means).all():
        raise ValueError("Expected 49 finite means at every fitted wait")
    return means, counts


def fit_states(
    waits: Real,
    sums: ReadoutChainSums,
    states: Literal[2, 3],
    check_time: Callable[[], None],
) -> StateFit:
    """Validate the sweep and fit scale- then covariance-weighted moments.

    Pass a one-dimensional, nonnegative, increasing and evenly spaced wait
    axis in µs with at least three positive points, and one row of sums and
    counts per wait. The check_time callback raises AnalysisFailed when
    the shared CPU budget is exhausted.

    The second step uses fixed long-run weights, except at wait zero in a
    two-state fit: use the covariance of the sums of one round starting from
    the first-step thermal population, with independent rounds. If that fit
    does not converge, try one warm start derived from positive waits. Only
    a full-sweep retry with both steps converged replaces the original fit.
    The retry uses the same check_time; on timeout, numerical failure or
    nonconvergence, keep the original fit.
    """
    means, counts = _validated_means(waits, sums)
    original = _fit_states_once(
        _SweepModel(waits, sums, states), means, counts, check_time
    )
    if states != 2 or original.converged or waits[0] != 0:
        return original

    # Use the already validated rows; dropping wait zero changes the
    # reference spacing for a floating-point equidistance check.
    rows = slice(1, None)
    positive = _SweepModel(
        waits[rows],
        ReadoutChainSums(
            sums.sums[rows], sums.block_counts[rows], sums.pair_counts[rows]
        ),
        2,
    )
    positive_means, positive_counts = means[rows], counts[rows]
    try:
        warm = _fit_states_once(positive, positive_means, positive_counts, check_time)
        if warm.converged:
            retry = _fit_states_once(
                _SweepModel(waits, sums, 2), means, counts, check_time, start=warm.x
            )
            if retry.converged:
                return retry
    except (AnalysisFailed, *NUMERICAL_FAILURES):
        # A failed optional retry does not invalidate the original estimate.
        pass
    return original


def _fit_states_once(
    model: _SweepModel,
    means: Real,
    counts: Real,
    check_time: Callable[[], None],
    *,
    start: Real | None = None,
) -> StateFit:
    waits, sums, states = model.waits, model.sums, model.states
    iq_box = _iq_box(means[-1])
    check_time()
    bounds = iq_box.bounds(states)
    x = (
        _cold_start(waits, means, bounds, states)
        if start is None
        else np.clip(start, *bounds)
    )
    dimensions = DEGREES[FIT_MOMENTS]
    scale = np.sqrt(counts[:, FIT_MOMENTS]) / np.sqrt(iq_box.variance) ** dimensions
    first = MomentCriterion(
        sums.sums, counts, np.eye(len(dimensions)) * scale[:, None, :]
    )

    def solve(criterion: MomentCriterion, start: Real) -> GaussNewtonFit:
        def residual(point: Real) -> Real:
            check_time()
            return criterion.residual(model.model_sums(point))

        def jacobian(point: Real) -> Real:
            check_time()
            return criterion.jacobian(model.model_jacobian(point))

        return gauss_newton(residual, jacobian, start, bounds)

    coarse = solve(first, x)
    check_time()
    blocks = sums.block_counts.astype(np.float64)
    noise = model.noise_power(coarse.x, counts, iq_box)
    readout = decode_readout(coarse.x, states, noise)
    schedule = model.schedule(coarse.x)
    if states == 2 and waits[0] == 0:
        length = model.first_segment_length
        at_zero = finite_covariance(
            readout, schedule.between_pairs[0], schedule.initial, length
        )
        after_zero = long_run_covariances(readout, schedule.between_pairs[1:])
        # Converting to per-block units lets the same count scaling apply:
        # total blocks / length is the number of independent rounds.
        per_block = np.concatenate((at_zero[None] / length, after_zero))
    else:
        per_block = long_run_covariances(readout, schedule.between_pairs)
    final_weights = whitening(average_covariances(per_block, counts, blocks))
    criterion = replace(first, weights=final_weights)
    refined = solve(criterion, coarse.x)
    noise = model.noise_power(refined.x, counts, iq_box)
    check_time()

    def decode_model(point: Real) -> tuple[ReadoutParameters, ReadoutSchedule]:
        noise = model.noise_power(point, counts, iq_box)
        return decode_readout(point, states, noise), model.schedule(point)

    return StateFit(
        refined.x,
        bounds,
        refined.j,
        coarse.converged and refined.converged,
        lambda point: criterion.residual(model.model_sums(point)),
        lambda point: criterion.jacobian(model.model_jacobian(point)),
        decode_readout(refined.x, states, noise),
        model.schedule(refined.x),
        counts,
        coarse.converged,
        decode_model,
    )
