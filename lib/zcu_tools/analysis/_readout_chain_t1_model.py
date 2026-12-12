"""Two-state T1 parameterization and two-step fit of the finite readout-chain sums."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit

from ._profile_subproblem import Box
from ._readout_chain_gmm import (
    DEGREES,
    FIT_MOMENTS,
    PAIR_MOMENTS,
    GaussNewtonFit,
    MomentCriterion,
    Real,
    average_covariances,
    gauss_newton,
    whitening,
)
from ._readout_chain_model import (
    ReadoutChainDirections,
    ReadoutParameters,
    ReadoutSchedule,
    finite_sums,
    finite_sums_jacobian,
    long_run_covariances,
    round_lengths,
)
from .readout_chain_stats import READOUT_CHAIN_STATISTICS, ReadoutChainSums

_PROBABILITY_FLOOR = 1e-12
_RATE_CAP = 10.0  # per µs
_SIZE = 10
_CENTER_DIRECTIONS = np.zeros((_SIZE, 2), dtype=np.complex128)
_CENTER_DIRECTIONS[:4] = [[1, 0], [1j, 0], [0, 1], [0, 1j]]
_RATE_DIRECTIONS = np.array([[[-1.0, 1.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, -1.0]]])
_GENERATOR_DIRECTIONS = np.zeros((_SIZE, 2, 2))
_GENERATOR_DIRECTIONS[4:6] = _RATE_DIRECTIONS
_FLIP_DIRECTIONS = np.zeros((_SIZE, 2, 2))
_FLIP_DIRECTIONS[6:8] = _RATE_DIRECTIONS


def _z(rows: Real, index: int) -> NDArray[np.complex128]:
    return rows[..., index] + 1j * rows[..., index + 1]


@dataclass(frozen=True)
class _IQBox:
    """Moment-based center of the IQ box, trace variance and reference axis noise."""

    mean: complex
    variance: float
    sigma: float

    def bounds(self) -> Box:
        """Pack the two-state parameter box around the measured IQ mean."""
        middle = np.tile([self.mean.real, self.mean.imag], 2)
        half_width = 10 * np.sqrt(self.variance)
        log_floor = np.log(_PROBABILITY_FLOOR)
        lower = np.r_[
            middle - half_width,
            0.0,
            0.0,
            np.full(2, _PROBABILITY_FLOOR),
            log_floor,
            _PROBABILITY_FLOOR,
        ]
        upper = np.r_[middle + half_width, 5.0, 5.0, 0.45, 0.45, -log_floor, 1.0]
        return lower, upper


def _iq_box(last: Real) -> _IQBox:
    a, b = complex(_z(last, 36)), complex(_z(last, 40))
    variance = float(last[44] / 2 + last[20] - (abs(a) ** 2 + abs(b) ** 2) / 2)
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("The final wait must have positive, finite IQ variance")
    second = complex(_z(last, 38) + _z(last, 42) - a * a - b * b) / 2
    sigma = float(np.sqrt(max((variance - abs(second)) / 2, 1e-6 * variance)))
    return _IQBox((a + b) / 2, variance, sigma)


def _cold_centers(means: Real) -> NDArray[np.complex128]:
    a, a2, b, b2 = (_z(means, col) for col in (36, 38, 40, 42))
    m1 = ((a + b) / 2).mean()
    m2 = ((a2 + 2 * _z(means, 22) + b2) / 4).mean()
    m3 = _z(means, 0).mean()
    # E[u^k (u - c0)(u - c1)] ~= 0 for k = 0, 1.
    coef, _, rank, _ = np.linalg.lstsq(
        np.array([[1, m1], [m1, m2]]), -np.array([m2, m3]), rcond=None
    )
    roots = np.asarray(np.roots([1, coef[1], coef[0]]), dtype=np.complex128)
    if rank != 2 or roots.shape != (2,) or roots[0] == roots[1]:
        raise ArithmeticError(
            "Prony equations do not identify two distinct readout centers"
        )
    return roots


def _pair_table(means: Real, centers: NDArray[np.complex128], *, across: bool) -> Real:
    """Convert two-read moments to a joint table via the linear Lagrange basis."""
    inv = np.linalg.inv(np.stack((np.ones(2), centers)))
    moments = np.ones((len(means), 2, 2), dtype=np.complex128)
    a, b = _z(means, 36), _z(means, 40)
    if across:
        moments[:, 1, 0] = moments[:, 0, 1] = (a + b) / 2
        moments[:, 1, 1] = _z(means, 6)
        return (inv @ moments @ inv.T).real
    moments[:, 1, 0], moments[:, 0, 1] = a, b
    moments[:, 1, 1] = _z(means, 22)
    direct = (inv @ moments @ inv.T).real
    moments[:, 0, 1] = b.conj()
    moments[:, 1, 1] = _z(means, 20)
    # Re(L) Re(R) = Re(L R + L conj(R)) / 2.
    return (direct + (inv @ moments @ inv.conj().T).real) / 2


def _conditional(table: Real) -> Real:
    mass = table.sum(axis=-1, keepdims=True)
    threshold = np.finfo(float).eps * np.maximum(
        1, np.abs(table).sum(axis=-1, keepdims=True)
    )
    if np.any(np.abs(mass) <= threshold):
        raise ArithmeticError("A readout transition table row has no identified mass")
    return table / mass


def _cold_start(waits: Real, means: Real, bounds: Box) -> Real:
    centers = _cold_centers(means)
    across = _pair_table(means, centers, across=True)
    mass = across[-1].sum(axis=1)
    order = np.argsort(-mass)
    centers = centers[order]
    mass = np.maximum(mass[order], _PROBABILITY_FLOOR)
    inside = _conditional(_pair_table(means, centers, across=False).mean(axis=0))
    # Project each normalized two-entry row to the probability simplex.
    flips = np.clip(inside[[0, 1], [1, 0]], _PROBABILITY_FLOOR, 0.45)
    transitions = _conditional(across[waits > 0])
    step = np.linalg.lstsq(
        transitions[:-1].reshape(-1, 2), transitions[1:].reshape(-1, 2), rcond=None
    )[0]
    rho = np.clip(np.trace(step) - 1, _PROBABILITY_FLOOR, 1 - _PROBABILITY_FLOOR)
    fraction = -np.log(rho) / ((waits[1] - waits[0]) * _RATE_CAP)
    return np.clip(
        np.r_[
            np.column_stack((centers.real, centers.imag)).ravel(),
            0.0,
            0.0,
            flips,
            np.log(mass[1] / mass[0]),
            fraction,
        ],
        *bounds,
    )


def population(x: Real) -> Real:
    """Return both thermal populations in fit-coordinate order."""
    return np.asarray(expit(np.array([-x[8], x[8]])), dtype=np.float64)


def relaxation_rate(x: Real) -> float:
    """Return the two-state relaxation rate in inverse µs."""
    return _RATE_CAP * float(x[9])


def decay_time(x: Real) -> float:
    """Lifetime in µs of the single nonstationary wait mode."""
    return 1 / relaxation_rate(x)


def decay_time_gradient(x: Real) -> Real:
    """Differentiate the lifetime in the fit coordinates."""
    gradient = np.zeros_like(x)
    gradient[9] = -_RATE_CAP * decay_time(x) ** 2
    return gradient


def population_gradient(x: Real, index: int) -> Real:
    """Differentiate one thermal population in the fit coordinates."""
    p = population(x)
    gradient = np.zeros_like(x)
    gradient[8] = p[0] * p[1] * (1 if index == 1 else -1)
    return gradient


def _readout(x: Real, noise_power: float) -> ReadoutParameters:
    return ReadoutParameters(
        x[:4:2] + 1j * x[1:4:2],
        np.einsum("i,ijk->jk", x[4:6], _RATE_DIRECTIONS),
        np.eye(2) + np.einsum("i,ijk->jk", x[6:8], _RATE_DIRECTIONS),
        noise_power,
    )


@dataclass(frozen=True)
class _SweepModel:
    """Convert optimizer coordinates to finite-sweep moments and derivatives."""

    waits: Real
    sums: ReadoutChainSums

    def schedule(self, x: Real) -> ReadoutSchedule:
        """Decode detailed-balance waits via the closed two-state exponential."""
        p = population(x)
        mixed = -np.expm1(-relaxation_rate(x) * self.waits)
        transitions = np.eye(2) + mixed[:, None, None] * (p - np.eye(2))
        return ReadoutSchedule(
            transitions, p, self.sums.block_counts, self.sums.pair_counts
        )

    def model_sums(self, x: Real) -> Real:
        """Return noise-free sums; only the omitted noise moment needs noise power."""
        return finite_sums(_readout(x, 0.0), self.schedule(x))

    def model_jacobian(self, x: Real) -> Real:
        """Differentiate the same finite-sweep expectation as model_sums."""
        schedule = self.schedule(x)
        p = schedule.initial
        rate = relaxation_rate(x)
        dt = np.zeros((_SIZE, *schedule.between_pairs.shape))
        dp = np.zeros((_SIZE, 2))
        dp[8] = p[0] * p[1] * np.array([-1.0, 1.0])
        dt[8] = -np.expm1(-rate * self.waits)[:, None, None] * dp[8]
        dt[9] = (_RATE_CAP * self.waits * np.exp(-rate * self.waits))[:, None, None] * (
            p - np.eye(2)
        )
        directions = ReadoutChainDirections(
            _CENTER_DIRECTIONS,
            _GENERATOR_DIRECTIONS,
            _FLIP_DIRECTIONS,
            np.zeros(_SIZE),
            dt,
            dp,
        )
        return finite_sums_jacobian(_readout(x, 0.0), schedule, directions).jacobian

    def noise_power(self, x: Real, counts: Real, box: _IQBox) -> float:
        """Estimate circular read noise from the squared difference moment."""
        excess = self.sums.sums[:, 44] - self.model_sums(x)[:, 44]
        power = excess.sum() / (2 * counts[:, 44].sum())
        return float(
            np.clip(power, 2 * (0.1 * box.sigma) ** 2, 2 * (3 * box.sigma) ** 2)
        )


@dataclass(frozen=True)
class TwoStateFit:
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
        PAIR_MOMENTS, sums.pair_counts[:, None], sums.block_counts[:, None]
    ).astype(np.float64)
    means = sums.sums / counts
    if not np.isfinite(means).all():
        raise ValueError("Expected 49 finite means at every fitted wait")
    return means, counts


def fit_two_states(
    waits: Real, sums: ReadoutChainSums, check_time: Callable[[], None]
) -> TwoStateFit:
    """Validate the sweep and fit scale- then covariance-weighted moments."""
    means, counts = _validated_means(waits, sums)
    iq_box = _iq_box(means[-1])
    check_time()
    model = _SweepModel(waits, sums)
    bounds = iq_box.bounds()
    x = _cold_start(waits, means, bounds)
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
    covariance = long_run_covariances(
        _readout(coarse.x, noise), model.schedule(coarse.x).between_pairs
    )
    final_weights = whitening(average_covariances(covariance, counts, blocks))
    refined = solve(replace(first, weights=final_weights), coarse.x)
    noise = model.noise_power(refined.x, counts, iq_box)
    check_time()

    # Profile the final criterion outside the fitting CPU budget.
    criterion = replace(first, weights=final_weights)
    return TwoStateFit(
        refined.x,
        bounds,
        refined.j,
        coarse.converged and refined.converged,
        lambda point: criterion.residual(model.model_sums(point)),
        lambda point: criterion.jacobian(model.model_jacobian(point)),
        _readout(refined.x, noise),
        model.schedule(refined.x),
        counts,
    )
