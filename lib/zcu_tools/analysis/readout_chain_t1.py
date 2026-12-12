"""Readout-chain T1 analysis."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from time import perf_counter, thread_time
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2

from ._profile_endpoint import (
    EndpointEvaluationError,
    EndpointFailure,
    EndpointProblem,
    solve_endpoint,
)
from ._readout_chain_gmm import PAIR_MOMENTS, average_covariances
from ._readout_chain_model import (
    ReadoutCovarianceUnavailable,
    finite_sums,
    long_run_covariances,
    projected_pair_moments,
)
from ._readout_chain_t1_model import (
    TwoStateFit,
    decay_time,
    decay_time_gradient,
    fit_two_states,
    population,
    population_gradient,
    relaxation_rate,
)
from .failure import AnalysisFailed
from .readout_chain_stats import ReadoutChainSums


@dataclass(frozen=True)
class ReadoutChainT1Sweep:
    """One readout-chain T1 sweep ready for fitting."""

    waits_us: NDArray[np.float64]
    """Shape (points,). Nonnegative waits in µs, increasing and evenly spaced.
    At least three waits are positive.
    """
    sums: ReadoutChainSums
    """Accumulated sums; every point needs at least one pair and equal round counts."""


class IntervalBound(StrEnum):
    """Which criterion-difference limits the fit determined."""

    TWO_SIDED_68 = "two_sided_68"  # Both endpoints are set.
    UPPER_95 = "upper_95"  # Only high is set.
    LOWER_95 = "lower_95"  # Only low is set.
    NOT_DETERMINED = "not_determined"  # Neither endpoint is set.


@dataclass(frozen=True)
class IntervalEstimate:
    """A point estimate with its criterion-difference interval or one-sided bound."""

    estimate: float
    """Point estimate in the quantity's units, even when no endpoint is known."""
    bound: IntervalBound
    """Interval kind, including which endpoints are available."""
    low: float | None
    """Lower endpoint in the estimate's units; None for an upper or undetermined bound."""
    high: float | None
    """Upper endpoint in the estimate's units; None for a lower or undetermined bound."""


class ReadoutChainT1Status(StrEnum):
    """Outcome of the f-state detection and model selection."""

    TWO_STATE = "two_state"  # f not detected.
    THREE_STATE = "three_state"  # f detected.
    THREE_STATE_FAILED = "three_state_failed"  # f detected; reported two-state result.


@dataclass(frozen=True)
class ReadoutChainReadout:
    """Fitted readout parameters, named by the population labels."""

    centers_iq: Mapping[str, tuple[float, float]]
    """Centers (I, Q) in acquisition units; keys g, e and, for three states, f."""
    noise_sigma: float
    """Noise standard deviation per IQ axis, in acquisition units."""
    during_readout: Mapping[str, float]
    """Rate × readout window length (dimensionless); keys are ordered pairs such as ge."""
    after_readout: Mapping[str, float]
    """Post-window flip probabilities, as fractions; same keys as during_readout."""


@dataclass(frozen=True)
class ReadoutChainT1Fit:
    """Fitted readout-chain T1 parameters, intervals, diagnostics and plot data."""

    states: Literal[2, 3]
    """Number of states in the reported model."""
    status: ReadoutChainT1Status
    """f detection and model selection outcome."""
    converged: bool
    """True when both steps converged in each fit, including before escalation."""
    t1_us: IntervalEstimate
    """Decay time in µs of the largest-amplitude population-correlation mode."""
    t1b_us: IntervalEstimate | None
    """Decay time in µs of the other mode; None for two states."""
    t1b_share: float | None
    """T1b's fraction of the total absolute mode amplitude; None for two states."""
    t1_order_uncertain: bool
    """True if the modes exchange amplitude order at an interval endpoint."""
    thermal_populations: Mapping[str, IntervalEstimate]
    """Equilibrium population fractions during waits; g, e and, for three states, f."""
    ef_not_separable: bool
    """True if the lower criterion-difference limit for p_e − p_f is nonpositive or failed."""
    wait_rates_per_us: Mapping[str, float]
    """Thermal transition rates in µs⁻¹; keys are ordered label pairs such as ge."""
    readout: ReadoutChainReadout
    """Readout centers, per-axis noise and transition parameters."""
    j: float
    """Dimensionless GMM criterion of the final model."""
    dof: int
    """Degrees of freedom of the final model's criterion, a count."""
    j_line: float
    """Dimensionless detection line used to compare the final criterion."""
    elapsed_s: float
    """Wall-clock seconds for fitting and interval computation."""
    plot: "ReadoutChainT1PlotData"
    """Data for the analysis figure, not part of the MCP reply."""


def fit_readout_chain_t1(
    sweep: ReadoutChainT1Sweep, *, cpu_time_limit_s: float = 60.0
) -> ReadoutChainT1Fit:
    """Fit a T1 readout-chain sweep and compute every interval.

    T1 constraints: the wait relaxes toward thermal populations with six
    rates under detailed balance, f can be thermally excited, and each pair's
    two-state relaxation rate is at most 10 per µs. Readout transitions during
    and after the window are free and do not follow detailed balance.

    Raises ValueError when the sweep breaks its contract, and AnalysisFailed
    when the two-state fit fails or the fits exceed cpu_time_limit_s of thread
    CPU time before a two-state result exists.
    """
    start = perf_counter()
    deadline = thread_time() + cpu_time_limit_s

    def check_time() -> None:
        if thread_time() >= deadline:
            raise AnalysisFailed("Readout-chain T1 exceeded its thread CPU time limit")

    try:
        fit = fit_two_states(sweep.waits_us, sweep.sums, check_time)
    except (
        ArithmeticError,
        np.linalg.LinAlgError,
        ReadoutCovarianceUnavailable,
    ) as exc:
        raise AnalysisFailed(f"Readout-chain T1 two-state fit failed: {exc}") from exc

    p = fit.schedule.initial
    g, e = np.argsort(-p)
    rate = relaxation_rate(fit.x)
    labels = {"g": g, "e": e}
    pairs = {"ge": (g, e), "eg": (e, g)}
    readout = ReadoutChainReadout(
        {
            key: (
                float(fit.readout.centers[i].real),
                float(fit.readout.centers[i].imag),
            )
            for key, i in labels.items()
        },
        float(np.sqrt(fit.readout.noise_power / 2)),
        {key: float(fit.readout.generator[i, k]) for key, (i, k) in pairs.items()},
        {key: float(fit.readout.flip[i, k]) for key, (i, k) in pairs.items()},
    )
    waits = sweep.waits_us
    t1, excited = _two_state_intervals(fit, int(e), float(waits[-1]))
    populations = {"g": _complement(excited, float(p[g])), "e": excited}
    plot = _two_state_plot(sweep, fit, rate)
    dof = 48 * len(waits) - fit.x.size
    return ReadoutChainT1Fit(
        states=2,
        # Until escalation is available, the report still flags an excess J.
        status=ReadoutChainT1Status.TWO_STATE,
        converged=fit.converged,
        t1_us=t1,
        t1b_us=None,
        t1b_share=None,
        t1_order_uncertain=False,
        thermal_populations=populations,
        ef_not_separable=False,
        wait_rates_per_us={"ge": rate * float(p[e]), "eg": rate * float(p[g])},
        readout=readout,
        j=fit.j,
        dof=dof,
        j_line=float(chi2.isf(1e-3, dof)),
        elapsed_s=perf_counter() - start,
        plot=plot,
    )


def _two_state_intervals(
    fit: TwoStateFit, excited: int, max_wait: float
) -> tuple[IntervalEstimate, IntervalEstimate]:
    def residual(x: NDArray[np.float64]) -> NDArray[np.float64]:
        try:
            return fit.residual(x)
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            raise EndpointEvaluationError(str(exc)) from exc

    def jacobian(
        x: NDArray[np.float64], _r: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        try:
            return fit.jacobian(x)
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            raise EndpointEvaluationError(str(exc)) from exc

    lifetime = EndpointProblem(
        residual, jacobian, decay_time, decay_time_gradient, fit.bounds, fit.j
    )
    excited_population = replace(
        lifetime,
        value=lambda x: float(population(x)[excited]),
        gradient=lambda x: population_gradient(x, excited),
    )
    return (
        _criterion_interval(lifetime, fit.x, (0.0, 10 * max_wait)),
        _criterion_interval(excited_population, fit.x, (0.0, 1.0)),
    )


def _criterion_interval(
    problem: EndpointProblem, x: NDArray[np.float64], search_ends: tuple[float, float]
) -> IntervalEstimate:
    """Use a one-sided limit only after establishing that the other side is open."""
    estimate = problem.value(x)
    undetermined = IntervalEstimate(estimate, IntervalBound.NOT_DETERMINED, None, None)
    low_end, high_end = search_ends
    lower = solve_endpoint(problem, x, delta=1.0, direction=-1, search_end=low_end)
    if isinstance(lower, EndpointFailure):
        return undetermined
    upper = solve_endpoint(problem, x, delta=1.0, direction=1, search_end=high_end)
    if isinstance(upper, EndpointFailure):
        return undetermined
    if lower.status == upper.status == "converged":
        return IntervalEstimate(
            estimate, IntervalBound.TWO_SIDED_68, lower.value, upper.value
        )
    if lower.status == upper.status == "open":
        return undetermined
    interval = undetermined
    if lower.status == "open":
        upper = solve_endpoint(
            problem, upper.x, delta=2.71, direction=1, search_end=high_end
        )
        if upper.status == "converged":
            interval = IntervalEstimate(
                estimate, IntervalBound.UPPER_95, None, upper.value
            )
    else:
        lower = solve_endpoint(
            problem, lower.x, delta=2.71, direction=-1, search_end=low_end
        )
        if lower.status == "converged":
            interval = IntervalEstimate(
                estimate, IntervalBound.LOWER_95, lower.value, None
            )
    return interval


def _complement(interval: IntervalEstimate, estimate: float) -> IntervalEstimate:
    """Reflect an excited population interval about p_g + p_e = 1."""
    bound = {
        IntervalBound.LOWER_95: IntervalBound.UPPER_95,
        IntervalBound.UPPER_95: IntervalBound.LOWER_95,
    }.get(interval.bound, interval.bound)
    low = None if interval.high is None else 1 - interval.high
    high = None if interval.low is None else 1 - interval.low
    return IntervalEstimate(estimate, bound, low, high)


@dataclass(frozen=True)
class ReadoutChainT1PlotData:
    """Everything the analysis figure draws, from the measured sums and the fit."""

    waits_us: NDArray[np.float64]
    """Shape (points,). Measured waits in µs."""
    dots: NDArray[np.float64]
    """Dimensionless measured correlations redrawn from the relaxed start, per wait."""
    errors: NDArray[np.float64] | None
    """Standard errors of those correlations, or None if covariance is unavailable."""
    line_waits_us: NDArray[np.float64]
    """241 waits in µs across the sweep range."""
    line: NDArray[np.float64]
    """Dimensionless relaxed-start model correlation at line_waits_us."""
    single_decay: tuple[str, NDArray[np.float64]] | None
    """('T1' or 'T1b', dimensionless curve) of the longer mode, or None if T1b is hidden."""


@dataclass(frozen=True)
class ReadoutChainCorrelation:
    """Measured adjacent read-pair correlation on one axis for the sweep."""

    r: NDArray[np.float64]
    """Shape (points,). NaN where there are no pairs or no projected variance."""

    axis_angle: float
    """Angle in radians, modulo π, of the IQ axis used for the projection."""


def readout_chain_correlation(
    sums: ReadoutChainSums, *, axis_angle: float | None = None
) -> ReadoutChainCorrelation:
    """Project the measured adjacent read-pair correlation using only the sums.

    Pass one or more rounds pooled at each wait. With no explicit angle, use
    the principal axis of the within-pair covariance pooled by block count.
    A zero pooled covariance gives angle zero. No population or fit model is
    used. Points without adjacent pairs or resolved projected variance give NaN.
    """
    measured = sums.block_counts > 0
    rows = sums.sums[measured]
    blocks = sums.block_counts[measured]
    pairs = sums.pair_counts[measured]
    first = _complex_sum(rows, 37) / blocks
    second = _complex_sum(rows, 41) / blocks
    within = _complex_sum(rows, 23)

    if axis_angle is None:
        pooled = (within - blocks * first * second).sum()
        axis_angle = 0.5 * float(np.angle(pooled))
    counts = np.where(PAIR_MOMENTS, pairs[:, None], blocks[:, None])
    means = np.divide(rows, counts, out=np.zeros_like(rows), where=counts > 0)
    projection = _projection_weights(axis_angle)
    r = np.full(sums.block_counts.shape, np.nan)
    r[measured] = _project_correlation(means, projection, blocks, pairs > 0)
    return ReadoutChainCorrelation(r, axis_angle)


def _complex_sum(rows: NDArray[np.float64], dimension: int) -> NDArray[np.complex128]:
    """Take consecutive real and imaginary sums starting at a one-based dimension."""
    return rows[:, dimension - 1] + 1j * rows[:, dimension]


def _projection_weights(angle: float) -> NDArray[np.float64]:
    """Linear weights for the projected pair mean, lag product and square."""
    mean = np.zeros(49)
    mean[36:38] = mean[40:42] = np.array([np.cos(angle), np.sin(angle)]) / 2
    cos2, sin2 = np.cos(2 * angle), np.sin(2 * angle)
    lag = np.zeros(49)
    lag[[4, 6, 7]] = np.array([1, cos2, sin2]) / 2
    square = np.zeros(49)
    square[[44, 20]] = [1 / 8, 1 / 2]
    square[[22, 23]] = np.array([cos2, sin2]) / 4
    square[38:40] = square[42:44] = np.array([cos2, sin2]) / 8
    return np.stack((mean, lag, square))


def _project_correlation(
    means: NDArray[np.float64],
    weights: NDArray[np.float64],
    blocks: NDArray[np.int64],
    paired: NDArray[np.bool_],
) -> NDArray[np.float64]:
    used = np.any(weights != 0, axis=0)
    mean, lag, square = (means[:, used] @ weights[:, used].T).T
    variance = square - mean**2
    # Centering subtracts raw moments; suppress ratios of roundoff for constant IQ.
    raw_power = (means[:, 44] + 4 * means[:, 20]) / 4
    roundoff = np.finfo(np.float64).eps * (blocks + 32.0) * raw_power / 2
    return np.divide(
        lag - mean**2,
        variance,
        out=np.full_like(mean, np.nan),
        where=paired & (variance > roundoff),
    )


def _two_state_plot(
    sweep: ReadoutChainT1Sweep, fit: TwoStateFit, rate: float
) -> ReadoutChainT1PlotData:
    waits = sweep.waits_us
    measured = readout_chain_correlation(sweep.sums)
    transition, mean, square = projected_pair_moments(fit.readout, measured.axis_angle)
    # Correlate a thermally prepared pair with a second pair after the wait.
    # Normalize by the first pair's variance so only the wait mode changes.
    p = fit.schedule.initial
    first = p @ mean
    center = float(first.sum())
    centered = first - center * (p @ transition)
    variance = float((p @ square).sum()) - center**2
    amplitude = float(centered @ mean.sum(axis=1)) / variance
    line_waits = np.linspace(waits[0], waits[-1], 241)
    line = amplitude * np.exp(-rate * line_waits)
    relaxed = amplitude * np.exp(-rate * waits)

    model = finite_sums(fit.readout, fit.schedule) / fit.counts
    projection = _projection_weights(measured.axis_angle)
    model_r = _project_correlation(
        model, projection, sweep.sums.block_counts, sweep.sums.pair_counts > 0
    )
    ratio = np.divide(
        relaxed, model_r, out=np.full_like(relaxed, np.nan), where=model_r != 0
    )
    errors = _correlation_errors(fit, model, projection, model_r)
    return ReadoutChainT1PlotData(
        waits,
        measured.r * ratio,
        None if errors is None else errors * np.abs(ratio),
        line_waits,
        line,
        None,
    )


def _correlation_errors(
    fit: TwoStateFit,
    means: NDArray[np.float64],
    projection: NDArray[np.float64],
    r: NDArray[np.float64],
) -> NDArray[np.float64] | None:
    """Propagate long-run sampling covariance at fixed fit and IQ projection."""
    try:
        covariance = long_run_covariances(fit.readout, fit.schedule.between_pairs)
    except (ReadoutCovarianceUnavailable, np.linalg.LinAlgError, FloatingPointError):
        return None
    if not np.isfinite(covariance).all():
        return None
    covariance = average_covariances(
        covariance, fit.counts, fit.schedule.block_counts.astype(np.float64)
    )
    mean, _, square = (means @ projection.T).T
    shift = 2 * mean[:, None] * projection[0]
    d_covariance = projection[1] - shift
    d_variance = projection[2] - shift
    variance = np.where(np.isfinite(r), square - mean**2, np.nan)
    gradient = (d_covariance - r[:, None] * d_variance) / variance[:, None]
    sampling_variance = np.einsum("pi,pij,pj->p", gradient, covariance, gradient)
    if np.any(np.isinf(sampling_variance) | (sampling_variance < 0)):
        return None
    return np.sqrt(sampling_variance)
