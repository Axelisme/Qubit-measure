"""Readout-chain T1 analysis."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from logging import getLogger
from time import perf_counter, thread_time
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2

from ._profile_endpoint import CRITERION_TOL
from ._readout_chain_gmm import Real, average_covariances
from ._readout_chain_model import (
    ReadoutCovarianceUnavailable,
    finite_sums,
    long_run_covariances,
    pair_moments,
    projected_pair_moments,
)
from ._readout_chain_t1_model import NUMERICAL_FAILURES, StateFit, fit_states
from ._readout_chain_t1_profiles import FitIntervals, fit_intervals
from ._readout_chain_t1_profiles import IntervalBound as IntervalBound
from ._readout_chain_t1_profiles import IntervalEstimate as IntervalEstimate
from ._readout_chain_t1_wait import WaitDynamics, decode_wait, population_mode_order
from .failure import AnalysisFailed
from .readout_chain_stats import ReadoutChainSums

_LOG = getLogger(__name__)
T1B_DISPLAY_SHARE = 0.05
_REFIT_LIMIT = 3
_REFIT_CPU_TIME_LIMIT_S = 60.0


@dataclass(frozen=True)
class ReadoutChainT1Sweep:
    """One readout-chain T1 sweep ready for fitting."""

    waits_us: NDArray[np.float64]
    """Shape (points,). Nonnegative waits in µs, increasing and evenly spaced.
    At least three waits are positive.
    """
    sums: ReadoutChainSums
    """Accumulated sums; every point needs at least one pair and equal round counts."""


class ReadoutChainT1Status(StrEnum):
    """Outcome of the f-state detection and model selection."""

    TWO_STATE = "two_state"  # f not detected.
    THREE_STATE = "three_state"  # f detected.
    THREE_STATE_FAILED = "three_state_failed"  # f detected; reported two-state result.


@dataclass(frozen=True)
class ReadoutChainReadout:
    """Fitted readout parameters, named by the population labels."""

    centers_iq: Mapping[str, tuple[float, float]]
    """Centers (I, Q) in the caller's IQ units; keys g, e and, for three states, f."""
    noise_sigma: float
    """Noise standard deviation per IQ axis, in the caller's IQ units."""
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
    """True when the first GMM step and the last reported refinement converged.

    If interval search triggered a refit, the last successful refit replaces
    the original second step for this flag.
    """
    two_state_converged: bool | None
    """For three_state, whether the two-state fit that triggered it converged; otherwise None."""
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

    sweep supplies waits in µs and accumulated ReadoutChainSums at each wait.
    cpu_time_limit_s bounds thread CPU time for model selection; later profile
    refits have a separate budget.

    T1 constraints: the wait relaxes toward thermal populations with six
    rates under detailed balance, f can be thermally excited, and each pair's
    two-state relaxation rate is at most 10 per µs. Readout transitions during
    and after the window are free and do not follow detailed balance.

    Both GMM steps divide each moment's sum by its term count n (blocks or
    adjacent pairs). Statistic 45 estimates noise and is omitted from the
    residual. The first step scales each mean difference by sqrt(n) / sigma**d,
    where d is the statistic's polynomial degree and sigma is the square root
    of the final wait's pooled complex IQ variance. The second step whitens the
    retained mean differences by the covariance predicted at the first fit:
    per-block long-run covariance times the block count, divided by n_i*n_j
    on the two statistic axes. For zero wait in the two-state fit, replace
    the per-block covariance by the one-round sum covariance from the
    first fit's thermal population divided by round length in blocks. This
    assumes independent rounds at zero wait. See _readout_chain_gmm.whitening
    for the correlation eigenvalue floor. J is the squared norm of the final
    weighted residual; profiles keep those weights fixed.
    A nonconverged two-state fit with a zero wait gets one retry within the
    same CPU budget. A converged positive-wait fit seeds a new two-step fit
    on all waits, including new second-step weights. Only convergence of
    both full-sweep steps replaces the original fit. Detection does not
    use the positive-wait J.

    Every wait point must contain a whole number of blocks per round.
    The final wait's IQ variance must be positive and finite.
    Raises ValueError when the sweep breaks its contract, and AnalysisFailed
    when the two-state fit fails or the fits exceed cpu_time_limit_s of thread
    CPU time before a two-state result exists. Exceeding the two-state J
    threshold triggers a three-state fit; a numerical failure or timeout of
    that fit returns the two-state result with status THREE_STATE_FAILED.

    If a three-state profile pass finds a trial with J more than 0.001 below
    the fitted J, refit from that trial with the same weights and bounds.
    Use the refit for the reported parameters and recompute every interval.
    Up to three refits share a separate 60 s thread CPU budget. On a refit
    timeout or numerical failure, keep the preceding fit and its intervals.
    """
    start = perf_counter()
    deadline = thread_time() + cpu_time_limit_s

    def check_time() -> None:
        if thread_time() >= deadline:
            raise AnalysisFailed("Readout-chain T1 exceeded its thread CPU time limit")

    fit, status, two_state_converged = _select_fit(sweep, check_time)
    states: Literal[2, 3] = 3 if status == ReadoutChainT1Status.THREE_STATE else 2

    profiled = _profile_with_refits(fit, states, float(sweep.waits_us[-1]))
    fit, labels, intervals = profiled.fit, profiled.labels, profiled.intervals
    plot = _fit_plot(
        sweep, fit, profiled.rates[:-1], profiled.vectors[:, :-1], profiled.single
    )
    return ReadoutChainT1Fit(
        states=states,
        status=status,
        converged=fit.converged,
        two_state_converged=two_state_converged,
        t1_us=intervals.t1,
        t1b_us=intervals.t1b,
        t1b_share=profiled.share,
        t1_order_uncertain=intervals.order_uncertain,
        thermal_populations=intervals.populations,
        ef_not_separable=intervals.ef_not_separable,
        wait_rates_per_us=_labeled_rates(profiled.wait.q, labels),
        readout=ReadoutChainReadout(
            {
                key: (
                    float(fit.readout.centers[i].real),
                    float(fit.readout.centers[i].imag),
                )
                for key, i in labels.items()
            },
            float(np.sqrt(fit.readout.noise_power / 2)),
            _labeled_rates(fit.readout.generator, labels),
            _labeled_rates(fit.readout.flip, labels),
        ),
        j=fit.j,
        dof=_dof(fit),
        j_line=_detection_line(fit),
        elapsed_s=perf_counter() - start,
        plot=plot,
    )


@dataclass(frozen=True)
class _ProfiledFit:
    fit: StateFit
    wait: WaitDynamics
    labels: Mapping[str, np.intp]
    rates: Real
    vectors: Real
    share: float | None
    single: tuple[str, int] | None
    intervals: FitIntervals


def _profile_pass(
    fit: StateFit, states: Literal[2, 3], max_wait: float
) -> _ProfiledFit:
    wait = decode_wait(fit.x, states)
    order = np.argsort(-wait.p, kind="stable")
    labels = dict(zip("gef"[:states], order, strict=True))
    rates, vectors, similarity = wait.spectrum()
    share = None
    single = None
    primary = 0
    if states == 3:
        primary, secondary, share = population_mode_order(
            fit.readout, wait.p, vectors, similarity
        )
        if share >= T1B_DISPLAY_SHARE:
            single = ("T1", primary) if primary > secondary else ("T1b", secondary)
    intervals = fit_intervals(fit, labels, primary, max_wait)
    return _ProfiledFit(fit, wait, labels, rates, vectors, share, single, intervals)


def _profile_with_refits(
    fit: StateFit, states: Literal[2, 3], max_wait: float
) -> _ProfiledFit:
    current = _profile_pass(fit, states, max_wait)
    remaining = _REFIT_CPU_TIME_LIMIT_S
    for attempt in range(1, _REFIT_LIMIT + 1):
        trial = current.intervals.lowest_trial
        if trial is None or current.fit.j - trial.j <= CRITERION_TOL:
            break
        deadline = thread_time() + remaining

        def check_time(deadline: float = deadline) -> None:
            if thread_time() >= deadline:
                raise AnalysisFailed(
                    "exceeded the cumulative 60 s refit thread CPU limit"
                )

        try:
            refined = current.fit.refit(trial.x, check_time)
        except (AnalysisFailed, *NUMERICAL_FAILURES) as exc:
            _LOG.warning("Readout-chain T1 profile refit %d failed: %s", attempt, exc)
            break
        remaining = deadline - thread_time()
        _LOG.info(
            "Readout-chain T1 profile refit %d decreased J by %.12g",
            attempt,
            current.fit.j - refined.j,
        )
        current = _profile_pass(refined, states, max_wait)

    trial = current.intervals.lowest_trial
    if trial is not None:
        decrease = current.fit.j - trial.j
        log = _LOG.warning if decrease > CRITERION_TOL else _LOG.debug
        log("Readout-chain T1 final profile trial still decreased J by %.12g", decrease)
    return current


def _dof(fit: StateFit) -> int:
    return 48 * len(fit.counts) - fit.x.size


def _detection_line(fit: StateFit) -> float:
    return float(chi2.isf(1e-3, _dof(fit)))


def _labeled_rates(rates: Real, labels: Mapping[str, np.intp]) -> dict[str, float]:
    return {
        a + b: float(rates[i, j])
        for a, i in labels.items()
        for b, j in labels.items()
        if a != b
    }


def _select_fit(
    sweep: ReadoutChainT1Sweep, check_time: Callable[[], None]
) -> tuple[StateFit, ReadoutChainT1Status, bool | None]:
    """Select the fit and report the earlier fit's convergence only after escalation."""
    try:
        two = fit_states(sweep.waits_us, sweep.sums, 2, check_time)
    except NUMERICAL_FAILURES as exc:
        raise AnalysisFailed(f"Readout-chain T1 two-state fit failed: {exc}") from exc
    if two.j <= _detection_line(two):
        return two, ReadoutChainT1Status.TWO_STATE, None

    try:
        three = fit_states(sweep.waits_us, sweep.sums, 3, check_time)
    except (AnalysisFailed, *NUMERICAL_FAILURES) as exc:
        _LOG.warning(
            "Readout-chain T1 three-state fit failed; reporting two states: %s", exc
        )
        return two, ReadoutChainT1Status.THREE_STATE_FAILED, None
    return three, ReadoutChainT1Status.THREE_STATE, two.converged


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
    counts = np.where(pair_moments(), pairs[:, None], blocks[:, None])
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


def _fit_plot(
    sweep: ReadoutChainT1Sweep,
    fit: StateFit,
    rates: Real,
    vectors: Real,
    single: tuple[str, int] | None,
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
    root = np.sqrt(p)
    # The projection uses IQ pair moments, not the population-mode amplitudes
    # that determine which lifetime is called T1.
    amplitudes = (
        ((centered / root) @ vectors)
        * (vectors.T @ (root * mean.sum(axis=1)))
        / variance
    )
    line_waits = np.linspace(waits[0], waits[-1], 241)
    decays = np.exp(line_waits[:, None] * rates) * amplitudes
    line = decays.sum(axis=1)
    relaxed = np.exp(waits[:, None] * rates) @ amplitudes
    single_decay = None if single is None else (single[0], decays[:, single[1]])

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
        single_decay,
    )


def _correlation_errors(
    fit: StateFit,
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
