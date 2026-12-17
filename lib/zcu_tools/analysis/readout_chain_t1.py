"""Readout-chain T1 analysis."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits

from ._readout_chain_gmm import Real, average_covariances
from ._readout_chain_model import (
    ReadoutParameters,
    ReadoutSchedule,
    finite_sums,
    gth_stationary,
    pair_moments,
    projected_pair_moments,
)
from ._readout_chain_stage_one import (
    TransitionFit,
    detection_line,
    fit_transitions,
    off_diagonal,
    segment_covariances,
)
from ._readout_chain_stage_two import (
    LinearizedTransitions,
    TransitionCurve,
    align_readout,
    fit_curve,
)
from ._readout_chain_t1_wait import (
    LOG_ODDS_FLOOR,
    PROBABILITY_FLOOR,
    RATE_CAP,
    WaitDynamics,
    decode_wait,
    population_mode_order,
)
from .failure import AnalysisFailed
from .readout_chain_stats import ReadoutChainSums, complex_statistic

T1B_DISPLAY_SHARE = 0.05


@dataclass(frozen=True)
class ReadoutChainT1Sweep:
    """One readout-chain T1 sweep ready for fitting."""

    waits_us: NDArray[np.float64]
    """Shape (points,). Finite, nonnegative waits in µs; at least two are positive.
    Acquisition order is retained. Uneven spacing and repeated waits are allowed.
    """
    sums: ReadoutChainSums
    """Accumulated sums; every point needs at least one pair and equal round counts."""


class ReadoutChainT1Status(StrEnum):
    """Number of states in the reported model."""

    TWO_STATE = "two_state"  # f not detected.
    THREE_STATE = "three_state"  # f detected.


@dataclass(frozen=True)
class FittedValue:
    """A fitted quantity and its uncertainty, in the same unit."""

    estimate: float
    """Finite point estimate in the enclosing field's units."""
    stderr: float
    """One nonnegative, finite standard error in the estimate's units.
    It can be very large when the data do not determine the value.
    """


@dataclass(frozen=True)
class FDetection:
    """The two-state residual that decides whether f is added."""

    j: float
    """Nonnegative, dimensionless weighted residual of the two-state stage one."""
    line: float
    """Dimensionless detection line; a three-state fit is reported when j exceeds it."""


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
class ReadoutChainT1PlotData:
    """Everything the analysis figure draws, from the measured sums and the fit."""

    waits_us: NDArray[np.float64]
    """Shape (points,). Measured waits in µs."""
    dots: NDArray[np.float64]
    """Dimensionless measured correlations redrawn from the relaxed start, per wait."""
    errors: NDArray[np.float64] | None
    """Standard errors propagated from finite-segment covariance, or None if unavailable."""
    line_waits_us: NDArray[np.float64]
    """241 waits in µs across the sweep range."""
    line: NDArray[np.float64]
    """Dimensionless relaxed-start model correlation at line_waits_us."""
    single_decay: tuple[str, NDArray[np.float64]] | None
    """('T1' or 'T1b', dimensionless curve) of the longer mode, or None if T1b is hidden."""
    transition_probabilities: NDArray[np.float64]
    """Per-wait estimates (points, states, states), indexed by start then end.
    States are g, e and, for three states, f. Values are fractions, not clipped to [0, 1].
    """
    transition_stderr: NDArray[np.float64]
    """Nonnegative per-wait standard errors in fractions, with the same axes as the estimates."""
    transition_curve: NDArray[np.float64]
    """Fitted transition probabilities in [0, 1], with shape (241, states, states).
    The first axis is line_waits_us; the state axes match the estimates.
    """


@dataclass(frozen=True)
class ReadoutChainT1Fit:
    """Fitted readout-chain T1 parameters, standard errors, diagnostics and plot data."""

    status: ReadoutChainT1Status
    """Whether a two-state or three-state model is reported."""
    converged: bool
    """Whether all four solves of the reported model converged."""
    t1_us: FittedValue
    """Positive decay time in µs of the largest-amplitude population-correlation mode."""
    t1b_us: FittedValue | None
    """Positive decay time in µs of the other mode; None for two states."""
    t1b_share: float | None
    """T1b's fraction of total absolute mode amplitude, from 0 to 0.5; None for two states."""
    thermal_populations: Mapping[str, FittedValue]
    """Equilibrium fractions during waits; keys g, e and, for three states, f."""
    wait_rates_per_us: Mapping[str, float]
    """Nonnegative thermal transition rates in µs⁻¹ by ordered pair, such as ge."""
    readout: ReadoutChainReadout
    """Readout centers, per-axis noise and transition parameters for the reported states."""
    j_per_dof: float
    """Nonnegative, dimensionless residual of the relaxation curve per degree of freedom."""
    f_visibility: float | None
    """Distance of the f center from the g–e segment in per-axis noise standard deviations.
    Nonnegative for three states; None for two states.
    """
    f_detection: FDetection
    """Two-state stage-one residual and detection line, even when reporting three states."""
    elapsed_s: float
    """Nonnegative wall-clock time for analysis, in seconds."""
    plot: ReadoutChainT1PlotData
    """Correlation and population data for the analysis figure, not part of the MCP reply."""


def fit_readout_chain_t1(sweep: ReadoutChainT1Sweep) -> ReadoutChainT1Fit:
    """Fit T1 and thermal populations from waits in µs and their accumulated sums.

    Invalid input raises ValueError. Numerical failure raises AnalysisFailed
    with the failing model and stage. Nonconvergence alone returns estimates
    and standard errors with converged=False.
    """
    waits = sweep.waits_us
    if waits.ndim != 1 or not np.isfinite(waits).all():
        raise ValueError("Expected a one-dimensional sweep of finite waits in µs")
    if np.any(waits < 0):
        raise ValueError("Readout-chain T1 waits must be nonnegative")
    if np.count_nonzero(waits > 0) < 2:
        raise ValueError("Readout-chain T1 needs at least two positive waits")
    if sweep.sums.sums.ndim != 2 or len(sweep.sums.sums) != len(waits):
        raise ValueError("Expected one row of 49 readout-chain sums per wait")
    # These small matrix solves spend more time dispatching BLAS threads than doing work.
    started = perf_counter()
    with threadpool_limits(limits=1, user_api="blas"):
        return _fit_sweep(sweep, started)


def _fit_sweep(sweep: ReadoutChainT1Sweep, started: float) -> ReadoutChainT1Fit:
    longest = int(np.argmax(sweep.waits_us))
    states = 2
    free = _fit_stage_one(sweep, states, longest)
    detection = FDetection(free.j, detection_line(len(sweep.waits_us)))
    if detection.j > detection.line:
        states = 3
        free = _fit_stage_one(sweep, states, longest)
    try:
        return _fit_relaxation(sweep, free, longest, states, detection, started)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        model = "Two-state" if states == 2 else "Three-state"
        raise AnalysisFailed(f"{model} readout-chain T1 stage two: {exc}") from exc


def _fit_stage_one(
    sweep: ReadoutChainT1Sweep, states: int, longest: int
) -> TransitionFit:
    try:
        return fit_transitions(sweep.sums, states, longest)
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        model = "Two-state" if states == 2 else "Three-state"
        raise AnalysisFailed(f"{model} readout-chain T1 stage one: {exc}") from exc


@dataclass(frozen=True)
class _RelaxationCurve:
    """Detailed-balance curve expressed in the free transitions' IQ labels."""

    waits: Real
    states: int
    iq_index_for_fit: NDArray[np.intp]

    def dynamics(self, x: Real) -> WaitDynamics:
        return decode_wait(x, self.states)

    def physical_curve(self, population: Real, longest_wait: float) -> TransitionCurve:
        p = np.maximum(population[self.iq_index_for_fit], PROBABILITY_FLOOR)
        i, j = off_diagonal(self.states)
        fit_index_for_iq = np.argsort(self.iq_index_for_fit)
        a, b = fit_index_for_iq[i], fit_index_for_iq[j]
        rates = len(i) // 2
        start = np.r_[
            np.log(p[1:] / p[0]), np.full(rates, (1 / RATE_CAP) / longest_wait)
        ]
        bounds = (
            np.r_[
                np.full(self.states - 1, LOG_ODDS_FLOOR),
                np.full(rates, PROBABILITY_FLOOR),
            ],
            np.r_[np.full(self.states - 1, -LOG_ODDS_FLOOR), np.ones(rates)],
        )

        def jacobian(x: Real) -> Real:
            grad = self.dynamics(x).transition_jacobian(self.waits)
            return grad[:, :, a, b].reshape(len(x), -1).T

        return TransitionCurve(
            start,
            bounds,
            lambda x: self.dynamics(x).transitions(self.waits)[:, a, b].ravel(),
            jacobian,
        )


def _fit_relaxation(
    sweep: ReadoutChainT1Sweep,
    free: TransitionFit,
    longest: int,
    states: int,
    detection: FDetection,
    started: float,
) -> ReadoutChainT1Fit:
    waits = sweep.waits_us
    population = gth_stationary(
        free.schedule.between_pairs[longest], np.full(states, 1 / states)
    )
    curve = _RelaxationCurve(waits, states, np.argsort(-population, kind="stable"))
    physical = curve.physical_curve(population, float(waits[longest]))
    result = fit_curve(free, physical)
    dynamics = curve.dynamics(result.x)
    aligned = align_readout(free, physical.entries(result.x))
    # Internal population order is just the starting guess; label by the fitted values.
    fit_index_for_gef = np.argsort(-dynamics.p, kind="stable")
    names = "gef"[:states]
    iq_index_for_gef = curve.iq_index_for_fit[fit_index_for_gef]
    fit_index_for_iq = np.argsort(curve.iq_index_for_fit)
    transitions = dynamics.transitions(waits)
    schedule = ReadoutSchedule(
        transitions[:, fit_index_for_iq][:, :, fit_index_for_iq],
        dynamics.p[fit_index_for_iq],
        sweep.sums.block_counts,
        sweep.sums.pair_counts,
    )
    readout = free.readout_at(aligned.x, schedule)
    physical_readout = _permute_readout(readout, curve.iq_index_for_fit)
    rates, vectors, similarity = dynamics.spectrum()
    modes, shares = population_mode_order(
        physical_readout, dynamics.p, vectors, similarity
    )
    lifetime = _lifetimes(dynamics, rates, vectors, similarity, result.covariance)
    second = int(modes[1]) if states > 2 else None
    share = float(shares[1]) if second is not None else None
    single = None
    if second is not None and share is not None and share >= T1B_DISPLAY_SHARE:
        single = (
            ("T1", int(modes[0]))
            if lifetime[modes[0]].estimate > lifetime[second].estimate
            else ("T1b", second)
        )
    plot = _fit_plot(
        sweep,
        readout,
        schedule,
        free.counts,
        _PlotCurve(
            dynamics,
            fit_index_for_gef,
            iq_index_for_gef,
            rates,
            vectors[fit_index_for_iq],
            single,
        ),
        aligned,
    )
    ranked_readout = _permute_readout(readout, iq_index_for_gef)
    return ReadoutChainT1Fit(
        status=ReadoutChainT1Status.TWO_STATE
        if states == 2
        else ReadoutChainT1Status.THREE_STATE,
        converged=free.converged and result.converged,
        t1_us=lifetime[modes[0]],
        t1b_us=None if second is None else lifetime[second],
        t1b_share=share,
        thermal_populations={
            label: _fitted_value(
                float(dynamics.p[i]), dynamics.dp[:, i], result.covariance
            )
            for label, i in zip(names, fit_index_for_gef, strict=True)
        },
        wait_rates_per_us=_labeled_rates(
            dynamics.q[np.ix_(fit_index_for_gef, fit_index_for_gef)], names
        ),
        readout=_report_readout(ranked_readout, names),
        j_per_dof=result.j / result.dof,
        f_visibility=_visibility(ranked_readout) if states > 2 else None,
        f_detection=detection,
        elapsed_s=perf_counter() - started,
        plot=plot,
    )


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
    first = complex_statistic(rows, 36) / blocks
    second = complex_statistic(rows, 40) / blocks
    within = complex_statistic(rows, 22)

    if axis_angle is None:
        pooled = (within - blocks * first * second).sum()
        axis_angle = 0.5 * float(np.angle(pooled))
    counts = np.where(pair_moments(), pairs[:, None], blocks[:, None])
    means = np.divide(rows, counts, out=np.zeros_like(rows), where=counts > 0)
    projection = _projection_weights(axis_angle)
    r = np.full(sums.block_counts.shape, np.nan)
    r[measured] = _project_correlation(means, projection, blocks, pairs > 0)
    return ReadoutChainCorrelation(r, axis_angle)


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


def _fitted_value(value: float, gradient: Real, covariance: Real) -> FittedValue:
    stderr = float(np.sqrt(max(gradient @ covariance @ gradient, 0)))
    if not np.isfinite(value) or not np.isfinite(stderr):
        raise ArithmeticError("Nonfinite estimate or standard error")
    return FittedValue(value, stderr)


def _lifetimes(
    wait: WaitDynamics, rates: Real, vectors: Real, similarity: Real, covariance: Real
) -> list[FittedValue]:
    # The eigenvalue derivative is vᵀ S (dQ) S⁻¹ v. Derivatives of S as it
    # changes with the thermal population cancel in that diagonal element.
    gradients = np.diagonal(
        vectors.T @ (wait.dq * similarity) @ vectors, axis1=1, axis2=2
    ).T
    return [
        _fitted_value(float(-1 / rate), gradient / rate**2, covariance)
        for rate, gradient in zip(rates[:-1], gradients[:-1], strict=True)
    ]


def _labeled_rates(matrix: Real, names: str) -> dict[str, float]:
    i, j = off_diagonal(len(names))
    return {names[a] + names[b]: float(matrix[a, b]) for a, b in zip(i, j, strict=True)}


def _permute_readout(
    readout: ReadoutParameters, order: NDArray[np.intp]
) -> ReadoutParameters:
    pair = np.ix_(order, order)
    return ReadoutParameters(
        readout.centers[order],
        readout.generator[pair],
        readout.flip[pair],
        readout.noise_power,
    )


def _report_readout(readout: ReadoutParameters, names: str) -> ReadoutChainReadout:
    return ReadoutChainReadout(
        {
            name: (float(z.real), float(z.imag))
            for name, z in zip(names, readout.centers, strict=True)
        },
        float(np.sqrt(readout.noise_power / 2)),
        _labeled_rates(readout.generator, names),
        _labeled_rates(readout.flip, names),
    )


def _visibility(readout: ReadoutParameters) -> float:
    g, e, f = readout.centers
    segment = e - g
    fraction = np.clip(((f - g) * segment.conjugate()).real / abs(segment) ** 2, 0, 1)
    return float(abs(f - g - fraction * segment) / np.sqrt(readout.noise_power / 2))


@dataclass(frozen=True)
class _PlotCurve:
    """Wait curve, thermal rank, and IQ-label modes used to render correlations."""

    dynamics: WaitDynamics
    fit_index_for_gef: NDArray[np.intp]
    iq_index_for_gef: NDArray[np.intp]
    rates: Real
    iq_vectors: Real
    single: tuple[str, int] | None

    def correlation_amplitudes(
        self, readout: ReadoutParameters, p: Real, angle: float
    ) -> Real:
        transition, mean, square = projected_pair_moments(readout, angle)
        # Normalize the thermally prepared first pair by its variance; only
        # the wait changes between that pair and the second pair.
        first = p @ mean
        center = float(first.sum())
        centered = first - center * (p @ transition)
        variance = float((p @ square).sum()) - center**2
        root = np.sqrt(p)
        vectors = self.iq_vectors[:, :-1]
        # IQ projection amplitudes differ from the population-correlation
        # amplitudes that name the reported lifetimes.
        return (
            ((centered / root) @ vectors)
            * (vectors.T @ (root * mean.sum(axis=1)))
            / variance
        )


def _fit_plot(
    sweep: ReadoutChainT1Sweep,
    readout: ReadoutParameters,
    schedule: ReadoutSchedule,
    counts: Real,
    curve: _PlotCurve,
    aligned: LinearizedTransitions,
) -> ReadoutChainT1PlotData:
    waits = sweep.waits_us
    measured = readout_chain_correlation(sweep.sums)
    amplitudes = curve.correlation_amplitudes(
        readout, schedule.initial, measured.axis_angle
    )
    rates = curve.rates[:-1]
    line_waits = np.linspace(waits.min(), waits.max(), 241)
    decays = np.exp(line_waits[:, None] * rates) * amplitudes
    relaxed = np.exp(waits[:, None] * rates) @ amplitudes
    single = (
        None if curve.single is None else (curve.single[0], decays[:, curve.single[1]])
    )
    model = finite_sums(readout, schedule) / counts
    projection = _projection_weights(measured.axis_angle)
    model_r = _project_correlation(
        model, projection, sweep.sums.block_counts, sweep.sums.pair_counts > 0
    )
    ratio = np.divide(
        relaxed, model_r, out=np.full_like(relaxed, np.nan), where=model_r != 0
    )
    try:
        covariance = average_covariances(
            segment_covariances(readout, schedule),
            counts,
            schedule.block_counts.astype(np.float64),
        )
        errors = _correlation_errors(model, projection, model_r, covariance) * np.abs(
            ratio
        )
    except (ArithmeticError, ValueError, np.linalg.LinAlgError):
        errors = None
    fit_to_gef, iq_to_gef = curve.fit_index_for_gef, curve.iq_index_for_gef
    transition_curve = curve.dynamics.transitions(line_waits)[:, fit_to_gef][
        :, :, fit_to_gef
    ]
    return ReadoutChainT1PlotData(
        waits,
        measured.r * ratio,
        errors,
        line_waits,
        decays.sum(axis=1),
        single,
        aligned.probabilities[:, iq_to_gef][:, :, iq_to_gef],
        aligned.stderr[:, iq_to_gef][:, :, iq_to_gef],
        transition_curve,
    )


def _correlation_errors(
    means: Real, projection: Real, r: Real, covariance: Real
) -> Real:
    mean, _, square = (means @ projection.T).T
    shift = 2 * mean[:, None] * projection[0]
    d_covariance = projection[1] - shift
    d_variance = projection[2] - shift
    variance = np.where(np.isfinite(r), square - mean**2, np.nan)
    gradient = (d_covariance - r[:, None] * d_variance) / variance[:, None]
    sampling_variance = np.einsum("pi,pij,pj->p", gradient, covariance, gradient)
    return np.sqrt(np.maximum(sampling_variance, 0))
