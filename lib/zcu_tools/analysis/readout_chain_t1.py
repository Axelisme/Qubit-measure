"""Readout-chain T1 analysis."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .failure import AnalysisFailed
from .readout_chain_stats import ReadoutChainSums


@dataclass(frozen=True)
class ReadoutChainT1Sweep:
    """One readout-chain T1 sweep ready for fitting."""

    waits_us: NDArray[np.float64]
    """Shape (points,). Increasing, evenly spaced waits in µs, at least three positive."""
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
    del sweep, cpu_time_limit_s
    raise AnalysisFailed("Readout-chain T1: the 49-statistic fit is not wired up yet.")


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
    twice_rotation = np.exp(-2j * axis_angle)

    mean = (first + second) * 0.5
    mean_power = np.abs(mean) ** 2
    mean_square = mean * mean
    raw_power = (rows[:, 44] + 4 * rows[:, 20]) / (4 * blocks)
    raw_square = (_complex_sum(rows, 39) + _complex_sum(rows, 43) + 2 * within) / (
        4 * blocks
    )
    # The factor 1/2 in both projected moments cancels in the ratio.
    variance = (
        raw_power - mean_power + ((raw_square - mean_square) * twice_rotation).real
    )

    paired = pairs > 0
    lag_rows = rows[paired]
    conjugate_lag = _complex_sum(lag_rows, 5) / pairs[paired]
    plain_lag = _complex_sum(lag_rows, 7) / pairs[paired]
    covariance = (conjugate_lag.real - mean_power[paired]) + (
        (plain_lag - mean_square[paired]) * twice_rotation
    ).real

    # Centering subtracts raw moments; suppress ratios of roundoff for constant IQ.
    roundoff = np.finfo(np.float64).eps * (blocks[paired] + 32.0) * raw_power[paired]
    r = np.full(sums.block_counts.shape, np.nan)
    r[measured & (sums.pair_counts > 0)] = np.divide(
        covariance,
        variance[paired],
        out=np.full_like(covariance, np.nan),
        where=variance[paired] > roundoff,
    )
    return ReadoutChainCorrelation(r, axis_angle)


def _complex_sum(rows: NDArray[np.float64], dimension: int) -> NDArray[np.complex128]:
    """Take consecutive real and imaginary sums starting at a one-based dimension."""
    return rows[:, dimension - 1] + 1j * rows[:, dimension]
