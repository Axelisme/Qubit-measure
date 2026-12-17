"""Readout-chain T1 analysis."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from ._readout_chain_model import pair_moments
from .failure import AnalysisFailed
from .readout_chain_stats import ReadoutChainSums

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
    """Standard errors of those correlations, or None if covariance is unavailable."""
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
    with the failing model and stage. The two-stage solver is not connected yet.
    """
    waits = sweep.waits_us
    if waits.ndim != 1 or not np.isfinite(waits).all():
        raise ValueError("Expected a one-dimensional sweep of finite waits in µs")
    if np.any(waits < 0):
        raise ValueError("Readout-chain T1 waits must be nonnegative")
    if np.count_nonzero(waits > 0) < 2:
        raise ValueError("Readout-chain T1 needs at least two positive waits")
    raise AnalysisFailed("Readout-chain T1 two-stage fitting is not connected yet")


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
