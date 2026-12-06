"""Projected IQ correlation across a wait in the N90 readout chain."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._readout_chain_iq import (
    pair_iq_moments,
    projected_moment_gradients,
)
from ._readout_chain_moments import long_run_covariances
from ._readout_chain_parameters import (
    model_means,
    parameter_vector,
    validate_parameters,
    validate_waits,
    wait_transfers,
)
from .readout_chain_model import ReadoutChainParams


@dataclass(frozen=True)
class ReadoutChainCorrelation:
    """Projection of paired reads across the wait.

    axis is the unit IQ direction (I, Q), or NaN if none was supplied or measured.
    covariance is the projected across-wait covariance in squared IQ units.
    values is the covariance divided by projected single-read variance.
    Both arrays have one element per delay, with NaN for undefined points.
    """

    axis: NDArray[np.float64]
    covariance: NDArray[np.float64]
    values: NDArray[np.float64]


def readout_chain_correlation(
    sums: NDArray[np.float64],
    cycle_counts: NDArray[np.int64],
    *,
    axis: NDArray[np.float64] | None = None,
) -> ReadoutChainCorrelation:
    """Normalize point-by-point N90 sums by counts and project across-wait IQ.

    sums has shape (points, 90), and cycle_counts is a (points,) integer
    array of completed cycle counts. A zero count marks an unmeasured point.
    If axis is omitted, use the principal axis of the within-pair covariances
    pooled over measured waits, weighting each by its cycle count. Pass a fixed
    unit IQ direction (I, Q) to compare another trace on the same axis. Return the axis,
    across-wait covariance, and dimensionless correlation; a point with no
    variance distinguishable from floating-point roundoff has no ratio.
    Malformed shapes, invalid axes, negative counts, or nonfinite measured
    moments raise ValueError. Unmeasured sums are ignored.
    """
    if sums.ndim != 2 or sums.shape[1] != 90 or cycle_counts.shape != sums.shape[:1]:
        raise ValueError("Expected N90 sums (points, 90) and cycle counts (points,)")
    if np.any(cycle_counts < 0):
        raise ValueError("Cycle counts must be nonnegative")

    if axis is not None:
        _validate_axis(axis)

    measured = cycle_counts > 0
    covariance = np.full(len(sums), np.nan)
    values = np.full(len(sums), np.nan)
    if not measured.any():
        return ReadoutChainCorrelation(
            np.full(2, np.nan) if axis is None else axis, covariance, values
        )
    counts = cycle_counts[measured]
    means = sums[measured] / counts[:, None]
    if not np.isfinite(means).all():
        raise ValueError("Measured N90 sums must be finite")

    moments = pair_iq_moments(means)
    if axis is None:
        pooled = np.average(moments.within, axis=0, weights=counts)
        axis = np.linalg.eigh(pooled).eigenvectors[:, -1]
    cov_along_axis = axis @ moments.across @ axis
    var_along_axis = axis @ moments.variance @ axis
    # Centering subtracts moments at the scale of raw IQ power. Do not turn
    # cancellation roundoff into a finite ratio for a constant IQ trace.
    raw_power = np.trace(moments.raw_variance, axis1=-2, axis2=-1)
    roundoff = np.finfo(np.float64).eps * (counts + 32.0)
    covariance[measured] = cov_along_axis
    values[measured] = np.divide(
        cov_along_axis,
        var_along_axis,
        out=np.full_like(cov_along_axis, np.nan),
        where=var_along_axis > roundoff * raw_power,
    )
    return ReadoutChainCorrelation(axis, covariance, values)


def readout_chain_correlation_sem(
    waits_us: NDArray[np.float64],
    cycle_counts: NDArray[np.integer],
    parameters: ReadoutChainParams,
    *,
    axis: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return model-based standard errors of r on a fixed unit IQ axis (I, Q).

    Pass finite nonnegative waits in μs, one positive integer cycle count per
    wait, and the fitted stationary model. Use the model's exact long-run N90
    covariance (including inter-cycle lags), divide it by cycle count, and
    propagate it through the across-wait covariance / read variance ratio by
    the delta method at the model means. Treat the model and axis as fixed;
    neither fit nor axis uncertainty is included. Return NaN where the ratio
    or propagated variance is undefined. Invalid inputs raise ValueError;
    unsolvable stationary systems raise LinAlgError.
    """
    validate_waits(waits_us)
    if (
        cycle_counts.shape != waits_us.shape
        or not np.issubdtype(cycle_counts.dtype, np.integer)
        or np.any(cycle_counts <= 0)
    ):
        raise ValueError("Expected one positive integer cycle count per wait")
    _validate_axis(axis)
    vector = parameter_vector(parameters)
    validate_parameters(vector)
    means = model_means(waits_us, vector).real
    moments = pair_iq_moments(means)
    variance = axis @ moments.variance @ axis
    valid = variance > 32 * np.finfo(np.float64).eps * (
        axis @ moments.raw_variance @ axis
    )
    scale = np.where(valid, variance, np.nan)
    ratios = (axis @ moments.across @ axis) / scale
    cov_gradient, var_gradient = projected_moment_gradients(means, axis)
    gradient = (cov_gradient - ratios[:, None] * var_gradient) / scale[:, None]
    waiting = wait_transfers(waits_us, vector).real
    long_run_cov = long_run_covariances(vector[:20], waiting)
    sampling_variance = (
        np.einsum("ni,nij,nj->n", gradient, long_run_cov, gradient) / cycle_counts
    )
    return np.sqrt(
        sampling_variance,
        out=np.full_like(sampling_variance, np.nan),
        where=sampling_variance >= 0,
    )


def _validate_axis(axis: NDArray[np.float64]) -> None:
    if axis.shape != (2,) or not np.isclose(np.linalg.norm(axis), 1.0):
        raise ValueError("Expected a unit IQ direction (I, Q)")
