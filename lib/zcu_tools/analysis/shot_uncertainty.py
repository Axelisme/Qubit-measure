"""Shot-sampling uncertainty from retained IQ moments or class counts."""

import logging

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def _iq_rounding_rtol(n: NDArray[np.float64]) -> NDArray[np.float64]:
    # A shot product and up to N-1 serial additions give the sum bound
    # gamma_N = N*u/(1-N*u), with unit roundoff u = eps/2. Centering also
    # multiplies two first sums and divides by N. Cauchy-Schwarz bounds
    # the absolute sums of I, Q and IQ by the corresponding second moments,
    # even for cancellation. In this small-error regime, 8*N*u covers the
    # sum and centering errors relative to those scales.
    u = np.finfo(np.float64).eps / 2
    # Cap the error budget at the scale of losing half the significand:
    # very large stored counts must not turn PSD checks into no-ops.
    return 8 * np.clip(n * u, 4 * u, np.sqrt(u))


class IQCovarianceError(ValueError):
    """Finite IQ sums cannot support a covariance or its projection."""


def _validate_counts(counts: NDArray[np.float64] | NDArray[np.int64]) -> None:
    finite = counts[~np.isnan(counts)]
    if (
        np.any(finite < 0)
        or np.isinf(finite).any()
        or np.any(finite != np.trunc(finite))
    ):
        raise ValueError("shot counts must be finite nonnegative integers or NaN")


def _centered_iq(
    n: NDArray[np.float64],
    sums: NDArray[np.float64],
    *,
    rtol: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return centered sums from the five raw sums on the first axis."""
    i, q, ii, iq, qq = sums
    with np.errstate(over="ignore", invalid="ignore"):
        i_mean_term = i * (i / n)
        q_mean_term = q * (q / n)
        # Divide the larger factor first to avoid losing a tiny factor to underflow.
        cross_mean_term = np.where(np.abs(i) >= np.abs(q), (i / n) * q, i * (q / n))
        centered_i = ii - i_mean_term
        centered_q = qq - q_mean_term
        centered_cross = iq - cross_mean_term
    if np.isinf([centered_i, centered_q, centered_cross]).any():
        raise IQCovarianceError("centered IQ moments overflow float64")

    i_tol = rtol * np.maximum(np.abs(ii), i_mean_term)
    q_tol = rtol * np.maximum(np.abs(qq), q_mean_term)
    if np.any(centered_i < -i_tol) or np.any(centered_q < -q_tol):
        raise IQCovarianceError("IQ moments give a negative centered sum of squares")

    # The cross sum may have canceled; use a bound on the sum of |I*Q|.
    cross_tol = (rtol * np.sqrt(np.abs(ii))) * np.sqrt(np.abs(qq))
    # Allow rounding in each difference, including when a variance rounds to zero.
    # Bound |cross| by the product of square roots, not the overflowing determinant.
    i_bound = np.hypot(np.sqrt(np.maximum(centered_i, 0)), np.sqrt(i_tol))
    q_bound = np.hypot(np.sqrt(np.maximum(centered_q, 0)), np.sqrt(q_tol))
    with np.errstate(over="ignore"):
        cross_bound = i_bound * q_bound
    if np.any(np.abs(centered_cross) - cross_bound > cross_tol):
        raise IQCovarianceError("centered IQ cross sum exceeds the covariance bound")
    return centered_i, centered_cross, centered_q


def _iq_defined_counts(moments: NDArray[np.float64]) -> NDArray[np.float64]:
    """Validate six-column moments and return counts masked at undefined points."""
    if moments.shape[-1:] != (6,):
        raise ValueError("IQ moments must have shape (..., 6)")
    n = moments[..., 0]
    _validate_counts(n)
    if np.isinf(moments).any():
        raise ValueError("IQ moments must not be infinite")
    defined = (n >= 2) & ~np.isnan(moments).any(axis=-1)
    if np.any(defined & ((moments[..., 3] < 0) | (moments[..., 5] < 0))):
        raise ValueError("IQ squared sums must be nonnegative")
    return np.where(defined, n, np.nan)


def iq_mean_covariance(moments: NDArray[np.float64]) -> NDArray[np.float64]:
    """Estimate the covariance of mean I and Q from retained shot sums.

    ``moments`` has shape ``(..., 6)`` in shot-sums order (ADR-0093):
    ``[N, ΣI, ΣQ, ΣI², ΣIQ, ΣQ²]``. Return ``(..., 2, 2)`` matrices in
    I/Q order and squared IQ units, using sample covariance (ddof=1) divided
    by N. Fewer than two shots or any NaN sum gives a NaN matrix. Rounding-scale
    excesses are clipped to keep the matrix positive semidefinite. The raw
    sums use the same bounded, retained-count rounding tolerance as
    ``iq_shot_sem``; the matrix repair and direct projection can differ near
    the boundary. Invalid moment shape, counts, infinite moments or negative
    squared sums at defined points raise ValueError. Invalid centered covariance
    or overflow raises IQCovarianceError (a ValueError).
    """
    n = _iq_defined_counts(moments)
    sums = np.moveaxis(moments[..., 1:], -1, 0)
    i_sq, cross, q_sq = _centered_iq(n, sums, rtol=_iq_rounding_rtol(n))
    i_var = np.maximum(i_sq, 0) / n / (n - 1)
    q_var = np.maximum(q_sq, 0) / n / (n - 1)
    bound = np.sqrt(i_var) * np.sqrt(q_var)
    cov = np.clip(cross / n / (n - 1), -bound, bound)
    return np.stack((i_var, cov, cov, q_var), axis=-1).reshape(
        (*moments.shape[:-1], 2, 2)
    )


def _observable_sem(
    gradient: NDArray[np.complex128], covariance: NDArray[np.float64]
) -> NDArray[np.float64]:
    if covariance.shape != (*gradient.shape, 2, 2):
        raise ValueError("mean_covariance must match IQ shape with trailing (2, 2)")
    vector = np.stack((gradient.real, gradient.imag), axis=-1)
    with np.errstate(invalid="ignore", over="ignore"):
        variance = np.einsum("...i,...ij,...j->...", vector, covariance, vector)
        sem = np.sqrt(variance)
    if np.any(~np.isfinite(sem) & np.isfinite(covariance).all(axis=(-2, -1))):
        logger.warning(
            "IQ shot SEM unavailable: undefined gradient or invalid variance"
        )
    return np.where(np.isfinite(sem), sem, np.nan)


def iq_magnitude_sem(
    signals: NDArray[np.complex128], mean_covariance: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Propagate each raw IQ mean's covariance to its magnitude.

    Supply one 2x2 matrix in I,Q order per complex sample, or raise ValueError.
    Return NaN at zero magnitude or where the SEM is not estimable.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        gradient = signals / np.abs(signals)
    return _observable_sem(gradient, mean_covariance)


def iq_phase_sem(
    centered: NDArray[np.complex128],
    gain: NDArray[np.complex128],
    mean_covariance: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Propagate raw IQ covariance to the phase of gain * IQ + offset in radians.

    Pass the centered complex values after the fixed affine correction, its
    complex multiplier at each point, and one raw 2x2 I,Q covariance per point.
    Mismatched shapes raise ValueError. Undefined phase or SEM gives NaN.
    """
    if gain.shape != centered.shape:
        raise ValueError("phase gain and centered IQ must have the same shape")
    # d arg(z) = Im(dz / z); dQ contributes an additional factor of i.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = gain / centered
        gradient = ratio.imag + 1j * ratio.real
    return _observable_sem(gradient, mean_covariance)


def _project_iq_sem(
    moments: NDArray[np.float64],
    n: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    *,
    rtol: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Project validated sums; return NaN on overflow, reject negative variance."""
    _, i, q, ii, iq, qq = np.moveaxis(moments, -1, 0)
    with np.errstate(over="ignore", invalid="ignore"):
        total = a * i + b * q
        i_term = a * (a * ii)
        iq_term = 2 * (a * (b * iq))
        q_term = b * (b * qq)
        mean_term = total * (total / n)
        centered = i_term + iq_term + q_term - mean_term
    centered = np.where(np.isfinite(centered), centered, np.nan)
    # Cancellation can expose rounding of any of the four subtracted terms.
    scale = np.maximum.reduce(
        [np.abs(i_term), np.abs(iq_term), np.abs(q_term), mean_term]
    )
    if np.any(centered < -rtol * scale):
        raise IQCovarianceError("IQ moments give a negative centered sum of squares")
    return np.asarray(np.sqrt(np.maximum(centered, 0)) / np.sqrt(n) / np.sqrt(n - 1))


def iq_shot_sem(
    moments: NDArray[np.float64],
    *,
    direction: tuple[float | NDArray[np.float64], float | NDArray[np.float64]],
) -> NDArray[np.float64]:
    """Estimate the standard error of the mean of ``a*I + b*Q`` per point.

    ``moments`` has shape ``(..., 6)`` in shot-sums order (ADR-0093):
    ``[N, ΣI, ΣQ, ΣI², ΣIQ, ΣQ²]``. The sums include only the ``N`` retained
    shots at each point. ``direction=(a, b)`` gives finite I/Q weights. Each
    weight is a scalar or an array broadcastable to the point shape ``(...)``.
    Holding those weights fixed, the result has shape ``(...)`` and the units
    of the projected observable. It is the sample standard deviation (ddof=1)
    divided by sqrt(N).
    Fewer than two retained shots or NaN moments leave the error undefined
    (NaN). A rounding-scale negative centered sum of squares is clipped to zero.
    Invalid shape, nonfinite weights, invalid counts, infinite moments or
    negative squared sums at defined points raise ValueError. At defined points,
    the centered moments must describe a valid covariance up to rounding, even
    outside the projection direction. The raw sums use the same retained-count
    tolerance as ``iq_mean_covariance``; the projection has its own rounding
    check. Inconsistent centered moments or overflow that prevents estimation
    raise IQCovarianceError (a ValueError).
    """
    n = _iq_defined_counts(moments)
    a, b = (np.asarray(weight, dtype=np.float64) for weight in direction)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("IQ projection weights must be finite")
    try:
        a = np.broadcast_to(a, moments.shape[:-1])
        b = np.broadcast_to(b, moments.shape[:-1])
    except ValueError as error:
        raise ValueError(
            "IQ projection weights must broadcast to the point shape"
        ) from error

    rtol = _iq_rounding_rtol(n)
    # Validate all covariance terms, even those outside this projection.
    _centered_iq(n, np.moveaxis(moments[..., 1:], -1, 0), rtol=rtol)
    sem = _project_iq_sem(moments, n, a, b, rtol=rtol)
    overflow = (n >= 2) & ~np.isfinite(sem)
    if np.any(overflow):
        # Scale only overflowing projections by a power of two. With weights
        # at most 1/4, even near-limit sums have headroom for the cross term.
        a, b = a[overflow], b[overflow]
        _, exponent = np.frexp(np.maximum(np.maximum(np.abs(a), np.abs(b)), 1.0))
        shift = exponent + 1
        scaled = _project_iq_sem(
            moments[overflow],
            n[overflow],
            np.ldexp(a, -shift),
            np.ldexp(b, -shift),
            rtol=rtol[overflow],
        )
        with np.errstate(over="ignore"):
            sem[overflow] = np.ldexp(scaled, shift)
        if not np.isfinite(sem[overflow]).all():
            raise IQCovarianceError("IQ projection overflows finite moments")
    return sem


def propagated_iq_shot_sem(
    moments: NDArray[np.float64], *, gradients: NDArray[np.complex128]
) -> NDArray[np.float64]:
    """Combine first-order shot SEM for independent IQ means at each point.

    ``moments`` has shape ``(..., groups, 6)`` with at least one group and
    the shot-sums order and validation of ``iq_shot_sem``. ``gradients`` has
    shape ``(..., groups)``; each complex entry holds the real observable's
    partial derivatives with respect to that group's mean I and Q. Evaluate
    these derivatives at the observed means. Preserve I/Q covariance within
    each group and add independent group variances. Return ``(...)`` in the
    observable's units. Missing group statistics leave the point's SEM NaN.
    Nonfinite gradients or propagated SEM leave NaN and log a warning.
    Invalid input raises ValueError; covariance estimation failures raise
    IQCovarianceError, as in iq_shot_sem.
    """
    if (
        moments.ndim < 2
        or moments.shape[-2] == 0
        or moments.shape[:-1] != gradients.shape
    ):
        raise ValueError("IQ gradients must match the point and group shape of moments")
    finite = np.isfinite(gradients)
    i = np.where(finite, gradients.real, 0.0)
    q = np.where(finite, gradients.imag, 0.0)
    # Normalize before projecting so a finite but large derivative is not squared.
    scale = np.maximum(np.abs(i), np.abs(q))
    divisor = np.where(scale == 0, 1.0, scale)
    unit_sem = iq_shot_sem(moments, direction=(i / divisor, q / divisor))
    with np.errstate(over="ignore"):
        sem = np.hypot.reduce(unit_sem * scale, axis=-1)
    unavailable = ~finite.all(axis=-1) | np.isinf(sem)
    if np.any(unavailable):
        logger.warning(
            "Nonfinite IQ gradients or propagated shot SEM at %d point(s)",
            np.count_nonzero(unavailable),
        )
    return np.where(unavailable, np.nan, sem)


def class_probability_covariance(
    counts: NDArray[np.float64] | NDArray[np.int64],
) -> NDArray[np.float64]:
    """Estimate multinomial probability covariance from retained class counts.

    ``counts`` has shape ``(..., K)`` with K >= 2 mutually exclusive classes
    on the last axis. Each entry is a nonnegative count from retained shots only;
    a NaN marks a missing count. The result has shape ``(..., K, K)`` in squared
    probability units. It uses ``(diag(p) - p*p.T) / (N-1)`` per point, with
    ``N`` the sum of class counts and ``p = counts / N``. This is the one-hot
    sample covariance (ddof=1) divided by N. The square roots of the diagonal
    give each class's binomial SEM, including when there are more than two classes.
    Fewer than two retained shots or a missing count gives a NaN matrix for that
    point. For N >= 2, a fraction of zero or one gives zero sample variance, not
    a confidence bound. Invalid shape, negative, fractional or infinite counts,
    or a total that overflows float64, raise ValueError.
    """
    if counts.ndim == 0 or counts.shape[-1] < 2:
        raise ValueError("class counts must have shape (..., K) with K >= 2")
    _validate_counts(counts)

    with np.errstate(over="ignore"):
        n = np.sum(counts, axis=-1, dtype=np.float64)
    if np.isinf(n).any():
        raise ValueError("total shot count overflows float64")
    n = np.where(n >= 2, n, np.nan)
    p = counts / n[..., None]
    column = p[..., :, None]
    return (
        column * (np.eye(counts.shape[-1]) - p[..., None, :]) / (n - 1)[..., None, None]
    )


def corrected_population_sem(
    counts: NDArray[np.float64] | NDArray[np.int64],
    confusion_matrix: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    """Return per-class shot SEMs, treating the readout calibration as fixed.

    ``counts`` follows ``class_probability_covariance``. ``confusion_matrix``
    is (K, K), with true-state rows and classified-state columns. Propagate
    the covariance through its transposed inverse; None leaves it unchanged.
    The result has the same shape as ``counts``. Singular or nonfinite
    calibration and other undefined SEMs produce NaN and a warning. A
    wrongly shaped matrix or invalid counts raise ValueError.
    """
    covariance = class_probability_covariance(counts)
    if confusion_matrix is None:
        sem = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1))
    else:
        classes = counts.shape[-1]
        if confusion_matrix.shape != (classes, classes):
            raise ValueError("confusion matrix must match both class axes")
        if not np.isfinite(confusion_matrix).all():
            logger.warning("Omitting corrected shot SEMs: nonfinite confusion matrix")
            return np.full(counts.shape, np.nan)
        try:
            jacobian = np.linalg.solve(confusion_matrix.T, np.eye(classes))
        except np.linalg.LinAlgError:
            logger.warning("Omitting corrected shot SEMs: singular confusion matrix")
            return np.full(counts.shape, np.nan)
        # Each class pair contributes a rank-one covariance with weight -Σ[i, j]
        # along the difference of their one-hot vectors. Take the norm of the
        # projected square-root factors so a representable SEM need not be squared.
        i, j = np.triu_indices(classes, k=1)
        scale = np.sqrt(-covariance[..., None, i, j])
        left, right = jacobian[:, i], jacobian[:, j]
        with np.errstate(over="ignore", invalid="ignore"):
            difference = left - right
            projected = np.where(
                np.isfinite(difference),
                scale * difference,
                scale * left - scale * right,
            )
            sem = np.hypot.reduce(projected, axis=-1)
    finite = np.isfinite(sem)
    missing = finite.size - np.count_nonzero(finite)
    if missing:
        logger.warning("Omitting %d shot SEMs: nonfinite sampling variance", missing)
    return np.where(finite, sem, np.nan)


def count_ratio_covariance(
    counts: NDArray[np.float64],
    numerators: NDArray[np.float64],
    denominators: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the shot covariance of K ratios of weighted class counts.

    ``counts`` has shape ``(..., S, C)``: S groups of shots taken independently,
    each split into C mutually exclusive classes. ``numerators`` and
    ``denominators`` are fixed real weights of shape ``(K, S, C)``. Ratio k is
    ``sum(numerators[k] * counts) / sum(denominators[k] * counts)`` over both
    axes, for example one class divided by the shots of every group it merges.
    The result has shape ``(..., K, K)`` and includes the correlation between
    ratios that share shots.

    Each group is one multinomial sample of its own fixed shot total, with the
    ddof=1 covariance of ``class_probability_covariance``; the ratios are
    linearized at the measured counts. Counts need not be integers. A point is
    NaN when any group has fewer than two shots or a missing count, or when a
    denominator sum is not positive. Weights that do not match the group and
    class axes raise ValueError.
    """
    if (
        numerators.shape[1:] != counts.shape[-2:]
        or denominators.shape != numerators.shape
    ):
        raise ValueError("ratio weights must have shape (K, groups, classes)")
    shots = counts.sum(axis=-1)
    shots = np.where(shots >= 2, shots, np.nan)
    totals = np.einsum("...sc,ksc->...k", counts, denominators)
    totals = np.where(totals > 0, totals, np.nan)
    ratios = np.einsum("...sc,ksc->...k", counts, numerators) / totals
    gradients = (numerators - ratios[..., None, None] * denominators) / totals[
        ..., None, None
    ]
    # Center each gradient on its group mean: a fixed group total cannot vary.
    fractions = counts / shots[..., None]
    means = np.einsum("...ksc,...sc->...ks", gradients, fractions)
    spread = np.sqrt(fractions * (shots**2 / (shots - 1))[..., None])
    deviations = (gradients - means[..., None]) * spread[..., None, :, :]
    return np.einsum("...ksc,...lsc->...kl", deviations, deviations)
