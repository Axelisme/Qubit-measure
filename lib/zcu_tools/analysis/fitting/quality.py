"""Model-independent fit diagnostics from the optimizer's actual observations."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class QualityIssue:
    """One unestimable metric or degenerate-fit diagnostic from the quality owner.

    Attributes:
        path: Relative diagnostic location: "r2", "normalized_residual_rms",
            "relative_parameter_errors.<name>", "standard_errors.<name>",
            "prediction", "covariance" (no named parameters), or a bounded decay
            parameter name.
            After the last fixed prefix, <name> is the complete mapping key;
            dots in a parameter name do not denote further nested fields.
        reason: "zero_variance" (constant observations for r2),
            "zero_range" (constant observations for normalized residual RMS),
            "zero_parameter" (zero relative-error denominator),
            "covariance_unavailable" (no parameter covariance),
            "negative_variance" (negative covariance diagonal), or "non_finite"
            (non-finite inputs, intermediate arithmetic, or result).
            Degeneracy adds "zero_standard_error" (zero covariance diagonal),
            "near_constant_prediction" (predicted span below 1e-8 of observed
            span), or a decay-bound reason naming the parameter, fitted value,
            lower/upper endpoint and "窗口內無法解析衰減時間".

    These diagnostics do not implement calibration acceptance or writeback.
    """

    path: str
    reason: str


@dataclass(frozen=True)
class FitQuality:
    """Model-independent diagnostics; no fit/calibration acceptance policy.

    Attributes:
        r2: 1 - sum((y - y_fit)**2) / sum((y - mean(y))**2), without clamping;
            negative values are retained. None for zero observation variance
            (zero_variance) or non-finite data/arithmetic (non_finite).
        normalized_residual_rms: sqrt(mean((y - y_fit)**2)) / (max(y) - min(y)).
            y is the actual optimizer observations after any skip/mask, not
            the full raw trace. None for zero observation range (zero_range)
            or non-finite data/arithmetic (non_finite).
        relative_parameter_errors: Each original parameter name maps to
            sqrt(covariance[i, i]) / abs(parameter), or None. Missing covariance
            keeps every name with None/covariance_unavailable. Otherwise the
            first applicable reason is non_finite parameter, non_finite
            diagonal, negative_variance, zero_parameter, then non_finite ratio.
            Off-diagonal entries do not affect these marginal errors.
        invalid: Reasons for unestimable fields and degenerate fits. Every None
            for a free parameter or residual metric has a matching metric issue.
            Fixed-parameter relative errors retain their numeric values or None
            but produce no uncertainty issue. Zero/non-finite free-parameter
            stderr and missing covariance produce issues; non-finite off-diagonal entries
            alone do not invalidate marginal errors. Near-constant predictions
            and bounded decay times can have issues despite finite metrics.
            Relative-error paths retain the entire parameter name, including dots.

    compute_fit_quality returns finite numbers or None. This dataclass stores
    those results without validating manually constructed instances.
    """

    r2: float | None
    normalized_residual_rms: float | None
    relative_parameter_errors: Mapping[str, float | None]
    invalid: tuple[QualityIssue, ...]

    def to_summary_dict(self) -> dict[str, object]:
        """Copy a computed result into the fixed JSON-safe summary structure.

        Keys are r2, normalized_residual_rms, relative_parameter_errors (a dict
        retaining every name), and invalid (a list of {"path", "reason"} dicts).
        None remains None and serializes as JSON null. A result returned by
        compute_fit_quality supports json.dumps(..., allow_nan=False); manually
        constructed instances are not validated or repaired here.
        """
        return {
            "r2": self.r2,
            "normalized_residual_rms": self.normalized_residual_rms,
            "relative_parameter_errors": dict(self.relative_parameter_errors),
            "invalid": [
                {"path": issue.path, "reason": issue.reason} for issue in self.invalid
            ],
        }


def iq_residual_j_per_dof(
    residuals: NDArray[np.complex128],
    mean_covariance: NDArray[np.float64],
    *,
    fitted_reals: int,
) -> float | None:
    """Return the sum of squared whitened IQ residuals per real degree of freedom.

    Supply raw mean minus prediction (M,), the matching independent I,Q mean
    covariances (M, 2, 2) and the number of fitted real coordinates. Return
    None for nonpositive degrees of freedom, nonfinite data, a nonsymmetric
    or nonpositive definite covariance, numerically singular I/Q correlation,
    failed whitening or a nonfinite score.
    No observations are discarded. This diagnostic does not refit the model.
    Raise ValueError for incompatible shapes, non-complex128 residuals,
    non-float64 covariance or a count that is not a nonnegative integer.
    """
    if residuals.ndim != 1 or residuals.dtype != np.complex128:
        raise ValueError("residuals must be a complex128 vector")
    if mean_covariance.shape != (len(residuals), 2, 2):
        raise ValueError("mean_covariance must have shape (M, 2, 2)")
    _validate_float64_dtype("mean_covariance", mean_covariance)
    if type(fitted_reals) is not int or fitted_reals < 0:
        raise ValueError("fitted_reals must be a nonnegative integer")
    dof = 2 * len(residuals) - fitted_reals
    if dof <= 0 or not np.isfinite(mean_covariance).all():
        return None
    if not np.array_equal(mean_covariance, mean_covariance.swapaxes(-1, -2)):
        return None
    vectors = np.stack((residuals.real, residuals.imag), axis=-1)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        try:
            # A rank-one matrix can round to a positive second Cholesky pivot.
            # Check rank in correlation units so unequal I/Q scales cost no rank.
            variance = mean_covariance.diagonal(axis1=-2, axis2=-1)
            if np.any(variance <= 0):
                return None
            sigma = np.sqrt(variance)
            corr = mean_covariance / sigma[..., :, None] / sigma[..., None, :]
            if not np.isfinite(corr).all() or np.any(
                np.linalg.matrix_rank(corr, hermitian=True) < 2
            ):
                return None
            factor = np.linalg.cholesky(mean_covariance)
            whitened = np.linalg.solve(factor, vectors[..., None])
        except np.linalg.LinAlgError:
            return None
        score = float(np.sum(whitened**2) / dof)
    return score if np.isfinite(score) else None


def decay_time_bounds(delays: NDArray[np.float64]) -> tuple[float, float]:
    """Return resolvable decay-time bounds in the units of acquired delays.

    delays must be 1-D finite nonnegative float64 coordinates with at least two
    distinct values; otherwise raise ValueError. Order and duplicates do not
    matter. The lower bound is the smaller of the first positive delay and the
    smallest positive sample spacing. The upper bound is ten scan spans.
    """
    _validate_float64_dtype("delays", delays)
    if delays.ndim != 1 or not np.isfinite(delays).all() or np.any(delays < 0):
        raise ValueError(
            "delays must be finite nonnegative one-dimensional coordinates"
        )
    unique = np.unique(delays)
    if len(unique) < 2:
        raise ValueError("decay bounds require at least two distinct delays")
    lower = min(float(unique[unique > 0][0]), float(np.min(np.diff(unique))))
    # Ten windows allow slow envelopes without claiming arbitrarily long lifetimes.
    upper = 10 * float(unique[-1] - unique[0])
    if not np.isfinite(upper):
        raise ValueError("decay window must have finite bounds")
    return lower, upper


def is_at_upper_limit(value: float, upper: float) -> bool:
    """Return whether a fitted value stopped at, or lies beyond, its upper limit.

    value and upper share one unit. The relative tolerance of 1e-6 covers
    optimizer roundoff at the limit.
    """
    return value >= upper * (1 - 1e-6)


def compute_fit_quality(
    y: NDArray[np.float64],
    y_fit: NDArray[np.float64],
    parameters: Mapping[str, float],
    covariance: NDArray[np.float64] | None,
    *,
    decay_bounds: tuple[float, float] | None = None,
    fixed_parameters: Iterable[str] = (),
) -> FitQuality:
    """Compute diagnostics from the actual optimizer inputs, without refitting.

    Args:
        y: Nonempty 1-D real observations passed to the optimizer after any
            skip/mask. Only arrays with dtype float64 are accepted.
        y_fit: Model values at exactly the same observations/coordinates as y,
            with the same shape and dtype float64.
        parameters: Parameter values keyed by nonblank string names. Mapping
            insertion order defines covariance row/column order. An empty
            mapping is allowed; dots in names remain part of the key.
        covariance: Float64 square matrix of shape (len(parameters), len(parameters))
            in that order, or None when unavailable. Only the diagonal is used
            for marginal errors; no symmetry or positive-semidefinite gate is
            applied to off-diagonal entries.
        decay_bounds: Optional (lower, upper) from decay_time_bounds, with finite
            0 < lower < upper, in the decay parameter units. Only decay_time,
            decay_time1 and decay_time2 are checked. At/outside bounds (including
            1e-6 relative endpoint tolerance) adds a reason with the parameter,
            fitted value, lower/upper bound and 窗口內無法解析衰減時間 without
            altering numeric metrics. None disables this model-specific check.
        fixed_parameters: Names of deliberately fixed parameters from the fitting
            declaration, never inferred from zero covariance. These names must
            exist in parameters. Their relative errors are still computed, but
            neither zero/non-finite stderr nor an unestimable relative error
            adds an issue. Residual and decay-bound diagnostics remain enabled.

    Returns:
        FitQuality with the definitions and None/issue correspondence documented
        on that type. Missing covariance takes priority over parameter-value
        errors, keeps all parameter keys, and does not discard residual metrics.
        Deliberately fixed names suppress uncertainty issues only; their metric
        values are unchanged, including None for a zero relative-error denominator.
        Non-finite data/arithmetic, zero denominators, and negative diagonal
        variances produce None plus a direct issue, rather than raising.
        Zero free-parameter stderr and predicted span below 1e-8 of positive observed span add
        degeneracy issues without replacing finite metrics.

    Raises:
        ValueError: y, y_fit, or non-None covariance has a dtype other than
            float64 (the message names the parameter and received dtype);
            observation/model vectors are empty, not 1-D, or mismatched in shape;
            a parameter name is not a nonblank string; or covariance has the
            wrong shape; or decay_bounds is not finite and ordered with positive
            lower bound; or fixed_parameters contains an invalid or undeclared
            name. Inputs are never converted to a supported dtype.

    Inputs are not modified. No optimizer, calibration, accept, or writeback
    policy is changed.
    """
    _validate_float64_dtype("y", y)
    _validate_float64_dtype("y_fit", y_fit)
    if covariance is not None:
        _validate_float64_dtype("covariance", covariance)
    _validate_observations(y, y_fit)
    _validate_parameter_names(parameters)
    fixed = frozenset(fixed_parameters)
    _validate_parameter_names(fixed)
    if not fixed <= parameters.keys():
        raise ValueError("fixed_parameters must name declared parameters")
    if covariance is not None and covariance.shape != (
        len(parameters),
        len(parameters),
    ):
        raise ValueError("covariance shape must match the named parameter order")

    if decay_bounds is not None:
        lower, upper = decay_bounds
        if not np.isfinite(decay_bounds).all() or not 0 < lower < upper:
            raise ValueError("decay_bounds must be finite with 0 < lower < upper")

    r2, normalized_rms, issues = _residual_metrics(y, y_fit)
    with np.errstate(over="ignore", invalid="ignore"):
        observed_span = float(np.ptp(y))
        predicted_span = float(np.ptp(y_fit))
    # Below one part in 1e8 of the observed range, the model resolves no variation.
    if (
        np.isfinite([observed_span, predicted_span]).all()
        and observed_span > 0
        and predicted_span / observed_span < 1e-8
    ):
        issues.append(QualityIssue("prediction", "near_constant_prediction"))
    if covariance is None and not parameters:
        issues.append(QualityIssue("covariance", "covariance_unavailable"))
    relative_errors, parameter_issues = _parameter_metrics(
        parameters, covariance, decay_bounds, fixed
    )
    issues.extend(parameter_issues)
    return FitQuality(r2, normalized_rms, relative_errors, tuple(issues))


def _parameter_metrics(
    parameters: Mapping[str, float],
    covariance: NDArray[np.float64] | None,
    decay_bounds: tuple[float, float] | None,
    fixed: frozenset[str],
) -> tuple[dict[str, float | None], list[QualityIssue]]:
    """Return named relative errors and issues for validated optimizer parameters.

    Keep fixed-parameter metric values, but emit uncertainty issues only for
    free parameters. Decay bounds apply to the named decay times independently.
    """
    relative_errors: dict[str, float | None] = {}
    issues: list[QualityIssue] = []
    for index, (name, value) in enumerate(parameters.items()):
        if decay_bounds is not None and name in (
            "decay_time",
            "decay_time1",
            "decay_time2",
        ):
            lower, upper = decay_bounds
            # Include optimizer roundoff at active bounds, relative to each endpoint.
            if value <= lower * (1 + 1e-6):
                issues.append(_decay_bound_issue(name, value, "lower", lower))
            elif is_at_upper_limit(value, upper):
                issues.append(_decay_bound_issue(name, value, "upper", upper))
        variance = None if covariance is None else float(covariance[index, index])
        error, reason = _relative_error(value, variance)
        relative_errors[name] = error
        if name not in fixed and variance == 0:
            issues.append(
                QualityIssue(f"standard_errors.{name}", "zero_standard_error")
            )
        if name not in fixed and reason is not None:
            issues.append(QualityIssue(f"relative_parameter_errors.{name}", reason))
    return relative_errors, issues


def _decay_bound_issue(
    name: str, value: float, side: str, bound: float
) -> QualityIssue:
    return QualityIssue(
        name,
        f"{name}={value:.9g} at/outside {side} bound {bound:.9g}: 窗口內無法解析衰減時間",
    )


def _validate_float64_dtype(name: str, array: NDArray[np.float64]) -> None:
    """Reject unsupported dtype, naming the argument and received dtype."""
    if array.dtype != np.dtype(np.float64):
        raise ValueError(f"{name} must have dtype float64; received {array.dtype}")


def _validate_parameter_names(names: Iterable[object]) -> None:
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Parameter names must be nonempty strings")


def _validate_observations(y: NDArray[np.float64], y_fit: NDArray[np.float64]) -> None:
    if y.ndim != 1 or y_fit.ndim != 1:
        raise ValueError("Observations and model values must be one-dimensional")
    if y.size == 0 or y_fit.size == 0:
        raise ValueError("Observations and model values must be nonempty")
    if y.shape != y_fit.shape:
        raise ValueError("Observations and model values must have matching shapes")


def _ratio(
    numerator: float, denominator: float, zero_reason: str
) -> tuple[float | None, str | None]:
    """Return a finite ratio/no reason, or None/one direct reason.

    Non-finite inputs/result use non_finite; a zero denominator uses zero_reason.
    """
    if not np.isfinite([numerator, denominator]).all():
        return None, "non_finite"
    if denominator == 0:
        return None, zero_reason
    value = numerator / denominator
    if not np.isfinite(value):
        return None, "non_finite"
    return float(value), None


def _residual_metrics(
    y: NDArray[np.float64], y_fit: NDArray[np.float64]
) -> tuple[float | None, float | None, list[QualityIssue]]:
    if not np.isfinite(y).all() or not np.isfinite(y_fit).all():
        return (
            None,
            None,
            [
                QualityIssue("r2", "non_finite"),
                QualityIssue("normalized_residual_rms", "non_finite"),
            ],
        )
    with np.errstate(over="ignore", invalid="ignore"):
        residual_squared = (y - y_fit) ** 2
        residual_sum = float(np.sum(residual_squared))
        variance_sum = float(np.sum((y - np.mean(y)) ** 2))
        rms = float(np.sqrt(np.mean(residual_squared)))
        span = float(np.ptp(y))
    fraction, r2_reason = _ratio(residual_sum, variance_sum, "zero_variance")
    normalized_rms, rms_reason = _ratio(rms, span, "zero_range")
    issues = [
        QualityIssue(path, reason)
        for path, reason in (("r2", r2_reason), ("normalized_residual_rms", rms_reason))
        if reason is not None
    ]
    return None if fraction is None else 1 - fraction, normalized_rms, issues


def _relative_error(
    parameter: float, variance: float | None
) -> tuple[float | None, str | None]:
    """Return a marginal relative error, with missing covariance taking priority."""
    if variance is None:
        return None, "covariance_unavailable"
    if not np.isfinite(parameter):
        return None, "non_finite"
    if not np.isfinite(variance):
        return None, "non_finite"
    if variance < 0:
        return None, "negative_variance"
    return _ratio(float(np.sqrt(variance)), abs(parameter), "zero_parameter")
