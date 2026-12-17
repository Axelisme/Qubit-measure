"""Stage two: fit a physical curve with profiled transition information."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import least_squares, lsq_linear

from ._readout_chain_gmm import Box, Real
from ._readout_chain_stage_one import TransitionFit, off_diagonal


@dataclass(frozen=True)
class TransitionCurve:
    """Bounded physical curve in the labels and point order of stage one."""

    start: Real
    """Initial physical parameter vector, with one entry per degree of freedom."""
    bounds: Box
    """Lower and upper bounds, each the same shape as start."""
    entries: Callable[[Real], Real]
    """Physical transition off-diagonals, flattened point then row then column."""
    jacobian: Callable[[Real], Real]
    """Derivative of entries, with rows for transitions and columns for parameters."""


@dataclass(frozen=True)
class CurveFit:
    """A fitted physical curve and its joint parameter uncertainty."""

    x: Real
    """Physical parameters in the supplied curve coordinates."""
    covariance: Real
    """Parameter covariance in the same coordinates, including bound parameters."""
    j: float
    """Squared residual norm against the free transitions using the second weights."""
    dof: int
    """Number of off-diagonal transitions minus the number of physical parameters."""
    converged: bool
    """Whether both physical curve fits converged."""


def _inverse_gram(jacobian: Real) -> Real:
    scale = np.linalg.norm(jacobian, axis=0)
    scale = np.where(scale > 0, scale, 1)
    _, singular, vt = np.linalg.svd(jacobian / scale, full_matrices=False)
    floor = 1e-9 * (singular[0] if singular[0] > 0 else 1)
    half = (vt.T / np.maximum(singular, floor)) / scale[:, None]
    return half @ half.T


@dataclass(frozen=True)
class CurveStart:
    """First solve using marginal errors; refine only the selected curve."""

    curve: TransitionCurve
    x: Real
    j: float
    converged: bool


def _solve_curve(
    curve: TransitionCurve, target: Real, start: Real, weight: Callable[[Real], Real]
) -> tuple[Real, Real, float, bool]:
    lo, hi = curve.bounds
    width = hi - lo
    edge = 1e-9 * np.where(np.isfinite(width), width, 0)

    def residual(x: Real) -> Real:
        return weight((curve.entries(x) - target)[:, None]).ravel()

    def jacobian(x: Real) -> Real:
        return weight(curve.jacobian(x))

    # SciPy has no stubs, and Pyright infers jac as str from its "2-point" default.
    options: dict[str, Any] = dict(
        jac=jacobian,
        x_scale="jac",
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
        max_nfev=500,
    )
    result = least_squares(
        residual, np.clip(start, lo + edge, hi - edge), bounds=curve.bounds, **options
    )
    return (
        np.asarray(result.x),
        np.asarray(result.jac),
        float(2 * result.cost),
        bool(result.status > 0),
    )


def marginal_curve_errors(fit: TransitionFit) -> Real:
    """Return one marginal standard error per free transition entry."""
    return np.sqrt(np.diag(_inverse_gram(fit.fitted_factor()))[fit.transition_columns])


def start_curve(fit: TransitionFit, curve: TransitionCurve, scale: Real) -> CurveStart:
    """Fit a curve using the given marginal errors, before joint reweighting."""
    x, _, j, converged = _solve_curve(
        curve, fit.entries, curve.start, lambda values: values / scale[:, None]
    )
    return CurveStart(curve, x, j, converged)


def refine_curve(fit: TransitionFit, first: CurveStart) -> CurveFit:
    """Refine a first solve with the joint information linearized at its curve."""
    target = fit.entries
    shared, local = fit.curve_factor(first.curve.entries(first.x))
    # Pointwise QR preserves the joint information. Profile out the common
    # readout and round start from this square root, not the original moment rows.
    r = np.asarray(np.linalg.qr(np.column_stack((shared, local)), mode="r"))
    information = r[-target.size :, -target.size :]
    x, jac, j, refined = _solve_curve(
        first.curve, target, first.x, lambda values: information @ values
    )
    return CurveFit(
        x, _inverse_gram(jac), j, target.size - x.size, first.converged and refined
    )


def fit_curve(fit: TransitionFit, curve: TransitionCurve) -> CurveFit:
    """Fit with marginal errors first, then the joint information on that curve.

    Pass the free transition fit and a curve with fewer parameters than entries.
    Numerical errors from linear algebra or least squares propagate. A solver
    that stops without convergence still returns the last point and covariance.
    """
    first = start_curve(fit, curve, marginal_curve_errors(fit))
    return refine_curve(fit, first)


@dataclass(frozen=True)
class LinearizedTransitions:
    """Readout aligned with the curve and measurements at fixed aligned readout."""

    x: Real
    """Stage-one coordinates with updated readout and round start."""
    probabilities: Real
    """Unclipped measured transitions (points, states, states) in stage-one labels."""
    stderr: Real
    """One standard error per entry, in the same shape and units as probabilities."""


def align_readout(fit: TransitionFit, entries: Real) -> LinearizedTransitions:
    """Linearize at final curve entries and align shared readout for plotting.

    Keep readout rates and flip entries nonnegative in the shared update. With
    that readout fixed, return the per-point transition estimates and errors;
    these estimates are not constrained to the unit interval.
    """
    target = fit.entries
    shared, local = fit.curve_factor(entries)
    shape = fit.schedule.between_pairs.shape
    n = shape[-1]
    scale = np.maximum(np.linalg.norm(shared, axis=0), np.finfo(float).tiny)
    lower = fit.shared_lower_bounds(scale)
    move = (
        lsq_linear(
            shared / scale,
            -local @ (entries - target),
            bounds=(lower, np.inf),
            method="bvls",
        ).x
        / scale
    )
    # QR compression changes the row count but not singular values. Use the
    # cutoff that lstsq would use for the original moment Jacobian.
    rcond = np.finfo(float).eps * max(fit.moment_rows, target.size)
    observed = target - np.linalg.lstsq(local, shared @ move, rcond=rcond)[0]
    covariance = _inverse_gram(local)
    i, j = off_diagonal(n)
    diagonal = np.arange(n)
    probabilities = np.zeros(shape)
    probabilities[:, i, j] = observed.reshape(shape[0], -1)
    probabilities[:, diagonal, diagonal] = 1 - probabilities.sum(axis=-1)
    errors = np.zeros(shape)
    errors[:, i, j] = np.sqrt(np.diag(covariance)).reshape(shape[0], -1)
    # Diagonal D is one minus the sum of the row's off-diagonals, including their covariance.
    indices = np.arange(target.size).reshape(shape[0], n, n - 1)
    errors[:, diagonal, diagonal] = np.sqrt(
        np.maximum(
            covariance[indices[..., :, None], indices[..., None, :]].sum(axis=(-2, -1)),
            0,
        )
    )
    return LinearizedTransitions(fit.move_shared(move), probabilities, errors)
