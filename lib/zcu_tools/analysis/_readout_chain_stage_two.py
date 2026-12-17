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


def _transition_columns(fit: TransitionFit) -> tuple[slice, Real]:
    matrices = fit.schedule.between_pairs
    n = matrices.shape[-1]
    i, j = off_diagonal(n)
    target = matrices[:, i, j].ravel()
    return slice(2 * n**2, 2 * n**2 + target.size), target


def _jacobian_at(fit: TransitionFit, columns: slice, entries: Real) -> Real:
    n = fit.schedule.initial.size
    rows = entries.reshape(-1, n, n - 1)
    total = rows.sum(axis=-1, keepdims=True)
    # A stochastic row can exceed one in floating-point arithmetic at full exchange.
    rows = np.where(total > 1, rows * (1 - 1e-15) / np.maximum(total, 1), rows)
    point = fit.x.copy()
    point[columns] = rows.ravel()
    return fit.jacobian(point)


def _partition(jac: Real, own: slice) -> tuple[Real, Real]:
    return np.column_stack((jac[:, : own.start], jac[:, own.stop :])), jac[:, own]


def fit_curve(fit: TransitionFit, curve: TransitionCurve) -> CurveFit:
    """Fit with marginal errors first, then the joint information on that curve.

    Pass the free transition fit and a curve with fewer parameters than entries.
    Numerical errors from linear algebra or least squares propagate. A solver
    that stops without convergence still returns the last point and covariance.
    """
    own, target = _transition_columns(fit)
    jac = fit.jacobian(fit.x)
    scale = np.sqrt(np.diag(_inverse_gram(jac))[own])
    lo, hi = curve.bounds
    edge = 1e-9 * (hi - lo)

    def solve(
        start: Real, weight: Callable[[Real], Real]
    ) -> tuple[Real, Real, float, bool]:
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
            residual,
            np.clip(start, lo + edge, hi - edge),
            bounds=curve.bounds,
            **options,
        )
        return (
            np.asarray(result.x),
            np.asarray(result.jac),
            float(2 * result.cost),
            bool(result.status > 0),
        )

    first, _, _, converged = solve(curve.start, lambda values: values / scale[:, None])
    shared, local = _partition(_jacobian_at(fit, own, curve.entries(first)), own)
    # Put the common readout and round start first to eliminate their uncertainty.
    r = np.asarray(np.linalg.qr(np.column_stack((shared, local)), mode="r"))
    information = r[-target.size :, -target.size :]
    x, jac, j, refined = solve(first, lambda values: information @ values)
    return CurveFit(
        x, _inverse_gram(jac), j, target.size - x.size, converged and refined
    )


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
    own, target = _transition_columns(fit)
    shared, local = _partition(_jacobian_at(fit, own, entries), own)
    n = fit.schedule.initial.size
    readout_size = 2 * n**2
    rates = slice(2 * n, readout_size)
    scale = np.maximum(np.linalg.norm(shared, axis=0), np.finfo(float).tiny)
    lower = np.full(shared.shape[1], -np.inf)
    lower[rates] = -fit.x[rates] * scale[rates] - 1e-12
    move = (
        lsq_linear(
            shared / scale,
            -local @ (entries - target),
            bounds=(lower, np.inf),
            method="bvls",
        ).x
        / scale
    )
    x = fit.x.copy()
    x[:readout_size] += move[:readout_size]
    x[rates] = np.maximum(x[rates], 0)
    x[own.stop :] += move[readout_size:]
    observed = target - np.linalg.lstsq(local, shared @ move, rcond=None)[0]
    covariance = _inverse_gram(local)
    shape = fit.schedule.between_pairs.shape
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
    return LinearizedTransitions(x, probabilities, errors)
