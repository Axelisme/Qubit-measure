"""Fixed-weight moment criteria and bounded Gauss–Newton for readout-chain fits."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._profile_subproblem import Box

# Statistic 45 estimates noise; none of the other moments depend on its power.
FIT_MOMENTS = np.arange(49) != 44
DEGREES = np.r_[
    3,
    3,
    4,
    4,
    np.tile(np.repeat([2, 3, 3, 4], 4), 2),
    1,
    1,
    2,
    2,
    1,
    1,
    2,
    2,
    2,
    4,
    4,
    4,
    4,
]

type Real = NDArray[np.float64]


@dataclass(frozen=True)
class MomentCriterion:
    """Observed sums and a fixed transform to uncorrelated, unit-scale residuals.

    weights acts on the 48 *averages* used for fitting. per_stat_counts is
    the (points, 49) number of terms used to form each average.
    """

    observed: Real
    per_stat_counts: Real
    weights: Real

    def residual(self, model: Real) -> Real:
        """Return flattened, whitened differences of model and observed sums."""
        error = ((model - self.observed) / self.per_stat_counts)[:, FIT_MOMENTS]
        return (self.weights @ error[..., None]).ravel()

    def jacobian(self, model_jacobian: Real) -> Real:
        """Apply the same weights to the derivatives of the model sums."""
        jac = (model_jacobian / self.per_stat_counts[..., None])[:, FIT_MOMENTS]
        return (self.weights @ jac).reshape(-1, jac.shape[-1])


def average_covariances(per_block: Real, counts: Real, blocks: Real) -> Real:
    """Scale per-block covariances to covariances of statistic averages.

    Pass per_block as (points, 49, 49), counts as positive term counts
    (points, 49), and blocks as total block counts (points,). The per-block
    quantity is a long-run limit or a finite-round covariance divided by its
    block length. Multiply by total blocks and divide by the term counts on
    both statistic axes. Return (points, 49, 49) in the same statistic order.
    """
    return per_block * blocks[:, None, None] / (counts[:, :, None] * counts[:, None, :])


def whitening(covariances: Real) -> Real:
    """Whiten fitted moments with a relative floor on correlation eigenvalues.

    Pass covariances of the statistic averages with shape (points, 49, 49).
    Drop statistic 45 on both axes before checking. Return matrices of shape
    (points, 48, 48) to apply to the retained statistic averages.

    Raise ArithmeticError for a nonfinite entry or a nonpositive diagonal in
    the retained covariance, or a correlation eigenvalue below the negative
    of the relative floor. Raise LinAlgError if eigendecomposition fails.
    """
    covariance = covariances[:, FIT_MOMENTS][:, :, FIT_MOMENTS]
    variance = np.diagonal(covariance, axis1=1, axis2=2)
    if not np.isfinite(covariance).all() or np.any(variance <= 0):
        raise ArithmeticError(
            "Nonpositive or nonfinite variance in readout-chain weights"
        )
    sd = np.sqrt(variance)
    corr = (covariance + covariance.swapaxes(1, 2)) / (
        2 * sd[:, :, None] * sd[:, None, :]
    )
    eigenvalues, vectors = np.linalg.eigh(corr)
    floor = eigenvalues[:, -1:] * 1e-9
    if np.any(eigenvalues[:, :1] < -floor):
        raise ArithmeticError(
            "Readout-chain covariance has a materially negative eigenvalue"
        )
    return vectors.swapaxes(1, 2) / (
        np.sqrt(np.maximum(eigenvalues, floor))[:, :, None] * sd[:, None, :]
    )


@dataclass(frozen=True)
class GaussNewtonFit:
    """Last accepted point, its squared residual norm, and convergence outcome."""

    x: Real
    j: float
    converged: bool


def _damped_step(
    hessian: Real, gradient: Real, held: NDArray[np.bool_], bounds: Box
) -> Real:
    """Clamp proposed crossings and re-solve the damped quadratic on each face."""
    lo, hi = bounds
    fixed = held.copy()
    step = np.zeros_like(gradient)
    while np.any(~fixed):
        free = ~fixed
        rhs = -gradient[free] - hessian[np.ix_(free, fixed)] @ step[fixed]
        step[free] = np.linalg.solve(hessian[np.ix_(free, free)], rhs)
        clipped = np.clip(step, lo, hi)
        crossed = free & (clipped != step)
        if not np.any(crossed):
            return step
        fixed |= crossed
        step = clipped
    return step


def _decrement_squared(jac: Real, residual: Real, free: NDArray[np.bool_]) -> float:
    active_jac = jac[:, free]
    correction = np.linalg.lstsq(active_jac, residual, rcond=None)[0]
    proposed = active_jac @ correction
    return float(proposed @ proposed)


@dataclass(frozen=True)
class _LinearFit:
    """Quadratic model in Jacobian-column-scaled step coordinates."""

    jac: Real
    scale: Real
    gradient: Real
    held: NDArray[np.bool_]
    bounds: Box

    def trial(self, x: Real, bounds: Box, damping: float) -> Real:
        """Return a damped, feasible trial, snapping crossed bounds exactly."""
        hessian = self.jac.T @ self.jac + damping * np.eye(x.size)
        step = _damped_step(hessian, self.gradient, self.held, self.bounds)
        low, high = self.bounds
        lo, hi = bounds
        return np.clip(
            np.where(
                step == low, lo, np.where(step == high, hi, x + step / self.scale)
            ),
            lo,
            hi,
        )


def _linearize(x: Real, bounds: Box, jac: Real, residual: Real) -> _LinearFit:
    lo, hi = bounds
    scale = np.maximum(np.linalg.norm(jac, axis=0), 0.01)
    jac = jac / scale
    gradient = jac.T @ residual
    held = ((x == lo) & (gradient > 0)) | ((x == hi) & (gradient < 0))
    return _LinearFit(jac, scale, gradient, held, ((lo - x) * scale, (hi - x) * scale))


def gauss_newton(
    residual: Callable[[Real], Real],
    jacobian: Callable[[Real], Real],
    x: Real,
    bounds: Box,
) -> GaussNewtonFit:
    """Fit a fixed-weight criterion, damping according to actual/predicted improvement.

    Stop below squared Newton decrement 1e-4 (tighter near zero criterion),
    or report nonconvergence if no improving trial or the 500-call cap is reached.
    The caller supplies bounded x and handles numerical failures or timeouts.
    """
    r = residual(x)
    j = float(r @ r)
    calls, damping = 1, 1e-3
    while True:
        model = _linearize(x, bounds, jacobian(x), r)
        # At nearly exact fits use a relative target as well: an absolute
        # decrement alone can stop before the center/rate estimates settle.
        tolerance = min(1e-4, max(1e-14, 1e-4 * j))
        if _decrement_squared(model.jac, r, ~model.held) <= tolerance:
            return GaussNewtonFit(x, j, True)
        growth = 2.0
        while calls < 500 and damping < 1e16:
            trial = model.trial(x, bounds, damping)
            change = model.jac @ ((trial - x) * model.scale)
            predicted = -float(change @ (2 * r + change))
            if predicted > 0:
                rr = residual(trial)
                calls += 1
                candidate = float(rr @ rr)
                gain = (j - candidate) / predicted
                if gain > 0:
                    x, r, j = trial, rr, candidate
                    factor = 1 / 3 if gain >= 1 else max(1 / 3, 1 - (2 * gain - 1) ** 3)
                    damping = max(1e-15, damping * factor)
                    break
            damping *= growth
            growth *= 2
        else:
            return GaussNewtonFit(x, j, False)
