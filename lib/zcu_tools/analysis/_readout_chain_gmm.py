"""Fixed-weight moment criteria and bounded Gauss–Newton for readout-chain fits."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numba import njit
from numpy.typing import NDArray
from scipy.linalg import get_lapack_funcs, solve_triangular

(_TRIANGULAR_RCOND,) = get_lapack_funcs(("trcon",), dtype=np.float64)

# Statistic 45 estimates noise; none of the other moments depend on its power.
FIT_MOMENTS = np.arange(49) != 44

type Real = NDArray[np.float64]
type Box = tuple[Real, Real]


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
    quantity is a finite-round covariance divided by its block length.
    Multiply by total blocks and divide by the term counts on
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


@njit(cache=True)
def _rotate_face(
    factor: Real, basis_t: Real, rhs: Real, k: int, c: float, s: float
) -> None:
    """Rotate adjacent basis vectors and remove the resulting triangular bulge."""
    for j in range(len(basis_t)):
        a, b = basis_t[k, j], basis_t[k + 1, j]
        basis_t[k, j], basis_t[k + 1, j] = c * a + s * b, -s * a + c * b
    for i in range(k + 2):
        a, b = factor[i, k], factor[i, k + 1]
        factor[i, k], factor[i, k + 1] = c * a + s * b, -s * a + c * b
    a, b = factor[k, k], factor[k + 1, k]
    length = np.hypot(a, b)
    if not length:
        return
    c, s = a / length, b / length
    factor[k, k], factor[k + 1, k] = length, 0.0
    for j in range(k + 1, len(factor)):
        a, b = factor[k, j], factor[k + 1, j]
        factor[k, j], factor[k + 1, j] = c * a + s * b, -s * a + c * b
    a, b = rhs[k], rhs[k + 1]
    rhs[k], rhs[k + 1] = c * a + s * b, -s * a + c * b


@njit(cache=True)
def _isolate_normal(factor: Real, basis_t: Real, rhs: Real, normal: Real) -> None:
    """Move the free part of a new normal to the last free coordinate."""
    for k in range(len(normal) - 1):
        a, b = normal[k], normal[k + 1]
        if a:
            length = np.hypot(a, b)
            _rotate_face(factor, basis_t, rhs, k, b / length, -a / length)
            normal[k + 1] = length


@njit(cache=True)
def _restore_tangent(
    factor: Real, basis_t: Real, rhs: Real, start: int, tangent: Real
) -> None:
    """Move a direction tangent to the remaining normals into the free basis."""
    for i in range(len(tangent) - 2, -1, -1):
        a, b = tangent[i], tangent[i + 1]
        length = np.hypot(a, b)
        _rotate_face(factor, basis_t, rhs, start + i, a / length, b / length)
        tangent[i] = length


@dataclass
class _FaceFactor:
    """Triangular least squares in an orthonormal basis, free coordinates first.

    Active coordinates run from the newest to the oldest constraint. The active
    normals in those coordinates form an upper triangular matrix in that order.
    """

    factor: Real
    basis_t: Real
    rhs: Real
    free: int
    rows: int
    normals: Real
    _active: list[int] = field(default_factory=list, init=False)

    def direction(self, step: Real) -> Real:
        basis = self.basis_t[: self.free]
        if not self.free:
            return np.zeros_like(step)
        triangle = self.factor[: self.free, : self.free]
        target = self.rhs[: self.free] - self.factor[: self.free] @ (
            self.basis_t @ step
        )
        rcond = np.finfo(np.float64).eps * max(self.rows, self.free)
        inverse_condition, _ = _TRIANGULAR_RCOND(triangle)
        # A rank-sensitive face needs a pseudoinverse in the orthonormal
        # coordinates to preserve the original minimum-length direction.
        if inverse_condition <= 16 * self.free * rcond:
            coordinates = np.linalg.lstsq(triangle, target, rcond=rcond)[0]
        else:
            coordinates = solve_triangular(triangle, target, check_finite=False)
        return np.asarray(basis.T @ coordinates, dtype=np.float64)

    def first_crossing(
        self, limits: Real, step: Real, direction: Real
    ) -> tuple[float, int]:
        motion = self.normals @ direction
        crossing = motion > 1e-12 * max(1.0, float(np.linalg.norm(direction)))
        crossing[self._active] = False
        slack = np.maximum(limits - self.normals @ step, 0)
        times = np.divide(
            slack, motion, out=np.full_like(slack, np.inf), where=crossing
        )
        if not times.size:
            return np.inf, -1
        blocker = int(np.argmin(times))
        return float(times[blocker]), blocker

    def restrict(self, blocker: int) -> None:
        projected = self.basis_t[: self.free] @ self.normals[blocker]
        _isolate_normal(self.factor, self.basis_t, self.rhs, projected)
        self.free -= 1
        self._active.append(blocker)

    def release_if_descent(
        self, matrix: Real, residual: Real, step: Real, tolerance: float
    ) -> bool:
        if not self._active:
            return False
        # A negative multiplier means leaving that face decreases the objective.
        gradient = matrix.T @ (residual + matrix @ step)
        active_normals = self.normals[self._active[::-1]]
        constrained = self.basis_t[self.free :]
        multipliers = solve_triangular(
            (active_normals @ constrained.T).T,
            -(constrained @ gradient),
            lower=True,
            check_finite=False,
        )[::-1]
        release = int(np.argmin(multipliers))
        if multipliers[release] >= -tolerance:
            return False
        self._release(self.normals[self._active[:release:-1]])
        self._active.pop(release)
        return True

    def _release(self, newer_normals: Real) -> None:
        count = len(newer_normals)
        # Older normals already annihilate all of these coordinates. Find the
        # one direction that the newer normals also annihilate.
        projected = newer_normals @ self.basis_t[self.free : self.free + count + 1].T
        tangent = np.ones(count + 1)
        if count:
            tangent[:-1] = solve_triangular(
                projected[:, :-1], -projected[:, -1], check_finite=False
            )
        _restore_tangent(self.factor, self.basis_t, self.rhs, self.free, tangent)
        self.free += 1


def _constrained_step(
    matrix: Real, residual: Real, normals: Real, limits: Real, *, damped: bool
) -> Real:
    """Solve the linear least squares on feasible faces, starting at zero."""
    rows, variables = matrix.shape
    if damped:
        q, reduced = np.linalg.qr(matrix, mode="reduced")
        rhs = -(q.T @ residual)
    else:
        reduced, rhs = matrix, -residual
    # An underdetermined linearization still has a square triangular factor;
    # its padded zero rows do not enter the numerical-rank cutoff.
    factor = np.zeros((variables, variables))
    factor[: len(reduced)] = reduced
    face = _FaceFactor(
        factor,
        np.eye(variables),
        np.pad(rhs, (0, variables - len(rhs))),
        variables,
        rows,
        normals,
    )
    step = np.zeros(variables)
    dual_tolerance = 1e-10 * max(
        1.0, float(np.linalg.norm(matrix.T @ residual, np.inf))
    )
    for _ in range(3 * (matrix.shape[1] + len(limits)) + 20):
        direction = face.direction(step)
        fraction, blocker = face.first_crossing(limits, step, direction)
        step += min(fraction, 1.0) * direction
        if fraction < 1.0:
            face.restrict(blocker)
        elif not face.release_if_descent(matrix, residual, step, dual_tolerance):
            return step
    raise ArithmeticError("Constrained least-squares active set did not settle")


def _feasible_point(x: Real, bounds: Box, sum_groups: tuple[slice, ...]) -> Real:
    point = np.clip(x, *bounds)
    for group in sum_groups:
        row = point[group]
        total = row.sum()
        # Repair roundoff at the sum face before decoding the omitted probability.
        while total > 1:
            row /= np.nextafter(total, np.inf)
            total = row.sum()
    return point


@dataclass(frozen=True)
class _LinearFit:
    """QR-compressed model in Jacobian-column-scaled step coordinates."""

    factor: Real
    residual: Real
    scale: Real
    normals: Real
    limits: Real

    def step(self, damping: float) -> Real:
        matrix, residual = self.factor, self.residual
        if damping:
            matrix = np.vstack((matrix, np.sqrt(damping) * np.eye(self.scale.size)))
            residual = np.r_[residual, np.zeros(self.scale.size)]
        return _constrained_step(
            matrix, residual, self.normals, self.limits, damped=bool(damping)
        )

    def improvement(self, step: Real) -> float:
        change = self.factor @ step
        return -float(change @ (2 * self.residual + change))


def _linearize(
    jac: Real, residual: Real, x: Real, bounds: Box, sum_groups: tuple[slice, ...]
) -> _LinearFit:
    scale = np.maximum(np.linalg.norm(jac, axis=0), 0.01)
    q, factor = np.linalg.qr(jac / scale, mode="reduced")
    lo, hi = bounds
    unit = np.eye(x.size)
    upper = np.isfinite(hi)
    sums = np.zeros((len(sum_groups), x.size))
    for i, group in enumerate(sum_groups):
        sums[i, group] = 1 / scale[group]
        # With nonnegative coordinates the group limit implies these box faces.
        upper[group] &= hi[group] < 1
    norm = np.linalg.norm(sums, axis=1)
    slack = np.array([max(0.0, 1 - float(x[g].sum())) for g in sum_groups])
    lower = np.isfinite(lo)
    normals = np.vstack((-unit[lower], unit[upper], sums / norm[:, None]))
    limits = np.r_[((x - lo) * scale)[lower], ((hi - x) * scale)[upper], slack / norm]
    return _LinearFit(factor, q.T @ residual, scale, normals, limits)


def _criterion(residual: Real) -> float:
    j = float(residual @ residual)
    if not np.isfinite(j):
        raise ArithmeticError("Nonfinite weighted moment residual")
    return j


def gauss_newton(
    residual: Callable[[Real], Real],
    jacobian: Callable[[Real], Real],
    x: Real,
    bounds: Box,
    sum_groups: tuple[slice, ...],
) -> GaussNewtonFit:
    """Fit a fixed-weight criterion, damping according to actual/predicted improvement.

    Pass finite starting coordinates, box bounds, and disjoint nonempty slices
    with zero lower bounds whose coordinate sums must not exceed one. Raise
    ValueError if the start is outside the box or exceeds a group sum limit
    by more than one floating-point spacing at one per term. Repair smaller
    sum excesses. Stop below the constrained undamped criterion decrement,
    or retain the last point if no trial improves it or 500 residual evaluations
    are used. Numerical failures propagate.
    """
    if np.any((x < bounds[0]) | (x > bounds[1])):
        raise ValueError("Gauss–Newton start is outside the bounds")
    for group in sum_groups:
        row = x[group]
        if row.sum() > 1 + row.size * np.spacing(1.0):
            raise ValueError("Gauss–Newton start group sum exceeds one")
    x = _feasible_point(x, bounds, sum_groups)
    r = residual(x)
    j = _criterion(r)
    calls, damping = 1, 1e-3
    while True:
        model = _linearize(jacobian(x), r, x, bounds, sum_groups)
        # At nearly exact fits use a relative target as well: an absolute
        # decrement alone can stop before the center/rate estimates settle.
        tolerance = min(1e-4, max(1e-14, 1e-4 * j))
        if model.improvement(model.step(0.0)) <= tolerance:
            return GaussNewtonFit(x, j, True)
        growth = 2.0
        while calls < 500 and damping < 1e16:
            trial = _feasible_point(
                x + model.step(damping) / model.scale, bounds, sum_groups
            )
            predicted = model.improvement((trial - x) * model.scale)
            if predicted > 0:
                rr = residual(trial)
                calls += 1
                candidate = _criterion(rr)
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
