"""Convex linear-objective subproblem for one profile endpoint step."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_triangular
from scipy.optimize import lsq_linear

Vector = NDArray[np.float64]
Box = tuple[Vector, Vector]
_EPS = float(np.finfo(np.float64).eps)


@dataclass(frozen=True)
class Step:
    """Scaled displacement and model changes; μ is absent for a restoration step."""

    d: Vector
    mu: float | None
    gain: float
    delta_j: float


@dataclass(frozen=True)
class LinearModel:
    """Whitened linear residual and signed objective in scaled step coordinates."""

    a: Vector
    r: Vector
    gradient: Vector

    def delta_j(self, d: Vector) -> float:
        """Compute ‖r + Ad‖² − ‖r‖² without subtracting baseline squares."""
        ad = self.a @ d
        return float((2 * self.r + ad) @ ad)

    def roundoff(self, d: Vector, cap: float) -> float:
        """Allow for roundoff in the cap subtraction and residual products."""
        return (
            64
            * _EPS
            * max(
                1.0,
                abs(cap),
                float(self.r @ self.r),
                float(np.linalg.norm(abs(self.a) @ abs(d)))
                * float(np.linalg.norm(self.r + self.a @ d)),
            )
        )


def _face_solution(
    model: LinearModel, cap: float, free: NDArray[np.bool_], held: Vector
) -> tuple[Vector, float]:
    """Maximize the linear objective over the ellipsoid on the active face."""
    a_free = model.a[:, free]
    q, upper = np.linalg.qr(a_free, mode="reduced")
    if upper.shape[0] != upper.shape[1] or np.min(abs(np.diag(upper))) <= (
        _EPS * max(a_free.shape) * np.max(abs(upper))
    ):
        raise np.linalg.LinAlgError("rank-deficient Gauss–Newton metric")
    center = held.copy()
    center[free] = solve_triangular(
        upper, -(q.T @ (model.r + model.a @ held)), check_finite=False
    )
    radius2 = cap - model.delta_j(center)
    if radius2 < -model.roundoff(center, cap):
        raise np.linalg.LinAlgError("no feasible point on the working face")
    white_gradient = solve_triangular(
        upper.T, model.gradient[free], lower=True, check_finite=False
    )
    length = float(np.linalg.norm(white_gradient))
    if length == 0:
        return center, 0.0
    if radius2 <= 0:
        raise np.linalg.LinAlgError("zero-radius face has no finite multiplier")
    radius = np.sqrt(radius2)
    center[free] += solve_triangular(
        upper, white_gradient * (radius / length), check_finite=False
    )
    return center, float(length / (2 * radius))


def _vertex_multiplier(
    model: LinearModel, cap: float, d: Vector, active: NDArray[np.int8]
) -> float:
    """At a vertex on the cap, use the smallest μ allowed by the lower KKT bounds."""
    if abs(model.delta_j(d) - cap) > model.roundoff(d, cap):
        return 0.0
    outward = active * (2 * model.a.T @ (model.r + model.a @ d))
    # KKT needs active * (gradient - μ * ∇J) >= 0. Only negative
    # outward derivatives give lower bounds on μ; the release test checks the rest.
    negative = outward < 0
    return float(
        np.max((active * model.gradient)[negative] / outward[negative], initial=0.0)
    )


def _blocking_face(d: Vector, target: Vector, box: Box) -> tuple[int, float] | None:
    """Return the first blocking coordinate and fraction, breaking ties by index."""
    lo, hi = box
    tol = 64 * _EPS * np.maximum(1.0, abs(target))
    outside = np.flatnonzero((target < lo - tol) | (target > hi + tol))
    if outside.size == 0:
        return None
    bound = np.clip(target[outside], lo[outside], hi[outside])
    fractions = (bound - d[outside]) / (target[outside] - d[outside])
    first = int(np.argmin(fractions))
    return int(outside[first]), float(np.clip(fractions[first], 0, 1))


def _release_face(
    model: LinearModel, mu: float, d: Vector, active: NDArray[np.int8]
) -> int | None:
    """Pick the lowest-index active coordinate with the wrong dual sign."""
    penalty = (2 * mu) * (model.a.T @ (model.r + model.a @ d))
    tol = (
        64 * _EPS * max(float(np.max(abs(model.gradient))), float(np.max(abs(penalty))))
    )
    violating = np.flatnonzero(active * (model.gradient - penalty) < -tol)
    return int(violating[0]) if violating.size else None


def _least_squares_step(model: LinearModel, box: Box) -> Step:
    """Minimize the squared linearized residual over the step box."""
    opt = lsq_linear(
        model.a,
        -model.r,
        bounds=box,
        method="bvls",
        tol=64 * _EPS,
        max_iter=5 * model.gradient.size,
    )
    if not opt.success:
        raise np.linalg.LinAlgError("boxed Gauss–Newton step did not converge")
    d = np.asarray(opt.x, dtype=np.float64)
    return Step(d, None, float(model.gradient @ d), model.delta_j(d))


def solve_step(model: LinearModel, cap: float, box: Box) -> Step:
    """Maximize the linear gain or restore feasibility if the cap is unreachable.

    The box contains d=0. The cap is the allowed change in ‖r + Ad‖².
    """
    lo, hi = box
    n = model.gradient.size
    d = np.zeros(n)
    if cap < 0:
        restoration = _least_squares_step(model, box)
        d = restoration.d
        if restoration.delta_j > cap + model.roundoff(d, cap):
            return restoration
    active = np.zeros(n, dtype=np.int8)
    for _ in range(5 * n * n + 1):
        free = active == 0
        held = np.where(active < 0, lo, np.where(active > 0, hi, 0.0))
        if np.any(free):
            target, mu = _face_solution(model, cap, free, held)
        else:
            target, mu = held, _vertex_multiplier(model, cap, held, active)
        blocked = _blocking_face(d, target, box)
        if blocked is not None:
            i, fraction = blocked
            d = np.clip(d + fraction * (target - d), lo, hi)
            active[i] = -1 if target[i] < lo[i] else 1
            d[i] = lo[i] if active[i] < 0 else hi[i]
            continue
        d = np.clip(target, lo, hi)
        delta_j = model.delta_j(d)
        if not np.isfinite(delta_j) or delta_j > cap + model.roundoff(d, cap):
            raise np.linalg.LinAlgError("working face exceeded the criterion cap")
        release = _release_face(model, mu, d, active)
        if release is None:
            return Step(d, mu, float(model.gradient @ d), delta_j)
        active[release] = 0
    raise np.linalg.LinAlgError("active set exhausted its pivot budget")
