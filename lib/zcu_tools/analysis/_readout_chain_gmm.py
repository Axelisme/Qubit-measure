"""Fixed-weight moment criteria and bounded Gauss–Newton for readout-chain fits."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numba import njit
from numpy.typing import NDArray
from scipy.linalg import get_lapack_funcs, solve_triangular
from scipy.sparse import csr_array

from ._readout_chain_model import SegmentJacobian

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

    def jacobian(self, model_jacobian: SegmentJacobian) -> SegmentJacobian:
        """Weight moment derivatives without changing population propagation."""
        jac = (model_jacobian.moments / self.per_stat_counts[..., None])[:, FIT_MOMENTS]
        return replace(model_jacobian, moments=self.weights @ jac)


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


@dataclass(frozen=True)
class _SweepStep:
    """Scaled segment rows in [transition, readout, incoming population] order."""

    moments: Real
    outgoing: Real
    residual: Real
    scale: Real
    width: int

    @property
    def population_scale(self) -> Real:
        return self.scale[self.scale.size - self.outgoing.shape[1] :]

    def split(self, step: Real) -> tuple[Real, Real]:
        points, width = len(self.moments), self.width
        return step[: points * width].reshape(points, width), step[points * width :]

    def effect(self, step: Real) -> Real:
        local, shared = self.split(step)
        start = shared.copy()
        start[len(start) - len(self.population_scale) :] /= self.population_scale
        return _effects(self.moments, self.outgoing, local, start)

    def gradient(self, residual: Real) -> Real:
        gradient = _adjoint(self.moments, self.outgoing, residual, self.width)
        gradient[len(gradient) - len(self.population_scale) :] /= self.population_scale
        return gradient

    def improvement(self, step: Real) -> float:
        change = self.effect(step).ravel()
        return -float(change @ (2 * self.residual.ravel() + change))


@njit(cache=True)
def _effects(moments: Real, outgoing: Real, local: Real, shared: Real) -> Real:
    width = local.shape[1]
    coordinates = np.empty(moments.shape[-1])
    coordinates[width:] = shared
    change = np.empty(moments.shape[:2])
    port = len(coordinates) - outgoing.shape[1]
    for i in range(len(moments)):
        coordinates[:width] = local[i]
        change[i] = moments[i] @ coordinates
        coordinates[port:] = outgoing[i] @ coordinates
    return change


@njit(cache=True)
def _adjoint(moments: Real, outgoing: Real, residual: Real, width: int) -> Real:
    points, _, cols = moments.shape
    total = np.zeros(points * width + cols - width)
    shared = total[points * width :]
    port = cols - outgoing.shape[1]
    for i in range(points - 1, -1, -1):
        row = moments[i].T @ residual[i] + outgoing[i].T @ shared[port - width :]
        total[i * width : (i + 1) * width] = row[:width]
        shared[: port - width] += row[width:port]
        shared[port - width :] = row[port:]
    return total


def _r_factor(matrix: Real) -> Real:
    return np.asarray(np.linalg.qr(matrix, mode="r"))


def segment_factor(jac: SegmentJacobian, initial: Real) -> Real:
    """Return a compact square root with the same Gram as the dense sweep.

    Eliminate the free point columns backwards. Keep their square-root rows
    for stage two, where the joint singular spectrum is needed for its
    covariance floor. The trailing rows depend only on the shared parameters.
    Pass the same round-start jet (columns, population coordinates) as dense().
    """
    readout, local = jac.readout_size, jac.local_size
    incoming = jac.population_columns
    order = np.r_[
        np.arange(readout, readout + local),
        np.arange(readout),
        np.arange(incoming.start, jac.moments.shape[-1]),
    ]
    undo_order = np.argsort(order)
    kept = np.empty((len(jac.moments), local, len(order)))
    future = np.empty((0, readout + jac.outgoing.shape[1]))
    for i in range(len(jac.moments) - 1, -1, -1):
        carried = future[:, readout:] @ jac.outgoing[i]
        carried[:, :readout] += future[:, :readout]
        rows = np.vstack((jac.moments[i], carried))[:, order]
        factor = _r_factor(rows)
        kept[i] = factor[:local, undo_order]
        future = factor[local:, local:]
    root = future[:, readout:] @ initial.T
    root[:, :readout] += future[:, :readout]
    expanded = replace(jac, moments=kept).dense(initial)
    return np.vstack((expanded.reshape(-1, len(initial)), root))


def _scale_segments(jac: SegmentJacobian, residual: Real) -> _SweepStep:
    readout, width = jac.readout_size, jac.local_size
    port = jac.outgoing.shape[1]
    points = len(jac.moments)
    local_columns = slice(readout, readout + width)
    incoming = jac.population_columns
    # The squared norm of a point column includes its outgoing population's
    # effects on *all* future moments. The small observability Gram propagates
    # those contributions backwards without constructing the dense Jacobian.
    future = np.zeros((port, port))
    local_norms = np.empty((points, width))
    for i in range(points - 1, -1, -1):
        m, t = jac.moments[i], jac.outgoing[i]
        local = t[:, local_columns]
        local_norms[i] = np.sum(m[:, local_columns] ** 2, axis=0) + np.sum(
            local * (future @ local), axis=0
        )
        future = (
            m[:, incoming].T @ m[:, incoming]
            + t[:, incoming].T @ future @ t[:, incoming]
        )
    shared_norms = np.zeros(readout + port)
    population = np.eye(port, readout + port, k=readout)
    for m, t in zip(jac.moments, jac.outgoing, strict=True):
        contribution = m[:, incoming] @ population
        contribution[:, :readout] += m[:, :readout]
        shared_norms += np.sum(contribution**2, axis=0)
        population = t[:, incoming] @ population
        population[:, :readout] += t[:, :readout]
    scale = np.sqrt(np.maximum(np.r_[local_norms.ravel(), shared_norms], 0.01**2))
    scale_local = scale[: points * width].reshape(points, width)
    scale_readout = scale[points * width : points * width + readout]
    # Internal populations are unscaled in the recurrence. Only their round
    # start (a fitted parameter) is divided by its column scale at the root.
    segment_scale = np.column_stack(
        (
            scale_local,
            np.broadcast_to(scale_readout, (points, readout)),
            np.ones((points, port)),
        )
    )
    columns = np.r_[
        np.arange(readout, readout + width),
        np.arange(readout),
        np.arange(readout + width, jac.moments.shape[-1]),
    ]
    return _SweepStep(
        np.ascontiguousarray(jac.moments[:, :, columns] / segment_scale[:, None]),
        np.ascontiguousarray(jac.outgoing[:, :, columns] / segment_scale[:, None]),
        residual.reshape(jac.moments.shape[:2]),
        scale,
        width,
    )


@dataclass(frozen=True)
class _Constraints:
    """Normalized inequalities in scaled point-then-shared order."""

    normals: csr_array
    limits: Real
    owner: NDArray[np.intp]
    slices: tuple[slice, ...]

    def violated(self, step: Real) -> NDArray[np.intp]:
        tolerance = 1e-12 * max(1.0, float(np.linalg.norm(step)))
        return np.flatnonzero(self.normals @ step - self.limits > tolerance)

    def touching(self, step: Real) -> NDArray[np.intp]:
        """Return the faces that a feasible step lies on."""
        tolerance = 1e-12 * max(1.0, float(np.linalg.norm(step)))
        return np.flatnonzero(self.normals @ step - self.limits >= -tolerance)

    def shrink(self, step: Real) -> Real:
        """Shorten each block of a step just enough to satisfy its constraints."""
        motion = self.normals @ step
        outside = motion > self.limits
        fraction = np.ones(len(self.slices))
        np.minimum.at(
            fraction, self.owner[outside], self.limits[outside] / motion[outside]
        )
        widths = [section.stop - section.start for section in self.slices]
        return step * np.repeat(fraction, widths)

    def crossing(
        self, step: Real, direction: Real, active: list[int]
    ) -> tuple[float, int]:
        """Return the fraction of direction up to the first new face, and that face."""
        if not len(self.limits):
            return np.inf, -1
        motion = self.normals @ direction
        crossing = motion > 1e-12 * max(1.0, float(np.linalg.norm(direction)))
        crossing[active] = False
        slack = np.maximum(self.limits - self.normals @ step, 0)
        times = np.divide(
            slack, motion, out=np.full_like(slack, np.inf), where=crossing
        )
        blocker = int(np.argmin(times))
        return float(times[blocker]), blocker

    def face(self, block: int, active: list[int]) -> tuple[Real, Real]:
        section = self.slices[block]
        width = section.stop - section.start
        if not active:
            return np.zeros(width), np.eye(width)
        normals = self.normals[active, section].toarray()
        basis, triangle = np.linalg.qr(normals.T, mode="complete")
        fixed = len(active)
        offset = solve_triangular(
            triangle[:fixed].T, self.limits[active], lower=True, check_finite=False
        )
        return basis[:, :fixed] @ offset, basis[:, fixed:]

    def multipliers(self, gradient: Real, active: list[int]) -> Real:
        """Return one value per active face; a negative one should be released."""
        multipliers = np.empty(len(active))
        for block in np.unique(self.owner[active]):
            indices = np.flatnonzero(self.owner[active] == block)
            selected = [active[i] for i in indices]
            section = self.slices[block]
            normals = self.normals[selected, section].toarray()
            multipliers[indices] = np.linalg.lstsq(
                normals.T, -gradient[section], rcond=None
            )[0]
        return multipliers


@dataclass(frozen=True)
class _EliminatedPoint:
    # Local optimum at a supplied shared readout and incoming population.
    move: Real
    remaining: Real


def _eliminate(
    matrix: Real, origin: Real, tangent: Real, rcond: float
) -> _EliminatedPoint:
    width = len(origin)
    free = tangent.shape[1]
    joint = matrix[:, width:].copy()
    joint[:, -1] += matrix[:, :width] @ origin
    local = matrix[:, :width] @ tangent
    # Eliminate the free point coordinates before compressing the remaining
    # square root. SVD handles rank loss within this block, not a dense solve.
    if free:
        stacked = np.column_stack((local, joint))
        triangle = _r_factor(stacked)
        if len(triangle) < free:
            triangle = np.pad(triangle, ((0, free - len(triangle)), (0, 0)))
        top = triangle[:free, :free]
        inverse_condition, _ = _TRIANGULAR_RCOND(top)
        if inverse_condition > 16 * free * rcond:
            move = -solve_triangular(top, triangle[:free, free:], check_finite=False)
            remaining = triangle[free:, free:]
        else:
            u, s, vt = np.linalg.svd(local, full_matrices=False)
            keep = s > rcond * s[0]
            projected = u[:, keep].T @ joint
            move = -(vt[keep].T / s[keep]) @ projected
            remaining = _r_factor(joint - u[:, keep] @ projected)
    else:
        remaining = _r_factor(joint)
        move = np.empty((0, joint.shape[1]))
    response = tangent @ move
    response[:, -1] += origin
    return _EliminatedPoint(response, remaining)


class _SweepElimination:
    """Cache backward square-root messages up to the last changed active face."""

    def __init__(self, sweep: _SweepStep, damping: float, constraints: _Constraints):
        self.sweep = sweep
        self.constraints = constraints
        self.damping = np.sqrt(damping)
        self.active: list[int] = []
        self.faces: list[list[int]] = [[] for _ in constraints.slices]
        self.bases = [constraints.face(i, []) for i in range(len(self.faces))]
        # Compress fixed rows once per damping trial, not once per active face.
        rows = np.concatenate((sweep.moments, sweep.residual[..., None]), axis=-1)
        if damping:
            damped = self.damping * np.eye(sweep.width, rows.shape[-1])
            rows = np.concatenate(
                (rows, np.broadcast_to(damped, (len(rows), *damped.shape))), axis=1
            )
        self.moment_factors = _r_factor(rows)
        self.points: list[_EliminatedPoint] = [
            _EliminatedPoint(
                np.empty((0, 0)),
                np.empty((0, sweep.moments.shape[-1] - sweep.width + 1)),
            )
            for _ in range(len(sweep.moments) + 1)
        ]
        self.dirty = len(sweep.moments) - 1
        rows = sweep.residual.size + (sweep.scale.size if damping else 0)
        self.rcond = np.finfo(float).eps * max(rows, sweep.scale.size)

    def hold(self, faces: NDArray[np.intp]) -> None:
        """Make faces, given as constraint indices, the complete active set."""
        target = {int(face) for face in faces}
        for face in set(self.active) - target:
            self.change_face(face, add=False)
        for face in sorted(target - set(self.active)):
            self.change_face(face, add=True)

    def change_face(self, constraint: int, *, add: bool) -> None:
        block = int(self.constraints.owner[constraint])
        for faces in (self.active, self.faces[block]):
            if add:
                faces.append(constraint)
            else:
                faces.remove(constraint)
        self.bases[block] = self.constraints.face(block, self.faces[block])
        if block < len(self.sweep.moments):
            self.dirty = max(self.dirty, block)

    def _point_rows(self, i: int) -> Real:
        sweep, width = self.sweep, self.sweep.width
        future = self.points[i + 1].remaining
        port = sweep.outgoing.shape[1]
        split = sweep.moments.shape[-1] - port
        carried = future[:, split - width : -1] @ sweep.outgoing[i]
        carried[:, width:split] += future[:, : split - width]
        return np.vstack(
            (self.moment_factors[i], np.column_stack((carried, future[:, -1])))
        )

    def solve(self) -> Real:
        sweep, width = self.sweep, self.sweep.width
        # Backwards: express each future cost in the point's ending population,
        # substitute its exact linearized propagation, eliminate the local step.
        # The only columns reaching the root are the common readout and round
        # start. Substitution forwards then recovers the original coupled step.
        for i in range(self.dirty, -1, -1):
            origin, tangent = self.bases[i]
            self.points[i] = _eliminate(
                self._point_rows(i), origin, tangent, self.rcond
            )
        self.dirty = -1
        port = sweep.outgoing.shape[1]
        root = self.points[0].remaining.copy()
        if port:
            root[:, -port - 1 : -1] /= sweep.scale[-port:]
        shared_size = root.shape[1] - 1
        if self.damping:
            root = np.vstack(
                (root, self.damping * np.eye(shared_size, shared_size + 1))
            )
        origin, tangent = self.bases[-1]
        shared = _eliminate(root, origin, tangent, self.rcond).move[:, -1]
        coordinates = np.r_[np.zeros(width), shared, 1.0]
        if port:
            coordinates[-port - 1 : -1] /= sweep.scale[-port:]
        local = np.empty((len(sweep.moments), width))
        for i, point in enumerate(self.points[:-1]):
            local[i] = point.move @ coordinates[width:]
            coordinates[:width] = local[i]
            coordinates[-port - 1 : -1] = sweep.outgoing[i] @ coordinates[:-1]
        return np.r_[local.ravel(), shared]


def _constrained_step(
    sweep: _SweepStep, constraints: _Constraints, damping: float
) -> Real:
    """Return the damped least-squares step that satisfies the constraints.

    A face is wrong if the step violates it, or if it is held although
    releasing it would lower the cost. Correcting all wrong faces at once takes
    a few solves even when many points sit on a bound, but it can cycle. If
    five solves bring no new low in wrong faces, finish with a walk through
    feasible steps, which never raises the cost. Raise ArithmeticError if the
    faces still do not settle.
    """
    solver = _SweepElimination(sweep, damping, constraints)
    dual_tolerance = 1e-10 * max(
        1.0, float(np.linalg.norm(sweep.gradient(sweep.residual), np.inf))
    )

    def multipliers(step: Real) -> Real:
        gradient = sweep.gradient(sweep.residual + sweep.effect(step)) + damping * step
        return constraints.multipliers(gradient, solver.active)

    # The current point already lies on these faces; most stay active.
    solver.hold(constraints.touching(np.zeros_like(sweep.scale)))
    step = solver.solve()
    fewest, stalled = len(constraints.limits) + 1, 0
    while stalled < 5:
        held = np.array(solver.active, dtype=np.intp)
        violated = np.setdiff1d(constraints.violated(step), held)
        released = held[multipliers(step) < -dual_tolerance]
        wrong = len(violated) + len(released)
        if not wrong:
            return step
        stalled = 0 if wrong < fewest else stalled + 1
        fewest = min(fewest, wrong)
        solver.hold(np.r_[np.setdiff1d(held, released), violated])
        step = solver.solve()

    step = constraints.shrink(step)
    solver.hold(constraints.touching(step))
    for _ in range(3 * (step.size + len(constraints.limits)) + 20):
        optimum = solver.solve()
        direction = optimum - step
        fraction, blocker = constraints.crossing(step, direction, solver.active)
        if fraction < 1.0:
            step += fraction * direction
            solver.change_face(blocker, add=True)
            continue
        if not solver.active:
            return optimum
        forces = multipliers(optimum)
        release = int(np.argmin(forces))
        if forces[release] >= -dual_tolerance:
            return optimum
        step = optimum
        solver.change_face(solver.active[release], add=False)
    raise ArithmeticError("Constrained least-squares active set did not settle")


def feasible_start(x: Real, bounds: Box, sum_groups: tuple[slice, ...]) -> Real:
    """Return a copy of a feasible start whose group sums do not round above one.

    Pass the box bounds and sum groups of gauss_newton. Raise ValueError if x
    is outside the box or exceeds a group sum limit by more than one
    floating-point spacing at one per term.
    """
    if np.any((x < bounds[0]) | (x > bounds[1])):
        raise ValueError("Gauss–Newton start is outside the bounds")
    for group in sum_groups:
        row = x[group]
        if row.sum() > 1 + row.size * np.spacing(1.0):
            raise ValueError("Gauss–Newton start group sum exceeds one")
    return _feasible_point(x, bounds, sum_groups)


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


def _constraints(
    sweep: _SweepStep, x: Real, bounds: Box, sum_groups: tuple[slice, ...]
) -> _Constraints:
    scale = sweep.scale
    lo, hi = bounds
    upper = np.isfinite(hi)
    for group in sum_groups:
        # With nonnegative coordinates the group limit implies these box faces.
        upper[group] &= hi[group] < 1
    lo_cols, hi_cols = np.flatnonzero(np.isfinite(lo)), np.flatnonzero(upper)
    sizes = np.array([g.stop - g.start for g in sum_groups], dtype=np.intp)
    sum_cols = np.array(
        [col for g in sum_groups for col in range(g.start, g.stop)], dtype=np.intp
    )
    sum_ids = np.repeat(np.arange(len(sizes)), sizes)
    coefficients = 1 / scale[sum_cols]
    norm = np.sqrt(np.bincount(sum_ids, weights=coefficients**2, minlength=len(sizes)))
    slack = np.array([max(0.0, 1 - float(x[g].sum())) for g in sum_groups])
    limits = np.r_[
        ((x - lo) * scale)[lo_cols], ((hi - x) * scale)[hi_cols], slack / norm
    ]
    columns = np.r_[lo_cols, hi_cols, sum_cols]
    starts = np.r_[
        0, np.cumsum(np.r_[np.ones(len(lo_cols) + len(hi_cols), dtype=np.intp), sizes])
    ]
    values = np.r_[
        -np.ones(len(lo_cols)), np.ones(len(hi_cols)), coefficients / norm[sum_ids]
    ]
    normals = csr_array((values, columns, starts), shape=(len(limits), x.size))
    points, width = len(sweep.moments), sweep.width
    end = points * width
    blocks = (
        *[slice(i * width, (i + 1) * width) for i in range(points)],
        slice(end, x.size),
    )
    owners = np.r_[np.repeat(np.arange(points), width), np.full(x.size - end, points)]
    return _Constraints(normals, limits, owners[columns[starts[:-1]]], blocks)


def _point_order(jac: SegmentJacobian, columns: int) -> NDArray[np.intp]:
    readout = jac.readout_size
    end = readout + len(jac.moments) * jac.local_size
    return np.r_[np.arange(readout, end), np.arange(readout), np.arange(end, columns)]


@dataclass(frozen=True)
class _LinearFit:
    """Constrained step model, converting from and to the caller's coordinates."""

    sweep: _SweepStep
    constraints: _Constraints
    order: NDArray[np.intp]
    inverse: NDArray[np.intp]

    def step(self, damping: float) -> Real:
        scaled = _constrained_step(self.sweep, self.constraints, damping)
        return (scaled / self.sweep.scale)[self.inverse]

    def improvement(self, step: Real) -> float:
        return self.sweep.improvement(step[self.order] * self.sweep.scale)


def _linearize(
    jac: SegmentJacobian,
    residual: Real,
    x: Real,
    bounds: Box,
    sum_groups: tuple[slice, ...],
) -> _LinearFit:
    sweep = _scale_segments(jac, residual)
    order = _point_order(jac, x.size)
    inverse = np.argsort(order)
    groups = tuple(
        slice(int(inverse[g.start]), int(inverse[g.stop - 1]) + 1) for g in sum_groups
    )
    constraints = _constraints(
        sweep, x[order], (bounds[0][order], bounds[1][order]), groups
    )
    return _LinearFit(sweep, constraints, order, inverse)


def _criterion(residual: Real) -> float:
    j = float(residual @ residual)
    if not np.isfinite(j):
        raise ArithmeticError("Nonfinite weighted moment residual")
    return j


def gauss_newton(
    residual: Callable[[Real], Real],
    jacobian: Callable[[Real], SegmentJacobian],
    x: Real,
    bounds: Box,
    sum_groups: tuple[slice, ...],
) -> GaussNewtonFit:
    """Fit a fixed-weight criterion, damping according to actual/predicted improvement.

    Pass a compact segment Jacobian, finite starting coordinates, box bounds,
    and disjoint nonempty slices with zero lower bounds whose coordinate sums
    must not exceed one. Sum groups cannot span multiple parameter blocks.
    Raise ValueError for a start that feasible_start rejects. Stop below the
    constrained undamped criterion decrement, or retain the last point if no
    trial improves it or 500 residual evaluations are used. Numerical failures
    propagate.
    """
    x = feasible_start(x, bounds, sum_groups)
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
            trial = _feasible_point(x + model.step(damping), bounds, sum_groups)
            predicted = model.improvement(trial - x)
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
