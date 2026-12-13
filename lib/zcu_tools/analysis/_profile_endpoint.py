"""Criterion-difference endpoint search with a scaled trust-region box."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ._profile_subproblem import Box, LinearModel, Step, Vector, solve_step

CRITERION_TOL = 0.001
_GAIN_TOL = 5e-4
_STEP_LIMIT = 60
_MIN_FRAME = 1e-12


class EndpointEvaluationError(ArithmeticError):
    """Signal a known numerical failure in a callback, such as an undefined derivative."""


@dataclass(frozen=True)
class EndpointProblem:
    """Fixed-weight least-squares criterion and the quantity to profile.

    residual(x): whitened residual vector, whose squared norm is J(x).
    jacobian(x, r): derivative of residual at x, with r already computed there.
    value(x): scalar quantity g(x).
    gradient(x): derivative of g at x.
    bounds: finite (lower, upper) parameter vectors with lower < upper.
    j_min: finite, nonnegative minimum of J used to define the criterion cap.
    reaches_search_end(x, direction): optional caller-defined search edge for
    a feasible x, used in addition to any scalar search_end.
    observe_criterion(x, j): optional observer of each finite criterion evaluation,
    including trials the search rejects.
    Treat supplied arrays as read-only. The residual, Jacobian and gradient
    have shapes (m,), (m, n) and (n,) for n parameters and m residual entries.
    Raise EndpointEvaluationError for a known numerical failure in a callback.
    """

    residual: Callable[[Vector], Vector]
    jacobian: Callable[[Vector, Vector], Vector]
    value: Callable[[Vector], float]
    gradient: Callable[[Vector], Vector]
    bounds: Box
    j_min: float
    reaches_search_end: Callable[[Vector, Literal[-1, 1]], bool] | None = None
    observe_criterion: Callable[[Vector, float], None] | None = None


@dataclass(frozen=True)
class Endpoint:
    """Endpoint with parameter vector x, objective value g(x), and multiplier μ.

    Status is "converged" at a closed endpoint or "open" at a box extremum or
    search end. The multiplier is positive for "converged", zero at a box
    extremum, and not evaluated (None) at a caller-specified search end.
    """

    x: Vector
    value: float
    mu: float | None
    status: Literal["converged", "open"] = "converged"


@dataclass(frozen=True)
class EndpointFailure:
    """Numerical failure without a usable endpoint.

    reason identifies the accepted-step limit, frame floor, or a callback
    evaluation failure. detail carries a diagnostic when available.
    """

    reason: Literal["accepted_step_limit", "frame_underflow", "evaluation_failure"]
    detail: str | None = None
    status: Literal["numerical_failure"] = "numerical_failure"


@dataclass(frozen=True)
class _Point:
    """Current or trial parameters and their actual (not linearized) evaluations."""

    x: Vector
    residual: Vector
    value: float
    excess: float


def _evaluate(problem: EndpointProblem, x: Vector, delta: float) -> _Point:
    residual = problem.residual(x)
    if residual.ndim != 1 or residual.size == 0:
        raise ValueError("residual(x) must return a nonempty vector")
    with np.errstate(over="ignore", invalid="ignore"):
        j = float(residual @ residual)
        excess = j - problem.j_min - delta
    if not np.isfinite(excess):
        raise EndpointEvaluationError("non-finite criterion")
    if problem.observe_criterion is not None:
        problem.observe_criterion(x, j)
    value = problem.value(x)
    if not np.isfinite(value):
        raise EndpointEvaluationError("non-finite objective")
    return _Point(x, residual, value, excess)


def _at_search_end(
    problem: EndpointProblem,
    point: _Point,
    direction: Literal[-1, 1],
    search_end: float | None,
) -> bool:
    if point.excess > CRITERION_TOL:
        return False
    return (search_end is not None and direction * (point.value - search_end) >= 0) or (
        problem.reaches_search_end is not None
        and problem.reaches_search_end(point.x, direction)
    )


def _linearize(
    problem: EndpointProblem, point: _Point, direction: Literal[-1, 1]
) -> tuple[LinearModel, Vector]:
    jac = problem.jacobian(point.x, point.residual)
    gradient = problem.gradient(point.x)
    if (
        jac.shape != (point.residual.size, point.x.size)
        or gradient.shape != point.x.shape
    ):
        raise ValueError("Jacobian or objective gradient has the wrong shape")
    with np.errstate(over="ignore", invalid="ignore"):
        scale = np.maximum(np.linalg.norm(jac, axis=0), 0.01)
        gradient = direction * gradient / scale
    if not all(np.all(np.isfinite(array)) for array in (scale, gradient)):
        raise EndpointEvaluationError("non-finite Jacobian scale or objective gradient")
    # Preserve r and A inner products while making the working-face QR small.
    try:
        packed = np.asarray(
            np.linalg.qr(np.column_stack((jac / scale, point.residual)), mode="r")
        )
    except np.linalg.LinAlgError as exc:
        raise EndpointEvaluationError("Jacobian QR factorization failed") from exc
    return LinearModel(packed[:, :-1], packed[:, -1], gradient), scale


def _frame_box(bounds: Box, frame: float | None) -> Box:
    lo, hi = bounds
    return (
        (np.maximum(lo, -frame), np.minimum(hi, frame)) if frame is not None else bounds
    )


def _is_box_stationary(point: _Point, model: LinearModel, box: Box) -> bool:
    """Certify zero multiplier against the parameter box, not the trust frame."""
    if point.excess > CRITERION_TOL:
        return False
    lo, hi = box
    improving_distance = np.where(model.gradient > 0, hi, -lo)
    return bool(np.all((model.gradient == 0) | (improving_distance == 0)))


def _is_closed(point: _Point, step: Step, model: LinearModel, box: Box) -> bool:
    if (
        step.mu is None
        or step.mu <= 0
        or abs(point.excess) > CRITERION_TOL
        or step.gain / step.mu > _GAIN_TOL
    ):
        return False
    # If the current point is just over the cap, enlarge the certificate's
    # ellipsoid to make d=0 feasible.
    try:
        unframed = solve_step(model, max(0.0, -point.excess), box)
    except np.linalg.LinAlgError:
        return False
    return (
        unframed.mu is not None
        and unframed.mu > 0
        and unframed.gain / unframed.mu <= _GAIN_TOL
    )


def _trial_parameters(
    x: Vector, d: Vector, scale: Vector, box: Box, bounds: Box
) -> Vector:
    """Preserve exact parameter limits when the scaled step hits a bound."""
    lo, hi = bounds
    box_lo, box_hi = box
    trial = np.clip(x + d / scale, lo, hi)
    return np.where(d == box_lo, lo, np.where(d == box_hi, hi, trial))


def _reduction_ratio(
    current: _Point,
    trial: _Point,
    step: Step,
    direction: Literal[-1, 1],
    penalty: float,
) -> float:
    violation = max(0.0, current.excess)
    predicted = step.gain + penalty * (
        violation - max(0.0, current.excess + step.delta_j)
    )
    actual = direction * (trial.value - current.value) + penalty * (
        violation - max(0.0, trial.excess)
    )
    return actual / predicted if predicted > 0 else -np.inf


def _next_frame(frame: float | None, step: Step, ratio: float) -> float:
    length = float(np.max(abs(step.d)))
    radius = max(length, _MIN_FRAME) if frame is None else frame
    if ratio < 0.25:
        return radius / 4
    if ratio > 0.75 and length >= radius * (1 - 64 * np.finfo(np.float64).eps):
        return radius * 2
    return radius


def _search(
    problem: EndpointProblem,
    start: Vector,
    delta: float,
    direction: Literal[-1, 1],
    search_end: float | None,
) -> Endpoint | EndpointFailure:
    point = _evaluate(problem, start.copy(), delta)
    if _at_search_end(problem, point, direction, search_end):
        return Endpoint(point.x, point.value, None, "open")
    model, scale = _linearize(problem, point, direction)
    lower, upper = problem.bounds
    frame = None
    penalty = 0.0
    accepted = 0
    model_error = None
    while accepted < _STEP_LIMIT and (frame is None or frame >= _MIN_FRAME):
        box = (lower - point.x) * scale, (upper - point.x) * scale
        if _is_box_stationary(point, model, box):
            return Endpoint(point.x, point.value, 0.0, "open")
        try:
            step = solve_step(model, -point.excess, _frame_box(box, frame))
        except np.linalg.LinAlgError as exc:
            model_error = str(exc)
            # If the first model failed, use the whole box as the starting frame.
            frame = (
                max(float(np.max(abs(edge))) for edge in box)
                if frame is None
                else frame
            ) / 4
            continue
        model_error = None
        if _is_closed(point, step, model, box):
            return Endpoint(point.x, point.value, step.mu)
        if step.mu is not None:
            penalty = max(penalty, 2 * step.mu)
        x_trial = _trial_parameters(point.x, step.d, scale, box, problem.bounds)
        trial = _evaluate(problem, x_trial, delta)
        if _at_search_end(problem, trial, direction, search_end):
            return Endpoint(trial.x, trial.value, None, "open")
        ratio = _reduction_ratio(point, trial, step, direction, penalty)
        frame = _next_frame(frame, step, ratio)
        if ratio > 0.001:
            point = trial
            model, scale = _linearize(problem, point, direction)
            accepted += 1
    reason = "accepted_step_limit" if accepted == _STEP_LIMIT else "frame_underflow"
    return EndpointFailure(reason, model_error)


def _validate_request(
    problem: EndpointProblem, start: Vector, delta: float, direction: int
) -> None:
    if not (
        np.isfinite(problem.j_min)
        and problem.j_min >= 0
        and np.isfinite(delta)
        and delta > 0
    ):
        raise ValueError(
            "j_min must be finite and nonnegative; delta must be finite and positive"
        )
    lo, hi = problem.bounds
    if (
        start.ndim != 1
        or not start.size
        or start.shape != lo.shape
        or start.shape != hi.shape
    ):
        raise ValueError(
            "start and parameter bounds must have the same nonempty vector shape"
        )
    if not all(np.all(np.isfinite(array)) for array in (start, lo, hi)):
        raise ValueError("start and parameter bounds must be finite")
    if np.any(lo >= hi) or np.any(start < lo) or np.any(start > hi):
        raise ValueError("start must lie within ordered lower and upper bounds")
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or 1")


def solve_endpoint(
    problem: EndpointProblem,
    start: Vector,
    *,
    delta: float,
    direction: Literal[-1, 1],
    search_end: float | None = None,
) -> Endpoint | EndpointFailure:
    """Find one endpoint of g inside the criterion cap J ≤ j_min + delta.

    Use the fitted parameters or an endpoint from a smaller, positive delta as
    start. Use direction −1 for the minimum or +1 for the maximum. Optionally
    provide a finite search_end in g units: a feasible point that reaches or
    passes it establishes an open endpoint without finding the extremum.
    Inputs are not modified. Invalid inputs or callback shapes raise ValueError.
    Known evaluation failures and search limits return EndpointFailure.
    """
    _validate_request(problem, start, delta, direction)
    if search_end is not None and not np.isfinite(search_end):
        raise ValueError("search_end must be finite")
    try:
        return _search(problem, start, delta, direction, search_end)
    except EndpointEvaluationError as exc:
        return EndpointFailure("evaluation_failure", str(exc))
