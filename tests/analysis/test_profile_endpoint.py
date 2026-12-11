import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis._profile_endpoint import (
    EndpointEvaluationError,
    EndpointProblem,
    solve_endpoint,
)

Vector = NDArray[np.float64]


@pytest.mark.parametrize("direction", [-1, 1])
def test_linear_residual_matches_ellipsoid_endpoint(direction):
    jac = np.array([[2.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
    center = np.array([0.4, -0.2])
    offset = np.array([0.0, 0.0, 2.0])
    grad = np.array([1.0, -2.0])

    def residual(x: Vector) -> Vector:
        return jac @ (x - center) + offset

    problem = EndpointProblem(
        residual=residual,
        jacobian=lambda x, r: jac,
        value=lambda x: float(grad @ x),
        gradient=lambda x: grad,
        bounds=(np.full(2, -10.0), np.full(2, 10.0)),
        j_min=4.0,
    )
    result = solve_endpoint(problem, center, delta=1.0, direction=direction)

    # Independent closed form for the unconstrained ellipsoid.
    width = np.sqrt(grad @ np.linalg.solve(jac.T @ jac, grad))
    assert result.status == "converged"
    assert result.value == pytest.approx(float(grad @ center) + direction * width)
    assert result.mu == pytest.approx(width / 2)
    assert result.mu is not None
    r = residual(result.x)
    assert abs(r @ r - problem.j_min - 1.0) <= 0.001
    # Even the full box offers no more gain; a trust frame cannot offer more.
    remaining_gain = width - direction * float(grad @ (result.x - center))
    assert remaining_gain / result.mu <= 5e-4

    continued = solve_endpoint(problem, result.x, delta=2.71, direction=direction)

    assert continued.status == "converged"
    assert continued.value == pytest.approx(
        float(grad @ center) + direction * width * np.sqrt(2.71)
    )


def test_parameter_boundary_is_open_even_when_it_coincides_with_the_criterion_cap():
    problem = EndpointProblem(
        residual=lambda x: x,
        jacobian=lambda x, r: np.eye(1),
        value=lambda x: float(x[0]),
        gradient=lambda x: np.ones(1),
        bounds=(np.array([-2.0]), np.array([0.25])),
        j_min=0.0,
    )

    result = solve_endpoint(problem, np.zeros(1), delta=0.25**2, direction=1)

    assert result.status == "open"
    np.testing.assert_allclose(result.x, [0.25])
    assert result.value == pytest.approx(0.25)
    assert result.mu == 0.0


def test_closed_endpoint_with_a_binding_parameter_and_criterion_cap():
    jac = np.array([[-5.0, -5.0], [-5.0, -2.0]])
    target = np.array([0.9, 1.2])
    residual_at_target = jac @ target
    # At the known solution, the objective gradient is half the criterion
    # gradient plus a positive outward normal to the binding parameter bound.
    grad = jac.T @ residual_at_target + np.array([15.0, 0.0])
    problem = EndpointProblem(
        residual=lambda x: jac @ x,
        jacobian=lambda x, r: jac,
        value=lambda x: float(grad @ x),
        gradient=lambda x: grad,
        bounds=(np.array([-1.0, -2.0]), np.array([0.9, 3.0])),
        j_min=0.0,
    )
    result = solve_endpoint(
        problem,
        np.zeros(2),
        delta=float(residual_at_target @ residual_at_target),
        direction=1,
    )

    assert result.status == "converged"
    np.testing.assert_allclose(result.x, target, atol=1e-12)
    assert result.mu == pytest.approx(0.5)


def test_scaled_box_solution_is_open_at_the_parameter_boundary():
    jac = np.diag([1.0, 0.7])
    upper = np.array([1.0, 0.1])
    problem = EndpointProblem(
        residual=lambda x: jac @ x,
        jacobian=lambda x, r: jac,
        value=lambda x: float(x.sum()),
        gradient=lambda x: np.ones(2),
        bounds=(np.full(2, -2.0), upper),
        j_min=0.0,
    )

    result = solve_endpoint(problem, np.zeros(2), delta=100.0, direction=1)

    assert result.status == "open"
    assert result.mu == 0.0
    np.testing.assert_array_equal(result.x, upper)


def test_feasible_trial_that_reaches_search_end_is_open_without_trial_jacobian():
    jacobian_points: list[float] = []

    def jacobian(x: Vector, r: Vector) -> Vector:
        jacobian_points.append(float(x[0]))
        return np.eye(1)

    problem = EndpointProblem(
        residual=lambda x: x,
        jacobian=jacobian,
        value=lambda x: float(x[0]),
        gradient=lambda x: np.ones(1),
        bounds=(np.array([-2.0]), np.array([2.0])),
        j_min=0.0,
    )
    result = solve_endpoint(
        problem, np.zeros(1), delta=1.0, direction=-1, search_end=-0.75
    )

    assert result.status == "open"
    assert result.value <= -0.75
    assert result.x @ result.x <= 1.001
    assert result.mu is None
    assert jacobian_points == [0.0]


def _expect_numerical_failure(problem: EndpointProblem, start: Vector, reason: str):
    result = solve_endpoint(problem, start, delta=1.0, direction=1)
    assert result.status == "numerical_failure"
    assert result.reason == reason


def test_rejected_trials_shrink_to_frame_limit_without_evaluating_jacobians():
    trial_points: list[float] = []
    jacobian_points: list[float] = []

    def residual(x: Vector) -> Vector:
        trial_points.append(float(x[0]))
        return x

    def jacobian(x: Vector, r: Vector) -> Vector:
        jacobian_points.append(float(x[0]))
        return np.eye(1)

    problem = EndpointProblem(
        residual=residual,
        jacobian=jacobian,
        value=lambda x: float(x[0] - 1e15 * x[0] ** 2),
        gradient=lambda x: 1 - 2e15 * x,
        bounds=(np.array([-2.0]), np.array([2.0])),
        j_min=0.0,
    )
    _expect_numerical_failure(problem, np.zeros(1), "frame_underflow")

    assert jacobian_points == [0.0]
    assert trial_points[0] == 0.0
    assert len(trial_points[1:]) == len(set(trial_points[1:]))
    assert 1e-12 <= min(trial_points[1:]) <= 4e-12


def test_numerical_failure_after_sixty_accepted_steps():
    trial_points: list[Vector] = []

    def residual(x: Vector) -> Vector:
        trial_points.append(x)
        return x

    # On the unit circle this objective improves by rotating counterclockwise.
    # The steep radial term makes each successful linearized step rotate only
    # atan(0.04), and the full-box gain stays above the stationarity tolerance.
    def value(x: Vector) -> float:
        return float(0.5 * (x @ x) + 0.04 * np.arctan2(x[1], x[0]))

    def gradient(x: Vector) -> Vector:
        return x + 0.04 * np.array([-x[1], x[0]]) / (x @ x)

    problem = EndpointProblem(
        residual=residual,
        jacobian=lambda x, r: np.eye(2),
        value=value,
        gradient=gradient,
        bounds=(np.full(2, -2.0), np.full(2, 2.0)),
        j_min=0.0,
    )
    _expect_numerical_failure(problem, np.array([1.0, 0.0]), "accepted_step_limit")

    angles = np.arctan2(np.array(trial_points)[:, 1], np.array(trial_points)[:, 0])
    assert angles.size == 61
    assert np.all(np.diff(angles) > 0)


def test_boxed_gauss_newton_step_restores_feasibility():
    jacobian_points: list[float] = []

    def residual(x: Vector) -> Vector:
        return x + 0.35 * (3 * x**2 - 2 * x**3)

    def jacobian(x: Vector, r: Vector) -> Vector:
        jacobian_points.append(float(x[0]))
        return np.diag(1 + 0.35 * (6 * x - 6 * x**2))

    problem = EndpointProblem(
        residual=residual,
        jacobian=jacobian,
        value=lambda x: float(x[0]),
        gradient=lambda x: np.ones(1),
        bounds=(np.array([-0.5]), np.array([1.25])),
        j_min=0.0,
    )
    result = solve_endpoint(problem, np.zeros(1), delta=1.0, direction=1)

    # The first trial overshoots (r(1) = 1.35) but improves merit enough to
    # move there and shrink the frame to 0.25. Its linear residual on that
    # frame cannot get below 1.10; the boxed least-squares step moves to 0.75.
    assert jacobian_points[:3] == pytest.approx([0.0, 1.0, 0.75])
    assert result.status == "converged"
    r = residual(result.x)
    assert abs(r @ r - 1.0) <= 0.001
    assert result.value == pytest.approx(0.7178295, abs=0.001)


def test_report_undefined_objective_derivative_as_numerical_failure():
    def gradient(x: Vector) -> Vector:
        raise EndpointEvaluationError("objective branch is degenerate")

    problem = EndpointProblem(
        residual=lambda x: x,
        jacobian=lambda x, r: np.eye(1),
        value=lambda x: float(x[0]),
        gradient=gradient,
        bounds=(np.array([-2.0]), np.array([2.0])),
        j_min=0.0,
    )
    result = solve_endpoint(problem, np.zeros(1), delta=1.0, direction=1)

    assert result.status == "numerical_failure"
    assert result.reason == "evaluation_failure"
    assert result.detail == "objective branch is degenerate"


def test_unsolvable_quadratic_model_reports_numerical_failure():
    jac = np.diag([1.0, 0.0])
    problem = EndpointProblem(
        residual=lambda x: jac @ x,
        jacobian=lambda x, r: jac,
        value=lambda x: float(x.sum()),
        gradient=lambda x: np.ones(2),
        bounds=(np.full(2, -2.0), np.full(2, 2.0)),
        j_min=0.0,
    )
    result = solve_endpoint(problem, np.zeros(2), delta=1.0, direction=1)

    assert result.status == "numerical_failure"
    assert result.reason == "frame_underflow"
    assert result.detail == "rank-deficient Gauss–Newton metric"
