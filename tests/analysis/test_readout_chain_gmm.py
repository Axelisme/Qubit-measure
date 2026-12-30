import numpy as np
import pytest
from scipy.optimize import lsq_linear
from zcu_tools.analysis.readout_chain._gmm import Real, gauss_newton, whitening
from zcu_tools.analysis.readout_chain._model import SegmentJacobian
from zcu_tools.analysis.readout_chain.stats import READOUT_CHAIN_STATISTICS


def _identity_jacobian(_: Real) -> SegmentJacobian:
    return SegmentJacobian(np.eye(2)[None], np.empty((1, 0, 2)), 2, 0)


def test_whitening_rejects_covariance_with_a_materially_negative_eigenvalue() -> None:
    covariance = np.eye(len(READOUT_CHAIN_STATISTICS))
    covariance[0, 1] = covariance[1, 0] = 2.0  # eigenvalues −1 and 3

    with pytest.raises(ArithmeticError, match="materially negative eigenvalue"):
        whitening(covariance[None])


@pytest.mark.parametrize(
    ("start", "reason"),
    [
        ([-0.125, 0.25], "outside the bounds"),
        ([1.125, 0.0], "outside the bounds"),
        ([0.625, 0.625], "sum exceeds one"),
    ],
)
def test_gauss_newton_rejects_infeasible_start(start: list[float], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        gauss_newton(
            lambda x: x - 0.25,
            _identity_jacobian,
            np.array(start),
            (np.zeros(2), np.ones(2)),
            (slice(0, 2),),
        )


def test_gauss_newton_repairs_roundoff_at_sum_face() -> None:
    def residual(x: Real) -> Real:
        assert x.sum() <= 1
        return x - np.array([0.75, 0.25])

    result = gauss_newton(
        residual,
        _identity_jacobian,
        np.array([0.75, np.nextafter(1.0, 2.0) - 0.75]),
        (np.zeros(2), np.ones(2)),
        (slice(0, 2),),
    )

    assert result.converged
    np.testing.assert_allclose(result.x, [0.75, 0.25], atol=4e-16, rtol=0)


def test_gauss_newton_finds_known_solution_with_most_points_on_constraints() -> None:
    points = 60
    rng = np.random.default_rng(7)
    segments = SegmentJacobian(
        rng.normal(size=(points, 5, 4)), np.empty((points, 0, 4)), 2, 2
    )
    matrix = segments.dense(np.empty((2 + 2 * points, 0))).reshape(5 * points, -1)
    # Every third point lies on a zero bound, every third on the sum limit.
    solution = np.tile([0.0, 0.3, 0.4, 0.6, 0.2, 0.3], points // 3)
    gradient = np.tile([1.0, 0.0, -1.0, -1.0, 0.0, 0.0], points // 3) * 1e-3
    expected = np.r_[0.5, -0.5, solution]
    # This residual makes the optimality conditions hold exactly at expected.
    offset = np.linalg.pinv(matrix.T) @ np.r_[0.0, 0.0, gradient]
    target = matrix @ expected - offset

    result = gauss_newton(
        lambda x: matrix @ x - target,
        lambda _: segments,
        np.r_[0.0, 0.0, np.full(2 * points, 0.25)],
        (
            np.r_[-np.inf, -np.inf, np.zeros(2 * points)],
            np.r_[np.inf, np.inf, np.ones(2 * points)],
        ),
        tuple(slice(2 + 2 * i, 4 + 2 * i) for i in range(points)),
    )

    assert result.converged
    np.testing.assert_allclose(result.x, expected, atol=1e-5, rtol=0)


def test_gauss_newton_settles_when_grouped_bound_changes_cycle() -> None:
    # Correcting all wrong bounds at once alternates between sets on this problem.
    matrix = np.array([[2.0, -1.0, 3.0], [1.0, -2.0, 0.0], [1.0, -1.0, 2.0]])
    target = np.array([1.0, 2.0, -1.0])
    segments = SegmentJacobian(matrix[None], np.empty((1, 0, 3)), 0, 3)

    result = gauss_newton(
        lambda x: matrix @ x - target,
        lambda _: segments,
        np.ones(3),
        (np.zeros(3), np.full(3, np.inf)),
        (),
    )

    independent = lsq_linear(matrix, target, (0, np.inf), method="bvls")
    assert result.converged
    np.testing.assert_allclose(result.x, independent.x, atol=1e-3, rtol=0)
