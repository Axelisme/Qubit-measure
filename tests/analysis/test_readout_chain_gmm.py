import numpy as np
import pytest
from zcu_tools.analysis._readout_chain_gmm import Real, gauss_newton, whitening
from zcu_tools.analysis._readout_chain_model import SegmentJacobian
from zcu_tools.analysis.readout_chain_stats import READOUT_CHAIN_STATISTICS


def _identity_jacobian(_: Real) -> SegmentJacobian:
    return SegmentJacobian(np.eye(2)[None], np.empty((1, 0, 2)), 2, 0)


def test_whitening_rejects_covariance_with_a_materially_negative_eigenvalue() -> None:
    covariance = np.eye(READOUT_CHAIN_STATISTICS)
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
