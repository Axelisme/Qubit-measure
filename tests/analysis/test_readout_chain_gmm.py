import numpy as np
import pytest
from zcu_tools.analysis._readout_chain_gmm import whitening
from zcu_tools.analysis.readout_chain_stats import READOUT_CHAIN_STATISTICS


def test_whitening_rejects_covariance_with_a_materially_negative_eigenvalue() -> None:
    covariance = np.eye(READOUT_CHAIN_STATISTICS)
    covariance[0, 1] = covariance[1, 0] = 2.0  # eigenvalues −1 and 3

    with pytest.raises(ArithmeticError, match="materially negative eigenvalue"):
        whitening(covariance[None])
