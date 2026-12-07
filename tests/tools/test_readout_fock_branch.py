import numpy as np
import pytest

from tools._readout_fock_branch import stationary_pointer


def test_resonant_linear_fock_branch_has_known_steady_pointer():
    pointer = stationary_pointer(np.zeros(12), drive_per_ns=0.005, kappa_per_ns=0.02)

    assert pointer == pytest.approx(0.5 + 0j, abs=1e-8)
