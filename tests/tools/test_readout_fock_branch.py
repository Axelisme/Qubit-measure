import numpy as np
import pytest

from tools._readout_fock_branch import dressed_ladders, stationary_pointer

pytestmark = pytest.mark.sim


def test_vacuum_pull_contains_rotating_and_counter_rotating_terms():
    energies = np.array([0.0, 2.5, 4.8])
    coupling = np.array([[0, 0.001j, 0], [-0.001j, 0, 0], [0, 0, 0]])
    ladders = dressed_ladders(energies, coupling, 1.0, 8)

    ground_vacuum = ladders.energies_ghz[0, 1] - ladders.energies_ghz[0, 0]
    excited_vacuum = ladders.energies_ghz[1, 1] - ladders.energies_ghz[1, 0]

    # Second-order Rabi pull, including the 3.5 GHz sum denominator.
    assert ground_vacuum == pytest.approx(0.999999047619, abs=5e-11)
    assert excited_vacuum == pytest.approx(1.000000952381, abs=5e-11)


def test_resonant_linear_fock_branch_has_known_steady_pointer():
    pointer = stationary_pointer(np.zeros(12), drive_per_ns=0.005, kappa_per_ns=0.02)

    assert pointer == pytest.approx(0.5 + 0j, abs=1e-8)
