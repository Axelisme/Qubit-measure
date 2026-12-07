"""Worked examples of the readout limits with synthetic model inputs only."""

import numpy as np
from zcu_tools.simulators.readout_limits import (
    critical_photon_numbers,
    steady_state_photons,
)


def test_critical_photons_use_both_signs_and_skip_uncoupled_levels():
    # A 3 GHz link at 2 GHz has a nearest sideband 1 GHz away and
    # 0.5 GHz effective coupling. The 2 GHz link is exactly resonant.
    result = critical_photon_numbers(
        np.array([0.0, 3.0, 5.0, 8.0]),
        np.array(
            [
                [9, -0.5j, 0, 0],
                [0.5j, 9, -0.1j, 0],
                [0, 0.1j, 9, 0],
                [0, 0, 0, 9],
            ]
        ),
        2.0,
        1.0,
    )
    np.testing.assert_array_equal(result.photons, [1.0, 0.0, 0.0, np.inf])
    np.testing.assert_array_equal(result.neighbors, [1, 2, 1, -1])


def test_steady_state_photons_use_dressed_detuning_and_the_external_port():
    # κ=2/ns, κ_ext=1/ns, |A|=2 sqrt(photons/ns). An angular
    # detuning of 1 rad/ns doubles the resonant denominator.
    result = steady_state_photons(0.0, -2j, np.array([0.0, 1 / (2 * np.pi)]), 1.0, 1.0)
    np.testing.assert_allclose(result, [2.0, 1.0])
    no_coupling = steady_state_photons(7.0, 20.0, 7.0, 0.0, 0.0)
    np.testing.assert_array_equal(no_coupling, 0.0)
