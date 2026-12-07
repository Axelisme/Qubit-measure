"""Worked examples of the readout limits with synthetic model inputs only."""

import numpy as np
from zcu_tools.simulators.readout_limits import critical_photon_numbers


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
