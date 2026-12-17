"""Control onset queries use absolute support and the requested DC flux."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from zcu_tools.simulate.evolution import (
    DriveTrack,
    EnvelopeSpec,
    FluxSchedule,
    FluxWaveform,
    TimelineBatch,
    first_control_ns,
)


def test_first_microwave_control_in_each_points_readout_interval():
    track = DriveTrack(
        "d",
        np.array([6.0, 12, 6, 10, 18]),
        np.array([6.0, 2, 0, 5, 2]),
        np.ones(5),
        np.zeros(5),
        np.zeros(5),
        (EnvelopeSpec("constant"),),
        np.zeros(5, dtype=np.int64),
        np.array([True, True, True, False, True]),
    )
    flux = FluxSchedule(np.arange(6), np.zeros(5), np.zeros((5, 1), dtype=np.int64))
    batch = TimelineBatch(np.arange(5), (track,), flux, np.full(5, 20.0))
    assert_array_equal(
        first_control_ns(
            batch,
            np.array([10.0, 10, 11, 10, 10]),
            np.array([18.0, 17, 16, 15, 18]),
            dc_flux=np.array([0.3]),
        ),
        [10, 12, 16, 15, 18],
    )


@pytest.mark.parametrize("bounds", [(np.array([1.0]), 2.0), (1.0, np.array([2.0]))])
def test_first_control_rejects_single_element_vector_for_two_points(bounds):
    flux = FluxSchedule(np.arange(3), np.zeros(2), np.zeros((2, 1), dtype=np.int64))
    batch = TimelineBatch(np.arange(2), (), flux, np.full(2, 3.0))

    with pytest.raises(ValueError, match=r"scalar or shape \(2,\)"):
        first_control_ns(batch, *bounds, dc_flux=np.array([0.0]))


def test_flux_control_uses_held_levels_and_interpolated_departure_from_dc():
    flux = FluxSchedule(
        np.array([0, 2, 3, 4, 5]),
        np.array([0.0, 12, 0, 0, 0]),
        np.array([[0], [1], [0], [0], [0]]),
    )
    waveform = FluxWaveform(
        np.array([0, 1, 4, 7, 10]),
        np.array([0.0, 0, 13, 15, 0, 12, 16, 0, 8, 12]),
        np.array(
            [[0.3], [0.3], [0.3], [0.31], [0.31], [0.31], [0.3], [0.3], [0.31], [0.3]]
        ),
    )
    batch = TimelineBatch(np.arange(4), (), flux, np.full(4, 20.0), waveform)
    assert_array_equal(
        first_control_ns(batch, 10.0, 18.0, dc_flux=np.array([0.3])), [12, 13, 10, 10]
    )
