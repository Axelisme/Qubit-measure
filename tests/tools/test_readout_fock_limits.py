import pytest

from tools.readout_fock_limits import Deviation, find_crossing


def test_first_crossing_interpolates_each_metric_before_choosing_winner():
    points = [
        Deviation(2.0, 0.03, -0.04, 0.01),
        Deviation(6.0, 0.12, -0.16, 0.08),
    ]

    crossing = find_crossing(points)

    assert crossing is not None
    assert crossing.metric == "dephasing"
    assert crossing.photons == pytest.approx(4.0)
