import pytest

from tools import readout_fock_limits
from tools.readout_fock_limits import (
    Crossing,
    CutoffComparison,
    Deviation,
    assess_ratios,
    compare_cutoffs,
    find_crossing,
)


def test_response_deviation_keeps_signed_pull_and_distinguishes_iq_from_dephasing():
    fock = readout_fock_limits.Response(pull_ghz=-0.12, iq=0.9)
    dispersive = readout_fock_limits.Response(pull_ghz=-0.10, iq=1.0)

    point = readout_fock_limits.response_deviation(4.0, fock, dispersive)

    assert point.photons == 4.0
    assert point.pull == pytest.approx(0.20)
    assert point.iq == pytest.approx(-0.10)
    assert point.dephasing == pytest.approx(-0.19)


def test_first_crossing_interpolates_each_metric_before_choosing_winner():
    points = [
        Deviation(2.0, 0.03, -0.04, 0.01),
        Deviation(6.0, 0.12, -0.16, 0.08),
    ]

    crossing = find_crossing(points)

    assert crossing is not None
    assert crossing.metric == "dephasing"
    assert crossing.photons == pytest.approx(4.0)


def test_crossing_interpolates_signed_deviation_when_it_changes_sign():
    points = [Deviation(1.0, -0.05, 0.0, 0.0), Deviation(3.0, 0.15, 0.0, 0.0)]

    crossing = find_crossing(points)

    assert crossing is not None
    assert crossing.photons == pytest.approx(2.5)


def test_cutoff_comparison_requires_a_bracket_and_five_percent_agreement():
    doubled = Crossing(4.0, "iq", bracket_low_photons=3.5)
    accepted = compare_cutoffs(Crossing(4.16, "iq", 3.5), doubled, 20.0)
    shifted = compare_cutoffs(Crossing(4.24, "iq", 3.5), doubled, 20.0)
    left_censored = compare_cutoffs(Crossing(4.0, "iq"), doubled, 20.0)

    assert accepted.ratio == pytest.approx(0.2)
    assert accepted.fractional_change == pytest.approx(0.04)
    assert accepted.converged
    assert not shifted.converged
    assert not left_censored.converged


def test_cutoff_change_of_exactly_five_percent_does_not_converge():
    smaller = Crossing(95.0, "iq", bracket_low_photons=94.0)
    larger = Crossing(100.0, "iq", bracket_low_photons=99.0)

    assert not compare_cutoffs(smaller, larger, 450.0).converged


def test_environment_ratio_uses_minimum_only_if_complete_and_consistent():
    low = CutoffComparison(0.1, 0.0, True)
    boundary = CutoffComparison(0.2, 0.0, True)
    high = CutoffComparison(0.201, 0.0, True)
    missing = CutoffComparison(None, None, False)

    complete = assess_ratios([low, boundary], expected_rows=2)
    incomplete = assess_ratios([low, boundary, missing], expected_rows=3)
    disproved = assess_ratios([low, high], expected_rows=3)

    assert complete.coefficient == pytest.approx(0.1)
    assert not complete.stop
    assert incomplete.coefficient is None
    assert not incomplete.stop
    assert disproved.coefficient is None
    assert disproved.spread == pytest.approx(2.01)
    assert disproved.stop
