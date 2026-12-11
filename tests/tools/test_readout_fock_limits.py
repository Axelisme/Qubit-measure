import pytest

from tools.readout_fock_limits import (
    Crossing,
    Deviation,
    compare_cutoffs,
    find_crossing,
    response_deviation,
)


def test_own_pull_error_uses_linewidth_and_calibrates_against_own_critical_number():
    points = [
        response_deviation(photons, pull, -0.1, linewidth_ghz=0.2)
        for photons, pull in [(2.0, -0.096), (6.0, -0.084)]
    ]

    crossing = find_crossing(points)
    result = compare_cutoffs(crossing, crossing, 20.0)

    assert crossing is not None
    assert result.converged
    assert result.ratio == pytest.approx(0.2)


def test_crossing_requires_strictly_more_than_five_percent_of_kappa():
    boundary = Deviation(1.0, -0.05)
    assert find_crossing([boundary]) is None

    crossing = find_crossing([boundary, Deviation(3.0, 0.15)])

    assert crossing is not None
    assert crossing.photons == pytest.approx(2.0)


def test_cutoff_comparison_requires_a_bracket_and_five_percent_agreement():
    doubled = Crossing(4.0, 3.5, 0.055)
    accepted = compare_cutoffs(Crossing(4.16, 3.5, 0.055), doubled, 20.0)
    shifted = compare_cutoffs(Crossing(4.24, 3.5, 0.055), doubled, 20.0)
    left_censored = compare_cutoffs(Crossing(4.0, None, 0.055), doubled, 20.0)

    assert accepted.ratio == pytest.approx(0.2)
    assert accepted.fractional_change == pytest.approx(0.04)
    assert accepted.converged
    assert not shifted.converged
    assert not left_censored.converged


def test_cutoff_change_of_exactly_five_percent_does_not_converge():
    smaller = Crossing(95.0, 94.0, 0.055)
    larger = Crossing(100.0, 99.0, 0.055)

    assert not compare_cutoffs(smaller, larger, 450.0).converged
