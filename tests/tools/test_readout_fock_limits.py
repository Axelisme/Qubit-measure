import pytest

from tools import readout_fock_limits
from tools.readout_fock_limits import (
    BranchScale,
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


def test_single_occupied_level_calibrates_on_own_pull_without_iq():
    dispersive = readout_fock_limits.Response(pull_ghz=-0.1)
    points = [
        readout_fock_limits.response_deviation(
            photons, readout_fock_limits.Response(pull_ghz=pull), dispersive
        )
        for photons, pull in [(2.0, -0.096), (6.0, -0.084)]
    ]

    crossing = find_crossing(points)
    result = compare_cutoffs(crossing, crossing, (BranchScale(20.0),))

    assert crossing is not None
    assert crossing.metric == "pull"
    assert result.converged
    assert result.ratio == pytest.approx(0.2)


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
    branches = (BranchScale(20.0),)
    accepted = compare_cutoffs(Crossing(4.16, "iq", 3.5), doubled, branches)
    shifted = compare_cutoffs(Crossing(4.24, "iq", 3.5), doubled, branches)
    left_censored = compare_cutoffs(Crossing(4.0, "iq"), doubled, branches)

    assert accepted.ratio == pytest.approx(0.2)
    assert accepted.fractional_change == pytest.approx(0.04)
    assert accepted.converged
    assert not shifted.converged
    assert not left_censored.converged


def test_cutoff_change_of_exactly_five_percent_does_not_converge():
    smaller = Crossing(95.0, "iq", bracket_low_photons=94.0)
    larger = Crossing(100.0, "iq", bracket_low_photons=99.0)

    assert not compare_cutoffs(smaller, larger, (BranchScale(450.0),)).converged


def test_group_ratio_uses_largest_occupation_and_smallest_critical_number():
    # The level defining the largest occupation is not the one defining the limit.
    branches = (BranchScale(20.0, 2.0), BranchScale(10.0))
    crossing = Crossing(3.0, "dephasing", bracket_low_photons=2.0)

    result = compare_cutoffs(crossing, crossing, branches)

    assert result.converged
    assert result.ratio == pytest.approx(0.6)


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
