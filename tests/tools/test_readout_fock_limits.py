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


def test_pull_errors_use_linewidth_even_when_dispersive_pulls_are_equal():
    fock = readout_fock_limits.Response(0.003, -0.004)
    dispersive = readout_fock_limits.Response(0.0, 0.0)

    point = readout_fock_limits.response_deviation(
        4.0, fock, dispersive, linewidth_ghz=0.1
    )

    assert point.photons == 4.0
    assert (point.pull, point.reference_pull, point.pair_difference) == pytest.approx(
        (0.03, -0.04, 0.07)
    )


def test_single_occupied_level_calibrates_on_own_pull_without_iq():
    dispersive = readout_fock_limits.Response(pull_ghz=-0.1)
    points = [
        readout_fock_limits.response_deviation(
            photons,
            readout_fock_limits.Response(pull_ghz=pull),
            dispersive,
            linewidth_ghz=0.2,
        )
        for photons, pull in [(2.0, -0.096), (6.0, -0.084)]
    ]

    crossing = find_crossing(points)
    result = compare_cutoffs(crossing, crossing, (BranchScale(20.0),))

    assert crossing is not None
    assert crossing.metric == "pull"
    assert result.converged
    assert result.ratio == pytest.approx(0.2)


def test_first_crossing_can_be_caused_only_by_pair_difference():
    # Both own pulls stay under 5% of κ. Opposite signs amplify their difference.
    points = [Deviation(2.0, 0.01, -0.01, 0.02), Deviation(6.0, 0.04, -0.02, 0.06)]

    crossing = find_crossing(points)

    assert crossing is not None
    assert crossing.metric == "pair_difference"
    assert crossing.photons == pytest.approx(5.0)
    assert crossing.bracket_low_photons == 2.0


def test_crossing_requires_strictly_more_than_five_percent_of_kappa():
    boundary = Deviation(1.0, -0.05)
    assert find_crossing([boundary]) is None

    crossing = find_crossing([boundary, Deviation(3.0, 0.15)])

    assert crossing is not None
    assert crossing.metric == "pull"
    assert crossing.photons == pytest.approx(2.0)


def test_cutoff_comparison_requires_a_bracket_and_five_percent_agreement():
    doubled = Crossing(4.0, "pull", bracket_low_photons=3.5)
    branches = (BranchScale(20.0),)
    accepted = compare_cutoffs(Crossing(4.16, "pull", 3.5), doubled, branches)
    shifted = compare_cutoffs(Crossing(4.24, "pull", 3.5), doubled, branches)
    left_censored = compare_cutoffs(Crossing(4.0, "pull"), doubled, branches)

    assert accepted.ratio == pytest.approx(0.2)
    assert accepted.fractional_change == pytest.approx(0.04)
    assert accepted.converged
    assert not shifted.converged
    assert not left_censored.converged


def test_cutoff_change_of_exactly_five_percent_does_not_converge():
    smaller = Crossing(95.0, "pull", bracket_low_photons=94.0)
    larger = Crossing(100.0, "pull", bracket_low_photons=99.0)

    assert not compare_cutoffs(smaller, larger, (BranchScale(450.0),)).converged


def test_group_ratio_uses_largest_occupation_and_smallest_critical_number():
    # The level defining the largest occupation is not the one defining the limit.
    branches = (BranchScale(20.0, 2.0), BranchScale(10.0))
    crossing = Crossing(3.0, "reference_pull", bracket_low_photons=2.0)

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


def test_converged_lower_bound_can_disprove_twofold_agreement():
    exact = CutoffComparison(0.1, 0.0, True)
    unresolved = CutoffComparison(0.15, 0.0, True, lower_bound=True)
    too_high = CutoffComparison(0.201, 0.0, True, lower_bound=True)

    assert not assess_ratios([exact, unresolved], expected_rows=2).stop
    assert assess_ratios([exact, too_high], expected_rows=3).stop

    too_short = CutoffComparison(0.04, 0.0, True, lower_bound=True)
    inconclusive = assess_ratios([exact, too_short], expected_rows=2)

    assert not inconclusive.stop
    assert inconclusive.coefficient is None
