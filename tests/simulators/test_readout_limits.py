"""Worked examples of the readout limits with synthetic model inputs only."""

import warnings
from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.simulate.adc import ProjectionChain, ProjectionReadout, ReadoutPulse
from zcu_tools.simulators.readout_limits import (
    CriticalPhotonNumbers,
    ReadoutPhotonLimits,
    ReadoutPhotonWarnings,
    critical_photon_numbers,
    readout_start_populations,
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


@pytest.mark.parametrize("conditional", [False, True])
def test_start_populations_are_chronological_marginals_in_point_order(conditional):
    initial = np.array([[[1.0, 0.0], [0.25, 0.75]]])
    transition = np.array([[[[0.8, 0.2], [0.1, 0.9]], [[0.1, 0.9], [0.6, 0.4]]]])
    if conditional:
        readout = ProjectionReadout(
            initial, (np.broadcast_to(np.eye(2), transition.shape), transition)
        )
    else:
        readout = ProjectionChain(
            initial, np.zeros((2, 2)), (np.zeros((1, 2)),), (transition,)
        )
    first, second = readout_start_populations(readout)
    np.testing.assert_allclose(first, [[1, 0], [0.25, 0.75]])
    np.testing.assert_allclose(second, [[0.8, 0.2], [0.475, 0.525]])


@pytest.mark.parametrize(
    ("amplitude", "exceeds"),
    [(1.25, False), (1.5, True)],
    ids=["both-within-own-limit", "fragile-level-exceeds"],
)
def test_each_occupied_level_uses_its_own_limit(amplitude, exceeds, recwarn):
    # The limits for a and b are 4 and 1. Level b's detuning halves its photons.
    # At |A|=1.25 both are in range, but a has more than 1 photon. At |A|=1.5,
    # a has 2.25 photons and stays in range; only b exceeds its limit, at 1.125.
    limits = ReadoutPhotonLimits(
        "R1",
        ("a", "b", "c"),
        CriticalPhotonNumbers(np.array([8.0, 2.0, 0.02]), np.array([1, 2, 1])),
        (0.5, 0.5, 0.5),
        np.array([7.0, 7.0 + 1 / (2 * np.pi), 7.0]),
        2.0,
        0.0,
    )
    pulses = ((ReadoutPulse(0, 1, amplitude, 7),),)
    index = np.array([0])
    pending = ReadoutPhotonWarnings()
    pending.observe(limits, pulses, index, np.array([[0.991, 0, 0.009]]))
    pending.warn()
    assert not recwarn

    pending.observe(limits, pulses, index, np.array([[0.981, 0.01, 0.009]]))
    pending.warn()
    assert len(recwarn) == int(exceeds)
    if exceeds:
        message = str(recwarn[0].message)
        assert message.startswith("R1:")
        _assert_diagnostic(message, "b", 1.125, 1, neighbor="c", gain_scale=0.9428)
        assert "a (98.1%)" in message and "b (1%)" in message


def _assert_diagnostic(
    message, level, photons, limit, *, neighbor=None, gain_scale=None
):
    assert f"level {level}" in message
    assert f"n_bar={photons:g}" in message
    assert f"n_max={limit:g}" in message
    if neighbor is not None:
        assert f"nearest level {neighbor}" in message
    if gain_scale is not None:
        scale = float(message.split("gain scale<=")[1].removesuffix("."))
        assert scale == pytest.approx(gain_scale, rel=1e-3)


@pytest.fixture
def four_level_limits():
    return ReadoutPhotonLimits(
        "R1",
        ("0", "1", "2", "3"),
        CriticalPhotonNumbers(np.array([8.0, 8.0, 8.0, 4.0]), np.array([1, 0, 1, 2])),
        (1.0, 1.0, 1.0, 1.0),
        dressed_frequencies_ghz=np.full(4, 7.0),
        kappa_external_per_ns=2.0,
        kappa_internal_per_ns=0.0,
    )


@pytest.mark.parametrize("population", [np.nan, np.inf, -np.inf])
def test_observe_rejects_nonfinite_populations(four_level_limits, population):
    with pytest.raises(ValueError, match="finite.*populations|populations.*finite"):
        ReadoutPhotonWarnings().observe(
            four_level_limits,
            ((ReadoutPulse(0, 1, 2, 7),),),
            np.array([0]),
            np.array([[1.0, 0.0, 0.0, population]]),
        )


def test_steady_state_photons_reject_nonfinite_estimates():
    # A finite amplitude can still overflow the steady-state photon estimate.
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="finite"):
        steady_state_photons(7.0, 1e200, 7.0, 2.0, 0.0)


def test_an_occupied_level_uses_its_own_fraction(four_level_limits, recwarn):
    # One resonant tone gives 4 photons; only level 1 is occupied and its
    # limit is 8 at c_1=1 or 2 at c_1=0.25.
    assert four_level_limits.fractions == (1.0, 1.0, 1.0, 1.0)
    pending = ReadoutPhotonWarnings()
    pulses = ((ReadoutPulse(0, 1, 2, 7),),)
    points = np.array([0])
    populations = np.array([[0.0, 1.0, 0.0, 0.0]])
    for fractions in (four_level_limits.fractions, (0.25, 1.0, 0.25, 1.0)):
        pending.observe(
            replace(four_level_limits, fractions=fractions), pulses, points, populations
        )
        pending.warn()
        assert not recwarn

    pending.observe(
        replace(four_level_limits, fractions=(0.25, 0.25, 0.25, 1.0)),
        pulses,
        points,
        populations,
    )
    pending.warn()
    assert len(recwarn) == 1
    _assert_diagnostic(str(recwarn[0].message), "1", 4, 2)


def test_level_without_a_fraction_warns_only_above_its_critical_photons(
    four_level_limits, recwarn
):
    # Level 3 has 1% population and a critical photon number of 4, so a
    # resonant tone at amplitude 2 reaches its limit without exceeding it.
    limits = replace(four_level_limits, fractions=(0.25,))
    points = np.array([0])
    populations = np.array([[0.0, 0.0, 0.99, 0.01]])
    pending = ReadoutPhotonWarnings()
    pending.observe(limits, ((ReadoutPulse(0, 1, 2, 7),),), points, populations)
    pending.warn()
    assert not recwarn

    pending.observe(limits, ((ReadoutPulse(0, 1, 2.5, 7),),), points, populations)
    pending.warn()
    assert len(recwarn) == 1
    _assert_diagnostic(str(recwarn[0].message), "3", 6.25, 4)


@pytest.mark.parametrize(
    "fractions",
    [(0.0,), (-0.1,), (1.1,), (np.nan,), (np.inf,), (1.0,) * 5],
    ids=["zero", "negative", "above-one", "nan", "infinite", "too-many"],
)
def test_invalid_fractions_raise_value_error(four_level_limits, fractions):
    with pytest.raises(ValueError, match="readout fractions"):
        replace(four_level_limits, fractions=fractions)


def test_identical_acquisitions_each_warn_under_the_default_filter(four_level_limits):
    pending = ReadoutPhotonWarnings()
    pulses = ((ReadoutPulse(0, 1, 3, 7),),)
    points = np.array([0])
    populations = np.array([[1.0, 0.0, 0.0, 0.0]])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default", UserWarning)
        for _ in range(2):
            pending.observe(four_level_limits, pulses, points, populations)
            pending.warn()

    assert [item.category for item in caught] == [UserWarning, UserWarning]
    assert str(caught[0].message) == str(caught[1].message)


def test_warnings_report_the_worst_point_and_peak_occupancy_once_per_cavity():
    limits = ReadoutPhotonLimits(
        "Q3",
        ("a", "b", "c"),
        CriticalPhotonNumbers(
            np.array([4.0, 2.0, 2.0]), np.array([1, 0, 0], dtype=np.int64)
        ),
        (1.0, 1.0, 1.0),
        np.full(3, 7.0),
        2.0,
        0.0,
    )
    pulses = tuple((ReadoutPulse(0, 1, amp, 7),) for amp in (2, 3, 1))
    indices = np.array([0, 0, 1, 2], dtype=np.int64)
    populations = np.array(
        [
            [0.989, 0.010, 0.001],
            [0.994, 0.005, 0.001],
            [0.900, 0.095, 0.005],
            [0.100, 0.400, 0.500],
        ]
    )
    pending = ReadoutPhotonWarnings()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pending.observe(limits, pulses, indices, populations)
        pending.observe(
            replace(limits, cavity_name="Q4"), pulses, indices[-1:], populations[-1:]
        )
        # At exactly 1% occupancy, b counts. Both levels see 4 photons, but
        # only b exceeds its limit. Observations are silent until warn().
        pending.observe(
            replace(limits, cavity_name="Q5"), pulses, indices[:1], populations[:1]
        )
        assert not caught
        pending.warn()
        pending.warn()
    assert len(caught) == 2
    assert all(item.category is UserWarning for item in caught)
    q3, q5 = (str(item.message) for item in caught)
    assert q3.startswith("Q3:") and q5.startswith("Q5:")
    _assert_diagnostic(q3, "b", 9, 2, neighbor="a", gain_scale=np.sqrt(2) / 3)
    _assert_diagnostic(q5, "b", 4, 2, neighbor="a", gain_scale=np.sqrt(2) / 2)
    assert all(peak in q3 for peak in ("a (99.4%)", "b (40%)", "c (50%)"))
    assert "a (98.9%)" in q5 and "b (1%)" in q5 and "c (" not in q5
