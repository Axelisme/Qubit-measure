"""Photon traces on the public ADC boundary."""

from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.simulate import adc


@pytest.fixture
def model() -> adc.ReadoutModel:
    return adc.ReadoutModel(
        "photon-trace",
        ("g", "e"),
        np.array([[6.0, 6.11], [6.002, 6.105]]),
        6.03,
        np.array([0.02, 0.03]),
        np.array([0.06, 0.04]),
        np.zeros((2, 2)),
    )


def test_resonant_photons_build_from_vacuum_then_decay_from_switch_off():
    model = adc.ReadoutModel(
        "resonant",
        ("g",),
        np.array([[6.0]]),
        6.03,
        np.array([0.02]),
        np.array([0.06]),
        np.zeros((1, 1)),
        mismatch_phase_rad=np.zeros(1),
    )
    pulse = adc.ReadoutPulse(12, 32, 0.5j, 6.0, 0.3)
    times = np.array([12.0, 12.1, 29.0, 32.0, 34.0, 87.0])
    # At resonance the field approaches input * sqrt(kappa_ext / 2) / (kappa / 2).
    steady = 0.5 * np.sqrt(0.03) / 0.04
    field = steady * (1 - np.exp(-0.04 * np.minimum(times - 12, 20)))
    field *= np.exp(-0.04 * np.maximum(times - 32, 0))

    photons = adc.cavity_photons(model, (pulse,), times, initial_time_ns=12)
    np.testing.assert_allclose(photons[:, 0, 0], field**2, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("with_memory", [False, True])
@pytest.mark.parametrize("shaped", [False, True])
def test_photons_match_overlapping_fields_through_ringdown(model, with_memory, shaped):
    photon_trace = getattr(adc, "cavity_photons", None)
    assert photon_trace is not None, "ADC must expose state-conditioned photon traces"

    origin = 5.0 if with_memory else 0.0
    initial = np.array([0.2 + 0.1j, -0.3j]) if with_memory else None
    times = np.unique(np.r_[origin, np.linspace(6, 40, 19), 9.0, 13.0, 20.0])
    pulse = adc.ReadoutPulse(2, 20, 0.3j, 6.01, 0.2)
    second = adc.ReadoutPulse(6, 13, 0.15, 6.04, -0.3)
    pulses = expected_pulses = (pulse, second)
    if shaped:
        change = 9.0
        after = 0.4 + 0.7j
        pulses = (
            replace(
                pulse,
                envelope=lambda local_ns: (
                    1.0 if local_ns < change - pulse.start_ns else after
                ),
                breakpoints_ns=(change,),
            ),
            second,
        )
        # Carry the original carrier phase across the envelope step, in the
        # model frame, when expressing the second piece as a separate pulse.
        phase = pulse.phase_rad - 2 * np.pi * (
            pulse.frequency_ghz - model.reference_frequency_ghz
        ) * (change - pulse.start_ns)
        expected_pulses = (
            replace(pulse, end_ns=change),
            replace(
                pulse,
                start_ns=change,
                amplitude=pulse.amplitude * after,
                phase_rad=phase,
            ),
            second,
        )

    expected = (
        np.abs(
            adc.cavity_fields(
                model,
                expected_pulses,
                times,
                initial_field=initial,
                initial_time_ns=origin,
            )
        )
        ** 2
    )
    actual = photon_trace(model, pulses, times, initial, origin)
    assert actual.shape == (len(times), 2, 2)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)
    if shaped:
        reference = adc.cavity_fields(
            model, pulses, times, initial_field=initial, initial_time_ns=origin
        )
        np.testing.assert_allclose(
            actual, np.abs(reference) ** 2, rtol=1e-8, atol=1e-10
        )


@pytest.mark.parametrize("defective", [False, True])
def test_photons_match_fields_without_a_regular_mode_basis(model, defective):
    photon_trace = getattr(adc, "cavity_photons", None)
    assert photon_trace is not None, "ADC must expose state-conditioned photon traces"
    model = replace(
        model,
        frequencies_ghz=np.tile(
            [6.01, 6.01 + (0.02 / np.pi if defective else 0.0)], (2, 1)
        ),
        kappa_internal_per_ns=np.zeros(2),
        kappa_external_per_ns=np.full(2, 0.04),
    )
    # Equal resonances give an undamped dark mode; splitting by kappa / (2 pi)
    # as above instead makes the reciprocal damping matrix defective.
    pulses = (adc.ReadoutPulse(0, 20, 0.3j, 6.01),)
    times = np.array([0.0, 1e-8, 2.0, 10.0, 20.0, 30.0])
    initial = np.array([0.2 + 0.1j, -0.3j])
    expected = adc.cavity_fields(model, pulses, times, initial_field=initial)
    np.testing.assert_allclose(
        photon_trace(model, pulses, times, initial),
        np.abs(expected) ** 2,
        rtol=1e-12,
        atol=1e-13,
    )


def test_shaped_photons_at_early_times_do_not_change_when_querying_a_longer_trace(
    model,
):
    pulse = adc.ReadoutPulse(2, 20, 0.3j, 6.01, envelope=lambda ns: ns / 18)
    prefix = np.array([0.0, 3.0, 4.7, 9.2, 12.0])
    later = np.array([14.0, 20.0, 30.0])
    short = adc.cavity_photons(model, (pulse,), prefix)
    long = adc.cavity_photons(model, (pulse,), np.concatenate((prefix, later)))
    np.testing.assert_allclose(short, long[: len(prefix)], rtol=1e-12, atol=1e-13)


def test_photons_reject_queries_before_the_initial_time(model):
    photon_trace = getattr(adc, "cavity_photons", None)
    assert photon_trace is not None, "ADC must expose state-conditioned photon traces"
    with pytest.raises(ValueError, match="query time 2.0 precedes initial time 3.0"):
        photon_trace(model, (), np.array([2.0]), initial_time_ns=3.0)
