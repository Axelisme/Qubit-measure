"""Driven Stark shifts and branch-distinguishability dephasing at the FTF seam."""

from dataclasses import replace
from typing import override

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.integrate import trapezoid
from scipy.linalg import expm
from zcu_tools.simulate import adc
from zcu_tools.simulate.adc import ReadoutPulse
from zcu_tools.simulate.evolution import SegmentShift
from zcu_tools.simulators.ftf import physics as ftf

pytestmark = pytest.mark.sim


@pytest.fixture
def cavity():
    f = ftf.FluxoniumCircuit(3.1, 0.8, 0.7, 6, 2)
    c = ftf.SquidCircuit(9, 0.4, 0.17, 2, 2)
    joint = ftf.JointModel(
        ftf.JointParameters(f, c, f, 0.02, -0.03, 0.01, 3),
        np.array([0.34, 0.21, 0.43]),
        temperature_k=0,
    )
    resonators = (
        ftf.Resonator(6.2, (0.05, 0.01, 0), 0.08, 0.02, 0),
        ftf.Resonator(7.3, (0, 0.01, 0.05), 0.18, 0.04, 0),
    )
    pulse = ReadoutPulse(0, 25, 0.3j, 6.2, 0.4)
    drive_type = getattr(ftf, "CavityDrive", None)
    return joint, resonators, pulse, drive_type


@pytest.mark.parametrize("with_cache", [False, True], ids=["uncached", "cached"])
@pytest.mark.parametrize(
    "branch", [0, 1, None], ids=["ground", "prepared", "tie-lowest-energy"]
)
def test_cavity_advance_inherits_main_branch_and_keeps_ringdown(
    cavity, branch, with_cache
):
    from zcu_tools.simulate.adc import cavity_field_average, cavity_fields

    joint, resonators, pulse, _ = cavity
    cache = adc.CavityAverageCache() if with_cache else None
    drive = ftf.CavityDrive(joint, resonators, (pulse,), cache=cache)
    model = ftf.readout_model(joint, resonators)
    count = len(model.state_labels)
    populations = np.zeros(count)
    if branch is None:
        populations[:2] = 0.5
        selected = 0
    else:
        populations[branch] = 1.0
        selected = branch
    inherited = np.array([0.2 + 0.3j, -0.1j])
    average, final = drive.advance(10.0, 25.0, populations, inherited)
    fields = cavity_fields(
        model,
        (pulse,),
        np.array([10.0, 25.0]),
        initial_field=inherited,
        initial_time_ns=10.0,
    )
    expected = cavity_field_average(
        model, (pulse,), 10.0, 25.0, initial_field=inherited, initial_time_ns=10.0
    )
    np.testing.assert_allclose(average.photons, expected.photons, atol=1e-12)
    np.testing.assert_allclose(
        average.stark_shift_ghz,
        (average.chi_ghz * expected.photons).sum(axis=-1),
        atol=1e-12,
    )
    np.testing.assert_allclose(final, fields[-1, selected], atol=1e-12)
    assert np.max(np.abs(fields[-1, 0] - fields[-1, 1])) > 1e-7
    ringdown, next_final = drive.advance(25.0, 40.0, populations, final)
    expected_ringdown = cavity_fields(
        model, (), np.array([25.0, 40.0]), initial_field=final, initial_time_ns=25.0
    )
    np.testing.assert_allclose(next_final, expected_ringdown[-1, selected], atol=1e-11)
    assert np.max(ringdown.photons) > 0
    if cache is not None:
        other = 1 - selected
        repeated, repeated_final = drive.advance(
            10.0, 25.0, np.eye(count)[other], inherited
        )
        for name in ("chi_ghz", "photons", "stark_shift_ghz", "dephasing_per_ns"):
            assert getattr(repeated, name).tobytes() == getattr(average, name).tobytes()
        np.testing.assert_allclose(
            repeated_final, fields[-1, other], rtol=0, atol=1e-12
        )
        assert cache.hits == 1 and cache.misses == 2
    # Restarting each branch from vacuum would erase this entire span.
    np.testing.assert_array_equal(
        ftf.CavityDrive(joint, resonators, ()).average(25.0, 40.0).photons, 0
    )


def test_cavity_advance_matches_field_quadrature_across_drive_and_ringdown(cavity):
    joint, resonators, pulse, _ = cavity
    model = ftf.readout_model(joint, resonators)
    drive = ftf.CavityDrive(joint, resonators, (pulse,), cache=adc.CavityAverageCache())
    initial = np.array([0.2 + 0.3j, -0.1j])
    start, end = 10.0, 40.0
    population = np.eye(len(model.state_labels))[1]
    response, final = drive.advance(start, end, population, initial)

    # Split at switch-off and resolve the fast beating from the detuned cavity.
    nodes, weights = np.polynomial.legendre.leggauss(32)
    edges = np.linspace(start, end, 7)
    times = edges[:-1, None] + (nodes + 1) * 2.5
    fields = adc.cavity_fields(
        model,
        (pulse,),
        np.r_[times.ravel(), end],
        initial_field=initial,
        initial_time_ns=start,
    )
    samples = fields[:-1]
    average_weights = np.tile(weights / 12, 6)
    photons = np.einsum("t,tsr->sr", average_weights, np.abs(samples) ** 2)
    chi = model.frequencies_ghz - [r.frequency_ghz for r in resonators]
    delta = samples[:, :, None, :] - samples[:, None, :, :]
    outgoing = delta @ np.sqrt(model.kappa_external_per_ns / 2)
    decay = np.abs(outgoing) ** 2 / 2
    decay += np.sum(np.abs(delta) ** 2 * model.kappa_internal_per_ns / 2, axis=-1)
    for actual, expected in (
        (response.chi_ghz, chi),
        (response.photons, photons),
        (response.stark_shift_ghz, np.sum(chi * photons, axis=-1)),
        (response.dephasing_per_ns, np.einsum("t,tij->ij", average_weights, decay)),
        (final, fields[-1, 1]),
    ):
        assert np.max(np.abs(actual - expected)) <= 1e-9 * np.max(np.abs(expected))


def test_cavity_response_uses_joint_pulls_and_coherent_shared_line_fields(cavity):
    joint, resonators, pulse, drive_type = cavity
    assert callable(drive_type), (
        "FTF must expose cavity photons, pulls and driven dephasing"
    )
    drive = ftf.CavityDrive(joint, resonators, (pulse,))
    times = np.array([0.0, 4.0, 25.0, 40.0])
    response = drive.response(times)
    frequencies = joint.readout_frequencies_ghz(joint.dc_flux, resonators)
    chi = frequencies - [6.2, 7.3]
    np.testing.assert_allclose(response.chi_ghz, chi, atol=1e-14)
    # Independent constant-input matrix solution in the incident carrier frame.
    v = np.array([0.2, 0.3])
    fields = np.zeros((len(times), len(frequencies), 2), dtype=complex)
    for state, frequency in enumerate(frequencies):
        generator = np.diag(
            np.array([0.01, 0.02]) + 2j * np.pi * (frequency - 6.2)
        ) + np.outer(v, v)
        steady = np.linalg.solve(generator, v * pulse.amplitude * np.exp(0.4j))
        for index, time in enumerate(times):
            on = (np.eye(2) - expm(-generator * min(time, 25))) @ steady
            fields[index, state] = expm(-generator * max(time - 25, 0)) @ on
    photons = np.abs(fields) ** 2
    np.testing.assert_allclose(response.photons, photons, rtol=2e-7, atol=1e-11)
    np.testing.assert_allclose(
        response.stark_shift_ghz, np.sum(chi * photons, axis=-1), atol=1e-12
    )
    delta = fields[:, :, None, :] - fields[:, None, :, :]
    # Worked shared-line coefficients: .5*|.2*d0+.3*d1|²+.01|d0|²+.02|d1|².
    expected = 0.03 * np.abs(delta[..., 0]) ** 2 + 0.065 * np.abs(delta[..., 1]) ** 2
    expected += 0.06 * np.real(delta[..., 0] * delta[..., 1].conj())
    np.testing.assert_allclose(
        response.dephasing_per_ns, expected, rtol=2e-7, atol=1e-12
    )
    np.testing.assert_array_equal(
        np.diagonal(response.dephasing_per_ns, axis1=-2, axis2=-1), 0
    )
    stronger = ftf.CavityDrive(
        joint, resonators, (replace(pulse, amplitude=2 * pulse.amplitude),)
    ).response(times)
    np.testing.assert_allclose(
        stronger.photons, 4 * response.photons, rtol=2e-7, atol=1e-11
    )
    np.testing.assert_allclose(
        stronger.stark_shift_ghz, 4 * response.stark_shift_ghz, rtol=2e-7, atol=1e-12
    )
    np.testing.assert_allclose(
        stronger.dephasing_per_ns, 4 * response.dephasing_per_ns, rtol=2e-7, atol=1e-12
    )


def test_cavity_flat_four_us_average_is_finite_and_matches_weighted_subspans(cavity):
    joint, _, _, _ = cavity
    # Two long-lived modes, 110 MHz apart, retain fast beats during ring-up.
    resonators = (
        ftf.Resonator(7.19, (0.05, 0.01, 0), 0.006, 0.0009, 0),
        ftf.Resonator(7.08, (0, 0.01, 0.05), 0.005, 0.0008, 0),
    )
    pulse = ReadoutPulse(0, 5500, 0.15, 7.19)
    drive = ftf.CavityDrive(joint, resonators, (pulse,))
    try:
        average = drive.average(1500, 5500)
    except RuntimeError as error:
        pytest.fail(f"legal 4 us flat cavity average must converge: {error}")
    # Unequal spans expose averaging that forgets the duration weights.
    boundaries = (1500, 2000, 2750, 3750, 4500, 5500)
    spans = tuple(zip(boundaries[:-1], boundaries[1:], strict=True))
    pieces = [drive.average(left, right) for left, right in spans]
    for name in ("photons", "stark_shift_ghz", "dephasing_per_ns"):
        actual = getattr(average, name)
        assert np.isfinite(actual).all(), f"4 us average {name} must be finite"
        expected = (
            sum(
                (right - left) * getattr(piece, name)
                for (left, right), piece in zip(spans, pieces, strict=True)
            )
            / 4000
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-13)


def test_short_cavity_continuation_from_a_shared_field_produces_a_valid_shift(cavity):
    joint, resonators, _, _ = cavity
    start, end = 10.0, 10.001
    initial = np.array([0.2 + 0.3j, -0.1j])
    drive = ftf.CavityDrive(joint, resonators, (), cache=adc.CavityAverageCache())
    model = ftf.readout_model(joint, resonators)
    populations = np.eye(len(model.state_labels))[0]

    response, _ = drive.advance(start, end, populations, initial)
    shift = SegmentShift(
        start, end, response.stark_shift_ghz, response.dephasing_per_ns
    )

    # Check against the ringdown field differences, without subtracting moments.
    times = np.linspace(start, end, 33)
    fields = adc.cavity_fields(
        model, (), times, initial_field=initial, initial_time_ns=start
    )
    delta = fields[:, :, None, :] - fields[:, None, :, :]
    outgoing = delta @ np.sqrt(model.kappa_external_per_ns / 2)
    rates = np.abs(outgoing) ** 2 / 2
    rates += np.sum(np.abs(delta) ** 2 * model.kappa_internal_per_ns / 2, axis=-1)
    expected = trapezoid(rates, times, axis=0) / (end - start)
    np.testing.assert_allclose(shift.dephasing_per_ns, expected, rtol=0, atol=5e-18)


@pytest.mark.parametrize(
    ("diagonal_moment", "cross_excess", "corrected"),
    [
        pytest.param(1e6, None, True, id="relative-roundoff"),
        pytest.param(0.0, 1.0, False, id="unit-psd-violation"),
        pytest.param(1e-310, 8e-323, True, id="subnormal-roundoff"),
        # The first resonator maps these excesses to -0.99e-12 and -1.02e-9 /ns.
        pytest.param(0.0, 1.65e-11, True, id="inside-absolute-floor"),
        pytest.param(0.0, 1.7e-8, False, id="above-absolute-floor"),
        # A -1.5e-12 /ns residual exceeds both the floor and the ~0.8e-12
        # relative allowance, but not their sum.
        pytest.param(3750.0, 2.5e-11, False, id="above-both-allowances"),
    ],
)
def test_cavity_shift_corrects_only_negative_dephasing_within_roundoff(
    cavity, diagonal_moment, cross_excess, corrected
):
    class CacheWithPerturbedMoments(adc.CavityAverageCache):
        @override
        def span(
            self,
            model: adc.ReadoutModel,
            pulses: tuple[ReadoutPulse, ...],
            start_ns: float,
            end_ns: float,
            *,
            initial_field: NDArray[np.complex128] | None = None,
            initial_time_ns: float = 0.0,
        ) -> adc.CavitySpanResult:
            span = super().span(
                model,
                pulses,
                start_ns,
                end_ns,
                initial_field=initial_field,
                initial_time_ns=initial_time_ns,
            )
            products = span.average.field_products
            if cross_excess is None:
                # Scale beyond the absolute floor; the imaginary entries
                # must still contribute to the relative roundoff budget.
                same = diagonal_moment * np.array([[1, 1j], [-1j, 1]])
                cross = same + diagonal_moment * 14 * np.finfo(float).eps
                products[0, :, 0, :] = products[1, :, 1, :] = same
                products[0, :, 1, :] = products[1, :, 0, :] = cross
            else:
                # Perturb only the first resonator's cross moments.
                products[0, 0, 0, 0] = products[1, 0, 1, 0] = diagonal_moment
                products[0, 0, 1, 0] = products[1, 0, 0, 0] = (
                    diagonal_moment + cross_excess
                )
            return span

    joint, resonators, _, _ = cavity
    drive = ftf.CavityDrive(joint, resonators, (), cache=CacheWithPerturbedMoments())
    start, end = 10.0, 11.0
    response, _ = drive.advance(
        start, end, np.array([1.0, 0.0, 0.0]), np.zeros(2, dtype=np.complex128)
    )

    if corrected:
        shift = SegmentShift(
            start, end, response.stark_shift_ghz, response.dephasing_per_ns
        )
        np.testing.assert_array_equal(shift.dephasing_per_ns[:2, :2], 0.0)
    else:
        with pytest.raises(
            ValueError, match="shift dephasing must be nonnegative with zero diagonal"
        ):
            SegmentShift(
                start, end, response.stark_shift_ghz, response.dephasing_per_ns
            )


def test_cavity_segment_average_retains_ringdown_and_integrates_rates(cavity):
    joint, resonators, pulse, drive_type = cavity
    assert callable(drive_type), (
        "FTF must expose cavity photons, pulls and driven dephasing"
    )
    drive = ftf.CavityDrive(joint, resonators, (pulse,))
    # A dense independent quadrature checks a segment spanning switch-off.
    times = np.linspace(10.0, 40.0, 3001)
    trajectory = drive.response(times)
    average = drive.average(10.0, 40.0)
    for actual, values in (
        (average.photons, trajectory.photons),
        (average.stark_shift_ghz, trajectory.stark_shift_ghz),
        (average.dephasing_per_ns, trajectory.dephasing_per_ns),
    ):
        np.testing.assert_allclose(
            actual, trapezoid(values, times, axis=0) / 30, rtol=2e-5, atol=1e-12
        )
    assert np.max(drive.average(25.0, 40.0).photons) > 0
    vacuum = ftf.CavityDrive(joint, resonators, ()).average(0.0, 40.0)
    np.testing.assert_array_equal(vacuum.photons, 0)
    np.testing.assert_array_equal(vacuum.stark_shift_ghz, 0)
    np.testing.assert_array_equal(vacuum.dephasing_per_ns, 0)
    with pytest.raises(ValueError, match="interval"):
        drive.average(5.0, 5.0)
