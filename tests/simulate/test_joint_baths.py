"""Independent LC, Boltzmann and CP dephasing references at numeric seams."""

import numpy as np
import pytest


def test_joint_capacitive_lc_directional_and_gibbs() -> None:
    from zcu_tools.simulate.baths import (
        CapacitiveLoss,
        directional_rates,
        gibbs_weights,
    )

    nu = np.sqrt(3.6)
    n = np.array(
        [
            [0, (1.5 / 9.6) ** 0.25, 0],
            [(1.5 / 9.6) ** 0.25, 0, (1.5 / 9.6) ** 0.25 * np.sqrt(2)],
            [0, (1.5 / 9.6) ** 0.25 * np.sqrt(2), 0],
        ],
        dtype=complex,
    )
    energy = np.arange(3) * nu
    bath = CapacitiveLoss(ec_ghz=0.3, quality_factor=1e6)
    cold = directional_rates(energy, n, bath, temperature_k=0)
    assert 1 / cold[0, 1] == pytest.approx(83882.02017414506, rel=1e-10)
    assert cold[1, 2] == pytest.approx(2 * cold[0, 1], rel=1e-12)
    assert np.count_nonzero(np.tril(cold)) == 0
    warm = directional_rates(energy, n, bath, temperature_k=0.08)
    assert warm[1, 0] / warm[0, 1] == pytest.approx(
        np.exp(-0.04799243073366221 * nu / 0.08), rel=1e-12
    )
    p = gibbs_weights(energy, temperature_k=0.08)
    q = warm - np.diag(warm.sum(axis=0))
    np.testing.assert_allclose(q @ p, 0, atol=1e-17, rtol=0)
    np.testing.assert_allclose(
        gibbs_weights(np.array([2.0, 2.0, 4.0]), temperature_k=0),
        [0.5, 0.5, 0],
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("temperature_k", [0, 0.08])
def test_signed_bath_spectrum_matches_unit_coupling_rates(temperature_k: float) -> None:
    from zcu_tools.simulate import baths

    assert callable(getattr(baths, "bath_spectrum", None)), (
        "signed bath spectrum is missing"
    )
    channels = (
        baths.CapacitiveLoss(0.3, 1e6),
        baths.InductiveLoss(0.8, 1e8),
        baths.QuasiparticleLoss(8.0, 1e-6),
        baths.ChargeImpedance(50.0),
        baths.FluxLineLoss(50.0, 400.0),
        baths.PurcellLoss(7.08, 0.007),
    )
    unit_coupling = np.array([[0, 1], [1, 0]], dtype=complex)
    for channel in channels:
        gaps = np.array([[7.08, -7.08], [-0.2, 0.2]])
        spectrum = baths.bath_spectrum(gaps, temperature_k, channel)
        assert spectrum.shape == gaps.shape
        for positive, negative, gap in (
            (spectrum[0, 0], spectrum[0, 1], 7.08),
            (spectrum[1, 1], spectrum[1, 0], 0.2),
        ):
            rates = baths.directional_rates(
                np.array([0.0, gap]),
                unit_coupling,
                channel,
                temperature_k=temperature_k,
            )
            np.testing.assert_allclose(
                [positive, negative], rates[[0, 1], [1, 0]], rtol=1e-14, atol=0
            )


def test_quasiparticle_low_temperature_is_finite_zero_temperature_limit() -> None:
    from zcu_tools.simulate.baths import QuasiparticleLoss, directional_rates

    energy = np.array([0.0, 1.0])
    operator = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    bath = QuasiparticleLoss(8.0, 1e-6)
    cold = directional_rates(energy, operator, bath, temperature_k=0.0)
    tiny = directional_rates(energy, operator, bath, temperature_k=1e-15)
    assert cold[0, 1] > 0
    np.testing.assert_allclose(tiny, cold, rtol=1e-12, atol=0)


def test_same_source_near_lines_keep_complex_directional_amplitudes() -> None:
    from zcu_tools.simulate import baths

    assert callable(getattr(baths, "grouped_rates", None)), "bath grouping is missing"
    energy = np.array([0.0, 1.0, 4.0, 5.001, 9.0, 11.0])
    op = np.zeros((6, 6), dtype=complex)
    op[0, 1], op[2, 3], op[4, 5] = 1j, 0.6 - 0.8j, 1
    op += op.conj().T
    channel = baths.CapacitiveLoss(0.8, 1000)
    warm = baths.directional_rates(energy, op, channel, temperature_k=0.08)
    result = baths.grouped_rates(
        energy,
        (baths.BathSource(op, channel),),
        np.zeros_like(warm),
        temperature_k=0.08,
        k=1,
    )

    groups = {frozenset((i, j) for i, j, _ in group) for group in result.groups}
    assert groups == {frozenset({(0, 1), (2, 3)}), frozenset({(1, 0), (3, 2)})}
    for group in result.groups:
        for target, source, amplitude in group:
            assert amplitude == pytest.approx(
                np.sqrt(warm[target, source]) * op[target, source]
            )
    np.testing.assert_allclose(result.total_rates_per_ns, warm, rtol=0, atol=0)
    residual = np.zeros_like(warm)
    residual[4, 5], residual[5, 4] = warm[4, 5], warm[5, 4]
    np.testing.assert_allclose(result.residual_rates_per_ns, residual, rtol=0, atol=0)
    assert result.rejected_groups == 0


def test_grouped_upward_phase_uses_the_same_hermitian_entry_as_its_rate() -> None:
    from zcu_tools.simulate import baths

    energy = np.array([0.0, 1.0, 4.0, 5.001])
    op = np.zeros((4, 4), dtype=complex)
    op[0, 1] = op[1, 0] = 1
    # The directional-rate API accepts this roundoff-sized asymmetry and
    # uses the upper triangle for both directions.
    op[2, 3] = 1e-13j
    gamma = np.zeros((4, 4))
    gamma[2, 3] = gamma[3, 2] = 0.01
    channel = baths.CapacitiveLoss(0.8, 1000)
    expected = baths.directional_rates(energy, op, channel, temperature_k=0.08)
    result = baths.grouped_rates(
        energy, (baths.BathSource(op, channel),), gamma, temperature_k=0.08, k=1
    )
    amplitudes = {
        (i, j): amplitude for group in result.groups for i, j, amplitude in group
    }
    assert amplitudes[3, 2] == pytest.approx(
        -1j * np.sqrt(expected[3, 2]), rel=1e-12, abs=0
    )


def test_grouping_is_pairwise_and_keeps_independent_sources_separate() -> None:
    from zcu_tools.simulate import baths

    assert callable(getattr(baths, "grouped_rates", None)), "bath grouping is missing"
    energy = np.array([0.0, 1.0, 4.0, 5.006, 9.0, 10.012])
    op = np.zeros((6, 6), dtype=complex)
    op[0, 1] = op[2, 3] = op[4, 5] = 1
    op += op.conj().T
    # Cold down rate is about 0.08/ns. Spacing 0.006 GHz is inside its
    # half-width, but 0.012 GHz is outside (after conversion to rad/ns).
    channel = baths.CapacitiveLoss(0.8, 1000)
    gamma = np.zeros(op.shape)
    grouped = baths.grouped_rates(
        energy, (baths.BathSource(op, channel),), gamma, temperature_k=0, k=1
    )
    assert len(grouped.groups) == 1 and len(grouped.groups[0]) == 2
    assert grouped.rejected_groups == 0
    expected = baths.directional_rates(energy, op, channel, temperature_k=0)
    np.testing.assert_allclose(grouped.total_rates_per_ns, expected, rtol=0, atol=0)

    separate = []
    for target, source in [(0, 1), (2, 3), (4, 5)]:
        isolated = np.zeros_like(op)
        isolated[target, source] = isolated[source, target] = 1
        separate.append(baths.BathSource(isolated, channel))
    independent = baths.grouped_rates(
        energy, tuple(separate), gamma, temperature_k=0, k=1
    )
    assert independent.groups == ()
    np.testing.assert_allclose(
        independent.residual_rates_per_ns, expected, rtol=0, atol=0
    )
    filtered = baths.grouped_rates(
        energy,
        (baths.BathSource(op, channel),),
        gamma,
        temperature_k=0,
        k=1,
        minimum_rate_per_ns=0.09,
    )
    assert filtered.groups == ()
    np.testing.assert_allclose(filtered.residual_rates_per_ns, expected, rtol=0, atol=0)


def test_grouping_uses_the_smaller_total_linewidth_including_pure_dephasing() -> None:
    from zcu_tools.simulate import baths

    assert callable(getattr(baths, "grouped_rates", None)), "bath grouping is missing"
    energy = np.array([0.0, 1.0, 4.0, 5.01, 9.0])
    op = np.zeros((5, 5), dtype=complex)
    op[0, 1] = op[1, 0] = op[2, 3] = op[3, 2] = 1
    other = np.zeros_like(op)
    other[0, 3] = other[3, 0] = other[0, 4] = other[4, 0] = 1
    channel = baths.CapacitiveLoss(0.8, 1000)
    common_bath = baths.BathSource(op, channel)
    gamma = np.zeros((5, 5))
    gamma[0, 1] = gamma[1, 0] = 0.03
    # The first line's width exceeds the 0.063 rad/ns split; the second
    # is narrower unless the independent 3->0 leakage transition is present.
    narrow = baths.grouped_rates(energy, (common_bath,), gamma, temperature_k=0, k=1)
    assert narrow.groups == ()
    broad = baths.grouped_rates(
        energy,
        (common_bath, baths.BathSource(other, channel)),
        gamma,
        temperature_k=0,
        k=1,
    )
    assert len(broad.groups) == 1
    assert {(i, j) for i, j, _ in broad.groups[0]} == {(0, 1), (2, 3)}


@pytest.mark.parametrize("shared", ["target", "source"])
def test_nonmatching_near_lines_warn_and_are_counted_as_rejected(shared: str) -> None:
    from zcu_tools.simulate import baths

    assert callable(getattr(baths, "grouped_rates", None)), "bath grouping is missing"
    energy = np.array([0.0, 1.0, 1.001] if shared == "target" else [0.0, 0.001, 1.0])
    op = np.zeros((3, 3), dtype=complex)
    op[0, 2] = 1
    op[0, 1] = shared == "target"
    op[1, 2] = shared == "source"
    op += op.conj().T
    channel = baths.CapacitiveLoss(0.8, 1000)
    with pytest.warns(RuntimeWarning, match="2.*shared source or target"):
        grouped = baths.grouped_rates(
            energy,
            (baths.BathSource(op, channel),),
            np.zeros((3, 3)),
            temperature_k=0.08,
            k=1,
        )
    assert grouped.groups == ()
    assert grouped.rejected_groups == 2  # one candidate each for up and down
    np.testing.assert_allclose(
        grouped.residual_rates_per_ns,
        baths.directional_rates(energy, op, channel, temperature_k=0.08),
        rtol=0,
        atol=0,
    )


def test_markov_dephasing_collapse_matches_echo_and_photon_rates() -> None:
    from zcu_tools.simulate.dephasing import (
        dephasing_operators,
        flux_dephasing,
        photon_dephasing,
    )

    flux = flux_dephasing(np.array([[0.0, 2.0, -1.0]]), np.array([0.003]))
    expected_flux = (
        np.sqrt(np.log(2)) * 0.003 * np.array([[0, 2, 1], [2, 0, 3], [1, 3, 0]]) / 1000
    )
    np.testing.assert_allclose(flux, expected_flux, rtol=1e-14)
    photon = photon_dephasing(
        np.array([[0.0, 0.004, -0.002]]), np.array([0.002]), np.array([0.05])
    )
    assert photon[0, 1] == pytest.approx(8e-8, rel=1e-12)
    gamma = flux + photon
    rho = np.ones((3, 3), dtype=complex) / 3
    change = np.zeros_like(rho)
    for c in dephasing_operators(gamma):
        loss = c.conj().T @ c
        change += c @ rho @ c.conj().T - (loss @ rho + rho @ loss) / 2
    np.testing.assert_allclose(change, -gamma * rho, atol=1e-16, rtol=0)
    np.testing.assert_allclose(np.diag(change), 0, atol=1e-17, rtol=0)
