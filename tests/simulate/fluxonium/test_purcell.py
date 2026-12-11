from __future__ import annotations

import numpy as np
import pytest
import scipy.constants as sc
import zcu_tools.simulate.fluxonium as fluxonium
import zcu_tools.simulate.fluxonium.coherence as coherence
from zcu_tools.simulate.fluxonium.coherence import purcell as purcell_module
from zcu_tools.simulate.fluxonium.coherence.purcell import purcell


@pytest.mark.parametrize("temperature", [0.0, 0.04])
def test_dressed_purcell_rates_use_bath_direction_and_source_photon_weights(
    temperature: float,
) -> None:
    energies = np.array([[0.0, 5.0], [1.0, 6.0], [3.0, 8.0]])
    lowering = np.zeros((6, 6), dtype=complex)
    lowering[0, 2] = 0.4j  # |1,0> to |0,0>, a 1 GHz drop.
    lowering[4, 3] = 0.2  # |1,1> to |2,0>, a 3 GHz drop.
    lowering[5, 0] = 10j  # An a matrix element with the wrong energy sign.
    kappa = 0.012

    rates = purcell_module.dressed_purcell_rates(
        energies,
        lowering,
        frequency_ghz=5.0,
        kappa_per_ns=kappa,
        temperature_k=temperature,
    )
    doubled = purcell_module.dressed_purcell_rates(
        energies,
        lowering,
        frequency_ghz=5.0,
        kappa_per_ns=2 * kappa,
        temperature_k=temperature,
    )

    if temperature:
        beta = sc.h * 1e9 / (sc.k * temperature)
        p0 = 1 - np.exp(-5 * beta)
        p1 = p0 * np.exp(-5 * beta)
        bose1, bose3 = 1 / np.expm1(beta), 1 / np.expm1(3 * beta)
    else:
        p0, p1 = 1.0, 0.0
        bose1 = bose3 = 0.0

    expected = kappa * np.array(
        [
            [0.0, p0 * 0.16 * (bose1 + 1), 0.0],
            [p0 * 0.16 * bose1, 0.0, p0 * 0.04 * bose3],
            [0.0, p1 * 0.04 * (bose3 + 1), 0.0],
        ]
    )
    np.testing.assert_allclose(rates, expected, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(doubled, 2 * expected, rtol=1e-12, atol=0.0)


def test_dressed_purcell_rates_reject_unassigned_energy() -> None:
    with pytest.raises(ValueError, match="finite"):
        purcell_module.dressed_purcell_rates(
            np.array([[0.0], [np.nan]]),
            np.zeros((2, 2), dtype=complex),
            frequency_ghz=6.0,
            kappa_per_ns=0.01,
            temperature_k=0.04,
        )


def test_purcell_export_uses_correct_spelling() -> None:
    assert (
        fluxonium.calculate_purcell_t1_vs_flux is coherence.calculate_purcell_t1_vs_flux
    )
    assert "calculate_purcell_t1_vs_flux" in fluxonium.__all__
    assert "calculate_percell_t1_vs_flux" not in fluxonium.__all__
    assert not hasattr(fluxonium, "calculate_percell_t1_vs_flux")


def test_purcell_t1_scales_inversely_with_resonator_linewidth() -> None:
    fluxs = np.array([0.2, 0.35], dtype=np.float64)
    first = fluxonium.calculate_purcell_t1_vs_flux(
        fluxs,
        bare_rf=5.0,
        kappa=0.001,
        g=0.05,
        Temp=0.04,
        params=(4.0, 1.0, 0.5),
        progress=False,
    )
    second = fluxonium.calculate_purcell_t1_vs_flux(
        fluxs,
        bare_rf=5.0,
        kappa=0.002,
        g=0.05,
        Temp=0.04,
        params=(4.0, 1.0, 0.5),
        progress=False,
    )

    assert first.shape == second.shape == (2,)
    assert first.dtype == second.dtype == np.float64
    for result in (first, second):
        assert np.all(np.isfinite(result))
        assert np.all(result > 0)
    np.testing.assert_allclose(
        2 * np.asarray(second), np.asarray(first), rtol=1e-12, atol=0.0
    )


@pytest.mark.parametrize(
    "temperature",
    [0.0, 0.04, 0.08],
    ids=["zero-temperature", "thermal-40mK", "thermal-80mK"],
)
def test_purcell_sweep_matches_lc_equilibrium_t1_in_si(temperature: float) -> None:
    ec_ghz, el_ghz = 0.3, 1.5
    bare_rf_ghz, coupling_ghz, linewidth_ghz = 5.0, 0.001, 0.001

    # EJ=0 is an LC oscillator: derive its frequency and charge dipole in SI,
    # independently of scqubits and the Purcell implementation.
    capacitance = sc.e**2 / (2 * sc.h * ec_ghz * 1e9)
    inductance = (sc.hbar / (2 * sc.e)) ** 2 / (sc.h * el_ghz * 1e9)
    qubit_hz = 1 / (2 * np.pi * np.sqrt(inductance * capacitance))
    charge_dipole_squared = sc.h * qubit_hz / (16 * sc.h * ec_ghz * 1e9)
    mixing_squared = (
        (coupling_ghz * 1e9) ** 2
        * charge_dipole_squared
        / (qubit_hz - bare_rf_ghz * 1e9) ** 2
    )
    spontaneous_rate_per_second = 2 * np.pi * linewidth_ghz * 1e9 * mixing_squared
    # For an LC mode coupled to a thermal bath, Gamma_eg=Gamma0*(n_B+1)
    # and Gamma_ge=Gamma0*n_B. Their sum is Gamma0*coth(h*nu_q/(2*k_B*T)).
    # Derive its reciprocal directly from SI constants, not directional helpers.
    inverse_thermal_sum = (
        1.0 if temperature == 0 else np.tanh(sc.h * qubit_hz / (2 * sc.k * temperature))
    )
    expected_ns = 1e9 * inverse_thermal_sum / spontaneous_rate_per_second
    # Resonator photons are spectators for this harmonic qubit-mode transition.
    # Even at 80 mK the omitted geometric thermal tail is below 1e-13.
    # The reverse rate makes equilibrium T1 shorter than e-to-g escape.
    try:
        actual = fluxonium.calculate_purcell_t1_vs_flux(
            np.array([0.0, 0.3]),
            bare_rf=bare_rf_ghz,
            kappa=linewidth_ghz,
            g=coupling_ghz,
            Temp=temperature,
            params=(0.0, ec_ghz, el_ghz),
            progress=False,
        )
    except ZeroDivisionError:
        pytest.fail("Temp=0 must retain spontaneous decay, not divide by temperature")

    assert actual.shape == (2,)
    assert actual.dtype == np.float64
    # First-order admixture has relative corrections of order g²/Δ².
    np.testing.assert_allclose(np.asarray(actual), expected_ns, rtol=1e-5, atol=0.0)


def test_dressed_purcell_01_matches_legacy_directional_rates() -> None:
    from qutip import destroy, qeye, tensor
    from scqubits.core.fluxonium import Fluxonium
    from scqubits.core.hilbert_space import HilbertSpace
    from scqubits.core.oscillator import Oscillator

    qubit = Fluxonium(4.0, 1.0, 1.0, flux=0.4, cutoff=20, truncated_dim=3)
    frequency, coupling, kappa, temperature = 6.0, 0.03, 0.006, 0.04
    photons = np.arange(4)
    resonator = Oscillator(E_osc=frequency, truncated_dim=len(photons))
    system = HilbertSpace([qubit, resonator])
    system.add_interaction(
        g=coupling, op1=qubit.n_operator, op2=resonator.creation_operator, add_hc=True
    )
    energies, vectors = system.eigensys(evals_count=qubit.truncated_dim * len(photons))
    _, resonator_vectors = resonator.eigensys(evals_count=len(photons))
    columns = np.asarray([vector.full().ravel() for vector in vectors]).T
    # Weak mixing makes each bare label's dominant overlap unique in this fixture.
    overlaps = np.abs(columns) ** 2
    labels = overlaps.argmax(axis=1)
    assert np.all(overlaps[np.arange(len(labels)), labels] > 0.5)
    labeled_energies = energies[labels].reshape(-1, len(photons))
    labeled_vectors = vectors[labels].reshape(-1, len(photons))
    columns = columns[:, labels]
    lowering = tensor(qeye(qubit.truncated_dim), destroy(len(photons))).full()
    rates = purcell_module.dressed_purcell_rates(
        labeled_energies,
        columns.conj().T @ lowering @ columns,
        frequency_ghz=frequency,
        kappa_per_ns=kappa,
        temperature_k=temperature,
    )
    expected = []
    for target, source in ((0, 1), (1, 0)):
        lifetime = purcell(
            labeled_energies[target],
            labeled_vectors[target],
            labeled_energies[source],
            labeled_vectors[source],
            resonator_vectors,
            bare_rf=frequency,
            kappa=kappa / (2 * np.pi),
            Temp=temperature,
            ns=photons,
            fluxonium=qubit,
            resonator=resonator,
        )
        expected.append(float(1 / lifetime))
    actual = rates[[0, 1], [1, 0]]
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-10,
        atol=0,
        err_msg=f"dressed rates {actual.tolist()}, legacy rates {expected} (1/ns)",
    )


def test_purcell_matched_pair_obeys_thermal_detailed_balance() -> None:
    from scqubits.core.fluxonium import Fluxonium
    from scqubits.core.hilbert_space import HilbertSpace
    from scqubits.core.oscillator import Oscillator

    # An uncoupled resonator pair is an exact dressed-state pair with unit
    # lowering/raising dipole. Both evaluations use the same n=0 thermal weight,
    # rather than comparing multi-frequency aggregates with different weights.
    qubit = Fluxonium(0.0, 0.3, 1.5, flux=0.0, cutoff=20, truncated_dim=2)
    resonator = Oscillator(E_osc=1.25, truncated_dim=2)
    energies, vectors = HilbertSpace([qubit, resonator]).eigensys(evals_count=2)
    _, resonator_vectors = resonator.eigensys(evals_count=2)
    low_energies, high_energies = energies[:1], energies[1:2]
    low_vectors, high_vectors = vectors[:1], vectors[1:2]
    temperature = 0.04
    downward_ns = purcell(
        low_energies,
        low_vectors,
        high_energies,
        high_vectors,
        resonator_vectors,
        bare_rf=1.25,
        kappa=0.001,
        Temp=temperature,
        ns=np.array([0], dtype=np.int64),
        fluxonium=qubit,
        resonator=resonator,
    )
    upward_ns = purcell(
        high_energies,
        high_vectors,
        low_energies,
        low_vectors,
        resonator_vectors,
        bare_rf=1.25,
        kappa=0.001,
        Temp=temperature,
        ns=np.array([0], dtype=np.int64),
        fluxonium=qubit,
        resonator=resonator,
    )

    expected_rate_ratio = np.exp(-sc.h * 1.25e9 / (sc.k * temperature))
    np.testing.assert_allclose(
        downward_ns / upward_ns, expected_rate_ratio, rtol=1e-12, atol=0.0
    )
