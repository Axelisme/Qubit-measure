"""Single-circuit model facts, fixed-coordinate projection and physical baths."""

import numpy as np
import pytest
import scipy.constants as sc
from numpy.testing import assert_allclose
from zcu_tools.simulate import fluxonium
from zcu_tools.simulate.evolution import DriveSource
from zcu_tools.simulate.resonator_mode import ResonatorModeInput, build_resonator_mode


def test_joint_resonator_uses_native_cutoff_and_public_labels():
    params = (4.0, 1.0, 1.0)
    circuit = fluxonium.SingleFluxoniumModel(
        params, 0.5, cutoff=12, retained_levels=3, temperature_k=0
    )
    resonator = fluxonium.DispersiveResonator(6.0, 0.08, 2 * np.pi * 0.005)
    native = fluxonium.calculate_oscillator_operators(params, cutoff=12)
    drives = {"xy": native.charge}
    expected = build_resonator_mode(
        ResonatorModeInput(
            hamiltonian_ghz=(
                native.static_ghz
                + np.cos(2 * np.pi * circuit.dc_flux) * native.cosine_ghz
                + np.sin(2 * np.pi * circuit.dc_flux) * native.sine_ghz
            ),
            coupling_ghz=0.08 * native.charge,
            drive_operators_ghz=drives,
            retained_labels=tuple((q, k) for q in range(3) for k in range(3)),
            frequency_ghz=6.0,
            decay_per_ns=2 * np.pi * 0.005,
            qubit_rates_per_ns=np.zeros((12, 12)),
            level=(0,),
        )
    )
    joint = circuit.joint_resonator_model((0,), resonator, drive_operators_ghz=drives)
    assert joint.label_to_index == expected.label_to_index
    assert joint.index_to_label == expected.index_to_label
    assert set(joint.label_to_index) == {(q, k) for q in range(3) for k in range(3)}
    assert joint.model.energies_ghz.shape == (9,)
    assert_allclose(joint.model.energies_ghz, expected.model.energies_ghz, atol=1e-12)
    assert joint.model.drives[0].name == "xy"
    assert_allclose(
        joint.model.drives[0].in_phase_ghz,
        expected.model.drives[0].in_phase_ghz,
        atol=1e-12,
    )
    assert_allclose(joint.model.rates_per_ns, expected.model.rates_per_ns, atol=1e-12)
    assert_allclose(joint.model.eigenvectors, np.eye(9), atol=1e-12)


@pytest.mark.parametrize("level", [(0,), (-190,)])
def test_joint_resonator_chi_matches_readout_and_ignores_equilibrium_photons(level):
    circuit = fluxonium.SingleFluxoniumModel(
        (4.0, 1.0, 1.0), 0.5, cutoff=12, retained_levels=3, temperature_k=0.04
    )
    resonator = fluxonium.DispersiveResonator(6.0, 0.08, 2 * np.pi * 0.005)
    joint = circuit.joint_resonator_model(
        level, resonator, drive_operators_ghz={}, photon_cutoff=4
    )
    at_flux = fluxonium.SingleFluxoniumModel(
        circuit.params,
        circuit.dc_flux + 1e-3 * level[0],
        cutoff=12,
        retained_levels=3,
        temperature_k=0.04,
    )
    frequencies = at_flux.readout_frequencies_ghz(resonator)
    energies = joint.model.energies_ghz
    for q in range(3):
        pull = (
            energies[joint.label_to_index[(q, 1)]]
            - energies[joint.label_to_index[(q, 0)]]
        )
        assert pull == pytest.approx(frequencies[q], abs=1e-10)
    hot = circuit.joint_resonator_model(
        level,
        fluxonium.DispersiveResonator(
            6.0, 0.08, 2 * np.pi * 0.005, thermal_occupation=0.5
        ),
        drive_operators_ghz={},
        photon_cutoff=4,
    )
    assert_allclose(hot.model.rates_per_ns, joint.model.rates_per_ns, atol=1e-15)
    assert_allclose(hot.model.dephasing_per_ns, 0, atol=1e-15)
    # No thermal upward 0->1 Purcell channel is added to the explicit resonator.
    assert_allclose(np.tril(hot.model.rates_per_ns), 0, atol=1e-15)


def test_joint_resonator_preserves_intrinsic_thermal_t1_without_photon_dephasing():
    circuit = fluxonium.SingleFluxoniumModel(
        (0.0, 0.3, 1.5), 0.5, cutoff=8, retained_levels=3, temperature_k=0.02
    )
    joint = circuit.joint_resonator_model(
        (0,),
        fluxonium.DispersiveResonator(6.0, 0.0, 0.03, thermal_occupation=0.5),
        drive_operators_ghz={},
        noise=fluxonium.FluxoniumNoise(q_cap=1e6),
    )
    rates = joint.model.rates_per_ns
    # Independent SI LC energy lifetime and Bose detailed balance, not a second
    # projection of the adapter's own rates.
    ratio = np.exp(-0.04799243073366221 * np.sqrt(8 * 0.3 * 1.5) / 0.02)
    down = (1 / 83882.020174145) / (1 - ratio)
    for k in range(3):
        g, e, f = (joint.label_to_index[(q, k)] for q in range(3))
        assert rates[g, e] == pytest.approx(down, rel=2e-10)
        assert rates[e, g] == pytest.approx(down * ratio, rel=2e-10)
        assert rates[e, f] == pytest.approx(2 * down, rel=2e-10)
    assert_allclose(joint.model.dephasing_per_ns, 0, atol=1e-15)


@pytest.mark.parametrize(("flux", "frequency"), [(0.5, 0.58), (0.0, 5.4)])
def test_model_spectrum_and_charge_match_single_fluxonium_facts(flux, frequency):
    assert hasattr(fluxonium, "SingleFluxoniumModel"), "single circuit model is missing"
    model = fluxonium.SingleFluxoniumModel(
        (4.0, 1.0, 1.0), flux, cutoff=30, retained_levels=3, temperature_k=0
    )
    energy, vectors = model.eigensystem(flux)
    assert energy[1] - energy[0] == pytest.approx(frequency, abs=0.08)
    assert_allclose(vectors.conj().T @ vectors, np.eye(3), atol=1e-12)
    assert_allclose(energy, model.energies_ghz, atol=1e-12)
    if flux == 0.5:
        assert abs(model.charge_operator()[0, 1]) == pytest.approx(0.16, abs=0.01)


@pytest.mark.parametrize("cutoff", [18, 30])
def test_cutoff_aware_helpers_reconstruct_native_hamiltonian(cutoff):
    assert hasattr(fluxonium, "calculate_oscillator_operators"), "operators are missing"
    assert hasattr(fluxonium, "calculate_eigensystem"), "eigensystem is missing"
    params = (4.0, 1.0, 1.0)
    operators = fluxonium.calculate_oscillator_operators(params, cutoff=cutoff)
    energy, vectors = fluxonium.calculate_eigensystem(
        params, 0.31, cutoff=cutoff, evals_count=4
    )
    hamiltonian = (
        operators.static_ghz
        + np.cos(2 * np.pi * 0.31) * operators.cosine_ghz
        + np.sin(2 * np.pi * 0.31) * operators.sine_ghz
    )
    assert vectors.shape == (cutoff, 4)
    assert operators.charge.shape == (cutoff, cutoff)
    assert_allclose(vectors.conj().T @ vectors, np.eye(4), atol=1e-12)
    assert_allclose(hamiltonian @ vectors, vectors * energy, atol=2e-12)
    assert_allclose(
        energy,
        fluxonium.calculate_energy(params, 0.31, cutoff=cutoff, evals_count=4),
        atol=1e-12,
    )


def test_flux_expansion_and_secular_drives_share_fixed_dc_coordinates():
    assert hasattr(fluxonium, "SingleFluxoniumModel"), "single circuit model is missing"
    model = fluxonium.SingleFluxoniumModel(
        (4.0, 1.0, 1.0), 0.5, cutoff=18, retained_levels=18, temperature_k=0
    )
    expansion = model.flux_expansion()
    x = 0.02 * model.charge_operator()
    drive = DriveSource("xy", x, -0.5 * x)
    for flux, level in [(0.5, (0,)), (0.31, (-190,)), (0.0, (-500,))]:
        reconstructed = expansion.static.copy()
        for term in expansion.terms:
            assert term.loop == 0
            factor = {
                "cos_2pi": np.cos(2 * np.pi * flux),
                "sin_2pi": np.sin(2 * np.pi * flux),
            }[term.kind]
            reconstructed += factor * term.matrix
        assert_allclose(reconstructed, model.hamiltonian(flux), atol=2e-12)
        secular = model.secular_model(level, (drive,))
        assert_allclose(
            secular.energies_ghz,
            fluxonium.calculate_energy(
                (4.0, 1.0, 1.0), flux, cutoff=18, evals_count=18
            ),
            atol=2e-12,
        )
        v = secular.eigenvectors
        assert_allclose(
            v.conj().T @ reconstructed @ v, np.diag(secular.energies_ghz), atol=2e-12
        )
        assert_allclose(secular.drives[0].in_phase_ghz, v.conj().T @ x @ v, atol=1e-12)
        assert_allclose(
            secular.drives[0].quadrature_ghz, -0.5 * v.conj().T @ x @ v, atol=1e-12
        )


def test_default_flux_excursion_retains_low_spectrum_within_ten_khz():
    assert hasattr(fluxonium, "SingleFluxoniumModel"), "single circuit model is missing"
    # At cutoff 40, 20 DC states miss the endpoint by 10.9696 kHz; 21 is the
    # smallest projection meeting the 10 kHz absolute lowest-three-level budget.
    model = fluxonium.SingleFluxoniumModel(
        (4.0, 1.0, 1.0), 0.5, cutoff=40, retained_levels=21, temperature_k=0
    )
    for flux in np.linspace(0.5, 0.7, 21):
        projected, _ = model.eigensystem(float(flux))
        direct = fluxonium.calculate_energy(
            (4.0, 1.0, 1.0), float(flux), cutoff=40, evals_count=3
        )
        assert_allclose(projected[:3], direct, rtol=0, atol=1e-5)


def test_lc_capacitive_rates_have_si_lifetime_and_thermal_detailed_balance():
    assert hasattr(fluxonium, "SingleFluxoniumModel"), "single circuit model is missing"
    model = fluxonium.SingleFluxoniumModel(
        (0.0, 0.3, 1.5), 0.5, cutoff=12, retained_levels=3, temperature_k=0.02
    )
    noise = fluxonium.FluxoniumNoise(q_cap=1e6)
    secular = model.secular_model((0,), noise=noise)
    gap = np.sqrt(8 * 0.3 * 1.5)
    # LC energy lifetime RC=Q/omega; Bose occupation modifies each direction.
    thermal_ratio = np.exp(-0.04799243073366221 * gap / 0.02)
    down = (1 / 83882.020174145) / (1 - thermal_ratio)
    assert secular.rates_per_ns[0, 1] == pytest.approx(down, rel=2e-10)
    assert secular.rates_per_ns[1, 0] == pytest.approx(down * thermal_ratio, rel=2e-10)
    assert secular.rates_per_ns[1, 2] == pytest.approx(2 * down, rel=2e-10)
    assert_allclose(np.diag(secular.rates_per_ns), 0)
    assert_allclose(secular.dephasing_per_ns, 0)
    source = model.model_source(noise=noise)
    weights = np.array([1, thermal_ratio, thermal_ratio**2])
    assert_allclose(
        source.initial_density, np.diag(weights / weights.sum()), atol=1e-12
    )


def _purcell_reference_totals(model, resonator, beta):
    from qutip import Qobj, destroy, num, qeye, tensor

    # Independent QuTiP product Hamiltonian in the three-level DC energy basis.
    levels, photons = 3, 6
    qubit = Qobj(np.diag(model.energies_ghz))
    a = tensor(qeye(levels), destroy(photons))
    hamiltonian = (
        tensor(qubit, qeye(photons))
        + resonator.frequency_ghz * tensor(qeye(levels), num(photons))
        + resonator.g_ghz
        * tensor(Qobj(model.charge_operator()), qeye(photons))
        * (a + a.dag())
    )
    energy, states = hamiltonian.eigenstates()
    vectors = np.stack([state.full().ravel() for state in states])
    overlaps = np.abs(vectors.T) ** 2
    labels = overlaps.argmax(axis=1)
    assert np.all(overlaps[np.arange(len(labels)), labels] > 0.5)
    photon_ratio = np.exp(-beta * resonator.frequency_ghz)
    lowering, raising = a.full(), a.dag().full()

    def escape(target, source):
        rate = 0.0
        for n in range(photons):
            i = labels[source * photons + n]
            for m in range(photons):
                j = labels[target * photons + m]
                gap = energy[i] - energy[j]
                bose = 1 / np.expm1(beta * abs(gap))
                operator = lowering if gap > 0 else raising
                amplitude = np.vdot(vectors[j], operator @ vectors[i])
                rate += photon_ratio**n * (bose + (gap > 0)) * abs(amplitude) ** 2
        return resonator.kappa_per_ns * (1 - photon_ratio) * rate

    return {(low, 2): escape(low, 2) + escape(2, low) for low in range(2)}


@pytest.mark.parametrize("temperature", [0.0, 0.04])
def test_purcell_preserves_01_and_matches_all_multilevel_rates(temperature):
    model = fluxonium.SingleFluxoniumModel(
        (4.0, 1.0, 1.0), 0.4, cutoff=30, retained_levels=3, temperature_k=temperature
    )
    resonator = fluxonium.DispersiveResonator(6.0, 0.03, 0.006)
    secular = model.secular_model((0,), resonator=resonator)
    t1 = fluxonium.calculate_purcell_t1_vs_flux(
        np.array([0.4]),
        6.0,
        0.006 / (2 * np.pi),
        0.03,
        temperature,
        (4.0, 1.0, 1.0),
        progress=False,
    )[0]
    beta = sc.h * 1e9 / (sc.k * temperature) if temperature else np.inf
    totals = _purcell_reference_totals(model, resonator, beta)
    totals[0, 1] = 1 / t1
    expected = np.zeros((3, 3))
    for (low, high), total in totals.items():
        assert total > 0
        ratio = np.exp(-beta * (model.energies_ghz[high] - model.energies_ghz[low]))
        expected[low, high] = total / (1 + ratio)
        expected[high, low] = total * ratio / (1 + ratio)
    assert_allclose(secular.rates_per_ns, expected, rtol=1e-10, atol=0)


def test_readout_pulls_match_independent_dressed_spectrum_and_flux_dephasing():
    assert hasattr(fluxonium, "SingleFluxoniumModel"), "single circuit model is missing"
    model = fluxonium.SingleFluxoniumModel(
        (4.0, 1.0, 1.0), 0.4, cutoff=30, retained_levels=3, temperature_k=0
    )
    resonator = fluxonium.DispersiveResonator(6.0, 0.03, 0.006)
    frequencies = model.readout_frequencies_ghz(resonator)
    reference = fluxonium.calculate_dispersive((4.0, 1.0, 1.0), 0.4, 6.0, 0.03)
    assert frequencies.shape == (3,)
    assert_allclose(frequencies[:2], reference, atol=2e-8)
    pure = model.secular_model((0,), noise=fluxonium.FluxoniumNoise(aphi=1e-6))
    assert pure.dephasing_per_ns[0, 1] > 0
    assert_allclose(pure.dephasing_per_ns, pure.dephasing_per_ns.T, atol=1e-14)
    assert_allclose(np.diag(pure.dephasing_per_ns), 0)


@pytest.mark.parametrize(
    ("params", "flux", "cutoff", "retained"),
    [
        ((4, -1, 1), 0.5, 30, 3),
        ((4, 1, 1), np.nan, 30, 3),
        ((4, 1, 1), 0.5, 2, 3),
        ((4, 1, 1), 0.5, 30, 0),
    ],
)
def test_model_rejects_invalid_circuit_flux_and_truncations(
    params, flux, cutoff, retained
):
    assert hasattr(fluxonium, "SingleFluxoniumModel"), "single circuit model is missing"
    with pytest.raises(ValueError, match="circuit|flux|retained_levels|cutoff"):
        fluxonium.SingleFluxoniumModel(
            params, flux, cutoff=cutoff, retained_levels=retained, temperature_k=0
        )
