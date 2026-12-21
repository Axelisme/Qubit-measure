import numpy as np
from zcu_tools.simulate import photon_transitions
from zcu_tools.simulate.baths import BathSource, PurcellLoss
from zcu_tools.simulate.fluxonium.model import SingleFluxoniumModel


def test_light_drives_transitions_only_with_cavity_coupling() -> None:
    # The diagonal bath cannot change the undriven DC populations.
    source = BathSource(np.diag([1.0, -1.0]).astype(complex), PurcellLoss(6.0, 0.02))
    durations = np.array([100.0])
    photons = np.full((1, 2), 4.0)
    for coupling in (0.0, 0.1):
        model = photon_transitions.PhotonModel(
            energies_ghz=np.array([0.0, 4.5]),
            frequency_ghz=6.0,
            coupling_ghz=np.array([[0, coupling], [coupling, 0]], dtype=complex),
            sources=(source,),
            temperature_k=0.02,
            vacuum_rates_per_ns=np.zeros((2, 2)),
        )
        table = photon_transitions.PhotonTable(model, max_photons=4.0)
        np.testing.assert_array_equal(
            table.transfer(np.zeros_like(photons), durations), np.eye(2)
        )
        transfer = table.transfer(photons, durations)
        if coupling == 0:
            np.testing.assert_allclose(transfer, np.eye(2), atol=1e-12)
        else:
            assert transfer[0, 1] + transfer[1, 0] > 0
            np.testing.assert_allclose(transfer.sum(axis=1), 1.0)


def test_ramp_through_a_narrow_purcell_resonance() -> None:
    circuit = SingleFluxoniumModel(
        (5.0, 1.1, 0.6), 0.55, cutoff=40, retained_levels=21, temperature_k=0.05
    )
    coupling = 0.03 * circuit.charge_operator()
    model = photon_transitions.PhotonModel(
        energies_ghz=circuit.energies_ghz,
        frequency_ghz=7.2,
        coupling_ghz=coupling,
        sources=(BathSource(coupling, PurcellLoss(7.2, 2 * np.pi * 0.0011)),),
        temperature_k=circuit.temperature_k,
        vacuum_rates_per_ns=np.zeros((21, 21)),
        single_flux_phi0=circuit.dc_flux,
    )
    table = photon_transitions.PhotonTable(model, max_photons=170.0)
    # Midpoint samples of a 212.5 ns ramp from vacuum to 170 photons.
    ramp = np.broadcast_to(np.linspace(0.1, 169.9, 850)[:, None], (850, 21))
    transfer = table.transfer(ramp, np.full(850, 0.25))
    # Refined amplitude spacings 0.0125 and 0.00625 agree within 5e-6.
    np.testing.assert_allclose(transfer[0, 9], 0.083285, atol=0.01, rtol=0)
