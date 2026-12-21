import numpy as np

from zcu_tools.simulate import photon_transitions
from zcu_tools.simulate.baths import BathSource, PurcellLoss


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
