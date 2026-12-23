"""Small photon models for tests of table ownership rather than table physics."""

import numpy as np
from zcu_tools.simulate.baths import BathSource, PurcellLoss
from zcu_tools.simulate.photon_transitions import PhotonModel


def two_level_model(temperature_k: float = 0.02) -> PhotonModel:
    """Couple two DC states to one lossy cavity; the temperature tells models apart."""
    coupling = np.array([[0, 0.1], [0.1, 0]], dtype=complex)
    return PhotonModel(
        energies_ghz=np.array([0.0, 4.5]),
        frequency_ghz=6.0,
        coupling_ghz=coupling,
        sources=(BathSource(coupling, PurcellLoss(6.0, 0.02)),),
        temperature_k=temperature_k,
        vacuum_rates_per_ns=np.zeros((2, 2)),
    )
