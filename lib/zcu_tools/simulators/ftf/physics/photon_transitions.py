"""FTF physical inputs for photon-induced transitions."""

from zcu_tools.simulate.photon_transitions import PhotonModel
from zcu_tools.simulate.photon_transitions import (
    transfer_from_rates as transfer_from_rates,
)

from .model import JointModel
from .parameters import Resonator


def photon_model(
    joint: JointModel, resonators: tuple[Resonator, Resonator], cavity: int
) -> PhotonModel:
    """Describe the transitions that light in one readout cavity can induce.

    resonators is the physical (R1, R2) pair, and cavity is the zero-based index
    of the lit one. Any other index raises ValueError. The model uses every
    retained state of joint in DC energy order, all of its directional baths and
    the Purcell loss of both cavities. Invalid baths propagate their errors.
    """
    if cavity not in (0, 1):
        raise ValueError("expected cavity index 0 or 1")
    energy, vectors = joint.eigensystem(joint.dc_flux)
    resonator = resonators[cavity]
    (coupling,) = joint.readout_couplings_ghz(resonator.charge_coefficients_ghz)
    return PhotonModel(
        energies_ghz=energy,
        frequency_ghz=resonator.frequency_ghz,
        coupling_ghz=vectors.conj().T @ coupling @ vectors,
        sources=joint.dc_bath_sources(resonators),
        temperature_k=joint.temperature_k,
        vacuum_rates_per_ns=joint.readout_rates_per_ns(resonators),
    )
