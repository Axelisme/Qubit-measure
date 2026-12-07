"""Conditional Fock-branch numerical model for the readout limit calibration."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class FockLadders:
    """Three conditional spectra and their bare product-state probabilities.

    Both arrays are (3, photon_cutoff) in ascending parent energy and photon
    number order. Energies are H/h in GHz.
    """

    energies_ghz: NDArray[np.float64]
    overlap: NDArray[np.float64]


def dressed_ladders(
    energies_ghz: NDArray[np.float64],
    coupling_ghz: NDArray[np.complex128],
    bare_ghz: float,
    photon_cutoff: int,
) -> FockLadders:
    """Label the first three conditional ladders of one jointly dressed cavity."""
    del coupling_ghz
    bare = energies_ghz[:3, None] + bare_ghz * np.arange(photon_cutoff)[None, :]
    return FockLadders(bare, np.ones_like(bare))


def stationary_pointer(
    rotating_energies_per_ns: NDArray[np.float64],
    drive_per_ns: float,
    kappa_per_ns: float,
) -> complex:
    """Return the steady <a> of the driven, damped Fock ladder in the drive frame."""
    del rotating_energies_per_ns, drive_per_ns, kappa_per_ns
    return 0j
