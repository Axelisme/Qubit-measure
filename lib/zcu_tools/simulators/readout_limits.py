"""Dispersive readout limits shared by the runtime adapters and calibration toy."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class CriticalPhotonNumbers:
    """Per-source-level minima and their limiting target-level indices.

    photons: shape (states,), dimensionless; infinity means no coupled target.
    neighbors: shape (states,), target indices, with -1 for no coupled target.
    """

    photons: NDArray[np.float64]
    neighbors: NDArray[np.int64]


def critical_photon_numbers(
    energies_ghz: NDArray[np.float64],
    charge_matrix: NDArray[np.float64] | NDArray[np.complex128],
    bare_frequency_ghz: float,
    charge_coupling_ghz: float,
) -> CriticalPhotonNumbers:
    """Compute the minimum rotating or counter-rotating limit of each level."""
    raise NotImplementedError("critical photon numbers are not calculated")
