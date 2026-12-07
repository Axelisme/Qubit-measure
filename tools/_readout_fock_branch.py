"""Conditional Fock-branch numerical model for the readout limit calibration."""

import numpy as np
from numpy.typing import NDArray


def stationary_pointer(
    rotating_energies_per_ns: NDArray[np.float64],
    drive_per_ns: float,
    kappa_per_ns: float,
) -> complex:
    """Return the steady <a> of the driven, damped Fock ladder in the drive frame."""
    return 0j
