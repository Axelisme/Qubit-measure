"""Herald fractions from herald Qubit1/Qubit2 × terminal Qubit1/Qubit2 counts."""

import numpy as np
from numpy.typing import NDArray

from zcu_lab.v2.support.paired_counts import joint_probabilities


def herald_probabilities(sums: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return (..., 3, 3) herald probabilities from 81 counts.

    Sum over terminal Qubit1/Qubit2 first. The returned (g,g) cell is pass fraction.
    """
    return joint_probabilities(sums.sum(axis=(-2, -1)))
