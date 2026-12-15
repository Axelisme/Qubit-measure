"""Shared eigensolve for the ADC's cavity mode factorizations."""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

_ComplexArray = NDArray[np.complex128]


class CavityModeBasis(NamedTuple):
    """Per-state eigenvalues, right eigenvectors, their inverse, and worst condition."""

    eigenvalues: _ComplexArray
    basis: _ComplexArray
    inverse: _ComplexArray
    condition: float


def cavity_mode_basis(
    matrices: _ComplexArray, *, max_condition: float
) -> CavityModeBasis | None:
    """Diagonalize (state, cavity, cavity) matrices with a conditioned basis.

    Return None if the solve fails or the basis condition exceeds the caller's
    limit.
    """
    try:
        values, vectors = np.linalg.eig(matrices)
        eigenvalues = np.asarray(values, dtype=np.complex128)
        basis = np.asarray(vectors, dtype=np.complex128)
        condition = float(np.max(np.linalg.cond(basis)))
        if not np.isfinite(condition) or condition > max_condition:
            return None
        inverse = np.asarray(np.linalg.inv(basis), dtype=np.complex128)
    except np.linalg.LinAlgError:
        return None
    return CavityModeBasis(eigenvalues, basis, inverse, condition)
