"""Compose and diagonalize a qubit plus a Fock-truncated quantum resonator."""

# ADR-0072: numeric composition belongs in simulate, not a physical model adapter.

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ResonatorEigensystem:
    """Product-space eigenpairs from diagonalize_resonator, without bare labels.

    energies_ghz: all eigenvalues H/h in ascending order, in GHz.
    vectors: normalized eigenvectors as columns in input qubit coordinates,
        with the photon label varying fastest. Column order matches energies_ghz.
    """

    energies_ghz: NDArray[np.float64]
    vectors: NDArray[np.complex128]
    _lowering: NDArray[np.float64] = field(repr=False)

    def project_lowering(
        self, indices: Sequence[int] | NDArray[np.intp]
    ) -> NDArray[np.complex128]:
        """Return the dimensionless annihilation matrix [target, source].

        indices is an ordered sequence or 1-D integer array of dressed state indices,
        each in [0, len(energies_ghz)). The matrix follows that order on both
        axes. An out-of-bounds index raises IndexError.
        """
        selected = self.vectors[:, indices]
        return selected.conj().T @ self._lowering @ selected


def diagonalize_resonator(
    qubit_hamiltonian_ghz: NDArray[np.float64] | NDArray[np.complex128],
    coupling_ghz: NDArray[np.complex128],
    frequency_ghz: float,
    photon_cutoff: int,
) -> ResonatorEigensystem:
    """Diagonalize H_q ⊗ I + I ⊗ f a†a + g ⊗ (a + a†), in GHz.

    Supply finite square Hermitian qubit H/h and coupling g matrices of the
    same size and basis, a finite positive bare mode frequency in GHz, and a
    positive number of Fock states (including photon 0). Callers validate these
    preconditions. No bare label selection is performed. Linear algebra errors
    propagate.
    """
    photons = np.eye(photon_cutoff)
    qubit = np.eye(len(qubit_hamiltonian_ghz))
    annihilation = np.diag(np.sqrt(np.arange(1, photon_cutoff)), 1)
    hamiltonian = (
        np.kron(qubit_hamiltonian_ghz, photons)
        + np.kron(qubit, frequency_ghz * annihilation.T @ annihilation)
        + np.kron(coupling_ghz, annihilation + annihilation.T)
    )
    energies, vectors = np.linalg.eigh(hamiltonian)
    lowering = np.asarray(np.kron(qubit, annihilation), dtype=np.float64)
    return ResonatorEigensystem(energies, vectors, lowering)
