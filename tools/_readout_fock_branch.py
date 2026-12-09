"""Conditional Fock-branch numerical model for the readout limit calibration."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class FockLadders:
    """Three dressed ladders ordered by bare parent energy and photon number.

    energies_ghz is H/h in GHz and overlap is the bare product-state
    probability, both of shape (3, photon_cutoff). transitions has shape
    (3, photon_cutoff - 1) and gives |<k,n|a|k,n+1>| in the dressed basis.
    """

    energies_ghz: NDArray[np.float64]
    overlap: NDArray[np.float64]
    transitions: NDArray[np.float64]


def dressed_ladders(
    energies_ghz: NDArray[np.float64],
    coupling_ghz: NDArray[np.complex128],
    bare_ghz: float,
    photon_cutoff: int,
) -> FockLadders:
    """Label three ladders by maximum total overlap with bare product states.

    Supply at least three ascending parent energies and their square Hermitian
    coupling (including the GHz scale), a bare cavity frequency in GHz, and a
    cutoff of at least two. Each label takes a distinct eigenstate. At strong
    mixing, overlap quantifies ambiguity rather than guaranteeing a good label.
    """
    if len(energies_ghz) < 3 or photon_cutoff < 2:
        raise ValueError("Fock ladders need three parent levels and two photon states")
    photons = np.arange(photon_cutoff)
    weights = np.sqrt(photons[1:])
    position = np.diag(weights, 1) + np.diag(weights, -1)
    bare = energies_ghz[:, None] + bare_ghz * photons[None, :]
    hamiltonian = np.kron(coupling_ghz, position)
    hamiltonian.flat[:: hamiltonian.shape[0] + 1] += bare.ravel()
    dressed, vectors = np.linalg.eigh(hamiltonian)

    probabilities = np.abs(vectors[: 3 * photon_cutoff]) ** 2
    bare_index, dressed_index = linear_sum_assignment(probabilities, maximize=True)
    labeled = vectors[:, dressed_index].T.reshape(3, photon_cutoff, *bare.shape)
    # The phase of each adjacent ladder element can be absorbed into the state
    # phases. Keep that same gauge for the drive, damping, and measured field.
    transitions = np.einsum(
        "knqp,knqp,p->kn",
        labeled[:, :-1, :, :-1].conj(),
        labeled[:, 1:, :, 1:],
        weights,
        optimize=True,
    )
    return FockLadders(
        energies_ghz=dressed[dressed_index].reshape(3, photon_cutoff),
        overlap=probabilities[bare_index, dressed_index].reshape(3, photon_cutoff),
        transitions=np.abs(transitions),
    )


def stationary_pointer(
    rotating_energies_per_ns: NDArray[np.float64],
    drive_per_ns: float,
    kappa_per_ns: float,
    *,
    transitions: NDArray[np.float64] | None = None,
) -> complex:
    """Return steady <a> (sqrt photons) for one ladder in the drive frame.

    Supply n-ordered energies in angular 1/ns, real drive amplitude in 1/ns,
    and positive total energy damping in 1/ns. The adjacent lowering elements
    use transitions[n] from |n+1> to |n>, or sqrt(n+1) for a bare harmonic ladder.
    The drive phase is chosen so a resonant harmonic pointer is real and positive.
    Raises ValueError if the ladder is too short or has no finite steady solution.
    """
    levels = len(rotating_energies_per_ns)
    if levels < 2 or not np.isfinite(kappa_per_ns) or kappa_per_ns <= 0:
        raise ValueError(
            "stationary pointer needs two photon states and positive damping"
        )
    if transitions is None:
        transitions = np.sqrt(np.arange(1, levels))
    if transitions.shape != (levels - 1,):
        raise ValueError("need one transition amplitude per adjacent pair")

    a = diags(transitions, 1, shape=(levels, levels), format="csc")
    adag = a.T
    number = adag @ a
    identity = eye(levels, format="csc")
    h = diags(rotating_energies_per_ns, format="csc") + 1j * drive_per_ns * (adag - a)
    # Column-major vec: vec(A rho B) = (B.T kron A) vec(rho).
    commutator = kron(identity, h, format="csc") - kron(h.T, identity, format="csc")
    loss = kron(identity, number, format="csc") + kron(number.T, identity, format="csc")
    damping = kron(a, a, format="csc") - loss / 2
    constrained = (commutator * -1j + damping * kappa_per_ns).tolil()
    # Replace the redundant vacuum population equation by trace(rho) = 1.
    constrained[0, :] = 0
    constrained[0, :: levels + 1] = 1
    rhs = np.zeros(levels * levels, dtype=np.complex128)
    rhs[0] = 1
    density = np.asarray(spsolve(constrained.tocsc(), rhs)).reshape(
        levels, levels, order="F"
    )
    if not np.isfinite(density).all():
        raise ValueError("Fock ladder has no finite stationary solution")
    return complex(transitions @ np.diagonal(density, offset=-1))
