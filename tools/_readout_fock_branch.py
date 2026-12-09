"""Conditional Fock-branch numerical model for the readout limit calibration."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eig_banded
from scipy.optimize import linear_sum_assignment
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class FockLadders:
    """Three dressed ladders ordered by bare parent energy and photon number.

    energies_ghz is H/h in GHz and overlap is the bare product-state
    probability, both of shape (3, number of returned photon states). transitions gives
    |<k,n|a|k,n+1>| for each returned n that is below the global cutoff minus
    one, including the outgoing transition at the end of a partial span.
    """

    energies_ghz: NDArray[np.float64]
    overlap: NDArray[np.float64]
    transitions: NDArray[np.float64]


def dressed_ladders(
    energies_ghz: NDArray[np.float64],
    coupling_ghz: NDArray[np.complex128],
    bare_ghz: float,
    photon_cutoff: int,
    *,
    window_photons: int | None = None,
    photon_span: tuple[int, int] | None = None,
) -> FockLadders:
    """Label three ladders by maximum total overlap with bare product states.

    Supply at least three ascending parent energies and their square Hermitian
    coupling (including the GHz scale), a bare cavity frequency in GHz, and a
    cutoff of at least two. Each label takes a distinct eigenstate. At strong
    mixing, overlap quantifies ambiguity rather than guaranteeing a good label.
    With window_photons, solve in overlapping windows of at most that many
    photon states; labels are distinct within each window. Check approximation
    error against the dense solver or by widening windows. An optional
    photon_span is a nonempty half-open range within the global cutoff. It
    returns only those columns while keeping the same windows and boundaries
    as a whole-ladder solve. Dense solves do not accept a partial span.
    """
    if len(energies_ghz) < 3 or photon_cutoff < 2:
        raise ValueError("Fock ladders need three parent levels and two photon states")
    if window_photons is not None:
        if window_photons < 4:
            raise ValueError("a photon window needs at least four states")
        first, last = photon_span if photon_span is not None else (0, photon_cutoff)
        if not 0 <= first < last <= photon_cutoff:
            raise ValueError("photon span must be nonempty and within the cutoff")
        return _windowed_ladders(
            energies_ghz,
            coupling_ghz,
            bare_ghz,
            photon_cutoff,
            window_photons,
            (first, last),
        )
    if photon_span is not None:
        raise ValueError("a photon span requires a windowed solve")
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


def _windowed_ladders(
    energies: NDArray[np.float64],
    coupling: NDArray[np.complex128],
    bare: float,
    cutoff: int,
    width: int,
    span: tuple[int, int],
) -> FockLadders:
    first, last = span
    dressed = np.empty((3, last - first))
    overlap = np.empty_like(dressed)
    transition_end = min(last, cutoff - 1)
    transitions = np.empty((3, transition_end - first))
    halo = width // 4
    stride = width - 2 * halo
    parent = len(energies)
    coupling_rows, coupling_cols = np.indices(coupling.shape)
    # In photon-major order, the full parent coupling lies one block below
    # the diagonal. LAPACK stores H[i,j] at band[i-j,j] for i >= j.
    band_rows = parent + coupling_rows - coupling_cols
    row_norm = float(np.linalg.norm(coupling[:, :3], axis=0).max())
    for start in range(first // stride * stride, last, stride):
        stop = min(start + stride, cutoff)
        lo, hi = max(0, start - halo), min(cutoff, stop + halo)
        photons = np.arange(lo, hi)
        weights = np.sqrt(photons[1:])
        band = np.zeros((2 * parent, len(photons) * parent), dtype=np.complex128)
        band[0] = ((photons - start)[:, None] * bare + energies).ravel()
        columns = np.arange(len(photons) - 1)[:, None, None] * parent + coupling_cols
        band[band_rows, columns] = weights[:, None, None] * coupling

        # Keep the outgoing transition in the same eigensystem as its source.
        labels = np.arange(start, min(stop + 1, cutoff))
        rows = (labels - lo) * parent + np.arange(3)[:, None]
        # Four bare energy standard deviations of padding bound the bare-state
        # probability outside the search interval by 1/16 (spectral Chebyshev).
        padding = bare + 4 * row_norm * np.sqrt(2 * labels[-1] + 1)
        values, vectors = eig_banded(
            band,
            lower=True,
            select="v",
            select_range=(
                energies[0] - padding,
                energies[2] + (labels[-1] - start) * bare + padding,
            ),
            overwrite_a_band=True,
        )
        probabilities = np.abs(vectors[rows.ravel()]) ** 2
        assigned_rows, assigned_cols = linear_sum_assignment(
            probabilities, maximize=True
        )
        if len(assigned_rows) != rows.size:
            raise ValueError(
                "photon window has too few eigenstates for the bare labels"
            )
        keep_start, keep_stop = max(start, first), min(stop, last)
        source = slice(keep_start - start, keep_stop - start)
        target = slice(keep_start - first, keep_stop - first)
        dressed[:, target] = (values[assigned_cols] + start * bare).reshape(rows.shape)[
            :, source
        ]
        overlap[:, target] = probabilities[assigned_rows, assigned_cols].reshape(
            rows.shape
        )[:, source]
        labeled = vectors[:, assigned_cols].T.reshape(*rows.shape, len(photons), parent)
        amplitudes = np.einsum(
            "knpq,knpq,p->kn",
            labeled[:, :-1, :-1].conj(),
            labeled[:, 1:, 1:],
            weights,
            optimize=True,
        )
        keep_transition_stop = min(keep_stop, transition_end)
        transitions[:, keep_start - first : keep_transition_stop - first] = np.abs(
            amplitudes[:, keep_start - start : keep_transition_stop - start]
        )
    return FockLadders(dressed, overlap, transitions)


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
