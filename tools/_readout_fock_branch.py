"""Conditional Fock-branch numerical model for the readout limit calibration."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eig_banded
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class FockLadders:
    """Three dressed ladders ordered by bare parent energy and photon number.

    energies_ghz is H/h in GHz and overlap is the bare product-state
    probability, both of shape (3, number of returned photon states).
    """

    energies_ghz: NDArray[np.float64]
    overlap: NDArray[np.float64]


def window_stride(width: int) -> int:
    """Return the number of core photon states in a window of width >= 4.

    The outer quarter (rounded down) on each side is a halo. Widths below
    four states raise ValueError.
    """
    if width < 4:
        raise ValueError("a photon window needs at least four states")
    return width - 2 * (width // 4)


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
    return FockLadders(
        energies_ghz=dressed[dressed_index].reshape(3, photon_cutoff),
        overlap=probabilities[bare_index, dressed_index].reshape(3, photon_cutoff),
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
    halo = width // 4
    stride = window_stride(width)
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

        # Include the first label beyond the core to keep the boundary assignment
        # used by the calibration.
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
    return FockLadders(dressed, overlap)
