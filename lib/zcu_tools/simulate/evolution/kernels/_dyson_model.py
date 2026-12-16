"""Model lookup, drive ratios and modal packing for Dyson and its B2 bound."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ...baths import population_generator
from ..kernel import SegmentTable
from ..secular import ModelSource, SecularModel
from ._secular import SecularBathODE, relaxation_decay, secular_bath_ode
from ._workload_facts import model_keys


def model_groups(
    table: SegmentTable, rows: NDArray[np.int64], source: ModelSource
) -> Iterator[tuple[NDArray[np.int64], SecularModel]]:
    """Yield row positions and models, looping only over unique flux levels."""
    _, first, inverse = np.unique(
        model_keys(table, rows), return_index=True, return_inverse=True
    )
    for index, representative in enumerate(first):
        yield (
            np.flatnonzero(inverse == index),
            table.model(source, int(rows[representative])),
        )


def constant_mask(table: SegmentTable, rows: NDArray[np.int64]) -> NDArray[np.bool_]:
    """One playing tone with a unity envelope is the Dyson domain."""
    result = table.tones[rows] == 1
    if table.tone_port.shape[1] == 0:
        return np.zeros(len(rows), dtype=np.bool_)
    constant = np.array([env.kind == "constant" for env in table.envelopes])
    active = np.flatnonzero(result)
    result[active] &= constant[table.tone_envelope[rows[active], 0]]
    return result


def generator(model: SecularModel) -> NDArray[np.complex128]:
    """Return L0 on row-major flattened density, in inverse ns."""
    size = len(model.energies_ghz)
    # Keep the two real losses separate: combining them changes rounding of
    # the complex diagonal and therefore the modal eigensystem.
    diagonal = (
        -2j * np.pi * (model.energies_ghz[:, None] - model.energies_ghz[None, :])
        - relaxation_decay(model.rates_per_ns)
        - model.dephasing_per_ns
    )
    result = np.asarray(np.diag(diagonal.ravel()), dtype=np.complex128)
    populations = np.arange(size) * (size + 1)
    result[np.ix_(populations, populations)] = population_generator(model.rates_per_ns)
    return result


def coherence_blocks(
    bath: SecularBathODE,
) -> Iterator[tuple[NDArray[np.int64], NDArray[np.complex128]]]:
    """Yield row-major indices and recycling matrices for coupled coherences only."""
    if not bath.transfer_coefficient.size:
        return
    size = bath.coherence_decay.size
    transfer = csr_matrix(
        (bath.transfer_coefficient, (bath.transfer_target, bath.transfer_source)),
        shape=(size, size),
    )
    _, labels = connected_components(transfer, directed=False)
    for label in np.unique(labels[bath.transfer_target]):
        indices = np.flatnonzero(labels == label)
        indices.setflags(write=False)
        yield indices, transfer[indices, :][:, indices].toarray()


@dataclass(frozen=True)
class FreeModes:
    """Modal rates, lab-basis columns, inverse and adjoint partners in density order.

    Columns occupy their block's coordinate slots, not a global rate ordering.
    `coherence_indices` lists only blocks that need a change of basis.
    """

    values: NDArray[np.complex128]
    vectors: NDArray[np.complex128]
    inverse: NDArray[np.complex128]
    conjugates: NDArray[np.int64]
    coherence_indices: tuple[NDArray[np.int64], ...]


def _eigenbasis(
    block: NDArray[np.complex128] | NDArray[np.float64], label: str
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]]:
    try:
        values, rotation = np.linalg.eig(block)
        if not np.linalg.cond(rotation) <= 1e10:
            raise RuntimeError(f"Dyson {label} modes are ill-conditioned")
        vectors = np.asarray(rotation, dtype=np.complex128)
        inverse = np.asarray(np.linalg.inv(vectors), dtype=np.complex128)
        return np.asarray(values, dtype=np.complex128), vectors, inverse
    except np.linalg.LinAlgError as error:
        raise RuntimeError(f"Dyson {label} modal decomposition failed") from error


def _hermitian_coordinates(
    indices: NDArray[np.int64], adjoints: NDArray[np.int64]
) -> NDArray[np.complex128]:
    """Columns are real and imaginary Hermitian coordinates of adjoint pairs."""
    width = len(indices)
    partner = np.searchsorted(indices, adjoints)
    real = np.flatnonzero(np.arange(width) < partner)
    imag = partner[real]
    transform = np.zeros((width, width), dtype=np.complex128)
    transform[real, real] = transform[imag, real] = 1
    transform[real, imag], transform[imag, imag] = 1j, -1j
    return transform / np.sqrt(2)


def _factor_coherences(
    modes: FreeModes,
    diagonal: NDArray[np.complex128],
    blocks: tuple[tuple[NDArray[np.int64], NDArray[np.complex128]], ...],
) -> None:
    # Index transpose is an antilinear symmetry of the bath. Factor one of
    # each pair of distinct components; its partner then has exact adjoint modes.
    adjoint = modes.conjugates.copy()
    for indices, block in blocks:
        partners = adjoint[indices]
        if indices[0] > partners.min():
            continue
        block += np.diag(diagonal[indices])
        group = np.ix_(indices, indices)
        if indices[0] == partners.min():
            coords = _hermitian_coordinates(indices, partners)
            values, vectors, inverse = _eigenbasis(
                (coords.conj().T @ block @ coords).real, "coherence"
            )
            modes.conjugates[indices] = indices[
                np.argmax(abs(inverse @ vectors.conj()), axis=0)
            ]
            modes.vectors[group], modes.inverse[group] = (
                coords @ vectors,
                inverse @ coords.conj().T,
            )
        else:
            values, vectors, inverse = _eigenbasis(block, "coherence")
            partner_group = np.ix_(partners, partners)
            modes.values[partners] = values.conj()
            modes.vectors[partner_group] = vectors.conj()
            modes.inverse[partner_group] = inverse.conj()
            modes.vectors[group], modes.inverse[group] = vectors, inverse
        modes.values[indices] = values


def factor_free_modes(model: SecularModel) -> FreeModes:
    """Factor Q and each coupled block of the lab-frame free generator in ns⁻¹.

    Isolated coherences stay scalar. Raise RuntimeError if a block has no
    numerically usable basis for second-order modal playback.
    """
    bath = secular_bath_ode(model, include_transfer=True)
    energies = model.energies_ghz
    size = len(energies)
    diagonal = np.asarray(
        -2j * np.pi * (energies[:, None] - energies) - bath.coherence_decay,
        dtype=np.complex128,
    ).ravel()
    populations = np.arange(size) * (size + 1)
    block = np.ix_(populations, populations)
    values, rotation, inverse = _eigenbasis(
        bath.population_generator.astype(np.complex128), "population"
    )
    coherence = tuple(coherence_blocks(bath))
    modes = FreeModes(
        diagonal.copy(),
        np.eye(size**2, dtype=np.complex128),
        np.eye(size**2, dtype=np.complex128),
        np.arange(size**2).reshape(size, size).T.ravel().copy(),
        tuple(indices for indices, _ in coherence),
    )
    modes.values[populations] = values
    modes.vectors[block], modes.inverse[block] = rotation, inverse
    modes.conjugates[populations] = populations[
        np.argmax(abs(inverse @ rotation.conj()), axis=0)
    ]
    _factor_coherences(modes, diagonal, coherence)
    return modes


def commutator(matrix: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Return -2πi[A, .] in row-major coordinates."""
    identity = np.eye(len(matrix))
    return -2j * np.pi * (np.kron(matrix, identity) - np.kron(identity, matrix.T))


def parameters(table: SegmentTable, rows: NDArray[np.int64]) -> NDArray[np.float64]:
    """Pack array-backend columns f (GHz), gain, duration (ns), phase (rad)."""
    return np.column_stack(
        (
            table.tone_frequency_ghz[rows, 0],
            table.tone_amplitude[rows, 0],
            table.duration_ns[rows],
            table.tone_theta_rad[rows, 0],
        )
    )


def drive_ratios(
    model: SecularModel,
    bath: SecularBathODE,
    port: int,
    params: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Finite-duration P8 one/two-photon ratios, independent of the input state.

    Width is sqrt(gamma_ij**2 + duration**-2). The one-photon numerator
    is 2*abs(gain)*max(abs(A+_ij), abs(A-_ij)), A±=(X∓iY)/2.
    For coupled pairs, subtract the outgoing transfer radius from the
    complex detuning before including the finite-duration width. This is a
    calibrated separation proxy, not an error bound. Two-photon paths use
    max(abs(Ek-Ei-f), duration**-1) intermediate denominators. A zero-duration
    row has both ratios zero.
    """
    frequency, gain, duration = abs(params[:, 0]), abs(params[:, 1]), params[:, 2]
    inverse_time = np.full(len(params), np.inf)
    np.divide(1.0, duration, out=inverse_time, where=duration > 0)
    drive = model.drives[port]
    plus = (drive.in_phase_ghz - 1j * drive.quadrature_ghz) / 2
    minus = plus.conj().T
    energies = model.energies_ghz
    one = np.zeros(len(params))
    two = np.zeros(len(params))
    i, j = np.triu_indices(len(energies), 1)
    gap = (energies[j] - energies[i])[:, None]
    loss2 = bath.coherence_decay[i, j, None] ** 2
    one_width = np.sqrt((frequency - gap) ** 2 + (loss2 + inverse_time**2))
    two_width = np.sqrt((2 * frequency - gap) ** 2 + (loss2 + inverse_time**2))
    if bath.transfer_coefficient.size:
        # Column Gershgorin radii: transfer can partially cancel pair loss
        # and move a pole toward the carrier. Leave uncoupled widths alone.
        radius = np.bincount(
            bath.transfer_source,
            weights=abs(bath.transfer_coefficient),
            minlength=bath.coherence_decay.size,
        ).reshape(bath.coherence_decay.shape)[i, j]
        coupled = radius != 0
        for multiple, width in ((1, one_width), (2, two_width)):
            separation = np.sqrt(
                (multiple * frequency - gap[coupled]) ** 2 + loss2[coupled]
            )
            margin = np.maximum(0, separation - radius[coupled, None])
            width[coupled] = np.sqrt(margin**2 + inverse_time**2)
    # Scalar complex products/abs retain rounding that vector ufuncs can change.
    strengths = np.fromiter(
        (max(abs(a), abs(b)) for a, b in zip(plus[i, j], minus[i, j], strict=True)),
        dtype=np.float64,
        count=len(i),
    )
    strength = 2 * gain * strengths[:, None]
    one_ratios = strength / one_width
    amplitude = np.zeros((len(i), len(params)))
    for k in range(len(energies)):
        paths = np.fromiter(
            (
                max(abs(plus[a, k] * plus[k, b]), abs(minus[a, k] * minus[k, b]))
                for a, b in zip(i, j, strict=True)
            ),
            dtype=np.float64,
            count=len(i),
        )
        amplitude += (
            gain**2
            * paths[:, None]
            / np.maximum(abs(energies[k] - energies[i, None] - frequency), inverse_time)
        )
    two_ratios = amplitude / two_width
    # triu_indices follows the original i/j order; keep each maximum in order.
    for one_ratio, two_ratio in zip(one_ratios, two_ratios, strict=True):
        one = np.maximum(one, one_ratio)
        two = np.maximum(two, two_ratio)
    return one, two


def freeze(array: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Make an owned contiguous numeric payload read-only before publication."""
    result = np.ascontiguousarray(array)
    result.setflags(write=False)
    return result


def free_populations(
    inverse: NDArray[np.complex128],
    values: NDArray[np.complex128],
    vectors: NDArray[np.complex128],
    durations: NDArray[np.float64],
    states: NDArray[np.complex128],
) -> NDArray[np.complex128]:
    """Propagate only the secular population block, without coherence modes."""
    size = states.shape[-1]
    populations = np.arange(size) * (size + 1)
    block = np.ix_(populations, populations)
    modes = np.diagonal(states, axis1=1, axis2=2) @ inverse[block].T
    free = np.exp(durations[:, None] * values[populations]) * modes
    return free @ vectors[block].T
