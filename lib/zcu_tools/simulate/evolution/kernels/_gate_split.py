"""Density probes for phase-covariant gate Strang playback."""

import numpy as np
from numba import types

from ...compilation import warmup_njit
from ._secular import CoherenceBlocks, LabBathStep, split_lab_bath_step

_RO_INT_VECTOR = types.Array(types.int64, 1, "C", readonly=True)
_RO_FLOAT_MATRIX = types.Array(types.float64, 2, "C", readonly=True)
COHERENCE_BLOCKS_TYPE = types.NamedTuple(
    (_RO_INT_VECTOR,) * 3 + (types.Array(types.complex128, 1, "C", readonly=True),),
    CoherenceBlocks,
)
_LAB_BATH_STEP = types.NamedTuple(
    (_RO_FLOAT_MATRIX, _RO_FLOAT_MATRIX, COHERENCE_BLOCKS_TYPE, types.float64),
    LabBathStep,
)


@warmup_njit(
    "(Array(complex128, 2, 'A'), complex128[:, :, ::1], "
    "complex128[:, :, ::1], _LAB_BATH_STEP, _LAB_BATH_STEP)",
    nogil=True,
)
def _probe_difference(probe, fine, coarse, fine_bath, coarse_bath):
    left = right = probe
    for i in range(len(coarse)):
        left = split_lab_bath_step(left, coarse[i], coarse_bath)
        right = split_lab_bath_step(right, fine[2 * i], fine_bath)
        right = split_lab_bath_step(right, fine[2 * i + 1], fine_bath)
    difference = np.max(np.abs(left - right))
    if not np.isfinite(difference):
        raise RuntimeError("nonfinite gate split difference")
    return difference


@warmup_njit("(int64[::1], int64)", nogil=True)
def _root(parents, index):
    while parents[index] != index:
        parents[index] = parents[parents[index]]
        index = parents[index]
    return index


@warmup_njit("(complex128[:, :, ::1], COHERENCE_BLOCKS_TYPE)", nogil=True)
def _sectors(unitaries, blocks):
    size = unitaries.shape[1]
    hilbert = np.arange(size)
    for step in unitaries:
        for row in range(size):
            for col in range(row):
                if step[row, col] != 0 or step[col, row] != 0:
                    hilbert[_root(hilbert, row)] = _root(hilbert, col)
    labels = np.array([_root(hilbert, i) for i in range(size)])
    # Unitary conjugation stays in the ordered pair of Hilbert blocks.
    # Populations can connect any diagonal sector. Transfer joins only the
    # sectors represented in each sparse bath block.
    sectors = size * labels[:, None] + labels
    joined = np.arange(size * size)
    for i in range(1, size):
        joined[_root(joined, sectors[i, i])] = _root(joined, sectors[0, 0])
    for block in range(len(blocks.offsets) - 1):
        start, stop = blocks.offsets[block], blocks.offsets[block + 1]
        first = sectors[blocks.rows[start], blocks.cols[start]]
        for i in range(start + 1, stop):
            sector = sectors[blocks.rows[i], blocks.cols[i]]
            joined[_root(joined, sector)] = _root(joined, first)
    return sectors, joined


@warmup_njit("(complex128[:, :, ::1], COHERENCE_BLOCKS_TYPE)", nogil=True)
def _coherence_probes(unitaries, blocks):
    sectors, joined = _sectors(unitaries, blocks)
    size = len(sectors)
    used = np.zeros(len(joined), dtype=np.int64)
    ranks = np.zeros(len(blocks.rows), dtype=np.int64)
    for i in range(len(ranks)):
        row, col = blocks.rows[i], blocks.cols[i]
        if row < col:
            sector = _root(joined, sectors[row, col])
            used[sector] += 1
            ranks[i] = used[sector]
    probes = np.zeros((1 + np.max(used), size, size), dtype=np.complex128)
    probes[0, 0, 0] = 1
    # E_rc covers both Hermitian quadratures by adjoint symmetry. Probes from
    # disjoint output sectors can be summed without changing the max-entry
    # difference: they can never contribute to the same output entry.
    for i in range(len(ranks)):
        if ranks[i]:
            probes[ranks[i], blocks.rows[i], blocks.cols[i]] = 1
    return probes


@warmup_njit(
    "(complex128[:, :, ::1], float64[:, ::1], _RO_INT_VECTOR, "
    "_LAB_BATH_STEP, _LAB_BATH_STEP)",
    nogil=True,
)
def split_difference(
    unitaries, angles, charges, coarse_step: LabBathStep, fine_step: LabBathStep
):
    """Return the max lab density difference of n and 2n split sweeps.

    Supply the canonical dressed Hilbert steps at 2n, the into-lab angles
    at their endpoints, integer carrier charges, and matching half-step baths.
    Probe ground-state input and both quadratures of each coupled coherence.
    Use two fixed carrier phases, not the phase or density of a specific row.
    The coarse Hilbert step composes adjacent fine steps: only the positions
    of the baths differ. Inputs are not mutated. This is a sampled estimate.
    Raise RuntimeError if the difference is nonfinite.
    """
    count, size, _ = unitaries.shape
    error = 0.0
    fine = np.empty_like(unitaries)
    coarse = np.empty((count // 2, size, size), dtype=np.complex128)
    probes = _coherence_probes(unitaries, fine_step.blocks)
    for theta in (0.0, np.pi / 3):
        phases = np.exp(1j * (angles + theta * charges))
        for i in range(count):
            fine[i] = phases[i + 1, :, None] * unitaries[i] * phases[i].conj()
        for i in range(count // 2):
            coarse[i] = fine[2 * i + 1] @ fine[2 * i]
        for probe in probes:
            error = max(
                error, _probe_difference(probe, fine, coarse, fine_step, coarse_step)
            )
    return error
