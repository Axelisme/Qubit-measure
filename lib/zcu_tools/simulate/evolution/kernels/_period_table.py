"""Shared immutable period tables and single-threaded envelope playback."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numba import types
from numpy.typing import NDArray

from ...compilation import warmup_njit
from ..kernel import SegmentTable
from ..workplan import WorkPlan
from ._dop853_data import pack_segments
from ._secular import (
    CoherenceBlocks,
    LabBathStep,
    apply_lab_coherences,
    power_coherence_blocks,
)
from ._workload_facts import envelope_bounds
from .dop853 import DOP853Plan, DOP853Prepared, EndpointData, advance_endpoints


class PeriodPlayback(NamedTuple):
    """Per-row carrier playback, aligned with mutable states (n,M,M).

    ports: (n,) local indices into UnitaryTable.coefficients' first axis.
    amplitudes: (n,K) complex midpoint gains, K >= max(counts).
    phases: (n,) carrier phases at row start, in rad.
    counts: (n,) nonnegative complete-subperiod counts.
    transfer: (n,) bool mask for segments that need coupled coherence maps.
    Arrays are borrowed for this call; playback does not mutate them.
    """

    ports: NDArray[np.int64]
    amplitudes: NDArray[np.complex128]
    phases: NDArray[np.float64]
    counts: NDArray[np.int64]
    transfer: NDArray[np.bool_]


class UnitaryTable(NamedTuple):
    """Immutable interpolation and carrier lattice for period playback.

    bound: positive absolute gain ceiling for the Chebyshev interval [0,bound].
    coefficients: (P,D,16,M,M) amplitude/Fourier coefficients, 1 <= D <= 8.
    subdivisions: positive subperiod count per carrier period.
    block_cycles: positive maximum block length; one for subdivided periods.
    project_unitary: whether to apply two Newton polar iterations to U.
    direction: +1 or -1 for signed carrier phase advancement.
    harmonics: retained absolute Fourier cutoff, 0..8; 8 keeps all 16 slots.
    """

    bound: float
    coefficients: NDArray[np.complex128]
    subdivisions: int
    block_cycles: int
    project_unitary: bool
    direction: int
    harmonics: int


@dataclass(frozen=True)
class CompactPolynomial:
    """Lossless storage of byte-nonzero planes of a complex polynomial.

    shape is the original (P, degrees, modes, M, M) dense shape. indices holds
    flattened leading-axis plane positions in ascending order. values owns the
    corresponding (planes, M, M) complex128 bytes, read-only. Omitted planes
    contain only zero bytes; signed zeros and arbitrarily small values remain.
    """

    shape: tuple[int, ...]
    indices: tuple[int, ...]
    values: NDArray[np.complex128]

    @classmethod
    def from_dense(cls, coefficients: NDArray[np.complex128]) -> "CompactPolynomial":
        """Copy a (P,degrees,modes,M,M) complex128 array into owned storage.

        Positive dimensions and square trailing matrices are required; invalid
        shape or dtype raises ValueError. The input may be strided or writable.
        """
        if (
            coefficients.dtype != np.complex128
            or coefficients.ndim != 5
            or min(coefficients.shape) <= 0
            or coefficients.shape[-2] != coefficients.shape[-1]
        ):
            raise ValueError(
                "polynomial requires nonempty (P,degrees,modes,M,M) complex128"
            )
        planes = np.ascontiguousarray(coefficients).reshape(
            (-1, *coefficients.shape[-2:])
        )
        # Test every bit, in machine words rather than eight separate bytes.
        nonzero = np.any(planes.view(np.uint64).reshape(len(planes), -1), axis=1)
        indices = tuple(int(index) for index in np.flatnonzero(nonzero))
        values = planes[nonzero].copy()
        values.setflags(write=False)
        return cls(coefficients.shape, indices, values)

    def expand(self) -> NDArray[np.complex128]:
        """Return a fresh read-only dense array with the original exact bytes."""
        result = np.zeros(self.shape, dtype=np.complex128)
        planes = result.reshape((-1, *self.shape[-2:]))
        planes[list(self.indices)] = self.values
        result.setflags(write=False)
        return result


@dataclass(frozen=True)
class PeriodEntry:
    """One carrier/band channel shared by the two shaped period families.

    fallback/tail_budget: direct solver payload and allowance for ordinary tables.
    frequency: signed carrier in GHz. bound: maximum absolute gain.
    coefficients: dense (1,8,16,M,M) or losslessly compact subperiod polynomial.
    bath_step: phase-free half-subperiod maps, absent for DC.
    subdivisions: positive subperiods per carrier period, at most 32.
    block_cycles: positive maximum integer-subperiod block, one when subdivided.
    project_unitary: retract interpolated U with two Newton polar iterations.
    harmonics: retained absolute Fourier cutoff, 8 for ordinary full tables.
    degrees: number of coefficients used by Clenshaw, at least one and no
        greater than coefficients.shape[1]; the highest degree is degrees - 1.
    All retained arrays are read-only. No field depends on input density.
    """

    fallback: DOP853Prepared
    tail_budget: float
    frequency: float
    bound: float
    coefficients: NDArray[np.complex128] | CompactPolynomial
    bath_step: LabBathStep | None
    subdivisions: int = 1
    block_cycles: int = 1
    project_unitary: bool = False
    harmonics: int = 8
    degrees: int = 8

    def expanded_coefficients(self) -> NDArray[np.complex128]:
        """Borrow dense coefficients, or expand compact storage for this playback."""
        if isinstance(self.coefficients, CompactPolynomial):
            return self.coefficients.expand()
        return self.coefficients


def _allocation_bytes(arrays: Iterable[NDArray[np.generic]]) -> int:
    """Charge each retained ndarray owner once, including bases behind views."""
    owners: dict[int, NDArray[np.generic]] = {}
    for array in arrays:
        while isinstance(array.base, np.ndarray):
            array = array.base
        owners[id(array)] = array
    return sum(array.nbytes for array in owners.values())


@dataclass(frozen=True)
class PeriodPrepared:
    """Immutable entries aligned with unique preparation keys.

    entries borrow only read-only arrays. nbytes charges each retained ndarray
    base allocation once across the entire batch, including fallback packing.
    """

    entries: tuple[PeriodEntry, ...]

    @property
    def nbytes(self) -> int:
        """Unique retained array bytes, excluding logical compact padding and RSS."""
        arrays = []
        for entry in self.entries:
            coefficients = entry.coefficients
            arrays.append(
                coefficients.values
                if isinstance(coefficients, CompactPolynomial)
                else coefficients
            )
            step = entry.bath_step
            if step is not None:
                arrays.extend((step.populations, step.decay, *step.blocks))
            arrays.extend(entry.fallback.models)
        return _allocation_bytes(arrays)


_RO_INDICES = types.Array(types.int64, 1, "C", readonly=True)
_RO_BLOCK_VALUES = types.Array(types.complex128, 1, "C", readonly=True)
_RO_BATH_MATRIX = types.Array(types.float64, 2, "C", readonly=True)
_COHERENCE_BLOCKS = types.NamedTuple(
    (_RO_INDICES, _RO_INDICES, _RO_INDICES, _RO_BLOCK_VALUES),
    CoherenceBlocks,
)
_LAB_BATH_STEP = types.NamedTuple(
    (_RO_BATH_MATRIX, _RO_BATH_MATRIX, _COHERENCE_BLOCKS, types.float64),
    LabBathStep,
)
_PERIOD_PLAYBACK = types.NamedTuple(
    (
        types.int64[::1],
        types.complex128[:, ::1],
        types.float64[::1],
        types.int64[::1],
        types.boolean[::1],
    ),
    PeriodPlayback,
)
_UNITARY_TABLE = types.NamedTuple(
    (
        types.float64,
        types.Array(types.complex128, 5, "C", readonly=True),
        types.int64,
        types.int64,
        types.boolean,
        types.int64,
        types.int64,
    ),
    UnitaryTable,
)


@warmup_njit("(Array(complex128, 4, 'C', readonly=True), float64, int64)", nogil=True)
def _phase_coefficients(coefficients, theta, harmonics):
    result = np.zeros_like(coefficients[:, 0])
    for mode_index in range(16):
        mode = mode_index if mode_index < 8 else mode_index - 16
        if abs(mode) > harmonics:
            continue
        phase = np.exp(1j * mode * theta)
        # Preserve harmonic accumulation order without a matrix-sized temporary.
        for degree in range(coefficients.shape[0]):
            for i in range(coefficients.shape[2]):
                for j in range(coefficients.shape[3]):
                    result[degree, i, j] += (
                        phase * coefficients[degree, mode_index, i, j]
                    )
    return result


@warmup_njit("(complex128[:, :, ::1], float64)", nogil=True)
def _amplitude_unitary(coefficients, x):
    previous = np.zeros_like(coefficients[0])
    current = previous.copy()
    for degree in range(coefficients.shape[0] - 1, 0, -1):
        updated = 2 * x * current - previous + coefficients[degree]
        previous, current = current, updated
    return x * current - previous + coefficients[0]


@warmup_njit(
    "(Array(complex128, 4, 'C', readonly=True), float64, int64, int64, int64, boolean)",
    nogil=True,
)
def _phase_tables(
    coefficients, theta, subdivisions, direction, harmonics, negative_used
):
    """Contract a fixed carrier lattice; zero subdivisions skip complex playback."""
    size = coefficients.shape[-1]
    positive = np.empty(
        (subdivisions, coefficients.shape[0], size, size), dtype=np.complex128
    )
    negative = np.empty_like(positive)
    for j in range(subdivisions):
        phase = theta + 2 * np.pi * j * direction / subdivisions
        positive[j] = _phase_coefficients(coefficients, phase, harmonics)
        if negative_used:
            negative[j] = _phase_coefficients(coefficients, phase + np.pi, harmonics)
    return positive, negative


# The compiled periods() caller merges the block-values array and None.
@warmup_njit(
    "(complex128[:, ::1], complex128[:, ::1], int64, _LAB_BATH_STEP, "
    "Optional(_RO_BLOCK_VALUES))",
    nogil=True,
)
def _advance_frozen_block(rho, unitary, count, bath, values):
    populations, decay, blocks, _ = bath
    if count > 1:
        populations = np.linalg.matrix_power(populations, count)
        decay = decay**count
        unitary = np.linalg.matrix_power(unitary, count)
    for half in range(2):
        diagonal = np.diag(rho).copy()
        if values is None:
            rho *= decay
        else:
            apply_lab_coherences(rho, decay, blocks, values)
        for i in range(len(rho)):
            rho[i, i] = 0j
            for j in range(len(rho)):
                rho[i, i] += populations[i, j] * diagonal[j]
        if half == 0:
            rho = unitary @ rho @ unitary.conj().T
    return rho


@warmup_njit("(_COHERENCE_BLOCKS, int64, int64, _RO_BLOCK_VALUES)", nogil=True)
def _block_values(blocks, count, block_cycles, full_values):
    if count == 1:
        return blocks.values
    if count == block_cycles:
        return full_values
    return power_coherence_blocks(blocks, count)


@warmup_njit(
    "(complex128[:, :, ::1], _PERIOD_PLAYBACK, _UNITARY_TABLE, _LAB_BATH_STEP)",
    nogil=True,
)
def periods(
    states: NDArray[np.complex128],
    playback: PeriodPlayback,
    unitary_table: UnitaryTable,
    dissipator: LabBathStep,
) -> None:
    """Advance states in place with immutable polynomial and secular maps.

    playback supplies aligned ports, midpoint amplitudes, start phases and
    subperiod counts. unitary_table supplies bound, coefficients, subdivisions,
    block ceiling, polar flag, carrier direction (+1/-1) and Fourier cutoff;
    dissipator supplies phase-free half-subperiod maps. The transfer mask
    applies once per segment, including all complete and fractional blocks.
    """
    ports, amplitudes, phases, cycles, transfer = playback
    (
        bound,
        coefficients,
        subdivisions,
        block_cycles,
        project_unitary,
        direction,
        harmonics,
    ) = unitary_table
    blocks = dissipator.blocks
    size = states.shape[1]
    for row in range(len(states)):
        rho = states[row].copy()
        full_values = blocks.values
        if transfer[row] and 1 < block_cycles <= cycles[row]:
            full_values = power_coherence_blocks(blocks, block_cycles)
        real = np.all(amplitudes[row].imag == 0)
        # Real envelopes only use two phases, including signed gains. Contract
        # Fourier modes once, rather than sixteen times per carrier cycle.
        positive, negative = _phase_tables(
            coefficients[ports[row]],
            phases[row],
            subdivisions if real else 0,
            direction,
            harmonics,
            np.any(amplitudes[row].real < 0),
        )
        cycle = 0
        while cycle < cycles[row]:
            count = min(block_cycles, cycles[row] - cycle)
            amplitude = (
                amplitudes[row, cycle + (count - 1) // 2]
                + amplitudes[row, cycle + count // 2]
            ) / 2
            x = 2 * abs(amplitude) / bound - 1
            if real:
                phase_coefficients = (
                    positive[cycle % subdivisions]
                    if amplitude.real >= 0
                    else negative[cycle % subdivisions]
                )
            else:
                phase_coefficients = _phase_coefficients(
                    coefficients[ports[row]],
                    phases[row]
                    + 2 * np.pi * (cycle % subdivisions) * direction / subdivisions
                    # Phase is arbitrary at zero magnitude. Do not unwrap or
                    # differentiate its angle: signed zero must not add a drive.
                    + (np.angle(amplitude) if amplitude != 0 else 0.0),
                    harmonics,
                )
            u = _amplitude_unitary(phase_coefficients, x)
            if project_unitary:
                # Two Newton polar steps make norm drift quadratic twice,
                # without changing or normalizing the evolving density.
                eye = np.eye(size, dtype=np.complex128)
                for _ in range(2):
                    u = u @ (3 * eye - u.conj().T @ u) / 2
            values = (
                _block_values(blocks, count, block_cycles, full_values)
                if transfer[row]
                else None
            )
            rho = _advance_frozen_block(rho, u, count, dissipator, values)
            cycle += count
        states[row] = rho


def envelopes(
    table: SegmentTable, rows: NDArray[np.int64], elapsed: NDArray[np.float64]
) -> NDArray[np.complex128]:
    """Evaluate playback in a row batch using the common envelope interface."""
    values = np.empty(elapsed.shape, dtype=np.complex128)
    envelope_ids = table.tone_envelope[rows, 0]
    for index in np.unique(envelope_ids):
        envelope = table.envelopes[int(index)]
        mask = envelope_ids == index
        local = elapsed[mask] + table.tone_envelope_offset_ns[rows[mask], 0, None]
        values[mask] = envelope.values(local)
    return values * table.tone_amplitude[rows, 0, None]


def band_keys(
    table: SegmentTable, rows: NDArray[np.int64], work_plan: WorkPlan
) -> NDArray[np.void]:
    """Encode level, port, signed carrier and power-of-two peak-gain band.

    Shape, duration and phase do not enter this ordinary preparation identity.
    Zero peak gain uses the DC key, independent of its requested carrier.
    """
    peaks = envelope_bounds(table, work_plan).peaks
    maximum = (
        np.abs(table.tone_amplitude[rows, 0]) * peaks[table.tone_envelope[rows, 0]]
    )
    band = np.ceil(np.log2(np.where(maximum > 0, maximum, 1))).astype(np.int64)
    keys = np.zeros(
        len(rows),
        dtype=[
            ("level", "i8", (table.level.shape[1],)),
            ("shift", "S64"),
            ("port", "i8"),
            ("frequency", "f8"),
            ("band", "i8"),
        ],
    )
    keys["level"] = table.level[rows]
    keys["shift"] = table.shift_content[rows]
    keys["port"] = table.tone_port[rows, 0]
    keys["frequency"] = np.where(maximum > 0, table.tone_frequency_ghz[rows, 0], 0)
    keys["band"] = band
    return keys


def advance_tail(
    entry: PeriodEntry,
    table: SegmentTable,
    rows: NDArray[np.int64],
    starts: NDArray[np.float64],
    states: NDArray[np.complex128],
) -> None:
    """Advance residual intervals with the existing compiled strict DOP853.

    Shift carrier phase and envelope-local time together. Tail rows are
    independent even when the caller supplies touching same-timeline segments.
    """
    durations = table.duration_ns[rows] - starts
    selected = np.flatnonzero(durations > 0)
    if not len(selected):
        return
    active = rows[selected]
    elapsed = starts[selected, None]
    local_rows = np.arange(len(active), dtype=np.int64)
    # Pack only these tails' samples, not the complete acquire inventory.
    # Keep -1 padding and physical ports independent of envelope renumbering.
    envelope_ids = table.tone_envelope[active]
    playing = np.arange(envelope_ids.shape[1])[None, :] < table.tones[active, None]
    used = np.unique(envelope_ids[playing])
    tail_envelopes = tuple(table.envelopes[int(index)] for index in used)
    tail_ids = np.full_like(envelope_ids, -1)
    tail_ids[playing] = np.searchsorted(used, envelope_ids[playing])
    tail_table = SegmentTable(
        timeline=local_rows,
        start_ns=np.zeros(len(active)),
        duration_ns=durations[selected],
        level=table.level[active],
        shift_content=table.shift_content[active],
        tones=table.tones[active],
        tone_port=table.tone_port[active],
        tone_frequency_ghz=table.tone_frequency_ghz[active],
        tone_amplitude=table.tone_amplitude[active],
        tone_theta_rad=table.tone_theta_rad[active]
        + 2 * np.pi * table.tone_frequency_ghz[active] * elapsed,
        tone_envelope=tail_ids,
        tone_envelope_offset_ns=table.tone_envelope_offset_ns[active] + elapsed,
        envelopes=tail_envelopes,
    )
    chunk = states[selected].copy()
    frame = np.where(
        (tail_table.tones == 1) & (tail_table.tone_amplitude[:, 0] != 0),
        "interaction",
        "lab",
    )
    plan = DOP853Plan(frame, np.full(len(active), -1, dtype=np.int64))
    advance_endpoints(
        EndpointData(entry.fallback.models, pack_segments(tail_table)),
        (local_rows, np.zeros(len(active), dtype=np.int64)),
        chunk,
        entry.tail_budget,
        plan,
    )
    states[selected] = chunk
