"""Phase-covariant, adaptively split gates over the shared joint RWA graph."""

from dataclasses import dataclass
from hashlib import sha256
from typing import NamedTuple

import numpy as np
from numba import njit, types
from numpy.typing import NDArray

from ...compilation import warmup_njit
from .._carrier_fold import FoldedDrive
from .._envelope import sample_value
from ..kernel import ApplyContext, GuardResult, KernelContext, Prepared, SegmentTable
from ..workplan import FactKey
from ._dop853 import Tolerances, integrate, tolerances
from ._gate_split import split_difference
from ._multitone_gate_phase import FULL_DRIVE_GATE_POLICY
from ._rwa_domain import single_gate_row_supported
from ._rwa_fourier import (
    GATE_COEFFICIENTS_TYPE,
    RWACoefficients,
    interaction_hamiltonian,
)
from ._rwa_graph import RWA_GRAPH_POLICY, PhaseGraph, phase_graph, pruning_admitted
from ._rwa_numeric import (
    COMPLEX_ENVELOPE_RWA_POLICY,
    MULTITONE_RETENTION_POLICY,
    RWA_POLICY,
    RWARetention,
    admit_rows,
    admit_single_rows,
    multitone_retention,
    retained_mask,
    rwa_coefficients,
)
from ._secular import (
    GATE_BATH_BATCH_TYPE,
    GateBathBatch,
    LabBathStep,
    cached_secular_bath,
    gate_bath_at,
    split_lab_bath_step,
)
from ._workload_facts import TableIdentity, envelope_bounds, fixed_flux

MIN_GATE_SEGMENTS = 4
# Bound work on a cold key (no more than 128 playback or 256 trial steps).
# A stricter row that cannot converge here needs a different family.
_MAX_TRANSFER_SEGMENTS = 128
_SPLIT_ALLOWANCE = 0.01
_MAX_STEP_NS = 4.0
_RTOL = 1e-9
_ATOL = 1e-11

GATE_POLICY = (
    "joint-covariant-adaptive-v2",
    RWA_GRAPH_POLICY,
    MIN_GATE_SEGMENTS,
    _SPLIT_ALLOWANCE,
    _MAX_STEP_NS,
    _RTOL,
    _ATOL,
)

SINGLE_GATE_POLICY = (
    "single-gate-omission-v1",
    GATE_POLICY,
    MULTITONE_RETENTION_POLICY,
)
COMPLEX_SINGLE_GATE_POLICY = (
    SINGLE_GATE_POLICY,
    COMPLEX_ENVELOPE_RWA_POLICY,
    "carrier-diagonal-spread-v2",
)


@dataclass(frozen=True)
class GatePrepared:
    """Owned, read-only joint products aligned with representative keys.

    unitaries: (keys,max(segments),M,M) canonical Hilbert propagators, zero padded.
    bath: key-aligned half-subsegment secular maps in the lab basis.
    charges: (keys,M,tones) integer dressed phase charges, not bare-qubit Z.
    """

    unitaries: NDArray[np.complex128]
    bath: GateBathBatch
    charges: NDArray[np.int64]
    segments: NDArray[np.int64]
    """Number of active Strang subsegments for each representative key."""

    @property
    def nbytes(self) -> int:
        return self.bath.nbytes + sum(
            a.nbytes for a in (self.unitaries, self.charges, self.segments)
        )


def canonical_key(table: SegmentTable, row: int, context: KernelContext) -> bytes:
    """Hash gate physics without start/theta, absorbed by phase expansion.

    Dual-tone full-drive keys include the Fourier/validation policy, not an RWA
    graph. Single-tone keys retain their covariant RWA policy and retained mask.
    Model identity, level, bath, ordered carriers, gains, waveform, offsets and
    duration distinguish products. Guard admission is required before playback.
    """
    count = table.tones[row]
    model = table.model(context.source, row)
    retention = _row_retention(table, row, context)
    policy = GATE_POLICY
    if count == 2:
        policy = FULL_DRIVE_GATE_POLICY
    elif retention is not None:
        envelope = table.tone_envelope[row, 0]
        bounds = envelope_bounds(table, context.work_plan)
        policy = (
            SINGLE_GATE_POLICY if bounds.real[envelope] else COMPLEX_SINGLE_GATE_POLICY
        )
    digest = sha256(repr((policy, model.identity, model.level)).encode())
    if count == 2:
        digest.update(table.shift(row))
    if retention is not None:
        digest.update(
            retained_mask(
                model, tuple(table.tone_frequency_ghz[row, :count]), retention
            ).tobytes()
        )
    # Identity must describe the complete source; explicit bath bytes also make
    # the numerical product's dependence visible in its canonical key.
    for a in (model.energies_ghz, model.rates_per_ns, model.dephasing_per_ns):
        digest.update(a.tobytes())
    digest.update(np.array([count, table.duration_ns[row]], dtype="<f8").tobytes())
    ports = table.tone_port[row, :count].astype("<f8")
    for group in table.carrier_groups.get(row, ()):
        if group.folded_identity:
            # The stable recipe below replaces the acquire-local virtual index.
            ports[group.slots[0]] = -1
    digest.update(ports.tobytes())
    for a in (
        table.tone_frequency_ghz,
        table.tone_amplitude,
        table.tone_envelope_offset_ns,
    ):
        digest.update(a[row, :count].astype("<f8").tobytes())
    for env in table.tone_envelope[row, :count]:
        digest.update(table.envelopes[env].identity.encode())
    digest.update(table.folded_channel_key(row))
    return digest.digest()


def canonical_keys(table: SegmentTable, context: KernelContext) -> tuple[bytes, ...]:
    """Return table-aligned physics hashes, empty for undriven or full-loss rows.

    Planner, guards and preparation share these unchanged canonical hashes.
    Exact row bytes group equal physical inputs before hashing representatives.
    Start/theta remain apply-only, while flux motion is checked separately on
    every row. Table and source ownership scope the fact to this evolve.
    """
    key = FactKey(("covariant-gate-keys", TableIdentity(table), context.source), tuple)

    def build() -> tuple[bytes, ...]:
        rows = np.flatnonzero((table.tones > 0) & ~table.has_collapse_operators)
        result = [b""] * len(table.timeline)
        if not len(rows):
            return tuple(result)
        # Compare bytes rather than floating values to preserve the original
        # hash distinctions, including signed zeros and integer field widths.
        physical = np.concatenate(
            [
                np.ascontiguousarray(array[rows]).reshape(len(rows), -1).view(np.uint8)
                for array in (
                    table.level,
                    table.shift_content,
                    table.tones,
                    table.duration_ns,
                    table.tone_port,
                    table.tone_frequency_ghz,
                    table.tone_amplitude,
                    table.tone_envelope,
                    table.tone_envelope_offset_ns,
                )
            ],
            axis=1,
        )
        records = physical.view(np.dtype((np.void, physical.shape[1]))).ravel()
        _, representatives, inverse = np.unique(
            records, return_index=True, return_inverse=True
        )
        hashes = [canonical_key(table, int(rows[i]), context) for i in representatives]
        for row, index in zip(rows, inverse, strict=True):
            result[row] = hashes[index]
        return tuple(result)

    return context.work_plan.fact(key, build)


def _row_retention(
    table: SegmentTable, row: int, context: KernelContext
) -> RWARetention | None:
    """Keep simultaneous gate policy unchanged; resolve only single shaped rows."""
    if (
        table.tones[row] == 1
        and table.envelopes[table.tone_envelope[row, 0]].kind == "sampled"
    ):
        return multitone_retention(table, row, context)
    return None


def _row_graph(table: SegmentTable, row: int, context: KernelContext) -> PhaseGraph:
    count = table.tones[row]
    return phase_graph(
        table.model(context.source, row),
        tuple(int(v) for v in table.tone_port[row, :count]),
        tuple(float(v) for v in table.tone_frequency_ghz[row, :count]),
        context.work_plan,
        _row_retention(table, row, context),
    )


def _admitted(
    table: SegmentTable,
    rows: NDArray[np.int64],
    context: KernelContext,
    *,
    single_tone: bool,
) -> NDArray[np.bool_]:
    tolerances(context.budget)
    accepted = np.zeros(len(rows), dtype=np.bool_)
    physics = canonical_keys(table, context)
    for index, row in enumerate(rows):
        # Waveform support is not covariant: equal playback keys can have
        # different flux motion, so this check must precede every fact lookup.
        if not fixed_flux(table, int(row)):
            continue
        key = FactKey(
            (
                "covariant-gate-admission-v3",
                GATE_POLICY,
                RWA_POLICY,
                single_tone,
                physics[row],
                context.budget,
            ),
            bool,
        )

        def build(row=int(row)) -> bool:
            return bool(
                _admit_physics(
                    table,
                    np.array([row], dtype=np.int64),
                    context,
                    single_tone=single_tone,
                )[0]
            )

        accepted[index] = context.work_plan.fact(key, build)
    return accepted


def _admit_physics(
    table: SegmentTable,
    rows: NDArray[np.int64],
    context: KernelContext,
    *,
    single_tone: bool,
) -> NDArray[np.bool_]:
    """Evaluate RWA and phase-graph validity once per physics key."""
    accepted = (admit_single_rows if single_tone else admit_rows)(table, rows, context)
    bounds = envelope_bounds(table, context.work_plan)
    for index in np.flatnonzero(accepted):
        row = int(rows[index])
        # SegmentTable owns finite playback support. As for single-tone gates,
        # sample grids may extend beyond a row or end before its final hold.
        # The builder samples only the row interval with the same offsets and
        # interpolation as direct integration; no waveform rewrite is needed.
        graph = _row_graph(table, row, context)
        count = table.tones[row]
        envelopes = table.tone_envelope[row, :count]
        amplitudes = np.abs(table.tone_amplitude[row, :count]) * bounds.peaks[envelopes]
        duration = float(table.duration_ns[row])
        accepted[index] = pruning_admitted(graph, amplitudes, duration, context.budget)
        if accepted[index] and single_tone:
            drive = table.model(context.source, row).drives[table.tone_port[row, 0]]
            # A carrier diagonal cannot satisfy q[i]-q[i]=1, even if the
            # RWA retention window restores it. Bound its omission without
            # assuming cancellation or relying on the incoming carrier phase.
            diagonal = (
                drive.in_phase_ghz.diagonal().real
                - 1j * drive.quadrature_ghz.diagonal().real
            )
            spread_ghz = np.max(np.abs(diagonal[:, None] - diagonal[None, :]))
            # A time-origin shift rotates the complex diagonal without changing
            # its diameter. For every phase of z, the diagonal spread of
            # Re(z)X + Im(z)Y is at most |z| * spread_ghz: each pair contributes
            # only the real projection of its complex difference times z.
            # Duhamel bounds the trace distance from this term alone by
            # π * GHz * ns (dimensionless), not the total gate/RWA error.
            accepted[index] = (
                np.pi * duration * amplitudes[0] * spread_ghz <= context.budget
            )
    return accepted


class _GateSplit(NamedTuple):
    segments: int
    unitaries: NDArray[np.complex128] | None = None
    half_step: LabBathStep | None = None


def _initial_split_segments(
    table: SegmentTable, row: int, context: KernelContext, graph: PhaseGraph
) -> int:
    model = table.model(context.source, row)
    bath = cached_secular_bath(context.source, model.level)
    detuning = bath.transfer_detuning_ghz(model)
    envelope = table.tone_envelope[row, 0]
    peak = envelope_bounds(table, context.work_plan).peaks[envelope]
    gain = abs(table.tone_amplitude[row, 0]) * peak
    positive = graph.positive[0]
    # Carrier phase conjugates the retained drive by diagonal charge phases;
    # twice its operator norm bounds the spectral spread for any phase.
    drive = 2 * gain * np.linalg.norm(positive + positive.conj().T, 2)
    turns = table.duration_ns[row] * np.maximum(detuning, drive)
    if not np.isfinite(turns):
        raise RuntimeError("nonfinite gate split phase bound")
    # At 2n steps the phase per step is turns/(2n), strictly below half a turn.
    segments = MIN_GATE_SEGMENTS
    while segments <= _MAX_TRANSFER_SEGMENTS and segments <= turns:
        segments *= 2
    return segments


def _measured_split(
    table: SegmentTable,
    row: int,
    context: KernelContext,
    graph: PhaseGraph,
    coarse_bath: LabBathStep,
) -> _GateSplit:
    model = table.model(context.source, row)
    bath = cached_secular_bath(context.source, model.level)
    duration = float(table.duration_ns[row])
    segments = _initial_split_segments(table, row, context, graph)
    drive = model.drives[table.tone_port[row, 0]]
    charges = graph.charges[:, 0]
    if segments > _MAX_TRANSFER_SEGMENTS:
        return _GateSplit(0)
    if segments != MIN_GATE_SEGMENTS:
        coarse_bath = bath.lab_step(model, duration / (2 * segments))
    while segments <= _MAX_TRANSFER_SEGMENTS:
        fine_count = 2 * segments
        fine_bath = bath.lab_step(model, duration / (2 * fine_count))
        fine = _build_unitaries(table, row, context, graph, fine_count)
        # Into-lab phases at the fine grid boundaries. The trial never uses a
        # row's actual start/theta: all representatives of the key share it.
        angles = (
            np.linspace(
                0.0,
                2 * np.pi * table.tone_frequency_ghz[row, 0] * duration,
                fine_count + 1,
            )[:, None]
            * charges
        )
        if isinstance(drive, FoldedDrive):
            # The folded operator includes the first line's phase. Subtract its
            # charge phase to sample relative to that line, not the row clock.
            angles -= drive.phase_rad * charges
        if (
            split_difference(fine, angles, charges, coarse_bath, fine_bath)
            <= context.budget
        ):
            # Keep only the accepted coarse product, not the twice-larger trial.
            coarse = fine[1::2] @ fine[::2]
            coarse.setflags(write=False)
            return _GateSplit(segments, coarse, coarse_bath)
        segments, coarse_bath = fine_count, fine_bath
    return _GateSplit(0)


def gate_segments(table: SegmentTable, row: int, context: KernelContext) -> int:
    """Return the playback subsegment count for a supported single-tone row.

    With transfer, start at the first 4, 8, 16, ... for which the fine grid
    (2n segments) advances by less than half a cycle per step. Use the largest
    Bohr detuning joined by transfer and a bound on the retained drive's
    rotation rate. Then compare n and 2n Strang sweeps on fixed lab-basis
    coherence probes and double n until the maximum entrywise difference fits
    the budget. Without transfer, use the legacy drive/decay proxy instead.
    Preparation and cold pricing share the count across phases. Return zero
    if the grid or estimate cannot pass within the cap. Raise RuntimeError on
    nonfinite phase bounds or split differences. This is a sampled estimate, not a bound on
    arbitrary densities.
    """
    return _gate_split(table, row, context).segments


def _gate_split(table: SegmentTable, row: int, context: KernelContext) -> _GateSplit:
    key = FactKey(
        (
            "covariant-gate-segments",
            canonical_keys(table, context)[row],
            context.budget,
        ),
        _GateSplit,
    )

    def build() -> _GateSplit:
        graph = _row_graph(table, row, context)
        model = table.model(context.source, row)
        bath = cached_secular_bath(context.source, model.level)
        if model.coherence_groups:
            duration = float(table.duration_ns[row])
            half = bath.driven_half_step(
                model, duration / (2 * MIN_GATE_SEGMENTS), duration, context.budget
            )
            if len(half.blocks.rows):
                return _measured_split(table, row, context, graph, half)
        peaks = envelope_bounds(table, context.work_plan).peaks
        count = table.tones[row]
        amplitudes = (
            np.abs(table.tone_amplitude[row, :count])
            * peaks[table.tone_envelope[row, :count]]
        )
        gamma = bath.gate_split_rate(model)
        strength = sum(
            amplitudes[k] * 2 * np.linalg.norm(graph.positive[k], 2)
            for k in range(count)
        )
        duration_cubed = table.duration_ns[row] ** 3
        squared = duration_cubed * gamma * strength**2 / _SPLIT_ALLOWANCE
        return _GateSplit(max(MIN_GATE_SEGMENTS, int(np.ceil(np.sqrt(squared)))))

    return context.work_plan.fact(key, build)


def _split_supported(
    table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
) -> NDArray[np.bool_]:
    canonical = canonical_keys(table, context)
    by_physics: dict[bytes, bool] = {}
    for row in rows:
        key = canonical[row]
        if key not in by_physics:
            model = table.model(context.source, row)
            by_physics[key] = (
                not model.coherence_groups
                or gate_segments(table, int(row), context) > 0
            )
    return np.array([by_physics[canonical[row]] for row in rows], dtype=np.bool_)


class _SingleContext(NamedTuple):
    """Joint interaction data; start_ns shifts solver time to row-local ns."""

    energy: NDArray[np.float64]
    coefficients: RWACoefficients
    times: NDArray[np.float64]
    samples: NDArray[np.complex128]
    gain: float
    offset_ns: float
    start_ns: float
    edges: NDArray[np.int64] | None


_SINGLE_FIELDS = (
    types.float64[::1],
    GATE_COEFFICIENTS_TYPE,
    types.Array(types.float64, 1, "C", readonly=True),
    types.Array(types.complex128, 1, "C", readonly=True),
    types.float64,
    types.float64,
    types.float64,
)
_SINGLE_CONTEXT = types.NamedTuple((*_SINGLE_FIELDS, types.none), _SingleContext)
# np.argwhere returns a Fortran-order edge table, or C-order when it is empty.
_SINGLE_CONTEXT_C_EDGES = types.NamedTuple(
    (*_SINGLE_FIELDS, types.int64[:, ::1]), _SingleContext
)
_SINGLE_CONTEXT_F_EDGES = types.NamedTuple(
    (*_SINGLE_FIELDS, types.int64[::1, :]), _SingleContext
)


@warmup_njit(
    "(float64, complex128[::1], _SINGLE_CONTEXT)",
    "(float64, complex128[::1], _SINGLE_CONTEXT_C_EDGES)",
    "(float64, complex128[::1], _SINGLE_CONTEXT_F_EDGES)",
    nogil=True,
)
def _single_rhs(time, state, context):
    # The solver restarts at each subsegment; the Hamiltonian and envelope use
    # row-local time, not solver-local time or absolute carrier start.
    row_time = time + context.start_ns
    amplitudes = np.empty(1, dtype=np.complex128)
    amplitudes[0] = context.gain * sample_value(
        row_time + context.offset_ns, context.times, context.samples
    )
    h = interaction_hamiltonian(
        row_time, context.energy, context.coefficients, amplitudes, context.edges
    )
    size = len(context.energy)
    return (-2j * np.pi * h @ state.reshape(size, size)).ravel()


@warmup_njit(
    "(_SINGLE_CONTEXT, float64)",
    "(_SINGLE_CONTEXT_C_EDGES, float64)",
    "(_SINGLE_CONTEXT_F_EDGES, float64)",
    nogil=True,
)
def _single_unitaries(context, duration_ns):
    size = len(context.energy)
    result = np.empty((MIN_GATE_SEGMENTS, size, size), dtype=np.complex128)
    boundaries = np.linspace(0.0, duration_ns, MIN_GATE_SEGMENTS + 1)
    for segment in range(MIN_GATE_SEGMENTS):
        start, end = boundaries[segment], boundaries[segment + 1]
        interval = _SingleContext(
            context.energy,
            context.coefficients,
            context.times,
            context.samples,
            context.gain,
            context.offset_ns,
            start,
            context.edges,
        )
        state = integrate(
            _single_rhs,
            interval,
            np.eye(size, dtype=np.complex128).ravel(),
            end - start,
            Tolerances(_RTOL, _ATOL, _MAX_STEP_NS, np.inf, 0),
            1.0,
        )
        endpoint = state.reshape(size, size)
        endpoint *= np.exp(-2j * np.pi * context.energy * end)[:, None]
        endpoint *= np.exp(2j * np.pi * context.energy * start)[None, :]
        result[segment] = endpoint
    return result


@warmup_njit(
    "(_SINGLE_CONTEXT, float64, int64)",
    "(_SINGLE_CONTEXT_C_EDGES, float64, int64)",
    "(_SINGLE_CONTEXT_F_EDGES, float64, int64)",
    nogil=True,
)
def _adaptive_unitaries(context, duration_ns, segments):
    size = len(context.energy)
    result = np.empty((segments, size, size), dtype=np.complex128)
    boundaries = np.linspace(0.0, duration_ns, segments + 1)
    for segment in range(segments):
        start, end = boundaries[segment], boundaries[segment + 1]
        interval = _SingleContext(
            context.energy,
            context.coefficients,
            context.times,
            context.samples,
            context.gain,
            context.offset_ns,
            start,
            context.edges,
        )
        state = integrate(
            _single_rhs,
            interval,
            np.eye(size, dtype=np.complex128).ravel(),
            end - start,
            Tolerances(_RTOL, _ATOL, _MAX_STEP_NS, np.inf, 0),
            1.0,
        )
        endpoint = state.reshape(size, size)
        endpoint *= np.exp(-2j * np.pi * context.energy * end)[:, None]
        endpoint *= np.exp(2j * np.pi * context.energy * start)[None, :]
        result[segment] = endpoint
    return result


class _MultiContext(NamedTuple):
    """Tone-aligned samples; lengths exclude padding, start_ns is row-local."""

    energy: NDArray[np.float64]
    coefficients: RWACoefficients
    times: NDArray[np.float64]
    samples: NDArray[np.complex128]
    lengths: NDArray[np.int64]
    gains: NDArray[np.float64]
    offsets: NDArray[np.float64]
    start_ns: float


@njit(nogil=True, cache=True)
def _multi_rhs(time, state, context):
    row_time = time + context.start_ns
    amplitudes = np.empty(len(context.gains), dtype=np.complex128)
    for tone in range(len(context.gains)):
        length = context.lengths[tone]
        amplitudes[tone] = context.gains[tone] * sample_value(
            row_time + context.offsets[tone],
            context.times[tone, :length],
            context.samples[tone, :length],
        )
    h = interaction_hamiltonian(
        row_time, context.energy, context.coefficients, amplitudes
    )
    size = len(context.energy)
    return (-2j * np.pi * h @ state.reshape(size, size)).ravel()


@njit(nogil=True, cache=True)
def _multi_unitaries(context, duration_ns, segments):
    size = len(context.energy)
    result = np.empty((segments, size, size), dtype=np.complex128)
    boundaries = np.linspace(0.0, duration_ns, segments + 1)
    for segment in range(segments):
        start, end = boundaries[segment], boundaries[segment + 1]
        interval = _MultiContext(
            context.energy,
            context.coefficients,
            context.times,
            context.samples,
            context.lengths,
            context.gains,
            context.offsets,
            start,
        )
        state = integrate(
            _multi_rhs,
            interval,
            np.eye(size, dtype=np.complex128).ravel(),
            end - start,
            Tolerances(_RTOL, _ATOL, _MAX_STEP_NS, np.inf, 0),
            1.0,
        )
        endpoint = state.reshape(size, size)
        endpoint *= np.exp(-2j * np.pi * context.energy * end)[:, None]
        endpoint *= np.exp(2j * np.pi * context.energy * start)[None, :]
        result[segment] = endpoint
    return result


def _build_unitaries(
    table: SegmentTable,
    row: int,
    context: KernelContext,
    graph: PhaseGraph,
    segments: int,
) -> NDArray[np.complex128]:
    model = table.model(context.source, row)
    count = table.tones[row]
    energy = model.energies_ghz + graph.charges @ table.tone_frequency_ghz[row, :count]
    energy -= energy[0]

    original = rwa_coefficients(
        model,
        tuple(int(v) for v in table.tone_port[row, :count]),
        tuple(float(v) for v in table.tone_frequency_ghz[row, :count]),
        _row_retention(table, row, context),
    )
    coefficients = RWACoefficients(
        graph.positive,
        np.ascontiguousarray(graph.positive.conj().transpose(0, 2, 1)),
        original.diagonal,
    )

    if count == 1:
        env = table.envelopes[table.tone_envelope[row, 0]]
        single_context = _SingleContext(
            energy,
            coefficients,
            env.sample_ns,
            env.samples,
            float(table.tone_amplitude[row, 0]),
            float(table.tone_envelope_offset_ns[row, 0]),
            0.0,
            np.argwhere(
                (coefficients.positive[0] != 0) | (coefficients.negative[0] != 0)
            )
            if model.coherence_groups
            else None,
        )
        duration = float(table.duration_ns[row])
        if segments == MIN_GATE_SEGMENTS:
            return _single_unitaries(single_context, duration)
        return _adaptive_unitaries(single_context, duration, segments)

    envelopes = [table.envelopes[index] for index in table.tone_envelope[row, :count]]
    lengths = np.array([len(env.samples) for env in envelopes], dtype=np.int64)
    width = max(1, int(lengths.max()))
    times = np.zeros((count, width), dtype=np.float64)
    samples = np.zeros((count, width), dtype=np.complex128)
    for tone, env in enumerate(envelopes):
        times[tone, : lengths[tone]] = env.sample_ns
        samples[tone, : lengths[tone]] = env.samples
    multi_context = _MultiContext(
        energy,
        coefficients,
        times,
        samples,
        lengths,
        table.tone_amplitude[row, :count].copy(),
        table.tone_envelope_offset_ns[row, :count].copy(),
        0.0,
    )
    return _multi_unitaries(multi_context, float(table.duration_ns[row]), segments)


_GATE_PLAYBACK_DATA = types.Tuple(
    (
        types.Array(types.complex128, 4, "C", readonly=True),
        GATE_BATH_BATCH_TYPE,
        types.Array(types.int64, 3, "C", readonly=True),
        types.Array(types.int64, 1, "C", readonly=True),
    )
)
_PLAYBACK_ROW = types.Tuple(
    (types.float64[:, ::1], types.float64[:, ::1], types.float64[::1], types.int64[::1])
)


@warmup_njit(
    "(_GATE_PLAYBACK_DATA, int64[::1], _PLAYBACK_ROW, complex128[:, :, ::1])",
    nogil=True,
)
def _play(
    data,
    keys,
    playback,
    states,
):
    unitaries, baths, charges, segments = data
    theta, frequency, duration, tones = playback
    for row in range(len(states)):
        key = keys[row]
        charge = charges[key, :, : tones[row]]
        start = _charge_phases(charge, theta[row], frequency[row], 0.0)
        end = _charge_phases(charge, theta[row], frequency[row], duration[row])
        rho = states[row] * start.conj()[:, None] * start[None, :]
        half_step = gate_bath_at(baths, key)
        count = (
            MIN_GATE_SEGMENTS
            if unitaries.shape[1] == MIN_GATE_SEGMENTS
            else segments[key]
        )
        if len(half_step.blocks.rows):
            left = start
            for segment in range(count):
                right = (
                    end
                    if segment + 1 == count
                    else _charge_phases(
                        charge,
                        theta[row],
                        frequency[row],
                        duration[row] * (segment + 1) / count,
                    )
                )
                rho = split_lab_bath_step(
                    rho, unitaries[key, segment], half_step, (left, right)
                )
                left = right
        else:
            for segment in range(count):
                rho = split_lab_bath_step(rho, unitaries[key, segment], half_step)
        states[row] = rho * end[:, None] * end.conj()[None, :]


@warmup_njit(
    "(Array(int64, 2, 'A', readonly=True), float64[::1], float64[::1], float64)",
    nogil=True,
)
def _charge_phases(charges, theta, frequency, time):
    phase = np.empty(len(charges), dtype=np.complex128)
    for i in range(len(charges)):
        angle = 0.0
        for k in range(charges.shape[1]):
            angle += charges[i, k] * (theta[k] + 2 * np.pi * frequency[k] * time)
        phase[i] = np.exp(1j * angle)
    return phase


class CovariantGateKernel:
    """Shared adaptive U builder and playback for single/multi-tone families.

    Numerical guard checks shared calibrated RWA and bounded phase-graph pruning.
    Preparation refines secular splitting without relaxing its proxy threshold.
    The builder supports sampled slices and final sample hold within row support.
    Family guards decide admission; the multitone wrapper rejects every row.
    All gates compile Hilbert integration through the shared DOP853 solver.
    Dispatch/family wrappers own acquire-wide cost and reuse decisions.
    """

    revision = GATE_POLICY[0]
    guard_builds = False
    single_tone = False

    def guard(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> NDArray[np.bool_]:
        """Return numerical admissions without reading density or cache warmth."""
        accepted = _admitted(table, rows, context, single_tone=self.single_tone)
        accepted[accepted] = _split_supported(table, rows[accepted], context)
        return accepted

    def assess_guard(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> GuardResult:
        reason = "requires one sampled tone with |carrier| >= 0.05 GHz at fixed flux"
        accepted = (
            _admitted(table, rows, context, single_tone=self.single_tone)
            if context.check_guard
            else np.zeros(len(rows), dtype=bool)
        )
        executable = accepted.copy()
        executable[~accepted] = [
            single_gate_row_supported(table, int(row)) for row in rows[~accepted]
        ]
        # A split refusal leaves no executable product, even when the caller
        # waives the RWA guard or accepts other accuracy refusals as fallbacks.
        split_ok = _split_supported(table, rows[executable], context)
        if not split_ok.all():
            executable[executable] = split_ok
            accepted &= executable
            reason += " and retained bath transfer within the split budget"
        if not context.check_guard:
            return GuardResult(executable, precondition=reason)
        return GuardResult(
            accepted, accuracy_failed=executable & ~accepted, precondition=reason
        )

    def prepare_keys(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> NDArray[np.void]:
        """Hash full canonical physics, policy and budget; omit only start/theta.

        These are candidate equivalence keys. Only guard-admitted rows can build
        or consume a phase-reduced product. Source identity covers quadratures,
        dressed basis and all model parameters; bath bytes are also explicit.
        """
        by_physics: dict[bytes, bytes] = {}
        keys = []
        canonical = canonical_keys(table, context)
        for row in rows:
            physics = canonical[row]
            if physics not in by_physics:
                segments = gate_segments(table, int(row), context)
                by_physics[physics] = sha256(
                    physics + repr((context.budget, segments)).encode()
                ).digest()
            keys.append(np.void(by_physics[physics]))
        return np.array(keys, dtype="V32")

    def cost(self, table: SegmentTable, rows: NDArray[np.int64]) -> NDArray[np.float64]:
        """Four-step baseline work; the cold planner also charges adaptive n."""
        del table
        return np.full(len(rows), float(MIN_GATE_SEGMENTS))

    def prepare(
        self,
        keys: NDArray[np.void],
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> Prepared:
        """Build n U and half-step D per representative; failures propagate."""
        if len(keys) != len(rows) or not all(
            single_gate_row_supported(table, int(row)) for row in rows
        ):
            raise ValueError(
                "single-tone gate preparation requires executable key-aligned rows"
            )
        splits = [_gate_split(table, int(row), context) for row in rows]
        segments = np.array([split.segments for split in splits], dtype=np.int64)
        if np.any(segments == 0):
            raise ValueError("single-tone gate cannot prepare a split-budget refusal")
        unitaries, baths, charges = [], [], []
        width = int(np.max(table.tones[rows], initial=0))
        max_segments = np.max(segments, initial=0)
        for row, split in zip(rows, splits, strict=True):
            count = split.segments
            graph = _row_graph(table, int(row), context)
            u, half = split.unitaries, split.half_step
            if u is None:
                u = _build_unitaries(table, int(row), context, graph, count)
            padding = int(max_segments - count)
            unitaries.append(
                np.pad(u, ((0, padding), (0, 0), (0, 0))) if padding else u
            )
            if half is None:
                model = table.model(context.source, row)
                duration = float(table.duration_ns[row])
                bath = cached_secular_bath(context.source, model.level)
                half = bath.driven_half_step(
                    model, duration / (2 * count), duration, context.budget
                )
            baths.append(half)
            charges.append(
                np.pad(graph.charges, ((0, 0), (0, width - graph.charges.shape[1])))
            )
        prepared = GatePrepared(
            np.array(unitaries, dtype=np.complex128),
            GateBathBatch.pack(baths),
            np.array(charges, dtype=np.int64),
            segments,
        )
        for a in (
            prepared.unitaries,
            prepared.charges,
            prepared.segments,
        ):
            a.setflags(write=False)
        return prepared

    def guard_prepared(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> None:
        """Admission builds graph facts, not resident numerical propagators."""

    def bind_input(
        self,
        prepared: Prepared,
        key_index: int,
        table: SegmentTable,
        rows: NDArray[np.int64],
        source_initial: NDArray[np.complex128],
        context: KernelContext,
    ) -> None:
        """No density-dependent product; arbitrary joint input is supported."""

    def apply(
        self,
        prepared: Prepared,
        key_index: NDArray[np.int64],
        table: SegmentTable,
        rows: NDArray[np.int64],
        states: NDArray[np.complex128],
        context: ApplyContext,
    ) -> NDArray[np.bool_]:
        """Play n D-U-D steps and restore lab/DC frame at every endpoint.

        theta is the actual row-start phase, including absolute carrier origin.
        No clipping, trace correction, independent-qubit product or retry occurs.
        Invalid payload, row plan, state shape or key index raises ValueError.
        """
        if not isinstance(prepared, GatePrepared) or context.plan is not None:
            raise ValueError("joint gate requires its own payload and no row plan")
        size = prepared.unitaries.shape[-1]
        if (
            key_index.shape != rows.shape
            or states.shape != (len(rows), size, size)
            or np.any(key_index < 0)
            or np.any(key_index >= len(prepared.unitaries))
        ):
            raise ValueError("joint gate state/index shape mismatch")
        _play(
            (prepared.unitaries, prepared.bath, prepared.charges, prepared.segments),
            key_index,
            (
                table.tone_theta_rad[rows],
                table.tone_frequency_ghz[rows],
                table.duration_ns[rows],
                table.tones[rows],
            ),
            states,
        )
        return np.zeros(len(rows), dtype=bool)
