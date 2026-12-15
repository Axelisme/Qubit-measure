"""Shared packed secular operators and playback for both DOP853 kernels."""

from typing import NamedTuple

import numpy as np
from numba import types
from numpy.typing import NDArray

from ...compilation import warmup_njit
from .._envelope import sample_value
from ..kernel import SegmentTable
from ..secular import SecularModel
from ._dop853_intervals import INTERVAL_TYPE, Interval, playback_time
from ._secular import secular_bath_ode


class Models(NamedTuple):
    """Read-only secular arrays packed over models (k), size M and ports P.

    energies: (k,M) GHz; rates/decay: (k,M,M) in ns^-1. The off-diagonal
    entries of Q are in rates (diagonal zero); decay stores coherence loss
    off the diagonal and -diag(Q) on the diagonal. x/y: (k,P,M,M) drive
    quadratures in GHz. basis: (k,M,M) eigenvectors in fixed coordinates.
    ports: (k,) valid port counts. jumps/jumps_adjoint: (sum L counts,M,M),
    complex L and L† keyed by jump_offsets (k+1,). loss: (k,M,M), sum L†L,
    or empty without jumps. transfer_offsets (k+1,) delimit each model's
    cross terms in transfer_target, transfer_source (row-major flat density
    indices) and transfer_coefficient (complex, ns^-1).
    """

    energies: NDArray[np.float64]
    rates: NDArray[np.float64]
    decay: NDArray[np.float64]
    x: NDArray[np.complex128]
    y: NDArray[np.complex128]
    basis: NDArray[np.complex128]
    ports: NDArray[np.int64]
    jump_offsets: NDArray[np.int64]
    jumps: NDArray[np.complex128]
    jumps_adjoint: NDArray[np.complex128]
    loss: NDArray[np.complex128]
    transfer_offsets: NDArray[np.int64]
    transfer_target: NDArray[np.int64]
    transfer_source: NDArray[np.int64]
    transfer_coefficient: NDArray[np.complex128]


class Segments(NamedTuple):
    """Numba playback arrays with SegmentTable semantics.

    timeline/start/duration/tones: (rows,) timeline index, ns support and count.
    port/frequency/gain/theta/envelope/offset: (rows,P) active tone slots with
    model port index, GHz, real gain, rad, envelope index and local offset ns.
    sample_offsets: (envelopes+1,) ragged bounds into sample_time (ns) and
    samples (complex amplitudes); an empty span denotes constant unity.
    flux_offsets/time: optional ragged absolute flux-waveform sample times for
    the row's sampled-control stops. Ordinary DOP853 leaves these empty;
    only continuous-flux DOP853 packs them.
    """

    timeline: NDArray[np.int64]
    start: NDArray[np.float64]
    duration: NDArray[np.float64]
    tones: NDArray[np.int64]
    port: NDArray[np.int64]
    frequency: NDArray[np.float64]
    gain: NDArray[np.float64]
    theta: NDArray[np.float64]
    envelope: NDArray[np.int64]
    offset: NDArray[np.float64]
    sample_offsets: NDArray[np.int64]
    sample_time: NDArray[np.float64]
    samples: NDArray[np.complex128]
    flux_offsets: NDArray[np.int64]
    flux_time: NDArray[np.float64]


class Context(NamedTuple):
    """Packed row/model and interval-local playback clocks for RHS evaluation."""

    models: Models
    segments: Segments
    row: int
    model: int
    interval: Interval


_MODEL_SCALARS = types.Array(types.float64, 2, "C", readonly=True)
_MODEL_RATES = types.Array(types.float64, 3, "C", readonly=True)
_MODEL_MATRICES = types.Array(types.complex128, 3, "C", readonly=True)
_MODEL_DRIVES = types.Array(types.complex128, 4, "C", readonly=True)
_MODEL_INDICES = types.Array(types.int64, 1, "C", readonly=True)
MODELS_TYPE = types.NamedTuple(
    (
        _MODEL_SCALARS,  # energies
        _MODEL_RATES,  # rates
        _MODEL_RATES,  # decay
        _MODEL_DRIVES,  # x
        _MODEL_DRIVES,  # y
        _MODEL_MATRICES,  # basis
        _MODEL_INDICES,  # ports
        _MODEL_INDICES,  # jump_offsets
        _MODEL_MATRICES,  # jumps
        _MODEL_MATRICES,  # jumps_adjoint
        _MODEL_MATRICES,  # loss
        _MODEL_INDICES,  # transfer_offsets
        _MODEL_INDICES,  # transfer_target
        _MODEL_INDICES,  # transfer_source
        types.Array(types.complex128, 1, "C", readonly=True),  # transfer_coefficient
    ),
    Models,
)


def _segments_type(*, readonly_samples: bool):
    readonly_ints = types.Array(types.int64, 1, "C", readonly=True)
    readonly_times = types.Array(types.float64, 1, "C", readonly=True)
    readonly_slots = types.Array(types.int64, 2, "C", readonly=True)
    readonly_tone_values = types.Array(types.float64, 2, "C", readonly=True)
    sample_indices = types.Array(types.int64, 1, "C", readonly=readonly_samples)
    sample_times = types.Array(types.float64, 1, "C", readonly=readonly_samples)
    sample_values = types.Array(types.complex128, 1, "C", readonly=readonly_samples)
    return types.NamedTuple(
        (
            readonly_ints,  # timeline
            readonly_times,  # start
            readonly_times,  # duration
            readonly_ints,  # tones
            readonly_slots,  # port
            readonly_tone_values,  # frequency
            readonly_tone_values,  # gain
            readonly_tone_values,  # theta
            readonly_slots,  # envelope
            readonly_tone_values,  # offset
            sample_indices,  # sample_offsets
            sample_times,  # sample_time
            sample_values,  # samples
            sample_indices,  # flux_offsets
            sample_times,  # flux_time
        ),
        Segments,
    )


# WorkPlan freezes packed segments; period-table tails pack without a WorkPlan.
SEGMENTS_TYPE = _segments_type(readonly_samples=True)
TAIL_SEGMENTS_TYPE = _segments_type(readonly_samples=False)
DRIVE_CONTEXT_TYPE = types.NamedTuple(
    (MODELS_TYPE, SEGMENTS_TYPE, types.int64, types.int64, INTERVAL_TYPE), Context
)
TAIL_DRIVE_CONTEXT_TYPE = types.NamedTuple(
    (MODELS_TYPE, TAIL_SEGMENTS_TYPE, types.int64, types.int64, INTERVAL_TYPE), Context
)


def pack_models(
    models: list[SecularModel], *, include_transfer: bool = False
) -> Models:
    """Copy equal-size secular models to read-only arrays; reject size mismatch.

    Migrated families request sparse common-bath terms with include_transfer.
    Other callers keep the element-wise approximation.
    """
    size = len(models[0].energies_ghz) if models else 0
    if any(len(model.energies_ghz) != size for model in models):
        raise ValueError("DOP853 models must share a state dimension")
    count = len(models)
    width = max((len(model.drives) for model in models), default=0)
    energies = np.empty((count, size))
    rates = np.empty((count, size, size))
    decay = np.empty_like(rates)
    x = np.zeros((count, width, size, size), dtype=np.complex128)
    y = np.zeros_like(x)
    basis = np.empty((count, size, size), dtype=np.complex128)
    ports = np.empty(count, dtype=np.int64)
    transfer_offsets = np.zeros(count + 1, dtype=np.int64)
    targets: list[NDArray[np.int64]] = []
    sources: list[NDArray[np.int64]] = []
    coefficients: list[NDArray[np.complex128]] = []
    for index, model in enumerate(models):
        energies[index] = model.energies_ghz
        bath = secular_bath_ode(model, include_transfer=include_transfer)
        # Q's diagonal already enters the RHS as -decay[i,i] * rho[i,i].
        rates[index] = bath.population_generator
        np.fill_diagonal(rates[index], 0)
        decay[index] = bath.coherence_decay
        terms = len(bath.transfer_coefficient)
        transfer_offsets[index + 1] = transfer_offsets[index] + terms
        if terms:
            targets.append(bath.transfer_target)
            sources.append(bath.transfer_source)
            coefficients.append(bath.transfer_coefficient)
        basis[index] = model.eigenvectors
        ports[index] = len(model.drives)
        for port, drive in enumerate(model.drives):
            x[index, port] = drive.in_phase_ghz
            y[index, port] = drive.quadrature_ghz
    jump_offsets = np.r_[
        0, np.cumsum([len(m.collapse_operators) for m in models], dtype=np.int64)
    ]
    jumps = np.empty((jump_offsets[-1], size, size), dtype=np.complex128)
    loss = np.zeros((count if len(jumps) else 0, size, size), dtype=np.complex128)
    for index, model in enumerate(models):
        for j, jump in enumerate(model.collapse_operators, start=jump_offsets[index]):
            jumps[j] = jump
            loss[index] += jump.conj().T @ jump
    adjoint = np.ascontiguousarray(jumps.conj().swapaxes(1, 2))
    packed = Models(
        energies,
        rates,
        decay,
        x,
        y,
        basis,
        ports,
        jump_offsets,
        jumps,
        adjoint,
        loss,
        transfer_offsets,
        np.concatenate(targets) if targets else np.empty(0, dtype=np.int64),
        np.concatenate(sources) if sources else np.empty(0, dtype=np.int64),
        np.concatenate(coefficients)
        if coefficients
        else np.empty(0, dtype=np.complex128),
    )
    for array in packed:
        array.setflags(write=False)
    return packed


def pack_segments(table: SegmentTable, *, include_flux: bool = False) -> Segments:
    """Pack envelopes and optionally flux knots for continuous-flux integration.

    Ordinary DOP853 ignores the flux waveform and keeps empty flux arrays.
    The chain runner considers only knots within each row's local time window.
    """
    waveform = table.flux_waveform if include_flux else None
    offsets = np.zeros(len(table.envelopes) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(envelope.samples) for envelope in table.envelopes])
    if table.envelopes:
        times = np.concatenate([envelope.sample_ns for envelope in table.envelopes])
        samples = np.concatenate([envelope.samples for envelope in table.envelopes])
    else:
        times = np.empty(0)
        samples = np.empty(0, dtype=np.complex128)
    return Segments(
        table.timeline,
        table.start_ns,
        table.duration_ns,
        table.tones,
        table.tone_port,
        table.tone_frequency_ghz,
        table.tone_amplitude,
        table.tone_theta_rad,
        table.tone_envelope,
        table.tone_envelope_offset_ns,
        offsets,
        times,
        samples,
        waveform.offsets if waveform is not None else np.empty(0, dtype=np.int64),
        waveform.time_ns if waveform is not None else np.empty(0),
    )


@warmup_njit("(float64, DRIVE_CONTEXT_TYPE)", nogil=True)
def hamiltonian(time, context):
    """Return H0 plus drives in row eigenbasis at interval-local time in ns."""
    size = context.models.energies.shape[1]
    h = np.empty((size, size), dtype=np.complex128)
    fill_hamiltonian(time, context, h)
    return h


@warmup_njit(
    "(float64, DRIVE_CONTEXT_TYPE, int64)",
    "(float64, TAIL_DRIVE_CONTEXT_TYPE, int64)",
    nogil=True,
)
def drive_amplitude(time, context, tone):
    """Evaluate a tone at interval-local ns without restarting its carrier."""
    segments, row, interval = context.segments, context.row, context.interval
    env = segments.envelope[row, tone]
    begin, end = segments.sample_offsets[env : env + 2]
    local = playback_time(
        time, interval.envelope[tone, 0], interval.envelope[tone, 1], interval.duration
    )
    amplitude = sample_value(
        local, segments.sample_time[begin:end], segments.samples[begin:end]
    )
    row_time = playback_time(
        time, interval.row_start, interval.row_end, interval.duration
    )
    phase = (
        segments.theta[row, tone] + 2 * np.pi * segments.frequency[row, tone] * row_time
    )
    return segments.gain[row, tone] * amplitude * np.exp(1j * phase)


@warmup_njit(
    "(float64, DRIVE_CONTEXT_TYPE, complex128[:, ::1])",
    "(float64, TAIL_DRIVE_CONTEXT_TYPE, complex128[:, ::1])",
    nogil=True,
)
def fill_hamiltonian(time: float, context: Context, h: NDArray[np.complex128]) -> None:
    """Overwrite row-owned H with H0 plus drives in the secular eigenbasis.

    time is interval-local ns; context retains each control's source clock.
    h is a writable complex128 (M,M) workspace matching the model dimension.
    Tone and scalar accumulation order matches the allocating Hamiltonian.
    No workspace may be shared between concurrently integrating rows.
    """
    models, segments, row, model, _ = context
    size = models.energies.shape[1]
    h[:] = 0.0
    for index in range(size):
        h[index, index] = models.energies[model, index]
    for tone in range(segments.tones[row]):
        z = drive_amplitude(time, context, tone)
        port = segments.port[row, tone]
        for target in range(size):
            for source in range(size):
                h[target, source] += (
                    z.real * models.x[model, port, target, source]
                    + z.imag * models.y[model, port, target, source]
                )
