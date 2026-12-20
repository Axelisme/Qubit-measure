"""Batched closed-form fixed-branch fields for photon-number queries."""

from typing import NamedTuple

import numpy as np
from scipy.linalg import expm

from ._mode_basis import CavityModeBasis, cavity_mode_basis
from ._trajectories import ComplexArray, line_parameters
from .model import ReadoutModel, RealArray
from .request import PiecewiseLinearEnvelope, ReadoutPulse

_CALLABLE_SUBDIVISIONS = 2048
_MAX_BREAKPOINT_SUBDIVISIONS = 512
_LINEAR_SUBDIVISIONS_PER_PEAK = 1024


class _DriveSegments(NamedTuple):
    """Segment edges in ns, carrier offsets in rad/ns and incident fields.

    incidents[segment, carrier] is in sqrt(photons/ns) at the segment start.
    """

    edges: RealArray
    omegas: RealArray
    incidents: ComplexArray


def photon_trace(
    model: ReadoutModel,
    pulses: tuple[ReadoutPulse, ...],
    times: RealArray,
    initial: ComplexArray,
    origin: float,
) -> RealArray:
    """Evaluate a validated field and grid in the shared rotating frame.

    Build midpoint holds independently for each shaped pulse. Propagate only
    between segment edges; evaluate query offsets from their segment starts.
    """
    end = float(times[-1])
    if end == origin:
        photons = np.broadcast_to(
            np.abs(initial) ** 2, (1, len(model.state_labels), model.cavity_count)
        ).copy()
    else:
        relevant = tuple(p for p in pulses if p.start_ns < end and origin < p.end_ns)
        holds = tuple(_hold_edges(pulse) for pulse in relevant)
        cuts = np.unique(np.concatenate(([origin, end], *holds)))
        cuts = cuts[(origin <= cuts) & (cuts <= end)]
        reference = model.reference_frequency_ghz
        omegas = np.array([2 * np.pi * (p.frequency_ghz - reference) for p in relevant])
        incidents = np.empty((len(cuts) - 1, len(relevant)), dtype=np.complex128)
        for i, (pulse, edges, omega) in enumerate(
            zip(relevant, holds, omegas, strict=True)
        ):
            incidents[:, i] = _held_incidents(pulse, edges, cuts[:-1], float(omega))

        damping, coupling = line_parameters(model)
        generator = -damping
        if not np.isfinite(generator).all():
            raise RuntimeError("cavity generator is nonfinite")
        modes = cavity_mode_basis(generator, max_condition=32)
        fields = np.tile(initial, (len(generator), 1))
        segments = _DriveSegments(cuts, omegas, incidents)
        if modes is None:
            values = _augmented_trace(generator, coupling, fields, segments, times)
        else:
            values = _modal_trace(modes, coupling, fields, segments, times)
        photons = np.abs(values) ** 2
    if not np.isfinite(photons).all():
        raise RuntimeError("cavity photon propagation is nonfinite")
    return photons


def flat_photon_traces(
    model: ReadoutModel, pulses: tuple[ReadoutPulse, ...], times: RealArray
) -> RealArray | None:
    """Return (point, time, state, cavity) vacuum-start single-tone photons.

    Each point has one flat pulse starting at 0 ns and a row of nonnegative
    ns queries in `times`. None means the modal basis is ill-conditioned and
    the caller must use the general forward solver.
    """
    damping, coupling = line_parameters(model)
    modes = cavity_mode_basis(-damping, max_condition=32)
    if modes is None:
        return None
    end = np.array([p.end_ns for p in pulses])[:, None, None, None]
    t = times[..., None, None]
    on = np.minimum(t, end)
    off = t - on
    omega = (
        2
        * np.pi
        * np.array([p.frequency_ghz - model.reference_frequency_ghz for p in pulses])[
            :, None, None, None
        ]
    )
    rates = modes.eigenvalues[None, None]
    shifted = rates + 1j * omega
    response = _step_response(shifted, on)
    drive = (modes.inverse @ coupling[:, None])[..., 0]
    amplitude = np.array([p.amplitude for p in pulses])[:, None, None, None]
    values = response * drive * amplitude * np.exp(rates * off)
    photons = np.abs((modes.basis @ values[..., None])[..., 0]) ** 2
    if not np.isfinite(photons).all():
        raise RuntimeError("cavity photon propagation is nonfinite")
    return photons


def _hold_edges(pulse: ReadoutPulse) -> RealArray:
    envelope = pulse.envelope
    start, end = pulse.start_ns, pulse.end_ns
    if envelope is None or start == end:
        return np.array([start, end])
    corners = np.array([start, *pulse.breakpoints_ns, end])
    if isinstance(envelope, PiecewiseLinearEnvelope):
        knots = start + envelope.knots_ns
        corners = np.unique(
            np.concatenate((corners, knots[(start < knots) & (knots < end)]))
        )
        values = np.interp(corners - start, envelope.knots_ns, envelope.values)
        peak = float(np.max(np.abs(values)))
        if peak == 0:
            return corners
        required = _LINEAR_SUBDIVISIONS_PER_PEAK * np.abs(np.diff(values / peak))
        counts = np.maximum(1, np.ceil(required)).astype(np.intp)
    else:
        corners = np.unique(corners)
        # A short ramp still needs resolution when followed by a long plateau.
        # Limit the per-corner minimum when a callback already supplies dense cuts.
        minimum = max(
            1,
            min(
                _MAX_BREAKPOINT_SUBDIVISIONS,
                _CALLABLE_SUBDIVISIONS // (len(corners) - 1),
            ),
        )
        required = _CALLABLE_SUBDIVISIONS * (np.diff(corners) / (end - start))
        counts = np.maximum(minimum, np.ceil(required)).astype(np.intp)
    return _subdivide(corners, counts)


def _subdivide(
    corners: RealArray, counts: np.ndarray[tuple[int], np.dtype[np.intp]]
) -> RealArray:
    spans = np.repeat(np.arange(len(counts)), counts)
    first = np.repeat(np.cumsum(counts) - counts, counts)
    fractions = (np.arange(len(spans)) - first) / counts[spans]
    return np.unique(
        np.append(corners[spans] + fractions * np.diff(corners)[spans], corners[-1])
    )


def _held_incidents(
    pulse: ReadoutPulse, edges: RealArray, left: RealArray, omega: float
) -> ComplexArray:
    active = (pulse.start_ns <= left) & (left < pulse.end_ns)
    local = left[active] - pulse.start_ns
    values = pulse.amplitude * np.exp(1j * (pulse.phase_rad - omega * local))
    envelope = pulse.envelope
    if envelope is not None and len(values):
        indices = np.searchsorted(edges[1:-1], left[active], side="right")
        used, inverse = np.unique(indices, return_inverse=True)
        starts, ends = edges[used], edges[used + 1]
        # Use the left endpoint if the midpoint rounds to the excluded endpoint.
        midpoints = np.minimum(starts + (ends - starts) / 2, np.nextafter(ends, starts))
        local_midpoints = midpoints - pulse.start_ns
        if isinstance(envelope, PiecewiseLinearEnvelope):
            amplitudes = np.interp(local_midpoints, envelope.knots_ns, envelope.values)
        else:
            amplitudes = np.fromiter(
                (envelope(float(t)) for t in local_midpoints),
                dtype=np.complex128,
                count=len(used),
            )
        values *= amplitudes[inverse]
    if not np.isfinite(values).all():
        raise ValueError("readout envelope must be finite")
    result = np.zeros(len(left), dtype=np.complex128)
    result[active] = values
    return result


def _modal_trace(
    modes: CavityModeBasis,
    coupling: RealArray,
    fields: ComplexArray,
    segments: _DriveSegments,
    times: RealArray,
) -> ComplexArray:
    cuts, omegas, incidents = segments
    drive = (modes.inverse @ coupling[:, None])[..., 0]
    if (
        len(omegas) == 1
        and omegas[0] == 0
        and incidents[0, 0] != 0
        and not np.any(fields)
        and (len(incidents) == 1 or (len(incidents) == 2 and incidents[1, 0] == 0))
    ):
        # Vacuum, one constant drive in its carrier frame, then optional
        # ringdown. Evaluate the forced response only through switch-off.
        values = _vacuum_step(modes.eigenvalues, incidents[0, 0] * drive, cuts, times)
        return (modes.basis @ values[..., None])[..., 0]

    starts = np.empty((len(cuts) - 1, *fields.shape), dtype=np.complex128)
    starts[0] = (modes.inverse @ fields[..., None])[..., 0]
    if len(starts) > 1:
        decay, forced = _modal_terms(
            modes.eigenvalues, drive, omegas, incidents[:-1], np.diff(cuts)[:-1]
        )
        for i, (memory, addition) in enumerate(zip(decay, forced, strict=True)):
            starts[i + 1] = memory * starts[i] + addition

    # The only recurrence is between physical holds, not between query samples.
    segment = np.searchsorted(cuts[1:-1], times, side="right")
    decay, forced = _modal_terms(
        modes.eigenvalues, drive, omegas, incidents[segment], times - cuts[segment]
    )
    values = decay * starts[segment] + forced
    return (modes.basis @ values[..., None])[..., 0]


def _vacuum_step(
    rates: ComplexArray, drive: ComplexArray, cuts: RealArray, times: RealArray
) -> ComplexArray:
    start, stop = cuts[:2]
    active = int(np.searchsorted(times, stop, side="right"))
    elapsed = (times[:active] - start)[:, None, None]
    field = drive * _step_response(rates, elapsed)
    if active == len(times):
        return field
    end_field = (
        field[active - 1]
        if active and times[active - 1] == stop
        else drive * _step_response(rates, np.array(stop - start))
    )
    decay = np.exp(rates * (times[active:] - stop)[:, None, None])
    return np.concatenate((field, decay * end_field))


def _modal_terms(
    rates: ComplexArray,
    drive: ComplexArray,
    omegas: RealArray,
    incidents: ComplexArray,
    elapsed: RealArray,
) -> tuple[ComplexArray, ComplexArray]:
    t = elapsed[:, None, None]
    decay = np.exp(rates * t)
    forced = np.zeros_like(decay)
    for omega, incident in zip(omegas, incidents.T, strict=True):
        if not np.any(incident):
            continue
        shifted = rates + 1j * omega
        response = _step_response(shifted, t)
        forced += (incident[:, None, None] * np.exp(-1j * omega * t)) * drive * response
    return decay, forced


def _step_response(shifted: ComplexArray, elapsed: RealArray) -> ComplexArray:
    # expm1(x*t)/x retains the short-time limit and extends to t at x=0.
    numerator = np.expm1(shifted * elapsed)
    response = np.broadcast_to(elapsed, numerator.shape).astype(np.complex128)
    np.divide(numerator, shifted, out=response, where=shifted != 0)
    return response


def _augmented_trace(
    generator: ComplexArray,
    coupling: RealArray,
    fields: ComplexArray,
    segments: _DriveSegments,
    times: RealArray,
) -> ComplexArray:
    """Evaluate the same closed form without requiring a regular eigenbasis."""
    cuts, omegas, incidents = segments
    states, cavities = fields.shape
    carriers = len(omegas)
    augmented = np.zeros(
        (states, cavities + carriers, cavities + carriers), dtype=np.complex128
    )
    augmented[:, :cavities, :cavities] = generator
    augmented[:, cavities:, cavities:] = np.diag(-1j * omegas)
    carrier_start = np.ones((states, carriers))
    output = np.empty((len(times), states, cavities), dtype=np.complex128)
    cursor = 0
    for left, right, incident in zip(cuts[:-1], cuts[1:], incidents, strict=True):
        stop = int(np.searchsorted(times, right, side="right"))
        queries = times[cursor:stop]
        # Always evaluate the right edge to seed the next segment.
        offsets = (
            np.append(queries, right)
            if not len(queries) or queries[-1] != right
            else queries
        )
        augmented[:, :cavities, cavities:] = coupling[:, None] * incident
        start = np.concatenate((fields, carrier_start), axis=1)
        propagators = np.asarray(
            expm((offsets - left)[:, None, None, None] * augmented), dtype=np.complex128
        )
        values = (propagators[..., :cavities, :] @ start[..., None])[..., 0]
        output[cursor:stop] = values[: len(queries)]
        fields = values[-1]
        cursor = stop
    return output
