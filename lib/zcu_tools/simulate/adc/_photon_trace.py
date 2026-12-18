"""Batched closed-form fixed-branch fields for photon-number queries."""

from dataclasses import replace

import numpy as np
from scipy.linalg import expm

from ._mode_basis import CavityModeBasis, cavity_mode_basis
from ._trajectories import ComplexArray, line_parameters
from .model import ReadoutModel, RealArray
from .request import ReadoutPulse

_SHAPED_SUBDIVISIONS = 64


def photon_trace(
    model: ReadoutModel,
    pulses: tuple[ReadoutPulse, ...],
    times: RealArray,
    initial: ComplexArray,
    boundaries: RealArray,
) -> RealArray:
    """Evaluate photon numbers from a validated field, query grid and span cuts.

    boundaries contains the origin, final query and all pulse/envelope corners.
    Add midpoint-hold subdivisions to shaped supports. Propagate only between
    segment edges; evaluate all query offsets in each segment from its start.
    """
    origin, end = float(boundaries[0]), float(boundaries[-1])
    output = np.empty((len(times), len(model.state_labels), model.cavity_count))
    if end == origin:
        output[0] = np.abs(initial) ** 2
    else:
        reference = pulses[0].frequency_ghz if pulses else model.reference_frequency_ghz
        shift = 2 * np.pi * (reference - model.reference_frequency_ghz)
        pulses = tuple(
            replace(pulse, phase_rad=pulse.phase_rad + shift * pulse.start_ns)
            for pulse in pulses
        )
        generator, coupling = line_parameters(
            replace(model, reference_frequency_ghz=reference)
        )
        generator = -generator
        modes = cavity_mode_basis(generator, max_condition=32)
        fields = np.tile(initial * np.exp(1j * shift * origin), (len(generator), 1))
        cuts = _segment_cuts(boundaries, pulses, origin, end)
        cursor = 0
        for left, right in zip(cuts[:-1], cuts[1:], strict=True):
            active = tuple(
                pulse for pulse in pulses if pulse.start_ns <= left < pulse.end_ns
            )
            omegas = np.array(
                [2 * np.pi * (pulse.frequency_ghz - reference) for pulse in active]
            )
            incident = np.array(
                [
                    _held_incident(pulse, float(left), float(right), reference, omega)
                    for pulse, omega in zip(active, omegas, strict=True)
                ],
                dtype=np.complex128,
            )
            stop = int(np.searchsorted(times, right, side="right"))
            queries = times[cursor:stop]
            # Always evaluate the right edge to seed the next segment.
            elapsed = (
                np.append(queries, right) - left
                if not len(queries) or queries[-1] != right
                else queries - left
            )
            if modes is None:
                values = _augmented_fields(
                    generator, coupling, fields, omegas, incident, elapsed
                )
            else:
                values = _modal_fields(
                    modes, coupling, fields, omegas, incident, elapsed
                )
            output[cursor:stop] = np.abs(values[: len(queries)]) ** 2
            fields = values[-1]
            cursor = stop
    if not np.isfinite(output).all():
        raise RuntimeError("cavity photon propagation is nonfinite")
    return output


def _segment_cuts(
    boundaries: RealArray, pulses: tuple[ReadoutPulse, ...], origin: float, end: float
) -> RealArray:
    cuts = [boundaries]
    for pulse in pulses:
        left, right = max(origin, pulse.start_ns), min(end, pulse.end_ns)
        if pulse.envelope is not None and left < right:
            cuts.append(np.linspace(left, right, _SHAPED_SUBDIVISIONS + 1))
    return np.unique(np.concatenate(cuts)) if len(cuts) > 1 else boundaries


def _held_incident(
    pulse: ReadoutPulse, left: float, right: float, reference: float, omega: float
) -> complex:
    if pulse.envelope is None:
        return pulse.incident(left, reference)
    sample = left + (right - left) / 2
    if sample == right:  # No representable midpoint inside this half-open interval.
        sample = left
    # Preserve the sampled envelope while rewinding the carrier to the start.
    return complex(
        pulse.incident(sample, reference) * np.exp(1j * omega * (sample - left))
    )


def _modal_fields(
    modes: CavityModeBasis,
    coupling: RealArray,
    fields: ComplexArray,
    omegas: RealArray,
    incident: ComplexArray,
    elapsed: RealArray,
) -> ComplexArray:
    t = elapsed[:, None, None]
    rates = modes.eigenvalues
    values = np.exp(rates * t) * (modes.inverse @ fields[..., None])[..., 0]
    drive = (modes.inverse @ coupling[:, None])[..., 0]
    for omega, amplitude in zip(omegas, incident, strict=True):
        if amplitude == 0:
            continue
        shifted = rates + 1j * omega
        # expm1(x*t)/x retains the short-time limit and extends to t at x=0.
        response = np.broadcast_to(t, values.shape).astype(np.complex128)
        np.divide(np.expm1(shifted * t), shifted, out=response, where=shifted != 0)
        values += (amplitude * np.exp(-1j * omega * t)) * drive * response
    return (modes.basis @ values[..., None])[..., 0]


def _augmented_fields(
    generator: ComplexArray,
    coupling: RealArray,
    fields: ComplexArray,
    omegas: RealArray,
    incident: ComplexArray,
    elapsed: RealArray,
) -> ComplexArray:
    """Use the same constant-envelope solution without requiring an eigenbasis."""
    states, cavities = fields.shape
    carriers = len(omegas)
    augmented = np.zeros(
        (states, cavities + carriers, cavities + carriers), dtype=np.complex128
    )
    augmented[:, :cavities, :cavities] = generator
    augmented[:, :cavities, cavities:] = coupling[:, None] * incident
    augmented[:, cavities:, cavities:] = np.diag(-1j * omegas)
    start = np.concatenate((fields, np.ones((states, carriers))), axis=1)
    propagators = np.asarray(
        expm(elapsed[:, None, None, None] * augmented), dtype=np.complex128
    )
    return (propagators[..., :cavities, :] @ start[..., None])[..., 0]
