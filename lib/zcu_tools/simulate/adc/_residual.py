"""Fixed-state residual photon diagnostics; never used to generate ADC signals."""

from dataclasses import dataclass
from pathlib import Path
from warnings import warn

import numpy as np
from numpy.typing import NDArray

from .._expm import stable_expm
from ._constant import ConstantLine
from ._trajectories import ComplexArray, line_parameters
from .cavity import fixed_state_line, free_field_propagators
from .model import ReadoutModel, RealArray
from .readout_batch import ReadoutBatch, ReadoutEvent
from .request import PiecewiseLinearEnvelope, ReadoutPulse

_WARNING_ORIGIN = (str(Path(__file__).parent),)
_PHOTON_WARNING_THRESHOLD = 0.01


@dataclass(frozen=True)
class _Boundary:
    pulses: tuple[ReadoutPulse, ...]
    end_ns: float
    next_start_ns: float


def _owner_pulses(event: ReadoutEvent) -> tuple[ReadoutPulse, ...]:
    """Keep positive-duration tones sharing the first driven pulse's start."""
    pulses = tuple(p for p in event.pulses if p.end_ns > p.start_ns)
    if not pulses:
        return ()
    start = pulses[0].start_ns
    return tuple(p for p in pulses if p.start_ns == start)


def _boundary(
    previous: tuple[ReadoutPulse, ...], following: tuple[ReadoutPulse, ...]
) -> _Boundary | None:
    end_ns = max(p.end_ns for p in previous)
    next_start_ns = following[0].start_ns
    if next_start_ns < end_ns:
        return None
    return _Boundary(previous, end_ns, next_start_ns)


class _FixedLine:
    """Analytic terminal fields with batch-local reuse across shifted pulses."""

    def __init__(self, model: ReadoutModel) -> None:
        self._reference = model.reference_frequency_ghz
        self._a, self._v = line_parameters(model)
        self._flat_line: ConstantLine | None = None
        self._endpoints: dict[tuple[object, ...], ComplexArray] = {}
        self._free_steps: dict[float, ComplexArray] = {}

    def max_photons(self, boundary: _Boundary) -> float | None:
        """Largest total photon count in any branch, or None for an opaque drive."""
        field = np.zeros(self._a.shape[:2], dtype=np.complex128)
        for pulse in boundary.pulses:
            tail = self._at_end(pulse, boundary.end_ns)
            if tail is None:
                return None
            field += tail
        step = self._free_step(boundary.next_start_ns - boundary.end_ns)
        incoming = (step @ field[..., None])[..., 0]
        return float(np.max(np.sum(np.abs(incoming) ** 2, axis=-1)))

    def _free_step(self, elapsed: float) -> ComplexArray:
        if elapsed not in self._free_steps:
            self._free_steps[elapsed] = free_field_propagators(self._a, elapsed)
        return self._free_steps[elapsed]

    def _at_end(self, pulse: ReadoutPulse, end_ns: float) -> ComplexArray | None:
        duration = pulse.end_ns - pulse.start_ns
        omega = 2 * np.pi * (pulse.frequency_ghz - self._reference)
        envelope = pulse.envelope
        if envelope is not None and not isinstance(envelope, PiecewiseLinearEnvelope):
            return None
        key = (duration, omega, None if envelope is None else envelope.content_key)
        if key not in self._endpoints:
            self._endpoints[key] = self._carrier_field(duration, omega, envelope)
        amplitude = pulse.amplitude * np.exp(1j * pulse.phase_rad)
        step = self._free_step(end_ns - pulse.end_ns)
        return amplitude * (step @ self._endpoints[key][..., None])[..., 0]

    def _carrier_field(
        self, duration: float, omega: float, envelope: PiecewiseLinearEnvelope | None
    ) -> ComplexArray:
        if envelope is None:
            if self._flat_line is None:
                self._flat_line = fixed_state_line(self._a, self._v)
            return self._flat_line.coherent_step(
                np.zeros(self._a.shape[:2], dtype=np.complex128),
                np.array([1.0 + 0.0j]),
                np.array([omega]),
                duration,
            )
        # In the carrier frame, the drive is affine on each envelope segment.
        # Augment alpha by (envelope, slope) for a singular-safe exponential.
        states, cavities, _ = self._a.shape
        generator = np.zeros((states, cavities + 2, cavities + 2), dtype=np.complex128)
        generator[:, :cavities, :cavities] = -self._a + 1j * omega * np.eye(cavities)
        generator[:, :cavities, cavities] = self._v
        generator[:, cavities, cavities + 1] = 1
        times = [*envelope.knots_ns[envelope.knots_ns < duration], duration]
        state = np.zeros((states, cavities + 2, 1), dtype=np.complex128)
        for start, end in zip(times[:-1], times[1:], strict=True):
            dt = float(end - start)
            left = envelope(float(start))
            right = envelope(float(end))
            state[:, cavities:, 0] = (left, (right - left) / dt)
            state = stable_expm(generator * dt) @ state
        return state[:, :cavities, 0] * np.exp(-1j * omega * duration)


def warn_residual_photons(
    batch: ReadoutBatch, *, points: NDArray[np.int64] | None = None
) -> None:
    """Warn about unmodeled cavity memory between consecutive physical reads.

    batch supplies ordered event contents, the shared line model and the
    point-to-content mapping. Each read's owner tones are positive-duration
    pulses sharing the first positive-duration pulse's start in the event's
    pulse tuple. Pulses from earlier windows do not drive the estimate.
    An event with owner tones counts even if its grids are empty. Events
    without positive-duration pulses do not count. Overlapping owner supports
    do not have a free-decay interval and are not assessed.

    points optionally maps batch rows to unique nonnegative int64 acquire point
    numbers, one per row. None uses zero-based batch row numbers. An invalid
    mapping raises ValueError. Each source event warns once if the maximum
    across fixed-state branches is at least 0.01 residual photons at the next
    read start, naming the affected points and the maximum. An arbitrary
    callback on an assessed boundary makes the estimate unavailable and emits
    one separate warning per batch. No callback is invoked, ADC traces solved,
    raw shots materialized, or residual field added to IQ or qubit evolution.
    """
    if points is not None:
        points = np.asarray(points)
        if (
            points.dtype != np.int64
            or points.shape != batch.content_index.shape
            or np.any(points < 0)
            or np.unique(points).size != points.size
        ):
            raise ValueError(
                "points must be unique nonnegative int64 acquire indices, one per batch row"
            )
    boundaries_per_content = len(batch.events[0]) - 1
    if boundaries_per_content == 0 or not batch.content_index.size:
        return
    line = _FixedLine(batch.model)
    photons = np.zeros((len(batch.events), boundaries_per_content))
    unassessed = False
    for content in np.unique(batch.content_index):
        reads = [
            (event, pulses)
            for event, read in enumerate(batch.events[content])
            if (pulses := _owner_pulses(read))
        ]
        for (event, previous), (_, following) in zip(
            reads[:-1], reads[1:], strict=True
        ):
            if (boundary := _boundary(previous, following)) is None:
                continue
            estimate = line.max_photons(boundary)
            if estimate is None:
                unassessed = True
            else:
                photons[content, event] = estimate
    if unassessed:
        warn(
            "Residual field not assessed at some read boundaries in this batch: "
            "an arbitrary callback envelope does not provide a terminal field. "
            "The residual field and its effects on IQ and the qubit are not modeled.",
            stacklevel=2,
            skip_file_prefixes=_WARNING_ORIGIN,
        )
    _warn_photon_counts(photons, batch.content_index, points)


def _warn_photon_counts(
    photons: RealArray,
    content_index: NDArray[np.int64],
    points: NDArray[np.int64] | None,
) -> None:
    """Report affected points per source event, without one warning per point."""
    for event, values in enumerate(photons.T):
        maximum = values.max()
        if maximum < _PHOTON_WARNING_THRESHOLD:
            continue
        rows = np.flatnonzero(values[content_index] >= _PHOTON_WARNING_THRESHOLD)
        affected = rows if points is None else points[rows]
        examples = ", ".join(f"point {p}" for p in affected[:8])
        if len(affected) > 8:
            examples += f" and {len(affected) - 8} more points"
        warn(
            f"Residual photons at {examples} after event {event} "
            f"(max {maximum:.12g} at the next read start); "
            "the residual field and its effects on IQ and the qubit are not modeled.",
            stacklevel=2,
            skip_file_prefixes=_WARNING_ORIGIN,
        )
