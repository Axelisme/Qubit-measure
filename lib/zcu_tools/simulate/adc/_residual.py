"""Fixed-state residual photon diagnostics; never used to generate ADC signals."""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from warnings import warn

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from ._trajectories import ComplexArray, line_parameters
from .model import ReadoutModel, RealArray
from .request import PiecewiseLinearEnvelope, ReadoutPulse

if TYPE_CHECKING:
    from .readout_batch import ReadoutBatch, ReadoutEvent


_WARNING_ORIGIN = (str(Path(__file__).parent),)
_PHOTON_WARNING_THRESHOLD = 0.01


@dataclass(frozen=True)
class _Boundary:
    pulses: tuple[ReadoutPulse, ...]
    end_ns: float
    next_start_ns: float


def _boundary(previous: "ReadoutEvent", following: "ReadoutEvent") -> _Boundary | None:
    if not following.grids:
        return None
    pulses = tuple(p for p in previous.pulses if p.end_ns > p.start_ns)
    next_starts = [p.start_ns for p in following.pulses if p.end_ns > p.start_ns]
    if not pulses or not next_starts:
        return None
    end_ns = max(p.end_ns for p in pulses)
    next_start_ns = min(next_starts)
    # Successive windows can reuse a pulse. Then there is no free-decay interval.
    if next_start_ns < end_ns:
        return None
    return _Boundary(pulses, end_ns, next_start_ns)


class _FixedLine:
    """Analytic terminal fields with batch-local reuse across shifted pulses."""

    def __init__(self, model: ReadoutModel) -> None:
        self._reference = model.reference_frequency_ghz
        self._a, self._v = line_parameters(model)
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
            generator = -self._a * elapsed
            step = np.exp(generator) if self._a.shape[-1] == 1 else expm(generator)
            self._free_steps[elapsed] = np.asarray(step, dtype=np.complex128)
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
        amplitude = pulse.amplitude * np.exp(1j * (pulse.phase_rad - omega * duration))
        step = self._free_step(end_ns - pulse.end_ns)
        return amplitude * (step @ self._endpoints[key][..., None])[..., 0]

    def _carrier_field(
        self, duration: float, omega: float, envelope: PiecewiseLinearEnvelope | None
    ) -> ComplexArray:
        # In the carrier frame, the drive is affine on each envelope segment.
        # Augment alpha by (envelope, slope) for a singular-safe exponential.
        states, cavities, _ = self._a.shape
        generator = np.zeros((states, cavities + 2, cavities + 2), dtype=np.complex128)
        generator[:, :cavities, :cavities] = -self._a + 1j * omega * np.eye(cavities)
        generator[:, :cavities, cavities] = self._v
        generator[:, cavities, cavities + 1] = 1
        times = (
            [0.0, duration]
            if envelope is None
            else [*envelope.knots_ns[envelope.knots_ns < duration], duration]
        )
        state = np.zeros((states, cavities + 2, 1), dtype=np.complex128)
        for start, end in zip(times[:-1], times[1:], strict=True):
            dt = float(end - start)
            left = 1 if envelope is None else envelope(float(start))
            right = 1 if envelope is None else envelope(float(end))
            state[:, cavities:, 0] = (left, (right - left) / dt)
            state = expm(generator * dt) @ state
        return state[:, :cavities, 0]


def warn_residual_photons(batch: "ReadoutBatch") -> None:
    """Check adjacent observed reads without using shot paths or solving ADC traces."""
    boundaries_per_content = len(batch.events[0]) - 1
    if boundaries_per_content == 0 or not batch.content_index.size:
        return
    line = _FixedLine(batch.model)
    photons = np.zeros((len(batch.events), boundaries_per_content))
    unassessed = False
    for content in np.unique(batch.content_index):
        events = batch.events[content]
        for event, (previous, following) in enumerate(
            zip(events[:-1], events[1:], strict=True)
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
    _warn_photon_counts(photons, batch.content_index)


def _warn_photon_counts(photons: RealArray, content_index: NDArray[np.int64]) -> None:
    """Report affected points per source event, without one warning per point."""
    for event, values in enumerate(photons.T):
        maximum = values.max()
        if maximum < _PHOTON_WARNING_THRESHOLD:
            continue
        points = np.flatnonzero(values[content_index] >= _PHOTON_WARNING_THRESHOLD)
        examples = ", ".join(f"point {p}" for p in points[:8])
        if len(points) > 8:
            examples += f" and {len(points) - 8} more points"
        warn(
            f"Residual photons at {examples} after event {event} "
            f"(max {maximum:.12g} at the next read start); "
            "the residual field and its effects on IQ and the qubit are not modeled.",
            stacklevel=2,
            skip_file_prefixes=_WARNING_ORIGIN,
        )
