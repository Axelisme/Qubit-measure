"""Analytic fixed-state cavity memory between adjacent ADC events."""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from warnings import warn

import numpy as np
from scipy.linalg import expm

from ._time import adc_to_device_time_ns
from ._trajectories import ComplexArray, line_parameters
from .model import ReadoutModel, RealArray
from .request import PiecewiseLinearEnvelope, ReadoutPulse, SampleGrid

if TYPE_CHECKING:
    from .readout_batch import ReadoutBatch, ReadoutEvent


_WARNING_ORIGIN = (str(Path(__file__).parent),)
_PHOTON_WARNING_THRESHOLD = 0.01


@dataclass(frozen=True)
class _Boundary:
    previous: tuple[ReadoutPulse, ...]
    end_ns: float
    start_ns: float


def _boundary(previous: "ReadoutEvent", following: "ReadoutEvent") -> _Boundary | None:
    pulses = tuple(p for p in previous.pulses if p.end_ns > p.start_ns)
    if not pulses or not following.pulses or not following.grids:
        return None
    end_ns = max(p.end_ns for p in pulses)
    start_ns = min(p.start_ns for p in following.pulses)
    # There is no free interval if windows from successive events reuse a pulse
    # or if their driven intervals overlap. Keep the existing per-event response.
    if start_ns < end_ns:
        return None
    return _Boundary(pulses, end_ns, start_ns)


class _FixedLine:
    """Terminal fields in the model frame, caching normalized carrier responses."""

    def __init__(self, model: ReadoutModel) -> None:
        self.model = model
        self.a, self._v = line_parameters(model)
        self._endpoints: dict[tuple[object, ...], ComplexArray] = {}
        self._gap_steps: dict[float, ComplexArray] = {}

    def at_next_start(self, boundary: _Boundary) -> tuple[ComplexArray, float]:
        """Return receiver-weighted start fields and max physical photon number."""
        physical = np.zeros(self.a.shape[:2], dtype=np.complex128)
        weighted = np.zeros_like(physical)
        for pulse in boundary.previous:
            field = self._at_end(pulse, boundary.end_ns)
            physical += field
            # The background is a receiver filter per incident carrier, not a
            # drive modifier. Keep it out of the physical photon diagnostic.
            weighted += field * np.conj(
                self.model.receiver.background(pulse.frequency_ghz)
            )
        step = self._free_step(boundary.start_ns - boundary.end_ns)
        physical = (step @ physical[..., None])[..., 0]
        photons = float(np.max(np.sum(np.abs(physical) ** 2, axis=-1)))
        return (step @ weighted[..., None])[..., 0], photons

    def _free_step(self, elapsed: float) -> ComplexArray:
        if elapsed not in self._gap_steps:
            self._gap_steps[elapsed] = _propagate(-self.a, elapsed)
        return self._gap_steps[elapsed]

    def _at_end(self, pulse: ReadoutPulse, end_ns: float) -> ComplexArray:
        duration = pulse.end_ns - pulse.start_ns
        omega = 2 * np.pi * (pulse.frequency_ghz - self.model.reference_frequency_ghz)
        envelope = pulse.envelope
        if envelope is not None and not isinstance(envelope, PiecewiseLinearEnvelope):
            raise RuntimeError("opaque envelope cannot supply a residual field")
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
        # Augment alpha by (envelope, slope) to use a singular-safe exponential.
        states, cavities, _ = self.a.shape
        generator = np.zeros((states, cavities + 2, cavities + 2), dtype=np.complex128)
        generator[:, :cavities, :cavities] = -self.a + 1j * omega * np.eye(cavities)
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


def _propagate(generator: ComplexArray, elapsed: RealArray | float) -> ComplexArray:
    """Vectorized scalar/two-cavity exponential, including defective generators."""
    t = np.asarray(elapsed)[..., None]
    if generator.shape[-1] == 1:
        return np.exp(t[..., None, None] * generator)
    identity = np.eye(2, dtype=np.complex128)
    mean = (generator[:, 0, 0] + generator[:, 1, 1]) / 2
    reduced = generator - mean[:, None, None] * identity
    root = np.sqrt(reduced[:, 0, 0] ** 2 + reduced[:, 0, 1] * reduced[:, 1, 0])
    z = root * t
    small = np.abs(z) < 1e-5
    plus = np.exp((mean + root) * t)
    minus = np.exp((mean - root) * t)
    z2 = np.where(small, z, 0) ** 2
    scale = np.exp(mean * t)
    cosine = np.where(small, scale * (1 + z2 / 2 + z2**2 / 24), (plus + minus) / 2)
    sine = np.where(
        small,
        scale * t * (1 + z2 / 6 + z2**2 / 120),
        (plus - minus) / (2 * np.where(root == 0, 1, root)),
    )
    return cosine[..., None, None] * identity + sine[..., None, None] * reduced


def _geometric_sum(step: ComplexArray, count: int) -> ComplexArray:
    """Sum I through step**(count-1) by doubling, without matrix division."""
    power = np.broadcast_to(np.eye(step.shape[-1]), step.shape).astype(np.complex128)
    term = power.copy()
    total = np.zeros_like(step)
    while count:
        if count & 1:
            total += power @ term
            power = power @ step
        count >>= 1
        if count:
            term = term + step @ term
            step = step @ step
    return total


@dataclass(frozen=True)
class _IncomingField:
    start_ns: float
    alpha: ComplexArray


class ResidualFields:
    """Prepared incoming fixed-state fields keyed by (content, next event)."""

    def __init__(
        self,
        model: ReadoutModel,
        a: ComplexArray,
        fields: dict[tuple[int, int], _IncomingField],
    ) -> None:
        self._model = model
        self._generator = -a
        self._fields = fields
        self._scattering = -np.sqrt(model.kappa_external_per_ns / 2) * np.exp(
            -1j * model.mismatch_phase_rad
        )

    def values(
        self, content: int, event: int, grids: tuple[SampleGrid, ...], *, traces: bool
    ) -> RealArray | None:
        """Return (previous,next,reads[,samples],IQ) deltas, excluding offset/noise."""
        if (field := self._fields.get((content, event))) is None:
            return None
        return np.stack(
            [self._grid_values(field, grid, traces=traces) for grid in grids], axis=2
        )

    def sums(self, batch: "ReadoutBatch") -> RealArray:
        """Return (contents, event-major reads, previous, next, IQ) deltas."""
        reads = sum(len(event.grids) for event in batch.events[0])
        states = len(batch.model.state_labels)
        sums = np.zeros((len(batch.events), reads, states, states, 2))
        for content, events in enumerate(batch.events):
            first = 0
            for index, event in enumerate(events):
                last = first + len(event.grids)
                values = self.values(content, index, event.grids, traces=False)
                if values is not None:
                    sums[content, first:last] = np.moveaxis(values, 2, 0)
                first = last
        return sums

    def _grid_values(
        self, field: _IncomingField, grid: SampleGrid, *, traces: bool
    ) -> RealArray:
        model, receiver = self._model, self._model.receiver
        elapsed = (
            adc_to_device_time_ns(
                grid.times_ns, time_of_flight_ns=receiver.time_of_flight_ns
            )
            - field.start_ns
        )
        first = int(np.searchsorted(elapsed, 0.0))
        active = elapsed[first:]
        states = len(field.alpha)
        if not len(active):
            shape = (states, states, len(elapsed), 2) if traces else (states, states, 2)
            return np.zeros(shape)

        omega = 2 * np.pi * grid.detuning_ghz(model.reference_frequency_ghz)
        phase = (
            omega * grid.times_ns[first:]
            - grid.phase_rad
            + 2 * np.pi * model.reference_frequency_ghz * receiver.time_of_flight_ns
        )
        rows = self._projection(active, phase, omega, traces=traces)
        signal = np.conj(np.einsum("...sc,pc->ps...", rows, field.alpha))
        signal *= receiver.gain * np.exp(1j * receiver.phase_rad)
        iq = np.stack((signal.real, signal.imag), axis=-1)
        if traces and first:
            return np.pad(iq, ((0, 0), (0, 0), (first, 0), (0, 0)))
        return iq

    def _projection(
        self, elapsed: RealArray, phase: RealArray, omega: float, *, traces: bool
    ) -> ComplexArray:
        if (
            not traces
            and len(elapsed) > 1
            and np.all(np.diff(elapsed) == elapsed[1] - elapsed[0])
        ):
            dt = float(elapsed[1] - elapsed[0])
            step = _propagate(self._generator, dt) * np.exp(1j * omega * dt)
            propagator = _propagate(self._generator, float(elapsed[0])) * np.exp(
                1j * phase[0]
            )
            summed = propagator @ _geometric_sum(step, len(elapsed))
            return self._scattering @ summed
        propagation = self._scattering @ _propagate(self._generator, elapsed)
        rows = propagation * np.exp(1j * phase)[:, None, None]
        return rows if traces else rows.sum(axis=0)


def prepare_residual_fields(batch: "ReadoutBatch") -> ResidualFields | None:
    """Prepare a whole batch's carry, warning before returning without sampling."""
    boundaries = {
        (content, event): boundary
        for content, events in enumerate(batch.events)
        for event, (prev, following) in enumerate(
            zip(events[:-1], events[1:], strict=True), 1
        )
        if (boundary := _boundary(prev, following)) is not None
    }
    if not boundaries:
        return None
    if any(
        pulse.envelope is not None
        and not isinstance(pulse.envelope, PiecewiseLinearEnvelope)
        for boundary in boundaries.values()
        for pulse in boundary.previous
    ):
        warn(
            "Residual field disabled for this batch: a later read needs the terminal "
            "field of an arbitrary callback envelope.",
            stacklevel=2,
            skip_file_prefixes=_WARNING_ORIGIN,
        )
        return None

    line = _FixedLine(batch.model)
    fields = {}
    photons = np.zeros((len(batch.events), len(batch.events[0]) - 1))
    for (content, event), boundary in boundaries.items():
        alpha, photons[content, event - 1] = line.at_next_start(boundary)
        if np.any(alpha):
            alpha.setflags(write=False)
            fields[content, event] = _IncomingField(boundary.start_ns, alpha)
    _warn_residual_photons(photons[batch.content_index])
    return ResidualFields(batch.model, line.a, fields) if fields else None


def _warn_residual_photons(photons: RealArray) -> None:
    """Report affected points per source event, without one warning per point."""
    for event, values in enumerate(photons.T):
        points = np.flatnonzero(values >= _PHOTON_WARNING_THRESHOLD)
        if not len(points):
            continue
        examples = ", ".join(f"point {p}" for p in points[:8])
        if len(points) > 8:
            examples += f" and {len(points) - 8} more points"
        warn(
            f"Residual photons at {examples} after event {event} "
            f"(max {values.max():.3g} at the next read start); "
            "their effect on the qubit is not modeled.",
            stacklevel=2,
            skip_file_prefixes=_WARNING_ORIGIN,
        )
