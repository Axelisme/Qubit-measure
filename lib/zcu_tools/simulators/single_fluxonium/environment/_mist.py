"""Single-cavity MIST in the retained DC basis, independent of sampling mode."""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from zcu_tools.resources.simulation_schema import Receiver
from zcu_tools.simulate.adc import (
    ReadoutModel,
    ReadoutPulse,
    adc_to_device_time_ns,
    jump_transfer,
)
from zcu_tools.simulate.boundary import CancellationQuery
from zcu_tools.simulate.evolution import Cancelled
from zcu_tools.simulate.photon_transitions import PHOTON_LIMIT, PhotonModel, PhotonTable
from zcu_tools.simulators._photon_bins import photon_bins

from .template import SingleFluxoniumPlan

Real = NDArray[np.float64]

# Sample narrow Purcell peaks on both the rising field and the ringdown.
_FIELD_STEP = 0.05


@dataclass(frozen=True)
class ReadEffects:
    """One event in template order. Matrices index [point, source, target]."""

    before: Real
    """Extra transfer before the shared sampling midpoint."""
    free_ns: Real
    """ADC jump budget ending at the tail kick or control onset."""
    bridge: Real
    """Tail kick followed by any remaining DC wait up to control."""
    span: Real
    """Extra transfer applied after the controlled interval, before the next read."""


class CavityMist:
    """Prepare one physical cavity for all receivers of one acquisition request.

    Supply the fixed DC photon and readout models, then call prefix and read
    with indices into the validated per-receiver plans. Cancellation and
    numerical failures propagate. Tables never outlive this preparation.
    """

    def __init__(
        self,
        model: PhotonModel,
        readout: ReadoutModel,
        receivers: tuple[Receiver, ...],
        plans: tuple[tuple[SingleFluxoniumPlan, ...], ...],
        cancel: CancellationQuery | None,
    ) -> None:
        self.model = model
        # Physical plan pulses use pulse-local phases at zero reference.
        self.readout = replace(readout, reference_frequency_ghz=0.0)
        self.receivers = receivers
        self.plans = plans
        self.cancel = cancel
        self.identity = np.eye(len(model.energies_ghz))
        self.coupled = bool(np.any(model.coupling_ghz))
        self.table: PhotonTable | None = None
        self.ceiling = 0.0

    def _transfer(self, photons: Real, widths: Real) -> Real:
        peak = min(float(photons.max(initial=0)), PHOTON_LIMIT)
        # A disconnected cavity cannot change the DC jump budget, even by roundoff.
        if not self.coupled or not peak:
            return self.identity
        if self.table is None or peak > self.ceiling:
            self.table = PhotonTable(self.model, peak)
            self.ceiling = peak
        return self.table.transfer(photons[:, :, 0], widths)

    def _span(
        self, pulses: tuple[ReadoutPulse, ...], start: float, stop: float
    ) -> Real:
        # Replay the field from vacuum, but integrate only the part after onset.
        if not pulses or start >= stop:
            return self.identity
        origin = min(start, *(p.start_ns for p in pulses))
        photons, widths, split = photon_bins(
            self.readout,
            pulses,
            (origin, stop),
            split_ns=start,
            max_amplitude_step=_FIELD_STEP,
        )
        return self._transfer(photons[split:], widths[split:])

    def apply_terminal(self, probabilities: Real) -> None:
        """Update writable C-order terminal populations before ADC preparation."""
        flat = probabilities.reshape(-1, len(self.identity))
        for template, plan in enumerate(self.plans[0]):
            indices = plan.batch.points
            kicks = self.prefix(template) @ self.read(template, 0, None).before
            flat[indices] = np.einsum("ps,pst->pt", flat[indices], kicks)

    def prefix(self, template: int) -> Real:
        """Return [point, source, target] kicks before the first projection."""
        plan = self.plans[0][template]
        result = np.broadcast_to(
            self.identity, (len(plan.batch.points), *self.identity.shape)
        ).copy()
        for point, stop in enumerate(plan.read_events[0].end_ns):
            drives = tuple(
                p
                for p in plan.cavity_drives[point]
                if p.start_ns < stop and p.amplitude
            )
            if drives:
                result[point] = self._span(
                    drives, min(p.start_ns for p in drives), stop
                )
        return result

    def _window(
        self, template: int, point: int, event: int
    ) -> tuple[float, float] | None:
        starts, ends = [], []
        for receiver, plans in zip(self.receivers, self.plans, strict=True):
            read = plans[template].read_events[event]
            delay = receiver.time_of_flight_ns
            for grid in read.grids[read.inverse[point]]:
                starts.append(
                    adc_to_device_time_ns(
                        float(grid.times_ns[0]), time_of_flight_ns=delay
                    )
                )
                ends.append(
                    adc_to_device_time_ns(
                        float(grid.times_ns[-1]), time_of_flight_ns=delay
                    )
                )
        return (min(starts), max(ends)) if starts else None

    def read(self, template: int, event: int, controls: Real | None) -> ReadEffects:
        """Split a read at the ADC midpoint and first control, in absolute ns.

        Pass None for terminal reads. For earlier reads controls holds the
        first control or next read start per point. A nonzero unobserved
        tone can move this boundary earlier; use control_onsets first.
        """
        plan = self.plans[0][template]
        starts = plan.read_events[event].end_ns
        free = np.zeros_like(starts) if controls is None else controls - starts
        identities = np.broadcast_to(self.identity, (len(starts), *self.identity.shape))
        before, bridge, span = identities.copy(), identities.copy(), identities.copy()
        for point, start in enumerate(starts):
            if self.cancel is not None and self.cancel.is_set():
                raise Cancelled()
            tones = (
                plan.terminal_pulses[point]
                if controls is None
                else plan.projective_reads[point][event].pulses
            )
            pulses = tuple(p for p in tones if p.amplitude and p.end_ns > start)
            if controls is not None:
                stop = plan.read_events[event + 1].end_ns[point]
                drives = tuple(
                    p
                    for p in plan.cavity_drives[point]
                    if start <= p.start_ns < stop and p.amplitude
                )
                span[point] = self._span(pulses + drives, controls[point], stop)
            window = self._window(template, point, event)
            if not pulses or window is None:
                continue
            mid = max(start, sum(window) / 2)
            end = mid if controls is None else controls[point]
            if end <= start:
                continue
            photons, widths, split = photon_bins(
                self.readout,
                pulses,
                (start, end),
                split_ns=min(mid, end),
                max_amplitude_step=_FIELD_STEP,
            )
            before[point] = self._transfer(photons[:split], widths[:split])
            tail = self._transfer(photons[split:], widths[split:])
            if not np.array_equal(tail, self.identity):
                last = min(max(window[1], start), end)
                free[point] = last - start
                bridge[point] = tail @ jump_transfer(
                    self.readout.rates_per_ns, end - last
                )
        return ReadEffects(before, free, bridge, span)


def control_onsets(plan: SingleFluxoniumPlan, event: int, controls: Real) -> Real:
    """Include unobserved cavity tones in first-control times (absolute ns)."""
    result = controls.copy()
    for point, start in enumerate(plan.read_events[event].end_ns):
        for pulse in plan.cavity_drives[point]:
            if pulse.amplitude and start <= pulse.start_ns < result[point]:
                result[point] = pulse.start_ns
    return result
