"""Single-cavity MIST in the retained DC basis, independent of sampling mode."""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from zcu_tools.resources.simulation_schema import Receiver
from zcu_tools.simulate.adc import (
    ReadoutModel,
    ReadoutPulse,
    jump_transfer,
)
from zcu_tools.simulate.boundary import CancellationQuery
from zcu_tools.simulate.evolution import Cancelled, TimelineBatch, segment_spans
from zcu_tools.simulate.photon_bins import photon_bins
from zcu_tools.simulate.photon_transitions import PHOTON_LIMIT, PhotonModel, PhotonTable
from zcu_tools.simulators.readout_timing import probe_boundary, sample_window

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


class CavityMist:
    """Prepare one physical cavity for all receivers of one acquisition request.

    Supply the fixed DC photon and readout models, then call span_kicks and read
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

    def _transfer(self, photons: Real, widths: Real) -> Real:
        peak = min(float(photons.max(initial=0)), PHOTON_LIMIT)
        # A disconnected cavity cannot change the DC jump budget, even by roundoff.
        if not self.coupled or not peak:
            return self.identity
        if self.table is None:
            self.table = PhotonTable(self.model, peak)
        else:
            self.table = self.table.covering(peak)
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

    def apply_terminal(self, probabilities: Real) -> tuple[Real, ...]:
        """Update terminal marginals in place; return read-only physical onset rows."""
        flat = probabilities.reshape(-1, len(self.identity))
        starts = flat.copy()
        for template, plan in enumerate(self.plans[0]):
            indices = plan.batch.points
            flat[indices] = np.einsum(
                "ps,pst->pt", starts[indices], self.read(template, 0, None).before
            )
        starts.setflags(write=False)
        return (starts,)

    def span_kicks(
        self,
        batch: TimelineBatch,
        template: int,
        event: int | None,
        controls: Real | None = None,
    ) -> dict[int, list[tuple[float, Real]]]:
        """Map flat point IDs to nonidentity transfers at Evolution span ends (ns).

        Pass a full template ending at the next projection and the control
        onset times. Omit controls for the prefix (event None) from vacuum.
        Replay from the previous read to include ringdown but integrate only
        after control onset. All source rows share the same kicks.
        """
        plan = self.plans[0][template]
        histories = []
        for point, stop in enumerate(batch.end_ns):
            start = 0.0 if event is None else plan.read_events[event].end_ns[point]
            tones = () if event is None else plan.projective_reads[point][event].pulses
            histories.append(
                tuple(
                    p
                    for p in (*tones, *plan.cavity_drives[point])
                    if p.amplitude and start <= p.start_ns < stop
                )
            )
        kicks: dict[int, list[tuple[float, Real]]] = {}
        if not self.coupled or not any(histories):
            return kicks
        for i, spans in enumerate(segment_spans(batch)):
            for left, right in spans:
                if controls is not None and right <= controls[i]:
                    continue
                if self.cancel is not None and self.cancel.is_set():
                    raise Cancelled()
                pulses = tuple(p for p in histories[i] if p.start_ns < right)
                onset = left if controls is None else max(left, controls[i])
                transfer = self._span(pulses, onset, right)
                if not np.array_equal(transfer, self.identity):
                    kicks.setdefault(int(batch.points[i]), []).append((right, transfer))
        return kicks

    def _window(
        self, template: int, point: int, event: int
    ) -> tuple[float, float] | None:
        windows = []
        for receiver, plans in zip(self.receivers, self.plans, strict=True):
            read = plans[template].read_events[event]
            windows.append(
                (read.grids[read.inverse[point]], receiver.time_of_flight_ns)
            )
        return sample_window(windows)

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
        before, bridge = identities.copy(), identities.copy()
        for point, start in enumerate(starts):
            if self.cancel is not None and self.cancel.is_set():
                raise Cancelled()
            tones = (
                plan.terminal_pulses[point]
                if controls is None
                else plan.projective_reads[point][event].pulses
            )
            pulses = tuple(p for p in tones if p.amplitude and p.end_ns > start)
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
        return ReadEffects(before, free, bridge)


def control_onsets(plan: SingleFluxoniumPlan, event: int, controls: Real) -> Real:
    """Include unobserved cavity tones in first-control times (absolute ns)."""
    result = controls.copy()
    for point, start in enumerate(plan.read_events[event].end_ns):
        result[point] = probe_boundary(
            plan.cavity_drives[point], start, controls[point]
        )
    return result
