"""Split fixed-DC MIST for triggered reads at the common ADC window midpoint."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import ceil

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.adc import ReadoutPulse, cavity_photons
from zcu_tools.simulate.boundary import CancellationQuery
from zcu_tools.simulate.evolution import Cancelled
from zcu_tools.simulators.ftf.environment._photon_mist import (
    PhotonMist,
    PhotonTableLookup,
)
from zcu_tools.simulators.ftf.environment.photon_limits import FTFPhotonMonitor
from zcu_tools.simulators.ftf.environment.template import FTFModelFacts, FTFTemplatePlan
from zcu_tools.simulators.ftf.physics import transfer_from_rates


@dataclass(frozen=True)
class ReadMist:
    """Extra [source, target] transfers at read start and at window end (ns).

    None in either slot means an exact identity; use the pre-MIST readout path
    instead of multiplying by identity. A terminal event only uses `before`.
    """

    before: NDArray[np.float64] | None = None
    after: NDArray[np.float64] | None = None
    window_end_ns: float = 0.0


@dataclass(frozen=True)
class ReadBoundary:
    """One ADC event's population origin, first control and extra transfers."""

    start_ns: float
    control_ns: float
    mist: ReadMist

    def propagate_free(
        self,
        marginal: NDArray[np.float64],
        jump: Callable[[float], NDArray[np.float64]],
        onsets: Mapping[float, tuple[ReadoutPulse, ...]],
        monitor: FTFPhotonMonitor | None,
    ) -> tuple[float, NDArray[np.float64], NDArray[np.float64] | None]:
        """Return the ADC free duration, control-onset populations and optional bridge.

        `jump` gives the DC transition for elapsed ns. The bridge, if needed,
        carries the post-window kick and the remaining DC wait before control.
        The monitor observes earlier untriggered tones at their onset before control.
        """
        start, control, kick = self.start_ns, self.control_ns, self.mist.after
        free_end = control if kick is None else self.mist.window_end_ns
        duration = free_end - start
        pending = marginal @ jump(duration)
        if monitor is not None:
            for onset, tones in onsets.items():
                if start <= onset < control:
                    if kick is not None and onset >= free_end:
                        weights = pending @ kick @ jump(onset - free_end)
                    else:
                        weights = marginal @ jump(onset - start)
                    monitor.observe_drive(tones, weights)
        if kick is None:
            return duration, pending, None
        bridge = kick @ jump(control - free_end)
        return duration, pending @ bridge, bridge


def _sample_window(
    plan: FTFTemplatePlan, point: int, event: int
) -> tuple[float, float] | None:
    """Union extent of actual ADC samples after subtracting receiver line delay.

    The midpoint of this extent need not be any individual ADC window's midpoint.
    An event without any observed samples has no window.
    """
    starts, stops = [], []
    for readout in plan.readouts:
        batch = readout.batch
        read = batch.events[batch.content_index[point]][event]
        delay = batch.model.receiver.time_of_flight_ns
        for grid in read.grids:
            starts.append(float(grid.times_ns[0]) - delay)
            stops.append(float(grid.times_ns[-1]) - delay)
    return (min(starts), max(stops)) if starts else None


def _integration_edges(
    pulses: tuple[ReadoutPulse, ...],
    start: float,
    mid: float,
    stop: float,
    linewidths: NDArray[np.float64],
) -> NDArray[np.float64]:
    pulse_end = max(pulse.end_ns for pulse in pulses)
    dense_tail_end = min(stop, pulse_end + 12 / float(linewidths.min()))
    boundaries = sorted(
        {start, mid, stop, dense_tail_end}
        | {
            time
            for pulse in pulses
            for time in (pulse.start_ns, *pulse.breakpoints_ns, pulse.end_ns)
            if start < time < stop
        }
    )
    frequencies = [pulse.frequency_ghz for pulse in pulses]
    beat = max(frequencies) - min(frequencies)
    # At 1000 photons this resolves a decay step smaller than half the
    # photon-number standard deviation. Also resolve coherent beating in drive.
    steps_per_ns = 64 * float(linewidths.max())
    pieces = []
    for a, b in zip(boundaries[:-1], boundaries[1:], strict=True):
        span = b - a
        if a >= dense_tail_end:
            piece = a + np.expm1(np.linspace(0, np.log1p(span), 49))
        else:
            resolution = max(steps_per_ns, beat * 8) if a < pulse_end else steps_per_ns
            piece = np.linspace(a, b, 1 + max(1, ceil(span * resolution)))
        piece[-1] = b
        pieces.append(piece[:-1])
    return np.unique(np.concatenate((*pieces, [stop])))


def _extra_transfer(rates: NDArray[np.float64]) -> NDArray[np.float64] | None:
    return transfer_from_rates(rates) if np.any(rates) else None


class TriggeredMist:
    """Integrate each triggered read from its vacuum origin using all physical tones."""

    def __init__(
        self,
        facts: FTFModelFacts,
        lookup: PhotonTableLookup,
        *,
        cancel: CancellationQuery | None,
    ) -> None:
        self._rates = PhotonMist(facts, lookup)
        self._model = facts.readout
        self._linewidths = (
            facts.readout.kappa_external_per_ns + facts.readout.kappa_internal_per_ns
        )
        self._cancel = cancel

    def boundaries(
        self, plan: FTFTemplatePlan, point: int, controls: tuple[float, ...]
    ) -> tuple[ReadBoundary, ...]:
        """Get chronological boundaries for a point, with terminal last.

        Supply one first-control time (or next read start if earlier) per
        nonterminal event. The terminal time comes from the planned batch.
        """
        reads = plan.projective_reads[point]
        nonterminal = tuple(
            ReadBoundary(
                read.start_ns, control, self.read(plan, point, event, until_ns=control)
            )
            # After first control, its evolution spans take over the residual field.
            for event, (read, control) in enumerate(zip(reads, controls, strict=True))
        )
        end = float(plan.batch.end_ns[point])
        return (
            *nonterminal,
            ReadBoundary(end, end, self.read(plan, point, len(reads))),
        )

    def read(
        self,
        plan: FTFTemplatePlan,
        point: int,
        event: int,
        *,
        until_ns: float | None = None,
    ) -> ReadMist:
        """Get one point/event's pre-window-midpoint and post-midpoint transfers.

        until_ns is the first control or next read start, whichever comes first.
        The post-midpoint integral includes ringdown until that boundary and
        takes effect at the last sample or the boundary, whichever comes first.
        Omit until_ns for a terminal read: only its sampled population matters.
        Unobserved events and zero drive return identity transfers.
        """
        if self._cancel is not None and self._cancel.is_set():
            raise Cancelled()
        reads = plan.projective_reads[point]
        pulses = (
            reads[event].pulses if event < len(reads) else plan.terminal_pulses[point]
        )
        pulses = tuple(
            pulse
            for pulse in pulses
            if pulse.amplitude != 0 and pulse.end_ns > pulse.start_ns
        )
        if not pulses or (window := _sample_window(plan, point, event)) is None:
            return ReadMist()
        start = min(pulse.start_ns for pulse in pulses)
        middle = (window[0] + window[1]) / 2
        stop = max(start, middle if until_ns is None else until_ns)
        mid = min(max(start, middle), stop)
        if start == stop:
            return ReadMist()
        edges = _integration_edges(pulses, start, mid, stop, self._linewidths)
        durations = np.diff(edges)
        # Near-coincident boundaries can round several bin midpoints to one time.
        samples, sample_index = np.unique(
            edges[:-1] + durations / 2, return_inverse=True
        )
        photons = cavity_photons(self._model, pulses, samples, initial_time_ns=start)[
            sample_index
        ]
        split = int(np.searchsorted(edges, mid))
        after = _extra_transfer(
            self._rates.integrated_rates(photons[split:], durations[split:])
        )
        before = _extra_transfer(
            self._rates.integrated_rates(photons[:split], durations[:split])
        )
        return ReadMist(before, after, min(max(start, window[1]), stop))
