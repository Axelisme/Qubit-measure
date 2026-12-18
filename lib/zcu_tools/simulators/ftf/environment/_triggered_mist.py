"""Split fixed-DC MIST for triggered reads at the common ADC window midpoint."""

from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.adc import ReadoutPulse
from zcu_tools.simulate.boundary import CancellationQuery
from zcu_tools.simulate.evolution import Cancelled
from zcu_tools.simulators.ftf.environment._photon_bins import photon_bins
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


def _extra_transfer(rates: NDArray[np.float64]) -> NDArray[np.float64] | None:
    return transfer_from_rates(rates) if np.any(rates) else None


# Two retained float64 matrices per read, bounded within one preparation.
_MAX_CACHED_READS = 256
_FlatReadKey = tuple[float, float, float, float, float]
_Transfers = tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]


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
        self._cancel = cancel
        self._flat_reads: OrderedDict[_FlatReadKey, _Transfers] = OrderedDict()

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
        key = self._flat_key(pulses, start, mid, stop)
        if key is None:
            before, after = self._integrate(pulses, start, mid, stop)
        else:
            before, after = self._flat_transfer(key)
        return ReadMist(before, after, min(max(start, window[1]), stop))

    @staticmethod
    def _flat_key(
        pulses: tuple[ReadoutPulse, ...], start: float, mid: float, stop: float
    ) -> _FlatReadKey | None:
        # A vacuum-start single tone can be translated and phase rotated without
        # changing |alpha|². For multiple tones, relative phase matters.
        if (
            len(pulses) != 1
            or pulses[0].envelope is not None
            or pulses[0].breakpoints_ns
        ):
            return None
        pulse = pulses[0]
        return (
            abs(pulse.amplitude),
            pulse.frequency_ghz,
            pulse.end_ns - start,
            mid - start,
            stop - start,
        )

    def _flat_transfer(self, key: _FlatReadKey) -> _Transfers:
        if key not in self._flat_reads:
            amplitude, frequency, pulse_end, mid, stop = key
            # Integrate in the canonical frame so the first cache user does
            # not determine the time or phase rounding for later users.
            pulse = ReadoutPulse(0.0, pulse_end, complex(amplitude), frequency)
            self._flat_reads[key] = self._integrate((pulse,), 0.0, mid, stop)
            if len(self._flat_reads) > _MAX_CACHED_READS:
                self._flat_reads.popitem(last=False)
        self._flat_reads.move_to_end(key)
        return self._flat_reads[key]

    def _integrate(
        self, pulses: tuple[ReadoutPulse, ...], start: float, mid: float, stop: float
    ) -> _Transfers:
        photons, durations, split = photon_bins(
            self._model, pulses, (start, stop), split_ns=mid
        )
        before = _extra_transfer(
            self._rates.integrated_rates(photons[:split], durations[:split])
        )
        after = _extra_transfer(
            self._rates.integrated_rates(photons[split:], durations[split:])
        )
        return before, after
