"""Split fixed-DC MIST for triggered reads at the common ADC window midpoint."""

from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.adc import ReadoutPulse, adc_to_device_time_ns
from zcu_tools.simulate.boundary import CancellationQuery
from zcu_tools.simulate.evolution import Cancelled
from zcu_tools.simulators.ftf.environment._photon_bins import (
    flat_photon_bins,
    photon_bins,
)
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
            starts.append(
                adc_to_device_time_ns(float(grid.times_ns[0]), time_of_flight_ns=delay)
            )
            stops.append(
                adc_to_device_time_ns(float(grid.times_ns[-1]), time_of_flight_ns=delay)
            )
    return (min(starts), max(stops)) if starts else None


def _extra_transfer(rates: NDArray[np.float64]) -> NDArray[np.float64] | None:
    return transfer_from_rates(rates) if np.any(rates) else None


# Two retained float64 matrices per read, bounded within one preparation.
_MAX_CACHED_READS = 256
_FLAT_BATCH_SIZE = 32


class _FlatReadKey(NamedTuple):
    amplitude: float
    frequency_ghz: float
    pulse_end_ns: float
    midpoint_ns: float
    stop_ns: float

    def pulse(self) -> ReadoutPulse:
        return ReadoutPulse(
            0.0, self.pulse_end_ns, complex(self.amplitude), self.frequency_ghz
        )


def _active_pulses(pulses: tuple[ReadoutPulse, ...]) -> tuple[ReadoutPulse, ...]:
    return tuple(p for p in pulses if p.amplitude != 0 and p.end_ns > p.start_ns)


def _flat_pulse(pulses: tuple[ReadoutPulse, ...]) -> ReadoutPulse | None:
    if len(pulses) == 1 and pulses[0].envelope is None and not pulses[0].breakpoints_ns:
        return pulses[0]
    return None


def _flat_key(pulse: ReadoutPulse, mid: float, stop: float) -> _FlatReadKey:
    # Use one vacuum origin and phase for all occurrences of a single tone.
    start = pulse.start_ns
    return _FlatReadKey(
        abs(pulse.amplitude),
        pulse.frequency_ghz,
        pulse.end_ns - start,
        mid - start,
        stop - start,
    )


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
        self._terminal_reads: dict[_FlatReadKey, _Transfers] = {}
        self._terminal_plan: FTFTemplatePlan | None = None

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
        pulses = _active_pulses(pulses)
        if not pulses or (window := _sample_window(plan, point, event)) is None:
            return ReadMist()
        start = min(pulse.start_ns for pulse in pulses)
        middle = (window[0] + window[1]) / 2
        stop = max(start, middle if until_ns is None else until_ns)
        mid = min(max(start, middle), stop)
        if start == stop:
            return ReadMist()
        flat = _flat_pulse(pulses)
        if flat is None:
            before, after = self._integrate(pulses, start, mid, stop)
        else:
            key = _flat_key(flat, mid, stop)
            if until_ns is None:
                if self._terminal_plan is not plan:
                    self._terminal_reads = self._prepare_flat_terminal(plan)
                    self._terminal_plan = plan
                if key in self._terminal_reads:
                    before, after = self._terminal_reads[key]
                else:
                    before, after = self._batch_flat_terminal([key])[key]
            else:
                before, after = self._flat_transfer(key)
        return ReadMist(before, after, min(max(start, window[1]), stop))

    def _prepare_flat_terminal(
        self, plan: FTFTemplatePlan
    ) -> dict[_FlatReadKey, _Transfers]:
        keys: set[_FlatReadKey] = set()
        by_timing: dict[tuple[float, float], list[_FlatReadKey]] = {}
        for point, tones in enumerate(plan.terminal_pulses):
            pulse = _flat_pulse(_active_pulses(tones))
            if pulse is None:
                continue
            window = _sample_window(plan, point, len(plan.projective_reads[point]))
            if (
                window is None
                or (middle := (window[0] + window[1]) / 2) <= pulse.start_ns
            ):
                continue
            key = _flat_key(pulse, middle, middle)
            if key not in keys:
                keys.add(key)
                by_timing.setdefault((key.pulse_end_ns, key.stop_ns), []).append(key)
                if len(keys) == _MAX_CACHED_READS:
                    break
        result = {}
        for group in by_timing.values():
            for start in range(0, len(group), _FLAT_BATCH_SIZE):
                result.update(
                    self._batch_flat_terminal(group[start : start + _FLAT_BATCH_SIZE])
                )
        return result

    def _batch_flat_terminal(
        self, keys: list[_FlatReadKey]
    ) -> dict[_FlatReadKey, _Transfers]:
        if self._cancel is not None and self._cancel.is_set():
            raise Cancelled()
        pulses = tuple(key.pulse() for key in keys)
        photons, durations = flat_photon_bins(self._model, pulses, keys[0].stop_ns)
        rates = self._rates.integrated_rates_batch(photons, durations)
        return {
            key: (_extra_transfer(row), None)
            for key, row in zip(keys, rates, strict=True)
        }

    def _flat_transfer(self, key: _FlatReadKey) -> _Transfers:
        memo = self._flat_reads
        if key not in memo:
            memo[key] = self._integrate(
                (key.pulse(),), 0.0, key.midpoint_ns, key.stop_ns
            )
            if len(memo) > _MAX_CACHED_READS:
                memo.popitem(last=False)
        memo.move_to_end(key)
        return memo[key]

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
