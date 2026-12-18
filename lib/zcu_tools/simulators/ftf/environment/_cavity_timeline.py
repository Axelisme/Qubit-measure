"""FTF span inputs from the current DC density and cavity memory."""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.adc import ReadoutPulse
from zcu_tools.simulate.evolution import SegmentShift, TimelineBatch, first_control_ns
from zcu_tools.simulators.ftf.environment.photon_limits import FTFPhotonMonitor
from zcu_tools.simulators.ftf.physics import CavityDrive


def drive_onsets(
    pulses: tuple[ReadoutPulse, ...],
) -> dict[float, tuple[ReadoutPulse, ...]]:
    """Group positive-length early tones by exact emitted time."""
    groups: dict[float, list[ReadoutPulse]] = {}
    for pulse in pulses:
        if pulse.start_ns < pulse.end_ns:
            groups.setdefault(pulse.start_ns, []).append(pulse)
    return {start: tuple(group) for start, group in groups.items()}


def control_boundaries(
    batch: TimelineBatch, reads: tuple[float, ...], dc_flux: NDArray[np.float64]
) -> tuple[TimelineBatch, tuple[float, ...]]:
    """Insert first-control cuts for the read intervals of a single-point batch."""
    stops = (*reads[1:], float(batch.end_ns[0]))
    controls = tuple(
        float(first_control_ns(batch, start, stop, dc_flux=dc_flux)[0])
        for start, stop in zip(reads, stops, strict=True)
    )
    existing = batch.segment_boundaries[0] if batch.segment_boundaries else ()
    # A filtered ramp can leave DC inside an Evolution span.
    boundaries = tuple(sorted(set(existing).union(controls)))
    return replace(batch, segment_boundaries=(boundaries,)), controls


@dataclass
class CavityTimeline:
    """One template's ragged span cursor, DC density and shared cavity memory."""

    batch: TimelineBatch
    spans: tuple[tuple[tuple[float, float], ...], ...]
    cavities: tuple[CavityDrive, ...]
    density: NDArray[np.complex128]
    fields: NDArray[np.complex128]
    onsets: tuple[dict[float, tuple[ReadoutPulse, ...]], ...] = ()

    def advance(
        self,
        step: int,
        *,
        points: NDArray[np.int64] | None = None,
        photon_monitor: FTFPhotonMonitor | None = None,
    ) -> TimelineBatch:
        """Build this span's inputs and advance fields; points can label the solve."""
        starts = self.batch.end_ns.copy()
        ends = self.batch.end_ns.copy()
        shifts = []
        for point, (spans, cavity) in enumerate(
            zip(self.spans, self.cavities, strict=True)
        ):
            if step >= len(spans):
                shifts.append(())
                continue
            start, end = spans[step]
            starts[point], ends[point] = start, end
            populations = self.density[point].diagonal().real
            if photon_monitor is not None and (pulses := self.onsets[point].get(start)):
                photon_monitor.observe_drive(pulses, populations)
            average, self.fields[point] = cavity.advance(
                start, end, populations, self.fields[point]
            )
            shifts.append(
                (
                    SegmentShift(
                        start, end, average.stark_shift_ghz, average.dephasing_per_ns
                    ),
                )
            )
        boundaries = tuple(
            tuple(t for t in times if t <= end)
            for times, end in zip(
                self.batch.segment_boundaries or ((),) * len(ends), ends, strict=True
            )
        )
        return replace(
            self.batch,
            points=self.batch.points if points is None else points,
            start_ns=starts,
            end_ns=ends,
            initial_densities=self.density,
            segment_boundaries=boundaries,
            segment_shifts=tuple(shifts),
        )
