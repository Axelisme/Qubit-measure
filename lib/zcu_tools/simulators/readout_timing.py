"""Common device-time boundaries for triggered and unobserved cavity tones."""

from collections.abc import Iterable

from zcu_tools.simulate.adc import ReadoutPulse, SampleGrid, adc_to_device_time_ns


def sample_window(
    receivers: Iterable[tuple[tuple[SampleGrid, ...], float]],
) -> tuple[float, float] | None:
    """Return the device-time extent of one read's observed grids, or None.

    Pair each receiver's grids with its calibrated flight delay in ns.
    The first and last actual samples determine the shared MIST midpoint.
    """
    starts, stops = [], []
    for grids, delay in receivers:
        for grid in grids:
            starts.append(
                adc_to_device_time_ns(float(grid.times_ns[0]), time_of_flight_ns=delay)
            )
            stops.append(
                adc_to_device_time_ns(float(grid.times_ns[-1]), time_of_flight_ns=delay)
            )
    return (min(starts), max(stops)) if starts else None


def probe_boundary(
    probes: tuple[ReadoutPulse, ...], start: float, control: float
) -> float:
    """Shorten [start, control) in ns at the first nonzero unobserved tone."""
    return min(
        (
            p.start_ns
            for p in probes
            if p.amplitude and p.end_ns > p.start_ns and start <= p.start_ns < control
        ),
        default=control,
    )
