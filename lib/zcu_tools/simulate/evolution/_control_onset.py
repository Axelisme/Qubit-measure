"""Query control onset from the absolute evolution timeline."""

import numpy as np
from numpy.typing import NDArray

from .engine import TimelineBatch


def first_control_ns(
    batch: TimelineBatch,
    start_ns: float | NDArray[np.float64],
    end_ns: float | NDArray[np.float64],
    *,
    dc_flux: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the first microwave support or departure from DC, per batch row.

    start_ns and end_ns are finite absolute bounds in ns: scalars shared by
    the batch or vectors of shape (points,) in row order, within
    [0, batch.end_ns]. The interval
    is left-closed and right-open. dc_flux is the finite (loops,) reference
    bias in Phi0 for the interpolated waveform; schedule level zero is DC.
    An active microwave track counts even at zero gain, but empty support
    does not. Controls already active at the left bound return that bound;
    rows with no control return end_ns. Invalid bounds or bias raise ValueError.
    """
    starts = _bound_rows(start_ns, "start_ns", batch.end_ns.shape)
    ends = _bound_rows(end_ns, "end_ns", batch.end_ns.shape)
    dc = np.asarray(dc_flux, dtype=float)
    if (
        not np.isfinite(starts).all()
        or not np.isfinite(ends).all()
        or np.any(starts < 0)
        or np.any(ends < starts)
        or np.any(ends > batch.end_ns)
    ):
        raise ValueError("control interval must be within the batch timeline")
    if dc.shape != batch.flux.level.shape[1:] or not np.isfinite(dc).all():
        raise ValueError("dc_flux must contain one finite bias per flux loop")

    onset = ends.copy()
    for track in batch.tracks:
        overlaps = (
            track.active
            & (track.duration_ns > 0)
            & (track.start_ns + track.duration_ns > starts)
        )
        onset[overlaps] = np.minimum(
            onset[overlaps], np.maximum(starts[overlaps], track.start_ns[overlaps])
        )

    schedule = batch.flux
    waveform = batch.flux_waveform
    for point, start in enumerate(starts):
        if onset[point] == start:
            continue
        lo, hi = schedule.offsets[point : point + 2]
        times = schedule.start_ns[lo:hi]
        moved = np.any(schedule.level[lo:hi] != 0, axis=1)
        onset[point] = min(onset[point], _first_move(times, moved, start, held=True))
        if waveform is not None and onset[point] > start:
            lo, hi = waveform.offsets[point : point + 2]
            times = waveform.time_ns[lo:hi]
            moved = np.any(waveform.flux[lo:hi] != dc, axis=1)
            onset[point] = min(
                onset[point], _first_move(times, moved, start, held=False)
            )
    return onset


def _bound_rows(
    bound: float | NDArray[np.float64], name: str, shape: tuple[int, ...]
) -> NDArray[np.float64]:
    values = np.asarray(bound, dtype=float)
    if values.ndim != 0 and values.shape != shape:
        raise ValueError(f"{name} must be a scalar or shape {shape}")
    return np.broadcast_to(values, shape)


def _first_move(
    times: NDArray[np.float64], moved: NDArray[np.bool_], start: float, *, held: bool
) -> float:
    # Samples outside the interpolation grid hold the nearest endpoint.
    current = max(0, int(np.searchsorted(times, start, side="right")) - 1)
    if moved[current]:
        return float(start)
    later = np.flatnonzero(moved[current + 1 :])
    if not len(later):
        return np.inf
    target = current + int(later[0]) + 1
    # A linear ramp leaves DC immediately after the prior sample.
    return max(start, float(times[target if held else target - 1]))
