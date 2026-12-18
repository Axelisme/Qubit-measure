"""Time integration bins shared by triggered and untriggered FTF MIST."""

from math import ceil

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.adc import ReadoutModel, ReadoutPulse, cavity_photons
from zcu_tools.simulators.ftf.environment._photon_mist import PHOTON_LIMIT


def _integration_edges(
    pulses: tuple[ReadoutPulse, ...],
    span: tuple[float, float],
    linewidth: float,
    split_ns: float | None,
) -> NDArray[np.float64]:
    start, end = span
    boundaries = {start, end}
    if split_ns is not None and start < split_ns < end:
        boundaries.add(split_ns)
    cuts = sorted(
        boundaries
        | {
            time
            for pulse in pulses
            for time in (pulse.start_ns, *pulse.breakpoints_ns, pulse.end_ns)
            if start < time < end
        }
    )
    pieces = []
    for left, right in zip(cuts[:-1], cuts[1:], strict=True):
        width = right - left
        # Resolve switch-on and ringdown first, then spread points out once the
        # field approaches a plateau. Do not miss a beat between active tones.
        scale = 4 * linewidth
        extent = np.log1p(width * scale)
        count = max(1, ceil(extent / np.log(1.5)))
        transient = left + np.expm1(np.linspace(0, extent, count + 1)) / scale
        transient[-1] = right
        frequencies = [
            p.frequency_ghz for p in pulses if p.start_ns < right and p.end_ns > left
        ]
        beat = max(frequencies) - min(frequencies) if frequencies else 0.0
        if beat > 0:
            transient = np.union1d(
                transient, np.linspace(left, right, 1 + max(1, ceil(width * beat * 8)))
            )
        pieces.append(transient)
    return np.unique(np.concatenate(pieces))


def photon_bins(
    model: ReadoutModel,
    pulses: tuple[ReadoutPulse, ...],
    span: tuple[float, float],
    *,
    initial_field: NDArray[np.complex128] | None = None,
    split_ns: float | None = None,
    resolve_bright: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """Return midpoint photons (bin, state, cavity), ns widths and split index.

    Supply the absolute ns span with positive duration and incident pulses.
    A shared initial field at the span start is optional; None means vacuum.
    If split_ns is within the span, no bin straddles it; otherwise the
    index is clamped to the span. With no split all bins are before it.
    Above the photon-table limit the seed grid suffices unless this trace
    will be rescaled to weaker drives (`resolve_bright`). Invalid fields or
    pulse data fail in cavity_photons.
    """
    start, _ = span
    linewidth = float(np.max(model.kappa_external_per_ns + model.kappa_internal_per_ns))
    edges = _integration_edges(pulses, span, linewidth, split_ns)
    amplitudes = np.sqrt(cavity_photons(model, pulses, edges, initial_field, start))
    # Since n = |alpha|², a half unit in sqrt(n) is about one Poisson standard
    # deviation in n. Divide where light changes, rather than along plateaus.
    change = np.abs(np.diff(amplitudes, axis=0))
    if not resolve_bright:
        # Keep the original transient and beat grid. Skip extra subdivision
        # only when both endpoints are above the table with a margin at least
        # as large as the observed field change. Resolve threshold passages.
        nearer = np.minimum(amplitudes[:-1], amplitudes[1:])
        change[nearer >= np.sqrt(PHOTON_LIMIT) + change] = 0
    changes = np.max(change, axis=(1, 2))
    subdivisions = np.maximum(1, np.ceil(changes / 0.5)).astype(np.int64)
    added = [
        np.linspace(left, right, int(count) + 1)[1:-1]
        for left, right, count in zip(edges[:-1], edges[1:], subdivisions, strict=True)
        if count > 1
    ]
    refined = np.unique(np.concatenate((edges, *added))) if added else edges
    durations = np.diff(refined)
    # Distinct bins may round to the same midpoint at a coincident boundary.
    times, index = np.unique(refined[:-1] + durations / 2, return_inverse=True)
    photons = cavity_photons(model, pulses, times, initial_field, start)[index]
    split = (
        len(durations)
        if split_ns is None
        else int(np.searchsorted(refined[:-1], split_ns))
    )
    return photons, durations, split
