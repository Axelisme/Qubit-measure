"""Time integration bins shared by triggered and untriggered MIST."""

from itertools import combinations
from math import ceil

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.adc import ReadoutModel, ReadoutPulse, cavity_photons
from zcu_tools.simulate.adc.cavity import cavity_flat_photons
from zcu_tools.simulate.photon_transitions import PHOTON_LIMIT


def _integration_edges(
    pulses: tuple[ReadoutPulse, ...],
    span: tuple[float, float],
    linewidth: float,
    split_ns: float | None,
    *,
    resolve_beats: bool = True,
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
        # In the separated path there is no beat mesh to also sample the
        # edges of narrow transitions while the field approaches its plateau.
        growth = 1.5 if resolve_beats else 1.2
        count = max(1, ceil(extent / np.log(growth)))
        transient = left + np.expm1(np.linspace(0, extent, count + 1)) / scale
        transient[-1] = right
        frequencies = [
            p.frequency_ghz for p in pulses if p.start_ns < right and p.end_ns > left
        ]
        beat = max(frequencies) - min(frequencies) if frequencies else 0.0
        if resolve_beats and beat > 0:
            transient = np.union1d(
                transient, np.linspace(left, right, 1 + max(1, ceil(width * beat * 8)))
            )
        pieces.append(transient)
    return np.unique(np.concatenate(pieces))


def _separate_tones(pulses: tuple[ReadoutPulse, ...], linewidth: float) -> bool:
    # Only simultaneous flat tones qualify. A staggered shutoff or a shaped
    # envelope can leave a transient whose interference is not a carrier beat.
    if len(pulses) < 2 or any(
        p.envelope is not None
        or p.start_ns != pulses[0].start_ns
        or p.end_ns != pulses[0].end_ns
        for p in pulses
    ):
        return False
    linewidth_ghz = linewidth / (2 * np.pi)
    return all(
        abs(left.frequency_ghz - right.frequency_ghz) >= 100 * linewidth_ghz
        for left, right in combinations(pulses, 2)
    )


def photon_bins(
    model: ReadoutModel,
    pulses: tuple[ReadoutPulse, ...],
    span: tuple[float, float],
    *,
    initial_field: NDArray[np.complex128] | None = None,
    split_ns: float | None = None,
    max_amplitude_step: float = 0.5,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """Return midpoint photons (bin, state, cavity), ns widths and split index.

    Supply the absolute ns span with positive duration and incident pulses.
    A shared initial field at the span start is optional; None means vacuum.
    If split_ns is within the span, no bin straddles it; otherwise the
    index is clamped to the span. With no split all bins are before it.
    Above the photon-table limit the seed grid suffices. For a window-split
    read, well-separated simultaneous flat tones from vacuum add as photons
    only if the sum of the weaker field amplitudes is small on the seed grid.
    A supplied initial field always retains coherent propagation. Invalid
    fields or pulse data fail in cavity_photons. max_amplitude_step sets
    the positive finite target change in sqrt(photons) per subdivision.
    """
    if not np.isfinite(max_amplitude_step) or max_amplitude_step <= 0:
        raise ValueError("expected a positive finite amplitude step")
    start, _ = span
    linewidth = float(np.max(model.kappa_external_per_ns + model.kappa_internal_per_ns))

    def tone_photons(
        pulse: ReadoutPulse, times: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return cavity_photons(model, (pulse,), times, initial_time_ns=start)

    seed_photons = None
    edges = None
    if (
        split_ns is not None
        and initial_field is None
        and _separate_tones(pulses, linewidth)
    ):
        edges = _integration_edges(
            pulses, span, linewidth, split_ns, resolve_beats=False
        )
        seed = np.stack([tone_photons(pulse, edges) for pulse in pulses])
        amplitudes = np.sqrt(seed)
        # The shutoff boundary samples the residual fields before they decay.
        # During the drive, fast beats average out between seed samples.
        if np.all(amplitudes.sum(axis=0) - amplitudes.max(axis=0) <= 0.5):
            seed_photons = seed.sum(axis=0)
    separate = seed_photons is not None
    if seed_photons is None or edges is None:
        edges = _integration_edges(pulses, span, linewidth, split_ns)
        seed_photons = cavity_photons(model, pulses, edges, initial_field, start)

    refined = _refined_edges(
        edges,
        np.sqrt(seed_photons),
        amplitude_step=min(0.125, max_amplitude_step)
        if separate
        else max_amplitude_step,
    )
    durations = np.diff(refined)
    # Distinct bins may round to the same midpoint at a coincident boundary.
    times, index = np.unique(refined[:-1] + durations / 2, return_inverse=True)
    if separate:
        combined = tone_photons(pulses[0], times)
        for pulse in pulses[1:]:
            combined += tone_photons(pulse, times)
    else:
        combined = cavity_photons(model, pulses, times, initial_field, start)
    photons = combined[index]
    split = (
        len(durations)
        if split_ns is None
        else int(np.searchsorted(refined[:-1], split_ns))
    )
    return photons, durations, split


def flat_photon_bins(
    model: ReadoutModel, pulses: tuple[ReadoutPulse, ...], stop: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return batched vacuum-start photon bins for flat pulses of one duration.

    Each point has one flat pulse starting at 0 ns. Stop is the common end of
    integration in ns. Return (point, bin, state, cavity) and (point, bin), with
    trailing zero-width padding where a trace has fewer adaptive bins.
    """
    linewidth = float(np.max(model.kappa_external_per_ns + model.kappa_internal_per_ns))
    edges = _integration_edges(pulses[:1], (0.0, stop), linewidth, None)
    amplitudes = np.sqrt(
        cavity_flat_photons(
            model, pulses, np.broadcast_to(edges, (len(pulses), len(edges)))
        )
    )
    refined = [_refined_edges(edges, row) for row in amplitudes]
    padded = np.full((len(pulses), max(map(len, refined))), stop)
    for i, row in enumerate(refined):
        padded[i, : len(row)] = row
    durations = np.diff(padded, axis=1)
    photons = cavity_flat_photons(model, pulses, padded[:, :-1] + durations / 2)
    photons[durations == 0] = 0
    return photons, durations


def _refined_edges(
    edges: NDArray[np.float64],
    amplitudes: NDArray[np.float64],
    *,
    amplitude_step: float = 0.5,
) -> NDArray[np.float64]:
    # Since n = |alpha|², a half unit in sqrt(n) is about one Poisson standard
    # deviation in n. Use a quarter of that on a transient-only mux grid.
    change = np.abs(np.diff(amplitudes, axis=0))
    # Keep the original transient and beat grid. Skip extra subdivision
    # only when both endpoints are above the table with a margin at least
    # as large as the observed field change. Resolve threshold passages.
    nearer = np.minimum(amplitudes[:-1], amplitudes[1:])
    change[nearer >= np.sqrt(PHOTON_LIMIT) + change] = 0
    changes = np.max(change, axis=(1, 2))
    subdivisions = np.maximum(1, np.ceil(changes / amplitude_step)).astype(np.int64)
    added = [
        np.linspace(left, right, int(count) + 1)[1:-1]
        for left, right, count in zip(edges[:-1], edges[1:], subdivisions, strict=True)
        if count > 1
    ]
    return np.unique(np.concatenate((edges, *added))) if added else edges
