"""Photon-induced transitions on unobserved FTF evolution spans."""

from math import ceil

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.adc import ReadoutModel, ReadoutPulse, cavity_photons
from zcu_tools.simulators.ftf.environment._photon_mist import (
    PhotonMist,
    PhotonTableLookup,
)
from zcu_tools.simulators.ftf.environment.template import FTFModelFacts
from zcu_tools.simulators.ftf.physics import transfer_from_rates


def _probe_edges(
    pulses: tuple[ReadoutPulse, ...], span: tuple[float, float], linewidth: float
) -> NDArray[np.float64]:
    start, end = span
    cuts = sorted(
        {start, end}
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


def _photon_bins(
    model: ReadoutModel,
    pulses: tuple[ReadoutPulse, ...],
    edges: NDArray[np.float64],
    initial_field: NDArray[np.complex128],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    start = float(edges[0])
    amplitudes = np.sqrt(cavity_photons(model, pulses, edges, initial_field, start))
    # Since n = |alpha|², a half unit in sqrt(n) is about one Poisson standard
    # deviation in n. Divide where light changes, rather than along plateaus.
    changes = np.max(np.abs(np.diff(amplitudes, axis=0)), axis=(1, 2))
    subdivisions = np.maximum(1, np.ceil(changes / 0.5)).astype(np.int64)
    refined = np.unique(
        np.concatenate(
            [
                np.linspace(left, right, int(count) + 1)
                for left, right, count in zip(
                    edges[:-1], edges[1:], subdivisions, strict=True
                )
            ]
        )
    )
    durations = np.diff(refined)
    # Distinct bins may round to the same midpoint at a coincident boundary.
    times, index = np.unique(refined[:-1] + durations / 2, return_inverse=True)
    return cavity_photons(model, pulses, times, initial_field, start)[index], durations


class SpanMist:
    """Borrow transition tables for a DC span's conditioned optical trajectories."""

    def __init__(self, facts: FTFModelFacts, lookup: PhotonTableLookup) -> None:
        self._model = facts.readout
        self._rates = PhotonMist(facts, lookup)
        self._linewidth = float(
            np.max(
                self._model.kappa_external_per_ns + self._model.kappa_internal_per_ns
            )
        )

    def transfer(
        self,
        pulses: tuple[ReadoutPulse, ...],
        span: tuple[float, float],
        initial_field: NDArray[np.complex128],
    ) -> NDArray[np.float64] | None:
        """Return the [source, target] kick over the emitted-ns span, or identity as None.

        Only incident support within the span is needed. The shared two-cavity
        field at its start, in sqrt(photons), carries any earlier ringdown.
        """
        start, end = span
        active = tuple(
            p
            for p in pulses
            if p.amplitude != 0 and p.start_ns < end and p.end_ns > start
        )
        if not active and not np.any(initial_field):
            return None
        edges = _probe_edges(active, span, self._linewidth)
        photons, durations = _photon_bins(self._model, active, edges, initial_field)
        rates = self._rates.integrated_rates(photons, durations)
        return transfer_from_rates(rates) if np.any(rates) else None


def apply_to_density(
    density: NDArray[np.complex128], transfer: NDArray[np.float64] | None
) -> NDArray[np.complex128]:
    """Apply a population kick to one DC density, preserving trace and positivity.

    An identity (None) returns the original density without arithmetic. For a
    nonidentity kick, the diagonal stay operator preserves surviving coherence;
    the remaining Kraus operators are incoherent single-state jumps.
    """
    if transfer is None:
        return density
    stay = np.sqrt(transfer.diagonal())
    output = stay[:, None] * density * stay[None, :]
    np.fill_diagonal(output, density.diagonal().real @ transfer)
    return output
