"""Photon-induced transitions on unobserved FTF evolution spans."""

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.adc import ReadoutPulse
from zcu_tools.simulators.ftf.environment._photon_bins import photon_bins
from zcu_tools.simulators.ftf.environment._photon_mist import (
    PhotonMist,
    PhotonTableLookup,
)
from zcu_tools.simulators.ftf.environment.template import FTFModelFacts
from zcu_tools.simulators.ftf.physics import transfer_from_rates


class SpanMist:
    """Borrow transition tables for a DC span's conditioned optical trajectories."""

    def __init__(self, facts: FTFModelFacts, lookup: PhotonTableLookup) -> None:
        self._model = facts.readout
        self._rates = PhotonMist(facts, lookup)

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
        photons, durations, _ = photon_bins(
            self._model, active, span, initial_field=initial_field
        )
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
