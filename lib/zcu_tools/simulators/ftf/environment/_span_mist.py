"""Photon-induced transitions on unobserved FTF evolution spans."""

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.adc import ReadoutPulse
from zcu_tools.simulate.photon_bins import photon_bins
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
