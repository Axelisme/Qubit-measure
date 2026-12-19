"""Fixed-DC screening and integration of photon-induced rates for either cavity span."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulators.ftf.environment.template import FTFModelFacts
from zcu_tools.simulators.ftf.physics import JointModel, PhotonTransitions, Resonator

PhotonTableLookup = Callable[
    [JointModel, tuple[Resonator, Resonator], int, float], PhotonTransitions
]

PHOTON_LIMIT = 1000.0

# Empirical margin from 968 traces across 11 flux points and both cavities.
# Not a bound: untested weak drives near one-photon resonances can still miss.
_WEAK_LOSS_MARGIN = 14.0


class PhotonMist:
    """Integrate the sum of both cavities' additional rates at fixed DC.

    Facts provide the retained DC states, spectra and the physical resonator pair.
    Lookup borrows/builds each required photon table from the environment.
    """

    def __init__(self, facts: FTFModelFacts, lookup: PhotonTableLookup) -> None:
        self._facts = facts
        self._lookup = lookup
        self._screens: dict[int, tuple[NDArray[np.float64], float]] = {}

    def _screen(self, cavity: int) -> tuple[NDArray[np.float64], float]:
        joint = self._facts.joint
        resonator = self._facts.resonators[cavity]
        energies = joint.energies_ghz
        gaps = energies[:, None] - energies[None, :]
        (charge,) = joint.readout_couplings_ghz(resonator.charge_coefficients_ghz)
        vectors = joint.eigensystem(joint.dc_flux)[1]
        coupling2 = np.abs(vectors.conj().T @ charge @ vectors) ** 2
        np.fill_diagonal(coupling2, 0)
        linewidth = (
            resonator.kappa_external_per_ns + resonator.kappa_internal_per_ns
        ) / (2 * np.pi)
        red = np.maximum(np.abs(gaps - resonator.frequency_ghz), linewidth)
        blue = np.maximum(np.abs(gaps + resonator.frequency_ghz), linewidth)
        mixing = coupling2 / red**2 + coupling2 / blue**2
        # Use the fastest bare departure as a loss scale for admixture into any state.
        max_loss = self._facts.readout.rates_per_ns.sum(axis=0).max()
        loss_per_photon = 4 * max_loss * mixing.sum(axis=0)
        pull = self._facts.readout.frequencies_ghz[:, cavity]
        slope = pull[:, None] - pull[None, :]
        approaching = (gaps > 0) & (slope < 0)
        crossing = float(
            np.min(-gaps[approaching] / slope[approaching], initial=np.inf)
        )
        return loss_per_photon, crossing

    def needs_table(
        self,
        cavity: int,
        photons: NDArray[np.float64],
        durations_ns: NDArray[np.float64],
    ) -> bool:
        """Screen one cavity's (time, DC state) trace using its interval widths in ns."""
        peak = float(photons.max(initial=0))
        if peak == 0:
            return False
        sigma = np.sqrt(peak)
        # Perturbative mixing is not a reliable screen beyond weak driving.
        if peak + 5 * sigma > 30:
            return True
        if cavity not in self._screens:
            self._screens[cavity] = self._screen(cavity)
        loss_per_photon, crossing = self._screens[cavity]
        estimate = float(np.max((durations_ns @ photons) * loss_per_photon))
        return _WEAK_LOSS_MARGIN * estimate >= 1e-4 or crossing <= peak + 3 * sigma

    def integrated_rates_batch(
        self, photons: NDArray[np.float64], durations_ns: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Integrate (point, time, state, cavity) traces using their own table tiers.

        Widths are (point, time) in ns. Return (point, source, target) extra
        dimensionless rates. This uses the scalar screen and table contract.
        """
        facts = self._facts
        states = len(facts.readout.state_labels)
        rates = np.zeros((len(photons), states, states))
        for cavity in range(2):
            trace = photons[..., cavity]
            groups: dict[PhotonTransitions, list[int]] = {}
            for i, (row, widths) in enumerate(zip(trace, durations_ns, strict=True)):
                if self.needs_table(cavity, row, widths):
                    table = self._lookup(
                        facts.joint,
                        facts.resonators,
                        cavity,
                        min(float(row.max()), PHOTON_LIMIT),
                    )
                    groups.setdefault(table, []).append(i)
            for table, points in groups.items():
                rates[points] += table.integrated_rates_batch(
                    trace[points], durations_ns[points]
                )
        return rates

    def integrated_rates(
        self,
        photons: NDArray[np.float64],
        durations_ns: NDArray[np.float64],
        *,
        covering_peaks: tuple[float, float] = (0.0, 0.0),
    ) -> NDArray[np.float64]:
        """Sum the extra integrated rates for (time, DC state, cavity) photons.

        Each width in durations_ns is in ns. Returns a square dimensionless
        [source, target] matrix with zero diagonal, without bare DC rates.
        Optional covering peaks reuse the same grid across a group of traces.
        """
        facts = self._facts
        states = len(facts.readout.state_labels)
        rates = np.zeros((states, states))
        for cavity in range(2):
            trace = photons[:, :, cavity]
            if self.needs_table(cavity, trace, durations_ns):
                peak = min(
                    max(float(trace.max()), covering_peaks[cavity]), PHOTON_LIMIT
                )
                table = self._lookup(facts.joint, facts.resonators, cavity, peak)
                rates += table.integrated_rates(trace, durations_ns)
        return rates
