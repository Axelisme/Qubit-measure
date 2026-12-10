"""Adapt FTF's fixed-DC readout facts and physical pulses to photon warnings."""

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.adc import ProjectionChain, ProjectionReadout, ReadoutPulse
from zcu_tools.simulators.ftf.config import FTFSettings
from zcu_tools.simulators.ftf.environment.template import FTFModelFacts, FTFTemplatePlan
from zcu_tools.simulators.readout_limits import (
    ReadoutPhotonLimits,
    ReadoutPhotonWarnings,
    critical_photon_numbers,
    readout_start_populations,
)


class FTFPhotonMonitor:
    """Collect one preparation's physical R1 and R2 readout-onset observations.

    Construct with facts and settings from the same fixed DC model. Supply
    fractions for exactly R1 and R2 in retained joint-level order, starting
    at level 0. Each tuple may be empty or shorter than the retained basis;
    unlisted levels use 1. Invalid keys or fractions outside finite (0, 1]
    or longer than the basis raise ValueError. warnings is the accumulator to
    merge or emit at acquire completion.
    """

    def __init__(
        self,
        facts: FTFModelFacts,
        settings: FTFSettings,
        fractions: dict[str, tuple[float, ...]],
    ) -> None:
        if fractions.keys() != {"R1", "R2"}:
            raise ValueError("FTF readout fractions require keys R1 and R2")
        physical = facts.readout
        pair = settings.readout.resonators
        charges = tuple(facts.joint.charge_operator(i) for i in range(3))
        limits = []
        for column, (name, resonator) in enumerate((("R1", pair.r1), ("R2", pair.r2))):
            # Add signed couplings before taking magnitudes. The weighted charge
            # matrix is in GHz, so use unit reference coupling in the helper.
            coupling = sum(
                (
                    coefficient * charge
                    for coefficient, charge in zip(
                        resonator.charge_coefficients_ghz.as_tuple(),
                        charges,
                        strict=True,
                    )
                ),
                np.zeros_like(charges[0]),
            )
            limits.append(
                ReadoutPhotonLimits(
                    name,
                    physical.state_labels,
                    critical_photon_numbers(
                        facts.joint.energies_ghz, coupling, resonator.frequency_ghz, 1.0
                    ),
                    fractions[name],
                    physical.frequencies_ghz[:, column],
                    float(physical.kappa_external_per_ns[column]),
                    float(physical.kappa_internal_per_ns[column]),
                )
            )
        self._limits = tuple(limits)
        self.warnings = ReadoutPhotonWarnings()

    def _observe(
        self,
        pulses: tuple[tuple[ReadoutPulse, ...], ...],
        populations: NDArray[np.float64],
    ) -> None:
        inverse = np.arange(len(pulses), dtype=np.int64)
        # Both cavities see the shared incident line, independent of ADC routing.
        for limits in self._limits:
            self.warnings.observe(limits, pulses, inverse, populations)

    def observe_drive(
        self, pulses: tuple[ReadoutPulse, ...], populations: NDArray[np.float64]
    ) -> None:
        """Observe simultaneous earlier tones using one point's onset populations."""
        self._observe((pulses,), populations[None])

    def observe_readouts(
        self,
        plans: tuple[FTFTemplatePlan, ...],
        distribution: ProjectionReadout | ProjectionChain,
    ) -> None:
        """Observe heralds and the terminal read using pre-projection marginals."""
        for event, populations in enumerate(readout_start_populations(distribution)):
            for plan in plans:
                pulses = (
                    plan.terminal_pulses
                    if event == len(plan.projective_reads[0])
                    else tuple(reads[event].pulses for reads in plan.projective_reads)
                )
                self._observe(pulses, populations[plan.batch.points])
