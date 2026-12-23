"""Single-fluxonium resource adapters; numeric owners retain all physics."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from zcu_tools.simulate.adc import ReadoutModel
from zcu_tools.simulate.boundary import EnvironmentSnapshot
from zcu_tools.simulate.evolution import ModelSource
from zcu_tools.simulate.fluxonium import (
    DispersiveResonator,
    FluxoniumNoise,
    SingleFluxoniumModel,
)
from zcu_tools.simulate.photon_transitions import PhotonModel
from zcu_tools.simulators.single_fluxonium.config.schema import SingleFluxoniumSettings


def dc_flux(settings: SingleFluxoniumSettings, snapshot: EnvironmentSnapshot) -> float:
    """Return absolute reduced flux (Phi0) from one live native-unit DC value.

    settings defines offset, source name, A/V units and inclusive limits.
    snapshot must contain exactly that source once, with a finite value inside
    its limits. Missing, additional, duplicate or invalid values raise ValueError.
    No startup reset, unit conversion, model construction or I/O occurs.
    """
    source = settings.dc_bias.source
    if len(snapshot.values) != 1 or snapshot.values[0][0] != source.name:
        raise ValueError("dc_bias.source: requires exactly one matching round value")
    value = snapshot.values[0][1]
    if not np.isfinite(value) or not source.limits[0] <= value <= source.limits[1]:
        raise ValueError("dc_bias.source.value: nonfinite or outside source limits")
    return settings.dc_bias.offset_phi0 + source.flux_per_unit * value


@dataclass(frozen=True)
class SingleFluxoniumFacts:
    """Physical inputs shared by templates at one exact round snapshot.

    model: fixed-DC oscillator projection, retained eigenstates and charge n.
    source: Gibbs initial density, full-charge microwave quadratures in GHz/gain,
        quantized baths and continuous FluxExpansion for the evolution engine.
    readout: one physical cavity with Phi0 dressed frequencies and DC rates.
    All use settings' retained dimension. No density propagation, calibrated
    receiver, pulse or random output is retained. Treat arrays as read-only.
    """

    model: SingleFluxoniumModel
    source: ModelSource
    readout: ReadoutModel
    noise: FluxoniumNoise
    """Effective intrinsic loss channels used by both secular and driven rates."""
    resonator: DispersiveResonator
    """The same cavity as Purcell loss and photon-induced transitions see it."""

    @cached_property
    def photon_model(self) -> PhotonModel:
        """Light-induced transition inputs at this DC point, built on first use."""
        return self.model.photon_model(
            self.noise, self.resonator, self.source.model((0,)).rates_per_ns
        )


def build_structure(
    settings: SingleFluxoniumSettings, snapshot: EnvironmentSnapshot
) -> SingleFluxoniumModel:
    """Construct the retained DC basis for one validated physical configuration.

    Snapshot errors follow dc_flux. Invalid truncation raises ValueError;
    diagonalization failures propagate. No loss model or cache is attached.
    """
    qubit = settings.chip.qubit
    truncation = settings.numerics.truncation
    return SingleFluxoniumModel(
        (qubit.ej_ghz, qubit.ec_ghz, qubit.el_ghz),
        dc_flux(settings, snapshot),
        cutoff=truncation.native_cutoff,
        retained_levels=truncation.levels,
        temperature_k=settings.chip.temperature_k,
    )
