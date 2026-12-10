"""Read calibration inputs without assembling or running a simulator environment."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from zcu_tools.simulate.boundary import EnvironmentSnapshot
from zcu_tools.simulate.fluxonium.dispersive import calculate_dispersive_vs_flux_fast
from zcu_tools.simulate.fluxonium.model import SingleFluxoniumModel
from zcu_tools.simulators.ftf.config import FTFSettings, load_ftf
from zcu_tools.simulators.ftf.environment.numeric import dc_flux as ftf_dc_flux
from zcu_tools.simulators.ftf.environment.numeric import joint_parameters, resonators
from zcu_tools.simulators.ftf.physics import JointModel
from zcu_tools.simulators.single_fluxonium.config import load_single_fluxonium
from zcu_tools.simulators.single_fluxonium.config.schema import (
    Chip,
    Readout,
    Truncation,
)
from zcu_tools.simulators.single_fluxonium.environment.numeric import (
    dc_flux as single_dc_flux,
)
from zcu_tools.simulators.six_fluxonium.config import load_six_fluxonium

ENVIRONMENTS = {
    "ftf": "FTF",
    "single": "single_fluxonium",
    "integer": "integer_fluxonium",
    "six": "six_fluxonium",
}


@dataclass(frozen=True)
class Cavity:
    """Calibration for one isolated cavity, independent of the ADC receiver.

    bare_ghz is the bare cavity frequency.
    external_per_ns and internal_per_ns are angular energy-decay rates.
    """

    bare_ghz: float
    external_per_ns: float
    internal_per_ns: float

    @property
    def kappa_per_ns(self) -> float:
        """Return the total angular energy-decay rate in 1/ns."""
        return self.external_per_ns + self.internal_per_ns


@dataclass(frozen=True)
class NumericCase:
    """Bare parent spectra and cavity coupling used by one calibration.

    energies_ghz and dimensionless charge use the parent energy basis.
    coupling_ghz multiplies charge in the joint Fock Hamiltonian.
    retained is the runtime prefix size for the shared critical-photon formula.
    dispersive_ghz contains the runtime's first three conditional frequencies.
    cavity describes the one resonator.
    """

    cavity: Cavity
    energies_ghz: NDArray[np.float64]
    charge: NDArray[np.complex128]
    coupling_ghz: float
    retained: int
    dispersive_ghz: NDArray[np.float64]


@dataclass(frozen=True)
class SingleInput:
    """Validated one-circuit blocks and initial reduced flux."""

    chip: Chip
    readout: Readout
    truncation: Truncation
    flux_phi0: float

    def numeric(self) -> NumericCase:
        """Build the native Fock parent and runtime static response without evolution."""
        qubit = self.chip.qubit
        res = self.readout.resonator
        native = self.truncation.native_cutoff
        model = SingleFluxoniumModel(
            (qubit.ej_ghz, qubit.ec_ghz, qubit.el_ghz),
            self.flux_phi0,
            cutoff=native,
            retained_levels=native,
            temperature_k=self.chip.temperature_k,
        )
        external = float(2 * np.pi / 1000 * res.kappa_external_mhz)
        internal = float(2 * np.pi / 1000 * res.kappa_internal_mhz)
        cavity = Cavity(res.frequency_ghz, external, internal)
        # Same static model as the runtime, with only the three reported states
        # labelled. Including high-energy labels is not needed for this comparison.
        static = calculate_dispersive_vs_flux_fast(
            model.params,
            np.array([self.flux_phi0]),
            cavity.bare_ghz,
            res.charge_coefficient_ghz,
            qub_dim=native,
            qub_cutoff=native,
            return_dim=3,
        )
        return NumericCase(
            cavity,
            model.energies_ghz,
            model.charge_operator(),
            res.charge_coefficient_ghz,
            self.truncation.levels,
            np.array([values[0] for values in static]),
        )


@dataclass(frozen=True)
class FTFInput:
    """Validated FTF settings and zero-based cavity index."""

    settings: FTFSettings
    index: int

    def numeric(self) -> NumericCase:
        """Build the retained DC FTF parent and runtime static response."""
        settings = self.settings
        snapshot = EnvironmentSnapshot(
            "fock-toy",
            "default",
            tuple(
                (name, source.initial)
                for name, source in settings.dc_bias.sources.items()
            ),
        )
        flux = ftf_dc_flux(settings, snapshot)
        joint = JointModel(
            joint_parameters(settings), flux, temperature_k=settings.chip.temperature_k
        )
        energies, vectors = joint.eigensystem(flux)
        pair = resonators(settings)
        res = pair[self.index]
        operator = sum(
            (
                coefficient * joint.charge_operator(i)
                for i, coefficient in enumerate(res.charge_coefficients_ghz)
            ),
            np.zeros_like(vectors),
        )
        cavity = Cavity(
            res.frequency_ghz,
            res.kappa_external_per_ns,
            res.kappa_internal_per_ns,
        )
        # Absorb the three signed GHz coefficients into the effective operator;
        # represent it as a dimensionless matrix times a 1 GHz scale.
        return NumericCase(
            cavity,
            energies,
            vectors.conj().T @ operator @ vectors,
            1.0,
            len(energies),
            joint.readout_frequencies_ghz(flux, pair)[:3, self.index],
        )


def load_case(root: Path, environment: str, cavity: str) -> SingleInput | FTFInput:
    """Validate default YAML without numerics for a selected readout cavity.

    Select ftf R1/R2, single R1, integer R1, or six Q1..Q6. Missing/invalid files
    propagate; an unsupported case raises ValueError.
    """
    if environment not in ENVIRONMENTS:
        raise ValueError(f"unknown environment: {environment}")
    default = root / ENVIRONMENTS[environment] / "default.yaml"
    if environment == "ftf" and cavity in ("R1", "R2"):
        return FTFInput(load_ftf(default), int(cavity[1]) - 1)
    if environment in ("single", "integer") and cavity == "R1":
        single = load_single_fluxonium(default)
        source = single.dc_bias.source
        snapshot = EnvironmentSnapshot(
            "fock-toy", "default", ((source.name, source.initial),)
        )
        flux = single_dc_flux(single, snapshot)
        return SingleInput(
            single.chip,
            single.readout,
            single.numerics.truncation,
            flux,
        )
    if environment == "six" and cavity in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6"):
        index = int(cavity[1])
        six = load_six_fluxonium(default)
        qubit = six.qubits.ordered()[index - 1]
        bias = qubit.dc_bias
        flux = (bias.source.initial - bias.offset) / bias.period + (
            six.dc_source.initial - bias.coil_offset
        ) / bias.coil_period
        return SingleInput(
            qubit.chip,
            qubit.readout,
            qubit.numerics.truncation,
            flux,
        )
    raise ValueError(f"unknown cavity for {environment}: {cavity}")
