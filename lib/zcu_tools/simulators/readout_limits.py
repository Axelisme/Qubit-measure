"""Dispersive readout limits shared by the runtime adapters and calibration toy."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.adc import ReadoutPulse


@dataclass(frozen=True)
class CriticalPhotonNumbers:
    """Per-source-level minima and their limiting target-level indices.

    photons: shape (states,), dimensionless; infinity means no coupled target.
    neighbors: shape (states,), target indices, with -1 for no coupled target.
    """

    photons: NDArray[np.float64]
    neighbors: NDArray[np.int64]


def critical_photon_numbers(
    energies_ghz: NDArray[np.float64],
    charge_matrix: NDArray[np.float64] | NDArray[np.complex128],
    bare_frequency_ghz: float,
    charge_coupling_ghz: float,
) -> CriticalPhotonNumbers:
    """Compute the rotating and counter-rotating limits in the supplied basis.

    energies_ghz is a nonempty state vector and charge_matrix[j, k] is the
    dimensionless full-charge matrix element from k to j. The bare cavity
    frequency and full-charge coupling are in GHz. Remove diagonal and exactly
    zero couplings. An exactly resonant coupled transition gives zero. Ties go
    to the lowest target index. No convergence past the supplied states is
    implied; the producer owns basis convergence. Invalid shapes, frequency
    below zero, or nonfinite inputs raise ValueError.
    """
    states = len(energies_ghz) if energies_ghz.ndim == 1 else 0
    if (
        states == 0
        or charge_matrix.shape != (states, states)
        or not np.isfinite(energies_ghz).all()
        or not np.isfinite(charge_matrix).all()
        or not np.isfinite([bare_frequency_ghz, charge_coupling_ghz]).all()
        or bare_frequency_ghz < 0
    ):
        raise ValueError("critical photon limits require finite GHz and aligned states")
    transitions = energies_ghz[:, None] - energies_ghz[None, :]
    # min(|f_jk - f_r|, |f_jk + f_r|) for a nonnegative bare frequency.
    detuning = np.abs(np.abs(transitions) - bare_frequency_ghz)
    coupling = np.abs(charge_matrix) * abs(charge_coupling_ghz)
    np.fill_diagonal(coupling, 0)
    ratios = np.full(coupling.shape, np.inf)
    np.divide(detuning, 2 * coupling, out=ratios, where=coupling != 0)
    neighbors = np.argmin(ratios, axis=0).astype(np.int64)
    minima = ratios[neighbors, np.arange(states)]
    photons = minima**2
    neighbors[~np.any(coupling != 0, axis=0)] = -1
    photons.setflags(write=False)
    neighbors.setflags(write=False)
    return CriticalPhotonNumbers(photons, neighbors)


def steady_state_photons(
    drive_frequency_ghz: float | NDArray[np.float64],
    incident_amplitude: complex | NDArray[np.float64] | NDArray[np.complex128],
    dressed_frequency_ghz: float | NDArray[np.float64],
    kappa_external_per_ns: float | NDArray[np.float64],
    kappa_internal_per_ns: float | NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the broadcast steady-state photons from one continuous tone.

    Drive and dressed frequencies are in GHz. Incident amplitude is the signed
    complex field in sqrt(photons/ns). The linewidths are photon decay rates in
    1/ns. An uncoupled external port gives zero, even for a lossless cavity.
    Arrays follow NumPy broadcasting (e.g. drives[:, None] and dressed[None, :]).
    Negative linewidths, nonfinite inputs or incompatible shapes raise ValueError.
    No shared-line interference, finite pulse response or evolution is modeled.
    """
    external = np.asarray(kappa_external_per_ns)
    internal = np.asarray(kappa_internal_per_ns)
    if (
        np.any(external < 0)
        or np.any(internal < 0)
        or not all(
            np.isfinite(values).all()
            for values in (
                drive_frequency_ghz,
                dressed_frequency_ghz,
                incident_amplitude,
                external,
                internal,
            )
        )
    ):
        raise ValueError("photon estimates require finite inputs and nonnegative rates")
    detuning = 2 * np.pi * (np.asarray(drive_frequency_ghz) - dressed_frequency_ghz)
    numerator = (external / 2) * np.abs(incident_amplitude) ** 2
    denominator = ((external + internal) / 2) ** 2 + detuning**2
    photons = np.zeros(np.broadcast_shapes(numerator.shape, denominator.shape))
    np.divide(numerator, denominator, out=photons, where=external > 0)
    return photons


@dataclass(frozen=True)
class ReadoutPhotonLimits:
    """One named cavity's state-aligned limits and steady-state inputs.

    cavity_name: environment's name for this physical cavity.
    state_labels: state labels in critical/dressed/population order.
    critical: dimensionless n_crit and limiting neighbor in the retained basis.
    fraction: finite positive environment-calibrated c, not an acquire setting.
    dressed_frequencies_ghz: state vector of absolute dressed cavity frequencies.
    kappa_external_per_ns and kappa_internal_per_ns: photon decay rates in 1/ns.
    """

    cavity_name: str
    state_labels: tuple[str, ...]
    critical: CriticalPhotonNumbers
    fraction: float
    dressed_frequencies_ghz: NDArray[np.float64]
    kappa_external_per_ns: float
    kappa_internal_per_ns: float


class ReadoutPhotonWarnings:
    """Collect per-cavity dispersive limits for one acquire, without emitting early."""

    def observe(
        self,
        limits: ReadoutPhotonLimits,
        pulses: tuple[tuple[ReadoutPulse, ...], ...],
        inverse: NDArray[np.int64],
        populations: NDArray[np.float64],
    ) -> None:
        """Observe actual pulses at one readout block start and its populations."""
        raise NotImplementedError("readout photon observations are not collected")

    def warn(self) -> None:
        """Emit a UserWarning for each cavity with an exceeded limit and reset."""
