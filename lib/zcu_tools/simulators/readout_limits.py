"""Dispersive readout limits shared by the runtime adapters and calibration toy."""

import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from inspect import currentframe
from math import sqrt

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.adc import (
    PiecewiseLinearEnvelope,
    ProjectionChain,
    ProjectionReadout,
    ReadoutPulse,
)

OCCUPIED_POPULATION = 0.01
"""Least population for which applicability warnings consider a level occupied."""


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
    Negative linewidths, nonfinite inputs or estimates, and incompatible
    shapes raise ValueError.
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
    # Translate floating-point failures into a single invalid-estimate error.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        detuning = 2 * np.pi * (np.asarray(drive_frequency_ghz) - dressed_frequency_ghz)
        numerator = (external / 2) * np.abs(incident_amplitude) ** 2
        denominator = ((external + internal) / 2) ** 2 + detuning**2
        photons = np.zeros(np.broadcast_shapes(numerator.shape, denominator.shape))
        np.divide(numerator, denominator, out=photons, where=external > 0)
    if not np.isfinite(photons).all():
        raise ValueError("steady-state photon estimates must be finite")
    return photons


@dataclass(frozen=True)
class ReadoutPhotonLimits:
    """One named cavity's state-aligned limits and steady-state inputs.

    cavity_name: environment's name for this physical cavity.
    state_labels: names of the retained states in critical/dressed/population order.
    critical: one nonnegative n_crit (possibly infinite) and limiting neighbor
    index (-1 if uncoupled) per retained state.
    fractions: up to one finite environment-calibrated c_k in (0, 1] per retained
    state, in state order starting at 0. Unlisted levels use c = 1, so an empty
    tuple uses the critical numbers directly. Invalid fractions raise ValueError.
    dressed_frequencies_ghz: one finite absolute dressed cavity frequency per state.
    kappa_external_per_ns and kappa_internal_per_ns: finite nonnegative photon
    decay rates in 1/ns.
    """

    cavity_name: str
    state_labels: tuple[str, ...]
    critical: CriticalPhotonNumbers
    fractions: tuple[float, ...]
    dressed_frequencies_ghz: NDArray[np.float64]
    kappa_external_per_ns: float
    kappa_internal_per_ns: float

    def __post_init__(self) -> None:
        if len(self.fractions) > len(self.state_labels) or any(
            not 0 < fraction <= 1 for fraction in self.fractions
        ):
            raise ValueError(
                "readout fractions require at most one finite value in (0, 1] per state"
            )


def readout_start_populations(
    readout: ProjectionChain | ProjectionReadout,
) -> Iterator[NDArray[np.float64]]:
    """Yield C-order (points, states) marginals at chronological readout starts.

    Use the projection-chain transitions or outcome weights, not ADC jumps or
    measured shot counts. The arrays may share storage with readout; callers
    must treat them as read-only. No sampling, copies of the chain, or evolution.
    """
    if isinstance(readout, ProjectionChain):
        states = readout.initial.shape[-1]
        population = readout.initial.reshape((-1, states))
        yield population
        for transition in readout.transitions:
            population = np.einsum(
                "ps,pst->pt", population, transition.reshape((-1, states, states))
            )
            yield population
    else:
        for conditional in readout.populations:
            population = np.einsum("...o,...os->...s", readout.weights, conditional)
            yield population.reshape((-1, population.shape[-1]))


def _peak_amplitude(pulse: ReadoutPulse) -> float:
    envelope = pulse.envelope
    if envelope is None:
        return abs(pulse.amplitude)
    if not isinstance(envelope, PiecewiseLinearEnvelope):
        raise TypeError("readout limit requires a flat or piecewise-linear envelope")
    duration = pulse.end_ns - pulse.start_ns
    stop = np.searchsorted(envelope.knots_ns, duration)
    # |envelope| is convex on each linear segment, so only endpoints matter.
    peak = max(float(np.max(np.abs(envelope.values[:stop]))), abs(envelope(duration)))
    return abs(pulse.amplitude) * peak


def _content_photons(
    limits: ReadoutPhotonLimits, pulses: tuple[tuple[ReadoutPulse, ...], ...]
) -> NDArray[np.float64] | None:
    rows, frequencies, amplitudes = [], [], []
    for row, tones in enumerate(pulses):
        for tone in tones:
            if tone.start_ns < tone.end_ns:
                rows.append(row)
                frequencies.append(tone.frequency_ghz)
                amplitudes.append(_peak_amplitude(tone))
    if not rows:
        return None
    photons = steady_state_photons(
        np.array(frequencies)[:, None],
        np.array(amplitudes)[:, None],
        limits.dressed_frequencies_ghz,
        limits.kappa_external_per_ns,
        limits.kappa_internal_per_ns,
    )
    by_content = np.zeros((len(pulses), len(limits.state_labels)))
    # This diagnostic applies the isolated single-tone estimate, not a field solve.
    np.maximum.at(by_content, rows, photons)
    return by_content


@dataclass(frozen=True)
class _ExceededLimit:
    level: str
    photons: float
    limit: float
    neighbor: str
    gain_scale: float


@dataclass(eq=False)
class ReadoutPhotonWarnings:
    """Collect per-cavity dispersive limits for one serialized acquire.

    Call observe as needed, then warn to emit once per exceeding cavity and
    clear all observations. reset discards observations without emission.
    """

    _populations: dict[str, dict[str, float]] = field(default_factory=dict, init=False)
    _exceeded: dict[str, _ExceededLimit] = field(default_factory=dict, init=False)

    def reset(self) -> None:
        """Discard all observed populations and limits without emitting."""
        self._populations = {}
        self._exceeded = {}

    def observe(
        self,
        limits: ReadoutPhotonLimits,
        pulses: tuple[tuple[ReadoutPulse, ...], ...],
        inverse: NDArray[np.int64],
        populations: NDArray[np.float64],
    ) -> None:
        """Accumulate one block's conditional photons and readout-start populations.

        pulses contains the physical tones starting at this block, grouped into
        distinct contents. They use calibrated ADC ReadoutPulse units, with flat
        or PiecewiseLinearEnvelope envelopes. Receiver carry-in is not a new
        readout start. inverse maps a point to its pulse content. populations is
        (points, states), aligned with inverse and limits.state_labels. Limits
        may change across observations of the same cavity/label. Keep the peak
        supported envelope per tone and use the strongest steady-state estimate,
        without adding tones or cavities. At each point, only levels with at
        least 1% population count. Each level exceeds its limit only when its
        own estimate is greater than its calibrated fraction times its own
        critical photon number, with c = 1 for unlisted levels. Keep the largest
        photon-to-limit ratio per cavity. Invalid shapes or indices and
        nonfinite populations or photon estimates raise ValueError. Envelope
        callbacks not produced by the planner raise TypeError.
        """
        states = len(limits.state_labels)
        if (
            inverse.ndim != 1
            or populations.shape != (len(inverse), states)
            or limits.dressed_frequencies_ghz.shape != (states,)
            or limits.critical.photons.shape != (states,)
            or limits.critical.neighbors.shape != (states,)
        ):
            raise ValueError("readout limits require aligned points and states")
        if not np.isfinite(populations).all():
            raise ValueError("readout-start populations must be finite")
        if not len(inverse):
            return
        if np.any(inverse < 0) or np.any(inverse >= len(pulses)):
            raise ValueError("readout content index is out of range")
        by_content = _content_photons(limits, pulses)
        if by_content is None:
            return
        occupied = populations >= OCCUPIED_POPULATION
        peak_population = np.max(populations, axis=0)
        maxima = self._populations.setdefault(limits.cavity_name, {})
        for state in np.flatnonzero(peak_population >= OCCUPIED_POPULATION):
            label = limits.state_labels[state]
            maxima[label] = max(maxima.get(label, 0.0), float(peak_population[state]))

        photons = by_content[inverse]
        level_limits = limits.critical.photons.copy()
        level_limits[: len(limits.fractions)] *= limits.fractions
        points, levels = np.nonzero(occupied & (photons > level_limits))
        if not points.size:
            return
        # Exceeding photon counts are positive, even for a zero critical limit.
        # Minimize the reciprocal to rank those zero limits without dividing by zero.
        limit_to_photons = level_limits[levels] / photons[points, levels]
        worst = np.argmin(limit_to_photons)
        point, level = points[worst], levels[worst]
        self._retain(
            limits.cavity_name,
            _ExceededLimit(
                limits.state_labels[level],
                float(photons[point, level]),
                float(level_limits[level]),
                limits.state_labels[limits.critical.neighbors[level]],
                sqrt(limit_to_photons[worst]),
            ),
        )

    def _retain(self, name: str, item: _ExceededLimit) -> None:
        previous = self._exceeded.get(name)
        if previous is None or item.gain_scale < previous.gain_scale:
            self._exceeded[name] = item

    def merge(self, other: "ReadoutPhotonWarnings") -> None:
        """Combine a preparation's bounded observations without consuming them."""
        for name, levels in other._populations.items():
            maxima = self._populations.setdefault(name, {})
            for label, peak in levels.items():
                maxima[label] = max(maxima.get(label, 0.0), peak)
        for name, item in other._exceeded.items():
            self._retain(name, item)

    def warn(self) -> None:
        """Emit one UserWarning per exceeding cavity this acquire and reset.

        Warnings point to the caller. Identical acquires still warn under the
        default filter; an explicit ignore or error filter still applies.
        """
        exceeded, populations = self._exceeded, self._populations
        self.reset()
        if not exceeded:
            return
        frame = currentframe()
        caller = None if frame is None else frame.f_back
        del frame
        filename = __file__ if caller is None else caller.f_code.co_filename
        lineno = 1 if caller is None else caller.f_lineno
        module = __name__ if caller is None else caller.f_globals["__name__"]
        for name, item in exceeded.items():
            occupied = ", ".join(
                f"{label} ({100 * peak:.4g}%)"
                for label, peak in populations[name].items()
            )
            # Omit the registry so the default filter cannot deduplicate acquires.
            warnings.warn_explicit(
                f"{name}: readout photons exceed the dispersive model limit: "
                f"n_bar={item.photons:.4g} (level {item.level}) > "
                f"n_max={item.limit:.4g} "
                f"(nearest level {item.neighbor}); occupied levels {occupied}; "
                f"gain scale<={item.gain_scale:.4g}.",
                UserWarning,
                filename=filename,
                lineno=lineno,
                module=module,
            )
