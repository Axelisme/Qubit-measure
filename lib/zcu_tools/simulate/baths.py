"""Joint-energy directional weak-coupling secular baths, in GHz/ns/K.

Rates are indexed [target, source]. Operators are full physical operators in the
joint energy basis, not normalized 01 matrix elements. Exact degenerate active
transitions are rejected: this secular model does not select a preferred vector
inside a degenerate subspace. Optional grouping retains coherence transfer between
near-frequency transitions of the same source.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.constants import h, k

from .spectra import (
    RealValue,
    capacitive_spectrum,
    charge_impedance_spectrum,
    flux_line_spectrum,
    inductive_spectrum,
    purcell_spectrum,
    quasiparticle_spectrum,
)

RealArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
H_OVER_K = h * 1e9 / k
# First 0.01-grid multiplier with <2% full-scale complex Ramsey difference
# at the grouping boundary in the two-qubit thermal-flip calibration.
DEFAULT_GROUPING_K = 49.59

type CoherenceLine = tuple[int, int, complex]
"""One (target, source, amplitude) line in the energy basis; amplitude in ns^-1/2."""

type CoherenceGroup = tuple[CoherenceLine, ...]
"""Lines in one common-bath jump, with unique sources and unique targets."""


def _positive(*values: float) -> None:
    if not np.isfinite(values).all() or min(values) <= 0:
        raise ValueError("bath scales must be positive finite")


@dataclass(frozen=True)
class CapacitiveLoss:
    """ec_ghz: positive charging energy GHz; quality_factor: positive cap Q.

    Couples to dimensionless n. Constant Q uses the physical LC energy lifetime
    Q/(2*pi*nu), not an equilibrium 01 T1 as a directional transition rate.
    """

    ec_ghz: float
    quality_factor: float

    def __post_init__(self) -> None:
        _positive(self.ec_ghz, self.quality_factor)


@dataclass(frozen=True)
class InductiveLoss:
    """el_ghz: positive inductive energy GHz; quality_factor: positive ind Q.

    Couples to dimensionless fluxonium phase phi. Not a SQUID coupler channel.
    """

    el_ghz: float
    quality_factor: float

    def __post_init__(self) -> None:
        _positive(self.el_ghz, self.quality_factor)


@dataclass(frozen=True)
class QuasiparticleLoss:
    """Fluxonium sin(phi/2+pi*f) bath with stable low-temperature Bessel factor.

    ej_ghz: positive Josephson energy GHz. density: nonnegative quasiparticle
    fraction xqp. gap_ev: positive superconducting gap eV, default 3.4e-4.
    No Fluxonium qp formula is applied to the SQUID coupler.
    """

    ej_ghz: float
    density: float
    gap_ev: float = 3.4e-4

    def __post_init__(self) -> None:
        _positive(self.ej_ghz, self.gap_ev)
        if not np.isfinite(self.density) or self.density < 0:
            raise ValueError("quasiparticle density must be nonnegative finite")


@dataclass(frozen=True)
class ChargeImpedance:
    """resistance_ohm: positive effective real charge impedance; bath operator n.

    Constant ohmic frequency dependence. No arbitrary YAML expression is used.
    """

    resistance_ohm: float

    def __post_init__(self) -> None:
        _positive(self.resistance_ohm)


@dataclass(frozen=True)
class FluxLineLoss:
    """resistance_ohm: positive line impedance; mutual_phi0_per_a: finite mutual.

    Couples to d(H/h)/df in GHz/reduced-flux, including the actual SQUID slope.
    mutual_phi0_per_a is in Phi0/A, may be zero or signed. Ohmic line spectrum.
    """

    resistance_ohm: float
    mutual_phi0_per_a: float

    def __post_init__(self) -> None:
        _positive(self.resistance_ohm)
        if not np.isfinite(self.mutual_phi0_per_a):
            raise ValueError("mutual inductance must be finite")


@dataclass(frozen=True)
class PurcellLoss:
    """Weak-coupling reservoir for one readout mode and a coupling operator in GHz.

    frequency_ghz: positive bare resonator frequency in GHz.
    kappa_per_ns: positive total photon decay rate in 1/ns.
    Either scale being nonfinite or nonpositive raises ValueError.
    """

    frequency_ghz: float
    kappa_per_ns: float

    def __post_init__(self) -> None:
        _positive(self.frequency_ghz, self.kappa_per_ns)


LossChannel = (
    CapacitiveLoss
    | InductiveLoss
    | QuasiparticleLoss
    | ChargeImpedance
    | FluxLineLoss
    | PurcellLoss
)


@dataclass(frozen=True, eq=False)
class BathSource:
    """One independent noise source in the energy basis.

    matrix_elements: finite Hermitian (N,N) physical operator in the channel's
        units, not normalized on any transition. Supply separate sources even
        if their operators or channels are identical.
    channel: loss spectrum with units matching the physical operator.
    warning_context: optional caller label for rejected near-frequency candidates.
        It does not affect grouping or rates.
    """

    matrix_elements: ComplexArray
    channel: LossChannel
    warning_context: str = ""


@dataclass(frozen=True, eq=False)
class GroupedRates:
    """One representation of matching common-bath jumps and remaining losses.

    groups: one common-bath jump per group, with energy-basis lines in ns^-1/2.
    total_rates_per_ns: read-only (N,N) directional rates [target, source],
        including group contributions; use with groups for secular evolution.
    residual_rates_per_ns: read-only rates in the same order and units, without
        group contributions; use with group jump matrices for full Lindblad evolution.
    rejected_groups: number of otherwise near-frequency candidates with a repeated
        source or target. Those rates remain independent in the residual.
    """

    groups: tuple[CoherenceGroup, ...]
    total_rates_per_ns: RealArray
    residual_rates_per_ns: RealArray
    rejected_groups: int

    def collapse_operators(
        self, eigenvectors: ComplexArray
    ) -> tuple[ComplexArray, ...]:
        """Return relaxation jumps in the fixed coordinates of energy columns.

        eigenvectors is a unitary (N,N) matrix as in jump_operators; invalid
        shape or unitary checks raise ValueError. Returns one jump per group
        plus the rank-one jumps for residual rates, all in ns^-1/2.
        """
        independent = jump_operators(self.residual_rates_per_ns, eigenvectors)
        collective = []
        adjoint = eigenvectors.conj().T
        n = len(eigenvectors)
        for group in self.groups:
            jump = np.zeros((n, n), dtype=complex)
            for target, source, amplitude in group:
                jump[target, source] = amplitude
            collective.append(eigenvectors @ jump @ adjoint)
        return (*collective, *independent)


def gibbs_weights(energies_ghz: RealArray, *, temperature_k: float) -> RealArray:
    """Return normalized Gibbs weights for finite ordered joint H/h eigenvalues.

    temperature_k must be finite and nonnegative. T=0 mixes all exactly equal
    lowest eigenvalues uniformly; no eigensolver-vector choice selects a state.
    Nonfinite/empty/unordered inputs raise ValueError. Input is not modified.
    """
    energy = np.asarray(energies_ghz, dtype=float)
    if energy.ndim != 1 or not len(energy) or not np.isfinite(energy).all():
        raise ValueError("joint energies must be a finite nonempty vector")
    if (
        np.any(np.diff(energy) < 0)
        or not np.isfinite(temperature_k)
        or temperature_k < 0
    ):
        raise ValueError("ordered energies and nonnegative finite temperature required")
    delta = energy - energy[0]
    weights = (
        (delta == 0).astype(float)
        if temperature_k == 0
        else np.exp(-H_OVER_K * delta / temperature_k)
    )
    return weights / weights.sum()


def _spectrum(gap: RealValue, temperature: float, channel: LossChannel) -> RealValue:
    omega = 2 * np.pi * gap
    if isinstance(channel, CapacitiveLoss):
        spectrum = capacitive_spectrum(
            omega, temperature, channel.ec_ghz, channel.quality_factor
        )
    elif isinstance(channel, InductiveLoss):
        spectrum = inductive_spectrum(
            omega, temperature, channel.el_ghz, channel.quality_factor
        )
    elif isinstance(channel, ChargeImpedance):
        spectrum = charge_impedance_spectrum(omega, temperature, channel.resistance_ohm)
    elif isinstance(channel, FluxLineLoss):
        spectrum = flux_line_spectrum(
            omega, temperature, channel.mutual_phi0_per_a, channel.resistance_ohm
        )
    elif isinstance(channel, PurcellLoss):
        spectrum = purcell_spectrum(
            omega, temperature, channel.frequency_ghz, channel.kappa_per_ns
        )
    else:
        spectrum = quasiparticle_spectrum(
            omega, temperature, channel.ej_ghz, channel.density, channel.gap_ev
        )
    return spectrum


def bath_spectrum(
    gaps_ghz: RealArray | float, temperature_k: float, channel: LossChannel
) -> RealArray:
    """Evaluate one channel at signed cyclic frequencies, without matrix elements.

    Positive gaps in GHz transfer energy to the bath; negative gaps absorb
    energy. The result has the input shape (0-D for a scalar). Multiplying by
    the squared physical coupling matrix element gives a rate in 1/ns.
    Temperature must be finite and nonnegative (K), and gaps must be finite
    and nonzero. Invalid inputs or nonfinite/negative spectra raise ValueError.
    """
    gaps = np.asarray(gaps_ghz, dtype=np.float64)
    if not np.isfinite(temperature_k) or temperature_k < 0:
        raise ValueError("bath temperature must be finite and nonnegative")
    if not np.isfinite(gaps).all() or np.any(gaps == 0):
        raise ValueError("bath spectrum requires finite nonzero gaps")
    spectrum = np.asarray(_spectrum(gaps, temperature_k, channel), dtype=np.float64)
    if not np.isfinite(spectrum).all() or np.any(spectrum < 0):
        raise ValueError("bath produced invalid spectrum")
    return spectrum


def directional_rates(
    energies_ghz: RealArray,
    matrix_elements: ComplexArray,
    channel: LossChannel,
    *,
    temperature_k: float,
) -> RealArray:
    """Compute all joint multilevel downward/upward rates in 1/ns.

    energies_ghz is ordered (N,), matrix_elements is a finite Hermitian (N,N)
    physical bath operator in that eigensystem. channel names its spectrum and
    units. At finite common temperature up/down=exp(-h*gap/kBT); at T=0 upward
    rates vanish. Diagonal is zero. Active exact degeneracies raise ValueError;
    nonfinite rates fail instead of NaN-to-zero repair. No 01-only reduction.
    """
    gibbs_weights(energies_ghz, temperature_k=temperature_k)
    n = len(energies_ghz)
    op = np.asarray(matrix_elements, dtype=complex)
    if (
        op.shape != (n, n)
        or not np.isfinite(op).all()
        or not np.allclose(op, op.conj().T, atol=1e-12, rtol=0)
    ):
        raise ValueError("bath matrix elements must be finite Hermitian shape (N,N)")
    rates = np.zeros((n, n))
    for source in range(n):
        for target in range(source):
            strength = float(abs(op[target, source]) ** 2)
            if strength == 0:
                continue
            gap = float(energies_ghz[source] - energies_ghz[target])
            if gap == 0:
                raise ValueError("active exactly degenerate secular transition")
            down = strength * float(_spectrum(gap, temperature_k, channel))
            rates[target, source] = down
            rates[source, target] = (
                0
                if temperature_k == 0
                else down * np.exp(-H_OVER_K * gap / temperature_k)
            )
    if not np.isfinite(rates).all() or np.any(rates < 0):
        raise ValueError("bath produced invalid directional rates")
    return rates


@dataclass
class _FrequencyCandidate:
    first_omega: float
    span: float
    edges: list[tuple[int, int]]


def _frequency_candidates(
    rates: RealArray, omega: RealArray, bandwidth: RealArray, floor: float
) -> list[list[tuple[int, int]]]:
    candidates: list[list[tuple[int, int]]] = []
    eligible = (rates > 0) & (rates >= floor)
    for direction in (np.triu(eligible, k=1), np.tril(eligible, k=-1)):
        targets, sources = np.nonzero(direction)
        active: list[_FrequencyCandidate] = []
        for index in np.argsort(omega[targets, sources], kind="stable"):
            edge = (int(targets[index]), int(sources[index]))
            frequency = float(omega[edge])
            width = float(bandwidth[edge])
            active = [
                group for group in active if frequency - group.first_omega < group.span
            ]
            for group in active:
                # The first line maximizes the incoming line's distance.
                # span encodes each previous line's bandwidth from that origin.
                distance = frequency - group.first_omega
                if distance < width:
                    group.edges.append(edge)
                    group.span = min(group.span, distance + width)
                    break
            else:
                edges = [edge]
                active.append(_FrequencyCandidate(frequency, width, edges))
                candidates.append(edges)
    return candidates


def _source_groups(
    op: ComplexArray,
    rates: RealArray,
    omega: RealArray,
    bandwidth: RealArray,
    floor: float,
) -> tuple[list[CoherenceGroup], list[list[tuple[int, int]]]]:
    groups: list[CoherenceGroup] = []
    rejected: list[list[tuple[int, int]]] = []
    for edges in _frequency_candidates(rates, omega, bandwidth, floor):
        if len(edges) < 2:
            continue
        targets, sources = zip(*edges, strict=True)
        if len(set(targets)) != len(edges) or len(set(sources)) != len(edges):
            rejected.append(edges)
            continue
        lines: list[CoherenceLine] = []
        for target, source in edges:
            # directional_rates uses this same Hermitian entry for both directions.
            element = complex(op[min(target, source), max(target, source)])
            phase = element / abs(element)
            if target > source:
                phase = phase.conjugate()
            lines.append(
                (target, source, float(np.sqrt(rates[target, source])) * phase)
            )
        groups.append(tuple(lines))
    return groups, rejected


def validate_grouping_scales(k: float, minimum_rate_per_ns: float) -> None:
    """Reject a nonfinite or negative linewidth multiplier or rate floor (1/ns)."""
    if (
        not np.isfinite([k, minimum_rate_per_ns]).all()
        or min(k, minimum_rate_per_ns) < 0
    ):
        raise ValueError(
            "bath grouping k and minimum rate must be finite and nonnegative"
        )


def grouped_rates(
    energies_ghz: RealArray,
    sources: tuple[BathSource, ...],
    dephasing_per_ns: RealArray,
    *,
    temperature_k: float,
    k: float = DEFAULT_GROUPING_K,
    minimum_rate_per_ns: float = 0.0,
) -> GroupedRates:
    """Partition an energy-basis bath into matching jumps and residual rates.

    Energies are ordered (N,) in GHz. Each source has a Hermitian (N,N) operator
    and loss channel as in directional_rates. Supply a common nonnegative
    temperature in K and a symmetric (N,N) pure-rate matrix in 1/ns with zero
    diagonal. The linewidth of a transition is half the sum of the total
    outgoing rates at its endpoints plus its pure dephasing rate.

    Within one source and Bohr-frequency direction, process lines by ascending
    signed angular frequency. A positive source rate at least minimum_rate_per_ns
    joins the first candidate whose every line differs by strictly less than k
    times the smaller linewidth. k and the floor must be finite and nonnegative;
    k=0 disables grouping. A multi-line candidate with a shared source or target
    is counted and left entirely in the residual. The RuntimeWarning lists the
    rejected candidates' energy-level transitions and any source warning contexts.
    Invalid inputs and active exact degeneracies raise ValueError.
    """
    validate_grouping_scales(k, minimum_rate_per_ns)
    gibbs_weights(energies_ghz, temperature_k=temperature_k)
    n = len(energies_ghz)
    gamma = np.asarray(dephasing_per_ns, dtype=np.float64)
    if (
        gamma.shape != (n, n)
        or not np.isfinite(gamma).all()
        or np.any(gamma < 0)
        or np.any(np.diag(gamma) != 0)
        or not np.allclose(gamma, gamma.T, rtol=0, atol=1e-10)
    ):
        raise ValueError(
            "pure bath rates must be nonnegative symmetric (N,N) with zero diagonal"
        )
    rates_by_source = [
        directional_rates(
            energies_ghz,
            item.matrix_elements,
            item.channel,
            temperature_k=temperature_k,
        )
        for item in sources
    ]
    total = sum(rates_by_source, np.zeros_like(gamma))
    outgoing = total.sum(axis=0)
    bandwidth = k * ((outgoing[:, None] + outgoing[None, :]) / 2 + gamma)
    omega = 2 * np.pi * (energies_ghz[None, :] - energies_ghz[:, None])
    groups: list[CoherenceGroup] = []
    residual = np.zeros_like(total)
    rejected = 0
    rejected_details = []
    for item, rates in zip(sources, rates_by_source, strict=True):
        formed, conflicts = _source_groups(
            item.matrix_elements, rates, omega, bandwidth, minimum_rate_per_ns
        )
        groups.extend(formed)
        if conflicts:
            rejected += len(conflicts)
            transitions = "; ".join(
                ", ".join(f"{source} -> {target}" for target, source in edges)
                for edges in conflicts
            )
            label = f"{item.warning_context}: " if item.warning_context else ""
            rejected_details.append(f"{label}[{transitions}]")
        # Residuals are summed by source to avoid subtractive roundoff.
        for group in formed:
            for target, source, _ in group:
                rates[target, source] = 0
        residual += rates

    if rejected:
        warnings.warn(
            f"{rejected} near-frequency bath candidate(s) with a shared "
            "source or target left as independent jumps; "
            f"energy-level transitions (source -> target): {'; '.join(rejected_details)}",
            RuntimeWarning,
            stacklevel=2,
        )
    total.setflags(write=False)
    residual.setflags(write=False)
    return GroupedRates(tuple(groups), total, residual, rejected)


def population_generator(rates: RealArray) -> RealArray:
    """Return Q in 1/ns for validated directional rates[target, source].

    rates is an (M,M) array in 1/ns, with nonnegative entries and zero diagonal.
    Return a new mutable array with outgoing column sums removed. Inputs remain
    unchanged; callers own validation of the rates and their state order.
    """
    return rates - np.diag(rates.sum(axis=0))


def jump_operators(
    rates_per_ns: RealArray, eigenvectors: ComplexArray
) -> tuple[ComplexArray, ...]:
    """Return sqrt(rate)|target><source| in the caller's fixed coordinates.

    rates_per_ns is nonnegative (N,N) with zero diagonal in 1/ns; eigenvectors
    is a unitary (N,N) matrix whose columns are energy states in fixed coordinates.
    Output operators have units ns**(-1/2). Invalid dimensions/values raise.
    """
    rates = np.asarray(rates_per_ns, dtype=float)
    v = np.asarray(eigenvectors, dtype=complex)
    n = len(rates)
    if (
        rates.shape != (n, n)
        or v.shape != (n, n)
        or not np.isfinite(rates).all()
        or np.any(rates < 0)
        or np.any(np.diag(rates) != 0)
    ):
        raise ValueError(
            "directional jump rates must be nonnegative square, diagonal zero"
        )
    if not np.allclose(v.conj().T @ v, np.eye(n), atol=1e-10, rtol=0):
        raise ValueError("jump eigenvectors must be unitary")
    return tuple(
        np.sqrt(rates[i, j]) * np.outer(v[:, i], v[:, j].conj())
        for i, j in zip(*np.nonzero(rates), strict=True)
    )
