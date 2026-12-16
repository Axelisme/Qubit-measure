"""Calibrated finite-Fourier admission retaining slow modal bath/probe edges.

Bounds assume exact finite Fourier data and base/full trace contractivity.
Continuous-frame aliasing, full finite-Fourier generator contractivity, global
ODE error and directed rounding of norms/eigensystems are not certified.
Retained components need not be positive: their norm growth is charged explicitly.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from ...compilation import warmup_njit
from ._floquet_policy import PROBE_BIN_HALF_WIDTH_GHZ, probe_bin_center

Complex = NDArray[np.complex128]
Real = NDArray[np.float64]
Integer = NDArray[np.int64]


@dataclass(frozen=True)
class Certificate:
    """Immutable omission data for a complete 2 MHz probe bin.

    center is the probe frequency in GHz. rows/columns index retained modal
    edges; values are their unit-gain coefficients in /ns. frequencies are
    bath harmonic angular frequencies in rad/ns. signs are 0 for bath and
    +/-1 for probe terms. q, r, e and tail each have two entries, bath then
    unit-gain probe: bounds on the averaging correction, retained generator,
    omitted resolved generator and sampled unresolved generator, respectively.
    q is dimensionless; r/e/tail are induced trace-norm bounds in /ns.
    """

    center: float
    rows: Integer
    columns: Integer
    values: Complex
    frequencies: Real
    signs: Integer
    q: Real
    r: Real
    e: Real
    tail: Real

    @property
    def nbytes(self) -> int:
        return sum(
            a.nbytes
            for a in (
                self.rows,
                self.columns,
                self.values,
                self.frequencies,
                self.signs,
                self.q,
                self.r,
                self.e,
                self.tail,
            )
        )


@dataclass(frozen=True)
class Frame:
    """Immutable modal Fourier candidates and optional reusable certificates.

    frequencies are angular bath harmonic frequencies in rad/ns; coefficients
    are their modal generator matrices in /ns. ports are -1 for bath or the
    model drive index for probe. signs are 0 for bath and +/-1 for probe.
    tail holds spectral-norm bounds for all sampled |k|>4 terms, bath first
    then each unit-gain probe port. frequency is the Stark frequency in GHz.
    certificates pairs each probe port with its complete-bin omission data.
    """

    frequencies: Real
    coefficients: Complex
    ports: Integer
    signs: Integer
    tail: Real
    frequency: float
    certificates: tuple[tuple[int, Certificate], ...] = ()

    @property
    def nbytes(self) -> int:
        return sum(
            a.nbytes
            for a in (
                self.frequencies,
                self.coefficients,
                self.ports,
                self.signs,
                self.tail,
            )
        ) + sum(c.nbytes for _, c in self.certificates)


@dataclass(frozen=True)
class Plan:
    """Sparse interaction-picture equation and conditional trace-error bound.

    rows/columns index modal edges. values include signed gain and both tone
    phases, in /ns; exponents are complex modal divisors in /ns. bound is the
    dimensionless finite-Fourier trace-error estimate, infinity on unsafe
    dynamic range. An edge contributes values*exp(exponents*t) to the RHS.
    """

    rows: Integer
    columns: Integer
    values: Complex
    exponents: Complex
    bound: float


def _cheap_upper(matrix: Complex) -> float:
    absolute = np.abs(matrix)
    return float(
        min(
            np.linalg.norm(matrix),
            np.sqrt(absolute.sum(0).max() * absolute.sum(1).max()),
        )
    )


def _upper(matrix: Complex) -> float:
    gram = matrix.conj().T @ matrix
    # Schatten-8 dominates the spectral norm and uses only two GEMMs.
    return min(_cheap_upper(matrix), float(np.linalg.norm(gram @ gram) ** 0.25))


def build(
    bath: Complex,
    x: Complex,
    y: Complex,
    frequency: float,
    basis: tuple[Complex, Complex],
    comm: Callable[[Complex], Complex],
) -> Frame:
    """Build candidates for |k|<=4 and charge every other sampled term to tail.

    bath has shape (samples,M**2,M**2); x/y have shape (samples,ports,M,M),
    in /ns and GHz respectively. All use FFT ordering. frequency is the positive
    Stark frequency in GHz; basis is (right modes, inverse modes). comm maps
    a Hilbert Hamiltonian in GHz to its Liouville generator in /ns. Returned
    arrays own immutable allocations, charged by Frame.nbytes.
    """
    modes, inverse = basis
    frequencies, coefficients, ports, signs = [], [], [], []
    tail = np.zeros(x.shape[1] + 1)
    for index, harmonic in enumerate(np.fft.fftfreq(len(bath)) * len(bath)):
        if harmonic != 0:
            if abs(harmonic) <= 4:
                frequencies.append(2 * np.pi * harmonic * frequency)
                coefficients.append(inverse @ bath[index] @ modes)
                ports.append(-1)
                signs.append(0)
            else:
                tail[0] += _cheap_upper(bath[index])
        for port in range(x.shape[1]):
            for sign in (-1, 1):
                coefficient = comm((x[index, port] - sign * 1j * y[index, port]) / 2)
                if abs(harmonic) <= 4:
                    frequencies.append(2 * np.pi * harmonic * frequency)
                    coefficients.append(inverse @ coefficient @ modes)
                    ports.append(port)
                    signs.append(sign)
                else:
                    tail[port + 1] += _cheap_upper(coefficient)
    arrays = (
        np.asarray(frequencies, dtype=np.float64),
        np.asarray(coefficients, dtype=np.complex128),
        np.asarray(ports, dtype=np.int64),
        np.asarray(signs, dtype=np.int64),
        tail,
    )
    for array in arrays:
        array.flags.writeable = False
    return Frame(*arrays, frequency)


def _certify(
    frame: Frame,
    lam: Complex,
    basis: tuple[Complex, Complex, float],
    probe_bin: tuple[int, float],
    admission: tuple[Real, float, Certificate | None],
    probe_transforms: dict[int, tuple[Complex, float]] | None = None,
) -> Certificate | None:
    """Certify bath only for port=-1, otherwise one unit-gain probe port.

    basis contains right modes, inverse modes and their spectral-norm product.
    The bath has zero probe sign and bin width, so its divisors, retained edges
    and q/r/e contributions are identical for every probe bin and port.
    probe_transforms maps each probe term index to its full physical-basis
    matrix and norm, shared across bins. None keeps the direct bath transforms.
    probe_bin is (port, center_GHz), with (-1, 0) for bath only. admission is
    (current parameter rows, budget, optional completed bath certificate).
    Return None as soon as the partial nonnegative bound exceeds 0.95*budget
    for every row. Never reuse partial data for another duration or gain.
    """
    port, center = probe_bin
    parameters, budget, bath = admission
    modes, inverse, condition = basis
    size = int(round(np.sqrt(len(lam))))
    q, r, e, tail = (
        (np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2))
        if bath is None
        else tuple(a.copy() for a in (bath.q, bath.r, bath.e, bath.tail))
    )
    rows, columns, values, frequencies, signs = (
        ([], [], [], [], [])
        if bath is None
        else tuple(
            a.tolist()
            for a in (
                bath.rows,
                bath.columns,
                bath.values,
                bath.frequencies,
                bath.signs,
            )
        )
    )
    tail[int(port >= 0)] += np.sqrt(size) * frame.tail[port + 1]
    for index in np.flatnonzero(frame.ports == port):
        if np.isfinite(budget) and all(
            _bound((q, r, e, tail), lam, row) > 0.95 * budget for row in parameters
        ):
            return None
        nu = frame.frequencies[index]
        coefficient = frame.coefficients[index]
        sign = frame.signs[index]
        slot = int(port >= 0)
        width = 2 * np.pi * PROBE_BIN_HALF_WIDTH_GHZ if slot else 0.0
        divisor = 1j * (nu + sign * 2 * np.pi * center) - lam[:, None] + lam[None, :]
        keep = np.abs(divisor) <= 0.1 + width
        retained = np.where(keep, coefficient, 0.0)
        omitted = np.where(keep, 0.0, coefficient)
        safe = np.where(keep, 1.0, divisor)
        ri, ci = np.nonzero(retained)
        if probe_transforms is None:
            r[slot] += np.sqrt(size) * _upper(modes @ retained @ inverse)
            e[slot] += np.sqrt(size) * _upper(modes @ omitted @ inverse)
        else:
            full, full_norm = probe_transforms[int(index)]
            if len(ri):
                # Only exactly nonzero modal rows contribute to the contraction.
                active = np.unique(ri)
                physical = modes[:, active] @ (retained[active] @ inverse)
                r[slot] += np.sqrt(size) * _upper(physical)
                e[slot] += np.sqrt(size) * _upper(full - physical)
            else:
                # With no retained edges, omitted is the complete coefficient.
                e[slot] += np.sqrt(size) * full_norm
        q[slot] += np.sqrt(size) * _upper(modes @ (omitted / safe) @ inverse)
        # Resolvent identity encloses Q across the entire bin, not just samples.
        delta = (
            np.abs(omitted)
            * width
            / (np.abs(safe) * np.maximum(np.abs(safe) - width, 1e-300))
        )
        q[slot] += np.sqrt(size) * condition * float(np.linalg.norm(delta))
        rows.extend(ri)
        columns.extend(ci)
        values.extend(retained[ri, ci])
        frequencies.extend(np.full(len(ri), nu))
        signs.extend(np.full(len(ri), sign))
    arrays = (
        np.asarray(rows, dtype=np.int64),
        np.asarray(columns, dtype=np.int64),
        np.asarray(values, dtype=np.complex128),
        np.asarray(frequencies, dtype=np.float64),
        np.asarray(signs, dtype=np.int64),
        q,
        r,
        e,
        tail,
    )
    for array in arrays:
        array.flags.writeable = False
    return Certificate(center, *arrays)


def _bound(
    terms: tuple[Real, Real, Real, Real], lam: Complex, parameters: Real
) -> float:
    """Evaluate the same nonnegative q/r/e/tail bound for full or partial sums."""
    duration, gain = parameters[0], abs(parameters[4])
    q, r, e, h = (float(a @ np.array([1.0, gain])) for a in terms)
    if r * duration > 700 or np.ptp(lam.real) * duration > 14:
        return np.inf
    growth = np.exp(r * duration)
    integral = np.expm1(r * duration) / r if r else duration
    return float(q * (1 + growth) + ((e + h + 2 * r) * q + h) * integral)


def prepare(
    frame: Frame,
    lam: Complex,
    modes: Complex,
    inverse: Complex,
    parameters: Real,
    *,
    budget: float = np.inf,
) -> Frame:
    """Build immutable 2 MHz-bin certificates for the supplied parameter rows.

    lam/modes/inverse are the k=0 generator eigensystem. Each parameter row is
    (duration_ns, Stark start phase, Stark end phase, probe_GHz, probe gain,
    probe phase, probe port); phases are in radians. Only probe frequency/port
    determine the certificate. The sole retention window is 0.1/ns plus the
    bin half-width for probes. The modal basis condition and bath-only retained,
    omitted, resolvent and tail contributions are computed once per call. Bath
    divisors have zero probe sign and bin width, so combining those contributions
    with each bin's probe terms gives the same bounds as per-bin recomputation.
    Full physical-basis probe transforms and norms are shared across bins of
    each port, only for this call. Omitted transforms use full minus retained;
    this changes rounding, not the norm or omission formula.
    budget optionally stops a bin once its partial nonnegative bound exceeds
    0.95*budget for every supplied row in that bin. Such bins have no returned
    certificate; incomplete data never enters the Frame. The default completes
    all bins. Return a new Frame; never mutate the input.
    """
    if not len(parameters):
        return replace(frame, certificates=())
    condition = float(np.linalg.norm(modes, 2) * np.linalg.norm(inverse, 2))
    basis = (modes, inverse, condition)
    bath = _certify(frame, lam, basis, (-1, 0.0), (parameters, budget, None))
    if bath is None:
        return replace(frame, certificates=())
    certificates = []
    centers = probe_bin_center(parameters[:, 3])
    for port_value in np.unique(parameters[:, -1]):
        port = int(port_value)
        probe_transforms: dict[int, tuple[Complex, float]] = {}
        for index in np.flatnonzero(frame.ports == port):
            full = modes @ frame.coefficients[index] @ inverse
            probe_transforms[int(index)] = (full, _upper(full))
        for center in np.unique(centers[parameters[:, -1] == port]):
            members = (parameters[:, -1] == port) & (centers == center)
            probe = _certify(
                frame,
                lam,
                basis,
                (port, float(center)),
                (parameters[members], budget, bath),
                probe_transforms,
            )
            if probe is not None:
                certificates.append((port, probe))
    return replace(frame, certificates=tuple(certificates))


def plan(
    frame: Frame,
    lam: Complex,
    modes: Complex,
    inverse: Complex,
    parameters: Real,
) -> Plan:
    """Return sparse retained edges and a finite-Fourier omission bound.

    Eigensystem and the single parameter row follow prepare's units/layout.
    Missing bins are computed without mutating frame for standalone helper use.
    Production admission supplies covered bins: cold guards prepare certificates
    first, and resident admission returns a domain miss for missing bins.
    Exact zero divisors are retained directly, never inverted.
    For Q'=AQ-QA+E the bound is q*(1+exp(r*T)) +
    ((e+h+2*r)*q+h)*integral(exp(r*t)). Base/full trace contractivity and exact
    Fourier/eigen data are assumptions, not certified by this calibrated guard.
    """
    port = int(parameters[-1])
    center = float(probe_bin_center(parameters[3]))
    selected = next(
        (c for p, c in frame.certificates if p == port and c.center == center), None
    )
    if selected is None:
        selected = prepare(frame, lam, modes, inverse, parameters[None]).certificates[
            0
        ][1]
    phases = (
        selected.frequencies / (2 * np.pi * frame.frequency) * parameters[1]
        + selected.signs * parameters[5]
    )
    values = (
        selected.values
        * np.where(selected.signs == 0, 1.0, parameters[4])
        * np.exp(1j * phases)
    )
    exponents = (
        1j * (selected.frequencies + selected.signs * 2 * np.pi * parameters[3])
        - lam[selected.rows]
        + lam[selected.columns]
    )
    return Plan(
        selected.rows,
        selected.columns,
        values,
        exponents,
        _bound((selected.q, selected.r, selected.e, selected.tail), lam, parameters),
    )


@warmup_njit(
    "(float64, complex128[::1], Array(int64, 1, 'C', readonly=True), "
    "Array(int64, 1, 'C', readonly=True), Array(complex128, 1, 'C', readonly=True), "
    "Array(complex128, 1, 'C', readonly=True))",
    nogil=True,
)
def _rhs(time, state, rows, columns, values, exponents):
    result = np.zeros_like(state)
    for index in range(len(values)):
        result[rows[index]] += (
            values[index] * np.exp(exponents[index] * time) * state[columns[index]]
        )
    return result


def advance(
    selected: Plan,
    modal: tuple[Complex, Complex, Complex],
    start: Complex,
    end: Complex,
    duration: float,
    density: Complex,
) -> Complex:
    """Integrate slow edges with modal=(eigenvalues, right modes, inverse modes).

    Start/end map frame to physical basis. duration is in ns; density is an
    arbitrary (M,M) input, left unchanged. Return an unnormalized density.
    Failed integration raises RuntimeError; the kernel checks finite output.
    """
    lam, modes, inverse = modal
    initial = inverse @ (start.conj().T @ density @ start).ravel()
    if duration == 0:
        return density.copy()
    solution = solve_ivp(
        lambda time, state: _rhs(
            time,
            state,
            selected.rows,
            selected.columns,
            selected.values,
            selected.exponents,
        ),
        (0.0, duration),
        initial,
        method="DOP853",
        rtol=1e-10,
        atol=1e-12,
    )
    if not solution.success:
        raise RuntimeError(f"Retained Floquet integration failed: {solution.message}")
    result = (modes @ (np.exp(lam * duration) * solution.y[:, -1])).reshape(
        density.shape
    )
    return end @ result @ end.conj().T
