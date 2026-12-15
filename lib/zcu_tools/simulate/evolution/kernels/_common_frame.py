"""Model-only NumPy builders and native common-frame apply algebra.

Small coefficient/remainder builds use NumPy directly to avoid cold JIT work.
Only repeated row admission and propagation are compiled. Frequencies use GHz.
"""

from typing import NamedTuple

import numpy as np
from numba import types
from numpy.typing import NDArray

from ...compilation import warmup_njit
from .._envelope import sample_value
from ._secular import CoherenceBlocks, LabBathStep, split_lab_bath_step


class Channels(NamedTuple):
    energies: NDArray[np.float64]
    operators: NDArray[np.complex128]
    omega: NDArray[np.float64]
    first: NDArray[np.int64]
    second: NDArray[np.int64]
    generators: NDArray[np.complex128]
    frame: NDArray[np.float64]
    signed: NDArray[np.complex128]
    denominator_min: float


def first_order_channels(energies, full, frequencies):
    """Common first-order frame algebra, also used by cold build-cost pricing."""
    size, count = len(energies), 2 * len(frequencies)
    carrier = float(np.mean(frequencies))
    labels = np.rint(energies / carrier)
    difference = energies[:, None] - energies[None, :]
    label_difference = labels[:, None] - labels[None, :]
    signs = np.tile([1, -1], len(frequencies))
    signed_frequencies = signs * np.repeat(frequencies, 2)
    signed = np.empty((count, size, size), np.complex128)
    signed[::2], signed[1::2] = full, full.conj().transpose(0, 2, 1)
    retained = label_difference + signs[:, None, None] == 0
    denominators = difference + signed_frequencies[:, None, None]
    fast = ~retained & (np.abs(signed) > 1e-16)
    minimum = float(np.min(np.abs(denominators[fast]), initial=np.inf))
    generators = np.zeros_like(signed)
    np.divide(
        signed,
        denominators,
        out=generators,
        where=fast & (np.abs(denominators) > 1e-10),
    )
    return (
        carrier,
        labels,
        difference,
        label_difference,
        signs,
        signed_frequencies,
        signed,
        retained,
        denominators,
        minimum,
        generators,
    )


def coefficients(energies, full, frequencies) -> Channels:
    size, count = len(energies), 2 * len(frequencies)
    (
        carrier,
        labels,
        difference,
        label_difference,
        signs,
        signed_frequencies,
        signed,
        retained,
        denominators,
        minimum,
        generators,
    ) = first_order_channels(energies, full, frequencies)
    operators = np.zeros((count + count * count, size, size), np.complex128)
    operators[:count] = np.where(retained, signed, 0)
    omega = np.zeros(len(operators))
    omega[:count] = 2 * np.pi * (signed_frequencies - signs * carrier)
    first = np.empty(len(operators), np.int64)
    first[:count] = np.arange(count)
    second = np.full(len(operators), -1, np.int64)
    for a in range(count):
        da = denominators[a]
        left = np.where(~retained[a] & (np.abs(da) > 1e-10), signed[a], 0)
        left_divided = np.zeros_like(left)
        np.divide(left, da, out=left_divided, where=np.abs(da) > 1e-10)
        for b in range(count):
            k = count + a * count + b
            first[k], second[k] = a, b
            omega[k] = (
                2
                * np.pi
                * (
                    signed_frequencies[a]
                    + signed_frequencies[b]
                    - (signs[a] + signs[b]) * carrier
                )
            )
            # db[j,m] belongs to the right factor's transposed coordinates.
            db = (difference - signed_frequencies[b]).T
            right = np.where(np.abs(db) > 1e-10, signed[b], 0)
            right_divided = np.zeros_like(right)
            np.divide(right, db, out=right_divided, where=np.abs(db) > 1e-10)
            beat = (left_divided @ right + left @ right_divided) / 2
            operators[k] = np.where(
                label_difference + signs[a] + signs[b] == 0, beat, 0
            )
    return Channels(
        energies - labels * carrier,
        operators,
        omega,
        first,
        second,
        generators,
        labels * carrier,
        signed,
        minimum,
    )


def _remainder_inner_channels(ops, generators, signed):
    """Build local inner commutators without changing their arithmetic.

    The outer generator is absent here, so each matrix serves every outer
    signed channel. Scratch owns 16 * (q**2 + q**3) * M**2 bytes and dies with
    remainder_channels; neither array survives this build.
    """
    count, size = len(generators), generators.shape[1]
    third = np.empty((count, count, size, size), dtype=np.complex128)
    fourth = np.empty((count, count, count, size, size), dtype=np.complex128)
    for c in range(count):
        v = ops[c] / 2 + (signed[c] - ops[c]) / 3
        for b in range(count):
            third[b, c] = generators[b] @ v - v @ generators[b]
        for d in range(count):
            v = ops[d] / 6 + (signed[d] - ops[d]) / 8
            inner = generators[c] @ v - v @ generators[c]
            for b in range(count):
                fourth[b, c, d] = generators[b] @ inner - inner @ generators[b]
    return third, fourth


def remainder_channels(channels, labels, groups, powers):
    """Aggregate absolute ordered SW remainders by equal signed monomials.

    Absolute values precede aggregation, preserving the ordered-channel bound.
    Build-local inner commutators are reused across outer signed channels.
    There is no dense q**4 tensor or cross-build/carrier scratch retention.
    groups maps base-five exponent encodings to packed monomial indices.
    """
    energies, ops, generators, signed = (
        channels.energies,
        channels.operators,
        channels.generators,
        channels.signed,
    )
    size, count = len(energies), len(generators)
    result = np.zeros((np.max(groups) + 1, size, size))
    third, fourth = _remainder_inner_channels(ops, generators, signed)
    for a in range(count):
        for b in range(count):
            v = (ops[b] + signed[b]) / 2
            term = generators[a] @ v - v @ generators[a]
            k = groups[powers[a] + powers[b]]
            sign = 2 - 2 * (a % 2) - 2 * (b % 2)
            for i in range(size):
                for j in range(size):
                    if labels[i] - labels[j] + sign != 0:
                        result[k, i, j] += abs(term[i, j])
            for c in range(count):
                inner = third[b, c]
                term = generators[a] @ inner - inner @ generators[a]
                k = groups[powers[a] + powers[b] + powers[c]]
                result[k] += np.abs(term)
                for d in range(count):
                    inner = fourth[b, c, d]
                    term = generators[a] @ inner - inner @ generators[a]
                    k = groups[powers[a] + powers[b] + powers[c] + powers[d]]
                    result[k] += np.abs(term)
    return result


_RO_FLOAT_VECTOR = types.Array(types.float64, 1, "C", readonly=True)
_RO_INT_VECTOR = types.Array(types.int64, 1, "C", readonly=True)
_RO_COMPLEX_STACK = types.Array(types.complex128, 3, "C", readonly=True)
_RO_FLOAT_MATRIX = types.Array(types.float64, 2, "C", readonly=True)
_CHANNELS = types.NamedTuple(
    (
        _RO_FLOAT_VECTOR,
        _RO_COMPLEX_STACK,
        _RO_FLOAT_VECTOR,
        _RO_INT_VECTOR,
        _RO_INT_VECTOR,
        _RO_COMPLEX_STACK,
        _RO_FLOAT_VECTOR,
        _RO_COMPLEX_STACK,
        types.float64,
    ),
    Channels,
)
_REMAINDER_DATA = types.Tuple(
    (
        types.float64[::1],
        types.float64[::1],
        types.Array(types.float64, 3, "C", readonly=True),
        types.Array(types.int64, 2, "C", readonly=True),
        _RO_INT_VECTOR,
        _RO_COMPLEX_STACK,
    )
)
_ENVELOPE_ARGS = types.Tuple(
    (_RO_FLOAT_VECTOR,) * 3
    + (types.float64[:, ::1], types.complex128[:, ::1], types.int64[::1])
)
_PACKED_ENTRIES = types.Tuple(
    (types.int64[::1], types.int64[::1], types.complex128[::1])
)
_DYNAMICS = types.Tuple((_CHANNELS, _ENVELOPE_ARGS, _PACKED_ENTRIES))
_COHERENCE_BLOCKS = types.NamedTuple(
    (_RO_INT_VECTOR,) * 3 + (types.Array(types.complex128, 1, "C", readonly=True),),
    CoherenceBlocks,
)
_LAB_BATH_STEP = types.NamedTuple(
    (_RO_FLOAT_MATRIX, _RO_FLOAT_MATRIX, _COHERENCE_BLOCKS, types.float64),
    LabBathStep,
)


@warmup_njit(
    "(_REMAINDER_DATA, float64[::1], float64[::1], float64, float64)", nogil=True
)
def remainder_estimates(data, gains, slopes, duration, gamma):
    energies, frequencies, remainder, monomials, degrees, generators = data
    count, size = len(generators), len(energies)
    estimates = np.zeros((3, size, size))
    derivative = np.zeros((size, size))
    bath = np.zeros_like(derivative)
    eta_matrix = np.zeros_like(derivative)
    for a in range(count):
        for i in range(size):
            for j in range(size):
                detuning = abs(energies[i] - energies[j] + frequencies[a])
                window = min(duration, 1 / (np.pi * max(detuning, 1e-14)))
                strength = abs(generators[a, i, j])
                eta_matrix[i, j] += gains[a // 2] * strength
                derivative[i, j] += 2 * slopes[a // 2] * strength * window
                bath[i, j] += 2 * gamma * gains[a // 2] * strength * window
    for k in range(len(monomials)):
        amplitude, frequency = 1.0, 0.0
        for a in range(count):
            amplitude *= gains[a // 2] ** monomials[k, a]
            frequency += frequencies[a] * monomials[k, a]
        for i in range(size):
            for j in range(size):
                detuning = abs(energies[i] - energies[j] + frequency)
                window = min(2 * np.pi * duration, 2 / max(detuning, 1e-14))
                estimates[degrees[k] - 2, i, j] += (
                    amplitude * remainder[k, i, j] * window
                )
    eta = np.max(np.sum(eta_matrix, axis=1))
    return (
        eta,
        np.max(np.sum(estimates[0], axis=1)),
        np.max(np.sum(estimates[1], axis=1)),
        np.max(np.sum(estimates[2], axis=1)),
        np.max(np.sum(derivative, axis=1)),
        np.max(np.sum(bath, axis=1)) + duration * gamma * eta**2,
    )


@warmup_njit("(float64, _ENVELOPE_ARGS)", nogil=True)
def amplitudes(time, args):
    gain, theta, offset, times, values, counts = args
    result = np.empty(2 * len(gain), np.complex128)
    for a in range(len(gain)):
        envelope = sample_value(
            time + offset[a], times[a, : counts[a]], values[a, : counts[a]]
        )
        z = gain[a] * envelope * np.exp(1j * theta[a])
        result[2 * a], result[2 * a + 1] = z, z.conjugate()
    return result


@warmup_njit("(_CHANNELS,)", nogil=True)
def pack_entries(channels):
    """Pack exact nonzero entries in channel order for one propagation only.

    Pointers delimit each channel's flattened indices and complex values.
    Scratch capacity is the dense entry count; compact copies leave no dense
    allocation attached to the returned apply-local payload.
    """
    size = len(channels.energies)
    pointer = np.empty(len(channels.operators) + 1, np.int64)
    indices = np.empty(channels.operators.size, np.int64)
    values = np.empty(channels.operators.size, np.complex128)
    count = 0
    for k in range(len(channels.operators)):
        pointer[k] = count
        for i in range(size):
            for j in range(size):
                entry = channels.operators[k, i, j]
                if entry != 0:
                    indices[count] = i * size + j
                    values[count] = entry
                    count += 1
    pointer[-1] = count
    return pointer, indices[:count].copy(), values[:count].copy()


@warmup_njit("(float64, _CHANNELS, _ENVELOPE_ARGS, _PACKED_ENTRIES)", nogil=True)
def hamiltonian(time, channels, args, packed):
    pointer, indices, values = packed
    z = amplitudes(time, args)
    h = np.diag(channels.energies.astype(np.complex128))
    flat = h.reshape(h.size)
    for k in range(len(channels.operators)):
        value = z[channels.first[k]] * np.exp(1j * channels.omega[k] * time)
        if channels.second[k] >= 0:
            value *= z[channels.second[k]]
        # Keep signed channels separate and preserve each entry's sum order.
        for n in range(pointer[k], pointer[k + 1]):
            flat[indices[n]] += values[n] * value
    return h


@warmup_njit("(complex128[:, ::1], float64)", nogil=True)
def unitary(h, duration):
    """Return exp(-2πi duration h) for Hermitian h in GHz and duration in ns.

    Inputs come from the common-frame Hamiltonian builder. Linear algebra
    failures propagate; no density clipping or physical approximation is added.
    """
    n = h.shape[0]
    eye = np.eye(n, dtype=np.complex128)
    # The scalar trace commutes exactly; removing it reduces scaling work.
    shift = np.trace(h).real / n
    a = (-2j * np.pi * duration) * (h - shift * eye)
    norm = 0.0
    for j in range(n):
        column = 0.0
        for i in range(n):
            column += abs(a[i, j])
        norm = max(norm, column)
    # Padé [7/7], with ||a / 2**s||_1 <= 0.5. This is below Higham's
    # double-precision theta_7 = 0.9504178996162932 (SIAM J. Matrix Anal.
    # Appl. 26(4), 2005): the scaled exact-arithmetic relative backward
    # error is <= 2**-53. This bound excludes floating-point roundoff in
    # polynomial evaluation, solve and squaring; Engine reference contracts
    # cover their accumulated density error. Rational symmetry preserves
    # unitarity for skew-Hermitian a in exact arithmetic, unlike a polynomial.
    squarings = 0
    while norm > 0.5:
        norm *= 0.5
        squarings += 1
    a = a / (2.0**squarings)
    a2 = a @ a
    a4 = a2 @ a2
    a6 = a4 @ a2
    odd = a @ (8648640.0 * eye + 277200.0 * a2 + 1512.0 * a4 + a6)
    even = 17297280.0 * eye + 1995840.0 * a2 + 25200.0 * a4 + 56.0 * a6
    # Numba's solve returns a Fortran-layout matrix. Squaring needs a stable
    # C layout across the loop's initial value and subsequent matmul results.
    u = np.ascontiguousarray(np.linalg.solve(even - odd, even + odd))
    for _ in range(squarings):
        u = u @ u
    return np.exp(-2j * np.pi * duration * shift) * u


# Absolute entrywise density allowance per row, apportioned by elapsed time.
# This local coarse/fine estimate is separate from SW admission (.03/.01),
# and leaves margin below the engine's qualitative population allowance (.1).
# It is not a rigorous global error bound, especially after fixed-step fallback.
_DENSITY_ALLOWANCE = 1e-3


@warmup_njit(
    "(_DYNAMICS, complex128[:, ::1], float64, float64, _LAB_BATH_STEP)", nogil=True
)
def density_step(dynamics, rho, time, dt, bath):
    """One ordered CF4 / exact secular half-D, U, half-D density update."""
    channels, args, packed = dynamics
    a, b = (3 - 2 * np.sqrt(3)) / 12, (3 + 2 * np.sqrt(3)) / 12
    c1, c2 = 0.5 - np.sqrt(3) / 6, 0.5 + np.sqrt(3) / 6
    h1 = hamiltonian(time + c1 * dt, channels, args, packed)
    h2 = hamiltonian(time + c2 * dt, channels, args, packed)
    u = unitary(a * h1 + b * h2, dt) @ unitary(b * h1 + a * h2, dt)
    if not len(bath.blocks.rows):
        return split_lab_bath_step(rho, u, bath)
    into_lab_start = np.exp(-2j * np.pi * channels.frame * time)
    into_lab_end = np.exp(-2j * np.pi * channels.frame * (time + dt))
    return split_lab_bath_step(rho, u, bath, (into_lab_start, into_lab_end))


@warmup_njit(
    "(_DYNAMICS, Tuple((float64, float64, int64)), complex128[:, ::1], _LAB_BATH_STEP)",
    nogil=True,
)
def fixed_steps(dynamics, control, rho, bath):
    """Run the fixed-step compatibility solver on (start, duration, steps)."""
    start, duration, steps = control
    dt = duration / steps
    for k in range(steps):
        rho = density_step(dynamics, rho, start + k * dt, dt, bath)
    return rho


@warmup_njit(
    "(_DYNAMICS, Tuple((float64, float64, int64, float64)), "
    "complex128[:, ::1], UniTuple(_LAB_BATH_STEP, 7))",
    nogil=True,
)
def adaptive(dynamics, control, rho, bath_bank):
    """Step-double a knot-free interval, without retaining a density schedule.

    control is (start_ns, interval_ns, fixed_steps, row_duration_ns). bath_bank
    holds LabBathSteps for dyadic steps starting at base/2, with base <= 8 ns.
    Allow up to 32*base in either bath branch, subject to the measured defect.
    Returns the propagated density. After two consecutive minimum-step failures
    the remaining interval uses the fixed runner, without a local error claim.
    """
    start, duration, steps, row_duration = control
    base = duration / steps
    last = len(bath_bank) - 1
    remaining, elapsed, index = steps, start, min(2, last)
    minimum_failures = 0
    while remaining > 0:
        units = 2 ** (index - 1)
        while units > remaining:
            index -= 1
            units = 2 ** (index - 1)
        dt = base * units
        coarse = density_step(dynamics, rho, elapsed, dt, bath_bank[index])
        fine_bath = bath_bank[index - 1]
        fine = density_step(dynamics, rho, elapsed, dt / 2, fine_bath)
        fine = density_step(dynamics, fine, elapsed + dt / 2, dt / 2, fine_bath)
        # Raw full-density difference: no Richardson divisor or extrapolation.
        error = np.max(np.abs(fine - coarse))
        allowance = _DENSITY_ALLOWANCE * dt / row_duration
        if error <= allowance:
            rho = fine
            minimum_failures = 0
            remaining -= units
            elapsed += dt
            if error < allowance / 8 and index < last:
                index += 1
        else:
            if index > 1:
                index -= 1
                continue
            minimum_failures += 1
            rho = coarse
            remaining -= 1
            elapsed += dt
            if minimum_failures == 2 and remaining > 0:
                rho = fixed_steps(
                    dynamics,
                    (elapsed, base * remaining, remaining),
                    rho,
                    bath_bank[1],
                )
                remaining = 0
    return rho
