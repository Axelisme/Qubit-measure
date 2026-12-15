"""Modal second moments for fixed-branch flat cavity spans."""

import numpy as np
from numpy.typing import NDArray

from .model import RealArray

_ComplexArray = NDArray[np.complex128]


def flat_mode_integral(
    generator: _ComplexArray,
    coupling: RealArray,
    initial: _ComplexArray,
    segments: list[tuple[float, float, complex]],
    duration: float,
) -> tuple[_ComplexArray, _ComplexArray] | None:
    """Return span mean field products and final fields, or None for fallback.

    generator is the (state,cavity,cavity) free derivative in the common frame.
    coupling drives each cavity. initial is the shared (cavity,) field in that
    frame. Each segment gives its duration in ns, carrier offset in rad/ns and
    complex incident field at its start, zero for idle. The segment durations
    sum to the span duration. The modal formula needs well-conditioned modes
    and stable steady-state subtraction; the generic propagator handles the rest.
    """
    decomposition = _separated_modes(generator)
    if decomposition is None:
        return None
    eigenvalues, basis, inverse, condition = decomposition

    n, c = generator.shape[:2]
    transform = basis[:, None]
    adjoint = basis[None, :].conj().swapaxes(-1, -2)
    modes = (inverse @ initial[:, None])[..., 0]
    input_modes = (inverse @ coupling[:, None])[..., 0]
    moments = np.zeros((n * c, n * c), dtype=np.complex128)
    for dt, omega, incident in segments:
        # The segment's carrier rotation cancels in same-time products.
        rates = eigenvalues + 1j * omega
        exponent = rates * dt
        if not np.isfinite(exponent).all():
            return None
        if incident:
            forcing = incident * input_modes
            mean = _driven_products(modes, forcing, rates, exponent, condition)
            if mean is None:
                return None
            # Use φ again for the driven endpoint to avoid subtracting nearly
            # equal fields when the pulse has only just switched on.
            modes = modes * np.exp(exponent) + forcing * (dt * _exp_mean(exponent))
            modes *= np.exp(-1j * omega * dt)
        else:
            if not np.any(modes):
                continue
            mean = _transient_products(modes.ravel(), exponent.ravel())
            modes = modes * np.exp(exponent)
        moments += (dt / duration) * mean

    # Accumulate in the same mode basis even when a segment changes carriers.
    pairs = moments.reshape(n, c, n, c).transpose(0, 2, 1, 3)
    products = ((transform @ pairs) @ adjoint).transpose(0, 2, 1, 3).copy()
    final = (basis @ modes[..., None])[..., 0]
    if not np.isfinite(products).all() or not np.isfinite(final).all():
        return None
    if n > 1 and _nearly_identical_branches(products, condition):
        return None
    return products, final


def _nearly_identical_branches(products: _ComplexArray, condition: float) -> bool:
    # Downstream distinguishability subtracts nearly equal second moments.
    # Use the generic solver when even the largest squared field distance
    # would amplify a few dozen modal roundoffs above the span tolerance.
    overlap = np.trace(products.real, axis1=1, axis2=3)
    energy = overlap.diagonal()
    distance = energy[:, None] + energy - overlap - overlap.T
    floor = 32 * np.finfo(np.float64).eps * condition**2 * np.max(energy) / 1e-9
    return bool(np.max(distance) < floor)


def _separated_modes(
    generator: _ComplexArray,
) -> tuple[_ComplexArray, _ComplexArray, _ComplexArray, float] | None:
    if not np.isfinite(generator).all():
        return None
    try:
        values, vectors = np.linalg.eig(generator)
        eigenvalues = np.asarray(values, dtype=np.complex128)
        basis = np.asarray(vectors, dtype=np.complex128)
        condition = float(np.max(np.linalg.cond(basis)))
        # Nearly defective generators amplify the moment errors on both axes.
        if not np.isfinite(condition) or condition > 32 or np.any(eigenvalues.real > 0):
            return None
        inverse = np.asarray(np.linalg.inv(basis), dtype=np.complex128)
        return eigenvalues, basis, inverse, condition
    except np.linalg.LinAlgError:
        return None


def _driven_products(
    modes: _ComplexArray,
    forcing: _ComplexArray,
    rates: _ComplexArray,
    exponent: _ComplexArray,
    condition: float,
) -> _ComplexArray | None:
    """Average (s + d exp(λ t)) times the conjugate of every other mode."""
    if np.any(rates == 0):
        return None
    steady = -forcing / rates
    z = exponent.ravel()
    d = (modes - steady).ravel()
    s = steady.ravel()
    cross = np.outer(d * _exp_mean(z), s.conj())
    mean = _transient_products(d, z) + cross + cross.conj().T + np.outer(s, s.conj())
    # Near resonance or for short ring-up, large steady and transient terms
    # can cancel. Allow only modest cancellation at the moment scale, keeping
    # margin for the subsequent basis transform.
    if np.max(np.abs(s)) > (64 / condition) * np.sqrt(np.max(np.abs(mean))):
        return None
    return mean


def _transient_products(d: _ComplexArray, z: _ComplexArray) -> _ComplexArray:
    return np.outer(d, d.conj()) * _exp_mean(z[:, None] + z.conj())


def _exp_mean(z: _ComplexArray) -> _ComplexArray:
    """Compute expm1(z)/z with its analytic continuation at zero."""
    small = np.abs(z) < 1e-4
    mean = np.empty_like(z)
    np.divide(np.expm1(z), z, out=mean, where=~small)
    t = z[small]
    mean[small] = 1 + t * (1 / 2 + t * (1 / 6 + t / 24))
    return mean
