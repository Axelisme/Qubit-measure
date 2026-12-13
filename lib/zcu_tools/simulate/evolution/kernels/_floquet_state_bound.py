"""Finite-Fourier, density-dependent k=0 omission bound for modal playback."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._floquet_k0 import first_factors, rotation
from ._floquet_state_model import (
    PROBE_SIGNS,
    SLOW_RATE,
    BathActions,
    Complex,
    Real,
    StateModel,
    commutator_norm,
    hs_bound,
    trace_norm,
)

_PATH_STEPS = 100


def _commutator(hamiltonians: Complex, density: Complex) -> Complex:
    return -2j * np.pi * (hamiltonians @ density - density @ hamiltonians)


@dataclass(frozen=True)
class _Probe:
    """One row's probe terms and uniform induced-norm caps."""

    harmonics: NDArray[np.int64]
    angular: Real
    theta: float
    kick: Complex
    retained: Complex
    omitted: Complex
    defect: Complex
    kick_norm: float
    retained_norm: float
    omitted_norm: float
    defect_norm: float
    tail: float

    def at(self, stark_phase: float, time: float) -> Complex:
        phases = np.exp(
            1j
            * (
                self.harmonics[:, None] * stark_phase
                + PROBE_SIGNS * self.theta
                + self.angular * time
            )
        )
        return np.einsum("ks,ksij->ij", phases, self.kick)


def _probe(model: StateModel, row: Real, strength: float) -> _Probe:
    _, _, _, frequency, gain, theta, port = row
    hamiltonians = gain * model.harmonics.probes[:, int(port)]
    harmonics = model.harmonics.harmonics
    norms = model.harmonics.probe_norms[:, int(port)]
    keep = (harmonics != 0) & (norms.sum(axis=1) > 1e-7)
    tail = float(abs(gain) * norms[(harmonics != 0) & ~keep].sum())
    omitted = hamiltonians[keep]
    # Stark phase advances separately when evaluating the kick endpoints.
    angular = 2 * np.pi * frequency * PROBE_SIGNS
    total_angular = 2 * np.pi * harmonics[keep, None] * model.frequency + angular
    energies = model.energies
    gaps = 2 * np.pi * (energies[:, None] - energies[None, :])
    divisor = 1j * (total_angular[:, :, None, None] + gaps)
    kick = np.divide(
        omitted, divisor, out=np.zeros_like(omitted), where=np.abs(divisor) > model.gap
    )
    defect = omitted - divisor * kick
    return _Probe(
        harmonics[keep],
        angular,
        float(theta),
        kick,
        hamiltonians[0],
        omitted,
        defect,
        float(commutator_norm(kick).sum()),
        float(4 * np.pi * abs(gain) * strength),
        tail + float(commutator_norm(omitted).sum()),
        tail + float(commutator_norm(defect).sum()),
        tail,
    )


def _action(operators: Complex, density: Complex) -> float:
    return float(np.linalg.svd(_commutator(operators, density), compute_uv=False).sum())


@dataclass(frozen=True)
class _Rates:
    """Uniform bounds for the probe residual, bath cross terms and probe products."""

    defect: float
    bath: float
    probe: float

    @property
    def total(self) -> float:
        return self.defect + self.bath + self.probe


def _uniform_rates(model: StateModel, probe: _Probe) -> _Rates:
    b0, b, q = model.zero_norm, model.bath_norm, model.kick.norm
    x, p, v = probe.kick_norm, probe.retained_norm, probe.omitted_norm
    return _Rates(
        probe.defect_norm, (2 * b0 + b) * x + 2 * p * q + q * v, (2 * p + v) * x
    )


def _path_probe_rate(
    model: StateModel,
    probe: _Probe,
    path: "InitialPath",
    path_bounds: "_PathBounds",
    uniform: _Rates,
) -> float:
    rho, scale = path.density, path.scale
    drift, q_action = path_bounds.drift, path_bounds.kick
    q, b0 = model.kick.norm, model.zero_norm
    x, p, v = probe.kick_norm, probe.retained_norm, probe.omitted_norm
    x_r = _commutator(probe.kick, rho).reshape(-1, rho.size)
    x_action = min(x * scale, float(trace_norm(x_r, len(rho)).sum()) + x * drift)
    retained = min(p * scale, _action(probe.retained, rho) + p * drift)
    omitted = min(
        v * scale, _action(probe.omitted, rho) + probe.tail * scale + v * drift
    )
    defect = _action(probe.defect, rho) + probe.tail * scale + uniform.defect * drift
    bx = float(trace_norm(x_r @ model.bath_zero.T, len(rho)).sum()) + b0 * x * drift
    bath = b0 + model.bath_norm
    xb = x * min(bath * scale, path.bath_action + bath * drift)
    cross = bx + xb + p * q_action + q * (retained + omitted)
    products = p * x_action + x * (retained + omitted)
    return (
        min(defect, uniform.defect * scale)
        + min(cross, uniform.bath * scale)
        + min(products, uniform.probe * scale)
    )


def _envelope(
    series: BathActions, lam: Complex, u: Complex, duration: float, size: int
) -> tuple[float, float]:
    """Return the zero-order action integral and supremum over [0, duration]."""
    slow = np.abs(lam.imag) <= SLOW_RATE
    growth = np.exp(duration * np.maximum(lam.real, 0.0))
    step = duration / _PATH_STEPS
    times = np.linspace(0, duration, _PATH_STEPS + 1)
    trajectory = np.exp(times[:, None] * lam[slow]) * u[slow]
    samples = trace_norm(trajectory @ series.slow_actions, size).sum(axis=0)
    weighted = series.modal_norms * abs(u) * growth
    padding = weighted[~slow].sum() + step**2 / 8 * (
        weighted[slow] @ abs(lam[slow]) ** 2
    )
    trapezoid = step * (samples[1:-1].sum() + (samples[0] + samples[-1]) / 2)
    return float(trapezoid + duration * padding), float(samples.max() + padding)


@dataclass(frozen=True)
class InitialPath:
    """Input-dependent, probe-independent zero-order path for one duration and start phase.

    density is the rotated (M,M) input, modes its inverse-eigenbasis coordinates,
    scale bounds its exact trace norm, and initial_error covers the Fourier
    rotation versus its polar factor. free_error bounds the zero-order path's
    deviation from exact free propagation. drift bounds the numerical free path's
    displacement from density. bath_action bounds (B0+B) on density. kick and
    defect are the zero-order kick supremum and defect integral, respectively.
    """

    density: Complex
    modes: Complex
    scale: float
    initial_error: float
    free_error: float
    drift: float
    bath_action: float
    kick: float
    defect: float


def initial_path(
    model: StateModel, duration: float, phase: float, density: Complex
) -> InitialPath:
    """Prepare the zero-order path for a density in the row's lab basis.

    Duration is positive ns and phase is the Stark start angle in radians.
    The returned path covers this input, duration and frame only.
    """
    lam, modes, inverse, coefficients, harmonics, _ = model.modal
    size = len(density)
    start = rotation(coefficients, harmonics, phase)
    left, _, right = np.linalg.svd(start)
    scale = max(1.0, float(trace_norm(density.ravel(), size)))
    initial_error = scale * float(
        np.linalg.norm(left @ right - start, 2) * (1 + np.linalg.norm(start, 2))
    )
    rho = start.conj().T @ density @ start
    u = inverse @ rho.ravel()
    growth = np.exp(duration * np.maximum(lam.real, 0.0))
    reconstruction = float(trace_norm(modes @ u - rho.ravel(), size))
    free_error = (
        initial_error
        + reconstruction
        + duration * float(model.residuals @ (abs(u) * growth))
    )
    drift = reconstruction + float(
        model.mode_norms
        @ (abs(u) * np.minimum(1 + growth, duration * abs(lam) * growth))
    )
    bath_action = float(
        trace_norm(model.bath @ rho.ravel(), size).sum()
    ) + model.bath_tail * float(trace_norm(rho.ravel(), size))
    # Endpoint kick errors need a supremum; the accumulated defect needs an integral.
    _, kick = _envelope(model.kick, lam, u, duration, size)
    defect, _ = _envelope(model.defect, lam, u, duration, size)
    return InitialPath(
        rho, u, scale, initial_error, free_error, drift, bath_action, kick, defect
    )


@dataclass(frozen=True)
class _PathBounds:
    """First-order endpoint, plus uniform error/action and integrated defect bounds."""

    endpoint: Complex
    error: float
    drift: float
    kick: float
    defect: float


def _path_bounds(
    model: StateModel, row: Real, path: InitialPath, probe: _Probe, convergence: float
) -> _PathBounds:
    lam, modes, _, _, _, couplings = model.modal
    duration, _, _, frequency, gain, theta, port = row
    omega = 2 * np.pi * frequency
    # The carrier exponentials are only needed for second-order playback.
    factors, exponentials, _ = first_factors(lam, duration, omega)
    coupling = gain * couplings[int(port)]
    phases = np.exp(1j * PROBE_SIGNS * theta)
    first = np.einsum(
        "s,sij,sij,j->i", phases, factors, coupling, path.modes, optimize=True
    )
    separation = np.abs(
        lam[None, None, :]
        + 1j * PROBE_SIGNS[:, None, None] * omega
        - lam[None, :, None]
    )
    cap = np.divide(
        2.0,
        separation,
        out=np.full_like(separation, duration),
        where=separation > 2 / duration,
    )
    cap = np.exp(duration * max(0.0, float(lam.real.max()))) * (
        np.sum(abs(coupling) * cap, axis=0) @ abs(path.modes)
    )
    first_action = float(model.mode_norms @ cap)
    v = probe.retained_norm * duration
    first_error = duration * float(model.residuals @ cap) + v * (
        model.modal_init * (path.scale + path.free_error) + path.free_error
    )
    remainder = min(path.scale * v**2 / 2, v * (first_action + first_error))
    error = path.free_error + first_error + remainder + convergence
    return _PathBounds(
        (modes @ (exponentials * path.modes + first)).reshape(path.density.shape),
        error,
        path.drift + first_action + error,
        path.kick + float(model.kick.modal_norms @ cap) + model.kick.norm * error,
        path.defect
        + duration
        * (float(model.defect.modal_norms @ cap) + model.defect.norm * error),
    )


def _endpoint_action(kick: Complex, probe: Complex, density: Complex) -> float:
    action = kick @ density.ravel() + _commutator(probe, density).ravel()
    return float(trace_norm(action, len(density)))


def omission_bound(
    model: StateModel, row: Real, path: InitialPath, strength: float, convergence: float
) -> float:
    """Bound k=0 omission plus convergence/frame charges for this known input.

    Row follows the Float64 k=0 playback parameter order; strength is the
    unit-gain probe norm, convergence already includes the frame charge. Returns
    infinity if the self-consistent kick bound cannot close. Numerical failures
    propagate. The caller checks the separate second-order Dyson remainder.
    """
    duration, phase, end_phase = row[:3]
    probe = _probe(model, row, strength)
    k = model.kick.norm + probe.kick_norm
    if k >= 1:
        return np.inf
    rates = _uniform_rates(model, probe)
    exponent = (
        duration * (model.defect.norm + model.defect_tail + rates.total) / (1 - k)
    )
    if exponent > 700:
        return np.inf
    bounds = _path_bounds(model, row, path, probe, convergence)
    # These action bounds apply to the contractive retained path, not the unknown full path.
    start = _endpoint_action(
        model.kick.at_phase(phase), probe.at(phase, 0.0), path.density
    )
    end_kick = model.kick.at_phase(end_phase)
    end_probe = probe.at(end_phase, duration)
    end = _endpoint_action(end_kick, end_probe, bounds.endpoint)
    end_norm = min(model.kick.norm, float(hs_bound(end_kick, len(path.density)))) + min(
        probe.kick_norm, float(commutator_norm(end_probe))
    )
    action_bounds = _PathBounds(
        bounds.endpoint,
        bounds.error,
        bounds.drift,
        min(model.kick.norm * path.scale, bounds.kick),
        bounds.defect,
    )
    integral = bounds.defect + duration * (
        model.defect_tail * path.scale
        + _path_probe_rate(model, probe, path, action_bounds, rates)
    )
    uniform = (
        start
        + k * path.initial_error
        + action_bounds.kick
        + probe.kick_norm * path.scale
        + integral
    )
    scaled = uniform / (1 - k)
    feedback = end_norm * scaled * np.exp(exponent) + uniform * np.expm1(exponent)
    return float(
        start
        + end
        + k * (path.initial_error + bounds.error)
        + integral
        + feedback
        + convergence
    )
