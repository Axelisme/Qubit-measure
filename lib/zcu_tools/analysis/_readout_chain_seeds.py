"""Data-derived IQ, rate and population seeds for the N90 cold start."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._readout_chain_iq import across_wait_projection, pair_iq_moments
from ._readout_chain_parameters import parameter_vector, physical_parameters
from .readout_chain_fit import ReadoutChainBounds, ReadoutChainSweep, whiten_n90
from .readout_chain_model import ReadoutChainParams, expected_n90

F_INFLOWS = np.array([9, 11, 15, 17])
_F_PARAMETERS = np.array([4, 5, 7, 9, 11, 12, 13, 15, 17, 18, 19, 22, 23])


@dataclass(frozen=True)
class ColdSeeds:
    """Initial model and two-/three-state boxes inferred from one N90 sweep."""

    start: ReadoutChainParams
    two_state: ReadoutChainBounds
    three_state: ReadoutChainBounds
    f_defaults: NDArray[np.float64]

    def with_f_defaults(self, parameters: ReadoutChainParams) -> ReadoutChainParams:
        """Restore the seed's neutral f parameters before the score or B fit."""
        vector = parameter_vector(parameters)
        vector[_F_PARAMETERS] = self.f_defaults
        return physical_parameters(vector)


@dataclass(frozen=True)
class _Features:
    mean: NDArray[np.float64]
    axis: NDArray[np.float64]
    sigma: float
    signal: float
    retention: float
    decay_rate: float
    center_radius: float


def _profile_rate(
    covariance: NDArray[np.float64],
    waits: NDArray[np.float64],
    counts: NDArray[np.integer],
) -> float:
    """Fit an exponential with a nonnegative amplitude and a weighted 65-cell rate grid."""
    taus = waits - waits.min()
    span = float(taus.max())
    step = float(np.min(np.diff(np.unique(waits))))
    lower, upper = 0.05 / span, min(10.0, 8.0 / step)
    mid = float(np.clip(1.0 / np.sqrt(step * span), lower, upper))
    rates = np.geomspace(lower, upper, 65)
    basis = np.exp(-rates[:, None] * taus[None, :])
    gain = np.maximum(basis @ (counts * covariance), 0.0) ** 2 / (basis**2 @ counts)
    peak = float(gain.max())
    tiny = np.finfo(np.float64)
    if peak <= 1e-12 * max(float(counts @ covariance**2), tiny.tiny):
        return mid
    tied = rates[peak - gain <= 8 * tiny.eps * peak]
    return float(tied[np.argmin(abs(np.log(tied / mid)))])


def _features(sweep: ReadoutChainSweep) -> _Features:
    iq = pair_iq_moments(sweep.n90_means)
    axis, covariance = across_wait_projection(iq)
    variance = iq.variance[-1]
    trace = float(np.trace(variance))
    if trace <= 0.0:
        raise ValueError("The final wait must have positive IQ variance.")
    noise = max(float(np.linalg.eigvalsh(variance)[0]), 1e-6 * trace)
    signal = float(axis @ variance @ axis) - noise
    if signal <= 1e-6 * trace:
        signal = 0.1 * 0.9 * noise
    retention = float(np.clip((axis @ iq.within[-1] @ axis) / signal, 0.0, 1.0))
    rate = _profile_rate(covariance, sweep.waits_us, sweep.cycle_counts)
    return _Features(
        iq.mean[-1], axis, np.sqrt(noise), signal, retention, rate, 4 * np.sqrt(trace)
    )


def _population_seed(features: _Features, p: float, sign: int) -> NDArray[np.float64]:
    """Turn a trial thermal population and axis orientation into a model seed."""
    displacement = sign * features.axis * np.sqrt(features.signal / (p * (1 - p)))
    g = features.mean - p * displacement
    e = g + displacement
    f = e + displacement
    loss = max(1 - features.retention, 1e-4)
    ge, eg = loss * p, loss * (1 - p)
    rate = features.decay_rate
    return np.array(
        [
            *g,
            *e,
            *f,
            features.sigma,
            features.sigma,
            0.7 * ge,
            0.0,
            0.7 * eg,
            0.0,
            0.02,
            0.02,
            0.3 * ge,
            0.0,
            0.3 * eg,
            0.0,
            1e-3,
            1e-3,
            p * rate,
            (1 - p) * rate,
            rate,
            rate,
        ]
    )


def _box(features: _Features) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    lower = np.r_[
        np.tile(features.mean - features.center_radius, 3),
        np.full(2, 0.1 * features.sigma),
        np.zeros(16),
    ]
    upper = np.r_[
        np.tile(features.mean + features.center_radius, 3),
        np.full(2, 3 * features.sigma),
        np.full(6, 5.0),
        np.full(6, 0.45),
        5.0,
        5.0,
        1.0,
        1.0,
    ]
    return lower, upper


def initial_seeds(
    sweep: ReadoutChainSweep, checkpoint: Callable[[], None]
) -> ColdSeeds:
    """Choose the lowest common-residual seed across 14 populations and both signs."""
    features = _features(sweep)
    checkpoint()
    lower, upper = _box(features)
    scan_reference = physical_parameters(
        np.clip(_population_seed(features, 0.1, 1), lower, upper)
    )
    weights = whiten_n90(sweep, scan_reference)

    def cost(candidate: NDArray[np.float64]) -> float:
        checkpoint()
        residual = sweep.n90_means - expected_n90(
            sweep.waits_us, physical_parameters(candidate)
        )
        return float(np.sum((weights @ residual[..., None]) ** 2))

    seeds = (
        np.clip(_population_seed(features, p, sign), lower, upper)
        for p in np.geomspace(0.005, 0.45, 14)
        for sign in (1, -1)
    )
    best = min(seeds, key=cost)
    three = ReadoutChainBounds(physical_parameters(lower), physical_parameters(upper))
    # A's f parameters are fixed at zero. The score and B reuse the neutral defaults.
    defaults = best[_F_PARAMETERS]
    lower[_F_PARAMETERS] = upper[_F_PARAMETERS] = best[_F_PARAMETERS] = 0.0
    two = ReadoutChainBounds(physical_parameters(lower), physical_parameters(upper))
    return ColdSeeds(physical_parameters(best), two, three, defaults)
