"""Detailed-balance waits and their derivatives in readout-chain fit coordinates."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm
from scipy.special import softmax

from ._readout_chain_gmm import Box, Real
from ._readout_chain_model import ReadoutParameters

RATE_CAP = 10.0  # inverse µs
PROBABILITY_FLOOR = 1e-12
LOG_ODDS_FLOOR = float(np.log(PROBABILITY_FLOOR))


def wait_start(population: Real, longest_wait: float) -> tuple[Real, Box]:
    """Seed thermal log ratios and pair-rate fractions from populations and max wait in µs."""
    states = population.size
    p = np.maximum(population, PROBABILITY_FLOOR)
    n_rates = states * (states - 1) // 2
    return (
        np.r_[np.log(p[1:] / p[0]), np.full(n_rates, (1 / RATE_CAP) / longest_wait)],
        (
            np.r_[
                np.full(states - 1, LOG_ODDS_FLOOR), np.full(n_rates, PROBABILITY_FLOOR)
            ],
            np.r_[np.full(states - 1, -LOG_ODDS_FLOOR), np.ones(n_rates)],
        ),
    )


@dataclass(frozen=True)
class WaitDynamics:
    """Thermal populations and row generator, with derivatives in the wait tail."""

    p: Real
    q: Real
    dp: Real
    dq: Real

    def spectrum(self) -> tuple[Real, Real, Real]:
        """Return ascending rates (nonpositive eigenvalues), eigenvectors and IQ-independent similarity transform."""
        root = np.sqrt(self.p)
        similarity = root[:, None] / root[None, :]
        eigenvalues, vectors = np.linalg.eigh(self.q * similarity)
        eigenvalues[-1] = 0.0  # Detailed balance guarantees a stationary mode.
        return eigenvalues, vectors, similarity

    def transitions(self, waits: Real) -> Real:
        """Return exp(Qτ) at each wait in µs."""
        # Reconstructing the exponential from eigenvectors loses nonnegativity
        # near zero waits or a weakly coupled state.
        return np.asarray(expm(waits[:, None, None] * self.q), dtype=np.float64)

    def transition_jacobian(self, waits: Real) -> Real:
        """Differentiate exp(Qτ); divided differences are continuous at tied rates."""
        rates, vectors, similarity = self.spectrum()
        t = waits[:, None, None]
        fastest = np.minimum(rates[:, None], rates)
        slowest = np.maximum(rates[:, None], rates)
        difference = t * (fastest - slowest)
        divided = np.divide(
            np.expm1(difference),
            difference,
            out=np.ones_like(difference),
            where=difference != 0,
        )
        frechet = t * np.exp(t * slowest) * divided
        directions = vectors.T @ (self.dq * similarity) @ vectors
        directions[:, -1, -1] = 0.0  # The stationary eigenvalue has zero derivative.
        return (vectors @ (directions[:, None] * frechet) @ vectors.T) / similarity


def decode_wait(x: Real, states: int) -> WaitDynamics:
    """Decode n−1 population log ratios followed by the pairwise rate fractions."""
    logit_dirs = np.eye(states)[:, 1:]
    p = softmax(np.r_[0.0, x[: states - 1]])
    left, right = np.triu_indices(states, k=1)
    fractions = x[-left.size :]
    dp = np.zeros((states - 1 + left.size, states))
    dp[: states - 1] = (p[:, None] * (logit_dirs - p[1:])).T
    q = np.zeros((states, states))
    dq = np.zeros((dp.shape[0], states, states))
    pair = np.arange(left.size) + states - 1
    for i, j in ((left, right), (right, left)):
        to_j = p[j] / (p[i] + p[j])
        q[i, j] = RATE_CAP * fractions * to_j
        dq[pair, i, j] = RATE_CAP * to_j
        dq[: states - 1, i, j] = (
            (logit_dirs[j] - logit_dirs[i]) * (q[i, j] * p[i] / (p[i] + p[j]))[:, None]
        ).T
    diagonal = np.arange(states)
    q[diagonal, diagonal] = -q.sum(axis=-1)
    dq[:, diagonal, diagonal] = -dq.sum(axis=-1)
    return WaitDynamics(p, q, dp, dq)


def coherence_wait_start(population: Real, longest_us: float) -> tuple[Real, Box]:
    """Seed the three-state coherent wait in g/e/f order with g:e fixed at 3:1.

    Return the f/g log ratio and g↔e, g↔f, e↔f rate fractions, with T1's
    bounds in those coordinates. population is the longest-point stationary
    distribution; longest_us is the strictly positive longest delay in µs.
    """
    g, e = 0.75 * population[:2].sum(), 0.25 * population[:2].sum()
    start, (lo, hi) = wait_start(np.array([g, e, population[2]]), longest_us)
    return start[1:], (lo[1:], hi[1:])


def decode_coherence_wait(x: Real) -> WaitDynamics:
    """Decode the four coherent-wait parameters with fixed 3:1 g:e equilibrium.

    Pass the f/g log ratio and g↔e, g↔f, e↔f rate fractions. The returned
    derivatives use these four free coordinates, omitting the fixed ratio.
    """
    full = decode_wait(np.r_[np.log(1 / 3), x], 3)
    return WaitDynamics(full.p, full.q, full.dp[1:], full.dq[1:])


def coherence_loss_rate(wait: WaitDynamics) -> float:
    """Return half the sum of the g and e escape rates, in inverse µs."""
    return -0.5 * float(np.trace(wait.q[:2, :2]))


def population_mode_order(
    readout: ReadoutParameters, p: Real, vectors: Real, similarity: Real
) -> tuple[NDArray[np.intp], Real]:
    """Return nonstationary mode indices and shares in descending absolute amplitude.

    Use the final aligned readout, the same one used in the fit report. One
    ordering keeps each lifetime name, its share, and the plotted mode linked
    to the same population-correlation amplitude.
    """
    read = expm(readout.generator) @ readout.flip
    s0 = p @ read @ read
    covariance = np.diag(s0) - np.outer(s0, s0)
    amplitudes = np.abs(np.diag(vectors.T @ (covariance * similarity) @ vectors)[:-1])
    order = np.argsort(-amplitudes, kind="stable")
    return order, amplitudes[order] / amplitudes.sum()
