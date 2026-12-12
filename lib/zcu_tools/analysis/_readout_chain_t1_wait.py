"""Detailed-balance waits and their derivatives in the T1 fit coordinates."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.linalg import expm
from scipy.special import logsumexp, softmax

from ._readout_chain_gmm import Real
from ._readout_chain_model import ReadoutParameters

RATE_CAP = 10.0  # inverse µs
PROBABILITY_FLOOR = 1e-12
LOG_ODDS_FLOOR = float(np.log(PROBABILITY_FLOOR))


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


def _logits(x: Real, states: Literal[2, 3]) -> Real:
    start = 2 * states**2
    return np.r_[0.0, x[start : start + states - 1]]


def population_log_odds(x: Real, states: Literal[2, 3], index: int) -> float:
    """Return log(p_i / (1 - p_i)) without subtracting p_i from one."""
    logits = _logits(x, states)
    return float(logits[index] - logsumexp(np.delete(logits, index)))


def population_search_end(
    x: Real, direction: Literal[-1, 1], *, states: Literal[2, 3], index: int
) -> bool:
    """Use the log-odds box face for the unattainable physical bounds 0 and 1.

    The target vanishes relative to any other state at the lower face. At the
    upper edge every other state must vanish relative to the target.
    """
    logits = _logits(x, states)
    relative = logits[index] - np.delete(logits, index)
    if direction == -1:
        return bool(np.any(relative <= LOG_ODDS_FLOOR))
    return bool(np.all(relative >= -LOG_ODDS_FLOOR))


def population_log_odds_gradient(x: Real, states: Literal[2, 3], index: int) -> Real:
    """Differentiate the log odds of a fixed population component."""
    logits = _logits(x, states)
    rest = np.arange(states) != index
    gradient = np.zeros(states)
    gradient[index] = 1
    gradient[rest] = -softmax(logits[rest])
    out = np.zeros_like(x)
    start = 2 * states**2
    out[start : start + states - 1] = gradient[1:]
    return out


def decode_wait(x: Real, states: Literal[2, 3]) -> WaitDynamics:
    """Decode the trailing population log odds and pairwise relaxation fractions."""
    logit_dirs = np.eye(states)[:, 1:]
    p = softmax(_logits(x, states))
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


def population_mode_order(
    readout: ReadoutParameters, p: Real, vectors: Real, similarity: Real
) -> tuple[int, int, float]:
    """Order the two nonstationary branches by absolute population-correlation amplitude."""
    read = expm(readout.generator) @ readout.flip
    s0 = p @ read @ read
    covariance = np.diag(s0) - np.outer(s0, s0)
    amplitudes = np.abs(np.diag(vectors.T @ (covariance * similarity) @ vectors)[:2])
    primary = int(np.argmax(amplitudes))
    secondary = 1 - primary
    return primary, secondary, float(amplitudes[secondary] / amplitudes.sum())
