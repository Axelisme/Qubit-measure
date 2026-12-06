"""Stationary Gaussian-emission model for a wait followed by two readouts."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._readout_chain_emission import emission_moments
from ._readout_chain_parameters import (
    ReadoutChainParams as ReadoutChainParams,
)
from ._readout_chain_parameters import (
    WaitRates as WaitRates,
)
from ._readout_chain_parameters import (
    model_means,
    parameter_vector,
    validate_parameters,
    validate_waits,
    wait_generator,
)


def t1_from_wait_rates(wait_rates: WaitRates) -> float:
    """Return the lifetime in μs of the population mode supported on g and e.

    The f decay is not used, even if it is slower than the g/e mode. Return
    infinity when both g/e rates are zero. Nonfinite or negative rates raise
    ValueError.
    """
    rates = np.array([wait_rates.ge, wait_rates.eg, wait_rates.fg, wait_rates.fe])
    if not np.isfinite(rates).all() or np.any(rates < 0.0):
        raise ValueError("Wait rates must be finite and nonnegative.")
    # The wait generator leaves the zero-sum g/e subspace invariant. This
    # exact left eigenvector also selects the mode at an eigenvalue crossing.
    mode = np.array([-1.0, 1.0, 0.0])
    decay = -float((mode @ wait_generator(rates)) @ mode) / float(mode @ mode)
    return 1.0 / decay if decay > 0.0 else np.inf


def expected_n90(
    waits_us: NDArray[np.float64], parameters: ReadoutChainParams
) -> NDArray[np.float64]:
    """Return float64 model means of shape (points, 90) in N90 order.

    Pass a nonempty one-dimensional array of finite, nonnegative waits in μs.
    Each point is a stationary continuous chain of eight wait/double-readout
    blocks per cycle, without extra preparation. If f cannot be reached
    from g or e, use the stationary g/e distribution. Invalid waits or parameters
    raise ValueError; an unsolvable stationary system raises LinAlgError.
    """
    validate_waits(waits_us)
    vector = parameter_vector(parameters)
    validate_parameters(vector)
    return model_means(waits_us, vector).real


@dataclass(frozen=True)
class FModeShare:
    """The f wait mode's decay time and its share of the population correlation.

    f_decay_time_us is 1/(Γ_fg + Γ_fe) in μs. share lies in [0, 1]: the f
    mode's part of the excess probability that the true state after a wait
    equals the state before it, |a_f| / (|a_ge| + |a_f|). It is zero when the
    state at the start of the wait does not vary.
    """

    f_decay_time_us: float
    share: float


def f_mode_share(parameters: ReadoutChainParams) -> FModeShare | None:
    """Split the same-state population correlation between the two wait modes.

    The state at the start of a wait is taken in the long-wait limit: a
    thermal g/e qubit read twice, with the readout jumps of parameters. Its
    one-hot covariance Σ₀ turns the wait propagation into the correlation
    tr(Σ₀·exp(Qτ)) = a_ge·exp(-(Γ_ge + Γ_eg)τ) + a_f·exp(-(Γ_fg + Γ_fe)τ).
    IQ centers and widths do not enter. Return None when the two decays
    cannot be separated: either decay rate is zero or the two are equal.
    Invalid parameters raise ValueError.
    """
    vector = parameter_vector(parameters)
    validate_parameters(vector)
    rates = parameters.wait_rates
    ge_decay, f_decay = rates.ge + rates.eg, rates.fg + rates.fe
    if ge_decay == 0.0 or f_decay == 0.0 or ge_decay == f_decay:
        return None
    read = emission_moments(vector[:20], 0)[0]
    start = np.array([rates.eg, rates.ge, 0.0]) / ge_decay @ read @ read
    covariance = np.diag(start) - np.outer(start, start)
    # The left f eigenvector (x, y, 1) of the row generator says how decaying
    # f feeds g and e; its right eigenvector is f alone, since the wait never
    # excites f.
    generator = wait_generator(vector[20:])
    feed = np.linalg.solve(
        generator[:2, :2].T + f_decay * np.eye(2), -generator[2, :2]
    )
    f_amplitude = float(np.append(feed, 1.0) @ covariance[:, 2])
    # Σ₀ sums to zero along each row, so the stationary mode drops out and
    # the trace is shared by the two decaying modes only.
    ge_amplitude = float(np.trace(covariance)) - f_amplitude
    total = abs(ge_amplitude) + abs(f_amplitude)
    share = abs(f_amplitude) / total if total > 0.0 else 0.0
    return FModeShare(f_decay_time_us=1.0 / f_decay, share=share)
