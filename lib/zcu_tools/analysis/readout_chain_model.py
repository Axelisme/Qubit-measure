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
    wait_transfers,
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
    if not _separable(rates):
        return None
    read = emission_moments(vector[:20], 0)[0]
    thermal = np.array([rates.eg, rates.ge, 0.0]) / (rates.ge + rates.eg)
    start = thermal @ read @ read
    covariance = np.diag(start) - np.outer(start, start)
    f_amplitude = float(_f_left_vector(rates) @ covariance[:, 2])
    # Σ₀ sums to zero along each row, so the stationary mode drops out and
    # the trace is shared by the two decaying modes only.
    ge_amplitude = float(np.trace(covariance)) - f_amplitude
    total = abs(ge_amplitude) + abs(f_amplitude)
    share = abs(f_amplitude) / total if total > 0.0 else 0.0
    return FModeShare(f_decay_time_us=1.0 / (rates.fg + rates.fe), share=share)


@dataclass(frozen=True)
class WaitModeAmplitudes:
    """Amplitudes of the relaxed-start read-pair correlation on one IQ axis.

    relaxed_start_correlation equals ge·exp(-(Γ_ge + Γ_eg)τ) +
    f·exp(-(Γ_fg + Γ_fe)τ). The model r(τ) of expected_n90 approaches the
    same sum once the wait is long enough for the qubit to relax between
    pairs of reads. Both are unitless and may be negative.
    """

    ge: float
    f: float


def relaxed_start_correlation(
    waits_us: NDArray[np.float64],
    parameters: ReadoutChainParams,
    axis: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the model read-pair correlation for waits from a relaxed start.

    Each wait starts from a thermal g/e qubit read twice, the long-wait
    reference of f_mode_share, instead of the state the previous reads left
    as in expected_n90. The result is the across-wait covariance on the unit
    IQ direction axis (I, Q), divided by the mean variance of a pair's first
    and second reads from a thermal qubit, with shape (waits,). It equals
    ge·exp(-(Γ_ge + Γ_eg)τ) + f·exp(-(Γ_fg + Γ_fe)τ) with the amplitudes of
    wait_mode_amplitudes; the f term is absent when the reads never reach f.
    Pass finite, nonnegative waits in μs. Raise ValueError for invalid
    inputs or when Γ_ge + Γ_eg is zero, which leaves no thermal state.
    """
    validate_waits(waits_us)
    start = _relaxed_start(parameters, axis)
    transfers = wait_transfers(waits_us, parameter_vector(parameters)).real
    return start.centered @ transfers @ start.read_mean / start.variance


def wait_mode_amplitudes(
    parameters: ReadoutChainParams, axis: NDArray[np.float64]
) -> WaitModeAmplitudes:
    """Return the IQ-axis amplitudes of relaxed_start_correlation by wait mode.

    Pass a unit IQ direction (I, Q), as used for r(τ). Raise ValueError for
    invalid parameters or when the decays are not separable: either decay
    rate is zero or the two are equal.
    """
    rates = parameters.wait_rates
    if not _separable(rates):
        raise ValueError("The g/e and f wait decays are not separable.")
    start = _relaxed_start(parameters, axis)
    f_projector = np.outer(np.array([0.0, 0.0, 1.0]), _f_left_vector(rates))
    ge_projector = np.eye(3) - np.outer(np.ones(3), start.thermal) - f_projector
    return WaitModeAmplitudes(
        ge=float(start.centered @ ge_projector @ start.read_mean / start.variance),
        f=float(start.centered @ f_projector @ start.read_mean / start.variance),
    )


@dataclass(frozen=True)
class _RelaxedStart:
    """Projected read moments for a wait that starts from a relaxed qubit.

    thermal is the g/e/f thermal row. centered is the second read's mean IQ
    jointly with the state it leaves for the wait, minus its product with
    that state's distribution. read_mean is the mean projected IQ of one read
    from each state. variance is the mean variance of a pair's first and
    second reads.
    """

    thermal: NDArray[np.float64]
    centered: NDArray[np.float64]
    read_mean: NDArray[np.float64]
    variance: float


def _relaxed_start(
    parameters: ReadoutChainParams, axis: NDArray[np.float64]
) -> _RelaxedStart:
    vector = parameter_vector(parameters)
    validate_parameters(vector)
    rates = parameters.wait_rates
    if rates.ge + rates.eg == 0.0:
        raise ValueError("A relaxed start needs a nonzero g/e wait rate.")
    moments = emission_moments(vector[:20], 2)
    read = moments[0]
    # Projected first and second IQ moments, indexed as in emission_moments.
    first = axis[0] * moments[1] + axis[1] * moments[2]
    second = (
        axis[0] ** 2 * moments[3]
        + 2 * axis[0] * axis[1] * moments[4]
        + axis[1] ** 2 * moments[5]
    )
    thermal = np.array([rates.eg, rates.ge, 0.0]) / (rates.ge + rates.eg)
    second_start = thermal @ read
    before = second_start @ read
    leaving = second_start @ first
    read_mean = first.sum(axis=1)
    read_square = second.sum(axis=1)
    variance = 0.5 * (
        thermal @ read_square
        - (thermal @ read_mean) ** 2
        + second_start @ read_square
        - (second_start @ read_mean) ** 2
    )
    return _RelaxedStart(
        thermal=thermal,
        centered=leaving - before * leaving.sum(),
        read_mean=read_mean,
        variance=float(variance),
    )


def _separable(rates: WaitRates) -> bool:
    ge_decay, f_decay = rates.ge + rates.eg, rates.fg + rates.fe
    return ge_decay != 0.0 and f_decay != 0.0 and ge_decay != f_decay


def _f_left_vector(rates: WaitRates) -> NDArray[np.float64]:
    """Return (x, y, 1), the left f eigenvector of the row wait generator.

    It says how decaying f feeds g and e. The right f eigenvector is f
    alone, since the wait never excites f.
    """
    generator = wait_generator(np.array([rates.ge, rates.eg, rates.fg, rates.fe]))
    f_decay = rates.fg + rates.fe
    feed = np.linalg.solve(generator[:2, :2].T + f_decay * np.eye(2), -generator[2, :2])
    return np.append(feed, 1.0)
