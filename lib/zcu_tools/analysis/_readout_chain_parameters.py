"""Parameter layout and wait propagation shared by the N90 numerical kernels."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from ._readout_chain_emission import NumericArray
from ._readout_chain_moments import mean_jacobian, means

type _SixTransitions = tuple[float, float, float, float, float, float]


@dataclass(frozen=True)
class WaitRates:
    """Nonnegative rates in μs⁻¹ for g→e, e→g, f→g and f→e.

    There is no g→f or e→f transition during the wait.
    """

    ge: float
    eg: float
    fg: float
    fe: float


@dataclass(frozen=True)
class ReadoutChainParams:
    """Parameters of the stationary readout chain, in the caller's g/e/f labels.

    g_iq, e_iq, f_iq are (I, Q) centers in the same units as the recorded IQ.
    ge_sigma is the positive per-axis width in those units for g/e and reads
    containing a jump. f_sigma is the positive width for f without a jump, or zero when f is not reached.
    during_readout contains nonnegative rates times the readout window length.
    after_readout contains nonnegative probabilities for jumps at the end of
    each readout; probabilities from a common source must sum to at most 1.
    Both tuples use (ge, gf, eg, ef, fg, fe) order. wait_rates gives the rates
    during the wait, which precedes each pair of readouts.
    """

    g_iq: tuple[float, float]
    e_iq: tuple[float, float]
    f_iq: tuple[float, float]
    ge_sigma: float
    f_sigma: float
    during_readout: _SixTransitions
    after_readout: _SixTransitions
    wait_rates: WaitRates


def validate_waits(waits_us: NDArray[np.float64]) -> None:
    """Check the shared nonempty, finite, nonnegative wait-vector contract."""
    if (
        waits_us.ndim != 1
        or waits_us.size == 0
        or not np.isfinite(waits_us).all()
        or np.any(waits_us < 0.0)
    ):
        raise ValueError(
            "Expected a nonempty vector of finite nonnegative waits in μs."
        )


def parameter_vector(parameters: ReadoutChainParams) -> NDArray[np.float64]:
    """Pack IQ coordinates, sigmas, readout jumps and finally the four wait rates."""
    rates = parameters.wait_rates
    return np.array(
        [
            *parameters.g_iq,
            *parameters.e_iq,
            *parameters.f_iq,
            parameters.ge_sigma,
            parameters.f_sigma,
            *parameters.during_readout,
            *parameters.after_readout,
            rates.ge,
            rates.eg,
            rates.fg,
            rates.fe,
        ],
        dtype=np.float64,
    )


def physical_parameters(vector: NDArray[np.float64]) -> ReadoutChainParams:
    """Unpack 24 named model parameters or parameter errors in packed order."""
    return ReadoutChainParams(
        g_iq=(float(vector[0]), float(vector[1])),
        e_iq=(float(vector[2]), float(vector[3])),
        f_iq=(float(vector[4]), float(vector[5])),
        ge_sigma=float(vector[6]),
        f_sigma=float(vector[7]),
        during_readout=_transition_tuple(vector[8:14]),
        after_readout=_transition_tuple(vector[14:20]),
        wait_rates=WaitRates(*(float(rate) for rate in vector[20:])),
    )


def _transition_tuple(values: NDArray[np.float64]) -> _SixTransitions:
    ge, gf, eg, ef, fg, fe = map(float, values)
    return ge, gf, eg, ef, fg, fe


def validate_parameters(vector: NDArray[np.float64]) -> None:
    """Reject nonphysical or nonfinite model parameters in packed order."""
    if not np.isfinite(vector).all() or vector.shape != (24,):
        raise ValueError("Expected finite readout-chain parameters.")
    f_reached = np.any(vector[[9, 11, 15, 17]] > 0.0)
    if vector[6] <= 0.0 or (f_reached and vector[7] == 0.0) or np.any(vector[7:] < 0.0):
        raise ValueError(
            "Widths of reachable states must be positive and transitions nonnegative."
        )
    if np.any(vector[14:20].reshape(3, 2).sum(axis=1) > 1.0):
        raise ValueError(
            "Post-readout probabilities from each state must sum to at most 1."
        )


def wait_generator(wait_rates: NumericArray) -> NumericArray:
    """Build the row generator from (ge, eg, fg, fe) in μs⁻¹."""
    ge, eg, fg, fe = wait_rates
    return np.array([[-ge, ge, 0.0], [eg, -eg, 0.0], [fg, fe, -(fg + fe)]])


def wait_transfers(waits_us: NDArray[np.float64], vector: NumericArray) -> NumericArray:
    """Exponentiate the wait generator once per waiting time."""
    return np.asarray(
        expm(waits_us[:, None, None] * wait_generator(vector[20:])), dtype=vector.dtype
    )


def model_means(waits_us: NDArray[np.float64], vector: NumericArray) -> NumericArray:
    """Evaluate (points, 90) means, allowing complex-step differentiation."""
    return means(vector[:20], wait_transfers(waits_us, vector))


def model_mean_jacobian(
    waits_us: NDArray[np.float64], vector: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Analytic N90 derivatives in (wait, statistic, packed parameter) order."""
    generator = waits_us[:, None, None] * wait_generator(vector[20:])
    # The upper-right block of exp([A, E; 0, A]) is the Fréchet derivative.
    augmented = np.zeros((4, len(waits_us), 6, 6))
    augmented[..., :3, :3] = generator.real
    augmented[..., 3:, 3:] = generator.real
    directions = np.stack([wait_generator(axis).real for axis in np.eye(4)])
    augmented[..., :3, 3:] = directions[:, None] * waits_us[:, None, None]
    d_wait = np.asarray(expm(augmented)[..., :3, 3:], dtype=np.float64)
    return np.moveaxis(
        mean_jacobian(vector[:20], wait_transfers(waits_us, vector).real, d_wait), 0, -1
    )
