"""Stationary Gaussian-emission model for a wait followed by two readouts."""

import numpy as np
from numpy.typing import NDArray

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
