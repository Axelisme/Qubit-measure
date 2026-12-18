"""Label readout-chain results and propagate fitted standard errors."""

import numpy as np
from numpy.typing import NDArray

from ._readout_chain_gmm import Real
from ._readout_chain_model import ReadoutParameters
from ._readout_chain_stage_one import off_diagonal
from .readout_chain import FittedValue, ReadoutChainReadout


def fitted_value(value: float, gradient: Real, covariance: Real) -> FittedValue:
    """Report a scalar and its delta-method error; reject nonfinite results."""
    stderr = float(np.sqrt(max(gradient @ covariance @ gradient, 0)))
    if not np.isfinite(value) or not np.isfinite(stderr):
        raise ArithmeticError("Nonfinite estimate or standard error")
    return FittedValue(value, stderr)


def labeled_rates(matrix: Real, names: str) -> dict[str, float]:
    """Map off-diagonal rates or probabilities to source–destination labels."""
    i, j = off_diagonal(len(names))
    return {names[a] + names[b]: float(matrix[a, b]) for a, b in zip(i, j, strict=True)}


def permute_readout(
    readout: ReadoutParameters, order: NDArray[np.intp]
) -> ReadoutParameters:
    """Reorder centers and both axes of the readout transition matrices."""
    pair = np.ix_(order, order)
    return ReadoutParameters(
        readout.centers[order],
        readout.generator[pair],
        readout.flip[pair],
        readout.noise_power,
    )


def report_readout(readout: ReadoutParameters, names: str) -> ReadoutChainReadout:
    """Name readout centers and transitions without changing their order or units."""
    return ReadoutChainReadout(
        {
            name: (float(z.real), float(z.imag))
            for name, z in zip(names, readout.centers, strict=True)
        },
        float(np.sqrt(readout.noise_power / 2)),
        labeled_rates(readout.generator, names),
        labeled_rates(readout.flip, names),
    )


def visibility(readout: ReadoutParameters) -> float:
    """Distance of f from the g–e segment in per-axis noise widths, in g/e/f order."""
    g, e, f = readout.centers
    segment = e - g
    fraction = np.clip(((f - g) * segment.conjugate()).real / abs(segment) ** 2, 0, 1)
    return float(abs(f - g - fraction * segment) / np.sqrt(readout.noise_power / 2))
