"""Phase of a Ramsey target from independent X and Y projection shots."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray


def projection_weights(target: Literal["qubit1", "qubit2"]) -> NDArray[np.float64]:
    """Return the (3, 3) terminal weights whose sum is the target's P(e) − P(g).

    Terminal axes are Qubit1 then Qubit2, each g/e/Other.
    """
    weights = np.zeros((3, 3))
    weights[0], weights[1] = -1, 1
    return weights if target == "qubit1" else weights.T


def phase_near(
    phase_deg: NDArray[np.float64], reference_deg: float | NDArray[np.float64]
) -> NDArray[np.float64]:
    """Choose the 360° representative in [reference-180, reference+180).

    Reference is a scalar or aligned angle array, all in degrees. NaN inputs
    stay NaN. This representation does not fit, smooth or fill measured data.
    """
    return reference_deg + (phase_deg - reference_deg + 180) % 360 - 180


def phase_variance(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    var_x: NDArray[np.float64],
    var_y: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Propagate independent X/Y variances through atan2, in degree².

    Arrays have matching point axes; zero contrast yields NaN. Other remains
    in each projection's denominator. No variance floor or purity correction is applied.
    """
    radius_squared = x**2 + y**2
    return (
        np.divide(
            y**2 * var_x + x**2 * var_y,
            radius_squared**2,
            out=np.full_like(radius_squared, np.nan),
            where=radius_squared > 0,
        )
        * (180 / np.pi) ** 2
    )
