"""Phase of a Ramsey target from independent X and Y projection shots."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from zcu_tools.analysis.fitting.phase_slopes import PhaseSlopeFit, fit_phase_slopes


@dataclass(frozen=True)
class CountQuadratures:
    """Aligned classified projection reductions on the leading axes of the counts.

    Values are the target's P(e) − P(g); variances are their count-derived variances.
    Acquired is each projection's retained shot count, 0 where nothing was measured.
    Empty counts give NaN values and variances.
    """

    values: NDArray[np.float64]
    variances: NDArray[np.float64]
    acquired: NDArray[np.float64]


def projection_weights(target: Literal["qubit1", "qubit2"]) -> NDArray[np.float64]:
    """Return the (3, 3) terminal weights whose sum is the target's P(e) − P(g).

    Terminal axes are Qubit1 then Qubit2, each g/e/Other.
    """
    weights = np.zeros((3, 3))
    weights[0], weights[1] = -1, 1
    return weights if target == "qubit1" else weights.T


def fit_count_phase_slopes(
    n: NDArray[np.int64], *groups: CountQuadratures
) -> PhaseSlopeFit:
    """Fit one shared per-gate slope per spectator/frequency from masked groups.

    Supply the int64 CZ counts and at least one group in observation order.
    Each group's float64 values, variances and acquired shots must share the
    shape (2, 2, len(n), Nf): spectator (g/e) × X/Y × n × frequency.
    NaN acquired shots mark incomplete projections. Preserve fit SE and failure reasons.
    """
    return fit_phase_slopes(
        n,
        np.stack([group.values for group in groups]),
        np.stack([group.variances for group in groups]),
        np.stack([group.acquired for group in groups]),
    )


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
