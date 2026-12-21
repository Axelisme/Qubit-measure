"""Analyze input and sequence averages shared by both paired RB experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from zcu_tools.cfg_model import FieldMeta


@dataclass(frozen=True)
class RBAnalyzeInput:
    """What the operator chooses in Analyze; the bootstrap keeps its RBOptions defaults."""

    readout_correction: Annotated[bool, FieldMeta(label="Readout correction")] = True


@dataclass(frozen=True)
class SequenceReturns:
    """Return probability of every random sequence and its shot variance.

    Both arrays are (seed, arm, depth), with arm 0 the reference and arm 1 the one with
    added CZs. Unmeasured points are NaN.
    """

    values: NDArray[np.float64]
    variances: NDArray[np.float64]


@dataclass(frozen=True)
class ArmDecay:
    """One arm's fitted return: amplitude × p ** (number of random Cliffords) + offset."""

    amplitude: float
    p: float
    offset: float


def mean_returns(
    returns: SequenceReturns,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Average the measured sequences equally; return (arm, depth) means and shot SEMs.

    The SEM contains no spread between sequences. Points without a measured sequence
    are NaN.
    """
    measured = np.isfinite(returns.values)
    count = np.where(measured.any(axis=0), measured.sum(axis=0), np.nan)
    means = np.where(measured, returns.values, 0).sum(axis=0) / count
    variances = np.where(measured, returns.variances, 0).sum(axis=0)
    return means, np.sqrt(variances) / count
