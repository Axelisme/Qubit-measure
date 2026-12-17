"""Shared readout-chain fit quantities and fit-independent correlation."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from ._readout_chain_correlation import (
    ReadoutChainCorrelation as ReadoutChainCorrelation,
)
from ._readout_chain_correlation import (
    readout_chain_correlation as readout_chain_correlation,
)


class ReadoutChainStatus(StrEnum):
    """Number of states in the reported model."""

    TWO_STATE = "two_state"  # f not detected.
    THREE_STATE = "three_state"  # f detected.


@dataclass(frozen=True)
class FittedValue:
    """A fitted quantity and its uncertainty, in the same unit."""

    estimate: float
    """Finite point estimate in the enclosing field's units."""
    stderr: float
    """One nonnegative, finite standard error in the estimate's units.
    It can be very large when the data do not determine the value.
    """


@dataclass(frozen=True)
class FDetection:
    """The two-state residual that decides whether f is added."""

    j: float
    """Nonnegative, dimensionless weighted residual of the two-state stage one."""
    line: float
    """Dimensionless detection line; a three-state fit is reported when j exceeds it."""


@dataclass(frozen=True)
class ReadoutChainReadout:
    """Fitted readout parameters, named by the population labels."""

    centers_iq: Mapping[str, tuple[float, float]]
    """Centers (I, Q) in the caller's IQ units; keys g, e and, for three states, f."""
    noise_sigma: float
    """Noise standard deviation per IQ axis, in the caller's IQ units."""
    during_readout: Mapping[str, float]
    """Rate × readout window length (dimensionless); keys are ordered pairs such as ge."""
    after_readout: Mapping[str, float]
    """Post-window flip probabilities, as fractions; same keys as during_readout."""
