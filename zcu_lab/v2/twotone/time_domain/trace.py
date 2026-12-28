"""Mean IQ on a single time grid, backed by shots when they were retained."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from zcu_tools.datafile import Axis, Variable
from zcu_tools.experiment import BaseResult, DataMeta
from zcu_tools.program.v2.read_axes import IQ, ProductSums


class LifetimeStats(ProductSums):
    """Same-shot corrected second-order IQ sums for the lifetime readout."""

    readout = IQ("readout")


@dataclass(frozen=True)
class LifetimeTrace(BaseResult):
    """Time in µs and exactly one source of mean IQ on that grid.

    Supply stats for reduced shot acquisition, or average for sources that did
    not retain shot statistics. Missing points remain NaN in either source.
    """

    times: Annotated[NDArray[np.float64], DataMeta("Time", unit="us")]
    average: Annotated[
        NDArray[np.complex128] | None, DataMeta("Signal", dims=("Time",), unit="a.u.")
    ] = None
    stats: Annotated[LifetimeStats | None, DataMeta("IQ sums", dims=("Time",))] = None

    def __post_init__(self) -> None:
        if (self.average is None) == (self.stats is None):
            raise ValueError("Supply exactly one of average or stats.")

    @property
    def signals(self) -> NDArray[np.complex128]:
        """Return mean complex IQ, derived from retained shots if available."""
        if self.stats is not None:
            return self.stats.readout.mean
        assert self.average is not None
        return self.average


def trace_labber(result: LifetimeTrace) -> Mapping[str, Variable]:
    """Project the single historical Labber channel, with time in seconds."""
    axis = Axis("Time", "s", result.times * 1e-6)
    return {"data": Variable(result.signals, (axis,), "a.u.")}
