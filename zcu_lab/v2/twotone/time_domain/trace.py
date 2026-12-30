"""Mean IQ on a single time grid, backed by shots when they were retained."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from zcu_tools.datafile import Axis, Variable
from zcu_tools.experiment import BaseResult, DataMeta
from zcu_tools.program.v2.read_axes import IQ, ProductSums

from zcu_lab.v2.support.iq_mean import mean_iq


class LifetimeStats(ProductSums):
    """Same-shot corrected second-order IQ sums for the lifetime readout."""

    readout = IQ("readout")


@dataclass(frozen=True)
class LifetimeTrace(BaseResult):
    """Time in µs and one source of mean IQ per point.

    Supply stats for reduced shot acquisition, and average only at points
    without shot statistics. Missing points remain NaN in either source.
    """

    times: Annotated[NDArray[np.float64], DataMeta("Time", unit="us")]
    average: Annotated[
        NDArray[np.complex128] | None, DataMeta("Signal", dims=("Time",), unit="a.u.")
    ] = None
    stats: Annotated[LifetimeStats | None, DataMeta("IQ sums", dims=("Time",))] = None

    def validate(self) -> None:
        """Raise ValueError for missing or overlapping IQ sources."""
        super().validate()
        if self.stats is None or self.average is not None:
            _ = self.signals

    @property
    def signals(self) -> NDArray[np.complex128]:
        """Return mean complex IQ, derived from retained shots if available."""
        return mean_iq(None if self.stats is None else self.stats.readout, self.average)


def trace_labber(result: LifetimeTrace) -> Mapping[str, Variable]:
    """Project the single historical Labber channel, with time in seconds."""
    axis = Axis("Time", "s", result.times * 1e-6)
    return {"data": Variable(result.signals, (axis,), "a.u.")}
