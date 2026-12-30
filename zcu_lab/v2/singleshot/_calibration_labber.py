"""Labber projection shared by the single-shot calibration and count entries."""

from dataclasses import replace

import numpy as np
from zcu_tools.datafile import Axis, Variable, variable_from_array
from zcu_tools.experiment import BaseResult
from zcu_tools.program.v2.read_axes import ProductSums


def raw_iq_labber_variables(result: BaseResult) -> dict[str, Variable]:
    """Export the Signal grid as Labber's historical data channel and units.

    The Result must declare a Signal array. A dimension without a coordinate
    exports its zero-based index. A missing Signal raises KeyError; inconsistent
    coordinates fail validation.
    """
    signal = variable_from_array(result.save(), "Signal", index_missing=True)
    axes = tuple(
        Axis(axis.name, axis.unit or "None", axis.values) for axis in signal.axes
    )
    return {"data": replace(signal, axes=axes)}


def count_variables(stats: ProductSums, *axes: Axis, unit: str) -> dict[str, Variable]:
    """Export single-shot counts with a final numeric Population axis.

    Pass all scan axes in array order with their Labber units. The count
    channel uses the experiment's existing unit, either shots or count.
    """
    population = Axis("Population", "None", np.arange(stats.sums.shape[-1]))
    return {"counts": Variable(stats.sums, (*axes, population), unit)}
