"""Labber projection shared by the raw single-shot calibration entries."""

from dataclasses import replace

from zcu_tools.datafile import Axis, Variable, variable_from_array
from zcu_tools.experiment import BaseResult


def raw_iq_labber_variables(result: BaseResult) -> dict[str, Variable]:
    """Export the Signal grid as Labber's historical data channel and units.

    The Result must declare a Signal array and its numeric coordinates.
    A missing Signal raises KeyError; missing or inconsistent coordinates fail
    validation.
    """
    signal = variable_from_array(result.save(), "Signal")
    axes = tuple(
        Axis(axis.name, axis.unit or "None", axis.values) for axis in signal.axes
    )
    return {"data": replace(signal, axes=axes)}
