"""Labber projection for paired phase and CZ calibrations."""

import numpy as np
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import Axis, Variable
from zcu_tools.experiment import GroupedAxesSpec

from ._readout import HeraldedPairStats, PairStats


def phase_labber_variables[R, C: ConfigBase](
    spec: GroupedAxesSpec[R, C], result: R
) -> dict[str, Variable]:
    """Project counts on the historical numeric grid without Native sidecars."""
    return {
        str(variable.data_variable): variable.variable_from_result(
            result, context=f"{spec.tag}: {variable.data_variable}"
        )
        for variable in spec.variables
    }


def count_variables(
    stats: PairStats | HeraldedPairStats, *scan_axes: Axis
) -> dict[str, Variable]:
    """Export sums with scan axes first, then the numeric mask and class indices.

    Supply the measured scan axes in array order and SI units. A heralded
    result has four masks before its four class dimensions.
    """
    class_names = ("terminal_qubit1", "terminal_qubit2")
    if isinstance(stats, HeraldedPairStats):
        scan_axes = (
            *scan_axes,
            Axis("X mask (0=II, 1=IX, 2=XI, 3=XX)", "", np.arange(4)),
        )
        class_names = ("herald_qubit1", "herald_qubit2", *class_names)
    class_axes = tuple(
        Axis(name, "", np.arange(length))
        for name, length in zip(
            class_names, stats.sums.shape[len(scan_axes) :], strict=True
        )
    )
    return {"sums": Variable(stats.sums, (*scan_axes, *class_axes), "")}
