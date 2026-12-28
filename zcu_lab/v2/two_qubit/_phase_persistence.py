"""Labber projection for paired phase and CZ calibrations."""

from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import Variable
from zcu_tools.experiment import GroupedAxesSpec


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
