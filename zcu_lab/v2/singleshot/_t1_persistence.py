"""Preparation indices and the historical count grid of single-shot T1."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import Variable
from zcu_tools.experiment import (
    BaseResult,
    GroupedAxesSpec,
    GroupedLoadData,
    ReadoutClassesSpec,
    RunSpec,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)

# These are branch indices, not observed initial states.
_PREPARATIONS = (0, 1)
PREPARATION_V3 = VariableAxisSpec(
    values=_PREPARATIONS, label="Initial State", unit="None", dtype=np.int64
)
TIME_V3 = VariableAxisSpec(field_name="lengths", label="Time", unit="s", scale=1e-6)
COUNTS_V3 = VariableZSpec("stats.sums", label="Class counts", unit="count")
_T1_COUNTS_V3 = VariableSpec(
    variable="counts",
    axes=(
        VariableAxisSpec.generated_arange(label="Population", unit="None"),
        PREPARATION_V3,
        TIME_V3,
    ),
    z=COUNTS_V3,
)


def require_two_preparations(shape: tuple[int, ...]) -> None:
    """Require axis 1 to contain both T1 branches (0 without π, 1 with π)."""
    if shape[1:2] != (len(_PREPARATIONS),):
        raise ValueError(
            "Class counts require two preparation indices (0 without π, 1 with π)"
        )


def validate_legacy_preparations(indices: NDArray[np.int64]) -> None:
    """Reject a v3 T1 count grid whose preparation coordinate is not [0, 1]."""
    if not np.array_equal(indices, _PREPARATIONS):
        raise ValueError("Native v3 Class counts require preparation indices [0, 1]")


def t1_run_spec[R: BaseResult, C: ConfigBase](
    result_type: type[R],
    cfg_type: type[C],
    *,
    tag: str,
    restore_v3: Callable[[GroupedLoadData[C]], R],
) -> RunSpec[R, C]:
    """Use the shared T1 v3 layout for historical Load and Labber export.

    The time sweep is either free evolution or fixed tone exposure. The new
    layout is declared by the specific Result and does not use these axes.
    """

    def labber_counts(result: R) -> dict[str, Variable]:
        return {"counts": _T1_COUNTS_V3.variable_from_result(result, context=tag)}

    return RunSpec(
        tag=tag,
        result_type=result_type,
        cfg_type=cfg_type,
        cfg_schema_version="5.0",
        native_v3=GroupedAxesSpec(
            variables=(_T1_COUNTS_V3,),
            run_values=(ReadoutClassesSpec(field_name="stats.classes"),),
            result_type=result_type,
            cfg_type=cfg_type,
            cfg_schema_version="5.0",
            tag=tag,
            result_builder=restore_v3,
        ),
        labber_builder=labber_counts,
    )
