"""Configuration, result layout and persistence for the g/e readout search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.datafile import DataVariable
from zcu_tools.experiment import (
    GroupedAxesSpec,
    GroupedLoadData,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from zcu_tools.program.v2 import Pulse, PulseReadout, RangeCfg, Reset

from zcu_lab.v2.support.auto_search import initial_point, search_space


class AutoOptCfg(ConfigBase):
    """Configure a bounded g/e SNR search and an independent endpoint measurement.

    Supply reps and confirm_reps as positive shot counts per state. Set all
    three initial coordinates (MHz, signed gain and µs), each inside its
    range, or leave them all blank for the coarse look to pick the start.
    Invalid bounds or a partial or out-of-range start raise ValueError.
    """

    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Choose the qubit reset before preparation, or leave blank to skip reset.",
        ),
    ] = None
    qub_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit π pulse",
            description="Select the calibrated π pulse used to prepare the excited branch.",
        ),
    ]
    readout: Annotated[
        PulseReadout.Cfg,
        FieldMeta(
            label="Readout",
            description="Select the resonator pulse and ADC timing for reading each qubit preparation.",
        ),
    ]
    freq: Annotated[
        RangeCfg,
        FieldMeta(
            label="Readout frequency",
            unit="MHz",
            decimals=3,
            description="Search bounds in MHz.",
        ),
    ]
    gain: Annotated[
        RangeCfg,
        FieldMeta(
            label="Readout gain",
            unit="a.u.",
            decimals=5,
            description="Search bounds in a.u.; both ends must have the same nonzero sign.",
        ),
    ]
    length: Annotated[
        RangeCfg,
        FieldMeta(
            label="Readout length",
            unit="µs",
            description="ADC window search bounds in µs. The RF pulse length changes with the window.",
        ),
    ]
    init_freq: Annotated[
        float | None,
        FieldMeta(
            label="Initial frequency",
            unit="MHz",
            decimals=3,
            description="Starting readout frequency in MHz. Leave all three initial settings blank to start from the coarse look.",
        ),
    ] = None
    init_gain: Annotated[
        float | None,
        FieldMeta(
            label="Initial gain",
            unit="a.u.",
            decimals=5,
            description="Starting signed readout gain in a.u. Leave all three initial settings blank to start from the coarse look.",
        ),
    ] = None
    init_length: Annotated[
        float | None,
        FieldMeta(
            label="Initial length",
            unit="µs",
            description="Starting ADC window length in µs. Leave all three initial settings blank to start from the coarse look.",
        ),
    ] = None
    kappa: Annotated[
        float,
        FieldMeta(
            label="Resonator kappa",
            unit="MHz",
            description="Enter the resonator linewidth in MHz; it sets the frequency box width.",
        ),
    ] = Field(gt=0, allow_inf_nan=False)
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Shots per state at each search point.",
        ),
    ] = Field(gt=0)
    max_iterations: Annotated[
        int,
        FieldMeta(
            label="Max iterations",
            unit="count",
            description="Maximum local search iterations after the coarse look.",
        ),
    ] = Field(default=8, gt=0)
    confirm_reps: Annotated[
        int,
        FieldMeta(
            label="Confirm reps",
            unit="count",
            description="Shots per state for the independent measurement at the endpoint.",
        ),
    ] = Field(gt=0)
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Qubit relaxation wait",
            unit="µs",
            decimals=3,
            description="Enter the qubit relaxation time in µs to wait after each preparation and readout.",
        ),
    ]

    @model_validator(mode="after")
    def validate_search_bounds(self) -> AutoOptCfg:
        """Reject invalid frequency, gain and length ranges before creating any program."""
        space = search_space(self.freq, self.gain, self.length, self.kappa)
        initial_point(space, self.init_freq, self.init_gain, self.init_length)
        return self


@dataclass(frozen=True)
class AutoOptResult:
    """Search measurements and decisions, with confirmation separate from the search.

    points: (n, 3), with frequency in MHz, signed gain and ADC window in µs.
    iterations: (n,), 0 for coarse points, then one-based local iterations.
    ge_sums: (n, 2, 10) in g/e order. The last axis sums
        (1, I, Q, I², IQ, Q², I³, I²Q, IQ², Q³) as defined by
        zcu_tools.program.v2.read_axes.IQ with order=3.
    confirm_point: (3,) in point units, or None if no endpoint was chosen.
    confirm_ge_sums: (2, 10), all NaN if stopped at the endpoint, or None if no endpoint.
    coarse: (6,) from CoarseLook.as_row, all NaN if the coarse look was interrupted.
    rounds: (k, 24) from SearchRound.as_row for completed iterations only.
    """

    points: NDArray[np.float64]
    iterations: NDArray[np.int64]
    ge_sums: NDArray[np.float64]
    confirm_point: NDArray[np.float64] | None
    confirm_ge_sums: NDArray[np.float64] | None
    coarse: NDArray[np.float64]
    rounds: NDArray[np.float64]


_POINT_AXIS = VariableAxisSpec.generated_arange(label="Search point", unit="")
_GE_AXIS = VariableAxisSpec(label="Preparation (0 = g, 1 = e)", unit="", values=(0, 1))
_SUM_AXIS = VariableAxisSpec(
    label="Cubic IQ sum index", unit="", values=tuple(range(10))
)
_COORDINATES = (
    ("freq", "Readout frequency", "Hz", 1e6),
    ("gain", "Readout gain", "a.u.", 1.0),
    ("length", "Readout length", "s", 1e-6),
)


def _coordinate_variables() -> tuple[VariableSpec, ...]:
    return tuple(
        VariableSpec(
            variable=f"point_{name}",
            axes=(_POINT_AXIS,),
            z=VariableZSpec(
                "points", label=label, unit=unit, scale=scale, index=i, index_axis=1
            ),
        )
        for i, (name, label, unit, scale) in enumerate(_COORDINATES)
    )


def _build_result(data: GroupedLoadData[AutoOptCfg]) -> AutoOptResult:
    coordinates = [
        data.variable(f"confirm_{name}").z.item()
        for name, *_ in _COORDINATES
        if DataVariable(f"confirm_{name}") in data.variables
    ]
    sums = data.variables.get(DataVariable("confirm_ge_sums"))
    return AutoOptResult(
        points=np.column_stack(
            [data.variable(f"point_{name}").z for name, *_ in _COORDINATES]
        ),
        iterations=data.variable("iterations").z,
        ge_sums=data.variable("ge_sums").z,
        confirm_point=np.array(coordinates) if coordinates else None,
        confirm_ge_sums=None if sums is None else sums.z,
        coarse=data.variable("coarse").z,
        rounds=data.variable("rounds").z,
    )


def _validate_result(result: AutoOptResult) -> None:
    n = len(result.points)
    if (
        result.points.shape != (n, 3)
        or result.iterations.shape != (n,)
        or result.ge_sums.shape != (n, 2, 10)
    ):
        raise ValueError(
            "Expected points (n, 3), iterations (n,) and ge_sums (n, 2, 10)"
        )
    if (result.confirm_point is None) != (result.confirm_ge_sums is None):
        raise ValueError("Confirmation requires both coordinates and IQ sums")
    if result.confirm_point is not None and result.confirm_point.shape != (3,):
        raise ValueError("Confirmation requires all three endpoint coordinates")


RO_AUTO_GROUPED_AXES_SPEC = GroupedAxesSpec(
    variables=(
        *_coordinate_variables(),
        VariableSpec(
            variable="iterations",
            axes=(_POINT_AXIS,),
            z=VariableZSpec("iterations", label="Iteration", unit="", dtype=np.int64),
        ),
        VariableSpec(
            variable="ge_sums",
            axes=(_SUM_AXIS, _GE_AXIS, _POINT_AXIS),
            z=VariableZSpec("ge_sums", label="Cubic IQ sums", unit=""),
        ),
        *(
            VariableSpec(
                variable=f"confirm_{name}",
                required=False,
                axes=(),
                z=VariableZSpec(
                    "confirm_point",
                    label=f"Endpoint {label.lower()}",
                    unit=unit,
                    scale=scale,
                    index=i,
                ),
            )
            for i, (name, label, unit, scale) in enumerate(_COORDINATES)
        ),
        VariableSpec(
            variable="confirm_ge_sums",
            required=False,
            axes=(_SUM_AXIS, _GE_AXIS),
            z=VariableZSpec(
                "confirm_ge_sums", label="Confirmation cubic IQ sums", unit=""
            ),
        ),
        VariableSpec(
            variable="coarse",
            axes=(
                VariableAxisSpec(
                    label="Coarse look record column", unit="", values=tuple(range(6))
                ),
            ),
            z=VariableZSpec("coarse", label="Coarse look decision", unit=""),
        ),
        VariableSpec(
            variable="rounds",
            axes=(
                VariableAxisSpec(
                    label="Search round record column", unit="", values=tuple(range(24))
                ),
                VariableAxisSpec.generated_arange(label="Completed iteration", unit=""),
            ),
            z=VariableZSpec("rounds", label="Local search decisions", unit=""),
        ),
    ),
    result_type=AutoOptResult,
    cfg_type=AutoOptCfg,
    cfg_schema_version="4.0",
    tag="twotone/ge/ro_optimize/auto",
    result_builder=_build_result,
    result_validator=_validate_result,
    labber_variables=("point_freq", "point_gain", "point_length", "iterations"),
)
