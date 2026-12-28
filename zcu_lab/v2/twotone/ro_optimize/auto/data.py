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
    BaseResult,
    DataMeta,
    GroupedAxesSpec,
    GroupedLoadData,
    RunSpec,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from zcu_tools.program.v2 import Pulse, PulseReadout, RangeCfg, Reset

from zcu_lab.v2.support.auto_search import initial_point, search_space

from .._stats import ReadoutStats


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
class AutoOptResult(BaseResult):
    """Search points, accumulated g/e statistics and recorded decisions.

    Iteration 0 denotes the coarse look; local rounds start at 1. Each row
    in rounds is a completed SearchRound; coarse is a CoarseLook row or all
    NaN if interrupted. The endpoint fields are all None until selection.
    A selected but unmeasured endpoint has confirmation stats filled with NaN.
    """

    freqs: Annotated[
        NDArray[np.float64], DataMeta("point_freq", dims=("Search point",), unit="MHz")
    ]
    gains: Annotated[
        NDArray[np.float64], DataMeta("point_gain", dims=("Search point",), unit="a.u.")
    ]
    lengths: Annotated[
        NDArray[np.float64], DataMeta("point_length", dims=("Search point",), unit="us")
    ]
    iterations: Annotated[
        NDArray[np.int64], DataMeta("iterations", dims=("Search point",))
    ]
    stats: Annotated[
        ReadoutStats, DataMeta("IQ sums", dims=("Search point", "Prepared State"))
    ]
    coarse: Annotated[
        NDArray[np.float64], DataMeta("coarse", dims=("Coarse look record column",))
    ]
    rounds: Annotated[
        NDArray[np.float64],
        DataMeta("rounds", dims=("Completed iteration", "Search round record column")),
    ]
    confirm_freq: Annotated[
        float | None, DataMeta("confirm_freq", dims=(), unit="MHz")
    ] = None
    confirm_gain: Annotated[
        float | None, DataMeta("confirm_gain", dims=(), unit="a.u.")
    ] = None
    confirm_length: Annotated[
        float | None, DataMeta("confirm_length", dims=(), unit="us")
    ] = None
    confirm_stats: Annotated[
        ReadoutStats | None, DataMeta("Confirmation IQ sums", dims=("Prepared State",))
    ] = None

    def __post_init__(self) -> None:
        n = len(self.freqs)
        if (
            self.freqs.shape != (n,)
            or self.gains.shape != (n,)
            or self.lengths.shape != (n,)
            or self.iterations.shape != (n,)
            or self.stats.shape != (n, 2)
        ):
            raise ValueError(
                "Search requires three coordinates and g/e statistics per point"
            )
        if (
            self.coarse.shape != (6,)
            or self.rounds.ndim != 2
            or self.rounds.shape[1] != 24
        ):
            raise ValueError("Invalid coarse or local search record shape")
        endpoint = (self.confirm_freq, self.confirm_gain, self.confirm_length)
        if self.confirm_stats is None:
            if any(value is not None for value in endpoint):
                raise ValueError(
                    "Endpoint coordinates require confirmation IQ statistics"
                )
        elif any(value is None for value in endpoint) or self.confirm_stats.shape != (
            2,
        ):
            raise ValueError(
                "Confirmation requires all endpoint coordinates and g/e statistics"
            )

    @property
    def points(self) -> NDArray[np.float64]:
        """Stack search points in history order as (MHz, signed gain, µs) rows."""
        return np.column_stack((self.freqs, self.gains, self.lengths))

    @property
    def confirm_point(self) -> NDArray[np.float64] | None:
        """Return the same three endpoint coordinates, or None before selection."""
        if self.confirm_freq is None:
            return None
        return np.array(
            (self.confirm_freq, self.confirm_gain, self.confirm_length),
            dtype=np.float64,
        )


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


_LABBER_CHANNELS = ("point_freq", "point_gain", "point_length", "iterations")


def _coordinate_variables() -> tuple[VariableSpec, ...]:
    return tuple(
        VariableSpec(
            variable=f"point_{name}",
            axes=(_POINT_AXIS,),
            z=VariableZSpec(f"{name}s", label=label, unit=unit, scale=scale),
        )
        for name, label, unit, scale in _COORDINATES
    )


def _build_result(data: GroupedLoadData[AutoOptCfg]) -> AutoOptResult:
    def endpoint(name: str) -> float | None:
        value = data.variables.get(DataVariable(f"confirm_{name}"))
        return None if value is None else value.z.item()

    confirmation = data.variables.get(DataVariable("confirm_ge_sums"))
    return AutoOptResult(
        freqs=data.variable("point_freq").z,
        gains=data.variable("point_gain").z,
        lengths=data.variable("point_length").z,
        iterations=data.variable("iterations").z,
        stats=ReadoutStats(data.variable("ge_sums").z),
        coarse=data.variable("coarse").z,
        rounds=data.variable("rounds").z,
        confirm_freq=endpoint("freq"),
        confirm_gain=endpoint("gain"),
        confirm_length=endpoint("length"),
        confirm_stats=None if confirmation is None else ReadoutStats(confirmation.z),
    )


_NATIVE_V3 = GroupedAxesSpec(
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
            z=VariableZSpec("stats.sums", label="Cubic IQ sums", unit=""),
        ),
        *(
            VariableSpec(
                variable=f"confirm_{name}",
                required=False,
                axes=(),
                z=VariableZSpec(
                    f"confirm_{name}",
                    label=f"Endpoint {label.lower()}",
                    unit=unit,
                    scale=scale,
                ),
            )
            for name, label, unit, scale in _COORDINATES
        ),
        VariableSpec(
            variable="confirm_ge_sums",
            required=False,
            axes=(_SUM_AXIS, _GE_AXIS),
            z=VariableZSpec(
                "confirm_stats.sums", label="Confirmation cubic IQ sums", unit=""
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
    labber_variables=_LABBER_CHANNELS,
)

RO_AUTO_RUN_SPEC = RunSpec(
    tag="twotone/ge/ro_optimize/auto",
    result_type=AutoOptResult,
    cfg_type=AutoOptCfg,
    cfg_schema_version="4.0",
    labber_variables=_LABBER_CHANNELS,
    native_v3=_NATIVE_V3,
)
