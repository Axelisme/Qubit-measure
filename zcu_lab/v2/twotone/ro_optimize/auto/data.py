"""Configuration, result layout and persistence for the g/e readout search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.experiment import (
    BaseResult,
    DataMeta,
    RunSpec,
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
    confirm_freq: Annotated[float | None, DataMeta("confirm_freq", unit="MHz")] = None
    confirm_gain: Annotated[float | None, DataMeta("confirm_gain", unit="a.u.")] = None
    confirm_length: Annotated[
        float | None,
        DataMeta("confirm_length", unit="us"),
    ] = None
    confirm_stats: Annotated[
        ReadoutStats | None, DataMeta("Confirmation IQ sums", dims=("Prepared State",))
    ] = None

    def validate(self) -> None:
        """Raise ValueError for malformed search or confirmation records."""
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


RO_AUTO_RUN_SPEC = RunSpec(
    tag="twotone/ge/ro_optimize/auto",
    result_type=AutoOptResult,
    cfg_type=AutoOptCfg,
    cfg_schema_version="4.0",
    labber_variables=("point_freq", "point_gain", "point_length", "iterations"),
)
