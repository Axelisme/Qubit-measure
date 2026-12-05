"""Sweep readout gain using the repeatability of five consecutive reads."""

from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from numpy.typing import NDArray
from pydantic import Field
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.datafile import DataVariable
from zcu_tools.experiment import AxesSpec, Experiment
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime.schedule import Schedule
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import Pulse, PulseReadout, TimelineBuilder

from zcu_lab.v2.support.readout_tuning import (
    SUM_COUNT,
    TuningAxis,
    TuningSelection,
    analyze_tuning,
    emit_tuning_block,
    resized_pulse_length,
    tuning_live_buffer,
    tuning_reducer,
)

_AXIS = TuningAxis("Power", "gain", "a.u.", logarithmic=True)


@dataclass(frozen=True)
class ReadoutTunePowerResult:
    """Actual gains in a.u. (cells,) and the pooled IQ sums (cells, 56).

    Both arrays are float64. The sums follow readout_tuning_sums order, starting
    with the completed block count; unmeasured rows are NaN.
    """

    gains: NDArray[np.float64]
    sums: NDArray[np.float64]


@dataclass(frozen=True)
class ReadoutTunePowerAnalysis:
    """Selected gain (a.u.) and its unsmoothed r², both None if no cell is usable."""

    gain: float | None
    r2: float | None
    selection: TuningSelection


class ReadoutTunePowerCfg(ConfigBase):
    """Modules, positive log-spaced gain endpoints, and fixed readout settings.

    The readout module also records the original gain for the reference marker.
    Reps counts blocks per cell in each round; rounds counts full sweeps.
    """

    qub_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="X pulse", description="Play this pulse before every five-read block."
        ),
    ]
    readout: Annotated[
        PulseReadout.Cfg,
        FieldMeta(
            label="Readout module",
            description="Supply the readout timing, waveform, and original gain.",
        ),
    ]
    gain_start: Annotated[
        float,
        Field(gt=0, le=1),
        FieldMeta(
            label="Gain start",
            unit="a.u.",
            decimals=5,
            description="First gain of the logarithmic sweep.",
        ),
    ]
    gain_stop: Annotated[
        float,
        Field(gt=0, le=1),
        FieldMeta(
            label="Gain stop",
            unit="a.u.",
            decimals=5,
            description="Last gain of the logarithmic sweep.",
        ),
    ]
    gain_expts: Annotated[
        int,
        Field(ge=31),
        FieldMeta(
            label="Gain points",
            description="Number of logarithmically spaced gain cells.",
        ),
    ]
    readout_length: Annotated[
        float,
        Field(gt=0, allow_inf_nan=False),
        FieldMeta(
            label="Readout length",
            unit="µs",
            description="Set the ADC window; the readout pulse changes by the same amount.",
        ),
    ]
    readout_freq: Annotated[
        float,
        Field(allow_inf_nan=False),
        FieldMeta(
            label="Readout frequency",
            unit="MHz",
            description="Use this frequency for all five reads at every gain.",
        ),
    ]
    reps: Annotated[
        int,
        Field(gt=0),
        FieldMeta(
            label="Reps", description="Number of five-read blocks per gain per round."
        ),
    ]
    rounds: Annotated[
        int,
        Field(gt=0),
        FieldMeta(label="Rounds", description="Number of full gain sweeps."),
    ]


class ReadoutTunePowerExp(Experiment[ReadoutTunePowerResult, ReadoutTunePowerCfg]):
    """Measure repeated-read IQ sums as a function of single-tone readout gain."""

    AXES_SPEC: ClassVar[AxesSpec[ReadoutTunePowerResult, ReadoutTunePowerCfg]] = (
        AxesSpec(
            axes=(
                AxesSpec.Axis(
                    label="Statistic", unit="", values=tuple(range(SUM_COUNT))
                ),
                AxesSpec.Axis("gains", label="Gain", unit="a.u."),
            ),
            z=AxesSpec.Z("sums", label="Five-read sums", unit="", dtype=np.float64),
            result_type=ReadoutTunePowerResult,
            cfg_type=ReadoutTunePowerCfg,
            tag="readout_tune_power",
            data_variable=DataVariable("sums"),
            cfg_schema_version="3.0",
        )
    )

    def run(
        self, cfg: ReadoutTunePowerCfg, /, *, context: RunContext
    ) -> ReadoutTunePowerResult:
        """Play X, then five reads with the module's timing and no block recovery wait.

        Sweep the configured gains and hold frequency and ADC length fixed. Pool
        completed rounds only and use round variation for the live errors.
        Compile and acquisition errors propagate; cancellation keeps completed sums.
        """
        # 1. Compile the logarithmic sweep with the configured readout window.
        requested = np.geomspace(cfg.gain_start, cfg.gain_stop, cfg.gain_expts)
        builder = TimelineBuilder(
            context.soccfg, reps=cfg.reps, relax_delay=0.0, reps_innermost=True
        )
        gain = builder.add_table_sweep("gain", requested.tolist())
        readout = PulseReadout(
            "readout",
            cfg.readout,
            gain=gain,
            freq=cfg.readout_freq,
            ro_length=cfg.readout_length,
            length=(
                resized_pulse_length(cfg.readout, cfg.readout_length)
                if cfg.readout_length != float(cfg.readout.ro_length)
                else None
            ),
        )

        # 2. Mix the state with X and finish each of the five reads before the next.
        emit_tuning_block(builder, cfg.qub_pulse, readout)
        program = builder.build()
        gains = np.asarray(
            program.get_pulse_param(
                readout.pulse.pulse_name(program), "gain", as_array=True
            ),
            dtype=np.float64,
        )

        # 3. Accumulate pooled IQ sums and round errors; only the sums leave Run.
        buffer = tuning_live_buffer(
            context.plots, _AXIS, gains, float(cfg.readout.gain)
        )
        with Schedule(buffer, scope=context.scope) as sched:
            sched.run_acquire_summed(
                program,
                context.soc,
                rounds=cfg.rounds,
                reducer=tuning_reducer(cfg.readout.ro_ch),
            )
        return ReadoutTunePowerResult(gains, buffer.array[:, :SUM_COUNT].copy())

    def analyze(
        self,
        source: RunRecord[ReadoutTunePowerCfg, ReadoutTunePowerResult],
        options: None,
        *,
        plots: Plots,
    ) -> ReadoutTunePowerAnalysis:
        """Recompute the gain choice from the pooled sums and draw points without bars.

        Pass None for options. The gray marker uses the recorded readout gain;
        without a saved cfg, or for a nonpositive gain, omit the marker.
        """
        del options
        current = None if source.cfg is None else float(source.cfg.readout.gain)
        pick = analyze_tuning(
            plots, _AXIS, source.result.gains, source.result.sums, current
        )
        return ReadoutTunePowerAnalysis(pick.value, pick.r2, pick.selection)
