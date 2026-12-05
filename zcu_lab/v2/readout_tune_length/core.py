"""Sweep the ADC window and readout pulse together between five-read blocks."""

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
from zcu_tools.program.v2.modules.waveform import DragWaveformCfg, GaussWaveformCfg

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

_AXIS = TuningAxis("Length", "length", "µs", logarithmic=True)
_LENGTH_DESCRIPTION = (
    "Length sets the ADC window. The pulse changes by the same amount, "
    "keeping the trigger offset and post-delay. Asset-backed arbitrary "
    "waveforms cannot be resized."
)


@dataclass(frozen=True)
class ReadoutTuneLengthResult:
    """Configured ADC window lengths in µs (cells,) and IQ sums (cells, 56).

    Both arrays are float64. Sums follow readout_tuning_sums order, starting
    with the completed block count; unmeasured rows are NaN.
    """

    lengths: NDArray[np.float64]
    sums: NDArray[np.float64]


@dataclass(frozen=True)
class ReadoutTuneLengthAnalysis:
    """Selected length in µs and its unsmoothed r², both None if no cell is usable."""

    length: float | None
    r2: float | None
    selection: TuningSelection


class ReadoutTuneLengthCfg(ConfigBase):
    """Readout timing, positive log-spaced windows and fixed gain and frequency.

    readout also records the original window for the reference marker.
    Reps counts five-read blocks per cell per round; rounds counts rounds per cell.
    """

    qub_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="X pulse", description="Play this pulse before every five-read block."
        ),
    ]
    readout: Annotated[
        PulseReadout.Cfg,
        FieldMeta(label="Readout module", description=_LENGTH_DESCRIPTION),
    ]
    length_start: Annotated[
        float,
        Field(gt=0, allow_inf_nan=False),
        FieldMeta(
            label="Length start",
            unit="µs",
            description=f"First length of the logarithmic sweep. {_LENGTH_DESCRIPTION}",
        ),
    ]
    length_stop: Annotated[
        float,
        Field(gt=0, allow_inf_nan=False),
        FieldMeta(
            label="Length stop",
            unit="µs",
            description=f"Last length of the logarithmic sweep. {_LENGTH_DESCRIPTION}",
        ),
    ]
    length_expts: Annotated[
        int,
        Field(ge=31),
        FieldMeta(
            label="Length points", description="Number of logarithmic length cells."
        ),
    ]
    readout_gain: Annotated[
        float,
        Field(ge=-1, le=1),
        FieldMeta(
            label="Readout gain",
            unit="a.u.",
            decimals=5,
            description="Hold the DAC gain fixed at this value.",
        ),
    ]
    readout_freq: Annotated[
        float,
        Field(allow_inf_nan=False),
        FieldMeta(
            label="Readout frequency",
            unit="MHz",
            decimals=3,
            description="Use this frequency for all five reads at every length.",
        ),
    ]
    reps: Annotated[
        int,
        Field(gt=0),
        FieldMeta(
            label="Reps", description="Number of five-read blocks per length per round."
        ),
    ]
    rounds: Annotated[
        int,
        Field(gt=0),
        FieldMeta(label="Rounds", description="Number of rounds at each length."),
    ]


class ReadoutTuneLengthExp(Experiment[ReadoutTuneLengthResult, ReadoutTuneLengthCfg]):
    """Measure five-read repeatability while resizing generator and ADC together."""

    AXES_SPEC: ClassVar[AxesSpec[ReadoutTuneLengthResult, ReadoutTuneLengthCfg]] = (
        AxesSpec(
            axes=(
                AxesSpec.Axis(
                    label="Statistic", unit="", values=tuple(range(SUM_COUNT))
                ),
                AxesSpec.Axis("lengths", label="Length", unit="µs"),
            ),
            z=AxesSpec.Z("sums", label="Five-read sums", unit="", dtype=np.float64),
            result_type=ReadoutTuneLengthResult,
            cfg_type=ReadoutTuneLengthCfg,
            tag="readout_tune_length",
            data_variable=DataVariable("sums"),
            cfg_schema_version="3.0",
        )
    )

    def run(
        self, cfg: ReadoutTuneLengthCfg, /, *, context: RunContext
    ) -> ReadoutTuneLengthResult:
        """Play X then five reads per block with no added recovery wait.

        Compile one program per configured logarithmic window, preserving the
        nominal pulse-minus-window margin, trigger offset and post-delay. Use
        the configured fixed gain and frequency. Round and compile errors,
        including an attempt to resize an asset-backed waveform, propagate.
        Cancellation retains completed sums and leaves unmeasured rows NaN.
        """
        lengths = np.geomspace(cfg.length_start, cfg.length_stop, cfg.length_expts)
        buffer = tuning_live_buffer(
            context.plots, _AXIS, lengths, float(cfg.readout.ro_length)
        )
        reducer = tuning_reducer(cfg.readout.ro_ch)
        with Schedule(buffer, scope=context.scope) as sched:
            for length, step in sched.scan("length", lengths.tolist()):
                # Resizing either duration changes the following reads' timing.
                readout = _readout_at_length(cfg, length)
                builder = TimelineBuilder(
                    context.soccfg, reps=cfg.reps, relax_delay=0.0, reps_innermost=True
                )
                emit_tuning_block(builder, cfg.qub_pulse, readout)
                step.run_acquire_summed(
                    builder.build(), context.soc, rounds=cfg.rounds, reducer=reducer
                )
        return ReadoutTuneLengthResult(lengths, buffer.array[:, :SUM_COUNT].copy())

    def analyze(
        self,
        source: RunRecord[ReadoutTuneLengthCfg, ReadoutTuneLengthResult],
        options: None,
        *,
        plots: Plots,
    ) -> ReadoutTuneLengthAnalysis:
        """Recompute the length choice and plot the pooled sums without bars.

        Pass None for options. Without a saved cfg, omit the original length marker.
        """
        del options
        current = None if source.cfg is None else float(source.cfg.readout.ro_length)
        pick = analyze_tuning(
            plots, _AXIS, source.result.lengths, source.result.sums, current
        )
        return ReadoutTuneLengthAnalysis(pick.value, pick.r2, pick.selection)


def _readout_at_length(cfg: ReadoutTuneLengthCfg, length: float) -> PulseReadout:
    readout = cfg.readout.model_copy(deep=True)
    waveform = readout.waveform
    # The standard Gauss/DRAG length knob rescales sigma. Tuning changes only duration.
    knob = (
        "only_length"
        if isinstance(waveform, (GaussWaveformCfg, DragWaveformCfg))
        else "length"
    )
    waveform.set_param(knob, resized_pulse_length(cfg.readout, length))
    return PulseReadout(
        "readout",
        readout,
        ro_length=length,
        gain=cfg.readout_gain,
        freq=cfg.readout_freq,
    )
