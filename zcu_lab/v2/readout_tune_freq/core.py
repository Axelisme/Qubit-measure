"""Sweep the common generator and ADC frequency for five consecutive reads."""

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
from zcu_tools.experiment.utils import make_sweep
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

_AXIS = TuningAxis("Frequency", "frequency", "MHz", logarithmic=False, pick_digits=9)


@dataclass(frozen=True)
class ReadoutTuneFreqResult:
    """Actual readout frequencies in MHz (cells,) and pooled IQ sums (cells, 56).

    Both arrays are float64. Sums follow readout_tuning_sums order, starting
    with the completed block count; unmeasured rows are NaN.
    """

    freqs: NDArray[np.float64]
    sums: NDArray[np.float64]


@dataclass(frozen=True)
class ReadoutTuneFreqAnalysis:
    """Selected frequency in MHz and its unsmoothed r², both None if no cell is usable."""

    freq: float | None
    r2: float | None
    selection: TuningSelection


class ReadoutTuneFreqCfg(ConfigBase):
    """Readout timing, required linear frequency endpoints and fixed gain and length.

    readout also records the original frequency for the reference marker.
    Reps counts blocks per cell per round; rounds counts full sweeps.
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
            description="Supply the readout timing, waveform, and original frequency.",
        ),
    ]
    freq_start: Annotated[
        float,
        Field(allow_inf_nan=False),
        FieldMeta(
            label="Frequency start",
            unit="MHz",
            decimals=3,
            description="First readout frequency of the linear sweep.",
        ),
    ]
    freq_stop: Annotated[
        float,
        Field(allow_inf_nan=False),
        FieldMeta(
            label="Frequency stop",
            unit="MHz",
            decimals=3,
            description="Last readout frequency of the linear sweep.",
        ),
    ]
    freq_expts: Annotated[
        int,
        Field(ge=31),
        FieldMeta(
            label="Frequency points", description="Number of linear frequency cells."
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
    readout_length: Annotated[
        float,
        Field(gt=0, allow_inf_nan=False),
        FieldMeta(
            label="Readout length",
            unit="µs",
            description="Set the fixed ADC window; the pulse changes by the same amount.",
        ),
    ]
    reps: Annotated[
        int,
        Field(gt=0),
        FieldMeta(
            label="Reps",
            description="Number of five-read blocks per frequency per round.",
        ),
    ]
    rounds: Annotated[
        int,
        Field(gt=0),
        FieldMeta(label="Rounds", description="Number of full frequency sweeps."),
    ]


class ReadoutTuneFreqExp(Experiment[ReadoutTuneFreqResult, ReadoutTuneFreqCfg]):
    """Measure repeated-read IQ sums over a linear single-tone frequency sweep."""

    AXES_SPEC: ClassVar[AxesSpec[ReadoutTuneFreqResult, ReadoutTuneFreqCfg]] = AxesSpec(
        axes=(
            AxesSpec.Axis(label="Statistic", unit="", values=tuple(range(SUM_COUNT))),
            AxesSpec.Axis("freqs", label="Frequency", unit="Hz", scale=1e6),
        ),
        z=AxesSpec.Z("sums", label="Five-read sums", unit="", dtype=np.float64),
        result_type=ReadoutTuneFreqResult,
        cfg_type=ReadoutTuneFreqCfg,
        tag="readout_tune_freq",
        data_variable=DataVariable("sums"),
        cfg_schema_version="3.0",
    )

    def run(
        self, cfg: ReadoutTuneFreqCfg, /, *, context: RunContext
    ) -> ReadoutTuneFreqResult:
        """Play X then five reads per block with no added recovery wait.

        Sweep the generator and ADC together at fixed gain and length. Store
        the compiled frequencies in MHz. Invalid sweeps and acquisition
        errors propagate; cancellation retains completed sums.
        """
        builder = TimelineBuilder(
            context.soccfg, reps=cfg.reps, relax_delay=0.0, reps_innermost=True
        )
        sweep = make_sweep(cfg.freq_start, cfg.freq_stop, cfg.freq_expts)
        freq = builder.add_sweep("freq", sweep)
        readout = PulseReadout(
            "readout",
            cfg.readout,
            gain=cfg.readout_gain,
            freq=freq,
            ro_length=cfg.readout_length,
            length=(
                resized_pulse_length(cfg.readout, cfg.readout_length)
                if cfg.readout_length != float(cfg.readout.ro_length)
                else None
            ),
        )
        emit_tuning_block(builder, cfg.qub_pulse, readout)
        program = builder.build()
        freqs = np.asarray(
            program.get_pulse_param(
                readout.pulse.pulse_name(program), "freq", as_array=True
            ),
            dtype=np.float64,
        )

        buffer = tuning_live_buffer(
            context.plots, _AXIS, freqs, float(cfg.readout.freq)
        )
        with Schedule(buffer, scope=context.scope) as sched:
            sched.run_acquire_summed(
                program,
                context.soc,
                rounds=cfg.rounds,
                reducer=tuning_reducer(cfg.readout.ro_ch),
            )
        return ReadoutTuneFreqResult(freqs, buffer.array[:, :SUM_COUNT].copy())

    def analyze(
        self,
        source: RunRecord[ReadoutTuneFreqCfg, ReadoutTuneFreqResult],
        options: None,
        *,
        plots: Plots,
    ) -> ReadoutTuneFreqAnalysis:
        """Recompute the frequency choice and plot the pooled sums without bars.

        Pass None for options. Without a saved cfg, omit the original frequency marker.
        """
        del options
        current = None if source.cfg is None else float(source.cfg.readout.freq)
        pick = analyze_tuning(
            plots, _AXIS, source.result.freqs, source.result.sums, current
        )
        return ReadoutTuneFreqAnalysis(pick.value, pick.r2, pick.selection)
