"""Sweep the ADC window and readout pulse together between five-read blocks."""

from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.ticker import ScalarFormatter
from numpy.typing import NDArray
from pydantic import Field
from zcu_tools.analysis.readout_tuning import (
    ReadoutTuningAnalysis,
    analyze_readout_tuning,
)
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.datafile import DataVariable
from zcu_tools.experiment import AxesSpec, Experiment
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import Pulse, PulseReadout, TimelineBuilder
from zcu_tools.program.v2.modules.waveform import DragWaveformCfg, GaussWaveformCfg

from zcu_lab.v2.support.readout_tuning import (
    SUM_COUNT,
    TUNING_BUFFER_COLUMNS,
    TuningSelection,
    resized_pulse_length,
    tuning_pick,
    tuning_reducer,
    tuning_round_sem,
)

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
        fig, _ = context.plots.subplots(
            2, 1, num="measurement", sharex=True, figsize=(12, 9)
        )
        top, bottom = fig.axes

        @context.plots.on_plot_thread
        def update(data: NDArray[np.float64]) -> tuple[Artist, ...]:
            _draw_length(
                top,
                bottom,
                lengths,
                data[:, :SUM_COUNT],
                sem=tuning_round_sem(data),
            )
            return (fig,)

        buffer = SignalBuffer(
            (len(lengths), TUNING_BUFFER_COLUMNS), dtype=np.float64, on_update=update
        )
        update(buffer.array)
        fig.show()
        reducer = tuning_reducer(cfg.readout.ro_ch)
        with Schedule(buffer, scope=context.scope) as sched:
            for length, step in sched.scan("length", lengths.tolist()):
                # Resizing either duration changes the following reads' timing.
                readout = _readout_at_length(cfg, length)
                builder = TimelineBuilder(
                    context.soccfg, reps=cfg.reps, relax_delay=0.0, reps_innermost=True
                )
                builder.emit(Pulse("qub_pulse", cfg.qub_pulse))
                for _ in range(5):
                    builder.emit(readout)
                    builder.delay_by_timeline()
                    builder.delay_auto()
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

        Pass None for options. The saved Run cfg is not needed.
        """
        del options
        result = source.result
        fig, _ = plots.subplots(2, 1, num="fit", sharex=True, figsize=(12, 9))
        top, bottom = fig.axes
        analysis = _draw_length(top, bottom, result.lengths, result.sums)
        fig.show()
        pick = tuning_pick(analysis, result.lengths)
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


def _draw_length(
    top: Axes,
    bottom: Axes,
    lengths: NDArray[np.float64],
    sums: NDArray[np.float64],
    *,
    sem: NDArray[np.float64] | None = None,
) -> ReadoutTuningAnalysis:
    # Clear both shared axes before setting the scale and redrawing this round.
    bottom.set_xscale("linear")
    for ax in (top, bottom):
        ax.clear()
    bottom.set_xscale("log")
    bottom.xaxis.set_minor_formatter(ScalarFormatter())
    for ax in (top, bottom):
        ax.grid(visible=True, which="both", alpha=0.2)

    stage = "Analyze" if sem is None else "Live"
    top.set(
        title=f"Readout tuning · Length sweep · {stage}",
        ylabel="Repeatability of consecutive reads, r²",
    )
    top.tick_params(labelbottom=False)
    bottom.set(xlabel="Readout length (µs)", ylabel="λ or R (r = λ·R)")

    analysis = analyze_readout_tuning(sums)
    scores = analysis.scores
    smoothed = np.exp(np.where(scores.valid, analysis.smoothed_log_r2, np.nan))
    top.plot(lengths, smoothed, color="C1", label="Smoothed (used for the pick)")
    if (pick := analysis.selected_index) is not None:
        label = f"Pick: length {lengths[pick]:.5g} µs, r² {scores.r2[pick]:.4g}"
        if sem is not None and np.isfinite(sem[pick, 0]):
            label += f" ± {sem[pick, 0]:.3g}"
        top.axvline(lengths[pick], color="C3", linestyle="--", label=label)
    measured_r2 = np.where(sums[:, 0] > 0, scores.r2, np.nan)
    if sem is None:
        top.plot(lengths, measured_r2, "o", color="C0", markersize=4, label="Measured")
        bottom.plot(
            lengths,
            scores.lambda_,
            "s",
            color="C2",
            markersize=4,
            label="State kept between reads, λ (QND)",
        )
        bottom.plot(
            lengths,
            scores.reliability,
            "^",
            color="C4",
            markersize=4,
            label="Single-read reliability, R (SNR)",
        )
    else:
        top.errorbar(
            lengths,
            measured_r2,
            yerr=sem[:, 0],
            fmt="o",
            linestyle="none",
            color="C0",
            capsize=3,
            markersize=4,
            label="Measured",
        )
        bottom.errorbar(
            lengths,
            scores.lambda_,
            yerr=sem[:, 1],
            fmt="s",
            linestyle="none",
            color="C2",
            capsize=3,
            markersize=4,
            label="State kept between reads, λ (QND)",
        )
        bottom.errorbar(
            lengths,
            scores.reliability,
            yerr=sem[:, 2],
            fmt="^",
            linestyle="none",
            color="C4",
            capsize=3,
            markersize=4,
            label="Single-read reliability, R (SNR)",
        )
    low, high = bottom.get_ylim()
    bottom.set_ylim(min(0.0, low), max(1.0, high))
    top.legend(loc="best")
    bottom.legend(loc="best")
    return analysis
