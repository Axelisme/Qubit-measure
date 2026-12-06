"""Sweep the common generator and ADC frequency for five consecutive reads."""

from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from numpy.typing import NDArray
from pydantic import Field, field_validator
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
from zcu_tools.program.v2 import Pulse, PulseReadout, SweepCfg, TimelineBuilder

from zcu_lab.v2.support.readout_tuning import (
    SUM_COUNT,
    TUNING_BUFFER_COLUMNS,
    TuningSelection,
    resized_pulse_length,
    tuning_pick,
    tuning_reducer,
    tuning_round_sem,
)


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
    freq: Annotated[
        SweepCfg,
        FieldMeta(
            label="Frequency",
            unit="MHz",
            decimals=3,
            description="Set the linear readout frequency sweep with at least 31 points.",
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

    @field_validator("freq")
    @classmethod
    def _require_frequency_cells(cls, sweep: SweepCfg) -> SweepCfg:
        if sweep.expts < 31:
            raise ValueError("Readout tuning requires at least 31 frequency points.")
        return sweep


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
        freq = builder.add_sweep("freq", cfg.freq)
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
        builder.emit(Pulse("qub_pulse", cfg.qub_pulse))
        for _ in range(5):
            builder.emit(readout)
            builder.delay_by_timeline()
            builder.delay_auto()
        program = builder.build()
        freqs = np.asarray(
            program.get_pulse_param(
                readout.pulse.pulse_name(program), "freq", as_array=True
            ),
            dtype=np.float64,
        )

        fig, _ = context.plots.subplots(
            2, 1, num="measurement", sharex=True, figsize=(12, 9)
        )
        top, bottom = fig.axes

        @context.plots.on_plot_thread
        def update(data: NDArray[np.float64]) -> tuple[Artist, ...]:
            _draw_freq(
                top,
                bottom,
                freqs,
                data[:, :SUM_COUNT],
                sem=tuning_round_sem(data),
            )
            return (fig,)

        buffer = SignalBuffer(
            (len(freqs), TUNING_BUFFER_COLUMNS), dtype=np.float64, on_update=update
        )
        update(buffer.array)
        fig.show()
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

        Pass None for options. The saved Run cfg is not needed.
        """
        del options
        result = source.result
        fig, _ = plots.subplots(2, 1, num="fit", sharex=True, figsize=(12, 9))
        top, bottom = fig.axes
        analysis = _draw_freq(top, bottom, result.freqs, result.sums)
        fig.show()
        pick = tuning_pick(analysis, result.freqs)
        return ReadoutTuneFreqAnalysis(pick.value, pick.r2, pick.selection)


def _draw_freq(
    top: Axes,
    bottom: Axes,
    freqs: NDArray[np.float64],
    sums: NDArray[np.float64],
    *,
    sem: NDArray[np.float64] | None = None,
) -> ReadoutTuningAnalysis:
    # Clear both shared axes before setting the scale and redrawing this round.
    bottom.set_xscale("linear")
    for ax in (top, bottom):
        ax.clear()
    bottom.ticklabel_format(axis="x", style="plain", useOffset=False)
    for ax in (top, bottom):
        ax.grid(visible=True, which="both", alpha=0.2)

    stage = "Analyze" if sem is None else "Live"
    top.set(
        title=f"Readout tuning · Frequency sweep · {stage}",
        ylabel="Repeatability of consecutive reads, r²",
    )
    top.tick_params(labelbottom=False)
    bottom.set(xlabel="Readout frequency (MHz)", ylabel="λ or R (r = λ·R)")

    analysis = analyze_readout_tuning(sums)
    scores = analysis.scores
    smoothed = np.exp(np.where(scores.valid, analysis.smoothed_log_r2, np.nan))
    top.plot(freqs, smoothed, color="C1", label="Smoothed (used for the pick)")
    if (pick := analysis.selected_index) is not None:
        label = f"Pick: frequency {freqs[pick]:.9g} MHz, r² {scores.r2[pick]:.4g}"
        if sem is not None and np.isfinite(sem[pick, 0]):
            label += f" ± {sem[pick, 0]:.3g}"
        top.axvline(freqs[pick], color="C3", linestyle="--", label=label)
    measured_r2 = np.where(sums[:, 0] > 0, scores.r2, np.nan)
    if sem is None:
        top.plot(freqs, measured_r2, "o", color="C0", markersize=4, label="Measured")
        bottom.plot(
            freqs,
            scores.lambda_,
            "s",
            color="C2",
            markersize=4,
            label="State kept between reads, λ (QND)",
        )
        bottom.plot(
            freqs,
            scores.reliability,
            "^",
            color="C4",
            markersize=4,
            label="Single-read reliability, R (SNR)",
        )
    else:
        top.errorbar(
            freqs,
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
            freqs,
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
            freqs,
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
