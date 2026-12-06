"""Sweep readout gain using the repeatability of five consecutive reads."""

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
        builder.emit(Pulse("qub_pulse", cfg.qub_pulse))
        for _ in range(5):
            builder.emit(readout)
            builder.delay_by_timeline()
            builder.delay_auto()
        program = builder.build()
        gains = np.asarray(
            program.get_pulse_param(
                readout.pulse.pulse_name(program), "gain", as_array=True
            ),
            dtype=np.float64,
        )

        # 3. Accumulate pooled IQ sums and round errors; only the sums leave Run.
        fig, _ = context.plots.subplots(
            2, 1, num="measurement", sharex=True, figsize=(12, 9)
        )
        top, bottom = fig.axes

        @context.plots.on_plot_thread
        def update(data: NDArray[np.float64]) -> tuple[Artist, ...]:
            _draw_power(
                top,
                bottom,
                gains,
                data[:, :SUM_COUNT],
                sem=tuning_round_sem(data),
            )
            return (fig,)

        buffer = SignalBuffer(
            (len(gains), TUNING_BUFFER_COLUMNS), dtype=np.float64, on_update=update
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
        return ReadoutTunePowerResult(gains, buffer.array[:, :SUM_COUNT].copy())

    def analyze(
        self,
        source: RunRecord[ReadoutTunePowerCfg, ReadoutTunePowerResult],
        options: None,
        *,
        plots: Plots,
    ) -> ReadoutTunePowerAnalysis:
        """Recompute the gain choice from the pooled sums and draw points without bars.

        Pass None for options. The saved Run cfg is not needed.
        """
        del options
        result = source.result
        fig, _ = plots.subplots(2, 1, num="fit", sharex=True, figsize=(12, 9))
        top, bottom = fig.axes
        analysis = _draw_power(top, bottom, result.gains, result.sums)
        fig.show()
        pick = tuning_pick(analysis, result.gains)
        return ReadoutTunePowerAnalysis(pick.value, pick.r2, pick.selection)


def _draw_power(
    top: Axes,
    bottom: Axes,
    gains: NDArray[np.float64],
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
        title=f"Readout tuning · Power sweep · {stage}",
        ylabel="Repeatability of consecutive reads, r²",
    )
    top.tick_params(labelbottom=False)
    bottom.set(xlabel="Readout gain (a.u.)", ylabel="λ or R (r = λ·R)")

    analysis = analyze_readout_tuning(sums)
    scores = analysis.scores
    smoothed = np.exp(np.where(scores.valid, analysis.smoothed_log_r2, np.nan))
    top.plot(gains, smoothed, color="C1", label="Smoothed (used for the pick)")
    if (pick := analysis.selected_index) is not None:
        label = f"Pick: gain {gains[pick]:.5g} a.u., r² {scores.r2[pick]:.4g}"
        if sem is not None and np.isfinite(sem[pick, 0]):
            label += f" ± {sem[pick, 0]:.3g}"
        top.axvline(gains[pick], color="C3", linestyle="--", label=label)
    measured_r2 = np.where(sums[:, 0] > 0, scores.r2, np.nan)
    if sem is None:
        top.plot(gains, measured_r2, "o", color="C0", markersize=4, label="Measured")
        bottom.plot(
            gains,
            scores.lambda_,
            "s",
            color="C2",
            markersize=4,
            label="State kept between reads, λ (QND)",
        )
        bottom.plot(
            gains,
            scores.reliability,
            "^",
            color="C4",
            markersize=4,
            label="Single-read reliability, R (SNR)",
        )
    else:
        top.errorbar(
            gains,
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
            gains,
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
            gains,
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
