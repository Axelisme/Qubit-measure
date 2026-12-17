"""Sweep readout gain using the repeatability of five consecutive reads."""

from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter, LogLocator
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
    TuningSelection,
    require_tuning_waveform,
    resized_pulse_length,
    tuning_pick,
    tuning_reducer,
)


@dataclass(frozen=True)
class ReadoutTunePowerResult:
    """Actual gains in a.u. (cells,) and the pooled IQ sums (cells, 56).

    Both arrays are float64. Sums of normalized IQ follow readout_tuning_sums
    order, starting with the completed block count; unmeasured rows are NaN.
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
    """Modules, same-sign log-spaced gain endpoints, and fixed readout settings.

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
            description="Supply readout timing and original gain. Use const or flat_top.",
        ),
    ]
    gain: Annotated[
        SweepCfg,
        FieldMeta(
            label="Gain",
            unit="a.u.",
            decimals=5,
            description=(
                "Use nonzero endpoints of the same sign, each with magnitude "
                "at most 1, for the logarithmic sweep."
            ),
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

    _validate_readout = field_validator("readout")(require_tuning_waveform)

    @field_validator("gain")
    @classmethod
    def _validate_gain_sweep(cls, sweep: SweepCfg) -> SweepCfg:
        if not (0 < abs(sweep.start) <= 1 and 0 < abs(sweep.stop) <= 1):
            raise ValueError(
                "Gain sweep endpoints must be nonzero with magnitude at most 1."
            )
        if (sweep.start < 0) != (sweep.stop < 0):
            raise ValueError("Gain sweep endpoints must have the same sign.")
        return sweep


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
            # Negative gain endpoints are not valid under the original cfg validator.
            cfg_schema_version="3.1",
        )
    )

    def run(
        self, cfg: ReadoutTunePowerCfg, /, *, context: RunContext
    ) -> ReadoutTunePowerResult:
        """Play X, then five reads with the module's timing and no block recovery wait.

        Sweep the configured gains and hold frequency and ADC length fixed. Pool
        completed rounds only and plot the pooled scores as points. Before summing,
        normalize every read with one reference for the whole measurement: the mean
        IQ and scalar RMS distance to that mean from up to the first four five-read
        blocks of the first cell in the first round. A zero or nonfinite scale
        raises ValueError. Compile and acquisition errors propagate; cancellation
        keeps completed sums.
        """
        # 1. Compile the logarithmic sweep with the configured readout window.
        requested = np.geomspace(cfg.gain.start, cfg.gain.stop, cfg.gain.expts)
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

        # 3. Pool the completed blocks and plot their scores.
        fig, _ = context.plots.subplots(
            2, 1, num="measurement", sharex=True, figsize=(12, 9)
        )
        top, bottom = fig.axes

        @context.plots.on_plot_thread
        def update(data: NDArray[np.float64]) -> tuple[Artist, ...]:
            _draw_power(top, bottom, gains, data, live=True)
            return (fig,)

        buffer = SignalBuffer(
            (len(gains), SUM_COUNT), dtype=np.float64, on_update=update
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
        return ReadoutTunePowerResult(gains, buffer.array.copy())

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
        analysis = _draw_power(top, bottom, result.gains, result.sums, live=False)
        fig.show()
        pick = tuning_pick(analysis, result.gains)
        return ReadoutTunePowerAnalysis(pick.value, pick.r2, pick.selection)


def _draw_power(
    top: Axes,
    bottom: Axes,
    gains: NDArray[np.float64],
    sums: NDArray[np.float64],
    *,
    live: bool,
) -> ReadoutTuningAnalysis:
    """Draw the pooled scores, marking the selected cell only after Run."""
    # Clear both shared axes before setting the scale and redrawing this round.
    bottom.set_xscale("linear")
    for ax in (top, bottom):
        ax.clear()
    bottom.set_xscale("log")
    bottom.xaxis.set_minor_locator(LogLocator(subs=(2, 5)))
    # Place points by magnitude without changing the gain values used for picks.
    gain_magnitudes = np.abs(gains)
    gain_sign = -1 if np.any(gains < 0) else 1
    gain_formatter = FuncFormatter(
        lambda magnitude, _: FuncFormatter.fix_minus(f"{gain_sign * magnitude:g}")
    )
    bottom.xaxis.set_major_formatter(gain_formatter)
    bottom.xaxis.set_minor_formatter(gain_formatter)
    for ax in (top, bottom):
        ax.grid(visible=True, which="both", alpha=0.2)

    top.set_title("Readout power tuning")
    top.set_ylabel("Consecutive-read r²")
    top.tick_params(labelbottom=False)
    bottom.set(xlabel="Readout gain (a.u.)", ylabel="λ or R")

    analysis = analyze_readout_tuning(sums)
    scores = analysis.scores
    if not live and (pick := analysis.selected_index) is not None:
        gain_label = FuncFormatter.fix_minus(f"{gains[pick]:.5g}")
        label = f"Pick: gain {gain_label} a.u., r² {scores.r2[pick]:.4g}"
        top.axvline(gain_magnitudes[pick], color="C3", linestyle="--", label=label)
    measured_r2 = np.where(scores.valid, scores.r2, np.nan)
    top.plot(
        gain_magnitudes, measured_r2, "o", color="C0", markersize=4, label="Measured"
    )
    bottom.plot(
        gain_magnitudes, scores.lambda_, "s", color="C2", markersize=4, label="λ (QND)"
    )
    bottom.plot(
        gain_magnitudes,
        scores.reliability,
        "^",
        color="C4",
        markersize=4,
        label="R (SNR)",
    )
    # Keep a lone coordinate inside the shared log axes, even at a decade tick.
    if gain_magnitudes.size == 1 and gain_magnitudes[0] > 0:
        bottom.set_xlim(gain_magnitudes[0] / 2, gain_magnitudes[0] * 2)
    low, high = bottom.get_ylim()
    bottom.set_ylim(min(0.0, low), max(1.0, high))
    top.legend(loc="upper left", ncols=2)
    bottom.legend(loc="lower left", ncols=2)
    return analysis
