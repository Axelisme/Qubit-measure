"""Sweep the ADC window and readout pulse together between five-read blocks."""

from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.ticker import LogLocator
from numpy.typing import NDArray
from pydantic import Field, field_validator
from zcu_tools.analysis.readout_tuning import (
    ReadoutTuningAnalysis,
    analyze_readout_tuning,
)
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.datafile import DataVariable
from zcu_tools.experiment import AxesSpec, DataMeta, Experiment, RunSpec
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime import (
    RunOptions,
    Schedule,
    SignalBuffer,
    run_acquire_reduced,
)
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    LogSweepCfg,
    Pulse,
    PulseReadout,
    TimelineBuilder,
    TimelineProgramV2,
)

from zcu_lab.v2.chain.ro_optimize.storage import FiveReadResult
from zcu_lab.v2.support.readout_tuning import (
    SUM_COUNT,
    TuningSelection,
    require_nonzero_readout_gain,
    require_tuning_waveform,
    resized_pulse_length,
    tuning_pick,
    tuning_reducer,
)

_LENGTH_DESCRIPTION = (
    "The sweep replaces the module's ADC window. Its original value only sets "
    "how much longer the pulse is than the window. The pulse changes by the same amount, "
    "keeping the trigger offset, post-delay and any flat_top ramps."
)


@dataclass(frozen=True)
class ReadoutTuneLengthResult(FiveReadResult):
    """Configured ADC window lengths in µs (cells,) and IQ sums (cells, 56).

    Both arrays are float64. Sums of normalized IQ follow readout_tuning_sums
    order, starting with the completed block count; unmeasured rows are NaN.
    """

    lengths: Annotated[NDArray[np.float64], DataMeta("Length", unit="µs")]
    sums: Annotated[NDArray[np.float64], DataMeta("sums", dims=("Length", "Statistic"))]


@dataclass(frozen=True)
class ReadoutTuneLengthAnalysis:
    """Selected length in µs and its unsmoothed r², both None if no cell is usable."""

    length: float | None
    r2: float | None
    selection: TuningSelection


class ReadoutTuneLengthCfg(ConfigBase):
    """Pulse modules and positive log-spaced ADC window endpoints.

    Reps counts five-read blocks per cell per round; one round scans every length.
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
            label="Readout",
            description="Use this module's gain, frequency and pulse timing. The sweep replaces its ADC window; the module window only sets the pulse-minus-window margin. Use const or flat_top.",
        ),
    ]
    length: Annotated[
        LogSweepCfg,
        FieldMeta(
            label="Readout length (log)",
            unit="µs",
            description=(
                "Set positive endpoints for the logarithmic sweep. "
                f"{_LENGTH_DESCRIPTION}"
            ),
        ),
    ]
    reps: Annotated[
        int,
        Field(gt=0),
        FieldMeta(
            label="Reps",
            unit="count",
            description="Number of five-read blocks per length per round.",
        ),
    ]
    rounds: Annotated[
        int,
        Field(gt=0),
        FieldMeta(
            label="Rounds", unit="count", description="Number of full length sweeps."
        ),
    ]

    _validate_waveform = field_validator("readout")(require_tuning_waveform)
    _validate_gain = field_validator("readout")(require_nonzero_readout_gain)

    @field_validator("length")
    @classmethod
    def _validate_length_sweep(cls, sweep: LogSweepCfg) -> LogSweepCfg:
        # LogSweepCfg guarantees nonzero endpoints of the same sign.
        if sweep.start < 0:
            raise ValueError("Length sweep endpoints must be positive.")
        return sweep


class ReadoutTuneLengthExp(Experiment[ReadoutTuneLengthResult, ReadoutTuneLengthCfg]):
    """Measure five-read repeatability while resizing generator and ADC together."""

    _NATIVE_V3: ClassVar[AxesSpec[ReadoutTuneLengthResult, ReadoutTuneLengthCfg]] = (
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
            cfg_schema_version="4.1",
        )
    )
    RUN_SPEC: ClassVar[RunSpec[ReadoutTuneLengthResult, ReadoutTuneLengthCfg]] = (
        RunSpec(
            tag=_NATIVE_V3.tag,
            result_type=ReadoutTuneLengthResult,
            cfg_type=ReadoutTuneLengthCfg,
            cfg_schema_version="4.1",
            labber_variables=("sums",),
            native_v3=_NATIVE_V3,
        )
    )

    def run(
        self, cfg: ReadoutTuneLengthCfg, /, *, context: RunContext
    ) -> ReadoutTuneLengthResult:
        """Play X then five reads per block with no added recovery wait.

        Scan every logarithmic ADC window once per round, reusing its program
        and keeping gain, frequency, pulse-minus-window margin, trigger offset
        and post-delay fixed. Normalize every read by the mean IQ and scalar RMS
        of up to four blocks from the first length in the first round; an invalid
        scale raises ValueError and compilation and acquisition errors propagate.
        Live and saved sums include only complete sweeps; before the first
        complete sweep all rows are NaN.
        """
        # 1. Show an empty sweep before starting acquisition.
        lengths = cfg.length.values()
        pooled_sums = np.full((len(lengths), SUM_COUNT), np.nan, dtype=np.float64)
        fig, _ = context.plots.subplots(
            2, 1, num="measurement", sharex=True, figsize=(12, 9)
        )
        top, bottom = fig.axes

        @context.plots.on_plot_thread
        def update(data: NDArray[np.float64]) -> tuple[Artist, ...]:
            _draw_length(top, bottom, lengths, data, live=True)
            return (fig,)

        update(pooled_sums)
        fig.show()

        # 2. Stage each sweep separately so a stopped cell cannot reach the totals.
        round_sums = SignalBuffer(pooled_sums.shape, dtype=np.float64)
        programs: dict[float, TimelineProgramV2] = {}
        reducer = tuning_reducer(cfg.readout.ro_ch)
        stopped = False

        def mark_stopped() -> None:
            # An acquire may stop without stopping its parent Schedule.
            nonlocal stopped
            stopped = True

        options = RunOptions(on_stop=mark_stopped)
        length_values = lengths.tolist()
        with Schedule(round_sums, scope=context.scope) as sched:
            for ir, _ in sched.repeat("round", cfg.rounds):
                completed_cells = 0
                # Reuse the same row slots every round; only newly acquired rows count.
                for length, step in sched.scan("length", length_values):
                    if length not in programs:
                        # Resizing either duration changes the following reads' timing.
                        readout = _readout_at_length(cfg, length)
                        builder = TimelineBuilder(
                            context.soccfg,
                            reps=cfg.reps,
                            relax_delay=0.0,
                            reps_innermost=True,
                        )
                        builder.emit(Pulse("qub_pulse", cfg.qub_pulse))
                        for _ in range(5):
                            builder.emit(readout)
                            builder.delay_by_timeline()
                            builder.delay_auto()
                        programs[length] = builder.build()
                    run_acquire_reduced(
                        step,
                        programs[length],
                        context.soc,
                        rounds=1,
                        reducer=reducer,
                        options=options,
                    )
                    if stopped:
                        break
                    completed_cells += 1

                # 3. Publish only after every length has contributed to this round.
                if completed_cells != len(length_values):
                    break
                if ir == 0:
                    pooled_sums[:] = round_sums.array
                else:
                    pooled_sums += round_sums.array
                update(pooled_sums)

        return ReadoutTuneLengthResult(lengths, pooled_sums)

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
        analysis = _draw_length(top, bottom, result.lengths, result.sums, live=False)
        fig.show()
        pick = tuning_pick(analysis, result.lengths)
        return ReadoutTuneLengthAnalysis(pick.value, pick.r2, pick.selection)


def _readout_at_length(cfg: ReadoutTuneLengthCfg, length: float) -> PulseReadout:
    readout = cfg.readout.model_copy(deep=True)
    readout.waveform.set_param("length", resized_pulse_length(cfg.readout, length))
    return PulseReadout(
        "readout",
        readout,
        ro_length=length,
    )


def _draw_length(
    top: Axes,
    bottom: Axes,
    lengths: NDArray[np.float64],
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
    bottom.xaxis.set_major_formatter("{x:g}")
    bottom.xaxis.set_minor_formatter("{x:g}")
    for ax in (top, bottom):
        ax.grid(visible=True, which="both", alpha=0.2)

    top.set_title("Readout length tuning")
    top.set_ylabel("Consecutive-read r²")
    top.tick_params(labelbottom=False)
    bottom.set(xlabel="Readout length (µs)", ylabel="λ or R")

    analysis = analyze_readout_tuning(sums)
    scores = analysis.scores
    if not live and (pick := analysis.selected_index) is not None:
        label = f"Pick: length {lengths[pick]:.5g} µs, r² {scores.r2[pick]:.4g}"
        top.axvline(lengths[pick], color="C3", linestyle="--", label=label)
    measured_r2 = np.where(scores.valid, scores.r2, np.nan)
    top.plot(lengths, measured_r2, "o", color="C0", markersize=4, label="Measured")
    bottom.plot(lengths, scores.lambda_, "s", color="C2", markersize=4, label="λ (QND)")
    bottom.plot(
        lengths, scores.reliability, "^", color="C4", markersize=4, label="R (SNR)"
    )
    # Keep a lone coordinate inside the shared log axes, even at a decade tick.
    if lengths.size == 1 and lengths[0] > 0:
        bottom.set_xlim(lengths[0] / 2, lengths[0] * 2)
    low, high = bottom.get_ylim()
    bottom.set_ylim(min(0.0, low), max(1.0, high))
    top.legend(loc="upper left", ncols=2)
    bottom.legend(loc="lower left", ncols=2)
    return analysis
