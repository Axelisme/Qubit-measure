from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Annotated, Any, ClassVar

import numpy as np
from matplotlib.artist import Artist
from matplotlib.ticker import LogLocator
from numpy.typing import NDArray
from pydantic import Field
from pydantic.dataclasses import dataclass as pydantic_dataclass
from zcu_tools.analysis.failure import AnalysisFailed
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.datafile import Axis, Variable
from zcu_tools.experiment import AxesSpec, BaseResult, DataMeta, Experiment, RunSpec
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime import RunOptions, run_acquire_reduced
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.experiment.v2.utils.round_zcu import round_zcu_time
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    LogSweepCfg,
    Pulse,
    PulseReadout,
    Reset,
    TimelineBuilder,
)
from zcu_tools.program.v2.read_axes import product_sums
from zcu_tools.utils.process import SmoothingOptions, SmoothMethod, smooth_signal1d

from zcu_lab.v2.support import live_line

from .._stats import ReadoutStats, check_score_source, readout_scores


@dataclass(frozen=True)
class LengthResult(BaseResult):
    """ADC windows in µs and pooled cubic g/e statistics from complete sweeps.

    skew_penalty records the scoring weight. Score-only sources have saved_scores
    without statistics or a penalty. Incomplete sweeps do not contribute to stats.
    """

    lengths: Annotated[NDArray[np.float64], DataMeta("Readout Length", unit="us")]
    saved_scores: Annotated[
        NDArray[np.float64] | None,
        DataMeta("Signal", dims=("Readout Length",), unit="a.u."),
    ] = None
    stats: Annotated[
        ReadoutStats | None,
        DataMeta("IQ sums", dims=("Readout Length", "Prepared State")),
    ] = None
    skew_penalty: Annotated[float | None, DataMeta("Skew penalty", dims=())] = None

    def __post_init__(self) -> None:
        check_score_source(self.stats, self.saved_scores, self.skew_penalty, ge_axis=1)

    @property
    def signals(self) -> NDArray[np.float64]:
        """Return the SNR in window order, using the recorded penalty for cubic statistics."""
        return readout_scores(
            self.stats, self.saved_scores, self.skew_penalty, ge_axis=1
        )


def _labber_scores(result: LengthResult) -> dict[str, Variable]:
    axis = Axis("Readout Length", "s", result.lengths * 1e-6)
    return {"data": Variable(result.signals, (axis,), "a.u.")}


@pydantic_dataclass(frozen=True)
class LengthAnalyzeOptions:
    t0: Annotated[float | None, Field(ge=0)] = None
    smooth: float = 1.0
    smooth_method: SmoothMethod = "wavelet"
    wavelet: str = "sym4"
    wavelet_level: int = 0


@dataclass(frozen=True)
class LengthAnalysis:
    best_length: float


class LengthCfg(ConfigBase):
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
    length: Annotated[
        LogSweepCfg,
        FieldMeta(
            label="ADC window (log)",
            unit="µs",
            description="Set positive endpoints for the logarithmic sweep of the ADC integration window; the RF pulse stays fixed for this scan.",
        ),
    ]
    skew_penalty: Annotated[
        float,
        FieldMeta(
            label="IQ skew penalty weight",
            unit="a.u.",
            decimals=3,
            description="Set the penalty weight for asymmetric IQ distributions; zero disables the penalty.",
        ),
    ] = Field(default=0.0, ge=0.0)

    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter the number of shots per qubit preparation and setting in each round.",
        ),
    ]
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Number of software acquisition rounds.",
        ),
    ] = 1
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Qubit relaxation wait",
            unit="µs",
            decimals=3,
            description="Enter the qubit relaxation time in µs to wait after each preparation and readout.",
        ),
    ]


class LengthExp(Experiment[LengthResult, LengthCfg]):
    Options: ClassVar[type[LengthAnalyzeOptions]] = LengthAnalyzeOptions

    RUN_SPEC: ClassVar[RunSpec[LengthResult, LengthCfg]] = RunSpec(
        tag="twotone/ge/ro_optimize/length",
        result_type=LengthResult,
        cfg_type=LengthCfg,
        cfg_schema_version="3.1",
        labber_builder=_labber_scores,
        native_v3=AxesSpec(
            axes=(
                AxesSpec.Axis("lengths", label="Readout Length", unit="s", scale=1e-6),
            ),
            z=AxesSpec.Z("saved_scores", label="Signal", unit="a.u.", dtype=np.float64),
            result_type=LengthResult,
            cfg_type=LengthCfg,
            cfg_schema_version="3.1",
            tag="twotone/ge/ro_optimize/length",
        ),
    )

    def run(
        self,
        cfg: LengthCfg,
        *,
        context: RunContext,
        acquire_kwargs: dict[str, Any] | None = None,
    ) -> LengthResult:
        """Measure readout SNR versus the ADC integration window.

        Scan every geometrically spaced ADC window once per round, applying
        optional reset, omitting or applying qub_pulse, then reading out.
        Keep the RF pulse at the largest rounded window plus 0.11 us. Reject
        nonpositive endpoints and windows that round to zero on the ADC clock.
        Return lengths in us and moment-based SNR shaped (Nlength,), optionally
        reduced by skew_penalty. Both live and saved scores use only complete
        sweeps; before the first complete sweep every score is NaN.
        acquire_kwargs is forwarded to each run_acquire_reduced call.
        """
        # 1. Quantize the log-spaced windows independently on the ADC clock.
        soc, soccfg = context.soc, context.soccfg
        # LogSweepCfg guarantees nonzero endpoints of the same sign.
        if cfg.length.start < 0:
            raise ValueError("ADC window sweep endpoints must be positive.")
        lengths = round_zcu_time(
            cfg.length.values(),
            soccfg,
            ro_ch=cfg.readout.ro_ch,
        )
        if np.any(lengths <= 0):
            raise ValueError("ADC windows must be at least one ADC clock cycle.")
        pulse_length = float(lengths.max()) + 0.11

        # 2. Display the score for each integration window, not averaged state IQ.
        update = _show_live_snr(context.plots, lengths)

        # 3. Reuse each compiled window and its reducer across sweeps.
        @cache
        def prepare(length: float):
            readout = cfg.readout.model_copy(deep=True)
            readout.set_param("ro_length", length)
            readout.set_param("length", pulse_length)
            builder = TimelineBuilder(
                soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay
            )
            builder.add_loop("ge", 2)
            if cfg.reset is not None:
                builder.emit(Reset("reset", cfg.reset))
            with builder.branch(by="ge", align_timeline=False) as cases, cases.case(1):
                builder.emit(Pulse("qub_pulse", cfg.qub_pulse))
            builder.emit(PulseReadout("readout", readout))
            program = builder.build()
            return program, product_sums(program, ReadoutStats.axes)

        # Each row holds the ten cubic IQ sums for each of g and e.
        round_sums = SignalBuffer((len(lengths), 2, 10), dtype=np.float64)
        pooled_sums = np.full_like(round_sums.array, np.nan)
        has_complete_sweep = False
        stopped = False

        def mark_stopped() -> None:
            # An individual acquire can be cancelled without stopping its Schedule.
            nonlocal stopped
            stopped = True

        options = RunOptions(on_stop=mark_stopped)
        length_values = lengths.tolist()
        with Schedule(round_sums, scope=context.scope) as sched:
            for _ in sched.repeat("round", cfg.rounds):
                completed = 0
                # Scan the same row slots each round. Never merge a partially replaced buffer.
                for length, step in sched.scan("length", length_values):
                    program, reducer = prepare(length)
                    run_acquire_reduced(
                        step,
                        program,
                        soc,
                        reducer=reducer,
                        rounds=1,
                        options=options,
                        **(acquire_kwargs or {}),
                    )
                    if stopped:
                        break
                    completed += 1
                if completed != len(length_values):
                    break
                if not has_complete_sweep:
                    pooled_sums[:] = round_sums.array
                    has_complete_sweep = True
                else:
                    pooled_sums += round_sums.array
                update(
                    readout_scores(
                        ReadoutStats(pooled_sums), None, cfg.skew_penalty, ge_axis=1
                    )
                )

        return LengthResult(
            lengths, stats=ReadoutStats(pooled_sums), skew_penalty=cfg.skew_penalty
        )

    def analyze(
        self,
        source: RunRecord[LengthCfg, LengthResult],
        options: LengthAnalyzeOptions,
        *,
        plots: Plots,
    ) -> LengthAnalysis:
        """Choose the integration window from the smoothed SNR curve.

        options controls smoothing and t0 (us). None or zero selects pure SNR;
        positive t0 maximizes SNR/sqrt(length + t0), favoring shorter windows
        more strongly for smaller t0. Options reject negative t0 at construction.
        Raise AnalysisFailed if no complete sweep contributed a score. Other
        NaN scores become zero before smoothing. Return best_length in us and
        publish the figure. source.cfg may be None.
        """
        # 1. Optimize smoothed readout separation, optionally accounting for cycle-time overhead.
        result = source.result

        lengths, signals = result.lengths, result.signals

        snrs = np.abs(signals)

        if np.isnan(snrs).all():
            raise AnalysisFailed("No complete ADC window sweep to analyze.")
        snrs[np.isnan(snrs)] = 0.0

        snrs = smooth_signal1d(
            snrs,
            options=SmoothingOptions(
                method=options.smooth_method,
                sigma=options.smooth,
                wavelet=options.wavelet,
                wavelet_level=options.wavelet_level,
            ),
            axis=0,
        )

        if options.t0 is None or options.t0 == 0.0:
            max_id = np.argmax(snrs)
        else:
            max_id = np.argmax(snrs / np.sqrt(lengths + options.t0))

        max_length = float(lengths[max_id])
        max_snr = float(snrs[max_id])

        # 2. Inspect the chosen integration window on the smoothed SNR curve.
        fig, ax = plots.subplots(num="fit", figsize=(12, 9))
        fig.suptitle("ADC window sweep")
        raw = np.abs(signals)
        ax.plot(lengths, raw, "o-", color="C0", label="Measured SNR")
        ax.axvline(max_length, color="C3", ls="--", label="Selected setting")
        ax.set(xlabel="ADC window (µs)", ylabel="g/e IQ separation SNR")
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(LogLocator(subs=(2, 5)))
        ax.xaxis.set_major_formatter("{x:g}")
        ax.xaxis.set_minor_formatter("{x:g}")
        objective = "Maximizes selection SNR"
        if options.t0:
            objective = f"Maximizes SNR / √(window + {options.t0:g} µs)"
        ax.set_title(
            f"Selected ADC window = {max_length:.6g} µs\n"
            f"Selection SNR = {max_snr:.2f}"
            f" · {objective}"
        )
        ax.legend(loc="lower right")

        return LengthAnalysis(max_length)


def _show_live_snr(plots: Plots, lengths: NDArray[np.float64]):
    """Show an empty log-spaced sweep and return its score-update callback."""
    fig, ax = plots.subplots(num="measurement", figsize=(12, 9))
    fig.suptitle("ADC window sweep")
    ax.set(xlabel="ADC window (µs)", ylabel="g/e IQ separation SNR")
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(LogLocator(subs=(2, 5)))
    ax.xaxis.set_major_formatter("{x:g}")
    ax.xaxis.set_minor_formatter("{x:g}")
    line = live_line(ax)
    ax.lines[0].set_marker("o")

    # Show the configured range even before any score can set the axis limits.
    ax.update_datalim(np.column_stack((lengths, np.zeros_like(lengths))), updatey=False)
    ax.autoscale_view(scaley=False)
    fig.show()

    @plots.on_plot_thread
    def update(data: NDArray[np.float64]) -> tuple[Artist, ...]:
        return line.set(lengths, np.abs(data))

    return update
