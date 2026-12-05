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
    readout_tuning_sums,
    score_readout_tuning,
)
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.datafile import DataVariable
from zcu_tools.experiment import AxesSpec, Experiment
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.shot_processing import AdditiveShotReducer, ShotIQ
from zcu_tools.program.v2 import Pulse, PulseReadout, TimelineBuilder

_READS = 5
_SUMS = 56
# After the pooled IQ sums: three round scores, their squares, and a valid count.
_ACQUISITION_COLUMNS = _SUMS + 7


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
                AxesSpec.Axis(label="Statistic", unit="", values=tuple(range(_SUMS))),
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
        window_change = cfg.readout_length - float(cfg.readout.ro_length)
        readout = PulseReadout(
            "readout",
            cfg.readout,
            gain=gain,
            freq=cfg.readout_freq,
            ro_length=cfg.readout_length,
            length=float(cfg.readout.waveform.length) + window_change
            if window_change
            else None,
        )

        # 2. Mix the state with X, then finish the generator and ADC timeline of each read.
        builder.emit(Pulse("qub_pulse", cfg.qub_pulse))
        for _ in range(_READS):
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

        # 3. Draw pooled scores and live-only round errors.
        fig, _ = context.plots.subplots(
            2, 1, num="measurement", sharex=True, figsize=(12, 9)
        )
        top, bottom = fig.axes

        @context.plots.on_plot_thread
        def update(data: NDArray[np.float64]) -> tuple[Artist, ...]:
            result = ReadoutTunePowerResult(gains, data[:, :_SUMS])
            _draw_tuning(
                (top, bottom), result, float(cfg.readout.gain), sem=_round_sem(data)
            )
            return (fig,)

        buffer = SignalBuffer(
            (len(gains), _ACQUISITION_COLUMNS), dtype=np.float64, on_update=update
        )
        update(buffer.array)
        fig.show()

        # 4. Accumulate on the acquisition side; discard live-only columns on return.
        def round_sums(shots: ShotIQ, mask: NDArray[np.bool_]) -> NDArray[np.float64]:
            if not mask.all():
                raise ValueError("Readout tuning requires unmasked five-read blocks")
            sums = readout_tuning_sums(shots[cfg.readout.ro_ch])
            scores = score_readout_tuning(sums)
            quantities = np.column_stack(
                (scores.r2, scores.lambda_, scores.reliability)
            )
            values = np.where(scores.valid[:, None], quantities, 0.0)
            return np.column_stack(
                (sums, values, values**2, scores.valid.astype(np.float64))
            )

        with Schedule(buffer, scope=context.scope) as sched:
            sched.run_acquire_summed(
                program,
                context.soc,
                rounds=cfg.rounds,
                reducer=AdditiveShotReducer(round_sums, (_ACQUISITION_COLUMNS,)),
            )
        return ReadoutTunePowerResult(gains, buffer.array[:, :_SUMS].copy())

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
        # 1. Draw the measured scores, actual selection curve and retention/reliability.
        fig, _ = plots.subplots(2, 1, num="fit", sharex=True, figsize=(12, 9))
        top, bottom = fig.axes
        current_gain = None if source.cfg is None else float(source.cfg.readout.gain)
        analysis = _draw_tuning((top, bottom), source.result, current_gain)
        fig.show()

        # 2. Publish just the candidate and its measured score, not the curves.
        if (pick := analysis.selected_index) is None:
            return ReadoutTunePowerAnalysis(None, None)
        return ReadoutTunePowerAnalysis(
            float(source.result.gains[pick]), float(analysis.scores.r2[pick])
        )


def _round_sem(data: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return sample SEM for r², λ and R at each gain; fewer than two rounds give NaN."""
    totals, squares = np.split(data[:, _SUMS:-1], 2, axis=1)
    count = data[:, -1:]
    means = np.divide(totals, count, out=np.zeros_like(totals), where=count > 0)
    centered_squares = np.maximum(squares - totals * means, 0.0)
    variance = np.divide(
        centered_squares,
        count * (count - 1),
        out=np.full_like(totals, np.nan),
        where=count > 1,
    )
    return np.sqrt(variance)


def _draw_tuning(
    panels: tuple[Axes, Axes],
    result: ReadoutTunePowerResult,
    current_gain: float | None,
    *,
    sem: NDArray[np.float64] | None = None,
) -> ReadoutTuningAnalysis:
    """Recompute the selection and render both panels, with round SEM only when supplied."""
    top, bottom = panels
    analysis = analyze_readout_tuning(result.sums)
    gains = result.gains
    # Axes.clear resets limits to [0, 1]. Reset both shared axes before restoring log.
    bottom.set_xscale("linear")
    for ax in panels:
        ax.clear()
    bottom.set_xscale("log")
    bottom.xaxis.set_minor_formatter(ScalarFormatter())
    for ax in panels:
        ax.grid(visible=True, which="both", alpha=0.2)
        if current_gain is not None and current_gain > 0:
            ax.axvline(current_gain, color="0.55", linestyle=":", label="Current gain")

    stage = "Analyze" if sem is None else "Live"
    top.set(
        title=f"Readout tuning · Power sweep · {stage}",
        ylabel="Repeatability of consecutive reads, r²",
    )
    top.tick_params(labelbottom=False)
    bottom.set(xlabel="Readout gain (a.u.)", ylabel="λ or R (r = λ·R)")

    scores = analysis.scores
    measured = result.sums[:, 0] > 0
    r2_err, retention_err, reliability_err = (
        (None, None, None) if sem is None else sem.T
    )
    smoothed = np.exp(np.where(scores.valid, analysis.smoothed_log_r2, np.nan))
    top.plot(gains, smoothed, color="C1", label="Smoothed (used for the pick)")
    if (pick := analysis.selected_index) is not None:
        label = f"Pick: gain {gains[pick]:.5g} a.u., r² {scores.r2[pick]:.4g}"
        if sem is not None and np.isfinite(sem[pick, 0]):
            label += f" ± {sem[pick, 0]:.3g}"
        top.axvline(gains[pick], color="C3", linestyle="--", label=label)
    _draw_points(
        top,
        gains,
        np.where(measured, scores.r2, np.nan),
        _Points("Measured", "o", "C0"),
        r2_err,
    )

    _draw_points(
        bottom,
        gains,
        scores.lambda_,
        _Points("State kept between reads, λ (QND)", "s", "C2"),
        retention_err,
    )
    _draw_points(
        bottom,
        gains,
        scores.reliability,
        _Points("Single-read reliability, R (SNR)", "^", "C4"),
        reliability_err,
    )
    low, high = bottom.get_ylim()
    bottom.set_ylim(min(0.0, low), max(1.0, high))
    top.legend(loc="best")
    bottom.legend(loc="best")
    return analysis


@dataclass(frozen=True)
class _Points:
    """Visible marker and identity for one IQ-derived quantity."""

    label: str
    marker: str
    color: str


def _draw_points(
    ax: Axes,
    gains: NDArray[np.float64],
    values: NDArray[np.float64],
    style: _Points,
    error: NDArray[np.float64] | None,
) -> None:
    """Plot unconnected points, adding capped bars only where error is finite."""
    if error is None:
        ax.plot(
            gains,
            values,
            style.marker,
            color=style.color,
            label=style.label,
            markersize=4,
        )
    else:
        ax.errorbar(
            gains,
            values,
            yerr=error,
            fmt=style.marker,
            linestyle="none",
            color=style.color,
            label=style.label,
            capsize=3,
            markersize=4,
        )
