"""Map the repeatability of five consecutive reads versus frequency and gain."""

from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.ticker import (
    FuncFormatter,
    LogLocator,
    MaxNLocator,
    NullLocator,
    StrMethodFormatter,
)
from numpy.typing import NDArray
from pydantic import Field, field_validator
from zcu_tools.analysis.readout_tuning import (
    ReadoutTuningMapAnalysis,
    ReadoutTuningScores,
    analyze_readout_tuning_map,
    score_readout_tuning,
)
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.datafile import DataVariable
from zcu_tools.experiment import AxesSpec, DataMeta, Experiment, RunSpec
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime import run_acquire_reduced
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    LogSweepCfg,
    Pulse,
    PulseReadout,
    SweepCfg,
    TimelineBuilder,
)

from zcu_lab.v2.chain.ro_optimize.storage import FiveReadResult
from zcu_lab.v2.support.readout_tuning import (
    SUM_COUNT,
    require_tuning_gain_sweep,
    require_tuning_waveform,
    sweep_bound_note,
    tuning_reducer,
)

_TITLE = "Readout frequency and gain tuning"


@dataclass(frozen=True)
class ReadoutTuneFreqGainResult(FiveReadResult):
    """Compiled frequencies (MHz), signed gains (a.u.), and pooled IQ sums.

    All arrays are float64. Sums have shape (freqs, gains, 56) in
    readout_tuning_sums order; unmeasured cells contain NaN.
    """

    freqs: Annotated[NDArray[np.float64], DataMeta("Frequency", unit="MHz")]
    gains: Annotated[NDArray[np.float64], DataMeta("Gain", unit="a.u.")]
    sums: Annotated[
        NDArray[np.float64], DataMeta("sums", dims=("Frequency", "Gain", "Statistic"))
    ]


@dataclass(frozen=True)
class ReadoutTuneFreqGainAnalysis:
    """Selected frequency (MHz), signed gain (a.u.), and unsmoothed r².

    freq, gain and r2 are all None if no cell can be picked. valid_cells
    counts cells eligible for selection and total_cells includes unmeasured
    cells. bound_notes lists the measured endpoints hit by the pick.
    """

    freq: float | None
    gain: float | None
    r2: float | None
    valid_cells: int
    total_cells: int
    bound_notes: tuple[str, ...]


class ReadoutTuneFreqGainCfg(ConfigBase):
    """X and readout modules, linear MHz frequencies and signed geometric gains.

    Gain endpoints must share a sign and have magnitudes in (0, 1]. Use
    const or flat_top readout; the selected module supplies the fixed timing.
    Reps counts five-read blocks per grid cell; rounds counts full sweeps.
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
            description="Use const or flat_top with the desired ADC window and pulse timing.",
        ),
    ]
    freq: Annotated[
        SweepCfg,
        FieldMeta(
            label="Readout frequency",
            unit="MHz",
            decimals=3,
            description="Set the linear readout frequency sweep.",
        ),
    ]
    gain: Annotated[
        LogSweepCfg,
        FieldMeta(
            label="Readout gain (log)",
            unit="a.u.",
            decimals=5,
            description="Set same-sign nonzero endpoints with magnitude at most 1 for the logarithmic sweep.",
        ),
    ]
    reps: Annotated[
        int,
        Field(gt=0),
        FieldMeta(
            label="Reps",
            unit="count",
            description="Number of five-read blocks per cell per round.",
        ),
    ]
    rounds: Annotated[
        int,
        Field(gt=0),
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Number of full frequency and gain sweeps.",
        ),
    ] = 1

    _validate_readout = field_validator("readout")(require_tuning_waveform)

    _validate_gain_sweep = field_validator("gain")(require_tuning_gain_sweep)


class ReadoutTuneFreqGainExp(
    Experiment[ReadoutTuneFreqGainResult, ReadoutTuneFreqGainCfg]
):
    """Measure and map five-read repeatability at fixed readout timing."""

    _NATIVE_V3: ClassVar[
        AxesSpec[ReadoutTuneFreqGainResult, ReadoutTuneFreqGainCfg]
    ] = AxesSpec(
        axes=(
            AxesSpec.Axis(label="Statistic", unit="", values=tuple(range(SUM_COUNT))),
            AxesSpec.Axis("gains", label="Gain", unit="a.u."),
            AxesSpec.Axis("freqs", label="Frequency", unit="Hz", scale=1e6),
        ),
        z=AxesSpec.Z("sums", label="Five-read sums", unit="", dtype=np.float64),
        result_type=ReadoutTuneFreqGainResult,
        cfg_type=ReadoutTuneFreqGainCfg,
        tag="readout_tune_freq_gain",
        data_variable=DataVariable("sums"),
        cfg_schema_version="3.1",
    )
    RUN_SPEC: ClassVar[RunSpec[ReadoutTuneFreqGainResult, ReadoutTuneFreqGainCfg]] = (
        RunSpec(
            tag=_NATIVE_V3.tag,
            result_type=ReadoutTuneFreqGainResult,
            cfg_type=ReadoutTuneFreqGainCfg,
            cfg_schema_version="3.1",
            labber_variables=("sums",),
            native_v3=_NATIVE_V3,
        )
    )

    def run(
        self, cfg: ReadoutTuneFreqGainCfg, /, *, context: RunContext
    ) -> ReadoutTuneFreqGainResult:
        """Play X then five reads per block with no additional recovery wait.

        Sweep the generator and ADC frequencies together, with an inner
        geometric gain sweep. Plot pooled scores after each complete round.
        Normalize all IQ with the first cell's mean and RMS distance from up to
        four blocks of the first round. A zero or nonfinite scale raises
        ValueError. A gain that rounds to zero raises ValueError before any
        acquisition. Compilation and acquisition errors propagate; cancellation
        retains only complete rounds.
        """
        # 1. Probe readout repeatability with five consecutive reads after each X pulse.
        builder = TimelineBuilder(
            context.soccfg, reps=cfg.reps, relax_delay=0.0, reps_innermost=True
        )
        freq = builder.add_sweep("freq", cfg.freq)
        gain = builder.add_table_sweep("gain", cfg.gain.values().tolist())
        readout = PulseReadout("readout", cfg.readout, freq=freq, gain=gain)
        builder.emit(Pulse("qub_pulse", cfg.qub_pulse))
        for _ in range(5):
            builder.emit(readout)
            builder.delay_by_timeline()
            builder.delay_auto()
        program = builder.build()

        # 2. Use the hardware-quantized coordinates for the map and result.
        pulse_name = readout.pulse.pulse_name(program)
        freqs = np.atleast_1d(
            np.asarray(
                program.get_pulse_param(pulse_name, "freq", as_array=True),
                dtype=np.float64,
            )
        )
        gains = np.asarray(
            program.get_pulse_param(pulse_name, "gain", as_array=True), dtype=np.float64
        )
        _reject_rounded_zero_gain(gains, cfg.gain)

        # 3. Show readout scores as complete sweeps accumulate.
        fig, _ = context.plots.subplots(
            num="measurement", figsize=(12, 9), layout="constrained"
        )

        @context.plots.on_plot_thread
        def update(data: NDArray[np.float64]) -> tuple[Artist, ...]:
            nonlocal plotted_sums
            # The final publish can repeat the same sums; a retry can repeat only the count.
            if np.array_equal(data, plotted_sums, equal_nan=True):
                return ()
            plotted_sums = data
            result = ReadoutTuneFreqGainResult(freqs, gains, data)
            _draw_map(fig, result, score_readout_tuning(data), selected=None)
            return (fig,)

        buffer = SignalBuffer(
            (len(freqs), len(gains), SUM_COUNT),
            dtype=np.float64,
            on_update=update,
            update_interval=None,
        )
        plotted_sums = buffer.array.copy()
        empty = ReadoutTuneFreqGainResult(freqs, gains, plotted_sums)
        _draw_map(fig, empty, score_readout_tuning(empty.sums), selected=None)
        fig.show()

        # 4. Keep only completed sweeps if acquisition stops.
        with Schedule(buffer, scope=context.scope) as sched:
            run_acquire_reduced(
                sched,
                program,
                context.soc,
                rounds=cfg.rounds,
                reducer=tuning_reducer(cfg.readout.ro_ch),
            )
        return ReadoutTuneFreqGainResult(freqs, gains, buffer.array.copy())

    def analyze(
        self,
        source: RunRecord[ReadoutTuneFreqGainCfg, ReadoutTuneFreqGainResult],
        options: None,
        *,
        plots: Plots,
    ) -> ReadoutTuneFreqGainAnalysis:
        """Pick on gain-smoothed log r² and mark the cell on all three maps.

        Pass None for options. Analysis and plots use only the saved result,
        so the run cfg can be absent. No valid score yields no pick.
        """
        # 1. Find a peak that persists across nearby gains at the same frequency.
        del options
        result = source.result
        analysis = analyze_readout_tuning_map(result.sums)

        # 2. Show the selected setting in the context of all three scores.
        fig, _ = plots.subplots(num="fit", figsize=(12, 9), layout="constrained")
        _draw_map(fig, result, analysis.scores, selected=analysis.selected)
        fig.show()
        return _pick_summary(result, analysis)


def _reject_rounded_zero_gain(gains: NDArray[np.float64], sweep: LogSweepCfg) -> None:
    # A log sweep is monotone, so a zero always includes an endpoint.
    for endpoint, requested, compiled in (
        ("Start", sweep.start, gains[0]),
        ("Stop", sweep.stop, gains[-1]),
    ):
        if compiled == 0:
            raise ValueError(
                f"Readout gain {endpoint} ({requested:g} a.u.) rounds to zero on this "
                "hardware; increase its absolute value."
            )


def _pick_summary(
    result: ReadoutTuneFreqGainResult, analysis: ReadoutTuningMapAnalysis
) -> ReadoutTuneFreqGainAnalysis:
    valid_cells = int(np.count_nonzero(analysis.scores.valid))
    total_cells = analysis.scores.valid.size
    cell = analysis.selected
    if cell is None:
        return ReadoutTuneFreqGainAnalysis(
            None, None, None, valid_cells, total_cells, ()
        )
    f, g = cell
    freq, gain = float(result.freqs[f]), float(result.gains[g])
    notes = (
        sweep_bound_note("Frequency", freq, result.freqs),
        sweep_bound_note("Gain", gain, result.gains),
    )
    return ReadoutTuneFreqGainAnalysis(
        freq,
        gain,
        float(analysis.scores.r2[cell]),
        valid_cells,
        total_cells,
        tuple(note for note in notes if note is not None),
    )


def _cell_edges(
    centers: NDArray[np.float64], *, singleton_halfwidth: float
) -> NDArray[np.float64]:
    """Place cell edges halfway between centers, with room around a single coordinate."""
    if np.all(centers == centers[0]):
        return np.linspace(
            centers[0] - singleton_halfwidth,
            centers[0] + singleton_halfwidth,
            len(centers) + 1,
        )
    half_gaps = np.diff(centers) / 2
    return np.r_[
        centers[0] - half_gaps[0], centers[:-1] + half_gaps, centers[-1] + half_gaps[-1]
    ]


def _draw_map(
    fig: Figure,
    result: ReadoutTuneFreqGainResult,
    scores: ReadoutTuningScores,
    *,
    selected: tuple[int, int] | None,
) -> None:
    # Rebuild the panels together: both the r² range and the R extension can
    # change as completed rounds are pooled.
    fig.clear()
    fig.suptitle(_TITLE)
    grid = fig.add_gridspec(2, 2, width_ratios=(1.5, 1))
    main = fig.add_subplot(grid[:, 0])
    qnd = fig.add_subplot(grid[0, 1])
    snr = fig.add_subplot(grid[1, 1])
    r2_max = float(np.max(scores.r2, initial=0.0))
    panels = (
        (main, scores.r2, "Consecutive-read r²", r2_max or 1.0, "neither"),
        (qnd, scores.lambda_, "λ (QND)", 1.0, "neither"),
        (
            snr,
            scores.reliability,
            "R (SNR)",
            1.0,
            "max" if np.any(scores.reliability > 1.0) else "neither",
        ),
    )

    freq_edges = _cell_edges(result.freqs, singleton_halfwidth=0.001)
    # Midpoints in log magnitude put geometric gain samples at cell centers.
    gain_edges = np.exp(
        _cell_edges(np.log(np.abs(result.gains)), singleton_halfwidth=0.1)
    )
    gain_sign = float(np.sign(result.gains[0]))

    for ax, values, label, vmax, extend in panels:
        mesh = ax.pcolormesh(
            freq_edges,
            gain_edges,
            np.ma.array(values.T, mask=~scores.valid.T),
            cmap="viridis",
            vmin=0,
            vmax=vmax,
            shading="flat",
            rasterized=True,
        )
        mesh.cmap = mesh.cmap.with_extremes(bad="0.85")
        ax.set_yscale("log")
        if gain_edges.max() / gain_edges.min() < 10:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        else:
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5), numticks=8))
        ax.yaxis.set_major_formatter(
            FuncFormatter(
                lambda magnitude, _: FuncFormatter.fix_minus(
                    f"{gain_sign * magnitude:g}"
                )
            )
        )
        ax.yaxis.set_minor_locator(NullLocator())
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        if ax is not main:
            # Absolute MHz labels need space in each narrower panel.
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        if 0.01 <= np.ptp(result.freqs) <= 1.2:
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
        ax.grid(False)
        ax.set(xlabel="Readout frequency (MHz)", ylabel="Readout gain (a.u.)")
        fig.colorbar(mesh, ax=ax, label=label, extend=extend)

    if selected is not None:
        f, g = selected
        freq, gain = result.freqs[f], result.gains[g]
        label = (
            f"Pick: {freq:.3f} MHz, gain {gain:.5f} a.u., r² {scores.r2[selected]:.3f}"
        )
        for ax, *_ in panels:
            ax.plot(
                freq,
                abs(gain),
                "*",
                color="red",
                markeredgecolor="white",
                markersize=18,
                clip_on=False,
                label=label,
                zorder=6,
            )
        main.legend(loc="lower left", fontsize=11)
