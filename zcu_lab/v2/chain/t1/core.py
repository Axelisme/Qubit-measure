"""Measure T1 readout-chain statistics without a qubit drive pulse."""

from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.container import Container
from matplotlib.figure import Figure
from matplotlib.transforms import BboxBase, ScaledTranslation
from numpy.typing import NDArray
from pydantic import Field
from zcu_tools.analysis.readout_chain_stats import (
    READOUT_CHAIN_STATISTICS,
    ReadoutChainSums,
)
from zcu_tools.analysis.readout_chain_t1 import (
    ReadoutChainT1PlotData,
    fit_readout_chain_t1,
)
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.experiment import (
    Experiment,
    GroupedAxesSpec,
    GroupedLoadData,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import PulseReadout, SweepCfg, TimelineBuilder

from zcu_lab.v2.support.readout_chain import (
    acquire_readout_chain,
    append_readout_chain_cycle,
)
from zcu_lab.v2.support.readout_chain_figures import draw_chain_transitions
from zcu_lab.v2.support.readout_chain_t1 import T1Sampling, add_t1_wait_sweep

from ._report import ReadoutChainT1Analysis as ReadoutChainT1Analysis
from ._report import report_readout_chain_t1, result_box


class ReadoutChainT1Cfg(ConfigBase):
    """Single-tone readout, wait sweep in µs, and acquisition counts.

    readout configures all sixteen reads in a cycle. delay is the wait before
    each pair. sampling chooses linear points or points concentrated early in
    the decay. reps counts cycles per point per round; rounds counts repeated
    acquisitions. Both counts must be positive. There is no inter-cycle wait.
    """

    readout: Annotated[PulseReadout.Cfg, FieldMeta(label="Readout")]
    delay: Annotated[
        SweepCfg,
        FieldMeta(label="Wait before each read pair", unit="µs"),
    ]
    sampling: Annotated[
        T1Sampling,
        FieldMeta(
            label="Sampling",
            description="Use linear spacing or concentrate points early in the decay.",
        ),
    ] = "linear"
    reps: Annotated[
        int,
        Field(gt=0),
        FieldMeta(
            label="Reps",
            unit="count",
            description=(
                "Number of repetitions per round. Each repetition runs one cycle "
                "of eight wait–read–read segments."
            ),
        ),
    ] = 1000
    rounds: Annotated[
        int,
        Field(gt=0),
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Number of software acquisition rounds.",
        ),
    ] = 10


@dataclass(frozen=True)
class ReadoutChainT1Result:
    """Delays and measured sums from completed rounds.

    delays is float64 (points,), in µs. sums is float64 (points, 49),
    accumulated from normalized IQ. block_counts and pair_counts are int64 (points,)
    term counts for the per-block and adjacent-pair sums, respectively.
    A point without a completed round has NaN sums and zero counts.
    """

    delays: NDArray[np.float64]
    sums: NDArray[np.float64]
    block_counts: NDArray[np.int64]
    pair_counts: NDArray[np.int64]


def _restore_result(data: GroupedLoadData[ReadoutChainT1Cfg]) -> ReadoutChainT1Result:
    sums = data.variable("sums")
    blocks = data.variable("block_counts")
    pairs = data.variable("pair_counts")
    delays = sums.axes[1]
    if not (
        np.array_equal(delays, blocks.axes[0]) and np.array_equal(delays, pairs.axes[0])
    ):
        raise ValueError("Readout-chain sums and counts must share the same delay axis")
    return ReadoutChainT1Result(delays, sums.z, blocks.z, pairs.z)


_DELAY_AXIS = VariableAxisSpec(label="Delay", unit="s", field_name="delays", scale=1e-6)


class ReadoutChainT1Exp(Experiment[ReadoutChainT1Result, ReadoutChainT1Cfg]):
    """Acquire sums from eight wait/read/read segments per cycle.

    AXES_SPEC maps delays, 49 sums and both term counts to native data.
    Individual IQ shots are neither returned nor persisted.
    """

    AXES_SPEC: ClassVar[GroupedAxesSpec[ReadoutChainT1Result, ReadoutChainT1Cfg]] = (
        GroupedAxesSpec(
            variables=(
                VariableSpec(
                    variable="sums",
                    axes=(
                        VariableAxisSpec(
                            label="Statistic",
                            unit="",
                            values=tuple(range(READOUT_CHAIN_STATISTICS)),
                        ),
                        _DELAY_AXIS,
                    ),
                    z=VariableZSpec("sums", label="Sums", unit="", dtype=np.float64),
                ),
                # An integer scale keeps count datasets int64 on disk.
                VariableSpec(
                    variable="block_counts",
                    axes=(_DELAY_AXIS,),
                    z=VariableZSpec(
                        "block_counts",
                        label="Blocks",
                        unit="count",
                        dtype=np.int64,
                        scale=1,
                    ),
                ),
                VariableSpec(
                    variable="pair_counts",
                    axes=(_DELAY_AXIS,),
                    z=VariableZSpec(
                        "pair_counts",
                        label="Adjacent pairs",
                        unit="count",
                        dtype=np.int64,
                        scale=1,
                    ),
                ),
            ),
            result_type=ReadoutChainT1Result,
            cfg_type=ReadoutChainT1Cfg,
            cfg_schema_version="4.1",
            tag="chain/t1",
            result_builder=_restore_result,
            labber_layout="independent",
        )
    )

    def run(
        self, cfg: ReadoutChainT1Cfg, /, *, context: RunContext
    ) -> ReadoutChainT1Result:
        """Sweep the wait in a cycle of eight read pairs, without driving the qubit.

        Use context for acquisition and plot the measured adjacent read-pair
        correlation without error bars. Normalize reads before summing with
        the mean IQ and RMS distance of the first cycle at the first wait in
        the first round. Reuse that reference for the whole run. Timing,
        acquisition, invalid sweep and invalid scale errors propagate.
        Cancellation keeps the sums and counts of completed rounds.
        """
        # 1. Set up the hardware sweep and the cycle of eight read pairs.
        builder = TimelineBuilder(
            context.soccfg, reps=cfg.reps, relax_delay=0.0, reps_innermost=True
        )
        sweep = add_t1_wait_sweep(
            builder, cfg.delay, sampling=cfg.sampling, soccfg=context.soccfg
        )
        readout = PulseReadout("readout", cfg.readout)

        def wait(_phase_deg: float) -> None:
            sweep.append_wait()

        append_readout_chain_cycle(builder, readout, wait)
        # 2. Acquire and show correlation on the same axis that will be saved.
        _, ax = context.plots.subplots(num="measurement")
        ax.set(
            title="Readout-chain T1",
            xlabel="Wait τ (µs)",
            ylabel="Read-pair correlation r(τ)",
        )
        statistics = acquire_readout_chain(
            builder.build(),
            sweep.delays_us,
            readout_ch=cfg.readout.ro_ch,
            rounds=cfg.rounds,
            context=context,
            ax=ax,
        )
        return ReadoutChainT1Result(
            sweep.delays_us,
            statistics.sums,
            statistics.block_counts,
            statistics.pair_counts,
        )

    def analyze(
        self,
        source: RunRecord[ReadoutChainT1Cfg, ReadoutChainT1Result],
        options: None,
        *,
        plots: Plots,
    ) -> ReadoutChainT1Analysis:
        """Fit the saved sums and show the correlation, populations and standard errors.

        Options must be None. No configuration or hardware is needed. Invalid
        sweep data, fitting failures and non-finite report values propagate.
        """
        del options
        data = source.result
        sums = ReadoutChainSums(data.sums, data.block_counts, data.pair_counts)
        fit = fit_readout_chain_t1(data.delays, sums)
        report = report_readout_chain_t1(fit)
        plot = fit.plot

        fig, placeholder = plots.subplots(
            num="fit", figsize=(12, 9), layout="constrained"
        )
        placeholder.remove()
        rows = fig.add_gridspec(2, 1)
        upper = fig.add_subfigure(rows[0])
        lower = fig.add_subfigure(rows[1])
        correlation = upper.subplots()
        columns = lower.add_gridspec(1, 2)
        left = lower.add_subplot(columns[0])
        right = lower.add_subplot(columns[1], sharey=left)

        # Each row of the transition matrix conditions on the state before the wait.
        states = "ge" if report.thermal_populations.f is None else "gef"
        for start, ax in enumerate((left, right)):
            draw_chain_transitions(
                ax,
                plot.waits_us,
                plot.transition_probabilities[:, start, :],
                plot.transition_stderr[:, start, :],
                plot.line_waits_us,
                plot.transition_curve[:, start, :],
            )
            ax.set(title=f"Starting in {states[start]}", xlabel="Wait τ (µs)")
            # relim includes the dots and curves, but not the error-bar collections.
            ax.relim()
        left.margins(y=0.1)
        left.set_ylabel("Population after the wait")
        handles, labels = left.get_legend_handles_labels()
        lower.legend(handles, labels, loc="outside upper center", ncols=len(states))
        _plot_correlation(fig, correlation, plot, report)
        fig.show()
        return report


def _plot_correlation(
    fig: Figure, ax: Axes, plot: ReadoutChainT1PlotData, report: ReadoutChainT1Analysis
) -> None:
    ax.set(
        title="Readout-chain T1",
        xlabel="Wait τ (µs)",
        ylabel="Read-pair correlation r(τ)",
    )
    handles: list[Artist | Container]
    if plot.errors is None:
        (dots,) = ax.plot(plot.waits_us, plot.dots, "o", color="C0", label="Measured")
        handles = [dots]
    else:
        errorbars = ax.errorbar(
            plot.waits_us,
            plot.dots,
            yerr=plot.errors,
            fmt="o",
            color="C0",
            label="Measured",
        )
        handles = [errorbars]
    handles.extend(
        ax.plot(plot.line_waits_us, plot.line, color="C1", label="Model fit", zorder=3)
    )
    show_decay = False
    if plot.single_decay is not None:
        mode, curve = plot.single_decay
        lo, hi = ax.get_ylim()
        show_decay = bool(np.max(np.abs(curve - plot.line)) >= 0.01 * (hi - lo))
        if show_decay:
            handles.extend(
                ax.plot(
                    plot.line_waits_us,
                    curve,
                    "--",
                    color="C1",
                    label=f"{mode} decay alone",
                )
            )
    note = ax.annotate(
        result_box(report),
        xy=(1, 1),
        xycoords="axes fraction",
        xytext=(-10, -10),
        textcoords="offset points",
        ha="right",
        va="top",
        multialignment="left",
        fontsize=10,
        bbox={
            "boxstyle": "round,pad=0.4",
            "facecolor": "white",
            "edgecolor": "0.8",
        },
    )
    # Measure both overlays in the same draw; only the legend's anchor moves.
    legend = ax.legend(handles=handles, loc="upper right", borderaxespad=0)
    fig.draw_without_rendering()
    patch = note.get_bbox_patch()
    assert patch is not None
    box = patch.get_window_extent()
    offset = ScaledTranslation(
        (box.x1 - ax.bbox.x1) / fig.dpi,
        (box.y0 - ax.bbox.y1) / fig.dpi - 5 / 72,
        fig.dpi_scale_trans,
    )
    legend.set_bbox_to_anchor((1, 1), transform=ax.transAxes + offset)
    _, hi = ax.get_ylim()
    boxes = (box, legend.get_window_extent())
    ceiling = _correlation_ceiling(ax, plot, boxes, show_decay=show_decay)
    if ceiling > hi:
        ax.set_ylim(top=ceiling)


def _correlation_ceiling(
    ax: Axes,
    plot: ReadoutChainT1PlotData,
    overlays: tuple[BboxBase, ...],
    *,
    show_decay: bool,
) -> float:
    """Find the lowest ceiling that clears the overlays on a linear y-axis.

    Keep the current lower limit fixed. Pass the measured pixel boxes of the
    result note and legend, and whether the optional decay line is drawn.
    """
    lo, ceiling = ax.get_ylim()
    errors = (
        np.where(np.isfinite(plot.errors), plot.errors, 0.0)
        if plot.errors is not None
        else 0.0
    )
    dot_bottom = plot.dots - errors
    dot_top = plot.dots + errors
    curves = [plot.line]
    if show_decay and plot.single_decay is not None:
        curves.append(plot.single_decay[1])

    # For a fixed lower limit, an overlay spans the same fractions of the y-axis
    # at any ceiling. Convert each data extent to the interval of ceilings for
    # which it would hit the overlay. Include room for markers and strokes.
    blocked: list[tuple[float, float]] = []
    for overlay in overlays:
        bounds = overlay.padded(5 * ax.figure.dpi / 72)
        (x0, _), (x1, _) = ax.transData.inverted().transform(bounds.get_points())
        bottom = (bounds.y0 - ax.bbox.y0) / ax.bbox.height
        top = (bounds.y1 - ax.bbox.y0) / ax.bbox.height
        in_box = (plot.waits_us >= x0) & (plot.waits_us <= x1)
        extents = list(zip(dot_bottom[in_box], dot_top[in_box], strict=True))
        grid = plot.line_waits_us
        start, stop = max(x0, grid[0]), min(x1, grid[-1])
        if start <= stop:
            sample = (grid > start) & (grid < stop)
            for curve in curves:
                section = np.concatenate(
                    (curve[sample], np.interp([start, stop], grid, curve))
                )
                extents.append((section.min(), section.max()))
        blocked.extend(
            (float(lo + (low - lo) / top), float(lo + (high - lo) / bottom))
            for low, high in extents
            if np.isfinite(low) and np.isfinite(high)
        )

    for first, last in sorted(blocked):
        if first <= ceiling < last:
            ceiling = last
    return ceiling
