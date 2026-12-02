from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, ClassVar, Literal

import numpy as np
from matplotlib.axes import Axes
from numpy.typing import NDArray
from pydantic import Field
from zcu_tools.analysis.fitting.multi_decay import fit_dual_transition_rates
from zcu_tools.analysis.singleshot import correct_populations
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.datafile import DataVariable
from zcu_tools.experiment import AxesSpec, Axis, Experiment
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.v2.runtime import RunOptions
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.experiment.v2.utils.t1_sampling import (
    materialize_nonuniform_t1_pulse_lengths,
)
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    Classify,
    Pulse,
    PulseReadout,
    Readout,
    Reset,
    SweepCfg,
    TableParam,
    TimelineBuilder,
    shot_sums,
)
from zcu_tools.program.v2.modules.readout import require_circle_classifiers
from zcu_tools.progress_bar import make_pbar

from zcu_lab.v2.support import live_heatmap, live_line


@dataclass(frozen=True)
class T1WithToneSweepResult:
    """G/E/Other shot counts summed over acquired rounds in (outer value, initial state, length, population state) order.

    xs is probe gain (a.u.) or RF frequency (MHz). Lengths are in us.
    Initial states are 0/1 for I/pi preparation;
    population states are 0/1/2 for g/e/other. Unmeasured entries are NaN.
    """

    xs: NDArray[np.float64]
    lengths: NDArray[np.float64]
    counts: NDArray[np.float64]


def complete_sweep_populations(
    result: T1WithToneSweepResult, confusion_matrix: NDArray[np.float64] | None
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Return a complete-row mask and the corresponding g/e/Other fractions.

    Normalize counts and exclude outer rows with any missing fraction. Correct
    complete rows with the optional 3×3 readout matrix in g/e/Other order.
    Invalid matrices raise; a nonfinite solve falls back to classified fractions.
    """
    populations = result.counts / result.counts.sum(axis=-1, keepdims=True)
    complete = np.all(np.isfinite(populations), axis=(1, 2, 3))
    corrected = correct_populations(
        populations[complete], confusion_matrix, fallback_on_nonfinite=True
    )
    return complete, corrected


def population_map_grid(
    xs: NDArray[np.float64],
    complete: NDArray[np.bool_],
    populations: NDArray[np.float64],
    xlabel: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Place complete-row populations on the sorted display x grid.

    xs contains every outer coordinate, including incomplete rows. complete
    selects the rows in populations, in acquisition order. Incomplete-only
    coordinates stay NaN; two complete rows at the same x raise ValueError.
    xlabel names the coordinate in that error.
    """
    centers, columns = np.unique(xs, return_inverse=True)
    valid_columns = columns[complete]
    shared, counts = np.unique(valid_columns, return_counts=True)
    overlaps = shared[counts > 1]
    if overlaps.size:
        raise ValueError(
            f"Cannot draw a population map with overlapping complete rows at "
            f"{xlabel} = {centers[overlaps[0]]:g}"
        )
    grid = np.full((centers.size, *populations.shape[1:]), np.nan)
    grid[valid_columns] = populations
    return centers, grid


def mesh_edges(centers: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return nearest-sample cell edges for a nonempty, ordered display axis.

    Adjacent samples meet halfway between their coordinates. Extrapolated
    edges are for display only; a single sample gets a one-unit-wide cell.
    """
    if centers.size == 1:
        return centers[0] + np.array([-0.5, 0.5])
    half_steps = np.diff(centers) / 2
    return np.concatenate(
        (
            [centers[0] - half_steps[0]],
            centers[:-1] + half_steps,
            [centers[-1] + half_steps[-1]],
        )
    )


def plot_population_panel(
    ax: Axes,
    x_edges: NDArray[np.float64],
    length_edges: NDArray[np.float64],
    populations: NDArray[np.float64],
    label: str,
) -> None:
    """Draw one population map and its legend on the supplied axes.

    Edges bound one cell per sample. Populations has shape (x, time); NaNs
    leave cells blank. Probe length increases down the panel.
    """
    ax.grid(False)
    ax.scatter([], [], s=0, label=label)
    ax.pcolormesh(x_edges, length_edges, populations.T, shading="flat", cmap="RdBu_r")
    ax.set_ylim(length_edges[-1], length_edges[0])
    ax.legend()


_RATE_SERIES = {
    "ge": (0, r"$\Gamma_{01}$", "blue"),
    "eg": (1, r"$\Gamma_{10}$", "red"),
    "eo": (2, r"$\Gamma_{1L}$", "darkorange"),
    "go": (4, r"$\Gamma_{0L}$", "dodgerblue"),
}


def plot_rate_panel(
    ax: Axes,
    xs: NDArray[np.float64],
    rates: NDArray[np.float64],
    covariances: NDArray[np.float64],
    transitions: tuple[Literal["ge", "eg", "eo", "go"], ...],
) -> None:
    """Draw the selected transition rates on one log-scale panel with a legend.

    xs gives the complete rows, rates has shape (N, 6), and covariances has
    shape (N, 6, 6), both in ge, eg, eo, oe, go, og order. Draw covariance
    errors at the first and every fifth row after it. Plot errors propagate.
    """
    for transition in transitions:
        i, label, color = _RATE_SERIES[transition]
        error = np.sqrt(covariances[:, i, i])
        error[np.arange(error.size) % 5 != 0] = np.nan
        ax.errorbar(xs, rates[:, i], yerr=error, fmt=".-", label=label, color=color)
    ax.legend()
    ax.grid(True)
    ax.set_yscale("log")


def _require_positive_lengths(lengths: NDArray[np.float64]) -> None:
    invalid = lengths[~np.isfinite(lengths) | (lengths <= 0.0)]
    if invalid.size:
        raise ValueError(
            "t1_with_tone_sweep length axis must be finite and strictly positive; "
            f"got invalid value {float(invalid[0])!r} µs"
        )


def fit_transition_rates(
    Ts: NDArray[np.float64], populations: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fit sweep rows with a progress bar, closing it and propagating any fitting failure.

    Read positive durations Ts in us, shaped (T,), and populations shaped
    (N, 2, T, 3) for initial g/e and measured G/E/Other without changing them.
    Return rates (N, 6) in ge, eg, eo, oe, go, og order and covariance blocks
    (N, 6, 6). Process rows in order and advance progress after each fit.
    """
    # Rate order: ge, eg, eo, oe, go, og.
    N = populations.shape[0]
    rates = np.zeros((N, 6), dtype=np.float64)
    rate_Covs = np.zeros((N, 6, 6), dtype=np.float64)
    pbar = make_pbar(total=N, desc="Fitting transition rates")
    try:
        for i, pop in enumerate(populations):
            fit_result = fit_dual_transition_rates(Ts, pop[0], pop[1])
            rates[i] = fit_result.rates.as_array()
            rate_Covs[i] = fit_result.covariance[:6, :6]
            pbar.update()
    finally:
        pbar.close()

    return rates, rate_Covs


class T1WithToneSweepCommonCfg(ConfigBase):
    """Run settings shared by both T1 tone sweeps, excluding the outer axis."""

    reset: Annotated[Reset.Cfg | None, FieldMeta(label="Reset")] = None
    pi_pulse: Annotated[Pulse.Cfg, FieldMeta(label="Pi Pulse")]
    probe_pulse: Annotated[Pulse.Cfg, FieldMeta(label="Probe Pulse")]
    readout: Annotated[PulseReadout.Cfg, FieldMeta(label="Readout")]
    delay: Annotated[
        SweepCfg,
        FieldMeta(
            label="Probe length",
            unit="µs",
            description=(
                "Enter the probe length range (µs); "
                "every point must be finite and strictly positive."
            ),
        ),
    ]
    sampling: Literal["linear", "decay"] = "linear"
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps", unit="count", description="Number of repetitions per round."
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
            label="Relax delay",
            unit="µs",
            decimals=3,
            description="Relaxation delay after each repetition.",
        ),
    ]
    acquire_retry: Annotated[
        int,
        FieldMeta(
            label="Acquire retry",
            description="Retries after a transient acquisition failure.",
        ),
    ] = Field(default=0, ge=0)


def tone_sweep_axes[CfgT: T1WithToneSweepCommonCfg](
    cfg_type: type[CfgT], *, tag: str, outer_axis: Axis
) -> AxesSpec[T1WithToneSweepResult, CfgT]:
    """Map classified counts and the variant's xs axis to Native storage."""
    return AxesSpec(
        axes=(
            AxesSpec.Axis(
                values=(0, 1, 2), label="Population", unit="None", dtype=np.int64
            ),
            AxesSpec.Axis(
                "lengths", label="Time", unit="s", scale=1e-6, dtype=np.float64
            ),
            AxesSpec.Axis(
                values=(0, 1), label="Initial State", unit="None", dtype=np.int64
            ),
            outer_axis,
        ),
        z=AxesSpec.Z("counts", label="Class counts", unit="count", dtype=np.float64),
        data_variable=DataVariable("counts"),
        result_type=T1WithToneSweepResult,
        cfg_type=cfg_type,
        cfg_schema_version="6.0",
        tag=tag,
    )


class T1WithToneSweepBase[CfgT: T1WithToneSweepCommonCfg](
    Experiment[T1WithToneSweepResult, CfgT]
):
    """Share acquisition and the live view; subclasses own Analyze."""

    _scan_field: ClassVar[Literal["gain", "freq"]]
    _scan_label: ClassVar[str]

    def _outer_sweep(self, cfg: CfgT) -> SweepCfg:
        """Return the concrete variant's required sweep."""
        raise NotImplementedError

    def _make_viewers(self, plots: Plots):
        """Return six population heatmap and two current-trace viewers."""

        figure, _ = plots.subplots(
            nrows=4, ncols=2, num="measurement", figsize=(12, 10), layout="constrained"
        )
        # Row-major grid: columns are initial g/e; rows are g/e/other and current.
        cells = figure.axes
        heatmaps = []
        for column in (0, 1):
            for row, state in enumerate(("g", "e", "other")):
                ax = cells[2 * row + column]
                ax.set(
                    xlabel=self._scan_label,
                    ylabel="Time (µs)" if column == 0 else "",
                )
                ax.grid(False)
                ax.set_facecolor("0.9")
                heatmaps.append(live_heatmap(ax, uniform=False))
                figure.colorbar(ax.images[0], ax=ax, label=f"P({state})")
        lines = []
        for column, ax in enumerate(cells[6:]):
            ax.set(
                xlabel="Time (µs)",
                ylabel="P(g), P(e), P(other)" if column == 0 else "",
                ylim=(0.0, 1.0),
            )
            lines.append(live_line(ax, num_lines=3))
            for line, label in zip(ax.lines, ("P(g)", "P(e)", "P(other)"), strict=True):
                line.set_label(label)
            ax.legend()
        figure.show()
        return (*heatmaps, *lines)

    def run(self, cfg: CfgT, *, context: RunContext) -> T1WithToneSweepResult:
        """Measure tone-driven relaxation versus probe gain or frequency.

        For each outer sweep value, prepare without/with a pi pulse, apply
        the probe for each table-driven length, then read out. Return classified
        g/e/other counts summed over rounds with axes (outer value, initial g/e, length, state).
        Lengths are in us; missing acquisitions remain NaN.

        Pass this variant's cfg; another type raises TypeError. cfg.delay
        supplies a SweepCfg time window for linear or decay sampling. Invalid or
        non-positive lengths fail before acquisition. For the gain variant, a
        negative sweep Start or Stop raises ValueError before acquisition.
        Zero and descending nonnegative gain sweeps are allowed. Classification
        uses the first readout tone's circle classifier.
        """
        spec = self.AXES_SPEC
        if spec is None or not isinstance(cfg, spec.cfg_type):
            raise TypeError(
                "Use the gain or frequency experiment with its matching cfg"
            )

        # 1. Prepare the classified outer-sweep and pulse-length coordinates.
        # Copy the cfg and select the classifier before dispatching acquisition.
        cfg = deepcopy(cfg)
        require_circle_classifiers(cfg.readout)
        axis = Classify("readout")
        soc, soccfg = context.soc, context.soccfg
        sweep_name = self._scan_field
        xs = sweep2array(
            self._outer_sweep(cfg),
            sweep_name,
            round_info={"soccfg": soccfg, "gen_ch": cfg.probe_pulse.ch},
            allow_array=True,
        )
        if cfg.sampling == "linear":
            lengths = sweep2array(
                cfg.delay, "time", {"soccfg": soccfg, "gen_ch": cfg.probe_pulse.ch}
            )
        else:
            lengths = materialize_nonuniform_t1_pulse_lengths(
                cfg.delay, soccfg=soccfg, gen_ch=cfg.probe_pulse.ch
            )
        _require_positive_lengths(lengths)

        # 2. Display populations for both preparations and the current scan row.
        gg_2d, ge_2d, go_2d, eg_2d, ee_2d, eo_2d, g_1d, e_1d = self._make_viewers(
            context.plots
        )
        current_index = 0

        @context.plots.on_plot_thread
        def plot_fn(counts: NDArray[np.float64]):
            populations = counts / counts.sum(axis=-1, keepdims=True)
            i = current_index
            return (
                *gg_2d.set(xs, lengths, populations[:, 0, :, 0]),
                *ge_2d.set(xs, lengths, populations[:, 0, :, 1]),
                *go_2d.set(xs, lengths, populations[:, 0, :, 2]),
                *g_1d.set(lengths, populations[i, 0].T),
                *eg_2d.set(xs, lengths, populations[:, 1, :, 0]),
                *ee_2d.set(xs, lengths, populations[:, 1, :, 1]),
                *eo_2d.set(xs, lengths, populations[:, 1, :, 2]),
                *e_1d.set(lengths, populations[i, 1].T),
            )

        buffer = SignalBuffer(
            (len(xs), 2, len(lengths), 3),
            dtype=np.float64,
            on_update=plot_fn,
        )

        # 3. Scan gain/frequency on the host; GE and length loops run on-board.
        with Schedule(buffer, scope=context.scope) as sched:
            for value_idx, (value, step) in enumerate(
                sched.scan(sweep_name, xs.tolist())
            ):
                probe_cfg = cfg.probe_pulse.model_copy(deep=True)
                probe_cfg.set_param(sweep_name, value)
                current_index = value_idx

                # Read out at each actual probe end, without longest-point padding.
                builder = TimelineBuilder(
                    soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay
                )
                builder.add_loop("ge", 2)
                builder.add_loop("delay", len(lengths))
                if cfg.reset is not None:
                    builder.emit(Reset("reset", cfg.reset))
                builder.delay_by_timeline()
                with (
                    builder.branch(by="ge", align_timeline=False) as cases,
                    cases.case(1),
                ):
                    builder.emit(Pulse("pi_pulse", cfg.pi_pulse))
                builder.delay_by_timeline()
                builder.emit(
                    Pulse(
                        "probe_pulse",
                        probe_cfg,
                        length=TableParam("delay", lengths.tolist()),
                    )
                )
                builder.emit(Readout("readout", cfg.readout))
                program = builder.build()
                step.run_acquire_summed(
                    program,
                    soc,
                    options=RunOptions(retry=cfg.acquire_retry),
                    reducer=shot_sums(program, [axis]),
                    rounds=cfg.rounds,
                )

        # 4. Keep cumulative counts, including partial rows, in saved-axis order.
        return T1WithToneSweepResult(xs=xs, lengths=lengths, counts=buffer.array)
