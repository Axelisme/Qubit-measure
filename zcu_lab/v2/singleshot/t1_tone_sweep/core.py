from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, ClassVar, Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray
from pydantic import Field
from zcu_tools.analysis.fitting.multi_decay import fit_dual_transition_rates
from zcu_tools.analysis.readout_classes import ReadoutClasses
from zcu_tools.analysis.shot_uncertainty import class_probability_covariance
from zcu_tools.analysis.singleshot import correct_populations
from zcu_tools.cfg_model import CircleClassifier, ConfigBase, FieldMeta
from zcu_tools.datafile import Variable
from zcu_tools.experiment import (
    BaseResult,
    DataMeta,
    Experiment,
    GroupedAxesSpec,
    GroupedLoadData,
    RunSpec,
    VariableAxisSpec,
    VariableSpec,
)
from zcu_tools.experiment.base import persistence_spec
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.v2.runtime import RunOptions, run_acquire_reduced
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.experiment.v2.utils.t1_sampling import (
    materialize_nonuniform_t1_pulse_lengths,
)
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    Pulse,
    PulseReadout,
    Readout,
    Reset,
    SweepCfg,
    TableParam,
    TimelineBuilder,
)
from zcu_tools.program.v2.modules.readout import (
    circle_classifier,
    require_circle_classifiers,
)
from zcu_tools.program.v2.read_axes import Classify, ProductSums, product_sums
from zcu_tools.progress_bar import make_pbar

from zcu_lab.v2.singleshot._t1_persistence import (
    COUNTS_V3,
    PREPARATION_V3,
    TIME_V3,
    require_two_preparations,
    validate_legacy_preparations,
)
from zcu_lab.v2.support import live_errorbar


class T1WithToneSweepStats(ProductSums):
    """Final readout counts with the circle classifier's g/e/Other labels."""

    state = Classify("readout")


@dataclass(frozen=True)
class T1WithToneSweepResult(BaseResult):
    """Counts in (outer value, preparation index, exposure time, readout class) order.

    xs is probe gain (a.u.) or RF frequency (MHz). The two preparation indices
    are 0 without π and 1 with π. Counts sum acquired rounds; NaN means missing.
    """

    xs: NDArray[np.float64]
    lengths: Annotated[NDArray[np.float64], DataMeta("Time", unit="us")]
    stats: T1WithToneSweepStats

    def __post_init__(self) -> None:
        require_two_preparations(self.stats.shape)
        if self.stats.state.labels != CircleClassifier.labels:
            raise ValueError("T1 tone sweep requires g/e/Other classes in that order")


def complete_sweep_populations(
    result: T1WithToneSweepResult,
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Return a complete-row mask and those rows' classified g/e/Other fractions.

    Normalize counts and exclude outer rows with any missing fraction.
    """
    counts = result.stats.count
    populations = counts / counts.sum(axis=-1, keepdims=True)
    complete = np.all(np.isfinite(populations), axis=(1, 2, 3))
    return complete, populations[complete]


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


def _draw_population_maps(
    figure: Figure,
    centers: NDArray[np.float64],
    lengths: NDArray[np.float64],
    populations: NDArray[np.float64],
    xlabel: str,
) -> list[QuadMesh]:
    """Draw six population maps on figure's 2×3 shared axes and add one colorbar.

    populations has shape (x, 2, length, 3) for no-π / with-π preparation and
    final g/e/Other. Centers and lengths are ascending. Return the maps in row
    order with missing cells blank.
    """
    x_edges, length_edges = mesh_edges(centers), mesh_edges(lengths)
    axes = figure.axes
    meshes = []
    for i, ax in enumerate(axes):
        row, col = divmod(i, 3)
        preparation = ("No π pulse", "With π pulse")[row]
        state = ("g", "e", "Other")[col]
        ax.grid(False)
        mesh = ax.pcolormesh(
            x_edges,
            length_edges,
            populations[:, row, :, col].T,
            shading="flat",
            cmap="RdBu_r",
            vmin=0,
            vmax=1,
        )
        meshes.append(mesh)
        ax.set_title(f"{preparation} → P({state})", fontsize=12)
        if row == 1:
            ax.set_xlabel(xlabel)
        if col == 0:
            ax.set_ylabel("Time (µs)")
    ax = axes[0]
    ax.set_xlim(x_edges[0], x_edges[-1])
    bottom, top = sorted((length_edges[0], length_edges[-1]))
    ax.set_ylim(bottom, top)
    if centers.size == 1:
        ax.set_xticks(
            centers, labels=[np.format_float_positional(centers[0], trim="-")]
        )
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    figure.colorbar(meshes[0], ax=axes, label="Population")
    return meshes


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
    ax.legend(loc="upper left")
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


def tone_sweep_run_spec[ResultT: T1WithToneSweepResult, CfgT: T1WithToneSweepCommonCfg](
    result_type: type[ResultT],
    cfg_type: type[CfgT],
    *,
    tag: str,
    outer_axis: VariableAxisSpec,
) -> RunSpec[ResultT, CfgT]:
    """Keep the common v3/Labber grid and the new variant-specific Result."""
    population_indices = (0, 1, 2)
    counts_v3 = VariableSpec(
        variable="counts",
        axes=(
            VariableAxisSpec(
                values=population_indices,
                label="Population",
                unit="None",
                dtype=np.int64,
            ),
            TIME_V3,
            PREPARATION_V3,
            outer_axis,
        ),
        z=COUNTS_V3,
    )

    def restore_v3(data: GroupedLoadData[CfgT]) -> ResultT:
        counts = data.variable("counts")
        indices, lengths, preparations, xs = counts.axes
        validate_legacy_preparations(preparations)
        if not np.array_equal(indices, population_indices):
            raise ValueError(
                "Native v3 T1 tone sweep requires g/e/Other indices [0, 1, 2]"
            )
        # This v3 tag always meant circle counts. Any calibration stays in cfg.
        classes = (ReadoutClasses(CircleClassifier.labels, None),)
        return result_type(xs, lengths, T1WithToneSweepStats(counts.z, classes=classes))

    def labber_counts(result: ResultT) -> dict[str, Variable]:
        return {"counts": counts_v3.variable_from_result(result, context=tag)}

    return RunSpec(
        tag=tag,
        result_type=result_type,
        cfg_type=cfg_type,
        cfg_schema_version="6.0",
        native_v3=GroupedAxesSpec(
            variables=(counts_v3,),
            result_type=result_type,
            cfg_type=cfg_type,
            cfg_schema_version="6.0",
            tag=tag,
            result_builder=restore_v3,
        ),
        labber_builder=labber_counts,
    )


class T1WithToneSweepBase[
    ResultT: T1WithToneSweepResult,
    CfgT: T1WithToneSweepCommonCfg,
](Experiment[ResultT, CfgT]):
    """Share acquisition, the live view and the Analyze fit and figures.

    Subclasses choose the swept field, its display coordinate and the options.
    """

    _scan_field: ClassVar[Literal["gain", "freq"]]
    _scan_label: ClassVar[str]
    _title: ClassVar[str]

    def _analyze_sweep(
        self,
        result: T1WithToneSweepResult,
        xs: NDArray[np.float64],
        xlabel: str,
        confusion_matrix: NDArray[np.float64] | None,
        rate_xlabel: str,
        *,
        plots: Plots,
    ) -> None:
        """Fit complete rows and publish maps and rates at the same display coordinates.

        Correct the fractions with the optional 3×3 readout matrix in g/e/Other
        order; both titles say when it was applied. Invalid matrices raise. A
        nonfinite solve keeps the classified fractions.
        """
        complete, classified = complete_sweep_populations(result)
        populations = correct_populations(
            classified, confusion_matrix, fallback_on_nonfinite=True
        )
        correction = "" if populations is classified else " · Readout corrected"
        centers, maps = population_map_grid(xs, complete, populations, xlabel)
        rates, covariances = fit_transition_rates(result.lengths, populations)
        x_edges = mesh_edges(centers)

        figure, _ = plots.subplots(
            2,
            3,
            num="populations",
            figsize=(12, 9),
            layout="constrained",
            sharex=True,
            sharey=True,
        )
        figure.suptitle(f"{self._title} · Populations{correction}")
        _draw_population_maps(figure, centers, result.lengths, maps, xlabel)

        fit, ax = plots.subplots(num="fit", figsize=(12, 9), layout="constrained")
        fit.suptitle(f"{self._title} · Transition rates{correction}")
        plot_rate_panel(ax, xs[complete], rates, covariances, ("ge", "eg", "eo", "go"))
        max_rate = np.nanmax(rates[:, [0, 1, 2, 4]]).item()
        ax.set(
            xlabel=rate_xlabel or xlabel,
            ylabel="Rate (µs⁻¹)",
            ylim=(1e-3, 2 * max_rate),
        )
        ax.set_xlim(x_edges[0], x_edges[-1])
        if centers.size == 1:
            ax.set_xticks(
                centers, labels=[np.format_float_positional(centers[0], trim="-")]
            )
        else:
            ax.ticklabel_format(axis="x", style="plain", useOffset=False)

    def _outer_sweep(self, cfg: CfgT) -> SweepCfg:
        """Return the concrete variant's required sweep."""
        raise NotImplementedError

    def _make_viewers(
        self,
        plots: Plots,
        xs: NDArray[np.float64],
        lengths: NDArray[np.float64],
        *,
        descending: bool,
    ):
        """Show empty maps and latest traces, returning the artists to update."""
        figure, _ = plots.subplots(
            2,
            3,
            num="measurement",
            figsize=(12, 9),
            layout="constrained",
            sharex=True,
            sharey=True,
        )
        figure.suptitle(self._title)
        blank = np.full((len(xs), 2, len(lengths), 3), np.nan)
        meshes = _draw_population_maps(figure, xs, lengths, blank, self._scan_label)
        figure.axes[0].xaxis.set_inverted(descending)
        figure.show()

        latest, _ = plots.subplots(
            2,
            num="latest",
            figsize=(12, 9),
            layout="constrained",
            sharex=True,
        )
        ax_g, ax_e = latest.axes
        title = latest.suptitle(f"{self._title} · Latest row")
        lines = []
        for ax, preparation in ((ax_g, "No π pulse"), (ax_e, "With π pulse")):
            ax.set(title=preparation, ylabel="Population", ylim=(0.0, 1.0))
            lines.append(live_errorbar(ax, num_lines=3))
            for line, label in zip(ax.lines, ("P(g)", "P(e)", "P(other)"), strict=True):
                line.set_label(label)
            ax.legend(loc="upper right")
        ax_e.set_xlabel("Time (µs)")
        latest.show()
        return meshes, lines, title

    def run(self, cfg: CfgT, *, context: RunContext) -> ResultT:
        """Measure tone-driven relaxation versus probe gain or frequency.

        For each outer sweep value, prepare without/with a pi pulse, apply
        the probe for each table-driven length, then read out. Return classified
        g/e/Other counts summed over rounds with axes (outer value, preparation, length, class).
        Lengths are in us; missing acquisitions remain NaN.

        Pass this variant's cfg; another type raises TypeError. cfg.delay
        supplies a SweepCfg time window for linear or decay sampling. Invalid or
        non-positive lengths fail before acquisition. For the gain variant, a
        negative sweep Start or Stop raises ValueError before acquisition.
        Zero and descending nonnegative gain sweeps are allowed. Classification
        uses the first readout tone's circle classifier.
        """
        spec = persistence_spec(type(self))
        if not isinstance(spec, RunSpec) or not isinstance(cfg, spec.cfg_type):
            raise TypeError(
                "Use the gain or frequency experiment with its matching cfg"
            )

        # 1. Prepare the classified outer-sweep and pulse-length coordinates.
        # Copy the cfg and select the classifier before dispatching acquisition.
        cfg = deepcopy(cfg)
        require_circle_classifiers(cfg.readout)
        # A stop before the first row still returns a result with the run's classes.
        classifier = circle_classifier(cfg.readout, ro_ch=cfg.readout.ro_ch)
        classes = (ReadoutClasses.from_classifier(classifier),)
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
        descending = bool(xs[-1] < xs[0])
        map_x = slice(None, None, -1 if descending else 1)
        map_t = slice(None, None, -1 if lengths[-1] < lengths[0] else 1)
        meshes, (g_trace, e_trace), title = self._make_viewers(
            context.plots, xs[map_x], lengths[map_t], descending=descending
        )
        row_format = "{:.6f} MHz" if sweep_name == "freq" else "{:.4g} a.u."
        current_index = 0

        @context.plots.on_plot_thread
        def plot_fn(counts: NDArray[np.float64]):
            populations = counts / counts.sum(axis=-1, keepdims=True)
            for j, mesh in enumerate(meshes):
                start, state = divmod(j, 3)
                mesh.set_array(populations[map_x, start, map_t, state].T)
            i = current_index
            covariance = class_probability_covariance(counts[i])
            sem = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1))
            title.set_text(f"{self._title} · Latest row {row_format.format(xs[i])}")
            return (
                *meshes,
                *g_trace.set(lengths, populations[i, 0].T, sem[0].T),
                *e_trace.set(lengths, populations[i, 1].T, sem[1].T),
                title,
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
                run_acquire_reduced(
                    step,
                    program,
                    soc,
                    options=RunOptions(retry=cfg.acquire_retry),
                    reducer=product_sums(program, T1WithToneSweepStats.axes),
                    rounds=cfg.rounds,
                )

        # 4. Keep cumulative counts, including partial rows, in saved-axis order.
        stats = T1WithToneSweepStats(buffer.array, classes=classes)
        return spec.result_type(xs=xs, lengths=lengths, stats=stats)
