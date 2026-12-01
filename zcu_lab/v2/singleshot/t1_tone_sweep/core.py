from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, ClassVar, Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray
from pydantic import Field, model_validator
from pydantic.dataclasses import dataclass as pydantic_dataclass
from qick import QickConfig
from zcu_tools.analysis.fitting.multi_decay import fit_dual_transition_rates
from zcu_tools.analysis.singleshot import correct_populations
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.datafile import DataVariable
from zcu_tools.experiment import AxesSpec, Experiment
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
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

    Lengths are in us. Initial states are 0/1 for I/pi preparation;
    population states are 0/1/2 for g/e/other. Unmeasured entries are NaN.
    """

    xs: NDArray[np.float64]
    lengths: NDArray[np.float64]
    counts: NDArray[np.float64]


@pydantic_dataclass(frozen=True, config={"arbitrary_types_allowed": True})
class T1WithToneSweepAnalyzeOptions:
    ac_coeff: float | None = None
    confusion_matrix: NDArray[np.float64] | None = None
    xlabel: str = ""


def _plot_transition_rates(
    xs: NDArray[np.float64],
    rates: NDArray[np.float64],
    rate_Covs: NDArray[np.float64],
    axes: tuple[Axes, Axes, Axes],
    xlabel: str,
) -> None:
    """Plot three-state transition rates, showing covariance errors at every fifth point.

    Read outer-axis xs, rates shaped (N, 6) and covariance blocks (N, 6, 6)
    in ge, eg, eo, oe, go, og order without changing them. Update the three
    caller-owned axes and their xlabel, returning None. Plot errors propagate.
    """
    ax_Tg, ax_Te, ax_To = axes
    # Rate order: ge, eg, eo, oe, go, og.
    R_go = rates[:, 4]
    R_ge = rates[:, 0]
    R_eo = rates[:, 2]
    R_eg = rates[:, 1]
    Rerr_go = np.sqrt(rate_Covs[:, 4, 4])
    Rerr_ge = np.sqrt(rate_Covs[:, 0, 0])
    Rerr_eo = np.sqrt(rate_Covs[:, 2, 2])
    Rerr_eg = np.sqrt(rate_Covs[:, 1, 1])
    for i in range(rates.shape[0]):
        if i % 5 == 0:
            continue
        Rerr_go[i] = np.nan
        Rerr_ge[i] = np.nan
        Rerr_eo[i] = np.nan
        Rerr_eg[i] = np.nan

    ax_Tg.errorbar(
        xs, R_go, yerr=Rerr_go, fmt=".-", label=r"$\Gamma_{0L}$", color="dodgerblue"
    )
    ax_Tg.errorbar(
        xs, R_ge, yerr=Rerr_ge, fmt=".-", label=r"$\Gamma_{01}$", color="blue"
    )

    ax_Te.errorbar(
        xs, R_eo, yerr=Rerr_eo, fmt=".-", label=r"$\Gamma_{1L}$", color="darkorange"
    )
    ax_Te.errorbar(
        xs, R_eg, yerr=Rerr_eg, fmt=".-", label=r"$\Gamma_{10}$", color="red"
    )

    ax_To.errorbar(
        xs, R_eo, yerr=Rerr_eo, fmt=".-", label=r"$\Gamma_{1L}$", color="darkorange"
    )
    ax_To.errorbar(
        xs, R_go, yerr=Rerr_go, fmt=".-", label=r"$\Gamma_{0L}$", color="dodgerblue"
    )

    max_rate = np.nanmax([R_go, R_ge, R_eo, R_eg]).item()
    for ax in (ax_Tg, ax_Te, ax_To):
        ax.legend()
        ax.grid(True)
        ax.set_xlabel(xlabel)
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 2 * max_rate)
        ax.set_xlim(xs[0], xs[-1])


def _require_positive_lengths(lengths: NDArray[np.float64]) -> None:
    invalid = lengths[~np.isfinite(lengths) | (lengths <= 0.0)]
    if invalid.size:
        raise ValueError(
            "t1_with_tone_sweep length axis must be finite and strictly positive; "
            f"got invalid value {float(invalid[0])!r} µs"
        )


def _fit_transition_rates(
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


class T1WithToneSweepCfg(ConfigBase):
    """Shared fields for both outer sweep variants; concrete cfgs select one axis."""

    _sweep: ClassVar[Literal["gain", "freq"] | None] = None

    reset: Annotated[Reset.Cfg | None, FieldMeta(label="Reset")] = None
    pi_pulse: Annotated[Pulse.Cfg, FieldMeta(label="Pi Pulse")]
    probe_pulse: Annotated[Pulse.Cfg, FieldMeta(label="Probe Pulse")]
    readout: Annotated[PulseReadout.Cfg, FieldMeta(label="Readout")]
    gain: Annotated[SweepCfg | None, FieldMeta(label="Gain", unit="a.u.")] = None
    freq: Annotated[SweepCfg | None, FieldMeta(label="Frequency", unit="MHz")] = None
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

    @model_validator(mode="before")
    @classmethod
    def _require_variant_sweep(cls, values: object) -> object:
        if cls._sweep is not None and isinstance(values, dict):
            other = "freq" if cls._sweep == "gain" else "gain"
            if values.get(cls._sweep) is None or values.get(other) is not None:
                raise ValueError(f"Set only the {cls._sweep} outer sweep, not {other}")
        return values


def tone_sweep_axes[CfgT: T1WithToneSweepCfg](
    cfg_type: type[CfgT], *, tag: str
) -> AxesSpec[T1WithToneSweepResult, CfgT]:
    """Declare the Native count mapping for this variant's cfg type and tag."""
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
            AxesSpec.Axis("xs", label="Sweep Value", unit="a.u.", dtype=np.float64),
        ),
        z=AxesSpec.Z("counts", label="Class counts", unit="count", dtype=np.float64),
        data_variable=DataVariable("counts"),
        result_type=T1WithToneSweepResult,
        cfg_type=cfg_type,
        cfg_schema_version="5.0",
        tag=tag,
    )


class T1WithToneSweepBase[CfgT: T1WithToneSweepCfg](
    Experiment[T1WithToneSweepResult, CfgT]
):
    """Share acquisition and analysis; a gain or frequency subclass supplies the spec."""

    Options: ClassVar[type[T1WithToneSweepAnalyzeOptions]] = (
        T1WithToneSweepAnalyzeOptions
    )

    def _resolve_outer_sweep(
        self, cfg: T1WithToneSweepCfg, soccfg: QickConfig
    ) -> tuple[str, NDArray[np.float64]]:
        """Return the hardware-rounded gain/frequency axis; raise if neither or both are set.

        Read cfg and the board configuration without changing them. Return the
        selected field name and its rounded values in gain units or MHz.
        Hardware conversion errors propagate; no plotting or acquisition occurs.
        """
        # The outer scan is the probe gain or frequency field, set exclusively.
        sweep_name: Literal["gain", "freq"]
        if cfg.gain is not None and cfg.freq is None:
            sweep_name, x_sweep = "gain", cfg.gain
        elif cfg.freq is not None and cfg.gain is None:
            sweep_name, x_sweep = "freq", cfg.freq
        else:
            raise ValueError("Set exactly one outer sweep: gain or freq")
        xs = sweep2array(
            x_sweep,
            sweep_name,
            round_info={"soccfg": soccfg, "gen_ch": cfg.probe_pulse.ch},
            allow_array=True,
        )
        return sweep_name, xs

    def _make_viewers(self, plots: Plots, sweep_name: str):
        """Show six population heatmaps and two current-trace panels; return their viewers.

        Use plots to own the figure and sweep_name to label gain or frequency.
        Return six heatmap viewers in initial-state-major order, followed by
        two three-population line viewers. Plot errors propagate.
        """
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
                    xlabel="Probe gain (a.u.)"
                    if sweep_name == "gain"
                    else "Probe frequency (MHz)",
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
        non-positive lengths fail before acquisition. Classification uses the
        first readout tone's circle classifier.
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
        sweep_name, xs = self._resolve_outer_sweep(cfg, soccfg)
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
            context.plots, sweep_name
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

    def analyze(
        self,
        source: RunRecord[CfgT, T1WithToneSweepResult],
        options: T1WithToneSweepAnalyzeOptions,
        *,
        plots: Plots,
    ) -> None:
        """Plot three-state transition rates from both initial-state decays.

        Normalize complete outer-sweep rows from source, apply the optional confusion
        matrix, and fit rates in inverse us. options.ac_coeff converts the outer
        axis to photon number as ac_coeff * xs**2; options.xlabel overrides its
        label. Publish population maps and rate panels to plots; return no value.
        Fitting failures propagate.
        """
        # 1. Keep complete rows and correct their measured state populations.
        result = source.result
        ac_coeff, confusion_matrix, xlabel = (
            options.ac_coeff,
            options.confusion_matrix,
            options.xlabel,
        )

        xs, Ts, populations = (
            result.xs,
            result.lengths,
            result.counts / result.counts.sum(axis=-1, keepdims=True),
        )

        valid_mask = np.all(np.isfinite(populations), axis=(1, 2, 3))
        xs = xs[valid_mask]
        populations = populations[valid_mask]

        populations = correct_populations(
            populations, confusion_matrix, fallback_on_nonfinite=True
        )

        # 2. Fit both preparations together, then choose the displayed outer axis.
        rates, rate_Covs = _fit_transition_rates(Ts, populations)

        if ac_coeff is not None:
            xs = ac_coeff * xs**2

        # default the rate-panel x-label to the photon-number symbol when xs is in
        # photon units (matches the MIST overnight plot's r"$\bar n$" axis)
        if not xlabel:
            xlabel = r"$\bar n$" if ac_coeff is not None else "probe gain (a.u.)"

        # 3. Show the six population maps above the transition-rate panels.
        fig = Figure(figsize=(12, 8))
        plots.adopt("fit", fig)
        grid_spec = fig.add_gridspec(3, 3)
        ax_gg = fig.add_subplot(grid_spec[0, 0])
        ax_ge = fig.add_subplot(grid_spec[0, 1])
        ax_go = fig.add_subplot(grid_spec[0, 2])
        ax_eg = fig.add_subplot(grid_spec[1, 0])
        ax_ee = fig.add_subplot(grid_spec[1, 1])
        ax_eo = fig.add_subplot(grid_spec[1, 2])
        ax_Tg = fig.add_subplot(grid_spec[2, 0])
        ax_Te = fig.add_subplot(grid_spec[2, 1])
        ax_To = fig.add_subplot(grid_spec[2, 2])

        def _plot_population(ax, pop, label):
            ax.scatter([], [], s=0, label=label)
            ax.imshow(
                pop.T,
                aspect="auto",
                cmap="RdBu_r",
                extent=(xs[0], xs[-1], Ts[-1], Ts[0]),
            )
            ax.legend()

        _plot_population(ax_gg, populations[:, 0, :, 0], "Ground")
        _plot_population(ax_ge, populations[:, 0, :, 1], "Excited")
        _plot_population(ax_go, populations[:, 0, :, 2], "Other")
        _plot_population(ax_eg, populations[:, 1, :, 0], "Ground")
        _plot_population(ax_ee, populations[:, 1, :, 1], "Excited")
        _plot_population(ax_eo, populations[:, 1, :, 2], "Other")

        _plot_transition_rates(xs, rates, rate_Covs, (ax_Tg, ax_Te, ax_To), xlabel)

        ax_gg.set_ylabel("Time (µs)")
        ax_eg.set_ylabel("Time (µs)")
        ax_Tg.set_ylabel("Rate (µs⁻¹)")

        if source.cfg is not None and source.cfg.freq is not None and ac_coeff is None:
            # Full MHz labels need more space in each of the three columns.
            for ax in fig.axes:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3))

        fig.tight_layout()
