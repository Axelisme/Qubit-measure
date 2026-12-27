from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field
from pydantic.dataclasses import dataclass as pydantic_dataclass
from zcu_tools.analysis.fitting.multi_decay import (
    PopulationDecayAnalysis,
    fit_population_decay,
)
from zcu_tools.analysis.readout_classes import ReadoutClasses
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.experiment import (
    Experiment,
    GroupedAxesSpec,
    GroupedLoadData,
    ReadoutClassesSpec,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime import (
    Schedule,
    SignalBuffer,
    run_acquire_reduced,
)
from zcu_tools.experiment.v2.utils.populations import (
    can_correct_readout,
    estimate_population,
)
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.experiment.v2.utils.t1_sampling import materialize_nonuniform_t1_delays
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    DelayAuto,
    Pulse,
    PulseReadout,
    Readout,
    Reset,
    SweepCfg,
    TimelineBuilder,
)
from zcu_tools.program.v2.read_axes import Classify, ProductSums, product_sums

from zcu_lab.v2.support import live_errorbar

_CLASS_COLORS = ("tab:blue", "tab:red", "tab:green")


class T1Stats(ProductSums):
    """Shot counts of the final readout, by delay and by preparation (0 = g, 1 = e)."""

    state = Classify("readout")


@dataclass(frozen=True)
class T1Result:
    """Delays in us and shot counts summed over acquired rounds.

    stats counts have axes (delay, preparation, class). Preparation is 0 without
    and 1 with the pi pulse. The classes are those of the readout calibration
    used in this run. Unmeasured entries are NaN.
    """

    lengths: NDArray[np.float64]
    stats: T1Stats


@pydantic_dataclass(frozen=True, config={"arbitrary_types_allowed": True})
class T1AnalyzeOptions:
    skip: int = Field(default=0, ge=0)


class T1Cfg(ConfigBase):
    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Select the reset module applied before preparation, or leave empty to skip reset.",
        ),
    ] = None
    pi_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="g↔e π pulse",
            description="Enter the calibrated π pulse used only for the e preparation.",
        ),
    ]
    readout: Annotated[
        PulseReadout.Cfg,
        FieldMeta(
            label="Readout",
            description="Enter the readout module applied at the end of the shot.",
        ),
    ]
    delay: Annotated[
        SweepCfg,
        FieldMeta(
            label="Free evolution time",
            unit="µs",
            description="Set the delay sweep in µs between the g/e preparation and readout.",
        ),
    ]
    sampling: Literal["linear", "decay"] = "decay"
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


def restore_t1(data: GroupedLoadData[T1Cfg]) -> T1Result:
    """Rebuild the delays and the counts with their classes from a native file."""
    counts = data.variable("counts")
    classes = data.run_values.readout_classes("stats.classes")
    return T1Result(counts.axes[-1], T1Stats(counts.z, classes=classes))


class T1Exp(Experiment[T1Result, T1Cfg]):
    """Measure I/pi-prepared relaxation and fit the transition rates between classes."""

    Options: ClassVar[type[T1AnalyzeOptions]] = T1AnalyzeOptions

    AXES_SPEC: ClassVar[GroupedAxesSpec[T1Result, T1Cfg]] = GroupedAxesSpec(
        variables=(
            VariableSpec(
                variable="counts",
                axes=(
                    VariableAxisSpec.generated_arange(label="Population", unit="None"),
                    VariableAxisSpec(
                        values=(0, 1),
                        label="Initial State",
                        unit="None",
                        dtype=np.int64,
                    ),
                    VariableAxisSpec(
                        field_name="lengths", label="Time", unit="s", scale=1e-6
                    ),
                ),
                z=VariableZSpec("stats.sums", label="Class counts", unit="count"),
            ),
        ),
        run_values=(ReadoutClassesSpec(field_name="stats.classes"),),
        result_type=T1Result,
        cfg_type=T1Cfg,
        cfg_schema_version="5.0",
        tag="singleshot/t1",
        result_builder=restore_t1,
    )

    def _live_update(
        self,
        plots: Plots,
        lengths: NDArray[np.float64],
        classes: tuple[ReadoutClasses, ...],
    ):
        """Show the measured class fractions and return their live artist updater."""
        labels = classes[0].labels
        figure, _ = plots.subplots(
            nrows=2,
            ncols=len(labels),
            num="measurement",
            figsize=(10, 6),
            layout="constrained",
        )
        figure.suptitle("Single-shot T1")
        viewers = [live_errorbar(ax) for ax in figure.axes]
        for index, ax in enumerate(figure.axes):
            preparation, column = divmod(index, len(labels))
            ax.set(
                xlabel="Free evolution time (µs)",
                ylabel=f"P({labels[column]})",
                title=("No π pulse", "With π pulse")[preparation],
            )
            ax.lines[0].set(color=_CLASS_COLORS[column], marker="o", markersize=3)
            ax.collections[0].set_color(_CLASS_COLORS[column])

        @plots.on_plot_thread
        def update(counts: NDArray[np.float64]):
            """Show class fractions and their shot SEM."""
            s = T1Stats(counts, classes=classes)
            populations, sem = estimate_population(s.state, correct=False)
            return tuple(
                artist
                for index, viewer in enumerate(viewers)
                for artist in viewer.set(
                    lengths,
                    populations[:, *divmod(index, len(labels))],
                    sem[:, *divmod(index, len(labels))],
                )
            )

        figure.show()
        return update

    def run(self, cfg: T1Cfg, *, context: RunContext) -> T1Result:
        """Measure I/pi-prepared relaxation with a linear or decay-sampled delay.

        cfg.delay is a time window in us. Linear sampling sweeps delay on-board;
        decay sampling concentrates points in the decay and uses a cycle table.
        Return quantized lengths in us and summed counts of every class that the
        readout's classifier distinguishes. A readout without a usable classifier
        raises ValueError before acquisition, as do decay points that collide on
        the time grid.
        """
        # 1. Choose the acquisition path for the requested sampling.
        if cfg.sampling == "linear":
            return self._run_linear(cfg, context=context)
        return self._run_decay(cfg, context=context)

    def _run_linear(self, cfg: T1Cfg, *, context: RunContext) -> T1Result:
        """Acquire both preparations with linear board delays; return counts and actual times."""
        # 1. Quantize uniform delays on the board's time grid.
        lengths = sweep2array(cfg.delay, "time", {"soccfg": context.soccfg})
        # 2. Compare reset-only and pi-prepared relaxation with board-swept waits.
        builder = TimelineBuilder(
            context.soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay
        )
        delay = builder.add_sweep("delay", cfg.delay)
        builder.add_loop("ge", 2)
        if cfg.reset is not None:
            builder.emit(Reset("reset", cfg.reset))
        builder.delay_by_timeline()
        with (
            builder.branch(by="ge", align_timeline=False) as cases,
            cases.case(1),
        ):
            builder.emit(Pulse("pi_pulse", cfg.pi_pulse))
        builder.delay_by_timeline()
        builder.timeline_inc(delay)
        builder.emit(Readout("readout", cfg.readout))
        program = builder.build()
        # 3. Count each class; the readout's calibration decides the classes.
        reducer = product_sums(program, T1Stats.axes)
        buffer = SignalBuffer(
            (len(lengths), 2, *reducer.feature_shape),
            dtype=np.float64,
            on_update=self._live_update(context.plots, lengths, reducer.classes),
        )
        with Schedule(buffer, scope=context.scope) as sched:
            run_acquire_reduced(
                sched, program, context.soc, reducer=reducer, rounds=cfg.rounds
            )
        stats = T1Stats(buffer.array, classes=reducer.classes)
        return T1Result(lengths=lengths, stats=stats)

    def _run_decay(self, cfg: T1Cfg, *, context: RunContext) -> T1Result:
        """Acquire both preparations with nonuniform decay sampling; return counts and actual times."""
        # 1. Resolve distinct decay-weighted delays for the I/pi relaxation comparison.
        lengths = materialize_nonuniform_t1_delays(
            cfg.delay, soccfg=context.soccfg
        ).times_us
        # 2. Compare I/pi relaxation with table-driven waits.
        builder = TimelineBuilder(
            context.soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay
        )
        delay = builder.add_table_sweep("delay", lengths.tolist())
        builder.add_loop("ge", 2)
        if cfg.reset is not None:
            builder.emit(Reset("reset", cfg.reset))
        builder.delay_by_timeline()
        with (
            builder.branch(by="ge", align_timeline=False) as cases,
            cases.case(1),
        ):
            builder.emit(Pulse("pi_pulse", cfg.pi_pulse))
        builder.delay_by_timeline()
        builder.emit(DelayAuto("t1_delay", t=delay))
        builder.emit(Readout("readout", cfg.readout))
        program = builder.build()
        # 3. Count each class; the readout's calibration decides the classes.
        reducer = product_sums(program, T1Stats.axes)
        buffer = SignalBuffer(
            (len(lengths), 2, *reducer.feature_shape),
            dtype=np.float64,
            on_update=self._live_update(context.plots, lengths, reducer.classes),
        )
        with Schedule(buffer, scope=context.scope) as sched:
            run_acquire_reduced(
                sched, program, context.soc, reducer=reducer, rounds=cfg.rounds
            )
        stats = T1Stats(buffer.array, classes=reducer.classes)
        return T1Result(lengths=lengths, stats=stats)

    def analyze(
        self,
        source: RunRecord[T1Cfg, T1Result],
        options: T1AnalyzeOptions,
        *,
        plots: Plots,
    ) -> PopulationDecayAnalysis:
        """Plot both preparations and report the decay times and joint fit quality.

        source supplies delay times in µs and the counts of each class. Skip the
        first options.skip points, undo misreads with the table saved in the data
        when there is a usable one, and fit both preparations together: a
        two-level model for g/e counts gives T1, a three-level model for three
        classes gives T1 and T1b. T1 belongs to the mode with the larger amplitude
        in the e-prepared e population. Fitting errors propagate.
        """
        # 1. Turn the counts into corrected fractions of each class.
        lengths, s = source.result.lengths[options.skip :], source.result.stats
        populations, sem = estimate_population(s.state)
        populations, sem = populations[options.skip :], sem[options.skip :]
        labels = s.state.labels

        # 2. Fit both preparations together; 0 is g and 1 is e.
        fit = fit_population_decay(lengths, populations[:, 0], populations[:, 1])
        decay_times = fit.decay_times

        # 3. Render counted fractions and the fitted decay on matching panels.
        fig, _ = plots.subplots(
            num="fit",
            nrows=2,
            ncols=len(labels),
            figsize=(10, 6),
            layout="constrained",
        )
        title = "Single-shot T1"
        if can_correct_readout(s):
            title += " · Readout corrected"
        times = ", ".join(
            f"{name} = {value:.3g}"
            for name, value in zip(("T1", "T1b"), decay_times, strict=False)
        )
        model = "Two-level" if len(labels) == 2 else "Three-level"
        fig.suptitle(
            f"{title}\n{times} µs · {model} fit · "
            f"Reduced χ² = {fit.diagnostics.reduced_chi_square:.3g}"
        )
        dense_time = np.linspace(float(lengths.min()), float(lengths.max()), 250)
        curve = fit.curve(dense_time)
        for index, ax in enumerate(fig.axes):
            preparation, column = divmod(index, len(labels))
            color = _CLASS_COLORS[column]
            ax.errorbar(
                lengths,
                populations[:, preparation, column],
                yerr=sem[:, preparation, column],
                fmt="o",
                markersize=3,
                capsize=2,
                color=color,
                label="Data ± shot SEM",
            )
            ax.plot(
                dense_time,
                curve[:, preparation, column],
                color=color,
                label="Rate model",
            )
            ax.set(
                xlabel="Free evolution time (µs)",
                ylabel=f"P({labels[column]})",
                title=("No π pulse", "With π pulse")[preparation],
            )
        fig.axes[len(labels) - 1].legend(loc="lower right", fontsize=10)
        return PopulationDecayAnalysis(decay_times, fit.fit_quality)
