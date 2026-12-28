from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from numpy.typing import NDArray
from pydantic.dataclasses import dataclass as pydantic_dataclass
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.datafile import Variable
from zcu_tools.experiment import BaseResult, DataMeta, Experiment, RunSpec
from zcu_tools.experiment.axes_spec import (
    GroupedAxesSpec,
    GroupedLoadData,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.run_values import ReadoutClassesSpec
from zcu_tools.experiment.v2.runtime import run_acquire_reduced
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.experiment.v2.utils.populations import (
    can_correct_readout,
    estimate_population,
)
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    Pulse,
    PulseReadout,
    Readout,
    Reset,
    SweepCfg,
    TimelineBuilder,
)
from zcu_tools.program.v2.read_axes import Classify, ProductSums, product_sums

from zcu_lab.v2.support import live_errorbar

BRANCH_LABELS = ("Before reset", "Reset only", "Reset + Rabi")
BRANCH_COUNT = len(BRANCH_LABELS)
_RESET_STATES = tuple(range(BRANCH_COUNT))
_CLASS_COLORS = ("tab:blue", "tab:red", "tab:green")


class ResetCheckStats(ProductSums):
    """Final readout counts by gain, preparation branch and readout class."""

    state = Classify("readout")


@dataclass(frozen=True)
class ResetCheckResult(BaseResult):
    """Rounded gains (a.u.) and labelled counts for the three branches.

    Branches are independent preparations, not paired shot trajectories.
    """

    gains: Annotated[NDArray[np.float64], DataMeta("Gain", unit="a.u.")]
    stats: Annotated[
        ResetCheckStats,
        DataMeta(
            "Class counts", dims=("Gain", "Reset State", "Readout class"), unit="count"
        ),
    ]
    reset_states: Annotated[tuple[int, ...], DataMeta("Reset State")] = _RESET_STATES

    def __post_init__(self) -> None:
        if self.reset_states != _RESET_STATES:
            raise ValueError("Reset State must be (0, 1, 2) in branch order")


@pydantic_dataclass(frozen=True, config={"arbitrary_types_allowed": True})
class ResetCheckAnalyzeOptions:
    """Reset check does not expose analysis options."""


@dataclass(frozen=True)
class ResetCheckAnalysis:
    """Summarize the reset-only branch at n_points finite gain samples.

    mean_p_e and max_p_e are the mean and maximum excited probabilities.
    worst_gain is the drive gain at max_p_e. max_p_other is the largest
    Other probability, or None when this readout has no Other class.
    """

    mean_p_e: float
    max_p_e: float
    max_p_other: float | None
    worst_gain: float
    n_points: int


class ResetCheckCfg(ConfigBase):
    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Select the reset module applied before preparation, or leave empty to skip reset.",
        ),
    ] = None
    rabi_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit drive pulse",
            description="Enter the resonant drive that prepares the starting population and tests re-excitation.",
        ),
    ]
    tested_reset: Annotated[
        Reset.Cfg,
        FieldMeta(
            label="Tested reset",
            description="Enter the reset module inserted after the first qubit drive in the two reset branches.",
        ),
    ]
    readout: Annotated[
        PulseReadout.Cfg,
        FieldMeta(
            label="Readout",
            description="Enter the readout module applied at the end of the shot.",
        ),
    ]
    gain: Annotated[
        SweepCfg,
        FieldMeta(
            label="Qubit drive gain",
            unit="a.u.",
            description="Set the gain sweep in a.u. for both applications of the qubit drive.",
        ),
    ]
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


def restore_reset_check(data: GroupedLoadData[ResetCheckCfg]) -> ResetCheckResult:
    """Restore the gain grid and labelled counts for the three reset branches."""
    counts = data.variable("counts")
    classes = data.run_values.readout_classes("stats.classes")
    return ResetCheckResult(counts.axes[-1], ResetCheckStats(counts.z, classes=classes))


_NATIVE_V3 = GroupedAxesSpec(
    variables=(
        VariableSpec(
            variable="counts",
            axes=(
                VariableAxisSpec.generated_arange(label="Population", unit="None"),
                VariableAxisSpec(
                    values=_RESET_STATES,
                    label="Reset State",
                    unit="None",
                    dtype=np.int64,
                ),
                VariableAxisSpec(field_name="gains", label="Gain", unit="a.u."),
            ),
            z=VariableZSpec("stats.sums", label="Class counts", unit="count"),
        ),
    ),
    run_values=(ReadoutClassesSpec(field_name="stats.classes"),),
    result_type=ResetCheckResult,
    cfg_type=ResetCheckCfg,
    cfg_schema_version="4.0",
    tag="singleshot/reset_check",
    result_builder=restore_reset_check,
)


def _labber_variables(result: ResetCheckResult) -> Mapping[str, Variable]:
    # Labber uses numeric class indices, not the Native string coordinate.
    (counts,) = _NATIVE_V3.variables
    return {"counts": counts.variable_from_result(result, context=_NATIVE_V3.tag)}


class ResetCheckExp(Experiment[ResetCheckResult, ResetCheckCfg]):
    Options: ClassVar[type[ResetCheckAnalyzeOptions]] = ResetCheckAnalyzeOptions

    RUN_SPEC: ClassVar[RunSpec[ResetCheckResult, ResetCheckCfg]] = RunSpec(
        tag=_NATIVE_V3.tag,
        result_type=ResetCheckResult,
        cfg_type=ResetCheckCfg,
        cfg_schema_version=_NATIVE_V3.cfg_schema_version,
        native_v3=_NATIVE_V3,
        labber_builder=_labber_variables,
    )

    def run(
        self,
        cfg: ResetCheckCfg,
        *,
        context: RunContext,
    ) -> ResetCheckResult:
        """Compare classified populations before and after the tested reset.

        Each independent branch starts with optional reset and a gain-swept
        Rabi pulse, then applies no tested reset, tested reset alone, or tested
        reset followed by the same Rabi pulse, before readout. Return quantized
        gains and summed counts in (gain, branch, class) order. The pulse readout
        determines the available classes. Missing or unusable classification
        raises ValueError before acquisition. The branches are independent, not
        paired trajectories or measurements of reset-channel fidelity.
        """
        # 1. Sweep gain outside the three-way hardware branch loop.
        soc, soccfg = context.soc, context.soccfg
        cfg = deepcopy(cfg)
        gains = sweep2array(
            cfg.gain,
            "gain",
            {"soccfg": soccfg, "gen_ch": cfg.rabi_pulse.ch},
        )

        builder = TimelineBuilder(soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay)
        gain = builder.add_sweep("gain", cfg.gain)
        rabi_pulse = Pulse("rabi_pulse", cfg.rabi_pulse, gain=gain)
        tested_reset = Reset("tested_reset", cfg.tested_reset)
        builder.add_loop("reset_sel", BRANCH_COUNT)
        if cfg.reset is not None:
            builder.emit(Reset("reset", cfg.reset))
        builder.emit(rabi_pulse)
        builder.delay_by_timeline()
        with builder.branch(by="reset_sel", align_timeline=False) as cases:
            with cases.case(1):
                builder.emit(tested_reset)
            with cases.case(2):
                builder.emit(tested_reset)
                builder.emit(rabi_pulse)
        builder.delay_by_timeline()
        builder.emit(Readout("readout", cfg.readout))

        program = builder.build()
        reducer = product_sums(program, ResetCheckStats.axes)
        labels = reducer.classes[0].labels

        # 2. Show every classified outcome for the three preparations.
        figure, _ = context.plots.subplots(
            ncols=3,
            num="measurement",
            figsize=(10, 4.5),
            layout="constrained",
        )
        figure.suptitle("Single-shot reset check")
        viewers = [live_errorbar(ax, num_lines=len(labels)) for ax in figure.axes]
        for ax, branch in zip(figure.axes, BRANCH_LABELS, strict=True):
            ax.set(
                xlabel="Qubit drive gain (a.u.)",
                ylabel="Outcome probability",
                title=branch,
            )
            for line, bars, (state, color) in zip(
                ax.lines,
                ax.collections,
                zip(labels, _CLASS_COLORS[: len(labels)], strict=True),
                strict=True,
            ):
                line.set(
                    label=f"P({_display_label(state)})",
                    color=color,
                    marker="o",
                    markersize=3,
                )
                bars.set_color(color)
            ax.legend(loc="upper right")

        @context.plots.on_plot_thread
        def update(data: NDArray[np.float64]):
            """Show class fractions and their shot SEM in a panel per branch."""
            stats = ResetCheckStats(data, classes=reducer.classes)
            populations, sem = estimate_population(stats.state, correct=False)
            return tuple(
                artist
                for i, viewer in enumerate(viewers)
                for artist in viewer.set(gains, populations[:, i].T, sem[:, i].T)
            )

        figure.show()
        buffer = SignalBuffer(
            (gains.size, BRANCH_COUNT, *reducer.feature_shape),
            dtype=np.float64,
            on_update=update,
        )
        with Schedule(buffer, scope=context.scope) as sched:
            # 3. Retain the cumulative class counts from completed rounds.
            run_acquire_reduced(sched, program, soc, reducer=reducer, rounds=cfg.rounds)
            sched.trigger_update(flush=True)
        return ResetCheckResult(
            gains=gains,
            stats=ResetCheckStats(buffer.array, classes=reducer.classes),
        )

    def analyze(
        self,
        source: RunRecord[ResetCheckCfg, ResetCheckResult],
        options: ResetCheckAnalyzeOptions,
        *,
        plots: Plots,
    ) -> ResetCheckAnalysis:
        """Summarize reset-only excited and Other populations across sampled gains.

        Use the correction table saved with the counts, if usable. Report
        maximum Other only for circle readout. Plot the three independent
        branches. Invalid axes or no finite reset-only samples raise ValueError.
        """
        del options
        # 1. Estimate the fractions and shot errors of each recorded class.
        result = source.result
        stats = result.stats
        labels = stats.state.labels
        if stats.sums.shape != (result.gains.size, BRANCH_COUNT, len(labels)):
            raise ValueError(
                "Reset check requires counts ordered by gain, branch and class"
            )
        populations, sem = estimate_population(stats.state)

        # 2. Summarize finite reset-only samples, not reset-channel fidelity.
        reset_e = populations[:, 1, labels.index("e")]
        valid = np.isfinite(result.gains) & np.isfinite(populations[:, 1]).all(axis=-1)
        if not valid.any():
            raise ValueError("No finite reset-only populations to analyze")
        worst = np.flatnonzero(valid)[np.argmax(reset_e[valid])]
        analysis = ResetCheckAnalysis(
            float(np.mean(reset_e[valid])),
            float(reset_e[worst]),
            float(np.max(populations[valid, 1, labels.index("other")]))
            if "other" in labels
            else None,
            float(result.gains[worst]),
            int(valid.sum()),
        )

        # 3. Compare the three branches, with upward/downward shot sampling errors.
        fig, _ = plots.subplots(
            num="populations",
            ncols=3,
            figsize=(10, 4.5),
            layout="constrained",
        )
        correction = " · Readout corrected" if can_correct_readout(stats) else ""
        fig.suptitle(f"Single-shot reset check{correction}")
        order = np.argsort(result.gains)
        for branch, ax in enumerate(fig.axes):
            for outcome, (state, color) in enumerate(
                zip(labels, _CLASS_COLORS[: len(labels)], strict=True)
            ):
                ax.errorbar(
                    result.gains[order],
                    populations[order, branch, outcome],
                    yerr=sem[order, branch, outcome],
                    fmt="o-",
                    markersize=3,
                    capsize=2,
                    label=f"P({_display_label(state)})",
                    color=color,
                )
            ax.set(
                xlabel="Qubit drive gain (a.u.)",
                ylabel="Outcome probability",
                title=BRANCH_LABELS[branch],
            )
        handles, names = fig.axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            names,
            loc="outside lower center",
            ncols=len(labels),
            title="Data ± shot SEM",
        )
        ax_reset = fig.axes[1]
        ax_reset.axvline(analysis.worst_gain, color="0.35", linestyle=":")
        ax_reset.set_title(
            f"Reset only\nMean P(e) = {analysis.mean_p_e:.2%}\n"
            f"Worst P(e) = {analysis.max_p_e:.2%} "
            f"at {analysis.worst_gain:.3g} a.u.",
            fontsize=10,
        )
        return analysis


def _display_label(state: str) -> str:
    return "Other" if state == "other" else state
