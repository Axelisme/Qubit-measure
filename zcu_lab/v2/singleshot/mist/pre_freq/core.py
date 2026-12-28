from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from numpy.typing import NDArray
from pydantic.dataclasses import dataclass as pydantic_dataclass
from zcu_tools.analysis.shot_uncertainty import (
    class_probability_covariance,
    corrected_population_sem,
)
from zcu_tools.analysis.singleshot import correct_populations
from zcu_tools.cfg_model import ConfigBase, FieldMeta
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
    VariableZSpec,
)
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime import run_acquire_reduced
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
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
from zcu_tools.program.v2.modules.readout import (
    require_circle_classifiers,
)
from zcu_tools.program.v2.read_axes import product_sums

from zcu_lab.v2.singleshot.mist.statistics import (
    MIST_LABELS,
    POPULATION_AXIS,
    MISTStats,
)
from zcu_lab.v2.support import live_errorbar


@dataclass(frozen=True)
class PreFreqResult(BaseResult):
    """Rounded preparation freqs in MHz and class counts (Nfreq, 3).

    The final state axis of stats is labelled g/e/Other.
    Counts sum over shots and completed rounds, without normalization.
    Unmeasured points remain NaN after cancellation.
    """

    freqs: Annotated[NDArray[np.float64], DataMeta("PrePulse frequency", unit="MHz")]
    stats: Annotated[
        MISTStats,
        DataMeta(
            "Class counts", dims=("PrePulse frequency", "Readout class"), unit="count"
        ),
    ]


@pydantic_dataclass(frozen=True, config={"arbitrary_types_allowed": True})
class PreFreqAnalyzeOptions:
    confusion_matrix: NDArray[np.float64] | None = None


class PreFreqCfg(ConfigBase):
    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Select the reset module applied before preparation, or leave empty to skip reset.",
        ),
    ] = None
    init_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Preparation pulse",
            description="Enter the qubit pulse with the RF frequency swept before the MIST tone.",
        ),
    ]
    pi_pulse: Annotated[
        Pulse.Cfg | None,
        FieldMeta(
            label="Optional π pulse",
            description="Select a calibrated g↔e π pulse after preparation, or leave empty to skip it.",
        ),
    ] = None
    probe_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="MIST tone",
            description="Enter the cavity drive applied after preparation and before the classification readout.",
        ),
    ]
    readout: Annotated[
        PulseReadout.Cfg,
        FieldMeta(
            label="Readout",
            description="Enter the readout module applied at the end of the shot.",
        ),
    ]
    freq: Annotated[
        SweepCfg,
        FieldMeta(
            label="Preparation RF frequency",
            unit="MHz",
            description="Fill in the confirmed preparation pulse RF endpoints (MHz) if blank, using the qubit transition as the center and finding that frequency first if unknown.",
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


def _restore_counts(data: GroupedLoadData[PreFreqCfg]) -> PreFreqResult:
    """Restore the Native v3 sweep and its fixed g/e/Other count axis."""
    counts = data.variable("counts")
    indices, freqs = counts.axes
    return PreFreqResult(freqs, MISTStats.from_legacy(indices, counts.z))


_COUNTS_V3 = VariableSpec(
    "counts",
    (
        POPULATION_AXIS,
        VariableAxisSpec(
            field_name="freqs", label="PrePulse frequency", unit="Hz", scale=1e6
        ),
    ),
    VariableZSpec("stats.sums", label="Counts", unit="shots", dtype=np.float64),
)


def _labber_counts(result: PreFreqResult) -> Mapping[str, Variable]:
    """Export the measured counts with their historical numeric population axis."""
    return {
        "counts": _COUNTS_V3.variable_from_result(
            result, context="singleshot/mist/pre_freq"
        )
    }


class PreFreqExp(Experiment[PreFreqResult, PreFreqCfg]):
    Options: ClassVar[type[PreFreqAnalyzeOptions]] = PreFreqAnalyzeOptions

    RUN_SPEC: ClassVar[RunSpec[PreFreqResult, PreFreqCfg]] = RunSpec(
        tag="singleshot/mist/pre_freq",
        result_type=PreFreqResult,
        cfg_type=PreFreqCfg,
        cfg_schema_version="4.0",
        native_v3=GroupedAxesSpec(
            variables=(_COUNTS_V3,),
            result_type=PreFreqResult,
            cfg_type=PreFreqCfg,
            cfg_schema_version="4.0",
            tag="singleshot/mist/pre_freq",
            result_builder=_restore_counts,
        ),
        labber_builder=_labber_counts,
    )

    def run(self, cfg: PreFreqCfg, *, context: RunContext) -> PreFreqResult:
        """Measure MIST populations versus the preparation-pulse frequency.

        After optional reset, sweep init_pulse frequency on the board, apply
        the optional pi pulse, then the fixed probe pulse and readout.
        Return rounded preparation frequencies (MHz) and classified G/E/Other
        counts shaped (Nfreq, 3), summed over shots and completed rounds.

        cfg.readout supplies a circle classifier per ADC with a positive radius.
        Other counts unclassified shots, not calibrated leakage.
        Optional confusion correction belongs to subsequent analysis.
        """

        # 1. Sweep the preparation tone, not the later MIST probe.
        soc, soccfg = context.soc, context.soccfg
        cfg = deepcopy(cfg)
        # 2. Keep the G/E/Other contract for every declared ADC.
        require_circle_classifiers(cfg.readout)

        freqs = sweep2array(
            cfg.freq,
            "freq",
            {"soccfg": soccfg, "gen_ch": cfg.init_pulse.ch},
        )

        # 3. Show the measured G/E/Other fractions in classifier order.

        figure, ax = context.plots.subplots(num="measurement", layout="constrained")
        figure.suptitle("MIST preparation spectrum")
        ax.set(xlabel="Preparation RF frequency (MHz)", ylabel="Outcome probability")
        viewer = live_errorbar(ax, num_lines=len(MIST_LABELS))
        for line, bars, label, color in zip(
            ax.lines,
            ax.collections,
            ("P(g)", "P(e)", "P(other)"),
            ("tab:blue", "tab:red", "tab:green"),
            strict=True,
        ):
            line.set(label=label, color=color, marker="o", markersize=3)
            bars.set_color(color)
        ax.legend(loc="upper right")

        @context.plots.on_plot_thread
        def update(data: NDArray[np.float64]):
            """Display class fractions and their shot SEM."""
            totals = data.sum(axis=-1)
            covariance = class_probability_covariance(data)
            sem = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1))
            return viewer.set(freqs, (data / totals[..., None]).T, sem.T)

        figure.show()
        buffer = SignalBuffer(
            (len(freqs), len(MIST_LABELS)),
            dtype=np.float64,
            on_update=update,
        )
        # Vary initialization before the optional pi pulse and fixed probe.
        builder = TimelineBuilder(soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay)
        freq = builder.add_sweep("freq", cfg.freq)
        if cfg.reset is not None:
            builder.emit(Reset("reset", cfg.reset))
        builder.emit(Pulse("init_pulse", cfg.init_pulse, freq=freq))
        builder.emit(Pulse("pi_pulse", cfg.pi_pulse))
        builder.emit(Pulse("probe_pulse", cfg.probe_pulse))
        builder.emit(Readout("readout", cfg.readout))
        prog = builder.build()
        reducer = product_sums(prog, MISTStats.axes)
        with Schedule(buffer, scope=context.scope) as sched:
            run_acquire_reduced(
                sched,
                prog,
                soc,
                reducer=reducer,
                rounds=cfg.rounds,
            )

        # 4. Keep the unnormalized G/E/Other counts in the saved Result.
        stats = MISTStats(buffer.array, classes=reducer.classes)
        return PreFreqResult(freqs=freqs, stats=stats)

    def analyze(
        self,
        source: RunRecord[PreFreqCfg, PreFreqResult],
        options: PreFreqAnalyzeOptions,
        *,
        plots: Plots,
    ) -> None:
        """Plot G/E/Other populations versus preparation frequency in MHz.

        Normalize the explicit run's G/E/Other counts and apply the optional
        confusion matrix. Publish a named fit figure without estimating scalars.
        Three-column data can be analyzed without cfg. Legacy G/E data raise
        ValueError.
        """
        # 1. Normalize G/E/Other counts and apply optional confusion correction.
        result = source.result
        freqs, populations = result.freqs, result.stats.sums
        populations = populations / populations.sum(axis=-1, keepdims=True)

        classified = populations
        populations = correct_populations(
            classified, options.confusion_matrix, clip=False, fallback_on_nonfinite=True
        )
        confusion_matrix = (
            None if populations is classified else options.confusion_matrix
        )
        sem = corrected_population_sem(result.stats.sums, confusion_matrix)

        # 2. Isolate preparation-frequency dependence with the later probe held fixed.
        _, ax = plots.subplots(
            num="fit",
            figsize=(7, 5),
            layout="constrained",
        )
        for index, (label, color) in enumerate(
            zip(
                ("P(g)", "P(e)", "P(other)"),
                ("tab:blue", "tab:red", "tab:green"),
                strict=True,
            )
        ):
            ax.errorbar(
                freqs,
                populations[:, index],
                yerr=sem[:, index],
                fmt="o-",
                markersize=3,
                label=label,
                color=color,
            )
        correction = "" if confusion_matrix is None else " · Readout corrected"
        ax.set(
            title=f"MIST preparation spectrum{correction}",
            xlabel="Preparation RF frequency (MHz)",
            ylabel="Outcome probability",
        )
        ax.legend(loc="upper right")
