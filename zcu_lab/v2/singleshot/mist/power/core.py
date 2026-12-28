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
class PowerResult(BaseResult):
    """Rounded gains in a.u. and class counts (Ngain, 3).

    The final state axis of stats is labelled g/e/Other.
    Counts sum over shots and completed rounds, without normalization.
    Unmeasured points remain NaN after cancellation.
    """

    gains: Annotated[NDArray[np.float64], DataMeta("Drive gain", unit="a.u.")]
    stats: Annotated[
        MISTStats,
        DataMeta("Class counts", dims=("Drive gain", "Readout class"), unit="count"),
    ]


@pydantic_dataclass(frozen=True, config={"arbitrary_types_allowed": True})
class PowerAnalyzeOptions:
    ac_coeff: float | None = None
    log_scale: bool = False
    confusion_matrix: NDArray[np.float64] | None = None


class PowerCfg(ConfigBase):
    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Select the reset module applied before preparation, or leave empty to skip reset.",
        ),
    ] = None
    init_pulse: Annotated[
        Pulse.Cfg | None,
        FieldMeta(
            label="Initial preparation pulse",
            description="Select the pulse applied before the probe, or leave empty to omit it.",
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
    gain: Annotated[
        SweepCfg,
        FieldMeta(
            label="MIST drive gain",
            unit="a.u.",
            description="Set the MIST tone gain sweep in a.u. while holding its RF frequency fixed.",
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


def _restore_counts(data: GroupedLoadData[PowerCfg]) -> PowerResult:
    """Restore the Native v3 sweep and its fixed g/e/Other count axis."""
    counts = data.variable("counts")
    indices, gains = counts.axes
    return PowerResult(gains, MISTStats.from_legacy(indices, counts.z))


_COUNTS_V3 = VariableSpec(
    "counts",
    (
        POPULATION_AXIS,
        VariableAxisSpec(field_name="gains", label="Drive gain", unit="a.u."),
    ),
    VariableZSpec("stats.sums", label="Counts", unit="shots", dtype=np.float64),
)


def _labber_counts(result: PowerResult) -> Mapping[str, Variable]:
    """Export the measured counts with their historical numeric population axis."""
    return {
        "counts": _COUNTS_V3.variable_from_result(
            result, context="singleshot/mist/power"
        )
    }


class PowerExp(Experiment[PowerResult, PowerCfg]):
    Options: ClassVar[type[PowerAnalyzeOptions]] = PowerAnalyzeOptions

    RUN_SPEC: ClassVar[RunSpec[PowerResult, PowerCfg]] = RunSpec(
        tag="singleshot/mist/power",
        result_type=PowerResult,
        cfg_type=PowerCfg,
        cfg_schema_version="4.0",
        native_v3=GroupedAxesSpec(
            variables=(_COUNTS_V3,),
            result_type=PowerResult,
            cfg_type=PowerCfg,
            cfg_schema_version="4.0",
            tag="singleshot/mist/power",
            result_builder=_restore_counts,
        ),
        labber_builder=_labber_counts,
    )

    def run(self, cfg: PowerCfg, *, context: RunContext) -> PowerResult:
        """Measure MIST populations versus probe gain.

        Apply optional reset and init, sweep probe gain on the board, then
        read out. Return rounded gains (a.u.) and classified G/E/Other counts
        shaped (Ngain, 3), summed over shots and completed rounds. Gain is not
        calibrated power; analysis can convert it to photons with ac_coeff.

        cfg.readout supplies a circle classifier per ADC with a positive radius.
        Other counts unclassified shots, not calibrated leakage.
        Confusion correction and photon/log plotting are analysis choices.
        """

        # 1. Prepare the hardware gain grid before collecting populations.
        soc, soccfg = context.soc, context.soccfg
        cfg = deepcopy(cfg)
        # 2. Keep the G/E/Other contract for every declared ADC.
        require_circle_classifiers(cfg.readout)

        gains = sweep2array(
            cfg.gain,
            "gain",
            {"soccfg": soccfg, "gen_ch": cfg.probe_pulse.ch},
        )

        # 3. Show the measured G/E/Other fractions in classifier order.

        figure, ax = context.plots.subplots(num="measurement", layout="constrained")
        figure.suptitle("MIST gain scan")
        ax.set(xlabel="MIST drive gain (a.u.)", ylabel="Outcome probability")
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
        ax.legend(loc="upper right", ncols=3)

        @context.plots.on_plot_thread
        def update(data: NDArray[np.float64]):
            """Display class fractions and their shot SEM."""
            totals = data.sum(axis=-1)
            covariance = class_probability_covariance(data)
            sem = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1))
            return viewer.set(gains, (data / totals[..., None]).T, sem.T)

        figure.show()
        buffer = SignalBuffer(
            (len(gains), len(MIST_LABELS)),
            dtype=np.float64,
            on_update=update,
        )
        # Repeat reset/preparation/probe/readout at each hardware sweep point.
        builder = TimelineBuilder(soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay)
        gain = builder.add_sweep("gain", cfg.gain)
        if cfg.reset is not None:
            builder.emit(Reset("reset", cfg.reset))
        builder.emit(Pulse("init_pulse", cfg.init_pulse))
        builder.emit(Pulse("probe_pulse", cfg.probe_pulse, gain=gain))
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
        return PowerResult(gains=gains, stats=stats)

    def analyze(
        self,
        source: RunRecord[PowerCfg, PowerResult],
        options: PowerAnalyzeOptions,
        *,
        plots: Plots,
    ) -> None:
        """Plot the run's [g,e,other] fractions with optional confusion correction.

        source supplies the saved sweep grid and three-column counts;
        normalize each point before confusion correction.
        cfg may be None. options controls correction and any axis conversion.
        Publish the fit figure to plots. Legacy G/E data raise ValueError.
        """
        # 1. Normalize G/E/Other counts and apply optional confusion correction.
        result = source.result
        gains, populations = result.gains, result.stats.sums
        populations = populations / populations.sum(axis=-1, keepdims=True)

        classified = populations
        populations = correct_populations(
            classified, options.confusion_matrix, clip=False, fallback_on_nonfinite=True
        )
        confusion_matrix = (
            None if populations is classified else options.confusion_matrix
        )
        sem = corrected_population_sem(result.stats.sums, confusion_matrix)

        # 2. Use gain coordinates unless a photon-number calibration is supplied.
        if options.ac_coeff is None:
            xs = gains
            xlabel = "MIST drive gain (a.u.)"
        else:
            xs = options.ac_coeff * gains**2
            xlabel = "Mean cavity photon number (count)"

        # 3. Show probe-induced populations with optional logarithmic gain/photon axis.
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
                xs,
                populations[:, index],
                yerr=sem[:, index],
                fmt="o-",
                markersize=3,
                capsize=2,
                label=label,
                color=color,
            )
        correction = "" if confusion_matrix is None else " · Readout corrected"
        ax.set(
            title=f"MIST gain scan{correction}",
            xlabel=xlabel,
            ylabel="Outcome probability",
        )
        ax.legend(loc="upper right", title="Data ± shot SEM")
        if options.log_scale:
            ax.set_xscale("log")
