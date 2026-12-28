"""Three preparation-label IQ references through legacy Module/Schedule acquisition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from matplotlib.axes import Axes
from numpy.typing import NDArray
from pydantic import Field
from zcu_tools.analysis.singleshot import ReferenceIQAnalysis, analyze_reference_iq
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.experiment import BaseResult, DataMeta, Experiment, RunSpec
from zcu_tools.experiment.axes_spec import AxesSpec
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime import RunOptions, run_acquire_shots
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import Pulse, PulseReadout, TimelineBuilder

from zcu_lab.v2.singleshot._calibration_labber import raw_iq_labber_variables
from zcu_lab.v2.support.singleshot.util import raw_shots_to_signal

_PREPARED_STATES = (0, 1, 2)


@dataclass(frozen=True)
class QutritPopulationResult(BaseResult):
    """signals: (3,shots) complex mean-sample ADC IQ, not classified populations.

    prepared_states: [0,1,2] names g/no pulse, e/pi01, f/pi03 then pi32 rows.
    shot_indices: zero-based acquired shot axis. Unfinished rows remain NaN.
    These labels describe requested preparations, not guaranteed pure states.
    """

    signals: Annotated[
        NDArray[np.complex128],
        DataMeta("Signal", dims=("Prepared State", "Shot Index"), unit="a.u."),
    ]
    shot_indices: Annotated[NDArray[np.int64], DataMeta("Shot Index")]
    prepared_states: Annotated[tuple[int, ...], DataMeta("Prepared State")] = (
        _PREPARED_STATES
    )

    def __post_init__(self) -> None:
        if self.prepared_states != _PREPARED_STATES:
            raise ValueError("Prepared State must be (0, 1, 2) for g/e/f preparations")


class QutritPopulationCfg(ConfigBase):
    """Three calibrated pulses, raw-shot readout and timing in us.

    pi01 prepares e; pi03 followed by pi32 prepares f. readout collects one ADC.
    shots counts raw shots per preparation, not averages; >=6 permits splitting.
    relax_delay follows each repetition.
    """

    pi01: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="g↔e π pulse",
            description="Enter the calibrated g↔e π pulse for the e preparation.",
        ),
    ]
    pi03: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Pi 03",
            description="Calibrated g to level 3 pulse, applied first for f.",
        ),
    ]
    pi32: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Pi 32",
            description="Calibrated level 3 to f pulse after Pi 03, with explicit generator.",
        ),
    ]
    readout: Annotated[PulseReadout.Cfg, FieldMeta(label="Readout")]
    shots: Annotated[
        int,
        FieldMeta(
            label="Shots per preparation",
            unit="count",
            description="Enter the number of single-shot IQ readouts per preparation.",
        ),
    ] = Field(default=4096, ge=6)
    relax_delay: Annotated[float, FieldMeta(label="Relax delay", unit="µs")] = Field(
        ge=0
    )


_NATIVE_V3 = AxesSpec(
    axes=(
        AxesSpec.Axis("shot_indices", label="Shot Index", unit="None", dtype=np.int64),
        AxesSpec.Axis(
            values=_PREPARED_STATES, label="Prepared State", unit="None", dtype=np.int64
        ),
    ),
    z=AxesSpec.Z("signals", label="Signal", unit="a.u.", dtype=np.complex128),
    result_type=QutritPopulationResult,
    cfg_type=QutritPopulationCfg,
    cfg_schema_version="4.0",
    tag="singleshot/qutrit_population",
)


class QutritPopulationExp(Experiment[QutritPopulationResult, QutritPopulationCfg]):
    """Acquire reference IQ and report preparation-coordinate readout diagnostics."""

    RUN_SPEC: ClassVar[RunSpec[QutritPopulationResult, QutritPopulationCfg]] = RunSpec(
        tag=_NATIVE_V3.tag,
        result_type=QutritPopulationResult,
        cfg_type=QutritPopulationCfg,
        cfg_schema_version=_NATIVE_V3.cfg_schema_version,
        native_v3=_NATIVE_V3,
        labber_builder=raw_iq_labber_variables,
    )

    def run(
        self, cfg: QutritPopulationCfg, *, context: RunContext
    ) -> QutritPopulationResult:
        """Acquire g/no pulse, e/pi01, f/pi03 then pi32, followed by readout.

        Use one acquire round with shots repetitions per row.
        Return complex ADC IQ (3,shots) with explicit preparation/shot axes.
        Cancellation leaves unfinished rows NaN; analysis rejects partial data.
        No reset or preparation pulse is emitted for g. The operator must supply
        measured pulse calibrations and a relaxation interval suitable for g.
        """
        # 1. Reserve separate raw IQ clouds for the three reference preparations.
        figure, ax = context.plots.subplots(num="measurement", layout="constrained")

        @context.plots.on_plot_thread
        def update(signals: NDArray[np.complex128]):
            """Display each preparation's IQ cloud."""
            ax.clear()
            _plot_reference_clouds(ax, signals)
            ax.set_title("Qutrit population")
            return (figure,)

        figure.show()
        buffer = SignalBuffer((3, cfg.shots), on_update=update)
        # 2. Compare no pulse, pi01, and pi03-then-pi32 preparations with raw readout.
        with Schedule(buffer, scope=context.scope) as sched:
            for label, step in sched.scan("preparation", [0, 1, 2]):
                builder = TimelineBuilder(
                    context.soccfg,
                    reps=cfg.shots,
                    relax_delay=cfg.relax_delay,
                )
                if label == 1:
                    builder.emit(Pulse("pi01", cfg.pi01))
                elif label == 2:
                    builder.emit(Pulse("pi03", cfg.pi03))
                    builder.emit(Pulse("pi32", cfg.pi32))
                builder.emit(PulseReadout("readout", cfg.readout))
                program = builder.build()
                shots = run_acquire_shots(
                    step, program, context.soc, options=RunOptions(progress=True)
                )
                if shots is None:
                    break
                buffer[step].set(raw_shots_to_signal(shots, program)[0])
        return QutritPopulationResult(
            signals=buffer.array,
            shot_indices=np.arange(cfg.shots, dtype=np.int64),
        )

    def analyze(
        self,
        source: RunRecord[QutritPopulationCfg, QutritPopulationResult],
        options: None,
        *,
        plots: Plots,
    ) -> ReferenceIQAnalysis:
        """Split acquired IQ into training/evaluation halves and publish diagnostics.

        Only result.signals and prepared_states enter numerical analysis. cfg may
        be None. Output includes raw/corrected evaluation fractions, training
        confusion, label errors, separation and matrix quality. Correction keeps
        negative/above-one estimates and refers to preparation coordinates, not
        pure-state readout fidelity. Invalid/partial reference IQ fails explicitly.
        """
        # 1. Split reference IQ for training and evaluation without clipping correction.
        del options
        result = analyze_reference_iq(
            source.result.signals,
            np.asarray(source.result.prepared_states, dtype=np.int64),
        )
        # 2. Compare the acquisition IQ with trained reference centers.
        _, cloud_ax = plots.subplots(num="references", layout="constrained")
        _plot_reference_clouds(cloud_ax, source.result.signals)
        cloud_ax.scatter(
            result.centroids.real,
            result.centroids.imag,
            color="black",
            marker="x",
            label="Training centroids",
        )
        cloud_ax.legend(loc="upper right")
        cloud_ax.set_title("Qutrit population · Trained IQ references")
        # 3. Compare raw and corrected evaluation with training confusion.
        figure, _ = plots.subplots(
            nrows=2, ncols=2, num="fit", figsize=(10, 7), layout="constrained"
        )

        figure.suptitle("Qutrit population · Held-out classification")
        for ax, matrix, title in zip(
            figure.axes[:3],
            (
                result.raw_populations,
                result.corrected_populations,
                result.confusion_matrix,
            ),
            (
                "Raw evaluation fractions",
                "Corrected (unclipped)",
                "Training confusion",
            ),
            strict=True,
        ):
            ax.grid(False)
            corrected = title == "Corrected (unclipped)"
            image = ax.imshow(matrix, cmap="Blues")
            shades = np.asarray(image.norm(matrix), dtype=np.float64)
            figure.colorbar(
                image,
                ax=ax,
                shrink=0.8,
                label="Estimate" if corrected else "Probability",
            )
            ax.set(
                xticks=range(3),
                yticks=range(3),
                xticklabels=("g", "e", "f"),
                yticklabels=("g", "e", "f"),
                xlabel="Classified label"
                if title != "Corrected (unclipped)"
                else "Preparation coordinate",
                ylabel="Requested preparation",
                title=title,
            )
            for (i, j), value in np.ndenumerate(matrix):
                ax.text(
                    j,
                    i,
                    f"{value:.5f}",
                    ha="center",
                    va="center",
                    color="white" if shades[i, j] > 0.5 else "black",
                )
        ax = figure.axes[3]
        ax.axis("off")
        ax.text(
            0,
            0.95,
            f"Training / evaluation shots per label: {result.training_shots} / {result.evaluation_shots}\n\nMinimum centroid separation (shared σ): {result.minimum_separation:.5f}\nConfusion condition (2-norm): {result.condition_number:.5f}\nMinimum singular value: {result.minimum_singular_value:.5f}\n\nMacro preparation-label error: {result.macro_error:.3%}\nPer-label errors (g, e, f):\n"
            + ", ".join(f"{error:.3%}" for error in result.label_errors)
            + "\n\nIncludes preparation contamination.\nNot pure-state readout fidelity.\nCorrection retains negative and >1 values.",
            va="top",
            fontsize=10,
        )
        return result


def _plot_reference_clouds(ax: Axes, signals: NDArray[np.complex128]) -> None:
    """Draw I and Q in ADC units for the g/e/f preparation rows."""
    for label, row, color in zip(
        ("g: no pulse", "e: g↔e π", "f: g↔3 π then 3↔f π"),
        signals,
        ("tab:blue", "tab:red", "tab:purple"),
        strict=True,
    ):
        ax.scatter(row.real, row.imag, s=4, alpha=0.3, label=label, color=color)
    ax.set(xlabel="IQ in-phase I (a.u.)", ylabel="IQ quadrature Q (a.u.)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="upper right")
