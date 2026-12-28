from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, ClassVar, Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Patch
from numpy.typing import NDArray
from pydantic import Field
from pydantic.dataclasses import dataclass as pydantic_dataclass
from zcu_tools.analysis.fitting import FitQuality
from zcu_tools.analysis.singleshot import (
    GECalibration,
    calibrate_circle,
    calibrate_linear,
    make_init_matrix,
)
from zcu_tools.cfg_model import (
    CircleClassifier,
    ConfigBase,
    FieldMeta,
    LinearClassifier,
)
from zcu_tools.experiment import BaseResult, DataMeta, Experiment, RunRecord, RunSpec
from zcu_tools.experiment.axes_spec import AxesSpec
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.utils.single_shot.ge import (
    GEFit,
    GEFitOptions,
    GENumericalError,
    PreparedIQ,
    plot_ge_iq_density,
    singleshot_ge_analysis,
)
from zcu_tools.experiment.v2.runtime import RunOptions, run_acquire_shots
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import Pulse, PulseReadout, Reset, TimelineBuilder

from zcu_lab.v2.singleshot._calibration_labber import raw_iq_labber_variables
from zcu_lab.v2.support.singleshot.classification_plot import (
    plot_ge_classified_iq,
    plot_linear_classified_iq,
    share_ge_preparation_limits,
)
from zcu_lab.v2.support.singleshot.ge_diagnostic import (
    ge_fit_summary,
    plot_ge_fit_centers,
    plot_ge_fit_histograms,
)
from zcu_lab.v2.support.singleshot.util import ge_signals_by_state, raw_shots_to_signal

_PREPARED_STATES = (0, 1)


@dataclass(frozen=True)
class GE_Result(BaseResult):
    """Raw IQ rows in fixed probe-off/on acquisition order, including missing shots."""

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
            raise ValueError("Prepared State must be (0, 1) for probe off/on")


@pydantic_dataclass(frozen=True, config={"arbitrary_types_allowed": True})
class GEAnalyzeOptions:
    initial_state: Literal["ground", "excited"] = "ground"
    backend: Literal["pca", "center"] = "pca"
    logscale: bool = False
    align_t1: bool = True
    length_ratio: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    angle: float | None = Field(default=None, allow_inf_nan=False)


@pydantic_dataclass(frozen=True, config={"arbitrary_types_allowed": True})
class GEPostAnalyzeOptions:
    """Choose circle (default) or linear calibration without repeating Primary.

    Circle accepts radius in normalized ADC units (None optimizes it) and
    consider_other to enable the midpoint leakage penalty (None disables it).
    Linear rejects either non-None circle-only setting with ValueError.
    """

    radius: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    consider_other: bool | None = None
    classifier: Literal["circle", "linear"] = "circle"

    def __post_init__(self) -> None:
        if self.classifier == "linear" and (
            self.radius is not None or self.consider_other is not None
        ):
            raise ValueError(
                "radius and consider_other apply only to circle calibration"
            )


@dataclass(frozen=True)
class GEAnalysis:
    """Prepared-label assignment and model-based GE calibration estimates.

    initial_state maps probe off/on to predominantly g/e preparation rows, not
    pure states. fidelity is the empirical equal-weight prepared-label assignment
    score at the contrast-maximizing histogram edge, not latent pure-state readout
    fidelity. theta rotates IQ by exp(1j*theta), in radians; threshold is the
    selected edge in rotated ADC units. ge_s and g_center/e_center are fitted
    width and original-frame complex centers in normalized ADC units.
    init_pops is the fitted (2,2) g/e population matrix for the preparation rows.
    length_ratio is readout length / T1 (dimensionless), or None when the data
    cannot identify it.
    fit_quality describes those histogram fits, or None when unavailable.
    Poor histogram residuals make populations and the population-corrected post
    confusion matrix unreliable even when empirical assignment is high.
    """

    initial_state: Literal["ground", "excited"]
    fidelity: float
    theta: float
    threshold: float
    ge_s: float
    g_center: complex
    e_center: complex
    init_pops: NDArray[np.float64]
    length_ratio: float | None
    fit_quality: Mapping[str, FitQuality] | None = None

    def validate_calibration(self) -> None:
        """Reject invalid physical GE calibration geometry or preparation populations."""
        populations = np.asarray(self.init_pops, dtype=np.float64)
        scalars = [
            self.fidelity,
            self.theta,
            self.threshold,
            self.ge_s,
            self.g_center,
            self.e_center,
        ]
        if (
            not np.isfinite(scalars).all()
            or not 0.0 <= self.fidelity <= 1.0
            or self.ge_s <= 0
            or np.isclose(self.g_center, self.e_center)
            or populations.shape != (2, 2)
            or not np.isfinite(populations).all()
            or np.any(populations < 0)
            or np.any(populations.sum(axis=1) > 1 + 1e-12)
        ):
            raise ValueError(
                "Invalid GE calibration: check centers, width and populations"
            )


@dataclass(frozen=True)
class GEPostAnalysis:
    """Complete readout calibration and its confusion matrix condition number.

    classifier holds the circle or linear writeback value. condition_number is
    dimensionless and may be infinite for a singular confusion matrix.
    """

    classifier: CircleClassifier | LinearClassifier
    condition_number: float


def _plot_diagnostic(
    signals: PreparedIQ, fit: GEFit, plots: Plots, *, logscale: bool
) -> None:
    """Draw the raw IQ with fitted centers and the projected histograms."""
    fig, _ = plots.subplots(num="diagnostic", nrows=2, ncols=2, figsize=(8, 8))
    fig.set_layout_engine("constrained", hspace=0.08)
    iq, ground, combined, excited = fig.axes
    plot_ge_fit_centers(iq, signals, fit)
    plot_ge_fit_histograms(combined, ground, excited, fit, logscale=logscale)
    fig.suptitle(f"Single-shot GE\n{ge_fit_summary(fit)}", fontsize=10)


def _plot_post(
    post: GEPostAnalysis,
    init_matrix: NDArray[np.float64],
    matrix: NDArray[np.float64],
    signals: tuple[NDArray[np.complex128], NDArray[np.complex128]],
    plots: Plots,
) -> None:
    """Draw ordered g/e IQ, the fitted classifier and both Post matrices."""
    fig, _ = plots.subplots(
        num="post",
        nrows=2,
        ncols=2,
        figsize=(8, 8),
        gridspec_kw={"width_ratios": (1, 1.32)},
        layout="constrained",
    )
    fig.suptitle("Single-shot GE")
    g_iq, populations, e_iq, confusion_ax = fig.axes
    classifier = post.classifier
    states = tuple(
        "Other" if label == "other" else label for label in classifier.labels
    )
    for ax, shots, preparation in zip((g_iq, e_iq), signals, ("g", "e"), strict=True):
        if isinstance(classifier, CircleClassifier):
            # Circle Post has already supplied a radius, unlike Primary.
            assert classifier.radius is not None
            fractions = plot_ge_classified_iq(
                ax, shots, classifier.g_center, classifier.e_center, classifier.radius
            )
        else:
            fractions = plot_linear_classified_iq(ax, shots, classifier)
        observed = ", ".join(
            f"{label} {fraction:.1%}"
            for label, fraction in zip(states, fractions, strict=True)
        )
        ax.set_title(f"{preparation} preparation\nObserved: {observed}", fontsize=10)
        ax.set_xlabel("I (a.u.)", fontsize=10)
        ax.set_ylabel("Q (a.u.)", fontsize=10)
        ax.tick_params(labelsize=10)
        ax.grid(False)
        ax.legend(
            handles=[
                Patch(color=color, label=label)
                for color, label in zip(("blue", "red", "0.5"), states, strict=False)
            ],
            title="Classified as",
            title_fontsize=10,
            loc="lower left",
            bbox_to_anchor=(1, 0),
            frameon=False,
            fontsize=10,
        )

    share_ge_preparation_limits(g_iq, e_iq)
    _plot_post_matrix(populations, init_matrix, states)
    populations.set_title("Initial Populations\nPrepared → actual", fontsize=10)
    _plot_post_matrix(confusion_ax, matrix, states)
    confusion_ax.set_title(
        f"Classifier confusion\nActual → measured\n"
        f"Cond. number\n{post.condition_number:.3g}",
        fontsize=10,
    )


def _plot_post_matrix(
    ax: Axes, matrix: NDArray[np.float64], states: tuple[str, ...]
) -> None:
    """Draw a fraction matrix as percentages in the supplied state order."""
    ax.imshow(matrix, cmap="Blues", aspect="auto")
    ax.grid(False)
    ticks = range(len(states))
    ax.set_xticks(ticks, labels=states, fontsize=10)
    ax.set_yticks(ticks, labels=states, fontsize=10)
    # Leave the cell width for percentages rather than a colorbar.
    for (i, j), value in np.ndenumerate(matrix):
        percent = f"{100 * value:.1f}".removesuffix(".0")
        ax.text(
            j,
            i,
            f"{percent}%",
            fontsize=10,
            ha="center",
            va="center",
            color="white" if value > 0.5 else "black",
        )


class GE_Cfg(ConfigBase):
    reset: Annotated[Reset.Cfg | None, FieldMeta(label="Reset")] = None
    init_pulse: Annotated[Pulse.Cfg | None, FieldMeta(label="Init Pulse")] = None
    probe_pulse: Annotated[Pulse.Cfg, FieldMeta(label="Probe Pulse")]
    readout: Annotated[PulseReadout.Cfg, FieldMeta(label="Readout")]
    shots: Annotated[int, FieldMeta(label="Shots", unit="count")]
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Relax delay",
            unit="µs",
            decimals=3,
            description="Delay after each shot.",
        ),
    ]


_NATIVE_V3 = AxesSpec(
    axes=(
        AxesSpec.Axis("shot_indices", label="Shot Index", unit="None", dtype=np.int64),
        AxesSpec.Axis(
            values=_PREPARED_STATES, label="Prepared State", unit="None", dtype=np.int64
        ),
    ),
    z=AxesSpec.Z("signals", label="Signal", unit="a.u.", dtype=np.complex128),
    result_type=GE_Result,
    cfg_type=GE_Cfg,
    cfg_schema_version="4.0",
    tag="singleshot/ge",
)


class GE_Exp(Experiment[GE_Result, GE_Cfg]):
    Options: ClassVar[type[GEAnalyzeOptions]] = GEAnalyzeOptions
    PostOptions: ClassVar[type[GEPostAnalyzeOptions]] = GEPostAnalyzeOptions

    RUN_SPEC: ClassVar[RunSpec[GE_Result, GE_Cfg]] = RunSpec(
        tag=_NATIVE_V3.tag,
        result_type=GE_Result,
        cfg_type=GE_Cfg,
        cfg_schema_version=_NATIVE_V3.cfg_schema_version,
        native_v3=_NATIVE_V3,
        labber_builder=raw_iq_labber_variables,
    )

    def run(self, config: GE_Cfg, *, context: RunContext) -> GE_Result:
        """Collect probe-off/on IQ clouds for ground/excited readout calibration.

        Each shot applies optional reset and init, omits or applies the probe
        pulse, then reads out. Return complex IQ shaped (2, cfg.shots), shot
        indices, and prepared_states=[0, 1] denoting probe off/on, not guaranteed
        pure ground/excited states. Primary analysis maps these rows to physical
        G/E using its initial_state option; post-analysis derives the readout
        classifier and confusion matrix from that fit.

        Use one round and cfg.shots reps on a copied cfg. Raw-shot conversion
        requires exactly one readout channel.
        """

        # 1. Configure raw-shot acquisition rather than averaging the IQ clouds.
        soc, soccfg = context.soc, context.soccfg
        cfg = deepcopy(config)

        figure, axes = context.plots.subplots(num="measurement")
        probe_labels = ("Probe off", "Probe on")
        axes.set(xlabel="I (a.u.)", ylabel="Q (a.u.)", title="Single-shot GE")
        axes.grid(False)
        axes.legend(
            handles=[
                Patch(color=color, label=label)
                for color, label in zip(("blue", "red"), probe_labels, strict=True)
            ],
            loc="upper right",
        )
        empty = np.empty(0, dtype=np.complex128)
        image = plot_ge_iq_density(axes, empty, empty)

        @context.plots.on_plot_thread
        def update(clouds: NDArray[np.complex128]):
            density = plot_ge_iq_density(axes, clouds[0], clouds[1], image=image)
            return (density,)

        figure.show()

        signals_buffer = SignalBuffer((2, cfg.shots), on_update=update)
        with Schedule(signals_buffer, scope=context.scope) as sched:
            for with_probe, step in sched.scan("w/o probe pulse", [False, True]):
                probe_cfg = cfg.probe_pulse if with_probe else None

                # Compare identical preparations with the probe omitted/applied.
                builder = TimelineBuilder(
                    soccfg,
                    reps=cfg.shots,
                    relax_delay=cfg.relax_delay,
                )
                if cfg.reset is not None:
                    builder.emit(Reset("reset", cfg.reset))
                builder.emit(Pulse("init_pulse", cfg.init_pulse))
                builder.emit(Pulse("probe_pulse", probe_cfg))
                builder.emit(PulseReadout("readout", cfg.readout))
                program = builder.build()

                # Store each cloud independently, preserving every complex shot.
                shots = run_acquire_shots(
                    step, program, soc, options=RunOptions(progress=True)
                )
                if shots is None:
                    break
                signals_buffer[step].set(raw_shots_to_signal(shots, program)[0])
        signals = signals_buffer.array

        # 2. Keep acquisition order; physical G/E mapping belongs to analysis.
        return GE_Result(
            signals=signals,
            shot_indices=np.arange(signals.shape[1], dtype=np.int64),
        )

    def analyze(
        self,
        source: RunRecord[GE_Cfg, GE_Result],
        options: GEAnalyzeOptions,
        *,
        plots: Plots,
    ) -> GEAnalysis:
        """Fit readout separation and preparation populations from raw IQ clouds.

        source contains probe-off/on IQ shaped (2, N), in normalized ADC units.
        options.initial_state maps the rows to physical G/E. Return fitted
        centers, width, model populations and empirical prepared-label assignment
        fidelity, which includes preparation mixing and is not pure-state readout
        fidelity. Poor histogram fit quality makes model populations and post
        population correction unreliable. Publish raw g/e IQ scatter to plots
        as "fit", including on numerical failure, and the fitted histogram
        diagnostic as "diagnostic" on success. If either name already exists,
        raise ValueError without fitting or drawing. cfg=None is supported.

        Rotation/classification, histogram fitting, fitted population/center
        validation and fidelity calculations wrap ValueError, RuntimeError,
        ArithmeticError and numpy.linalg.LinAlgError in GENumericalError with
        the original cause. Plotting, invalid backend/initial_state and final
        calibration validation errors propagate unchanged.
        """
        if collisions := plots.keys() & {"fit", "diagnostic"}:
            raise ValueError(
                f"GE figure names already exist: {', '.join(sorted(collisions))}"
            )

        # 1. Acquisition order is always probe off/on; fit in physical g/e order.
        signals = ge_signals_by_state(source.result.signals, options.initial_state)
        _, axes = plots.subplots(num="fit", layout="constrained")
        plot_ge_iq_density(axes, signals[0], signals[1])
        axes.set(xlabel="I (a.u.)", ylabel="Q (a.u.)")
        axes.set_title("Single-shot GE")
        axes.grid(False)
        axes.legend(
            handles=[
                Patch(color="blue", label="g preparation"),
                Patch(color="red", label="e preparation"),
            ],
            loc="upper right",
            ncols=2,
            fontsize=10,
        )
        # 2. Fit readout separation and preparation mixing in physical g/e order.
        fit = singleshot_ge_analysis(
            signals,
            angle=options.angle,
            backend=options.backend,
            options=GEFitOptions(
                align_t1=options.align_t1, length_ratio=options.length_ratio
            ),
        )
        _plot_diagnostic(signals, fit, plots, logscale=options.logscale)
        # 3. Validate the calibration; label the fit independently of the reporting limit.
        analysis = GEAnalysis(
            initial_state=options.initial_state,
            fidelity=fit.fidelity,
            theta=fit.theta,
            threshold=fit.threshold,
            ge_s=fit.width,
            g_center=fit.g_center,
            e_center=fit.e_center,
            init_pops=fit.populations,
            length_ratio=fit.length_ratio,
            fit_quality=fit.fit_quality,
        )
        analysis.validate_calibration()
        ratio = fit.joint_length_ratio
        if ratio.fixed:
            label = f"length ratio = {ratio.value:.3g}"
        elif ratio.standard_error is not None:
            label = f"length ratio = {ratio.value:.3g} ± {ratio.standard_error:.3g}"
        else:
            label = "length ratio: unavailable"
        axes.title.set_text(f"Single-shot GE ({label})")
        return analysis

    def post_analyze(
        self,
        source: RunRecord[GE_Cfg, GE_Result],
        primary: GEAnalysis,
        options: GEPostAnalyzeOptions,
        *,
        plots: Plots,
    ) -> GEPostAnalysis:
        """Calibrate a readout classifier without refitting the Primary IQ clouds.

        source holds probe-off/on IQ shaped (2, N) in normalized ADC units;
        cfg may be None. primary supplies the g/e mapping and fit. options
        selects nearest-center circle regions or the Primary linear boundary.
        Both remove inferred preparation mixing from the confusion matrix.
        Return the complete classifier and publish its diagnostic as "post".

        Calibration wraps ValueError, RuntimeError, ArithmeticError and
        LinAlgError in GENumericalError. Primary validation, row mapping, and
        plot errors propagate unchanged.
        """
        primary.validate_calibration()
        ground, excited = ge_signals_by_state(
            source.result.signals, primary.initial_state
        )
        signals = (ground, excited)
        calibration = GECalibration(
            g_center=primary.g_center,
            e_center=primary.e_center,
            init_pops=primary.init_pops,
            sigma=primary.ge_s,
            theta=primary.theta,
            threshold=primary.threshold,
        )
        classifier: CircleClassifier | LinearClassifier
        try:
            if options.classifier == "circle":
                classifier = calibrate_circle(
                    signals,
                    calibration,
                    radius=options.radius,
                    consider_other=bool(options.consider_other),
                )
                init_matrix = make_init_matrix(calibration.init_pops)
            else:
                classifier = calibrate_linear(signals, calibration)
                init_matrix = calibration.init_pops
            matrix = np.asarray(classifier.confusion_matrix, dtype=np.float64)
            post = GEPostAnalysis(classifier, float(np.linalg.cond(matrix)))
        except (
            ValueError,
            RuntimeError,
            ArithmeticError,
            np.linalg.LinAlgError,
        ) as exc:
            raise GENumericalError(str(exc)) from exc
        _plot_post(post, init_matrix, matrix, signals, plots)
        return post
