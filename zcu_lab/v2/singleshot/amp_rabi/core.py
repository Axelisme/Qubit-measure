from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from numbers import Real
from typing import Annotated, ClassVar, Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray
from pydantic.dataclasses import dataclass as pydantic_dataclass
from zcu_tools.analysis.fitting.singleshot import transition_state_bin_probabilities
from zcu_tools.analysis.fitting.singleshot_rabi import (
    RabiJointFitResult,
    RabiJointFitSummary,
    RabiPhysicalParams,
    fit_rabi_joint,
    rabi_excited_population,
    summarize_rabi_joint_fit,
)
from zcu_tools.analysis.shot_uncertainty import class_probability_covariance
from zcu_tools.analysis.singleshot import classify_rabi_iq, classify_result
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.experiment import AxesSpec, BaseResult, DataMeta, Experiment, RunSpec
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime import RunOptions, run_acquire_shots
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import Pulse, Readout, Reset, SweepCfg, TimelineBuilder
from zcu_tools.program.v2.modules.readout import classification_processor

from zcu_lab.v2.singleshot._calibration_labber import raw_iq_labber_variables
from zcu_lab.v2.support import live_errorbar
from zcu_lab.v2.support.singleshot.util import (
    rabi_preview_classifier,
    raw_shots_to_signal,
)


@dataclass(frozen=True)
class AmpRabiResult(BaseResult):
    gains: Annotated[NDArray[np.float64], DataMeta("Gain", unit="a.u.")]
    shot_indices: Annotated[NDArray[np.int64], DataMeta("Shot Index")]
    signals: Annotated[
        NDArray[np.complex128],
        DataMeta("Signal", dims=("Gain", "Shot Index"), unit="a.u."),
    ]


@pydantic_dataclass(frozen=True, config={"arbitrary_types_allowed": True})
class AmpRabiAnalyzeOptions:
    initial_state: Literal["ground", "excited"] = "ground"
    max_calls: int | None = None


@dataclass(frozen=True)
class AmpRabiFit:
    pi_gain: float
    pi_gain_error: float
    pi2_gain: float
    pi2_gain_error: float
    frequency: float
    amplitude: float
    joint_fit: RabiJointFitSummary


def _flatten_round_shots(raw: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """(round, gain, shot) -> (gain, round * shot), preserving every IQ sample."""
    return raw.transpose(1, 0, 2).reshape(raw.shape[1], -1)


def _plot_initial_histogram(
    ax: Axes,
    fit: RabiJointFitResult,
    effective_t1_us: float | None,
    classified_distribution: NDArray[np.float64] | None,
) -> None:
    """Draw the initial-point IQ histogram and fitted state contributions on ax.

    Read the joint fit without changing it. Annotate effective T1 in us and
    the optional G/E/Other classified fractions when available. Return None;
    only the caller-owned axes change, and plotting errors propagate.
    """
    counts = fit.projection.counts[0]
    edges = fit.projection.bin_edges
    ax.stairs(counts, edges, label="Observed counts", color="black")

    fitted_values = np.array(
        [
            fit.projected_g_center,
            fit.projected_e_center,
            fit.sigma,
            fit.p_avg,
            fit.length_ratio,
            fit.fitted_populations[0, 0],
            fit.fitted_populations[0, 1],
        ]
    )
    if fit.backend.valid and np.isfinite(fitted_values).all():
        qg, qe = transition_state_bin_probabilities(
            edges,
            fit.projected_g_center,
            fit.projected_e_center,
            fit.sigma,
            fit.p_avg,
            fit.length_ratio,
        )
        p_g, p_e = fit.fitted_populations[0, :2]
        shots = float(counts.sum())
        g_counts = shots * p_g * qg
        e_counts = shots * p_e * qe
        ax.stairs(g_counts + e_counts, edges, label="Fitted total", color="purple")
        ax.stairs(
            g_counts,
            edges,
            label="Ground contribution",
            color="blue",
            fill=True,
            alpha=0.5,
            linewidth=0,
            zorder=0,
        )
        ax.stairs(
            e_counts,
            edges,
            label="Excited contribution",
            color="red",
            fill=True,
            alpha=0.5,
            linewidth=0,
            zorder=0,
        )
        title = "Initial-point projected IQ histogram"
        if effective_t1_us is not None:
            title += f"\nEffective $T_1$ = {effective_t1_us:.3g} µs"
        if (
            classified_distribution is not None
            and classified_distribution.shape == (3,)
            and np.isfinite(classified_distribution).all()
        ):
            g_population, e_population, other_population = classified_distribution
            title += (
                f"\nClassified: G {g_population:.1%} · E {e_population:.1%}"
                f" · Other {other_population:.1%}"
            )
        ax.set_title(title, fontsize=10)
    else:
        ax.set_title(
            "Initial-point projected IQ histogram\nJoint fit invalid",
            fontsize=10,
        )
    ax.set_xlabel("Pooled PCA projection (a.u.)")
    ax.set_ylabel("Shots (count)")
    ax.legend(fontsize=10, loc="upper center")


def _plot_confusion_matrix(ax: Axes, fit: RabiJointFitResult) -> None:
    """Draw the fitted three-state confusion matrix on the caller-owned ax.

    Read the joint fit without changing it; show an unavailable label for an
    invalid fit. Return None after updating the image, labels and ticks.
    Plotting errors propagate.
    """
    labels = ("g", "e", "other")
    matrix = fit.confusion_matrix
    if fit.backend.valid and np.isfinite(matrix).all():
        image = ax.imshow(matrix, cmap="Blues")
        shades = np.asarray(image.norm(matrix), dtype=np.float64)
        for row in range(3):
            for column in range(3):
                value = matrix[row, column]
                ax.text(
                    column,
                    row,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    color="white" if shades[row, column] > 0.5 else "black",
                )
        ax.set_title("Fitted confusion matrix\nOther row fixed by model", fontsize=10)
    else:
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(2.5, -0.5)
        ax.text(1.0, 1.0, "Joint fit invalid", ha="center", va="center")
        ax.set_title("Confusion matrix unavailable", fontsize=10)
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.grid(False)
    ax.set_xlabel("Assigned outcome")
    ax.set_ylabel("Model state")


def _plot_rabi_populations(
    axes: NDArray[np.object_],
    coordinates: NDArray[np.float64],
    signals: NDArray[np.complex128],
    fit: RabiJointFitResult,
    initial_state: str,
) -> None:
    """Display retained-shot fractions and the corresponding model predictions."""
    panels: list[Axes] = list(axes)
    fig = panels[0].get_figure()
    if fig is not None:
        title = f"Single-shot amplitude Rabi · {initial_state} start"
        if fit.backend.valid:
            pi = np.pi / fit.omega
            index = fit.backend.parameter_names.index("log_omega")
            pi_error = pi * np.sqrt(
                max(float(fit.backend.covariance[index, index]), 0.0)
            )
            title += (
                f"\nπ gain = {pi:.3g} ± {pi_error:.2g} a.u. · "
                f"Fit NLL = {fit.backend.nll:.3g} · Readout condition = {fit.condition_number:.3g}"
            )
        else:
            title += "\nJoint fit invalid; fitted classification unavailable"
        fig.suptitle(title, fontsize=10)
    for ax, state in zip(panels, ("g", "e", "other"), strict=True):
        ax.set(xlabel="Qubit drive gain (a.u.)", ylabel=f"P({state})")
    if not fit.backend.valid:
        return

    retained = np.isfinite(signals)
    masks = classify_result(signals, fit.g_center, fit.e_center, fit.radius)
    counts = np.stack([(mask & retained).sum(axis=1) for mask in masks], axis=1)
    with np.errstate(invalid="ignore"):
        fractions = counts / counts.sum(axis=-1, keepdims=True)
    covariance = class_probability_covariance(counts)
    errors = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1))
    grid = np.linspace(float(coordinates.min()), float(coordinates.max()), 250)
    excited = rabi_excited_population(
        grid,
        RabiPhysicalParams(
            p_e0=float(fit.initial_populations[1]),
            p_inf=fit.p_inf,
            center_g=fit.projected_g_center,
            center_e=fit.projected_e_center,
            sigma=fit.sigma,
            p_avg=fit.p_avg,
            length_ratio=fit.length_ratio,
            t_r=fit.t_r,
            omega=fit.omega,
            phase=fit.phase,
        ),
    )
    predicted = (
        np.column_stack((1.0 - excited, excited, np.zeros_like(excited)))
        @ fit.confusion_matrix
    )
    for i, (ax, color) in enumerate(
        zip(panels, ("tab:blue", "tab:red", "tab:green"), strict=True)
    ):
        ax.errorbar(
            coordinates,
            fractions[:, i],
            yerr=errors[:, i],
            fmt="o",
            markersize=3,
            capsize=2,
            color=color,
            label="Data ± shot SEM",
        )
        ax.plot(grid, predicted[:, i], color=color, label="Joint fit prediction")
    pi = np.pi / fit.omega
    if coordinates.min() <= pi <= coordinates.max():
        panels[1].axvline(pi, linestyle=":", color="0.35", label="π gain")
    panels[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), fontsize=10)


def _gain_calibration(fit: RabiJointFitResult) -> AmpRabiFit:
    """Return gain calibrations and errors from a joint Rabi fit without changing it."""
    if not fit.backend.valid:
        return AmpRabiFit(
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            summarize_rabi_joint_fit(fit),
        )
    pi_gain = np.pi / fit.omega
    omega_index = fit.backend.parameter_names.index("log_omega")
    # d(pi / omega) / d(log omega) = -pi / omega.
    variance = fit.backend.covariance[omega_index, omega_index]
    pi_error = pi_gain * np.sqrt(max(float(variance), 0.0))
    return AmpRabiFit(
        pi_gain,
        float(pi_error),
        pi_gain / 2,
        float(pi_error / 2),
        fit.omega / (2 * np.pi),
        abs(fit.initial_populations[1] - fit.p_inf),
        summarize_rabi_joint_fit(fit),
    )


class AmpRabiCfg(ConfigBase):
    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Select the reset module applied before preparation, or leave empty to skip reset.",
        ),
    ] = None
    qub_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit drive pulse",
            description="Enter the resonant qubit pulse whose gain is swept.",
        ),
    ]
    readout: Annotated[
        Readout.Cfg,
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
            description="Set the signed qubit drive gain sweep in a.u.",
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


class AmpRabiExp(Experiment[AmpRabiResult, AmpRabiCfg]):
    Options: ClassVar[type[AmpRabiAnalyzeOptions]] = AmpRabiAnalyzeOptions

    RUN_SPEC: ClassVar[RunSpec[AmpRabiResult, AmpRabiCfg]] = RunSpec(
        tag="singleshot/amp_rabi",
        result_type=AmpRabiResult,
        cfg_type=AmpRabiCfg,
        cfg_schema_version="3.0",
        native_v3=AxesSpec(
            axes=(
                AxesSpec.Axis(
                    "shot_indices", label="Shot Index", unit="None", dtype=np.int64
                ),
                AxesSpec.Axis("gains", label="Gain", unit="a.u.", dtype=np.float64),
            ),
            z=AxesSpec.Z("signals", label="Signal", unit="a.u.", dtype=np.complex128),
            result_type=AmpRabiResult,
            cfg_type=AmpRabiCfg,
            cfg_schema_version="3.0",
            tag="singleshot/amp_rabi",
        ),
        labber_builder=raw_iq_labber_variables,
    )

    def run(
        self,
        cfg: AmpRabiCfg,
        *,
        context: RunContext,
    ) -> AmpRabiResult:
        """Measure Rabi oscillations versus drive gain while retaining raw IQ.

        Apply optional reset, the gain-swept qubit pulse, then readout.
        Each host round acquires cfg.reps shots at every hardware-swept gain.
        Return gains (a.u.) and complex IQ shaped (Ngain, reps * rounds);
        rounds are concatenated, never averaged into one IQ point.

        The saved readout classifier supplies live g/e, g/e/other, or g/e/f
        fractions. Without calibration, skip preview but retain raw acquisition
        and fit. Circle calibration without radius needs GE Post before Run.
        These live fractions are not the saved data. The later raw-IQ joint fit estimates
        the oscillation period, pi/pi2 gains and readout calibration.
        Acquisition requires one readout channel and raises on an unexpected
        raw-shot buffer shape.
        """

        # 1. Validate live classification before acquiring any shots.
        soc, soccfg = context.soc, context.soccfg
        classifier = rabi_preview_classifier(cfg.readout)
        cfg = deepcopy(cfg)
        rounds, cfg.rounds = cfg.rounds, 1
        gains = sweep2array(
            cfg.gain,
            "gain",
            {"soccfg": soccfg, "gen_ch": cfg.qub_pulse.ch},
        )

        # 2. Preview populations from complete shot columns without losing raw IQ.

        viewer = None
        classify = None
        if classifier is not None:
            classify = classification_processor(classifier)
            figure, ax = context.plots.subplots(num="measurement")
            ax.set(xlabel="Qubit drive gain (a.u.)", ylabel="Outcome probability")
            figure.suptitle("Single-shot amplitude Rabi")
            colors = ("blue", "red", "green")[: len(classifier.labels)]
            viewer = live_errorbar(ax, num_lines=len(classifier.labels))
            for label, line, bars, color in zip(
                classifier.labels, ax.lines, ax.collections, colors, strict=True
            ):
                line.set(label=f"P({label})", color=color)
                bars.set_color(color)
            ax.legend(loc="upper right")
            figure.show()

        @context.plots.on_plot_thread
        def update_view(raw: NDArray[np.complex128]):
            """Draw acquired raw complex IQ on the measurement axes; return changed artists.

            Read scan-shaped samples without changing them. Update the live
            artists over the prepared coordinates; plot errors propagate.
            """
            if viewer is None or classify is None or classifier is None:
                return ()
            shots = _flatten_round_shots(raw)
            complete = np.all(np.isfinite(shots), axis=0)
            acquired = shots[:, complete]
            n_shots = acquired.shape[1]
            counts = np.full((gains.size, len(classifier.labels)), np.nan)
            populations = counts.copy()
            if n_shots:
                counts = classify(
                    np.stack((acquired.real, acquired.imag), axis=-1)
                ).sum(axis=1)
                populations = counts / n_shots
            covariance = class_probability_covariance(counts)
            sem = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1))
            return viewer.set(gains, populations.T, sem.T)

        buffer = SignalBuffer(
            (rounds, gains.size, cfg.reps),
            dtype=np.complex128,
            on_update=update_view,
        )
        with Schedule(buffer, scope=context.scope) as sched:
            # The board sweeps gain within each reset/drive/readout acquisition.
            builder = TimelineBuilder(
                soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay
            )
            gain = builder.add_sweep("gain", cfg.gain)
            if cfg.reset is not None:
                builder.emit(Reset("reset", cfg.reset))
            builder.emit(Pulse("qub_pulse", cfg.qub_pulse, gain=gain))
            builder.emit(Readout("readout", cfg.readout))
            program = builder.build()

            # Store each completed round separately so every shot survives.
            for _, step in sched.repeat("round", rounds):
                shots = run_acquire_shots(
                    step, program, soc, options=RunOptions(progress=False)
                )
                if shots is None:
                    break
                raw = raw_shots_to_signal(shots, program)
                if raw.shape != (gains.size, cfg.reps):
                    raise ValueError(
                        f"Amp Rabi raw IQ shape mismatch: expected {(gains.size, cfg.reps)}, got {raw.shape}"
                    )
                buffer[step].set(raw)

        # 3. Join round/shot axes only; unacquired rounds remain NaN.
        return AmpRabiResult(
            gains,
            np.arange(rounds * cfg.reps, dtype=np.int64),
            _flatten_round_shots(buffer.array),
        )

    def analyze(
        self,
        source: RunRecord[AmpRabiCfg, AmpRabiResult],
        options: AmpRabiAnalyzeOptions,
        *,
        plots: Plots,
    ) -> AmpRabiFit:
        # 1. Fit the raw IQ and interpret the readout calibration.
        """Fit raw IQ jointly, return gain calibrations, and draw populations and readout diagnostics."""
        result = source.result
        if result.signals.shape != (
            result.gains.size,
            result.shot_indices.size,
        ) or not np.iscomplexobj(result.signals):
            raise ValueError("Amp Rabi requires raw IQ with shape (gain, shot)")
        # Cancelled rounds occupy entirely missing shot columns. Do not turn
        # partially missing sweeps into unequal per-gain sample counts.
        acquired = ~np.all(np.isnan(result.signals), axis=0)
        order = np.argsort(result.gains)
        gains, signals = result.gains[order], result.signals[order][:, acquired]
        joint = fit_rabi_joint(
            gains,
            signals,
            decay=False,
            fit_phase=False,
            initial_state=options.initial_state,
            max_calls=options.max_calls,
        )
        # 2. Compare fitted populations and readout diagnostics.
        readout = source.cfg.readout if source.cfg is not None else None
        ro_length = readout.ro_length if readout is not None else None
        ro_length_us = float(ro_length) if isinstance(ro_length, Real) else None
        fig = Figure(figsize=(9, 4), layout="constrained")
        plots.adopt("fit", fig)
        axes = fig.subplots(ncols=3)
        _plot_rabi_populations(axes, gains, signals, joint, options.initial_state)
        diagnostics = Figure(figsize=(9, 4.5), layout="constrained")
        plots.adopt("readout", diagnostics)
        histogram_ax, confusion_ax = diagnostics.subplots(ncols=2)
        diagnostics.suptitle("Single-shot amplitude Rabi · Readout diagnostics")
        # 3. Show readout diagnostics, deriving T1 and initial fractions only if valid.
        effective_t1_us = None
        if (
            joint.backend.valid
            and ro_length_us is not None
            and np.isfinite(joint.length_ratio)
            and joint.length_ratio > 0.0
        ):
            value = ro_length_us / joint.length_ratio
            if np.isfinite(value) and value > 0.0:
                effective_t1_us = value
        classified_distribution = None
        if joint.backend.valid:
            classified_ge = classify_rabi_iq(
                signals[:1],
                joint.g_center,
                joint.e_center,
                joint.radius,
            )[0]
            classified_distribution = np.array(
                (*classified_ge, 1.0 - classified_ge.sum()), dtype=np.float64
            )
        _plot_initial_histogram(
            histogram_ax,
            joint,
            effective_t1_us,
            classified_distribution,
        )
        _plot_confusion_matrix(confusion_ax, joint)
        return _gain_calibration(joint)
