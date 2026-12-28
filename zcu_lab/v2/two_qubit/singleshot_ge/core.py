"""Single-shot readout of both qubits after preparing gg, ge, eg and ee."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from typing import Annotated, ClassVar, Literal, Self

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from numpy.typing import NDArray
from pydantic import Field, model_validator
from zcu_tools.analysis.fitting import FitQuality
from zcu_tools.analysis.singleshot import (
    GECalibration,
    calibrate_circle,
    calibrate_linear,
)
from zcu_tools.cfg_model import (
    CircleClassifier,
    ConfigBase,
    FieldMeta,
    LinearClassifier,
)
from zcu_tools.datafile import Axis, Variable
from zcu_tools.experiment import AxesSpec, BaseResult, DataMeta, Experiment, RunSpec
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.utils.single_shot.ge import (
    GENumericalError,
    plot_ge_iq_density,
    singleshot_ge_analysis,
)
from zcu_tools.experiment.v2.runtime import (
    RunOptions,
    Schedule,
    SignalBuffer,
    run_acquire_shots,
)
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import Pulse, Reset, TimelineBuilder
from zcu_tools.program.v2.modules import MuxReadout
from zcu_tools.program.v2.modules.readout import classification_processor

from zcu_lab.v2.support.singleshot.classification_plot import (
    plot_ge_classification_boundary,
    plot_linear_classification_boundary,
)
from zcu_lab.v2.support.singleshot.util import adc_shots_to_signal

from .._readout import MuxResetCfg, select_pair_tones

PREPARATIONS = ("gg", "ge", "eg", "ee")  # Qubit1 first.
_QUBITS = (1, 2)
_LEGACY_PREPARATION_AXIS = "Preparation (0=gg, 1=ge, 2=eg, 3=ee)"


@dataclass(frozen=True)
class SingleshotGEResult(BaseResult):
    """Raw IQ of every shot, complex128 shaped (qubit, preparation, shot).

    The rows are Qubit1 and Qubit2, then gg, ge, eg and ee with Qubit1 first.
    One (preparation, shot) pair is the same shot for both qubits. IQ is the
    ADC sum divided by its integration length, without offset subtraction. A
    shot that the herald rejected is NaN, and so is a preparation that was not
    measured. shot_indices is arange(shots).
    """

    signals: Annotated[
        NDArray[np.complex128],
        DataMeta("Signal", dims=("Qubit", "Preparation", "Shot Index"), unit="a.u."),
    ]
    shot_indices: Annotated[NDArray[np.int64], DataMeta("Shot Index")]
    qubits: Annotated[tuple[int, ...], DataMeta("Qubit")] = _QUBITS
    preparations: Annotated[tuple[str, ...], DataMeta("Preparation")] = PREPARATIONS

    def __post_init__(self) -> None:
        if self.qubits != _QUBITS or self.preparations != PREPARATIONS:
            raise ValueError("Expected Qubit1/Qubit2 and gg/ge/eg/ee in that order")

    def kept_shots(self) -> NDArray[np.int64]:
        """Count the shots that are not NaN in each of the four preparations."""
        return np.isfinite(self.signals[0]).sum(axis=-1)


@dataclass(frozen=True)
class SingleshotGEOptions:
    """Choose the saved classifier for each qubit position independently."""

    qubit1_classifier: Annotated[
        Literal["circle", "linear"],
        FieldMeta(
            label="Qubit1 classifier",
            description="Circle includes Other; linear assigns every kept shot to g or e.",
        ),
    ] = "circle"
    qubit2_classifier: Annotated[
        Literal["circle", "linear"],
        FieldMeta(
            label="Qubit2 classifier",
            description="Circle includes Other; linear assigns every kept shot to g or e.",
        ),
    ] = "circle"


@dataclass(frozen=True)
class QubitReadout:
    """One qubit's g/e calibration and diagnostics; centers are in IQ units.

    fidelity is the average fraction of shots assigned to their prepared state
    by the best threshold, so it includes preparation errors. classifier holds
    the complete circle (g/e/Other) or linear (g/e) calibration; its matrix
    removes the fitted preparation errors. condition_number describes that
    matrix. center_shift is how far the g and e clouds each move when
    the other qubit is prepared in e, averaged over the two clouds and divided by
    the g–e center distance. Moves in opposite directions do not cancel.
    fit_quality describes the histogram fits.
    """

    fidelity: float
    g_center: complex
    e_center: complex
    classifier: CircleClassifier | LinearClassifier
    condition_number: float
    center_shift: float
    fit_quality: Mapping[str, FitQuality]


@dataclass(frozen=True)
class SingleshotGEAnalysis:
    """Calibrations of Qubit1 and Qubit2 and how both are read together.

    An entry of qubits is a text reason if that qubit has no calibration.
    matrix has gg/ge/eg/ee preparation rows and measured gg/ge/eg/ee columns,
    followed by Other if either qubit uses circle (shape 4×5 instead of 4×4).
    It includes preparation errors and is None unless both qubits calibrate.
    """

    qubits: tuple[QubitReadout | str, QubitReadout | str]
    matrix: NDArray[np.float64] | None


class SingleshotGECfg(ConfigBase):
    """Prepare gg, ge, eg and ee in turn and keep every shot's terminal IQ.

    shots are taken after each preparation. The two tone positions are
    zero-based indices into the full readout; only those two tones play.
    Classifiers are needed only if reset is a mux herald.
    """

    reset: Annotated[
        MuxResetCfg | None,
        FieldMeta(
            label="Reset",
            description="Select a reset or mux herald played before each shot; leave blank for none.",
        ),
    ] = None
    x180_qubit1: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit1 Xπ",
            description="Enter the Rabi-calibrated pulse that prepares Qubit1 in e.",
        ),
    ]
    x180_qubit2: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit2 Xπ",
            description="Enter the Rabi-calibrated pulse that prepares Qubit2 in e.",
        ),
    ]
    readout: Annotated[
        MuxReadout.Cfg,
        FieldMeta(
            label="Mux readout",
            description="Enter the full mux module that reads both qubits after the preparation.",
        ),
    ]
    qubit1_tone: Annotated[
        int,
        FieldMeta(
            label="Qubit1 tone index",
            description="Enter Qubit1's zero-based position in the full mux readout.",
        ),
    ] = Field(ge=0)
    qubit2_tone: Annotated[
        int,
        FieldMeta(
            label="Qubit2 tone index",
            description="Enter Qubit2's zero-based position in the full mux readout.",
        ),
    ] = Field(ge=0)
    shots: Annotated[
        int,
        FieldMeta(
            label="Shots",
            unit="count",
            description="Enter the shots to attempt after each of the four preparations.",
        ),
    ] = Field(gt=0)
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Relaxation wait",
            unit="µs",
            decimals=3,
            description="Enter the wait after each shot.",
        ),
    ] = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_pair(self) -> Self:
        """Reject two Xπ on one generator and a herald on a third tone."""
        if self.x180_qubit1.ch == self.x180_qubit2.ch:
            raise ValueError("Qubit1 and Qubit2 need different drive generators")
        select_pair_tones(self.readout, self.reset, self.qubit1_tone, self.qubit2_tone)
        return self


def _merged_clouds(
    signals: NDArray[np.complex128], qubit: int
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Return one qubit's kept g and e shots, whatever the other qubit's state.

    signals is (qubit, preparation, shot) and qubit is 0 or 1. The two 1-D
    arrays can have different lengths, and are empty without kept shots.
    """

    def cloud(state: str) -> NDArray[np.complex128]:
        rows = [row for row, name in enumerate(PREPARATIONS) if name[qubit] == state]
        shots = signals[qubit, rows].ravel()
        return shots[np.isfinite(shots)]

    return cloud("g"), cloud("e")


def _fit_qubit(
    signals: NDArray[np.complex128], qubit: int, mode: Literal["circle", "linear"]
) -> QubitReadout | str:
    """Calibrate one qubit from all four preparations, or say why it failed.

    signals is (qubit, preparation, shot) and qubit is 0 or 1. Every
    preparation needs at least one kept shot.
    """
    g_shots, e_shots = _merged_clouds(signals, qubit)
    means = {
        name: shots[np.isfinite(shots)].mean()
        for name, shots in zip(PREPARATIONS, signals[qubit], strict=True)
        if np.isfinite(shots).any()
    }
    if missing := [name for name in PREPARATIONS if name not in means]:
        return f"no kept shots after preparing {', '.join(missing)}"
    try:
        fit = singleshot_ge_analysis((g_shots, e_shots))
    except GENumericalError as exc:
        return f"GE fit failed: {exc}"
    g_center, e_center = fit.g_center, fit.e_center
    calibration = GECalibration(
        g_center=g_center,
        e_center=e_center,
        init_pops=fit.populations,
        sigma=fit.width,
        theta=fit.theta,
        threshold=fit.threshold,
    )
    try:
        classifier = (
            calibrate_circle((g_shots, e_shots), calibration)
            if mode == "circle"
            else calibrate_linear((g_shots, e_shots), calibration)
        )
        condition = float(np.linalg.cond(np.asarray(classifier.confusion_matrix)))
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return f"{mode} calibration failed: {exc}"
    # Compare the preparations that differ only in the other qubit's state.
    pairs = (("gg", "ge"), ("eg", "ee")) if qubit == 0 else (("gg", "eg"), ("ge", "ee"))
    shift = np.mean(
        [abs(means[other_e] - means[other_g]) for other_g, other_e in pairs]
    )
    return QubitReadout(
        fidelity=fit.fidelity,
        g_center=g_center,
        e_center=e_center,
        classifier=classifier,
        condition_number=condition,
        center_shift=float(shift / abs(e_center - g_center)),
        fit_quality=fit.fit_quality,
    )


def _joint_fractions(
    result: SingleshotGEResult, qubit1: QubitReadout, qubit2: QubitReadout
) -> NDArray[np.float64]:
    """Classify each kept pair with the exact classifiers proposed for writeback."""
    kept = np.isfinite(result.signals).all(axis=0)
    classifiers = (qubit1.classifier, qubit2.classifier)
    states1, states2 = (
        classification_processor(classifier)(
            np.stack((iq.real, iq.imag), axis=-1)
        ).argmax(axis=-1)
        for iq, classifier in zip(result.signals, classifiers, strict=True)
    )
    num_kept = kept.sum(axis=-1)
    counts = [
        (kept & (states1 == a) & (states2 == b)).sum(axis=-1)
        for a, b in product(range(2), repeat=2)
    ]
    if any(isinstance(classifier, CircleClassifier) for classifier in classifiers):
        counts.append(num_kept - np.sum(counts, axis=0))
    return np.stack(counts, axis=-1) / num_kept[:, None]


def _draw_frame(fig: Figure, *more_keys: Line2D) -> None:
    """Write the title and the color key, with more_keys after the two colors."""
    # An explicit y would stop the layout from reserving room for the title.
    fig.suptitle(
        "Two-qubit single-shot GE", x=0.02, ha="left", fontsize=20, fontweight="bold"
    )
    fig.legend(
        handles=[
            Patch(color="blue", label="Prepared g"),
            Patch(color="red", label="Prepared e"),
            *more_keys,
        ],
        loc="upper right",
        ncols=3,
        fontsize=14,
        frameon=False,
    )


def _draw_clouds(ax: Axes, signals: NDArray[np.complex128], qubit: int) -> AxesImage:
    """Draw one qubit's g and e IQ density and return its image for updates."""
    image = plot_ge_iq_density(ax, *_merged_clouds(signals, qubit))
    ax.set_title(f"Qubit{qubit + 1}", fontsize=15)
    ax.set_xlabel("I per shot (a.u.)", fontsize=13)
    ax.set_ylabel("Q per shot (a.u.)", fontsize=13)
    ax.grid(False)
    return image


_NATIVE_V3 = AxesSpec(
    axes=(
        AxesSpec.Axis("shot_indices", label="Shot Index", unit="", dtype=np.int64),
        AxesSpec.Axis(
            values=(0, 1, 2, 3),
            label=_LEGACY_PREPARATION_AXIS,
            unit="",
            dtype=np.int64,
        ),
        AxesSpec.Axis(values=_QUBITS, label="Qubit", unit="", dtype=np.int64),
    ),
    z=AxesSpec.Z("signals", label="Signal", unit="a.u.", dtype=np.complex128),
    result_type=SingleshotGEResult,
    cfg_type=SingleshotGECfg,
    cfg_schema_version="1.0",
    tag="two_qubit/singleshot_ge",
)


def _labber_variables(result: SingleshotGEResult) -> dict[str, Variable]:
    """Keep Labber's data channel and numeric preparation axis."""
    return {
        "data": Variable(
            values=result.signals,
            axes=(
                Axis("Qubit", "", np.asarray(_QUBITS, dtype=np.int64)),
                Axis(_LEGACY_PREPARATION_AXIS, "", np.arange(len(PREPARATIONS))),
                Axis("Shot Index", "", result.shot_indices),
            ),
            unit="a.u.",
        )
    }


class SingleshotGEExp(Experiment[SingleshotGEResult, SingleshotGECfg]):
    """Calibrate both qubits' g/e readout and check how they affect each other."""

    RUN_SPEC: ClassVar[RunSpec[SingleshotGEResult, SingleshotGECfg]] = RunSpec(
        tag=_NATIVE_V3.tag,
        result_type=SingleshotGEResult,
        cfg_type=SingleshotGECfg,
        cfg_schema_version=_NATIVE_V3.cfg_schema_version,
        native_v3=_NATIVE_V3,
        labber_builder=_labber_variables,
    )

    def run(
        self, config: SingleshotGECfg, *, context: RunContext
    ) -> SingleshotGEResult:
        """Acquire reset or herald if set → I/Xπ on both qubits → mux readout.

        Take all shots of gg, then ge, eg and ee. Return every shot's IQ, with
        NaN for shots that the herald rejected. Stopping keeps the preparations
        that were completed.
        """
        # 1. Play only the two qubits' tones, Qubit1 first.
        readout_cfg, reset_cfg = select_pair_tones(
            config.readout, config.reset, config.qubit1_tone, config.qubit2_tone
        )

        # 2. Show each qubit's g and e clouds side by side.
        shape = (len(PREPARATIONS), 2, config.shots)
        fig, _ = context.plots.subplots(
            1, 2, num="iq", figsize=(12, 9), layout="constrained"
        )
        _draw_frame(fig)
        empty = np.full((2, len(PREPARATIONS), 0), np.nan, dtype=np.complex128)
        images = [_draw_clouds(ax, empty, qubit) for qubit, ax in enumerate(fig.axes)]
        fig.show()

        @context.plots.on_plot_thread
        def update_view(data: NDArray[np.complex128]) -> tuple[Figure, ...]:
            signals = data.swapaxes(0, 1)
            for qubit, (ax, image) in enumerate(zip(fig.axes, images, strict=True)):
                plot_ge_iq_density(ax, *_merged_clouds(signals, qubit), image=image)
            return (fig,)

        # 3. Run one program per preparation and keep every shot.
        buffer = SignalBuffer(shape, on_update=update_view)
        with Schedule(buffer, scope=context.scope) as sched:
            for states, step in sched.scan("Preparation", PREPARATIONS):
                builder = TimelineBuilder(
                    context.soccfg, reps=config.shots, relax_delay=config.relax_delay
                )
                readout = MuxReadout("readout", readout_cfg)
                if reset_cfg is not None:
                    builder.emit(Reset("reset", reset_cfg, terminal=readout))
                builder.fork("default", into=["qubit1", "qubit2"])
                for timeline, state, x180 in zip(
                    ("qubit1", "qubit2"),
                    states,
                    (config.x180_qubit1, config.x180_qubit2),
                    strict=True,
                ):
                    # Zero gain instead of no pulse: every preparation takes equally long.
                    pulse = x180 if state == "e" else x180.with_updates(gain=0.0)
                    builder.emit(Pulse(f"x180_{timeline}", pulse), timeline=timeline)
                builder.join("qubit1", "qubit2", into="default")
                builder.emit(readout)
                program = builder.build()
                acquired = run_acquire_shots(
                    step, program, context.soc, options=RunOptions(progress=True)
                )
                if acquired is None:
                    break
                iq = np.stack(
                    [
                        adc_shots_to_signal(acquired, program, tone.ro_ch)[0]
                        for tone in readout_cfg.tones
                    ]
                )
                buffer[step].set(np.where(acquired.mask[0], iq, np.nan))
        return SingleshotGEResult(
            signals=buffer.array.swapaxes(0, 1),
            shot_indices=np.arange(config.shots, dtype=np.int64),
        )

    def analyze(
        self,
        source: RunRecord[SingleshotGECfg, SingleshotGEResult],
        options: SingleshotGEOptions,
        *,
        plots: Plots,
    ) -> SingleshotGEAnalysis:
        """Fit circle or linear per qubit and draw how the joint states are read.

        Each qubit's g and e clouds merge the two preparations that share that
        state. A qubit that cannot be calibrated keeps its IQ panel, and the
        lower panel gives the reason instead of the matrix. The other qubit's
        calibration is retained. Only the saved IQ is needed, not cfg.
        """
        # 1. Calibrate each qubit, then classify the kept pairs.
        result = source.result
        qubit1 = _fit_qubit(result.signals, 0, options.qubit1_classifier)
        qubit2 = _fit_qubit(result.signals, 1, options.qubit2_classifier)
        matrix = (
            _joint_fractions(result, qubit1, qubit2)
            if isinstance(qubit1, QubitReadout) and isinstance(qubit2, QubitReadout)
            else None
        )

        # 2. Draw both clouds and their boundaries above the joint matrix.
        fig = Figure(figsize=(12, 9), layout="constrained")
        plots.adopt("iq", fig)
        grid = fig.add_gridspec(2, 2, height_ratios=(1.5, 1))
        center_marks: list[Line2D] = []
        for index, fitted in enumerate((qubit1, qubit2)):
            ax = fig.add_subplot(grid[0, index])
            _draw_clouds(ax, result.signals, index)
            if isinstance(fitted, str):
                ax.set_title(f"Qubit{index + 1} · No calibration", fontsize=15)
                continue
            classifier = fitted.classifier
            if isinstance(classifier, LinearClassifier):
                plot_linear_classification_boundary(ax, classifier)
            else:
                radius = classifier.radius
                if radius is None:
                    raise ValueError("GE circle calibration has no radius")
                plot_ge_classification_boundary(
                    ax, classifier.g_center, classifier.e_center, radius
                )
            center_marks += ax.plot(
                [fitted.g_center.real, fitted.e_center.real],
                [fitted.g_center.imag, fitted.e_center.imag],
                linestyle="none",
                color="black",
                marker="x",
                markersize=10,
                label="Fitted centers",
            )
            ax.set_title(
                f"Qubit{index + 1} · Readout fidelity = {fitted.fidelity:.1%}\n"
                f"Shift when Qubit{2 - index} is e = {fitted.center_shift:.1%}"
                " of g–e distance",
                fontsize=15,
            )
        _draw_frame(fig, *center_marks[:1])
        _draw_matrix(fig.add_subplot(grid[1, :]), matrix, (qubit1, qubit2))
        return SingleshotGEAnalysis(qubits=(qubit1, qubit2), matrix=matrix)


def _draw_matrix(
    ax: Axes,
    matrix: NDArray[np.float64] | None,
    qubits: tuple[QubitReadout | str, QubitReadout | str],
) -> None:
    """Draw the joint fractions, or the reasons why they are missing."""
    if matrix is None:
        reasons = [
            f"Qubit{index + 1}: {fitted}"
            for index, fitted in enumerate(qubits)
            if isinstance(fitted, str)
        ]
        ax.set_axis_off()
        ax.text(
            0.5,
            0.5,
            "\n".join(["Confusion matrix unavailable", *reasons]),
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=14,
            wrap=True,
        )
        return
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    ax.set_title("Confusion matrix", fontsize=15)
    ax.set_xlabel("Measured (Qubit1, Qubit2)", fontsize=13)
    ax.set_ylabel("Prepared (Qubit1, Qubit2)", fontsize=13)
    labels = PREPARATIONS if matrix.shape[1] == 4 else (*PREPARATIONS, "Other")
    ax.set_xticks(range(len(labels)), labels=labels, fontsize=13)
    ax.set_yticks(range(4), labels=PREPARATIONS, fontsize=13)
    for (row, column), value in np.ndenumerate(matrix):
        ax.text(
            column,
            row,
            f"{value:.1%}",
            ha="center",
            va="center",
            fontsize=14,
            color="white" if value > 0.5 else "black",
        )
