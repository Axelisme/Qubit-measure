"""Measure the phase each CZ adds to either qubit on its own."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Annotated, ClassVar, Self

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from numpy.typing import NDArray
from pydantic import Field, model_validator
from qick import QickConfig
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.experiment import (
    DataMeta,
    Experiment,
    GroupedAxesSpec,
    GroupedLoadData,
    ReadoutClassesSpec,
    RunSpec,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime import (
    RunOptions,
    Schedule,
    SignalBuffer,
    run_acquire_reduced,
)
from zcu_tools.experiment.v2.utils.populations import can_correct_readout
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    CZGate,
    Pulse,
    Reset,
    SweepCfg,
    TimelineBuilder,
    TimelineProgramV2,
)
from zcu_tools.program.v2.modules import MuxReadout
from zcu_tools.program.v2.read_axes import product_sums

from zcu_lab.v2.support import live_errorbar
from zcu_lab.v2.support.paired_counts import validate_classified_tones

from .._idle_ramsey import target_contrast
from .._local_z import (
    LocalZAnalysis,
    LocalZOptions,
    QubitProjections,
    accumulated_phase,
    corrections_text,
    fit_corrections,
    validate_sequence,
)
from .._phase_persistence import phase_labber_variables
from .._readout import MuxResetCfg, PairCountsResult, PairStats, select_pair_tones

_FIGURE_SIZE = (12, 9)
_CAP_SIZE = 3
_QUBIT_STYLES = (("Qubit1", "C0", "o"), ("Qubit2", "C1", "s"))


@dataclass(frozen=True)
class LocalZResult(PairCountsResult):
    """Summed counts with target × quadrature × n leading axes.

    Fixed targets [0,1] denote Qubit1/Qubit2; quadratures [0,1] denote X/Y.
    stats holds float64 counts with one labelled terminal class axis per qubit.
    Rounds add without averaging. Unmeasured points remain NaN.
    """

    gate_counts: Annotated[NDArray[np.int64], DataMeta("CZ gate count")]
    stats: Annotated[
        PairStats,
        DataMeta(
            "Class counts",
            dims=(
                "Target",
                "Projection",
                "CZ gate count",
                "Terminal Qubit1",
                "Terminal Qubit2",
            ),
            unit="count",
        ),
    ]


class LocalZCfg(ConfigBase):
    """Optional reset, then a Ramsey sequence around n CZ gates on each qubit in turn.

    The qubit that is not the target gets no pulse of its own. The tone indices
    address the full readout, of which only those two tones are played.
    Both qubits need a linear, circle, or centroid3 classifier. The numbers of
    CZs increase in steps of one and may start at 0. The gate's local Z corrections
    are not applied.
    """

    reset: Annotated[
        MuxResetCfg | None,
        FieldMeta(
            label="Reset",
            description="Select a preparation reset or herald filter before each shot; leave blank to omit it.",
        ),
    ] = None
    x90_qubit1: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit1 Xπ/2",
            description="Rabi-calibrated Ramsey pulse when Qubit1 is the target.",
        ),
    ]
    x90_qubit2: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit2 Xπ/2",
            description="Rabi-calibrated Ramsey pulse when Qubit2 is the target.",
        ),
    ]
    gate: Annotated[
        CZGate.Cfg,
        FieldMeta(
            label="Gate",
            description="Play both CZ pulses together for each gate between the Xπ/2 pulses.",
        ),
    ]
    readout: Annotated[
        MuxReadout.Cfg,
        FieldMeta(
            label="Mux readout",
            description="Enter the full mux module used for the final readout, with a linear, circle, or centroid3 classifier for each qubit.",
        ),
    ]
    qubit1_tone: Annotated[
        int,
        FieldMeta(
            label="Qubit1 tone index",
            description="Zero-based Qubit1 position in the full mux readout.",
        ),
    ]
    qubit2_tone: Annotated[
        int,
        FieldMeta(
            label="Qubit2 tone index",
            description="Zero-based Qubit2 position in the full mux readout.",
        ),
    ]
    gate_count: Annotated[
        list[Annotated[int, Field(strict=True, ge=0)]],
        FieldMeta(
            label="CZ gates per shot",
            unit="count",
            description="Enter three or more numbers of CZ gates in steps of one.",
        ),
    ] = Field(default_factory=lambda: [0, 1, 2, 3, 4], min_length=3)
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter attempted shots per target, projection and number of CZs in one round.",
        ),
    ] = Field(gt=0)
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter how many times to repeat each number of CZs.",
        ),
    ] = 1
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Relaxation wait",
            unit="µs",
            decimals=3,
            description="Enter the wait after each shot before the next preparation.",
        ),
    ]

    @model_validator(mode="after")
    def validate_pair(self) -> Self:
        """Require both tones, the qubits' own generators and a usable CZ train."""
        validate_classified_tones(self.readout, self.qubit1_tone, self.qubit2_tone)
        # A herald condition on a third tone cannot be read; report it before Run.
        select_pair_tones(self.readout, self.reset, self.qubit1_tone, self.qubit2_tone)
        validate_sequence(
            self.gate, [self.x90_qubit1], [self.x90_qubit2], self.gate_count
        )
        return self


def restore_result(data: GroupedLoadData[LocalZCfg]) -> LocalZResult:
    """Restore summed counts and their numbers of CZs from a native file.

    Files without counts or their class labels raise ValueError. The loaded data is not
    changed and no raw IQ is reconstructed.
    """
    sums = data.variable("sums")
    classes = data.run_values.readout_classes("stats.classes")
    return LocalZResult(
        gate_counts=sums.axes[2].astype(np.int64),
        stats=PairStats(sums.z, classes=classes),
    )


def _measured(stats: PairStats, *, correct: bool = True) -> QubitProjections:
    """Return each target's contrast and variance from its own independent shots."""
    q1, q1_sem, corrected = target_contrast(stats, "qubit1", correct=correct)
    q2, q2_sem, _ = target_contrast(stats, "qubit2", correct=corrected)
    # Keep each observable on its own preparation. Targets and quadratures use
    # separate shots, so there are no cross-target or cross-quadrature terms.
    return QubitProjections(
        np.stack((q1[0], q2[1])), np.stack((q1_sem[0] ** 2, q2_sem[1] ** 2))
    )


def _title(*, corrected: bool) -> str:
    """Name the experiment as Run and Analyze both show it."""
    return "Local Z · Readout corrected" if corrected else "Local Z"


def _build_program(
    cfg: LocalZCfg,
    gates: int,
    readout_cfg: MuxReadout.Cfg,
    reset_cfg: MuxResetCfg | None,
    soccfg: QickConfig,
) -> TimelineProgramV2:
    """Compile reset if set → target Xπ/2 → CZ gates → target Xπ/2 → readout.

    The second Xπ/2 has the first one's phase for X and 90° more for Y. Target and
    projection are scanned in hardware. readout_cfg and reset_cfg must hold only the
    two qubits' tones.
    """
    builder = TimelineBuilder(soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay)
    builder.add_loop("target", 2)  # 0 = Qubit1, 1 = Qubit2
    quadrature = builder.add_sweep(
        "quadrature", SweepCfg(start=0, stop=90, expts=2, step=90)
    )
    readout = MuxReadout("readout", readout_cfg)
    if reset_cfg is not None:
        builder.emit(Reset("reset", reset_cfg, terminal=readout))
    with builder.branch(by="target", align_timeline=True) as cases:
        with cases.case(0):
            builder.emit(Pulse("prepare_qubit1", cfg.x90_qubit1))
        with cases.case(1):
            builder.emit(Pulse("prepare_qubit2", cfg.x90_qubit2))
    gate = CZGate("cz", cfg.gate)
    for _ in range(gates):
        builder.emit(gate)
    builder.delay_by_timeline()  # Both CZ pulses end before the target's projection.
    with builder.branch(by="target", align_timeline=True) as cases:
        with cases.case(0):
            phase = cfg.x90_qubit1.phase + quadrature
            builder.emit(Pulse("projection_qubit1", cfg.x90_qubit1, phase=phase))
        with cases.case(1):
            phase = cfg.x90_qubit2.phase + quadrature
            builder.emit(Pulse("projection_qubit2", cfg.x90_qubit2, phase=phase))
    builder.emit(readout, tag="terminal")
    return builder.build()


def _format_axes(ax: Axes, gate_counts: NDArray[np.int64]) -> None:
    ax.set(
        xlabel="Number of CZ gates",
        ylabel="Accumulated phase (deg)",
        xticks=gate_counts,
        xlim=(gate_counts[0] - 0.2, gate_counts[-1] + 0.2),
    )


def _start_live_view(
    plots: Plots, title: str, gate_counts: NDArray[np.int64]
) -> Callable[[QubitProjections], None]:
    """Show the empty Run figure and return the function that redraws its two curves.

    Each qubit gets one curve of accumulated phase with shot SEM. No fit is made. The
    returned function may be called from any thread.
    """
    fig, ax = plots.subplots(num="local_z", figsize=_FIGURE_SIZE, layout="constrained")
    fig.suptitle(title, fontsize=15)
    _format_axes(ax, gate_counts)
    curves = [
        live_errorbar(ax, label=qubit, capsize=_CAP_SIZE, marker=marker)
        for qubit, _, marker in _QUBIT_STYLES
    ]
    ax.legend(loc="upper left")
    fig.show()

    @plots.on_plot_thread
    def draw(points: QubitProjections) -> tuple[Artist, ...]:
        return tuple(
            artist
            for curve, values, variances in zip(
                curves, points.values, points.variances, strict=True
            )
            for artist in curve.set(
                gate_counts.astype(np.float64),
                *accumulated_phase(gate_counts, values, variances),
            )
        )

    return draw


def _draw_analysis(
    plots: Plots,
    title: str,
    gate_counts: NDArray[np.int64],
    points: QubitProjections,
    analysis: LocalZAnalysis,
) -> None:
    """Draw the points of the Run figure with each qubit's line and correction.

    Without a line, that qubit's points are connected as in Run.
    """
    fig, ax = plots.subplots(num="local_z", figsize=_FIGURE_SIZE, layout="constrained")
    _format_axes(ax, gate_counts)
    dense = np.linspace(gate_counts[0], gate_counts[-1], 201)
    for (name, color, marker), values, variances, fit in zip(
        _QUBIT_STYLES, points.values, points.variances, analysis.fits, strict=True
    ):
        phase, sem = accumulated_phase(gate_counts, values, variances)
        ax.errorbar(
            gate_counts,
            phase,
            yerr=sem,
            fmt=f"{marker}-" if fit.slope_deg is None else marker,
            color=color,
            capsize=_CAP_SIZE,
            label=f"{name} ± shot SEM",
        )
        if fit.slope_deg is not None and fit.intercept_deg is not None:
            ax.plot(
                dense,
                fit.intercept_deg + fit.slope_deg * dense,
                "-",
                color=color,
                label=f"{name} linear fit",
            )
    fig.suptitle(f"{title}\n{corrections_text(analysis)}", fontsize=15)
    fig.legend(loc="outside lower center", ncols=4)


_NATIVE_V3: GroupedAxesSpec[LocalZResult, LocalZCfg] = GroupedAxesSpec(
    variables=(
        VariableSpec(
            variable="sums",
            axes=(
                VariableAxisSpec.generated_arange(label="terminal_qubit2", unit=""),
                VariableAxisSpec.generated_arange(label="terminal_qubit1", unit=""),
                VariableAxisSpec(
                    label="CZ gate count",
                    unit="",
                    field_name="gate_counts",
                    dtype=np.int64,
                ),
                VariableAxisSpec(
                    label="Projection X or Y",
                    unit="",
                    values=(0, 1),
                    dtype=np.int64,
                ),
                VariableAxisSpec(
                    label="Target Qubit1 or Qubit2",
                    unit="",
                    values=(0, 1),
                    dtype=np.int64,
                ),
            ),
            z=VariableZSpec(
                field_name="stats.sums",
                label="Joint class counts",
                unit="",
                dtype=np.float64,
            ),
        ),
    ),
    run_values=(ReadoutClassesSpec(field_name="stats.classes"),),
    result_type=LocalZResult,
    cfg_type=LocalZCfg,
    cfg_schema_version="8.1",
    tag="two_qubit/local_z",
    result_builder=restore_result,
)


class LocalZExp(Experiment[LocalZResult, LocalZCfg]):
    """Measure each qubit's phase per CZ and the pair of corrections that undo it."""

    RUN_SPEC: ClassVar[RunSpec[LocalZResult, LocalZCfg]] = RunSpec(
        tag="two_qubit/local_z",
        result_type=LocalZResult,
        cfg_type=LocalZCfg,
        cfg_schema_version="8.1",
        native_v3=_NATIVE_V3,
        labber_builder=partial(phase_labber_variables, _NATIVE_V3),
    )

    def run(self, config: LocalZCfg, *, context: RunContext) -> LocalZResult:
        """Acquire reset if set → target Xπ/2 → n CZ → X/Y → readout.

        Each number of CZs is one program that scans the target and the projection in
        hardware. Return unnormalized counts of the completed rounds.
        """
        # 1. Plan the axis and keep only the two qubits' tones.
        gate_counts = np.array(config.gate_count, dtype=np.int64)
        readout_cfg, reset_cfg = select_pair_tones(
            config.readout, config.reset, config.qubit1_tone, config.qubit2_tone
        )

        first_program = _build_program(
            config, config.gate_count[0], readout_cfg, reset_cfg, context.soccfg
        )
        reducer = product_sums(first_program, PairStats.axes)
        empty_stats = PairStats(
            np.empty((0, *reducer.feature_shape)), classes=reducer.classes
        )
        corrected = can_correct_readout(empty_stats)

        # 2. Show one curve per qubit.
        draw = _start_live_view(context.plots, _title(corrected=corrected), gate_counts)

        def update_view(sums: NDArray[np.float64]) -> None:
            stats = PairStats(np.moveaxis(sums, 0, 2), classes=reducer.classes)
            draw(_measured(stats))

        # 3. The number of CZs changes the sequence, so only that axis stays on the host.
        buffer = SignalBuffer(
            (len(gate_counts), 2, 2, *reducer.feature_shape),
            dtype=np.float64,
            on_update=update_view,
        )
        with Schedule(buffer, scope=context.scope) as sched:
            for gates, step in sched.scan("gate_count", config.gate_count):
                if gates == config.gate_count[0]:
                    prog = first_program
                else:
                    prog = _build_program(
                        config, gates, readout_cfg, reset_cfg, context.soccfg
                    )
                run_acquire_reduced(
                    step,
                    prog,
                    context.soc,
                    reducer=reducer,
                    rounds=config.rounds,
                    options=RunOptions(),
                )
        return LocalZResult(
            gate_counts,
            PairStats(np.moveaxis(buffer.array, 0, 2), classes=reducer.classes),
        )

    def analyze(
        self,
        source: RunRecord[LocalZCfg, LocalZResult],
        options: LocalZOptions,
        *,
        plots: Plots,
    ) -> LocalZAnalysis:
        """Fit each qubit's phase per CZ and draw it with the measured phases.

        Counts of any completed round are used, so a stopped Run and a herald filter
        need no special handling. A qubit without a fit keeps its points and gives the
        reason. Mismatched count axes raise ValueError. The saved counts and gate counts
        suffice. Nothing is written back.
        """
        result = source.result
        if result.stats.shape[:-2] != (2, 2, len(result.gate_counts)):
            raise ValueError(
                "Local Z counts must be target × X/Y × n before the class axes"
            )
        corrected = options.readout_correction and can_correct_readout(result.stats)
        points = _measured(result.stats, correct=options.readout_correction)
        analysis = fit_corrections(result.gate_counts, points, [points])
        _draw_analysis(
            plots,
            _title(corrected=corrected),
            result.gate_counts,
            points,
            analysis,
        )
        return analysis
