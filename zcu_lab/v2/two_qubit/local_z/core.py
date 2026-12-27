"""Measure the phase each CZ adds to either qubit on its own."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, ClassVar, Self

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from numpy.typing import NDArray
from pydantic import Field, model_validator
from qick import QickConfig
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.experiment import (
    Experiment,
    GroupedAxesSpec,
    GroupedLoadData,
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
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    Classify,
    CZGate,
    Pulse,
    Reset,
    SweepCfg,
    TimelineBuilder,
    TimelineProgramV2,
    shot_sums,
)
from zcu_tools.program.v2.modules import MuxReadout

from zcu_lab.v2.support import live_errorbar
from zcu_lab.v2.support.paired_counts import (
    Confusions,
    joint_covariance,
    joint_populations,
    qubit_confusions,
    validate_qubit_tones,
)
from zcu_lab.v2.support.paired_ramsey import projection_weights

from .._local_z import (
    LocalZAnalysis,
    LocalZOptions,
    QubitProjections,
    accumulated_phase,
    corrections_text,
    fit_corrections,
    validate_sequence,
)
from .._readout import MuxResetCfg, select_pair_tones

_FIGURE_SIZE = (12, 9)
_CAP_SIZE = 3
_QUBIT_STYLES = (("Qubit1", "C0", "o"), ("Qubit2", "C1", "s"))


@dataclass(frozen=True)
class LocalZResult:
    """Summed counts with target × quadrature × n leading axes.

    Fixed targets [0,1] denote Qubit1/Qubit2; quadratures [0,1] denote X/Y.
    sums is float64 with terminal Qubit1/Qubit2 g/e/other class axes, each length 3.
    Rounds add without averaging. Unmeasured points remain NaN.
    """

    gate_counts: NDArray[np.int64]
    sums: NDArray[np.float64]


class LocalZCfg(ConfigBase):
    """Optional reset, then a Ramsey sequence around n CZ gates on each qubit in turn.

    The qubit that is not the target gets no pulse of its own. The tone indices
    address the full readout, of which only those two tones are played.
    Qubit1/Qubit2 require circle classifiers with radii from GE Post. The numbers of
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
            description="Enter the full mux module used for the final readout, with GE Post circle radii for both qubits.",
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
        validate_qubit_tones(self.readout, self.qubit1_tone, self.qubit2_tone)
        # A herald condition on a third tone cannot be read; report it before Run.
        select_pair_tones(self.readout, self.reset, self.qubit1_tone, self.qubit2_tone)
        validate_sequence(
            self.gate, [self.x90_qubit1], [self.x90_qubit2], self.gate_count
        )
        return self


def restore_result(data: GroupedLoadData[LocalZCfg]) -> LocalZResult:
    """Restore summed counts and their numbers of CZs from a native file.

    Files without the sums variable raise ValueError. The loaded data is not
    changed and no raw IQ is reconstructed.
    """
    sums = data.variable("sums")
    return LocalZResult(
        gate_counts=sums.axes[2].astype(np.int64), sums=sums.z.astype(np.float64)
    )


def _measured(
    sums: NDArray[np.float64], confusions: Confusions | None
) -> QubitProjections:
    """Return each target's projections from counts laid out as in LocalZResult.

    Undo readout errors unless confusions is None.
    """
    weights = np.stack([projection_weights("qubit1"), projection_weights("qubit2")])
    populations = joint_populations(sums, confusions)
    # Quantity k is qubit k's projection, so target t needs its own diagonal entry.
    covariance = joint_covariance(sums, confusions, weights)
    return QubitProjections(
        np.einsum("tqnij,tij->tqn", populations.probabilities, weights),
        np.einsum("tqntt->tqn", covariance),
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


class LocalZExp(Experiment[LocalZResult, LocalZCfg]):
    """Measure each qubit's phase per CZ and the pair of corrections that undo it."""

    AXES_SPEC: ClassVar[GroupedAxesSpec[LocalZResult, LocalZCfg]] = GroupedAxesSpec(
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
                    field_name="sums",
                    label="Joint class counts",
                    unit="",
                    dtype=np.float64,
                ),
            ),
        ),
        result_type=LocalZResult,
        cfg_type=LocalZCfg,
        # ADR-0063: Replacing drive with gate requires a new cfg major.
        cfg_schema_version="8.0",
        tag="two_qubit/local_z",
        result_builder=restore_result,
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
        confusions = qubit_confusions(
            config.readout, config.qubit1_tone, config.qubit2_tone
        )

        # 2. Show one curve per qubit.
        draw = _start_live_view(
            context.plots, _title(corrected=confusions is not None), gate_counts
        )

        def update_view(sums: NDArray[np.float64]) -> None:
            draw(_measured(np.moveaxis(sums, 0, 2), confusions))

        # 3. The number of CZs changes the sequence, so only that axis stays on the host.
        buffer = SignalBuffer(
            (len(gate_counts), 2, 2, 3, 3), dtype=np.float64, on_update=update_view
        )
        # select_pair_tones put Qubit1 at position 0 and Qubit2 at 1.
        classes = [Classify("terminal", 0), Classify("terminal", 1)]
        with Schedule(buffer, scope=context.scope) as sched:
            for gates, step in sched.scan("gate_count", config.gate_count):
                prog = _build_program(
                    config, gates, readout_cfg, reset_cfg, context.soccfg
                )
                run_acquire_reduced(
                    step,
                    prog,
                    context.soc,
                    reducer=shot_sums(prog, classes),
                    rounds=config.rounds,
                    options=RunOptions(),
                )
        return LocalZResult(gate_counts, np.moveaxis(buffer.array, 0, 2))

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
        reason. A missing cfg or mismatched count axes raise ValueError. Nothing is
        written back.
        """
        cfg, result = source.cfg, source.result
        if cfg is None:
            raise ValueError("Local Z analysis requires the saved cfg")
        if result.sums.shape != (2, 2, len(cfg.gate_count), 3, 3):
            raise ValueError("Local Z counts must be target × X/Y × n × 3 × 3")
        confusions = (
            qubit_confusions(cfg.readout, cfg.qubit1_tone, cfg.qubit2_tone)
            if options.readout_correction
            else None
        )
        points = _measured(result.sums, confusions)
        analysis = fit_corrections(result.gate_counts, points, [points])
        _draw_analysis(
            plots,
            _title(corrected=confusions is not None),
            result.gate_counts,
            points,
            analysis,
        )
        return analysis
