"""Local Z grouped by a herald and the X mask played after it."""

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
    heralded_covariance,
    heralded_populations,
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
from .._readout import select_pair_tones

_FIGURE_SIZE = (12, 9)
_CAP_SIZE = 3
_QUBIT_STYLES = (("Qubit1", "C0", "o"), ("Qubit2", "C1", "s"))


@dataclass(frozen=True)
class LocalZHeraldedResult:
    """Unnormalized float64 counts (2, 2, N, 4, 3, 3, 3, 3) and their N numbers of CZs.

    The first sums axis is the target Qubit1/Qubit2, then the projection X/Y, the
    number of CZs and the X mask played after the herald: II, IX, XI, XX on Qubit1,
    Qubit2. Then come herald Qubit1 and Qubit2, and terminal Qubit1 and Qubit2, each
    g/e/Other. Completed rounds accumulate without averaging and survive
    cancellation; unmeasured points stay NaN.
    """

    gate_counts: NDArray[np.int64]
    sums: NDArray[np.float64]


class LocalZHeraldedCfg(ConfigBase):
    """Optional reset, herald and X mask, then a Ramsey sequence on each qubit in turn.

    The herald and the final readout are the same module, whose post_delay is the
    wait before the mask. The tone indices address the full readout, of which only
    those two tones are played. Qubit1/Qubit2 require circle classifiers with radii
    from GE Post. Reset takes ordinary modules, not a herald filter. The numbers of
    CZs increase in steps of one and may start at 0. The gate's local Z corrections
    are not applied.
    """

    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Select an ordinary reset before the herald; leave blank to omit it.",
        ),
    ] = None
    x180_qubit1: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit1 Xπ",
            description="Rabi-calibrated Qubit1 flip for the X mask.",
        ),
    ]
    x180_qubit2: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit2 Xπ",
            description="Rabi-calibrated Qubit2 flip for the X mask.",
        ),
    ]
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
            description="Enter the full mux module used for the herald and the final readout, with GE Post circle radii for both qubits.",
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
            description="Enter attempted shots per target, projection, number of CZs and X mask in one round.",
        ),
    ] = Field(gt=0)
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter how many times to repeat each number of CZs.",
        ),
    ] = Field(default=1, gt=0)
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Relaxation wait",
            unit="µs",
            decimals=3,
            description="Enter the wait after each shot before the next herald.",
        ),
    ]

    @model_validator(mode="after")
    def validate_pair(self) -> Self:
        """Require both tones, the qubits' own generators and a usable CZ train."""
        validate_qubit_tones(self.readout, self.qubit1_tone, self.qubit2_tone)
        validate_sequence(
            self.gate,
            [self.x180_qubit1, self.x90_qubit1],
            [self.x180_qubit2, self.x90_qubit2],
            self.gate_count,
        )
        return self


def restore_result(data: GroupedLoadData[LocalZHeraldedCfg]) -> LocalZHeraldedResult:
    """Restore summed counts and their numbers of CZs from a native file.

    Files without the sums variable raise ValueError. The loaded data is not
    changed and no raw IQ is reconstructed.
    """
    sums = data.variable("sums")
    return LocalZHeraldedResult(
        gate_counts=sums.axes[5].astype(np.int64), sums=sums.z.astype(np.float64)
    )


def _measured(
    gate_counts: NDArray[np.int64],
    sums: NDArray[np.float64],
    confusions: Confusions | None,
) -> tuple[QubitProjections, list[QubitProjections]]:
    """Return the projections of all four states merged, and of gg, ge, eg and ee.

    sums is laid out as in LocalZHeraldedResult. Each state before the first Xπ/2 is
    herald XOR mask; herald Other is dropped. Every state is turned into the phase of
    a target that started in g with the other qubit in g: a target start in e
    reverses X and Y, and an other qubit in e takes 180° per CZ, which reverses them
    after an odd number of CZs. The merged projections weight the states by their
    counts. Undo readout errors unless confusions is None.
    """
    populations = heralded_populations(sums, confusions)
    odd = gate_counts % 2
    qubit1, qubit2 = np.divmod(
        np.arange(4), 2
    )  # Prepared gg, ge, eg, ee: 0 = g, 1 = e.
    merged_values, merged_variances, values, variances = [], [], [], []
    for index, target in enumerate(("qubit1", "qubit2")):
        start, other = (qubit1, qubit2) if target == "qubit1" else (qubit2, qubit1)
        even_sign = 1 - 2 * start
        signs = np.stack(
            [even_sign, even_sign * (1 - 2 * other)]
        )  # Even or odd, state.
        weights = projection_weights(target)

        # 1. Each state alone, for the fit.
        value = np.einsum(
            "qnsij,ij,ns->sqn", populations.probabilities[index], weights, signs[odd]
        )
        alone = np.einsum("ks,ij->ksij", np.eye(4), weights)  # Quantity k is state k.
        covariance = heralded_covariance(sums[index], confusions, alone)
        values.append(value)
        variances.append(np.einsum("qnss->sqn", covariance))

        # 2. All states together, for the figure. A state without shots adds nothing.
        totals = np.moveaxis(populations.totals[index], -1, 0)
        merged_values.append(np.nansum(value * totals, axis=0) / totals.sum(axis=0))
        together = np.einsum(
            "ks,ij->ksij", signs, weights
        )  # Quantity k is even or odd.
        covariance = heralded_covariance(sums[index], confusions, together)
        merged_variances.append(covariance[:, np.arange(len(odd)), odd, odd])
    groups = [
        QubitProjections(value, variance)
        for value, variance in zip(
            np.stack(values, axis=1), np.stack(variances, axis=1), strict=True
        )
    ]
    return (
        QubitProjections(np.stack(merged_values), np.stack(merged_variances)),
        groups,
    )


def _title(*, corrected: bool) -> str:
    """Name the experiment as Run and Analyze both show it."""
    return "Heralded Local Z" + (" · Readout corrected" if corrected else "")


def _build_program(
    cfg: LocalZHeraldedCfg,
    gates: int,
    readout_cfg: MuxReadout.Cfg,
    soccfg: QickConfig,
) -> TimelineProgramV2:
    """Compile reset if set → herald → X mask → Xπ/2 → CZ gates → Xπ/2 → readout.

    Both Xπ/2 act on the target; the second has the first one's phase for X and 90°
    more for Y. Target, projection and the masks II, IX, XI and XX are scanned in
    hardware. readout_cfg must hold only the two qubits' tones.
    """
    builder = TimelineBuilder(soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay)
    builder.add_loop("target", 2)  # 0 = Qubit1, 1 = Qubit2
    quadrature = builder.add_sweep(
        "quadrature", SweepCfg(start=0, stop=90, expts=2, step=90)
    )
    builder.add_loop("mask_qubit1", 2)  # 0 = I, 1 = Xπ
    builder.add_loop("mask_qubit2", 2)  # 0 = I, 1 = Xπ (inner)
    readout = MuxReadout("readout", readout_cfg)
    if cfg.reset is not None:
        builder.emit(Reset("reset", cfg.reset, terminal=readout))
    builder.emit(readout, tag="herald")

    # Flip each qubit that its mask selects; I waits as long as Xπ.
    builder.fork("default", into=["mask_qubit1", "mask_qubit2"])
    for mask, flip in (
        ("mask_qubit1", Pulse("x180_qubit1", cfg.x180_qubit1)),
        ("mask_qubit2", Pulse("x180_qubit2", cfg.x180_qubit2)),
    ):
        with (
            builder.branch(by=mask, align_timeline=True, timeline=mask) as cases,
            cases.case(1),
        ):
            builder.emit(flip)
    builder.join("mask_qubit1", "mask_qubit2", into="default")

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


class LocalZHeraldedExp(Experiment[LocalZHeraldedResult, LocalZHeraldedCfg]):
    """Measure each qubit's phase per CZ, naming each state by herald XOR X mask."""

    # ADR-0093: classify during acquisition and persist the joint class counts.
    AXES_SPEC: ClassVar[GroupedAxesSpec[LocalZHeraldedResult, LocalZHeraldedCfg]] = (
        GroupedAxesSpec(
            variables=(
                VariableSpec(
                    variable="sums",
                    axes=(
                        VariableAxisSpec.generated_arange(
                            label="terminal_qubit2", unit=""
                        ),
                        VariableAxisSpec.generated_arange(
                            label="terminal_qubit1", unit=""
                        ),
                        VariableAxisSpec.generated_arange(
                            label="herald_qubit2", unit=""
                        ),
                        VariableAxisSpec.generated_arange(
                            label="herald_qubit1", unit=""
                        ),
                        VariableAxisSpec(
                            label="X mask (0=II, 1=IX, 2=XI, 3=XX)",
                            unit="",
                            values=(0, 1, 2, 3),
                            dtype=np.int64,
                        ),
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
                        label="Herald × terminal class counts",
                        unit="",
                        dtype=np.float64,
                    ),
                ),
            ),
            result_type=LocalZHeraldedResult,
            cfg_type=LocalZHeraldedCfg,
            # ADR-0063: Counts per X mask add an axis and two pulses.
            cfg_schema_version="4.0",
            tag="two_qubit/local_z_heralded",
            result_builder=restore_result,
        )
    )

    def run(
        self, config: LocalZHeraldedCfg, *, context: RunContext
    ) -> LocalZHeraldedResult:
        """Acquire reset if set → herald → X mask → Xπ/2 → n CZ → X/Y → readout.

        Each number of CZs is one program that scans the target, the projection and
        the four masks in hardware. Return unnormalized counts of the completed
        rounds.
        """
        # 1. Plan the axis and keep only the two qubits' tones.
        gate_counts = np.array(config.gate_count, dtype=np.int64)
        readout_cfg, _ = select_pair_tones(
            config.readout, None, config.qubit1_tone, config.qubit2_tone
        )
        confusions = qubit_confusions(
            config.readout, config.qubit1_tone, config.qubit2_tone
        )

        # 2. Show one curve per qubit, with the four states merged.
        draw = _start_live_view(
            context.plots, _title(corrected=confusions is not None), gate_counts
        )

        def update_view(sums: NDArray[np.float64]) -> None:
            points, _ = _measured(gate_counts, _by_mask(sums), confusions)
            draw(points)

        # 3. The number of CZs changes the sequence, so only that axis stays on the host.
        buffer = SignalBuffer(
            (len(gate_counts), 2, 2, 2, 2, 3, 3, 3, 3),
            dtype=np.float64,
            on_update=update_view,
        )
        # select_pair_tones put Qubit1 at position 0 and Qubit2 at 1.
        classes = [
            Classify(read, position)
            for read in ("herald", "terminal")
            for position in (0, 1)
        ]
        with Schedule(buffer, scope=context.scope) as sched:
            for gates, step in sched.scan("gate_count", config.gate_count):
                prog = _build_program(config, gates, readout_cfg, context.soccfg)
                run_acquire_reduced(
                    step,
                    prog,
                    context.soc,
                    reducer=shot_sums(prog, classes),
                    rounds=config.rounds,
                    options=RunOptions(),
                )
        return LocalZHeraldedResult(gate_counts, _by_mask(buffer.array))

    def analyze(
        self,
        source: RunRecord[LocalZHeraldedCfg, LocalZHeraldedResult],
        options: LocalZOptions,
        *,
        plots: Plots,
    ) -> LocalZAnalysis:
        """Fit each qubit's phase per CZ from all four prepared states.

        The states share one phase per CZ and keep their own contrast and starting
        phase. This assumes a conditional phase of 180° per CZ. Counts of any
        completed round are used. A qubit without a fit keeps its points and gives the
        reason. A missing cfg or mismatched count axes raise ValueError. Nothing is
        written back.
        """
        cfg, result = source.cfg, source.result
        if cfg is None:
            raise ValueError("Heralded Local Z analysis requires the saved cfg")
        if result.sums.shape != (2, 2, len(cfg.gate_count), 4, 3, 3, 3, 3):
            raise ValueError(
                "Heralded Local Z counts must be target × X/Y × n × 4 × 3 × 3 × 3 × 3"
            )
        confusions = (
            qubit_confusions(cfg.readout, cfg.qubit1_tone, cfg.qubit2_tone)
            if options.readout_correction
            else None
        )
        points, groups = _measured(result.gate_counts, result.sums, confusions)
        analysis = fit_corrections(result.gate_counts, points, groups)
        _draw_analysis(
            plots,
            _title(corrected=confusions is not None),
            result.gate_counts,
            points,
            analysis,
        )
        return analysis


def _by_mask(counts: NDArray[np.float64]) -> NDArray[np.float64]:
    """View acquired (N, 2, 2, 2, 2, ...) counts as target × X/Y × N × one mask axis."""
    n = counts.shape[0]
    return np.moveaxis(counts.reshape(n, 2, 2, 4, 3, 3, 3, 3), 0, 2)
