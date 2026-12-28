"""Local Z grouped by a herald and the X mask played after it."""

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
from .._readout import (
    HeraldedPairStats,
    PairCountsResult,
    heralded_fractions,
    merged_start_statistics,
    select_pair_tones,
)

_FIGURE_SIZE = (12, 9)
_CAP_SIZE = 3
_QUBIT_STYLES = (("Qubit1", "C0", "o"), ("Qubit2", "C1", "s"))


@dataclass(frozen=True)
class LocalZHeraldedResult(PairCountsResult):
    """Unnormalized float64 counts (2, 2, N, 4, C1, C2, C1, C2) and their N numbers of CZs.

    The first sums axis is the target Qubit1/Qubit2, then the projection X/Y, the
    number of CZs and the X mask played after the herald: II, IX, XI, XX on Qubit1,
    Qubit2. Then come herald Qubit1 and Qubit2, and terminal Qubit1 and Qubit2, each
    with classes listed in stats.classes.
    Completed rounds accumulate without averaging and survive
    cancellation; unmeasured points stay NaN.
    """

    gate_counts: Annotated[NDArray[np.int64], DataMeta("CZ gate count")]
    stats: Annotated[
        HeraldedPairStats,
        DataMeta(
            "Class counts",
            dims=(
                "Target",
                "Projection",
                "CZ gate count",
                "X mask",
                "Herald Qubit1",
                "Herald Qubit2",
                "Terminal Qubit1",
                "Terminal Qubit2",
            ),
            unit="count",
        ),
    ]


class LocalZHeraldedCfg(ConfigBase):
    """Optional reset, herald and X mask, then a Ramsey sequence on each qubit in turn.

    The herald and the final readout are the same module, whose post_delay is the
    wait before the mask. The tone indices address the full readout, of which only
    those two tones are played. Each needs a linear, circle or centroid3
    classifier. Reset takes ordinary modules, not a herald filter. The numbers of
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
            description="Enter the full mux module used for the herald and the final readout, with both qubits classified.",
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
        validate_classified_tones(self.readout, self.qubit1_tone, self.qubit2_tone)
        validate_sequence(
            self.gate,
            [self.x180_qubit1, self.x90_qubit1],
            [self.x180_qubit2, self.x90_qubit2],
            self.gate_count,
        )
        return self


def restore_result(data: GroupedLoadData[LocalZHeraldedCfg]) -> LocalZHeraldedResult:
    """Restore summed counts and their numbers of CZs from a native file.

    Files without counts or class labels raise ValueError. The loaded data is not
    changed and no raw IQ is reconstructed.
    """
    sums = data.variable("sums")
    return LocalZHeraldedResult(
        gate_counts=sums.axes[5].astype(np.int64),
        stats=HeraldedPairStats(
            sums.z, classes=data.run_values.readout_classes("stats.classes")
        ),
    )


def _measured(
    gate_counts: NDArray[np.int64],
    stats: HeraldedPairStats,
    *,
    correct: bool = True,
) -> tuple[QubitProjections, list[QubitProjections]]:
    """Return the projections of all four states merged, and of gg, ge, eg and ee.

    stats is laid out as in LocalZHeraldedResult. Each state before the first Xπ/2 is
    herald XOR mask; only g/e heralds count. Every state is turned into the phase of
    a target that started in g with the other qubit in g: a target start in e
    reverses X and Y, and an other qubit in e takes 180° per CZ, which reverses them
    after an odd number of CZs. The merged projections weight the states by their
    counts. Use the saved tables if usable and requested.
    """

    fractions, first, second = heralded_fractions(stats, correct=correct)
    corrected = correct and can_correct_readout(stats)
    odd = gate_counts % 2
    qubit1, qubit2 = np.divmod(
        np.arange(4), 2
    )  # Prepared gg, ge, eg, ee: 0 = g, 1 = e.
    merged_values, merged_variances, values, variances = [], [], [], []
    for index, (start, other) in enumerate(((qubit1, qubit2), (qubit2, qubit1))):
        s = HeraldedPairStats(stats.sums[index], classes=stats.classes)
        even_sign = 1 - 2 * start
        signs = np.stack(
            [even_sign, even_sign * (1 - 2 * other)]
        )  # Even or odd, state.

        # 1. Each state alone, for the fit.
        weights = first if index == 0 else second
        value = np.einsum("qnsij,ij,ns->sqn", fractions[index], weights, signs[odd])
        values.append(value)
        alone = np.einsum("ks,ij->ksij", np.eye(4), weights)

        # 2. Pool the signed projections, keeping the covariance between starts.
        together = np.einsum("ks,ij->ksij", signs, weights)
        shots, covariance = merged_start_statistics(
            s, np.concatenate((together, alone)), correct=corrected
        )
        # The first two scores pool even/odd CZs. The last four are individual starts.
        variances.append(np.einsum("qnss->sqn", covariance[..., 2:, 2:]))
        totals = np.moveaxis(shots, -1, 0)
        total = totals.sum(axis=0)
        merged_values.append(
            np.nansum(value * totals, axis=0) / np.where(total > 0, total, np.nan)
        )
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


_NATIVE_V3: GroupedAxesSpec[LocalZHeraldedResult, LocalZHeraldedCfg] = GroupedAxesSpec(
    variables=(
        VariableSpec(
            variable="sums",
            axes=(
                VariableAxisSpec.generated_arange(label="terminal_qubit2", unit=""),
                VariableAxisSpec.generated_arange(label="terminal_qubit1", unit=""),
                VariableAxisSpec.generated_arange(label="herald_qubit2", unit=""),
                VariableAxisSpec.generated_arange(label="herald_qubit1", unit=""),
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
                field_name="stats.sums",
                label="Herald × terminal class counts",
                unit="",
                dtype=np.float64,
            ),
        ),
    ),
    result_type=LocalZHeraldedResult,
    cfg_type=LocalZHeraldedCfg,
    cfg_schema_version="4.1",
    tag="two_qubit/local_z_heralded",
    result_builder=restore_result,
    run_values=(ReadoutClassesSpec(field_name="stats.classes"),),
)


class LocalZHeraldedExp(Experiment[LocalZHeraldedResult, LocalZHeraldedCfg]):
    """Measure each qubit's phase per CZ, naming each state by herald XOR X mask."""

    RUN_SPEC: ClassVar[RunSpec[LocalZHeraldedResult, LocalZHeraldedCfg]] = RunSpec(
        tag="two_qubit/local_z_heralded",
        result_type=LocalZHeraldedResult,
        cfg_type=LocalZHeraldedCfg,
        cfg_schema_version="4.1",
        native_v3=_NATIVE_V3,
        labber_builder=partial(phase_labber_variables, _NATIVE_V3),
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
        first_program = _build_program(
            config, config.gate_count[0], readout_cfg, context.soccfg
        )
        reducer = product_sums(first_program, HeraldedPairStats.axes)
        empty = HeraldedPairStats(
            np.empty((0, *reducer.feature_shape)), classes=reducer.classes
        )

        # 2. Show one curve per qubit, with the four states merged.
        draw = _start_live_view(
            context.plots, _title(corrected=can_correct_readout(empty)), gate_counts
        )

        def update_view(sums: NDArray[np.float64]) -> None:
            stats = HeraldedPairStats(_by_mask(sums), classes=reducer.classes)
            points, _ = _measured(gate_counts, stats)
            draw(points)

        # 3. The number of CZs changes the sequence, so only that axis stays on the host.
        buffer = SignalBuffer(
            (len(gate_counts), 2, 2, 2, 2, *reducer.feature_shape),
            dtype=np.float64,
            on_update=update_view,
        )
        with Schedule(buffer, scope=context.scope) as sched:
            for gates, step in sched.scan("gate_count", config.gate_count):
                if gates == config.gate_count[0]:
                    prog = first_program
                else:
                    prog = _build_program(config, gates, readout_cfg, context.soccfg)
                run_acquire_reduced(
                    step,
                    prog,
                    context.soc,
                    reducer=reducer,
                    rounds=config.rounds,
                    options=RunOptions(),
                )
        return LocalZHeraldedResult(
            gate_counts,
            HeraldedPairStats(_by_mask(buffer.array), classes=reducer.classes),
        )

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
        if result.stats.shape[:-4] != (2, 2, len(cfg.gate_count), 4):
            raise ValueError("Expected target × X/Y × n × X mask before the class axes")
        correct = options.readout_correction
        points, groups = _measured(result.gate_counts, result.stats, correct=correct)
        analysis = fit_corrections(result.gate_counts, points, groups)
        _draw_analysis(
            plots,
            _title(corrected=correct and can_correct_readout(result.stats)),
            result.gate_counts,
            points,
            analysis,
        )
        return analysis


def _by_mask(counts: NDArray[np.float64]) -> NDArray[np.float64]:
    """View acquired (N, 2, 2, 2, 2, ...) counts as target × X/Y × N × one mask axis."""
    n = counts.shape[0]
    return np.moveaxis(counts.reshape(n, 2, 2, 4, *counts.shape[-4:]), 0, 2)
