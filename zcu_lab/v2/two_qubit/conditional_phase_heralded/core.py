"""Conditional phase grouped by a herald and the X mask played after it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Annotated, ClassVar, Literal

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.ticker import MultipleLocator
from numpy.typing import NDArray
from qick import QickConfig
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
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    Pulse,
    Reset,
    SweepCfg,
    TimelineBuilder,
    TimelineProgramV2,
)
from zcu_tools.program.v2.modules import MuxReadout
from zcu_tools.program.v2.read_axes import product_sums

from zcu_lab.v2.support import live_errorbar

from .._conditional_phase import (
    MAX_DISTANCE_DEG,
    ConditionalPhaseAnalysis,
    ConditionalPhaseOptions,
    SpectatorProjections,
    closest_to_180,
    distance_from_180,
    frequency_text,
    phase_excess,
    wrapped_phase_plot_data,
)
from .._phase_persistence import phase_labber_variables
from .._readout import (
    HeraldedPairStats,
    PairCountsResult,
    heralded_fractions,
    merged_start_statistics,
    select_pair_tones,
)
from .config import ConditionalPhaseHeraldedCfg

_FIGURE_SIZE = (12, 9)
_CAP_SIZE = 2
_MARKER_SIZE = 4.5
# One color and marker per number of CZs. C0 and C3 are the distance and the result.
_TRAIN_STYLES = (
    ("C4", "o"),
    ("C5", "s"),
    ("C9", "^"),
    ("C1", "D"),
    ("C2", "v"),
    ("C6", "P"),
)


@dataclass(frozen=True)
class ConditionalPhaseHeraldedResult(PairCountsResult):
    """Unnormalized float64 counts (2, N, F, 4, C1, C2, C1, C2) and their scan axes.

    The first sums axis is the projection X/Y, then the N numbers of CZs, the F
    common CZ frequencies in MHz and the X mask played after the herald: II, IX, XI,
    XX on Qubit1, Qubit2. Then come herald Qubit1 and Qubit2, and terminal Qubit1
    and Qubit2, each with classes listed in stats.classes.
    Completed rounds accumulate without averaging and
    survive cancellation; unmeasured points stay NaN.
    """

    gate_counts: Annotated[NDArray[np.int64], DataMeta("CZ gate count")]
    frequencies: Annotated[
        NDArray[np.float64], DataMeta("Common CZ frequency", unit="MHz")
    ]
    stats: Annotated[
        HeraldedPairStats,
        DataMeta(
            "Class counts",
            dims=(
                "Projection",
                "CZ gate count",
                "Common CZ frequency",
                "X mask",
                "Herald Qubit1",
                "Herald Qubit2",
                "Terminal Qubit1",
                "Terminal Qubit2",
            ),
            unit="count",
        ),
    ]


def restore_result(
    data: GroupedLoadData[ConditionalPhaseHeraldedCfg],
) -> ConditionalPhaseHeraldedResult:
    """Restore summed counts and their scan axes from a native file.

    Files without counts or class labels raise ValueError. The loaded data is not
    changed and no raw IQ is reconstructed.
    """
    sums = data.variable("sums")
    return ConditionalPhaseHeraldedResult(
        gate_counts=sums.axes[6].astype(np.int64),
        frequencies=sums.axes[5].astype(np.float64),
        stats=HeraldedPairStats(
            sums.z, classes=data.run_values.readout_classes("stats.classes")
        ),
    )


def _measured(
    stats: HeraldedPairStats,
    target: Literal["qubit1", "qubit2"],
    *,
    correct: bool = True,
) -> SpectatorProjections:
    """Return the projections of all four states merged, with their shot covariance.

    stats is laid out as in ConditionalPhaseHeraldedResult. Each state before the
    first Xπ/2 is herald XOR mask; only g/e heralds count. A target that starts in e
    has both projections reversed, so all states show the phase of a start in g. The
    two target starts are weighted by their counts, and a start without shots adds
    nothing. Use the saved tables if usable and requested. Each spectator state
    needs shots of at least one target start; otherwise its point is NaN.
    """
    fractions, first, second = heralded_fractions(stats, correct=correct)
    weights = first if target == "qubit1" else second
    # Index of gg/ge/eg/ee by target start, then spectator state.
    states = np.arange(4).reshape(2, 2)
    if target == "qubit2":
        states = states.T
    signs = np.array([1.0, -1.0])
    scores = np.zeros((2, 4, *weights.shape))
    for spectator in range(2):
        for start in range(2):
            scores[spectator, states[start, spectator]] = signs[start] * weights
    counts, covariance = merged_start_statistics(stats, scores, correct=correct)
    # A missing target start contributes nothing to its spectator group.
    values = np.einsum(
        "qnfabij,ij,a->abqnf", fractions[..., states, :, :], weights, signs
    )
    totals = np.moveaxis(counts[..., states], (-2, -1), (0, 1))
    shots = totals.sum(axis=0)
    return SpectatorProjections(
        np.nansum(values * totals, axis=0) / np.where(shots > 0, shots, np.nan),
        covariance,
    )


def _title(target: str, *, corrected: bool) -> str:
    """Name the experiment as Run and Analyze both show it."""
    note = " · Readout corrected" if corrected else ""
    return f"Heralded conditional phase · Ramsey target {target.capitalize()}{note}"


def _build_program(
    cfg: ConditionalPhaseHeraldedCfg,
    gates: int,
    readout_cfg: MuxReadout.Cfg,
    soccfg: QickConfig,
) -> TimelineProgramV2:
    """Compile reset if set → herald → X mask → Xπ/2 → CZ gates → Xπ/2 → readout.

    The second Xπ/2 has the first one's phase for X and 90° more for Y. Projection,
    frequency and the masks II, IX, XI and XX are scanned in hardware. readout_cfg
    must hold only the two qubits' tones.
    """
    half_pi = cfg.target_half_pi()
    builder = TimelineBuilder(soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay)
    quadrature = builder.add_sweep(
        "quadrature", SweepCfg(start=0, stop=90, expts=2, step=90)
    )
    frequency = builder.add_sweep("frequency", cfg.frequency)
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

    builder.emit(Pulse("prepare_target", half_pi))
    cz_qubit1 = Pulse("cz_qubit1", cfg.gate.pulse_qubit1, freq=frequency)
    cz_qubit2 = Pulse("cz_qubit2", cfg.gate.pulse_qubit2, freq=frequency)
    for index in range(gates):
        lines = (f"drive_qubit1_{index}", f"drive_qubit2_{index}")
        builder.fork("default", into=list(lines))
        builder.emit(cz_qubit1, timeline=lines[0])
        builder.emit(cz_qubit2, timeline=lines[1])
        builder.join(*lines, into="default")
    builder.emit(Pulse("projection", half_pi, phase=half_pi.phase + quadrature))
    builder.emit(readout, tag="terminal")
    return builder.build()


def _train_style(index: int) -> tuple[str, str]:
    return _TRAIN_STYLES[index % len(_TRAIN_STYLES)]


def _format_excess_axis(ax: Axes, frequencies: NDArray[np.float64]) -> None:
    """Fix both ranges and mark 0, where every CZ adds exactly 180°."""
    margin = 0.01 * (frequencies[-1] - frequencies[0])
    ax.set_xlim(frequencies[0] - margin, frequencies[-1] + margin)
    ax.set_ylim(-190, 190)
    ax.yaxis.set_major_locator(MultipleLocator(45))
    ax.ticklabel_format(axis="x", useOffset=False)
    ax.axhline(0, color="0.35", ls="--", label="180° per CZ")


def _start_live_view(
    plots: Plots,
    title: str,
    gate_counts: NDArray[np.int64],
    frequencies: NDArray[np.float64],
) -> Callable[[SpectatorProjections], None]:
    """Show the empty Run figure and return the function that redraws its curves.

    Each number of CZs gets one curve of conditional phase minus 180° per CZ, with
    shot SEM. A curve stays empty until its first round. No fit is made. The
    returned function may be called from any thread.
    """
    fig, ax = plots.subplots(num="phase", figsize=_FIGURE_SIZE, layout="constrained")
    fig.suptitle(title, fontsize=15)
    _format_excess_axis(ax, frequencies)
    ax.set(
        xlabel="Common CZ drive frequency (MHz)",
        ylabel="Conditional phase − 180° × number of CZ (deg)",
    )
    styles = [_train_style(index) for index in range(len(gate_counts))]
    ax.set_prop_cycle(color=[to_hex(color) for color, _ in styles])
    curves = [
        live_errorbar(ax, label=f"{n} CZ", capsize=_CAP_SIZE, marker=marker)
        for n, (_, marker) in zip(gate_counts, styles, strict=True)
    ]
    ax.legend(loc="lower left")
    fig.show()

    @plots.on_plot_thread
    def draw(projections: SpectatorProjections) -> tuple[Artist, ...]:
        excess, sem = phase_excess(gate_counts, projections)
        return tuple(
            artist
            for curve, value, error in zip(curves, excess, sem, strict=True)
            for artist in curve.set(*wrapped_phase_plot_data(frequencies, value, error))
        )

    return draw


def _draw_analysis(
    plots: Plots,
    title: str,
    result: ConditionalPhaseHeraldedResult,
    excess: NDArray[np.float64],
    sem: NDArray[np.float64],
    answer: ConditionalPhaseAnalysis,
) -> None:
    """Draw the Run curves above their distance from 180° per CZ, and mark the result.

    excess and its shot SEM are (N, F) in degrees, as in the Run figure.
    """
    gate_counts, frequencies = result.gate_counts, result.frequencies
    fig, _ = plots.subplots(
        2,
        1,
        num="conditional_phase",
        sharex=True,
        figsize=_FIGURE_SIZE,
        layout="constrained",
        gridspec_kw={"height_ratios": (1.5, 1)},
    )
    top, bottom = fig.axes
    fig.suptitle(f"{title}\n{frequency_text(answer)}", fontsize=15)
    _format_excess_axis(top, frequencies)
    top.set_ylabel("Conditional phase\n− 180° × number of CZ (deg)")
    for index, n in enumerate(gate_counts):
        color, marker = _train_style(index)
        x, value, error = wrapped_phase_plot_data(
            frequencies, excess[index], sem[index]
        )
        top.errorbar(
            x,
            value,
            yerr=error,
            fmt=f"{marker}-",
            color=color,
            markersize=_MARKER_SIZE,
            linewidth=1.1,
            capsize=_CAP_SIZE,
            label=f"{n} CZ",
        )
    bottom.plot(
        frequencies,
        distance_from_180(excess),
        "o-",
        color="C0",
        markersize=_MARKER_SIZE,
        linewidth=1.1,
        label="RMS distance of all curves",
    )
    bottom.axhline(MAX_DISTANCE_DEG, color="0.35", ls=":", label="Limit for a result")
    bottom.set_ylim(bottom=0)
    bottom.set(
        xlabel="Common CZ drive frequency (MHz)",
        ylabel="Distance from\n180° per CZ (deg)",
    )
    if answer.frequency_mhz is not None and answer.distance_deg is not None:
        top.axvline(answer.frequency_mhz, color="C3", ls="--")
        bottom.axvline(
            answer.frequency_mhz, color="C3", ls="--", label="180° frequency"
        )
        # The distance between the scan points can be well below both neighbours.
        bottom.plot(
            answer.frequency_mhz, answer.distance_deg, "D", color="C3", clip_on=False
        )
    fig.legend(loc="outside lower center", ncols=4)


_NATIVE_V3: GroupedAxesSpec[
    ConditionalPhaseHeraldedResult, ConditionalPhaseHeraldedCfg
] = GroupedAxesSpec(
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
                    label="Common CZ frequency",
                    unit="Hz",
                    field_name="frequencies",
                    dtype=np.float64,
                    scale=1e6,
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
            ),
            z=VariableZSpec(
                field_name="stats.sums",
                label="Herald × terminal class counts",
                unit="",
                dtype=np.float64,
            ),
        ),
    ),
    result_type=ConditionalPhaseHeraldedResult,
    cfg_type=ConditionalPhaseHeraldedCfg,
    cfg_schema_version="7.1",
    tag="two_qubit/conditional_phase_heralded",
    result_builder=restore_result,
    run_values=(ReadoutClassesSpec(field_name="stats.classes"),),
)


class ConditionalPhaseHeraldedExp(
    Experiment[ConditionalPhaseHeraldedResult, ConditionalPhaseHeraldedCfg]
):
    """Compare the target's phase per CZ, naming each state by herald XOR X mask."""

    RUN_SPEC: ClassVar[
        RunSpec[ConditionalPhaseHeraldedResult, ConditionalPhaseHeraldedCfg]
    ] = RunSpec(
        tag="two_qubit/conditional_phase_heralded",
        result_type=ConditionalPhaseHeraldedResult,
        cfg_type=ConditionalPhaseHeraldedCfg,
        cfg_schema_version="7.1",
        native_v3=_NATIVE_V3,
        labber_builder=partial(phase_labber_variables, _NATIVE_V3),
    )

    def run(
        self, config: ConditionalPhaseHeraldedCfg, *, context: RunContext
    ) -> ConditionalPhaseHeraldedResult:
        """Acquire reset if set → herald → X mask → Xπ/2 → n CZ → X/Y → readout.

        Each number of CZs is one program that scans the projection, the frequency
        and the four masks in hardware. Return unnormalized counts of the completed
        rounds.
        """
        # 1. Plan the axes and keep only the two qubits' tones.
        frequencies = sweep2array(config.frequency)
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

        # 2. Show one curve per number of CZs, with the four states merged.
        draw = _start_live_view(
            context.plots,
            _title(config.target, corrected=can_correct_readout(empty)),
            gate_counts,
            frequencies,
        )

        def update_view(sums: NDArray[np.float64]) -> None:
            stats = HeraldedPairStats(_by_mask(sums), classes=reducer.classes)
            draw(_measured(stats, config.target))

        # 3. The number of CZs changes the sequence, so only that axis stays on the host.
        buffer = SignalBuffer(
            (len(gate_counts), 2, len(frequencies), 2, 2, *reducer.feature_shape),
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
        return ConditionalPhaseHeraldedResult(
            gate_counts,
            frequencies,
            HeraldedPairStats(_by_mask(buffer.array), classes=reducer.classes),
        )

    def analyze(
        self,
        source: RunRecord[ConditionalPhaseHeraldedCfg, ConditionalPhaseHeraldedResult],
        options: ConditionalPhaseOptions,
        *,
        plots: Plots,
    ) -> ConditionalPhaseAnalysis:
        """Find the frequency at which all numbers of CZs are closest to 180° per CZ.

        All four prepared states are merged into one curve per number of CZs. Counts
        of any completed round are used. If no frequency can be trusted, the figure
        keeps the points and gives the reason. A missing cfg or mismatched count axes raise ValueError. Nothing
        is written back.
        """
        cfg, result = source.cfg, source.result
        if cfg is None:
            raise ValueError(
                "Heralded conditional phase analysis requires the saved cfg"
            )
        points = (len(cfg.gate_count), cfg.frequency.expts)
        if result.stats.shape[:-4] != (2, *points, 4):
            raise ValueError(
                "Expected X/Y × n × frequency × X mask before the class axes"
            )
        correct = options.readout_correction
        excess, sem = phase_excess(
            result.gate_counts, _measured(result.stats, cfg.target, correct=correct)
        )
        answer = closest_to_180(result.gate_counts, result.frequencies, excess, sem)
        _draw_analysis(
            plots,
            _title(cfg.target, corrected=correct and can_correct_readout(result.stats)),
            result,
            excess,
            sem,
            answer,
        )
        return answer


def _by_mask(counts: NDArray[np.float64]) -> NDArray[np.float64]:
    """View acquired (N, 2, F, 2, 2, ...) counts as X/Y × N × F × one mask axis."""
    n, _, points = counts.shape[:3]
    merged = counts.reshape(n, 2, points, 4, *counts.shape[-4:])
    return np.moveaxis(merged, 0, 1)
