"""Find the common CZ frequency at which each CZ adds a conditional phase of 180°."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Annotated, ClassVar, Literal, Self

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.ticker import MultipleLocator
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
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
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

from .._conditional_phase import (
    MAX_DISTANCE_DEG,
    ConditionalPhaseAnalysis,
    ConditionalPhaseOptions,
    SpectatorProjections,
    closest_to_180,
    distance_from_180,
    frequency_text,
    phase_excess,
    validate_scan,
    wrapped_phase_plot_data,
)
from .._idle_ramsey import target_contrast
from .._phase_persistence import phase_labber_variables
from .._readout import MuxResetCfg, PairCountsResult, PairStats, select_pair_tones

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
class ConditionalPhaseResult(PairCountsResult):
    """Summed counts with branch × quadrature × n × frequency leading axes.

    Fixed spectator states [0,1] denote I/Xπ; quadratures [0,1] denote X/Y.
    stats holds float64 counts with one labelled terminal class axis per qubit.
    Rounds add without averaging. Unmeasured points remain NaN.
    """

    gate_counts: Annotated[NDArray[np.int64], DataMeta("CZ gate count")]
    frequencies: Annotated[
        NDArray[np.float64], DataMeta("Common CZ frequency", unit="MHz")
    ]
    stats: Annotated[
        PairStats,
        DataMeta(
            "Class counts",
            dims=(
                "Spectator preparation",
                "Projection",
                "CZ gate count",
                "Common CZ frequency",
                "Terminal Qubit1",
                "Terminal Qubit2",
            ),
            unit="count",
        ),
    ]


class ConditionalPhaseCfg(ConfigBase):
    """Optional reset, spectator I/Xπ, then a Ramsey sequence around n CZ gates.

    The scan replaces the frequency of both CZ pulses with one common value in MHz.
    The tone indices address the full readout, of which only those two tones are
    played. Both qubits need a linear, circle, or centroid3 classifier. Only
    the target's Xπ/2 and the spectator's Xπ are played, so the other two pulses may
    be None.
    """

    reset: Annotated[
        MuxResetCfg | None,
        FieldMeta(
            label="Reset",
            description="Select a preparation reset or herald filter before each shot; leave blank to omit it.",
        ),
    ] = None
    x180_qubit1: Annotated[
        Pulse.Cfg | None,
        FieldMeta(
            label="Qubit1 Xπ",
            description="Rabi-calibrated flip of Qubit1 when Qubit2 is the Ramsey target.",
        ),
    ] = None
    x180_qubit2: Annotated[
        Pulse.Cfg | None,
        FieldMeta(
            label="Qubit2 Xπ",
            description="Rabi-calibrated flip of Qubit2 when Qubit1 is the Ramsey target.",
        ),
    ] = None
    x90_qubit1: Annotated[
        Pulse.Cfg | None,
        FieldMeta(
            label="Qubit1 Xπ/2",
            description="Rabi-calibrated Ramsey pulse when Qubit1 is the target.",
        ),
    ] = None
    x90_qubit2: Annotated[
        Pulse.Cfg | None,
        FieldMeta(
            label="Qubit2 Xπ/2",
            description="Rabi-calibrated Ramsey pulse when Qubit2 is the target.",
        ),
    ] = None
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
    target: Annotated[
        Literal["qubit1", "qubit2"],
        FieldMeta(
            label="Ramsey target",
            description="Select the qubit that gets both Xπ/2 pulses; the other one is the spectator.",
        ),
    ] = "qubit1"
    gate_count: Annotated[
        list[Annotated[int, Field(strict=True, ge=1)]],
        FieldMeta(
            label="CZ gates per shot",
            unit="count",
            description="Enter the numbers of CZ gates to play between the Xπ/2 pulses.",
        ),
    ] = Field(default_factory=lambda: [1, 2, 4], min_length=2)
    frequency: Annotated[
        SweepCfg,
        FieldMeta(
            label="Common CZ drive frequency",
            unit="MHz",
            description="Enter the RF sweep that both CZ pulses follow.",
        ),
    ]
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter attempted shots per sweep point in one round.",
        ),
    ] = Field(gt=0)
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter how many times to repeat the scan of each number of CZs.",
        ),
    ] = Field(default=1, gt=0)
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
        """Require both tones, the pulses this target plays and a usable scan."""
        validate_classified_tones(self.readout, self.qubit1_tone, self.qubit2_tone)
        # A herald condition on a third tone cannot be read; report it before Run.
        select_pair_tones(self.readout, self.reset, self.qubit1_tone, self.qubit2_tone)
        half_pi, flip = self.played_pulses()
        spectator: Literal["qubit1", "qubit2"] = (
            "qubit2" if self.target == "qubit1" else "qubit1"
        )
        validate_scan(
            self.gate,
            ((self.target, half_pi), (spectator, flip)),
            half_pi,
            self.frequency,
            self.gate_count,
        )
        return self

    def played_pulses(self) -> tuple[Pulse.Cfg, Pulse.Cfg]:
        """Return the target's Xπ/2 and the spectator's Xπ.

        ValueError names the pulse if it is missing.
        """
        if self.target == "qubit1":
            names = ("Qubit1 Xπ/2", "Qubit2 Xπ")
            half_pi, flip = self.x90_qubit1, self.x180_qubit2
        else:
            names = ("Qubit2 Xπ/2", "Qubit1 Xπ")
            half_pi, flip = self.x90_qubit2, self.x180_qubit1
        if half_pi is None:
            raise ValueError(f"{names[0]} is missing")
        if flip is None:
            raise ValueError(f"{names[1]} is missing")
        return half_pi, flip


def restore_result(
    data: GroupedLoadData[ConditionalPhaseCfg],
) -> ConditionalPhaseResult:
    """Restore summed counts and their scan axes from a native file.

    Files without counts or their class labels raise ValueError. The loaded data is not
    changed and no raw IQ is reconstructed.
    """
    sums = data.variable("sums")
    classes = data.run_values.readout_classes("stats.classes")
    return ConditionalPhaseResult(
        gate_counts=sums.axes[3].astype(np.int64),
        frequencies=sums.axes[2].astype(np.float64),
        stats=PairStats(sums.z, classes=classes),
    )


def _measured(
    stats: PairStats,
    target: Literal["qubit1", "qubit2"],
    *,
    correct: bool = True,
) -> SpectatorProjections:
    """Return the target's contrast and shot covariance for the two spectator states."""
    values, sem, _ = target_contrast(stats, target, correct=correct)
    # The two spectator branches come from different shots, so they are uncorrelated.
    covariance = np.einsum("aqnf,ab->qnfab", sem**2, np.eye(2))
    return SpectatorProjections(values, covariance)


def _title(target: str, *, corrected: bool) -> str:
    """Name the experiment as Run and Analyze both show it."""
    note = " · Readout corrected" if corrected else ""
    return f"Conditional phase · Ramsey target {target.capitalize()}{note}"


def _build_program(
    cfg: ConditionalPhaseCfg,
    gates: int,
    readout_cfg: MuxReadout.Cfg,
    reset_cfg: MuxResetCfg | None,
    soccfg: QickConfig,
) -> TimelineProgramV2:
    """Compile reset if set → spectator I/Xπ → Xπ/2 → CZ gates → Xπ/2 → readout.

    The second Xπ/2 has the first one's phase for X and 90° more for Y. Spectator,
    projection and frequency are scanned in hardware. readout_cfg and reset_cfg must
    hold only the two qubits' tones.
    """
    half_pi, flip = cfg.played_pulses()
    builder = TimelineBuilder(soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay)
    builder.add_loop("spectator_states", 2)  # 0 = I, 1 = Xπ
    quadrature = builder.add_sweep(
        "quadrature", SweepCfg(start=0, stop=90, expts=2, step=90)
    )
    frequency = builder.add_sweep("frequency", cfg.frequency)
    readout = MuxReadout("readout", readout_cfg)
    if reset_cfg is not None:
        builder.emit(Reset("reset", reset_cfg, terminal=readout))
    with (
        builder.branch(by="spectator_states", align_timeline=True) as cases,
        cases.case(1),
    ):
        builder.emit(Pulse("spectator_x180", flip))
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
    result: ConditionalPhaseResult,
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


_NATIVE_V3: GroupedAxesSpec[ConditionalPhaseResult, ConditionalPhaseCfg] = (
    GroupedAxesSpec(
        variables=(
            VariableSpec(
                variable="sums",
                axes=(
                    VariableAxisSpec.generated_arange(label="terminal_qubit2", unit=""),
                    VariableAxisSpec.generated_arange(label="terminal_qubit1", unit=""),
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
                    VariableAxisSpec(
                        label="Spectator I or Xπ",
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
        result_type=ConditionalPhaseResult,
        cfg_type=ConditionalPhaseCfg,
        cfg_schema_version="9.2",
        tag="two_qubit/conditional_phase",
        result_builder=restore_result,
    )
)


class ConditionalPhaseExp(Experiment[ConditionalPhaseResult, ConditionalPhaseCfg]):
    """Scan the common CZ frequency and compare the target's phase per CZ."""

    RUN_SPEC: ClassVar[RunSpec[ConditionalPhaseResult, ConditionalPhaseCfg]] = RunSpec(
        tag="two_qubit/conditional_phase",
        result_type=ConditionalPhaseResult,
        cfg_type=ConditionalPhaseCfg,
        cfg_schema_version="9.2",
        native_v3=_NATIVE_V3,
        labber_builder=partial(phase_labber_variables, _NATIVE_V3),
    )

    def run(
        self, config: ConditionalPhaseCfg, *, context: RunContext
    ) -> ConditionalPhaseResult:
        """Acquire reset if set → spectator I/Xπ → Xπ/2 → n CZ → X/Y → readout.

        Each number of CZs is one program that scans the spectator, the projection
        and the frequency in hardware. Return unnormalized counts of the completed
        rounds.
        """
        # 1. Plan the axes and keep only the two qubits' tones.
        frequencies = sweep2array(config.frequency)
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

        # 2. Show one curve per number of CZs.
        draw = _start_live_view(
            context.plots,
            _title(config.target, corrected=corrected),
            gate_counts,
            frequencies,
        )

        def update_view(sums: NDArray[np.float64]) -> None:
            stats = PairStats(np.moveaxis(sums, 0, 2), classes=reducer.classes)
            draw(_measured(stats, config.target))

        # 3. The number of CZs changes the sequence, so only that axis stays on the host.
        buffer = SignalBuffer(
            (len(gate_counts), 2, 2, len(frequencies), *reducer.feature_shape),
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
        return ConditionalPhaseResult(
            gate_counts,
            frequencies,
            PairStats(np.moveaxis(buffer.array, 0, 2), classes=reducer.classes),
        )

    def analyze(
        self,
        source: RunRecord[ConditionalPhaseCfg, ConditionalPhaseResult],
        options: ConditionalPhaseOptions,
        *,
        plots: Plots,
    ) -> ConditionalPhaseAnalysis:
        """Find the frequency at which all numbers of CZs are closest to 180° per CZ.

        Counts of any completed round are used, so a stopped Run and a herald filter
        need no special handling. If no frequency can be trusted, the figure keeps
        the points and gives the reason. A missing cfg or mismatched count axes raise
        ValueError. Nothing is written back.
        """
        cfg, result = source.cfg, source.result
        if cfg is None:
            raise ValueError("Conditional phase analysis requires the saved cfg")
        points = (len(cfg.gate_count), cfg.frequency.expts)
        if result.stats.shape[:-2] != (2, 2, *points):
            raise ValueError(
                "Conditional phase counts must be spectator × X/Y × n × frequency before the class axes"
            )
        corrected = options.readout_correction and can_correct_readout(result.stats)
        excess, sem = phase_excess(
            result.gate_counts,
            _measured(result.stats, cfg.target, correct=options.readout_correction),
        )
        answer = closest_to_180(result.gate_counts, result.frequencies, excess, sem)
        _draw_analysis(
            plots,
            _title(cfg.target, corrected=corrected),
            result,
            excess,
            sem,
            answer,
        )
        return answer
