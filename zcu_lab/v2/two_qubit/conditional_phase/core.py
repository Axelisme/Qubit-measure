"""Find the common CZ frequency at which each CZ adds a conditional phase of 180°."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, ClassVar, Literal, Self

import numpy as np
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
from zcu_tools.experiment.v2.runtime import RunOptions, Schedule, SignalBuffer
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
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

from zcu_lab.v2.support.paired_counts import (
    Confusions,
    joint_covariance,
    joint_populations,
    qubit_confusions,
    validate_qubit_tones,
)
from zcu_lab.v2.support.paired_ramsey import CountQuadratures

from .._conditional_phase import (
    ConditionalPhaseAnalysis,
    ConditionalPhaseOptions,
    SpectatorProjections,
    analyze_phases,
    projection_weights,
    start_live_view,
    validate_scan,
)
from .._readout import MuxResetCfg, select_pair_tones


@dataclass(frozen=True)
class ConditionalPhaseResult:
    """Summed counts with branch × quadrature × n × frequency leading axes.

    Fixed spectator states [0,1] denote I/Xπ; quadratures [0,1] denote X/Y.
    sums is float64 with terminal Qubit1/Qubit2 g/e/other class axes, each length 3.
    Rounds add without averaging. Unmeasured points remain NaN.
    """

    gate_counts: NDArray[np.int64]
    frequencies: NDArray[np.float64]
    sums: NDArray[np.float64]


class ConditionalPhaseCfg(ConfigBase):
    """Optional reset, spectator I/Xπ, then a Ramsey sequence around n CZ gates.

    The scan replaces the frequency of both CZ pulses with one common value in MHz.
    The tone indices address the full readout, of which only those two tones are
    played. Qubit1/Qubit2 require circle classifiers with radii from GE Post. Only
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
    ] = Field(default_factory=lambda: [1, 2, 5], min_length=2)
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
        validate_qubit_tones(self.readout, self.qubit1_tone, self.qubit2_tone)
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

    Files without the sums variable raise ValueError. The loaded data is not
    changed and no raw IQ is reconstructed.
    """
    sums = data.variable("sums")
    return ConditionalPhaseResult(
        gate_counts=sums.axes[3].astype(np.int64),
        frequencies=sums.axes[2].astype(np.float64),
        sums=sums.z.astype(np.float64),
    )


def _measured(
    sums: NDArray[np.float64],
    confusions: Confusions | None,
    target: Literal["qubit1", "qubit2"],
) -> tuple[SpectatorProjections, CountQuadratures]:
    """Return the target's projections for the figure and for the slope fit.

    sums is laid out as in ConditionalPhaseResult. Undo readout errors unless
    confusions is None. An unmeasured point has zero shots in the fit, which then
    leaves it out.
    """
    weights = projection_weights(target)
    populations = joint_populations(sums, confusions)
    values = np.einsum("...ij,ij->...", populations.probabilities, weights)
    variances = joint_covariance(sums, confusions, weights[None])[..., 0, 0]
    # The two spectator branches come from different shots, so they are uncorrelated.
    covariance = np.einsum("aqnf,ab->qnfab", variances, np.eye(2))
    return (
        SpectatorProjections(values, covariance),
        CountQuadratures(values, variances, np.nan_to_num(populations.totals)),
    )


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


class ConditionalPhaseExp(Experiment[ConditionalPhaseResult, ConditionalPhaseCfg]):
    """Scan the common CZ frequency and compare the target's phase per CZ."""

    AXES_SPEC: ClassVar[
        GroupedAxesSpec[ConditionalPhaseResult, ConditionalPhaseCfg]
    ] = GroupedAxesSpec(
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
                    field_name="sums",
                    label="Joint class counts",
                    unit="",
                    dtype=np.float64,
                ),
            ),
        ),
        result_type=ConditionalPhaseResult,
        cfg_type=ConditionalPhaseCfg,
        # ADR-0063: A herald filter and unplayed pulses only widen the cfg.
        cfg_schema_version="9.1",
        tag="two_qubit/conditional_phase",
        result_builder=restore_result,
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
        confusions = qubit_confusions(
            config.readout, config.qubit1_tone, config.qubit2_tone
        )

        # 2. Show one curve per number of CZs.
        draw = start_live_view(
            context.plots,
            _title(config.target, corrected=confusions is not None),
            gate_counts,
            frequencies,
        )

        def update_view(sums: NDArray[np.float64]) -> None:
            projections, _ = _measured(
                np.moveaxis(sums, 0, 2), confusions, config.target
            )
            draw(projections)

        # 3. The number of CZs changes the sequence, so only that axis stays on the host.
        buffer = SignalBuffer(
            (len(gate_counts), 2, 2, len(frequencies), 3, 3),
            dtype=np.float64,
            on_update=update_view,
        )
        # select_pair_tones put Qubit1 at position 0 and Qubit2 at 1.
        classes = [Classify("terminal", 0), Classify("terminal", 1)]
        with Schedule(buffer, scope=context.scope) as sched:
            for gates, step in sched.scan("gate_count", config.gate_count):
                prog = _build_program(
                    config, gates, readout_cfg, reset_cfg, context.soccfg
                )
                step.run_acquire_summed(
                    prog,
                    context.soc,
                    reducer=shot_sums(prog, classes),
                    rounds=config.rounds,
                    options=RunOptions(),
                )
        return ConditionalPhaseResult(
            gate_counts, frequencies, np.moveaxis(buffer.array, 0, 2)
        )

    def analyze(
        self,
        source: RunRecord[ConditionalPhaseCfg, ConditionalPhaseResult],
        options: ConditionalPhaseOptions,
        *,
        plots: Plots,
    ) -> ConditionalPhaseAnalysis:
        """Fit the phase per CZ at each frequency and find where it is 180°.

        Counts of any completed round are used, so a stopped Run and a herald filter
        need no special handling. If there is no single crossing, the figure keeps
        the points and gives the reason. A missing cfg or mismatched count axes raise
        ValueError. Nothing is written back.
        """
        cfg, result = source.cfg, source.result
        if cfg is None:
            raise ValueError("Conditional phase analysis requires the saved cfg")
        points = (len(cfg.gate_count), cfg.frequency.expts)
        if result.sums.shape != (2, 2, *points, 3, 3):
            raise ValueError(
                "Conditional phase counts must be spectator × X/Y × n × frequency × 3 × 3"
            )
        confusions = (
            qubit_confusions(cfg.readout, cfg.qubit1_tone, cfg.qubit2_tone)
            if options.readout_correction
            else None
        )
        projections, group = _measured(result.sums, confusions, cfg.target)
        return analyze_phases(
            plots,
            _title(cfg.target, corrected=confusions is not None),
            result.gate_counts,
            result.frequencies,
            projections,
            [group],
        )
