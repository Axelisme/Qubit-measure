"""Conditional phase grouped by a herald and the X mask played after it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np
from numpy.typing import NDArray
from qick import QickConfig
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
    heralded_covariance,
    heralded_populations,
    qubit_confusions,
)
from zcu_lab.v2.support.paired_ramsey import CountQuadratures

from .._conditional_phase import (
    ConditionalPhaseAnalysis,
    ConditionalPhaseOptions,
    SpectatorProjections,
    analyze_phases,
    projection_weights,
    start_live_view,
)
from .._readout import select_pair_tones
from .config import ConditionalPhaseHeraldedCfg


@dataclass(frozen=True)
class ConditionalPhaseHeraldedResult:
    """Unnormalized float64 counts (2, N, F, 4, 3, 3, 3, 3) and their scan axes.

    The first sums axis is the projection X/Y, then the N numbers of CZs, the F
    common CZ frequencies in MHz and the X mask played after the herald: II, IX, XI,
    XX on Qubit1, Qubit2. Then come herald Qubit1 and Qubit2, and terminal Qubit1
    and Qubit2, each g/e/Other. Completed rounds accumulate without averaging and
    survive cancellation; unmeasured points stay NaN.
    """

    gate_counts: NDArray[np.int64]
    frequencies: NDArray[np.float64]
    sums: NDArray[np.float64]


def restore_result(
    data: GroupedLoadData[ConditionalPhaseHeraldedCfg],
) -> ConditionalPhaseHeraldedResult:
    """Restore summed counts and their scan axes from a native file.

    Files without the sums variable raise ValueError. The loaded data is not
    changed and no raw IQ is reconstructed.
    """
    sums = data.variable("sums")
    return ConditionalPhaseHeraldedResult(
        gate_counts=sums.axes[6].astype(np.int64),
        frequencies=sums.axes[5].astype(np.float64),
        sums=sums.z.astype(np.float64),
    )


def _measured(
    sums: NDArray[np.float64],
    confusions: Confusions | None,
    target: Literal["qubit1", "qubit2"],
) -> tuple[SpectatorProjections, tuple[CountQuadratures, CountQuadratures]]:
    """Return the projections of all four states merged, and of each target start.

    sums is laid out as in ConditionalPhaseHeraldedResult. Each state before the
    first Xπ/2 is herald XOR mask; herald Other is dropped. A target that starts in e
    has both projections reversed, so all states show the phase of a start in g. The
    merged projections weight the two target starts by their counts. Undo readout
    errors unless confusions is None. The two groups are the target starts g and e;
    an unmeasured point has zero shots there, which leaves it out of the slope fit.
    """
    populations = heralded_populations(sums, confusions)
    weights = projection_weights(target)
    # Index of gg/ge/eg/ee by target start, then spectator state.
    states = np.arange(4).reshape(2, 2)
    if target == "qubit2":
        states = states.T
    signs = np.array([1.0, -1.0])
    single = np.zeros((2, 2, 4, 3, 3))  # Target start, spectator, state, terminal.
    for start in range(2):
        for spectator in range(2):
            single[start, spectator, states[start, spectator]] = signs[start] * weights

    # 1. Each target start alone, for the slope fit.
    values = np.einsum("qnfsij,absij->abqnf", populations.probabilities, single)
    variances = heralded_covariance(sums, confusions, single.reshape(4, 4, 3, 3))
    variances = np.einsum("...kk->k...", variances).reshape(values.shape)
    totals = np.moveaxis(populations.totals[..., states], (-2, -1), (0, 1))

    # 2. Both target starts together, for the figure.
    merged = (values * totals).sum(axis=0) / totals.sum(axis=0)
    covariance = heralded_covariance(sums, confusions, single.sum(axis=0))
    return (
        SpectatorProjections(merged, covariance),
        (
            CountQuadratures(values[0], variances[0], np.nan_to_num(totals[0])),
            CountQuadratures(values[1], variances[1], np.nan_to_num(totals[1])),
        ),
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


class ConditionalPhaseHeraldedExp(
    Experiment[ConditionalPhaseHeraldedResult, ConditionalPhaseHeraldedCfg]
):
    """Compare the target's phase per CZ, naming each state by herald XOR X mask."""

    # ADR-0093: classify during acquisition and persist the joint class counts.
    AXES_SPEC: ClassVar[
        GroupedAxesSpec[ConditionalPhaseHeraldedResult, ConditionalPhaseHeraldedCfg]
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
                    field_name="sums",
                    label="Herald × terminal class counts",
                    unit="",
                    dtype=np.float64,
                ),
            ),
        ),
        result_type=ConditionalPhaseHeraldedResult,
        cfg_type=ConditionalPhaseHeraldedCfg,
        # ADR-0063: Counts per X mask replace the nominal spectator axis.
        cfg_schema_version="7.0",
        tag="two_qubit/conditional_phase_heralded",
        result_builder=restore_result,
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
        confusions = qubit_confusions(
            config.readout, config.qubit1_tone, config.qubit2_tone
        )

        # 2. Show one curve per number of CZs, with the four states merged.
        draw = start_live_view(
            context.plots,
            _title(config.target, corrected=confusions is not None),
            gate_counts,
            frequencies,
        )

        def update_view(sums: NDArray[np.float64]) -> None:
            projections, _ = _measured(_by_mask(sums), confusions, config.target)
            draw(projections)

        # 3. The number of CZs changes the sequence, so only that axis stays on the host.
        buffer = SignalBuffer(
            (len(gate_counts), 2, len(frequencies), 2, 2, 3, 3, 3, 3),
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
                step.run_acquire_summed(
                    prog,
                    context.soc,
                    reducer=shot_sums(prog, classes),
                    rounds=config.rounds,
                    options=RunOptions(),
                )
        return ConditionalPhaseHeraldedResult(
            gate_counts, frequencies, _by_mask(buffer.array)
        )

    def analyze(
        self,
        source: RunRecord[ConditionalPhaseHeraldedCfg, ConditionalPhaseHeraldedResult],
        options: ConditionalPhaseOptions,
        *,
        plots: Plots,
    ) -> ConditionalPhaseAnalysis:
        """Fit the phase per CZ at each frequency and find where it is 180°.

        All four prepared states enter the fit: for each spectator state, the target
        starts g and e share one phase per CZ. Counts of any completed round are
        used. If there is no single crossing, the figure keeps the points and gives
        the reason. A missing cfg or mismatched count axes raise ValueError. Nothing
        is written back.
        """
        cfg, result = source.cfg, source.result
        if cfg is None:
            raise ValueError(
                "Heralded conditional phase analysis requires the saved cfg"
            )
        points = (len(cfg.gate_count), cfg.frequency.expts)
        if result.sums.shape != (2, *points, 4, 3, 3, 3, 3):
            raise ValueError(
                "Heralded conditional phase counts must be "
                "X/Y × n × frequency × 4 × 3 × 3 × 3 × 3"
            )
        confusions = (
            qubit_confusions(cfg.readout, cfg.qubit1_tone, cfg.qubit2_tone)
            if options.readout_correction
            else None
        )
        projections, groups = _measured(result.sums, confusions, cfg.target)
        return analyze_phases(
            plots,
            _title(cfg.target, corrected=confusions is not None),
            result.gate_counts,
            result.frequencies,
            projections,
            groups,
        )


def _by_mask(counts: NDArray[np.float64]) -> NDArray[np.float64]:
    """View acquired (N, 2, F, 2, 2, ...) counts as X/Y × N × F × one mask axis."""
    n, _, points = counts.shape[:3]
    merged = counts.reshape(n, 2, points, 4, 3, 3, 3, 3)
    return np.moveaxis(merged, 0, 1)
