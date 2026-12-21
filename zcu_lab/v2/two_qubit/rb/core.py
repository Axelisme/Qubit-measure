"""Paired two-qubit RB with acquisition-side classification and round reduction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import model_validator
from qick import QickConfig
from zcu_tools.analysis.failure import AnalysisFailed
from zcu_tools.analysis.fitting import FitQuality, IRBFitResult, analyze_irb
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
from zcu_tools.experiment.v2.runtime import Schedule, SignalBuffer
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    Classify,
    Reset,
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
)
from zcu_lab.v2.support.paired_rb_analysis import RBEstimate, RBOptions, rb_estimate
from zcu_lab.v2.support.paired_rb_inputs import RBInputs
from zcu_lab.v2.support.paired_rb_scheduling import (
    compile_depth_sweep,
    emit_depth_sweep,
)
from zcu_lab.v2.support.paired_rb_sequence import RBArm, make_rb_arms

from .._rb import ArmDecay, SequenceReturns, draw_analysis, start_live_view
from .._readout import MuxResetCfg, select_pair_tones

_RETURN_LABEL = "Return probability P(g,g)"


@dataclass(frozen=True)
class RBResult:
    """Float64 class counts with axes (seed, arm, depth, Qubit1, Qubit2).

    depths counts random Cliffords; seeds retains exact random.Random identities.
    The fixed arm axis [0,1] means reference/CZ-interleaved. sums ends in (3,3),
    ordered g/e/other on each role. Counts include only kept shots from finished
    rounds. A measured cell with no kept shots is all zero; an unacquired cell
    stays NaN.
    """

    depths: NDArray[np.int64]
    seeds: NDArray[np.int64]
    sums: NDArray[np.float64]


@dataclass(frozen=True)
class RBAnalysis:
    """CZ error of paired RB, with the fit quality of the reference and interleaved arm.

    Without a fit, estimate and fit_quality are None and reason says why.
    """

    estimate: RBEstimate | None
    fit_quality: tuple[FitQuality, FitQuality] | None
    reason: str | None


class RBCfg(RBInputs[MuxResetCfg]):
    """Optional reset → random Cliffords and their recovery → terminal read.

    Use None for no reset, an ordinary reset to prepare every shot, or
    reset/mux_herald with the terminal readout settings to retain matching shots.
    See RBInputs for acquisition and scan fields.
    """

    @model_validator(mode="after")
    def validate_herald_tones(self) -> Self:
        """Report a herald condition on a third tone, which is not read, before Run."""
        select_pair_tones(self.readout, self.reset, self.qubit1_tone, self.qubit2_tone)
        return self


def restore_result(data: GroupedLoadData[RBCfg]) -> RBResult:
    """Restore counts on (seed, arm, depth, Qubit1, Qubit2) from saved arrays.

    data supplies the grouped sums variable and its persisted scan axes. Return
    this experiment's Result with float64 class counts and its original axis
    ordering. Missing variables and invalid data propagate load errors. Do not
    mutate the loaded data, acquire or draw; no raw-IQ reconstruction is attempted.
    """
    sums = data.variable("sums")
    return RBResult(
        depths=sums.axes[2].astype(np.int64),
        seeds=sums.axes[4].astype(np.int64),
        sums=sums.z.astype(np.float64),
    )


def _build_program(
    cfg: RBCfg,
    arm: RBArm,
    readout_cfg: MuxReadout.Cfg,
    reset_cfg: MuxResetCfg | None,
    soccfg: QickConfig,
) -> TimelineProgramV2:
    """Compile reset if set → one sequence at every depth on board → readout.

    readout_cfg and reset_cfg must hold only the two qubits' tones. Raise ValueError
    with the board limit if the program exceeds PMEM capacity.
    """
    builder = TimelineBuilder(soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay)
    readout = MuxReadout("readout", readout_cfg)
    if reset_cfg is not None:
        builder.emit(Reset("reset", reset_cfg, terminal=readout))
    emit_depth_sweep(
        builder,
        arm,
        x90=(cfg.x90_qubit1, cfg.x90_qubit2),
        x180=(cfg.x180_qubit1, cfg.x180_qubit2),
        gate=cfg.gate,
    )
    builder.emit(readout, tag="terminal")
    return compile_depth_sweep(builder, arm)


def _returns(
    sums: NDArray[np.float64], confusions: Confusions | None
) -> SequenceReturns:
    """Return P(g,g) of each sequence from counts laid out as in RBResult.

    Undo readout errors unless confusions is None.
    """
    both_g = np.zeros((1, 3, 3))
    both_g[0, 0, 0] = 1
    return SequenceReturns(
        joint_populations(sums, confusions).probabilities[..., 0, 0],
        joint_covariance(sums, confusions, both_g)[..., 0, 0],
    )


def _title(*, corrected: bool) -> str:
    """Name the experiment as Run and Analyze both show it."""
    return "Two-qubit RB" + (" · Readout corrected" if corrected else "")


def _estimate(fit: IRBFitResult) -> RBEstimate:
    """Convert the single-qubit (d=2) numbers of analyze_irb to two qubits."""
    summary = fit.summary
    # Both errors are linear in the same decay ratio, so the interval only rescales.
    return rb_estimate(
        summary.p_reference,
        summary.p_interleaved,
        error_ci=(
            1.5 * (1 - summary.fidelity_ci_high),
            1.5 * (1 - summary.fidelity_ci_low),
        ),
        n_paired_seeds=summary.n_paired_seeds,
        bootstrap_successes=summary.bootstrap_successes,
    )


def _decays(
    fit: IRBFitResult, values: NDArray[np.float64]
) -> tuple[ArmDecay, ArmDecay]:
    """Return both arms' fitted curves in the units of values, (seed, arm, depth)."""
    # analyze_irb reverses the signal if the reference return rises with depth.
    complete = np.isfinite(values).all(axis=(1, 2))
    sign = float(np.sign(np.sum(fit.mean_signals * values[complete].mean(axis=0))))
    reference, interleaved = (
        ArmDecay(
            amplitude=sign * float(amplitude),
            p=float(np.exp(-1 / decay_time)),
            offset=sign * float(offset),
        )
        for offset, amplitude, decay_time in (arm.params for arm in fit.arm_fits)
    )
    return reference, interleaved


class RBExp(Experiment[RBResult, RBCfg]):
    """Compare random Clifford sequences without and with an added CZ."""

    AXES_SPEC: ClassVar[GroupedAxesSpec[RBResult, RBCfg]] = GroupedAxesSpec(
        variables=(
            VariableSpec(
                variable="sums",
                axes=(
                    VariableAxisSpec.generated_arange(label="terminal_qubit2", unit=""),
                    VariableAxisSpec.generated_arange(label="terminal_qubit1", unit=""),
                    VariableAxisSpec(
                        label="Clifford depth",
                        unit="",
                        field_name="depths",
                        dtype=np.int64,
                    ),
                    VariableAxisSpec(
                        label="Arm", unit="", values=(0, 1), dtype=np.int64
                    ),
                    VariableAxisSpec(
                        label="Seed", unit="", field_name="seeds", dtype=np.int64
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
        result_type=RBResult,
        cfg_type=RBCfg,
        # ADR-0063: Replacing drive and phase_pair with gate requires a new cfg major.
        cfg_schema_version="9.0",
        tag="two_qubit/rb",
        result_builder=restore_result,
    )

    Options = RBOptions

    def run(self, config: RBCfg, *, context: RunContext) -> RBResult:
        """Acquire reset if set → each sequence with both arms → readout.

        Every sequence and arm is one program that scans the depths in hardware. All
        programs are compiled before the first shot. Return unnormalized counts of the
        completed rounds.
        """
        # 1. Plan the axes and keep only the two qubits' tones.
        depths = np.array(config.depth, dtype=np.int64)
        readout_cfg, reset_cfg = select_pair_tones(
            config.readout, config.reset, config.qubit1_tone, config.qubit2_tone
        )
        confusions = qubit_confusions(
            config.readout, config.qubit1_tone, config.qubit2_tone
        )

        # 2. Show both arms: each sequence and their mean.
        draw = start_live_view(
            context.plots,
            _title(corrected=confusions is not None),
            _RETURN_LABEL,
            depths,
        )

        def update_view(sums: NDArray[np.float64]) -> None:
            draw(_returns(sums, confusions))

        # 3. Compile all sequences, so a program that does not fit stops Run early.
        programs = [
            [
                _build_program(config, arm, readout_cfg, reset_cfg, context.soccfg)
                for arm in make_rb_arms(seed, config.depth)
            ]
            for seed in config.seed
        ]

        # 4. The sequence and the arm change the program, so they stay on the host.
        buffer = SignalBuffer(
            (len(config.seed), 2, len(depths), 3, 3),
            dtype=np.float64,
            on_update=update_view,
        )
        # select_pair_tones put Qubit1 at position 0 and Qubit2 at 1.
        classes = [Classify("terminal", 0), Classify("terminal", 1)]
        with Schedule(buffer, scope=context.scope) as sched:
            for seed_programs, seed_step in sched.scan("seed", programs):
                for program, arm_step in seed_step.scan("arm", seed_programs):
                    arm_step.run_acquire_summed(
                        program,
                        context.soc,
                        reducer=shot_sums(program, classes),
                        rounds=config.rounds,
                    )
        buffer.trigger_update(flush=True)
        return RBResult(depths, np.array(config.seed, dtype=np.int64), buffer.array)

    def analyze(
        self,
        source: RunRecord[RBCfg, RBResult],
        options: RBOptions,
        *,
        plots: Plots,
    ) -> RBAnalysis:
        """Fit both decays and draw them with the CZ fidelity and its interval.

        The fit weights sequences equally and uses those measured at every depth in both
        arms. The interval draws whole sequences again, both arms and all depths
        together. If the fit fails, the points stay and reason says why. A missing cfg
        or mismatched count axes raise ValueError. Nothing is written back.
        """
        cfg, result = source.cfg, source.result
        if cfg is None:
            raise ValueError("Two-qubit RB analysis requires the saved cfg")
        if result.sums.shape != (len(cfg.seed), 2, len(cfg.depth), 3, 3):
            raise ValueError("Two-qubit RB counts must be seed × arm × depth × 3 × 3")
        confusions = (
            qubit_confusions(cfg.readout, cfg.qubit1_tone, cfg.qubit2_tone)
            if options.readout_correction
            else None
        )
        returns = _returns(result.sums, confusions)
        try:
            fit = analyze_irb(
                result.depths,
                returns.values.astype(np.complex128),
                bootstrap_samples=options.bootstrap_samples,
                bootstrap_seed=options.bootstrap_seed,
            )
        except (AnalysisFailed, ValueError, RuntimeError) as exc:
            # Keep the measured points on the figure when the model cannot be fitted.
            analysis = RBAnalysis(None, None, str(exc))
            shown = str(exc)
        else:
            reference, interleaved = (arm.quality for arm in fit.arm_fits)
            estimate = _estimate(fit)
            analysis = RBAnalysis(estimate, (reference, interleaved), None)
            shown = (estimate, _decays(fit, returns.values))
        draw_analysis(
            plots,
            _title(corrected=confusions is not None),
            _RETURN_LABEL,
            result.depths,
            returns,
            shown,
        )
        return analysis
