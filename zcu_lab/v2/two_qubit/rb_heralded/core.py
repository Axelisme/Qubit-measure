"""Paired RB from four starting states named by a herald and the X mask after it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from textwrap import fill
from typing import Annotated, ClassVar, TypeAlias

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from numpy.typing import NDArray
from pydantic import Field
from qick import QickConfig
from zcu_tools.analysis.fitting import (
    FitQuality,
    RBJointDecayFit,
    compute_fit_quality,
    decay_time_bounds,
    fit_joint_decay,
    seed_statistics,
)
from zcu_tools.cfg_model import FieldMeta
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
    Pulse,
    Reset,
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
)
from zcu_lab.v2.support.paired_rb_analysis import (
    RBEstimate,
    RBOptions,
    cz_error,
    rb_estimate,
)
from zcu_lab.v2.support.paired_rb_inputs import RBInputs
from zcu_lab.v2.support.paired_rb_scheduling import (
    compile_depth_sweep,
    emit_depth_sweep,
)
from zcu_lab.v2.support.paired_rb_sequence import RBArm, make_rb_arms

from .._rb import ArmDecay, SequenceReturns, mean_returns
from .._readout import select_pair_tones

_RETURN_LABEL = "Return probability to the starting state"
_FIGURE_SIZE = (12, 9)
_CAP_SIZE = 3
_ARM_STYLES = (("Reference", "C0", "o"), ("CZ interleaved", "C3", "s"))

RepsPerMask: TypeAlias = Annotated[
    int,
    FieldMeta(
        label="Reps",
        unit="count",
        description="Enter the shots per depth and X mask in each acquisition round.",
    ),
    Field(gt=0),
]


@dataclass(frozen=True)
class RBHeraldedResult:
    """Raw float64 sums (seed, arm, depth, 4, 3, 3, 3, 3), NaN when unacquired.

    depths counts random Cliffords, seeds stores RNG identities, and arm 0/1 is
    reference/CZ-interleaved. The next axis is the X mask played after the herald: II,
    IX, XI, XX on Qubit1, Qubit2. Then come herald Qubit1 and Qubit2, and terminal
    Qubit1 and Qubit2, each g/e/Other. All herald outcomes from finished rounds are
    kept; counts are not normalized or filtered.
    """

    depths: NDArray[np.int64]
    seeds: NDArray[np.int64]
    sums: NDArray[np.float64]


@dataclass(frozen=True)
class RBHeraldedAnalysis:
    """CZ error from the decays that four starting states share, one per arm.

    fit_quality has eight entries in gg, ge, eg, ee order, each reference then
    interleaved. Its decay_time and relative error are the same for all four states of
    an arm. Without a fit and interval, estimate and fit_quality are None and reason
    says why.
    """

    estimate: RBEstimate | None
    fit_quality: tuple[FitQuality, ...] | None
    reason: str | None


class RBHeraldedCfg(RBInputs[Reset.Cfg]):
    """Optional reset → herald → X mask → random Cliffords and recovery → readout.

    The herald and the final readout are the same module, whose post_delay is the wait
    before the mask. Reset takes ordinary modules, not a herald filter. See RBInputs for
    the other fields.
    """

    reps: RepsPerMask


def restore_result(data: GroupedLoadData[RBHeraldedCfg]) -> RBHeraldedResult:
    """Restore summed counts with their depths and seeds from a native file.

    Files without the sums variable raise ValueError. The loaded data is not changed
    and no raw IQ is reconstructed.
    """
    sums = data.variable("sums")
    return RBHeraldedResult(
        depths=sums.axes[5].astype(np.int64),
        seeds=sums.axes[7].astype(np.int64),
        sums=sums.z.astype(np.float64),
    )


@dataclass(frozen=True)
class _StateReturns:
    """Return of each starting state gg, ge, eg, ee alone: (state, seed, arm, depth).

    errors are the positive standard errors for the fit. totals are the shots, after
    readout correction if any, that each return was divided by. Missing points are NaN.
    """

    values: NDArray[np.float64]
    errors: NDArray[np.float64]
    totals: NDArray[np.float64]


def _returns(
    sums: NDArray[np.float64], confusions: Confusions | None
) -> tuple[SequenceReturns, _StateReturns]:
    """Return how often shots end in their starting state, merged and per state.

    sums is laid out as in RBHeraldedResult. The starting state is herald XOR mask;
    herald Other is dropped and terminal Other counts as not returned. The merged return
    weights the states by their shots and skips states without any. Undo readout errors
    unless confusions is None.
    """
    same = np.zeros((4, 3, 3))  # Starting state, then the terminal outcome equal to it.
    states = np.arange(4)
    same[states, states // 2, states % 2] = 1
    populations = heralded_populations(sums, confusions)
    values = np.einsum("...sij,sij->...s", populations.probabilities, same)
    totals = np.where(populations.totals > 0, populations.totals, np.nan)

    # Quantity k is state k alone; the last one merges all four.
    alone = np.einsum("ks,sij->ksij", np.eye(4), same)
    covariance = heralded_covariance(
        sums, confusions, np.concatenate((alone, same[None]))
    )
    variances = np.einsum("...kk->...k", covariance)
    # Half a shot is the least error, so a return of exactly 0 or 1 keeps a finite weight.
    errors = np.maximum(np.sqrt(variances[..., :4]), 0.5 / totals)

    returned = np.nansum(values * totals, axis=-1)
    shots = populations.totals.sum(axis=-1)
    merged = SequenceReturns(
        returned / np.where(shots > 0, shots, np.nan), variances[..., 4]
    )
    per_state = _StateReturns(
        *(np.moveaxis(array, -1, 0) for array in (values, errors, totals))
    )
    return merged, per_state


def _title(*, corrected: bool) -> str:
    """Name the experiment as Run and Analyze both show it."""
    return "Heralded two-qubit RB" + (" · Readout corrected" if corrected else "")


def _fit_states(
    depths: NDArray[np.int64], states: _StateReturns, options: RBOptions
) -> tuple[RBEstimate, tuple[FitQuality, ...], tuple[ArmDecay, ArmDecay]]:
    """Fit one decay per arm to all four states and bootstrap whole sequences.

    Each state keeps its own amplitude and offset in each arm. A sequence is used if
    every state has shots at every depth in both arms; drawing it again takes both arms,
    all depths and all states together. The returned decays are those of the merged
    return. Too few depths or sequences, a failed fit, or fewer than 90% valid
    resamples raises ValueError or RuntimeError.
    """
    complete = np.isfinite(states.errors).all(axis=(0, 2, 3))
    values, errors = states.values[:, complete], states.errors[:, complete]
    count = int(complete.sum())
    if len(depths) < 4 or count < 2:
        raise ValueError(
            "Need four depths, and two seeds with shots from all four starting states"
            " in both arms"
        )

    def fit_seeds(seeds: NDArray[np.int64]) -> RBJointDecayFit:
        statistics = [
            seed_statistics(value[seeds], error[seeds])
            for value, error in zip(values, errors, strict=True)
        ]
        return fit_joint_decay(
            depths,
            np.array([item.means for item in statistics]),
            np.array([item.errors for item in statistics]),
        )

    # 1. The decays, and their scatter if other sequences had been drawn.
    fit = fit_seeds(np.arange(count))
    p_reference, p_interleaved = fit.fit.values["p_0"], fit.fit.values["p_1"]
    rng = np.random.default_rng(options.bootstrap_seed)
    resampled = []
    for _ in range(options.bootstrap_samples):
        try:
            draw = fit_seeds(rng.integers(0, count, count)).fit.values
        except (ValueError, RuntimeError):
            continue  # The success count reports a failed resample.
        resampled.append(cz_error(draw["p_0"], draw["p_1"]))
    if len(resampled) < 0.9 * options.bootstrap_samples:
        raise ValueError(
            f"Unstable bootstrap: {len(resampled)}/{options.bootstrap_samples} valid fits"
        )
    low, high = np.quantile(resampled, [0.025, 0.975])
    estimate = rb_estimate(
        p_reference,
        p_interleaved,
        error_ci=(float(low), float(high)),
        n_paired_seeds=count,
        bootstrap_successes=len(resampled),
    )

    # 2. How well each state follows its curve.
    means = values.mean(axis=1)
    times = [fit.decay_time_and_variance(arm) for arm in range(2)]
    quality = tuple(
        compute_fit_quality(
            means[state, arm],
            fit.curves[state, arm],
            {"decay_time": time},
            np.array([[variance]]),
            decay_bounds=decay_time_bounds(depths.astype(np.float64)),
        )
        for state in range(4)
        for arm, (time, variance) in enumerate(times)
    )

    # 3. The merged curve: the states' curves weighted by their shots, with the same p.
    shots = states.totals[:, complete].sum(axis=(1, 3))  # State, arm.
    fractions = shots / shots.sum(axis=0)
    reference, interleaved = (
        ArmDecay(
            amplitude=sum(
                fractions[state, arm] * fit.fit.values[f"A_{state}_{arm}"]
                for state in range(4)
            ),
            p=p,
            offset=sum(
                fractions[state, arm] * fit.fit.values[f"B_{state}_{arm}"]
                for state in range(4)
            ),
        )
        for arm, p in enumerate((p_reference, p_interleaved))
    )
    return estimate, quality, (reference, interleaved)


def _build_program(
    cfg: RBHeraldedCfg, arm: RBArm, readout_cfg: MuxReadout.Cfg, soccfg: QickConfig
) -> TimelineProgramV2:
    """Compile reset if set → herald → X mask → one sequence → readout.

    The masks II, IX, XI and XX and the depths are scanned in hardware. readout_cfg must
    hold only the two qubits' tones. Raise ValueError with the board limit if the
    program exceeds PMEM capacity.
    """
    builder = TimelineBuilder(soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay)
    builder.add_loop("mask_qubit1", 2)  # 0 = I, 1 = Xπ
    builder.add_loop("mask_qubit2", 2)  # 0 = I, 1 = Xπ
    readout = MuxReadout("readout", readout_cfg)
    if cfg.reset is not None:
        builder.emit(Reset("reset", cfg.reset, terminal=readout))
    builder.emit(readout, tag="herald")

    # Flip each qubit that its mask selects; I waits as long as Xπ.
    builder.fork("default", into=["mask_qubit1", "mask_qubit2"])
    for mask, flip in (
        ("mask_qubit1", Pulse("mask_x180_qubit1", cfg.x180_qubit1)),
        ("mask_qubit2", Pulse("mask_x180_qubit2", cfg.x180_qubit2)),
    ):
        with (
            builder.branch(by=mask, align_timeline=True, timeline=mask) as cases,
            cases.case(1),
        ):
            builder.emit(flip)
    builder.join("mask_qubit1", "mask_qubit2", into="default")

    emit_depth_sweep(
        builder,
        arm,
        x90=(cfg.x90_qubit1, cfg.x90_qubit2),
        x180=(cfg.x180_qubit1, cfg.x180_qubit2),
        gate=cfg.gate,
    )
    builder.emit(readout, tag="terminal")
    return compile_depth_sweep(builder, arm)


def _format_axes(ax: Axes) -> None:
    ax.set(xlabel="Number of random Cliffords", ylabel=_RETURN_LABEL)


def _plot_dots(
    ax: Axes, xs: NDArray[np.float64], ys: NDArray[np.float64], color: str
) -> Line2D:
    """Draw one arm's pale dots behind its mean points."""
    (line,) = ax.plot(xs, ys, ".", color=color, alpha=0.25, markersize=7, zorder=1)
    return line


def _dot_positions(
    depths: NDArray[np.int64], returns: SequenceReturns, arm: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return x and y of one arm's dots, one per sequence and depth."""
    values = returns.values[:, arm]
    return np.tile(depths.astype(float), len(values)), values.ravel()


def _start_live_view(
    plots: Plots, title: str, depths: NDArray[np.int64]
) -> Callable[[SequenceReturns], None]:
    """Show the empty Run figure and return the function that redraws both arms.

    Each arm gets a pale dot per sequence and a connected mean with shot SEM. The line
    above the plot counts the sequences that each arm has measured so far.
    No fit is made. The returned function may be called from any thread.
    """
    fig, ax = plots.subplots(num="return", figsize=_FIGURE_SIZE, layout="constrained")
    fig.suptitle(title, fontsize=15)
    _format_axes(ax)
    ax.set_prop_cycle(color=[to_hex(color) for _, color, _ in _ARM_STYLES])
    curves = [
        live_errorbar(ax, label=arm, capsize=_CAP_SIZE, marker=marker)
        for arm, _, marker in _ARM_STYLES
    ]
    empty = np.empty(0)
    dots = [_plot_dots(ax, empty, empty, color) for _, color, _ in _ARM_STYLES]
    ax.legend(loc="upper right")
    fig.show()

    @plots.on_plot_thread
    def draw(returns: SequenceReturns) -> tuple[Artist, ...]:
        means, sems = mean_returns(returns)
        measured = np.isfinite(returns.values).any(axis=2).sum(axis=0)
        counts = " · ".join(
            f"{arm} {count}"
            for (arm, _, _), count in zip(_ARM_STYLES, measured, strict=True)
        )
        ax.set_title(f"Sequences measured, of {len(returns.values)}: {counts}")
        changed: list[Artist] = [ax.title]
        for arm, (curve, line) in enumerate(zip(curves, dots, strict=True)):
            line.set_data(*_dot_positions(depths, returns, arm))
            # Setting the curve rescales the axes to every line, dots included.
            changed += [line, *curve.set(depths.astype(float), means[arm], sems[arm])]
        return tuple(changed)

    return draw


def _draw_analysis(
    plots: Plots,
    title: str,
    depths: NDArray[np.int64],
    returns: SequenceReturns,
    result: tuple[RBEstimate, tuple[ArmDecay, ArmDecay]] | str,
) -> None:
    """Draw the points of the Run figure with both fits and the CZ fidelity.

    result is the estimate with the decays of the reference and interleaved arm, or the
    reason why there is none. Without fits the mean points are connected as in Run.
    """
    fig, ax = plots.subplots(num="return", figsize=_FIGURE_SIZE, layout="constrained")
    _format_axes(ax)
    means, sems = mean_returns(returns)
    for arm, (name, color, marker) in enumerate(_ARM_STYLES):
        _plot_dots(ax, *_dot_positions(depths, returns, arm), color)
        ax.errorbar(
            depths,
            means[arm],
            yerr=sems[arm],
            fmt=f"{marker}-" if isinstance(result, str) else marker,
            color=color,
            capsize=_CAP_SIZE,
            label=name,
        )
    if isinstance(result, str):
        headline = fill(f"No CZ fidelity: {result}", width=105)
    else:
        estimate, decays = result
        dense = np.linspace(depths[0], depths[-1], 401)
        for decay, (name, color, _) in zip(decays, _ARM_STYLES, strict=True):
            ax.plot(
                dense,
                decay.amplitude * decay.p**dense + decay.offset,
                "-",
                color=color,
                label=f"{name} fit",
            )
        headline = (
            f"CZ fidelity = {100 * (1 - estimate.gate_error):.2f}% · 95% CI "
            f"[{100 * (1 - estimate.error_ci_high):.2f}, "
            f"{100 * (1 - estimate.error_ci_low):.2f}]% · "
            f"{estimate.n_paired_seeds} sequences"
        )
    ax.legend(loc="upper right")
    fig.suptitle(f"{title}\n{headline}", fontsize=15)


class RBHeraldedExp(Experiment[RBHeraldedResult, RBHeraldedCfg]):
    """Compare sequences without and with an added CZ from four starting states."""

    AXES_SPEC: ClassVar[GroupedAxesSpec[RBHeraldedResult, RBHeraldedCfg]] = (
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
                        label="Herald × terminal class counts",
                        unit="",
                        dtype=np.float64,
                    ),
                ),
            ),
            result_type=RBHeraldedResult,
            cfg_type=RBHeraldedCfg,
            # ADR-0063: Counts per X mask add an axis.
            cfg_schema_version="7.0",
            tag="two_qubit/rb_heralded",
            result_builder=restore_result,
        )
    )

    Options = RBOptions

    def run(self, config: RBHeraldedCfg, *, context: RunContext) -> RBHeraldedResult:
        """Acquire reset if set → herald → X mask → each sequence, both arms → readout.

        Every sequence and arm is one program that scans the depths and the four masks in
        hardware. All programs are compiled before the first shot. Return unnormalized
        counts of the completed rounds.
        """
        # 1. Plan the axes and keep only the two qubits' tones.
        depths = np.array(config.depth, dtype=np.int64)
        readout_cfg, _ = select_pair_tones(
            config.readout, None, config.qubit1_tone, config.qubit2_tone
        )
        confusions = qubit_confusions(
            config.readout, config.qubit1_tone, config.qubit2_tone
        )

        # 2. Show both arms with the four starting states merged.
        draw = _start_live_view(
            context.plots,
            _title(corrected=confusions is not None),
            depths,
        )

        def update_view(sums: NDArray[np.float64]) -> None:
            merged, _ = _returns(_by_mask(sums), confusions)
            draw(merged)

        # 3. Compile all sequences, so a program that does not fit stops Run early.
        programs = []
        for seed in config.seed:
            # Compiling takes tens of seconds; after a Stop the scan below runs nothing.
            if context.scope.stop.is_set():
                break
            programs.append(
                [
                    _build_program(config, arm, readout_cfg, context.soccfg)
                    for arm in make_rb_arms(seed, config.depth)
                ]
            )

        # 4. The sequence and the arm change the program, so they stay on the host.
        buffer = SignalBuffer(
            (len(config.seed), 2, 2, 2, len(depths), 3, 3, 3, 3),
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
            for seed_programs, seed_step in sched.scan("seed", programs):
                for program, arm_step in seed_step.scan("arm", seed_programs):
                    arm_step.run_acquire_summed(
                        program,
                        context.soc,
                        reducer=shot_sums(program, classes),
                        rounds=config.rounds,
                    )
        buffer.trigger_update(flush=True)
        return RBHeraldedResult(
            depths, np.array(config.seed, dtype=np.int64), _by_mask(buffer.array)
        )

    def analyze(
        self,
        source: RunRecord[RBHeraldedCfg, RBHeraldedResult],
        options: RBOptions,
        *,
        plots: Plots,
    ) -> RBHeraldedAnalysis:
        """Fit the return of all four starting states and draw the merged one.

        The states share one decay per arm and keep their own amplitude and offset.
        Sequences weigh equally, and the interval draws whole ones again. If the fit or
        the interval fails, the points stay and reason says why. A missing cfg or
        mismatched count axes raise ValueError. Nothing is written back.
        """
        cfg, result = source.cfg, source.result
        if cfg is None:
            raise ValueError("Heralded RB analysis requires the saved cfg")
        if result.sums.shape != (len(cfg.seed), 2, len(cfg.depth), 4, 3, 3, 3, 3):
            raise ValueError(
                "Heralded RB counts must be seed × arm × depth × 4 × 3 × 3 × 3 × 3"
            )
        confusions = (
            qubit_confusions(cfg.readout, cfg.qubit1_tone, cfg.qubit2_tone)
            if options.readout_correction
            else None
        )
        merged, states = _returns(result.sums, confusions)
        try:
            estimate, quality, decays = _fit_states(result.depths, states, options)
        except (ValueError, RuntimeError) as exc:
            # Keep the measured points on the figure when the model cannot be fitted.
            analysis = RBHeraldedAnalysis(None, None, str(exc))
            shown = str(exc)
        else:
            analysis = RBHeraldedAnalysis(estimate, quality, None)
            shown = (estimate, decays)
        _draw_analysis(
            plots,
            _title(corrected=confusions is not None),
            result.depths,
            merged,
            shown,
        )
        return analysis


def _by_mask(counts: NDArray[np.float64]) -> NDArray[np.float64]:
    """View acquired (S, 2, 2, 2, D, ...) counts as seed × arm × depth × one mask axis."""
    seeds, _, _, _, depths = counts.shape[:5]
    return np.moveaxis(counts.reshape(seeds, 2, 4, depths, 3, 3, 3, 3), 2, 3)
