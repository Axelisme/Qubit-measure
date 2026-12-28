"""Paired RB from four starting states named by a herald and the X mask after it."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from textwrap import fill
from typing import Annotated, ClassVar, Self, TypeAlias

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
    RBStateDecayFit,
    compute_fit_quality,
    decay_time_bounds,
    fit_state_decay,
    seed_statistics,
)
from zcu_tools.cfg_model import FieldMeta
from zcu_tools.datafile import DataArray
from zcu_tools.experiment import (
    BaseResult,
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
from zcu_tools.experiment.v2.runtime import Schedule, SignalBuffer, run_acquire_reduced
from zcu_tools.experiment.v2.utils.populations import (
    can_correct_readout,
    estimate_population,
)
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    Pulse,
    Reset,
    TimelineBuilder,
    TimelineProgramV2,
)
from zcu_tools.program.v2.modules import MuxReadout
from zcu_tools.program.v2.read_axes import product_sums

from zcu_lab.v2.support import live_errorbar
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

from .._phase_persistence import phase_labber_variables
from .._rb import ArmDecay, SequenceReturns, mean_returns
from .._readout import (
    HeraldedPairStats,
    merged_start_statistics,
    select_pair_tones,
    unplayed_classes,
)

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
class RBHeraldedResult(BaseResult):
    """Raw float64 sums (seed, arm, depth, 4, C1, C2, C1, C2), NaN when unacquired.

    depths counts random Cliffords, seeds stores RNG identities, and arm 0/1 is
    reference/CZ-interleaved. The next axis is the X mask played after the herald: II,
    IX, XI, XX on Qubit1, Qubit2. Then come herald Qubit1 and Qubit2, and terminal
    Qubit1 and Qubit2, with C1 and C2 classes listed in stats.classes.
    All herald outcomes from finished rounds are
    kept; counts are not normalized or filtered.
    """

    depths: Annotated[NDArray[np.int64], DataMeta("Clifford depth")]
    seeds: Annotated[NDArray[np.int64], DataMeta("Seed")]
    stats: Annotated[
        HeraldedPairStats,
        DataMeta(
            "Class counts",
            dims=(
                "Seed",
                "Arm",
                "Clifford depth",
                "X mask",
                "Herald Qubit1",
                "Herald Qubit2",
                "Terminal Qubit1",
                "Terminal Qubit2",
            ),
            unit="count",
        ),
    ]

    @classmethod
    def load(cls, data: Mapping[str, DataArray], /, **custom_fields: object) -> Self:
        """Restore counts, rejecting an Arm or X mask axis of the wrong length."""
        result = super().load(data, **custom_fields)
        shape = result.stats.shape
        if shape[1] != 2:
            raise ValueError(
                f"Class counts Arm axis must have length 2, got {shape[1]}"
            )
        if shape[3] != 4:
            raise ValueError(
                f"Class counts X mask axis must have length 4, got {shape[3]}"
            )
        return result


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

    Files without counts or class labels raise ValueError. The loaded data is not changed
    and no raw IQ is reconstructed.
    """
    sums = data.variable("sums")
    return RBHeraldedResult(
        depths=sums.axes[5].astype(np.int64),
        seeds=sums.axes[7].astype(np.int64),
        stats=HeraldedPairStats(
            sums.z, classes=data.run_values.readout_classes("stats.classes")
        ),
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
    stats: HeraldedPairStats, *, correct: bool = True
) -> tuple[SequenceReturns, _StateReturns]:
    """Return each state's survival and the shot-weighted survival of all four.

    Pool g/e starts only. All terminal classes count, including Other and f.
    Use the saved tables for both reads if usable and correction is requested.
    """
    s = stats
    fractions, sem = estimate_population(
        s.q1, s.q2, start=[(s.h1, s.q1), (s.h2, s.q2)], correct=correct
    )
    states = np.arange(4)
    # Each state returns to its own pair of terminal classes.
    q1 = [s.q1.labels.index(label) for label in ("g", "g", "e", "e")]
    q2 = [s.q2.labels.index(label) for label in ("g", "e", "g", "e")]
    values = fractions[..., states, q1, q2]
    same = np.zeros((4, *stats.shape[-2:]))
    same[states, q1, q2] = 1
    group_shots, covariance = merged_start_statistics(
        stats, same[None], correct=correct
    )
    totals = np.where(group_shots > 0, group_shots, np.nan)
    # Half a shot keeps a finite fit weight even at exactly 0 or 1.
    errors = np.maximum(sem[..., states, q1, q2], 0.5 / totals)

    returned = np.nansum(values * totals, axis=-1)
    shots = group_shots.sum(axis=-1)
    merged = SequenceReturns(
        returned / np.where(shots > 0, shots, np.nan), covariance[..., 0, 0]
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

    def fit_seeds(seeds: NDArray[np.int64]) -> tuple[RBStateDecayFit, RBStateDecayFit]:
        statistics = [
            seed_statistics(value[seeds], error[seeds])
            for value, error in zip(values, errors, strict=True)
        ]
        means = np.array([item.means for item in statistics])  # State, arm, depth.
        shot_errors = np.array([item.errors for item in statistics])
        return (
            fit_state_decay(depths, means[:, 0], shot_errors[:, 0]),
            fit_state_decay(depths, means[:, 1], shot_errors[:, 1]),
        )

    # 1. The decays, and their scatter if other sequences had been drawn.
    fits = fit_seeds(np.arange(count))
    reference_fit, interleaved_fit = fits
    rng = np.random.default_rng(options.bootstrap_seed)
    resampled = []
    for _ in range(options.bootstrap_samples):
        try:
            reference_draw, interleaved_draw = fit_seeds(rng.integers(0, count, count))
        except (ValueError, RuntimeError):
            continue  # The success count reports a failed resample.
        resampled.append(cz_error(reference_draw.p, interleaved_draw.p))
    if len(resampled) < 0.9 * options.bootstrap_samples:
        raise ValueError(
            f"Unstable bootstrap: {len(resampled)}/{options.bootstrap_samples} valid fits"
        )
    low, high = np.quantile(resampled, [0.025, 0.975])
    estimate = rb_estimate(
        reference_fit.p,
        interleaved_fit.p,
        error_ci=(float(low), float(high)),
        n_paired_seeds=count,
        bootstrap_successes=len(resampled),
    )

    # 2. How well each state follows its curve.
    means = values.mean(axis=1)
    quality = tuple(
        compute_fit_quality(
            means[state, arm],
            fit.curves[state],
            {"decay_time": fit.decay_time},
            np.array([[fit.decay_time_variance]]),
            decay_bounds=decay_time_bounds(depths.astype(np.float64)),
        )
        for state in range(4)
        for arm, fit in enumerate(fits)
    )

    # 3. The merged curve: the states' curves weighted by their shots, with the same p.
    shots = states.totals[:, complete].sum(axis=(1, 3))  # State, arm.
    fractions = shots / shots.sum(axis=0)
    reference, interleaved = (
        ArmDecay(
            amplitude=float(fractions[:, arm] @ fit.amplitudes),
            p=fit.p,
            offset=float(fractions[:, arm] @ fit.offsets),
        )
        for arm, fit in enumerate(fits)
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


_NATIVE_V3 = GroupedAxesSpec(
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
                    label="Clifford depth",
                    unit="",
                    field_name="depths",
                    dtype=np.int64,
                ),
                VariableAxisSpec(label="Arm", unit="", values=(0, 1), dtype=np.int64),
                VariableAxisSpec(
                    label="Seed", unit="", field_name="seeds", dtype=np.int64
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
    result_type=RBHeraldedResult,
    cfg_type=RBHeraldedCfg,
    cfg_schema_version="7.1",
    tag="two_qubit/rb_heralded",
    result_builder=restore_result,
    run_values=(ReadoutClassesSpec(field_name="stats.classes"),),
)


class RBHeraldedExp(Experiment[RBHeraldedResult, RBHeraldedCfg]):
    """Compare sequences without and with an added CZ from four starting states."""

    RUN_SPEC: ClassVar[RunSpec[RBHeraldedResult, RBHeraldedCfg]] = RunSpec(
        tag=_NATIVE_V3.tag,
        result_type=RBHeraldedResult,
        cfg_type=RBHeraldedCfg,
        cfg_schema_version=_NATIVE_V3.cfg_schema_version,
        native_v3=_NATIVE_V3,
        labber_builder=partial(phase_labber_variables, _NATIVE_V3),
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

        # 2. Compile every sequence before acquisition to check program size.
        programs = []
        for seed in config.seed:
            if context.scope.stop.is_set():
                break
            pair = []
            for arm in make_rb_arms(seed, config.depth):
                program = _build_program(config, arm, readout_cfg, context.soccfg)
                pair.append(program)
            programs.append(pair)

        seeds = np.array(config.seed, dtype=np.int64)
        if not programs:
            # A Stop before compilation leaves no reducer to describe the readouts.
            classes = unplayed_classes(readout_cfg) * 2
            shape = (
                len(seeds),
                2,
                len(depths),
                4,
                *(len(c.labels) for c in classes),
            )
            stats = HeraldedPairStats(np.full(shape, np.nan), classes=classes)
            return RBHeraldedResult(depths, seeds, stats)

        # 3. Show both arms with the four starting states merged.
        reducer = product_sums(programs[0][0], HeraldedPairStats.axes)
        empty = HeraldedPairStats(
            np.empty((0, *reducer.feature_shape)), classes=reducer.classes
        )
        draw = _start_live_view(
            context.plots, _title(corrected=can_correct_readout(empty)), depths
        )

        def update_view(sums: NDArray[np.float64]) -> None:
            stats = HeraldedPairStats(_by_mask(sums), classes=reducer.classes)
            merged, _ = _returns(stats)
            draw(merged)

        # 4. The sequence and the arm change the program, so they stay on the host.
        buffer = SignalBuffer(
            (len(seeds), 2, 2, 2, len(depths), *reducer.feature_shape),
            dtype=np.float64,
            on_update=update_view,
        )
        with Schedule(buffer, scope=context.scope) as sched:
            for seed_programs, seed_step in sched.scan("seed", programs):
                for program, arm_step in seed_step.scan("arm", seed_programs):
                    run_acquire_reduced(
                        arm_step,
                        program,
                        context.soc,
                        reducer=reducer,
                        rounds=config.rounds,
                    )
        buffer.trigger_update(flush=True)
        return RBHeraldedResult(
            depths,
            seeds,
            HeraldedPairStats(_by_mask(buffer.array), classes=reducer.classes),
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
        if result.stats.shape[:-4] != (len(cfg.seed), 2, len(cfg.depth), 4):
            raise ValueError(
                "Expected seed × arm × depth × X mask before the class axes"
            )
        correct = options.readout_correction
        merged, states = _returns(result.stats, correct=correct)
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
            _title(corrected=correct and can_correct_readout(result.stats)),
            result.depths,
            merged,
            shown,
        )
        return analysis


def _by_mask(counts: NDArray[np.float64]) -> NDArray[np.float64]:
    """View acquired (S, 2, 2, 2, D, ...) counts as seed × arm × depth × one mask axis."""
    seeds, _, _, _, depths = counts.shape[:5]
    return np.moveaxis(counts.reshape(seeds, 2, 4, depths, *counts.shape[-4:]), 2, 3)
