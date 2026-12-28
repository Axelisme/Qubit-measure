"""Idle ZZ at a fixed operating point: target Ramsey with the spectator in I or Xπ."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Annotated, ClassVar, Literal, Self

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray
from pydantic import Field, model_validator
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
from zcu_tools.experiment.v2.utils.round_zcu import round_sweep_dict, sweep2array
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    Pulse,
    Reset,
    SweepCfg,
    TimelineBuilder,
)
from zcu_tools.program.v2.modules import MuxReadout
from zcu_tools.program.v2.read_axes import product_sums

from zcu_lab.v2.support import live_errorbar
from zcu_lab.v2.support.paired_counts import validate_classified_tones

from .._idle_ramsey import BranchFit, fit_branch, target_contrast, zz_shift_khz
from .._phase_persistence import phase_labber_variables
from .._readout import MuxResetCfg, PairCountsResult, PairStats, select_pair_tones


@dataclass(frozen=True)
class IdleZZResult(PairCountsResult):
    """Unnormalized float64 counts and their actual quantized delays in µs.

    stats axes are spectator (I then Xπ), delay, Qubit1 class, Qubit2 class.
    Each terminal axis has its own classifier's labels. Completed rounds
    accumulate without averaging and survive cancellation. Unmeasured points
    stay NaN. No shots or IQ are retained.
    """

    delays: Annotated[NDArray[np.float64], DataMeta("Delay", unit="us")]
    stats: Annotated[
        PairStats,
        DataMeta(
            "Class counts",
            dims=(
                "Spectator preparation",
                "Delay",
                "Terminal Qubit1",
                "Terminal Qubit2",
            ),
            unit="count",
        ),
    ]


@dataclass(frozen=True)
class IdleZZOptions:
    """readout_correction undoes readout errors when both qubits have usable matrices."""

    readout_correction: Annotated[bool, FieldMeta(label="Readout correction")] = True


@dataclass(frozen=True)
class IdleZZAnalysis:
    """ζ and its fit standard error in kHz, both None if the figure shows no ζ.

    ζ is the target qubit frequency with the spectator in e minus that in g.
    """

    zeta_khz: float | None
    zeta_error_khz: float | None


class IdleZZCfg(ConfigBase):
    """Target Ramsey with nominal spectator I/Xπ branches and optional reset.

    target selects the qubit doing π/2→delay→phase projection; the other qubit
    gets I or Xπ first. Only the target's Xπ/2 and the spectator's Xπ are
    played, so the other two pulses may be None. reset=None emits no reset.
    The tone indices address the full readout, of which only those two tones
    are played. Delay is µs, pulse frequency MHz, phase degrees. detune (MHz)
    advances the second π/2 phase by 360*detune*actual_delay. Its magnitude
    must comfortably exceed |ζ| plus the qubit frequency error, so that both
    fringes keep its sign. Qubit1 and Qubit2 each need a linear, circle, or
    centroid3 classifier.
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
            description="Rabi-calibrated Qubit1 flip, needed when Qubit1 is the spectator.",
        ),
    ] = None
    x180_qubit2: Annotated[
        Pulse.Cfg | None,
        FieldMeta(
            label="Qubit2 Xπ",
            description="Rabi-calibrated Qubit2 flip, needed when Qubit2 is the spectator.",
        ),
    ] = None
    x90_qubit1: Annotated[
        Pulse.Cfg | None,
        FieldMeta(
            label="Qubit1 Xπ/2",
            description="Rabi-calibrated Qubit1 π/2 pulse, needed when Qubit1 is the target.",
        ),
    ] = None
    x90_qubit2: Annotated[
        Pulse.Cfg | None,
        FieldMeta(
            label="Qubit2 Xπ/2",
            description="Rabi-calibrated Qubit2 π/2 pulse, needed when Qubit2 is the target.",
        ),
    ] = None
    readout: Annotated[
        MuxReadout.Cfg,
        FieldMeta(
            label="Mux readout",
            description="Enter the full mux module used after the second π/2 pulse, with a linear, circle, or centroid3 classifier for each qubit.",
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
            description="Select the qubit that receives both π/2 pulses; the other qubit is the spectator.",
        ),
    ] = "qubit1"
    delay: Annotated[
        SweepCfg,
        FieldMeta(
            label="Ramsey free-evolution delay",
            unit="µs",
            description="Enter the time sweep between the target's two π/2 pulses.",
        ),
    ]
    detune: Annotated[
        float,
        Field(allow_inf_nan=False),
        FieldMeta(
            label="Programmed Ramsey detuning",
            unit="MHz",
            description="Enter the signed phase ramp (MHz) of the second π/2 pulse; its magnitude must exceed the expected conditional shift plus frequency error.",
        ),
    ]
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter attempted shots per branch and delay per round.",
        ),
    ] = Field(gt=0)
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter the number of repeated delay scans.",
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
        """Require the pulses this target plays, separate drive lines and both tones."""
        pi2, spectator = self.played_pulses()
        if pi2.ch == spectator.ch:
            raise ValueError("Qubit1 and Qubit2 need different drive generators")
        validate_classified_tones(self.readout, self.qubit1_tone, self.qubit2_tone)
        # A herald condition on a third tone cannot be read; report it before Run.
        select_pair_tones(self.readout, self.reset, self.qubit1_tone, self.qubit2_tone)
        if np.any(sweep2array(self.delay) < 0):
            raise ValueError("Ramsey delay must be nonnegative")
        return self

    def played_pulses(self) -> tuple[Pulse.Cfg, Pulse.Cfg]:
        """Return the target's Xπ/2 and the spectator's Xπ.

        ValueError names the pulse if it is missing.
        """
        if self.target == "qubit1":
            names = ("Qubit1 Xπ/2", "Qubit2 Xπ")
            pi2, spectator = self.x90_qubit1, self.x180_qubit2
        else:
            names = ("Qubit2 Xπ/2", "Qubit1 Xπ")
            pi2, spectator = self.x90_qubit2, self.x180_qubit1
        if pi2 is None:
            raise ValueError(f"{names[0]} is missing")
        if spectator is None:
            raise ValueError(f"{names[1]} is missing")
        return pi2, spectator


def restore_result(data: GroupedLoadData[IdleZZCfg]) -> IdleZZResult:
    """Restore summed counts and their delay axis from a Native major 3 file.

    Files without counts or their class labels raise ValueError. No raw IQ
    is reconstructed.
    """
    sums = data.variable("sums")
    classes = data.run_values.readout_classes("stats.classes")
    return IdleZZResult(
        delays=sums.axes[2].astype(np.float64), stats=PairStats(sums.z, classes=classes)
    )


_BRANCH_NAMES = ("I", "Xπ")
_BRANCH_COLORS = ("#1268b6", "#d64b0b")
_BRANCH_MARKERS = ("o", "^")
_BRANCH_FILLS = ("white", "#d64b0b")  # Open circles stay visible under triangles.
_DIFFERENCE_COLOR = "#037c70"
_DIFFERENCE_FIT_COLOR = "#064750"
_CAP_SIZE = 2.2


def _draw_title(fig: Figure) -> None:
    # An explicit y would stop the layout from reserving room for the title.
    fig.suptitle("Idle ZZ", x=0.08, ha="left", fontsize=22, fontweight="bold")


def _subtitle(cfg: IdleZZCfg) -> str:
    target = cfg.target.capitalize()
    spectator = "Qubit2" if cfg.target == "qubit1" else "Qubit1"
    return f"{target} target · {spectator} spectator"


def _data_note(*, corrected: bool) -> str:
    note = "Readout corrected" if corrected else "Readout uncorrected"
    return f"{note} · ±1 shot SEM"


def _label_axes(top: Axes, bottom: Axes, cfg: IdleZZCfg) -> None:
    """Label the contrast and difference panels shared by Run and Analyze."""
    top.set_ylabel(f"{cfg.target.capitalize()} contrast  C = P(e) − P(g)", fontsize=15)
    top.tick_params(labelbottom=False)
    bottom.set_ylabel("ΔC  (Xπ − I)", fontsize=15)
    bottom.set_xlabel("Ramsey delay (µs)", fontsize=15)
    bottom.axhline(0, color="#5a7080", linestyle=(0, (4, 4)), linewidth=1.3)
    for ax in (top, bottom):
        ax.tick_params(labelsize=13)


_NATIVE_V3 = GroupedAxesSpec(
    variables=(
        VariableSpec(
            variable="sums",
            axes=(
                VariableAxisSpec.generated_arange(label="terminal_qubit2", unit=""),
                VariableAxisSpec.generated_arange(label="terminal_qubit1", unit=""),
                VariableAxisSpec(
                    label="Delay", unit="s", field_name="delays", scale=1e-6
                ),
                VariableAxisSpec(
                    label="Spectator state (0=I, 1=Xπ)",
                    unit="",
                    values=(0, 1),
                    dtype=np.int64,
                ),
            ),
            z=VariableZSpec(
                field_name="stats.sums",
                label="Class counts",
                unit="",
                dtype=np.float64,
            ),
        ),
    ),
    run_values=(ReadoutClassesSpec(field_name="stats.classes"),),
    result_type=IdleZZResult,
    cfg_type=IdleZZCfg,
    cfg_schema_version="9.1",
    tag="two_qubit/idle_zz",
    result_builder=restore_result,
)


class IdleZZExp(Experiment[IdleZZResult, IdleZZCfg]):
    """Compare the target's Ramsey fringes with the spectator in I and in Xπ."""

    RUN_SPEC: ClassVar[RunSpec[IdleZZResult, IdleZZCfg]] = RunSpec(
        tag="two_qubit/idle_zz",
        result_type=IdleZZResult,
        cfg_type=IdleZZCfg,
        cfg_schema_version="9.1",
        native_v3=_NATIVE_V3,
        labber_builder=partial(phase_labber_variables, _NATIVE_V3),
    )

    def run(self, config: IdleZZCfg, *, context: RunContext) -> IdleZZResult:
        """Acquire reset if set → spectator I/Xπ → target Ramsey → terminal readout.

        Each repetition scans the delays in hardware and takes I then Xπ at every
        delay. Return unnormalized counts of the completed rounds.
        """
        # 1. Round the delays to hardware time and keep the two qubits' tones.
        delay_sweep = round_sweep_dict(config.delay, "time", {"soccfg": context.soccfg})
        delays = sweep2array(delay_sweep)
        pi2_cfg, spectator_cfg = config.played_pulses()
        readout_cfg, reset_cfg = select_pair_tones(
            config.readout, config.reset, config.qubit1_tone, config.qubit2_tone
        )

        # 2. Reps → delay → spectator I/Xπ, all in hardware.
        builder = TimelineBuilder(
            context.soccfg, reps=config.reps, relax_delay=config.relax_delay
        )
        delay = builder.add_sweep("delay", delay_sweep)
        builder.add_loop("spectator_states", 2)  # 0 = I, 1 = Xπ (inner)
        readout = MuxReadout("readout", readout_cfg)
        if reset_cfg is not None:
            builder.emit(Reset("reset", reset_cfg, terminal=readout))
        with (
            builder.branch(by="spectator_states", align_timeline=True) as cases,
            cases.case(1),
        ):
            builder.emit(Pulse("spectator_x180", spectator_cfg))
        builder.emit(Pulse("target_pi2", pi2_cfg))
        builder.timeline_inc(delay)
        builder.emit(
            Pulse(
                "projection",
                pi2_cfg,
                phase=pi2_cfg.phase + 360 * config.detune * delay,
            )
        )
        builder.emit(readout, tag="terminal")
        prog = builder.build()
        reducer = product_sums(prog, PairStats.axes)

        # 3. Show both fringes above their difference.
        fig, _ = context.plots.subplots(
            2,
            1,
            num="ramsey",
            sharex=True,
            figsize=(12, 9),
            layout="constrained",
            gridspec_kw={"height_ratios": (2, 1)},
        )
        top, bottom = fig.axes
        top.set_prop_cycle(color=_BRANCH_COLORS)
        bottom.set_prop_cycle(color=[_DIFFERENCE_COLOR])
        _draw_title(fig)
        _label_axes(top, bottom, config)
        top.set_title(_subtitle(config), loc="left")
        top.set_title("±1 shot SEM", loc="right", fontsize=12)
        spectator_name = "Qubit2" if config.target == "qubit1" else "Qubit1"
        fringes = [
            live_errorbar(
                top, label=f"{spectator_name}: {name}", capsize=_CAP_SIZE, marker=marker
            )
            for name, marker in zip(_BRANCH_NAMES, _BRANCH_MARKERS, strict=True)
        ]
        top.get_lines()[0].set_markerfacecolor(_BRANCH_FILLS[0])
        difference = live_errorbar(bottom, capsize=_CAP_SIZE)
        fig.legend(loc="upper right", ncols=2, fontsize=14, frameon=False)
        fig.show()

        @context.plots.on_plot_thread
        def update_view(sums: NDArray[np.float64]) -> tuple[Artist, ...]:
            stats = PairStats(sums.swapaxes(0, 1), classes=reducer.classes)
            contrast, sem, corrected = target_contrast(stats, config.target)
            top.set_title(_data_note(corrected=corrected), loc="right", fontsize=12)
            for branch, viewer in enumerate(fringes):
                viewer.set(delays, contrast[branch], sem[branch])
            difference.set(delays, contrast[1] - contrast[0], np.hypot(*sem))
            return (fig,)

        buffer = SignalBuffer(
            (len(delays), 2, *reducer.feature_shape),
            dtype=np.float64,
            on_update=update_view,
        )
        with Schedule(buffer, scope=context.scope) as sched:
            run_acquire_reduced(
                sched,
                prog,
                context.soc,
                reducer=reducer,
                rounds=config.rounds,
                options=RunOptions(),
            )
        stats = PairStats(buffer.array.swapaxes(0, 1), classes=reducer.classes)
        return IdleZZResult(delays=delays, stats=stats)

    def analyze(
        self,
        source: RunRecord[IdleZZCfg, IdleZZResult],
        options: IdleZZOptions,
        *,
        plots: Plots,
    ) -> IdleZZAnalysis:
        """Fit both fringes of the saved counts, plot ζ and return it with its error.

        Each branch is fitted over the full delay axis. All classes count in the
        contrast denominator. The figure explains incomplete or ambiguous fringes.
        The saved cfg supplies the target and detuning; if missing, or if the scan
        axes do not match it, raise ValueError. Nothing is written back.
        """
        cfg, result = source.cfg, source.result
        if cfg is None:
            raise ValueError("Idle ZZ analysis requires the saved cfg")
        stats = result.stats
        if stats.shape[:-2] != (2, cfg.delay.expts):
            raise ValueError("Idle ZZ scan axes must be spectator × delay")
        # 1. Undo readout errors if both saved tables are usable, then fit each branch.
        contrast, sem, corrected = target_contrast(
            stats, cfg.target, correct=options.readout_correction
        )
        shots = stats.count.sum(axis=(-2, -1))
        idle, flipped = (
            fit_branch(
                result.delays,
                contrast[branch],
                sem[branch],
                shots[branch],
                detune=cfg.detune,
            )
            for branch in range(2)
        )
        shift = zz_shift_khz(idle, flipped)

        # 2. Draw the table, the fringes and their difference.
        fig, _ = plots.subplots(
            3,
            1,
            num="ramsey",
            figsize=(12, 9),
            layout="constrained",
            gridspec_kw={"height_ratios": (0.75, 2.2, 1.35)},
        )
        table, top, bottom = fig.axes
        top.sharex(bottom)
        _draw_title(fig)
        _draw_zeta(fig, shift)
        table.set_title(_subtitle(cfg), loc="left")
        table.set_title(_data_note(corrected=corrected), loc="right", fontsize=12)
        _draw_fit_table(
            table, "Qubit2" if cfg.target == "qubit1" else "Qubit1", (idle, flipped)
        )
        _label_axes(top, bottom, cfg)
        for branch, fit in enumerate((idle, flipped)):
            color, marker = _BRANCH_COLORS[branch], _BRANCH_MARKERS[branch]
            fitted = isinstance(fit, BranchFit)
            top.errorbar(
                result.delays,
                contrast[branch],
                yerr=sem[branch],
                color=color,
                marker=marker,
                markersize=5.5,
                markerfacecolor=_BRANCH_FILLS[branch],
                linestyle="none" if fitted else "-",
                capsize=_CAP_SIZE,
            )
            if fitted:
                top.plot(fit.curve_delays, fit.curve, color=color, linewidth=2)
        both_fitted = isinstance(idle, BranchFit) and isinstance(flipped, BranchFit)
        bottom.errorbar(
            result.delays,
            contrast[1] - contrast[0],
            yerr=np.hypot(*sem),
            color=_DIFFERENCE_COLOR,
            marker="o",
            markersize=4.5,
            linestyle="none" if both_fitted else "-",
            label="ΔC data",
            capsize=_CAP_SIZE,
        )
        if isinstance(idle, BranchFit) and isinstance(flipped, BranchFit):
            bottom.plot(
                idle.curve_delays,
                flipped.curve - idle.curve,
                color=_DIFFERENCE_FIT_COLOR,
                linewidth=2.2,
                label="Difference of fits",
            )
        bottom.legend(loc="upper left", fontsize=12)
        zeta, error = (None, None) if shift is None else shift
        return IdleZZAnalysis(zeta, error)


def _draw_zeta(fig: Figure, shift: tuple[float, float] | None) -> None:
    """Write ζ ± SE beside the title, or that it is unavailable."""
    text = (
        "ζ unavailable"
        if shift is None
        else f"ζ = {shift[0]:+.2f} ± {shift[1]:.2f} kHz"
    )
    fig.text(
        0.5,
        0.98,
        text,
        ha="center",
        va="top",
        fontsize=22,
        fontweight="bold",
        color="#006d62" if shift is not None else "#8a3b12",
    )


def _draw_fit_table(
    ax: Axes, spectator: str, fits: tuple[BranchFit | str, BranchFit | str]
) -> None:
    """List each branch's marker, fit values and problem, replacing a legend."""
    ax.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1), facecolor="#f1f5f9")
    ax.grid(False)
    ax.spines[:].set_visible(False)
    for x, header in (
        (0.06, spectator),
        (0.16, "Data"),
        (0.25, "Fit"),
        (0.44, "Fringe frequency (MHz)"),
        (0.70, "T₂* (µs)"),
        (0.90, "R²"),
    ):
        ax.text(x, 0.84, header, ha="center", va="center", fontsize=13, color="#465e73")
    for branch, fit in enumerate(fits):
        y = 0.55 - 0.33 * branch
        color = _BRANCH_COLORS[branch]
        ax.text(
            0.06,
            y,
            _BRANCH_NAMES[branch],
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
            color=color,
        )
        ax.plot(
            0.16,
            y,
            marker=_BRANCH_MARKERS[branch],
            markersize=7,
            markerfacecolor=_BRANCH_FILLS[branch],
            color=color,
        )
        if isinstance(fit, str):
            ax.text(0.25, y, f"No fit: {fit}", va="center", fontsize=13)
            continue
        ax.plot((0.23, 0.27), (y, y), linewidth=2.2, color=color)
        for x, text in (
            (0.44, _with_error(fit.frequency_mhz, fit.frequency_error_mhz, 5)),
            (
                0.70,
                "not resolved"
                if fit.decay_us is None
                else _with_error(fit.decay_us, fit.decay_error_us, 2),
            ),
            (0.90, "—" if fit.r2 is None else f"{fit.r2:.4f}"),
        ):
            ax.text(x, y, text, ha="center", va="center", fontsize=14)
        if fit.problem is not None:
            ax.text(
                0.31,
                y - 0.15,
                fit.problem,
                va="center",
                fontsize=11,
                color="#8a3b12",
            )


def _with_error(value: float, error: float | None, digits: int) -> str:
    return f"{value:.{digits}f} ± " + ("—" if error is None else f"{error:.{digits}f}")
