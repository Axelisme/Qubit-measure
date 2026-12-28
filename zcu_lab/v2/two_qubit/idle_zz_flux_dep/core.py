"""Idle ZZ versus coupler bias: the idle ZZ Ramsey pair repeated at each DC bias."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Annotated, ClassVar, Literal, Self

import numpy as np
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from numpy.typing import NDArray
from pydantic import Field, model_validator
from zcu_tools.cfg_model import ConfigBase, DeviceName, FieldMeta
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
from zcu_tools.program.v2.read_axes import ProductSumReducer, product_sums

from zcu_lab.v2.support import live_errorbar, live_heatmap
from zcu_lab.v2.support.device import set_flux
from zcu_lab.v2.support.paired_counts import validate_classified_tones

from .._coupler_bias import bias_before_run, bias_display
from .._idle_ramsey import BranchFit, fit_branch, target_contrast, zz_shift_khz
from .._phase_persistence import phase_labber_variables
from .._readout import MuxResetCfg, PairCountsResult, PairStats, select_pair_tones


@dataclass(frozen=True)
class IdleZZFluxDepResult(PairCountsResult):
    """Unnormalized float64 counts, biases in source units and actual delays in µs.

    stats axes are bias, spectator (I then Xπ), delay, Qubit1 class, Qubit2
    class. Each terminal axis has its own classifier's labels. Completed rounds accumulate without averaging and survive
    cancellation; unmeasured points stay NaN. No shots or IQ are retained.
    """

    dc_values: Annotated[NDArray[np.float64], DataMeta("DC source value", unit="a.u.")]
    delays: Annotated[NDArray[np.float64], DataMeta("Delay", unit="us")]
    stats: Annotated[
        PairStats,
        DataMeta(
            "Class counts",
            dims=(
                "DC source value",
                "Spectator preparation",
                "Delay",
                "Terminal Qubit1",
                "Terminal Qubit2",
            ),
            unit="count",
        ),
    ]


@dataclass(frozen=True)
class IdleZZFluxDepOptions:
    """readout_correction undoes readout errors when both qubits have usable matrices."""

    readout_correction: Annotated[bool, FieldMeta(label="Readout correction")] = True


class IdleZZFluxDepCfg(ConfigBase):
    """Idle ZZ Ramsey pair at each coupler bias, with the same pulses throughout.

    target selects the qubit doing π/2→delay→phase projection; the other qubit
    gets I or Xπ first. Only the target's Xπ/2 and the spectator's Xπ are
    played, so the other two pulses may be None. reset=None emits no reset.
    The tone indices address the full readout, of which only those two tones
    are played. dc steps dc_device in the given order, in dc_unit, and leaves
    it at the last bias that was set. Delay is µs, pulse frequency MHz, phase
    degrees. detune (MHz) advances the second π/2 phase by
    360*detune*actual_delay. Its magnitude must exceed |ζ| plus the target's
    frequency error at every bias, or that bias gives no ζ. Qubit1 and Qubit2 each need a linear, circle, or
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
    dc_device: Annotated[
        DeviceName,
        FieldMeta(
            label="Coupler DC source",
            description="Select the connected source that biases the coupler.",
        ),
    ]
    dc_unit: Annotated[
        Literal["A", "V", "native"],
        FieldMeta(
            label="DC source unit",
            description="Select the source's unit: A for current, V for voltage, or native for an unscaled value.",
        ),
    ]
    dc: Annotated[
        SweepCfg,
        FieldMeta(
            label="Coupler bias",
            unit="DC source unit",
            description="Enter the bias sweep in the DC source unit; it runs from Start to Stop and does not return.",
        ),
    ]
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
            description="Enter the signed phase ramp (MHz) of the second π/2 pulse; its magnitude must exceed the expected conditional shift plus the frequency error at every bias.",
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
            description="Enter the number of repeated delay scans at each bias.",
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


def restore_result(data: GroupedLoadData[IdleZZFluxDepCfg]) -> IdleZZFluxDepResult:
    """Restore summed counts with their bias and delay axes from a Native major 3 file.

    Files without counts or their class labels raise ValueError. No raw IQ
    is reconstructed.
    """
    sums = data.variable("sums")
    classes = data.run_values.readout_classes("stats.classes")
    return IdleZZFluxDepResult(
        dc_values=sums.axes[4].astype(np.float64),
        delays=sums.axes[2].astype(np.float64),
        stats=PairStats(sums.z, classes=classes),
    )


_BRANCH_NAMES = ("I", "Xπ")
_BRANCH_COLORS = ("#1268b6", "#d64b0b")
_BRANCH_MARKERS = ("o", "^")
_DIFFERENCE_COLOR = "#037c70"
_ZERO_LINE_COLOR = "#5a7080"
_CAP_SIZE = 2.2
# Simulated noise alone gives 2 to 4; a contrast amplitude of 0.02 at 10,000
# shots per point gives more than 20.
_MIN_FRINGE_F = 8


def _draw_title(fig: Figure) -> None:
    # An explicit y would stop the layout from reserving room for the title.
    fig.suptitle(
        "Idle ZZ versus coupler bias", x=0.08, ha="left", fontsize=22, fontweight="bold"
    )


def _pair_text(cfg: IdleZZFluxDepCfg) -> str:
    return f"{cfg.target.capitalize()} target · {_spectator(cfg)} spectator"


def _spectator(cfg: IdleZZFluxDepCfg) -> str:
    return "Qubit2" if cfg.target == "qubit1" else "Qubit1"


def _is_usable(fit: BranchFit, detune: float) -> bool:
    """Tell whether a fringe is clear and not faster than twice the detuning.

    Without this check, biases without fringes report a ζ of up to several MHz
    and flatten the trend. A faster fringe means that the qubit's shift exceeds
    the detuning, so the sign is a guess.
    """
    return fit.fringe_f >= _MIN_FRINGE_F and fit.frequency_mhz <= 2 * abs(detune)


def _show_live(
    plots: Plots,
    cfg: IdleZZFluxDepCfg,
    dc_values: NDArray[np.float64],
    delays: NDArray[np.float64],
    *,
    reducer: ProductSumReducer,
) -> Callable[[NDArray[np.float64]], None]:
    """Show the empty live figure and return the function that draws new counts.

    The update takes (bias, delay, spectator, q1 class, q2 class) counts.
    It draws the latest bias's fringes and ΔC, and the map of ΔC at every bias.
    """
    fig, _ = plots.subplots(
        3,
        1,
        num="ramsey",
        sharex=True,
        figsize=(12, 9),
        layout="constrained",
        gridspec_kw={"height_ratios": (1.4, 1, 1.5)},
    )
    top, middle, bottom = fig.axes
    display = bias_display(dc_values, cfg.dc_unit)
    top.set_prop_cycle(color=_BRANCH_COLORS)
    middle.set_prop_cycle(color=[_DIFFERENCE_COLOR])
    _draw_title(fig)
    top.set_title(_pair_text(cfg), loc="left")
    top.set_title("±1 shot SEM", loc="right", fontsize=12)
    top.set_ylabel(f"{cfg.target.capitalize()} contrast\nC = P(e) − P(g)")
    middle.set_ylabel("ΔC  (Xπ − I)")
    middle.axhline(0, color=_ZERO_LINE_COLOR, linestyle=(0, (4, 4)), linewidth=1.3)
    bottom.set_ylabel(f"Coupler bias ({display.unit})")
    bottom.set_xlabel("Ramsey delay (µs)", fontsize=15)
    bottom.grid(False)
    # The three panels share the map's range, half a step beyond both ends.
    half_step = cfg.delay.step / 2
    bottom.set_xlim(delays[0] - half_step, delays[-1] + half_step)
    fringes = [
        live_errorbar(
            top,
            label=f"{_spectator(cfg)}: {name}",
            capsize=_CAP_SIZE,
            marker=marker,
        )
        for name, marker in zip(_BRANCH_NAMES, _BRANCH_MARKERS, strict=True)
    ]
    top.get_lines()[0].set_markerfacecolor("white")  # Visible under triangles.
    latest_difference = live_errorbar(middle, capsize=_CAP_SIZE)
    difference_map = live_heatmap(bottom)
    image = bottom.images[0]
    fig.colorbar(image, ax=bottom, label="ΔC  (Xπ − I)", pad=0.02)
    fig.legend(loc="upper right", ncols=2, fontsize=14, frameon=False)
    fig.show()

    @plots.on_plot_thread
    def update_view(sums: NDArray[np.float64]) -> tuple[Artist, ...]:
        stats = PairStats(sums.swapaxes(1, 2), classes=reducer.classes)
        contrast, sem, corrected = target_contrast(stats, cfg.target)
        note = "Readout corrected" if corrected else "Readout uncorrected"
        top.set_title(f"{note} · ±1 shot SEM", loc="right", fontsize=12)
        difference = contrast[:, 1] - contrast[:, 0]
        measured = np.isfinite(sums).any(axis=(1, 2, 3, 4))
        latest = int(np.flatnonzero(measured)[-1])
        for branch, viewer in enumerate(fringes):
            viewer.set(delays, contrast[latest, branch], sem[latest, branch])
        latest_difference.set(delays, difference[latest], np.hypot(*sem[latest]))
        top.set_title(f"Latest bias: {display.text(dc_values[latest])}")
        difference_map.set(delays, dc_values * display.factor, difference.T)
        finite = difference[np.isfinite(difference)]
        if finite.size:
            # Equal limits on both sides keep zero difference white.
            limit = float(np.abs(finite).max())
            image.set_clim(-limit, limit)
        return (fig,)

    return update_view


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
                VariableAxisSpec(
                    label="DC source value", unit="a.u.", field_name="dc_values"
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
    result_type=IdleZZFluxDepResult,
    cfg_type=IdleZZFluxDepCfg,
    cfg_schema_version="1.1",
    tag="two_qubit/idle_zz_flux_dep",
    result_builder=restore_result,
)


class IdleZZFluxDepExp(Experiment[IdleZZFluxDepResult, IdleZZFluxDepCfg]):
    """Compare the target's Ramsey fringes with the spectator in I and Xπ at each bias."""

    RUN_SPEC: ClassVar[RunSpec[IdleZZFluxDepResult, IdleZZFluxDepCfg]] = RunSpec(
        tag="two_qubit/idle_zz_flux_dep",
        result_type=IdleZZFluxDepResult,
        cfg_type=IdleZZFluxDepCfg,
        cfg_schema_version="1.1",
        native_v3=_NATIVE_V3,
        labber_builder=partial(phase_labber_variables, _NATIVE_V3),
    )

    def run(
        self, config: IdleZZFluxDepCfg, *, context: RunContext
    ) -> IdleZZFluxDepResult:
        """Set each bias, then acquire reset if set → spectator I/Xπ → target Ramsey.

        At every bias, each repetition scans the delays in hardware and takes I
        then Xπ at every delay. Biases follow the given order; completion and
        Stop leave the source where it is. Return unnormalized counts of the
        completed rounds. dc_device must name a device in context.devices.
        """
        # 1. Round the delays to hardware time and keep the two qubits' tones.
        dc_values = sweep2array(config.dc)
        delay_sweep = round_sweep_dict(config.delay, "time", {"soccfg": context.soccfg})
        delays = sweep2array(delay_sweep)
        pi2_cfg, spectator_cfg = config.played_pulses()
        readout_cfg, reset_cfg = select_pair_tones(
            config.readout, config.reset, config.qubit1_tone, config.qubit2_tone
        )
        # 2. Reps → delay → spectator I/Xπ, all in hardware and the same at each bias.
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

        # 3. Show the latest bias's fringes and their difference above the map.
        update_view = _show_live(
            context.plots, config, dc_values, delays, reducer=reducer
        )

        # 4. Step the external source and run the whole delay scan at each bias.
        buffer = SignalBuffer(
            (len(dc_values), len(delays), 2, *reducer.feature_shape),
            dtype=np.float64,
            on_update=update_view,
        )
        with Schedule(buffer, scope=context.scope) as sched:
            for dc_value, step in sched.scan("dc", dc_values.tolist()):
                set_flux(
                    context.devices[config.dc_device],
                    dc_value,
                    unit=config.dc_unit,
                    stop=context.scope.stop,
                )
                run_acquire_reduced(
                    step,
                    prog,
                    context.soc,
                    reducer=reducer,
                    rounds=config.rounds,
                    options=RunOptions(),
                )
        stats = PairStats(buffer.array.swapaxes(1, 2), classes=reducer.classes)
        return IdleZZFluxDepResult(dc_values=dc_values, delays=delays, stats=stats)

    def analyze(
        self,
        source: RunRecord[IdleZZFluxDepCfg, IdleZZFluxDepResult],
        options: IdleZZFluxDepOptions,
        *,
        plots: Plots,
    ) -> None:
        """Fit both fringes at each bias on their own and plot ζ against bias.

        Bars are ±1 fit standard error. A bias has no ζ if a branch is
        incomplete, its fit failed, it shows no clear fringe, or the sign of its
        fringe is unknown or doubtful because the fringe is faster than twice
        the detuning. The line breaks there and the figure counts such biases. All classes count in the contrast denominator.
        The saved cfg supplies the target, detuning and bias settings; if missing,
        or if the scan axes do not match, raise ValueError. Nothing is written back.
        """
        cfg, result = source.cfg, source.result
        if cfg is None:
            raise ValueError("Idle ZZ analysis requires the saved cfg")
        biases = len(result.dc_values)
        stats = result.stats
        if stats.shape[:-2] != (biases, 2, cfg.delay.expts):
            raise ValueError("Idle ZZ scan axes must be bias × spectator × delay")
        # 1. Undo readout errors if both saved tables are usable, then fit each branch.
        contrast, sem, corrected = target_contrast(
            stats, cfg.target, correct=options.readout_correction
        )
        shots = stats.count.sum(axis=(-2, -1))
        shifts, errors = np.full((2, biases), np.nan)
        for bias in range(biases):
            idle, flipped = (
                fit_branch(
                    result.delays,
                    contrast[bias, branch],
                    sem[bias, branch],
                    shots[bias, branch],
                    detune=cfg.detune,
                )
                for branch in range(2)
            )
            shift = zz_shift_khz(idle, flipped)
            if shift is not None and all(
                isinstance(fit, BranchFit) and _is_usable(fit, cfg.detune)
                for fit in (idle, flipped)
            ):
                shifts[bias], errors[bias] = shift

        # 2. Draw ζ against bias; NaN breaks the line.
        fig, ax = plots.subplots(num="zeta", figsize=(12, 9), layout="constrained")
        _draw_title(fig)
        ax.set_title(_pair_text(cfg), loc="left")
        note = "Readout corrected" if corrected else "Readout uncorrected"
        ax.set_title(f"{note} · ±1 fit SE", loc="right", fontsize=12)
        spectator = _spectator(cfg)
        ax.set_ylabel(
            f"ζ = f({spectator} in e) − f({spectator} in g)  (kHz)", fontsize=15
        )
        display = bias_display(result.dc_values, cfg.dc_unit)
        biases_shown = result.dc_values * display.factor
        ax.set_xlabel(f"Coupler bias ({display.unit})", fontsize=15)
        ax.axhline(0, color=_ZERO_LINE_COLOR, linestyle=(0, (4, 4)), linewidth=1.3)
        ax.errorbar(
            biases_shown,
            shifts,
            yerr=errors,
            color=_DIFFERENCE_COLOR,
            marker="o",
            markersize=5.5,
            capsize=_CAP_SIZE,
        )
        # Keep the whole scan in view when the first or last biases have no ζ.
        ax.update_datalim([(value, 0.0) for value in biases_shown], updatey=False)
        ax.autoscale_view()
        notes = []
        before = bias_before_run(source.metadata, cfg.dc_device)
        if before is not None:
            notes.append(f"Bias before this Run = {display.text(before)}")
        missing = int(np.isnan(shifts).sum())
        if missing:
            notes.append(f"No ζ at {missing} of {biases} biases")
        if notes:
            fig.supxlabel(" · ".join(notes), fontsize=13)
