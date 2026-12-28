"""Heralded conditional spectroscopy repeated at each coupler bias."""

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
from zcu_tools.experiment.v2.utils.populations import can_correct_readout
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    CZGate,
    Pulse,
    Reset,
    SweepCfg,
    TimelineBuilder,
)
from zcu_tools.program.v2.modules import MuxReadout
from zcu_tools.program.v2.read_axes import product_sums
from zcu_tools.utils.process import minus_background

from zcu_lab.v2.support import live_heatmap
from zcu_lab.v2.support.device import set_flux
from zcu_lab.v2.support.flux_alignment import FluxLines
from zcu_lab.v2.support.paired_counts import validate_classified_tones

from .._conditional_spectra import heralded_return_spectra
from .._coupler_alignment import (
    SpectroscopyFluxDepOptions,
    align_coupler_flux,
)
from .._coupler_bias import BiasDisplay, bias_before_run, bias_display
from .._phase_persistence import phase_labber_variables
from .._readout import HeraldedPairStats, PairCountsResult, select_pair_tones


@dataclass(frozen=True)
class HeraldedSpectroscopyFluxDepResult(PairCountsResult):
    """Unnormalized float64 counts (D, F, 4, C1, C2, C1, C2) with their D biases and F RFs.

    dc_values are the biases in the source's own unit, in scan order;
    frequencies are the probe RFs in MHz. The third sums axis is the X mask
    played after the herald: II, IX, XI, XX on Qubit1, Qubit2. Then come herald
    Qubit1 and Qubit2, and terminal Qubit1 and Qubit2, with C1 and C2 classes listed in stats.classes.
    Completed
    rounds accumulate without averaging and survive cancellation; unmeasured
    points stay NaN.
    """

    dc_values: Annotated[NDArray[np.float64], DataMeta("DC source value", unit="a.u.")]
    frequencies: Annotated[NDArray[np.float64], DataMeta("Probe frequency", unit="MHz")]
    stats: Annotated[
        HeraldedPairStats,
        DataMeta(
            "Class counts",
            dims=(
                "DC source value",
                "Probe frequency",
                "X mask",
                "Herald Qubit1",
                "Herald Qubit2",
                "Terminal Qubit1",
                "Terminal Qubit2",
            ),
            unit="count",
        ),
    ]


class HeraldedSpectroscopyFluxDepCfg(ConfigBase):
    """Optional reset, herald, X mask, two-line probe, double Xπ, readout.

    Every bias repeats this whole RF scan with the same pulses. dc_device names
    a connected source and dc is in dc_unit, which must match the source.

    The herald and the terminal readout are the same module, whose post_delay is
    the wait before the mask. The scan replaces the RF of both gate pulses with
    one common value in MHz and keeps their other settings. The tone indices
    address the full readout, of which only those two tones are played.
    Each qubit needs a linear, circle or centroid3 classifier. Reset
    takes ordinary modules, not a herald filter.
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
            description="Rabi-calibrated Qubit1 flip for the X mask and before readout.",
        ),
    ]
    x180_qubit2: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit2 Xπ",
            description="Rabi-calibrated Qubit2 flip for the X mask and before readout.",
        ),
    ]
    gate: Annotated[
        CZGate.Cfg,
        FieldMeta(
            label="Gate",
            description="Play both CZ pulses as the probe at the scanned common RF.",
        ),
    ]
    readout: Annotated[
        MuxReadout.Cfg,
        FieldMeta(
            label="Mux readout",
            description="Enter the full mux module used for the herald and the terminal readout, with both qubits classified.",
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
    frequency: Annotated[
        SweepCfg,
        FieldMeta(
            label="Common probe RF frequency",
            unit="MHz",
            description="Enter the RF sweep that both probe pulses follow.",
        ),
    ]
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter attempted shots per frequency and X mask in one round at each bias.",
        ),
    ] = Field(gt=0)
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter how many times to repeat the RF scan at each bias.",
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
        """Require both calibrated tones and each probe on its qubit's Xπ generator."""
        validate_classified_tones(self.readout, self.qubit1_tone, self.qubit2_tone)
        if (
            self.gate.pulse_qubit1.ch != self.x180_qubit1.ch
            or self.gate.pulse_qubit2.ch != self.x180_qubit2.ch
        ):
            raise ValueError("Each probe must use its qubit's calibrated Xπ generator")
        return self


def restore_result(
    data: GroupedLoadData[HeraldedSpectroscopyFluxDepCfg],
) -> HeraldedSpectroscopyFluxDepResult:
    """Restore summed counts with their bias and frequency axes from a Native major 3 file.

    Files without counts or class labels raise ValueError. The loaded data is not
    changed and no raw IQ is reconstructed.
    """
    sums = data.variable("sums")
    return HeraldedSpectroscopyFluxDepResult(
        dc_values=sums.axes[6].astype(np.float64),
        frequencies=sums.axes[5].astype(np.float64),
        stats=HeraldedPairStats(
            sums.z, classes=data.run_values.readout_classes("stats.classes")
        ),
    )


_STATES = ("gg", "ge", "eg", "ee")  # Herald XOR X mask, on Qubit1, Qubit2.
_RETURNS = ("ee", "eg", "ge", "gg")  # What the double Xπ makes of each state.


def _by_mask(counts: NDArray[np.float64]) -> NDArray[np.float64]:
    """Combine the two hardware mask loops into II, IX, XI, XX order."""
    return counts.reshape(*counts.shape[:-6], 4, *counts.shape[-4:])


def _draw_maps(
    plots: Plots,
    dc_values: NDArray[np.float64],
    frequencies: NDArray[np.float64],
    *,
    display: BiasDisplay,
    corrected: bool,
) -> tuple[Figure, Callable[[NDArray[np.float64]], None]]:
    """Create the empty 2 × 2 maps and return them with the function that fills them.

    That function takes the (4, D, F) return probabilities in _STATES order. It
    subtracts each bias spectrum's median, leaves NaN blank and sets one color
    scale for all four maps.
    """
    fig, _ = plots.subplots(
        2,
        2,
        num="maps",
        sharex=True,
        sharey=True,
        figsize=(12, 9),
        layout="constrained",
    )
    fig.suptitle("Heralded conditional spectroscopy versus coupler bias", fontsize=15)
    viewers = []
    for ax, state, back in zip(fig.axes, _STATES, _RETURNS, strict=True):
        ax.set_title(f"{state} → P({back})")
        ax.grid(False)
        viewers.append(live_heatmap(ax, clim=(0, 1), cmap="viridis"))
    for ax in fig.axes[2:]:
        ax.set_xlabel(f"Coupler bias ({display.unit})")
    for ax in fig.axes[::2]:
        ax.set_ylabel("Common probe RF (MHz)")
        ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    panels = tuple(fig.axes)
    images = [ax.images[0] for ax in panels]
    note = "\nReadout corrected" if corrected else ""
    fig.colorbar(
        images[0],
        ax=panels,
        label=f"Joint probability after double Xπ − median over RF{note}",
        pad=0.02,
    )

    def fill(maps: NDArray[np.float64]) -> None:
        # The saved Xπ pulses work at some biases only. Without the subtraction, that
        # bright band takes most of the color scale and hides the transitions.
        contrast = minus_background(maps, axis=2)
        for viewer, values in zip(viewers, contrast, strict=True):
            viewer.set(dc_values * display.factor, frequencies, values)
        measured = contrast[np.isfinite(contrast)]
        if measured.size:
            for image in images:
                image.set_clim(measured.min(), measured.max())

    return fig, fill


def _draw_alignment(fig: Figure, alignment: FluxLines, display: BiasDisplay) -> None:
    """Mark both symmetric biases on every map, or say why there are none."""
    if alignment.failure is not None:
        fig.supxlabel(f"Not aligned: {alignment.failure}", fontsize=13, color="#a02020")
    if alignment.lines is None:
        return
    lines = alignment.lines
    for ax in fig.axes[:4]:
        ax.axvline(
            lines.flux_int * display.factor, color="blue", ls="--", label="Integer flux"
        )
        ax.axvline(
            lines.flux_half * display.factor, color="red", ls="--", label="Half flux"
        )
    fig.legend(handles=fig.axes[0].get_lines(), loc="upper right", ncols=2)
    fig.supxlabel(
        f"Integer flux = {display.text(lines.flux_int)} · "
        f"Half flux = {display.text(lines.flux_half)} · "
        f"Flux period = {display.text(lines.flux_period)}",
        fontsize=13,
    )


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
                    label="Probe frequency",
                    unit="Hz",
                    field_name="frequencies",
                    scale=1e6,
                ),
                VariableAxisSpec(
                    label="DC source value", unit="a.u.", field_name="dc_values"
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
    result_type=HeraldedSpectroscopyFluxDepResult,
    cfg_type=HeraldedSpectroscopyFluxDepCfg,
    cfg_schema_version="1.1",
    tag="two_qubit/conditional_spectroscopy_flux_dep_heralded",
    result_builder=restore_result,
    run_values=(ReadoutClassesSpec(field_name="stats.classes"),),
)


class HeraldedSpectroscopyFluxDepExp(
    Experiment[HeraldedSpectroscopyFluxDepResult, HeraldedSpectroscopyFluxDepCfg]
):
    """Follow the four transitions over the coupler bias, named by herald XOR X mask."""

    # ADR-0093: classify during acquisition and persist the joint class counts.
    RUN_SPEC: ClassVar[
        RunSpec[HeraldedSpectroscopyFluxDepResult, HeraldedSpectroscopyFluxDepCfg]
    ] = RunSpec(
        tag="two_qubit/conditional_spectroscopy_flux_dep_heralded",
        result_type=HeraldedSpectroscopyFluxDepResult,
        cfg_type=HeraldedSpectroscopyFluxDepCfg,
        cfg_schema_version="1.1",
        native_v3=_NATIVE_V3,
        labber_builder=partial(phase_labber_variables, _NATIVE_V3),
    )

    def run(
        self, config: HeraldedSpectroscopyFluxDepCfg, *, context: RunContext
    ) -> HeraldedSpectroscopyFluxDepResult:
        """Set each bias, then acquire reset if set → herald → X mask → probe → double Xπ → readout.

        At every bias, each repetition scans the RF in hardware and takes the
        masks II, IX, XI and XX at every RF. Biases follow the given order;
        completion and Stop leave the source where it is. Return unnormalized
        counts of the completed rounds. dc_device must name a device in
        context.devices.
        """
        # 1. Plan both axes and keep only the two qubits' tones.
        dc_values = sweep2array(config.dc)
        frequencies = sweep2array(config.frequency)
        readout_cfg, _ = select_pair_tones(
            config.readout, None, config.qubit1_tone, config.qubit2_tone
        )

        # 2. Compile the frequency and both mask loops before sizing the buffer.
        builder = TimelineBuilder(
            context.soccfg, reps=config.reps, relax_delay=config.relax_delay
        )
        frequency = builder.add_sweep("frequency", config.frequency)
        builder.add_loop("mask_qubit1", 2)  # 0 = I, 1 = Xπ
        builder.add_loop("mask_qubit2", 2)  # 0 = I, 1 = Xπ (inner)
        x180_qubit1 = Pulse("x180_qubit1", config.x180_qubit1)
        x180_qubit2 = Pulse("x180_qubit2", config.x180_qubit2)
        readout = MuxReadout("readout", readout_cfg)
        if config.reset is not None:
            builder.emit(Reset("reset", config.reset, terminal=readout))
        builder.emit(readout, tag="herald")

        # Flip each qubit that its mask selects; I waits as long as Xπ.
        builder.fork("default", into=["mask_qubit1", "mask_qubit2"])
        with (
            builder.branch(
                by="mask_qubit1", align_timeline=True, timeline="mask_qubit1"
            ) as cases,
            cases.case(1),
        ):
            builder.emit(x180_qubit1)
        with (
            builder.branch(
                by="mask_qubit2", align_timeline=True, timeline="mask_qubit2"
            ) as cases,
            cases.case(1),
        ):
            builder.emit(x180_qubit2)
        builder.join("mask_qubit1", "mask_qubit2", into="default")

        # Drive both lines at the scanned RF.
        builder.fork("default", into=["probe_qubit1", "probe_qubit2"])
        for name, pulse in (
            ("probe_qubit1", config.gate.pulse_qubit1),
            ("probe_qubit2", config.gate.pulse_qubit2),
        ):
            builder.emit(Pulse(name, pulse, freq=frequency), timeline=name)
        builder.join("probe_qubit1", "probe_qubit2", into="default")

        # Start both contrast flips together and read after the longer one.
        builder.fork("default", into=["contrast_qubit1", "contrast_qubit2"])
        builder.emit(x180_qubit1, timeline="contrast_qubit1")
        builder.emit(x180_qubit2, timeline="contrast_qubit2")
        builder.join("contrast_qubit1", "contrast_qubit2", into="default")
        builder.emit(readout, tag="terminal")
        prog = builder.build()
        reducer = product_sums(prog, HeraldedPairStats.axes)
        empty = HeraldedPairStats(
            np.empty((0, *reducer.feature_shape)), classes=reducer.classes
        )
        corrected = can_correct_readout(empty)

        # 3. Show the four maps. The plot thread copies what it receives, so convert
        # only new biases instead of handing it all counts (260 MB by default).
        fig, fill = _draw_maps(
            context.plots,
            dc_values,
            frequencies,
            display=bias_display(dc_values, config.dc_unit),
            corrected=corrected,
        )
        fig.show()
        maps = np.full((4, len(dc_values), len(frequencies)), np.nan)
        unfinished = 0

        @context.plots.on_plot_thread
        def update_view(values: NDArray[np.float64]) -> tuple[Artist, ...]:
            fill(values)
            return (fig,)

        def convert_new_biases(sums: NDArray[np.float64]) -> None:
            nonlocal unfinished
            # Biases are measured in order, and a round fills every cell of its bias.
            started = np.count_nonzero(np.isfinite(sums[:, 0, 0, 0, 0, 0, 0, 0]))
            for bias in range(unfinished, started):
                stats = HeraldedPairStats(_by_mask(sums[bias]), classes=reducer.classes)
                maps[:, bias], _ = heralded_return_spectra(stats)
            unfinished = started - 1  # The last bias can still gain rounds.
            update_view(maps)

        # 4. Step the external source and run the whole RF scan at each bias.
        buffer = SignalBuffer(
            (len(dc_values), len(frequencies), 2, 2, *reducer.feature_shape),
            dtype=np.float64,
            on_update=convert_new_biases,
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
        return HeraldedSpectroscopyFluxDepResult(
            dc_values=dc_values,
            frequencies=frequencies,
            stats=HeraldedPairStats(_by_mask(buffer.array), classes=reducer.classes),
        )

    def analyze(
        self,
        source: RunRecord[
            HeraldedSpectroscopyFluxDepCfg, HeraldedSpectroscopyFluxDepResult
        ],
        options: SpectroscopyFluxDepOptions,
        *,
        plots: Plots,
    ) -> FluxLines:
        """Draw the four maps and align both symmetric biases if both are guessed.

        Only g/e heralds count; all terminal classes enter the denominator. The
        maps remain when the alignment fails, and the figure gives the reason. A
        missing cfg or mismatched count axes raise ValueError.
        """
        cfg, result = source.cfg, source.result
        if cfg is None:
            raise ValueError(
                "Heralded conditional spectroscopy analysis requires the saved cfg"
            )
        if result.stats.shape[:-4] != (cfg.dc.expts, cfg.frequency.expts, 4):
            raise ValueError(
                "Expected bias × frequency × X mask before the four class axes"
            )
        # 1. Undo readout errors for each mask before grouping by starting state.
        correct = options.readout_correction
        corrected = correct and can_correct_readout(result.stats)
        maps, _ = heralded_return_spectra(result.stats, correct=correct)
        display = bias_display(result.dc_values, cfg.dc_unit)
        alignment = align_coupler_flux(result.dc_values, maps, options, display)

        # 2. Draw the Live maps with both symmetric biases, or the reason for none.
        fig, fill = _draw_maps(
            plots,
            result.dc_values,
            result.frequencies,
            display=display,
            corrected=corrected,
        )
        fill(maps)
        _draw_alignment(fig, alignment, display)
        before = bias_before_run(source.metadata, cfg.dc_device)
        if before is not None:
            fig.suptitle(
                f"{fig.get_suptitle()}\nBias before this Run = {display.text(before)}"
            )
        return alignment
