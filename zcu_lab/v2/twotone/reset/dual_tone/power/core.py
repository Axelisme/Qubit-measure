from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from matplotlib.artist import Artist
from numpy.typing import NDArray
from pydantic.dataclasses import dataclass as pydantic_dataclass
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.datafile import variable_from_array
from zcu_tools.experiment import (
    AxesSpec,
    BaseResult,
    DataMeta,
    Experiment,
    RunSpec,
    config,
)
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime import run_acquire
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    Pulse,
    Readout,
    Reset,
    SweepCfg,
    TimelineBuilder,
    TwoPulseReset,
)
from zcu_tools.utils.process import SmoothingOptions, SmoothMethod, smooth_signal_nd

from zcu_lab.v2.support import live_heatmap

_TITLE = "Dual-tone reset gains"
_XLABEL = "Tone 1 gain (a.u.)"
_YLABEL = "Tone 2 gain (a.u.)"
_COLOR_LABEL = "|Mean IQ − low-gain corner IQ| (a.u.)"


@dataclass(frozen=True)
class PowerResult(BaseResult):
    """gain in a.u. within [-1, 1] axes and mean complex IQ (gain1, gain2)."""

    gains1: Annotated[NDArray[np.float64], DataMeta("Power1", unit="a.u.")]
    gains2: Annotated[NDArray[np.float64], DataMeta("Power2", unit="a.u.")]
    signals: Annotated[
        NDArray[np.complex128],
        DataMeta(
            "Signal",
            dims=(
                "Power1",
                "Power2",
            ),
            unit="a.u.",
        ),
    ]


@pydantic_dataclass(frozen=True)
class PowerAnalyzeOptions:
    smooth: float = 1.0
    smooth_method: SmoothMethod = "wavelet"
    wavelet: str = "sym4"
    wavelet_level: int = 0
    xname: str | None = None
    yname: str | None = None


@dataclass(frozen=True)
class PowerAnalysis:
    gain1: float
    gain2: float


class PowerCfg(ConfigBase):
    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Select a preparation reset before each shot, or leave blank to skip it.",
        ),
    ] = None
    init_pulse: Annotated[
        Pulse.Cfg | None,
        FieldMeta(
            label="Preparation pulse",
            description="Select the pulse after preparation reset, such as calibrated Xπ, or leave blank to skip it.",
        ),
    ] = None
    tested_reset: Annotated[
        TwoPulseReset.Cfg,
        FieldMeta(
            label="Tested reset",
            description="Fill in the two simultaneous reset pulses at calibrated RF frequencies and fixed durations.",
        ),
    ]
    readout: Annotated[
        Readout.Cfg,
        FieldMeta(
            label="Readout",
            description="Fill in the calibrated resonator readout for the end of each shot.",
        ),
    ]
    gain1: Annotated[
        SweepCfg,
        FieldMeta(
            label="Tone 1 gain",
            unit="a.u.",
            description="Enter the signed drive gain range for pulse 1 (a.u.).",
        ),
    ]
    gain2: Annotated[
        SweepCfg,
        FieldMeta(
            label="Tone 2 gain",
            unit="a.u.",
            description="Enter the signed drive gain range for pulse 2 (a.u.).",
        ),
    ]

    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter the shots per sweep point and sequence branch in each acquisition round (count).",
        ),
    ]
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter the number of acquisition rounds to average (count).",
        ),
    ] = 1
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Relax delay",
            unit="µs",
            decimals=3,
            description="Enter the delay after each shot to let the qubit relax (µs).",
        ),
    ]


class PowerExp(Experiment[PowerResult, PowerCfg]):
    Options: ClassVar[type[PowerAnalyzeOptions]] = PowerAnalyzeOptions

    RUN_SPEC: ClassVar[RunSpec[PowerResult, PowerCfg]] = RunSpec(
        tag="twotone/reset/dual_tone/power",
        result_type=PowerResult,
        cfg_type=PowerCfg,
        cfg_schema_version="3.0",
        labber_builder=lambda result: {
            "data": variable_from_array(result.save(), "Signal")
        },
        native_v3=AxesSpec(
            axes=(
                AxesSpec.Axis("gains2", label="Power2", unit="a.u."),  # inner
                AxesSpec.Axis("gains1", label="Power1", unit="a.u."),  # outer
            ),
            z=AxesSpec.Z("signals", label="Signal", unit="a.u."),
            result_type=PowerResult,
            cfg_type=PowerCfg,
            cfg_schema_version="3.0",
            tag="twotone/reset/dual_tone/power",
        ),
    )

    def run(self, cfg: PowerCfg, *, context: RunContext) -> PowerResult:
        """Measure the dual-tone reset response across both pulse gains.

        Apply optional reset and initialization, start the two gain-swept
        reset pulses together, then read out after the longer pulse finishes.
        Return gains in a.u. within [-1, 1] and mean complex IQ shaped (Ngain1, Ngain2).
        The display uses the minimum-gain corner as background; this contrast
        is not a calibrated reset fidelity.
        """
        # 1. Prepare each reset pulse's gain grid on its own generator channel.
        cfg = deepcopy(cfg)
        soc, soccfg = context.soc, context.soccfg

        reset_cfg = cfg.tested_reset
        gains1 = sweep2array(
            cfg.gain1,
            "gain",
            {"soccfg": soccfg, "gen_ch": reset_cfg.pulse1_cfg.ch},
        )
        gains2 = sweep2array(
            cfg.gain2,
            "gain",
            {"soccfg": soccfg, "gen_ch": reset_cfg.pulse2_cfg.ch},
        )

        # 2. Display contrast relative to the minimum-gain corner in either scan direction.
        plots = context.plots
        fig, ax = plots.subplots(num="measurement")
        ax.set(xlabel=_XLABEL, ylabel=_YLABEL, title=_TITLE)
        viewer = live_heatmap(ax)
        fig.colorbar(ax.images[0], ax=ax, label=_COLOR_LABEL)
        ax.grid(False)

        @plots.on_plot_thread
        def update(data: NDArray[np.complex128]) -> tuple[Artist, ...]:
            """Refresh the measurement artists from the current acquired data."""
            # Use the minimum-power corner as the common contrast reference.
            ref_i = 0 if gains1[0] < gains1[-1] else -1
            ref_j = 0 if gains2[0] < gains2[-1] else -1
            contrast = np.abs(data - data[ref_i, ref_j])
            return viewer.set(gains1, gains2, contrast)

        fig.show()
        signals_buffer = SignalBuffer((len(gains1), len(gains2)), on_update=update)

        # 3. Measure reset response across both tone gains in one FPGA sweep.
        with Schedule(signals_buffer, scope=context.scope) as sched:
            builder = TimelineBuilder(
                soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay
            )
            gain1 = builder.add_sweep("gain1", cfg.gain1)
            gain2 = builder.add_sweep("gain2", cfg.gain2)
            if cfg.reset is not None:
                builder.emit(Reset("reset", cfg.reset))
            builder.emit(Pulse("init_pulse", cfg.init_pulse))
            builder.emit(
                TwoPulseReset(
                    "tested_reset", cfg.tested_reset, gain1=gain1, gain2=gain2
                )
            )
            builder.emit(Readout("readout", cfg.readout))
            run_acquire(sched, builder.build(), soc, rounds=cfg.rounds)

        return PowerResult(gains1, gains2, signals_buffer.array)

    def analyze(
        self,
        source: RunRecord[PowerCfg, PowerResult],
        options: PowerAnalyzeOptions,
        *,
        plots: Plots,
    ) -> PowerAnalysis:
        """Select reset gains from the smoothed, background-subtracted IQ map.

        options controls smoothing and optional axis names. Use the
        minimum-gain corner as background, then choose a peak or dip per axis
        according to the first corner's contrast relative to the map mean.
        Return gain1/gain2 in a.u. within [-1, 1] and publish fit; source.cfg may be None.
        """
        result = source.result

        gains1, gains2, signals = result.gains1, result.gains2, result.signals

        # 1. Resolve reset contrast relative to the minimum-power corner after smoothing.
        signals_smooth = smooth_signal_nd(
            signals,
            options=SmoothingOptions(
                method=options.smooth_method,
                sigma=options.smooth,
                wavelet=options.wavelet,
                wavelet_level=options.wavelet_level,
            ),
            axes=(0, 1),
        )

        ref_i = 0 if gains1[0] < gains1[-1] else -1
        ref_j = 0 if gains2[0] < gains2[-1] else -1
        amp2D = np.abs(signals_smooth - signals_smooth[ref_i, ref_j])

        # 2. Choose the gain pair at the contrast extremum indicated by the map background.
        if amp2D[0, 0] < np.mean(amp2D):
            gain1_opt = gains1[np.argmax(np.max(amp2D, axis=1))]
            gain2_opt = gains2[np.argmax(np.max(amp2D, axis=0))]
        else:
            gain1_opt = gains1[np.argmin(np.min(amp2D, axis=1))]
            gain2_opt = gains2[np.argmin(np.min(amp2D, axis=0))]

        # 3. Inspect the selected gain pair on the smoothed reset-contrast map.
        fig, ax = plots.subplots(num="fit", figsize=config.figsize)

        viewer = live_heatmap(ax)
        (image,) = viewer.set(gains1, gains2, np.abs(signals - signals[ref_i, ref_j]))
        fig.colorbar(image, ax=ax, label=_COLOR_LABEL)
        ax.grid(False)
        ax.scatter(
            gain1_opt,
            gain2_opt,
            color="white",
            edgecolors="black",
            s=64,
            marker="*",
            label=f"Selected gain pair = ({gain1_opt:.4g}, {gain2_opt:.4g}) a.u.",
        )
        ax.set(
            xlabel=_XLABEL if options.xname is None else f"{options.xname} · {_XLABEL}",
            ylabel=_YLABEL if options.yname is None else f"{options.yname} · {_YLABEL}",
            title=_TITLE,
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16))
        fig.tight_layout()

        return PowerAnalysis(gain1=float(gain1_opt), gain2=float(gain2_opt))
