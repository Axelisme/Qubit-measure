from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, Any, ClassVar

import numpy as np
from matplotlib.artist import Artist
from numpy.typing import NDArray
from pydantic import Field
from pydantic.dataclasses import dataclass as pydantic_dataclass
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.datafile import Axis, Variable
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
from zcu_tools.experiment.v2.runtime import run_acquire_reduced
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.experiment.v2.utils.snr import snr_as_signal
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    Pulse,
    PulseReadout,
    Readout,
    Reset,
    SweepCfg,
    TimelineBuilder,
    sweep2param,
)
from zcu_tools.program.v2.read_axes import product_sums
from zcu_tools.utils.process import SmoothingOptions, SmoothMethod, smooth_signal_nd

from zcu_lab.v2.support import live_heatmap

from .._stats import ReadoutStats, check_score_source, readout_scores


@dataclass(frozen=True)
class FreqGainResult(BaseResult):
    """Sweep coordinates and either cubic g/e IQ statistics or historical SNR.

    stats holds ordered g/e preparations at each setting. skew_penalty records
    the weight used to project those moments to SNR. A score-only source has
    saved_scores instead; loading it does not infer moments or a penalty.
    """

    freqs: Annotated[NDArray[np.float64], DataMeta("Frequency", unit="MHz")]
    gains: Annotated[NDArray[np.float64], DataMeta("Gain", unit="a.u.")]
    saved_scores: Annotated[
        NDArray[np.float64] | None,
        DataMeta("Signal", dims=("Frequency", "Gain"), unit="a.u."),
    ] = None
    stats: Annotated[
        ReadoutStats | None,
        DataMeta("IQ sums", dims=("Prepared State", "Frequency", "Gain")),
    ] = None
    skew_penalty: Annotated[float | None, DataMeta("Skew penalty", dims=())] = None

    def __post_init__(self) -> None:
        check_score_source(self.stats, self.saved_scores, self.skew_penalty, ge_axis=0)

    @property
    def signals(self) -> NDArray[np.float64]:
        """Return the SNR in sweep order, using the recorded penalty for cubic statistics."""
        return readout_scores(
            self.stats, self.saved_scores, self.skew_penalty, ge_axis=0
        )


def _labber_scores(result: FreqGainResult) -> dict[str, Variable]:
    axes = (
        Axis("Frequency", "Hz", result.freqs * 1e6),
        Axis("Gain", "a.u.", result.gains),
    )
    return {"data": Variable(result.signals, axes, "a.u.")}


@pydantic_dataclass(frozen=True)
class FreqGainAnalyzeOptions:
    smooth: float = 1.0
    smooth_method: SmoothMethod = "wavelet"
    wavelet: str = "sym4"
    wavelet_level: int = 0


@dataclass(frozen=True)
class FreqGainAnalysis:
    best_freq: float
    best_gain: float


class FreqGainCfg(ConfigBase):
    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Choose the qubit reset before preparation, or leave blank to skip reset.",
        ),
    ] = None
    qub_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit π pulse",
            description="Select the calibrated π pulse used to prepare the excited branch.",
        ),
    ]
    readout: Annotated[
        PulseReadout.Cfg,
        FieldMeta(
            label="Readout",
            description="Select the resonator pulse and ADC timing for reading each qubit preparation.",
        ),
    ]
    freq: Annotated[
        SweepCfg,
        FieldMeta(
            label="Readout frequency",
            unit="MHz",
            decimals=3,
            description="Enter the sweep of the readout frequency in MHz.",
        ),
    ]
    gain: Annotated[
        SweepCfg,
        FieldMeta(
            label="Readout gain",
            unit="a.u.",
            decimals=5,
            description="Enter the sweep of the readout pulse gain in a.u.",
        ),
    ]
    skew_penalty: Annotated[
        float,
        FieldMeta(
            label="IQ skew penalty weight",
            unit="a.u.",
            decimals=3,
            description="Set the penalty weight for asymmetric IQ distributions; zero disables the penalty.",
        ),
    ] = Field(default=0.0, ge=0.0)

    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter the number of shots per qubit preparation and setting in each round.",
        ),
    ]
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Number of software acquisition rounds.",
        ),
    ] = 1
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Qubit relaxation wait",
            unit="µs",
            decimals=3,
            description="Enter the qubit relaxation time in µs to wait after each preparation and readout.",
        ),
    ]


class FreqGainExp(Experiment[FreqGainResult, FreqGainCfg]):
    Options: ClassVar[type[FreqGainAnalyzeOptions]] = FreqGainAnalyzeOptions

    RUN_SPEC: ClassVar[RunSpec[FreqGainResult, FreqGainCfg]] = RunSpec(
        tag="twotone/ge/ro_optimize/freq_gain",
        result_type=FreqGainResult,
        cfg_type=FreqGainCfg,
        cfg_schema_version="3.0",
        labber_builder=_labber_scores,
        native_v3=AxesSpec(
            axes=(
                AxesSpec.Axis("gains", label="Gain", unit="a.u."),
                AxesSpec.Axis("freqs", label="Frequency", unit="Hz", scale=1e6),
            ),
            z=AxesSpec.Z("saved_scores", label="Signal", unit="a.u.", dtype=np.float64),
            result_type=FreqGainResult,
            cfg_type=FreqGainCfg,
            cfg_schema_version="3.0",
            tag="twotone/ge/ro_optimize/freq_gain",
        ),
    )

    def run(
        self,
        cfg: FreqGainCfg,
        *,
        context: RunContext,
        acquire_kwargs: dict[str, Any] | None = None,
    ) -> FreqGainResult:
        """Measure readout SNR over a frequency-by-gain grid.

        At each point, apply the optional reset, omit or apply qub_pulse,
        then read out. Configure qub_pulse for the intended excitation.
        Return frequencies in MHz, gains in a.u. within [-1, 1] and moment-based SNR
        shaped (Nfreq, Ngain), optionally reduced by skew_penalty for distorted
        IQ distributions. This score is not assignment fidelity.
        acquire_kwargs is forwarded to run_acquire_reduced.
        """
        # 1. Prepare both readout axes on the pulse generator's hardware grid.
        soc, soccfg = context.soc, context.soccfg
        cfg = deepcopy(cfg)

        freqs = sweep2array(
            cfg.freq,
            "freq",
            {"soccfg": soccfg, "gen_ch": cfg.readout.gen_ch},
        )
        gains = sweep2array(
            cfg.gain,
            "gain",
            {"soccfg": soccfg, "gen_ch": cfg.readout.gen_ch},
        )

        # 2. Retain one separation score per frequency/gain pair.
        fig, ax = context.plots.subplots(num="measurement")
        fig.suptitle("Readout frequency and gain sweep")
        ax.set(xlabel="Readout frequency (MHz)", ylabel="Readout gain (a.u.)")
        ax.grid(False)
        heatmap = live_heatmap(ax)
        fig.colorbar(ax.images[0], ax=ax, label="g/e IQ separation SNR")

        @context.plots.on_plot_thread
        def update(sums: NDArray[np.float64]) -> tuple[Artist, ...]:
            """Refresh the measurement artists from the current acquired data."""
            score = snr_as_signal(sums, skew_penalty=cfg.skew_penalty)
            return heatmap.set(freqs, gains, np.abs(score))

        fig.show()
        moments = SignalBuffer(
            (2, len(freqs), len(gains), 10),
            dtype=np.float64,
            on_update=update,
        )

        # 3. Compare pulse-off/on branches while sweeping both readout knobs in hardware.
        with Schedule(moments, scope=context.scope) as sched:
            freq_sweep = cfg.freq
            freq_param = sweep2param("freq", freq_sweep)
            cfg.readout.set_param("freq", freq_param)

            gain_sweep = cfg.gain
            gain_param = sweep2param("gain", gain_sweep)
            cfg.readout.set_param("gain", gain_param)

            builder = TimelineBuilder(
                soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay
            )
            builder.add_loop("ge", 2)
            builder.add_sweep("freq", freq_sweep)
            builder.add_sweep("gain", gain_sweep)
            if cfg.reset is not None:
                builder.emit(Reset("reset", cfg.reset))
            with (
                builder.branch(by="ge", align_timeline=False) as cases,
                cases.case(1),
            ):
                builder.emit(Pulse("qub_pulse", cfg.qub_pulse))
            builder.emit(Readout("readout", cfg.readout))
            program = builder.build()
            run_acquire_reduced(
                sched,
                program,
                soc,
                reducer=product_sums(program, ReadoutStats.axes),
                rounds=cfg.rounds,
                **(acquire_kwargs or {}),
            )

        return FreqGainResult(
            freqs,
            gains,
            stats=ReadoutStats(moments.array),
            skew_penalty=cfg.skew_penalty,
        )

    def analyze(
        self,
        source: RunRecord[FreqGainCfg, FreqGainResult],
        options: FreqGainAnalyzeOptions,
        *,
        plots: Plots,
    ) -> FreqGainAnalysis:
        """Select the joint maximum of the smoothed frequency/gain SNR map.

        options controls smoothing; unmeasured NaN scores become zero before
        smoothing. Return best_freq in MHz and best_gain in a.u. within [-1, 1], and
        publish the figure. source.cfg may be None.
        """
        # 1. Select the frequency-gain pair maximizing the smoothed readout-separation map.
        result = source.result
        freqs, gains, signals = result.freqs, result.gains, result.signals

        snrs = np.abs(signals)

        # fill NaNs with zeros
        snrs[np.isnan(snrs)] = 0.0

        snrs = smooth_signal_nd(
            snrs,
            options=SmoothingOptions(
                method=options.smooth_method,
                sigma=options.smooth,
                wavelet=options.wavelet,
                wavelet_level=options.wavelet_level,
            ),
            axes=(0, 1),
        )

        max_freq_id, max_gain_id = np.unravel_index(np.argmax(snrs), snrs.shape)
        max_freq = float(freqs[max_freq_id])
        max_gain = float(gains[max_gain_id])
        max_snr = float(snrs[max_freq_id, max_gain_id])

        # 2. Mark the selected setting on the measured SNR map.
        fig, ax = plots.subplots(num="fit", figsize=config.figsize)
        fig.suptitle("Readout frequency and gain sweep")
        ax.set(xlabel="Readout frequency (MHz)", ylabel="Readout gain (a.u.)")
        ax.grid(False)
        (image,) = live_heatmap(ax).set(freqs, gains, np.abs(signals))
        fig.colorbar(image, ax=ax, label="g/e IQ separation SNR")
        ax.scatter(max_freq, max_gain, color="C3", edgecolors="white")
        ax.set_title(
            f"Selected setting (red dot): {max_freq:.6g} MHz, {max_gain:.4g} a.u.\n"
            f"Selection SNR = {max_snr:.2f}"
        )

        return FreqGainAnalysis(max_freq, max_gain)
