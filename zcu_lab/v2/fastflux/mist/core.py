from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from matplotlib.artist import Artist
from matplotlib.image import NonUniformImage
from numpy.typing import NDArray
from pydantic.dataclasses import dataclass as pydantic_dataclass
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.experiment import AxesSpec, BaseResult, DataMeta, Experiment, RunSpec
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
)
from zcu_tools.utils.process import rotate2real

from zcu_lab.v2.support import live_heatmap


@dataclass(frozen=True)
class MistResult(BaseResult):
    """Mean IQ by flux and MIST pulse gains (normalized DAC units)."""

    flux_gains: Annotated[NDArray[np.float64], DataMeta("Flux Pulse Gain", unit="a.u.")]
    mist_gains: Annotated[NDArray[np.float64], DataMeta("Mist Pulse Gain", unit="a.u.")]
    signals: Annotated[
        NDArray[np.complex128],
        DataMeta("data", dims=("Flux Pulse Gain", "Mist Pulse Gain"), unit="a.u."),
    ]


@pydantic_dataclass(frozen=True)
class MistAnalyzeOptions:
    ac_coeff: Annotated[
        float | None,
        FieldMeta(
            label="Photon calibration coefficient",
            unit="photons / (a.u.)²",
            description="Enter a separately calibrated coefficient to plot photon number, or leave blank to plot squared MIST gain.",
        ),
    ] = None


def mist_signal2real(signals: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Return the real-valued measurement view of complex IQ without changing the input."""
    return rotate2real(signals).real


class MistCfg(ConfigBase):
    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Choose the reset module before each shot, or leave it disabled.",
        ),
    ] = None
    init_pulse: Annotated[
        Pulse.Cfg | None,
        FieldMeta(
            label="Preparation pulse",
            description="Choose the qubit pulse before the flux and resonator drives, or leave it disabled.",
        ),
    ] = None
    flux_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Flux pulse",
            description="Enter the flux pulse with duration and timing; Flux pulse gain supplies the swept gain.",
        ),
    ]
    mist_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="MIST pulse",
            description="Enter the resonator drive with its carrier and duration; MIST pulse gain supplies the swept gain.",
        ),
    ]
    readout: Annotated[
        Readout.Cfg,
        FieldMeta(
            label="Readout",
            description="Enter the calibrated resonator readout used after both drives finish.",
        ),
    ]
    flux_gain: Annotated[
        SweepCfg,
        FieldMeta(
            label="Flux pulse gain",
            unit="a.u.",
            description="Enter the signed DAC gain scan of the flux pulse.",
        ),
    ]
    mist_gain: Annotated[
        SweepCfg,
        FieldMeta(
            label="MIST pulse gain",
            unit="a.u.",
            description="Enter the DAC gain scan of the resonator drive.",
        ),
    ]
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter the number of shots per scan point in each round.",
        ),
    ]
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter the number of times to acquire and average the full scan.",
        ),
    ] = 1
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Relax delay",
            unit="µs",
            decimals=3,
            description="Enter the time for relaxation after each shot.",
        ),
    ]


class MistExp(Experiment[MistResult, MistCfg]):
    Options: ClassVar[type[MistAnalyzeOptions]] = MistAnalyzeOptions

    RUN_SPEC: ClassVar[RunSpec[MistResult, MistCfg]] = RunSpec(
        tag="fastflux/mist",
        result_type=MistResult,
        cfg_type=MistCfg,
        cfg_schema_version="3.0",
        labber_variables=("data",),
        native_v3=AxesSpec(
            axes=(
                AxesSpec.Axis("mist_gains", label="Mist Pulse Gain", unit="a.u."),
                AxesSpec.Axis("flux_gains", label="Flux Pulse Gain", unit="a.u."),
            ),
            z=AxesSpec.Z("signals", label="Signal", unit="a.u."),
            result_type=MistResult,
            cfg_type=MistCfg,
            cfg_schema_version="3.0",
            tag="fastflux/mist",
        ),
    )

    def run(self, config: MistCfg, *, context: RunContext) -> MistResult:
        """Map the MIST readout response versus flux and MIST pulse gains.

        Reset and apply the initialization pulse, then start flux and MIST
        branches together. Read out after both finish. Return the two gain axes
        in a.u. and mean complex IQ shaped (flux_gain, mist_gain). This contrast
        map is not a calibrated state population or transition probability.
        """
        # 1. Quantize both gain axes for their respective generators.
        cfg = config
        soc, soccfg = context.soc, context.soccfg

        flux_gain_sweep = cfg.flux_gain
        mist_gain_sweep = cfg.mist_gain

        flux_gains = sweep2array(
            flux_gain_sweep,
            "gain",
            {"soccfg": soccfg, "gen_ch": cfg.flux_pulse.ch},
        )
        mist_gains = sweep2array(
            mist_gain_sweep,
            "gain",
            {"soccfg": soccfg, "gen_ch": cfg.mist_pulse.ch},
        )

        # 2. Display the averaged response without classifying individual shots.
        fig, ax = context.plots.subplots(num="measurement", layout="constrained")
        fig.suptitle("Fast-flux MIST")
        ax.set(xlabel="Flux pulse gain (a.u.)", ylabel="MIST pulse gain (a.u.)")
        ax.grid(False)
        viewer = live_heatmap(ax)
        (image,) = viewer.set(
            flux_gains, mist_gains, np.full((flux_gains.size, mist_gains.size), np.nan)
        )
        fig.colorbar(image, ax=ax, label="Mean IQ real projection (a.u.)")

        @context.plots.on_plot_thread
        def update(data: NDArray[np.complex128]) -> Iterable[Artist]:
            """Display available IQ on the scan grid without changing the buffer."""
            return viewer.set(flux_gains, mist_gains, mist_signal2real(data))

        fig.show()
        signals_buffer = SignalBuffer(
            (len(flux_gains), len(mist_gains)),
            on_update=update,
        )

        with Schedule(signals_buffer, scope=context.scope) as sched:
            # 3. Start flux and MIST together after initialization; read after both finish.
            builder = TimelineBuilder(
                soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay
            )
            flux_gain = builder.add_sweep("flux_gain", cfg.flux_gain)
            mist_gain = builder.add_sweep("mist_gain", cfg.mist_gain)
            if cfg.reset is not None:
                builder.emit(Reset("reset", cfg.reset))
            builder.emit(Pulse("init_pulse", cfg.init_pulse))
            builder.fork("default", into=["flux", "mist"])
            builder.emit(
                Pulse("flux_pulse", cfg.flux_pulse, gain=flux_gain), timeline="flux"
            )
            builder.emit(
                Pulse("mist_pulse", cfg.mist_pulse, gain=mist_gain), timeline="mist"
            )
            builder.join("flux", "mist", into="default")
            builder.emit(Readout("readout", cfg.readout))
            prog = builder.build()
            run_acquire(sched, prog, soc, rounds=cfg.rounds)

        return MistResult(flux_gains, mist_gains, signals_buffer.array)

    def analyze(
        self,
        source: RunRecord[MistCfg, MistResult],
        options: MistAnalyzeOptions,
        *,
        plots: Plots,
    ) -> None:
        """Plot IQ contrast against flux gain and squared MIST gain.

        options.ac_coeff, when supplied, scales squared gain to a photon-number
        axis; otherwise the vertical coordinate remains gain squared.
        """
        # 1. Project mean IQ to MIST contrast without classifying individual shots.
        result = source.result

        flux_gains, mist_gains, signals2D = (
            result.flux_gains,
            result.mist_gains,
            result.signals,
        )

        real_signals = mist_signal2real(signals2D)

        # 2. Preserve the Run view before showing the transformed scan axis.
        fig, ax = plots.subplots(num="fit", layout="constrained")
        fig.suptitle("Fast-flux MIST")
        ax.set(xlabel="Flux pulse gain (a.u.)", ylabel="MIST pulse gain (a.u.)")
        ax.grid(False)
        (image,) = live_heatmap(ax).set(flux_gains, mist_gains, real_signals)
        fig.colorbar(image, ax=ax, label="Mean IQ real projection (a.u.)")

        fig, ax = plots.subplots(num="probe_power", layout="constrained")
        fig.suptitle("Fast-flux MIST · Probe power")
        if options.ac_coeff is not None:
            mist_photons = options.ac_coeff * mist_gains**2
            ylabel = "Estimated photon number (count)"
        else:
            mist_photons = mist_gains**2
            ylabel = "Squared MIST pulse gain ((a.u.)²)"

        im = NonUniformImage(ax, interpolation="nearest", cmap="RdBu_r")
        im.set_data(flux_gains, mist_photons, real_signals.T)
        im.set_extent(
            (flux_gains[0], flux_gains[-1], mist_photons[0], mist_photons[-1])
        )
        ax.add_artist(im)
        ax.set(xlabel="Flux pulse gain (a.u.)", ylabel=ylabel)
        ax.grid(False)
        fig.colorbar(im, ax=ax, label="Mean IQ real projection (a.u.)")
