from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from matplotlib.artist import Artist
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray
from zcu_tools.cfg_model import ConfigBase, FieldMeta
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
)

from zcu_lab.v2.support import live_heatmap

_TITLE = "MIST frequency map"
_FREQ_LABEL = "Probe carrier frequency (MHz)"
_GAIN_LABEL = "Probe gain (a.u.)"
_SHIFT_LABEL = "Magnitude of mean IQ shift (a.u.)"
_CMAP = "viridis"


@dataclass(frozen=True)
class DriveFreqResult(BaseResult):
    """Probe gains, frequencies in MHz, and mean complex IQ [frequency, gain]."""

    gains: Annotated[NDArray[np.float64], DataMeta("Pulse gain", unit="a.u.")]
    freqs: Annotated[NDArray[np.float64], DataMeta("Pulse frequency", unit="MHz")]
    signals: Annotated[
        NDArray[np.complex128],
        DataMeta("data", dims=("Pulse frequency", "Pulse gain"), unit="a.u."),
    ]


def drivefreq_signal2real(signals: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Return distance from the pooled mean IQ of the first 5% of gain points."""
    avg_len = max(int(0.05 * signals.shape[1]), 1)

    mist_signals = signals - np.mean(signals[:, :avg_len])

    return np.abs(mist_signals)


class DriveFreqCfg(ConfigBase):
    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Select the reset before each shot, or leave off to skip reset.",
        ),
    ] = None
    init_pulse: Annotated[
        Pulse.Cfg | None,
        FieldMeta(
            label="Preparation pulse",
            description="Select the qubit pulse after reset, or leave off to skip preparation.",
        ),
    ] = None
    probe_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Resonator probe",
            description="Enter the resonator drive played before readout; the two sweeps set its frequency and gain.",
        ),
    ]
    readout: Annotated[
        Readout.Cfg,
        FieldMeta(
            label="Readout",
            description="Enter the calibrated readout that measures complex IQ after the probe.",
        ),
    ]
    freq: Annotated[
        SweepCfg,
        FieldMeta(
            label="Probe carrier frequency sweep",
            unit="MHz",
            description="Enter the start, stop (MHz) and point count for the probe carrier, not a detuning.",
        ),
    ]
    gain: Annotated[
        SweepCfg,
        FieldMeta(
            label="Probe gain sweep",
            unit="a.u.",
            description="Enter the start, stop (a.u.) and point count for the resonator probe gain.",
        ),
    ]
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter the shots per frequency and gain pair in each round.",
        ),
    ]
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter the number of complete frequency and gain sweeps to average.",
        ),
    ] = 1
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Relax delay",
            unit="µs",
            decimals=3,
            description="Enter the wait after each shot (µs) before the next shot begins.",
        ),
    ]


class DriveFreqExp(Experiment[DriveFreqResult, DriveFreqCfg]):
    RUN_SPEC: ClassVar[RunSpec[DriveFreqResult, DriveFreqCfg]] = RunSpec(
        result_type=DriveFreqResult,
        cfg_type=DriveFreqCfg,
        tag="mist/",
        cfg_schema_version="3.0",
        native_v3=AxesSpec(
            axes=(
                AxesSpec.Axis("gains", label="Pulse gain", unit="a.u."),
                AxesSpec.Axis("freqs", label="Pulse frequency", unit="Hz", scale=1e6),
            ),
            z=AxesSpec.Z("signals", label="Signal", unit="a.u."),
            result_type=DriveFreqResult,
            cfg_type=DriveFreqCfg,
            cfg_schema_version="3.0",
            tag="mist/",
        ),
    )

    def run(
        self,
        config: DriveFreqCfg,
        *,
        context: RunContext,
    ) -> DriveFreqResult:
        """Map the MIST response versus probe frequency and gain.

        Reset, apply the optional init pulse, apply the probe, then read
        out. Sweep both probe frequency and gain on the board. Return
        hardware frequencies in MHz, gains, and mean complex IQ shaped
        [frequency, gain], retaining that axis order in the live map.
        The IQ change measures the probe-induced readout response, not
        calibrated state populations. ``config`` supplies the probe and
        readout modules and both sweep ranges.
        """
        # 1. Prepare both hardware axes using the probe's generator channel.
        cfg = config
        soc, soccfg = context.soc, context.soccfg

        freq_sweep = cfg.freq
        gain_sweep = cfg.gain

        probe_pulse = cfg.probe_pulse
        freqs = sweep2array(
            freq_sweep, "freq", {"soccfg": soccfg, "gen_ch": probe_pulse.ch}
        )
        gains = sweep2array(
            gain_sweep, "gain", {"soccfg": soccfg, "gen_ch": probe_pulse.ch}
        )

        fig, ax = context.plots.subplots(num="measurement", figsize=(8, 4))
        ax.set(
            xlabel=_FREQ_LABEL,
            ylabel=_GAIN_LABEL,
            title=_TITLE,
        )
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(False)
        viewer = live_heatmap(ax)
        image = ax.images[0]
        image.set_cmap(_CMAP)
        fig.colorbar(image, ax=ax, label=_SHIFT_LABEL)

        @context.plots.on_plot_thread
        def update(data: NDArray[np.complex128]) -> Iterable[Artist]:
            """Draw acquired complex IQ on the measurement axes; return changed artists.

            Read the scan-shaped data without changing it. Update the live
            artists over the prepared coordinates; plot errors propagate.
            """
            return viewer.set(freqs, gains, drivefreq_signal2real(data))

        fig.show()
        signals_buffer = SignalBuffer(
            (len(freqs), len(gains)),
            on_update=update,
        )

        # 2. Bind frequency and gain sweeps to the same probe pulse.
        with Schedule(signals_buffer, scope=context.scope) as sched:
            # 3. Reset and initialize before each frequency/gain-swept probe and readout.
            builder = TimelineBuilder(
                soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay
            )
            freq = builder.add_sweep("freq", cfg.freq)
            gain = builder.add_sweep("gain", cfg.gain)
            if cfg.reset is not None:
                builder.emit(Reset("reset", cfg.reset))
            builder.emit(Pulse("init_pulse", cfg.init_pulse))
            builder.emit(Pulse("probe_pulse", cfg.probe_pulse, freq=freq, gain=gain))
            builder.emit(Readout("readout", cfg.readout))
            prog = builder.build()
            run_acquire(sched, prog, soc, rounds=cfg.rounds)

        # 4. Preserve complex IQ; the baseline-subtracted magnitude is a view.
        return DriveFreqResult(gains=gains, freqs=freqs, signals=signals_buffer.array)

    def analyze(
        self,
        source: RunRecord[DriveFreqCfg, DriveFreqResult],
        options: None,
        *,
        plots: Plots,
    ) -> None:
        """Plot MIST magnitude versus probe MHz and gain from ``source``.

        Subtract one mean IQ reference pooled over all frequencies and the
        first 5% of gain samples (at least one). ``options`` is None; this
        response map returns no population fit or calibration value.
        """
        # 1. Reference all frequencies to the pooled low-gain IQ background.
        del options
        result = source.result

        freqs, gains, signals = result.freqs, result.gains, result.signals

        real_signals = drivefreq_signal2real(signals)

        # 2. Show MIST contrast over probe frequency and gain without a population fit.
        fig, ax = plots.subplots(num="fit", figsize=config.figsize)
        ax.set(xlabel=_FREQ_LABEL, ylabel=_GAIN_LABEL, title=_TITLE)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(False)
        image = ax.pcolormesh(
            freqs, gains, real_signals.T, shading="nearest", cmap=_CMAP
        )
        fig.colorbar(image, ax=ax, label=_SHIFT_LABEL)
