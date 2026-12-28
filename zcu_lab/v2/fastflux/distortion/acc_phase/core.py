from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from matplotlib.artist import Artist
from numpy.typing import NDArray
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
class AccPhaseResult(BaseResult):
    """Mean IQ by first π/2 wait (us) and projection phase (deg)."""

    lengths: Annotated[NDArray[np.float64], DataMeta("Wait Time", unit="us")]
    phases: Annotated[NDArray[np.float64], DataMeta("Phase", unit="deg")]
    signals: Annotated[
        NDArray[np.complex128],
        DataMeta("data", dims=("Wait Time", "Phase"), unit="a.u."),
    ]


@dataclass(frozen=True)
class AccPhaseAnalysis:
    lengths_us: NDArray[np.float64]
    phases_rad: NDArray[np.float64]
    detunes_mhz: NDArray[np.float64]


def acc_phase_signal2real(signals: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Return rotated real IQ without changing the complex input or plotting."""
    return rotate2real(signals).real


class AccPhaseCfg(ConfigBase):
    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Choose the reset module before each shot, or leave it disabled.",
        ),
    ] = None
    flux_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Flux pulse",
            description="Enter the flux transient to characterize; its pre-delay places the leading edge.",
        ),
    ]
    pi2_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="π/2 pulse",
            description="Enter a calibrated π/2 pulse for Ramsey preparation and projection.",
        ),
    ]
    readout: Annotated[
        Readout.Cfg,
        FieldMeta(
            label="Readout",
            description="Enter the calibrated resonator readout used after the second π/2 pulse.",
        ),
    ]
    length: Annotated[
        SweepCfg,
        FieldMeta(
            label="First π/2 wait",
            unit="µs",
            description="Enter the waiting time before the first π/2 pulse starts.",
        ),
    ]
    phase: Annotated[
        SweepCfg,
        FieldMeta(
            label="Projection phase",
            unit="deg",
            description="Enter the carrier phase of the second π/2 pulse.",
        ),
    ]
    readout_t: Annotated[
        float,
        FieldMeta(
            label="Minimum projection wait",
            unit="µs",
            description="Enter the minimum time before the second π/2 branch can start.",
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


class AccPhaseExp(Experiment[AccPhaseResult, AccPhaseCfg]):
    RUN_SPEC: ClassVar[RunSpec[AccPhaseResult, AccPhaseCfg]] = RunSpec(
        tag="fastflux/distortion/acc_phase",
        result_type=AccPhaseResult,
        cfg_type=AccPhaseCfg,
        cfg_schema_version="3.0",
        labber_variables=("data",),
        native_v3=AxesSpec(
            axes=(
                AxesSpec.Axis("phases", label="Phase", unit="deg"),
                AxesSpec.Axis("lengths", label="Wait Time", unit="s", scale=1e-6),
            ),
            z=AxesSpec.Z("signals", label="Signal", unit="a.u."),
            result_type=AccPhaseResult,
            cfg_type=AccPhaseCfg,
            cfg_schema_version="3.0",
            tag="fastflux/distortion/acc_phase",
        ),
    )

    def run(self, config: AccPhaseCfg, *, context: RunContext) -> AccPhaseResult:
        """Measure flux-induced accumulated phase versus the first π/2 start time.

        After reset, run flux, wait→first π/2, and readout_t in parallel. Apply
        the phase-swept second π/2 only after all three branches finish, then
        read out. readout_t is a minimum join duration in us, not an exact read
        time. Return wait times in us, projection phases in degrees and mean
        complex IQ shaped (wait, phase); analyze derives phase and detuning.
        """
        # 1. Prepare the hardware-rounded phase and wait grids.
        # Quantize wait and projection-phase axes on the configured hardware.
        cfg = config
        soc, soccfg = context.soc, context.soccfg

        length_sweep = cfg.length
        phase_sweep = cfg.phase

        pi2_pulse = cfg.pi2_pulse

        lengths = sweep2array(length_sweep, "time", {"soccfg": soccfg})
        phases = sweep2array(
            phase_sweep, "phase", {"soccfg": soccfg, "gen_ch": pi2_pulse.ch}
        )

        # 2. Show the acquired wait-by-phase response.
        # Keep one mean IQ value for each wait/projection-phase pair.
        centers = lengths + float(pi2_pulse.waveform.length) / 2
        fig, ax = context.plots.subplots(num="measurement", layout="constrained")
        fig.suptitle("Fast-flux accumulated phase")
        ax.set(xlabel="First π/2 pulse center (µs)", ylabel="Projection phase (deg)")
        ax.grid(False)
        viewer = live_heatmap(ax)
        (image,) = viewer.set(
            centers, phases, np.full((centers.size, phases.size), np.nan)
        )
        fig.colorbar(image, ax=ax, label="Mean IQ real projection (a.u.)")

        @context.plots.on_plot_thread
        def update(data: NDArray[np.complex128]) -> Iterable[Artist]:
            """Display available IQ on the scan grid without changing the buffer."""
            return viewer.set(centers, phases, acc_phase_signal2real(data))

        fig.show()
        signals_buffer = SignalBuffer(
            (len(lengths), len(phases)),
            on_update=update,
        )

        # 3. Acquire the joined flux and Ramsey sequence at each grid point.
        with Schedule(signals_buffer, scope=context.scope) as sched:
            builder = TimelineBuilder(
                soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay
            )
            length = builder.add_sweep("length", cfg.length)
            phase = builder.add_sweep("phase", cfg.phase)
            if cfg.reset is not None:
                builder.emit(Reset("reset", cfg.reset))
            builder.fork("default", into=["flux", "prepare", "readout_wait"])
            builder.emit(Pulse("flux_pulse", cfg.flux_pulse), timeline="flux")
            builder.timeline_inc(length, timeline="prepare")
            builder.emit(Pulse("pi2_pulse1", cfg.pi2_pulse), timeline="prepare")
            builder.timeline_inc(cfg.readout_t, timeline="readout_wait")
            builder.join("flux", "prepare", "readout_wait", into="default")
            builder.emit(Pulse("pi2_pulse2", cfg.pi2_pulse, phase=phase))
            builder.emit(Readout("readout", cfg.readout))
            prog = builder.build()
            run_acquire(sched, prog, soc, rounds=cfg.rounds)

        # 4. Preserve the measured IQ and actual scan coordinates.
        return AccPhaseResult(lengths, phases, signals_buffer.array)

    def analyze(
        self,
        source: RunRecord[AccPhaseCfg, AccPhaseResult],
        options: None,
        *,
        plots: Plots,
    ) -> AccPhaseAnalysis:
        """Extract unwrapped phase (rad) and its negative time slope (MHz).

        Fit sine/cosine coefficients across projection phase at each wait.
        Times refer to the first π/2 center; detuning is -dphase/dt/(2π).
        Require source.cfg for pulse timing, otherwise raise ValueError.
        """
        # 1. Resolve saved pulse timing for the measured phase map.
        del options  # This analysis has no configurable options.
        result = source.result

        cfg = source.cfg
        if cfg is None:
            raise ValueError("Analysis requires source.cfg")

        flux_pulse = cfg.flux_pulse
        pi2_len = float(cfg.pi2_pulse.waveform.length)

        lengths, phases, signals2D = result.lengths, result.phases, result.signals

        # align to center of pi/2 pulse
        lengths = lengths + pi2_len / 2

        real_signals = acc_phase_signal2real(signals2D)

        # 2. Recover phase and detuning from each projection-phase trace.
        thetas = np.deg2rad(phases)
        X = np.column_stack([np.ones_like(thetas), np.cos(thetas), np.sin(thetas)])
        X_inv = np.linalg.pinv(X)
        coeffs = X_inv @ real_signals.T
        init_phases = np.unwrap(np.arctan2(coeffs[2], coeffs[1]))
        detunes = -np.gradient(init_phases, lengths) / (2 * np.pi)

        sort_idxs = np.argsort(np.abs(detunes))
        mean_background = np.mean(detunes[sort_idxs[: int(len(detunes) * 0.1)]])
        mean_topdetune = np.mean(detunes[sort_idxs[int(len(detunes) * 0.9) :]])

        start_t = float(flux_pulse.pre_delay)
        end_t = start_t + float(flux_pulse.waveform.length)

        ideal_lengths = np.linspace(lengths[0], lengths[-1], 1000)
        ideal_curve = np.full_like(ideal_lengths, mean_background)
        ideal_curve[(ideal_lengths >= start_t) & (ideal_lengths <= end_t)] = (
            mean_topdetune
        )

        # 3. Compare the measured response with the ideal flux timing.
        fig, ax = plots.subplots(num="fit", layout="constrained")
        fig.suptitle("Fast-flux accumulated phase")
        ax.set(xlabel="First π/2 pulse center (µs)", ylabel="Projection phase (deg)")
        ax.grid(False)
        (image,) = live_heatmap(ax).set(lengths, phases, real_signals)
        fig.colorbar(image, ax=ax, label="Mean IQ real projection (a.u.)")

        fig, ax = plots.subplots(num="detuning", layout="constrained")
        fig.suptitle("Fast-flux accumulated phase · Detuning response")
        ax.set(xlabel="First π/2 pulse center (µs)", ylabel="Detuning (MHz)")
        ax.plot(lengths, detunes, "k.-", label="Phase-derived detuning")
        ax.plot(
            ideal_lengths, ideal_curve, color="green", label="Rectangular reference"
        )
        edge_half_width = pi2_len / 2
        ax.axvspan(
            start_t - edge_half_width,
            start_t + edge_half_width,
            color="gray",
            alpha=0.25,
            label="Pulse overlaps edge",
        )
        ax.axvspan(
            end_t - edge_half_width, end_t + edge_half_width, color="gray", alpha=0.25
        )
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.15), ncols=2)

        # 4. Return phase and detuning on the pulse-center time axis.
        return AccPhaseAnalysis(
            lengths_us=lengths, phases_rad=init_phases, detunes_mhz=detunes
        )
