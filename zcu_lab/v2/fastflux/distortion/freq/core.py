from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from matplotlib.artist import Artist
from matplotlib.ticker import ScalarFormatter
from numpy.typing import NDArray
from zcu_tools.analysis.failure import AnalysisFailed
from zcu_tools.analysis.fitting import fitlor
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
from zcu_tools.utils.process import rotate2real

from zcu_lab.v2.support import live_heatmap


@dataclass(frozen=True)
class FreqResult(BaseResult):
    """Mean IQ by qubit probe wait (us) and carrier frequency (MHz)."""

    lengths: Annotated[NDArray[np.float64], DataMeta("Wait Time", unit="us")]
    freqs: Annotated[NDArray[np.float64], DataMeta("Frequency", unit="MHz")]
    signals: Annotated[
        NDArray[np.complex128],
        DataMeta("data", dims=("Wait Time", "Frequency"), unit="a.u."),
    ]


@dataclass(frozen=True)
class FreqAnalysis:
    lengths_us: NDArray[np.float64]
    freqs_mhz: NDArray[np.float64]


def freq_signal2real(signals: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Return the real-valued measurement view of complex IQ without changing the input."""
    return rotate2real(signals).real


class FreqCfg(ConfigBase):
    reset: Reset.Cfg | None = None
    flux_pulse: Pulse.Cfg
    qub_pulse: Pulse.Cfg
    readout: Readout.Cfg
    readout_t: float
    length: Annotated[SweepCfg, FieldMeta(label="Length", unit="µs")]
    freq: Annotated[SweepCfg, FieldMeta(label="Frequency", unit="MHz")]
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps", unit="count", description="Number of repetitions per round."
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
            label="Relax delay",
            unit="µs",
            decimals=3,
            description="Relaxation delay after each repetition.",
        ),
    ]


class FreqExp(Experiment[FreqResult, FreqCfg]):
    RUN_SPEC: ClassVar[RunSpec[FreqResult, FreqCfg]] = RunSpec(
        tag="fastflux/distortion/freq",
        result_type=FreqResult,
        cfg_type=FreqCfg,
        cfg_schema_version="3.0",
        labber_variables=("data",),
        native_v3=AxesSpec(
            axes=(
                AxesSpec.Axis("freqs", label="Frequency", unit="Hz", scale=1e6),
                AxesSpec.Axis("lengths", label="Wait Time", unit="s", scale=1e-6),
            ),
            z=AxesSpec.Z("signals", label="Signal", unit="a.u."),
            result_type=FreqResult,
            cfg_type=FreqCfg,
            cfg_schema_version="3.0",
            tag="fastflux/distortion/freq",
        ),
    )

    def run(self, config: FreqCfg, *, context: RunContext) -> FreqResult:
        """Probe the qubit resonance at different times during a flux transient.

        After reset, run flux, wait→frequency-swept qubit probe, and readout_t
        in parallel. Read out after the longest branch: readout_t sets a minimum
        duration in us, not an exact read time. Return probe waits in us,
        frequencies in MHz and mean complex IQ shaped (wait, frequency).
        Resonance fits in analyze trace the flux-induced frequency response.
        """
        # 1. Quantize probe timing and frequency on the configured hardware.
        cfg = config
        soc, soccfg = context.soc, context.soccfg

        length_sweep = cfg.length
        freq_sweep = cfg.freq

        qub_pulse = cfg.qub_pulse

        lengths = sweep2array(length_sweep, "time", {"soccfg": soccfg})
        freqs = sweep2array(
            freq_sweep, "freq", {"soccfg": soccfg, "gen_ch": qub_pulse.ch}
        )

        # 2. Keep the delayed spectroscopy map in wait-major order.
        fig, ax = context.plots.subplots(num="measurement")
        ax.set(
            title="Fast-flux transient spectroscopy",
            xlabel="Time (µs)",
            ylabel="Frequency (MHz)",
        )
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((-2, 2))
        ax.xaxis.set_major_formatter(formatter)
        ax.yaxis.set_major_formatter(formatter)
        viewer = live_heatmap(ax)

        @context.plots.on_plot_thread
        def update(data: NDArray[np.complex128]) -> Iterable[Artist]:
            """Draw acquired complex IQ on the measurement axes; return changed artists.

            Read the scan-shaped data without changing it. Update the live
            artists over the prepared coordinates; plot errors propagate.
            """
            return viewer.set(lengths, freqs, freq_signal2real(data))

        fig.show()
        signals_buffer = SignalBuffer(
            (len(lengths), len(freqs)),
            on_update=update,
        )

        with Schedule(signals_buffer, scope=context.scope) as sched:
            # 3. Probe during the flux transient and read out after all timing branches.
            builder = TimelineBuilder(
                soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay
            )
            length = builder.add_sweep("length", cfg.length)
            freq = builder.add_sweep("freq", cfg.freq)
            if cfg.reset is not None:
                builder.emit(Reset("reset", cfg.reset))
            builder.fork("default", into=["flux", "probe", "readout_wait"])
            builder.emit(Pulse("flux_pulse", cfg.flux_pulse), timeline="flux")
            builder.timeline_inc(length, timeline="probe")
            builder.emit(Pulse("qub_pulse", cfg.qub_pulse, freq=freq), timeline="probe")
            builder.timeline_inc(cfg.readout_t, timeline="readout_wait")
            builder.join("flux", "probe", "readout_wait", into="default")
            builder.emit(Readout("readout", cfg.readout))
            prog = builder.build()
            run_acquire(sched, prog, soc, rounds=cfg.rounds)

        return FreqResult(lengths, freqs, signals_buffer.array)

    def analyze(
        self,
        source: RunRecord[FreqCfg, FreqResult],
        options: None,
        *,
        plots: Plots,
    ) -> FreqAnalysis:
        """Fit each finite spectroscopy row to obtain resonance versus time.

        Return probe-center times in us and Lorentzian centers in MHz, skipping
        rows containing NaN. Below ten successful fits, annotate the plot instead
        of drawing an Ideal timing reference. Raise AnalysisFailed if no row can
        be fitted and ValueError if source.cfg cannot supply the timing. Fitting
        errors propagate.
        """
        # 1. Require saved pulse timing to interpret the delayed spectroscopy map.
        del options  # This analysis has no configurable options.
        result = source.result

        cfg = source.cfg
        if cfg is None:
            raise ValueError("Analysis requires source.cfg")

        flux_pulse = cfg.flux_pulse
        qub_len = float(cfg.qub_pulse.waveform.length)

        lengths, freqs, signals = result.lengths, result.freqs, result.signals

        # 2. Locate each spectroscopy sample at the qubit-probe center.
        lengths = lengths + qub_len / 2

        amps = freq_signal2real(signals)
        # 3. Recover the resonance from each complete delay trace.
        fit_lengths = []
        fit_freqs = []

        for x, amp in zip(lengths, amps, strict=False):
            if np.any(np.isnan(amp)):
                continue

            param, _ = fitlor(freqs, amp)
            curr_freq = param[3]

            fit_lengths.append(x)
            fit_freqs.append(curr_freq)

        s_lengths, s_freqs = np.array(fit_lengths), np.array(fit_freqs)
        if s_freqs.size == 0:
            raise AnalysisFailed("No time points with a complete spectrum to fit")

        # 4. Plot the fitted resonance track and finite-probe edge windows.
        start_t = float(flux_pulse.pre_delay)
        end_t = start_t + float(flux_pulse.waveform.length)
        fig, ax = plots.subplots(num="fit", figsize=config.figsize)

        ax.imshow(
            amps.T,
            extent=(lengths[0], lengths[-1], freqs[0], freqs[-1]),
            aspect="auto",
            interpolation="none",
            cmap="RdBu_r",
            origin="lower",
        )

        ax.plot(s_lengths, s_freqs, ".", c="k")
        ax.axvspan(
            start_t - qub_len / 2, start_t + qub_len / 2, color="gray", alpha=0.3
        )
        ax.axvspan(end_t - qub_len / 2, end_t + qub_len / 2, color="gray", alpha=0.3)

        # 5. Draw the reference only when the rounded-down baseline decile has a point.
        n_fits = len(s_freqs)
        min_reference_points = 10
        title = "Fast-flux transient spectroscopy"
        if n_fits < min_reference_points:
            title += (
                f"\nIdeal reference not shown: {n_fits} fitted (at least "
                f"{min_reference_points} time points needed)"
            )
        else:
            sort_idxs = np.argsort(np.abs(s_freqs - s_freqs[0]))
            mean_background = np.mean(s_freqs[sort_idxs[: int(n_fits * 0.1)]])
            mean_topdetune = np.mean(s_freqs[sort_idxs[int(n_fits * 0.9) :]])
            ideal_lengths = np.linspace(lengths[0], lengths[-1], 1000)
            ideal_curve = np.full_like(ideal_lengths, mean_background)
            ideal_curve[(ideal_lengths >= start_t) & (ideal_lengths <= end_t)] = (
                mean_topdetune
            )
            ax.plot(ideal_lengths, ideal_curve, "g-", label="Ideal")
            ax.legend(loc="upper right", fontsize="x-large")

        ax.set_title(title)
        ax.set_ylabel("Qubit Frequency (MHz)", fontsize=14)
        ax.set_xlabel("Time (µs)", fontsize=14)
        fig.tight_layout()

        return FreqAnalysis(lengths_us=s_lengths, freqs_mhz=s_freqs)
