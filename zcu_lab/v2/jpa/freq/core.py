from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from matplotlib.artist import Artist
from numpy.typing import NDArray
from pydantic import Field
from zcu_tools.cfg_model import ConfigBase, DeviceName, FieldMeta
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
from zcu_tools.experiment.v2.runtime import (
    RunOptions,
    Schedule,
    SignalBuffer,
    run_acquire_reduced,
)
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.experiment.v2.utils.snr import snr_as_signal
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    IQ,
    Pulse,
    Readout,
    Reset,
    SweepCfg,
    TimelineBuilder,
)
from zcu_tools.program.v2.read_axes import product_sums

from zcu_lab.v2.support import live_line
from zcu_lab.v2.support.device import set_rf_frequency


@dataclass(frozen=True)
class FreqResult(BaseResult):
    """Pump frequencies in MHz and moment-based GE SNR in acquisition order."""

    freqs: Annotated[NDArray[np.float64], DataMeta("JPA Frequency", unit="MHz")]
    signals: Annotated[
        NDArray[np.float64], DataMeta("data", dims=("JPA Frequency",), unit="a.u.")
    ]


@dataclass(frozen=True)
class FreqAnalysis:
    best_freq: float


class FreqCfg(ConfigBase):
    reset: Annotated[Reset.Cfg | None, FieldMeta(label="Reset")] = None
    pi_pulse: Annotated[Pulse.Cfg, FieldMeta(label="Pi pulse")]
    readout: Annotated[Readout.Cfg, FieldMeta(label="Readout")]
    jpa_rf_dev: Annotated[
        DeviceName | None,
        FieldMeta(
            label="JPA RF device",
            description="Connected RF device name; None skips RF control.",
        ),
    ] = ""
    jpa_freq: Annotated[SweepCfg, FieldMeta(label="JPA pump freq", unit="MHz")]
    skew_penalty: Annotated[
        float,
        FieldMeta(
            label="Skew penalty",
            decimals=3,
            description="Nonnegative SNR skew penalty.",
        ),
    ] = Field(default=0.0, ge=0.0)
    seed: Annotated[
        int | None,
        FieldMeta(
            label="Scan-order seed",
            description=(
                "Fixes the shuffled order of interior frequencies; empty draws a new "
                "order each run."
            ),
        ),
    ] = None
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


_NATIVE_V3 = AxesSpec(
    axes=(AxesSpec.Axis("freqs", label="JPA Frequency", unit="Hz", scale=1e6),),
    z=AxesSpec.Z("signals", label="Signal", unit="a.u.", dtype=np.float64),
    result_type=FreqResult,
    cfg_type=FreqCfg,
    tag="jpa/freq",
    cfg_schema_version="3.0",
)


class FreqExp(Experiment[FreqResult, FreqCfg]):
    # jpa_freq stored as Hz on disk -> scale=1e6; signals are SNR (float64)
    RUN_SPEC: ClassVar[RunSpec[FreqResult, FreqCfg]] = RunSpec(
        tag=_NATIVE_V3.tag,
        result_type=FreqResult,
        cfg_type=FreqCfg,
        cfg_schema_version=_NATIVE_V3.cfg_schema_version,
        labber_variables=("data",),
        native_v3=_NATIVE_V3,
    )

    def run(self, cfg: FreqCfg, *, context: RunContext) -> FreqResult:
        """Measure qubit readout SNR versus JPA pump frequency.

        At each pump setting, reset, select no pulse or a pi pulse, then
        read out both preparation branches. Their IQ moments give the SNR,
        with the configured skew penalty; this is not assignment fidelity.
        Return pump frequencies in MHz and one real SNR per point.

        Interior frequencies are randomized; endpoints stay in place.
        ``jpa_rf_dev`` names a device in ``context.devices``; None skips
        pump tuning without changing the requested frequency coordinates.
        """
        # 1. Prepare pump settings and preserve randomized acquisition order.
        cfg = deepcopy(cfg)
        soc, soccfg = context.soc, context.soccfg
        jpa_freqs = sweep2array(cfg.jpa_freq, allow_array=True)
        np.random.default_rng(cfg.seed).shuffle(jpa_freqs[1:-1])

        # Draw in coordinate order while keeping acquisition randomized.
        plot_order = np.argsort(jpa_freqs)
        fig, ax = context.plots.subplots(num="measurement")
        ax.set(
            title="JPA pump frequency",
            xlabel="JPA Frequency (MHz)",
            ylabel="g/e SNR (a.u.)",
        )
        line = live_line(ax)
        ax.lines[0].set_marker("o")

        @context.plots.on_plot_thread
        def update(data: NDArray[np.float64]) -> Iterable[Artist]:
            """Draw acquired SNR on the measurement axes; return changed artists.

            Read the scan-shaped data without changing it. Update the live
            artists over the prepared coordinates; plot errors propagate.
            """
            return line.set(jpa_freqs[plot_order], np.abs(data[plot_order]))

        fig.show()
        signals_buffer = SignalBuffer(
            (len(jpa_freqs),),
            dtype=np.float64,
            on_update=update,
        )

        # 2. Tune the external pump once per host-side scan point.
        with Schedule(signals_buffer, scope=context.scope) as sched:
            for jpa_freq, step in sched.scan("JPA Frequency", jpa_freqs.tolist()):
                if cfg.jpa_rf_dev is not None:
                    set_rf_frequency(context.devices[cfg.jpa_rf_dev], jpa_freq * 1e6)

                # 3. Compare reset-only and pi-prepared readout in one GE sweep.
                builder = TimelineBuilder(
                    soccfg,
                    reps=cfg.reps,
                    relax_delay=cfg.relax_delay,
                )
                builder.add_loop("ge", 2)
                if cfg.reset is not None:
                    builder.emit(Reset("reset", cfg.reset))
                builder.delay_by_timeline()
                # Empty g case has no pi-length padding; preserve each case's readout time.
                with (
                    builder.branch(by="ge", align_timeline=False) as cases,
                    cases.case(1),
                ):
                    builder.emit(Pulse("pi_pulse", cfg.pi_pulse))
                builder.delay_by_timeline()
                builder.emit(Readout("readout", cfg.readout))
                prog = builder.build()
                run_acquire_reduced(
                    step,
                    prog,
                    soc,
                    reducer=product_sums(prog, (IQ("readout", order=3),)),
                    options=RunOptions(
                        converter=lambda sums: snr_as_signal(
                            sums,
                            skew_penalty=cfg.skew_penalty,
                        ),
                    ),
                    rounds=cfg.rounds,
                )

        # 4. Keep SNR paired with the actual acquisition-order coordinates.
        signals = signals_buffer.array

        return FreqResult(freqs=jpa_freqs, signals=signals)

    def analyze(
        self, source: RunRecord[FreqCfg, FreqResult], options: None, *, plots: Plots
    ) -> FreqAnalysis:
        """Plot measured SNR and return the sampled pump frequency with peak SNR.

        ``source`` supplies this run's frequencies and signals; no fit or
        interpolation is applied. ``options`` is None. All-NaN SNR fails.
        """
        # 1. Select the sampled pump frequency with peak SNR, ignoring missing points.
        del options
        result = source.result

        jpa_freqs = result.freqs
        signals = result.signals

        real_signals = np.abs(signals)

        max_idx = np.nanargmax(real_signals)
        best_jpa_freq = jpa_freqs[max_idx]

        # 2. Connect neighboring pump settings and mark the best sampled point.
        plot_order = np.argsort(jpa_freqs)
        fig, ax = plots.subplots(num="fit", figsize=config.figsize)
        ax.plot(
            jpa_freqs[plot_order],
            real_signals[plot_order],
            "o-",
            ms=3,
            label="Measured g/e SNR",
        )
        ax.axvline(
            best_jpa_freq,
            color="r",
            ls="--",
            label=f"best JPA frequency = {best_jpa_freq:.2f} MHz",
        )
        ax.set_title("JPA pump frequency")
        ax.set_xlabel("JPA Frequency (MHz)")
        ax.ticklabel_format(axis="x", useOffset=False)
        ax.set_ylabel("g/e SNR (a.u.)")
        ax.legend(loc="upper right")
        ax.grid(True)
        fig.tight_layout()

        return FreqAnalysis(best_freq=float(best_jpa_freq))
