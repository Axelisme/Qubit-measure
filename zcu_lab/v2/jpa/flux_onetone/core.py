from __future__ import annotations

from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, ClassVar, Literal

import numpy as np
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from numpy.typing import NDArray
from zcu_tools.cfg_model import ConfigBase, DeviceName, FieldMeta
from zcu_tools.experiment import AxesSpec, BaseResult, DataMeta, Experiment, RunSpec
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime import run_acquire
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import PulseReadout, Reset, SweepCfg, TimelineBuilder

from zcu_lab.v2.support import live_heatmap, live_line
from zcu_lab.v2.support.device import set_flux


@dataclass(frozen=True)
class OneToneFluxResult(BaseResult):
    """Flux device values, readout MHz, and complex IQ [flux, frequency]."""

    fluxes: Annotated[NDArray[np.float64], DataMeta("JPA Flux value", unit="a.u.")]
    freqs: Annotated[NDArray[np.float64], DataMeta("Readout frequency", unit="MHz")]
    signals: Annotated[
        NDArray[np.complex128],
        DataMeta("data", dims=("JPA Flux value", "Readout frequency"), unit="a.u."),
    ]


class OneToneFluxCfg(ConfigBase):
    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Select a qubit reset before readout; leave empty to skip it.",
        ),
    ] = None
    readout: Annotated[
        PulseReadout.Cfg,
        FieldMeta(
            label="Frequency-swept readout",
            description="Select the resonator pulse and IQ integration; the sweep sets the RF frequency.",
        ),
    ]
    jpa_flux_dev: Annotated[
        DeviceName,
        FieldMeta(
            label="JPA flux-bias source",
            description="Select the DC source that sets the JPA bias.",
        ),
    ]
    flux_unit: Annotated[
        Literal["A", "V", "native"],
        FieldMeta(
            label="JPA bias unit",
            description="Match the source unit: amps, volts, or its native coordinate; the sweep values are not converted.",
        ),
    ]
    jpa_flux: Annotated[
        SweepCfg,
        FieldMeta(
            label="JPA flux-bias value",
            description="Enter the bounds and step in JPA bias unit and the number of bias points.",
        ),
    ]
    freq: Annotated[
        SweepCfg,
        FieldMeta(
            label="Readout RF frequency",
            unit="MHz",
            description="Enter Start and Stop in absolute probe RF MHz and Expts as the number of frequency samples (count).",
        ),
    ]
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter the shots per frequency at each bias in one round.",
        ),
    ]
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter the number of acquisition rounds per bias.",
        ),
    ] = 1
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Relaxation wait",
            unit="µs",
            decimals=3,
            description="Enter the wait after readout for relaxation before the next shot (µs).",
        ),
    ]


def _survey_plot(
    plots: Plots,
    fluxes: NDArray[np.float64],
    freqs: NDArray[np.float64],
) -> tuple[Figure, Callable[[NDArray[np.complex128]], Iterable[Artist]]]:
    """Set up the bias map and five adjacent spectra for Run and Analyze."""
    fig, _ = plots.subplots(2, 1, num="measurement", figsize=(7, 7))
    heat_ax, line_ax = fig.axes
    title = "JPA bias survey"
    fig.suptitle(title)
    heat_ax.set(
        xlabel="JPA flux-bias value (a.u.)", ylabel="Readout RF frequency (MHz)"
    )
    heat_ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    heat_ax.grid(False)
    line_ax.set(
        title="Latest bias spectra",
        xlabel="Readout RF frequency (MHz)",
        ylabel="Magnitude of mean IQ (a.u.)",
    )
    line_ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    heatmap = live_heatmap(heat_ax, uniform=True)
    fig.colorbar(heat_ax.images[0], ax=heat_ax, label="Magnitude of mean IQ (a.u.)")
    lines = live_line(line_ax, num_lines=5)
    for artist in line_ax.lines[:-1]:
        artist.set(marker="None", alpha=0.3, color="red")
    line_ax.lines[0].set_label("Previous biases")
    line_ax.lines[-1].set(label="Latest bias", marker=".", color="C0")
    line_ax.legend(loc="lower right", ncols=2)

    def draw(data: NDArray[np.complex128]) -> Iterable[Artist]:
        real = np.abs(data)
        valid = np.flatnonzero(~np.all(np.isnan(real), axis=1))
        current = int(valid[-1]) if valid.size else -1
        history = np.full((5, len(freqs)), np.nan)
        for offset in range(min(5, current + 1)):
            history[-offset - 1] = real[current - offset]
        artists: list[Artist] = [
            *heatmap.set(fluxes, freqs, real),
            *lines.set(freqs, history),
        ]
        if current >= 0:
            artists.append(
                line_ax.set_title(f"Latest bias: {fluxes[current]:.6g} a.u.")
            )
        return artists

    return fig, draw


_NATIVE_V3 = AxesSpec(
    axes=(
        AxesSpec.Axis("freqs", label="Readout frequency", unit="Hz", scale=1e6),
        AxesSpec.Axis("fluxes", label="JPA Flux value", unit="a.u."),
    ),
    z=AxesSpec.Z("signals", label="Signal", unit="a.u."),
    result_type=OneToneFluxResult,
    cfg_type=OneToneFluxCfg,
    tag="jpa/flux_onetone",
    cfg_schema_version="3.0",
)


class OneToneFluxExp(Experiment[OneToneFluxResult, OneToneFluxCfg]):
    # Axes are declared inner-first (ADR-0063): inner (fastest-varying) axis is
    # freqs (stored as Hz on disk, MHz in memory); outer axis is jpa flux (a.u.).
    # signals.shape == (len(fluxes), len(freqs)); non-square sweeps round-trip.
    RUN_SPEC: ClassVar[RunSpec[OneToneFluxResult, OneToneFluxCfg]] = RunSpec(
        tag=_NATIVE_V3.tag,
        result_type=OneToneFluxResult,
        cfg_type=OneToneFluxCfg,
        cfg_schema_version=_NATIVE_V3.cfg_schema_version,
        labber_variables=("data",),
        native_v3=_NATIVE_V3,
    )

    def run(self, cfg: OneToneFluxCfg, *, context: RunContext) -> OneToneFluxResult:
        """Map the readout reflection spectrum versus JPA flux bias.

        Step the external flux bias on the host. At each bias, reset and
        apply a readout pulse while sweeping its frequency on the board.
        Return flux device values, readout frequencies in MHz, and mean
        complex IQ shaped [flux, frequency]. The map is a spectral survey,
        not a qubit SNR measurement or an automatic bias selection.

        ``jpa_flux_dev`` must name a device in ``context.devices``;
        ``flux_unit`` selects its working unit without conversion.
        """
        # 1. Prepare host flux values and the board's readout-frequency grid.
        cfg = deepcopy(cfg)
        soc, soccfg = context.soc, context.soccfg
        jpa_flux_sweep = cfg.jpa_flux

        jpa_fluxs = sweep2array(jpa_flux_sweep, allow_array=True)
        freqs = sweep2array(
            cfg.freq,
            "freq",
            {"soccfg": soccfg, "gen_ch": cfg.readout.gen_ch},
            allow_array=True,
        )

        fig, draw = _survey_plot(context.plots, jpa_fluxs, freqs)
        update = context.plots.on_plot_thread(draw)
        fig.show()
        signals_buffer = SignalBuffer(
            (len(jpa_fluxs), len(freqs)),
            on_update=update,
        )

        # 2. Set the external flux bias before measuring each spectrum.
        with Schedule(signals_buffer, scope=context.scope) as sched:
            for jpa_flux, step in sched.scan("JPA Flux value", jpa_fluxs.tolist()):
                set_flux(
                    context.devices[cfg.jpa_flux_dev],
                    jpa_flux,
                    unit=cfg.flux_unit,
                    stop=context.scope.stop,
                    progress=False,
                )

                # 3. Reset, then read out at each board-swept frequency.
                builder = TimelineBuilder(
                    soccfg,
                    reps=cfg.reps,
                    relax_delay=cfg.relax_delay,
                )
                freq = builder.add_sweep("freq", cfg.freq)
                if cfg.reset is not None:
                    builder.emit(Reset("reset", cfg.reset))
                builder.emit(PulseReadout("readout", cfg.readout, freq=freq))
                run_acquire(step, builder.build(), soc, rounds=cfg.rounds)

        # 4. Preserve complex IQ in flux-major order for the reflection map.
        signals = signals_buffer.array

        return OneToneFluxResult(fluxes=jpa_fluxs, freqs=freqs, signals=signals)

    def analyze(
        self,
        source: RunRecord[OneToneFluxCfg, OneToneFluxResult],
        options: None,
        *,
        plots: Plots,
    ) -> None:
        """Redraw the source's bias map and recent spectra in the named measurement figure.

        Accept a Run or Load record, even without cfg. Use its device-native
        bias values (a.u.), readout MHz and mean IQ, leaving NaN gaps intact.
        Pass None for options. Register the figure without showing it, return
        None without fitting or selecting a bias, and propagate plotting errors.
        """
        del options
        result = source.result
        _, draw = _survey_plot(plots, result.fluxes, result.freqs)
        draw(result.signals)
