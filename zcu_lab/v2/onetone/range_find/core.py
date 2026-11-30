"""Hardware-swept absolute-frequency survey and multi-resonator dip analysis."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, ClassVar, Literal, NotRequired, TypedDict

import numpy as np
from matplotlib.artist import Artist
from matplotlib.font_manager import get_font_names
from numpy.typing import NDArray
from pydantic import Field, field_validator
from pydantic.dataclasses import dataclass as pydantic_dataclass
from zcu_tools.analysis.dips import SurveyDip, survey_spectrum_dips
from zcu_tools.analysis.failure import AnalysisFailed
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.experiment import AxesSpec, Experiment
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.metadata import RunMetadataContent
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime.run_acquire import RunOptions
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import PulseReadout, Reset, SweepCfg, TimelineBuilder

from zcu_lab.v2.onetone._shared import (
    FreqResult as RangeFindResult,
)
from zcu_lab.v2.onetone._shared import (
    linear_freqs,
)
from zcu_lab.v2.support import live_line

DEFAULT_MIN_SNR = 8.0
DEFAULT_MAX_FWHM_MHZ = 25.0
DEFAULT_MIN_SEPARATION_MHZ = 1.0
_MAX_UNNAMED = 10


@pydantic_dataclass(frozen=True)
class RangeFindOptions:
    """Name the highest-ranked passing dips in ascending RF frequency order.

    resonators is an ordered list of distinct nonblank names without commas.
    An empty list reports candidates without assigning names. Names never select
    a readout channel. min_snr is the minimum dimensionless prominence-to-noise
    ratio (default 8); max_fwhm is the maximum half-prominence width in MHz
    (default 25); min_separation is the minimum center spacing in MHz (default 1).
    Construction rejects invalid names or thresholds that are not finite and positive.
    """

    resonators: Annotated[list[str], Field(strict=True)]
    min_snr: Annotated[float, Field(gt=0, strict=True, allow_inf_nan=False)] = (
        DEFAULT_MIN_SNR
    )
    max_fwhm: Annotated[float, Field(gt=0, strict=True, allow_inf_nan=False)] = (
        DEFAULT_MAX_FWHM_MHZ
    )
    min_separation: Annotated[float, Field(gt=0, strict=True, allow_inf_nan=False)] = (
        DEFAULT_MIN_SEPARATION_MHZ
    )

    @field_validator("resonators")
    @classmethod
    def unique_nonblank_names(cls, names: list[str]) -> list[str]:
        """Trim surrounding whitespace and reject blank, comma-containing or duplicate names."""
        names = [name.strip() for name in names]
        if any(not name or "," in name for name in names):
            raise ValueError("resonators must contain nonblank names without commas")
        if len(set(names)) != len(names):
            raise ValueError("resonators must contain unique names")
        return names


@dataclass(frozen=True)
class ResonatorDip(SurveyDip):
    """A passing dip with its assigned resonator name.

    freq is the sampled RF frequency in MHz, snr the prominence-to-noise ratio,
    and fwhm the half-prominence width in MHz. name comes from Options in
    frequency order; it does not establish physical identity.
    """

    name: str


class RejectedDipSummary(TypedDict):
    """Sampled RF frequency (MHz), first failed gate, measured value and limit.

    value and limit are dimensionless for snr and in MHz otherwise. neighbor
    is present only for separation and gives the blocking dip's RF MHz.
    """

    freq: float
    gate: Literal["snr", "fwhm", "separation"]
    value: float
    limit: float
    neighbor: NotRequired[float]


@dataclass(frozen=True)
class RangeFindGates:
    """Applied minimum SNR ratio, maximum width (MHz), and minimum spacing (MHz)."""

    min_snr: float
    max_fwhm: float
    min_separation: float


@dataclass(frozen=True)
class RangeFindSummary:
    """Bounded report shared by the analyzed run, GUI save and recipe.

    resonators lists the named dips in ascending MHz. unnamed lists the best
    ten unpaired candidates in ascending MHz; unnamed_omitted counts the rest.
    rejected lists up to three misses per gate; edges are flagged scan ends.
    unused_names is the unmatched tail of the supplied name list. gates are the
    thresholds used for this analysis. identity_diagnostic warns about uncertain
    name pairing, or is None when no specific warning applies.
    """

    resonators: tuple[ResonatorDip, ...]
    unnamed: tuple[SurveyDip, ...]
    unnamed_omitted: int
    rejected: tuple[RejectedDipSummary, ...]
    edges: tuple[Literal["low", "high"], ...]
    unused_names: tuple[str, ...]
    gates: RangeFindGates
    identity_diagnostic: str | None


class RangeFindCfg(ConfigBase):
    """Pulse-readout acquisition for a wide absolute-frequency survey."""

    reset: Annotated[Reset.Cfg | None, FieldMeta(label="Reset")] = None
    readout: Annotated[
        PulseReadout.Cfg,
        FieldMeta(
            label="Readout",
            description="Set the pulse and ADC window used together at each survey frequency.",
        ),
    ]
    freq: Annotated[
        SweepCfg,
        FieldMeta(
            label="Readout RF frequency",
            unit="MHz",
            description="Enter absolute readout RF endpoints in MHz covering the expected notches.",
        ),
    ]
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter the shots per frequency in each averaging round.",
        ),
    ]
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter how many times to repeat and average the entire survey.",
        ),
    ] = 1
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Relax delay",
            unit="µs",
            decimals=3,
            description="Enter the relaxation wait in µs after each shot.",
        ),
    ]


class RangeFindExp(Experiment[RangeFindResult, RangeFindCfg]):
    """Acquire absolute MHz spectra and find the requested named dips."""

    Options = RangeFindOptions

    AXES_SPEC: ClassVar[AxesSpec[RangeFindResult, RangeFindCfg]] = AxesSpec(
        axes=(AxesSpec.Axis("freqs", label="Frequency", unit="Hz", scale=1e6),),
        z=AxesSpec.Z("signals", label="Signal", unit="a.u."),
        result_type=RangeFindResult,
        cfg_type=RangeFindCfg,
        cfg_schema_version="3.0",
        tag="onetone/range_find",
    )

    def run(self, config: RangeFindCfg, *, context: RunContext) -> RangeFindResult:
        """Reset then pulse/read out each FPGA-swept frequency.

        config supplies the same acquisition fields as onetone/freq linear.
        context supplies SoC, cancellation and live plots. Return absolute MHz
        and complex IQ; failures propagate and cancellation preserves partial IQ.
        """
        # 1. Resolve the wide-band resonator survey on the readout frequency grid.
        cfg = deepcopy(config)
        freqs = linear_freqs(cfg.freq, cfg.readout, context=context)
        # 2. Preview magnitude dips while preserving complex IQ for dip detection.
        fig, ax = context.plots.subplots(num="measurement", layout="constrained")
        fig.suptitle("One-tone survey · Resonators · IQ magnitude")
        ax.set(
            xlabel="Readout RF frequency (MHz)", ylabel="Magnitude of mean IQ (a.u.)"
        )
        line = live_line(ax)
        signals = SignalBuffer((len(freqs),))

        @context.plots.on_plot_thread
        def update(_: None) -> Iterable[Artist]:
            """Plot the cumulative mean IQ magnitude."""
            return line.set(freqs, np.abs(signals.array))

        def show_round() -> bool:
            """Observe completed rounds without asking the acquisition to stop."""
            update(None)
            return False

        fig.show()
        # 3. Reset and read out each board-swept survey frequency.
        with Schedule(signals, scope=context.scope) as sched:
            builder = TimelineBuilder(
                context.soccfg,
                reps=cfg.reps,
                relax_delay=cfg.relax_delay,
            )
            freq = builder.add_sweep("freq", cfg.freq)
            if cfg.reset is not None:
                builder.emit(Reset("reset", cfg.reset))
            builder.emit(PulseReadout("readout", cfg.readout, freq=freq))
            sched.run_acquire(
                builder.build(),
                context.soc,
                rounds=cfg.rounds,
                options=RunOptions(stop_condition=show_round),
            )

        return RangeFindResult(freqs=freqs, signals=signals.array)

    def analyze(
        self,
        source: RunRecord[RangeFindCfg, RangeFindResult],
        options: RangeFindOptions,
        *,
        plots: Plots,
    ) -> RangeFindSummary:
        """Survey complete spectra and name passing dips without requiring a match.

        source supplies matching finite (P,) RF MHz and complex IQ arrays,
        P >= 11, with distinct frequencies. A recorded partial scan or invalid
        spectrum raises AnalysisFailed. A stop request alone does not establish
        whether the scan is partial. Sample order does not affect the result.

        Select up to the supplied name count by SNR / FWHM, then pair them
        in ascending MHz order. Unmatched names produce a warning; zero
        candidates is a successful analysis. No live parameters are read.
        plots receives the raw magnitude curve with dip markers, edge flags
        and thresholds. The returned summary omits excess unnamed candidates.
        """
        if (
            "completion" in source.metadata
            and RunMetadataContent(source.metadata).completion == "partial"
        ):
            raise AnalysisFailed(
                "Range find needs a complete scan; acquisition is partial"
            )
        freqs = np.asarray(source.result.freqs, dtype=np.float64)
        signals = np.asarray(source.result.signals, dtype=np.complex128)
        magnitude = np.abs(signals)
        summary_gates = RangeFindGates(
            options.min_snr, options.max_fwhm, options.min_separation
        )
        try:
            survey = survey_spectrum_dips(
                freqs,
                magnitude,
                min_snr=options.min_snr,
                max_fwhm=options.max_fwhm,
                min_separation=options.min_separation,
            )
        except ValueError as error:
            # Options are validated at construction; the survey validates the data.
            raise AnalysisFailed(str(error)) from error

        count = len(options.resonators)
        selected = sorted(survey.candidates[:count], key=lambda dip: dip.freq)
        resonators = tuple(
            ResonatorDip(freq=dip.freq, snr=dip.snr, fwhm=dip.fwhm, name=name)
            for name, dip in zip(
                options.resonators[: len(selected)], selected, strict=True
            )
        )
        unused_names = tuple(options.resonators[len(selected) :])
        diagnostic = (
            f"找到 {len(selected)} 個，名單 {count} 個；"
            f"{', '.join(unused_names)} 未配到，前面的名稱可能錯位"
            if unused_names
            else None
        )
        unnamed = survey.candidates[count:]
        rejected: list[RejectedDipSummary] = []
        for dip in survey.rejected:
            row = RejectedDipSummary(
                freq=dip.freq, gate=dip.gate, value=dip.value, limit=dip.limit
            )
            if dip.neighbor is not None:
                row["neighbor"] = dip.neighbor
            rejected.append(row)

        summary = RangeFindSummary(
            resonators=resonators,
            unnamed=tuple(sorted(unnamed[:_MAX_UNNAMED], key=lambda dip: dip.freq)),
            unnamed_omitted=max(0, len(unnamed) - _MAX_UNNAMED),
            rejected=tuple(rejected),
            edges=survey.edges,
            unused_names=unused_names,
            gates=summary_gates,
            identity_diagnostic=diagnostic,
        )
        order = np.argsort(freqs)
        _plot_dips(freqs[order], magnitude[order], summary, unnamed, plots=plots)
        return summary


def _plot_dips(
    freqs: NDArray[np.float64],
    magnitude: NDArray[np.float64],
    summary: RangeFindSummary,
    unnamed: tuple[SurveyDip, ...],
    *,
    plots: Plots,
) -> None:
    """Overlay survey markers on the original, sorted magnitude samples."""
    # Use a local CJK family so that English axis typography stays unchanged.
    installed = set(get_font_names())
    label_font = next(
        (
            family
            for family in ("Noto Sans CJK TC", "Microsoft JhengHei", "PingFang TC")
            if family in installed
        ),
        "sans-serif",
    )
    gates = summary.gates
    fig, ax = plots.subplots(num="fit", layout="constrained")
    fig.suptitle("One-tone survey · Resonators · IQ magnitude")
    ax.set(
        xlabel="Readout RF frequency (MHz)",
        ylabel="Magnitude of mean IQ (a.u.)",
        title=(
            f"Min SNR {gates.min_snr:g} · Max FWHM {gates.max_fwhm:g} MHz"
            f" · Min sep {gates.min_separation:g} MHz"
        ),
    )
    ax.plot(freqs, magnitude, ".-", color="C0", label="Measured samples")
    if unnamed:
        centers = [dip.freq for dip in unnamed]
        ax.plot(
            centers,
            np.interp(centers, freqs, magnitude),
            "o",
            color="0.55",
            markersize=5,
            label="Unnamed candidates",
        )
    for gate, color, label in (
        ("snr", "tab:orange", "落選：SNR"),
        ("fwhm", "tab:purple", "落選：FWHM"),
        ("separation", "tab:green", "落選：間距"),
    ):
        centers = [dip["freq"] for dip in summary.rejected if dip["gate"] == gate]
        if centers:
            ax.plot(
                centers,
                np.interp(centers, freqs, magnitude),
                "o",
                markerfacecolor="none",
                markeredgecolor=color,
                markeredgewidth=1.5,
                markersize=8,
                label=label,
            )
    resonators = summary.resonators
    if resonators:
        centers = [dip.freq for dip in resonators]
        heights = np.interp(centers, freqs, magnitude)
        ax.plot(
            centers,
            heights,
            "*",
            color="crimson",
            markersize=11,
            label="Named dips",
        )
        # Reserve space above the trace so the frequency labels never hide dip markers.
        bottom, top = ax.get_ylim()
        ax.set_ylim(top=top + 0.45 * (top - bottom))
        span = freqs[-1] - freqs[0]
        for row, (dip, y) in enumerate(zip(resonators, heights, strict=True)):
            fraction = (dip.freq - freqs[0]) / span
            if fraction < 0.16:
                alignment, anchor = "left", 0.0
            elif fraction > 0.84:
                alignment, anchor = "right", 1.0
            else:
                alignment, anchor = "center", 0.5
            ax.annotate(
                f"{dip.name}: {dip.freq:.6f} MHz",
                (dip.freq, y),
                xytext=(dip.freq, 0.76 + 0.08 * (row % 3)),
                textcoords=("data", "axes fraction"),
                ha=alignment,
                fontfamily=label_font,
                fontsize=10,
                arrowprops={"arrowstyle": "-", "color": "0.35", "relpos": (anchor, 0)},
            )
    for edge in summary.edges:
        is_low = edge == "low"
        boundary = freqs[0] if is_low else freqs[-1]
        ax.axvline(boundary, color="0.8", linewidth=1.5)
        ax.annotate(
            "可能有谷",
            (boundary, 0.98),
            xycoords=("data", "axes fraction"),
            xytext=(5 if is_low else -5, 0),
            textcoords="offset points",
            ha="left" if is_low else "right",
            va="top",
            fontfamily=label_font,
            fontsize=10,
            color="0.35",
        )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncols=3,
        prop={"family": label_font, "size": 10},
    )
    fig.show()
