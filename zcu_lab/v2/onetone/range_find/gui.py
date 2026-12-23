"""Measure GUI attachment for coarse pulse-readout resonance discovery."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, TypeAlias

from zcu_tools.cfg_model import FieldMeta
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    Guide,
    ParameterWriteback,
    WritebackItem,
    WritebackRequest,
)
from zcu_tools.gui.expected_error import InvalidInputError
from zcu_tools.gui.session.types import DocumentSetCapture, SessionEnv
from zcu_tools.plotting.plots import Plots

from .core import (
    DEFAULT_MAX_FWHM_MHZ,
    DEFAULT_MIN_SEPARATION_MHZ,
    DEFAULT_MIN_SNR,
    RangeFindCfg,
    RangeFindExp,
    RangeFindOptions,
    RangeFindResult,
    RangeFindSummary,
)
from .form import make_form, resonator_frequencies

RangeFindRun: TypeAlias = RunRecord[RangeFindCfg, RangeFindResult]


@dataclass
class RangeFindParams:
    """Operator inputs for one static analysis, independent of the acquisition.

    resonators is comma-separated names in frequency order (default R1); blank
    names on the whole field mean no assignment. min_snr is the dimensionless
    prominence-to-noise floor (default 8), max_fwhm is the width ceiling in MHz
    (default 25), and min_separation is the minimum gap in MHz (default 1).
    """

    resonators: Annotated[
        str,
        FieldMeta(
            label="Resonators",
            description="Names in frequency order, separated by commas; blank assigns no names.",
        ),
    ] = "R1"
    min_snr: Annotated[
        float,
        FieldMeta(
            label="Min SNR", unit="a.u.", description="Minimum dip prominence / noise."
        ),
    ] = DEFAULT_MIN_SNR
    max_fwhm: Annotated[float, FieldMeta(label="Max FWHM", unit="MHz")] = (
        DEFAULT_MAX_FWHM_MHZ
    )
    min_separation: Annotated[float, FieldMeta(label="Min separation", unit="MHz")] = (
        DEFAULT_MIN_SEPARATION_MHZ
    )

    def to_options(self) -> RangeFindOptions:
        """Return validated core options from comma-separated names and three gates.

        Whitespace-only text means an empty list. Core trims each name and raises
        ValueError for invalid names, more than 64 names or invalid thresholds.
        """
        return RangeFindOptions(
            resonators=self.resonators.split(",") if self.resonators.strip() else [],
            min_snr=self.min_snr,
            max_fwhm=self.max_fwhm,
            min_separation=self.min_separation,
        )


def _get_analyze_params(_source: RangeFindRun, _ctx: SessionEnv) -> RangeFindParams:
    return RangeFindParams()


def _analyze(
    req: AnalyzeRequest[RangeFindRun, RangeFindParams], *, plots: Plots
) -> RangeFindSummary:
    try:
        options = req.analyze_params.to_options()
    except ValueError as error:
        raise InvalidInputError(str(error)) from error
    summary = RangeFindExp().analyze(req.run_result, options, plots=plots)
    if not summary.resonators:
        return summary
    names = [dip.name for dip in summary.resonators]
    if _has_captured_order(req.parameters, names):
        return summary
    diagnostic = "dip 與元件身分配對待確認"
    if summary.identity_diagnostic is not None:
        diagnostic += f"；{summary.identity_diagnostic}"
    return replace(summary, identity_diagnostic=diagnostic)


def _has_captured_order(
    parameters: DocumentSetCapture | None, names: list[str]
) -> bool:
    """Use the fixed Run/Load capture to check for strictly increasing frequencies."""
    if parameters is None:
        return False
    captured_names = parameters.document().components
    frequencies = resonator_frequencies(
        parameters, [name for name in names if name in captured_names]
    )
    return (
        frequencies is not None
        and len(frequencies) == len(names)
        and all(
            left < right
            for left, right in zip(frequencies, frequencies[1:], strict=False)
        )
    )


def _get_writeback_items(
    req: WritebackRequest[RangeFindRun, RangeFindSummary],
) -> Sequence[WritebackItem]:
    """Propose independently selectable <name>.freq MHz rows, without applying them.

    Carry the pairing warning in each description without disabling Apply.
    ADR-0008 upserts existing resonators or creates missing ones with defaults.
    Unnamed or rejected dips never contribute rows.
    """
    summary = req.analyze_result
    diagnostic = (
        ""
        if summary.identity_diagnostic is None
        else f"; {summary.identity_diagnostic}"
    )
    return [
        ParameterWriteback(
            target_name=f"{dip.name}.freq",
            description=f"Coarse dip frequency (MHz), SNR {dip.snr:.6g}{diagnostic}",
            proposed_value=dip.freq,
            create_kind="resonator",
        )
        for dip in summary.resonators
    ]


def run(
    cfg: RangeFindCfg, *, context: RunContext
) -> RunRecord[RangeFindCfg, RangeFindResult]:
    """Acquire with cfg and retain it as the analysis and save source."""
    return RunRecord(cfg=cfg, result=RangeFindExp().run(cfg, context=context))


def _summary_lines(source: RangeFindRun) -> tuple[str, ...]:
    """Report configured averaging from the analyzed Run or Load, if available."""
    cfg = source.cfg
    return () if cfg is None else (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


DEFINITION = Adapter(
    spec=RangeFindExp.AXES_SPEC,
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=_get_analyze_params,
        writeback=_get_writeback_items,
        summary_lines=_summary_lines,
    ),
)
