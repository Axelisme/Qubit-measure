"""GUI adapters for gain and frequency scans of the ZigZag experiment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, TypeAlias

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    Guide,
    ParamMeta,
)
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.twotone.zigzag_scan.core import (
    ZigZagScanAnalysis,
    ZigZagScanAnalyzeOptions,
    ZigZagScanCfg,
    ZigZagScanExp,
    ZigZagScanResult,
)

from .form import make_freq_form, make_gain_form

ZigZagScanRunResult: TypeAlias = RunRecord[ZigZagScanCfg, ZigZagScanResult]


@dataclass
class ZigZagScanAnalyzeParams:
    find_min: Annotated[float | None, ParamMeta(label="Search from")] = None
    find_max: Annotated[float | None, ParamMeta(label="Search to")] = None


def _ZigZagScanBase_analyze(
    req: AnalyzeRequest[ZigZagScanRunResult, ZigZagScanAnalyzeParams], *, plots: Plots
) -> ZigZagScanAnalysis:
    params = req.analyze_params
    return ZigZagScanExp().analyze(
        req.run_result,
        ZigZagScanAnalyzeOptions(find_range=(params.find_min, params.find_max)),
        plots=plots,
    )


def _ZigZagScanGain_make_form(ctx: FormContext) -> Form[ZigZagScanCfg]:
    """Build this adapter's definition using captured Open/Reset sources."""
    return make_gain_form(ctx)


def _run(
    cfg: ZigZagScanCfg, *, context: RunContext
) -> RunRecord[ZigZagScanCfg, ZigZagScanResult]:
    """Acquire a trace and retain the experiment configuration with its result."""
    return RunRecord(cfg=cfg, result=ZigZagScanExp().run(cfg, context=context))


def _ZigZagScanFreq_make_form(ctx: FormContext) -> Form[ZigZagScanCfg]:
    """Build this adapter's definition using captured Open/Reset sources."""
    return make_freq_form(ctx)


def _summary_lines(source: ZigZagScanRunResult) -> tuple[str, ...]:
    cfg = source.cfg
    return () if cfg is None else (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


GAIN_DEFINITION = Adapter(
    spec=ZigZagScanExp.AXES_SPEC,
    make_form=_ZigZagScanGain_make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.gain.md")),
    analysis=Analysis(
        fn=_ZigZagScanBase_analyze,
        summary_lines=_summary_lines,
        options=lambda source, env: ZigZagScanAnalyzeParams(),
    ),
)


FREQ_DEFINITION = Adapter(
    spec=ZigZagScanExp.AXES_SPEC,
    make_form=_ZigZagScanFreq_make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.freq.md")),
    analysis=Analysis(
        fn=_ZigZagScanBase_analyze,
        summary_lines=_summary_lines,
        options=lambda source, env: ZigZagScanAnalyzeParams(),
    ),
)
