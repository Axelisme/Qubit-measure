"""GUI adapters for gain and frequency scans of the ZigZag experiment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from zcu_tools.cfg_model import FieldMeta
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    Guide,
)
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.twotone.zigzag_scan.core import (
    ZigZagScanAnalysis,
    ZigZagScanAnalyzeOptions,
    ZigZagScanCommonCfg,
    ZigZagScanResult,
)

from .form import make_freq_form, make_gain_form
from .freq import ZigZagScanFreqCfg as FreqCfg
from .freq import ZigZagScanFreqExp, ZigZagScanFreqResult
from .gain import ZigZagScanGainCfg as GainCfg
from .gain import ZigZagScanGainExp, ZigZagScanGainResult

type GainRun = RunRecord[GainCfg, ZigZagScanGainResult]
type FreqRun = RunRecord[FreqCfg, ZigZagScanFreqResult]


@dataclass
class GainAnalyzeParams:
    """Where to look for the minimum, in repeated-gate gain."""

    find_min: Annotated[
        float | None,
        FieldMeta(
            label="Search from",
            unit="a.u.",
            description="Lower end of the search for the minimum; blank starts at the scan edge.",
        ),
    ] = None
    find_max: Annotated[
        float | None,
        FieldMeta(
            label="Search to",
            unit="a.u.",
            description="Upper end of the search for the minimum; blank ends at the scan edge.",
        ),
    ] = None


@dataclass
class FreqAnalyzeParams:
    """Where to look for the minimum, in repeated-gate RF frequency."""

    find_min: Annotated[
        float | None,
        FieldMeta(
            label="Search from",
            unit="MHz",
            description="Lower end of the search for the minimum; blank starts at the scan edge.",
        ),
    ] = None
    find_max: Annotated[
        float | None,
        FieldMeta(
            label="Search to",
            unit="MHz",
            description="Upper end of the search for the minimum; blank ends at the scan edge.",
        ),
    ] = None


def _analyze_gain(
    req: AnalyzeRequest[GainRun, GainAnalyzeParams],
    *,
    plots: Plots,
) -> ZigZagScanAnalysis:
    params = req.analyze_params
    return ZigZagScanGainExp().analyze(
        req.run_result,
        ZigZagScanAnalyzeOptions(find_range=(params.find_min, params.find_max)),
        plots=plots,
    )


def _analyze_freq(
    req: AnalyzeRequest[FreqRun, FreqAnalyzeParams],
    *,
    plots: Plots,
) -> ZigZagScanAnalysis:
    params = req.analyze_params
    return ZigZagScanFreqExp().analyze(
        req.run_result,
        ZigZagScanAnalyzeOptions(find_range=(params.find_min, params.find_max)),
        plots=plots,
    )


def _run_gain(cfg: GainCfg, *, context: RunContext) -> GainRun:
    return RunRecord(cfg=cfg, result=ZigZagScanGainExp().run(cfg, context=context))


def _run_freq(cfg: FreqCfg, *, context: RunContext) -> FreqRun:
    return RunRecord(cfg=cfg, result=ZigZagScanFreqExp().run(cfg, context=context))


def _summary_lines[CfgT: ZigZagScanCommonCfg, ResultT: ZigZagScanResult](
    source: RunRecord[CfgT, ResultT],
) -> tuple[str, ...]:
    cfg = source.cfg
    return () if cfg is None else (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


GAIN_DEFINITION = Adapter(
    spec=ZigZagScanGainExp.RUN_SPEC,
    make_form=make_gain_form,
    run=_run_gain,
    guide=Guide(markdown=Path(__file__).with_name("guide.gain.md")),
    analysis=Analysis(
        fn=_analyze_gain,
        summary_lines=_summary_lines,
        options=lambda source, env: GainAnalyzeParams(),
    ),
)


FREQ_DEFINITION = Adapter(
    spec=ZigZagScanFreqExp.RUN_SPEC,
    make_form=make_freq_form,
    run=_run_freq,
    guide=Guide(markdown=Path(__file__).with_name("guide.freq.md")),
    analysis=Analysis(
        fn=_analyze_freq,
        summary_lines=_summary_lines,
        options=lambda source, env: FreqAnalyzeParams(),
    ),
)
