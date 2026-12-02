"""GUI adapters for gain and frequency scans of the ZigZag experiment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    Guide,
    ParamMeta,
)
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.twotone.zigzag_scan.core import (
    ZigZagScanAnalysis,
    ZigZagScanAnalyzeOptions,
    ZigZagScanBase,
    ZigZagScanCommonCfg,
    ZigZagScanResult,
)

from .form import make_freq_form, make_gain_form
from .freq import ZigZagScanFreqCfg as FreqCfg
from .freq import ZigZagScanFreqExp
from .gain import ZigZagScanGainCfg as GainCfg
from .gain import ZigZagScanGainExp

type ZigZagScanRunResult[CfgT: ZigZagScanCommonCfg] = RunRecord[CfgT, ZigZagScanResult]


@dataclass
class ZigZagScanAnalyzeParams:
    find_min: Annotated[float | None, ParamMeta(label="Search from")] = None
    find_max: Annotated[float | None, ParamMeta(label="Search to")] = None


def _analyze[CfgT: ZigZagScanCommonCfg](
    experiment: ZigZagScanBase[CfgT],
    req: AnalyzeRequest[ZigZagScanRunResult[CfgT], ZigZagScanAnalyzeParams],
    *,
    plots: Plots,
) -> ZigZagScanAnalysis:
    params = req.analyze_params
    return experiment.analyze(
        req.run_result,
        ZigZagScanAnalyzeOptions(find_range=(params.find_min, params.find_max)),
        plots=plots,
    )


def _analyze_gain(
    req: AnalyzeRequest[ZigZagScanRunResult[GainCfg], ZigZagScanAnalyzeParams],
    *,
    plots: Plots,
) -> ZigZagScanAnalysis:
    return _analyze(ZigZagScanGainExp(), req, plots=plots)


def _analyze_freq(
    req: AnalyzeRequest[ZigZagScanRunResult[FreqCfg], ZigZagScanAnalyzeParams],
    *,
    plots: Plots,
) -> ZigZagScanAnalysis:
    return _analyze(ZigZagScanFreqExp(), req, plots=plots)


def _run_gain(cfg: GainCfg, *, context: RunContext) -> ZigZagScanRunResult[GainCfg]:
    return RunRecord(cfg=cfg, result=ZigZagScanGainExp().run(cfg, context=context))


def _run_freq(cfg: FreqCfg, *, context: RunContext) -> ZigZagScanRunResult[FreqCfg]:
    return RunRecord(cfg=cfg, result=ZigZagScanFreqExp().run(cfg, context=context))


def _summary_lines[CfgT: ZigZagScanCommonCfg](
    source: ZigZagScanRunResult[CfgT],
) -> tuple[str, ...]:
    cfg = source.cfg
    return () if cfg is None else (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


GAIN_DEFINITION = Adapter(
    spec=ZigZagScanGainExp.AXES_SPEC,
    make_form=make_gain_form,
    run=_run_gain,
    guide=Guide(markdown=Path(__file__).with_name("guide.gain.md")),
    analysis=Analysis(
        fn=_analyze_gain,
        summary_lines=_summary_lines,
        options=lambda source, env: ZigZagScanAnalyzeParams(),
    ),
)


FREQ_DEFINITION = Adapter(
    spec=ZigZagScanFreqExp.AXES_SPEC,
    make_form=make_freq_form,
    run=_run_freq,
    guide=Guide(markdown=Path(__file__).with_name("guide.freq.md")),
    analysis=Analysis(
        fn=_analyze_freq,
        summary_lines=_summary_lines,
        options=lambda source, env: ZigZagScanAnalyzeParams(),
    ),
)
