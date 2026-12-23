from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TypeAlias

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.metadata import RunMetadataContent
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    Guide,
    SessionEnv,
    WritebackItem,
    WritebackRequest,
)
from zcu_tools.gui.app.measure.core import FluxPickResult
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.onetone.flux_dep.core import FluxDepCfg, FluxDepExp, FluxDepResult
from zcu_lab.v2.onetone.flux_dep.form import make_form
from zcu_lab.v2.support.flux_alignment import FluxAlignOptions, FluxLines
from zcu_lab.v2.support.measure.ctx_helpers import flux_align_options
from zcu_lab.v2.support.measure.writeback_helpers import fluxdep_writeback_items

OneToneFluxDepRunResult: TypeAlias = RunRecord[FluxDepCfg, FluxDepResult]


def _options(source: OneToneFluxDepRunResult, env: SessionEnv) -> FluxAlignOptions:
    """Guess both biases from the calibration this Run captured, if any."""
    cfg = source.cfg
    if cfg is None:
        return FluxAlignOptions()
    return flux_align_options(
        env.parameters,
        cfg.flux_dev,
        RunMetadataContent(source.metadata).device_snapshot,
        source.result.values,
    )


def _analyze(
    req: AnalyzeRequest[OneToneFluxDepRunResult, FluxAlignOptions], *, plots: Plots
) -> FluxLines:
    """Draw and align the saved map; the current Form and library are ignored."""
    return FluxDepExp().analyze(req.run_result, req.analyze_params, plots=plots)


def _get_writeback_items(
    req: WritebackRequest[OneToneFluxDepRunResult, FluxLines],
) -> Sequence[WritebackItem]:
    """Propose reference calibration and a raw-fit record if both lines are placed."""
    cfg, lines = req.run_result.cfg, req.analyze_result.lines
    if cfg is None or lines is None:
        return []
    return fluxdep_writeback_items(
        WritebackRequest(
            req.run_result,
            FluxPickResult(lines.flux_half, lines.flux_int, lines.flux_period),
            req.ctx,
        ),
        device_name=cfg.flux_dev,
    )


def run(
    cfg: FluxDepCfg, *, context: RunContext
) -> RunRecord[FluxDepCfg, FluxDepResult]:
    """Acquire with cfg and retain it as the analysis and save source."""
    return RunRecord(cfg=cfg, result=FluxDepExp().run(cfg, context=context))


def _summary_lines(source: OneToneFluxDepRunResult) -> tuple[str, ...]:
    """Report configured averaging from the analyzed Run or Load, if available."""
    cfg = source.cfg
    return () if cfg is None else (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


DEFINITION = Adapter(
    spec=FluxDepExp.AXES_SPEC,
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=_options,
        writeback=_get_writeback_items,
        summary_lines=_summary_lines,
    ),
)
