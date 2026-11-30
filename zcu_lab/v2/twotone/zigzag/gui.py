"""GUI adapter for the plain ZigZag repetition experiment."""

from __future__ import annotations

from pathlib import Path
from typing import TypeAlias

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    Guide,
)
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.twotone.zigzag.core import ZigZagCfg, ZigZagExp, ZigZagResult

from .form import make_form

ZigZagRunResult: TypeAlias = RunRecord[ZigZagCfg, ZigZagResult]


def _ZigZag_make_form(ctx: FormContext) -> Form[ZigZagCfg]:
    """Build this adapter's definition using captured Open/Reset sources."""
    return make_form(ctx)


def _run(cfg: ZigZagCfg, *, context: RunContext) -> RunRecord[ZigZagCfg, ZigZagResult]:
    """Acquire a trace and retain the experiment configuration with its result."""
    return RunRecord(cfg=cfg, result=ZigZagExp().run(cfg, context=context))


def _analyze(req: AnalyzeRequest[ZigZagRunResult, None], *, plots: Plots) -> None:
    """Redraw the selected source without analysis options or writeback."""
    ZigZagExp().analyze(req.run_result, req.analyze_params, plots=plots)


def _summary_lines(source: ZigZagRunResult) -> tuple[str, ...]:
    """Show the recorded acquisition settings only when the source has a cfg."""
    cfg = source.cfg
    return () if cfg is None else (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


DEFINITION = Adapter(
    spec=ZigZagExp.AXES_SPEC,
    make_form=_ZigZag_make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(fn=_analyze, summary_lines=_summary_lines),
)
