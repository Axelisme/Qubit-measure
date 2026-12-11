"""Wire the T1 readout chain to Measure."""

from pathlib import Path

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import Adapter, Analysis, AnalyzeRequest, Guide
from zcu_tools.plotting.plots import Plots

from .core import (
    ReadoutChainT1Analysis,
    ReadoutChainT1Cfg,
    ReadoutChainT1Exp,
    ReadoutChainT1Result,
)
from .form import make_form

type _Run = RunRecord[ReadoutChainT1Cfg, ReadoutChainT1Result]


def _run(cfg: ReadoutChainT1Cfg, *, context: RunContext) -> _Run:
    return RunRecord(cfg=cfg, result=ReadoutChainT1Exp().run(cfg, context=context))


def _analyze(
    req: AnalyzeRequest[_Run, None], *, plots: Plots
) -> ReadoutChainT1Analysis:
    return ReadoutChainT1Exp().analyze(req.run_result, req.analyze_params, plots=plots)


def _summary_lines(source: _Run) -> tuple[str, ...]:
    cfg = source.cfg
    return () if cfg is None else (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


DEFINITION = Adapter(
    spec=ReadoutChainT1Exp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(
        markdown=Path(__file__).with_name("guide.md"),
        schematic=Path(__file__).with_name("schematic.png"),
    ),
    analysis=Analysis(fn=_analyze, summary_lines=_summary_lines),
)
