"""Measure attachment for paired RB with a joint four-class return fit."""

from pathlib import Path
from typing import TypeAlias

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import Adapter, Analysis, AnalyzeRequest, Guide
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.support.paired_rb_analysis import RBOptions

from .._rb import RBAnalyzeInput
from .core import (
    RBHeraldedAnalysis,
    RBHeraldedCfg,
    RBHeraldedExp,
    RBHeraldedResult,
)
from .form import RBHeraldedInput, make_form

RBHeraldedRun: TypeAlias = RunRecord[RBHeraldedCfg, RBHeraldedResult]


def run(inp: RBHeraldedInput, *, context: RunContext) -> RBHeraldedRun:
    """Run the settings the Form built and retain them with the counts."""
    if inp.cfg is None:
        raise ValueError("Heralded two-qubit RB input must come from its Form")
    return RunRecord(cfg=inp.cfg, result=RBHeraldedExp().run(inp.cfg, context=context))


def _analyze(
    req: AnalyzeRequest[RBHeraldedRun, RBAnalyzeInput], *, plots: Plots
) -> RBHeraldedAnalysis:
    """Analyze saved source cfg/counts, never the current Form or library."""
    options = RBOptions(readout_correction=req.analyze_params.readout_correction)
    return RBHeraldedExp().analyze(req.run_result, options, plots=plots)


def _summary_lines(source: RBHeraldedRun) -> tuple[str, ...]:
    cfg = source.cfg
    if cfg is None:
        return ()
    return (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


DEFINITION = Adapter(
    spec=RBHeraldedExp.AXES_SPEC,
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=lambda source, env: RBAnalyzeInput(),
        summary_lines=_summary_lines,
    ),
)
