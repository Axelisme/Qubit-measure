"""Measure adapter for source-bound paired two-qubit RB."""

from pathlib import Path
from typing import TypeAlias

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import Adapter, Analysis, AnalyzeRequest, Guide
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.support.paired_rb_analysis import RBOptions

from .._rb import RBAnalyzeInput
from .core import RBAnalysis, RBCfg, RBExp, RBResult
from .form import RBInput, make_form

RBRun: TypeAlias = RunRecord[RBCfg, RBResult]


def _analyze(req: AnalyzeRequest[RBRun, RBAnalyzeInput], *, plots: Plots) -> RBAnalysis:
    """Analyze saved source cfg/counts, never the current Form or library."""
    options = RBOptions(readout_correction=req.analyze_params.readout_correction)
    return RBExp().analyze(req.run_result, options, plots=plots)


def run(inp: RBInput, *, context: RunContext) -> RBRun:
    """Run the settings the Form built and retain them with the counts."""
    if inp.cfg is None:
        raise ValueError("Two-qubit RB input must come from its Form")
    return RunRecord(cfg=inp.cfg, result=RBExp().run(inp.cfg, context=context))


def _summary_lines(source: RBRun) -> tuple[str, ...]:
    cfg = source.cfg
    if cfg is None:
        return ()
    return (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


DEFINITION = Adapter(
    spec=RBExp.AXES_SPEC,
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=lambda source, env: RBAnalyzeInput(),
        summary_lines=_summary_lines,
    ),
)
