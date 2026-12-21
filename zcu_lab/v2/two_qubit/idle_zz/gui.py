"""Measure attachment for idle ZZ; acquisition never writes calibration."""

from pathlib import Path
from typing import TypeAlias

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import Adapter, Analysis, AnalyzeRequest, Guide
from zcu_tools.plotting.plots import Plots

from .core import (
    IdleZZAnalysis,
    IdleZZCfg,
    IdleZZExp,
    IdleZZOptions,
    IdleZZResult,
)
from .form import IdleZZInput, make_form

IdleZZRun: TypeAlias = RunRecord[IdleZZCfg, IdleZZResult]


def _analyze(
    req: AnalyzeRequest[IdleZZRun, IdleZZOptions], *, plots: Plots
) -> IdleZZAnalysis:
    """Fit saved cfg/raw only; current aliases, Form and library are ignored."""
    return IdleZZExp().analyze(req.run_result, req.analyze_params, plots=plots)


def run(inp: IdleZZInput, *, context: RunContext) -> IdleZZRun:
    """Run the settings the Form built and retain them with the counts."""
    if inp.cfg is None:
        raise ValueError("Idle ZZ input must come from its Form")
    return RunRecord(cfg=inp.cfg, result=IdleZZExp().run(inp.cfg, context=context))


def _summary_lines(source: IdleZZRun) -> tuple[str, ...]:
    """Display the retained cfg's shots per point and its detuning."""
    cfg = source.cfg
    if cfg is None:
        return ()
    return (
        f"Reps×Rounds {cfg.reps}×{cfg.rounds}",
        f"Ramsey detuning {cfg.detune:.4g} MHz",
    )


DEFINITION = Adapter(
    spec=IdleZZExp.AXES_SPEC,
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=lambda source, env: IdleZZOptions(),
        summary_lines=_summary_lines,
    ),
)
