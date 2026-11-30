from __future__ import annotations

from pathlib import Path
from typing import TypeAlias

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import Adapter, Analysis, AnalyzeRequest, Guide
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.twotone.power_dep.core import PowerCfg, PowerExp, PowerResult

from .form import make_form

PowerDepRunResult: TypeAlias = RunRecord[PowerCfg, PowerResult]


def _PowerDep_make_form(ctx: FormContext) -> Form[PowerCfg]:
    """Build this adapter's definition using captured Open/Reset sources."""
    return make_form(ctx)


def _run(cfg: PowerCfg, *, context: RunContext) -> RunRecord[PowerCfg, PowerResult]:
    """Acquire a trace and retain the experiment configuration with its result."""
    return RunRecord(cfg=cfg, result=PowerExp().run(cfg, context=context))


def _analyze(req: AnalyzeRequest[PowerDepRunResult, None], *, plots: Plots) -> None:
    PowerExp().analyze(req.run_result, req.analyze_params, plots=plots)


def _summary_lines(source: PowerDepRunResult) -> tuple[str, ...]:
    if source.cfg is None:
        return ()
    return (f"Reps × Rounds: {source.cfg.reps} × {source.cfg.rounds}",)


DEFINITION = Adapter(
    spec=PowerExp.AXES_SPEC,
    make_form=_PowerDep_make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(fn=_analyze, summary_lines=_summary_lines),
)
