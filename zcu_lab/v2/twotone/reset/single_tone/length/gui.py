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

from zcu_lab.v2.twotone.reset.single_tone.length.core import (
    LengthCfg,
    LengthExp,
    LengthResult,
)
from zcu_lab.v2.twotone.reset.single_tone.length.form import make_form

SingleToneLengthRunResult: TypeAlias = RunRecord[LengthCfg, LengthResult]


def _SingleToneLength_make_form(ctx: FormContext) -> Form[LengthCfg]:
    """Build this adapter's definition using captured Open/Reset sources."""
    return make_form(ctx)


def _SingleToneLength_analyze(
    req: AnalyzeRequest[SingleToneLengthRunResult, None],
    *,
    plots: Plots,
) -> None:
    LengthExp().analyze(req.run_result, None, plots=plots)
    return


def _run(cfg: LengthCfg, *, context: RunContext) -> RunRecord[LengthCfg, LengthResult]:
    """Acquire a trace and retain the experiment configuration with its result."""
    return RunRecord(cfg=cfg, result=LengthExp().run(cfg, context=context))


def _summary_lines(source: RunRecord[LengthCfg, LengthResult]) -> tuple[str, ...]:
    """Report the saved configuration's requested repetitions and rounds."""
    if source.cfg is None:
        return ()
    return (f"Reps × Rounds: {source.cfg.reps} × {source.cfg.rounds}",)


DEFINITION = Adapter(
    spec=LengthExp.AXES_SPEC,
    make_form=_SingleToneLength_make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(fn=_SingleToneLength_analyze, summary_lines=_summary_lines),
)
