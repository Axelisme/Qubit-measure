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
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.singleshot.mist.freq.core import (
    FreqAnalyzeOptions,
    FreqCfg,
    FreqDepExp,
    FreqResult,
)
from zcu_lab.v2.singleshot.mist.freq.form import make_form
from zcu_lab.v2.support.singleshot.util import readout_confusion_matrix

MistFreqRunResult: TypeAlias = RunRecord[FreqCfg, FreqResult]


def _analyze(
    req: AnalyzeRequest[MistFreqRunResult, None],
    *,
    plots: Plots,
) -> None:
    options = FreqAnalyzeOptions(
        confusion_matrix=readout_confusion_matrix(
            None if req.run_result.cfg is None else req.run_result.cfg.readout
        ),
    )
    FreqDepExp().analyze(req.run_result, options, plots=plots)
    return


def _summary_lines(source: MistFreqRunResult) -> tuple[str, ...]:
    cfg = source.cfg
    if cfg is None:
        return ()
    return (f"Reps×Rounds: {cfg.reps}×{cfg.rounds}",)


def _run(cfg: FreqCfg, *, context: RunContext) -> RunRecord[FreqCfg, FreqResult]:
    return RunRecord(cfg=cfg, result=FreqDepExp().run(cfg, context=context))


DEFINITION = Adapter(
    spec=FreqDepExp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(fn=_analyze, summary_lines=_summary_lines),
)
