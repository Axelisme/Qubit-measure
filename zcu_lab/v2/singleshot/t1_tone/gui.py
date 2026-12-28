from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TypeAlias

from zcu_tools.analysis.fitting.multi_decay import PopulationDecayAnalysis
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    Guide,
    ParameterWriteback,
    WritebackItem,
    WritebackRequest,
)
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.singleshot.t1_tone.core import (
    T1WithToneAnalyzeOptions,
    T1WithToneCfg,
    T1WithToneExp,
    T1WithToneResult,
)
from zcu_lab.v2.singleshot.t1_tone.form import make_form

# The first decay time is written to the t1_with_tone parameter context key.
SsT1ToneRunResult: TypeAlias = RunRecord[T1WithToneCfg, T1WithToneResult]


def _analyze(
    req: AnalyzeRequest[SsT1ToneRunResult, None], *, plots: Plots
) -> PopulationDecayAnalysis:
    return T1WithToneExp().analyze(
        req.run_result, T1WithToneAnalyzeOptions(), plots=plots
    )


def _writeback(
    req: WritebackRequest[SsT1ToneRunResult, PopulationDecayAnalysis],
) -> Sequence[WritebackItem]:
    return [
        ParameterWriteback(
            target_name="$qubit.ext.t1_with_tone",
            description=(
                "T1 of the dominant e-population decay mode under the probe tone (µs). "
                "Stop starts at 5 × this value."
            ),
            proposed_value=req.analyze_result.decay_times[0],
        ),
    ]


def _summary_lines(source: SsT1ToneRunResult) -> tuple[str, ...]:
    cfg = source.cfg
    if cfg is None:
        return ()
    return (f"Reps×Rounds: {cfg.reps}×{cfg.rounds}",)


def _run(
    cfg: T1WithToneCfg, *, context: RunContext
) -> RunRecord[T1WithToneCfg, T1WithToneResult]:
    return RunRecord(cfg=cfg, result=T1WithToneExp().run(cfg, context=context))


DEFINITION = Adapter(
    spec=T1WithToneExp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(fn=_analyze, writeback=_writeback, summary_lines=_summary_lines),
)
