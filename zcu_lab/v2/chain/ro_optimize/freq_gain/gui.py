"""Connect the readout frequency and gain map to the Measure tab."""

from pathlib import Path

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    Guide,
    WritebackItem,
    WritebackRequest,
)
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.support.measure.readout_tuning import tuning_writeback

from .core import (
    ReadoutTuneFreqGainAnalysis,
    ReadoutTuneFreqGainCfg,
    ReadoutTuneFreqGainExp,
    ReadoutTuneFreqGainResult,
)
from .form import make_form

type _Run = RunRecord[ReadoutTuneFreqGainCfg, ReadoutTuneFreqGainResult]


def _run(cfg: ReadoutTuneFreqGainCfg, *, context: RunContext) -> _Run:
    return RunRecord(cfg=cfg, result=ReadoutTuneFreqGainExp().run(cfg, context=context))


def _analyze(
    req: AnalyzeRequest[_Run, None], *, plots: Plots
) -> ReadoutTuneFreqGainAnalysis:
    return ReadoutTuneFreqGainExp().analyze(req.run_result, None, plots=plots)


def _writeback(
    req: WritebackRequest[_Run, ReadoutTuneFreqGainAnalysis],
) -> list[WritebackItem]:
    cfg = req.run_result.cfg
    pick = req.analyze_result
    if cfg is None or pick.freq is None or pick.gain is None:
        return []
    return tuning_writeback(
        req.ctx,
        cfg.readout,
        field_updates=(("freq", pick.freq), ("gain", pick.gain)),
        description="Readout frequency and gain selected by smoothed repeatability",
        note=" · ".join(pick.bound_notes) or None,
    )


def _summary_lines(source: _Run) -> tuple[str, ...]:
    cfg = source.cfg
    if cfg is None:
        return ()
    return (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


DEFINITION = Adapter(
    spec=ReadoutTuneFreqGainExp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(
        markdown=Path(__file__).with_name("guide.md"),
        schematic=Path(__file__).with_name("schematic.png"),
    ),
    analysis=Analysis(fn=_analyze, summary_lines=_summary_lines, writeback=_writeback),
)
