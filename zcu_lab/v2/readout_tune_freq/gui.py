"""Connect readout frequency tuning to the Measure tab."""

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

from zcu_lab.v2.support.measure.readout_tuning import tuning_scalar_writeback

from .core import (
    ReadoutTuneFreqAnalysis,
    ReadoutTuneFreqCfg,
    ReadoutTuneFreqExp,
    ReadoutTuneFreqResult,
)
from .form import make_form

type _Run = RunRecord[ReadoutTuneFreqCfg, ReadoutTuneFreqResult]


def _run(cfg: ReadoutTuneFreqCfg, *, context: RunContext) -> _Run:
    return RunRecord(cfg=cfg, result=ReadoutTuneFreqExp().run(cfg, context=context))


def _analyze(
    req: AnalyzeRequest[_Run, None], *, plots: Plots
) -> ReadoutTuneFreqAnalysis:
    return ReadoutTuneFreqExp().analyze(req.run_result, None, plots=plots)


def _writeback(
    req: WritebackRequest[_Run, ReadoutTuneFreqAnalysis],
) -> list[WritebackItem]:
    snapshot = req.run_result.cfg
    freq = req.analyze_result.freq
    if snapshot is None or freq is None:
        return []
    return tuning_scalar_writeback(
        req.ctx,
        snapshot.readout,
        gain=snapshot.readout_gain,
        freq=freq,
        window=snapshot.readout_length,
        description="Readout frequency selected by smoothed repeatability",
    )


DEFINITION = Adapter(
    spec=ReadoutTuneFreqExp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(
        markdown=Path(__file__).with_name("guide.md"),
        schematic=Path(__file__).with_name("schematic.png"),
    ),
    analysis=Analysis(fn=_analyze, writeback=_writeback),
)
