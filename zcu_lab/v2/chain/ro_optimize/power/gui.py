"""Connect readout gain tuning to the Measure tab."""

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
from zcu_lab.v2.support.readout_tuning import sweep_bound_note

from .core import (
    ReadoutTunePowerAnalysis,
    ReadoutTunePowerCfg,
    ReadoutTunePowerExp,
    ReadoutTunePowerResult,
)
from .form import make_form

type _Run = RunRecord[ReadoutTunePowerCfg, ReadoutTunePowerResult]


def _run(cfg: ReadoutTunePowerCfg, *, context: RunContext) -> _Run:
    return RunRecord(cfg=cfg, result=ReadoutTunePowerExp().run(cfg, context=context))


def _analyze(
    req: AnalyzeRequest[_Run, None], *, plots: Plots
) -> ReadoutTunePowerAnalysis:
    return ReadoutTunePowerExp().analyze(req.run_result, None, plots=plots)


def _writeback(
    req: WritebackRequest[_Run, ReadoutTunePowerAnalysis],
) -> list[WritebackItem]:
    snapshot = req.run_result.cfg
    gain = req.analyze_result.gain
    if snapshot is None or gain is None:
        return []
    return tuning_writeback(
        req.ctx,
        snapshot.readout,
        field_updates=(("gain", gain),),
        description="Readout gain selected by smoothed repeatability",
        note=sweep_bound_note("Gain", gain, req.run_result.result.gains),
    )


def _summary_lines(source: _Run) -> tuple[str, ...]:
    cfg = source.cfg
    if cfg is None:
        return ()
    return (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


DEFINITION = Adapter(
    spec=ReadoutTunePowerExp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(
        markdown=Path(__file__).with_name("guide.md"),
        schematic=Path(__file__).with_name("schematic.png"),
    ),
    analysis=Analysis(fn=_analyze, summary_lines=_summary_lines, writeback=_writeback),
)
