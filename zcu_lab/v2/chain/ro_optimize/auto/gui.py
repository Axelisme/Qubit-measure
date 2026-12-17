"""Connect the five-read search, analysis, and module proposal to Measure."""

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

from zcu_lab.v2.support.auto_search import AutoSearchAnalysis
from zcu_lab.v2.support.measure.readout_tuning import tuning_readout_target
from zcu_lab.v2.support.measure.writeback_helpers import module_writeback
from zcu_lab.v2.support.readout_tuning import resized_pulse_length

from .core import ReadoutTuneAutoCfg, ReadoutTuneAutoExp, ReadoutTuneAutoResult
from .form import make_form

type _Run = RunRecord[ReadoutTuneAutoCfg, ReadoutTuneAutoResult]


def _run(cfg: ReadoutTuneAutoCfg, *, context: RunContext) -> _Run:
    """Run the search and retain its typed configuration for Load and Analyze."""
    return RunRecord(cfg=cfg, result=ReadoutTuneAutoExp().run(cfg, context=context))


def _analyze(req: AnalyzeRequest[_Run, None], *, plots: Plots) -> AutoSearchAnalysis:
    """Rebuild the final figure and summary from the selected Run or Load."""
    return ReadoutTuneAutoExp().analyze(req.run_result, None, plots=plots)


def _writeback(req: WritebackRequest[_Run, AutoSearchAnalysis]) -> list[WritebackItem]:
    """Propose the confirmed, measured readout settings at the captured slot."""
    cfg = req.run_result.cfg
    analysis = req.analyze_result
    if (
        cfg is None
        or analysis.endpoint is None
        or analysis.confirmed_score is None
        or (target := tuning_readout_target(req.ctx)) is None
    ):
        return []
    freq, gain, length = analysis.endpoint
    item = module_writeback(
        cfg.readout,
        target=target,
        description="Readout settings selected by consecutive-read repeatability",
        field_updates=(
            ("freq", freq),
            ("gain", gain),
            ("ro_length", length),
            ("waveform.length", resized_pulse_length(cfg.readout, length)),
        ),
    )
    item.note = " · ".join(analysis.notes) or None
    return [item]


DEFINITION = Adapter(
    spec=ReadoutTuneAutoExp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(
        markdown=Path(__file__).with_name("guide.md"),
        schematic=Path(__file__).with_name("schematic.png"),
    ),
    analysis=Analysis(
        fn=_analyze,
        summary_lines=ReadoutTuneAutoExp().summary_lines,
        writeback=_writeback,
    ),
)
