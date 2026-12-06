"""Connect readout length tuning to the Measure tab."""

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

from zcu_lab.v2.support.measure.readout_tuning import tuning_readout_target
from zcu_lab.v2.support.measure.writeback_helpers import module_writeback
from zcu_lab.v2.support.readout_tuning import resized_pulse_length

from .core import (
    ReadoutTuneLengthAnalysis,
    ReadoutTuneLengthCfg,
    ReadoutTuneLengthExp,
    ReadoutTuneLengthResult,
)
from .form import make_form

type _Run = RunRecord[ReadoutTuneLengthCfg, ReadoutTuneLengthResult]


def _run(cfg: ReadoutTuneLengthCfg, *, context: RunContext) -> _Run:
    return RunRecord(cfg=cfg, result=ReadoutTuneLengthExp().run(cfg, context=context))


def _analyze(
    req: AnalyzeRequest[_Run, None], *, plots: Plots
) -> ReadoutTuneLengthAnalysis:
    return ReadoutTuneLengthExp().analyze(req.run_result, None, plots=plots)


def _writeback(
    req: WritebackRequest[_Run, ReadoutTuneLengthAnalysis],
) -> list[WritebackItem]:
    snapshot = req.run_result.cfg
    length = req.analyze_result.length
    if (
        snapshot is None
        or length is None
        or (target := tuning_readout_target(req.ctx)) is None
    ):
        return []
    return [
        module_writeback(
            snapshot.readout,
            target=target,
            description="Readout length selected by smoothed repeatability",
            field_updates=(
                ("gain", snapshot.readout_gain),
                ("freq", snapshot.readout_freq),
                ("ro_length", length),
                # The length sweep changes the duration without rescaling sigma.
                ("waveform.length", resized_pulse_length(snapshot.readout, length)),
            ),
        )
    ]


DEFINITION = Adapter(
    spec=ReadoutTuneLengthExp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(
        markdown=Path(__file__).with_name("guide.md"),
        schematic=Path(__file__).with_name("schematic.png"),
    ),
    analysis=Analysis(fn=_analyze, writeback=_writeback),
)
