"""Connect readout gain tuning to the Measure tab."""

from pathlib import Path

from zcu_tools.cfg_model import PulseReadoutSpec
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    Guide,
    ModuleWriteback,
    WritebackItem,
    WritebackRequest,
)
from zcu_tools.plotting.plots import Plots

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
    """Propose changing only gain on the captured point's persistent readout module."""
    gain = req.analyze_result.gain
    parameters = req.ctx.parameters
    slot = "$resonator.module.readout"
    if gain is None or parameters is None or not parameters.has_library_key(slot):
        return []
    target = parameters.library_key(slot)
    readout = parameters.library.module_spec(target)
    if not isinstance(readout, PulseReadoutSpec):
        return []
    return [
        ModuleWriteback(
            target_name=target,
            description="Readout gain selected by smoothed repeatability",
            proposal=readout.model_copy(update={"gain": gain}),
        )
    ]


DEFINITION = Adapter(
    spec=ReadoutTunePowerExp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(fn=_analyze, writeback=_writeback),
)
