"""Connect readout length tuning to the Measure tab."""

from pathlib import Path

from zcu_tools.cfg_model import ArbWaveformCfg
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

from zcu_lab.v2.support.measure.readout_tuning import tuning_readout_target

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
    """Propose the selected ADC window and matching pulse length in µs.

    Use the point module captured at Run time, not the measured readout cfg.
    Keep its pulse-minus-window margin and inline the adjusted waveform.
    Return no item without a pick, Run cfg, or captured pulse readout. An
    asset-backed arbitrary waveform has no adjustable length, so skip it too.
    """
    length = req.analyze_result.length
    parameters = req.ctx.parameters
    if (
        length is None
        or req.run_result.cfg is None
        or parameters is None
        or (source := tuning_readout_target(req.ctx)) is None
    ):
        return []
    target, readout = source
    waveform = readout.waveform
    if isinstance(waveform, str):
        waveform = parameters.library.waveform_spec(waveform)
    if isinstance(waveform, ArbWaveformCfg):
        return []

    margin = float(waveform.length) - float(readout.ro_length)
    resized = waveform.model_copy(update={"length": length + margin})
    return [
        ModuleWriteback(
            target_name=target,
            description="Readout length selected by smoothed repeatability",
            proposal=readout.model_copy(
                update={"ro_length": length, "waveform": resized}
            ),
        )
    ]


DEFINITION = Adapter(
    spec=ReadoutTuneLengthExp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(fn=_analyze, writeback=_writeback),
)
