"""Single-shot T1 versus probe length and either gain or frequency.

GAIN_DEFINITION exposes length + gain at 'singleshot/t1_tone_sweep/gain'.
FREQ_DEFINITION exposes length + frequency at 'singleshot/t1_tone_sweep/freq'.
Each form supplies exactly one outer sweep, as required by the core run.
Gain Analyze reads its captured calibration; both hooks use the saved readout cfg.
"""

from __future__ import annotations

from pathlib import Path

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    Guide,
)
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.singleshot.t1_tone_sweep.core import (
    T1WithToneSweepCommonCfg,
    T1WithToneSweepResult,
)
from zcu_lab.v2.singleshot.t1_tone_sweep.form import (
    make_form_freq,
    make_form_gain,
)
from zcu_lab.v2.singleshot.t1_tone_sweep.freq import (
    T1WithToneSweepFreqCfg as FreqCfg,
)
from zcu_lab.v2.singleshot.t1_tone_sweep.freq import T1WithToneSweepFreqExp
from zcu_lab.v2.singleshot.t1_tone_sweep.gain import (
    T1WithToneSweepGainCfg as GainCfg,
)
from zcu_lab.v2.singleshot.t1_tone_sweep.gain import T1WithToneSweepGainExp
from zcu_lab.v2.support.measure.singleshot_shared import (
    read_analysis_float,
)
from zcu_lab.v2.support.singleshot.util import readout_confusion_matrix

type SsT1ToneSweepRunResult[CfgT: T1WithToneSweepCommonCfg] = RunRecord[
    CfgT, T1WithToneSweepResult
]


def _analyze_gain(
    req: AnalyzeRequest[SsT1ToneSweepRunResult[GainCfg], None], *, plots: Plots
) -> None:
    ac_coeff = read_analysis_float(req.parameters, "$qubit.ext.ac_stark_coeff")
    cfg = req.run_result.cfg
    confusion = readout_confusion_matrix(None if cfg is None else cfg.readout)
    experiment = T1WithToneSweepGainExp()
    experiment.analyze(
        req.run_result,
        experiment.Options(ac_coeff=ac_coeff, confusion_matrix=confusion),
        plots=plots,
    )


def _run_gain(cfg: GainCfg, *, context: RunContext) -> SsT1ToneSweepRunResult[GainCfg]:
    return RunRecord(cfg=cfg, result=T1WithToneSweepGainExp().run(cfg, context=context))


GAIN_DEFINITION = Adapter(
    spec=T1WithToneSweepGainExp.AXES_SPEC,
    make_form=make_form_gain,
    run=_run_gain,
    guide=Guide(markdown=Path(__file__).with_name("guide.gain.md")),
    analysis=Analysis(fn=_analyze_gain),
)


def _analyze_freq(
    req: AnalyzeRequest[SsT1ToneSweepRunResult[FreqCfg], None], *, plots: Plots
) -> None:
    cfg = req.run_result.cfg
    confusion = readout_confusion_matrix(None if cfg is None else cfg.readout)
    experiment = T1WithToneSweepFreqExp()
    experiment.analyze(
        req.run_result,
        experiment.Options(confusion_matrix=confusion),
        plots=plots,
    )


def _run_freq(cfg: FreqCfg, *, context: RunContext) -> SsT1ToneSweepRunResult[FreqCfg]:
    return RunRecord(cfg=cfg, result=T1WithToneSweepFreqExp().run(cfg, context=context))


FREQ_DEFINITION = Adapter(
    spec=T1WithToneSweepFreqExp.AXES_SPEC,
    make_form=make_form_freq,
    run=_run_freq,
    guide=Guide(markdown=Path(__file__).with_name("guide.freq.md")),
    analysis=Analysis(fn=_analyze_freq),
)
