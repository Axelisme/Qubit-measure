from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, TypeAlias

from zcu_tools.cfg_model import FieldMeta
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    Guide,
)
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.singleshot.mist.power.core import (
    PowerAnalyzeOptions,
    PowerCfg,
    PowerExp,
    PowerResult,
)
from zcu_lab.v2.singleshot.mist.power.form import make_form
from zcu_lab.v2.support.measure.singleshot_shared import (
    read_analysis_float,
)
from zcu_lab.v2.support.singleshot.util import readout_confusion_matrix

MistPowerRunResult: TypeAlias = RunRecord[PowerCfg, PowerResult]


@dataclass
class MistPowerAnalyzeParams:
    """MIST plot settings; log_scale uses a logarithmic gain/photon-number axis."""

    log_scale: Annotated[bool, FieldMeta(label="Logarithmic x-axis")] = False


def _analyze(
    req: AnalyzeRequest[MistPowerRunResult, MistPowerAnalyzeParams],
    *,
    plots: Plots,
) -> None:
    options = PowerAnalyzeOptions(
        ac_coeff=read_analysis_float(req.parameters, "$qubit.ext.ac_stark_coeff"),
        log_scale=req.analyze_params.log_scale,
        confusion_matrix=readout_confusion_matrix(
            None if req.run_result.cfg is None else req.run_result.cfg.readout
        ),
    )
    PowerExp().analyze(req.run_result, options, plots=plots)
    return


def _summary_lines(source: MistPowerRunResult) -> tuple[str, ...]:
    cfg = source.cfg
    if cfg is None:
        return ()
    return (f"Reps×Rounds: {cfg.reps}×{cfg.rounds}",)


def _run(cfg: PowerCfg, *, context: RunContext) -> RunRecord[PowerCfg, PowerResult]:
    return RunRecord(cfg=cfg, result=PowerExp().run(cfg, context=context))


DEFINITION = Adapter(
    spec=PowerExp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=lambda source, env: MistPowerAnalyzeParams(),
        summary_lines=_summary_lines,
    ),
)
