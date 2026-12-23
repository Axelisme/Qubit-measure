from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from zcu_tools.cfg_model import FieldMeta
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

from zcu_lab.v2.singleshot.amp_rabi.core import (
    AmpRabiAnalyzeOptions,
    AmpRabiCfg,
    AmpRabiExp,
    AmpRabiFit,
    AmpRabiResult,
)
from zcu_lab.v2.singleshot.amp_rabi.form import make_form
from zcu_lab.v2.support.measure.singleshot_rabi import rabi_calibration_writeback

SsAmpRabiRunResult = RunRecord[AmpRabiCfg, AmpRabiResult]


@dataclass
class SsAmpRabiAnalyzeParams:
    initial_state: Annotated[
        Literal["ground", "excited"], FieldMeta(label="Initial State")
    ] = "ground"


def _analyze(
    req: AnalyzeRequest[SsAmpRabiRunResult, SsAmpRabiAnalyzeParams], *, plots: Plots
) -> AmpRabiFit:
    return AmpRabiExp().analyze(
        req.run_result,
        AmpRabiAnalyzeOptions(initial_state=req.analyze_params.initial_state),
        plots=plots,
    )


def _writeback(
    req: WritebackRequest[SsAmpRabiRunResult, AmpRabiFit],
) -> Sequence[WritebackItem]:
    return rabi_calibration_writeback(
        req.analyze_result.joint_fit,
        None if req.run_result.cfg is None else req.run_result.cfg.readout,
        req.ctx.parameters,
    )


def _summary_lines(source: SsAmpRabiRunResult) -> tuple[str, ...]:
    cfg = source.cfg
    if cfg is None:
        return ()
    return (f"Reps×Rounds: {cfg.reps}×{cfg.rounds}",)


def _run(
    cfg: AmpRabiCfg, *, context: RunContext
) -> RunRecord[AmpRabiCfg, AmpRabiResult]:
    return RunRecord(cfg=cfg, result=AmpRabiExp().run(cfg, context=context))


DEFINITION = Adapter(
    spec=AmpRabiExp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=lambda source, env: SsAmpRabiAnalyzeParams(),
        summary_lines=_summary_lines,
        writeback=_writeback,
    ),
)
