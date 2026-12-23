from __future__ import annotations

from collections.abc import Sequence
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
    ParameterWriteback,
    WritebackItem,
    WritebackRequest,
)
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.support.measure.writeback_helpers import readout_dpm_writeback_items
from zcu_lab.v2.twotone.ro_optimize.power.core import (
    PowerAnalyzeOptions,
    PowerCfg,
    PowerExp,
    PowerQndAnalysis,
    PowerResult,
)
from zcu_lab.v2.twotone.ro_optimize.power.form import make_form

RoOptPowerRunResult: TypeAlias = RunRecord[PowerCfg, PowerResult]


@dataclass
class RoOptPowerAnalyzeParams:
    """Leave gain empty to inspect curves without proposing any writeback."""

    gain: Annotated[
        float | None,
        FieldMeta(
            label="Selected gain",
            unit="a.u.",
            decimals=4,
            description="Enter the gain to propose for readout, or leave blank to propose nothing.",
        ),
    ] = None


def _RoOptPower_analyze(
    req: AnalyzeRequest[RoOptPowerRunResult, RoOptPowerAnalyzeParams], *, plots: Plots
) -> PowerQndAnalysis:
    options = PowerAnalyzeOptions(gain=req.analyze_params.gain)
    return PowerExp().analyze(req.run_result, options, plots=plots)


def _RoOptPower_get_writeback_items(
    req: WritebackRequest[RoOptPowerRunResult, PowerQndAnalysis],
) -> Sequence[WritebackItem]:
    gain = req.analyze_result.gain
    if gain is None:
        return []
    items: list[WritebackItem] = [
        ParameterWriteback(
            target_name="$qubit.ext.best_ro_gain",
            description="Human-selected QND readout gain (a.u.)",
            proposed_value=gain,
        ),
    ]
    items.extend(
        readout_dpm_writeback_items(
            req.ctx,
            req.run_result.cfg,
            proposed={"best_ro_gain": gain},
        )
    )
    return items


def _RoOptPower_make_form(ctx: FormContext) -> Form[PowerCfg]:
    """Build this adapter's definition using captured Open/Reset sources."""
    return make_form(ctx)


def _summary_lines(source: RoOptPowerRunResult) -> tuple[str, ...]:
    cfg = source.cfg
    if cfg is None:
        return ()
    return (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


def _run(cfg: PowerCfg, *, context: RunContext) -> RunRecord[PowerCfg, PowerResult]:
    """Acquire a trace and retain the experiment configuration with its result."""
    return RunRecord(cfg=cfg, result=PowerExp().run(cfg, context=context))


DEFINITION = Adapter(
    spec=PowerExp.AXES_SPEC,
    make_form=_RoOptPower_make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_RoOptPower_analyze,
        summary_lines=_summary_lines,
        options=lambda source, env: RoOptPowerAnalyzeParams(),
        writeback=_RoOptPower_get_writeback_items,
    ),
)
