from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TypeAlias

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
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.support.auto_search import AutoSearchAnalysis, auto_search_summary_lines
from zcu_lab.v2.support.measure.writeback_helpers import readout_dpm_writeback_items

from .core import AutoOptExp, search_view
from .data import AutoOptCfg, AutoOptResult
from .form import make_form

RoOptAutoRunResult: TypeAlias = RunRecord[AutoOptCfg, AutoOptResult]


def _RoOptAuto_analyze(
    req: AnalyzeRequest[RoOptAutoRunResult, None], *, plots: Plots
) -> AutoSearchAnalysis:
    return AutoOptExp().analyze(req.run_result, None, plots=plots)


def _RoOptAuto_get_writeback_items(
    req: WritebackRequest[RoOptAutoRunResult, AutoSearchAnalysis],
) -> Sequence[WritebackItem]:
    result = req.analyze_result
    if result.endpoint is None or result.confirmed_score is None:
        return ()
    freq, gain, length = result.endpoint
    items: list[WritebackItem] = [
        ParameterWriteback(
            target_name="$qubit.ext.best_ro_freq",
            description="Optimal readout frequency (MHz)",
            proposed_value=freq,
        ),
        ParameterWriteback(
            target_name="$qubit.ext.best_ro_gain",
            description="Optimal readout gain (a.u.)",
            proposed_value=gain,
        ),
        ParameterWriteback(
            target_name="$qubit.ext.best_ro_length",
            description="Optimal readout length (µs)",
            proposed_value=length,
        ),
    ]
    items.extend(
        readout_dpm_writeback_items(
            req.ctx,
            req.run_result.cfg,
            proposed={
                "best_ro_freq": freq,
                "best_ro_gain": gain,
                "best_ro_length": length,
            },
        )
    )
    if result.notes:
        note = " · ".join(result.notes)
        return [replace(item, note=note) for item in items]
    return items


def _summary_lines(source: RoOptAutoRunResult) -> tuple[str, ...]:
    cfg = source.cfg
    if cfg is None:
        return ()
    return auto_search_summary_lines(
        search_view(source), reps=cfg.reps, confirm_reps=cfg.confirm_reps
    )


def _run(
    cfg: AutoOptCfg, *, context: RunContext
) -> RunRecord[AutoOptCfg, AutoOptResult]:
    """Acquire a trace and retain the experiment configuration with its result."""
    return RunRecord(cfg=cfg, result=AutoOptExp().run(cfg, context=context))


DEFINITION = Adapter(
    spec=AutoOptExp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_RoOptAuto_analyze,
        writeback=_RoOptAuto_get_writeback_items,
        summary_lines=_summary_lines,
    ),
)
