"""Measure adapter for heralded Local Z."""

from collections.abc import Sequence
from pathlib import Path
from typing import TypeAlias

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

from zcu_lab.v2.support.measure.cz_gate import cz_gate_writeback_items

from .._local_z import LocalZAnalysis, LocalZOptions
from .core import LocalZHeraldedCfg, LocalZHeraldedExp, LocalZHeraldedResult
from .form import LocalZHeraldedInput, make_form

LocalZHeraldedRun: TypeAlias = RunRecord[LocalZHeraldedCfg, LocalZHeraldedResult]


def _analyze(
    req: AnalyzeRequest[LocalZHeraldedRun, LocalZOptions], *, plots: Plots
) -> LocalZAnalysis:
    """Analyze saved source cfg/counts, never the current Form or library."""
    return LocalZHeraldedExp().analyze(req.run_result, req.analyze_params, plots=plots)


def _get_writeback_items(
    req: WritebackRequest[LocalZHeraldedRun, LocalZAnalysis],
) -> Sequence[WritebackItem]:
    """Propose the source gate and slot with both measured local Z corrections.

    The pulses stay. Missing Run/Load capture raises ValueError; a missing cfg or
    either missing correction returns no rows.
    """
    parameters = req.ctx.parameters
    if parameters is None:
        raise ValueError("Heralded Local Z writeback requires captured parameters")
    cfg = req.run_result.cfg
    qubit1, qubit2 = (fit.correction_deg for fit in req.analyze_result.fits)
    if cfg is None or qubit1 is None or qubit2 is None:
        return []
    return cz_gate_writeback_items(
        cfg.gate,
        parameters,
        description="CZ gate with both measured local Z corrections",
        field_updates=(
            ("correction_qubit1_deg", qubit1),
            ("correction_qubit2_deg", qubit2),
        ),
    )


def run(inp: LocalZHeraldedInput, *, context: RunContext) -> LocalZHeraldedRun:
    """Run the settings the Form built and retain them with the counts."""
    if inp.cfg is None:
        raise ValueError("Heralded Local Z input must come from its Form")
    return RunRecord(
        cfg=inp.cfg, result=LocalZHeraldedExp().run(inp.cfg, context=context)
    )


def _summary_lines(source: LocalZHeraldedRun) -> tuple[str, ...]:
    """Display the retained cfg's shots per point."""
    cfg = source.cfg
    if cfg is None:
        return ()
    return (f"Reps×Rounds {cfg.reps}×{cfg.rounds}",)


DEFINITION = Adapter(
    spec=LocalZHeraldedExp.AXES_SPEC,
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=lambda source, env: LocalZOptions(),
        writeback=_get_writeback_items,
        summary_lines=_summary_lines,
    ),
)
