"""Measure adapter for CZ amplitude."""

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

from .core import (
    CZAmplitudeAnalysis,
    CZAmplitudeCfg,
    CZAmplitudeExp,
    CZAmplitudeOptions,
    CZAmplitudeResult,
)
from .form import CZAmplitudeInput, make_form

CZAmplitudeRun: TypeAlias = RunRecord[CZAmplitudeCfg, CZAmplitudeResult]


def _analyze(
    req: AnalyzeRequest[CZAmplitudeRun, CZAmplitudeOptions], *, plots: Plots
) -> CZAmplitudeAnalysis:
    """Analyze saved source cfg/counts, never the current Form or library."""
    return CZAmplitudeExp().analyze(req.run_result, req.analyze_params, plots=plots)


def _get_writeback_items(
    req: WritebackRequest[CZAmplitudeRun, CZAmplitudeAnalysis],
) -> Sequence[WritebackItem]:
    """Propose the source gate and slot with both gains times the fitted multiplier.

    Frequencies, lengths, phases, the gain ratio and both local Z corrections stay.
    Missing Run/Load capture raises ValueError; a missing cfg or full turn returns
    no rows.
    """
    parameters = req.ctx.parameters
    if parameters is None:
        raise ValueError("CZ amplitude writeback requires captured parameters")
    cfg, scale = req.run_result.cfg, req.analyze_result.scale
    if cfg is None or scale is None:
        return []
    return cz_gate_writeback_items(
        cfg.gate,
        parameters,
        description="CZ gate with both gains set for one full turn",
        field_updates=(
            ("pulse_qubit1.gain", float(cfg.gate.pulse_qubit1.gain) * scale),
            ("pulse_qubit2.gain", float(cfg.gate.pulse_qubit2.gain) * scale),
        ),
    )


def run(inp: CZAmplitudeInput, *, context: RunContext) -> CZAmplitudeRun:
    """Run the settings the Form built and retain them with the counts."""
    if inp.cfg is None:
        raise ValueError("CZ amplitude input must come from its Form")
    return RunRecord(cfg=inp.cfg, result=CZAmplitudeExp().run(inp.cfg, context=context))


def _summary_lines(source: CZAmplitudeRun) -> tuple[str, ...]:
    """Display the retained cfg's target state and shots per point."""
    cfg = source.cfg
    if cfg is None:
        return ()
    return (f"Target {cfg.target_state}", f"Reps×Rounds {cfg.reps}×{cfg.rounds}")


DEFINITION = Adapter(
    spec=CZAmplitudeExp.AXES_SPEC,
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=lambda source, env: CZAmplitudeOptions(),
        writeback=_get_writeback_items,
        summary_lines=_summary_lines,
    ),
)
