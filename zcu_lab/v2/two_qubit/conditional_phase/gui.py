"""Measure adapter for conditional phase."""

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

from .._conditional_phase import ConditionalPhaseAnalysis, ConditionalPhaseOptions
from .core import ConditionalPhaseCfg, ConditionalPhaseExp, ConditionalPhaseResult
from .form import ConditionalPhaseInput, make_form

ConditionalPhaseRun: TypeAlias = RunRecord[ConditionalPhaseCfg, ConditionalPhaseResult]


def _analyze(
    req: AnalyzeRequest[ConditionalPhaseRun, ConditionalPhaseOptions], *, plots: Plots
) -> ConditionalPhaseAnalysis:
    """Analyze saved source cfg/counts, never the current Form or library."""
    return ConditionalPhaseExp().analyze(
        req.run_result, req.analyze_params, plots=plots
    )


def _get_writeback_items(
    req: WritebackRequest[ConditionalPhaseRun, ConditionalPhaseAnalysis],
) -> Sequence[WritebackItem]:
    """Propose the source gate and slot with both carriers at the 180° frequency.

    Gains, lengths, phases and both local Z corrections stay. Missing Run/Load
    capture raises ValueError; a missing cfg or frequency returns no rows.
    """
    parameters = req.ctx.parameters
    if parameters is None:
        raise ValueError("Conditional phase writeback requires captured parameters")
    cfg, frequency = req.run_result.cfg, req.analyze_result.frequency_mhz
    if cfg is None or frequency is None:
        return []
    return cz_gate_writeback_items(
        cfg.gate,
        parameters,
        description="CZ gate with both pulses at the 180° frequency",
        field_updates=(
            ("pulse_qubit1.freq", frequency),
            ("pulse_qubit2.freq", frequency),
        ),
    )


def run(inp: ConditionalPhaseInput, *, context: RunContext) -> ConditionalPhaseRun:
    """Run the settings the Form built and retain them with the counts."""
    if inp.cfg is None:
        raise ValueError("Conditional phase input must come from its Form")
    return RunRecord(
        cfg=inp.cfg, result=ConditionalPhaseExp().run(inp.cfg, context=context)
    )


def _summary_lines(source: ConditionalPhaseRun) -> tuple[str, ...]:
    """Display the retained cfg's Ramsey target and shots per point."""
    cfg = source.cfg
    if cfg is None:
        return ()
    return (
        f"Ramsey target {cfg.target.capitalize()}",
        f"Reps×Rounds {cfg.reps}×{cfg.rounds}",
    )


DEFINITION = Adapter(
    spec=ConditionalPhaseExp.AXES_SPEC,
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=lambda source, env: ConditionalPhaseOptions(),
        writeback=_get_writeback_items,
        summary_lines=_summary_lines,
    ),
)
