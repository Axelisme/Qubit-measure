"""Measure adapter for constructive phase."""

from collections.abc import Sequence
from pathlib import Path
from typing import TypeAlias

import numpy as np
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
    ConstructivePhaseAnalysis,
    ConstructivePhaseCfg,
    ConstructivePhaseExp,
    ConstructivePhaseOptions,
    ConstructivePhaseResult,
)
from .form import ConstructivePhaseInput, make_form

ConstructivePhaseRun: TypeAlias = RunRecord[
    ConstructivePhaseCfg, ConstructivePhaseResult
]


def _analyze(
    req: AnalyzeRequest[ConstructivePhaseRun, ConstructivePhaseOptions],
    *,
    plots: Plots,
) -> ConstructivePhaseAnalysis:
    """Analyze saved source cfg/counts, never the current Form or library."""
    return ConstructivePhaseExp().analyze(
        req.run_result, req.analyze_params, plots=plots
    )


def _get_writeback_items(
    req: WritebackRequest[ConstructivePhaseRun, ConstructivePhaseAnalysis],
) -> Sequence[WritebackItem]:
    """Propose the source gate and slot with only the Qubit2 phase updated.

    Set it to the Run's Qubit1 phase plus the fitted maximum-rate relative
    phase in degrees. Keep both local Z corrections. Missing Run/Load capture
    raises ValueError; missing cfg or unresolved phase returns no rows.
    """
    parameters = req.ctx.parameters
    if parameters is None:
        raise ValueError("Constructive phase writeback requires captured parameters")
    cfg = req.run_result.cfg
    phase = req.analyze_result.relative_phase_deg
    if cfg is None or phase is None or not np.isfinite(phase):
        return []
    return cz_gate_writeback_items(
        cfg.gate,
        parameters,
        description="CZ gate with constructive Qubit2 phase",
        field_updates=(
            ("pulse_qubit2.phase", float(cfg.gate.pulse_qubit1.phase) + phase),
        ),
    )


def run(inp: ConstructivePhaseInput, *, context: RunContext) -> ConstructivePhaseRun:
    """Run the settings the Form built and retain them with the counts."""
    if inp.cfg is None:
        raise ValueError("Constructive phase input must come from its Form")
    return RunRecord(
        cfg=inp.cfg, result=ConstructivePhaseExp().run(inp.cfg, context=context)
    )


def _summary_lines(source: ConstructivePhaseRun) -> tuple[str, ...]:
    """Display the retained cfg's target state and shots per point."""
    cfg = source.cfg
    if cfg is None:
        return ()
    return (f"Target {cfg.target_state}", f"Reps×Rounds {cfg.reps}×{cfg.rounds}")


DEFINITION = Adapter(
    spec=ConstructivePhaseExp.AXES_SPEC,
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=lambda source, env: ConstructivePhaseOptions(),
        writeback=_get_writeback_items,
        summary_lines=_summary_lines,
    ),
)
