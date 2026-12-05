"""Measure adapter for conditional phase and common CZ frequency."""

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

from ...support.measure.cz_gate import cz_gate_writeback_items
from .config import ConditionalPhaseHeraldedCfg
from .core import (
    ConditionalPhaseHeraldedAnalysis,
    ConditionalPhaseHeraldedExp,
    ConditionalPhaseHeraldedResult,
)
from .form import make_form

ConditionalPhaseHeraldedRun: TypeAlias = RunRecord[
    ConditionalPhaseHeraldedCfg, ConditionalPhaseHeraldedResult
]


def _analyze(
    req: AnalyzeRequest[ConditionalPhaseHeraldedRun, None], *, plots: Plots
) -> ConditionalPhaseHeraldedAnalysis:
    """Use only source cfg/counts; never fill missing quadratures from current inputs."""
    return ConditionalPhaseHeraldedExp().analyze(req.run_result, None, plots=plots)


def _get_writeback_items(
    req: WritebackRequest[
        ConditionalPhaseHeraldedRun, ConditionalPhaseHeraldedAnalysis
    ],
) -> Sequence[WritebackItem]:
    """Propose the source gate and slot with both carriers set to the fitted root.

    The joint per-gate crossing is in MHz. Keep the other gate fields,
    including local Z corrections. Missing Run/Load capture raises ValueError;
    missing cfg or an unavailable crossing returns no rows.
    """
    cfg, parameters = req.run_result.cfg, req.ctx.parameters
    frequency = req.analyze_result.frequency_mhz
    if parameters is None:
        raise ValueError("Conditional phase writeback requires captured parameters")
    if cfg is None or frequency is None:
        return []
    return cz_gate_writeback_items(
        cfg.gate,
        parameters,
        description="CZ gate with joint fitted common carrier",
        field_updates=(
            ("pulse_qubit1.freq", frequency),
            ("pulse_qubit2.freq", frequency),
        ),
    )


def run(
    cfg: ConditionalPhaseHeraldedCfg, *, context: RunContext
) -> RunRecord[ConditionalPhaseHeraldedCfg, ConditionalPhaseHeraldedResult]:
    """Run the experiment and retain its actual configuration."""
    return RunRecord(
        cfg=cfg, result=ConditionalPhaseHeraldedExp().run(cfg, context=context)
    )


def _summary_lines(source: ConditionalPhaseHeraldedRun) -> tuple[str, ...]:
    cfg = source.cfg
    if cfg is None:
        return ()
    return (f"Reps×Rounds {cfg.reps}×{cfg.rounds}",)


DEFINITION = Adapter(
    spec=ConditionalPhaseHeraldedExp.AXES_SPEC,
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze, writeback=_get_writeback_items, summary_lines=_summary_lines
    ),
)
