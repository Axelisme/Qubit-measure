"""Fixed-capture CZ amplitude calibration and gate writeback."""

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
from zcu_tools.gui.session.parameters import DocumentSetCapture
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.support.measure.cz_gate import cz_gate_writeback_items

from .core import (
    CZAmplitudeAnalysis,
    CZAmplitudeCfg,
    CZAmplitudeExp,
    CZAmplitudeResult,
    CZReturnSummary,
)
from .form import make_form

CZAmplitudeRun: TypeAlias = RunRecord[CZAmplitudeCfg, CZAmplitudeResult]


def _analyze(
    req: AnalyzeRequest[CZAmplitudeRun, None], *, plots: Plots
) -> CZAmplitudeAnalysis:
    """Use saved cfg/counts for joint return, fixed-phase fit and named plots."""
    return CZAmplitudeExp().analyze(req.run_result, None, plots=plots)


def _get_writeback_items(
    req: WritebackRequest[CZAmplitudeRun, CZAmplitudeAnalysis],
) -> Sequence[WritebackItem]:
    return amplitude_writeback(
        req.run_result.cfg, req.analyze_result.fit, req.ctx.parameters
    )


def amplitude_writeback(
    cfg: CZAmplitudeCfg | None,
    fit: CZReturnSummary,
    parameters: DocumentSetCapture | None,
) -> Sequence[WritebackItem]:
    """Propose the source CZ gate and its slot using the first fitted return.

    Multiply each Run pulse's signed gain by the same fitted scale. Keep the
    other gate fields, including local Z corrections. Missing Run/Load capture
    raises ValueError. Missing cfg or an unavailable fit returns no rows.
    The proposal leaves the source cfg and the library unchanged.
    """
    if parameters is None:
        raise ValueError("CZ amplitude writeback requires captured parameters")
    if cfg is None or fit.scale is None:
        return []
    gate = cfg.gate
    return cz_gate_writeback_items(
        gate,
        parameters,
        description="CZ gate with first-return signed gains",
        field_updates=(
            ("pulse_qubit1.gain", float(gate.pulse_qubit1.gain) * fit.scale),
            ("pulse_qubit2.gain", float(gate.pulse_qubit2.gain) * fit.scale),
        ),
    )


def run(
    cfg: CZAmplitudeCfg, *, context: RunContext
) -> RunRecord[CZAmplitudeCfg, CZAmplitudeResult]:
    """Run the experiment and retain its actual configuration."""
    return RunRecord(cfg=cfg, result=CZAmplitudeExp().run(cfg, context=context))


def _summary_lines(source: CZAmplitudeRun) -> tuple[str, ...]:
    cfg = source.cfg
    if cfg is None:
        return ()
    return (f"Reps×Rounds {cfg.reps}×{cfg.rounds}",)


DEFINITION = Adapter(
    spec=CZAmplitudeExp.AXES_SPEC,
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze, writeback=_get_writeback_items, summary_lines=_summary_lines
    ),
)
