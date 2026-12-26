"""Measure entry for the two-preparation readout weight preview."""

from pathlib import Path

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import Adapter, Analysis, AnalyzeRequest, Guide
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.twotone.ro_optimize.weights.core import (
    GELookbackAnalysis,
    GELookbackAnalyzeOptions,
    GELookbackCfg,
    GELookbackExp,
    GELookbackResult,
)
from zcu_lab.v2.twotone.ro_optimize.weights.form import make_form


def _run(
    cfg: GELookbackCfg, *, context: RunContext
) -> RunRecord[GELookbackCfg, GELookbackResult]:
    """Keep the two traces paired with the unweighted readout used to acquire them."""
    return RunRecord(cfg=cfg, result=GELookbackExp().run(cfg, context=context))


def _analyze(
    req: AnalyzeRequest[
        RunRecord[GELookbackCfg, GELookbackResult], GELookbackAnalyzeOptions
    ],
    *,
    plots: Plots,
) -> GELookbackAnalysis:
    """Preview a window and weights from the retained Run or Load, even without cfg."""
    return GELookbackExp().analyze(req.run_result, req.analyze_params, plots=plots)


def _summary_lines(
    source: RunRecord[GELookbackCfg, GELookbackResult],
) -> tuple[str, ...]:
    """Report configured averaging per preparation when the saved cfg is available."""
    if source.cfg is None:
        return ()
    return (f"Reps × Rounds per preparation: 1 × {source.cfg.rounds}",)


DEFINITION = Adapter(
    spec=GELookbackExp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=lambda source, env: GELookbackAnalyzeOptions(),
        summary_lines=_summary_lines,
    ),
)
