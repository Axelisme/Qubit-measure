"""Measure attachment for conditional spectroscopy; it proposes no writeback."""

from pathlib import Path
from typing import TypeAlias

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import Adapter, Analysis, AnalyzeRequest, Guide
from zcu_tools.plotting.plots import Plots

from .._conditional_spectra import SpectroscopyAnalysis
from .core import (
    SpectroscopyCfg,
    SpectroscopyExp,
    SpectroscopyOptions,
    SpectroscopyResult,
)
from .form import SpectroscopyInput, make_form

SpectroscopyRun: TypeAlias = RunRecord[SpectroscopyCfg, SpectroscopyResult]


def _analyze(
    req: AnalyzeRequest[SpectroscopyRun, SpectroscopyOptions], *, plots: Plots
) -> SpectroscopyAnalysis:
    """Fit the saved frequency axis and statistics without consulting the Form or library."""
    return SpectroscopyExp().analyze(req.run_result, req.analyze_params, plots=plots)


def run(inp: SpectroscopyInput, *, context: RunContext) -> SpectroscopyRun:
    """Run the settings the Form built and retain them with the counts."""
    if inp.cfg is None:
        raise ValueError("Conditional spectroscopy input must come from its Form")
    return RunRecord(
        cfg=inp.cfg, result=SpectroscopyExp().run(inp.cfg, context=context)
    )


def _summary_lines(source: SpectroscopyRun) -> tuple[str, ...]:
    """Display the retained cfg's shots per point."""
    cfg = source.cfg
    return () if cfg is None else (f"Reps×Rounds {cfg.reps}×{cfg.rounds}",)


DEFINITION = Adapter(
    spec=SpectroscopyExp.AXES_SPEC,
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=lambda source, env: SpectroscopyOptions(),
        summary_lines=_summary_lines,
    ),
)
