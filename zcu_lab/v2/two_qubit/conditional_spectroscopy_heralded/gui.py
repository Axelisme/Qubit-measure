"""Measure attachment for heralded conditional spectroscopy; it proposes no writeback."""

from pathlib import Path
from typing import TypeAlias

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import Adapter, Analysis, AnalyzeRequest, Guide
from zcu_tools.plotting.plots import Plots

from .._conditional_spectra import SpectroscopyAnalysis
from .core import (
    HeraldedSpectroscopyCfg,
    HeraldedSpectroscopyExp,
    HeraldedSpectroscopyResult,
    SpectroscopyOptions,
)
from .form import HeraldedSpectroscopyInput, make_form

HeraldedSpectroscopyRun: TypeAlias = RunRecord[
    HeraldedSpectroscopyCfg, HeraldedSpectroscopyResult
]


def _analyze(
    req: AnalyzeRequest[HeraldedSpectroscopyRun, SpectroscopyOptions], *, plots: Plots
) -> SpectroscopyAnalysis:
    """Fit saved cfg and counts only; current aliases, Form and library are ignored."""
    return HeraldedSpectroscopyExp().analyze(
        req.run_result, req.analyze_params, plots=plots
    )


def run(
    inp: HeraldedSpectroscopyInput, *, context: RunContext
) -> HeraldedSpectroscopyRun:
    """Run the settings the Form built and retain them with the counts."""
    if inp.cfg is None:
        raise ValueError(
            "Heralded conditional spectroscopy input must come from its Form"
        )
    return RunRecord(
        cfg=inp.cfg, result=HeraldedSpectroscopyExp().run(inp.cfg, context=context)
    )


def _summary_lines(source: HeraldedSpectroscopyRun) -> tuple[str, ...]:
    """Display the retained cfg's shots per point."""
    cfg = source.cfg
    return () if cfg is None else (f"Reps×Rounds {cfg.reps}×{cfg.rounds}",)


DEFINITION = Adapter(
    spec=HeraldedSpectroscopyExp.AXES_SPEC,
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=lambda source, env: SpectroscopyOptions(),
        summary_lines=_summary_lines,
    ),
)
