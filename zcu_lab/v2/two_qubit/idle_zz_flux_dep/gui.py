"""Measure attachment for idle ZZ versus coupler bias; acquisition never writes calibration."""

from pathlib import Path
from typing import TypeAlias

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import Adapter, Analysis, AnalyzeRequest, Guide
from zcu_tools.plotting.plots import Plots

from .core import (
    IdleZZFluxDepCfg,
    IdleZZFluxDepExp,
    IdleZZFluxDepOptions,
    IdleZZFluxDepResult,
)
from .form import IdleZZFluxDepInput, make_form

IdleZZFluxDepRun: TypeAlias = RunRecord[IdleZZFluxDepCfg, IdleZZFluxDepResult]


def _analyze(
    req: AnalyzeRequest[IdleZZFluxDepRun, IdleZZFluxDepOptions], *, plots: Plots
) -> None:
    """Fit saved cfg/raw only; current aliases, Form and library are ignored."""
    return IdleZZFluxDepExp().analyze(req.run_result, req.analyze_params, plots=plots)


def run(inp: IdleZZFluxDepInput, *, context: RunContext) -> IdleZZFluxDepRun:
    """Run the settings the Form built and retain them with the counts."""
    if inp.cfg is None:
        raise ValueError("Idle ZZ input must come from its Form")
    return RunRecord(
        cfg=inp.cfg, result=IdleZZFluxDepExp().run(inp.cfg, context=context)
    )


def _summary_lines(source: IdleZZFluxDepRun) -> tuple[str, ...]:
    """Display the retained cfg's shots per point and its detuning."""
    cfg = source.cfg
    if cfg is None:
        return ()
    return (
        f"Reps×Rounds {cfg.reps}×{cfg.rounds}",
        f"Ramsey detuning {cfg.detune:.4g} MHz",
    )


DEFINITION = Adapter(
    spec=IdleZZFluxDepExp.AXES_SPEC,
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=lambda source, env: IdleZZFluxDepOptions(),
        summary_lines=_summary_lines,
    ),
)
