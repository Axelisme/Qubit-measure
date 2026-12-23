"""Measure attachment for conditional spectroscopy versus coupler bias."""

from collections.abc import Sequence
from pathlib import Path
from typing import TypeAlias

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.metadata import RunMetadataContent
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    Guide,
    SessionEnv,
    WritebackItem,
    WritebackRequest,
)
from zcu_tools.gui.app.measure.core import FluxPickResult
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.support.flux_alignment import FluxLines
from zcu_lab.v2.support.measure.ctx_helpers import flux_pick_initial_points
from zcu_lab.v2.support.measure.writeback_helpers import fluxdep_writeback_items

from .._coupler_alignment import SpectroscopyFluxDepOptions
from .core import (
    SpectroscopyFluxDepCfg,
    SpectroscopyFluxDepExp,
    SpectroscopyFluxDepResult,
)
from .form import SpectroscopyFluxDepInput, make_form

SpectroscopyFluxDepRun: TypeAlias = RunRecord[
    SpectroscopyFluxDepCfg, SpectroscopyFluxDepResult
]


def _options(
    source: SpectroscopyFluxDepRun, env: SessionEnv
) -> SpectroscopyFluxDepOptions:
    """Guess both biases from the coupler calibration and devices this Run captured."""
    cfg = source.cfg
    points = (
        None
        if cfg is None
        else flux_pick_initial_points(
            env.parameters,
            cfg.dc_device,
            RunMetadataContent(source.metadata).device_snapshot,
            component="$coupler",
        )
    )
    return SpectroscopyFluxDepOptions(
        integer_guess=None if points is None else points.integer,
        half_guess=None if points is None else points.half,
    )


def _analyze(
    req: AnalyzeRequest[SpectroscopyFluxDepRun, SpectroscopyFluxDepOptions],
    *,
    plots: Plots,
) -> FluxLines:
    """Draw and align the saved counts; the current Form and library are ignored."""
    return SpectroscopyFluxDepExp().analyze(
        req.run_result, req.analyze_params, plots=plots
    )


def _writeback(
    req: WritebackRequest[SpectroscopyFluxDepRun, FluxLines],
) -> Sequence[WritebackItem]:
    """Propose the coupler's flux offset and this source's period if aligned."""
    cfg, lines = req.run_result.cfg, req.analyze_result.lines
    if cfg is None or lines is None:
        return []
    return fluxdep_writeback_items(
        WritebackRequest(
            req.run_result,
            FluxPickResult(lines.flux_half, lines.flux_int, lines.flux_period),
            req.ctx,
        ),
        device_name=cfg.dc_device,
        qubit="$coupler",
        with_record=False,
    )


def run(
    inp: SpectroscopyFluxDepInput, *, context: RunContext
) -> SpectroscopyFluxDepRun:
    """Run the settings the Form built and retain them with the counts."""
    if inp.cfg is None:
        raise ValueError("Conditional spectroscopy input must come from its Form")
    return RunRecord(
        cfg=inp.cfg, result=SpectroscopyFluxDepExp().run(inp.cfg, context=context)
    )


def _summary_lines(source: SpectroscopyFluxDepRun) -> tuple[str, ...]:
    """Display the retained cfg's shots per point."""
    cfg = source.cfg
    return () if cfg is None else (f"Reps×Rounds {cfg.reps}×{cfg.rounds}",)


DEFINITION = Adapter(
    spec=SpectroscopyFluxDepExp.AXES_SPEC,
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=_options,
        writeback=_writeback,
        summary_lines=_summary_lines,
    ),
)
