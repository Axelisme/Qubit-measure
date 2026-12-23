"""Measure attachment for the mux one-tone flux map with shared DC source."""

from collections.abc import Sequence
from dataclasses import replace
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

from zcu_lab.v2.support.flux_alignment import MuxFluxLines, MuxFluxOptions
from zcu_lab.v2.support.measure.mux_flux_analysis import (
    ScannedTone,
    fill_mux_flux_guesses,
    mux_flux_options,
    mux_flux_writeback_items,
)
from zcu_lab.v2.support.measure.mux_save_names import mux_save_stem
from zcu_lab.v2.support.mux_flux import MuxFluxResult

from .core import OnetoneFluxGlobalCfg, OnetoneFluxGlobalExp
from .form import make_form

OnetoneFluxGlobalRun: TypeAlias = RunRecord[OnetoneFluxGlobalCfg, MuxFluxResult]


def _scanned_tones(cfg: OnetoneFluxGlobalCfg | None) -> list[ScannedTone] | None:
    """Pair every tone's qubit with the shared source; None without cfg."""
    if cfg is None:
        return None
    return [ScannedTone(tone.name, cfg.flux_dev) for tone in cfg.tones]


def _analyze(
    req: AnalyzeRequest[OnetoneFluxGlobalRun, MuxFluxOptions], *, plots: Plots
) -> MuxFluxLines:
    """Draw and align one tone; the current Form and library are ignored."""
    options = fill_mux_flux_guesses(req, _scanned_tones(req.run_result.cfg))
    return OnetoneFluxGlobalExp().analyze(req.run_result, options, plots=plots)


def _get_writeback_items(
    req: WritebackRequest[OnetoneFluxGlobalRun, MuxFluxLines],
) -> Sequence[WritebackItem]:
    """Propose the analyzed qubit's calibration if both lines are placed."""
    return mux_flux_writeback_items(req, _scanned_tones(req.run_result.cfg))


def run(cfg: OnetoneFluxGlobalCfg, *, context: RunContext) -> OnetoneFluxGlobalRun:
    """Run the experiment and retain its actual configuration."""
    return RunRecord(cfg=cfg, result=OnetoneFluxGlobalExp().run(cfg, context=context))


def _summary_lines(source: OnetoneFluxGlobalRun) -> tuple[str, ...]:
    """Display the retained cfg's shots per point."""
    cfg = source.cfg
    return () if cfg is None else (f"Reps×Rounds {cfg.reps}×{cfg.rounds}",)


DEFINITION = Adapter(
    spec=replace(OnetoneFluxGlobalExp.AXES_SPEC, save_stem=mux_save_stem),
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=mux_flux_options,
        writeback=_get_writeback_items,
        summary_lines=_summary_lines,
    ),
)
