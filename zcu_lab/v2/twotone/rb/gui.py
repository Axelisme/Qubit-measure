"""Measure GUI attachment for single-qubit Clifford randomized benchmarking."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TypeAlias

from zcu_tools.analysis.fitting import IRBAnalysis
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
from zcu_tools.gui.app.measure.writeback import calibrated_module_writeback
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.gui.session.context_types import ContextSourceUnavailableError
from zcu_tools.gui.session.parameters import ModuleSlotError
from zcu_tools.plotting.plots import Plots
from zcu_tools.resources.context.library import LibraryFormatError

from zcu_lab.v2.twotone.rb.core import RB_Exp, RB_Result, RBAnalysis, RBCfg

from .form import make_form

logger = logging.getLogger(__name__)

RBRunResult: TypeAlias = RunRecord[RBCfg, RB_Result]


def _RB_analyze(req: AnalyzeRequest[RBRunResult, None], *, plots: Plots) -> RBAnalysis:
    """Fit the saved reference or paired IQ and publish its fit figure."""
    return RB_Exp().analyze(req.run_result, None, plots=plots)


def _writeback(
    req: WritebackRequest[RBRunResult, RBAnalysis],
) -> Sequence[WritebackItem]:
    result = req.analyze_result
    if not isinstance(result, IRBAnalysis):
        logger.info("RB fidelity writeback skipped: no interleaved analysis")
        return []

    cfg = req.run_result.cfg
    if cfg is None:
        logger.info("RB fidelity writeback skipped: no saved run configuration")
        return []
    match cfg.target_gate:
        case "X180":
            slot, tested_pulse = "$qubit.module.x180", cfg.X180_pulse
        case "X90":
            slot, tested_pulse = "$qubit.module.x90", cfg.X90_pulse
        case _:
            logger.info(
                "RB fidelity writeback skipped: target %s is not X180 or X90",
                cfg.target_gate,
            )
            return []

    parameters = req.ctx.parameters
    if parameters is None:
        logger.info("RB fidelity writeback skipped: no run capture for %s", slot)
        return []

    try:
        proposal = calibrated_module_writeback(
            parameters,
            tested_pulse,
            target=slot,
            description=f"Interleaved RB {cfg.target_gate} fidelity",
            field_updates={
                "metadata.fidelity": result.gate_fidelity,
                "metadata.fidelity_ci95": [
                    result.fidelity_ci_low,
                    result.fidelity_ci_high,
                ],
            },
        )
    except LibraryFormatError:
        raise  # The GUI keeps the analysis and shows why writeback is unavailable.
    except (
        ModuleSlotError,
        ContextSourceUnavailableError,
        ValueError,
        KeyError,
        OSError,
    ) as exc:
        logger.info("RB fidelity writeback skipped for %s: %s", slot, exc)
        return []
    return [proposal]


def _RB_make_form(ctx: FormContext) -> Form[RBCfg]:
    """Build this adapter's definition using captured Open/Reset sources."""
    return make_form(ctx)


def _run(cfg: RBCfg, *, context: RunContext) -> RunRecord[RBCfg, RB_Result]:
    """Acquire each configured arm and retain the run's configuration."""
    return RunRecord(cfg=cfg, result=RB_Exp().run(cfg, context=context))


def _summary_lines(source: RBRunResult) -> tuple[str, ...]:
    cfg = source.cfg
    return () if cfg is None else (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


DEFINITION = Adapter(
    spec=RB_Exp.AXES_SPEC,
    make_form=_RB_make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_RB_analyze, writeback=_writeback, summary_lines=_summary_lines
    ),
)
