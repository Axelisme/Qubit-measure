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
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2.modules import ModuleCfgFactory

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
    if parameters is None or not parameters.has_library_key(slot):
        logger.info(
            "RB fidelity writeback skipped: %s did not resolve in the run capture", slot
        )
        return []

    key = parameters.library_key(slot)
    library = parameters.library
    captured_pulse = ModuleCfgFactory.from_core(
        library.get_module(key), context=library.validation_context()
    )
    if tested_pulse.model_dump(
        exclude={"metadata"}, exclude_none=True
    ) != captured_pulse.model_dump(exclude={"metadata"}, exclude_none=True):
        logger.info(
            "RB fidelity writeback skipped: tested pulse differs from %s in the run capture",
            key,
        )
        return []

    return [
        calibrated_module_writeback(
            parameters,
            tested_pulse,
            target=key,
            description=f"Interleaved RB {cfg.target_gate} fidelity",
            field_updates={
                "metadata.fidelity": result.gate_fidelity,
                "metadata.fidelity_ci95": [
                    result.fidelity_ci_low,
                    result.fidelity_ci_high,
                ],
            },
        )
    ]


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
