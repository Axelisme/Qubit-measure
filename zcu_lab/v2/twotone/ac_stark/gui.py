"""Measure GUI adapter for AC Stark spectroscopy."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, TypeAlias

from zcu_tools.cfg_model import FieldMeta
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    Guide,
    ParameterWriteback,
    WritebackItem,
    WritebackRequest,
)
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.support.measure.singleshot_shared import read_chi_kappa

from .core import (
    AcStarkAnalysis,
    AcStarkAnalyzeOptions,
    AcStarkCfg,
    AcStarkExp,
    AcStarkResult,
)
from .form import make_form

AcStarkRunResult: TypeAlias = RunRecord[AcStarkCfg, AcStarkResult]


@dataclass
class AcStarkAnalyzeParams:
    """Polynomial degree in gain squared and optional exclusive gain cutoff."""

    deg: Annotated[
        Literal[1, 2],
        FieldMeta(
            label="Polynomial degree",
            description="Degree of the fitted frequency shift in squared gain.",
        ),
    ] = 1
    cutoff: Annotated[
        float | None,
        FieldMeta(
            label="Gain cutoff",
            unit="a.u.",
            description="Exclude gains at or above this value; blank keeps every row.",
        ),
    ] = None


def _AcStark_analyze(
    req: AnalyzeRequest[AcStarkRunResult, AcStarkAnalyzeParams], *, plots: Plots
) -> AcStarkAnalysis:
    """Fit the Stark slope with chi/kappa from this Run/Load capture in MHz.

    Missing calibration fails explicitly. The core publishes the fit figure.
    """
    chi, kappa = read_chi_kappa(req.parameters)
    params = req.analyze_params
    return AcStarkExp().analyze(
        req.run_result,
        AcStarkAnalyzeOptions(
            chi=chi, kappa=kappa, deg=params.deg, cutoff=params.cutoff
        ),
        plots=plots,
    )


def _AcStark_get_writeback_items(
    req: WritebackRequest[AcStarkRunResult, AcStarkAnalysis],
) -> Sequence[WritebackItem]:
    """Propose the photon calibration; Apply remains an explicit user action."""
    return [
        ParameterWriteback(
            target_name="$qubit.ext.ac_stark_coeff",
            description="AC-Stark coefficient (photon number per gain²)",
            proposed_value=req.analyze_result.ac_coeff,
        )
    ]


def _AcStark_make_form(ctx: FormContext) -> Form[AcStarkCfg]:
    """Build the spectroscopy form from captured Open/Reset sources."""
    return make_form(ctx)


def _run_acstark(
    cfg: AcStarkCfg, *, context: RunContext
) -> RunRecord[AcStarkCfg, AcStarkResult]:
    """Acquire a trace and retain the experiment configuration with its result."""
    return RunRecord(cfg=cfg, result=AcStarkExp().run(cfg, context=context))


def _stark_summary_lines(source: AcStarkRunResult) -> tuple[str, ...]:
    cfg = source.cfg
    return () if cfg is None else (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


DEFINITION = Adapter(
    spec=AcStarkExp.AXES_SPEC,
    make_form=_AcStark_make_form,
    run=_run_acstark,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_AcStark_analyze,
        options=lambda source, env: AcStarkAnalyzeParams(),
        writeback=_AcStark_get_writeback_items,
        summary_lines=_stark_summary_lines,
    ),
)
