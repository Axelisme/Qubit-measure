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

from zcu_lab.v2.support.measure.writeback_helpers import readout_dpm_writeback_items
from zcu_lab.v2.support.readout_tuning import sweep_bound_note
from zcu_lab.v2.twotone.ro_optimize.length.core import (
    LengthAnalysis,
    LengthAnalyzeOptions,
    LengthCfg,
    LengthExp,
    LengthResult,
)
from zcu_lab.v2.twotone.ro_optimize.length.form import make_form

RoOptLengthRunResult: TypeAlias = RunRecord[LengthCfg, LengthResult]


@dataclass
class RoOptLengthAnalyzeParams:
    smooth_method: Annotated[
        Literal["wavelet", "gaussian"], FieldMeta(label="Smooth method")
    ] = "wavelet"
    smooth: Annotated[
        float,
        FieldMeta(
            label="Smooth strength",
            unit="a.u. or steps",
            decimals=2,
            description="Wavelet: multiplies the noise threshold. Gaussian: σ in sample steps.",
        ),
    ] = 1.0
    # GUI-facing name for LengthAnalyzeOptions.t0: this is a duration
    # normalization overhead, not a penalty strength. Small positive values
    # produce stronger short-readout bias than large positive values.
    duration_t0: Annotated[
        float | None,
        FieldMeta(
            label="Duration t0",
            unit="µs",
            description="Enter a fixed time overhead to rank SNR / √(ADC window + t0), or leave blank or 0 to rank SNR alone.",
        ),
    ] = None


def _RoOptLength_analyze(
    req: AnalyzeRequest[RoOptLengthRunResult, RoOptLengthAnalyzeParams], *, plots: Plots
) -> LengthAnalysis:
    params = req.analyze_params
    options = LengthAnalyzeOptions(
        t0=params.duration_t0,
        smooth=params.smooth,
        smooth_method=params.smooth_method,
    )
    return LengthExp().analyze(req.run_result, options, plots=plots)


def _RoOptLength_get_writeback_items(
    req: WritebackRequest[RoOptLengthRunResult, LengthAnalysis],
) -> Sequence[WritebackItem]:
    result = req.analyze_result
    items: list[WritebackItem] = [
        ParameterWriteback(
            target_name="$qubit.ext.best_ro_length",
            description="Optimal readout length (µs)",
            proposed_value=result.best_length,
        ),
    ]
    items.extend(
        readout_dpm_writeback_items(
            req.ctx,
            req.run_result.cfg,
            proposed={"best_ro_length": result.best_length},
        )
    )
    note = sweep_bound_note("Length", result.best_length, req.run_result.result.lengths)
    for item in items:
        item.note = note
    return items


def _RoOptLength_make_form(ctx: FormContext) -> Form[LengthCfg]:
    """Build this adapter's definition using captured Open/Reset sources."""
    return make_form(ctx)


def _summary_lines(source: RoOptLengthRunResult) -> tuple[str, ...]:
    cfg = source.cfg
    if cfg is None:
        return ()
    return (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


def _run(cfg: LengthCfg, *, context: RunContext) -> RunRecord[LengthCfg, LengthResult]:
    """Acquire a trace and retain the experiment configuration with its result."""
    return RunRecord(cfg=cfg, result=LengthExp().run(cfg, context=context))


DEFINITION = Adapter(
    spec=LengthExp.AXES_SPEC,
    make_form=_RoOptLength_make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_RoOptLength_analyze,
        summary_lines=_summary_lines,
        options=lambda source, env: RoOptLengthAnalyzeParams(),
        writeback=_RoOptLength_get_writeback_items,
    ),
)
