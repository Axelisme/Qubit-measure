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
from zcu_lab.v2.twotone.ro_optimize.freq_gain.core import (
    FreqGainAnalysis,
    FreqGainAnalyzeOptions,
    FreqGainCfg,
    FreqGainExp,
    FreqGainResult,
)
from zcu_lab.v2.twotone.ro_optimize.freq_gain.form import make_form

RoOptFreqGainRunResult: TypeAlias = RunRecord[FreqGainCfg, FreqGainResult]


@dataclass
class RoOptFreqGainAnalyzeParams:
    smooth_method: Annotated[
        Literal["wavelet", "gaussian"], FieldMeta(label="Smooth method")
    ] = "wavelet"
    smooth: Annotated[
        float,
        FieldMeta(
            label="Smooth strength",
            unit="a.u. or steps",
            decimals=2,
            description="Wavelet: multiplies the noise threshold. Gaussian: width in sample steps.",
        ),
    ] = 1.0


def _RoOptFreqGain_analyze(
    req: AnalyzeRequest[RoOptFreqGainRunResult, RoOptFreqGainAnalyzeParams],
    *,
    plots: Plots,
) -> FreqGainAnalysis:
    params = req.analyze_params
    options = FreqGainAnalyzeOptions(
        smooth=params.smooth,
        smooth_method=params.smooth_method,
    )
    return FreqGainExp().analyze(req.run_result, options, plots=plots)


def _RoOptFreqGain_get_writeback_items(
    req: WritebackRequest[RoOptFreqGainRunResult, FreqGainAnalysis],
) -> Sequence[WritebackItem]:
    result = req.analyze_result
    items: list[WritebackItem] = [
        ParameterWriteback(
            target_name="$qubit.ext.best_ro_freq",
            description="Optimal readout frequency (MHz)",
            proposed_value=result.best_freq,
        ),
        ParameterWriteback(
            target_name="$qubit.ext.best_ro_gain",
            description="Optimal readout gain (a.u.)",
            proposed_value=result.best_gain,
        ),
    ]
    items.extend(
        readout_dpm_writeback_items(
            req.ctx,
            req.run_result.cfg,
            proposed={
                "best_ro_freq": result.best_freq,
                "best_ro_gain": result.best_gain,
            },
        )
    )
    sweep = req.run_result.result
    notes = (
        sweep_bound_note("Frequency", result.best_freq, sweep.freqs),
        sweep_bound_note("Gain", result.best_gain, sweep.gains),
    )
    note = " · ".join(part for part in notes if part is not None) or None
    for item in items:
        item.note = note
    return items


def _RoOptFreqGain_make_form(ctx: FormContext) -> Form[FreqGainCfg]:
    """Build this adapter's definition using captured Open/Reset sources."""
    return make_form(ctx)


def _summary_lines(source: RoOptFreqGainRunResult) -> tuple[str, ...]:
    cfg = source.cfg
    if cfg is None:
        return ()
    return (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


def _run(
    cfg: FreqGainCfg, *, context: RunContext
) -> RunRecord[FreqGainCfg, FreqGainResult]:
    """Acquire a trace and retain the experiment configuration with its result."""
    return RunRecord(cfg=cfg, result=FreqGainExp().run(cfg, context=context))


DEFINITION = Adapter(
    spec=FreqGainExp.AXES_SPEC,
    make_form=_RoOptFreqGain_make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_RoOptFreqGain_analyze,
        summary_lines=_summary_lines,
        options=lambda source, env: RoOptFreqGainAnalyzeParams(),
        writeback=_RoOptFreqGain_get_writeback_items,
    ),
)
