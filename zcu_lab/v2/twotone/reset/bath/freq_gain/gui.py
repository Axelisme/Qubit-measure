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

from zcu_lab.v2.twotone.reset.bath.freq_gain.core import (
    FreqGainAnalysis,
    FreqGainAnalyzeOptions,
    FreqGainCfg,
    FreqGainExp,
    FreqGainResult,
)
from zcu_lab.v2.twotone.reset.bath.freq_gain.form import make_form

BathFreqGainRunResult: TypeAlias = RunRecord[FreqGainCfg, FreqGainResult]


@dataclass
class BathFreqGainAnalyzeParams:
    smooth_method: Annotated[
        Literal["wavelet", "gaussian"], FieldMeta(label="Peak selection filter")
    ] = "wavelet"
    smooth: Annotated[
        float,
        FieldMeta(
            label="Filter strength",
            unit="a.u. or steps",
            decimals=2,
            description="Wavelet: multiplies the noise threshold. Gaussian: width in sample steps.",
        ),
    ] = 1.0


def _BathFreqGain_analyze(
    req: AnalyzeRequest[BathFreqGainRunResult, BathFreqGainAnalyzeParams],
    *,
    plots: Plots,
) -> FreqGainAnalysis:
    params = req.analyze_params
    return FreqGainExp().analyze(
        req.run_result,
        FreqGainAnalyzeOptions(
            smooth=params.smooth, smooth_method=params.smooth_method
        ),
        plots=plots,
    )


def _BathFreqGain_get_writeback_items(
    req: WritebackRequest[BathFreqGainRunResult, FreqGainAnalysis],
) -> Sequence[WritebackItem]:
    """Propose this analysis's cavity gain then frequency to qubit ext."""
    result = req.analyze_result
    items: list[WritebackItem] = [
        ParameterWriteback(
            target_name="$qubit.ext.reset_bath_gain",
            description="Bath-reset cavity gain (a.u.)",
            proposed_value=result.gain,
        ),
        ParameterWriteback(
            target_name="$qubit.ext.reset_bath_freq",
            description="Bath-reset cavity frequency (MHz)",
            proposed_value=result.freq,
        ),
    ]
    return items


def _BathFreqGain_make_form(ctx: FormContext) -> Form[FreqGainCfg]:
    """Build this adapter's definition using captured Open/Reset sources."""
    return make_form(ctx)


def _run(
    cfg: FreqGainCfg, *, context: RunContext
) -> RunRecord[FreqGainCfg, FreqGainResult]:
    """Acquire a trace and retain the experiment configuration with its result."""
    return RunRecord(cfg=cfg, result=FreqGainExp().run(cfg, context=context))


def _summary_lines(source: RunRecord[FreqGainCfg, FreqGainResult]) -> tuple[str, ...]:
    """Report the saved configuration's requested repetitions and rounds."""
    if source.cfg is None:
        return ()
    return (f"Reps × Rounds: {source.cfg.reps} × {source.cfg.rounds}",)


DEFINITION = Adapter(
    spec=FreqGainExp.AXES_SPEC,
    make_form=_BathFreqGain_make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_BathFreqGain_analyze,
        options=lambda source, env: BathFreqGainAnalyzeParams(),
        writeback=_BathFreqGain_get_writeback_items,
        summary_lines=_summary_lines,
    ),
)
