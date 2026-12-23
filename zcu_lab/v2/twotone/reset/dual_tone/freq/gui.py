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

from zcu_lab.v2.twotone.reset.dual_tone.freq.core import (
    FreqAnalysis,
    FreqAnalyzeOptions,
    FreqCfg,
    FreqExp,
    FreqResult,
)
from zcu_lab.v2.twotone.reset.dual_tone.freq.form import make_form

DualToneFreqRunResult: TypeAlias = RunRecord[FreqCfg, FreqResult]


@dataclass
class DualToneFreqAnalyzeParams:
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


def _DualToneFreq_analyze(
    req: AnalyzeRequest[DualToneFreqRunResult, DualToneFreqAnalyzeParams],
    *,
    plots: Plots,
) -> FreqAnalysis:
    params = req.analyze_params
    return FreqExp().analyze(
        req.run_result,
        FreqAnalyzeOptions(smooth=params.smooth, smooth_method=params.smooth_method),
        plots=plots,
    )


def _DualToneFreq_get_writeback_items(
    req: WritebackRequest[DualToneFreqRunResult, FreqAnalysis],
) -> Sequence[WritebackItem]:
    """Propose this analysis's two frequencies to captured qubit ext."""
    result = req.analyze_result
    items: list[WritebackItem] = [
        ParameterWriteback(
            target_name="$qubit.ext.reset_f1",
            description="Dual-tone reset frequency 1 (MHz)",
            proposed_value=result.freq1,
        ),
        ParameterWriteback(
            target_name="$qubit.ext.reset_f2",
            description="Dual-tone reset frequency 2 (MHz)",
            proposed_value=result.freq2,
        ),
    ]
    return items


def _DualToneFreq_make_form(ctx: FormContext) -> Form[FreqCfg]:
    """Build this adapter's definition using captured Open/Reset sources."""
    return make_form(ctx)


def _run(cfg: FreqCfg, *, context: RunContext) -> RunRecord[FreqCfg, FreqResult]:
    """Use a hard sweep and record that actual mode with the measured trace."""
    cfg = cfg.model_copy(update={"method": "hard"})
    return RunRecord(cfg=cfg, result=FreqExp().run(cfg, context=context))


def _summary_lines(source: RunRecord[FreqCfg, FreqResult]) -> tuple[str, ...]:
    """Report the saved configuration's requested repetitions and rounds."""
    if source.cfg is None:
        return ()
    return (f"Reps × Rounds: {source.cfg.reps} × {source.cfg.rounds}",)


DEFINITION = Adapter(
    spec=FreqExp.AXES_SPEC,
    make_form=_DualToneFreq_make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_DualToneFreq_analyze,
        options=lambda source, env: DualToneFreqAnalyzeParams(),
        writeback=_DualToneFreq_get_writeback_items,
        summary_lines=_summary_lines,
    ),
)
