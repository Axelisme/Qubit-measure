"""Minimal adapter exercising controller Run and Analyze operation lifetimes."""

from dataclasses import dataclass
from typing import Annotated

from zcu_tools.cfg_model import ConfigBase
from zcu_tools.experiment import BaseResult, DataMeta, RunSpec
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    SessionEnv,
)
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.plotting.plots import Plots


@dataclass
class AnalyzeParams:
    threshold: float = 0.0


class RecordingCfg(ConfigBase):
    reps: int = 100


@dataclass
class RecordingResult(BaseResult):
    value: Annotated[float, DataMeta("value", dims=())] = 0.0


def RecordingAdapter_make_form(ctx: FormContext) -> Form[RecordingCfg]:
    del ctx
    return Form(RecordingCfg, {})


def RecordingAdapter_run(
    cfg: RecordingCfg, *, context: RunContext
) -> RunRecord[RecordingCfg, RecordingResult]:
    return RunRecord(cfg=cfg, result=RecordingResult())


def RecordingAdapter_get_analyze_params(
    result: RunRecord[RecordingCfg, RecordingResult], ctx: SessionEnv
) -> AnalyzeParams:
    return AnalyzeParams()


def RecordingAdapter_analyze(
    req: AnalyzeRequest[RunRecord[RecordingCfg, RecordingResult], AnalyzeParams],
    *,
    plots: Plots,
) -> None:
    return None


RecordingAdapter = Adapter(
    spec=RunSpec(
        result_type=RecordingResult,
        cfg_type=RecordingCfg,
        tag="test/RecordingAdapter",
    ),
    make_form=RecordingAdapter_make_form,
    run=RecordingAdapter_run,
    guide=None,
    analysis=Analysis(
        fn=RecordingAdapter_analyze,
        options=RecordingAdapter_get_analyze_params,
        writeback=None,
    ),
    post_analysis=None,
)
