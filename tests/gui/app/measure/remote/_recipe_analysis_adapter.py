"""Synthetic parameterized analysis for the recipe-to-owner contract."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated

from zcu_tools.cfg_model import ConfigBase
from zcu_tools.experiment import BaseResult, DataMeta, RunRecord, RunSpec
from zcu_tools.experiment.context import RunContext
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    ParameterWriteback,
    WritebackRequest,
)
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.plotting.plots import Plots


@dataclass
class LineParams:
    tone: int = 0
    half: float = 0.5
    integer: float = -0.5


@dataclass
class Lines:
    half: float
    integer: float


class LineCfg(ConfigBase):
    pass


@dataclass
class LineResult(BaseResult):
    value: Annotated[float, DataMeta("value", dims=())] = 1.0


def RecipeLines_make_form(ctx: FormContext) -> Form[LineCfg]:
    del ctx
    return Form(LineCfg, {})


def RecipeLines_run(
    cfg: LineCfg, *, context: RunContext
) -> RunRecord[LineCfg, LineResult]:
    return RunRecord(cfg=cfg, result=LineResult())


def RecipeLines_analyze(
    req: AnalyzeRequest[RunRecord[LineCfg, LineResult], LineParams], *, plots: Plots
) -> Lines:
    params = req.analyze_params
    if params.tone != 4:
        raise ValueError("Synthetic acquisition contains original tone 4 only")
    return Lines(params.half, params.integer)


def RecipeLines_get_writeback_items(
    req: WritebackRequest[RunRecord[LineCfg, LineResult], Lines],
) -> Sequence[ParameterWriteback]:
    return [
        ParameterWriteback(
            "general.ext.recipe_half", "Accepted half line", req.analyze_result.half
        )
    ]


RecipeLines = Adapter(
    spec=RunSpec(
        result_type=LineResult,
        cfg_type=LineCfg,
        tag="test/RecipeLines",
    ),
    make_form=RecipeLines_make_form,
    run=RecipeLines_run,
    guide=None,
    analysis=Analysis(
        fn=RecipeLines_analyze,
        options=lambda source, env: LineParams(),
        writeback=RecipeLines_get_writeback_items,
    ),
    post_analysis=None,
)
