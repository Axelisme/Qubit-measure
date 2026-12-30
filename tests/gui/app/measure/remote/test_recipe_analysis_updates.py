"""Recipe analysis parameters cross the native tracked owner boundary."""

from pathlib import Path

import pytest
from pydantic import BaseModel
from zcu_tools.analysis.failure import AnalysisFailed
from zcu_tools.gui.app.measure.adapter import Adapter, Analysis
from zcu_tools.gui.form import FormModel
from zcu_tools.mcp.measure.recipe_api import RecipeSession, recipe
from zcu_tools.mcp.measure.session import GuiRpcError
from zcu_tools.plotting.plots import Plots

from tests._recipe_files import write_recipe
from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._synthetic import (
    SampleAdapter,
    SampleAnalysis,
    SampleParams,
)

from ._helpers import mcp_client
from ._recipe_analysis_adapter import RecipeLines


class Inputs(FormModel):
    pass


class Lines(BaseModel):
    half: float
    integer: float


class Report(BaseModel):
    half: float
    written: int


def test_a_failed_analysis_reaches_the_author_with_its_own_error(
    fx, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    def analyze(req: object, *, plots: Plots) -> SampleAnalysis:
        raise AnalysisFailed("no result")

    fx.registry.register(
        "synthetic/failing-analysis",
        Adapter(
            spec=SampleAdapter.spec,
            make_form=SampleAdapter.make_form,
            run=SampleAdapter.run,
            guide=None,
            analysis=Analysis(fn=analyze, options=lambda source, env: SampleParams()),
        ),
    )
    observed: list[str] = []

    @recipe("analyze-error", "Let the author handle a failed analysis")
    async def analyze_error(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic/failing-analysis")
        await tab.run()
        with pytest.raises(GuiRpcError) as failed:
            await tab.analyze("primary", result=Lines)
        observed.append(str(failed.value))
        return Report(half=0.0, written=0)

    _, call = mcp_client(fx.service.port, tmp_path, request=request)
    call("connect", {"port": fx.service.port})
    result = call("recipe_run", {"path": str(write_recipe(tmp_path, analyze_error))})
    assert result["status"] == "completed", result
    assert observed == ["AnalysisFailed('no result')"]


def test_updates_reach_owner_and_writeback_waits_for_the_answer(
    fx, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    fx.registry.register("synthetic/recipe-lines", RecipeLines)
    context = fx.ctrl.context_control
    captured = capture_focus(context)
    assert captured is not None
    context.set_parameter(captured.target, "general.ext.recipe_half", 0.0)

    @recipe("lines", "Analyze with named native updates, then ask about writeback")
    async def lines(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic/recipe-lines")
        await tab.run()
        fit = await tab.analyze(
            "primary",
            result=Lines,
            updates={"tone": 4, "half": 1.25, "integer": -0.75},
        )
        assert fit.result is not None
        assert fit.result == Lines(half=1.25, integer=-0.75)
        answer = await tab.ask_writeback()
        receipt = tab.accept_writeback(answer.selections if answer.accepted else ())
        receipt.raise_for_error()
        return Report(half=fit.result.half, written=len(receipt.items))

    _, call = mcp_client(fx.service.port, tmp_path, request=request)
    call("connect", {"port": fx.service.port})
    waiting = call("recipe_run", {"path": str(write_recipe(tmp_path, lines))})
    assert waiting["status"] == "waiting", waiting
    question = waiting["pending_question"]
    items = question["question"]["proposal"]["items"]
    assert items[0]["value"] == 1.25
    before_answer = capture_focus(context)
    assert before_answer is not None
    assert before_answer.lookup("general.ext.recipe_half").value == 0.0
    completed = call(
        "answer_and_wait",
        {
            "execution": waiting["execution"],
            "request_id": question["request_id"],
            "answer": {
                "accepted": True,
                "selections": [{"id": item["id"]} for item in items],
            },
        },
    )
    assert completed["status"] == "completed"
    assert completed["report"] == {"half": 1.25, "written": 1}
    after_answer = capture_focus(context)
    assert after_answer is not None
    assert after_answer.lookup("general.ext.recipe_half").value == 1.25
