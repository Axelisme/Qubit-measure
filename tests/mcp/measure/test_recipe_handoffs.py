"""Recipe handoff timing and first delivery of writeback evidence."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest
from PIL import Image
from zcu_tools.mcp.measure.recipe_api import RecipeSession, recipe
from zcu_tools.mcp.measure.recipe_host import (
    RecipeHost,
    RecipeHostFactory,
    create_recipe_host,
)
from zcu_tools.mcp.measure.tool_context import MeasureToolContext

from ._script_recipe_support import Fit, Inputs, Report, SyntheticGui
from ._support import make_client


def test_recipe_wait_budget_keeps_the_same_execution_across_answer(
    tmp_path: Path,
) -> None:
    start_release, answer_release = Event(), Event()
    gui = SyntheticGui()

    @recipe("synthetic", "Wait before and after a question")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        assert start_release.wait(10)
        tab = session.open_tab("synthetic")
        await tab.run()
        await tab.analyze("primary", result=Fit)
        answer = await tab.ask_writeback()
        assert answer is not None and answer.accepted
        assert answer_release.wait(10)
        return Report(count=inputs.count)

    client = make_client(tmp_path, gui.respond, recipes=(synthetic,))
    try:
        with pytest.raises(ValueError, match="timeout"):
            client.call("synthetic", {"count": 9, "timeout": True})
        assert not client.transport.sent

        initial = client.call("synthetic", {"count": 9, "timeout": 0}).data
        key = initial["execution"]
        assert initial == {"status": "running", "execution": key}
        start_release.set()
        question = client.call("wait", {"execution": key, "timeout": 10}).data
        assert question["status"] == "waiting"
        assert question["execution"] == key
        request = {
            "execution": key,
            "request_id": question["pending_question"]["request_id"],
            "answer": {"accepted": True, "selections": []},
        }
        with pytest.raises(ValueError, match="timeout"):
            client.call("answer_and_wait", {**request, "timeout": 301})
        execution = client.context.session.recipes.get(key)
        with pytest.raises(ValueError, match="timeout"):
            execution.answer_and_wait(
                {"request_id": request["request_id"], "answer": request["answer"]},
                timeout=-1,
            )
        assert client.call("status", {"execution": key})["status"] == "waiting"
        reply = client.call("answer_and_wait", {**request, "timeout": 0}).data
        assert reply == {"status": "running", "execution": key}
        duplicate = client.call("answer_and_wait", {**request, "timeout": 0}).data
        assert duplicate["accepted"] is False
        assert duplicate["pending_request_id"] is None

        answer_release.set()
        final = client.call("wait", {"execution": key, "timeout": 10}).data
        assert final["status"] == "completed"
        assert final["execution"] == key
        assert final["report"] == {"count": 9}
        assert gui.runs == 1
    finally:
        start_release.set()
        answer_release.set()
        client.context.session.close()


def test_zero_wait_returns_while_the_recipe_owner_is_busy(tmp_path: Path) -> None:
    entered, release = Event(), Event()

    @recipe("synthetic", "Publish current state during a synchronous recipe step")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        entered.set()
        assert release.wait(30), "The test releases this step after the zero wait"
        return Report(count=inputs.count)

    client = make_client(tmp_path, SyntheticGui().respond, recipes=(synthetic,))
    try:
        started = client.call("synthetic", {"count": 9, "timeout": 0}).data
        key = started["execution"]
        assert entered.wait(30), "The recipe enters its synchronous step on start"
        with ThreadPoolExecutor(max_workers=1) as callers:
            result = callers.submit(
                client.call, "wait", {"execution": key, "timeout": 0}
            )
            try:
                assert result.result(timeout=30).data == started
            finally:
                release.set()
        final = client.call("wait", {"execution": key, "timeout": 30}).data
        assert final["status"] == "completed"
        assert final["execution"] == key
    finally:
        release.set()
        client.context.session.close()


def question_notification(asked: Event) -> RecipeHostFactory:
    """Signal after the host publishes a question without consuming its reply."""

    def host_factory(
        tools: MeasureToolContext, changed: Callable[[], None], name: str
    ) -> RecipeHost:
        def publish() -> None:
            changed()
            if host.scheduler.pending_question is not None:
                asked.set()

        host = create_recipe_host(tools, publish, name)
        return host

    return host_factory


@pytest.mark.parametrize("handoff", ["start", "status", "failed"])
def test_writeback_handoff_delivers_saved_analysis_once(
    tmp_path: Path, handoff: str
) -> None:
    gui = SyntheticGui()
    path = tmp_path / "fit.png"
    Image.new("RGB", (2, 2), "white").save(path)
    summary = {"estimate": 3.5, "stderr": 0.1}
    presentation = {
        "run_id": "native-1",
        "stage": "primary",
        "figure_names": ["fit"],
        "figures_replaced": False,
        "summary_lines": ["Sampled delay: 0–140 µs"],
    }
    handles: dict[str, object] = {}
    asked = Event()
    save_status = "failed" if handoff == "failed" else "saved"

    def respond(method: str, params: dict[str, object]) -> dict[str, object]:
        if method == "tab.get_analyze_result":
            return {"summary": summary, "invalid": [], "presentation": presentation}
        if method != "tab.save_artifacts":
            reply = gui.respond(method, params)
            if method in ("tab.analyze", "tab.run_start"):
                handles[method] = reply["operation_id"]
            return reply
        assert params["artifacts"] == [{"section": "analysis", "name": "results"}]
        assert params["run_operation_id"] == handles["tab.run_start"]
        assert params["operation_id"] == handles["tab.analyze"]
        return {
            "run_id": "native-1",
            "artifacts": {
                "analysis": {
                    "results": {
                        "status": "Saved" if save_status == "saved" else "Not saved",
                        "members": {
                            "figure:fit": [
                                {
                                    "format": "png",
                                    "path": str(path),
                                    "status": save_status,
                                    "error": None
                                    if save_status == "saved"
                                    else "disk full",
                                }
                            ]
                        },
                    }
                }
            },
        }

    @recipe("synthetic", "Show source evidence")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        await tab.analyze("primary", result=Fit)
        await tab.ask_writeback()
        return Report(count=inputs.count)

    client = make_client(
        tmp_path,
        respond,
        recipes=(synthetic,),
        recipe_host_factory=question_notification(asked),
    )
    try:
        if handoff == "status":
            started = client.call("synthetic", {"count": 9, "timeout": 0}).data
            assert asked.wait(30), (
                "The recipe publishes a question after saving its figure"
            )
            reply = client.call("status", {"execution": started["execution"]})
        else:
            reply = client.call("synthetic", {"count": 9})
        if save_status == "failed":
            assert reply.data["status"] == "failed"
            assert reply.data["failure"] == {
                "phase": "image_save",
                "reason": "disk full",
            }
            assert not reply.images
            return
        assert reply.data["status"] == "waiting"
        source = reply.data["pending_question"]["question"]
        assert "images" not in source
        evidence = source["evidence"]
        assert evidence["run_id"] == "native-1"
        assert evidence["analyses"][0]["summary"] == summary
        assert evidence["analyses"][0]["presentation"] == presentation
        assert evidence["figures"] == [
            {"stage": "primary", "name": "fit", "path": str(path)}
        ]
        assert [image.data for image in reply.images] == [path.read_bytes()]
        followup = client.call(
            "wait", {"execution": reply.data["execution"], "timeout": 0}
        )
        assert followup.data["pending_question"] == reply.data["pending_question"]
        assert not followup.images
    finally:
        client.context.session.close()


def test_no_candidates_skip_question_and_evidence_save(tmp_path: Path) -> None:
    gui = SyntheticGui()

    def respond(method: str, params: dict[str, object]) -> dict[str, object]:
        reply = gui.respond(method, params)
        if method == "tab.writeback_preview":
            return {**reply, "has_draft": True, "items": []}
        if method == "tab.get_analyze_result":
            return {
                **reply,
                "presentation": {
                    "run_id": "native-1",
                    "stage": "primary",
                    "figure_names": ["fit"],
                    "figures_replaced": False,
                },
            }
        return reply

    @recipe("synthetic", "Continue when the analysis supplies no writeback candidates")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        await tab.analyze("primary", result=Fit)
        decision = await tab.ask_writeback()
        assert not decision.accepted and not decision.selections
        return Report(count=inputs.count)

    client = make_client(tmp_path, respond, recipes=(synthetic,))
    try:
        started = client.call("synthetic", {"count": 9, "timeout": 0}).data
        final = client.call(
            "wait", {"execution": started["execution"], "timeout": 30}
        ).data
        assert final["status"] == "completed"
        assert not any(
            method == "tab.save_artifacts" for method, _ in client.transport.sent
        )
    finally:
        client.context.session.close()
