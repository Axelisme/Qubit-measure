"""Recipe handoff timing and first delivery of writeback evidence."""

import base64
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from io import BytesIO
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
from zcu_tools.mcp.measure.session import GuiRpcError
from zcu_tools.mcp.measure.tool_context import MeasureToolContext

from ._script_recipe_support import Fit, Inputs, Report, SyntheticGui
from ._support import MeasureClient, make_client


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
            client.run_recipe("synthetic", {"count": 9}, timeout=True)
        assert not client.transport.sent

        initial = client.run_recipe("synthetic", {"count": 9}, timeout=0).data
        key = initial["execution"]
        running = {"status": "running", "execution": key}
        running |= client.recipe_source("synthetic")
        assert initial == running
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
        assert reply == running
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
        started = client.run_recipe("synthetic", {"count": 9}, timeout=0).data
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


def _png(color: str) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (2, 2), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _review_client(
    tmp_path: Path, asked: Event, images: dict[str, bytes]
) -> MeasureClient:
    gui = SyntheticGui()
    summary = {"estimate": 3.5, "stderr": 0.1}
    presentation = {
        "run_id": "native-1",
        "stage": "primary",
        "figure_names": list(images),
        "figures_replaced": False,
        "summary_lines": ["Sampled delay: 0–140 µs"],
    }

    def respond(method: str, params: dict[str, object]) -> dict[str, object]:
        if method == "tab.get_analyze_result":
            return {"summary": summary, "invalid": [], "presentation": presentation}
        if method == "tab.get_figure":
            assert params["tab_id"] == "tab-1"
            assert params["subtab_id"] == "analysis"
            assert params["operation_id"] == 100
            return {"png_b64": base64.b64encode(images[str(params["name"])]).decode()}
        if method == "tab.save_artifacts":
            assert params["artifacts"] == "all"
            assert params["run_operation_id"] == 1
        return gui.respond(method, params)

    @recipe("synthetic", "Show source evidence")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        with tab.save_on_exit():
            await tab.analyze("primary", result=Fit)
            await tab.ask_writeback()
        return Report(count=inputs.count)

    return make_client(
        tmp_path,
        respond,
        recipes=(synthetic,),
        recipe_host_factory=question_notification(asked),
    )


@pytest.mark.parametrize("handoff", ["start", "status"])
def test_writeback_handoff_delivers_review_images_before_formal_save(
    tmp_path: Path, handoff: str
) -> None:
    images = {"fit": _png("white"), "residual": _png("black")}
    captured_paths: list[Path] = []
    asked = Event()
    client = _review_client(tmp_path, asked, images)
    try:
        if handoff == "status":
            started = client.run_recipe("synthetic", {"count": 9}, timeout=0).data
            assert asked.wait(30), (
                "The recipe publishes a question after saving its figure"
            )
            reply = client.call("status", {"execution": started["execution"]})
        else:
            reply = client.run_recipe("synthetic", {"count": 9})
        assert reply.data["status"] == "waiting"
        assert not any(
            method == "tab.save_artifacts" for method, _ in client.transport.sent
        )
        source = reply.data["pending_question"]["question"]
        assert "images" not in source
        evidence = source["evidence"]
        assert evidence["run_id"] == "native-1"
        assert evidence["analyses"][0]["summary"] == {"estimate": 3.5, "stderr": 0.1}
        assert evidence["analyses"][0]["presentation"]["summary_lines"] == [
            "Sampled delay: 0–140 µs"
        ]
        figures = evidence["figures"]
        assert [figure["stage"] for figure in figures] == ["primary", "primary"]
        assert [figure["name"] for figure in figures] == list(images)
        captured_paths.extend(Path(figure["path"]) for figure in figures)
        assert captured_paths[0] != captured_paths[1]
        assert all(path.is_absolute() for path in captured_paths)
        assert [path.read_bytes() for path in captured_paths] == list(images.values())
        assert [image.data for image in reply.images] == list(images.values())
        followup = client.call(
            "wait", {"execution": reply.data["execution"], "timeout": 0}
        )
        assert followup.data["pending_question"] == reply.data["pending_question"]
        assert not followup.images
        completed = client.call(
            "answer_and_wait",
            {
                "execution": reply.data["execution"],
                "request_id": reply.data["pending_question"]["request_id"],
                "answer": {"accepted": False, "selections": []},
            },
        ).data
        assert completed["status"] == "completed"
        assert len(completed["runs"][0]["saves"]) == 1
        assert [path.read_bytes() for path in captured_paths] == list(images.values())
    finally:
        client.context.session.close()
    assert all(not path.exists() for path in captured_paths)


def test_review_file_failure_stops_the_question_and_formally_saves_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = Event()
    client = _review_client(tmp_path, asked, {"fit": _png("white")})
    directories: list[Path] = []
    allocate = client.context.session.new_recipe_preview_directory

    def remove_allocated_directory() -> Path:
        directory = allocate()
        directory.rmdir()
        directories.append(directory)
        return directory

    # The MCP interface has no pause between directory allocation and the PNG write.
    monkeypatch.setattr(
        client.context.session,
        "new_recipe_preview_directory",
        remove_allocated_directory,
    )
    try:
        reply = client.run_recipe("synthetic", {"count": 9})
        assert reply.data["status"] == "failed"
        assert reply.data["failure"]["phase"] == "image_save"
        assert len(directories) == 1
        assert str(directories[0]) in reply.data["failure"]["reason"]
        assert not asked.is_set()
        assert not reply.images
        assert len(reply.data["runs"][0]["saves"]) == 1
    finally:
        client.context.session.close()


def test_figure_read_failure_remains_primary_when_formal_save_also_fails(
    tmp_path: Path,
) -> None:
    asked = Event()
    client = _review_client(tmp_path, asked, {"fit": _png("white")})
    for method, message in (
        ("tab.get_figure", "review source unavailable"),
        ("tab.save_artifacts", "formal save unavailable"),
    ):
        client.transport.replies[method] = {
            "ok": False,
            "error": {"code": "internal", "message": message},
        }
    try:
        reply = client.run_recipe("synthetic", {"count": 9})
        assert reply.data["status"] == "failed"
        assert not asked.is_set()
        assert not reply.data["runs"][0]["saves"]
        failure = reply.data["failure"]
        assert failure["phase"] == "figure_read"
        assert "review source unavailable" in failure["reason"]
        assert (
            "Formal Save also failed: GUI Error (internal): formal save unavailable"
            in (failure["reason"])
        )
        full = client.call(
            "status", {"execution": reply.data["execution"], "detail": "full"}
        )
        assert full["error"]["phase"] == "figure_read"
        assert full["error"]["message"] == failure["reason"]
    finally:
        client.context.session.close()


def test_save_scope_propagates_the_body_exception_past_a_save_error_handler(
    tmp_path: Path,
) -> None:
    gui = SyntheticGui()

    @recipe("synthetic", "Catch GUI errors without catching author failures")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        with suppress(GuiRpcError), tab.save_on_exit():
            raise ValueError("invalid author result")
        return Report(count=inputs.count)

    client = make_client(tmp_path, gui.respond, recipes=(synthetic,))
    client.transport.replies["tab.save_artifacts"] = {
        "ok": False,
        "error": {"code": "internal", "message": "save refused"},
    }
    try:
        reply = client.run_recipe("synthetic", {"count": 9}).data
        assert reply["status"] == "failed"
        assert reply["failure"] == {
            "phase": "operation",
            "reason": "invalid author result\nFormal Save also failed: GUI Error (internal): save refused",
        }
        assert not reply["runs"][0]["saves"]
        full = client.call(
            "status", {"execution": reply["execution"], "detail": "full"}
        )
        assert full["error"]["type"] == "ValueError"
        assert full["error"]["message"] == reply["failure"]["reason"]
    finally:
        client.context.session.close()


def test_save_scope_retains_save_error_after_author_handles_body_exception(
    tmp_path: Path,
) -> None:
    gui = SyntheticGui()

    @recipe("synthetic", "Handle the body error and finish the recipe")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        with suppress(ValueError), tab.save_on_exit():
            raise ValueError("handled author error")
        return Report(count=inputs.count)

    client = make_client(tmp_path, gui.respond, recipes=(synthetic,))
    client.transport.replies["tab.save_artifacts"] = {
        "ok": False,
        "error": {"code": "internal", "message": "save refused"},
    }
    try:
        reply = client.run_recipe("synthetic", {"count": 9}).data
        assert reply["status"] == "completed"
        assert reply["report"] == {"count": 9}
        [run] = reply["runs"]
        assert run["run_id"] == "native-1"
        assert run["saves"] == []
        assert run["save_errors"] == [
            {
                "type": "GuiRpcError",
                "phase": "image_save",
                "message": "GUI Error (internal): save refused",
                "recovery": None,
            }
        ]
        full = client.call(
            "status", {"execution": reply["execution"], "detail": "full"}
        )
        assert full["outcome"]["runs"] == reply["runs"]
        assert full["error"] is None
    finally:
        client.context.session.close()


@pytest.mark.parametrize("start_another_run", [False, True])
def test_save_failure_has_its_own_phase_after_a_handled_preview_error(
    tmp_path: Path, start_another_run: bool
) -> None:
    gui = SyntheticGui()

    @recipe("synthetic", "Handle a preview failure before saving")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        if start_another_run:
            try:
                tab.preview()
            except GuiRpcError:
                await tab.run()
                tab.save()
        else:
            with tab.save_on_exit(), suppress(GuiRpcError):
                tab.preview()
        return Report(count=inputs.count)

    client = make_client(tmp_path, gui.respond, recipes=(synthetic,))
    for method, message in (
        ("tab.get_figure", "old preview failure"),
        ("tab.save_artifacts", "save refused"),
    ):
        client.transport.replies[method] = {
            "ok": False,
            "error": {"code": "internal", "message": message},
        }
    try:
        reply = client.run_recipe("synthetic", {"count": 9}).data
        assert reply["status"] == "failed"
        assert reply["failure"] == {
            "phase": "image_save",
            "reason": "GUI Error (internal): save refused",
        }
        save_sources = [
            params["run_operation_id"]
            for method, params in client.transport.sent
            if method == "tab.save_artifacts"
        ]
        assert save_sources == [2 if start_another_run else 1]
        assert all(not run["saves"] for run in reply["runs"])
    finally:
        client.context.session.close()


def test_no_candidates_skip_question_and_review_export(tmp_path: Path) -> None:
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
        started = client.run_recipe("synthetic", {"count": 9}, timeout=0).data
        final = client.call(
            "wait", {"execution": started["execution"], "timeout": 30}
        ).data
        assert final["status"] == "completed"
        assert not any(
            method in {"tab.get_figure", "tab.save_artifacts"}
            for method, _ in client.transport.sent
        )
    finally:
        client.context.session.close()
