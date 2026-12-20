"""Standalone analysis Save reports and interaction images through MCP."""

import base64
from copy import deepcopy
from pathlib import Path

import pytest
from zcu_tools.mcp.core.reply import PngImage
from zcu_tools.mcp.measure.recipe_api import RecipeSession, recipe
from zcu_tools.mcp.measure.session import GuiRpcError

from ._analyze_support import (
    PNG,
    analysis_client,
    analysis_result_reply,
    analysis_start_reply,
)
from ._script_recipe_support import Inputs, Report, SyntheticGui
from ._support import make_client


@pytest.mark.parametrize("stage", ["primary", "post"])
@pytest.mark.parametrize("has_figure", [False, True])
def test_analysis_saves_whole_artifact_and_queries_only_local_capture(
    tmp_path, clients, stage, has_figure
):
    pane = "analysis" if stage == "primary" else "post_analysis"
    report = {
        "run_id": "run-a",
        "artifacts": {
            pane: {
                "results": {
                    "status": "Partially saved",
                    "members": {
                        f"analysis:{stage}": [
                            {
                                "format": "json",
                                "path": f"/runs/run-a/{pane}/results.json",
                                "status": "saved",
                                "error": None,
                            }
                        ],
                        "figure:fit": [
                            {
                                "format": "png",
                                "path": f"/runs/run-a/{pane}/fit.png",
                                "status": "saved",
                                "error": None,
                            },
                            {
                                "format": "png",
                                "path": "/copies/fit.png",
                                "status": "failed",
                                "error": "copy refused",
                            },
                        ]
                        if has_figure
                        else [],
                    },
                }
            }
        },
    }
    summary = {
        "frequency": 5.0,
        "frequency_stderr": 0.2,
        "fit_quality": {"domain-specific": {"custom_score": None}},
        "warnings": ["domain warning"],
    }
    invalid = [
        {
            "path": "summary.fit_quality.domain-specific.custom_score",
            "reason": "domain_reason",
        }
    ]

    def respond(method, params):
        if method in {"tab.analyze", "tab.post_analyze"}:
            return analysis_start_reply({"skip": 1}, [])
        if method == "operation.await":
            assert params["operation_id"] == 71
            return {"status": "finished", "reason": "completed"}
        if method in {"tab.get_analyze_result", "tab.get_post_analyze_result"}:
            reply = analysis_result_reply(
                pane, ["fit"] if has_figure else [], {"skip": 1}
            )
            reply.update(summary=deepcopy(summary), invalid=deepcopy(invalid))
            return reply
        if method == "tab.save_artifacts":
            assert params == {
                "tab_id": "t",
                "artifacts": [{"section": pane, "name": "results"}],
                "operation_id": 71,
            }
            return deepcopy(report)
        if method == "tab.get_figure":
            assert params == {"tab_id": "t", "subtab_id": pane, "operation_id": 71}
            return {"png_b64": base64.b64encode(PNG).decode()}
        raise AssertionError(method)

    client = analysis_client(tmp_path, clients, respond)
    reply = client.call("tab_analyze", {"tab": "t", "stage": stage})
    assert reply.data["status"] == "finished", reply.data
    assert reply.data["run_id"] == report["run_id"]
    assert reply.data["artifacts"] == report["artifacts"]
    assert reply.data["analysis"][stage]["summary"] == summary
    assert reply.data["analysis"][stage]["invalid"] == invalid
    assert reply.images == ((PngImage(PNG),) if has_figure else ())
    before = list(client.transport.sent)
    for name, arguments in [
        ("status", {"execution": reply.data["execution"]}),
        ("wait", {"execution": reply.data["execution"], "timeout": 0}),
    ]:
        observed = client.call(name, arguments)
        data = observed.data if name == "wait" else observed
        assert data["artifacts"] == report["artifacts"]
        assert data["analysis"][stage]["summary"] == summary
    full = client.call(
        "status", {"execution": reply.data["execution"], "detail": "full"}
    )
    assert (full["tab"], full["stage"], full["op"]) == ("t", stage, reply.data["op"])
    assert full["save_report"] == report
    assert full["result"]["summary"] == summary
    assert full["result"]["invalid"] == invalid
    assert client.transport.sent == before


def test_interaction_delivers_committed_state_and_inline_png(tmp_path, clients):
    state = {"chosen": 2}

    def respond(method, params):
        assert method == "tab.interact"
        assert params == {"tab_id": "t"}
        return {
            "operation_id": 71,
            "plugin": "picker",
            "state": state,
            "info": {"label": "active"},
            "commands": [{"name": "done"}],
            "preview_active": True,
            "figure": {"png_b64": base64.b64encode(PNG).decode()},
        }

    client = analysis_client(tmp_path, clients, respond)
    client.context.session.bind()
    before = len(client.transport.sent)
    reply = client.call("tab_interact", {"tab": "t"})
    assert reply.data["state"] == state
    assert reply.data["commands"] == [{"name": "done"}]
    assert reply.data["preview_active"] is True
    assert reply.images == (PngImage(PNG),)
    assert client.transport.sent[before:] == [("tab.interact", {"tab_id": "t"})]


@pytest.mark.parametrize("use_save_scope", [False, True])
@pytest.mark.parametrize("fail_second_save", [False, True])
def test_recipe_save_keeps_each_attempt_in_terminal_and_full_status(
    tmp_path: Path, use_save_scope: bool, fail_second_save: bool
) -> None:
    gui = SyntheticGui()
    exports: dict[str, list[str]] = {}
    formats = ("data_h5", "labber", "json", "png")

    def respond(method, params):
        assert method != "tab.save_data"
        if method != "tab.save_artifacts":
            return gui.respond(method, params)
        assert params == {"tab_id": "tab-1", "artifacts": "all", "run_operation_id": 1}
        failed_format = "png" if fail_second_save and exports else None
        members = {}
        for output_format in formats:
            paths = exports.setdefault(output_format, [])
            path = f"/synthetic/{output_format}-{len(paths) + 1}"
            paths.append(path)
            members[output_format] = [
                {
                    "format": output_format,
                    "path": path,
                    "status": "failed" if output_format == failed_format else "saved",
                    "error": "copy refused" if output_format == failed_format else None,
                }
            ]
        return {
            "run_id": "native-1",
            "artifacts": {
                "run": {
                    "results": {
                        "status": "Partially saved" if failed_format else "Saved",
                        "members": members,
                    }
                }
            },
        }

    @recipe("synthetic", "Save twice with separate receipts")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        if use_save_scope:
            with tab.save_on_exit():
                tab.save()
                return Report(count=inputs.count)
        tab.save()
        tab.save()
        return Report(count=inputs.count)

    client = make_client(tmp_path, respond, recipes=(synthetic,))
    try:
        reply = client.run_recipe("synthetic", {"count": 9}).data
        assert reply["status"] == "completed"
        full = client.call(
            "status", {"execution": reply["execution"], "detail": "full"}
        )
        assert full["outcome"]["runs"] == reply["runs"]
        assert exports == {
            output_format: [
                f"/synthetic/{output_format}-1",
                f"/synthetic/{output_format}-2",
            ]
            for output_format in formats
        }
        [run] = reply["runs"]
        saves = run["saves"]
        assert len(saves) == 2
        for index, saved in enumerate(saves):
            failed = fail_second_save and index == 1
            assert saved["status"] == ("failed" if failed else "completed")
            assert saved["run_id"] == run["run_id"] == "native-1"
            assert len(saved["reports"]) == 1
            assert len(saved["outputs"]) == len(formats)
            assert {output["format"]: output for output in saved["outputs"]} == {
                output_format: {
                    "format": output_format,
                    "path": exports[output_format][index],
                    "status": "failed"
                    if failed and output_format == "png"
                    else "saved",
                    "error": "copy refused"
                    if failed and output_format == "png"
                    else None,
                }
                for output_format in formats
            }
    finally:
        client.context.session.close()


def test_recipe_save_records_receipt_on_previous_run_when_new_start_is_refused(
    tmp_path: Path,
) -> None:
    gui = SyntheticGui()

    @recipe("synthetic", "Save the previous Run after a refused start")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        try:
            await tab.run()
        except GuiRpcError:
            assert tab.save().run_id == "native-1"
        return Report(count=inputs.count)

    def start_run(params: dict[str, object]) -> dict[str, object]:
        if gui.runs:
            return {
                "ok": False,
                "error": {"code": "precondition_failed", "message": "start refused"},
            }
        return {"ok": True, "result": gui.respond("tab.run_start", params)}

    client = make_client(tmp_path, gui.respond, recipes=(synthetic,))
    client.transport.replies["tab.run_start"] = start_run
    try:
        reply = client.run_recipe("synthetic", {"count": 9}).data
        assert reply["status"] == "completed"
        first, second = reply["runs"]
        assert (first["status"], first["run_id"]) == ("completed", "native-1")
        assert [saved["run_id"] for saved in first["saves"]] == ["native-1"]
        assert (second["status"], second["run_id"], second["saves"]) == (
            "failed",
            None,
            [],
        )
        sources = [
            params["run_operation_id"]
            for method, params in client.transport.sent
            if method == "tab.save_artifacts"
        ]
        assert sources == [1]
    finally:
        client.context.session.close()


@pytest.mark.parametrize("save_fails", [False, True])
def test_needs_parameters_retains_previous_run_save_result(
    tmp_path: Path, save_fails: bool
) -> None:
    gui = SyntheticGui()
    parameter_errors = [{"path": ["count"], "message": "required for the next Run"}]

    def respond(method: str, params: dict[str, object]) -> dict[str, object]:
        reply = gui.respond(method, params)
        if method == "draft.describe" and gui.runs:
            return {**reply, "errors": parameter_errors}
        return reply

    @recipe("synthetic", "Report missing parameters for a second Run")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        with tab.save_on_exit():
            await tab.run()
        return Report(count=inputs.count)

    client = make_client(tmp_path, respond, recipes=(synthetic,))
    if save_fails:
        client.transport.replies["tab.save_artifacts"] = {
            "ok": False,
            "error": {"code": "internal", "message": "save refused"},
        }
    try:
        reply = client.run_recipe("synthetic", {"count": 9}).data
        assert reply["status"] == "needs_parameters"
        assert reply["missing"] == ["count"]
        assert reply["parameter_errors"] == parameter_errors
        assert reply["outcome"] is None
        first, second = reply["runs"]
        assert (first["status"], first["run_id"]) == ("completed", "native-1")
        assert (second["status"], second["run_id"]) == ("failed", None)
        assert second["saves"] == second["save_errors"] == []
        if save_fails:
            assert first["saves"] == []
            assert first["save_errors"] == [
                {
                    "type": "GuiRpcError",
                    "phase": "image_save",
                    "message": "GUI Error (internal): save refused",
                    "recovery": None,
                }
            ]
        else:
            assert first["save_errors"] == []
            [receipt] = first["saves"]
            assert (receipt["status"], receipt["run_id"]) == ("completed", "native-1")
            assert len(receipt["reports"]) == 1
        assert [
            params["run_operation_id"]
            for method, params in client.transport.sent
            if method == "tab.save_artifacts"
        ] == [1]
        execution = {"execution": reply["execution"]}
        assert client.call("wait", execution).data == reply
        for detail in ("summary", "full"):
            queried = client.call("status", {**execution, "detail": detail})
            assert {key: queried[key] for key in reply} == reply
    finally:
        client.context.session.close()


def test_save_on_exit_asks_gui_to_save_the_run_captured_on_entry(
    tmp_path: Path,
) -> None:
    gui = SyntheticGui()

    @recipe("synthetic", "Replace the Run before leaving its Save scope")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        try:
            with tab.save_on_exit():
                await tab.run()
                return Report(count=inputs.count)
        except GuiRpcError as error:
            assert error.reason == "result_superseded"
            raise

    def save(params: dict[str, object]) -> dict[str, object]:
        assert params == {"tab_id": "tab-1", "artifacts": "all", "run_operation_id": 1}
        assert gui.runs == 2
        return {
            "ok": False,
            "error": {
                "code": "precondition_failed",
                "message": "Run result was replaced",
                "reason": "result_superseded",
            },
        }

    client = make_client(tmp_path, gui.respond, recipes=(synthetic,))
    client.transport.replies["tab.save_artifacts"] = save
    try:
        reply = client.run_recipe("synthetic", {"count": 9}).data
        assert reply["status"] == "failed"
        assert reply["failure"]["phase"] == "image_save"
        assert "Run result was replaced" in reply["failure"]["reason"]
        assert [run["run_id"] for run in reply["runs"]] == ["native-1", "native-2"]
        assert all(not run["saves"] for run in reply["runs"])
    finally:
        client.context.session.close()


def test_save_on_exit_requires_a_run_before_entering_the_block(tmp_path: Path) -> None:
    gui = SyntheticGui()

    @recipe("synthetic", "Enter a save scope without a Run")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        with tab.save_on_exit():
            pytest.fail("Entered the Save scope without a Run")
        return Report(count=inputs.count)

    client = make_client(tmp_path, gui.respond, recipes=(synthetic,))
    try:
        reply = client.run_recipe("synthetic", {"count": 9}).data
        assert reply["status"] == "failed"
        assert (
            reply["failure"]["reason"] == "Run the tab before entering save_on_exit()"
        )
        assert not any(
            method == "tab.save_artifacts" for method, _ in client.transport.sent
        )
    finally:
        client.context.session.close()
