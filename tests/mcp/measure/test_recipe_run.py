"""recipe_run starts a file by path and reports which file is running."""

import os
from pathlib import Path

import pytest
from zcu_tools.mcp.measure.session import GuiRpcError

from ._script_recipe_support import SyntheticGui
from ._support import MeasureClient, make_client

REPO_ROOT = Path(__file__).resolve().parents[3]

ASKING_RECIPE = """\
from pydantic import BaseModel, Field
from zcu_tools.mcp.measure.recipe_api import RecipeSession, recipe


class Fit(BaseModel):
    estimate: float


class Inputs(BaseModel):
    count: int = Field(default=1, description="Repetitions to report")


class Report(BaseModel):
    version: str
    count: int


def version() -> str:
    return "old"


@recipe("asking", "Ask once, then report")
async def asking(session: RecipeSession, inputs: Inputs) -> Report:
    tab = session.open_tab("synthetic")
    await tab.run()
    await tab.analyze("primary", result=Fit)
    await tab.ask_writeback()
    return Report(version=version(), count=inputs.count)


DEFINITION = asking
"""


@pytest.fixture
def client(tmp_path: Path):
    created = make_client(tmp_path, SyntheticGui().respond)
    yield created
    created.context.session.close()


@pytest.fixture
def path(tmp_path: Path) -> Path:
    written = tmp_path / "asking.py"
    written.write_text(ASKING_RECIPE, encoding="utf-8")
    return written


def decline(client: MeasureClient, waiting: dict[str, object]) -> dict[str, object]:
    question = waiting["pending_question"]
    assert isinstance(question, dict)
    return client.call(
        "answer_and_wait",
        {
            "execution": waiting["execution"],
            "request_id": question["request_id"],
            "answer": {"accepted": False, "selections": []},
        },
    ).data


def test_replies_name_the_running_file(client: MeasureClient, path: Path) -> None:
    source = {"recipe": "asking", "path": str(path)}
    waiting = client.call("recipe_run", {"path": str(path)}).data
    assert waiting["status"] == "waiting"
    assert source.items() <= waiting.items()
    key = waiting["execution"]
    assert source.items() <= client.call("status", {"execution": key}).items()

    finished = decline(client, waiting)
    assert finished["status"] == "completed"
    assert source.items() <= finished.items()


def test_relative_paths_start_at_the_repository_root(
    client: MeasureClient, path: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    relative = os.path.relpath(path, REPO_ROOT)
    waiting = client.call("recipe_run", {"path": relative, "inputs": {"count": 4}}).data
    assert waiting["path"] == str(path)
    assert decline(client, waiting)["report"] == {"version": "old", "count": 4}


def test_an_edit_during_a_run_applies_to_the_next_run_only(
    client: MeasureClient, path: Path
) -> None:
    waiting = client.call("recipe_run", {"path": str(path)}).data
    path.write_text(ASKING_RECIPE.replace('"old"', '"new"'), encoding="utf-8")
    assert decline(client, waiting)["report"] == {"version": "old", "count": 1}

    waiting = client.call("recipe_run", {"path": str(path)}).data
    assert decline(client, waiting)["report"] == {"version": "new", "count": 1}


def test_changing_a_read_input_schema_leaves_the_execution_unchanged(
    client: MeasureClient, path: Path
) -> None:
    reply = client.call("recipe_run", {"path": str(path), "inputs": {"count": "many"}})
    execution = client.context.session.recipes.get(reply.data["execution"])
    read = execution.snapshot().input_schema
    assert read
    read.clear()
    assert execution.snapshot().input_schema == reply.data["input_schema"]


def test_invalid_inputs_return_the_recipe_schema_before_gui_work(
    client: MeasureClient, path: Path
) -> None:
    reply = client.call("recipe_run", {"path": str(path), "inputs": {"count": "many"}})
    assert reply.is_error
    assert reply.data["status"] == "failed"
    assert reply.data["path"] == str(path)
    assert "count" in reply.data["failure"]["reason"]
    assert reply.data["input_schema"]["properties"]["count"] == {
        "default": 1,
        "description": "Repetitions to report",
        "type": "integer",
    }
    assert client.transport.sent == []


def test_load_failure_creates_no_execution_and_sends_nothing(
    client: MeasureClient, path: Path
) -> None:
    path.write_text("value = (\n", encoding="utf-8")
    with pytest.raises(GuiRpcError) as error:
        client.call("recipe_run", {"path": str(path)})
    assert error.value.reason == "recipe_load_failed"
    assert client.context.session.recipes.snapshots() == ()
    assert client.transport.sent == []


def test_a_busy_session_refuses_before_reading_the_file(
    client: MeasureClient, path: Path
) -> None:
    waiting = client.call("recipe_run", {"path": str(path)}).data
    with pytest.raises(GuiRpcError) as error:
        client.call("recipe_run", {"path": str(path.with_name("absent.py"))})
    assert error.value.reason == "recipe_busy"
    assert str(waiting["execution"]) in str(error.value)


@pytest.mark.parametrize(
    ("arguments", "named"),
    [
        ({}, "path"),
        ({"path": ""}, "path"),
        ({"path": 3}, "path"),
        ({"path": "recipe.py", "inputs": [1]}, "inputs"),
        ({"path": "recipe.py", "count": 1}, "path, inputs and timeout"),
    ],
)
def test_malformed_arguments_are_rejected(
    client: MeasureClient, arguments: dict[str, object], named: str
) -> None:
    with pytest.raises(ValueError, match=named):
        client.call("recipe_run", arguments)
    assert client.transport.sent == []
