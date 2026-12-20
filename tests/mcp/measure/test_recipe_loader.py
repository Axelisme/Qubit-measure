"""A recipe file loads from current source, with the lab modules it imports."""

import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from zcu_tools.mcp.measure.recipe_loader import load_recipe
from zcu_tools.mcp.measure.session import GuiRpcError

LAB = "synthetic_recipe_lab"

RECIPE = f"""\
from pydantic import BaseModel
from zcu_tools.mcp.measure.recipe_api import RecipeSession, recipe

from {LAB}.helpers import PURPOSE


class Inputs(BaseModel):
    count: int


class Report(BaseModel):
    count: int


@recipe("sample", PURPOSE)
async def sample(session: RecipeSession, inputs: Inputs) -> Report:
    return Report(count=inputs.count)


DEFINITION = sample
"""


@pytest.fixture
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Yield an importable lab package directory and forget its modules afterwards."""
    package = tmp_path / LAB
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "helpers.py").write_text('PURPOSE = "first"\n', encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    yield package
    for name in [name for name in sys.modules if name.split(".")[0] == LAB]:
        del sys.modules[name]


def rewrite_unnoticed(path: Path, old: str, new: str) -> None:
    """Replace text without changing the size or timestamps a cache would check."""
    assert len(old) == len(new)
    before = path.stat()
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1
    path.write_text(text.replace(old, new), encoding="utf-8")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def test_each_load_uses_current_recipe_and_helper_source(
    tmp_path: Path, lab: Path
) -> None:
    # The copy lives outside the lab package, like a task-owned recipe.
    path = tmp_path / "task" / "copied.py"
    path.parent.mkdir()
    path.write_text(RECIPE, encoding="utf-8")

    first = load_recipe(path, LAB)
    assert (first.name, first.description) == ("sample", "first")

    rewrite_unnoticed(path, '"sample"', '"edited"')
    rewrite_unnoticed(lab / "helpers.py", '"first"', '"later"')
    second = load_recipe(path, LAB)
    assert (second.name, second.description) == ("edited", "later")
    # A running recipe keeps the declaration it started with.
    assert (first.name, first.description) == ("sample", "first")


def test_a_helper_added_after_the_first_load_is_importable(
    tmp_path: Path, lab: Path
) -> None:
    path = tmp_path / "recipe.py"
    path.write_text(RECIPE, encoding="utf-8")
    load_recipe(path, LAB)
    before = lab.stat()
    (lab / "added.py").write_text('PURPOSE = "added"\n', encoding="utf-8")
    os.utime(lab, ns=(before.st_atime_ns, before.st_mtime_ns))
    path.write_text(RECIPE.replace(".helpers", ".added"), encoding="utf-8")

    assert load_recipe(path, LAB).description == "added"


@pytest.mark.parametrize("name", ["absent.py", "notes.txt"])
def test_a_path_that_is_not_a_python_file_is_not_found(
    tmp_path: Path, name: str
) -> None:
    (tmp_path / "notes.txt").write_text(RECIPE, encoding="utf-8")
    with pytest.raises(GuiRpcError) as error:
        load_recipe(tmp_path / name, LAB)
    assert error.value.reason == "recipe_not_found"
    assert str(tmp_path / name) in str(error.value)


@pytest.mark.parametrize(
    ("source", "helper", "expected"),
    [
        ("value = (\n", "", ("SyntaxError", "recipe.py:1")),
        ("\nraise RuntimeError('boom')\n", "", ("boom", "recipe.py:2")),
        (
            f"\n\nimport {LAB}.helpers\n",
            "\nraise RuntimeError('boom')\n",
            ("boom", "recipe.py:3", "helpers.py:2"),
        ),
        ("value = 1\n", "", ("DEFINITION", "recipe.py")),
        ("DEFINITION = 1\n", "", ("DEFINITION", "recipe.py")),
    ],
)
def test_a_broken_file_reports_its_cause_and_location_then_loads_once_fixed(
    tmp_path: Path, lab: Path, source: str, helper: str, expected: tuple[str, ...]
) -> None:
    path = tmp_path / "recipe.py"
    path.write_text(source, encoding="utf-8")
    (lab / "helpers.py").write_text(helper, encoding="utf-8")
    with pytest.raises(GuiRpcError) as error:
        load_recipe(path, LAB)
    assert error.value.reason == "recipe_load_failed"
    for part in expected:
        assert part in str(error.value)

    path.write_text(RECIPE, encoding="utf-8")
    (lab / "helpers.py").write_text('PURPOSE = "fixed"\n', encoding="utf-8")
    assert load_recipe(path, LAB).description == "fixed"
