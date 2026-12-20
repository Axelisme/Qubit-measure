"""Expose recipes declared inside a test as files the production loader can run."""

from pathlib import Path
from uuid import uuid4
from weakref import WeakValueDictionary

from zcu_tools.mcp.measure.recipe_api import RecipeDeclaration

# Entries vanish with the test's own declaration, so nothing needs restoring.
_DECLARED: WeakValueDictionary[str, RecipeDeclaration] = WeakValueDictionary()


def declared_recipe(key: str) -> RecipeDeclaration:
    """Return the live declaration a generated file refers to; KeyError if gone."""
    return _DECLARED[key]


def write_recipe(directory: Path, declaration: RecipeDeclaration) -> Path:
    """Write <name>.py whose DEFINITION is declaration, closures included.

    The caller must keep declaration alive until the file is run. An existing
    file of that name in directory is replaced.
    """
    key = str(uuid4())
    _DECLARED[key] = declaration
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{declaration.name}.py"
    path.write_text(
        f"from {__name__} import declared_recipe\n\n"
        f"DEFINITION = declared_recipe({key!r})\n",
        encoding="utf-8",
    )
    return path
