"""Load one recipe file from current source, with the lab modules it uses (ADR-0075)."""

import importlib
import sys
from collections.abc import Sequence
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec, PathFinder, SourceFileLoader
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from traceback import extract_tb
from types import CodeType, ModuleType

from zcu_tools.mcp.measure.recipe_api import RecipeDeclaration
from zcu_tools.mcp.measure.session import GuiRpcError

# One name suffices: a declaration keeps its own globals after the next load.
_RECIPE_MODULE = "_measure_recipe"


def load_recipe(path: Path, lab_package: str) -> RecipeDeclaration:
    """Execute a recipe file and return its DEFINITION, always from current source.

    path names a Python file anywhere on disk. lab_package is the top-level
    package whose loaded modules are all dropped first, so edits to any lab file
    the recipe imports also apply; unrelated lab files are not imported.
    Declarations from earlier loads keep the code they were loaded with. An
    import inside a function runs later: a lab module not loaded by then is read
    as it is on disk at that moment.

    Raises GuiRpcError with reason recipe_not_found when path is not an existing
    .py file, or recipe_load_failed when the file or an import fails or DEFINITION
    is not a ``@recipe`` declaration. The latter names the cause, the file and,
    when a line raised, that line. An OSError from looking path up, such as a
    permission error, propagates. The file runs as
    trusted Python in this process; this is not a sandbox. Callers must not load
    while another recipe is running.
    """
    if path.suffix != ".py" or not path.is_file():
        raise GuiRpcError(
            f"Recipe is not an existing .py file: {path}", reason="recipe_not_found"
        )
    for name in [name for name in sys.modules if _within(name, lab_package)]:
        del sys.modules[name]
    # Directory listings are cached too; without this a new helper stays invisible.
    importlib.invalidate_caches()
    finder = _LabSourceFinder(lab_package)
    sys.meta_path.insert(0, finder)
    try:
        definition = getattr(_execute(path), "DEFINITION", None)
        if not isinstance(definition, RecipeDeclaration):
            raise TypeError("DEFINITION must be assigned an @recipe function")
        # Fail now, so that rejected inputs can always be answered with the schema.
        definition.input_schema()
    except Exception as error:
        raise GuiRpcError(
            f"{type(error).__name__}: {error} (at {_location(error, path)})",
            reason="recipe_load_failed",
        ) from error
    finally:
        sys.meta_path.remove(finder)
    return definition


def _within(name: str, package: str) -> bool:
    return name == package or name.startswith(f"{package}.")


def _execute(path: Path) -> ModuleType:
    loader = _CurrentSourceLoader(_RECIPE_MODULE, str(path))
    spec = spec_from_file_location(_RECIPE_MODULE, path, loader=loader)
    if spec is None:
        raise ImportError(f"No import spec for {path}")
    module = module_from_spec(spec)
    # Pydantic resolves annotations through the registered module.
    sys.modules[_RECIPE_MODULE] = module
    loader.exec_module(module)
    return module


def _location(error: Exception, path: Path) -> str:
    """Name the recipe line reached and, when elsewhere, the line that raised."""
    if isinstance(error, SyntaxError) and error.filename is not None:
        return f"{error.filename}:{error.lineno}"
    lines = [
        f"{frame.filename}:{frame.lineno}"
        for frame in extract_tb(error.__traceback__)
        if frame.filename != __file__ and not frame.filename.startswith("<frozen ")
    ]
    if not lines:
        return str(path)
    return lines[0] if len(lines) == 1 else f"{lines[0]}, raised at {lines[-1]}"


class _CurrentSourceLoader(SourceFileLoader):
    """Compile current bytes; bytecode caches miss same-size edits within a second."""

    def get_code(self, fullname: str) -> CodeType:
        path = self.get_filename(fullname)
        return self.source_to_code(self.get_data(path), path)


class _LabSourceFinder(MetaPathFinder):
    """Find modules of one package normally, but load them from current source."""

    def __init__(self, package: str) -> None:
        self._package = package

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        if not _within(fullname, self._package):
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is not None and isinstance(spec.loader, SourceFileLoader):
            spec.loader = _CurrentSourceLoader(fullname, spec.loader.path)
        return spec
