"""Session-local admission and lookup for recipes run from files."""

from collections.abc import Mapping
from pathlib import Path
from threading import Event, Lock

from zcu_tools.mcp.measure.recipe_host import RecipeHostFactory, create_recipe_host
from zcu_tools.mcp.measure.recipe_loader import load_recipe
from zcu_tools.mcp.measure.script_recipe_execution import (
    SCRIPT_TERMINAL,
    ScriptRecipeExecution,
    ScriptRecipeSnapshot,
)
from zcu_tools.mcp.measure.session import GuiRpcError
from zcu_tools.mcp.measure.tool_context import MeasureToolContext


class RecipeExecutions:
    """Admit one active recipe on the owning tools context and retain its history.

    closed belongs to the session. lab_package names the top-level package that
    every start reloads, so recipe edits need no restart (see load_recipe).
    host_factory optionally replaces the GUI collaborator, not the shared host.
    """

    def __init__(
        self,
        closed: Event,
        *,
        lab_package: str,
        host_factory: RecipeHostFactory | None = None,
    ) -> None:
        self._closed = closed
        self._lock = Lock()
        self._lab_package = lab_package
        self._host_factory = host_factory or create_recipe_host
        self._executions: dict[str, ScriptRecipeExecution] = {}
        self._tools: MeasureToolContext | None = None

    def start(
        self, tools: MeasureToolContext, path: Path, arguments: Mapping[str, object]
    ) -> ScriptRecipeExecution:
        """Load and start the recipe file at absolute path with its inputs.

        Busy, closed and replacement contexts are rejected before the file is
        read. A missing or broken file raises load_recipe's error and creates no
        execution. Inputs validate on the worker before binding the GUI. Terminal
        records, including needs_parameters and invalid inputs, release admission
        and remain queryable. A nonterminal recipe blocks admission with its ID.
        """
        with self._lock:
            if self._closed.is_set():
                raise GuiRpcError("MCP session is closed", reason="session_closed")
            if self._tools is not None and tools is not self._tools:
                raise GuiRpcError(
                    "Recipe tools are not the owning fixed context",
                    reason="wrong_binding",
                )
            for existing in self._executions.values():
                snapshot = existing.snapshot()
                if snapshot.status not in SCRIPT_TERMINAL:
                    raise GuiRpcError(
                        f"Recipe {snapshot.execution} is {snapshot.status}",
                        reason="recipe_busy",
                    )
            definition = load_recipe(path, self._lab_package)
            self._tools = tools
            execution = ScriptRecipeExecution(
                tools, path, definition, arguments, host_factory=self._host_factory
            )
            self._executions[execution.snapshot().execution] = execution
            return execution

    def get(self, execution: str) -> ScriptRecipeExecution:
        """Read a session-local ID; unknown IDs raise unknown_execution."""
        with self._lock:
            found = self._executions.get(execution)
        if found is None:
            raise GuiRpcError(
                f"Unknown execution: {execution!r}", reason="unknown_execution"
            )
        return found

    def for_op(self, op: int) -> ScriptRecipeExecution | None:
        """Find a captured Run/analysis session handle without GUI reads."""
        if isinstance(op, bool) or op <= 0:
            raise ValueError("op must be a positive integer")
        for execution in self._items():
            if execution.owns_interaction(op):
                return execution
            snapshot = execution.snapshot()
            if any(
                detail.op == op
                or any(analysis.op == op for analysis in detail.analyses)
                for detail in snapshot.details
            ):
                return execution
        return None

    def snapshots(self) -> tuple[ScriptRecipeSnapshot, ...]:
        """Read detached local captures in admission order, without GUI requests."""
        return tuple(execution.snapshot() for execution in self._items())

    def stop_admission(self) -> None:
        """Reject new work and cooperatively stop workers; join drains separately."""
        self._closed.set()
        for execution in self._items():
            execution.close()

    def join(self) -> None:
        """Drain stopped workers, without deleting saved artifacts."""
        for execution in self._items():
            execution.join()

    def _items(self) -> tuple[ScriptRecipeExecution, ...]:
        with self._lock:
            return tuple(self._executions.values())
