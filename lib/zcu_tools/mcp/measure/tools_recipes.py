"""Run recipe files by path and deliver request-scoped question answers."""

from functools import partial
from pathlib import Path

from zcu_tools.mcp.core.reply import ToolReply
from zcu_tools.mcp.core.stdio_server import ToolTable
from zcu_tools.mcp.measure.execution_reply import project_execution
from zcu_tools.mcp.measure.operation_wait import (
    MAX_WAIT_SECONDS,
    wait_timeout,
    wait_timeout_schema,
)
from zcu_tools.mcp.measure.recipe_api import InvalidWritebackSelectionError
from zcu_tools.mcp.measure.tool_context import MeasureToolContext

_TIMEOUT_DESCRIPTION = "Seconds to wait for a question, interactive analysis, or terminal result. Zero returns progress."
_REPO_ROOT = Path(__file__).resolve().parents[4]


def run_recipe(tools: MeasureToolContext, arguments: dict[str, object]) -> ToolReply:
    """Load and start one recipe file, then wait for its next handoff.

    path is absolute or relative to the repository root; inputs defaults to {}.
    timeout is the wait in seconds, 0 to 300, default 300.
    Malformed arguments raise ValueError. Busy or closed sessions and files that
    are missing or fail to load raise GuiRpcError, before any GUI work.
    Every reply carries execution, recipe and the absolute path. Terminal replies
    add status/report/runs; failed ones carry failure.phase and failure.reason,
    plus input_schema when the inputs were rejected. Timeout leaves work running.
    """
    if "path" not in arguments or set(arguments) - {"path", "inputs", "timeout"}:
        raise ValueError(
            "recipe_run accepts path, inputs and timeout; path is required"
        )
    path = arguments["path"]
    if not isinstance(path, str) or not path:
        raise ValueError("path must be a non-empty string")
    inputs = arguments.get("inputs", {})
    if not isinstance(inputs, dict):
        raise ValueError("inputs must be an object of recipe input fields")
    timeout = wait_timeout(arguments.get("timeout", MAX_WAIT_SECONDS))
    execution = tools.session.recipes.start(
        tools, (_REPO_ROOT / path).resolve(), inputs
    )
    reply = execution.wait(timeout)
    return ToolReply(
        project_execution(reply.data),
        reply.images,
        reply.is_error,
    )


def answer_and_wait(
    tools: MeasureToolContext, arguments: dict[str, object]
) -> ToolReply:
    """Deliver an answer and wait for recipe continuation within the budget.

    request_id must identify the current question; stale/absent requests return
    accepted=False, reason and pending_request_id without consuming a question.
    Invalid writeback selections return an invalid_input error with the same
    pending request ID. Invalid answer fields still raise without consuming
    the request. Only authored writes apply.
    """
    if set(arguments) - {"timeout"} != {"execution", "request_id", "answer"}:
        raise ValueError("Answers require execution, request_id and answer")
    key = arguments["execution"]
    if not isinstance(key, str) or not key:
        raise ValueError("execution must be a non-empty execution ID")
    try:
        reply = tools.session.recipes.get(key).answer_and_wait(
            {"request_id": arguments["request_id"], "answer": arguments["answer"]},
            timeout=arguments.get("timeout", MAX_WAIT_SECONDS),
        )
    except InvalidWritebackSelectionError as error:
        return ToolReply(
            {
                "accepted": False,
                "reason": "invalid_input",
                "message": str(error),
                "pending_request_id": arguments["request_id"],
            },
            is_error=True,
        )
    if reply.data.get("accepted") is False:
        return reply
    return ToolReply(
        project_execution(reply.data),
        reply.images,
        reply.is_error,
    )


def build_recipe_tools(context: MeasureToolContext) -> ToolTable:
    """Bind the two tools that start a recipe file and answer its questions."""
    timeout_schema = wait_timeout_schema(
        default=MAX_WAIT_SECONDS, description=_TIMEOUT_DESCRIPTION
    )
    return {
        "recipe_run": {
            "handler": partial(run_recipe, context),
            "description": "Run a measurement recipe file, then wait for a question, interactive analysis or terminal result. Read the file first: line 1 states its purpose and its Inputs class lists fields, units and defaults. Each call loads the file from disk; edits during a run apply to the next call. Rejected inputs return input_schema before GUI work. Timeout leaves work running.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Absolute or relative to the repository root, e.g. zcu_lab/recipes/t1.py.",
                    },
                    "inputs": {
                        "type": "object",
                        "default": {},
                        "description": "Fields of the recipe's Inputs class.",
                    },
                    "timeout": timeout_schema,
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
        "answer_and_wait": {
            "handler": partial(answer_and_wait, context),
            "description": "Answer using pending_question.request_id and answer_schema, then wait for the next recipe handoff or terminal result. Timeout returns current progress. Stale IDs return accepted=false and pending_request_id. Invalid writeback choices also return a message; correct and retry the same request.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "execution": {"type": "string", "minLength": 1},
                    "request_id": {"type": "string", "minLength": 1},
                    "answer": {"type": "object"},
                    "timeout": timeout_schema,
                },
                "required": ["execution", "request_id", "answer"],
                "additionalProperties": False,
            },
        },
    }
