"""Bind injected async declarations and request-scoped question answers."""

from collections.abc import Sequence
from functools import partial

from pydantic.json_schema import GenerateJsonSchema

from zcu_tools.mcp.core.reply import ToolReply
from zcu_tools.mcp.core.stdio_server import ToolTable
from zcu_tools.mcp.measure.execution_reply import project_execution
from zcu_tools.mcp.measure.operation_wait import (
    MAX_WAIT_SECONDS,
    wait_timeout,
    wait_timeout_schema,
)
from zcu_tools.mcp.measure.recipe_api import (
    InvalidWritebackSelectionError,
    RecipeDeclaration,
)
from zcu_tools.mcp.measure.tool_context import MeasureToolContext

_TIMEOUT_DESCRIPTION = "Seconds to wait for a question, interactive analysis, or terminal result. Zero returns progress."


class RecipeInputSchema(GenerateJsonSchema):
    """Present recipe properties without generated titles; keep authored titles."""

    def field_title_should_be_set(self, schema: object) -> bool:
        """Ignore schema; leave property titles to explicit author declarations."""
        del schema
        return False


def run_recipe(
    tools: MeasureToolContext,
    definition: RecipeDeclaration,
    arguments: dict[str, object],
) -> ToolReply:
    """Validate authored inputs and wait at most 300 seconds for the next handoff.

    Terminal replies contain execution/status/report/runs; failed replies also
    carry failure.phase and the human failure.reason. Nonterminal replies expose
    execution and pending question/analysis for further control. Timeout leaves
    work running. Busy/closed admission fails before GUI work.
    """
    inputs = dict(arguments)
    timeout = wait_timeout(inputs.pop("timeout", MAX_WAIT_SECONDS))
    execution = tools.session.recipes.start(tools, definition.name, inputs)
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


def _recipe_schema(definition: RecipeDeclaration) -> dict[str, object]:
    schema = definition.inputs.model_json_schema(schema_generator=RecipeInputSchema)
    properties = schema.setdefault("properties", {})
    if "timeout" in properties or "timeout" in definition.inputs.model_fields:
        raise RuntimeError(
            f"Recipe {definition.name!r} uses the reserved field 'timeout'"
        )
    properties["timeout"] = wait_timeout_schema(
        default=MAX_WAIT_SECONDS, description=_TIMEOUT_DESCRIPTION
    )
    return schema


def build_recipe_tools(
    context: MeasureToolContext,
    *,
    recipes: Sequence[RecipeDeclaration],
) -> ToolTable:
    """Generate authored input schemas with the shared wait budget.

    recipes must match the session declarations. Assembly rejects tool-name
    collisions. Authored fields use the same model for schema and validation.
    """
    if any(definition.name == "answer_and_wait" for definition in recipes):
        raise RuntimeError("duplicate MCP tool 'answer_and_wait'")
    return {
        "answer_and_wait": {
            "handler": partial(answer_and_wait, context),
            "description": "Answer using pending_question.request_id and answer_schema, then wait for the next recipe handoff or terminal result. Timeout returns current progress. Stale IDs return accepted=false and pending_request_id. Invalid writeback choices also return a message; correct and retry the same request.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "execution": {"type": "string", "minLength": 1},
                    "request_id": {"type": "string", "minLength": 1},
                    "answer": {"type": "object"},
                    "timeout": wait_timeout_schema(
                        default=MAX_WAIT_SECONDS, description=_TIMEOUT_DESCRIPTION
                    ),
                },
                "required": ["execution", "request_id", "answer"],
                "additionalProperties": False,
            },
        },
        **{
            definition.name: {
                "handler": partial(run_recipe, context, definition),
                "description": definition.description,
                "inputSchema": _recipe_schema(definition),
            }
            for definition in recipes
        },
    }
