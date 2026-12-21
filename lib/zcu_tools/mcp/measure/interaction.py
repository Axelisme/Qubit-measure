"""GUI interaction delivery shared by tools and recipe continuations."""

from __future__ import annotations

import base64
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from zcu_tools.mcp.core.images import validated_png
from zcu_tools.mcp.core.reply import DeferredReply, PngImage, ToolReply
from zcu_tools.mcp.measure.execution_reply import execution_reply
from zcu_tools.mcp.measure.operation_wait import (
    DEFAULT_WAIT_SECONDS,
    MAX_WAIT_SECONDS,
    wait_timeout,
)
from zcu_tools.mcp.measure.session import GuiRpcError

if TYPE_CHECKING:
    from zcu_tools.mcp.measure.analysis_execution import AnalysisExecution
    from zcu_tools.mcp.measure.tool_context import MeasureToolContext


def handoff_interaction(
    ctx: MeasureToolContext,
    execution: AnalysisExecution,
    *,
    before_send: Callable[[], None] | None = None,
) -> None:
    """Capture the original interactive analysis without hiding its receipt.

    ctx supplies the fixed GUI binding; execution owns the admitted analysis.
    before_send optionally checks caller lifetime just before native dispatch.
    Cancelled executions reject this read at that boundary. Query and PNG
    failures become delivery_error on the same owner, not a failed native outcome.
    Non-interactive executions need no handoff and perform no GUI request.
    """
    snapshot = execution.snapshot()
    if snapshot.status != "interactive":
        return

    def admit() -> None:
        if before_send is not None:
            before_send()
        if execution.snapshot().cancel_requested:
            raise GuiRpcError(
                "Analysis handoff was cancelled", reason="recipe_cancelled"
            )

    try:
        interact(
            ctx,
            {"tab_id": snapshot.tab},
            expected_op=snapshot.op,
            before_send=admit,
        )
    except (GuiRpcError, ValueError, OSError) as exc:
        execution.observe_interaction(
            ToolReply({"figure": None, "delivery_error": str(exc)}, is_error=True)
        )


def interact(
    ctx: MeasureToolContext,
    params: dict[str, Any],
    *,
    expected_op: int | None = None,
    before_send: Callable[[], None] | None = None,
) -> ToolReply | DeferredReply:
    """Deliver one committed interaction on the caller's fixed GUI binding.

    Recipes supply their original analysis handle and phase admission. A reply
    for another operation cannot replace that execution's handoff. Done joins
    the existing completion owner and returns a DeferredReply that waits for it
    and gives its summary; every other command returns at once.
    An optional timeout in params is local to
    done and budgets the wait after GUI acknowledgement: 300 seconds by default
    for a recipe, 60 for a standalone analysis. It is never sent to
    the GUI. Invalid timeouts raise before binding or sending the command.
    PNG failure preserves the accepted receipt.
    Native figure bytes are consumed into ToolReply.images only, without a JSON
    figure path, session temporary file or persistent identity. Other native
    committed state/commands/info fields are preserved. Later live reads may
    show a different image. There is no retry or hidden guard refresh.
    """
    params = dict(params)
    done = params.get("payload", {}).get("command") == "done"
    timeout = None
    if "timeout" in params:
        if not done:
            raise ValueError("timeout is only supported for the done command")
        timeout = wait_timeout(params.pop("timeout"))
    ctx = ctx.bound()
    if done:
        params["include_figure"] = False
    reply = dict(ctx.gui.send_gui_rpc("tab.interact", params, before_send=before_send))
    if expected_op is not None and reply["handle"] != expected_op:
        raise GuiRpcError(
            "Interactive analysis has been replaced", reason="result_superseded"
        )
    figure = reply.pop("figure", None)
    if done and (recipe := ctx.session.recipes.for_op(reply["handle"])) is not None:
        # The recipe runtime already drains this GUI operation.
        recipe.interaction_done(reply["handle"])
        budget = MAX_WAIT_SECONDS if timeout is None else timeout
        return DeferredReply(lambda: execution_reply(recipe.wait(budget)))
    execution = ctx.session.executions.for_op(reply["handle"])
    if done:
        if execution is None:
            execution = ctx.session.executions.start(
                ctx.gui,
                params["tab_id"],
                "primary",
                {
                    "handle": reply["handle"],
                    "params": None,
                    "invalidated_on_success": None,
                },
                interaction=reply,
            )
        execution.observe_interaction(ToolReply(reply), done=True)
        budget = DEFAULT_WAIT_SECONDS if timeout is None else timeout
        return DeferredReply(lambda: execution_reply(execution.wait(budget)))
    images: tuple[PngImage, ...] = ()
    delivery_error = False
    try:
        if figure is not None:
            image = validated_png(base64.b64decode(figure["png_b64"], validate=True))
            images = (image,)
    except ValueError as exc:
        if execution is None:
            raise
        reply["delivery_error"] = str(exc)
        delivery_error = True
    if execution is not None:
        reply["execution"] = execution.snapshot().execution
        execution.observe_interaction(ToolReply(reply, images, is_error=delivery_error))
    return ToolReply(reply, images, is_error=delivery_error)
