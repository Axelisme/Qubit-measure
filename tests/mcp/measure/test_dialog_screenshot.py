"""The named-window tool emits PNG image content over MCP stdio."""

import base64
import json
from io import BytesIO, StringIO
from pathlib import Path

import pytest
from PIL import Image
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError
from zcu_tools.mcp.core.stdio_server import McpServerConfig, run_stdio_loop

from ._support import make_client


@pytest.mark.parametrize("allowed", [True, False])
def test_dialog_screenshot_delivers_only_image_content_for_png(
    tmp_path: Path, allowed: bool
) -> None:
    output = BytesIO()
    Image.new("RGB", (2, 2), "blue").save(output, format="PNG")
    png = output.getvalue()
    encoded = base64.b64encode(png).decode("ascii")
    metadata = {"name": "predictor", "bytes": len(png)}
    sent = []

    def respond(method, params):
        sent.append((method, params))
        if not allowed:
            raise RemoteError(
                ErrorCode.PRECONDITION_FAILED,
                "Remote holder required",
                reason="not_holder",
                data={"holder": "gui"},
            )
        return {**metadata, "png_b64": encoded}

    client = make_client(tmp_path, respond)
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "dialog_screenshot",
            "arguments": {"name": "predictor"},
        },
    }
    stdout = StringIO()
    try:
        run_stdio_loop(
            McpServerConfig("", "Measure test", ""),
            client.tools,
            input_stream=StringIO(json.dumps(request) + "\n"),
            output_stream=stdout,
        )
    finally:
        client.context.session.close()

    assert sent == [("view.dialog_screenshot", {"name": "predictor"})]
    reply = json.loads(stdout.getvalue())["result"]
    text, *images = reply["content"]
    assert text["type"] == "text"
    if allowed:
        assert not reply.get("isError", False)
        assert json.loads(text["text"]) == metadata
        assert images == [{"type": "image", "mimeType": "image/png", "data": encoded}]
    else:
        assert reply["isError"]
        assert not images
        assert json.loads(text["text"])["error"] == {
            "code": "precondition_failed",
            "message": "Remote holder required",
            "reason": "not_holder",
            "data": {"holder": "gui"},
        }
