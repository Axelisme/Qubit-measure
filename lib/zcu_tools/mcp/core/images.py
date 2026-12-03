"""Validate GUI PNG bytes before session persistence or MCP image delivery."""

import base64
from collections.abc import Mapping
from io import BytesIO

from PIL import Image

from zcu_tools.mcp.core.reply import PngImage, ToolReply


def validated_png(png: bytes) -> PngImage:
    """Return reply-owned PNG bytes after complete chunk and pixel decoding.

    No files or GUI state are accessed. Raise ValueError for corrupt/truncated
    PNG data; callers retain any previously accepted GUI command receipt.
    """
    # Decoders can accept a truncated trailer; require the complete PNG end chunk.
    if not png.endswith(b"\x00\x00\x00\x00IEND\xaeB\x60\x82"):
        raise ValueError("Invalid PNG image: missing or truncated IEND chunk")
    try:
        with Image.open(BytesIO(png), formats=["PNG"]) as image:
            image.verify()
        # verify checks chunks and checksums, not whether the pixels can decode.
        with Image.open(BytesIO(png), formats=["PNG"]) as image:
            image.load()
    except (OSError, SyntaxError, ValueError) as exc:
        raise ValueError("Invalid PNG image") from exc
    return PngImage(png)


def png_rpc_reply(reply: Mapping[str, object]) -> ToolReply:
    """Move a GUI reply's png_b64 into one validated image, leaving other fields.

    The reply is not mutated. Missing png_b64 raises KeyError; invalid base64
    or PNG raises ValueError. No image data is duplicated in the text result.
    """
    data = dict(reply)
    encoded = data.pop("png_b64")
    if not isinstance(encoded, str):
        raise ValueError("Invalid PNG image encoding")
    image = validated_png(base64.b64decode(encoded, validate=True))
    return ToolReply(data, (image,))
