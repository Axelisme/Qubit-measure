"""Pixel size of encoded PNG replies."""

from io import BytesIO

from PIL import Image


def png_size(png: bytes) -> tuple[int, int]:
    """Decode PNG bytes and return (width, height); other formats raise."""
    with Image.open(BytesIO(png), formats=["PNG"]) as image:
        image.load()
        return image.size
